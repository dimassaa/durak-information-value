/**
 * Play page controller: setup, worker client, board rendering, and keyboard play.
 *
 * The session owns the live game. The worker receives only a canonical state
 * clone and returns the packed action plus the post-decision RNG streams; the
 * session adopts those streams. There is deliberately no synchronous fallback:
 * if a Worker cannot be created the page blocks and explains that it must be
 * served over HTTP.
 */

import {
  opponentHandDescriptors,
  playerHandDescriptors,
  tableDescriptors,
} from "./board-render.js";
import { cardLabel, cardName, cardSprite } from "./cards.js";
import { createPlayState, isCurrent, resetForSetup } from "./play-state.js";
import { createSession } from "./session.js";
import {
  ATTACK,
  BEAT,
  EMPTY,
  STOP,
  TAKE,
  THROW,
  unpackAction,
} from "./rules.js";
import { PLAYABLE_STRATEGIES } from "./strategy-map.js";
import { createModelWorker } from "./worker-client.js";

const OPPONENTS = [
  {
    id: 2,
    group: "Knows nothing",
    name: "RANDOM",
    knows: "Plays a uniformly random legal move.",
    gap: "Knowing your hand was worth +0.0002 against RANDOM.",
  },
  {
    id: 3,
    group: "Knows nothing",
    name: "GREEDY",
    knows: "Takes the strongest legal move it can see.",
    gap: "Knowing your hand was worth +0.0138 against GREEDY.",
  },
  {
    id: 4,
    group: "Infers",
    name: "CONSERVATIVE",
    knows: "Infers from the cards already played, with a cautious prior.",
    gap: "Knowing your hand was worth +0.0029 against CONSERVATIVE.",
  },
  {
    id: 5,
    group: "Infers",
    name: "SEARCH_UNIFORM",
    knows: "Searches against 100 hands sampled from the uniform prior.",
    gap: "Knowing your hand was worth +0.0748 against SEARCH_UNIFORM.",
  },
  {
    id: 10,
    group: "Knows more",
    name: "SUITS",
    knows: "Knows only the suits of your cards, never their ranks.",
    gap: "New, not benchmarked.",
  },
  {
    id: 6,
    group: "Knows more",
    name: "SEARCH_INFORMED",
    knows: "Reads your real hand as a single hypothesis.",
    gap: "The informed arm itself; no gap against itself.",
  },
];

const KNOWLEDGE_LABEL = {
  none: "Knows nothing",
  infers: "Infers",
  suits: "Knows the suits only",
  hand: "Knows the whole hand",
};

const $ = (id) => document.getElementById(id);

const els = {
  setup: $("setup"),
  opponentGrid: $("opponent-grid"),
  deckChoice: $("deck-choice"),
  deal: $("deal"),
  seed: $("seed"),
  fatalError: $("fatal-error"),
  retry: $("retry"),
  board: $("board"),
  boardSeed: $("board-seed"),
  boardChange: $("board-change"),
  opener: $("opener"),
  opponentHand: $("opponent-hand"),
  opponentCount: $("opponent-count"),
  deck: $("deck"),
  table: $("table"),
  playerHand: $("player-hand"),
  actions: $("actions"),
  status: $("status"),
  modelName: $("model-name"),
  modelKnowledge: $("model-knowledge"),
  modelKnows: $("model-knows"),
  modelThinking: $("model-thinking"),
  log: $("log"),
  result: $("result"),
  resultTitle: $("result-title"),
  resultSummary: $("result-summary"),
  resultHands: $("result-hands"),
  replay: $("replay"),
  change: $("change"),
  rules: $("rules"),
  rulesOpen: $("rules-open"),
  rulesClose: $("rules-close"),
};

const params = new URLSearchParams(window.location.search);

const state = createPlayState({
  deckSize: initialDeck(),
  opponentId: initialOpponent(),
  seed: initialSeed(),
  worker: null,
  keyboard: false,
});

function initialSeed() {
  const raw = params.get("seed");
  if (raw !== null && /^\d+$/.test(raw)) {
    const value = Number(raw);
    if (Number.isSafeInteger(value)) {
      return value;
    }
  }
  return Math.floor(Math.random() * 1_000_000_000);
}

function initialOpponent() {
  const raw = params.get("opponent");
  if (!raw) {
    return 3;
  }
  const named = OPPONENTS.find(
    (opponent) => opponent.name.toLowerCase() === raw.toLowerCase(),
  );
  if (named) {
    return named.id;
  }
  const id = Number(raw);
  return PLAYABLE_STRATEGIES[id] ? id : 3;
}

function initialDeck() {
  return params.get("deck") === "52" ? 52 : 36;
}

state.seed = initialSeed();
state.opponentId = initialOpponent();
state.deckSize = initialDeck();

function renderSeed() {
  els.seed.textContent = String(state.seed);
  els.boardSeed.textContent = String(state.seed);
}

function renderOpponentGrid() {
  els.opponentGrid.replaceChildren();
  for (const opponent of OPPONENTS) {
    const label = document.createElement("label");
    label.className = "opponent-card";

    const input = document.createElement("input");
    input.type = "radio";
    input.name = "opponent";
    input.value = String(opponent.id);
    input.checked = opponent.id === state.opponentId;

    const group = document.createElement("span");
    group.className = "opponent-card__group";
    group.textContent = opponent.group;

    const name = document.createElement("span");
    name.className = "opponent-card__name";
    name.textContent = opponent.name;

    const knows = document.createElement("span");
    knows.className = "opponent-card__knows";
    knows.textContent = opponent.knows;

    const gap = document.createElement("span");
    gap.className = "opponent-card__gap";
    gap.textContent = opponent.gap;

    label.append(input, group, name, knows, gap);
    els.opponentGrid.append(label);
  }
}

function updateModelPanel() {
  const strategy = PLAYABLE_STRATEGIES[state.opponentId];
  const opponent = OPPONENTS.find((entry) => entry.id === state.opponentId);
  els.modelName.textContent = strategy.name;
  els.modelKnowledge.textContent = KNOWLEDGE_LABEL[strategy.knowledge];
  els.modelKnows.textContent = opponent.knows;
}

function showFatal(message) {
  state.fatal = message;
  els.fatalError.hidden = false;
  els.fatalError.textContent = message;
  els.retry.hidden = false;
  els.deal.disabled = true;
  if (state.view) {
    els.status.textContent = message;
    els.status.dataset.state = "error";
  }
}

function clearFatal() {
  state.fatal = null;
  els.fatalError.hidden = true;
  els.fatalError.textContent = "";
  els.retry.hidden = true;
  els.deal.disabled = false;
}

/** Recreate the worker so recovery does not require a page reload. */
function resetWorker() {
  if (state.worker?.terminate) {
    state.worker.terminate();
  }
  state.worker = createModelWorker({ onFailure: showFatal });
  if (state.worker.error) {
    showFatal(state.worker.error);
    return false;
  }
  clearFatal();
  return true;
}

function updateQuery() {
  const query = new URLSearchParams(window.location.search);
  query.set("seed", String(state.seed));
  query.set("opponent", PLAYABLE_STRATEGIES[state.opponentId].name);
  query.set("deck", String(state.deckSize));
  history.replaceState(null, "", `${window.location.pathname}?${query.toString()}`);
}

function setThinking(thinking) {
  els.modelThinking.hidden = !thinking;
  els.board.setAttribute("aria-busy", String(thinking));
  if (thinking) {
    els.status.textContent = "Model is thinking";
    els.status.dataset.state = "thinking";
  }
}

function statusText(view) {
  if (view.winner === 0) {
    return "You win. You emptied your hand first.";
  }
  if (view.winner === 1) {
    return "You lose. The model emptied its hand first.";
  }
  if (state.busy || !view.canAct) {
    return "Model is thinking";
  }
  if (view.attacker === 0) {
    return view.table.attacks.length === 0
      ? "Your turn: attack with any card."
      : "Your turn: throw in a matching card or stop.";
  }
  return "Your turn: beat the attack or take.";
}

/** Why the deal picked the opener, in the same public wording for both seats. */
function openerText(view) {
  const you = view.attacker === 0;
  const who = you ? "You open" : "The model opens";
  const holder = you ? "you hold" : "it holds";
  if (view.firstAttackerRandomFallback) {
    return `${who}: neither player held a trump, and the deal drew for the opener.`;
  }
  if (view.bothHaveTrumps) {
    return `${who}: ${holder} the lowest trump.`;
  }
  return `${who}: ${holder} the only trump.`;
}

function faceCard(descriptor, tableSize = false) {
  const card = document.createElement("span");
  card.className = tableSize ? "card card--table" : "card";
  card.style.backgroundImage = `url("../assets/cards/${descriptor.sprite}")`;
  card.setAttribute("role", "img");
  card.setAttribute("aria-label", descriptor.name);
  return card;
}

function actionForCard(view, card) {
  for (const action of view.legal) {
    const unpacked = unpackAction(action);
    if (
      (unpacked.kind === ATTACK ||
        unpacked.kind === THROW ||
        unpacked.kind === BEAT) &&
      unpacked.card === card
    ) {
      return action;
    }
  }
  return null;
}

function renderOpponentHand(view) {
  els.opponentHand.replaceChildren();

  if (view.opponentHand) {
    // Only available once the game is over. The live view never carries it.
    els.opponentCount.textContent = `${view.opponentHand.length} cards, revealed`;
    els.opponentHand.setAttribute("aria-label", "Opponent hand, revealed");
    for (const card of view.opponentHand) {
      const descriptor = {
        name: cardName(card, view.deckSize),
        sprite: cardSprite(card, view.deckSize),
      };
      els.opponentHand.append(faceCard(descriptor));
    }
    return;
  }

  const descriptors = opponentHandDescriptors(view);
  els.opponentCount.textContent = `${descriptors.length} cards`;
  els.opponentHand.setAttribute("aria-label", "Opponent hand, face down");
  for (const descriptor of descriptors) {
    const back = document.createElement("span");
    back.className = "card card--back";
    back.setAttribute("aria-hidden", "true");
    els.opponentHand.append(back);
  }
}

function renderTable(view) {
  els.table.replaceChildren();
  const { attacks, defenses } = tableDescriptors(view);
  if (attacks.length === 0) {
    const empty = document.createElement("p");
    empty.className = "table__empty";
    empty.textContent = "The table is empty.";
    els.table.append(empty);
    return;
  }

  attacks.forEach((attack, index) => {
    const pair = document.createElement("div");
    pair.className = "pair";
    pair.append(faceCard(attack, true));
    if (defenses[index]) {
      pair.append(faceCard(defenses[index], true));
    } else {
      const slot = document.createElement("span");
      slot.className = "pair__slot";
      slot.setAttribute("aria-hidden", "true");
      pair.append(slot);
    }
    els.table.append(pair);
  });
}

function renderDeck(view) {
  els.deck.replaceChildren();
  if (view.trumpCard !== EMPTY) {
    const trump = faceCard({
      name: `${cardName(view.trumpCard, view.deckSize)}, trump card`,
      sprite: cardSprite(view.trumpCard, view.deckSize),
    });
    els.deck.append(trump);
  }

  const text = document.createElement("div");
  text.className = "deck__text";

  const count = document.createElement("span");
  count.textContent =
    view.deckLen > 0 ? `${view.deckLen} in draw pile` : "Draw pile empty";

  const trump = document.createElement("span");
  trump.className = "deck__trump";
  trump.textContent =
    view.trumpCard === EMPTY
      ? "No trump"
      : `Trump ${cardLabel(view.trumpCard, view.deckSize)}`;

  text.append(count, document.createElement("br"), trump);
  els.deck.append(text);
}

function renderPlayerHand(view) {
  els.playerHand.replaceChildren();
  const descriptors = playerHandDescriptors(view);

  if (descriptors.length === 0) {
    const empty = document.createElement("p");
    empty.className = "table__empty";
    empty.textContent = "Your hand is empty.";
    els.playerHand.append(empty);
    return;
  }

  for (const descriptor of descriptors) {
    const playable = descriptor.legal && view.canAct && !state.busy && !state.fatal;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "card";
    button.dataset.card = String(descriptor.card);
    button.dataset.legal = String(playable);
    button.style.backgroundImage = `url("../assets/cards/${descriptor.sprite}")`;
    button.setAttribute(
      "aria-label",
      playable ? `${descriptor.name}, legal` : descriptor.name,
    );
    button.disabled = !playable;
    if (playable) {
      button.addEventListener("click", () => {
        const action = actionForCard(state.view, descriptor.card);
        if (action !== null) {
          void humanAction(action);
        }
      });
    }
    els.playerHand.append(button);
  }
}

function renderActions(view) {
  els.actions.replaceChildren();
  const disabled = state.busy || state.fatal || !view.canAct || view.winner !== EMPTY;

  const stop = view.legal.find((action) => unpackAction(action).kind === STOP);
  const take = view.legal.find((action) => unpackAction(action).kind === TAKE);

  if (stop !== undefined) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "action action--quiet";
    button.textContent = "Stop";
    button.disabled = disabled;
    button.addEventListener("click", () => void humanAction(stop));
    els.actions.append(button);
  }

  if (take !== undefined) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "action action--quiet";
    button.textContent = "Take";
    button.disabled = disabled;
    button.addEventListener("click", () => void humanAction(take));
    els.actions.append(button);
  }
}

function renderBoard() {
  const view = state.view;
  if (!view) {
    return;
  }

  const yourTurn = view.canAct && !state.busy && view.winner === EMPTY;
  els.board.dataset.turn = yourTurn ? "you" : "model";
  els.boardChange.disabled = state.busy;
  els.change.disabled = state.busy;
  els.opener.textContent = openerText(view);
  if (state.fatal) {
    els.status.textContent = state.fatal;
    els.status.dataset.state = "error";
  } else {
    els.status.textContent = statusText(view);
    els.status.dataset.state =
      view.winner === 0 ? "win" : view.winner === 1 ? "lose" : "";
  }

  renderOpponentHand(view);
  renderDeck(view);
  renderTable(view);
  renderPlayerHand(view);
  renderActions(view);

  if (state.keyboard && yourTurn && !state.fatal) {
    const target =
      els.playerHand.querySelector('button.card[data-legal="true"]') ??
      els.actions.querySelector("button");
    target?.focus({ preventScroll: true });
  }
}

function appendEvents(events) {
  for (const event of events) {
    const { kind, card } = unpackAction(event.action);
    const who = event.actor === 0 ? "You" : "Model";
    let what;
    if (kind === ATTACK) {
      what = `attacked with ${cardLabel(card, state.view.deckSize)}`;
    } else if (kind === THROW) {
      what = `threw in ${cardLabel(card, state.view.deckSize)}`;
    } else if (kind === BEAT) {
      what = `beat with ${cardLabel(card, state.view.deckSize)}`;
    } else if (kind === TAKE) {
      what = "took the table";
    } else {
      what = "stopped";
    }

    const item = document.createElement("li");
    item.textContent = `${who} ${what}`;
    els.log.append(item);
  }

  while (els.log.children.length > 60) {
    els.log.firstElementChild.remove();
  }
}

function adopt(snapshot) {
  state.view = snapshot.view;
  appendEvents(snapshot.events);
  if (snapshot.over) {
    state.result = state.session.result();
    renderResult();
  }
  renderBoard();
}

async function run(operation, generation = state.generation) {
  if (!isCurrent(state, generation)) {
    return;
  }
  state.busy = true;
  setThinking(true);
  renderBoard();

  try {
    const snapshot = await operation();
    if (!isCurrent(state, generation)) {
      return;
    }
    adopt(snapshot);
  } catch (error) {
    if (isCurrent(state, generation)) {
      showFatal(`The game stopped: ${String(error?.message ?? error)}`);
    }
  } finally {
    if (isCurrent(state, generation)) {
      state.busy = false;
      setThinking(false);
      renderBoard();
    }
  }
}

async function startGame() {
  if (state.busy) {
    return;
  }
  if (!state.worker || state.worker.error) {
    showFatal(
      state.worker?.error ??
        "This page needs a Web Worker. Serve the site over HTTP.",
    );
    return;
  }
  if (state.fatal) {
    return;
  }

  state.generation += 1;
  const generation = state.generation;
  state.result = null;
  els.log.replaceChildren();
  els.result.hidden = true;
  els.setup.hidden = true;
  els.board.hidden = false;
  renderSeed();
  updateModelPanel();
  updateQuery();

  try {
    state.session = createSession({
      deckSize: state.deckSize,
      opponentId: state.opponentId,
      seed: state.seed,
      decide: state.worker.decide,
    });
    state.view = state.session.view();
  } catch (error) {
    showFatal(`The game could not start: ${String(error?.message ?? error)}`);
    return;
  }

  if (!isCurrent(state, generation)) {
    return;
  }
  await run(() => state.session.start(), generation);
}

async function humanAction(action) {
  if (state.busy || !state.session || !state.view?.canAct) {
    return;
  }
  if (state.view.winner !== EMPTY) {
    return;
  }
  const generation = state.generation;
  await run(() => state.session.humanMove(action), generation);
}

function addResultHand(label, cards) {
  const block = document.createElement("div");
  block.className = "result-hand";

  const heading = document.createElement("p");
  heading.className = "result-hand__label";
  heading.textContent = label;

  const row = document.createElement("div");
  row.className = "result-hand__cards";

  const names = document.createElement("p");
  names.className = "result-hand__names";

  if (cards.length === 0) {
    names.textContent = "No cards left.";
  } else {
    const labels = [];
    for (const card of cards) {
      const sprite = cardSprite(card, state.result.deckSize);
      const face = document.createElement("span");
      face.className = "card";
      face.style.backgroundImage = `url("../assets/cards/${sprite}")`;
      face.setAttribute("role", "img");
      face.setAttribute("aria-label", cardName(card, state.result.deckSize));
      row.append(face);
      labels.push(cardLabel(card, state.result.deckSize));
    }
    names.textContent = labels.join(", ");
  }

  block.append(heading, row, names);
  els.resultHands.append(block);
}

function renderResult() {
  const result = state.result;
  if (!result) {
    return;
  }
  const win = result.winner === 0;
  els.result.hidden = false;
  els.resultTitle.textContent = win ? "You win." : "You lose.";
  els.resultTitle.dataset.outcome = win ? "win" : "lose";
  els.resultTitle.tabIndex = -1;
  els.resultSummary.textContent = win
    ? "You emptied your hand before the model."
    : "The model emptied its hand first.";
  els.resultHands.replaceChildren();
  addResultHand("Your hand", result.yourHand);
  addResultHand("Opponent hand", result.opponentHand);
  els.resultTitle.focus({ preventScroll: true });
  els.result.scrollIntoView({ block: "start" });
}

function showSetup() {
  resetForSetup(state);
  els.result.hidden = true;
  els.board.hidden = true;
  els.setup.hidden = false;
  els.opener.textContent = "";
  els.log.replaceChildren();
  els.boardChange.disabled = false;
  els.change.disabled = false;
  if (resetWorker()) {
    els.deal.focus();
  } else {
    els.retry.focus();
  }
}

function nextSeed() {
  state.seed = (state.seed + 1) % 1_000_000_000;
}

els.opponentGrid.addEventListener("change", (event) => {
  if (event.target.name === "opponent" && event.target.checked) {
    state.opponentId = Number(event.target.value);
  }
});

els.deckChoice.addEventListener("change", (event) => {
  if (event.target.name === "deck") {
    state.deckSize = Number(event.target.value);
  }
});

els.deal.addEventListener("click", () => {
  void startGame();
});

els.replay.addEventListener("click", () => {
  nextSeed();
  void startGame();
});

els.change.addEventListener("click", showSetup);
els.boardChange.addEventListener("click", showSetup);

els.retry.addEventListener("click", () => {
  if (resetWorker()) {
    els.deal.focus();
  }
});

els.rulesOpen.addEventListener("click", () => {
  els.rules.showModal();
});

els.rulesClose.addEventListener("click", () => {
  els.rules.close();
});

document.addEventListener(
  "keydown",
  (event) => {
    if (event.key === "Tab" || event.key === "Enter" || event.key === " ") {
      state.keyboard = true;
    }
  },
  true,
);

document.addEventListener(
  "pointerdown",
  () => {
    state.keyboard = false;
  },
  true,
);

const worker = createModelWorker({ onFailure: showFatal });
state.worker = worker;
if (worker.error) {
  showFatal(worker.error);
}

renderOpponentGrid();
renderSeed();

for (const input of els.deckChoice.querySelectorAll("input[name='deck']")) {
  input.checked = Number(input.value) === state.deckSize;
}
