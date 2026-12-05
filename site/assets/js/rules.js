/**
 * The browser's game state, action encoding, deal, legality, transitions, and
 * canonical serialization.
 *
 * This file mirrors `durak/rules.py`: the state shape, `empty_state`,
 * `deal_state`, `setup_game`, `acting_player`, `legal_actions`,
 * `apply_action`, `check_invariants`, and the canonical JSON form from spec
 * 7.2.1. The rules are a direct function-for-function port; the differential
 * suite proves every legal action of sampled and constructed positions against
 * the Python engine.
 *
 * Arrays are plain JavaScript arrays and every scalar is a Number except the
 * three RNG states, which stay BigInt because they exceed 2**53. Hands are
 * unpadded, unlike Python's preallocated jitclass slots: live cards always sit
 * at `0..handSizes[player]`, so removal is a splice and refill appends.
 */

import {
  DECK_SIZES,
  NUM_SUITS,
  beats,
  buildDeck,
  rankOf,
  suitOf,
} from "./cards.js";
import { MASK, gameStreamStates, nextBelow, shuffleInPlace } from "./rng.js";

export const ATTACK = 0;
export const THROW = 1;
export const STOP = 2;
export const BEAT = 3;
export const TAKE = 4;

export const EMPTY = -1;

/** A legal hand can never exceed the deck size, and 52 < 64. */
export const HAND_CAPACITY = 64;
export const HAND_TARGET = 6;
export const THROWIN_CAP = 6;

export const MAX_REDEALS = 100;
export const MAX_ROUNDS = 10_000;

// Card field width: 6 bits hold 0..63, above the largest card id (51), so a
// packed action stays non-negative. -1 is the empty-hand marker elsewhere.
export const CARD_BITS = 6;
const KIND_MASK = 0b111;

function validateDeckSize(deckSize) {
  if (!DECK_SIZES.includes(deckSize)) {
    throw new RangeError(`deckSize must be one of ${DECK_SIZES}, got ${deckSize}`);
  }
}

/** Pack an action kind and optional card id into one non-negative integer. */
export function packAction(kind, card = 0) {
  if (kind === STOP || kind === TAKE) {
    return kind;
  }
  return (card << CARD_BITS) | kind;
}

/** Split a packed action back into `{ kind, card }`; cardless kinds report card 0. */
export function unpackAction(action) {
  const kind = action & KIND_MASK;
  if (kind === STOP || kind === TAKE) {
    return { kind, card: 0 };
  }
  return { kind, card: action >> CARD_BITS };
}

/** Just the kind, without materialising the card. */
export function actionKind(action) {
  return action & KIND_MASK;
}

/** Just the card id, or 0 for a cardless kind. */
export function actionCard(action) {
  const kind = action & KIND_MASK;
  if (kind === STOP || kind === TAKE) {
    return 0;
  }
  return action >> CARD_BITS;
}

/**
 * A blank state for constructing a specific position.
 *
 * Deliberately not a legal game: hands and deck are empty. Tests build positions
 * through this rather than playing forward, so each failure names the rule under
 * test.
 */
export function emptyState(deckSize) {
  validateDeckSize(deckSize);
  return {
    deckSize,
    initialDeck: deckSize,
    deck: [],
    deckLen: 0,
    trump: 0,
    trumpCard: EMPTY,
    attacker: 0,
    roundIdx: 0,
    winner: EMPTY,
    redeals: 0,
    hands: [[], []],
    handSizes: [0, 0],
    discard: [],
    discardLen: 0,
    tableAttacks: [],
    tableAttackCount: 0,
    tableDefenses: [],
    tableDefenseCount: 0,
    bothHaveTrumps: true,
    firstAttackerRandomFallback: false,
    flagRedealsExceeded: false,
    lastTakeVoluntary: false,
    throwinDefenseRanks: true,
    // Splitmix64 has no forbidden state; 1 is the jitclass default, not a guard.
    rngState: 1n,
    rngP0: 1n,
    rngP1: 1n,
  };
}

function holdsAllSixTrumps(hands, trump) {
  for (const hand of hands) {
    let count = 0;
    for (const card of hand) {
      if (suitOf(card) === trump) {
        count += 1;
      }
    }
    if (count === HAND_TARGET) {
      return true;
    }
  }
  return false;
}

function lowestTrump(state, player) {
  let best = EMPTY;
  for (const card of state.hands[player]) {
    if (suitOf(card) !== state.trump) {
      continue;
    }
    if (best === EMPTY || rankOf(card) < rankOf(best)) {
      best = card;
    }
  }
  return best;
}

/**
 * Choose the first attacker, per the three documented cases.
 *
 * Lowest trump wins; a sole trump holder wins; neither holding a trump makes the
 * choice uniformly at random and records the fallback. That last case is a real
 * deal outcome (roughly 2.8% of 36-card deals) because the trump card stays in
 * the draw pile.
 */
function assignFirstAttacker(state) {
  const first = lowestTrump(state, 0);
  const second = lowestTrump(state, 1);

  if (first !== EMPTY && second !== EMPTY) {
    state.attacker = rankOf(first) < rankOf(second) ? 0 : 1;
    state.bothHaveTrumps = true;
    return;
  }
  if (first !== EMPTY) {
    state.attacker = 0;
    state.bothHaveTrumps = false;
    return;
  }
  if (second !== EMPTY) {
    state.attacker = 1;
    state.bothHaveTrumps = false;
    return;
  }

  const draw = nextBelow(state.rngState, 2);
  state.attacker = draw.value;
  state.bothHaveTrumps = false;
  state.firstAttackerRandomFallback = true;
  state.rngState = draw.state;
}

/**
 * Shuffle, deal, apply the redeal rule, and choose the first attacker.
 *
 * The single implementation of the deal. It takes three stream *states* rather
 * than a stream bundle, matching `deal_state`'s compiled signature.
 *
 * The redeal rule: while a player holds all six trumps, reshuffle, up to
 * `MAX_REDEALS` attempts. At the cap the deal falls through with
 * `flagRedealsExceeded` set rather than looping forever.
 */
export function dealState(
  deckSize,
  dealStream,
  p0Stream,
  p1Stream,
  throwinDefenseRanks = true,
  forceRedeal = false,
  firstAttackerOverride = -1,
) {
  validateDeckSize(deckSize);

  let stream = BigInt(dealStream) & MASK;
  let redeals = 0;
  let exceeded = false;
  let forceFirst = Boolean(forceRedeal);

  let hands;
  let drawPile;
  let trumpCard;
  let trump;

  for (;;) {
    const deck = buildDeck(deckSize);
    stream = shuffleInPlace(deck, stream);

    hands = [[], []];
    // Dealt one at a time, alternately, starting with player 0. The alternation
    // is a convention: a uniform shuffle makes the assignment uniform either way.
    for (let i = 0; i < 2 * HAND_TARGET; i += 1) {
      hands[i % 2].push(deck[i]);
    }

    // The trump card is the bottom of the draw pile: face up, but still in the
    // pile so it is drawn last. Keeping it there preserves card conservation.
    drawPile = deck.slice(2 * HAND_TARGET);
    trumpCard = drawPile[drawPile.length - 1];
    trump = trumpCard % NUM_SUITS;

    if (!forceFirst && !holdsAllSixTrumps(hands, trump)) {
      break;
    }

    forceFirst = false;
    redeals += 1;
    if (redeals >= MAX_REDEALS) {
      exceeded = true;
      break;
    }
  }

  const state = {
    deckSize,
    initialDeck: deckSize,
    deck: drawPile,
    deckLen: drawPile.length,
    trump,
    trumpCard,
    attacker: 0,
    roundIdx: 0,
    winner: EMPTY,
    redeals,
    hands,
    handSizes: [HAND_TARGET, HAND_TARGET],
    discard: [],
    discardLen: 0,
    tableAttacks: [],
    tableAttackCount: 0,
    tableDefenses: [],
    tableDefenseCount: 0,
    bothHaveTrumps: true,
    firstAttackerRandomFallback: false,
    flagRedealsExceeded: exceeded,
    lastTakeVoluntary: false,
    throwinDefenseRanks: Boolean(throwinDefenseRanks),
    rngState: stream,
    rngP0: BigInt(p0Stream) & MASK,
    rngP1: BigInt(p1Stream) & MASK,
  };

  assignFirstAttacker(state);

  if (firstAttackerOverride === 0 || firstAttackerOverride === 1) {
    state.attacker = firstAttackerOverride;
  }

  return state;
}

/**
 * Deal one game from its three coordinates.
 *
 * Mirrors `rules.setup_game`, plus `firstAttackerOverride`, which the browser
 * needs for constructed positions. Python's `setup_game` has no override; the
 * exporter calls `deal_state` directly when it needs one.
 */
export function setupGame({
  deckSize,
  runSeed,
  pairingIndex = 0,
  gameIndex = 0,
  throwinDefenseRanks = true,
  forceRedeal = false,
  firstAttackerOverride = -1,
} = {}) {
  const streams = gameStreamStates(runSeed, pairingIndex, gameIndex);
  return dealState(
    deckSize,
    streams.deal,
    streams.p0,
    streams.p1,
    throwinDefenseRanks,
    forceRedeal,
    firstAttackerOverride,
  );
}

/**
 * The player who may act right now.
 *
 * Derived from the table counts rather than stored: an attack is answered by the
 * defender, and control returns to the attacker only once every card on the
 * table has been beaten.
 */
export function actingPlayer(state) {
  if (state.tableAttackCount === state.tableDefenseCount) {
    return state.attacker;
  }
  return 1 - state.attacker;
}

// --- hand access -------------------------------------------------------------

/** Whether a card is in `player`'s live hand (slots 0..handSizes[player]). */
export function handContains(state, player, card) {
  const size = state.handSizes[player];
  for (let i = 0; i < size; i += 1) {
    if (state.hands[player][i] === card) {
      return true;
    }
  }
  return false;
}

/**
 * Take a card out of a hand, closing the gap.
 *
 * Hands are unpadded arrays, so removal is a splice and the hand shrinks. The
 * Python jitclass instead shifts down and clears its last preallocated slot;
 * both leave every live card in slots `0..size-1`, which is what legality and
 * refill index against.
 */
export function removeFromHand(state, player, card) {
  const hand = state.hands[player];
  const index = hand.indexOf(card);
  if (index === -1) {
    throw new Error(`card ${card} is not in player ${player}'s hand`);
  }
  hand.splice(index, 1);
  state.handSizes[player] -= 1;
  return state;
}

/** Append a card to a hand; mirrors `add_to_hand`. */
export function addToHand(state, player, card) {
  if (state.handSizes[player] >= HAND_CAPACITY) {
    throw new RangeError(`player ${player}'s hand is at capacity ${HAND_CAPACITY}`);
  }
  state.hands[player].push(card);
  state.handSizes[player] += 1;
  return state;
}

function appendAttack(state, card) {
  state.tableAttacks.push(card);
  state.tableAttackCount += 1;
  return state;
}

function appendDefense(state, card) {
  state.tableDefenses.push(card);
  state.tableDefenseCount += 1;
  return state;
}

function appendDiscard(state, card) {
  state.discard.push(card);
  state.discardLen += 1;
  return state;
}

// --- legality ----------------------------------------------------------------

/**
 * Every action available to `player`, in the same order as Python's
 * `legal_actions`.
 *
 * The order is part of the engine contract: policies break ties by position, so
 * a reordered list changes which game was played. Attacks and throws follow hand
 * order, beats follow hand order, TAKE is appended last, and STOP is offered
 * only once every table attack has been answered.
 */
export function legalActions(state, player) {
  if (state.winner !== EMPTY) {
    return [];
  }

  const out = [];
  const size = state.handSizes[player];
  const hand = state.hands[player];

  if (player === state.attacker) {
    if (state.tableAttackCount === 0) {
      for (let i = 0; i < size; i += 1) {
        out.push(packAction(ATTACK, hand[i]));
      }
    } else {
      for (let i = 0; i < size; i += 1) {
        if (throwinLegal(state, hand[i])) {
          out.push(packAction(THROW, hand[i]));
        }
      }
      // Stopping is only offered once every card on the table has been
      // answered; otherwise the defender could skip an unbeaten attack.
      if (state.tableAttackCount === state.tableDefenseCount) {
        out.push(packAction(STOP, 0));
      }
    }
  } else if (state.tableAttackCount > 0) {
    if (state.tableAttackCount > state.tableDefenseCount) {
      const target = state.tableAttacks[state.tableDefenseCount];
      for (let i = 0; i < size; i += 1) {
        if (beats(hand[i], target, state.trump)) {
          out.push(packAction(BEAT, hand[i]));
        }
      }
    }
    // Taking is only offered when there is a card on the table, which is what
    // keeps `legalActions` and `applyAction` in exact agreement.
    out.push(packAction(TAKE, 0));
  }

  return out;
}

/**
 * Whether `card` may be added to the table.
 *
 * The cap counts attack cards only, against `min(defender hand, 6)`; the rank
 * match considers ranks already on the table, including defense cards when the
 * rule switch is on.
 */
export function throwinLegal(state, card) {
  if (state.tableDefenseCount < state.tableAttackCount) {
    return false;
  }

  let limit = state.handSizes[1 - state.attacker];
  if (limit > THROWIN_CAP) {
    limit = THROWIN_CAP;
  }
  if (state.tableAttackCount + 1 > limit) {
    return false;
  }

  const cardRank = rankOf(card);
  for (let i = 0; i < state.tableAttackCount; i += 1) {
    if (rankOf(state.tableAttacks[i]) === cardRank) {
      return true;
    }
  }
  if (state.throwinDefenseRanks) {
    for (let i = 0; i < state.tableDefenseCount; i += 1) {
      if (rankOf(state.tableDefenses[i]) === cardRank) {
        return true;
      }
    }
  }
  return false;
}

// --- applying actions --------------------------------------------------------

/**
 * Apply one action in place. Mirrors `apply_action` and the `_do_*` helpers.
 *
 * The win check lives in the card-leaving helpers, not here, so there is one
 * place it can be wrong. It always fires before any refill.
 */
export function applyAction(state, action) {
  const kind = actionKind(action);
  const card = actionCard(action);

  if (kind === ATTACK) {
    return doAttack(state, card);
  }
  if (kind === THROW) {
    return doThrow(state, card);
  }
  if (kind === STOP) {
    return doStop(state);
  }
  if (kind === BEAT) {
    return doBeat(state, card);
  }
  return doTake(state);
}

function doAttack(state, card) {
  if (!handContains(state, state.attacker, card)) {
    throw new Error(`attack with illegal card ${card}`);
  }
  removeFromHand(state, state.attacker, card);
  appendAttack(state, card);

  // The win check precedes everything else, including the defender's reply.
  if (state.handSizes[state.attacker] === 0) {
    state.winner = state.attacker;
  }
  return state;
}

function doThrow(state, card) {
  if (!handContains(state, state.attacker, card)) {
    throw new Error(`throw with illegal card ${card}`);
  }
  removeFromHand(state, state.attacker, card);
  appendAttack(state, card);

  if (state.handSizes[state.attacker] === 0) {
    state.winner = state.attacker;
  }
  return state;
}

function doBeat(state, card) {
  const defender = 1 - state.attacker;
  if (!handContains(state, defender, card)) {
    throw new Error(`beat with illegal card ${card}`);
  }
  removeFromHand(state, defender, card);
  appendDefense(state, card);

  // A last-card beat ends the game immediately, before the throw-in phase.
  if (state.handSizes[defender] === 0) {
    state.winner = defender;
  }
  return state;
}

function doTake(state) {
  const defender = 1 - state.attacker;
  if (state.tableAttackCount === 0) {
    throw new Error("take is not a legal action with an empty table");
  }

  // Voluntary means a beating card was available and declined. A forced take
  // says nothing about the defender's skill.
  const voluntary = anyLegalBeat(state, defender);

  for (let i = 0; i < state.tableAttackCount; i += 1) {
    addToHand(state, defender, state.tableAttacks[i]);
  }
  for (let i = 0; i < state.tableDefenseCount; i += 1) {
    addToHand(state, defender, state.tableDefenses[i]);
  }
  // Python keeps its preallocated arrays and rewrites from index 0; unpadded
  // arrays must be emptied or a later push would append behind stale cards.
  state.tableAttacks = [];
  state.tableAttackCount = 0;
  state.tableDefenses = [];
  state.tableDefenseCount = 0;
  state.lastTakeVoluntary = voluntary;

  // After a take the roles do NOT swap: the original attacker keeps attacking
  // and the defender, who just picked the cards up, skips the round (podkidnoy).
  return beginNextRound(state, state.attacker);
}

function anyLegalBeat(state, defender) {
  if (state.tableAttackCount <= state.tableDefenseCount) {
    return false;
  }
  const target = state.tableAttacks[state.tableDefenseCount];
  const size = state.handSizes[defender];
  for (let i = 0; i < size; i += 1) {
    if (beats(state.hands[defender][i], target, state.trump)) {
      return true;
    }
  }
  return false;
}

function doStop(state) {
  if (state.tableAttackCount !== state.tableDefenseCount) {
    throw new Error("cannot stop while a card on the table is unbeaten");
  }

  for (let i = 0; i < state.tableAttackCount; i += 1) {
    appendDiscard(state, state.tableAttacks[i]);
  }
  for (let i = 0; i < state.tableDefenseCount; i += 1) {
    appendDiscard(state, state.tableDefenses[i]);
  }
  state.tableAttacks = [];
  state.tableAttackCount = 0;
  state.tableDefenses = [];
  state.tableDefenseCount = 0;

  // Successful defense: the roles swap.
  return beginNextRound(state, 1 - state.attacker);
}

/**
 * Refill in the round's draw order, then hand the turn to `nextAttacker`.
 *
 * The draw order follows the round that just ended, not the next attacker. On a
 * successful defense the roles swap, so drawing "the next attacker first" would
 * reverse the spec's rule.
 */
function beginNextRound(state, nextAttacker) {
  const previousAttacker = state.attacker;
  state.roundIdx += 1;
  refillFor(state, previousAttacker);
  state.attacker = nextAttacker;
  return state;
}

// --- refill ------------------------------------------------------------------

function refillFor(state, firstDrawer) {
  // A finished game is never refilled; otherwise a defender who emptied their
  // hand would be handed fresh cards after winning.
  if (state.winner !== EMPTY) {
    return state;
  }
  refillOne(state, firstDrawer);
  refillOne(state, 1 - firstDrawer);
  return state;
}

function refillOne(state, player) {
  while (state.handSizes[player] < HAND_TARGET && state.deckLen > 0) {
    const card = state.deck[0];
    // The deck is a plain array; drawing from the front is a shift. Python
    // shifts the preallocated buffer down and decrements `deck_len`.
    state.deck.shift();
    state.deckLen -= 1;
    addToHand(state, player, card);
  }
  return state;
}

// --- invariants --------------------------------------------------------------

/**
 * Bitmask of violated invariants; `0` means clean. Same bit order as Python's
 * `INVARIANT_NAMES`.
 */
export function checkInvariants(state) {
  let mask = 0;

  const accounted =
    state.deckLen +
    state.handSizes[0] +
    state.handSizes[1] +
    state.discardLen +
    state.tableAttackCount +
    state.tableDefenseCount;
  if (accounted !== state.initialDeck) {
    mask |= 1 << 0; // card_conservation
  }

  if (hasDuplicate(state)) {
    mask |= 1 << 1; // no_duplicate_card
  }

  if (state.winner !== EMPTY) {
    if (state.handSizes[state.winner] !== 0) {
      mask |= 1 << 2; // winner_has_empty_hand
    }
    if (state.handSizes[1 - state.winner] <= 0) {
      mask |= 1 << 3; // loser_hand_not_empty
    }
  }

  for (const player of [0, 1]) {
    if (state.handSizes[player] > HAND_CAPACITY) {
      mask |= 1 << 4; // hand_within_capacity
    }
  }

  if (state.deckLen > state.deck.length) {
    mask |= 1 << 5; // deck_len_within_array
  }

  if (state.roundIdx > MAX_ROUNDS) {
    mask |= 1 << 6; // round_index_within_cap
  }

  if (state.trump < 0 || state.trump > 3) {
    mask |= 1 << 7; // trump_is_a_suit_index
  }

  if (state.trumpCard >= 0 && state.trumpCard !== state.trump) {
    if (state.trumpCard % NUM_SUITS !== state.trump) {
      mask |= 1 << 8; // trump_card_is_in_play
    }
  }

  return mask;
}

/** Whether any card sits in two places at once. */
function hasDuplicate(state) {
  const seen = new Set();

  function add(card) {
    if (seen.has(card)) {
      return true;
    }
    seen.add(card);
    return false;
  }

  for (let i = 0; i < state.deckLen; i += 1) {
    if (add(state.deck[i])) {
      return true;
    }
  }
  for (const player of [0, 1]) {
    for (let i = 0; i < state.handSizes[player]; i += 1) {
      if (add(state.hands[player][i])) {
        return true;
      }
    }
  }
  for (let i = 0; i < state.discardLen; i += 1) {
    if (add(state.discard[i])) {
      return true;
    }
  }
  for (let i = 0; i < state.tableAttackCount; i += 1) {
    if (add(state.tableAttacks[i])) {
      return true;
    }
  }
  for (let i = 0; i < state.tableDefenseCount; i += 1) {
    if (add(state.tableDefenses[i])) {
      return true;
    }
  }
  return false;
}

/**
 * The canonical JSON state from spec 7.2.1.
 *
 * Variable arrays are truncated to their live counts, research telemetry is
 * excluded, and the three RNG states are decimal strings because they exceed
 * 2**53. Keys are sorted to match `json.dumps(sort_keys=True)`, so the
 * differential can compare serialized strings rather than objects.
 */
export function canonicalState(state) {
  const raw = {
    deckSize: state.deckSize,
    initialDeck: state.initialDeck,
    deck: state.deck.slice(0, state.deckLen),
    deckLen: state.deckLen,
    trump: state.trump,
    trumpCard: state.trumpCard,
    attacker: state.attacker,
    roundIdx: state.roundIdx,
    winner: state.winner,
    redeals: state.redeals,
    hands: state.hands.map((hand, player) =>
      hand.slice(0, state.handSizes[player]),
    ),
    handSizes: state.handSizes.slice(),
    discard: state.discard.slice(0, state.discardLen),
    discardLen: state.discardLen,
    tableAttacks: state.tableAttacks.slice(0, state.tableAttackCount),
    tableAttackCount: state.tableAttackCount,
    tableDefenses: state.tableDefenses.slice(0, state.tableDefenseCount),
    tableDefenseCount: state.tableDefenseCount,
    bothHaveTrumps: state.bothHaveTrumps,
    firstAttackerRandomFallback: state.firstAttackerRandomFallback,
    flagRedealsExceeded: state.flagRedealsExceeded,
    lastTakeVoluntary: state.lastTakeVoluntary,
    throwinDefenseRanks: state.throwinDefenseRanks,
    rngState: state.rngState.toString(),
    rngP0: state.rngP0.toString(),
    rngP1: state.rngP1.toString(),
  };

  // The fixture is emitted with json.dumps(sort_keys=True), and the differential
  // compares serialized strings. Sorting here makes key order part of the
  // contract instead of an accident of the literal above.
  return Object.fromEntries(
    Object.entries(raw).sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0)),
  );
}

/** Rebuild a live state from its canonical JSON form. */
export function fromCanonicalState(obj) {
  return {
    deckSize: obj.deckSize,
    initialDeck: obj.initialDeck,
    deck: obj.deck.slice(),
    deckLen: obj.deckLen,
    trump: obj.trump,
    trumpCard: obj.trumpCard,
    attacker: obj.attacker,
    roundIdx: obj.roundIdx,
    winner: obj.winner,
    redeals: obj.redeals,
    hands: obj.hands.map((hand) => hand.slice()),
    handSizes: obj.handSizes.slice(),
    discard: obj.discard.slice(),
    discardLen: obj.discardLen,
    tableAttacks: obj.tableAttacks.slice(),
    tableAttackCount: obj.tableAttackCount,
    tableDefenses: obj.tableDefenses.slice(),
    tableDefenseCount: obj.tableDefenseCount,
    bothHaveTrumps: obj.bothHaveTrumps,
    firstAttackerRandomFallback: obj.firstAttackerRandomFallback,
    flagRedealsExceeded: obj.flagRedealsExceeded,
    lastTakeVoluntary: obj.lastTakeVoluntary,
    throwinDefenseRanks: obj.throwinDefenseRanks,
    rngState: BigInt(obj.rngState),
    rngP0: BigInt(obj.rngP0),
    rngP1: BigInt(obj.rngP1),
  };
}
