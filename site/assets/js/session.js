/**
 * The browser session: one live game, a human in seat 0, a model in seat 1.
 *
 * The session owns the only live state. The model never receives it: it gets a
 * `structuredClone` and returns a packed action plus its post-decision RNG
 * streams, which the session adopts before applying. That adoption is what
 * keeps RANDOM's stream from repeating: the policy advanced the streams on a
 * clone, and the next decision must start where that one stopped.
 */

import { MAX_ACTIONS_PER_GAME, viewFor } from "./engine.js";
import {
  EMPTY,
  MAX_ROUNDS,
  actingPlayer,
  applyAction,
  legalActions,
  setupGame,
  unpackAction,
} from "./rules.js";
import { infoModeFor } from "./strategy-map.js";

/** A packed action is an integer; the negative sentinels are never legal. */
function assertActionNumber(action) {
  if (!Number.isInteger(action)) {
    throw new TypeError(`action must be a packed integer, got ${action}`);
  }
}

/** The event shape both seats use, so the UI can render one journal. */
function eventFor(actor, action) {
  const { kind, card } = unpackAction(action);
  return { actor, action, kind, card };
}

/**
 * Create a session for one game.
 *
 * @param {object} options
 * @param {36|52} [options.deckSize=36]
 * @param {number} options.opponentId strategy id for the model seat
 * @param {number} options.seed block seed; also the deal seed
 * @param {(stateClone: object, player: 0|1, strategyId: number, infoMode: number)
 *   => Promise<{action: number, rngP0: string|number|bigint, rngP1: string|number|bigint}>} options.decide
 * @param {-1|0|1} [options.firstAttackerOverride=-1] test hook only; -1 lets
 *   the deal pick the opener, 0/1 force that seat
 * @returns {{
 *   start: () => Promise<{events: object[], view: object, over: boolean}>,
 *   humanMove: (action: number) => Promise<{events: object[], view: object, over: boolean}>,
 *   view: () => object,
 *   result: () => object,
 * }}
 */
export function createSession({
  deckSize = 36,
  opponentId,
  seed,
  decide,
  firstAttackerOverride = -1,
} = {}) {
  if (typeof decide !== "function") {
    throw new TypeError("decide must be a function");
  }
  // A loud strategy error here is better than discovering it mid-loop.
  const infoMode = infoModeFor(opponentId);

  const state = setupGame({
    deckSize,
    runSeed: seed,
    firstAttackerOverride,
  });

  let actionsTaken = 0;

  /** Mirror the engine loop's hard action and round ceilings; fail loudly here. */
  function assertWithinLimits() {
    actionsTaken += 1;
    if (actionsTaken > MAX_ACTIONS_PER_GAME) {
      throw new Error(
        `game exceeded ${MAX_ACTIONS_PER_GAME} actions; refusing to loop`,
      );
    }
    if (state.roundIdx > MAX_ROUNDS) {
      throw new Error(`game exceeded ${MAX_ROUNDS} rounds; refusing to loop`);
    }
  }

  /** Apply the model's decision after adopting its RNG streams. */
  async function playModelTurn(events) {
    const decision = await decide(structuredClone(state), 1, opponentId, infoMode);

    // Adopt before validating: the response's streams are the worker's state
    // after choosing, and they must stick even if the action is then rejected.
    state.rngP0 = BigInt(decision.rngP0);
    state.rngP1 = BigInt(decision.rngP1);

    if (!legalActions(state, 1).includes(decision.action)) {
      throw new Error(`model chose illegal action ${decision.action}`);
    }
    applyAction(state, decision.action);
    assertWithinLimits();
    events.push(eventFor(1, decision.action));
  }

  /**
   * Run model turns until the human is on move or the game ends.
   *
   * `start()` deliberately does not require the human to move first: when the
   * first-attacker rule seats P1 at the opening, the model must be allowed to
   * take that move.
   */
  async function runModelLoop() {
    const events = [];
    while (state.winner === EMPTY && actingPlayer(state) === 1) {
      // eslint-disable-next-line no-await-in-loop -- decisions are sequential
      await playModelTurn(events);
    }
    return { events, view: viewFor(state, 0), over: state.winner !== EMPTY };
  }

  return {
    async start() {
      if (state.winner !== EMPTY) {
        throw new Error("the game is over");
      }
      return runModelLoop();
    },

    async humanMove(action) {
      if (state.winner !== EMPTY) {
        throw new Error("the game is over");
      }
      if (actingPlayer(state) !== 0) {
        throw new Error("not your turn");
      }
      assertActionNumber(action);
      if (!legalActions(state, 0).includes(action)) {
        throw new Error(`illegal action ${action}`);
      }

      applyAction(state, action);
      assertWithinLimits();
      const events = [eventFor(0, action)];
      const model = await runModelLoop();
      return { events: [...events, ...model.events], view: model.view, over: model.over };
    },

    view() {
      return viewFor(state, 0);
    },

    result() {
      if (state.winner === EMPTY) {
        throw new Error("the game is not over");
      }
      return {
        winner: state.winner,
        yourHand: state.hands[0].slice(0, state.handSizes[0]),
        opponentHand: state.hands[1].slice(0, state.handSizes[1]),
        seed,
        opponentId,
        deckSize,
      };
    },
  };
}
