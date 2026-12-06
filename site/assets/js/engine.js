/**
 * The browser's game loop and per-player view.
 *
 * `playGame` mirrors `engine._play_one`: one action per iteration, the round cap
 * checked only at a round start, and a hard action ceiling as the last line of
 * defence. A game stopped by either bound ends with `winner === EMPTY` (-1),
 * the engine's "no winner" sentinel; neither is an exception. That is what lets
 * a million-game Python run (and this one) finish with a flagged anomaly instead
 * of aborting on the one pathological game.
 *
 * The production round cap is unreachable with the basic policies: every round
 * opens with the attacker playing at least one card and refill draws only from a
 * finite deck, so the round count is bounded by the deck. Measured over 240,000
 * RANDOM/GREEDY games the maximum was 88 rounds against a 10,000 cap. The
 * `roundCap` option exists for the same reason `setupGame` has `forceRedeal` and
 * `firstAttackerOverride`: a test hook, never set by production, so the capped
 * branch is pinned by a golden case instead of being permanently dead code.
 */

import {
  EMPTY,
  MAX_ROUNDS,
  actingPlayer,
  applyAction,
  legalActions,
  setupGame,
} from "./rules.js";
import { policyGreedy, policyRandom } from "./policies/basic.js";
import { policyConservative } from "./policies/conservative.js";
import { INFO_SUITS, policySearch } from "./policies/search.js";

/** Strategy ids are pinned by the Python registry and must never be renumbered. */
export const STRATEGY_RANDOM = 2;
export const STRATEGY_GREEDY = 3;
export const STRATEGY_CONSERVATIVE = 4;
export const STRATEGY_SEARCH_UNIFORM = 5;
export const STRATEGY_SEARCH_INFORMED = 6;
export const STRATEGY_SUITS = 10;

/** Mirrors `engine.MAX_ACTIONS_PER_GAME`; 4 * 10000 + 64 = 40064. */
export const MAX_ACTIONS_PER_GAME = 4 * MAX_ROUNDS + 64;

/**
 * The action `strategyId` takes in `state` as `player`, as a packed integer.
 *
 * One dispatch point, like `engine.choose_action`. `infoMode` is accepted to
 * keep the signature uniform with the Python registry; the basic policies are
 * information-free and ignore it.
 */
export function chooseAction(state, player, strategyId, infoMode) {
  if (strategyId === STRATEGY_RANDOM) {
    return policyRandom(state, player);
  }
  if (strategyId === STRATEGY_GREEDY) {
    return policyGreedy(state, player);
  }
  if (strategyId === STRATEGY_CONSERVATIVE) {
    return policyConservative(state, player);
  }
  if (strategyId === STRATEGY_SEARCH_UNIFORM || strategyId === STRATEGY_SEARCH_INFORMED) {
    // The two arms are one function; `infoMode` is what tells them apart.
    return policySearch(state, player, infoMode);
  }
  if (strategyId === STRATEGY_SUITS) {
    // SUITS is pinned to its information mode here rather than trusting the
    // caller's `infoMode`: the mode IS the strategy, unlike the two arms above.
    return policySearch(state, player, INFO_SUITS);
  }
  throw new RangeError(`strategy ${strategyId} has no browser policy (info ${infoMode})`);
}

/**
 * Play one complete game from its deal coordinates.
 *
 * Returns every packed action, the winner (-1 when capped or the action ceiling
 * fired), and the live final state. The state is returned rather than a
 * serialized copy because the golden fixture compares `handSizes` only, and the
 * session layer wants the live object.
 *
 * @param {object} options
 * @param {number} options.deckSize 36 or 52
 * @param {number} options.strategyP0 strategy id for seat 0
 * @param {number} options.strategyP1 strategy id for seat 1
 * @param {number} options.infoP0 information mode for seat 0
 * @param {number} options.infoP1 information mode for seat 1
 * @param {number} options.runSeed block seed
 * @param {number} [options.pairingIndex=0]
 * @param {number} [options.gameIndex=0]
 * @param {number} [options.roundCap=MAX_ROUNDS] test-only cap override
 */
export function playGame({
  deckSize,
  strategyP0,
  strategyP1,
  infoP0,
  infoP1,
  runSeed,
  pairingIndex = 0,
  gameIndex = 0,
  roundCap = MAX_ROUNDS,
}) {
  const state = setupGame({ deckSize, runSeed, pairingIndex, gameIndex });
  const actions = [];

  while (state.winner === EMPTY) {
    if (actions.length >= MAX_ACTIONS_PER_GAME) {
      break;
    }
    const player = actingPlayer(state);
    // The cap is a round-start condition, exactly as in `_play_one`: an action
    // mid-round is always allowed to finish.
    if (
      player === state.attacker &&
      state.tableAttackCount === 0 &&
      state.roundIdx >= roundCap
    ) {
      break;
    }
    const strategy = player === 0 ? strategyP0 : strategyP1;
    const info = player === 0 ? infoP0 : infoP1;
    const action = chooseAction(state, player, strategy, info);
    actions.push(action);
    applyAction(state, action);
  }

  return { actions, winner: state.winner, state };
}

/**
 * What `player` may see. Never leaks the opponent's hand or the draw order.
 *
 * `legal` is empty unless it is `player`'s turn: legality is a property of the
 * acting player, and offering the attacker's throws to a defender would let the
 * UI mark cards that cannot be played. `opponentHand` appears only after the
 * game ends, which is the reveal the result screen renders.
 *
 * @param {object} state live engine state
 * @param {0|1} player seat the view is for
 */
export function viewFor(state, player) {
  const currentPlayer = actingPlayer(state);
  const canAct = state.winner === EMPTY && currentPlayer === player;

  const view = {
    deckSize: state.deckSize,
    initialDeck: state.initialDeck,
    deckLen: state.deckLen,
    trump: state.trump,
    trumpCard: state.trumpCard,
    attacker: state.attacker,
    roundIdx: state.roundIdx,
    bothHaveTrumps: state.bothHaveTrumps,
    firstAttackerRandomFallback: state.firstAttackerRandomFallback,
    winner: state.winner,
    redeals: state.redeals,
    discard: state.discard.slice(0, state.discardLen),
    table: {
      attacks: state.tableAttacks.slice(0, state.tableAttackCount),
      defenses: state.tableDefenses.slice(0, state.tableDefenseCount),
    },
    hand: state.hands[player].slice(0, state.handSizes[player]),
    opponentHandSize: state.handSizes[1 - player],
    legal: canAct ? legalActions(state, player) : [],
    currentPlayer,
    canAct,
  };

  if (state.winner !== EMPTY) {
    view.opponentHand = state.hands[1 - player].slice(0, state.handSizes[1 - player]);
  }

  return view;
}
