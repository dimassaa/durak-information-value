/**
 * `CONSERVATIVE`: hand rules over the particle filter's aggregate counts.
 *
 * A direct port of `durak/strategies/conservative.py`. The policy is deliberately
 * rule-based: it never scores a leaf or enumerates replies. Python computes the
 * opponent's expected trumps and high cards at the top of every defensive
 * decision and then never reads the result, so the browser omits that pure
 * computation; the action is identical either way. The estimate helper is
 * exported for the parity test that pins the corrected, card-indexed marginal
 * read.
 *
 * The RNG stream is read but never written back, exactly as in Python: the
 * filter's private draw must not consume the game's randomness.
 */

import { rankOf, suitOf } from "../cards.js";
import {
  BEAT,
  EMPTY,
  STOP,
  TAKE,
  THROW,
  actionCard,
  actionKind,
  legalActions,
  packAction,
} from "../rules.js";
import {
  marginalsAndEntropy,
  priorParticles,
  unseenCards,
} from "./particle.js";

// The numbers the policy is built on. Each is a decision, not a tuning knob.
//
// TRUMP_RESERVE_FLOOR: trumps beyond the one being spent that must remain for a
//   trump to count as reserve.
// CHEAP_TAKE_CARDS: cards at stake at or below which a take is cheaper than the
//   trump it would cost to defend.
// HIGH_CARD_RANK_FLOOR: the rank offset at which a non-trump stops being cheap
//   and is held for later.
export const TRUMP_RESERVE_FLOOR = 2;
export const CHEAP_TAKE_CARDS = 2;
export const HIGH_CARD_RANK_FLOOR = 7;

/** (trumps, high non-trumps) in a hand prefix. */
function counts(hand, size, trump) {
  let trumps = 0;
  let high = 0;
  for (let i = 0; i < size; i += 1) {
    const card = hand[i];
    if (suitOf(card) === trump) {
      trumps += 1;
    } else if (rankOf(card) >= HIGH_CARD_RANK_FLOOR) {
      high += 1;
    }
  }
  return { trumps, high };
}

/**
 * Expected (trumps, high cards) in the opponent's hand, from the marginal.
 *
 * Mirrors `_estimated_opponent_resources`. The marginal is card-indexed, so the
 * loop reads `marginals[unseen[i]]`; reading `marginals[i]` would pair a card id
 * with another card's probability whenever `unseen[i] !== i`. The result does
 * not change `policyConservative`'s action; it exists so the corrected read is
 * tested rather than assumed.
 *
 * @param {object} state live engine state
 * @param {0|1} player seat doing the inferring
 * @param {number} k particle count
 * @param {bigint} rngState the player's stream position
 * @returns {{trumps: number, high: number}}
 */
export function estimatedOpponentResources(state, player, k, rngState) {
  const opponent = 1 - player;
  const { particles } = priorParticles(state, opponent, k, rngState);
  const unseen = unseenCards(state, opponent);
  const { marginals } = marginalsAndEntropy(
    particles,
    unseen,
    state.initialDeck,
  );

  let trumps = 0;
  let high = 0;
  for (const card of unseen) {
    const p = marginals[card];
    if (p <= 0) {
      continue;
    }
    if (suitOf(card) === state.trump) {
      trumps += p;
    } else if (rankOf(card) >= HIGH_CARD_RANK_FLOOR) {
      high += p;
    }
  }
  return { trumps, high };
}

/** Defend by spending nothing needed later; attack only with cards worth throwing. */
export function policyConservative(state, player) {
  if (state.winner !== EMPTY) {
    return -1;
  }

  const options = legalActions(state, player);
  if (options.length === 0) {
    return -1;
  }

  const trump = state.trump;
  const mySize = state.handSizes[player];
  const { trumps: myTrumps, high: myHigh } = counts(
    state.hands[player],
    mySize,
    trump,
  );
  const attacking = state.attacker === player;

  // --- defending -------------------------------------------------------------
  if (!attacking) {
    const cardsAtStake =
      state.tableAttackCount - state.tableDefenseCount;
    const cheapTake = cardsAtStake <= CHEAP_TAKE_CARDS;

    for (const action of options) {
      if (actionKind(action) !== BEAT) {
        continue;
      }
      const card = actionCard(action);

      if (suitOf(card) === trump) {
        // A trump defends one trick. Worth it only if the reserve is already
        // thin, or the take is expensive enough to matter more than the trump.
        if (myTrumps - 1 >= TRUMP_RESERVE_FLOOR && cheapTake) {
          continue;
        }
        return action;
      }

      // A cheap non-trump is always worth playing: no reserve is spent and the
      // card leaves play. A high card is held while the reserve is thin.
      if (
        rankOf(card) >= HIGH_CARD_RANK_FLOOR &&
        myHigh <= 1 &&
        cheapTake
      ) {
        continue;
      }
      return action;
    }

    return packAction(TAKE, 0);
  }

  // --- attacking -------------------------------------------------------------
  let best = -1;
  for (const action of options) {
    const kind = actionKind(action);
    if (kind === STOP || kind === TAKE) {
      continue;
    }

    const card = actionCard(action);

    if (kind === THROW) {
      // Never a trump, and never a rank the defender could not match cheaply.
      if (suitOf(card) === trump) {
        continue;
      }
      const targetRank = rankOf(
        state.tableAttacks[state.tableAttackCount - 1],
      );
      if (rankOf(card) !== targetRank) {
        continue;
      }
      return action;
    }

    // Opening attack: the lowest card that is not a trump. Attacking with a
    // trump invites a beat for nothing.
    if (suitOf(card) !== trump) {
      best = action;
      break;
    }
  }

  if (best >= 0) {
    return best;
  }

  // Nothing the rules want to attack with: fall back to the cheapest legal
  // action, matching Python's STOP-then-first-option order.
  for (const action of options) {
    if (actionKind(action) === STOP) {
      return action;
    }
  }
  return options[0];
}
