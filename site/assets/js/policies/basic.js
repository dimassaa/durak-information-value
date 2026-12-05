/**
 * The information-free browser policies: RANDOM and GREEDY.
 *
 * A direct port of `policy_random` and `policy_greedy` from
 * `durak/strategies/policies.py`. Both enumerate the rules' own legal actions
 * and pick from that list, so a policy cannot return an illegal move: legality
 * stays structural in `rules.js` rather than being re-derived here.
 *
 * Ties are broken by position in the legal list, which follows hand order. That
 * is the same tie-break the Python engine uses, and it is what makes the golden
 * games reproducible action for action.
 *
 * Only RANDOM consumes randomness. It draws from the acting player's own stream
 * (`rngP0` / `rngP1`) and advances it in the state, because a policy returns
 * only its action and has no other channel to report the consumed stream.
 */

import { beats, rankOf } from "../cards.js";
import { nextBelow } from "../rng.js";
import {
  ATTACK,
  BEAT,
  STOP,
  TAKE,
  THROW,
  actionKind,
  legalActions,
  packAction,
} from "../rules.js";

// "No card of this preference class exists". Larger than any real card id, so a
// comparison against it never matches one.
const NO_CARD = 1 << 20;

/** The lowest non-trump card in `player`'s hand, else the lowest trump. */
function preferredAttackCard(state, player) {
  let bestNonTrump = NO_CARD;
  let bestTrump = NO_CARD;
  const size = state.handSizes[player];

  for (let i = 0; i < size; i += 1) {
    const card = state.hands[player][i];
    if (card % 4 === state.trump) {
      if (bestTrump === NO_CARD || rankOf(card) < rankOf(bestTrump)) {
        bestTrump = card;
      }
    } else if (bestNonTrump === NO_CARD || rankOf(card) < rankOf(bestNonTrump)) {
      bestNonTrump = card;
    }
  }

  return bestNonTrump !== NO_CARD ? bestNonTrump : bestTrump;
}

/** The best rank-matching card in hand, or NO_CARD when none may be thrown. */
function preferredThrowin(state, player) {
  let bestNonTrump = NO_CARD;
  let bestTrump = NO_CARD;
  const size = state.handSizes[player];

  for (let i = 0; i < size; i += 1) {
    const card = state.hands[player][i];
    if (!rankOnTable(state, card)) {
      continue;
    }
    if (card % 4 === state.trump) {
      if (bestTrump === NO_CARD || rankOf(card) < rankOf(bestTrump)) {
        bestTrump = card;
      }
    } else if (bestNonTrump === NO_CARD || rankOf(card) < rankOf(bestNonTrump)) {
      bestNonTrump = card;
    }
  }

  return bestNonTrump !== NO_CARD ? bestNonTrump : bestTrump;
}

/** Whether `card`'s rank already appears among the table's attack or defense cards. */
function rankOnTable(state, card) {
  const targetRank = rankOf(card);
  for (let i = 0; i < state.tableAttackCount; i += 1) {
    if (rankOf(state.tableAttacks[i]) === targetRank) {
      return true;
    }
  }
  if (state.throwinDefenseRanks) {
    for (let i = 0; i < state.tableDefenseCount; i += 1) {
      if (rankOf(state.tableDefenses[i]) === targetRank) {
        return true;
      }
    }
  }
  return false;
}

/** The lowest card in `player`'s hand that beats `target`, or NO_CARD. */
function lowestBeater(state, player, target) {
  let best = NO_CARD;
  const size = state.handSizes[player];

  for (let i = 0; i < size; i += 1) {
    const card = state.hands[player][i];
    if (beats(card, target, state.trump)) {
      if (best === NO_CARD || rankOf(card) < rankOf(best)) {
        best = card;
      }
    }
  }
  return best;
}

/** The first legal action of `kind` in the rules' own order, else -1. */
function firstLegal(state, player, kind) {
  const actions = legalActions(state, player);
  for (const action of actions) {
    if (actionKind(action) === kind) {
      return action;
    }
  }
  return -1;
}

/** The first legal action of any kind, else -1. */
function anyLegal(state, player) {
  const actions = legalActions(state, player);
  return actions.length === 0 ? -1 : actions[0];
}

/** `preferred` if the rules list it, else the first legal action of `kind`. */
function preferredOrFallback(state, player, preferred, kind) {
  if (preferred >= 0 && isLegal(state, player, preferred)) {
    return preferred;
  }
  return firstLegal(state, player, kind);
}

/** Whether `action` appears in the acting player's legal list. */
function isLegal(state, player, action) {
  const actions = legalActions(state, player);
  for (const offered of actions) {
    if (offered === action) {
      return true;
    }
  }
  return false;
}

/**
 * Uniform over the legal actions, advancing the acting player's own stream.
 *
 * The exact property this policy exists for is `RANDOM vs RANDOM = 0.5`, which
 * fails for any reason other than a genuine bias. Drawing from a shared stream,
 * or letting the tie-break favour a seat, would break it; so the draw reads and
 * writes only `rngP0` or `rngP1`.
 */
export function policyRandom(state, player) {
  const actions = legalActions(state, player);
  if (actions.length === 0) {
    throw new Error("no legal actions available");
  }

  const stream = player === 0 ? state.rngP0 : state.rngP1;
  const draw = nextBelow(stream, actions.length);
  if (player === 0) {
    state.rngP0 = draw.state;
  } else {
    state.rngP1 = draw.state;
  }
  return actions[draw.value];
}

/**
 * The plan's strong, simple, information-free reference (spec 5.5).
 *
 * Beats with the lowest beater and never declines a beat; attacks with the
 * lowest non-trump, falling back to the lowest trump; throws a rank match while
 * the limit allows, otherwise stops. It never touches an RNG stream, so two
 * seeds that differ only in a GREEDY decision reproduce the same game.
 */
export function policyGreedy(state, player) {
  let action;

  if (player !== state.attacker) {
    if (state.tableAttackCount > state.tableDefenseCount) {
      const target = state.tableAttacks[state.tableDefenseCount];
      const beater = lowestBeater(state, player, target);
      if (beater !== NO_CARD) {
        action = preferredOrFallback(state, player, packAction(BEAT, beater), BEAT);
        if (action >= 0) {
          return action;
        }
      }
    }
    action = preferredOrFallback(state, player, packAction(TAKE, 0), TAKE);
    return action >= 0 ? action : anyLegal(state, player);
  }

  if (state.tableAttackCount === 0) {
    action = preferredOrFallback(
      state,
      player,
      packAction(ATTACK, preferredAttackCard(state, player)),
      ATTACK,
    );
  } else {
    const throwin = preferredThrowin(state, player);
    action = throwin === NO_CARD
      ? -1
      : preferredOrFallback(state, player, packAction(THROW, throwin), THROW);
    if (action < 0) {
      action = preferredOrFallback(state, player, packAction(STOP, 0), STOP);
    }
  }

  return action >= 0 ? action : anyLegal(state, player);
}
