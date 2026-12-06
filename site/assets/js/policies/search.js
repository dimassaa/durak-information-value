/**
 * Expectimax over particle hypotheses: the informed strategy's decision rule.
 *
 * A direct port of `durak/search.py` plus the three hand sources in
 * `durak/strategies/search_policy.py`. Depth is a parameter, not a hard-coded
 * pair of bodies: the leaf scores any ply count and `pliesAfter` enumerates any
 * ply count, so the walk is one iterative implementation.
 *
 * The modelling choices are load-bearing
 * --------------------------------------
 * * The opponent's replies are AVERAGED, not maximised. Every legal reply is
 *   enumerated and the leaf values averaged. Maximisation would model an
 *   opponent stronger than any policy in this study.
 * * The acting player's own next move is MAXIMISED. Averaging there would model
 *   the player choosing at random.
 * * Parity carries the distinction: an even ply index is the acting player's and
 *   is maximised, an odd one is the opponent's and is averaged.
 * * A line stops when the rules stop it. A ply that empties a hand ends the game
 *   and a ply that ends the round ends the sequence, so the leaf scores the
 *   plies that actually happened rather than padding to `depth`.
 *
 * DECK HYPOTHESES ARE THE COMPACT PILE
 * -----------------------------------
 * `deckHypotheses` returns, for each particle, the unseen cards that particle's
 * hand does not claim, in one shared shuffled order: width
 * `unseen.length - handSize`, with the next card LAST. The Python defect this
 * mirrors the fix for padded each row back to `unseen.length`; the leaf reads an
 * array's length as the pile length, so the padding was consumed as card id 0 on
 * every refill. Do not pad, do not widen, do not reverse.
 *
 * Determinism
 * -----------
 * Ties go to the earlier action in `legalActions` order: the scan uses a strict
 * `>`, so the first candidate reaching the maximum is kept.
 *
 * Two particles enter by substitution, not by weighting: the opponent's replies
 * are enumerated against one particle's cards at a time, so the branching factor
 * itself changes with the belief.
 */

import { nextBelow } from "../rng.js";
import {
  EMPTY,
  actionCard,
  actionKind,
  legalActions,
} from "../rules.js";
import { leafProfileAfterN, pliesAfter } from "./leaf.js";
import { priorParticles, suitParticles, unseenCards } from "./particle.js";

/** Particles drawn per decision when the hand is not known. */
export const PARTICLE_COUNT = 100;

/** The one depth both arms search to. A research parameter, not a knob. */
export const SEARCH_DEPTH = 2;

/** The five evaluation weights, in `evaluation.EVAL_WEIGHTS` order. */
export const WEIGHTS = [3.0, 2.0, 0.5, 0.3, 0.5];

/**
 * Replies enumerated per particle before the search refuses.
 *
 * Exceeding the cap RAISES rather than truncating: a truncated enumeration makes
 * the opponent look weaker than the rules allow.
 */
export const RESPONSE_CAP = 64;

/** Pinned spellings of the three information modes, matching `InfoMode`. */
export const INFO_PARTICLES = 1;
export const INFO_TRUTH = 2;
export const INFO_SUITS = 3;

/** The opponent's real hand as a single, sorted particle. */
export function truthParticles(state, opponent) {
  const width = state.handSizes[opponent];
  const row = state.hands[opponent].slice(0, width);
  // The filter's particles are sorted, so a mixed representation would make the
  // two arms' inputs differ for a reason unrelated to information.
  row.sort((left, right) => left - right);
  return [row];
}

/**
 * One draw-order hypothesis per particle, derived from a SHARED shuffle.
 *
 * A particle is a joint hypothesis: its cards are the opponent's hand and the
 * unclaimed unseen cards, in this shared order, are the draw pile. One
 * permutation is drawn per decision and each particle keeps its share in the
 * same relative order, so the two arms differ in the HAND and in nothing else.
 *
 * @param {object} state live engine state, read-only
 * @param {number[][]} particles hypothesis rows, all the same width
 * @param {0|1} observer seat doing the inferring
 * @param {bigint} rngState the observer's stream before the shuffle
 * @returns {{decks: number[][], rngState: bigint}} compact piles, next card LAST
 */
export function deckHypotheses(state, particles, observer, rngState) {
  if (particles.length === 0) {
    throw new RangeError("deckHypotheses needs at least one particle");
  }

  const width = particles[0].length;
  for (const row of particles) {
    if (row.length !== width) {
      throw new RangeError("deckHypotheses needs rows of one width");
    }
  }

  const unseen = unseenCards(state, 1 - observer);
  const nUnseen = unseen.length;
  if (width > nUnseen) {
    throw new RangeError(
      `a particle claims ${width} cards but only ${nUnseen} are unseen`,
    );
  }

  const order = unseen.slice();
  let stream = BigInt(rngState);
  // Fisher-Yates on the shared order. One shuffle per decision rather than per
  // particle, which is the difference between one O(n) pass and k of them.
  for (let i = nUnseen - 1; i > 0; i -= 1) {
    const draw = nextBelow(stream, i + 1);
    stream = draw.state;
    const held = order[i];
    order[i] = order[draw.value];
    order[draw.value] = held;
  }

  const decks = [];
  for (const row of particles) {
    const claimed = new Set(row);
    const deck = [];
    for (const card of order) {
      if (!claimed.has(card)) {
        deck.push(card);
      }
    }
    // The width is the pile. No padding: the leaf uses an array's length as the
    // pile length, and a padded row would read zeros as real cards on refill.
    if (deck.length !== nUnseen - width) {
      throw new Error("a deck hypothesis is not the compact pile");
    }
    decks.push(deck);
  }

  return { decks, rngState: stream };
}

/** Fold one child value into a level's accumulator. */
function fold(acc, level, isMax, value) {
  if (isMax) {
    if (value > acc[level]) {
      acc[level] = value;
    }
  } else {
    acc[level] += value;
  }
}

/**
 * The value of the line `nplies` plies in, choosing `depth` further plies.
 *
 * An explicit-stack depth-first walk: `depth` counts the plies still to be
 * CHOSEN, so the leaf scores `nplies + depth` plies in total. Level-indexed
 * bookkeeping keeps live frames from sharing storage.
 */
function lineValue(
  state,
  player,
  nplies,
  plyKinds,
  plyCards,
  depth,
  handP,
  handO,
  hypoDeck,
  weights,
  optKinds,
  optCards,
) {
  if (depth <= 0) {
    return leafProfileAfterN(
      state,
      player,
      nplies,
      plyKinds,
      plyCards,
      handP,
      handO,
      hypoDeck,
      weights,
    );
  }

  const top = nplies + depth - 1;
  const cursor = new Array(top + 1).fill(0);
  const count = new Array(top + 1).fill(0);
  const acc = new Array(top + 1).fill(0);

  let level = nplies;
  let isMax = level % 2 === 0;
  const first = pliesAfter(
    state,
    player,
    nplies,
    plyKinds,
    plyCards,
    handP,
    handO,
    hypoDeck,
    optKinds[level],
    optCards[level],
  );
  if (first > RESPONSE_CAP) {
    throw new Error(
      `a player had more than ${RESPONSE_CAP} legal moves at ply ${nplies}; ` +
        "raise RESPONSE_CAP. Truncating would make that player look weaker than " +
        "the rules allow.",
    );
  }
  if (first === 0) {
    return leafProfileAfterN(
      state,
      player,
      nplies,
      plyKinds,
      plyCards,
      handP,
      handO,
      hypoDeck,
      weights,
    );
  }
  count[level] = first;
  acc[level] = isMax ? -1e308 : 0.0;

  for (;;) {
    const c = cursor[level];
    if (c >= count[level]) {
      // Exhausted: fold this level and hand the value to the parent.
      const value = isMax ? acc[level] : acc[level] / count[level];
      level -= 1;
      if (level < nplies) {
        return value;
      }
      isMax = level % 2 === 0;
      fold(acc, level, isMax, value);
      cursor[level] += 1;
      continue;
    }

    plyKinds[level] = optKinds[level][c];
    plyCards[level] = optCards[level][c];

    if (level === top) {
      const value = leafProfileAfterN(
        state,
        player,
        level + 1,
        plyKinds,
        plyCards,
        handP,
        handO,
        hypoDeck,
        weights,
      );
      fold(acc, level, isMax, value);
      cursor[level] += 1;
      continue;
    }

    const below = pliesAfter(
      state,
      player,
      level + 1,
      plyKinds,
      plyCards,
      handP,
      handO,
      hypoDeck,
      optKinds[level + 1],
      optCards[level + 1],
    );
    if (below > RESPONSE_CAP) {
      throw new Error(
        `a player had more than ${RESPONSE_CAP} legal moves at ply ${level + 1}; ` +
          "raise RESPONSE_CAP.",
      );
    }
    if (below === 0) {
      // The rules ended the line here. Score what happened; do not pad to depth.
      const value = leafProfileAfterN(
        state,
        player,
        level + 1,
        plyKinds,
        plyCards,
        handP,
        handO,
        hypoDeck,
        weights,
      );
      fold(acc, level, isMax, value);
      cursor[level] += 1;
      continue;
    }

    level += 1;
    isMax = level % 2 === 0;
    count[level] = below;
    cursor[level] = 0;
    acc[level] = isMax ? -1e308 : 0.0;
  }
}

/**
 * The expected leaf score of playing `action`, averaged over replies and
 * particles.
 *
 * The reply list is recomputed inside each particle's hypothesis rather than
 * once against the real hand. Enumerating once would hand the informed arm the
 * opponent's actual cards for free.
 */
function actionValue(state, action, player, particles, hypoDecks, weights, depth) {
  const kind = actionKind(action);
  const card = actionCard(action);

  const k = particles.length;
  let total = 0.0;
  let counted = 0;

  // One set of buffers per search, not per call: the enumerations write into
  // them and return a count, and allocating in the innermost loop would
  // dominate the cost.
  const plyKinds = new Array(depth + 2).fill(0);
  const plyCards = new Array(depth + 2).fill(0);
  const rowsKinds = Array.from({ length: depth + 2 }, () =>
    new Array(RESPONSE_CAP + 2).fill(0),
  );
  const rowsCards = Array.from({ length: depth + 2 }, () =>
    new Array(RESPONSE_CAP + 2).fill(0),
  );
  const handP = state.hands[player].slice(0, state.handSizes[player]);

  for (let i = 0; i < k; i += 1) {
    plyKinds[0] = kind;
    plyCards[0] = card;
    total += lineValue(
      state,
      player,
      1,
      plyKinds,
      plyCards,
      depth,
      handP,
      particles[i],
      hypoDecks[i],
      weights,
      rowsKinds,
      rowsCards,
    );
    counted += 1;
  }

  if (counted === 0) {
    return 0.0;
  }
  return total / counted;
}

/**
 * The action `player` should take as a packed integer, or -1 if none is legal.
 *
 * Reads `state`, `particles` and `hypoDecks` and writes nothing: no working
 * buffer, no derived state. A search that applied its move to the caller's
 * state would make every recorded game depend on whether the search ran.
 *
 * @param {object} state live engine state, read-only
 * @param {0|1} player acting seat
 * @param {number[][]} particles opponent-hand hypotheses
 * @param {number[][]} hypoDecks matching compact draw piles, next card LAST
 * @param {number[]} weights five evaluation weights
 * @param {number} depth plies still to be chosen
 * @returns {number} packed action, or -1
 */
export function expectimax(state, player, particles, hypoDecks, weights, depth) {
  if (state.winner !== EMPTY) {
    return -1;
  }

  const options = legalActions(state, player);
  if (options.length === 0) {
    return -1;
  }

  let bestAction = options[0];
  let bestScore = -1e308;

  for (const action of options) {
    const score = actionValue(state, action, player, particles, hypoDecks, weights, depth);
    // Strict `>`, so the first candidate reaching the maximum wins: a documented
    // tie-break, not an accident of iteration order.
    if (score > bestScore) {
      bestScore = score;
      bestAction = action;
    }
  }

  return bestAction;
}

/**
 * Expectimax over the opponent's hand. One function for every search arm.
 *
 * `infoMode` is the whole experiment: `INFO_TRUTH` reads the opponent's real
 * hand as one particle, `INFO_SUITS` samples hands consistent with the
 * opponent's suit multiset, and anything else draws `PARTICLE_COUNT` hypotheses
 * from the uniform prior. The SUITS arm is explicit, not a fall-through: a mode
 * 3 routed to the uniform prior would answer a different research question.
 * Depth, weights, tie-break, reply model and action ordering are below, read
 * once, outside the branch.
 *
 * The acting player's own stream feeds the sample and the deck shuffle, but is
 * never written back: the search's private draw must not consume the game's
 * randomness. The suit draw's advanced stream is discarded for the same reason,
 * so `deckHypotheses` starts from the same unadvanced position in every arm.
 *
 * @param {object} state live engine state, read-only
 * @param {0|1} player acting seat
 * @param {number} infoMode 1 for particles, 2 for the true hand, 3 for suits
 * @returns {number} packed action, or -1
 */
export function policySearch(state, player, infoMode) {
  const opponent = 1 - player;
  const stream = player === 0 ? state.rngP0 : state.rngP1;

  let particles;
  if (infoMode === INFO_TRUTH) {
    particles = truthParticles(state, opponent);
  } else if (infoMode === INFO_SUITS) {
    particles = suitParticles(state, opponent, PARTICLE_COUNT, stream).particles;
  } else {
    particles = priorParticles(state, opponent, PARTICLE_COUNT, stream).particles;
  }

  const { decks } = deckHypotheses(state, particles, player, stream);
  return expectimax(state, player, particles, decks, WEIGHTS, SEARCH_DEPTH);
}
