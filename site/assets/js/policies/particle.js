/**
 * The browser's opponent-hand priors and their aggregate statistics.
 *
 * A direct port of the parts of `durak/opponent.py` and
 * `durak/strategies/search_policy.py` that the CONSERVATIVE and SUITS policies
 * need. Three properties are load-bearing and must not drift from Python:
 *
 * 1. The uniform prior is uniform over the size-consistent subsets of the unseen
 *    cards. `drawParticles` uses the partial Fisher-Yates from `_draw_particles`,
 *    where the pick lies in `[j, uLen)`; drawing from `[0, uLen - j)` and
 *    swapping with position `j` would not be uniform.
 * 2. Marginals are *card-indexed*. The array length is the deck size and index
 *    `card` is that card's marginal, not the marginal of its slot in the unseen
 *    list. Python's corrected model read at engine v3 is `marginals[unseen[i]]`,
 *    and the fixture includes a state where `unseen[i] !== i` so a slot-indexed
 *    port cannot pass by coincidence.
 * 3. The suit prior is uniform over the hands consistent with the opponent's
 *    observed suit multiset. `suitParticles` runs one partial Fisher-Yates per
 *    suit over that suit's unseen cards, in suit order 0..3, and never reads a
 *    rank.
 *
 * The browser mirror pins `MEMORY_PLY` to its default (one million), so the
 * whole discard is accounted for; a bounded memory horizon has no browser
 * counterpart and the exporter asserts the default.
 */

import { suitOf } from "../cards.js";
import { nextBelow } from "../rng.js";

/**
 * Card ids `opponent`'s hand could consist of, sorted ascending.
 *
 * The observer is the other seat: their own hand, the table, and the discard are
 * all visible, so those are excluded. The opponent's real hand is never read --
 * that is exactly what this function is estimating.
 *
 * @param {object} state live engine state
 * @param {0|1} opponent seat whose hand is being modelled
 * @returns {number[]} ascending unseen card ids
 */
export function unseenCards(state, opponent) {
  const observer = 1 - opponent;
  const seen = new Set();

  for (let i = 0; i < state.handSizes[observer]; i += 1) {
    seen.add(state.hands[observer][i]);
  }
  for (let i = 0; i < state.tableAttackCount; i += 1) {
    seen.add(state.tableAttacks[i]);
  }
  for (let i = 0; i < state.tableDefenseCount; i += 1) {
    seen.add(state.tableDefenses[i]);
  }
  for (let i = 0; i < state.discardLen; i += 1) {
    seen.add(state.discard[i]);
  }

  const out = [];
  for (let card = 0; card < state.initialDeck; card += 1) {
    if (!seen.has(card)) {
      out.push(card);
    }
  }
  return out;
}

/**
 * `k` hypotheses drawn uniformly from the size-consistent subsets of `unseen`.
 *
 * Each row is sorted ascending, so two hypotheses holding the same cards are
 * byte-identical and the duplicate scan in `distinctHypotheses` can recognise
 * them. The draw is without replacement.
 *
 * @param {number[]} unseen ascending card ids
 * @param {number} handSize cards per hypothesis
 * @param {number} k number of hypotheses
 * @param {bigint} rngState stream position before the draw
 * @returns {{particles: number[][], rngState: bigint}}
 */
export function drawParticles(unseen, handSize, k, rngState) {
  const uLen = unseen.length;
  if (handSize > uLen) {
    throw new RangeError(
      `cannot draw ${handSize} cards from ${uLen} unseen cards without replacement`,
    );
  }

  let stream = BigInt(rngState);
  const particles = [];

  for (let i = 0; i < k; i += 1) {
    const pool = unseen.slice();

    for (let j = 0; j < handSize; j += 1) {
      const draw = nextBelow(stream, uLen - j);
      stream = draw.state;
      // The pick lies in [j, uLen), never in [0, uLen - j): swapping with an
      // already-consumed position would pull a selected card back out.
      const pick = j + draw.value;
      const held = pool[j];
      pool[j] = pool[pick];
      pool[pick] = held;
    }

    const row = pool.slice(0, handSize);
    row.sort((left, right) => left - right);
    particles.push(row);
  }

  return { particles, rngState: stream };
}

/**
 * `k` hypotheses about `opponent`'s hand, rebuilt from the current state.
 *
 * The stream is advanced past the draws and returned so a caller can decide
 * whether to persist it. Python's search policies discard the advance; the
 * CONSERVATIVE policy never writes it back into the game state.
 *
 * @param {object} state live engine state
 * @param {0|1} opponent seat whose hand is being modelled
 * @param {number} k number of hypotheses
 * @param {bigint} rngState stream position before the draw
 * @returns {{particles: number[][], rngState: bigint}}
 */
export function priorParticles(state, opponent, k, rngState) {
  const unseen = unseenCards(state, opponent);
  return drawParticles(unseen, state.handSizes[opponent], k, rngState);
}

/**
 * `k` hypotheses drawn from the suit-only observation of `opponent`'s hand.
 *
 * The entire observation is the multiset of suits in the opponent's current
 * hand: how many hearts, diamonds, clubs and spades, and nothing about ranks.
 * The prior is uniform over every hand of the observed size whose per-suit
 * counts match, which is achieved by an independent partial Fisher-Yates over
 * each suit's unseen cards. Every consistent hand is therefore equally likely,
 * which is exactly what makes this arm strictly weaker than `INFO_TRUTH` yet
 * stronger than the uniform prior.
 *
 * This mirrors `_suit_particles` in `durak/opponent.py`:
 * * suits are visited in the fixed order 0..3;
 * * each suit's pick lies in `[j, poolLen)`, never `[0, poolLen - j)`;
 * * the unseen pools inherit the ascending card order, so the draw depends on
 *   the set of unseen cards rather than on the state's card positions;
 * * rows are sorted ascending, matching the filter's canonical representation;
 * * the advanced stream is returned but never written back into the state.
 *
 * @param {object} state live engine state, read-only
 * @param {0|1} opponent seat whose hand is being modelled
 * @param {number} k number of hypotheses
 * @param {bigint} rngState stream position before the draw
 * @returns {{particles: number[][], rngState: bigint}}
 */
export function suitParticles(state, opponent, k, rngState) {
  const unseen = unseenCards(state, opponent);
  const handSize = state.handSizes[opponent];

  // The observation: per-suit counts of the opponent's real hand. This is the
  // only place the real hand is read, and only its suits are used.
  const target = [0, 0, 0, 0];
  for (let i = 0; i < handSize; i += 1) {
    target[suitOf(state.hands[opponent][i])] += 1;
  }

  const pools = [[], [], [], []];
  for (const card of unseen) {
    pools[suitOf(card)].push(card);
  }

  for (let suit = 0; suit < 4; suit += 1) {
    if (target[suit] > pools[suit].length) {
      throw new RangeError(
        `the observed suit counts exceed the unseen ${suit} cards`,
      );
    }
  }

  let stream = BigInt(rngState);
  const particles = [];

  for (let i = 0; i < k; i += 1) {
    const row = [];

    for (let suit = 0; suit < 4; suit += 1) {
      const pool = pools[suit].slice();
      const poolLen = pool.length;

      for (let j = 0; j < target[suit]; j += 1) {
        const draw = nextBelow(stream, poolLen - j);
        stream = draw.state;
        // The pick lies in [j, poolLen): a lower range would pull an already
        // selected card back out and bias the prior.
        const pick = j + draw.value;
        const held = pool[j];
        pool[j] = pool[pick];
        pool[pick] = held;
        row.push(pool[j]);
      }
    }

    row.sort((left, right) => left - right);
    particles.push(row);
  }

  return { particles, rngState: stream };
}

/**
 * Card-indexed marginal probability per card id, and the marginal's entropy.
 *
 * `marginals[card]` is the fraction of particles whose row contains that card
 * id. Cards outside `unseen` are exactly zero. The entropy normalises over the
 * unseen cards only, so it reads as "how many bits remain to say which unseen
 * cards the opponent holds"; at the uniform prior it is exactly `log2(U)`.
 *
 * @param {number[][]} particles sorted hypothesis rows
 * @param {number[]} unseen ascending unseen card ids
 * @param {number} initialDeck deck size, which sets the array length
 * @returns {{marginals: Float64Array, entropy: number}}
 */
export function marginalsAndEntropy(particles, unseen, initialDeck) {
  let size = Math.trunc(initialDeck) || 0;
  for (const card of unseen) {
    if (card + 1 > size) {
      size = card + 1;
    }
  }

  const marginals = new Float64Array(size);
  const k = particles.length;

  for (const row of particles) {
    for (const card of row) {
      marginals[card] += 1;
    }
  }
  if (k > 0) {
    for (let card = 0; card < size; card += 1) {
      marginals[card] /= k;
    }
  }

  let total = 0;
  for (const card of unseen) {
    total += marginals[card];
  }

  let entropy = 0;
  if (total > 0) {
    for (const card of unseen) {
      const p = marginals[card] / total;
      if (p > 0) {
        entropy -= p * Math.log2(p);
      }
    }
  }

  return { marginals, entropy };
}

/**
 * How many different hypotheses the particle set actually contains.
 *
 * Rows are sorted, so duplicates are adjacent. Zero particles have zero
 * hypotheses; a non-empty set always has at least one distinct hypothesis.
 *
 * @param {number[][]} particles
 * @returns {number}
 */
export function distinctHypotheses(particles) {
  const k = particles.length;
  if (k === 0) {
    return 0;
  }

  let distinct = 1;
  for (let i = 1; i < k; i += 1) {
    let same = true;
    for (let j = 0; j < particles[i].length; j += 1) {
      if (particles[i][j] !== particles[i - 1][j]) {
        same = false;
        break;
      }
    }
    if (!same) {
      distinct += 1;
    }
  }
  return distinct;
}
