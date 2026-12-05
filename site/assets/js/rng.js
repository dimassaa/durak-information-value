/**
 * Seeded PRNG and seed derivation, ported from `durak/rng.py`.
 *
 * The generator is splitmix64-shaped: add the golden-ratio gamma, then avalanche.
 * Every operation wraps modulo 2**64, so all arithmetic here is BigInt with an
 * explicit mask. Using Number would lose the low bits above 2**53 and silently
 * produce a different deal.
 *
 * The three per-game streams (`deal`, `p0`, `p1`) are independent: changing how
 * many draws one player's policy consumes must not shift the other player's
 * randomness or the deal.
 */

export const MASK = 0xffffffffffffffffn;
export const GAMMA = 0x9e3779b97f4a7c15n;

const MIX_A = 0xbf58476d1ce4e5b9n;
const MIX_B = 0x94d049bb133111ebn;

// A rejection loop cannot run forever: acceptance probability exceeds 1/2 for
// every bound. This cap mirrors the Python constant and keeps the function total.
const MAX_REJECTIONS = 64;

function asU64(value) {
  return BigInt(value) & MASK;
}

/** Avalanche one 64-bit value so every output bit depends on every input bit. */
function finalise(state) {
  let s = (state + GAMMA) & MASK;
  s = ((s ^ (s >> 30n)) * MIX_A) & MASK;
  s = ((s ^ (s >> 27n)) * MIX_B) & MASK;
  return (s ^ (s >> 31n)) & MASK;
}

/**
 * Fold one seed component into the running state.
 *
 * The multiply before the xor makes argument order matter, so
 * `(pairingIndex, gameIndex)` behaves as a coordinate pair rather than a multiset.
 */
function fold(state, component) {
  const folded = (state + (component & MASK) * GAMMA) & MASK;
  return (folded ^ (folded >> 30n)) & MASK;
}

/** Seed for the three coordinates that identify a game. */
export function mixSeed3(runSeed, pairingIndex, gameIndex) {
  let state = 0n;
  state = fold(state, asU64(runSeed));
  state = fold(state, asU64(pairingIndex));
  state = fold(state, asU64(gameIndex));
  return finalise(state);
}

/** Derive one named stream from a game's base seed. */
export function mixSeedStream(base, index) {
  return finalise(fold(fold(0n, asU64(base)), asU64(index)));
}

/** The three stream states for one game. */
export function gameStreamStates(runSeed, pairingIndex, gameIndex) {
  const base = mixSeed3(runSeed, pairingIndex, gameIndex);
  return {
    deal: mixSeedStream(base, 0n),
    p0: mixSeedStream(base, 1n),
    p1: mixSeedStream(base, 2n),
  };
}

/** One 64-bit draw and the next state. */
export function nextU64(state) {
  const current = asU64(state);
  return { value: finalise(current), state: (current + GAMMA) & MASK };
}

/**
 * Unbiased draw in `[0, bound)` and the next state.
 *
 * Rejection sampling, never a plain modulo: the top `2**64 % bound` draws would
 * otherwise be under-represented, and that skew propagates into the shuffle and
 * every deal recorded from it. `bound` may be a number, BigInt, or decimal string;
 * large bounds are strings in the fixture because a JSON number cannot carry the
 * exact value above 2**53.
 */
export function nextBelow(state, bound) {
  const b = BigInt(bound);
  if (b <= 0n) {
    throw new RangeError(`bound must be positive, got ${bound}`);
  }

  let current = asU64(state);
  const limit = MASK - (MASK % b);

  for (let i = 0; i < MAX_REJECTIONS; i += 1) {
    const draw = finalise(current);
    current = (current + GAMMA) & MASK;
    if (draw <= limit) {
      return { value: Number(draw % b), state: current };
    }
  }

  return { value: 0, state: current };
}

/**
 * Fisher-Yates shuffle of a card-id array, in place. Returns the advanced state.
 *
 * Ascending input order makes a broken shuffle detectable: a shuffle that
 * returned its input unchanged would still be a valid permutation.
 */
export function shuffleInPlace(cards, state) {
  let current = asU64(state);
  for (let i = cards.length - 1; i > 0; i -= 1) {
    const draw = nextBelow(current, i + 1);
    current = draw.state;
    const held = cards[i];
    cards[i] = cards[draw.value];
    cards[draw.value] = held;
  }
  return current;
}
