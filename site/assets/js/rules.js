/**
 * The browser's game state, action encoding, deal, and canonical serialization.
 *
 * This file mirrors the parts of `durak/rules.py` that Task 2 owns: the state
 * shape, `empty_state`, `deal_state`, `setup_game`, `acting_player`, and the
 * canonical JSON form from spec 7.2.1. Legal actions and transitions are added
 * by the next task; keeping them out here means the deal port can be tested on
 * its own.
 *
 * Arrays are plain JavaScript arrays and every scalar is a Number except the
 * three RNG states, which stay BigInt because they exceed 2**53.
 */

import {
  DECK_SIZES,
  NUM_SUITS,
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

/**
 * The canonical JSON state from spec 7.2.1.
 *
 * Variable arrays are truncated to their live counts, research telemetry is
 * excluded, and the three RNG states are decimal strings because they exceed
 * 2**53. Object key order is irrelevant to equality, but the fields here are the
 * complete contract.
 */
export function canonicalState(state) {
  return {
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
