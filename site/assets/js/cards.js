/**
 * Card encoding, deck construction, labels, sprites, and the beat relation.
 *
 * This is a direct port of `durak/cards.py`: a card is one integer,
 * `card_id = rank_offset * 4 + suit`, with the offset counted from zero within
 * its own deck (0 is the 6 in a 36-card deck, the 2 in a 52-card deck). Every
 * ordering decision the rules make uses the offset, so only callers that need a
 * printed rank pass `deck_size`.
 */

export const NUM_SUITS = 4;
export const DECK_SIZES = [36, 52];

const RANK_MIN = { 36: 6, 52: 2 };

// Fixed suit order, indexed 0..3 throughout the project. It is arbitrary but
// never sorted at runtime, so the encoding stays deterministic.
const SUIT_SYMBOLS = ["♠", "♥", "♦", "♣"];
// Kenney's sprite filenames use the English suit name, in the same index order.
const SUIT_NAMES = ["spades", "hearts", "diamonds", "clubs"];

const RANK_LABELS = {
  2: "2",
  3: "3",
  4: "4",
  5: "5",
  6: "6",
  7: "7",
  8: "8",
  9: "9",
  10: "10",
  11: "J",
  12: "Q",
  13: "K",
  14: "A",
};

const RANK_NAMES = {
  2: "2",
  3: "3",
  4: "4",
  5: "5",
  6: "6",
  7: "7",
  8: "8",
  9: "9",
  10: "10",
  11: "Jack",
  12: "Queen",
  13: "King",
  14: "Ace",
};

function validateDeckSize(deckSize) {
  if (deckSize !== 36 && deckSize !== 52) {
    throw new RangeError(`deckSize must be 36 or 52, got ${deckSize}`);
  }
}

function validateCard(card, deckSize) {
  if (!Number.isInteger(card) || card < 0 || card >= deckSize) {
    throw new RangeError(`card id ${card} is out of range for a ${deckSize}-card deck`);
  }
}

/** Rank index of a card id, counted from zero within its deck. */
export function rankOf(card) {
  return Math.floor(card / NUM_SUITS);
}

/** Suit index of a card id, in 0..3. */
export function suitOf(card) {
  return card % NUM_SUITS;
}

/**
 * Printed rank of a card id: 6..14 for 36 cards, 2..14 for 52.
 *
 * Only the rules that name a printed rank need this ("lowest trump attacks
 * first", "rank >= 10 is a high card").
 */
export function printedRank(card, deckSize) {
  validateDeckSize(deckSize);
  return rankOf(card) + RANK_MIN[deckSize];
}

/** Encode a (rank offset, suit) pair into a card id. */
export function cardId(rankOffset, suit) {
  return rankOffset * NUM_SUITS + suit;
}

/** Every card in the deck as contiguous ids from 0, in ascending order. */
export function buildDeck(deckSize) {
  validateDeckSize(deckSize);
  return Array.from({ length: deckSize }, (_, index) => index);
}

/**
 * Whether card `a` beats card `b` given trump suit `trump`.
 *
 * Same suit compares ranks; any trump beats any non-trump; trump-vs-trump is
 * the same-suit rule.
 */
export function beats(a, b, trump) {
  const suitA = a % NUM_SUITS;
  const suitB = b % NUM_SUITS;

  if (suitA === suitB) {
    return Math.floor(a / NUM_SUITS) > Math.floor(b / NUM_SUITS);
  }

  return suitA === trump;
}

/** Human-readable label such as `"A♠"`, for logs and annotations. */
export function cardLabel(card, deckSize) {
  validateDeckSize(deckSize);
  validateCard(card, deckSize);
  return `${RANK_LABELS[printedRank(card, deckSize)]}${SUIT_SYMBOLS[suitOf(card)]}`;
}

/** Spoken name such as `"Ace of spades"`, for accessible labels. */
export function cardName(card, deckSize) {
  validateDeckSize(deckSize);
  validateCard(card, deckSize);
  const rank = RANK_NAMES[printedRank(card, deckSize)];
  return `${rank} of ${SUIT_NAMES[suitOf(card)]}`;
}

function spriteRank(printed) {
  return printed <= 10 ? String(printed).padStart(2, "0") : RANK_LABELS[printed];
}

/** Kenney sprite filename such as `"card_spades_A.png"`. */
export function cardSprite(card, deckSize) {
  validateDeckSize(deckSize);
  validateCard(card, deckSize);
  return `card_${SUIT_NAMES[suitOf(card)]}_${spriteRank(printedRank(card, deckSize))}.png`;
}
