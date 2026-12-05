import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";

import {
  DECK_SIZES,
  NUM_SUITS,
  beats,
  buildDeck,
  cardId,
  cardLabel,
  cardName,
  cardSprite,
  printedRank,
  rankOf,
  suitOf,
} from "../assets/js/cards.js";

const cardsDir = new URL("../assets/cards/", import.meta.url);

test("deck sizes and suit count match the engine", () => {
  assert.deepEqual(DECK_SIZES, [36, 52]);
  assert.equal(NUM_SUITS, 4);
});

test("card id arithmetic is dense and deck-relative", () => {
  assert.equal(rankOf(0), 0);
  assert.equal(suitOf(0), 0);
  assert.equal(rankOf(51), 12);
  assert.equal(suitOf(51), 3);
  assert.equal(cardId(0, 0), 0);
  assert.equal(cardId(12, 3), 51);

  // The same printed rank sits at different offsets in the two decks.
  assert.equal(printedRank(0, 36), 6);
  assert.equal(printedRank(0, 52), 2);
  assert.equal(printedRank(35, 36), 14);

  assert.deepEqual(buildDeck(36), Array.from({ length: 36 }, (_, i) => i));
  assert.deepEqual(buildDeck(52), Array.from({ length: 52 }, (_, i) => i));
});

test("labels for the first, last-of-36, and last-of-52 cards", () => {
  assert.equal(cardLabel(0, 36), "6♠");
  assert.equal(cardLabel(35, 36), "A♣");
  assert.equal(cardLabel(51, 52), "A♣");

  assert.equal(cardLabel(0, 52), "2♠");
  assert.equal(cardName(48, 52), "Ace of spades");
  assert.equal(cardName(0, 36), "6 of spades");
});

test("sprite names use Kenney's two-digit rank file labels", () => {
  assert.equal(cardSprite(0, 36), "card_spades_06.png");
  assert.equal(cardSprite(33, 52), "card_hearts_10.png");
  assert.equal(cardSprite(51, 52), "card_clubs_A.png");
  assert.equal(cardSprite(35, 36), "card_clubs_A.png");

  for (const deckSize of DECK_SIZES) {
    for (const card of buildDeck(deckSize)) {
      assert.ok(
        fs.existsSync(new URL(cardSprite(card, deckSize), cardsDir)),
        `cardSprite(${card}, ${deckSize}) names a missing file`,
      );
    }
  }

  assert.ok(fs.existsSync(new URL("card_back.png", cardsDir)));
  assert.ok(fs.existsSync(new URL("card_empty.png", cardsDir)));
});

test("beats covers same-suit, trump, and trump-vs-trump", () => {
  // Deck 52: offsets 2 and 5 in spades, offset 0 in hearts.
  const lowerSpade = cardId(2, 0); // 4♠
  const higherSpade = cardId(5, 0); // 7♠
  const lowHeart = cardId(0, 1); // 2♥

  // Same suit: the higher rank wins.
  assert.equal(beats(higherSpade, lowerSpade, 1), true);
  assert.equal(beats(lowerSpade, higherSpade, 1), false);

  // Trump vs non-trump, in both directions.
  assert.equal(beats(lowHeart, higherSpade, 1), true);
  assert.equal(beats(higherSpade, lowHeart, 1), false);

  // Trump vs trump is the same-suit rule.
  const higherHeart = cardId(3, 1); // 5♥
  assert.equal(beats(higherHeart, lowHeart, 1), true);
  assert.equal(beats(lowHeart, higherHeart, 1), false);

  // A non-trump never beats another suit just for being high.
  const highClub = cardId(12, 3); // A♣
  assert.equal(beats(highClub, lowHeart, 1), false);
});
