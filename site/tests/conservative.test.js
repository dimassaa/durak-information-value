import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ATTACK,
  BEAT,
  EMPTY,
  STOP,
  THROW,
  emptyState,
  packAction,
} from "../assets/js/rules.js";
import {
  estimatedOpponentResources,
  policyConservative,
} from "../assets/js/policies/conservative.js";

/** Build a position from the fields the policy reads. */
function makeState({
  hands = [[], []],
  attacker = 0,
  trump = 0,
  tableAttacks = [],
  tableDefenses = [],
  discard = [],
  winner = EMPTY,
} = {}) {
  const state = emptyState(36);
  state.hands = hands.map((hand) => hand.slice());
  state.handSizes = [hands[0].length, hands[1].length];
  state.attacker = attacker;
  state.trump = trump;
  state.tableAttacks = tableAttacks.slice();
  state.tableAttackCount = tableAttacks.length;
  state.tableDefenses = tableDefenses.slice();
  state.tableDefenseCount = tableDefenses.length;
  state.discard = discard.slice();
  state.discardLen = discard.length;
  state.winner = winner;
  return state;
}

test("never spends a trump while reserve >= 2 and the take is cheap", () => {
  // The defender holds three trumps. One cheap card is at stake, so the trump
  // beater (card 0, first in hand) must be skipped and the low non-trump beater
  // (card 9) played instead.
  const state = makeState({
    hands: [[], [0, 9, 4, 8]],
    attacker: 0,
    trump: 0,
    tableAttacks: [5],
  });

  assert.equal(policyConservative(state, 1), packAction(BEAT, 9));
});

test("spends a trump when the take is expensive", () => {
  // Three cards are at stake, so the trump reserve rule no longer protects the
  // trump: the first legal beater, a trump, is spent.
  const state = makeState({
    hands: [[], [0, 9, 4, 8]],
    attacker: 0,
    trump: 0,
    tableAttacks: [5, 6, 7],
  });

  assert.equal(policyConservative(state, 1), packAction(BEAT, 0));
});

test("attacks with a non-trump and refuses to throw a trump", () => {
  // Opening attack: card 4 is a trump and is skipped; card 9 is the first
  // non-trump and is played.
  const opening = makeState({
    hands: [[4, 9, 1], []],
    attacker: 0,
    trump: 0,
  });
  assert.equal(policyConservative(opening, 0), packAction(ATTACK, 9));

  // Throw-in phase: both card 4 (the trump) and card 6 (a non-trump of the
  // last attack's rank) are legal. The trump is refused, the non-trump thrown.
  const throwing = makeState({
    hands: [[4, 6, 1], [20, 24]],
    attacker: 0,
    trump: 0,
    tableAttacks: [5],
    tableDefenses: [9],
  });
  assert.equal(policyConservative(throwing, 0), packAction(THROW, 6));

  // Only a trump matches the table: it is not thrown, so the attacker stops.
  const trumpOnly = makeState({
    hands: [[4, 1], [20, 24]],
    attacker: 0,
    trump: 0,
    tableAttacks: [5],
    tableDefenses: [9],
  });
  assert.equal(policyConservative(trumpOnly, 0), packAction(STOP, 0));
});

test("estimated opponent resources read marginals by card id", () => {
  // The observer holds cards 0..8 and the discard holds every other non-trump
  // card, so the unseen set is exactly the six high trumps 12, 16, 20, 24, 28,
  // 32. The opponent holds three of them. Slot-indexed reads (marginals[0..5])
  // would hit cards the observer can see and report zero trumps; the corrected
  // card-indexed read reports the opponent's expected three.
  const discards = [];
  const observerHand = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  for (let card = 0; card < 36; card += 1) {
    if (card % 4 !== 0 && !observerHand.includes(card)) {
      discards.push(card);
    }
  }

  const state = makeState({
    hands: [observerHand, [12, 16, 20]],
    attacker: 0,
    trump: 0,
    discard: discards,
  });

  const { trumps, high } = estimatedOpponentResources(
    state,
    0,
    2000,
    9876543210987654321n,
  );

  assert.ok(trumps > 2.4 && trumps < 3.6, `expected ~3 trumps, got ${trumps}`);
  assert.equal(high, 0, "trumps must not be counted as high cards");
});
