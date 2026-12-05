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
import { policyGreedy, policyRandom } from "../assets/js/policies/basic.js";
import { viewFor } from "../assets/js/engine.js";

/**
 * Build a position from the fields the policies read. Hands are plain arrays and
 * the table is unpadded, matching the Task 3 state shape.
 */
function makeState({
  hands = [[], []],
  attacker = 0,
  trump = 0,
  tableAttacks = [],
  tableDefenses = [],
  winner = EMPTY,
  rngP0 = 1n,
  rngP1 = 1n,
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
  state.winner = winner;
  state.rngP0 = rngP0;
  state.rngP1 = rngP1;
  return state;
}

// Python vector: next_below(0x123456789abcdef0, 4) -> (0, 12712483286786988805).
const FIXED_STREAM = 0x123456789abcdef0n;
const FIXED_STREAM_NEXT = 12712483286786988805n;

test("RANDOM draws uniformly from the legal list and advances its own stream", () => {
  // Player 0 attacks from four cards; legal actions are the four ATTACKs in
  // hand order, so index 0 must pick the first card and nothing else.
  const asP0 = makeState({
    hands: [[0, 4, 8, 12], [1, 5, 9, 13]],
    attacker: 0,
    rngP0: FIXED_STREAM,
    rngP1: 7n,
  });
  assert.equal(policyRandom(asP0, 0), packAction(ATTACK, 0));
  assert.equal(asP0.rngP0, FIXED_STREAM_NEXT, "player 0's stream was not advanced");
  assert.equal(asP0.rngP1, 7n, "player 1's stream must not move");

  // The same draw through player 1's stream picks from player 1's legal list.
  const asP1 = makeState({
    hands: [[1, 5, 9, 13], [3, 7, 11, 15]],
    attacker: 1,
    rngP0: 7n,
    rngP1: FIXED_STREAM,
  });
  assert.equal(policyRandom(asP1, 1), packAction(ATTACK, 3));
  assert.equal(asP1.rngP1, FIXED_STREAM_NEXT, "player 1's stream was not advanced");
  assert.equal(asP1.rngP0, 7n, "player 0's stream must not move");
});

test("GREEDY beats with the lowest beater", () => {
  // Card 0 (rank 0, spades) is attacked. Cards 4, 8, and 12 all beat it on
  // rank; card 4 is the lowest, even though it sits second in the hand.
  const state = makeState({
    hands: [[1], [8, 4, 12]],
    attacker: 0,
    trump: 0,
    tableAttacks: [0],
  });
  assert.equal(policyGreedy(state, 1), packAction(BEAT, 4));
});

test("GREEDY attacks with the lowest non-trump", () => {
  // Card 4 is a trump and card 2 (rank 0, diamonds) is the lowest non-trump,
  // even though card 5 shares its rank and card 4 is higher in hand order.
  const state = makeState({
    hands: [[4, 5, 9, 2], [1, 6, 10, 14]],
    attacker: 0,
    trump: 0,
  });
  assert.equal(policyGreedy(state, 0), packAction(ATTACK, 2));
});

test("GREEDY throws a legal rank match while the limit allows", () => {
  // The answered table carries a rank-0 attack and defense. Cards 2 and 3 both
  // match; the first rank-0 non-trump in hand is the tie-break.
  const state = makeState({
    hands: [[2, 3, 4], [20, 24]],
    attacker: 0,
    trump: 0,
    tableAttacks: [0],
    tableDefenses: [1],
  });
  assert.equal(policyGreedy(state, 0), packAction(THROW, 2));
});

test("GREEDY stops when no throw-in is legal", () => {
  // The table holds rank 0; the hand holds no rank-0 card, so STOP is the only
  // legal attacker action left.
  const state = makeState({
    hands: [[4, 5, 8], [20, 24]],
    attacker: 0,
    trump: 0,
    tableAttacks: [0],
    tableDefenses: [1],
  });
  assert.equal(policyGreedy(state, 0), packAction(STOP, 0));
});

test("viewFor hides the opponent hand until the game ends", () => {
  const live = makeState({
    hands: [[0, 4], [8, 12, 16]],
    attacker: 0,
    trump: 1,
    tableAttacks: [0],
    tableDefenses: [8],
  });

  const view = viewFor(live, 0);
  assert.deepEqual(view.hand, [0, 4]);
  assert.equal(view.opponentHandSize, 3);
  assert.equal(view.opponentHand, undefined);
  assert.equal("hands" in view, false, "the view leaked the full hand array");
  assert.equal("deck" in view, false, "the view leaked the hidden draw order");
  assert.equal(view.currentPlayer, live.attacker);
  assert.equal(view.canAct, true);
  assert.deepEqual(view.table, { attacks: [0], defenses: [8] });

  live.winner = 0;
  live.handSizes = [0, 3];
  live.hands = [[], [8, 12, 16]];
  const revealed = viewFor(live, 0);
  assert.deepEqual(revealed.opponentHand, [8, 12, 16]);
  assert.equal(revealed.canAct, false);
});
