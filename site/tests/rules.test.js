import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ATTACK,
  BEAT,
  STOP,
  TAKE,
  THROW,
  actionKind,
  applyAction,
  checkInvariants,
  emptyState,
  legalActions,
  packAction,
} from "../assets/js/rules.js";

/**
 * Build a position from the fields the rules under test read. Hands are plain
 * arrays, matching the Task 2 state shape.
 */
function makeState({
  hands = [[], []],
  attacker = 0,
  trump = 0,
  deck = [],
  tableAttacks = [],
  tableDefenses = [],
  winner = -1,
  throwinDefenseRanks = true,
} = {}) {
  const state = emptyState(36);
  state.hands = hands.map((hand) => hand.slice());
  state.handSizes = [hands[0].length, hands[1].length];
  state.deck = deck.slice();
  state.deckLen = deck.length;
  state.tableAttacks = tableAttacks.slice();
  state.tableAttackCount = tableAttacks.length;
  state.tableDefenses = tableDefenses.slice();
  state.tableDefenseCount = tableDefenses.length;
  state.attacker = attacker;
  state.trump = trump;
  state.winner = winner;
  state.throwinDefenseRanks = throwinDefenseRanks;
  return state;
}

test("legal actions follow the rules' enumeration order", () => {
  // Attacker with an empty table: one ATTACK per hand slot, in hand order.
  const opening = makeState({ hands: [[4, 8, 12], [0, 1, 2]] });
  assert.deepEqual(legalActions(opening, 0), [
    packAction(ATTACK, 4),
    packAction(ATTACK, 8),
    packAction(ATTACK, 12),
  ]);

  // Attacker with a fully answered table: THROW for each legal rank match, then
  // STOP. Card 7 matches the table's rank 1; card 20 does not.
  const answered = makeState({
    hands: [[7, 20], [0, 1, 2]],
    tableAttacks: [4],
    tableDefenses: [5],
  });
  assert.deepEqual(legalActions(answered, 0), [packAction(THROW, 7), STOP]);

  // Defender facing an unbeaten attack: BEAT for each beater in hand order,
  // then TAKE. With spades trump, target 4 (rank 1, spades) is beaten by 8 and
  // 20 (higher spades) but not by 13 (diamonds, not trump).
  const defending = makeState({
    hands: [[0, 1, 2], [8, 13, 20]],
    tableAttacks: [4],
    tableDefenses: [],
  });
  assert.deepEqual(legalActions(defending, 1), [
    packAction(BEAT, 8),
    packAction(BEAT, 20),
    TAKE,
  ]);

  // Defender facing an empty table: nothing to beat and nothing to take.
  const empty = makeState({ hands: [[0, 1, 2], [8, 13]] });
  assert.deepEqual(legalActions(empty, 1), []);
});

test("win is checked before refill", () => {
  // Last-card attack: the attacker empties their hand and wins before any
  // refill can hand cards back.
  const attack = makeState({
    hands: [[4], [0, 1, 2]],
    deck: [10, 11, 12],
  });
  const deckBefore = attack.deck.slice();
  applyAction(attack, packAction(ATTACK, 4));
  assert.equal(attack.winner, 0);
  assert.deepEqual(attack.hands[0], []);
  assert.deepEqual(attack.deck, deckBefore);
  assert.equal(attack.deckLen, deckBefore.length);

  // Last-card beat: the defender empties their hand and wins at the beat,
  // again before the round can be refilled.
  const beat = makeState({
    hands: [[0, 1, 2], [8]],
    tableAttacks: [4],
    tableDefenses: [],
    deck: [10, 11, 12],
  });
  const beatDeckBefore = beat.deck.slice();
  applyAction(beat, packAction(BEAT, 8));
  assert.equal(beat.winner, 1);
  assert.deepEqual(beat.hands[1], []);
  assert.deepEqual(beat.deck, beatDeckBefore);
  assert.equal(beat.deckLen, beatDeckBefore.length);
});

test("take keeps the original attacker and refills attacker-first", () => {
  const state = makeState({
    hands: [[20], [21]],
    deck: [30, 31, 32, 33],
    tableAttacks: [4],
    tableDefenses: [],
  });

  applyAction(state, TAKE);

  assert.equal(state.attacker, 0, "take must not swap the attacker");
  assert.equal(state.roundIdx, 1);
  assert.deepEqual(state.tableAttacks, []);
  assert.deepEqual(state.tableDefenses, []);
  // The defender picks up the table card, appended after their own hand.
  assert.deepEqual(state.hands[1], [21, 4]);
  // The original attacker draws first: deck[0] follows their old hand.
  assert.deepEqual(state.hands[0], [20, 30, 31, 32, 33]);
  // No beating card was available, so the take was forced.
  assert.equal(state.lastTakeVoluntary, false);
});

test("stop swaps roles and refills the previous attacker first", () => {
  const state = makeState({
    hands: [[20], [21]],
    deck: [30, 31, 32, 33, 34, 35, 36, 37],
    tableAttacks: [4],
    tableDefenses: [8],
  });

  applyAction(state, STOP);

  assert.equal(state.attacker, 1, "a successful defense swaps the roles");
  assert.equal(state.roundIdx, 1);
  assert.deepEqual(state.tableAttacks, []);
  assert.deepEqual(state.tableDefenses, []);
  assert.deepEqual(state.discard, [4, 8]);
  // The round's previous attacker (seat 0) draws first, even though seat 1 now
  // attacks. Deck[0] must land in seat 0's hand.
  assert.equal(state.hands[0][1], 30);
  assert.deepEqual(state.hands[0], [20, 30, 31, 32, 33, 34]);
  assert.deepEqual(state.hands[1], [21, 35, 36, 37]);
});

test("throw-in cap and defense-rank settings match the rules", () => {
  // Six attacks are the cap, counted against min(defender hand, 6). The
  // attacker holds card 3, whose rank matches table attack 1, but a seventh
  // attack is refused, so only STOP remains.
  const capped = makeState({
    hands: [
      [3, 7, 11, 15, 19, 23],
      [2, 6, 10, 14, 18, 22],
    ],
    tableAttacks: [1, 5, 9, 13, 17, 21],
    tableDefenses: [0, 4, 8, 12, 16, 20],
  });
  const cappedActions = legalActions(capped, 0);
  assert.ok(
    !cappedActions.some((action) => actionKind(action) === THROW),
    "a seventh attack must not be offered",
  );
  assert.ok(cappedActions.includes(STOP));

  // Card 6 (rank 1) matches defence card 4 (rank 1) only. It is throwable while
  // throwinDefenseRanks is on and not when the switch is off.
  const defenseRank = makeState({
    hands: [[6, 27], [24, 25]],
    tableAttacks: [1],
    tableDefenses: [4],
  });
  assert.deepEqual(legalActions(defenseRank, 0), [packAction(THROW, 6), STOP]);

  defenseRank.throwinDefenseRanks = false;
  assert.deepEqual(legalActions(defenseRank, 0), [STOP]);
});

test("checkInvariants reports conservation and duplicate bits", () => {
  const state = emptyState(36);
  // Hand 0 is short of a full deck (conservation, bit 0) and holds card 0
  // twice (duplicate, bit 1).
  state.hands = [[0, 0], []];
  state.handSizes = [2, 0];

  const mask = checkInvariants(state);
  assert.equal(mask & (1 << 0), 1 << 0, "conservation bit");
  assert.equal(mask & (1 << 1), 1 << 1, "duplicate bit");
});
