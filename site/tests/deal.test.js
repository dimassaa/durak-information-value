import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  canonicalState,
  emptyState,
  fromCanonicalState,
  setupGame,
} from "../assets/js/rules.js";

const core = JSON.parse(
  readFileSync(new URL("./fixtures/core.json", import.meta.url), "utf8"),
);

test("every Python deal vector rebuilds from its coordinates", () => {
  assert.ok(core.dealVectors.length >= 12, "fewer than six seeds per deck");

  for (const [index, vector] of core.dealVectors.entries()) {
    const state = setupGame({
      deckSize: vector.deckSize,
      runSeed: vector.runSeed,
      pairingIndex: vector.pairingIndex,
      gameIndex: vector.gameIndex,
      forceRedeal: vector.forceRedeal ?? false,
    });
    assert.deepEqual(
      canonicalState(state),
      vector.state,
      `deal vector ${index} (deck ${vector.deckSize}, seed ${vector.runSeed})`,
    );
  }
});

test("deal vectors cover the forced-redeal and random-fallback branches", () => {
  const forcedRedeals = core.dealVectors.filter((vector) => vector.forceRedeal);
  assert.ok(forcedRedeals.length > 0, "no forced-redeal deal vector");

  for (const vector of forcedRedeals) {
    const state = setupGame({
      deckSize: vector.deckSize,
      runSeed: vector.runSeed,
      pairingIndex: vector.pairingIndex,
      gameIndex: vector.gameIndex,
      forceRedeal: true,
    });
    assert.ok(
      state.redeals > 0,
      `forced redeal vector (seed ${vector.runSeed}) produced no redeal`,
    );
    assert.equal(state.flagRedealsExceeded, false);
  }

  const fallbackVectors = core.dealVectors.filter(
    (vector) => vector.state.firstAttackerRandomFallback,
  );
  assert.ok(fallbackVectors.length > 0, "no random first-attacker deal vector");

  for (const vector of fallbackVectors) {
    const state = setupGame({
      deckSize: vector.deckSize,
      runSeed: vector.runSeed,
      pairingIndex: vector.pairingIndex,
      gameIndex: vector.gameIndex,
    });
    assert.equal(
      state.firstAttackerRandomFallback,
      true,
      `fallback vector (seed ${vector.runSeed}) did not record the fallback`,
    );
    assert.ok(state.attacker === 0 || state.attacker === 1);
  }
});

test("canonicalState truncates padded arrays to the live counts", () => {
  const state = emptyState(52);

  // Capacity-64 hands and over-long deck/discard/table arrays with smaller live
  // counts model the Python jitclass, whose arrays are preallocated.
  state.hands = [Array(64).fill(-1), Array(64).fill(-1)];
  state.hands[0].splice(0, 3, 0, 4, 8);
  state.hands[1].splice(0, 2, 1, 5);
  state.handSizes = [3, 2];

  state.deck = [10, 11, 12, 13, 14, 15, 16, 17];
  state.deckLen = 4;
  state.discard = [20, 21, 22, 23];
  state.discardLen = 3;
  state.tableAttacks = [30, 31, 32];
  state.tableAttackCount = 2;
  state.tableDefenses = [40, 41];
  state.tableDefenseCount = 1;

  const canonical = canonicalState(state);
  assert.deepEqual(canonical.hands, [[0, 4, 8], [1, 5]]);
  assert.deepEqual(canonical.handSizes, [3, 2]);
  assert.deepEqual(canonical.deck, [10, 11, 12, 13]);
  assert.equal(canonical.deckLen, 4);
  assert.deepEqual(canonical.discard, [20, 21, 22]);
  assert.equal(canonical.discardLen, 3);
  assert.deepEqual(canonical.tableAttacks, [30, 31]);
  assert.equal(canonical.tableAttackCount, 2);
  assert.deepEqual(canonical.tableDefenses, [40]);
  assert.equal(canonical.tableDefenseCount, 1);

  const restored = fromCanonicalState(canonical);
  assert.deepEqual(canonicalState(restored), canonical);
});

test("canonicalState survives fromCanonicalState unchanged", () => {
  const vector = core.dealVectors[0];
  const state = setupGame({
    deckSize: vector.deckSize,
    runSeed: vector.runSeed,
    pairingIndex: vector.pairingIndex,
    gameIndex: vector.gameIndex,
  });

  const canonical = canonicalState(state);
  const restored = fromCanonicalState(canonical);
  assert.deepEqual(canonicalState(restored), canonical);
});

test("setupGame deals six cards each and leaves the trump on the pile", () => {
  for (const deckSize of [36, 52]) {
    const state = setupGame({
      deckSize,
      runSeed: 7,
      pairingIndex: 0,
      gameIndex: 0,
    });

    assert.deepEqual(state.handSizes, [6, 6]);
    assert.equal(state.deckLen, deckSize - 12);
    assert.equal(state.deck.length, state.deckLen);
    assert.equal(state.winner, -1);
    assert.equal(state.roundIdx, 0);
    assert.equal(state.discardLen, 0);
    assert.equal(state.tableAttackCount, 0);
    assert.equal(state.tableDefenseCount, 0);
    assert.ok(state.deck.includes(state.trumpCard));
    assert.equal(state.trump, state.trumpCard % 4);
    assert.ok(state.attacker === 0 || state.attacker === 1);
  }
});

test("firstAttackerOverride forces the seat", () => {
  for (const seat of [0, 1]) {
    const state = setupGame({
      deckSize: 36,
      runSeed: 11,
      pairingIndex: 2,
      gameIndex: 3,
      firstAttackerOverride: seat,
    });
    assert.equal(state.attacker, seat);
  }
});
