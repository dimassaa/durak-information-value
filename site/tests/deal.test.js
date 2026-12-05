import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  canonicalState,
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
    });
    assert.deepEqual(
      canonicalState(state),
      vector.state,
      `deal vector ${index} (deck ${vector.deckSize}, seed ${vector.runSeed})`,
    );
  }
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
