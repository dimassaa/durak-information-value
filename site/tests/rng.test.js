import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  GAMMA,
  MASK,
  gameStreamStates,
  mixSeed3,
  nextBelow,
  shuffleInPlace,
} from "../assets/js/rng.js";

const core = JSON.parse(
  readFileSync(new URL("./fixtures/core.json", import.meta.url), "utf8"),
);

test("the splitmix64 constants are the engine's", () => {
  assert.equal(MASK, 0xffffffffffffffffn);
  assert.equal(GAMMA, 0x9e3779b97f4a7c15n);
});

test("nextBelow matches every Python vector", () => {
  const vectors = core.rngVectors.nextBelow;
  assert.ok(vectors.length >= 20, `only ${vectors.length} nextBelow vectors`);

  for (const [index, vector] of vectors.entries()) {
    const result = nextBelow(BigInt(vector.state), vector.bound);
    assert.equal(result.value, vector.value, `vector ${index} value`);
    assert.equal(result.state, BigInt(vector.next), `vector ${index} state`);
  }
});

test("nextBelow vectors cover the deck-size and small bounds", () => {
  const covered = new Set(
    core.rngVectors.nextBelow.map((vector) => Number(vector.bound)),
  );
  for (const bound of [1, 2, 36, 52, 100]) {
    assert.ok(covered.has(bound), `no nextBelow vector with bound ${bound}`);
  }
});

test("nextBelow vectors include a rejected first candidate", () => {
  assert.ok(
    core.rngVectors.nextBelow.some((vector) => vector.rejected === true),
    "no vector exercises the rejection branch",
  );
});

test("mixSeed3 matches every Python vector", () => {
  for (const [index, vector] of core.rngVectors.mixSeed3.entries()) {
    const [runSeed, pairingIndex, gameIndex] = vector.parts;
    assert.equal(
      mixSeed3(runSeed, pairingIndex, gameIndex),
      BigInt(vector.value),
      `mixSeed3 vector ${index}`,
    );
  }
});

test("gameStreamStates matches every Python vector", () => {
  for (const [index, vector] of core.rngVectors.gameStreams.entries()) {
    assert.deepEqual(
      gameStreamStates(vector.runSeed, vector.pairingIndex, vector.gameIndex),
      {
        deal: BigInt(vector.deal),
        p0: BigInt(vector.p0),
        p1: BigInt(vector.p1),
      },
      `gameStreams vector ${index}`,
    );
  }
});

test("shuffleInPlace is deterministic and only permutes", () => {
  const first = Array.from({ length: 52 }, (_, i) => i);
  const second = Array.from({ length: 52 }, (_, i) => i);

  const state = 0x0123456789abcdefn;
  const next = shuffleInPlace(first, state);
  const nextAgain = shuffleInPlace(second, state);

  assert.equal(next, nextAgain);
  assert.deepEqual(first, second);
  assert.deepEqual([...first].sort((a, b) => a - b), Array.from({ length: 52 }, (_, i) => i));
  assert.notDeepEqual(first, Array.from({ length: 52 }, (_, i) => i));
});
