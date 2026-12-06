import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { playGame } from "../assets/js/engine.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/golden-conservative.json", import.meta.url), "utf8"),
);

const CONSERVATIVE = 4;
const GREEDY = 3;

test("golden-conservative covers the full conservative matrix", () => {
  assert.equal(fixtures.cases.length, 8, "expected four matchups times two seeds");

  const decks = new Set(fixtures.cases.map((c) => c.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);

  const seats = new Set(
    fixtures.cases.map((c) => `${c.strategyP0}-${c.strategyP1}`),
  );
  assert.deepEqual(
    [...seats].sort(),
    [`${GREEDY}-${CONSERVATIVE}`, `${CONSERVATIVE}-${GREEDY}`],
  );

  // Two seeds per (deck, seat order), so neither seed can carry the whole check.
  const counts = new Map();
  for (const c of fixtures.cases) {
    const key = `${c.deckSize}-${c.strategyP0}-${c.strategyP1}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  for (const [key, count] of counts) {
    assert.equal(count, 2, `${key} has ${count} games, expected two seeds`);
  }

  // CONSERVATIVE reads the filter, but its information mode is still NONE: the
  // filter is rebuilt from the visible state, not from a privileged hand.
  assert.ok(fixtures.cases.every((c) => c.infoP0 === 0 && c.infoP1 === 0));
});

for (const c of fixtures.cases) {
  test(`golden conservative: ${c.name}`, () => {
    const result = playGame(c);
    assert.deepEqual(result.actions, c.actions);
    assert.equal(result.winner, c.winner);
    assert.deepEqual(result.state.handSizes, c.finalHandSizes);
  });
}
