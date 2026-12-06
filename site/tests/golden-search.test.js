import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { playGame } from "../assets/js/engine.js";
import { PLAYABLE_STRATEGIES } from "../assets/js/strategy-map.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/golden-search.json", import.meta.url), "utf8"),
);

const SEARCH_UNIFORM = 5;
const SEARCH_INFORMED = 6;
const GREEDY = 3;

test("golden-search covers each arm in both seats and both decks", () => {
  assert.equal(fixtures.cases.length, 10, "expected eight matrix games plus two arm duels");

  const decks = new Set(fixtures.cases.map((c) => c.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);

  const matchups = new Set(
    fixtures.cases.map((c) => `${c.deckSize}-${c.strategyP0}-${c.strategyP1}`),
  );
  for (const deck of [36, 52]) {
    for (const arm of [SEARCH_UNIFORM, SEARCH_INFORMED]) {
      assert.ok(matchups.has(`${deck}-${arm}-${GREEDY}`), `missing ${arm} vs GREEDY at ${deck}`);
      assert.ok(matchups.has(`${deck}-${GREEDY}-${arm}`), `missing GREEDY vs ${arm} at ${deck}`);
    }
  }
  for (const [p0, p1] of [
    [SEARCH_INFORMED, SEARCH_UNIFORM],
    [SEARCH_UNIFORM, SEARCH_INFORMED],
  ]) {
    assert.ok(matchups.has(`36-${p0}-${p1}`), `missing ${p0} vs ${p1} at 36`);
  }

  // The information mode is part of the experiment, not a UI hint.
  for (const c of fixtures.cases) {
    assert.equal(c.infoP0, PLAYABLE_STRATEGIES[c.strategyP0].infoMode);
    assert.equal(c.infoP1, PLAYABLE_STRATEGIES[c.strategyP1].infoMode);
  }

  assert.ok(fixtures.cases.every((c) => c.winner !== -1), "a search game hit the round cap");
});

for (const c of fixtures.cases) {
  test(`golden search: ${c.name}`, () => {
    const result = playGame(c);
    assert.deepEqual(result.actions, c.actions);
    assert.equal(result.winner, c.winner);
    assert.deepEqual(result.state.handSizes, c.finalHandSizes);
  });
}
