import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { EMPTY } from "../assets/js/rules.js";
import { playGame } from "../assets/js/engine.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/golden-basic.json", import.meta.url), "utf8"),
);

test("golden-basic covers the full basic matrix and a capped game", () => {
  assert.ok(fixtures.cases.length >= 16, "fewer than sixteen golden games");

  const decks = new Set(fixtures.cases.map((c) => c.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);

  const seats = new Set(
    fixtures.cases.map((c) => `${c.strategyP0}-${c.strategyP1}`),
  );
  for (const required of ["2-2", "2-3", "3-2", "3-3"]) {
    assert.ok(seats.has(required), `no golden game with strategies ${required}`);
  }

  const capped = fixtures.cases.filter((c) => c.winner === EMPTY);
  assert.equal(capped.length, 1, "exactly one golden game must hit the round cap");
  assert.ok(
    capped[0].roundCap !== undefined && capped[0].roundCap < 10000,
    "the capped case must use the documented test-only round cap",
  );
});

for (const c of fixtures.cases) {
  test(`golden: ${c.name}`, () => {
    const result = playGame(c);
    assert.deepEqual(result.actions, c.actions);
    assert.equal(result.winner, c.winner);
    assert.deepEqual(result.state.handSizes, c.finalHandSizes);
  });
}
