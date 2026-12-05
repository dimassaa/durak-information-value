import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  actingPlayer,
  applyAction,
  canonicalState,
  checkInvariants,
  fromCanonicalState,
  legalActions,
} from "../assets/js/rules.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/rules.json", import.meta.url), "utf8"),
);

// The fixture is written by json.dumps(sort_keys=True), so parsing preserves sorted keys.
// Compare serialized strings, not objects, so key order is part of the contract.
function firstDiff(actual, expected) {
  for (const key of Object.keys(expected)) {
    if (JSON.stringify(actual[key]) !== JSON.stringify(expected[key])) {
      return `first differing key: ${key}`;
    }
  }
  return "no differing key; check for extra keys";
}

for (const c of fixtures.cases) {
  test(`rules differential: ${c.name}`, () => {
    const state = fromCanonicalState(c.state);
    assert.deepEqual(legalActions(state, actingPlayer(state)), c.legal);
    for (const action of c.legal) {
      const copy = fromCanonicalState(c.state);
      applyAction(copy, action);
      assert.equal(checkInvariants(copy), 0);
      assert.equal(
        JSON.stringify(canonicalState(copy)),
        JSON.stringify(c.after[String(action)]),
        firstDiff(canonicalState(copy), c.after[String(action)]),
      );
    }
  });
}
