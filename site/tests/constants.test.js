import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as rules from "../assets/js/rules.js";
import {
  PLAYABLE_STRATEGIES,
  infoModeFor,
} from "../assets/js/strategy-map.js";

const core = JSON.parse(
  readFileSync(new URL("./fixtures/core.json", import.meta.url), "utf8"),
);

test("JS constants equal the Python constants", () => {
  assert.equal(rules.HAND_TARGET, core.constants.handTarget);
  assert.equal(rules.THROWIN_CAP, core.constants.throwinCap);
  assert.equal(rules.MAX_REDEALS, core.constants.maxRedeals);
  assert.equal(rules.MAX_ROUNDS, core.constants.maxRounds);
});

test("the action encoding matches the engine's packed integers", () => {
  assert.equal(rules.ATTACK, 0);
  assert.equal(rules.THROW, 1);
  assert.equal(rules.STOP, 2);
  assert.equal(rules.BEAT, 3);
  assert.equal(rules.TAKE, 4);
  assert.equal(rules.EMPTY, -1);

  assert.equal(rules.packAction(rules.ATTACK, 51), (51 << 6) | rules.ATTACK);
  assert.deepEqual(rules.unpackAction(rules.packAction(rules.BEAT, 33)), {
    kind: rules.BEAT,
    card: 33,
  });
  assert.deepEqual(rules.unpackAction(rules.STOP), {
    kind: rules.STOP,
    card: 0,
  });
  assert.deepEqual(rules.unpackAction(rules.TAKE), {
    kind: rules.TAKE,
    card: 0,
  });
  assert.equal(rules.actionKind(rules.packAction(rules.THROW, 12)), rules.THROW);
  assert.equal(rules.actionCard(rules.packAction(rules.THROW, 12)), 12);
  assert.equal(rules.actionCard(rules.STOP), 0);
});

test("playable strategy info modes match the Python mapping", () => {
  for (const [id, entry] of Object.entries(PLAYABLE_STRATEGIES)) {
    assert.equal(entry.infoMode, core.strategyModes[id], `strategy ${id}`);
    assert.equal(infoModeFor(Number(id)), entry.infoMode);
  }

  assert.deepEqual(PLAYABLE_STRATEGIES, {
    2: { name: "RANDOM", infoMode: 0, knowledge: "none" },
    3: { name: "GREEDY", infoMode: 0, knowledge: "none" },
    4: { name: "CONSERVATIVE", infoMode: 0, knowledge: "infers" },
    5: { name: "SEARCH_UNIFORM", infoMode: 1, knowledge: "infers" },
    6: { name: "SEARCH_INFORMED", infoMode: 2, knowledge: "hand" },
    10: { name: "SUITS", infoMode: 3, knowledge: "suits" },
  });
});
