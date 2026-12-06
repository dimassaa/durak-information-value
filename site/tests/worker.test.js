import assert from "node:assert/strict";
import { test } from "node:test";

import { handleModelRequest } from "../assets/js/model-worker.js";
import {
  canonicalState,
  fromCanonicalState,
  legalActions,
  setupGame,
} from "../assets/js/rules.js";

function canonicalFixture() {
  const state = setupGame({ deckSize: 36, runSeed: 1, firstAttackerOverride: 1 });
  return canonicalState(state);
}

test("handleModelRequest returns the chosen action and the advanced rng", () => {
  const state = canonicalFixture();
  const response = handleModelRequest({
    type: "choose",
    requestId: 1,
    state,
    strategyId: 2,
    infoMode: 0,
  });

  assert.equal(response.type, "action");
  assert.equal(response.requestId, 1);
  assert.ok(legalActions(fromCanonicalState(state), 1).includes(response.action));
  assert.equal(typeof response.rngP0, "string");
  assert.equal(typeof response.rngP1, "string");
  assert.notEqual(response.rngP1, state.rngP1, "RANDOM did not advance the stream");
  assert.equal(response.rngP0, state.rngP0, "the idle stream moved");
});

test("handleModelRequest returns a structured error", () => {
  const response = handleModelRequest({
    type: "choose",
    requestId: 2,
    state: {},
    strategyId: 3,
    infoMode: 0,
  });
  assert.equal(response.type, "error");
  assert.equal(response.requestId, 2);
  assert.equal(typeof response.message, "string");
});

test("handleModelRequest rejects an unknown message type", () => {
  const response = handleModelRequest({ type: "nope", requestId: 3 });
  assert.equal(response.type, "error");
  assert.equal(response.requestId, 3);
});

test("importing the worker on the main thread installs no onmessage handler", () => {
  // The guard must test for a dedicated-worker scope, not for `self`: `self`
  // exists on the main thread too.
  assert.equal(globalThis.onmessage, undefined);
});
