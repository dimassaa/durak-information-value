import assert from "node:assert/strict";
import { test } from "node:test";

import { handleModelRequest } from "../assets/js/model-worker.js";
import {
  canonicalState,
  fromCanonicalState,
  legalActions,
  setupGame,
} from "../assets/js/rules.js";
import { infoModeFor } from "../assets/js/strategy-map.js";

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

test("the worker passes the strategy's own information mode to the policy", () => {
  const seen = [];
  const response = handleModelRequest(
    {
      type: "choose",
      requestId: 4,
      state: canonicalFixture(),
      strategyId: 5,
      infoMode: 1,
    },
    (state, player, strategyId, infoMode) => {
      seen.push({ strategyId, infoMode });
      return legalActions(state, player)[0];
    },
  );

  assert.equal(response.type, "action");
  assert.deepEqual(seen, [{ strategyId: 5, infoMode: infoModeFor(5) }]);
});

test("the worker rejects a supplied mode that disagrees with the strategy", () => {
  // Strategy 5 is the uniform arm (mode 1); mode 2 would silently run the
  // informed arm instead.
  const response = handleModelRequest({
    type: "choose",
    requestId: 5,
    state: canonicalFixture(),
    strategyId: 5,
    infoMode: 2,
  });

  assert.equal(response.type, "error");
  assert.equal(response.requestId, 5);
  assert.match(response.message, /info mode/i);
});

test("importing the worker on a main-thread-like scope installs no onmessage", async () => {
  // Node has no `self`, so merely asserting `onmessage` stays unset would pass
  // against the buggy `typeof self !== "undefined"` guard. A browser main
  // thread does have `self` (=== window), so simulate exactly that.
  const hadSelf = "self" in globalThis;
  const originalSelf = globalThis.self;
  const originalOnmessage = globalThis.onmessage;
  globalThis.self = globalThis;

  try {
    // A cache-busted URL forces a fresh module instance: the top-level import
    // above already ran with no `self` at all.
    const module = await import(
      new URL("../assets/js/model-worker.js?scope=main-thread", import.meta.url)
    );
    assert.equal(typeof module.handleModelRequest, "function");
    assert.equal(globalThis.onmessage, undefined, "installed a window onmessage handler");
  } finally {
    if (hadSelf) {
      globalThis.self = originalSelf;
    } else {
      delete globalThis.self;
    }
    if (originalOnmessage === undefined) {
      delete globalThis.onmessage;
    } else {
      globalThis.onmessage = originalOnmessage;
    }
  }
});

test("importing the worker in a dedicated-worker scope installs the handler", async () => {
  const hadSelf = "self" in globalThis;
  const hadScope = "DedicatedWorkerGlobalScope" in globalThis;
  const originalSelf = globalThis.self;
  const originalScope = globalThis.DedicatedWorkerGlobalScope;

  class FakeDedicatedWorkerGlobalScope {
    constructor() {
      this.posted = [];
    }

    postMessage(message) {
      this.posted.push(message);
    }
  }

  const scope = new FakeDedicatedWorkerGlobalScope();
  globalThis.DedicatedWorkerGlobalScope = FakeDedicatedWorkerGlobalScope;
  globalThis.self = scope;

  try {
    await import(
      new URL("../assets/js/model-worker.js?scope=dedicated-worker", import.meta.url)
    );
    assert.equal(typeof scope.onmessage, "function", "no worker handler installed");

    scope.onmessage({
      data: {
        type: "choose",
        requestId: 9,
        state: canonicalFixture(),
        strategyId: 2,
        infoMode: 0,
      },
    });
    assert.equal(scope.posted.length, 1);
    assert.equal(scope.posted[0].type, "action");
    assert.equal(scope.posted[0].requestId, 9);
  } finally {
    if (hadSelf) {
      globalThis.self = originalSelf;
    } else {
      delete globalThis.self;
    }
    if (hadScope) {
      globalThis.DedicatedWorkerGlobalScope = originalScope;
    } else {
      delete globalThis.DedicatedWorkerGlobalScope;
    }
  }
});
