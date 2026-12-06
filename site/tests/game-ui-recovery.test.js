import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createPlayState,
  isCurrent,
  resetForSetup,
} from "../assets/js/play-state.js";
import { setupGame } from "../assets/js/rules.js";
import { createModelWorker } from "../assets/js/worker-client.js";

class FakeWorker {
  constructor(mode) {
    this.mode = mode;
    this.listeners = new Map();
    this.terminated = false;
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  emit(type, event) {
    for (const listener of this.listeners.get(type) ?? []) {
      listener(event);
    }
  }

  postMessage(message) {
    queueMicrotask(() => {
      if (this.mode === "fail") {
        this.emit("error", { message: "simulated worker failure" });
        return;
      }
      this.emit("message", {
        data: {
          type: "action",
          requestId: message.requestId,
          action: 0,
          rngP0: message.state.rngP0,
          rngP1: message.state.rngP1,
        },
      });
    });
  }

  terminate() {
    this.terminated = true;
  }
}

function gameState() {
  return setupGame({ deckSize: 36, runSeed: 7 });
}

test("a missing Worker is a hard error, not a synchronous fallback", () => {
  const client = createModelWorker({ WorkerClass: null });
  assert.equal(typeof client.error, "string");
  assert.match(client.error, /Web Worker/);
  assert.equal(client.decide, undefined);
});

test("a worker failure can be recovered by returning to setup with a fresh worker", async () => {
  const failures = [];
  const failing = createModelWorker({
    WorkerClass: class extends FakeWorker {
      constructor() {
        super("fail");
      }
    },
    onFailure: (message) => failures.push(message),
  });

  await assert.rejects(
    failing.decide(gameState(), 1, 3, 0),
    /simulated worker failure/,
  );
  assert.equal(failures.length, 1);
  assert.match(failing.error, /simulated worker failure/);

  // The setup reset invalidates any stale operation, clears the fatal state,
  // and leaves the page ready to create a fresh worker and start again.
  const state = createPlayState({
    fatal: failing.error,
    busy: true,
    session: {},
    view: {},
  });
  const oldGeneration = state.generation;
  resetForSetup(state);
  assert.equal(state.fatal, null);
  assert.equal(state.busy, false);
  assert.equal(state.session, null);
  assert.equal(state.view, null);
  assert.equal(isCurrent(state, oldGeneration), false);

  const recovered = createModelWorker({
    WorkerClass: class extends FakeWorker {
      constructor() {
        super("ok");
      }
    },
  });
  const decision = await recovered.decide(gameState(), 1, 3, 0);
  assert.equal(decision.action, 0);
  assert.equal(typeof decision.rngP0, "string");
  assert.equal(typeof decision.rngP1, "string");
  recovered.terminate();
});

test("the generation token rejects operations from a previous setup", () => {
  const state = createPlayState();
  const generation = state.generation;
  assert.equal(isCurrent(state, generation), true);
  resetForSetup(state);
  assert.equal(isCurrent(state, generation), false);
  assert.equal(isCurrent(state, state.generation), true);
});
