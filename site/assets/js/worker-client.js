/**
 * Main-thread client for the model worker.
 *
 * Kept separate from the DOM controller so the failure and recovery path is
 * testable in Node without a browser. A missing `Worker` or a worker error is a
 * hard error object; callers must not fall back to a synchronous search.
 */

import { canonicalState } from "./rules.js";

/**
 * @param {object} [options]
 * @param {typeof Worker|null} [options.WorkerClass] injectable for tests
 * @param {(message: string) => void} [options.onFailure]
 * @param {Performance} [options.performanceApi]
 * @returns {{error: string}|{error: null, decide: Function, terminate: Function}}
 */
export function createModelWorker({
  WorkerClass = globalThis.Worker,
  onFailure = () => {},
  performanceApi = globalThis.performance,
} = {}) {
  if (!WorkerClass) {
    return {
      error:
        "This page needs a Web Worker. Serve the site over HTTP (python -m http.server 8000 -d site) in a modern browser.",
    };
  }

  let worker;
  try {
    worker = new WorkerClass(new URL("./model-worker.js", import.meta.url), {
      type: "module",
    });
  } catch (error) {
    return {
      error: `The model worker could not start: ${String(error?.message ?? error)}. Serve the site over HTTP.`,
    };
  }

  const pending = new Map();
  let nextRequestId = 0;

  const client = {
    error: null,
    decide(stateClone, player, strategyId, infoMode) {
      const requestId = ++nextRequestId;
      const startMark = `durak-model-start-${requestId}`;
      performanceApi?.mark(startMark);

      return new Promise((resolve, reject) => {
        pending.set(requestId, { resolve, reject, startMark });
        try {
          worker.postMessage({
            type: "choose",
            requestId,
            state: canonicalState(stateClone),
            strategyId,
            infoMode,
          });
        } catch (error) {
          pending.delete(requestId);
          reject(error);
        }
      });
    },
    terminate() {
      worker.terminate();
    },
  };

  const rejectAll = (message) => {
    client.error = message;
    for (const entry of pending.values()) {
      entry.reject(new Error(message));
    }
    pending.clear();
    onFailure(message);
  };

  worker.addEventListener("message", (event) => {
    const message = event.data;
    const entry = pending.get(message?.requestId);
    if (!entry) {
      return;
    }
    pending.delete(message.requestId);

    const endMark = `durak-model-end-${message.requestId}`;
    performanceApi?.mark(endMark);
    performanceApi?.measure(
      `durak-model-decision-${message.requestId}`,
      entry.startMark,
      endMark,
    );

    if (message.type === "error") {
      entry.reject(new Error(message.message));
      return;
    }
    entry.resolve({
      action: message.action,
      rngP0: message.rngP0,
      rngP1: message.rngP1,
    });
  });

  worker.addEventListener("error", (event) => {
    rejectAll(
      `The model worker failed: ${event.message || "unknown error"}. Serve the site over HTTP.`,
    );
  });

  return client;
}
