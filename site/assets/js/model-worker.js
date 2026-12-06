/**
 * The model side of the UI↔worker boundary.
 *
 * The worker receives a canonical state, rebuilds a live copy, chooses, and
 * returns the packed action together with its post-decision RNG streams as
 * decimal strings (they exceed 2**53). The session adopts those streams, so the
 * main thread and the worker never share a live object or a stale stream.
 *
 * On the main thread `self` is `window`, so the entry guard must test for a
 * dedicated-worker scope; otherwise importing this module from `game-ui.js`
 * would silently replace the page's `onmessage` handler.
 */

import { chooseAction } from "./engine.js";
import { fromCanonicalState } from "./rules.js";
import { infoModeFor } from "./strategy-map.js";

/**
 * Answer one worker message; never throw, so a bad request becomes a protocol
 * error instead of an unhandled rejection inside the worker.
 *
 * @param {object} message `{type:"choose", requestId, state, strategyId, infoMode}`
 * @param {Function} [choose=chooseAction] injection point for tests
 * @returns {{type: "action", requestId: number, action: number,
 *   rngP0: string, rngP1: string} | {type: "error", requestId: *, message: string}}
 */
export function handleModelRequest(message, choose = chooseAction) {
  try {
    if (message?.type !== "choose") {
      throw new Error("unsupported message type");
    }
    // The mode is a property of the strategy, not a caller choice: passing the
    // wrong mode would silently run one SEARCH arm as the other.
    const infoMode = infoModeFor(message.strategyId);
    if (message.infoMode !== undefined && message.infoMode !== infoMode) {
      throw new Error(
        `info mode ${message.infoMode} does not match strategy ${message.strategyId} (mode ${infoMode})`,
      );
    }
    const state = fromCanonicalState(message.state);
    const action = choose(state, 1, message.strategyId, infoMode);
    return {
      type: "action",
      requestId: message.requestId,
      action,
      rngP0: state.rngP0.toString(),
      rngP1: state.rngP1.toString(),
    };
  } catch (error) {
    return {
      type: "error",
      requestId: message?.requestId,
      message: String(error?.message ?? error),
    };
  }
}

if (
  typeof DedicatedWorkerGlobalScope !== "undefined" &&
  self instanceof DedicatedWorkerGlobalScope
) {
  self.onmessage = (event) => self.postMessage(handleModelRequest(event.data));
}
