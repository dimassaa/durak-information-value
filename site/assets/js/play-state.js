/**
 * Small, testable pieces of play-page state: the generation token that makes a
 * stale async operation harmless, and the reset used when returning to setup.
 */

export function createPlayState(overrides = {}) {
  return {
    generation: 0,
    session: null,
    view: null,
    result: null,
    busy: false,
    fatal: null,
    ...overrides,
  };
}

/** Invalidate every in-flight operation and clear the game state. */
export function resetForSetup(state) {
  state.generation += 1;
  state.session = null;
  state.view = null;
  state.result = null;
  state.busy = false;
  state.fatal = null;
  return state.generation;
}

/** Whether an operation started at `generation` may still touch the UI. */
export function isCurrent(state, generation) {
  return state.generation === generation;
}
