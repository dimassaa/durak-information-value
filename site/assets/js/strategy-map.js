/**
 * The strategies the browser exposes, and the information mode each one reads.
 *
 * `infoMode` mirrors `durak.runner.info_modes_for` exactly: it is the
 * experimental variable, not a UI hint. In particular CONSERVATIVE is mode 0
 * (NONE) even though it infers from the particle filter internally.
 *
 * `knowledge` is a separate presentation label describing what the player sees
 * in the interface; it must not be used to select a policy's information source.
 */

export const PLAYABLE_STRATEGIES = {
  2: { name: "RANDOM", infoMode: 0, knowledge: "none" },
  3: { name: "GREEDY", infoMode: 0, knowledge: "none" },
  4: { name: "CONSERVATIVE", infoMode: 0, knowledge: "infers" },
  5: { name: "SEARCH_UNIFORM", infoMode: 1, knowledge: "infers" },
  6: { name: "SEARCH_INFORMED", infoMode: 2, knowledge: "hand" },
  10: { name: "SUITS", infoMode: 3, knowledge: "suits" },
};

/** The information mode for a playable strategy, or a loud error for an unknown id. */
export function infoModeFor(strategyId) {
  const entry = PLAYABLE_STRATEGIES[strategyId];
  if (entry === undefined) {
    throw new RangeError(`strategy ${strategyId} is not playable in the browser`);
  }
  return entry.infoMode;
}
