import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  canonicalState,
  fromCanonicalState,
} from "../assets/js/rules.js";
import { unseenCards } from "../assets/js/policies/particle.js";
import {
  INFO_PARTICLES,
  INFO_TRUTH,
  SEARCH_DEPTH,
  WEIGHTS,
  deckHypotheses,
  expectimax,
  policySearch,
} from "../assets/js/policies/search.js";

const fixture = JSON.parse(
  readFileSync(new URL("./fixtures/search-vectors.json", import.meta.url), "utf8"),
);

test("fixed search vectors match python", () => {
  assert.equal(INFO_PARTICLES, 1);
  assert.equal(INFO_TRUTH, 2);
  assert.ok(fixture.cases.length >= 20, "fewer than twenty search vectors");

  for (const c of fixture.cases) {
    const state = fromCanonicalState(c.state);
    assert.equal(state.rngP1, BigInt(c.rngP1), "recorded stream is not state.rngP1");

    const action = policySearch(state, 1, c.infoMode);
    assert.equal(
      action,
      c.action,
      `${c.name ?? `${c.infoMode}-${c.deckSize}`}: search action`,
    );
  }
});

test("vectors cover both arms, both decks, and an arm disagreement", () => {
  const decks = new Set(fixture.cases.map((c) => c.state.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);
  assert.deepEqual(
    [...new Set(fixture.cases.map((c) => c.infoMode))].sort((a, b) => a - b),
    [INFO_PARTICLES, INFO_TRUTH],
  );

  // A disagreement is the only direct evidence that the two arms are not the
  // same function reading the same input. Locate it as a pair of cases over the
  // same canonical position with different information modes.
  const byState = new Map();
  for (const c of fixture.cases) {
    const key = JSON.stringify(canonicalState(fromCanonicalState(c.state)));
    const rows = byState.get(key) ?? [];
    rows.push(c);
    byState.set(key, rows);
  }
  const found = [...byState.values()].some((rows) => {
    const modes = new Set(rows.map((c) => c.infoMode));
    const actions = new Set(rows.map((c) => c.action));
    return modes.has(INFO_PARTICLES) && modes.has(INFO_TRUTH) && actions.size > 1;
  });
  assert.ok(found, "no position where the two search arms choose differently");
});

test("search does not modify the state", () => {
  for (const c of fixture.cases) {
    const state = fromCanonicalState(c.state);
    const before = JSON.stringify(canonicalState(state));

    policySearch(state, 1, INFO_PARTICLES);
    policySearch(state, 1, INFO_TRUTH);

    const after = JSON.stringify(canonicalState(state));
    assert.equal(after, before, `${c.name ?? c.deckSize}: policySearch mutated the state`);
  }
});

test("deck hypotheses are the compact pile", () => {
  const pinned = fixture.compactPile;
  assert.ok(pinned, "search-vectors.json carries no compactPile case");

  const state = fromCanonicalState(pinned.state);
  const player = pinned.player;
  const opponent = 1 - player;
  const particles = pinned.particles.map((row) => row.slice());

  const { decks } = deckHypotheses(state, particles, player, BigInt(pinned.rngState));

  // The exact shared order is pinned, so a padded, truncated, or reversed pile
  // cannot pass on shape alone.
  assert.deepEqual(decks, pinned.decks, "deck hypotheses drift from python");

  const unseen = unseenCards(state, opponent);
  const handSize = particles[0].length;
  assert.equal(handSize, state.handSizes[opponent]);

  for (let i = 0; i < particles.length; i += 1) {
    const claimed = new Set(particles[i]);
    const allowed = new Set(unseen.filter((card) => !claimed.has(card)));

    assert.equal(
      decks[i].length,
      unseen.length - handSize,
      "deck width is not n_unseen - hand_size",
    );
    assert.equal(decks[i].length, allowed.size, "deck length is not the unclaimed set");
    assert.ok(
      decks[i].length < unseen.length,
      "padding the pile back to the unseen width would read zeros as cards",
    );

    for (const card of decks[i]) {
      assert.ok(allowed.has(card), `card ${card} is not unclaimed by particle ${i}`);
    }
  }

  const action = expectimax(state, player, particles, decks, WEIGHTS, SEARCH_DEPTH);
  assert.equal(action, pinned.action, "expectimax on the pinned pile disagrees with python");
});
