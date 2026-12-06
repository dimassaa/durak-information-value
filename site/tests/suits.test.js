import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { suitOf } from "../assets/js/cards.js";
import { unseenCards } from "../assets/js/policies/particle.js";
import { suitParticles } from "../assets/js/policies/particle.js";
import { INFO_SUITS, policySearch } from "../assets/js/policies/search.js";
import { fromCanonicalState } from "../assets/js/rules.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/suits-vectors.json", import.meta.url), "utf8"),
);

// A stream the fixture does not pin, used only for the coarse statistical check.
const SANITY_STREAM = 12345678901234567890n;

function suitCounts(cards) {
  const counts = [0, 0, 0, 0];
  for (const card of cards) {
    counts[suitOf(card)] += 1;
  }
  return counts;
}

test("suit prior vectors match python exactly", () => {
  assert.equal(INFO_SUITS, 3);
  assert.ok(fixtures.vectors.length >= 8, "fewer than eight suit vectors");

  const decks = new Set(fixtures.vectors.map((v) => v.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);

  for (const v of fixtures.vectors) {
    assert.equal(v.k, 20, `${v.name}: recorded k`);
    const state = fromCanonicalState(v.state);

    const drawn = suitParticles(state, v.opponent, v.k, BigInt(v.rngState));
    assert.deepEqual(drawn.particles, v.particles, `${v.name}: suitParticles`);
    assert.equal(drawn.rngState, BigInt(v.rngStateAfter), `${v.name}: draw stream`);
  }
});

test("each particle has the true suit counts, is sorted, and comes from unseen", () => {
  for (const v of fixtures.vectors) {
    const state = fromCanonicalState(v.state);
    const opponent = v.opponent;
    const handSize = state.handSizes[opponent];

    const trueHand = state.hands[opponent].slice(0, handSize);
    const target = suitCounts(trueHand);
    const allowed = new Set(unseenCards(state, opponent));

    for (const row of v.particles) {
      assert.equal(row.length, handSize, `${v.name}: a particle is not hand-sized`);
      assert.deepEqual(
        suitCounts(row),
        target,
        `${v.name}: a particle does not match the observed suit multiset`,
      );

      for (let i = 0; i < row.length; i += 1) {
        assert.ok(allowed.has(row[i]), `${v.name}: card ${row[i]} is not unseen`);
        if (i > 0) {
          assert.ok(row[i - 1] < row[i], `${v.name}: a particle row is not ascending`);
        }
      }
    }
  }
});

test("suit prior is not the truth and is deterministic", () => {
  // Any fixture vector has at least two hands consistent with its suit counts;
  // seed 1's deal is the one Python's own test uses for this claim.
  const v = fixtures.vectors[0];
  const state = fromCanonicalState(v.state);
  const opponent = v.opponent;

  const first = suitParticles(state, opponent, 200, SANITY_STREAM);
  const second = suitParticles(state, opponent, 200, SANITY_STREAM);
  assert.deepEqual(first.particles, second.particles, "the suit prior is not deterministic");
  assert.equal(first.rngState, second.rngState, "the stream advance is not deterministic");
  assert.notEqual(first.rngState, SANITY_STREAM, "the draw did not advance the stream");

  const distinct = new Set(first.particles.map((row) => row.join(",")));
  assert.ok(distinct.size > 1, "every particle is the same hand: the prior collapsed");

  const truth = state.hands[opponent]
    .slice(0, state.handSizes[opponent])
    .sort((a, b) => a - b)
    .join(",");
  assert.ok(
    first.particles.some((row) => row.join(",") !== truth),
    "every particle is the true hand: the prior reused the observation as the answer",
  );
});

test("the SUITS mode is an explicit branch that leaves the game stream alone", () => {
  const v = fixtures.vectors[0];
  const state = fromCanonicalState(v.state);
  const before = [state.rngP0, state.rngP1];

  const action = policySearch(state, 1, INFO_SUITS);
  assert.equal(typeof action, "number");

  // The search's private draw is not the game's randomness.
  assert.deepEqual([state.rngP0, state.rngP1], before, "policySearch wrote the stream back");
});
