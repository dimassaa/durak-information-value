import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { fromCanonicalState } from "../assets/js/rules.js";
import {
  distinctHypotheses,
  drawParticles,
  marginalsAndEntropy,
  priorParticles,
  unseenCards,
} from "../assets/js/policies/particle.js";

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/particles.json", import.meta.url), "utf8"),
);

// A stream the fixture does not pin, used only for the coarse statistical check.
const SANITY_STREAM = 12345678901234567890n;

test("uniform prior vectors match python exactly", () => {
  assert.ok(fixtures.vectors.length >= 8, "fewer than eight particle vectors");

  const decks = new Set(fixtures.vectors.map((v) => v.deckSize));
  assert.deepEqual([...decks].sort((a, b) => a - b), [36, 52]);

  for (const v of fixtures.vectors) {
    const state = fromCanonicalState(v.state);
    assert.deepEqual(
      unseenCards(state, v.opponent),
      v.unseen,
      `${v.name}: unseenCards`,
    );

    const handSize = state.handSizes[v.opponent];
    const drawn = drawParticles(v.unseen, handSize, v.k, BigInt(v.rngState));
    assert.deepEqual(drawn.particles, v.particles, `${v.name}: drawParticles`);
    assert.equal(drawn.rngState, BigInt(v.rngStateAfter), `${v.name}: draw stream`);

    const prior = priorParticles(state, v.opponent, v.k, BigInt(v.rngState));
    assert.deepEqual(prior.particles, v.particles, `${v.name}: priorParticles`);
    assert.equal(prior.rngState, BigInt(v.rngStateAfter), `${v.name}: prior stream`);
  }
});

test("a fixture state exercises the card-indexed read", () => {
  // The corrected marginal read indexes by card id, so the fixture must not be
  // able to pass by pairing slot `i` with card id `i` by accident.
  const offset = fixtures.vectors.filter((v) =>
    v.unseen.some((card, index) => card !== index),
  );
  assert.ok(offset.length >= 1, "no vector with unseen[i] !== i");
});

test("prior is size-consistent, from unseen, sorted, and roughly uniform", () => {
  const v = fixtures.vectors[0];
  const state = fromCanonicalState(v.state);
  const unseen = unseenCards(state, v.opponent);
  const handSize = state.handSizes[v.opponent];
  const k = 2000;

  const { particles } = drawParticles(unseen, handSize, k, SANITY_STREAM);
  assert.equal(particles.length, k);

  const allowed = new Set(unseen);
  for (const row of particles) {
    assert.equal(row.length, handSize);
    for (let i = 1; i < row.length; i += 1) {
      assert.ok(row[i - 1] < row[i], "a particle row is not strictly ascending");
    }
    for (const card of row) {
      assert.ok(allowed.has(card), `particle holds a non-unseen card ${card}`);
    }
  }

  const { marginals } = marginalsAndEntropy(particles, unseen, state.initialDeck);
  const expected = handSize / unseen.length;
  for (const card of unseen) {
    assert.ok(
      Math.abs(marginals[card] - expected) < 0.05,
      `marginal for card ${card} is ${marginals[card]}, expected near ${expected}`,
    );
  }
});

test("marginals are card-indexed, not slot-indexed", () => {
  // Card 2 is in both particles, 7 in one, 9 in one. A slot-indexed read would
  // put these frequencies at marginals[0], [1], [2] instead of the card ids.
  const { marginals, entropy } = marginalsAndEntropy(
    [
      [2, 7],
      [2, 9],
    ],
    [2, 7, 9],
    36,
  );

  assert.equal(marginals.length, 36);
  assert.equal(marginals[2], 1);
  assert.equal(marginals[7], 0.5);
  assert.equal(marginals[9], 0.5);
  assert.equal(marginals[0], 0);
  assert.equal(marginals[1], 0);

  // Normalised probabilities 0.5, 0.25, 0.25 -> 1.5 bits.
  assert.ok(Math.abs(entropy - 1.5) < 1e-12, `entropy ${entropy} != 1.5`);
});

test("distinct hypotheses counts unique rows", () => {
  assert.equal(distinctHypotheses([]), 0);
  assert.equal(distinctHypotheses([[1, 2]]), 1);
  assert.equal(distinctHypotheses([[1, 2], [1, 2]]), 1);
  assert.equal(
    distinctHypotheses([
      [1, 2],
      [1, 2],
      [3, 4],
      [3, 4],
      [3, 4],
    ]),
    2,
  );
  assert.equal(distinctHypotheses([[0], [1], [2]]), 3);
});
