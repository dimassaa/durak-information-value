import assert from "node:assert/strict";
import { test } from "node:test";

import {
  opponentHandDescriptors,
  playerHandDescriptors,
  tableDescriptors,
} from "../assets/js/board-render.js";
import { ATTACK, BEAT, STOP, packAction } from "../assets/js/rules.js";

function view(overrides = {}) {
  return {
    deckSize: 36,
    hand: [0, 1, 2],
    legal: [packAction(ATTACK, 0), packAction(STOP)],
    opponentHandSize: 5,
    table: { attacks: [4], defenses: [8] },
    ...overrides,
  };
}

test("the opponent hand is only backs with the exact size", () => {
  const descriptors = opponentHandDescriptors(view());

  assert.equal(descriptors.length, 5);
  for (const descriptor of descriptors) {
    assert.deepEqual(descriptor, { kind: "back" });
    assert.deepEqual(Object.keys(descriptor), ["kind"]);
  }

  const serialized = JSON.stringify(descriptors);
  assert.doesNotMatch(serialized, /"card"|"label"|"name"|"sprite"/);
});

test("the opponent hand never exposes ids even if a view carries a hand", () => {
  // Before the game ends viewFor omits opponentHand. If a future view leaks it,
  // the descriptor layer must still refuse to render it.
  const descriptors = opponentHandDescriptors(
    view({ opponentHand: [10, 11, 12, 13, 14] }),
  );
  assert.deepEqual(
    descriptors,
    Array.from({ length: 5 }, () => ({ kind: "back" })),
  );
  assert.doesNotMatch(JSON.stringify(descriptors), /\b(10|11|12|13|14)\b/);
});

test("player hand descriptors carry labels, sprites, and legality", () => {
  const descriptors = playerHandDescriptors(view());

  assert.equal(descriptors.length, 3);
  assert.deepEqual(descriptors[0], {
    card: 0,
    label: "6♠",
    name: "6 of spades",
    sprite: "card_spades_06.png",
    legal: true,
  });
  assert.deepEqual(descriptors[1], {
    card: 1,
    label: "6♥",
    name: "6 of hearts",
    sprite: "card_hearts_06.png",
    legal: false,
  });
  assert.equal(descriptors[2].legal, false);
});

test("legal beat actions mark the matching card legal", () => {
  const descriptors = playerHandDescriptors(
    view({ legal: [packAction(BEAT, 2), packAction(STOP, 0)] }),
  );
  assert.deepEqual(
    descriptors.map((descriptor) => descriptor.legal),
    [false, false, true],
  );
});

test("table descriptors split attacks and defenses with card metadata", () => {
  const table = tableDescriptors(view());

  assert.equal(table.attacks.length, 1);
  assert.equal(table.defenses.length, 1);
  assert.deepEqual(table.attacks[0], {
    card: 4,
    label: "7♠",
    name: "7 of spades",
    sprite: "card_spades_07.png",
  });
  assert.equal(table.defenses[0].card, 8);
  assert.equal(table.defenses[0].label, "8♠");
  assert.equal(table.defenses[0].name, "8 of spades");
  assert.equal(table.defenses[0].sprite, "card_spades_08.png");
});
