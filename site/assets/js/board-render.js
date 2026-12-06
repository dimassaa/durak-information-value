/**
 * Pure descriptors for the play board.
 *
 * The DOM layer turns these into elements; this module never touches the DOM.
 * Keeping the descriptors separate is what makes the hidden-hand guarantee
 * testable: before the game ends there is no card, label, name, or sprite to
 * render for seat 1.
 */

import { cardLabel, cardName, cardSprite } from "./cards.js";
import { ATTACK, BEAT, THROW, unpackAction } from "./rules.js";

/** The metadata every face-up card needs. */
function cardDescriptor(card, deckSize) {
  return {
    card,
    label: cardLabel(card, deckSize),
    name: cardName(card, deckSize),
    sprite: cardSprite(card, deckSize),
  };
}

/**
 * Face-down opponent cards.
 *
 * Deliberately ignores any `opponentHand` on the view: the reveal is rendered
 * from the result panel, never from a live view.
 *
 * @param {object} view the human view from `viewFor`
 * @returns {Array<{kind: "back"}>} one descriptor per opponent card
 */
export function opponentHandDescriptors(view) {
  return Array.from({ length: view.opponentHandSize }, () => ({ kind: "back" }));
}

/**
 * The human hand with card metadata and whether a legal action targets it.
 *
 * @param {object} view the human view from `viewFor`
 * @returns {Array<{card: number, label: string, name: string, sprite: string,
 *   legal: boolean}>}
 */
export function playerHandDescriptors(view) {
  const legalCards = new Set();
  for (const action of view.legal ?? []) {
    const { kind, card } = unpackAction(action);
    if (kind === ATTACK || kind === THROW || kind === BEAT) {
      legalCards.add(card);
    }
  }

  return view.hand.map((card) => ({
    ...cardDescriptor(card, view.deckSize),
    legal: legalCards.has(card),
  }));
}

/**
 * The table split into attacks and defenses, in table order.
 *
 * @param {object} view the human view from `viewFor`
 * @returns {{attacks: object[], defenses: object[]}}
 */
export function tableDescriptors(view) {
  return {
    attacks: view.table.attacks.map((card) => cardDescriptor(card, view.deckSize)),
    defenses: view.table.defenses.map((card) => cardDescriptor(card, view.deckSize)),
  };
}
