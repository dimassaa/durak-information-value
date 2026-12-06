import assert from "node:assert/strict";
import { test } from "node:test";

import { chooseAction, STRATEGY_RANDOM } from "../assets/js/engine.js";
import { legalActions, unpackAction } from "../assets/js/rules.js";
import { createSession } from "../assets/js/session.js";

/** The exact public view keys before the end-of-game reveal. */
const VIEW_KEYS = [
  "attacker",
  "bothHaveTrumps",
  "canAct",
  "currentPlayer",
  "deckLen",
  "deckSize",
  "discard",
  "firstAttackerRandomFallback",
  "hand",
  "initialDeck",
  "legal",
  "opponentHandSize",
  "redeals",
  "roundIdx",
  "table",
  "trump",
  "trumpCard",
  "winner",
].sort();

/**
 * A decide stub that always takes the first legal action and reports the RNG
 * state unchanged. Legality is computed on the clone, exactly like the worker
 * would: the session never hands over its live state.
 */
async function firstLegal(clone, player) {
  return {
    action: legalActions(clone, player)[0],
    rngP0: clone.rngP0.toString(),
    rngP1: clone.rngP1.toString(),
  };
}

/** Drive the human seat with `firstLegal` until the game is over. */
async function playToEnd(session) {
  let snapshot = await session.start();
  let guard = 0;
  while (!snapshot.over) {
    snapshot = await session.humanMove(snapshot.view.legal[0]);
    guard += 1;
    if (guard > 100_000) {
      throw new Error("game did not finish");
    }
  }
  return snapshot;
}

test("a model action is applied until it is the human's turn", async () => {
  // P1 opens, so the model loop must run before yielding control to the human.
  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: firstLegal,
    firstAttackerOverride: 1,
  });
  const { events, view, over } = await session.start();

  assert.equal(over, false, "the fixture game ended on the opening");
  assert.equal(view.currentPlayer, 0, "control did not return to the human");
  assert.ok(events.length > 0, "the model opening was not applied");
  for (const event of events) {
    assert.equal(event.actor, 1);
    assert.equal(typeof event.action, "number");
    const { kind, card } = unpackAction(event.action);
    assert.equal(event.kind, kind);
    assert.equal(event.card, card);
  }
});

test("start on a human opening applies nothing and returns the human's turn", async () => {
  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: firstLegal,
    firstAttackerOverride: 0,
  });
  const { events, view, over } = await session.start();

  assert.equal(over, false);
  assert.deepEqual(events, []);
  assert.equal(view.currentPlayer, 0);
  assert.equal(view.canAct, true);
  assert.ok(view.legal.length > 0, "the opening turn has no legal actions");
});

test("a live RANDOM model advances its stream across model turns", async () => {
  const seen = [];
  async function randomDecide(clone) {
    const before = clone.rngP1;
    // The real policy advances the clone's stream; the session must adopt it.
    const action = chooseAction(clone, 1, STRATEGY_RANDOM, 0);
    const after = clone.rngP1;
    seen.push({ before, after });
    return { action, rngP0: clone.rngP0.toString(), rngP1: after.toString() };
  }

  const session = createSession({
    opponentId: STRATEGY_RANDOM,
    seed: 1,
    decide: randomDecide,
    firstAttackerOverride: 1,
  });
  let snapshot = await session.start();
  let guard = 0;
  while (seen.length < 2 && !snapshot.over) {
    snapshot = await session.humanMove(snapshot.view.legal[0]);
    guard += 1;
    if (guard > 1_000) {
      throw new Error("too many human moves for two model turns");
    }
  }

  assert.ok(seen.length >= 2, `only ${seen.length} model turns were played`);
  assert.notEqual(seen[0].before, seen[0].after, "RANDOM did not advance its stream");
  assert.equal(seen[1].before, seen[0].after, "the second turn reused the first turn's stream");
  assert.notEqual(seen[1].before, seen[1].after, "the second turn did not advance its stream");
});

test("the session adopts the worker's advanced rng state", async () => {
  const seen = [];
  async function stubDecide(clone) {
    seen.push(clone);
    return {
      action: legalActions(clone, 1)[0],
      rngP0: "123",
      rngP1: "456",
    };
  }

  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: stubDecide,
    firstAttackerOverride: 1,
  });
  const started = await session.start();
  assert.equal(started.over, false, "the opening unexpectedly ended the game");
  assert.notEqual(seen[0].rngP1, 456n, "the stub's clone started already adopted");

  // The adoption becomes observable on the next decision's clone.
  await session.humanMove(started.view.legal[0]);

  assert.equal(seen.length > 1, true, "the human move did not hand back to the model");
  assert.equal(seen[1].rngP0, 123n, "the next decision did not see the adopted rngP0");
  assert.equal(seen[1].rngP1, 456n, "the next decision did not see the adopted rngP1");
});

test("the human view never contains the opponent's hand before the game ends", async () => {
  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: firstLegal,
    firstAttackerOverride: 1,
  });
  const { view, over } = await session.start();

  assert.equal(over, false, "the fixture game ended too early to test hiding");
  assert.equal(view.opponentHand, undefined);
  assert.equal("hands" in view, false);
  // An exact allowlist is stronger than scanning for a known bad field: any
  // future key that carries opponent cards fails here by construction.
  assert.deepEqual(Object.keys(view).sort(), VIEW_KEYS);
  assert.equal(typeof view.opponentHandSize, "number");
  assert.ok(view.opponentHandSize > 0, "the opponent's hand size is not visible");

  // No serialized form of the view may carry the opponent's cards at all.
  const serialized = JSON.stringify(view);
  assert.equal(serialized.includes('"opponentHand"'), false, "leaked opponent hand");
});

test("the result reveals both hands only after the game ends", async () => {
  const session = createSession({ opponentId: 3, seed: 1, decide: firstLegal });

  assert.throws(() => session.result(), /not over|game is over/i);

  const snapshot = await playToEnd(session);
  assert.equal(snapshot.over, true);

  const result = session.result();
  const finalView = session.view();
  assert.equal(result.winner, finalView.winner);
  assert.notEqual(result.winner, -1);
  assert.deepEqual(result.yourHand, finalView.hand);
  assert.deepEqual(result.opponentHand, finalView.opponentHand);
  assert.equal(result.opponentHand.length, finalView.opponentHandSize);
  assert.equal(result.seed, 1);
  assert.equal(result.opponentId, 3);
  assert.equal(result.deckSize, 36);
});

test("humanMove rejects an out-of-turn or illegal action", async () => {
  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: firstLegal,
    firstAttackerOverride: 1,
  });
  const started = await session.start();
  assert.equal(started.over, false);
  assert.equal(started.view.currentPlayer, 0);

  // The model owns the opening, so the human cannot pre-empt it.
  const opening = createSession({
    opponentId: 3,
    seed: 1,
    decide: firstLegal,
    firstAttackerOverride: 1,
  });
  // Consume nothing: start() has not run, so P1 is still the acting player.
  await assert.rejects(opening.humanMove(2), /not your turn/);

  await assert.rejects(session.humanMove(-1), /illegal/);
});

test("an illegal model action is rejected loudly", async () => {
  async function badDecide(clone) {
    return { action: -1, rngP0: clone.rngP0.toString(), rngP1: clone.rngP1.toString() };
  }

  const session = createSession({
    opponentId: 3,
    seed: 1,
    decide: badDecide,
    firstAttackerOverride: 1,
  });

  await assert.rejects(session.start(), /-1/);
});

test("start refuses to run a finished game", async () => {
  const session = createSession({ opponentId: 3, seed: 1, decide: firstLegal });
  await playToEnd(session);
  await assert.rejects(session.start(), /over/i);
});
