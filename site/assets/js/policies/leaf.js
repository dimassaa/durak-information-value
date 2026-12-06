/**
 * The leaf transition: depth-1 and depth-2 search arithmetic with no second
 * game state.
 *
 * A direct port of `durak/leaf.py`. `evaluate` reads five things -- each hand's
 * size, trump count and high-card count, the attacker, and whether the draw pile
 * is empty -- so the search needs that *arithmetic*, not a mutable `GameState`.
 * Every function here works on copies made by `prepare`, which is what makes
 * "the search does not modify the state" true at depth 2 as well as depth 1.
 *
 * Shapes that are easy to get backwards, and where each came from
 * ---------------------------------------------------------------
 * * `STOP` sends the table to the discard and grows neither hand; `TAKE` fills
 *   the defender's hand. Both end the round and both refill. The two differ only
 *   in which hand grew.
 * * Refill happens on round end only, never on ATTACK, THROW or BEAT.
 * * Draw order is previous attacker first, and a hand is never discarded down:
 *   a player holding twelve cards draws nothing.
 * * A ply that empties a hand ends the game *before* the opponent responds and
 *   before any refill could hand back six cards.
 * * The pile is a hypothesis consumed from the END. `deckHypotheses` therefore
 *   stores the next hypothesised card last.
 */

import { beats, rankOf, suitOf } from "../cards.js";
import {
  ATTACK,
  BEAT,
  HAND_CAPACITY,
  HAND_TARGET,
  STOP,
  TAKE,
  THROW,
  THROWIN_CAP,
} from "../rules.js";

/** Rank offset at or above which a card is "high", from `evaluation.HIGH_RANK`. */
export const HIGH_RANK = 5;

/** (cards, trumps, high cards) for a live hand array. */
function handStats(hand, trump) {
  let trumps = 0;
  let high = 0;
  for (const card of hand) {
    if (suitOf(card) === trump) {
      trumps += 1;
    }
    if (rankOf(card) >= HIGH_RANK) {
      high += 1;
    }
  }
  return { cards: hand.length, trumps, high };
}

/**
 * Drop `card` from a hand in place, compacting the rest.
 *
 * Throwing on a missing card is deliberate: every ply is enumerated from the
 * same hand, so absence means the enumeration and the transition disagree. A
 * silent no-op would hide exactly that defect in a plausible leaf score.
 */
function removeCard(hand, card) {
  const index = hand.indexOf(card);
  if (index === -1) {
    throw new Error(`leaf tried to remove card ${card} that is not in the hand`);
  }
  hand.splice(index, 1);
}

/**
 * One ply as arithmetic. Mutates the local hands, table and defenses.
 *
 * Role-general: `player` is the *acting* player, not necessarily the attacker,
 * so the same body is an attack or throw and a beat or take, in either seat and
 * at any ply.
 *
 * @returns {{roundEnds: boolean, gameOver: boolean}}
 */
function applyPly(kind, card, actorAttacks, actorIsPlayer, mine, theirs, table, defenses) {
  let roundEnds = false;
  let gameOver = false;

  if (actorAttacks) {
    if (kind === STOP) {
      // The table goes to the discard and no hand grows; the cards leave play.
      roundEnds = true;
    } else if (kind === ATTACK || kind === THROW) {
      const hand = actorIsPlayer ? mine : theirs;
      removeCard(hand, card);
      table.push(card);
      if (hand.length === 0) {
        gameOver = true;
      }
    } else {
      throw new Error(`an attacking player cannot play kind ${kind}`);
    }
  } else if (kind === TAKE) {
    // The defender picks the table up: attacks first, then defenses, into
    // *their* hand. Crediting these to the opponent is the defect Stage 12
    // fixed, because the card-count term would then reward taking.
    const hand = actorIsPlayer ? mine : theirs;
    for (const attack of table) {
      hand.push(attack);
    }
    for (const defense of defenses) {
      hand.push(defense);
    }
    roundEnds = true;
  } else if (kind === BEAT) {
    const hand = actorIsPlayer ? mine : theirs;
    removeCard(hand, card);
    defenses.push(card);
    if (hand.length === 0) {
      gameOver = true;
    }
  } else {
    throw new Error(`a defending player cannot play kind ${kind}`);
  }

  return { roundEnds, gameOver };
}

/**
 * Top `hand` up to `HAND_TARGET` from the END of the hypothesised pile.
 *
 * Never discards down. Consuming from the end is a convention the hypothesis
 * builder must share: the next card is last.
 */
function refillOne(hand, deck, deckLen) {
  while (hand.length < HAND_TARGET && deckLen > 0 && hand.length < HAND_CAPACITY) {
    hand.push(deck[deckLen - 1]);
    deckLen -= 1;
  }
  return deckLen;
}

/**
 * Refill both hands in the previous attacker's draw order, then apply the role
 * rule.
 *
 * A TAKE does NOT flip the acting player's attacking role: the defender took,
 * so the original attacker still attacks. Every other round ending flips it.
 */
function refillAndRoles(mine, theirs, deck, deckLen, playerAttacks, roundEndKind) {
  let remaining = deckLen;
  if (playerAttacks) {
    remaining = refillOne(mine, deck, remaining);
    remaining = refillOne(theirs, deck, remaining);
  } else {
    remaining = refillOne(theirs, deck, remaining);
    remaining = refillOne(mine, deck, remaining);
  }

  if (roundEndKind !== TAKE) {
    playerAttacks = !playerAttacks;
  }
  return { deckLen: remaining, playerAttacks };
}

/**
 * The five weighted differentials of `evaluate`, from hands and scalars.
 *
 * No transfer correction: cards picked up are already penalised because the
 * taker's hand grows and the opponent's shrinks. `moved` stayed in the Python
 * signature only for the differential test; it changes no value here.
 */
function finish(mine, theirs, trump, player, deckLen, playerAttacks, weights) {
  const statsP = handStats(mine, trump);
  const statsO = handStats(theirs, trump);

  let value = weights[0] * (statsO.cards - statsP.cards);
  value += weights[1] * (statsP.trumps - statsO.trumps);
  value += weights[2] * (statsP.high - statsO.high);
  value += weights[3] * (playerAttacks ? 1.0 : -1.0);
  if (deckLen === 0) {
    value += weights[4] * (statsP.cards - statsO.cards);
  }
  return value;
}

/** The local working copy of a position. The stand-in for a second state. */
function prepare(state, player, handP, handO, hypoDeck) {
  return {
    mine: handP.slice(),
    theirs: handO.slice(),
    table: state.tableAttacks.slice(0, state.tableAttackCount),
    defenses: state.tableDefenses.slice(0, state.tableDefenseCount),
    deck: hypoDeck.slice(),
    deckLen: hypoDeck.length,
    playerAttacks: state.attacker === player,
  };
}

/**
 * `evaluate`'s value after `nplies` plies: `player`, the opponent, `player`, ...
 *
 * The ply sequence is determined by parity, so no role is threaded through the
 * call. A ply that empties a hand ends the game at once; a ply that ends the
 * round stops the sequence; the refill happens once, at the end, and only if
 * the round ended. An empty sequence is not meaningful and returns 0.
 *
 * @param {object} state live engine state, read-only
 * @param {0|1} player acting seat
 * @param {number} nplies number of plies to apply
 * @param {number[]} kinds action kinds, one per ply
 * @param {number[]} cards card ids, one per ply
 * @param {number[]} handP acting player's hand (compact)
 * @param {number[]} handO opponent's hypothesised hand (compact)
 * @param {number[]} hypoDeck hypothesised draw pile, next card LAST
 * @param {number[]} weights five evaluation weights
 * @returns {number}
 */
export function leafProfileAfterN(
  state,
  player,
  nplies,
  kinds,
  cards,
  handP,
  handO,
  hypoDeck,
  weights,
) {
  if (nplies <= 0) {
    return 0.0;
  }

  const trump = state.trump;
  const prepared = prepare(state, player, handP, handO, hypoDeck);
  const { mine, theirs, table, defenses, deck } = prepared;
  let { deckLen, playerAttacks } = prepared;

  let roundEnds = false;
  let roundEndKind = 0;

  for (let ply = 0; ply < nplies; ply += 1) {
    const mineTurn = ply % 2 === 0;
    const actorAttacks = mineTurn ? playerAttacks : !playerAttacks;
    const result = applyPly(
      kinds[ply],
      cards[ply],
      actorAttacks,
      mineTurn,
      mine,
      theirs,
      table,
      defenses,
    );
    roundEnds = result.roundEnds;
    roundEndKind = kinds[ply];

    if (result.gameOver) {
      return finish(mine, theirs, trump, player, deckLen, playerAttacks, weights);
    }
    if (roundEnds) {
      break;
    }
  }

  if (roundEnds) {
    const refilled = refillAndRoles(
      mine,
      theirs,
      deck,
      deckLen,
      playerAttacks,
      roundEndKind,
    );
    deckLen = refilled.deckLen;
    playerAttacks = refilled.playerAttacks;
  }

  return finish(mine, theirs, trump, player, deckLen, playerAttacks, weights);
}

/** Whether `card` may be added to the local table, mirroring `rules._throwin_legal`. */
function throwinLegalIn(card, table, defenses, defenderSize, defenseRanks) {
  if (defenses.length < table.length) {
    return false;
  }

  let limit = defenderSize;
  if (limit > THROWIN_CAP) {
    limit = THROWIN_CAP;
  }
  if (table.length + 1 > limit) {
    return false;
  }

  const cardRank = rankOf(card);
  for (const attack of table) {
    if (rankOf(attack) === cardRank) {
      return true;
    }
  }
  if (defenseRanks) {
    for (const defense of defenses) {
      if (rankOf(defense) === cardRank) {
        return true;
      }
    }
  }
  return false;
}

/** Every legal throw-in in `hand`, in hand order, written from index 0. */
function writeThrowins(hand, table, defenses, defenderSize, defenseRanks, outKinds, outCards) {
  let count = 0;
  for (const card of hand) {
    if (throwinLegalIn(card, table, defenses, defenderSize, defenseRanks)) {
      outKinds[count] = THROW;
      outCards[count] = card;
      count += 1;
    }
  }
  return count;
}

/**
 * The legal moves of whoever is to move after `nplies` plies. Returns how many.
 *
 * Parity picks the actor: after an odd count it is the opponent, after an even
 * count it is `player`. That is what makes the search's mutual recursion work
 * without a second state.
 *
 * @param {object} state live engine state, read-only
 * @param {0|1} player acting seat
 * @param {number} nplies plies already chosen
 * @param {number[]} inKinds chosen kinds
 * @param {number[]} inCards chosen cards
 * @param {number[]} handP acting player's hand (compact)
 * @param {number[]} handO opponent's hypothesised hand (compact)
 * @param {number[]} hypoDeck hypothesised draw pile, next card LAST
 * @param {number[]} outKinds receives the legal kinds
 * @param {number[]} outCards receives the legal cards
 * @returns {number} how many moves were written
 */
export function pliesAfter(
  state,
  player,
  nplies,
  inKinds,
  inCards,
  handP,
  handO,
  hypoDeck,
  outKinds,
  outCards,
) {
  const trump = state.trump;
  const defenseRanks = Boolean(state.throwinDefenseRanks);
  const prepared = prepare(state, player, handP, handO, hypoDeck);
  const { mine, theirs, table, defenses, playerAttacks } = prepared;

  for (let ply = 0; ply < nplies; ply += 1) {
    const mineTurn = ply % 2 === 0;
    const actorAttacks = mineTurn ? playerAttacks : !playerAttacks;
    const result = applyPly(
      inKinds[ply],
      inCards[ply],
      actorAttacks,
      mineTurn,
      mine,
      theirs,
      table,
      defenses,
    );
    if (result.roundEnds || result.gameOver) {
      return 0;
    }
  }

  const nextIsPlayer = nplies % 2 === 0;
  const nextHand = nextIsPlayer ? mine : theirs;
  const nextSize = nextHand.length;
  const defenderSize = nextIsPlayer ? theirs.length : mine.length;
  const nextAttacks = nextIsPlayer ? playerAttacks : !playerAttacks;

  let count = 0;
  if (nextAttacks) {
    if (table.length === 0) {
      // A fresh round: any card opens it. Reachable only after a refill.
      for (let i = 0; i < nextSize; i += 1) {
        outKinds[count] = ATTACK;
        outCards[count] = nextHand[i];
        count += 1;
      }
      return count;
    }

    count = writeThrowins(
      nextHand,
      table,
      defenses,
      defenderSize,
      defenseRanks,
      outKinds,
      outCards,
    );
    if (table.length === defenses.length) {
      outKinds[count] = STOP;
      outCards[count] = 0;
      count += 1;
    }
    return count;
  }

  // The defender owes an answer to the newest unanswered attack.
  const target = table[defenses.length];
  for (let i = 0; i < nextSize; i += 1) {
    const card = nextHand[i];
    if (beats(card, target, trump)) {
      outKinds[count] = BEAT;
      outCards[count] = card;
      count += 1;
    }
  }
  outKinds[count] = TAKE;
  outCards[count] = 0;
  return count + 1;
}

/**
 * Cards in a *hypothesised* hand that beat `target`, never truncated.
 *
 * Dropping a beater would make the opponent look weaker than the rules allow,
 * which biases the search toward attacking and looks like strength.
 *
 * @param {number[]} hand compact hand array
 * @param {number} trump trump suit index
 * @param {number} target card being beaten
 * @returns {number[]}
 */
export function replyCardsIn(hand, trump, target) {
  const out = [];
  for (const card of hand) {
    if (beats(card, target, trump)) {
      out.push(card);
    }
  }
  return out;
}
