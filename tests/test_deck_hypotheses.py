"""Deck hypotheses must be exactly the hypothesised pile, with no padding.

`search_policy._deck_hypotheses` used to allocate ``(k, n_unseen)`` and write only the non-hand cards,
leaving ``hand_size`` trailing zeros. That is not a cosmetic slack: ``leaf._prepare`` takes the array's
length as the pile's length and ``_refill_one`` consumes from the END, so every refill inside the search
drew card id 0. Card id 0 is a real card (rank 0, suit 0), so the defect produced a plausible position
rather than an error -- which is exactly why it needs its own test rather than an invariant.

The contract pinned here:

* shape is ``(k, n_unseen - hand_size)``, dtype ``int16`` -- the width of the real pile as seen by the
  observer, not the whole unseen set;
* each row is the non-hand unseen cards in the ONE shared shuffled order, so the last entry of a row is
  the card the next refill draws;
* the same state, particles and RNG state produce identical arrays.

The shared order is recomputed independently in `_shared_order` from the documented Fisher-Yates pass, so
the row-order assertion does not ask the function under test to testify about itself.
"""

import numpy as np
import pytest

from durak import rules
from durak.actions import ATTACK, TAKE
from durak.cards import rank_of
from durak.evaluation import EVAL_WEIGHTS, HIGH_RANK
from durak.leaf import leaf_profile_after_n
from durak.opponent import _unseen_into, initial_particles
from durak.rng import RngStream, next_below
from durak.strategies.search_policy import _deck_hypotheses, _truth_particles
from tests.support import card_at, legal_state, random_position


def _unseen(state, observer):
    """The observer's unseen cards, ascending -- `_unseen_into` without the fixed-size buffer."""
    buffer = np.empty(int(state.initial_deck), dtype=np.int16)
    count = int(_unseen_into(state, observer, buffer))
    return [int(c) for c in buffer[:count]]


def _shared_order(state, observer, rng_state):
    """The one shuffled unseen order, recomputed independently of `_deck_hypotheses`.

    Same Fisher-Yates pass over the same stream: one shuffle per decision, shared by every particle.
    Recomputed rather than read back from the function under test because the property being pinned is
    that each row IS a filter of this order; asking the function for the order would make the assertion
    vacuous.
    """
    order = _unseen(state, observer)
    stream = RngStream(int(rng_state))
    for i in range(len(order) - 1, 0, -1):
        pick = stream.next_below(i + 1)
        order[i], order[pick] = order[pick], order[i]
    return order


def _live(state):
    if state.winner != rules.EMPTY:
        return False
    return rules.legal_actions(state, rules.acting_player(state)).size > 0


def test_deck_hypotheses_have_no_padding():
    """The width is the pile's real width and every row is the filtered shared order.

    Three things are asserted together because the defect satisfied any two of them alone: the shape
    equals ``(k, n_unseen - hand_size)``, each row's card SET equals the non-hand unseen cards, and each
    row's SEQUENCE is those cards in the shared shuffled order. Card id 0 is a real card, so a padded
    row still has the right multiset-plus-zeros; only the width and the sequence expose it.
    """
    cases = 0
    for seed in (3, 11, 27):
        state = random_position(deck_size=36, seed=seed, max_actions=2 + seed % 25)
        if not _live(state):
            continue
        observer = rules.acting_player(state)
        opponent = 1 - observer
        k = 8
        particles = initial_particles(state, opponent, k, RngStream(seed))
        hand_size = particles.shape[1]
        rng_state = np.uint64(seed * 7919 + 13)

        hypotheses = _deck_hypotheses(state, particles, observer, rng_state)
        unseen = _unseen(state, observer)
        order = _shared_order(state, observer, rng_state)

        assert hypotheses.shape == (k, len(unseen) - hand_size), (
            f"seed {seed}: hypotheses have shape {hypotheses.shape}; the pile is "
            f"{len(unseen) - hand_size} cards (unseen {len(unseen)} minus the {hand_size}-card hand), "
            f"so the trailing {hand_size} entries of the old width were zero padding"
        )
        assert hypotheses.dtype == np.int16
        # The independent identity this shape rests on: everything unseen is the opponent's hand plus
        # the pile. This is what makes the compact width the real pile and the padded one a fiction.
        assert hypotheses.shape[1] == int(state.deck_len), (
            f"seed {seed}: hypotheses are {hypotheses.shape[1]} wide but the real pile has "
            f"{int(state.deck_len)} cards"
        )

        for i in range(k):
            hand = {int(c) for c in particles[i]}
            expected = [c for c in order if c not in hand]
            assert set(int(c) for c in hypotheses[i]) == set(expected), (
                f"seed {seed}, particle {i}: the row is not the non-hand unseen cards; "
                f"row={hypotheses[i].tolist()}, expected set={expected}"
            )
            assert [int(c) for c in hypotheses[i]] == expected, (
                f"seed {seed}, particle {i}: the row does not follow the shared shuffled order; "
                f"row={hypotheses[i].tolist()}, shared order={expected}"
            )
        cases += 1

    assert cases >= 2, f"only {cases} of the fixture positions were live"


def test_deck_hypotheses_are_empty_when_the_hand_holds_every_unseen_card():
    """With nothing left unseen outside the hand, the hypothesis is an empty pile, not a zero block.

    At the end of a game the observer may account for everything except the opponent's hand itself. The
    leaf then has no pile to draw from, and the correct representation is width zero. The old code
    returned a full-width block of zeros, which the leaf read as a pile of that many card-id-0 cards.
    """
    hands = list(range(12))
    state = legal_state(hands[:6], hands[6:], trump=0, attacker=0, discard=list(range(12, 36)))
    assert state.deck_len == 0, "the fixture must leave the draw pile empty"
    assert len(_unseen(state, 0)) == 6, "the fixture must leave exactly the opponent's hand unseen"

    particles = _truth_particles(state, 1)
    hypotheses = _deck_hypotheses(state, particles, 0, np.uint64(5))

    assert hypotheses.shape == (1, 0)
    assert hypotheses.dtype == np.int16


def _refill_fixture():
    """A position whose next refill draws exactly one card, and that card is decisive.

    Player 0 attacks and player 1 takes, so the round ends. The previous attacker (player 0) refills
    first, is one card short of six, and therefore draws exactly one card -- the last entry of the
    hypothesized pile. Player 1 is at seven cards and never discards down, so they draw nothing.

    Card id 0 sits in player 0's hand, which does two things: it keeps id 0 out of the unseen set, so
    no hypothesis can legitimately end in zero, and it makes "the search drew card id 0" observable as a
    different position instead of a coincidence. Trump is suit 2, so id 0 is neither a trump nor high.

    Returns ``(state, hand0, hand1, attack, particles)``.
    """
    hand0 = [card_at(0, 0), card_at(1, 0), card_at(2, 0), card_at(3, 0), card_at(1, 1), card_at(2, 1)]
    hand1 = [card_at(3, 1), card_at(4, 1), card_at(0, 3), card_at(1, 3), card_at(2, 3), card_at(3, 3)]
    state = legal_state(hand0, hand1, trump=2, attacker=0)
    assert int(state.deck_len) == 24, "the fixture expects a 24-card pile"
    attack = card_at(0, 0)
    return state, hand0, hand1, attack, _truth_particles(state, 1)


def _after_attack_and_take(hand0, hand1, attack, drawn, weights):
    """`evaluate`'s five terms computed independently for the position after ATTACK then TAKE.

    Player 0 sheds `attack` and draws `drawn`; player 1 picks up `attack` and draws nothing; the attacker
    keeps the role after a take. The pile is not exhausted, so the fifth term is zero.
    """
    trump = 2
    mine = [int(c) for c in hand0 if int(c) != attack] + [int(drawn)]
    theirs = [int(c) for c in hand1] + [int(attack)]

    def stats(cards):
        return (len(cards),
                sum(1 for c in cards if c % 4 == trump),
                sum(1 for c in cards if rank_of(c) >= HIGH_RANK))

    cards_p, trumps_p, highs_p = stats(mine)
    cards_o, trumps_o, highs_o = stats(theirs)
    return (weights[0] * (cards_o - cards_p)
            + weights[1] * (trumps_p - trumps_o)
            + weights[2] * (highs_p - highs_o)
            + weights[3])  # player 0 is still the attacker after a TAKE


def test_the_next_refill_card_is_the_last_hypothesized_card():
    """The leaf fed a hypothesis draws its last entry -- the next unknown card, never zero padding.

    The defect was invisible to a shape-only test of the pile: the leaf's cursor starts at the array's
    length, so a padded array draws card id 0 every time. So this test does not inspect the array alone;
    it runs `leaf_profile_after_n` with the hypothesis and compares the value against the position that
    results from drawing the last non-hand card, and separately against drawing card id 0.
    """
    state, hand0, hand1, attack, particles = _refill_fixture()
    weights = np.asarray(EVAL_WEIGHTS, dtype=np.float64)

    # Pick a stream whose last non-hand card differs from id 0 in a weighted term (trump or high card),
    # so "drew 0" and "drew the real last card" cannot score alike. The fixture already keeps id 0 out
    # of the unseen set; this only ensures the STATS differ, and the search makes it deterministic.
    for seed in range(256):
        rng_state = np.uint64(seed)
        hypotheses = _deck_hypotheses(state, particles, 0, rng_state)
        assert hypotheses.shape == (1, 24)
        drawn = int(hypotheses[0, -1])
        if drawn % 4 == 2 or rank_of(drawn) >= HIGH_RANK:
            break
    else:  # pragma: no cover - a 24-card pile makes this overwhelmingly unlikely
        raise AssertionError("no seed put a trump or a high card last in the hypothesized pile")

    order = _shared_order(state, 0, rng_state)
    last_non_hand = [c for c in order if c not in {int(c) for c in particles[0]}]
    assert last_non_hand[-1] == drawn, (
        f"the last hypothesis entry is {drawn}, but the last non-hand card in the shared order is "
        f"{last_non_hand[-1]}"
    )
    assert drawn != 0, "card id 0 is in the observer's own hand and cannot be a draw"

    kinds = np.array([ATTACK, TAKE], dtype=np.int64)
    cards = np.array([attack, 0], dtype=np.int16)
    hand_p = np.asarray(hand0, dtype=np.int16)
    hand_o = np.asarray(hand1, dtype=np.int16)

    # The search scores one particle at a time and passes its row, not the whole set.
    leaf = leaf_profile_after_n(state, 0, 2, kinds, cards, hand_p, hand_o, hypotheses[0], weights)

    expected = _after_attack_and_take(hand0, hand1, attack, drawn, weights)
    zero_drawn = _after_attack_and_take(hand0, hand1, attack, 0, weights)

    assert leaf == pytest.approx(expected, abs=1e-9), (
        f"the leaf did not draw the hypothesized last card {drawn}: it scored {leaf:+.4f} where the "
        f"position after drawing {drawn} scores {expected:+.4f}"
    )
    assert expected != pytest.approx(zero_drawn, abs=1e-9), (
        "the fixture does not distinguish the real last card from card id 0"
    )


def test_deck_hypotheses_are_deterministic():
    """Same state, particles and RNG state give identical arrays; a different state gives another order."""
    state, _hand0, _hand1, _attack, particles = _refill_fixture()
    rng_state = np.uint64(21)

    first = _deck_hypotheses(state, particles, 0, rng_state)
    second = _deck_hypotheses(state, particles, 0, rng_state)

    assert np.array_equal(first, second), (
        "two calls with the same state, particles and RNG state produced different hypotheses"
    )

    # The stream must actually be consumed: the shared order comes from it, so a different state must
    # produce a different order. A constant array would pass the equality above and mean nothing.
    other = _deck_hypotheses(state, particles, 0, np.uint64(22))
    assert not np.array_equal(first, other), (
        "a different RNG state produced the same draw order, so the shuffle is not reading the stream"
    )
