"""The ``SUITS`` information mode: a suit-only observation and its particle prior.

``SUITS`` is the middle point between the two existing arms. It knows the exact *suit multiset*
of the opponent's current hand -- information a player gets from the backs of the cards as they
are played -- but not the ranks. The prior is uniform over every hand consistent with that
multiset, so the mode is a real observation without being the hand itself.

The tests below pin three separate claims:

* the draw preserves the observed suit counts and nothing else;
* the prior is genuinely a prior, not a reconstructed truth and not a rank-smuggling channel;
* the strategy is registered, mapped to its mode, and returns legal actions without writing the
  search's private stream back into the game state.
"""

import numpy as np
import pytest

from collections import Counter

from durak import rules
from durak.cards import suit_of
from durak.opponent import _suit_particles, suit_particles, unseen_cards
from durak.rng import GameStreams, RngStream
from durak.runner import info_modes_for
from durak.strategies import (
    INFO_SUITS,
    SUITS,
    get_policy,
    policy_names,
)
from durak.strategies.search_policy import policy_search
from durak.tournament import Pairing, RULE_DERIVED
from tests.support import random_position

OPPONENT = 1


def _dealt_state(deck_size=36, seed=0):
    """A real deal, so the fixture is a position the rules can actually produce."""
    return rules.setup_game(deck_size, GameStreams.from_parts(seed, 0, 0))


def _suit_counts(hand):
    return Counter(suit_of(int(card)) for card in hand)


def _search_seed(value):
    return np.uint64(value)


# --- the prior ---------------------------------------------------------------


@pytest.mark.parametrize("deck_size", [36, 52])
def test_suit_particles_match_the_true_suit_counts(deck_size):
    """Every particle must reproduce the one observation the mode receives."""
    state = _dealt_state(deck_size, seed=5)
    true_counts = _suit_counts(state.hands[OPPONENT, :state.hand_sizes[OPPONENT]])

    particles = suit_particles(state, OPPONENT, 50, RngStream(7))

    assert particles.shape == (50, int(state.hand_sizes[OPPONENT]))
    for row in particles:
        assert _suit_counts(row) == true_counts


@pytest.mark.parametrize("deck_size", [36, 52])
def test_suit_particles_are_size_consistent_sorted_and_from_unseen(deck_size):
    state = _dealt_state(deck_size, seed=11)
    hand_size = int(state.hand_sizes[OPPONENT])
    unseen = {int(card) for card in unseen_cards(state, OPPONENT)}

    particles = suit_particles(state, OPPONENT, 50, RngStream(3))

    assert particles.shape == (50, hand_size)
    assert particles.dtype == np.int16
    for row in particles:
        assert len(row) == hand_size
        assert np.all(np.diff(row) >= 0), "particle rows must be sorted"
        assert {int(card) for card in row} <= unseen
        assert len(set(int(card) for card in row)) == hand_size, "a card may appear only once"


def test_suit_prior_is_not_the_truth():
    """At least two hands must be consistent with the observed counts."""
    state = _dealt_state(36, seed=1)

    particles = suit_particles(state, OPPONENT, 200, RngStream(1234))

    distinct = {tuple(int(card) for card in row) for row in particles}
    assert len(distinct) > 1, (
        "every particle is the same hand; the prior collapsed onto the truth rather than "
        "sampling the hands the observation allows"
    )


def test_rank_information_is_not_smuggled_in():
    """Swapping same-suit unseen cards must not change the draw.

    If the draw depended on the ranks, these two states -- identical in every observation the
    mode is allowed to see -- would produce different particles. The same RNG state makes any
    difference a leak rather than sampling noise.
    """
    base = _dealt_state(36, seed=2)
    swapped = _dealt_state(36, seed=2)

    hand_size = int(swapped.hand_sizes[OPPONENT])
    deck_len = int(swapped.deck_len)
    found = False
    for i in range(hand_size):
        hand_card = int(swapped.hands[OPPONENT, i])
        suit = suit_of(hand_card)
        for j in range(deck_len):
            deck_card = int(swapped.deck[j])
            if suit_of(deck_card) == suit:
                swapped.hands[OPPONENT, i] = deck_card
                swapped.deck[j] = hand_card
                found = True
                break
        if found:
            break
    assert found, "the fixture has no same-suit hand/deck pair to swap"
    assert int(base.hands[OPPONENT, i]) != int(swapped.hands[OPPONENT, i])

    same = suit_particles(base, OPPONENT, 100, RngStream(99))
    changed = suit_particles(swapped, OPPONENT, 100, RngStream(99))

    assert np.array_equal(same, changed)


def test_the_compiled_draw_returns_the_advanced_stream():
    state = _dealt_state(36, seed=4)

    particles, advanced = _suit_particles(state, OPPONENT, 5, np.uint64(1234))

    assert particles.shape == (5, int(state.hand_sizes[OPPONENT]))
    assert advanced != np.uint64(1234)


def test_suit_prior_is_deterministic():
    state = _dealt_state(36, seed=6)

    first = suit_particles(state, OPPONENT, 50, RngStream(1234))
    second = suit_particles(state, OPPONENT, 50, RngStream(1234))

    assert np.array_equal(first, second)


# --- the policy --------------------------------------------------------------


def test_suit_policy_returns_only_legal_actions():
    checked = 0
    for seed in range(20):
        state = random_position(seed=seed, max_actions=6 + seed)
        if state.winner != rules.EMPTY:
            continue
        player = rules.acting_player(state)
        offered = {int(action) for action in rules.legal_actions(state, player)}
        if not offered:
            continue

        action = int(policy_search(state, player, SUITS, INFO_SUITS, _search_seed(seed)))

        assert action in offered
        checked += 1

    assert checked > 0


def test_suit_policy_does_not_write_the_rng_back():
    """The search's private draw is not the game's random stream.

    The two search arms already keep the state stream untouched; ``SUITS`` must not become the
    first policy that consumes game randomness inside a decision.
    """
    state = random_position(seed=5, max_actions=10)
    player = rules.acting_player(state)
    before = (int(state.rng_p0), int(state.rng_p1))

    policy_search(state, player, SUITS, INFO_SUITS, _search_seed(1))

    assert (int(state.rng_p0), int(state.rng_p1)) == before


def test_suits_is_registered_and_mapped_to_its_mode():
    assert get_policy(SUITS) is policy_search
    assert policy_names()[SUITS] == "SUITS"

    pairing = Pairing(0, SUITS, SUITS, 36, RULE_DERIVED)
    assert info_modes_for(pairing) == (INFO_SUITS, INFO_SUITS)
