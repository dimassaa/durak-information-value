"""Fixture-export tests for the browser parity contract.

The exporter is the only place a Python result becomes a JavaScript input, so the
two properties that matter are checked here: the file is reproducible from the
engine, and it covers the coordinate space the later parity suites assume.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.export_web_fixtures import (  # noqa: E402
    _state_from_canonical,
    build_core,
    build_golden_basic,
    build_golden_conservative,
    build_golden_search,
    build_golden_suits,
    build_particle_vectors,
    build_rules_cases,
    build_search_vectors,
    build_suit_vectors,
)
from durak.opponent import unseen_cards  # noqa: E402
from durak.strategies import registered_ids  # noqa: E402
from durak.strategies.search_policy import (  # noqa: E402
    INFO_PARTICLES,
    INFO_SUITS,
    INFO_TRUTH,
)

FIXTURE = ROOT / "site" / "tests" / "fixtures" / "core.json"
RULES_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "rules.json"
GOLDEN_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "golden-basic.json"
PARTICLES_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "particles.json"
GOLDEN_CONSERVATIVE_FIXTURE = (
    ROOT / "site" / "tests" / "fixtures" / "golden-conservative.json"
)
SEARCH_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "search-vectors.json"
GOLDEN_SEARCH_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "golden-search.json"
SUITS_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "suits-vectors.json"
GOLDEN_SUITS_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "golden-suits.json"

REQUIRED_RULES_BRANCHES = {
    "opening-attack",
    "throw-in",
    "throw-in-cap",
    "throw-in-defense-rank",
    "beat",
    "voluntary-take",
    "forced-take",
    "stop",
    "last-card-attack-win",
    "last-card-beat-win",
    "empty-deck",
    "deck-36",
    "deck-52",
    "redeal-cap-fallback",
}


def _serialised(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def test_core_fixture_is_reproducible():
    first = build_core()
    second = build_core()
    assert _serialised(first) == _serialised(second), (
        "build_core() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/core.json is stale; rerun tools/export_web_fixtures.py"
    )


def test_core_fixture_covers_both_decks_and_every_registered_mode():
    core = build_core()

    deck_sizes = {vector["deckSize"] for vector in core["dealVectors"]}
    assert deck_sizes == {36, 52}

    modes = core["strategyModes"]
    assert set(modes) == {str(strategy_id) for strategy_id in registered_ids()}

    # The experimental mapping the browser must not guess: CONSERVATIVE is NONE,
    # and the search arms are particles / truth / suits respectively.
    assert modes["4"] == 0
    assert modes["5"] == 1
    assert modes["6"] == 2
    assert modes["10"] == 3


def test_rng_vectors_cover_the_deal_bounds_and_rejection():
    core = build_core()
    vectors = core["rngVectors"]["nextBelow"]

    assert len(vectors) >= 20
    bounds = {int(vector["bound"]) for vector in vectors}
    assert {1, 2, 36, 52, 100} <= bounds
    assert any(vector.get("rejected") is True for vector in vectors), (
        "no vector exercises next_below's rejection branch"
    )

    assert core["rngVectors"]["mixSeed3"]
    assert core["rngVectors"]["gameStreams"]


def test_rules_fixture_has_every_required_branch():
    names = {case["name"] for case in build_rules_cases()["cases"]}
    missing = REQUIRED_RULES_BRANCHES - names
    assert not missing, f"rules.json is missing branches: {sorted(missing)}"

    # The differential is worthless if the file outgrows what a browser test
    # should load, and the exporter's budget is part of the contract.
    assert RULES_FIXTURE.stat().st_size <= 2 * 1024 * 1024


def test_rules_fixture_is_reproducible():
    first = build_rules_cases()
    second = build_rules_cases()
    assert _serialised(first) == _serialised(second), (
        "build_rules_cases() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(RULES_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/rules.json is stale; rerun tools/export_web_fixtures.py"
    )


# The two information-free policies, by their pinned strategy ids. They are the
# only pair the golden-basic fixture covers.
RANDOM_ID = 2
GREEDY_ID = 3


def test_golden_basic_fixture_covers_the_basic_matrix():
    cases = build_golden_basic()["cases"]

    assert len(cases) >= 16, "fewer than the required sixteen golden games"
    assert {case["deckSize"] for case in cases} == {36, 52}

    seats = {(case["strategyP0"], case["strategyP1"]) for case in cases}
    assert {
        (RANDOM_ID, RANDOM_ID),
        (RANDOM_ID, GREEDY_ID),
        (GREEDY_ID, RANDOM_ID),
        (GREEDY_ID, GREEDY_ID),
    } <= seats, f"missing basic matchups in {sorted(seats)}"

    # Every basic policy is information-free, so both seats must record mode 0.
    assert all(case["infoP0"] == 0 and case["infoP1"] == 0 for case in cases)

    capped = [case for case in cases if case["winner"] == -1]
    assert len(capped) == 1, "exactly one golden game must hit the round cap"
    assert 0 < capped[0]["roundCap"] < 10_000, (
        "the capped case must use the documented test-only round cap"
    )
    decided = [case for case in cases if case["winner"] in (0, 1)]
    assert len(decided) == len(cases) - 1
    assert all("roundCap" not in case for case in decided), (
        "only the capped case may override the production round cap"
    )

    for case in cases:
        assert len(case["actions"]) > 0
        assert len(case["finalHandSizes"]) == 2


def test_golden_basic_fixture_is_reproducible():
    first = build_golden_basic()
    second = build_golden_basic()
    assert _serialised(first) == _serialised(second), (
        "build_golden_basic() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(GOLDEN_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/golden-basic.json is stale; rerun tools/export_web_fixtures.py"
    )


# CONSERVATIVE is strategy id 4. Its information mode is NONE: the filter is
# rebuilt from the visible state, never from a privileged hand.
CONSERVATIVE_ID = 4


def test_particle_fixture_covers_both_decks_and_the_card_indexed_read():
    vectors = build_particle_vectors()["vectors"]

    assert len(vectors) >= 8
    assert {vector["deckSize"] for vector in vectors} == {36, 52}

    hand_sizes = {len(vector["particles"][0]) for vector in vectors}
    assert len(hand_sizes) > 1, "particle vectors must vary the hand size"

    # The corrected marginal read indexes by card id. Without a vector where
    # unseen[i] != i, a slot-indexed port could agree by accident.
    assert any(
        card != index
        for vector in vectors
        for index, card in enumerate(vector["unseen"])
    ), "no particle vector exercises unseen[i] != i"

    for vector in vectors:
        assert vector["k"] == len(vector["particles"])
        assert all(
            len(row) == vector["state"]["handSizes"][vector["opponent"]]
            for row in vector["particles"]
        )
        assert all(row == sorted(row) for row in vector["particles"])
        assert vector["unseen"] == sorted(vector["unseen"])


def test_particle_fixture_is_reproducible():
    first = build_particle_vectors()
    second = build_particle_vectors()
    assert _serialised(first) == _serialised(second), (
        "build_particle_vectors() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(PARTICLES_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/particles.json is stale; rerun tools/export_web_fixtures.py"
    )


def test_golden_conservative_fixture_covers_the_matchup_matrix():
    cases = build_golden_conservative()["cases"]

    assert len(cases) == 8, "expected four matchups times two seeds"
    assert {case["deckSize"] for case in cases} == {36, 52}
    assert {(case["strategyP0"], case["strategyP1"]) for case in cases} == {
        (CONSERVATIVE_ID, GREEDY_ID),
        (GREEDY_ID, CONSERVATIVE_ID),
    }

    counts: dict[tuple[int, int, int], int] = {}
    for case in cases:
        key = (case["deckSize"], case["strategyP0"], case["strategyP1"])
        counts[key] = counts.get(key, 0) + 1
    assert set(counts.values()) == {2}, f"seeds are not evenly spread: {counts}"

    assert all(case["infoP0"] == 0 and case["infoP1"] == 0 for case in cases)
    for case in cases:
        assert len(case["actions"]) > 0
        assert len(case["finalHandSizes"]) == 2


def test_golden_conservative_fixture_is_reproducible():
    first = build_golden_conservative()
    second = build_golden_conservative()
    assert _serialised(first) == _serialised(second), (
        "build_golden_conservative() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(GOLDEN_CONSERVATIVE_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/golden-conservative.json is stale; "
        "rerun tools/export_web_fixtures.py"
    )


# The two search arms, by their pinned strategy ids, and the information mode
# each must run with. These are the experimental variable, not UI hints.
SEARCH_UNIFORM_ID = 5
SEARCH_INFORMED_ID = 6
SEARCH_GREEDY_ID = 3
SUITS_ID = 10
SEARCH_MODES = {
    SEARCH_UNIFORM_ID: INFO_PARTICLES,
    SEARCH_INFORMED_ID: INFO_TRUTH,
    SEARCH_GREEDY_ID: 0,
    SUITS_ID: INFO_SUITS,
}


def test_search_vectors_cover_both_arms_and_decks():
    payload = build_search_vectors()
    cases = payload["cases"]

    assert len(cases) == 20, "expected five positions per arm per deck"
    assert {case["state"]["deckSize"] for case in cases} == {36, 52}
    assert {case["infoMode"] for case in cases} == {INFO_PARTICLES, INFO_TRUTH}

    counts: dict[tuple[int, int], int] = {}
    for case in cases:
        key = (case["state"]["deckSize"], case["infoMode"])
        counts[key] = counts.get(key, 0) + 1
    assert set(counts.values()) == {5}, f"arms are not evenly spread: {counts}"

    # The acting player's own stream is part of the vector, and the search must
    # read it from the state rather than from a side channel.
    assert all(case["rngP1"] == case["state"]["rngP1"] for case in cases)

    by_state: dict[str, list[dict]] = {}
    for case in cases:
        key = json.dumps(case["state"], sort_keys=True)
        by_state.setdefault(key, []).append(case)

    assert any(
        {case["infoMode"] for case in rows} == {INFO_PARTICLES, INFO_TRUTH}
        and len({case["action"] for case in rows}) > 1
        for rows in by_state.values()
    ), "no position where the two search arms choose differently"


def test_search_vectors_pin_the_compact_pile():
    pinned = build_search_vectors()["compactPile"]

    state = pinned["state"]
    player = pinned["player"]
    opponent = 1 - player
    particles = pinned["particles"]
    decks = pinned["decks"]

    hand_size = len(particles[0])
    assert hand_size == state["handSizes"][opponent]
    assert len(decks) == len(particles)

    unseen = unseen_cards(_state_from_canonical(state), opponent)
    assert all(len(row) == len(unseen) - hand_size for row in decks), (
        "a deck hypothesis is not the compact pile width"
    )
    assert all(len(row) < len(unseen) for row in decks), (
        "a deck hypothesis is padded back to the unseen set"
    )

    for row, deck in zip(particles, decks):
        assert set(row).isdisjoint(deck)
        assert sorted(row + deck) == [int(card) for card in unseen]

    assert isinstance(pinned["action"], int)


def test_search_fixture_is_reproducible():
    first = build_search_vectors()
    second = build_search_vectors()
    assert _serialised(first) == _serialised(second), (
        "build_search_vectors() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(SEARCH_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/search-vectors.json is stale; "
        "rerun tools/export_web_fixtures.py"
    )


def test_golden_search_fixture_covers_the_search_matrix():
    cases = build_golden_search()["cases"]

    assert len(cases) == 10, "expected eight matrix games plus two arm duels"
    assert {case["deckSize"] for case in cases} == {36, 52}

    matchups = {
        (case["deckSize"], case["strategyP0"], case["strategyP1"]) for case in cases
    }
    for deck_size in (36, 52):
        for arm in (SEARCH_UNIFORM_ID, SEARCH_INFORMED_ID):
            assert (deck_size, arm, SEARCH_GREEDY_ID) in matchups
            assert (deck_size, SEARCH_GREEDY_ID, arm) in matchups
    assert (36, SEARCH_INFORMED_ID, SEARCH_UNIFORM_ID) in matchups
    assert (36, SEARCH_UNIFORM_ID, SEARCH_INFORMED_ID) in matchups

    for case in cases:
        assert case["infoP0"] == SEARCH_MODES[case["strategyP0"]]
        assert case["infoP1"] == SEARCH_MODES[case["strategyP1"]]
        assert case["winner"] in (0, 1), "a search game hit the round cap"
        assert len(case["actions"]) > 0
        assert len(case["finalHandSizes"]) == 2


def test_golden_search_fixture_is_reproducible():
    first = build_golden_search()
    second = build_golden_search()
    assert _serialised(first) == _serialised(second), (
        "build_golden_search() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(GOLDEN_SEARCH_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/golden-search.json is stale; "
        "rerun tools/export_web_fixtures.py"
    )


def test_suit_vectors_cover_both_decks_and_the_true_suit_counts():
    vectors = build_suit_vectors()["vectors"]

    assert len(vectors) == 8
    assert {vector["deckSize"] for vector in vectors} == {36, 52}
    assert {vector["k"] for vector in vectors} == {20}
    # Both observers appear, so the port cannot assume seat 1.
    assert {vector["opponent"] for vector in vectors} == {0, 1}

    for vector in vectors:
        state = vector["state"]
        opponent = vector["opponent"]
        hand_size = state["handSizes"][opponent]
        target = Counter(card % 4 for card in state["hands"][opponent])
        unseen = {
            int(card)
            for card in unseen_cards(_state_from_canonical(state), opponent)
        }

        assert len(vector["particles"]) == vector["k"]
        for row in vector["particles"]:
            assert len(row) == hand_size
            assert row == sorted(row), "particle rows must be sorted"
            assert len(set(row)) == hand_size, "a card may appear only once"
            assert set(row) <= unseen, "a particle holds a card that is not unseen"
            # The observation is the suit multiset, not the ranks.
            assert Counter(card % 4 for card in row) == target


def test_suit_fixture_is_reproducible():
    first = build_suit_vectors()
    second = build_suit_vectors()
    assert _serialised(first) == _serialised(second), (
        "build_suit_vectors() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(SUITS_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/suits-vectors.json is stale; "
        "rerun tools/export_web_fixtures.py"
    )


def test_golden_suits_fixture_covers_the_matchup_matrix():
    cases = build_golden_suits()["cases"]

    assert len(cases) == 6, "expected four GREEDY games plus two uniform duels"
    assert {case["deckSize"] for case in cases} == {36, 52}

    matchups = {
        (case["deckSize"], case["strategyP0"], case["strategyP1"]) for case in cases
    }
    for deck_size in (36, 52):
        assert (deck_size, SUITS_ID, SEARCH_GREEDY_ID) in matchups
        assert (deck_size, SEARCH_GREEDY_ID, SUITS_ID) in matchups
    assert (36, SUITS_ID, SEARCH_UNIFORM_ID) in matchups
    assert (36, SEARCH_UNIFORM_ID, SUITS_ID) in matchups

    for case in cases:
        assert case["infoP0"] == SEARCH_MODES[case["strategyP0"]]
        assert case["infoP1"] == SEARCH_MODES[case["strategyP1"]]
        assert case["winner"] in (0, 1), "a SUITS game hit the round cap"
        assert len(case["actions"]) > 0
        assert len(case["finalHandSizes"]) == 2


def test_golden_suits_fixture_is_reproducible():
    first = build_golden_suits()
    second = build_golden_suits()
    assert _serialised(first) == _serialised(second), (
        "build_golden_suits() is not deterministic; a fixture regenerated twice would differ"
    )

    committed = json.loads(GOLDEN_SUITS_FIXTURE.read_text(encoding="utf-8"))
    assert json.loads(_serialised(first)) == committed, (
        "site/tests/fixtures/golden-suits.json is stale; "
        "rerun tools/export_web_fixtures.py"
    )
