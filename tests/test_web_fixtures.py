"""Fixture-export tests for the browser parity contract.

The exporter is the only place a Python result becomes a JavaScript input, so the
two properties that matter are checked here: the file is reproducible from the
engine, and it covers the coordinate space the later parity suites assume.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.export_web_fixtures import (  # noqa: E402
    build_core,
    build_golden_basic,
    build_golden_conservative,
    build_particle_vectors,
    build_rules_cases,
)
from durak.strategies import registered_ids  # noqa: E402

FIXTURE = ROOT / "site" / "tests" / "fixtures" / "core.json"
RULES_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "rules.json"
GOLDEN_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "golden-basic.json"
PARTICLES_FIXTURE = ROOT / "site" / "tests" / "fixtures" / "particles.json"
GOLDEN_CONSERVATIVE_FIXTURE = (
    ROOT / "site" / "tests" / "fixtures" / "golden-conservative.json"
)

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
