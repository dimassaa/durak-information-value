"""The run aggregates: the `strength vs` parse, the engine stamp, and the family filter.

Two defects are pinned here. The weight transcripts print `strength vs <NAME> <rate> 95% CI [...]`
while `_curve_point` accepted only `informed vs`/`uniform vs`, so every weight row carried an empty
`win_rates` map -- an aggregate that looked complete and answered nothing. And `build_run_aggregates`
stamped every family from whatever transcripts were on disk, which would label a still-v2 curve as
engine 3 once Task 6 bumped the version; the `families=` filter is what lets Tasks 11-13 rebuild one
family without touching the rest.
"""

import json
from pathlib import Path

import pytest

from analysis.runs import build_run_aggregates

ENGINE = 3
STRENGTHS = {
    # Asymmetric around the rate on purpose: a parser that recomputes the interval from the rate and a
    # symmetric width would land on 0.9706, not 0.9708, and the selector's tie-break depends on the
    # interval itself rather than on its midpoint.
    "RANDOM": (0.9708, 0.9673, 0.9739),
    "GREEDY": (0.5260, 0.5162, 0.5358),
    "AUTO_DEFEND": (0.7122, 0.7032, 0.7210),
    "CONSERVATIVE": (0.8754, 0.8688, 0.8817),
    "CHEATER_DOC": (0.3556, 0.3463, 0.3650),
}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _weight_transcript(label="cards_3x", weights="3.0,2.0,0.5,0.3,1.5"):
    lines = [
        f"=== weight sweep: {label} ===",
        f"  engine={ENGINE} depth=2 weights={weights}",
    ]
    for name, (rate, lo, hi) in STRENGTHS.items():
        lines.append(f"  strength vs {name:<14} {rate:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
                     f"(10000/10000 decided, 0 capped)   [   1s]")
    lines.append(f"  RESULT label={label} weights={weights} depth=2 engine={ENGINE} "
                 f"delta=+0.0612 panel_mean=0.6880 wall=1s")
    return "\n".join(lines) + "\n"


def _curve_transcript(depth):
    return (f"  engine={ENGINE} depth={depth}\n"
            f"  DELTA +0.0500  95% CI [+0.0400, +0.0600]\n"
            f"RESULT engine={ENGINE} depth={depth} delta=+0.0500 games=1000\n")


def _minimal_tree(root: Path):
    """One readable transcript per family, so every document is produced."""
    for depth in (1, 2, 3, 4):
        _write(root / "curves" / f"curve_pooled_d{depth}.txt", _curve_transcript(depth))
    _write(root / "blocks" / "r2_oracle_depth2.txt",
           "RESULT engine=3 depth=2 search_depth=2 oracle_depth=2 games_per_direction=10\n")
    _write(root / "blocks" / "r2_oracle.txt",
           "RESULT engine=3 depth=4 search_depth=2 oracle_depth=4 games_per_direction=10\n")
    _write(root / "blocks" / "r10_selfplay.txt",
           "RESULT engine=3 depth=1 games_per_direction=10\n"
           "  SELFPLAY depth=1 arm=SEARCH_UNIFORM 0.5000\n"
           "  vs GREEDY depth=1 arm=SEARCH_UNIFORM 0.6000\n")
    _write(root / "weights" / "cards_3x.txt", _weight_transcript())
    _write(root / "surface" / "ray_cards_3.5.txt", _weight_transcript("ray_cards_3.5"))
    for m in (0, 2, 4, 8, 16, 1000000):
        _write(root / "memory" / f"M{m}.txt", _curve_transcript(2))
    for seed in (1, 2, 3, 4, 5):
        _write(root / "seeds" / f"seed{seed}.txt", _curve_transcript(2))


EXPECTED_FAMILIES = {
    "depth_curve", "oracle_ceiling", "weight_sweep", "weight_surface",
    "memory_horizon", "seed_robustness", "self_play",
}


def test_strength_lines_are_parsed_into_win_rates_and_intervals(tmp_path):
    _write(tmp_path / "results" / "weights" / "cards_3x.txt", _weight_transcript())

    build_run_aggregates(tmp_path / "results", tmp_path / "out", families=["weight_sweep"])

    doc = json.loads((tmp_path / "out" / "weight_sweep.json").read_text(encoding="utf-8"))
    variant = doc["by_panel_strength"][0]
    assert variant["label"] == "cards_3x"
    assert variant["win_rates"]["RANDOM"] == pytest.approx(0.9708)
    assert variant["intervals"]["RANDOM"] == pytest.approx([0.9673, 0.9739])
    assert variant["win_rates"]["CHEATER_DOC"] == pytest.approx(0.3556)
    assert set(variant["intervals"]) == set(STRENGTHS)


def test_oracle_vs_informed_interval_is_parsed_so_a_tie_is_not_called_an_advantage(tmp_path):
    """Depth 2 is +0.0026 with an interval that contains 0.5; the parser must carry the interval.

    Without it the aggregate stores a point gap that reads as an oracle advantage at both depths. The
    verifier then has no input with which to distinguish the depth-2 tie from the depth-4 finding.
    """
    _write(tmp_path / "results" / "blocks" / "r2_oracle_depth2.txt",
           "  ORACLE vs SEARCH_INFORMED          0.5013  95% CI [0.4964, 0.5062]  "
           "DELTA +0.0026  (20052/40000 decided, 0 capped)\n"
           "RESULT engine=3 depth=2 search_depth=2 oracle_depth=2 games_per_direction=20000\n")

    build_run_aggregates(tmp_path / "results", tmp_path / "out", families=["oracle_ceiling"])

    doc = json.loads((tmp_path / "out" / "oracle_ceiling.json").read_text(encoding="utf-8"))
    reading = doc["readings"][0]
    assert reading["oracle_vs_informed_delta"] == pytest.approx(0.0026)
    assert reading["oracle_vs_informed_win_rate"] == pytest.approx(0.5013)
    assert reading["oracle_vs_informed_ci"] == pytest.approx([0.4964, 0.5062])
    assert reading["oracle_vs_informed_delta_ci"] == pytest.approx([-0.0072, 0.0124])


def test_every_run_family_carries_the_engine_version(tmp_path):
    _minimal_tree(tmp_path / "results")

    written = build_run_aggregates(tmp_path / "results", tmp_path / "out")

    assert {p.stem for p in written} == EXPECTED_FAMILIES
    for path in written:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["engine_version"] == ENGINE, path.name


def test_naming_one_family_writes_only_that_family(tmp_path):
    """Tasks 11-13 rebuild one family each; stamping the others from still-v2 transcripts is the bug."""
    _minimal_tree(tmp_path / "results")

    written = build_run_aggregates(tmp_path / "results", tmp_path / "out", families=["depth_curve"])

    assert [p.name for p in written] == ["depth_curve.json"]
    assert sorted(p.name for p in (tmp_path / "out").glob("*.json")) == ["depth_curve.json"]


def test_an_unknown_family_is_a_loud_error(tmp_path):
    with pytest.raises(ValueError, match="nonsense"):
        build_run_aggregates(tmp_path / "results", tmp_path / "out", families=["nonsense"])


def test_the_committed_selection_is_carried_into_the_weight_documents(tmp_path):
    """The raw `selected` top must not contradict the vector the code actually plays."""
    _minimal_tree(tmp_path / "results")
    selection = {
        "frozen_weights": [3.0, 2.0, 0.5, 0.3, 1.5],
        "raw_top": {"label": "ray_cards_3.5", "panel_mean": 0.7002},
        "decision": "keep_frozen",
        "rule": "keep the frozen vector when all five per-opponent intervals overlap",
    }
    _write(tmp_path / "out" / "selection.json", json.dumps(selection))

    build_run_aggregates(tmp_path / "results", tmp_path / "out",
                         families=["weight_sweep", "weight_surface"])

    for name in ("weight_sweep", "weight_surface"):
        doc = json.loads((tmp_path / "out" / f"{name}.json").read_text(encoding="utf-8"))
        assert doc["selection"] == selection


def test_an_absent_selection_is_recorded_as_null(tmp_path):
    _minimal_tree(tmp_path / "results")

    build_run_aggregates(tmp_path / "results", tmp_path / "out", families=["weight_sweep"])

    doc = json.loads((tmp_path / "out" / "weight_sweep.json").read_text(encoding="utf-8"))
    assert doc["selection"] is None
