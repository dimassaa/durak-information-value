"""The re-measurement selector, and the checks that can turn a missing row into a finding.

`select.py` is the only place that ranks a weight vector, so its ordering rule is pinned here rather
than left to the transcript: the delta is recorded and never the criterion. The decision rule is pinned
the same way -- the frozen vector survives only if it is indistinguishable from the candidate on EVERY
panel opponent, and a single disjoint interval adopts the candidate.
"""

import importlib
import json
from pathlib import Path

import pytest

from tools.remeasure import check, select

#: The vector the project plays today. The tests pass it explicitly so they do not break when Task 8
#: re-freezes a different one; the selector's default is still `durak.evaluation.SELECTED_WEIGHTS`.
FROZEN = (3.0, 2.0, 0.5, 0.3, 1.5)
CANDIDATE = (3.0, 2.0, 0.5, 0.3, 0.5)

PANEL = ("RANDOM", "GREEDY", "AUTO_DEFEND", "CONSERVATIVE", "CHEATER_DOC")


def _csv(weights):
    return ",".join(str(v) for v in weights)


def _transcript(label, weights, panel_mean, delta, rates, engine=3, depth=2):
    """A minimal transcript in the shape `_weight_sweep.py` writes."""
    lines = [
        f"=== weight sweep: {label} ===",
        f"  engine={engine} depth={depth} weights={_csv(weights)}",
        f"  panel strength at 10000 games/opponent",
    ]
    for name in PANEL:
        rate, lo, hi = rates[name]
        lines.append(f"  strength vs {name:<14} {rate:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
                     f"(100/100 decided, 0 capped)   [   1s]")
    lines.append(f"  RESULT label={label} weights={_csv(weights)} depth={depth} engine={engine} "
                 f"delta={delta:+.4f} panel_mean={panel_mean:.4f} wall=1s")
    return "\n".join(lines) + "\n"


def _rates(rate, half=0.02):
    return {name: (rate, rate - half, rate + half) for name in PANEL}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_screen_ranks_by_panel_mean_not_delta(tmp_path):
    """A is stronger on the panel and weaker on the delta, and A must win.

    The trap is real: the published surface's raw top had a SMALLER delta than the vector it was
    compared with, so an ordering keyed on the delta would quietly pick the vector this project exists
    to reject.
    """
    _write(tmp_path / "results" / "weights" / "a.txt",
           _transcript("a", FROZEN, 0.7000, 0.0100, _rates(0.60)))
    _write(tmp_path / "results" / "weights" / "b.txt",
           _transcript("b", CANDIDATE, 0.6500, 0.0900, _rates(0.58)))

    result = select.screen(tmp_path / "results", frozen_weights=FROZEN)

    assert [v.label for v in result["top"]] == ["a", "b"]
    assert result["ranked"][0].label == "a"
    # The finalist command carries the top two and the frozen vector is one of them, so it has two
    # arguments. The delta must not appear in the command.
    assert result["command"].startswith("bash tools/remeasure/run_finalists.sh")
    assert f'"a:{_csv(FROZEN)}"' in result["command"]
    assert f'"b:{_csv(CANDIDATE)}"' in result["command"]
    assert result["command"].count(":") == 2


def test_screen_appends_the_frozen_vector_when_absent(tmp_path):
    """The caller always includes the frozen vector, even when it is not one of the top two."""
    _write(tmp_path / "results" / "weights" / "a.txt",
           _transcript("a", CANDIDATE, 0.7000, 0.0100, _rates(0.60)))
    _write(tmp_path / "results" / "weights" / "b.txt",
           _transcript("b", (5.0, 2.0, 0.5, 0.3, 1.5), 0.6500, 0.0900, _rates(0.58)))

    result = select.screen(tmp_path / "results", frozen_weights=FROZEN)

    assert result["frozen"].label == "frozen"
    assert result["command"].count(":") == 3
    assert f'"frozen:{_csv(FROZEN)}"' in result["command"]


def test_screen_ignores_v2_transcripts(tmp_path):
    """A v2 transcript left in the tree must not be ranked beside v3 measurements."""
    _write(tmp_path / "results" / "weights" / "old.txt",
           _transcript("old", (9.0, 9.0, 9.0, 9.0, 9.0), 0.9900, 0.5000, _rates(0.9), engine=2))
    _write(tmp_path / "results" / "weights" / "new.txt",
           _transcript("new", CANDIDATE, 0.7000, 0.0100, _rates(0.60)))
    _write(tmp_path / "results" / "weights" / "also_new.txt",
           _transcript("also_new", (5.0, 2.0, 0.5, 0.3, 1.5), 0.6500, 0.0200, _rates(0.58)))

    result = select.screen(tmp_path / "results", frozen_weights=FROZEN)

    assert [v.label for v in result["ranked"]] == ["new", "also_new"]


def test_a_present_but_empty_transcript_is_incomplete_and_the_selector_rejects_it(tmp_path):
    """A zero-byte ray is INCOMPLETE, not OK, and must not be dropped from the ranking.

    The earlier check short-circuited on the first missing expected file, so a present-but-empty
    `deck_3x.txt` was never examined: the tree failed for the absent rays only, and the empty one
    passed as a measurement. The selector had the mirror-image defect, silently omitting the vector.
    """
    _complete_tree(tmp_path)
    (tmp_path / "weights" / "deck_3x.txt").write_bytes(b"")

    problems = check.check_transcripts(tmp_path)

    assert any("deck_3x" in p and "INCOMPLETE" in p for p in problems)
    with pytest.raises(select.SelectionError, match="deck_3x"):
        select.screen(tmp_path, frozen_weights=FROZEN)


def test_decide_keeps_frozen_when_all_five_intervals_overlap(tmp_path):
    """The candidate leads the panel, but every per-opponent interval overlaps the frozen vector's."""
    _write(tmp_path / "results" / "headtohead" / "candidate.txt",
           _transcript("candidate", CANDIDATE, 0.7002, 0.0460, _rates(0.60, half=0.03)))
    _write(tmp_path / "results" / "headtohead" / "frozen.txt",
           _transcript("frozen", FROZEN, 0.6880, 0.0612, _rates(0.605, half=0.03)))

    result = select.decide(tmp_path / "results", frozen_weights=FROZEN)

    assert result["candidate"].label == "candidate"
    assert result["frozen"].label == "frozen"
    assert all(result["overlaps"].values())
    assert result["decision"] == "keep_frozen"


def test_decide_takes_the_candidate_when_one_interval_is_disjoint(tmp_path):
    """One disjoint panel opponent is enough: the candidate is not indistinguishable."""
    candidate = _rates(0.60, half=0.03)
    candidate["GREEDY"] = (0.5300, 0.5200, 0.5400)
    frozen = _rates(0.605, half=0.03)
    frozen["GREEDY"] = (0.5600, 0.5500, 0.5700)

    _write(tmp_path / "results" / "headtohead" / "candidate.txt",
           _transcript("candidate", CANDIDATE, 0.7002, 0.0460, candidate))
    _write(tmp_path / "results" / "headtohead" / "frozen.txt",
           _transcript("frozen", FROZEN, 0.6880, 0.0612, frozen))

    result = select.decide(tmp_path / "results", frozen_weights=FROZEN)

    assert result["overlaps"]["GREEDY"] is False
    assert result["overlaps"]["RANDOM"] is True
    assert result["decision"] == "adopt_candidate"


def test_decide_refuses_to_compare_the_default_frozen_vector_with_itself(tmp_path):
    """The built-in default is now the adopted vector, so a bare `decide` is not a comparison.

    Reproducing the correction's decision requires the PRE-correction vector. Silent self-comparison
    would report ``keep_frozen`` with every interval overlapping -- a true statement about nothing.
    """
    frozen = select.SELECTED_WEIGHTS
    _write(tmp_path / "results" / "headtohead" / "grid_deck_0.5.txt",
           _transcript("grid_deck_0.5", frozen, 0.7368, 0.0752, _rates(0.70)))
    _write(tmp_path / "results" / "headtohead" / "copy.txt",
           _transcript("copy", frozen, 0.7300, 0.0700, _rates(0.70)))

    with pytest.raises(select.SelectionError, match="--frozen"):
        select.decide(tmp_path / "results")


def test_decide_refuses_to_guess_when_a_finalist_lacks_a_panel_interval(tmp_path):
    """A missing interval is not 'overlap': it is an unreadable transcript, and must fail loudly."""
    text = _transcript("candidate", CANDIDATE, 0.7002, 0.0460, _rates(0.60))
    text = "\n".join(line for line in text.splitlines()
                     if not line.strip().startswith("strength vs GREEDY")) + "\n"
    _write(tmp_path / "results" / "headtohead" / "candidate.txt", text)
    _write(tmp_path / "results" / "headtohead" / "frozen.txt",
           _transcript("frozen", FROZEN, 0.6880, 0.0612, _rates(0.605)))

    with pytest.raises(select.SelectionError, match="GREEDY"):
        select.decide(tmp_path / "results", frozen_weights=FROZEN)


# --- check.py -------------------------------------------------------------------------------------

WEIGHT_LABELS = (
    "incumbent", "cards_3x", "cards_5x", "trumps_half", "trumps_off", "trumps_3x",
    "high_4x", "role_off", "deck_3x", "cards_up_trumps_down", "cards_down_trumps_up",
    "cards_only",
)
SURFACE_LABELS = (
    "ray_cards_2.0", "ray_cards_2.5", "ray_cards_3.5", "ray_cards_4.0",
    "grid_trumps_1.0", "grid_trumps_3.0", "grid_deck_0.5", "random_a", "random_b",
)


def _sweep(text=True, weights=True):
    parts = ["=== weight sweep: x ==="]
    if text:
        parts.append("  engine=3 depth=2")
    if weights:
        parts.append("  RESULT label=x weights=1.0,2.0,0.5,0.3,1.5 depth=2 engine=3 "
                     "delta=+0.0100 panel_mean=0.6000 wall=1s")
    return "\n".join(parts) + "\n"


def _curve(depth):
    return f"RESULT engine=3 depth={depth} weights=3.0,2.0,0.5,0.3,1.5 delta=+0.0100 games=10\n"


def _complete_tree(root):
    for label in WEIGHT_LABELS:
        _write(root / "weights" / f"{label}.txt", _sweep())
    for label in SURFACE_LABELS:
        _write(root / "surface" / f"{label}.txt", _sweep())
    for depth in (1, 2, 3, 4):
        _write(root / "curves" / f"curve_pooled_d{depth}.txt", _curve(depth))
    _write(root / "blocks" / "r2_oracle_depth2.txt",
           "RESULT engine=3 depth=2 search_depth=2 oracle_depth=2 games_per_direction=10\n")
    _write(root / "blocks" / "r2_oracle.txt",
           "RESULT engine=3 depth=4 search_depth=2 oracle_depth=4 games_per_direction=10\n")
    _write(root / "blocks" / "r10_selfplay.txt",
           "RESULT engine=3 depth=1 games_per_direction=10\n"
           "  SELFPLAY depth=1 arm=SEARCH_UNIFORM 0.5000\n")
    for m in (0, 2, 4, 8, 16, 1000000):
        _write(root / "memory" / f"M{m}.txt", _curve(2))
    for seed in (1, 2, 3, 4, 5):
        _write(root / "seeds" / f"seed{seed}.txt", _curve(2))
    _write(root / "headtohead" / "frozen.txt", _sweep())
    _write(root / "headtohead" / "candidate.txt", _sweep())


def test_check_accepts_a_complete_engine_three_tree(tmp_path):
    _complete_tree(tmp_path)
    assert check.check_transcripts(tmp_path) == []


def test_check_scopes_the_weights_assertion_to_the_weight_families(tmp_path):
    """Depth/oracle/self-play transcripts play the search but need not print the weight vector."""
    _complete_tree(tmp_path)
    # A depth transcript without a weights field is still valid ...
    _write(tmp_path / "curves" / "curve_pooled_d1.txt",
           "RESULT engine=3 depth=1 delta=+0.0100 games=10\n")
    assert check.check_transcripts(tmp_path) == []
    # ... but a weight transcript without one is exactly the defect the stamp exists to catch.
    _write(tmp_path / "weights" / "cards_3x.txt", _sweep(weights=False))
    problems = check.check_transcripts(tmp_path)
    assert any("cards_3x" in p and "weights" in p for p in problems)


def test_check_rejects_a_v2_transcript(tmp_path):
    _complete_tree(tmp_path)
    _write(tmp_path / "curves" / "curve_pooled_d2.txt",
           "RESULT engine=2 depth=2 delta=+0.0100 games=10\n")
    problems = check.check_transcripts(tmp_path)
    assert any("curve_pooled_d2" in p and "engine" in p for p in problems)


def test_check_rejects_a_depth_that_does_not_match_the_artifact(tmp_path):
    """A depth-2 file that played depth 2's neighbour is a correct transcript of the wrong experiment."""
    _complete_tree(tmp_path)
    _write(tmp_path / "curves" / "curve_pooled_d3.txt", _curve(2))
    _write(tmp_path / "blocks" / "r2_oracle.txt",
           "RESULT engine=3 depth=2 search_depth=2 oracle_depth=2 games_per_direction=10\n")

    problems = check.check_transcripts(tmp_path)

    assert any("curve_pooled_d3" in p and "depth" in p for p in problems)
    assert any("r2_oracle.txt" in p and "depth" in p for p in problems)
    # The depth-2 oracle artifact is still correct on its own.
    assert not any("r2_oracle_depth2" in p for p in problems)


def test_check_rejects_dataset_manifests_from_the_old_engine(tmp_path):
    for name, deck in (("primary", 36), ("deck52", 52)):
        _write(tmp_path / "datasets" / name / "manifest.json", json.dumps({
            "engine_version": 3,
            "deck_sizes": [deck],
            "settings": {"deck_size": deck, "seed": 1},
        }))
    for name in ("analysis/data", "analysis/data_deck52"):
        _write(tmp_path / name / "data_quality.json",
               json.dumps({"anomalies": 0, "clean": True}))

    assert check.check_datasets(tmp_path / "datasets", tmp_path / "analysis/data",
                                tmp_path / "analysis/data_deck52") == []

    _write(tmp_path / "datasets" / "primary" / "manifest.json", json.dumps({
        "engine_version": 2,
        "deck_sizes": [36],
        "settings": {"deck_size": 36, "seed": 1},
    }))
    problems = check.check_datasets(tmp_path / "datasets", tmp_path / "analysis/data",
                                    tmp_path / "analysis/data_deck52")
    assert any("primary" in p and "engine" in p for p in problems)


# --- the sweep harness gate -----------------------------------------------------------------------

def _sweep_harness(tmp_path, monkeypatch):
    """Import `_weight_sweep` after satisfying its private-cache requirement, without compiling.

    The module exits at import when `NUMBA_CACHE_DIR` is unset. Nothing in `gates()` is compiled when
    `differing()` is monkeypatched, so this exercises the control flow without a measurement.
    """
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    return importlib.import_module("_weight_sweep")


def test_the_gate_measures_a_ray_the_opening_probe_cannot_distinguish(tmp_path, monkeypatch, capsys):
    """`deck_3x` differs from the incumbent only late, so the 30 openers show no difference.

    The gate used to `sys.exit` here, which dropped a pre-registered ray from the sweep. Its own
    contract says such a vector is reported loudly and measured anyway; this pins the code to it.
    """
    module = _sweep_harness(tmp_path, monkeypatch)
    monkeypatch.setenv("DURAK_EVAL_WEIGHTS", "1.0,2.0,0.5,0.3,4.5")
    monkeypatch.setenv("SWEEP_LABEL", "deck_3x")
    calls = iter((9, 0))  # incumbent-vs-flat finds differences; the measured ray finds none
    monkeypatch.setattr(module, "differing", lambda *args, **kwargs: next(calls))

    module.gates([object()] * 30, 2)  # must return, not raise SystemExit

    out = capsys.readouterr().out
    assert "deck_3x" in out
    assert "late in a" in out


def test_the_gate_still_exits_when_the_incumbent_probe_detects_nothing(tmp_path, monkeypatch):
    """The broken-probe exit is kept: if the incumbent cannot separate from a flat vector, stop."""
    module = _sweep_harness(tmp_path, monkeypatch)
    monkeypatch.setenv("DURAK_EVAL_WEIGHTS", "1.0,2.0,0.5,0.3,4.5")
    monkeypatch.setattr(module, "differing", lambda *args, **kwargs: 0)

    with pytest.raises(SystemExit):
        module.gates([object()] * 30, 2)
