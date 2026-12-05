"""Is the corrected re-measurement complete, and was every family measured on engine 3?

Completion here is an artefact with content, not a process being absent. A missing transcript is
MISSING; a transcript without its `RESULT` line is INCOMPLETE. This is the same rule `_check_runs.py`
applied to the v2 runs, extended with the stamp that makes a mixed-engine tree impossible to miss.

The weights assertion is scoped to the families that measure a weight vector. Every family prints the
engine version and its depth, but the depth curve, the oracle and self-play do not print the vector --
requiring `weights=` from them would pass only if the header happened to repeat a constant, which is a
test of the header rather than of the run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Run as `.venv/bin/python tools/remeasure/check.py`: Python then puts `tools/remeasure` on sys.path,
# not the repository root, so the project's version constant needs the root added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from durak.versions import ENGINE_VERSION  # noqa: E402

WEIGHT_LABELS = (
    "incumbent", "cards_3x", "cards_5x", "trumps_half", "trumps_off", "trumps_3x",
    "high_4x", "role_off", "deck_3x", "cards_up_trumps_down", "cards_down_trumps_up",
    "cards_only",
)
SURFACE_LABELS = (
    "ray_cards_2.0", "ray_cards_2.5", "ray_cards_3.5", "ray_cards_4.0",
    "grid_trumps_1.0", "grid_trumps_3.0", "grid_deck_0.5", "random_a", "random_b",
)
MEMORY_LABELS = ("M0", "M2", "M4", "M8", "M16", "M1000000")
SEED_LABELS = ("seed1", "seed2", "seed3", "seed4", "seed5")

#: `\bdepth=` as a whole token: `search_depth=` and `oracle_depth=` must not satisfy the depth check.
DEPTH = re.compile(r"(?<!\w)depth=(?P<depth>\d+)")

#: The depth each artifact's filename promises. A file named depth 2 that played depth 4 is a perfect
#: transcript of the wrong experiment -- the oracle's `ORACLE_DEPTH` vs `DURAK_ORACLE_DEPTH` naming bug
#: produced exactly that, and a presence-only check would have passed it.
EXPECTED_DEPTHS = {
    "curve_pooled_d1": 1,
    "curve_pooled_d2": 2,
    "curve_pooled_d3": 3,
    "curve_pooled_d4": 4,
    "r2_oracle_depth2": 2,
    "r2_oracle": 4,
}


@dataclass(frozen=True)
class Family:
    """A set of transcripts that must exist, carry `RESULT engine=3 depth=`, and optionally weights."""

    name: str
    directory: str
    labels: tuple[str, ...] | None  # None means "every *.txt in the directory"
    require_weights: bool
    minimum: int = 1


FAMILIES = (
    Family("weight rays", "weights", WEIGHT_LABELS, require_weights=True),
    Family("weight surface", "surface", SURFACE_LABELS, require_weights=True),
    Family("depth curve", "curves", ("curve_pooled_d1", "curve_pooled_d2", "curve_pooled_d3",
                                     "curve_pooled_d4"), require_weights=False),
    Family("oracle ceiling", "blocks", ("r2_oracle_depth2", "r2_oracle"), require_weights=False),
    Family("memory horizon", "memory", MEMORY_LABELS, require_weights=False),
    Family("seed robustness", "seeds", SEED_LABELS, require_weights=False),
    Family("self-play", "blocks", ("r10_selfplay",), require_weights=False),
    # The finalists are 2-3 labels chosen by the selector, so they are counted rather than named. The
    # run script clears the directory first, which is why a stale v2 file here is a failure and not a
    # row to skip.
    Family("finalists", "headtohead", None, require_weights=True, minimum=2),
)


def _result_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip().startswith("RESULT")]


def check_transcripts(root, engine: int = ENGINE_VERSION) -> list[str]:
    """Every problem found in the run transcript tree. An empty list means complete."""
    root = Path(root)
    problems = []
    for family in FAMILIES:
        directory = root / family.directory
        if family.labels is None:
            paths = sorted(directory.glob("*.txt"))
            if len(paths) < family.minimum:
                problems.append(
                    f"{family.name}: found {len(paths)} transcripts under {directory}, "
                    f"need at least {family.minimum}"
                )
        else:
            paths = [directory / f"{label}.txt" for label in family.labels]
            missing = [path.name for path in paths if not path.exists()]
            if missing:
                problems.append(f"{family.name}: missing {', '.join(missing)} under {directory}")
            # A missing file must not short-circuit the check for the others. It did: as soon as one
            # ray was absent, every present ray went unexamined, so a zero-byte or truncated transcript
            # passed as OK -- the same "a file exists, therefore the run completed" error this module
            # exists to reject.
            paths = [path for path in paths if path.exists()]

        for path in paths:
            text = path.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                problems.append(f"{family.name}: {path} is INCOMPLETE (empty, no RESULT line)")
                continue
            results = _result_lines(text)
            if not results:
                problems.append(f"{family.name}: {path} is INCOMPLETE (no RESULT line)")
                continue
            stamped = [line for line in results
                       if f"engine={engine}" in line and DEPTH.search(line)]
            if not stamped:
                problems.append(
                    f"{family.name}: {path} has no RESULT line stamped engine={engine} and depth="
                )
                continue
            expected = EXPECTED_DEPTHS.get(path.stem)
            if expected is not None:
                played = sorted({int(match.group("depth"))
                                 for line in stamped for match in DEPTH.finditer(line)})
                if expected not in played:
                    problems.append(
                        f"{family.name}: {path} reports depth={played} but the artifact is depth "
                        f"{expected}"
                    )
            if family.require_weights and not any("weights=" in line for line in results):
                problems.append(f"{family.name}: {path} RESULT line has no weights=")
    return problems


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_datasets(datasets_dir, primary_aggregates, deck52_aggregates,
                   engine: int = ENGINE_VERSION) -> list[str]:
    """The two publication datasets: engine 3, the right deck and seed, zero anomalies."""
    datasets_dir = Path(datasets_dir)
    problems = []
    for name, deck in (("primary", 36), ("deck52", 52)):
        manifest = _read_json(datasets_dir / name / "manifest.json")
        if manifest is None:
            problems.append(f"dataset {name}: missing manifest.json")
            continue
        if manifest.get("engine_version") != engine:
            problems.append(f"dataset {name}: engine_version={manifest.get('engine_version')}, "
                            f"not {engine}")
        if manifest.get("deck_sizes") != [deck]:
            problems.append(f"dataset {name}: deck_sizes={manifest.get('deck_sizes')}, not [{deck}]")
        settings = manifest.get("settings") or {}
        if settings.get("deck_size") != deck:
            problems.append(f"dataset {name}: settings.deck_size={settings.get('deck_size')}, "
                            f"not {deck}")
        if settings.get("seed") != 1:
            problems.append(f"dataset {name}: settings.seed={settings.get('seed')}, not 1")

    for label, directory in (("primary", Path(primary_aggregates)),
                             ("deck52", Path(deck52_aggregates))):
        quality = _read_json(directory / "data_quality.json")
        if quality is None:
            problems.append(f"dataset {label}: missing {directory / 'data_quality.json'}")
            continue
        if quality.get("anomalies") != 0:
            problems.append(f"dataset {label}: {quality.get('anomalies')} anomalies")
        if quality.get("clean") is not True:
            problems.append(f"dataset {label}: data_quality.clean is not true")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--aggregates", type=Path, default=Path("analysis/data"))
    parser.add_argument("--aggregates-deck52", type=Path, default=Path("analysis/data_deck52"))
    args = parser.parse_args(argv)

    problems = check_transcripts(args.root)
    problems += check_datasets(args.datasets, args.aggregates, args.aggregates_deck52)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        print(f"\n{len(problems)} problem(s): the re-measurement is not complete")
        return 1
    print(f"all families and both datasets are engine {ENGINE_VERSION} and complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
