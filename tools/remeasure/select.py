"""Rank the weight vectors and apply the pre-registered selection rule.

Two commands, deliberately split:

``screen``
    Reads the ray sweep (``results/weights``) and the surface (``results/surface``), ranks every vector
    by ``panel_mean``, and prints the finalist command for the top two plus the frozen vector. It never
    sorts by the delta. The delta is recorded and printed, but ordering by it would select the vector
    that makes the project's headline look best, which is the defect this correction exists to remove.

``decide``
    Reads the finalist head-to-heads (``results/headtohead``) and applies the rule fixed before any
    corrected number was seen: adopt the candidate unless its 95% Wilson interval overlaps the frozen
    vector's on all five panel opponents, in which case the two are indistinguishable and the frozen
    vector stays.

Standard library plus the project's frozen constants; no third-party dependency and no measurement.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Run as `.venv/bin/python tools/remeasure/select.py` (the plan's command), Python puts
# `tools/remeasure` on sys.path, not the repository root. The repository root is added here so the
# project's frozen constants are the ones the selector reads.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from durak.evaluation import SELECTED_WEIGHTS  # noqa: E402
from durak.versions import ENGINE_VERSION  # noqa: E402

#: The fixed yardstick from `_weight_sweep.py`. Named here rather than imported because importing that
#: module requires a private NUMBA_CACHE_DIR and would exit before this file could print a table.
PANEL = ("RANDOM", "GREEDY", "AUTO_DEFEND", "CONSERVATIVE", "CHEATER_DOC")

RESULT = re.compile(r"^\s*RESULT\b(?P<rest>.*)$", re.MULTILINE)
KV = re.compile(r"(?P<key>\w+)=(?P<value>[^\s]+)")
STRENGTH = re.compile(
    r"(?m)^\s*strength vs (?P<name>\w+)\s+(?P<rate>\d\.\d+)\s+"
    r"95% CI \[(?P<lo>\d\.\d+), (?P<hi>\d\.\d+)\]"
)


class SelectionError(RuntimeError):
    """A transcript is missing something the rule needs. Never guessed around."""


@dataclass(frozen=True)
class Variant:
    """One measured vector, with the fields the ranking and the decision consume."""

    label: str
    weights: tuple[float, ...]
    panel_mean: float | None
    delta: float | None
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    engine: int | None = None
    source: Path | None = None


def _csv(weights) -> str:
    return ",".join(str(float(v)) for v in weights)


def _same_weights(a, b) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) < 1e-9 for x, y in zip(a, b))


def _fields(rest: str) -> dict:
    out = {}
    for match in KV.finditer(rest):
        value = match.group("value")
        try:
            out[match.group("key")] = float(value) if "." in value else int(value)
        except ValueError:
            out[match.group("key")] = value
    return out


def _last_result(text: str) -> dict | None:
    result = None
    for line in text.splitlines():
        match = RESULT.match(line)
        if match:
            result = _fields(match.group("rest"))
    return result


def _weights(value) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in str(value).split(","))
    except ValueError as exc:
        raise SelectionError(f"unreadable weight vector {value!r}") from exc


def parse_transcript(path: Path) -> Variant | None:
    """One transcript as a variant, or None for a transcript from another engine version.

    A v2 transcript predates the `engine=` stamp and cannot be distinguished from a malformed v3 one by
    anything else it prints. Skipping it, loudly, is the only safe option: ranking it beside v3
    measurements would mix two engines in one table, which is exactly what the re-measurement forbids.

    A file with no `RESULT` line is NOT skipped. Omitting it would shrink the ranking while leaving it
    looking complete, and the vector that is missing may be the one that would have won.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    result = _last_result(text)
    if result is None:
        raise SelectionError(f"{path}: no RESULT line; the transcript is incomplete")
    engine = result.get("engine")
    if engine != ENGINE_VERSION:
        print(f"ignoring {path}: engine={engine}, not {ENGINE_VERSION}", file=sys.stderr)
        return None
    for key in ("label", "weights", "panel_mean"):
        if key not in result:
            raise SelectionError(f"{path}: RESULT has no {key}= field")
    intervals = {}
    for match in STRENGTH.finditer(text):
        intervals[match.group("name")] = (float(match.group("lo")), float(match.group("hi")))
    return Variant(
        label=str(result["label"]),
        weights=_weights(result["weights"]),
        panel_mean=float(result["panel_mean"]),
        delta=float(result["delta"]) if "delta" in result else None,
        intervals=intervals,
        engine=int(engine),
        source=Path(path),
    )


def load_variants(directory: Path) -> list[Variant]:
    """Every v3 transcript directly under `directory`."""
    variants = []
    for path in sorted(Path(directory).glob("*.txt")):
        variant = parse_transcript(path)
        if variant is not None:
            variants.append(variant)
    return variants


def _find_frozen(variants, frozen_weights) -> Variant | None:
    for variant in variants:
        if _same_weights(variant.weights, frozen_weights):
            return variant
    return None


def screen(root, frozen_weights=None) -> dict:
    """Rank the rays and the surface by panel strength and build the finalist command.

    Returns a dict with: `ranked` (all variants, panel_mean descending), `top` (two), `frozen` (the
    measured variant matching the frozen vector, or None), `finalists` (label/weights pairs for the
    command), and `command`.
    """
    frozen_weights = tuple(SELECTED_WEIGHTS if frozen_weights is None else frozen_weights)
    root = Path(root)
    variants = load_variants(root / "weights") + load_variants(root / "surface")
    if len(variants) < 2:
        raise SelectionError(
            f"found {len(variants)} engine-{ENGINE_VERSION} transcripts under {root}; "
            f"run the weight rays and the surface first"
        )

    ranked = sorted(variants, key=lambda v: (-(v.panel_mean or 0.0), v.label))
    top = ranked[:2]
    frozen = _find_frozen(variants, frozen_weights)

    finalists: list[tuple[str, tuple[float, ...]]] = [(v.label, v.weights) for v in top]
    if frozen is None:
        # Not measured under its own label: it still has to be in the head-to-head, because it is the
        # vector the candidate must be indistinguishable FROM. The synthetic entry is labelled `frozen`
        # so the command is runnable without a transcript that does not exist yet.
        frozen = Variant("frozen", frozen_weights, None, None)
        finalists.append(("frozen", frozen_weights))
    elif not any(_same_weights(frozen.weights, v.weights) for v in top):
        finalists.append((frozen.label, frozen.weights))

    command = "bash tools/remeasure/run_finalists.sh " + " ".join(
        f'"{label}:{_csv(weights)}"' for label, weights in finalists
    )
    return {
        "ranked": ranked,
        "top": top,
        "frozen": frozen,
        "finalists": finalists,
        "command": command,
    }


def _overlap(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def decide(root, frozen_weights=None) -> dict:
    """Apply the fixed rule to the finalist head-to-heads.

    Returns `candidate`, `frozen`, `second` (the other finalist, for context), `overlaps` per panel
    opponent, `decision` (``keep_frozen`` or ``adopt_candidate``), and the `rule` text.
    """
    frozen_weights = tuple(SELECTED_WEIGHTS if frozen_weights is None else frozen_weights)
    directory = Path(root) / "headtohead"
    variants = load_variants(directory)
    if len(variants) < 2:
        raise SelectionError(
            f"found {len(variants)} engine-{ENGINE_VERSION} finalist transcripts under {directory}; "
            f"the decision needs the candidate and the frozen vector"
        )

    ranked = sorted(variants, key=lambda v: (-(v.panel_mean or 0.0), v.label))
    frozen = _find_frozen(variants, frozen_weights)
    if frozen is None:
        seen = "; ".join(f"{v.label}={_csv(v.weights)}" for v in variants)
        raise SelectionError(
            f"no finalist transcript measures the frozen vector {_csv(frozen_weights)} ({seen})"
        )
    if _same_weights(ranked[0].weights, frozen.weights):
        raise SelectionError(
            "candidate and frozen vector are the same; the default frozen vector is now the ADOPTED "
            "one, so a bare `decide` compares it with itself. Pass `--frozen 3.0,2.0,0.5,0.3,1.5` to "
            "reproduce the correction's decision against the pre-correction vector."
        )

    candidate = ranked[0]
    second = next((v for v in ranked if v is not candidate), None)

    for variant in (candidate, frozen):
        missing = [name for name in PANEL if name not in variant.intervals]
        if missing:
            raise SelectionError(
                f"{variant.source}: no 95% CI for {', '.join(missing)}; the rule cannot be applied "
                f"to a missing interval and will not treat it as overlap"
            )

    overlaps = {
        name: _overlap(candidate.intervals[name], frozen.intervals[name]) for name in PANEL
    }
    # The rule is asymmetric on purpose. A candidate must show a disjoint interval somewhere to
    # displace the vector every published number was measured with; otherwise the difference is inside
    # the noise this study can resolve, and switching would change the instrument for no evidence.
    decision = "keep_frozen" if all(overlaps.values()) else "adopt_candidate"
    return {
        "candidate": candidate,
        "frozen": frozen,
        "second": second,
        "overlaps": overlaps,
        "decision": decision,
        "frozen_weights": frozen_weights,
        "rule": "keep the frozen vector only if the candidate's and the frozen vector's 95% Wilson "
                "intervals overlap on all five panel opponents; otherwise adopt the candidate. The "
                "delta is recorded and never the criterion.",
    }


def _fmt_interval(interval) -> str:
    if not interval:
        return "n/a"
    return f"[{interval[0]:.4f}, {interval[1]:.4f}]"


def format_screen(result: dict) -> str:
    lines = [
        f"{'label':<22} {'panel_mean':>10} {'delta':>8}  opponents",
        "-" * 78,
    ]
    frozen = result["frozen"]
    for variant in result["ranked"]:
        mark = "*" if frozen is not None and _same_weights(variant.weights, frozen.weights) else " "
        delta = f"{variant.delta:+.4f}" if variant.delta is not None else "n/a"
        lines.append(f"{mark}{variant.label:<21} {variant.panel_mean or 0.0:>10.4f} "
                     f"{delta:>8}  {len(variant.intervals)}")
    lines.append("-" * 78)
    lines.append("* marks the frozen vector; ordering is panel_mean, never delta")
    lines.append("")
    lines.append("finalists:")
    for label, weights in result["finalists"]:
        lines.append(f"  {label}: {_csv(weights)}")
    lines.append("")
    lines.append(result["command"])
    return "\n".join(lines)


def format_decide(result: dict) -> str:
    candidate, frozen = result["candidate"], result["frozen"]
    lines = [
        f"{'opponent':<14} {'candidate':<22} {'frozen':<22} overlap",
        "-" * 74,
    ]
    for name in PANEL:
        lines.append(f"{name:<14} {_fmt_interval(candidate.intervals[name]):<22} "
                     f"{_fmt_interval(frozen.intervals[name]):<22} {result['overlaps'][name]}")
    lines.append("-" * 74)
    lines.append(f"candidate {candidate.label} panel_mean={candidate.panel_mean:.4f} "
                 f"delta={candidate.delta:+.4f} (recorded, not used)")
    lines.append(f"frozen    {frozen.label} panel_mean={frozen.panel_mean:.4f} "
                 f"delta={frozen.delta:+.4f} (recorded, not used)")
    if result["second"] is not None and result["second"] is not candidate:
        lines.append(f"second    {result['second'].label} "
                     f"panel_mean={result['second'].panel_mean:.4f} (context only)")
    lines.append("")
    lines.append(f"decision: {result['decision']}")
    if result["decision"] == "keep_frozen":
        lines.append(f"freeze:   {_csv(result['frozen_weights'])}")
    else:
        lines.append(f"freeze:   {_csv(candidate.weights)}")
    lines.append(f"rule:     {result['rule']}")
    return "\n".join(lines)


def _frozen_arg(value: str):
    return tuple(float(part) for part in value.split(","))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("screen", "decide"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, default=Path("results"))
        command.add_argument(
            "--frozen", type=_frozen_arg, default=None,
            help="override the frozen vector (comma-separated). For `decide`, pass the PRE-correction "
                 "vector `3.0,2.0,0.5,0.3,1.5`: the built-in default is now the adopted vector, and a "
                 "bare `decide` would compare that vector with itself.")
    args = parser.parse_args(argv)

    try:
        if args.command == "screen":
            print(format_screen(screen(args.root, args.frozen)))
        else:
            print(format_decide(decide(args.root, args.frozen)))
    except SelectionError as exc:
        print(f"select: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
