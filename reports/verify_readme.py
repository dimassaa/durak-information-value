"""Verify that every number quoted in the README is the number in the aggregates.

A README is prose, so nothing structurally ties it to the data it claims to summarise. The figure check
(`reports.readme_figures.missing`) covers the images; this covers the digits, and it is the only thing that
catches a stale figure after the data moves.

Each check names the claim and renders the aggregate in its OWN formatting, then requires that string to
appear verbatim in the README. Comparing one format with a different format is not a check: the first
version of this file compared `"+6.03"` against `f"{point:+.2f}"` (which is `"+0.06"`), reported a
mismatch against a correct README, and would have reported a match against a wrong one.

The checks now cover both decks, the effective search resolution, the phase total, the per-opponent gaps,
and the frozen vector. They are deliberately read-only: this file verifies, it never rewrites the README.

Run it:  `.venv/bin/python reports/verify_readme.py`
"""

from __future__ import annotations

import json
from pathlib import Path

AGG = Path("analysis/data")
AGG_52 = Path("analysis/data_deck52")
README = Path("README.md")


def _doc(name: str, root: Path = AGG) -> dict:
    return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))


def _rate(matchups: dict, a: int, b: int):
    """`a`'s win rate against `b`, whichever way round the unordered row was stored."""
    for row in matchups["rows"]:
        if row["strategy_a"] == a and row["strategy_b"] == b:
            return row["win_rate_a"]
        if row["strategy_a"] == b and row["strategy_b"] == a:
            return row["win_rate_b"]
    return None


def checks() -> list:
    """(claim as the README states it, whether the aggregate's own rendering is present)."""
    text = README.read_text(encoding="utf-8")
    poi = _doc("price_of_information")
    poi_52 = _doc("price_of_information", AGG_52)
    delta, curve, ceil = poi["delta"], _doc("depth_curve"), _doc("oracle_ceiling")
    by_depth = {p["depth"]: p for p in curve["points"]}
    ceilings = {r["depth"]: r for r in ceil["readings"]}
    endgame, phase = _doc("endgame_degeneracy"), _doc("phase_profile")
    sweep, surface = _doc("weight_sweep"), _doc("weight_surface")
    seeds, memory, self_play = _doc("seed_robustness"), _doc("memory_horizon"), _doc("self_play")
    selection = _doc("selection")
    resolution = _doc("effective_resolution")
    matchups = _doc("pairwise_matchups")
    overview = _doc("tournament_overview")
    meta = _doc("meta")

    panel = sweep["by_panel_strength"]
    finite = [p for p in memory["points"] if not p["infinite"]]
    unbounded = next(p for p in memory["points"] if p["infinite"])
    late = next(r for r in phase["by_phase"] if r["phase"] == 2)
    endings = {e["phase"]: e["games"] for e in phase["games_ending_in_phase"]}
    late_endings = endings[2]
    total_games = phase["total_games"]

    # The six gaps the README tabulates, computed through the same seat-order-safe helper the figure
    # uses. All six are positive; `CHEATER_DOC` is +0.0379, not the -0.0379 an earlier correction
    # reported after reading `win_rate_b` where the search arm is the first-named side.
    opponents = {1: "AUTO_DEFEND", 2: "RANDOM", 3: "GREEDY", 4: "CONSERVATIVE", 7: "CHEATER_DOC"}
    gaps = {name: _rate(matchups, 6, sid) - _rate(matchups, 5, sid)
            for sid, name in opponents.items()}
    gaps["SEARCH_UNIFORM"] = _rate(matchups, 6, 5) - _rate(matchups, 5, 6)

    uniform_resolution = next(r for r in resolution["rows"] if r["strategy_id"] == 5)

    def present(s: str) -> bool:
        return s in text

    return [
        ("headline +7.48 points", present(f"{delta['point'] * 100:+.2f}")),
        ("headline CI", present(f"[{delta['ci'][0]:+.4f}, {delta['ci'][1]:+.4f}]")),
        ("paired games 53,024", present(f"{poi['informed']['n']:,}")),
        ("wins 28,494 vs 24,530",
         present(f"{poi['informed']['wins']:,}") and present(f"{poi['uniform']['wins']:,}")),
        ("McNemar p", present(f"{delta['mcnemar']:.2e}")),
        ("deck 52 delta", present(f"{poi_52['delta']['point'] * 100:+.2f}")),
        ("deck 52 CI",
         present(f"[{poi_52['delta']['ci'][0]:+.4f}, {poi_52['delta']['ci'][1]:+.4f}]")),
        ("engine v3", present(f"v{meta['engine_version']}") and meta["engine_version"] == 3),
        ("per-opponent SEARCH_UNIFORM gap", present(f"{gaps['SEARCH_UNIFORM']:+.4f}")),
        ("per-opponent GREEDY gap", present(f"{gaps['GREEDY']:+.4f}")),
        ("per-opponent AUTO_DEFEND gap", present(f"{gaps['AUTO_DEFEND']:+.4f}")),
        ("per-opponent CONSERVATIVE gap", present(f"{gaps['CONSERVATIVE']:+.4f}")),
        ("per-opponent RANDOM gap", present(f"{gaps['RANDOM']:+.4f}")),
        # Positive, not negative: reading `win_rate_b` on the rows where the search arm is first-named
        # is the orientation bug that produced a phantom `-0.0379` correction. The raw head-to-head
        # counts (24,243 informed wins to 22,235 uniform, both out of 53,024) settle the sign.
        ("per-opponent CHEATER_DOC gap",
         gaps["CHEATER_DOC"] > 0 and present(f"{gaps['CHEATER_DOC']:+.4f}")),
        ("depth 1 delta and interval",
         present(f"{by_depth[1]['delta']:+.4f}") and
         present(f"[{by_depth[1]['ci'][0]:.4f}, {by_depth[1]['ci'][1]:.4f}]")),
        ("depth 2 delta and interval",
         present(f"{by_depth[2]['delta']:+.4f}") and
         present(f"[{by_depth[2]['ci'][0]:.4f}, {by_depth[2]['ci'][1]:.4f}]")),
        ("depth 3 delta and interval",
         present(f"{by_depth[3]['delta']:+.4f}") and
         present(f"[{by_depth[3]['ci'][0]:.4f}, {by_depth[3]['ci'][1]:.4f}]")),
        ("depth 4 delta and interval",
         present(f"{by_depth[4]['delta']:+.4f}") and
         present(f"[{by_depth[4]['ci'][0]:.4f}, {by_depth[4]['ci'][1]:.4f}]")),
        ("informed vs GREEDY at depth 4",
         present(f"{by_depth[4]['win_rates']['informed vs GREEDY']:.4f}")),
        ("ceiling depth 2", present(f"{ceilings[2]['ceiling_delta']:+.4f}")),
        ("ceiling depth 4", present(f"{ceilings[4]['ceiling_delta']:+.4f}")),
        ("oracle vs informed depth 2",
         present(f"{ceilings[2]['oracle_vs_informed_delta']:+.4f}")),
        ("oracle vs informed depth 4",
         present(f"{ceilings[4]['oracle_vs_informed_delta']:+.4f}")),
        ("oracle vs informed depth 2 delta CI",
         present(f"[{ceilings[2]['oracle_vs_informed_delta_ci'][0]:+.4f}, "
                 f"{ceilings[2]['oracle_vs_informed_delta_ci'][1]:+.4f}]")),
        ("oracle vs informed depth 4 delta CI",
         present(f"[{ceilings[4]['oracle_vs_informed_delta_ci'][0]:+.4f}, "
                 f"{ceilings[4]['oracle_vs_informed_delta_ci'][1]:+.4f}]")),
        # The claim itself, not only its inputs: depth 2 is a tie and depth 4 is an advantage.
        ("depth 2 oracle gap includes zero",
         ceilings[2]["oracle_vs_informed_delta_ci"][0] <= 0
         <= ceilings[2]["oracle_vs_informed_delta_ci"][1]
         and present("tie within noise")),
        ("depth 4 oracle gap excludes zero",
         ceilings[4]["oracle_vs_informed_delta_ci"][0] > 0
         and present("oracle is stronger")),
        ("84.7% unopposed last cards", present(f"{endgame['single_card_attack_win_rate'] * 100:.1f}%")),
        ("late-phase share of rounds", present(f"{late['share_of_rounds'] * 100:.1f}%")),
        ("phase endings are per game",
         sum(endings.values()) == total_games == _doc("data_quality")["games"]),
        ("late-phase ending count",
         present(f"{late_endings:,} of {total_games:,}")),
        ("late-phase ending rate",
         present(f"{late_endings / sum(endings.values()) * 100:.2f}%")),
        # All seven, so a one-digit slip in any row is caught. This is what missed the old
        # CONSERVATIVE 0.171 (aggregate 0.170473 -> 0.170).
        ("all seven field rates tabulated",
         len(overview["rows"]) == 7 and
         all(present(f"{row['win_rate']:.3f}") for row in overview["rows"])),
        ("RANDOM vs SEARCH_INFORMED on deck 36",
         present(f"{_rate(matchups, 2, 6) * 100:.1f}%")),
        ("RANDOM vs SEARCH_UNIFORM on deck 36",
         present(f"{_rate(matchups, 2, 5) * 100:.1f}%")),
        ("RANDOM vs SEARCH_INFORMED on deck 52",
         present(f"{_rate(_doc('pairwise_matchups', AGG_52), 2, 6) * 100:.1f}%")),
        ("RANDOM vs SEARCH_UNIFORM on deck 52",
         present(f"{_rate(_doc('pairwise_matchups', AGG_52), 2, 5) * 100:.1f}%")),
        ("panel spread low", present(f"{min(p['panel_mean'] for p in panel):.3f}")),
        ("panel spread high", present(f"{max(p['panel_mean'] for p in panel):.3f}")),
        ("panel spread factor",
         present(f"{max(p['panel_mean'] for p in panel) / min(p['panel_mean'] for p in panel):.1f}")),
        ("delta spread low", present(f"{min(p['delta'] for p in panel):+.4f}")),
        ("delta spread high", present(f"{max(p['delta'] for p in panel):+.4f}")),
        ("frozen vector", present("(" + ", ".join(str(float(v)) for v in selection["frozen_weights"]) + ")")),
        ("frozen panel mean", present(f"{selection['candidate']['panel_mean']:.4f}")),
        ("previous frozen panel mean", present(f"{selection['previous_frozen']['panel_mean']:.4f}")),
        # The selection table must be recomputable from its own committed numbers, not just from the
        # gitignored transcripts. Panel mean is the unweighted mean of the five opponent rates.
        ("candidate panel mean recomputes",
         abs(sum(selection["candidate"]["win_rates"].values()) / 5
             - selection["candidate"]["panel_mean"]) < 5e-5),
        ("previous frozen panel mean recomputes",
         abs(sum(selection["previous_frozen"]["win_rates"].values()) / 5
             - selection["previous_frozen"]["panel_mean"]) < 5e-5),
        ("second finalist panel mean recomputes",
         abs(sum(selection["second"]["win_rates"].values()) / 5
             - selection["second"]["panel_mean"]) < 5e-5),
        ("selection carries wins and decided",
         all(len(part.get("wins") or {}) == 5 and len(part.get("decided") or {}) == 5
             for part in (selection["candidate"], selection["previous_frozen"],
                          selection["second"]))),
        ("selection disjoint only on CHEATER_DOC",
         selection["disjoint_opponents"] == ["CHEATER_DOC"]),
        ("surface top is the frozen vector",
         surface["selected_weights"] == ",".join(str(float(v)) for v in selection["frozen_weights"])),
        ("finite memory range low", present(f"{min(p['delta'] for p in finite):.4f}")),
        ("finite memory range high", present(f"{max(p['delta'] for p in finite):.4f}")),
        ("unbounded memory", present(f"{unbounded['delta']:.4f}")),
        ("5 seeds, all positive",
         len(seeds["points"]) == 5 and seeds["all_positive"] is True),
        ("seed range", present(f"{min(p['delta'] for p in seeds['points']):+.4f}") and
         present(f"{max(p['delta'] for p in seeds['points']):+.4f}")),
        ("self-play range",
         present(f"{min(p['self_play_win_rate'] for p in self_play['points']):.4f}") and
         present(f"{max(p['self_play_win_rate'] for p in self_play['points']):.4f}")),
        ("self-play vs GREEDY maximum",
         present(f"{max(p['vs_greedy'] for p in self_play['points']):.4f}")),
        ("effective resolution",
         present(f"{uniform_resolution['mean_hypotheses']:.1f}") and
         resolution["informed_is_single_hypothesis"] and
         any(r["strategy_id"] == 6 for r in resolution["rows"])),
        ("1,140,016 games per deck, 0 anomalies",
         _doc("data_quality")["games"] == 1140016 and
         _doc("data_quality")["anomalies"] == 0 and
         _doc("data_quality", AGG_52)["games"] == 1140016),
    ]


def main() -> int:
    rows = checks()
    bad = [name for name, ok in rows if not ok]
    for name, ok in rows:
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
    print(f"\n{len(rows)} numbers checked, {len(bad)} disagree with the aggregates")
    for name in bad:
        print(f"  DISAGREES: {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
