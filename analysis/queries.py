"""The report queries: one dataset in, the JSON the reports draw from out.

Shape of the thing
------------------
Every query is a function from a dataset directory to a plain Python structure, and `build_all` is the
only thing that writes files. That split is deliberate: a query can be tested against a dataset whose
answer is known in advance without touching the filesystem, and a bug in the arithmetic cannot hide
behind a bug in the serialisation.

What each query is for
----------------------
* `price_of_information` -- the project's primary result. The informed arm against the uninformed arm on
  matched games, aggregated over both seat orders, with a paired test. The comparison is PAIRED because
  both arms play the same games: an unpaired comparison of two rates from the same games throws away
  exactly the pairing that makes the estimate precise.
* `tournament_overview` -- every strategy's marginal rate against the whole field. Useful for the shape
  of the tournament, useless across studies, because the rate depends on who else played.
* `opponent_independent_strength` -- rates against `RANDOM` alone. The only rate that survives a change
  of strategy palette, which is why it is emitted as its own document beside the marginal ones.
* `rules_and_dealing` -- the first-attacker split and dealing statistics, so a positional effect can be
  told from a dealing effect.
* `data_quality` -- the audit. A report may only be produced from a clean dataset.

Rounding happens once, at serialisation. Nothing in here rounds, because a delta rounded before being
tested against zero can cross the line between "not significant" and "significant" with no way to tell
from the output.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager, nullcontext
from pathlib import Path

import duckdb
import numpy as np

from analysis.stats import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    proportion_diff_interval,
    wilson_interval,
)
from durak.strategies import RANDOM, SEARCH_INFORMED, SEARCH_UNIFORM

#: Spec 8.1's primary metric is pinned to the 36-card deck. The 52-card deck exists in the dataset for
#: the sensitivity analysis and must not silently enter the headline number.
PRIMARY_DECK_SIZE = 36


@contextmanager
def deck_scope(deck_size: int):
    """Temporarily point every query at one deck size.

    The pin exists so the 52-card deck cannot leak into the headline, and hard-coding it had the opposite
    failure: building aggregates from a 52-card dataset produced documents full of `null` -- not a zero
    result, an EMPTY one -- because every query filtered on a deck the dataset did not contain. A reader
    sees a JSON with a key and no number, which is the easiest shape in which to mistake absence for a
    finding.

    Scoped with try/finally so a failing query cannot leave the pin moved for the next caller.
    """
    global PRIMARY_DECK_SIZE
    previous = PRIMARY_DECK_SIZE
    PRIMARY_DECK_SIZE = int(deck_size)
    try:
        yield PRIMARY_DECK_SIZE
    finally:
        PRIMARY_DECK_SIZE = previous

#: Bootstrap resamples for the effect interval. Fixed rather than derived from the data so the number of
#: resamples is not itself a tuned parameter; the interval's width is stable well below this.
BOOTSTRAP_RESAMPLES = 10_000

_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"


def _connect(dataset_dir) -> duckdb.DuckDBPyConnection:
    """A DuckDB session with the published views loaded from `analysis/schema.sql`.

    The views are executed rather than reimplemented here. A second copy of the version filter would be
    free to drift from the SQL the reports publish, and the two would then disagree about which rows
    exist -- with no error anywhere.
    """
    con = duckdb.connect()
    con.execute(f"SET VARIABLE dataset_root='{dataset_dir}'")
    body = "\n".join(
        line for line in _SQL_PATH.read_text().splitlines() if not line.strip().startswith("--")
    )
    for statement in [s.strip() for s in body.split(";") if s.strip()]:
        con.execute(statement)
    return con


def _rate(con, sql, params=()) -> dict:
    """Run a single-row rate query into the standard `{n, wins, win_rate, ci}` shape."""
    n, wins = con.execute(sql, params).fetchone()
    return {"n": int(n), "wins": int(wins), "win_rate": float(wins) / n if n else None,
            "ci": list(wilson_interval(int(wins), int(n)))} if n else \
        {"n": 0, "wins": 0, "win_rate": None, "ci": None}


def price_of_information(dataset_dir) -> dict:
    """The primary result: what perfect knowledge of the opponent's hand is worth.

    Both arms play the *same* games -- same `(run_seed, pairing_index, game_index)` -- so the comparison
    is paired. Both seat orders are aggregated, because running only one direction confounds the
    information effect with the first-attacker advantage: in one direction the informed arm attacks
    first, in the other it defends.

    Three things travel with the delta because each is what makes it interpretable:
      * the discordant-pair count and McNemar p-value -- whether the difference is more than chance;
      * a paired-bootstrap interval on the effect -- how large it is;
      * an independence-free note that the interval is on the *paired* difference.
    """
    con = _connect(dataset_dir)

    games, informed_wins, uniform_wins = _head_to_head(con)
    b, c = informed_wins, uniform_wins
    informed = {"n": games, "wins": informed_wins,
                "win_rate": informed_wins / games if games else None,
                "ci": list(wilson_interval(informed_wins, games)) if games else None}
    uniform = {"n": games, "wins": uniform_wins,
               "win_rate": uniform_wins / games if games else None,
               "ci": list(wilson_interval(uniform_wins, games)) if games else None}

    delta = None
    if informed["win_rate"] is not None and uniform["win_rate"] is not None:
        paired = _paired_deltas(con)
        boot = paired_bootstrap(paired, resamples=BOOTSTRAP_RESAMPLES, seed=0) \
            if paired.size > 1 else (None, None)
        p = mcnemar_exact(b, c)
        delta = {
            "point": informed["win_rate"] - uniform["win_rate"],
            "ci": list(boot) if boot[0] is not None else None,
            "ci_kind": "paired_bootstrap_percentile",
            "discordant_b": b,
            "discordant_c": c,
            "mcnemar": p,
            # A single-test family: Holm over one member is the identity, and stating the adjusted value
            # keeps the report's schema uniform across every metric it carries.
            "adjusted_p": holm_bonferroni([p])[0],
        }

    undecided = con.execute(f"""
        SELECT COUNT(*) FROM games WHERE deck_size = {PRIMARY_DECK_SIZE} AND winner < 0
    """).fetchone()[0]

    con.close()
    return {
        "metric": "price_of_information",
        "deck_size": PRIMARY_DECK_SIZE,
        "comparison": "head_to_head",
        "informed": informed,
        "uniform": uniform,
        "delta": delta,
        "undecided_games": int(undecided),
        "undecided_note": (
            "Undecided games are excluded from every rate rather than counted as losses. A game that "
            "hit the round cap has no outcome, and scoring it would invent one."
        ),
    }


def _head_to_head(con):
    """Games where the two arms played EACH OTHER, with the outcome expressed per arm.

    This is the only comparison that isolates information. A rate measured against the whole field mixes
    the information effect with how strong each arm's other opponents were, and in an eight-strategy
    tournament those opponents are most of the field -- which is why the field-wide version read +0.012
    while the head-to-head reads +0.070.

    `winner` is a seat, so the outcome is resolved by which strategy occupied which seat.
    """
    rows = con.execute(f"""
        SELECT
            SUM(CASE WHEN winner >= 0 THEN 1 ELSE 0 END)                                     AS games,
            SUM(CASE WHEN winner >= 0 AND
                     ((strategy_p0 = {SEARCH_INFORMED} AND winner = 0)
                   OR (strategy_p1 = {SEARCH_INFORMED} AND winner = 1)) THEN 1 ELSE 0 END)   AS informed_wins,
            SUM(CASE WHEN winner >= 0 AND
                     ((strategy_p0 = {SEARCH_UNIFORM} AND winner = 0)
                   OR (strategy_p1 = {SEARCH_UNIFORM} AND winner = 1)) THEN 1 ELSE 0 END)   AS uniform_wins
        FROM games
        WHERE deck_size = {PRIMARY_DECK_SIZE}
          AND ((strategy_p0 = {SEARCH_INFORMED} AND strategy_p1 = {SEARCH_UNIFORM})
            OR (strategy_p0 = {SEARCH_UNIFORM} AND strategy_p1 = {SEARCH_INFORMED}))
    """).fetchone()
    return int(rows[0] or 0), int(rows[1] or 0), int(rows[2] or 0)


def _paired_deltas(con) -> np.ndarray:
    """Per-game signed outcome of the head-to-head: +1 informed win, -1 informed loss.

    Grouped by the game's own cell and index rather than by `game_index` alone. In an eight-strategy
    tournament the same `game_index` occurs in many cells -- cell 0 of every pairing shares index 0 -- so
    grouping on the index alone merged unrelated games and produced an empty bootstrap interval, which
    looked like a vanishing effect rather than a broken join.
    """
    rows = con.execute(f"""
        SELECT g.pairing_index, g.game_index,
               CASE WHEN g.winner = 0 THEN g.strategy_p0 ELSE g.strategy_p1 END AS winner_strategy
        FROM games AS g
        WHERE g.deck_size = {PRIMARY_DECK_SIZE} AND g.winner >= 0
          AND ((g.strategy_p0 = {SEARCH_INFORMED} AND g.strategy_p1 = {SEARCH_UNIFORM})
            OR (g.strategy_p0 = {SEARCH_UNIFORM} AND g.strategy_p1 = {SEARCH_INFORMED}))
    """).fetchall()
    return np.asarray(
        [1.0 if ws == SEARCH_INFORMED else -1.0 for _p, _g, ws in rows], dtype=np.float64
    )


def _participation(con, opponent_only=None):
    """One row per (game, participant): the strategy, whether it won, and whether the game was undecided.

    The subtlety this exists to get right: `winner` is a SEAT (0 or 1), not a strategy id. Seat 0 won
    the game exactly when `winner = 0`. An earlier version of these queries wrote `winner = strategy_p0`,
    which compares a seat against an id and is true only if some strategy happens to be numbered 0 or 1
    -- `AUTO_ATTACK` is. Every rate came out 0.0 or 1.0 and looked like a real result.
    """
    where = "" if opponent_only is None else f" AND strategy_p1 = {int(opponent_only)}"
    rows = con.execute(f"""
        SELECT strategy_id, won, undecided FROM (
            SELECT strategy_p0 AS strategy_id,
                   (winner = 0) AS won,
                   (winner < 0)  AS undecided
            FROM games WHERE TRUE{where.replace('strategy_p1', 'strategy_p1')}
            UNION ALL
            SELECT strategy_p1,
                   (winner = 1),
                   (winner < 0)
            FROM games WHERE TRUE{where}
        )
    """).fetchall()
    return [(int(s), bool(w), bool(u)) for s, w, u in rows]


def tournament_overview(dataset_dir) -> dict:
    """Every strategy's marginal win rate against the whole field, plus a Wilson interval each.

    Marginal, so the rate moves when a strategy joins or leaves the tournament. Read the field
    composition before comparing two such rates across datasets.
    """
    con = _connect(dataset_dir)
    tally = {}
    for strategy_id, won, undecided in _participation(con):
        entry = tally.setdefault(strategy_id, [0, 0, 0])
        entry[0] += 1
        entry[1] += int(won)
        entry[2] += int(undecided)

    out = []
    for strategy_id in sorted(tally):
        trials, wins, undecided = tally[strategy_id]
        out.append({
            "strategy_id": strategy_id,
            "n": trials,
            "wins": wins,
            # Undecided games are in `n` but not in the numerator: they had no outcome, so counting
            # them as losses would invent one.
            "win_rate": float(wins) / trials if trials else None,
            "ci": list(wilson_interval(wins, trials)),
            "undecided_games": undecided,
        })
    con.close()
    return {"metric": "tournament_overview", "rows": out,
            "note": "Marginal rates: they depend on who else played, so they are not comparable across "
                    "datasets with different strategy palettes."}


def opponent_independent_strength(dataset_dir) -> dict:
    """Win rate against `RANDOM` only, per strategy.

    The metric to quote when comparing against another study: it cannot move when a strategy joins the
    tournament, because the opponent is fixed. Its own document so report 2 can show it beside the
    marginal rates rather than mixing the two.
    """
    con = _connect(dataset_dir)
    tally = {}
    for strategy_id, won, _undecided in _participation(con, opponent_only=RANDOM):
        entry = tally.setdefault(strategy_id, [0, 0])
        entry[0] += 1
        entry[1] += int(won)

    out = []
    for strategy_id in sorted(tally):
        if strategy_id == RANDOM:
            # `RANDOM` against `RANDOM` is the symmetry baseline, not a measurement. Its expected value
            # is 0.5 by construction, so reporting it as a strength would be circular.
            continue
        trials, wins = tally[strategy_id]
        out.append({
            "strategy_id": strategy_id,
            "n": trials,
            "wins": wins,
            "win_rate": float(wins) / trials if trials else None,
            "ci": list(wilson_interval(wins, trials)),
        })
    con.close()
    return {
        "metric": "opponent_independent_strength",
        "opponent": RANDOM,
        "rows": out,
        "note": "Against RANDOM only, so the rate does not move when the strategy palette changes. "
                "RANDOM's own row is omitted: its rate against RANDOM is the symmetry baseline, not a "
                "measurement.",
    }


def rules_and_dealing(dataset_dir) -> dict:
    """The first-attacker split and the dealing statistics.

    Exists so a positional effect can be told from a dealing effect: if the seat that attacks first
    wins far more than half, then any rate difference that correlates with the seat is partly about
    position rather than about the thing being measured.
    """
    con = _connect(dataset_dir)
    p0, p1, total = con.execute(
        "SELECT COUNT(*) FILTER (WHERE winner = 0), COUNT(*) FILTER (WHERE winner = 1), "
        "COUNT(*) FROM games"
    ).fetchone()
    # Wins by whoever ATTACKED FIRST. Under `RULE_DERIVED` the first attacker is chosen by the rules and
    # is not seat 0, so this is a different quantity from either seat count and is not derivable from
    # them. Measured at 0.47999 on the primary dataset: the first attacker LOSES about half again as often
    # as it wins, which the two seat counts cannot show because they come out a clean 50/50.
    first_attacker_wins = con.execute(
        "SELECT COUNT(*) FILTER (WHERE first_attacker = winner) FROM games"
    ).fetchone()[0]
    decks = [int(r[0]) for r in con.execute("SELECT DISTINCT deck_size FROM games ORDER BY 1").fetchall()]
    regimes = [r[0] for r in con.execute(
        "SELECT DISTINCT first_attacker_regime FROM games ORDER BY 1").fetchall()]
    both = con.execute("SELECT COUNT(*) FILTER (WHERE both_have_trumps) FROM games").fetchone()[0]
    con.close()
    return {
        "metric": "rules_and_dealing",
        "deck_sizes": decks,
        "regimes": regimes,
        # Named for what they count. These are SEAT wins: the old names said "first_attacker" and read as
        # "wins by the first attacker", which is a different question with a different answer (0.47999).
        "seat0_wins": int(p0),
        "seat1_wins": int(p1),
        "first_attacker_wins": int(first_attacker_wins),
        "games": int(total),
        "both_have_trumps": int(both),
        # Fraction of deals in which AT LEAST ONE player was left without a trump. This is NOT the
        # fraction with no trump in either hand, which is a different and far smaller event: a deal
        # can have one player holding trumps and the other none, and that is counted here. The two
        # differ by an order of magnitude on this dataset (0.344 against 0.021), so the key is named
        # for the event it measures rather than for the one it was first assumed to be.
        "at_least_one_without_trump_rate": (float(total - both) / total) if total else None,
    }


def data_quality(dataset_dir) -> dict:
    """The audit. A report may only be built from a dataset this says is clean.

    `anomalies` is a union over every failure the engine can record, not just an undecided outcome and
    a redeal overflow. The per-flag counts are returned beside it so a failed gate says WHICH invariant
    broke, and `winner < 0` is folded in as well because the fixtures express a deliberate bad game
    that way. Counting only undecided + redeals let an illegal move or a conservation violation pass a
    gate whose entire purpose is to stop the report.
    """
    con = _connect(dataset_dir)
    row = con.execute("""
        SELECT COUNT(*) AS games,
               COUNT(*) FILTER (WHERE winner < 0) AS undecided,
               COUNT(*) FILTER (WHERE flag_redeals_exceeded) AS redeals,
               COUNT(*) FILTER (WHERE flag_round_cap_hit) AS round_cap,
               COUNT(*) FILTER (WHERE flag_illegal_move) AS illegal,
               COUNT(*) FILTER (WHERE flag_card_conservation_violation) AS conservation,
               COUNT(*) FILTER (WHERE flag_both_players_empty) AS both_empty,
               COUNT(*) FILTER (WHERE flag_anomaly_any) AS anomaly_any,
               COUNT(*) FILTER (
                   WHERE winner < 0 OR flag_redeals_exceeded OR flag_round_cap_hit
                      OR flag_illegal_move OR flag_card_conservation_violation
                      OR flag_both_players_empty OR flag_anomaly_any
               ) AS anomalies
        FROM games
    """).fetchone()
    con.close()
    total, undecided, redeals, round_cap, illegal, conservation, both_empty, anomaly_any, anomalies = row
    return {
        "metric": "data_quality",
        "games": int(total),
        "anomalies": int(anomalies),
        "undecided_games": int(undecided),
        "flag_redeals_exceeded": int(redeals),
        "flag_round_cap_hit": int(round_cap),
        "flag_illegal_move": int(illegal),
        "flag_card_conservation_violation": int(conservation),
        "flag_both_players_empty": int(both_empty),
        "flag_anomaly_any": int(anomaly_any),
        "clean": int(anomalies) == 0,
    }


# --- reports 2 and 3 ----------------------------------------------------------------------
#
# Everything below reads LEVEL 1 only.
#
# That is a constraint, not a preference. The level-2 (`rounds`) and level-3 (`moves`) records carry
# `(run_id, game_index)` and nothing else, while `game_index` is CELL-LOCAL: in the 57-cell primary
# run each of the 20,000 indices occurs in all 57 cells, so 1,140,000 games share 20,000 indices.
# `analysis/schema.sql` joins levels 2 and 3 to level 1 on `(run_id, game_index)`, which fans that
# join out by 57 -- 39,073,046 round rows become 2,227,163,622. Every level-2 number is therefore an
# average over 57 unrelated games, and no level-2 number can be attributed to a strategy at all.
#
# The level-1 columns are unaffected: they live on the game row, so a strategy's throw-ins and takes
# are already per-game and need no join. So the rule these queries follow is: measure from level 1,
# and if a quantity is only available at level 2, report that it is unavailable rather than report a
# fan-out average as if it were a measurement. TRACKED IN IMPROVEMENTS.md.


def pairwise_matchups(dataset_dir) -> dict:
    """Every unordered pair of distinct strategies, both seat orders folded in, with a rate each.

    This is the metric that does not depend on the tournament's composition: two strategies played
    each other, so neither rate moved when a third strategy joined the field. That is what
    `tournament_overview`'s marginal rates cannot say, and the reason this table exists beside them.

    Self-play cells are held out of the rows and returned as `self_play`. `RANDOM` vs `RANDOM` is a
    symmetry check on the engine -- its expected value is 0.5 by construction -- and printing it as a
    matchup row would present the check as a measurement of `RANDOM`.
    """
    con = _connect(dataset_dir)
    rows = con.execute("""
        SELECT strategy_a, strategy_b, COUNT(*) AS games,
               COUNT(*) FILTER (WHERE a_won) AS wins_a
        FROM (
            -- ONE ROW PER GAME, not per participation. Resolving the outcome to strategy `a` needs
            -- to know which seat `a` occupied, and that is only knowable per game: unpivoting to
            -- participants first and folding afterwards would count every matchup twice and halve
            -- every rate's denominator along with it.
            SELECT LEAST(strategy_p0, strategy_p1) AS strategy_a,
                   GREATEST(strategy_p0, strategy_p1) AS strategy_b,
                   CASE WHEN strategy_p0 < strategy_p1 THEN winner = 0 ELSE winner = 1 END AS a_won
            FROM games WHERE winner >= 0 AND strategy_p0 <> strategy_p1
        )
        GROUP BY 1, 2 ORDER BY 1, 2
    """).fetchall()

    # Self-play is a SEAT-SYMMETRY CHECK, so it must be measured on games where both seats held the
    # same strategy -- not on every game that strategy ever played. The earlier query selected such
    # strategies and then unpivoted BOTH seats of ALL their games, which reported RANDOM's marginal
    # rate (0.1662) as its self-play rate. A mixed field makes that obvious: RANDOM's non-self games
    # are most of its schedule.
    baselines = con.execute("""
        SELECT strategy_p0 AS strategy_id,
               COUNT(*) AS games,
               COUNT(*) FILTER (WHERE winner = 0) AS wins
        FROM games
        WHERE winner >= 0 AND strategy_p0 = strategy_p1
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    out = []
    for strategy_a, strategy_b, games, wins_a in rows:
        games, wins_a = int(games), int(wins_a)
        wins_b = games - wins_a
        out.append({
            "strategy_a": int(strategy_a),
            "strategy_b": int(strategy_b),
            "games": games,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "win_rate_a": wins_a / games if games else None,
            "ci_a": list(wilson_interval(wins_a, games)),
            "win_rate_b": wins_b / games if games else None,
            "ci_b": list(wilson_interval(wins_b, games)),
        })

    # A cell where BOTH seats held the same strategy is the only place "does seat 0 win more often"
    # can be asked: with two different strategies the answer mixes the seat with the strength.
    # Reported per strategy rather than pooled, because pooled it would not be comparable between
    # strategies, and a reader checks symmetry on the RANDOM row.
    return {
        "metric": "pairwise_matchups",
        "rows": out,
        "self_play": [{
            "strategy_id": int(sid),
            "games": int(n),
            "wins": int(w),
            "win_rate": int(w) / int(n) if n else None,
            "ci": list(wilson_interval(int(w), int(n))) if n else None,
        } for sid, n, w in baselines],
        "note": "One row per unordered pair, both seat orders folded in, so neither rate moves when "
                "the strategy palette changes. This is the metric to quote across studies; the "
                "marginal rates in tournament_overview are not. The self_play rows are a seat check, "
                "not matchups: a strategy against itself has no strength to measure.",
    }


def effective_resolution(dataset_dir) -> dict:
    """How many DISTINCT opponent-hand hypotheses the uninformed search actually averaged over.

    `PARTICLE_COUNT` is the nominal budget: how many hands the uniform arm draws per decision. Drawn
    hands collide as the candidate set shrinks, so the number of *distinct* beliefs the search averages
    over is smaller, and a report that quotes the nominal 100 describes a budget rather than the
    resolution that budget bought.

    The attribution is the delicate part. The per-game counters `distinct_hypotheses_sum` and
    `search_decisions` cover BOTH seats, and in a search-vs-search pairing the two arms' contributions
    cannot be separated from level 1. So this query keeps only games in which exactly one seat is a
    search arm: every search decision in such a game belongs to that arm, and the sum is attributable.
    With both seats searching the mean would be a blend of 1 (the informed arm) and ~77 (the uniform
    arm), a number that describes neither.

    The informed arm is the internal check: it reads the hand as a single particle, so its mean must be
    exactly 1. A departure means the two arms' counters have been mixed, and it raises rather than
    publishing a blended number.
    """
    con = _connect(dataset_dir)
    rows = con.execute(f"""
        WITH participation AS (
            SELECT strategy_p0 AS arm, strategy_p1 AS other,
                   distinct_hypotheses_sum AS hypotheses, search_decisions AS decisions
            FROM games
            WHERE deck_size = {PRIMARY_DECK_SIZE}
            UNION ALL
            SELECT strategy_p1 AS arm, strategy_p0 AS other,
                   distinct_hypotheses_sum AS hypotheses, search_decisions AS decisions
            FROM games
            WHERE deck_size = {PRIMARY_DECK_SIZE}
        )
        SELECT arm, SUM(hypotheses) AS hypotheses, SUM(decisions) AS decisions
        FROM participation
        WHERE decisions > 0
          AND arm IN ({SEARCH_UNIFORM}, {SEARCH_INFORMED})
          AND other NOT IN ({SEARCH_UNIFORM}, {SEARCH_INFORMED})
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    nominal = int(_read_manifest_settings(dataset_dir).get("particle_count", 100))
    measured = []
    for arm, hypotheses, decisions in rows:
        mean = float(hypotheses) / int(decisions) if decisions else None
        measured.append({
            "strategy_id": int(arm),
            "decisions": int(decisions),
            "distinct_hypotheses": int(hypotheses),
            "mean_hypotheses": mean,
            "share_of_nominal": (mean / nominal) if mean is not None else None,
        })

    informed = next((r for r in measured if r["strategy_id"] == SEARCH_INFORMED), None)
    if informed is not None and abs(informed["mean_hypotheses"] - 1.0) > 1e-9:
        raise ValueError(
            "the informed arm reports "
            f"{informed['mean_hypotheses']:.6f} distinct hypotheses per decision, not 1.0; "
            "its decisions have been mixed with the uniform arm's and the aggregate would blend two "
            "different resolutions into one number"
        )

    return {
        "metric": "effective_resolution",
        "deck_size": PRIMARY_DECK_SIZE,
        "nominal_particle_count": nominal,
        "rows": measured,
        "method": "only games in which exactly one seat is a search arm, so every search decision in "
                  "the game belongs to that arm; games with both seats searching are excluded",
        "informed_is_single_hypothesis": informed is not None,
        "note": "the nominal particle budget is not the search's resolution. Drawn hands collide once "
                "the candidate set shrinks, so the uniform arm averages over the number reported here.",
    }


def game_length(dataset_dir) -> dict:
    """How long games run, over every participation.

    Every game contributes two rows -- one per participant -- because a game has two players and a
    length measured over `strategy_p0` alone would halve the denominator while describing half the
    field. `participations` is therefore twice `games`, and is carried so a reader can check that.
    """
    con = _connect(dataset_dir)
    total, mean_rounds, max_rounds = con.execute(
        "SELECT COUNT(*), AVG(rounds), MAX(rounds) FROM games").fetchone()
    percentiles = con.execute(
        "SELECT quantile_cont(rounds, 0.50), quantile_cont(rounds, 0.95) FROM games").fetchone()

    histogram = con.execute("""
        SELECT (rounds / 5) * 5 AS bin_low, COUNT(*) AS games
        FROM games GROUP BY 1 ORDER BY 1
    """).fetchall()

    per_strategy = con.execute("""
        WITH participation AS (
            SELECT strategy_p0 AS strategy_id, rounds FROM games
            UNION ALL
            SELECT strategy_p1 AS strategy_id, rounds FROM games
        )
        SELECT strategy_id, COUNT(*), AVG(rounds), quantile_cont(rounds, 0.95)
        FROM participation GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    return {
        "metric": "game_length",
        "games": int(total),
        "participations": int(total) * 2,
        "mean_rounds": float(mean_rounds) if mean_rounds is not None else None,
        "median_rounds": float(percentiles[0]) if percentiles[0] is not None else None,
        "p95_rounds": float(percentiles[1]) if percentiles[1] is not None else None,
        "max_rounds": int(max_rounds) if max_rounds is not None else None,
        "bin_width_rounds": 5,
        "histogram": [{"bin_low": int(lo), "games": int(n)} for lo, n in histogram],
        "per_strategy": [{
            "strategy_id": int(sid), "games": int(n),
            "mean_rounds": float(mean), "p95_rounds": float(p95),
        } for sid, n, mean, p95 in per_strategy],
    }


def throw_in_efficiency(dataset_dir) -> dict:
    """Throw-ins made and cards beaten, per game, per strategy.

    Both are divided by the games played. A raw count would be comparable only while every strategy
    played the same number of games, and it stops being comparable the moment one of them sits out a
    cell -- at which point the count reports the schedule rather than the strategy.
    """
    con = _connect(dataset_dir)
    rows = con.execute("""
        SELECT strategy_id, COUNT(*) AS games,
               SUM(throw_ins) AS throw_ins, SUM(cards_beaten) AS cards_beaten,
               SUM(cards_collected) AS cards_collected
        FROM (
            SELECT strategy_p0 AS strategy_id, throw_ins_p0 AS throw_ins,
                   cards_beaten_p0 AS cards_beaten, cards_collected_p0 AS cards_collected
            FROM games
            UNION ALL
            SELECT strategy_p1, throw_ins_p1, cards_beaten_p1, cards_collected_p1 FROM games
        )
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    out = []
    for sid, games, throw_ins, beaten, collected in rows:
        games = int(games)
        throw_ins, beaten, collected = int(throw_ins), int(beaten), int(collected)
        out.append({
            "strategy_id": int(sid),
            "games": games,
            "throw_ins": throw_ins,
            "cards_beaten": beaten,
            "cards_collected": collected,
            "throw_ins_per_game": throw_ins / games if games else None,
            "cards_beaten_per_game": beaten / games if games else None,
            "cards_collected_per_game": collected / games if games else None,
        })
    return {
        "metric": "throw_in_efficiency",
        "rows": out,
        "note": "Per game, not a raw count: a count tracks the number of games a strategy was "
                "scheduled for, which is a property of the tournament and not of the strategy.",
    }


def take_behaviour(dataset_dir) -> dict:
    """Voluntary and forced takes per strategy, kept apart.

    A voluntary take is a choice the policy made; a forced take is the rules refusing to let a
    defender continue. They are different facts about a strategy and are not additive into a single
    "take rate": the average of the two is neither the rate of choosing to take nor the rate of being
    forced to, and reporting it as one would make a strategy that takes compulsively look
    indistinguishable from one that is cornered.
    """
    con = _connect(dataset_dir)
    rows = con.execute("""
        SELECT strategy_id, COUNT(*) AS games,
               SUM(voluntary) AS voluntary, SUM(forced) AS forced,
               SUM(cards_collected) AS cards_collected
        FROM (
            SELECT strategy_p0 AS strategy_id, voluntary_takes_p0 AS voluntary,
                   forced_takes_p0 AS forced, cards_collected_p0 AS cards_collected
            FROM games
            UNION ALL
            SELECT strategy_p1, voluntary_takes_p1, forced_takes_p1, cards_collected_p1 FROM games
        )
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    out = []
    for sid, games, voluntary, forced, collected in rows:
        games = int(games)
        voluntary, forced, collected = int(voluntary), int(forced), int(collected)
        takes = voluntary + forced
        out.append({
            "strategy_id": int(sid),
            "games": games,
            "voluntary_takes": voluntary,
            "forced_takes": forced,
            "cards_collected": collected,
            "takes_per_game": takes / games if games else None,
            "voluntary_take_rate": voluntary / takes if takes else None,
            "forced_take_rate": forced / takes if takes else None,
        })
    return {
        "metric": "take_behaviour",
        "rows": out,
        "note": "A voluntary take is a policy choice and a forced take is a rules outcome. The two "
                "are reported separately because their sum is not a rate of anything.",
    }


def wins_by_final_hand_size(dataset_dir) -> dict:
    """The distribution of the LOSER's final hand, which is the degeneracy diagnostic.

    `winner_final_hand` is not charted: the winner's hand is empty by the win condition, so its
    distribution is a single spike at zero and carries no information. `winner_final_hand_is_always_
    zero` records that the spike was checked rather than assumed -- if it ever reads False, the win
    rule has changed and the report's framing needs revisiting.
    """
    con = _connect(dataset_dir)
    decided = int(con.execute("SELECT COUNT(*) FROM games WHERE winner >= 0").fetchone()[0])
    non_zero_winners = int(con.execute(
        "SELECT COUNT(*) FROM games WHERE winner >= 0 AND winner_final_hand <> 0").fetchone()[0])

    loser = con.execute("""
        SELECT loser_final_hand AS final_hand, COUNT(*) AS games
        FROM games WHERE winner >= 0 GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    return {
        "metric": "wins_by_final_hand_size",
        "games": decided,
        "winner_final_hand_is_always_zero": non_zero_winners == 0,
        "loser_hand": [{"final_hand": int(h), "games": int(n)} for h, n in loser],
        "note": "The LOSER's final hand, because the winner's is empty by definition. A game that "
                "ends with the opponent on one card was nearly over; one that ends with them on "
                "twelve was not.",
    }


def endgame_degeneracy(dataset_dir) -> dict:
    """How often a game is decided by a last card played before the defender can answer.

    Spec 3.4: the win check runs the moment a card leaves the hand, so attacking with a single card
    ends the game outright and the defender never gets to answer. This is stated by the design
    rather than fixed by it, but a reader of a Durak result has to be able to see how much of the
    dataset it decides.
    """
    con = _connect(dataset_dir)
    total, single = con.execute("""
        SELECT COUNT(*),
               (COUNT(*) FILTER (WHERE win_from_single_card_p0)
                + COUNT(*) FILTER (WHERE win_from_single_card_p1))
        FROM games
    """).fetchone()
    by_strategy = con.execute("""
        SELECT strategy_id, COUNT(*) AS games, SUM(single) AS single_card_wins
        FROM (
            SELECT strategy_p0 AS strategy_id, win_from_single_card_p0 AS single FROM games
            UNION ALL
            SELECT strategy_p1, win_from_single_card_p1 FROM games
        )
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    total, single = int(total), int(single)
    return {
        "metric": "endgame_degeneracy",
        "games": total,
        "single_card_attack_wins": single,
        "single_card_attack_win_rate": single / total if total else None,
        "per_strategy": [{
            "strategy_id": int(sid),
            "games": int(n),
            "single_card_wins": int(w),
            "single_card_win_rate": int(w) / int(n) if n else None,
        } for sid, n, w in by_strategy],
        "note": "The win check runs before the defender responds, so a last-card attack ends the "
                "game unanswered. The rate is a property of the documented rule set (spec 3.4), "
                "not a defect, and it compresses the endgame.",
    }


def throw_in_limits(dataset_dir) -> dict:
    """The empirical distribution of table attacks against the cap the engine enforces.

    The cap is `min(defender's hand, THROWIN_CAP)` -- read from `durak.rules` rather than restated
    here, so the report cannot quote a cap the engine does not use. The empirical side is the
    observed maximum and how often play reaches it. `within_rule` compares the two: if it ever reads
    False the engine is not applying the rule it documents, and the report says so rather than
    drawing a histogram that agrees with the engine whatever the engine did.
    """
    from durak.rules import THROWIN_CAP

    con = _connect(dataset_dir)
    total, observed_max = con.execute(
        "SELECT COUNT(*), MAX(max_attacks_in_a_round) FROM games").fetchone()
    distribution = con.execute("""
        SELECT max_attacks_in_a_round AS attacks, COUNT(*) AS games
        FROM games GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()

    total = int(total)
    observed_max = int(observed_max) if observed_max is not None else 0
    return {
        "metric": "throw_in_limits",
        "games": total,
        "rule_cap": int(THROWIN_CAP),
        "rule_expression": "min(defender's current hand, THROWIN_CAP)",
        "observed_max": observed_max,
        "at_or_above_cap": sum(int(n) for a, n in distribution if int(a) >= THROWIN_CAP),
        "within_rule": observed_max <= THROWIN_CAP,
        "distribution": [{"attacks": int(a), "games": int(n)} for a, n in distribution],
    }


def deck_split(dataset_dir) -> dict:
    """Win rates per deck, for the sensitivity check, and an honest account of what is missing.

    The plan's 36/52 split is a sensitivity analysis and only exists where both decks were played.
    A deck that was not run is listed in `missing_decks` rather than emitted with a rate of zero:
    a zero on a chart reads as "measured, and it is zero", which is a different and false claim.
    """
    con = _connect(dataset_dir)
    present = [int(r[0]) for r in con.execute(
        "SELECT DISTINCT deck_size FROM games ORDER BY 1").fetchall()]

    rows = []
    for deck_size in present:
        strategies = con.execute(f"""
            SELECT strategy_id, COUNT(*) AS games,
                   COUNT(*) FILTER (WHERE won) AS wins
            FROM (
                SELECT strategy_p0 AS strategy_id, winner = 0 AS won
                FROM games WHERE deck_size = {deck_size} AND winner >= 0
                UNION ALL
                SELECT strategy_p1, winner = 1
                FROM games WHERE deck_size = {deck_size} AND winner >= 0
            )
            GROUP BY 1 ORDER BY 1
        """).fetchall()
        # Counted from the game rows, not by summing the per-strategy denominators: a game has two
        # participants, so the sum is twice the number of games and would report a deck as having
        # been played twice as often as it was.
        games = int(con.execute(
            f"SELECT COUNT(*) FROM games WHERE deck_size = {deck_size} AND winner >= 0"
        ).fetchone()[0])
        rows.append({
            "deck_size": deck_size,
            "games": games,
            "participations": sum(int(n) for _sid, n, _w in strategies),
            "strategies": [{
                "strategy_id": int(sid),
                "games": int(n),
                "wins": int(w),
                "win_rate": int(w) / int(n) if n else None,
            } for sid, n, w in strategies],
        })
    con.close()

    return {
        "metric": "deck_split",
        "rows": rows,
        "missing_decks": [size for size in (36, 52) if size not in present],
        "note": "Rates are marginal within a deck, so they depend on that deck's field. Where only "
                "one deck was played, the sensitivity check has not been run and is listed as "
                "missing rather than reported as a zero.",
    }


def rule_variant_comparison(sweep_dir) -> dict:
    """The `throwin_defense_ranks` sweep, read from the two datasets the sweep wrote.

    The throw-in rule is a genuine ambiguity in the source document rather than a tuning knob, and
    every throw-in statistic in the dataset depends on which reading was applied. `durak.
    analysis.sweeps.rule_variant_sweep` writes one dataset per reading; this reads both back
    through the same view machinery as everything else, so the two rates are computed exactly the
    way the rest of the numbers are.

    `available` is False when the sweep has not been run. A missing sweep and a measured zero look
    identical on a chart, so the report needs to be able to tell them apart.
    """
    from durak.strategies import SEARCH_UNIFORM

    root = Path(sweep_dir)
    variants = []
    for flag in (False, True):
        # The sweep names its output `rule_1` for True and `rule_0` for False.
        target = root / f"rule_{int(flag)}"
        if not (target / "games").exists():
            continue
        con = _connect(target)
        trials, wins = con.execute(f"""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE won)
            FROM (
                SELECT strategy_p0 = {SEARCH_UNIFORM} AS is_arm, winner = 0 AS won
                FROM games WHERE winner >= 0
                UNION ALL
                SELECT strategy_p1 = {SEARCH_UNIFORM}, winner = 1 FROM games WHERE winner >= 0
            )
            WHERE is_arm
        """).fetchone()
        con.close()
        trials, wins = int(trials), int(wins)
        variants.append({
            "throwin_defense_ranks": bool(flag),
            "games": trials,
            "wins": wins,
            "win_rate": wins / trials if trials else None,
            "ci": list(wilson_interval(wins, trials)) if trials else None,
        })

    return {
        "metric": "rule_variant_comparison",
        "available": bool(variants),
        "variants": variants,
        "note": "Two readings of the throw-in rule, each measured in its own tournament. The rates "
                "carry their own denominators because a bare pair of numbers invites a reader to "
                "difference them without asking whether the gap exceeds the sampling noise.",
    }


def _jsonable(node):
    """Recursively convert NumPy scalars and reject non-finite floats.

    `json.dump` writes a bare `NaN`, which is not valid JSON: most parsers reject it and every charting
    library either fails or silently plots a gap. Failing here, at serialisation, names the query that
    produced it instead of surfacing as a broken figure three stages later.
    """
    if isinstance(node, dict):
        return {k: _jsonable(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_jsonable(v) for v in node]
    if isinstance(node, (np.integer,)):
        return int(node)
    if isinstance(node, (np.floating, float)):
        value = float(node)
        if not math.isfinite(value):
            raise ValueError(f"refusing to serialise a non-finite number: {value}")
        return value
    if isinstance(node, (np.bool_,)):
        return bool(node)
    return node


def _round_for_output(node, digits: int = 6):
    """Round floats only at the moment of writing, to SIGNIFICANT digits.

    Significant digits, not decimal places. Rounding to six decimal places is harmless for a win rate
    and destroys a p-value: `2.302e-07` becomes `0.0`, so the report would print 0.000e+00 for the one
    number that says whether the result is real. That is not a cosmetic bug -- it silently deletes the
    significance of the headline.

    Rounding earlier would let a delta cross zero between the test and the report, which is why the
    functions above never round at all.
    """
    if isinstance(node, dict):
        return {k: _round_for_output(v, digits) for k, v in node.items()}
    if isinstance(node, list):
        return [_round_for_output(v, digits) for v in node]
    if isinstance(node, bool):
        return node
    if isinstance(node, float):
        if node == 0.0 or not math.isfinite(node):
            return node
        return float(f"%.{digits}g" % node)
    return node


def build_all(dataset_dir, out_dir, sweeps_dir=None, deck_size=None) -> list:
    """Build every aggregate against ONE deck, verified present in the dataset.

    The deck scope has to wrap the whole build, not just the check that validates it: scoping only the
    check produced documents that recorded `"deck_size": 36` with `n: 0` for a 52-card dataset, because
    the pin had already been restored before the queries ran. The gate passed and the documents were still
    empty, which is the combination worth remembering -- a test that passes while the thing it guards is
    wrong.
    """
    scope = deck_scope(deck_size) if deck_size is not None else nullcontext()
    with scope:
        _assert_deck_present(dataset_dir, PRIMARY_DECK_SIZE)
        return _build_all(dataset_dir, out_dir, sweeps_dir)


def _assert_deck_present(dataset_dir, target) -> None:
    """Every query filters on the pinned deck size; a mismatch returns nothing rather than raising.

    A document full of nulls is the easiest shape in which to mistake an absent measurement for a result,
    so this raises with the deck sizes that ARE there.
    """
    present = _connect(dataset_dir).execute(
        "SELECT DISTINCT deck_size FROM games ORDER BY 1").fetchall()
    present_sizes = sorted(int(r[0]) for r in present)
    if not present_sizes:
        raise ValueError(f"{dataset_dir} has no game rows at all")
    if target not in present_sizes:
        raise ValueError(
            f"{dataset_dir} contains decks {present_sizes} but the queries are pinned to {target}. "
            f"Pass deck_size= to build against one that is actually there; do not read the resulting "
            f"nulls as a result."
        )


def _build_all(dataset_dir, out_dir, sweeps_dir=None) -> list:
    """Run every query and write one JSON document per report, plus `meta.json`.

    Returns the written paths. `meta.json` carries the run's identity -- versions, counts, settings --
    because a report whose numbers cannot be traced to a rule set and a seed is not citable.

    `sweeps_dir` is where `durak.analysis.sweeps.rule_variant_sweep` wrote its output, if it was
    run. It is optional and its absence is recorded rather than raised: the rule-variant comparison
    is a sensitivity analysis, and a dataset without it should still produce a full set of
    aggregates with the comparison marked unavailable. `build_all` is not the thing that decides
    whether a sweep was run.
    """
    dataset_dir = Path(dataset_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = {
        "price_of_information": price_of_information,
        "tournament_overview": tournament_overview,
        "rules_and_dealing": rules_and_dealing,
        "data_quality": data_quality,
        "opponent_independent_strength": opponent_independent_strength,
        "effective_resolution": effective_resolution,
        "pairwise_matchups": pairwise_matchups,
        "game_length": game_length,
        "throw_in_efficiency": throw_in_efficiency,
        "take_behaviour": take_behaviour,
        "wins_by_final_hand_size": wins_by_final_hand_size,
        "endgame_degeneracy": endgame_degeneracy,
        "throw_in_limits": throw_in_limits,
        "deck_split": deck_split,
        # Added once the primary dataset existed. The trump curve is the one stratifier fixed before the
        # first card, and the phase profile is descriptive precisely because a per-phase delta is not
        # admissible -- both facts are stated in the documents themselves rather than left to the reader.
        "trump_stratification": trump_stratification,
        "phase_profile": phase_profile,
    }
    # The rule-variant sweep reads two other datasets rather than this one, so it is the only
    # document whose input is not `dataset_dir`.
    extra = {"rule_variant_comparison": lambda _dataset: rule_variant_comparison(
        sweeps_dir if sweeps_dir is not None else dataset_dir / "__no_sweeps__")}

    written = []
    payloads = {}
    for name, query in {**reports, **extra}.items():
        payload = _jsonable(query(dataset_dir))
        payloads[name] = _round_for_output(payload)
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(payloads[name], indent=2, sort_keys=True,
                                  allow_nan=False) + "\n", encoding="utf-8")
        written.append(path)

    con = _connect(dataset_dir)
    versions = con.execute("""
        SELECT DISTINCT engine_version, rules_version, schema_version FROM dataset_versions
        ORDER BY 1, 2, 3
    """).fetchall()
    games = int(con.execute("SELECT COUNT(*) FROM games").fetchone()[0])
    con.close()

    meta = _jsonable({
        "engine_version": versions[0][0] if versions else None,
        "rules_version": versions[0][1] if versions else None,
        "schema_version": versions[0][2] if versions else None,
        "versions_present": [list(v) for v in versions],
        "games": games,
        "dataset_dir": str(dataset_dir),
        "primary_deck_size": PRIMARY_DECK_SIZE,
        "settings": _read_manifest_settings(dataset_dir),
        "note": "Every rate in these documents is filtered to the version triple above. A dataset "
                "written by a different rules version is present in the Parquet tree and is NOT here.",
    })
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(_round_for_output(meta), indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    written.append(meta_path)
    return written


def _read_manifest_settings(dataset_dir) -> dict:
    """The run's settings, verbatim, or an empty block when the manifest is absent.

    Verbatim: a float rounded on the way through JSON cannot rebuild the run, which is the one thing the
    manifest exists to guarantee.
    """
    manifest = Path(dataset_dir) / "manifest.json"
    if not manifest.exists():
        return {}
    return json.loads(manifest.read_text()).get("settings", {})

def trump_stratification(dataset_dir) -> dict:
    """The delta by number of trumps in the OPENING DEAL.

    The stratifier is fixed before any move is played, and that is the whole reason it is admissible.
    This project retracted a curve once because its stratifier was produced by the arms' own actions, so
    a bucket defined by what the policies did selected on the treatment. `initial_trumps_p0/p1` come from
    the deal, so a bucket cannot be an effect.

    The curve may be REPORTED. No mechanism may be attached to it: whether abundant trumps matter because
    hands become homogeneous, or because the trump hierarchy becomes more decisive, is untested, and a
    report that names a cause is making up a result.
    """
    con = _connect(dataset_dir)
    buckets = con.execute(f"""
        SELECT g.initial_trumps_p0 + g.initial_trumps_p1 AS trumps,
               COUNT(*) AS games,
               AVG(CASE WHEN g.winner = 0 THEN 1.0 ELSE 0.0 END) AS seat0_rate
        FROM games AS g
        WHERE g.deck_size = {PRIMARY_DECK_SIZE} AND g.winner >= 0
        GROUP BY 1 ORDER BY 1
    """).fetchall()

    # The head-to-head delta within each bucket, both seat orders, arm resolved through the seat.
    rows = con.execute(f"""
        SELECT g.initial_trumps_p0 + g.initial_trumps_p1 AS trumps,
               CASE WHEN g.winner = 0 THEN g.strategy_p0 ELSE g.strategy_p1 END AS winner_strategy
        FROM games AS g
        WHERE g.deck_size = {PRIMARY_DECK_SIZE} AND g.winner >= 0
          AND ((g.strategy_p0 = {SEARCH_INFORMED} AND g.strategy_p1 = {SEARCH_UNIFORM})
            OR (g.strategy_p0 = {SEARCH_UNIFORM} AND g.strategy_p1 = {SEARCH_INFORMED}))
    """).fetchall()
    con.close()

    per_bucket: dict = {}
    for trumps, winner in rows:
        per_bucket.setdefault(int(trumps), []).append(1.0 if int(winner) == SEARCH_INFORMED else -1.0)

    curve = []
    for trumps, games, seat0_rate in buckets:
        deltas = per_bucket.get(int(trumps), [])
        n = len(deltas)
        point = float(np.mean(deltas)) if n else None
        half = None
        if n > 1:
            # A normal interval on a per-game +/-1 outcome. Deliberately not the project's paired
            # bootstrap: within one bucket the pairs are still the same games, and this document is a
            # curve whose shape is the point, not a hypothesis test.
            half = float(1.96 * np.std(deltas, ddof=1) / np.sqrt(n))
        curve.append({
            "initial_trumps": int(trumps),
            "games": int(games),
            "seat0_win_rate": float(seat0_rate) if seat0_rate is not None else None,
            "head_to_head_games": n,
            "delta": point,
            "ci": None if half is None else [point - half, point + half],
        })

    return {
        "metric": "trump_stratification",
        "deck_size": PRIMARY_DECK_SIZE,
        "stratifier": "initial trumps in the deal, both seats, fixed before any move",
        "stratifier_is_treatment_independent": True,
        "buckets": len(curve),
        "curve": curve,
        "caution": "the curve is reportable; no mechanism is. Whether trumps matter through hand "
                   "homogeneity or through the trump hierarchy is untested and must not appear.",
    }


def phase_profile(dataset_dir) -> dict:
    """The shape of play by phase, and an explicit statement of what cannot be concluded from it.

    Phases are cut on the draw pile: early, mid, and late. This document reports where the ROUNDS are,
    because that is admissible: it describes the corpus and touches no arm's outcome.

    **The per-phase attribution of the delta is NOT reported, and must not be built from this data.**
    Every phase variable -- rounds survived, deck remaining, hand sizes, whether the pile ran out -- is
    produced by the arms' own actions during the game. Stratifying the delta on any of them conditions on
    a post-treatment variable, which is the exact error that made this project retract a curve once. The
    clean stratifier is the one fixed before the first card is played, and that is the trump curve in
    `trump_stratification`, not this.

    So the honest answer to "when in a game does information pay" is: not answerable with a paired
    outcome per game, and the reason is structural rather than a missing measurement.
    """
    con = _connect(dataset_dir)
    by_phase = con.execute("""
        SELECT phase, COUNT(*) AS rounds,
               COUNT(DISTINCT (run_id, pairing_index, game_index)) AS games,
               AVG(deck_remaining) AS mean_deck, AVG(hand_p0 + hand_p1) AS mean_hands,
               AVG(n_throw_ins) AS mean_throw_ins, AVG(n_defenses) AS mean_defenses,
               AVG(CASE WHEN defender_took THEN 1.0 ELSE 0.0 END) AS take_rate
        FROM rounds GROUP BY 1 ORDER BY 1
    """).fetchall()

    # Where games END, which is the part of the profile that bears on the decisive phase.
    #
    # COUNT(DISTINCT ...), not COUNT(*): the final round of every game has more than one row in the
    # rounds level (one per player's segment of the round), so counting rows double-counted each game
    # and the phase totals summed to 2,280,032 against 1,140,016 games -- exactly a factor of two.
    # The invariant below makes that mistake impossible to re-introduce silently.
    endings = con.execute(f"""
        SELECT r.phase, COUNT(DISTINCT (r.run_id, r.pairing_index, r.game_index)) AS games
        FROM rounds AS r
        JOIN games AS g
          ON g.run_id = r.run_id AND g.pairing_index = r.pairing_index
         AND g.game_index = r.game_index
        WHERE g.deck_size = {PRIMARY_DECK_SIZE}
          AND r.round_idx = g.rounds - 1
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    total_games = int(con.execute(
        f"SELECT COUNT(*) FROM games WHERE deck_size = {PRIMARY_DECK_SIZE}").fetchone()[0])
    con.close()

    # An empty level 2 is "not recorded", which is different from an inconsistent one: the fixtures
    # that exercise the other queries write empty levels. A recorded level 2 is held to the invariant.
    recorded_rounds = sum(int(n) for _p, n, *_ in by_phase)
    ending_total = sum(int(n) for _p, n in endings)
    if recorded_rounds and ending_total != total_games:
        raise ValueError(
            f"the phase profile accounts for {ending_total} game endings against {total_games} games. "
            "A game ends exactly once; a mismatch means the level-2 join duplicated or dropped games."
        )

    total_rounds = sum(int(n) for _p, n, *_ in by_phase) or 1
    return {
        "metric": "phase_profile",
        "deck_size": PRIMARY_DECK_SIZE,
        "phase_definition": "cut on the draw pile: early, mid, late",
        "total_games": total_games,
        "by_phase": [{
            "phase": int(p), "rounds": int(n), "games": int(g),
            "share_of_rounds": int(n) / total_rounds,
            "mean_deck_remaining": float(d), "mean_hands_total": float(h),
            "mean_throw_ins": float(ti), "mean_defenses": float(df), "take_rate": float(tr),
        } for p, n, g, d, h, ti, df, tr in by_phase],
        "games_ending_in_phase": [{"phase": int(p), "games": int(n)} for p, n in endings],
        "per_phase_delta": None,
        "per_phase_delta_admissible": False,
        "why_not": "every phase variable is produced by the arms' own actions, so conditioning the delta "
                   "on it selects on the treatment -- the error that made this project retract a curve. "
                   "The one stratifier fixed before the first card is played is the opening deal's trump "
                   "count, which is reported in `trump_stratification`.",
    }
