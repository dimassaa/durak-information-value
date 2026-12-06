# Durak Information Value — What Knowing the Opponent's Hand Is Worth

> A deterministic simulation of the card game Durak that pits configurable policies against each other in
> full round-robin tournaments, and measures one question with statistical rigour: **how much is perfect
> knowledge of the opponent's hand worth?**

[![tests](https://img.shields.io/badge/tests-564%20passing-0f7b47)](tests/)
[![engine](https://img.shields.io/badge/engine-v3-2563eb)](durak/versions.py)
[![schema](https://img.shields.io/badge/schema-v4-2563eb)](durak/versions.py)
[![python](https://img.shields.io/badge/python-3.14-5b6472)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-8b94a3)](LICENSE)

The repository's six playable policies can be tried in the browser at
https://dimassaa.github.io/durak-information-value/ — see [Play in the browser](#play-in-the-browser).
The URL becomes live after the Pages workflow is enabled and the first deploy succeeds.
The browser is a parity-tested mirror; the Python study remains the source of truth. PRs for new
arms and new analyses are welcome.

## Play in the browser

Play the repository's six policies at **https://dimassaa.github.io/durak-information-value/**.

The URL becomes live after the Pages workflow is enabled and the first deploy succeeds.

To run it locally, serve the site over HTTP and open the play page:

```bash
python -m http.server -d site 8000
# then open http://localhost:8000/play/
```

HTTP is required: the play page needs a module Web Worker, so `file://` is not a supported target.

The information ladder, one rung per opponent's knowledge of your hand: **knows nothing —
`RANDOM`, `GREEDY`; infers from play — `CONSERVATIVE`, `SEARCH_UNIFORM`; knows more — `SUITS`
(suits only, new, not benchmarked) and `SEARCH_INFORMED` (the whole hand as a single hypothesis)**.

![The browser play page mid-game: the human hand on a felt table, the opponent's face-down hand, the draw pile, and the move log.](site/assets/shots/play-hero.png)

The site is a JavaScript mirror of the Python rules and policies, parity-tested against exported
Python fixtures: golden games are replayed move for move, and the particle and search vectors are
pinned to Python's output. `SUITS` is new and not benchmarked; its setup card says so.

Card sprites: Kenney Playing Cards Pack (CC0), kenney.nl.

## Table of Contents

- [Play in the browser](#play-in-the-browser)
- [What this measures](#what-this-measures)
- [The headline](#the-headline)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Exploratory Analysis](#exploratory-analysis)
- [Results](#results)
- [Full Reports](#full-reports)
- [What the Effect Depends On](#what-the-effect-depends-on)
- [Robustness](#robustness)
- [Fork This and Recompute It](#fork-this-and-recompute-it)
- [Testing](#testing)
- [Limitations](#limitations)
- [Recommendations](#recommendations)
- [Project Structure](#project-structure)
- [License](#license)

---

## What this measures

Durak is a shedding game: the player who empties their hand first wins. Two players alternate attacking
and defending, and both may throw extra cards onto a trick when they beat it. That creates a single
genuine hidden variable — **what the opponent is holding** — and that is what this project isolates.

Two search policies are compared, identical in every respect except their belief:

| policy | belief about the opponent's hand |
|---|---|
| `SEARCH_INFORMED` | reads the real hand as a single hypothesis |
| `SEARCH_UNIFORM` | draws 100 hypotheses from the uniform prior over hands consistent with what is visible |

Everything else is shared: the same evaluation weights, the same leaf, the same tie-break, the same seeds.
The difference between their win rates is therefore attributable to the belief and to nothing else.

> [!IMPORTANT]
> The engine **hides the draw pile from the search**. An earlier version let it see the deck, and with the
> deck public the opponent's hand became derivable by complement — the information the experiment measures
> was not hidden at all. Every number here is from the corrected model (engine v3).

## The headline

![Knowing the hand pays against all six opponents, most against SEARCH_UNIFORM](assets/figures/advantage_against_each.png)

**Knowing the opponent's hand is worth +7.48 win-rate points** (95% CI [+0.0660, +0.0832]; 28,494 wins
against 24,530 in 53,024 paired games; McNemar p = 1.94e-66). But that number is the *whole-field* average
of a comparison against one opponent. Broken out against each:

| opponent | gap between informed and uninformed |
|---|---|
| `SEARCH_UNIFORM` | **+0.0748** |
| `GREEDY` | +0.0138 |
| `AUTO_DEFEND` | +0.0069 |
| `CONSERVATIVE` | +0.0029 |
| `RANDOM` | +0.0002 |
| `CHEATER_DOC` | **+0.0379** |

Knowing the hand pays against all six opponents, by far the most against the arm that does not know
yours, and essentially not at all against `RANDOM`. Against `CHEATER_DOC` — which is given the opponent's
hand outright — the edge shrinks to +3.8 points because the belief is no longer scarce there. The value of
information is concentrated in asymmetry, not in the knowledge itself.

> [!NOTE]
> This table has been wrong in both directions. The first draft read `win_rate_a` without checking which
> strategy `strategy_a` was and inverted every gap. A later correction then read `win_rate_b` on the
> `CHEATER_DOC` rows, where the search arm is the FIRST-named side, and reported a −0.0379 sign flip that
> the data does not contain. The committed head-to-head counts are unambiguous: informed wins 24,243 of
> 53,024 games against `CHEATER_DOC`, uniform 22,235. The table above is that orientation, computed from
> `analysis/data/pairwise_matchups.json` and re-checked by `reports/verify_readme.py`.

## Tech Stack

| layer | choice | why |
|---|---|---|
| engine | Python + Numba `@njit` | 1.14M games in 50 minutes on 8 cores; the search is compiled, not interpreted |
| storage | Parquet via PyArrow | three levels of telemetry in one dataset, partitioned by run and deck |
| analysis | DuckDB | the aggregates are SQL over the Parquet, so every published number is re-derivable |
| statistics | paired bootstrap, McNemar exact, Wilson | intervals on rates, a test on the paired discordance |
| reports | Matplotlib PNG + zero-dependency HTML | no CDN, no web fonts, no external runtime |
| tests | pytest | 566 collected; the default run selects 565 and passes 564 |

## Quick Start

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m pytest                    # selects 565: 564 passed, 1 skipped
```

Reproduce the published aggregates and every figure:

```bash
# ~50 minutes on 8 cores: 1,140,016 games, deck 36
DATASET_NAME=primary DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=36 \
  .venv/bin/python _dataset.py

.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/primary', 'analysis/data', deck_size=36)"

.venv/bin/python -c "from reports.figures import build_figures; \
  build_figures('analysis/data', 'assets/figures')"
```

## Dataset

| | |
|---|---|
| design | full round-robin over 7 policies, **both seat orders of every pairing** (plus `RANDOM` self-play) |
| games per cell | 53,024 (26,512 per direction) |
| total | **1,140,016** games on deck 36, plus the same count on deck 52 |
| seed | fixed; a game's seed derives from `(run_seed, pairing_index, game_index)` and nothing else, so a block is reproducible whatever order it runs in |
| telemetry | level 1 per game, level 2 per round, level 3 per sampled move |
| anomalies | **0** across the 2,280,032 games in both decks: no card-conservation violation, no illegal move, no redeal overflow, no round-cap hit, no undecided game |

> [!WARNING]
> `AUTO_ATTACK` — a driver that never defends — is **refused by the runner** in any tournament. In an
> earlier run (historical, not re-derived from the current aggregates) it supplied 24.6% of games and
> nearly tripled the mean loser's final hand, so the statistic described the driver rather than the game.
> It remains registered for the invariant suites, which need a trivial engine driver.

## Exploratory Analysis

![Win rate by strategy on the primary dataset](assets/figures/field_win_rates.png)

The frozen evaluation vector makes the search arms the strongest policies in the field after
`CHEATER_DOC`:

| strategy | marginal win rate |
|---|---|
| `CHEATER_DOC` | 0.775 |
| `SEARCH_INFORMED` | 0.715 |
| `SEARCH_UNIFORM` | 0.692 |
| `GREEDY` | 0.621 |
| `AUTO_DEFEND` | 0.416 |
| `CONSERVATIVE` | 0.170 |
| `RANDOM` | 0.166 |

`CHEATER_DOC` — which is given the opponent's hand on every turn — leads at 0.775, which is the ceiling
this project is working against.

![Head-to-head matrix, row beats column](assets/figures/matchup_matrix.png)

Each cell is one unordered pair with both seat orders folded in, so **no rate moves when the policy palette
changes**. That is why this matrix, and not the marginal rates above, is the metric to quote across studies.

> [!TIP]
> Against a heuristic that knows nothing, both search arms win almost every game. On deck 36, `RANDOM`
> beats `SEARCH_INFORMED` 2.2% of the time and `SEARCH_UNIFORM` 2.2%; on deck 52 those rates are 3.0% and
> 3.0%. Against `GREEDY` on deck 36 the search still wins 62.2% and 60.8%. The information margin is not
> the same thing as the strength margin, and the two are reported separately throughout.

## Results

### 1. The value of knowledge falls sharply from depth 1 to 2, then flattens

![The value of knowing the hand falls at depth 2 and then flattens](assets/figures/depth_curve.png)

| search depth | delta | 95% CI | informed vs `GREEDY` |
|---|---|---|---|
| 1 ply | **+0.1026** | [0.0917, 0.1135] | 0.5377 |
| 2 plies | **+0.0780** | [0.0626, 0.0934] | 0.6274 |
| 3 plies | **+0.0795** | [0.0577, 0.1013] | 0.6760 |
| 4 plies | +0.0730 | [0.0421, 0.1039] | 0.6695 |

The arms get *stronger* with depth (0.5377 → 0.6695 against `GREEDY`), but the value of knowing the hand
does not keep falling: it drops from +0.1026 at depth 1 to +0.0780 at depth 2, then stays inside a band of
about +0.073 to +0.080. Every interval at depths 2-4 excludes zero. Depth is a research parameter here, not
a performance knob, and every number in this project is stated next to it.

### 2. The measured effect sits at the oracle's ceiling

![The measured effect reaches the ceiling](assets/figures/measured_against_ceiling.png)

An oracle arm reads the opponent's hand exactly, and its uninformed mirror draws from the same prior. Both
sit at the depth being bounded, so the gap between them is the most perfect knowledge of the hand could
possibly be worth.

| depth | measured | ceiling | oracle − informed [95% CI] |
|---|---|---|---|
| 2 | +0.0780 | +0.0669 | +0.0026 [-0.0072, +0.0124] |
| 4 | +0.0730 | +0.0691 | +0.0221 [+0.0124, +0.0318] |

At both depths the oracle's own delta is statistically indistinguishable from the measured delta, and the
measured delta is not a lower bound: it sits at or above the oracle's own +0.0669 / +0.0691. The oracle's
gap over the informed arm is a **tie within noise at depth 2** (+0.0026, interval includes zero) and a
**real advantage at depth 4** (+0.0221, interval excludes zero). So the informed arm is at the ceiling at
depth 2 and about two points beneath the oracle at depth 4; that depth-4 residual is the remaining
headroom for a better policy holding the same information.

> [!NOTE]
> A ceiling is only a ceiling if both arms sit at the depth being bounded. Comparing a depth-4 ceiling
> against a depth-2 measurement would confound "does knowledge pay" with "does depth pay".

### 3. Five games in six end on a card nobody can answer

![Share of wins that are an unopposed last card](assets/figures/single_card_endgame.png)

The win check runs before the defender responds, so an attack with the last card ends the game unanswered.
That is the documented rule set, not a defect — but it means **84.7% of all games are settled by a card the
loser never saw**, which compresses the decisive phase of the game into a single ply.

### 4. A Durak game is decided after the draw pile is empty

![Share of rounds and of game endings by phase](assets/figures/phase_profile.png)

49.3% of all rounds are played in the late phase with a mean of 0.9 cards left in the pile, and
**1,139,449 of 1,140,016 games end there — 99.95%**. The opening is nearly irrelevant; the game is
decided once nobody can draw.

## Full Reports

Three self-contained HTML pages — no CDN, no web fonts, no server, no build step. Open the file from disk
and it works offline, and print-to-PDF renders the charts at the right size. Every report chart is
**inline SVG**, not a PNG; the README embeds PNG renders of the same aggregate documents, so the two
cannot drift apart in the numbers they show.

| report | what it carries |
|---|---|
| [`reports/out/01_price_of_information.html`](reports/out/01_price_of_information.html) | the headline, its interval, the lower-bound caveat, and the deck-52 comparison |
| [`reports/out/02_tournament_overview.html`](reports/out/02_tournament_overview.html) | the whole field: matchups, strength, game length, throw-ins, take behaviour, both deck splits |
| [`reports/out/03_rules_and_dealing.html`](reports/out/03_rules_and_dealing.html) | the rules, the dealing, the endgame degeneracy, and what the rule-variant comparison cannot establish |

Every page carries a **Sources and method** block — dataset, deck, seed, evaluation weights, search
depth, memory horizon, particle budget, and the engine/rules/schema versions — so any number on it can be
re-derived rather than taken on trust.

## What the Effect Depends On

### The evaluator moves the result more than the information does

Three separate measurements feed this section and their game counts differ, so they are labelled here.

**Ray screen — 12 vectors, 10,000 games per opponent, 4,000-game delta.** Panel strength spans
**0.081 to 0.727 — a factor of 9.0** — and the recorded delta ranges from -0.0433 to +0.0792 across the
same twelve.

**Surface — 9 vectors around the ray top, 3,000 games per opponent, 1,500-game delta.** The surface's
strongest cell is `grid_deck_0.5` at `(3.0, 2.0, 0.5, 0.3, 0.5)`.

**Final selection re-measure — 10,000 games per opponent, 4,000-game delta.** This is the measurement
the rule reads, and it is where the published panel means come from. Selection was on absolute panel
strength, never on the headline. The pre-registered rule keeps the previous vector only if the
candidate's and the previous vector's 95% Wilson intervals overlap on all five panel opponents. Four
overlap; `CHEATER_DOC` does not. The candidate was therefore adopted: **panel mean 0.7368 against 0.7271**
for the previous `cards_3x`. The deltas were recorded (+0.0752 for the candidate, +0.0742 for the previous
vector) and never used as the criterion.

> [!WARNING]
> Selecting weights until the headline grows fits the answer to the question. The adopted vector was
> chosen on strength against a fixed panel; the delta moved only slightly and was not consulted. The
> delta in `analysis/data/weight_sweep.json` and `weight_surface.json` is published for every vector so a
> reader can see how little selection on the headline would have bought.

### Bounded memory does not change the informed arm

![Bounded memory barely moves the informed arm](assets/figures/memory_horizon.png)

A short memory horizon degrades the **uninformed** arm and leaves the informed one untouched, because the
informed arm reads the hand directly rather than inferring it. The finite-`M` deltas therefore measure the
degradation of the control, not the price of information: they run 0.2485-0.2955, against **0.0780
unbounded**. The bounded readings are not prices of information.

> [!IMPORTANT]
> Only the unbounded reading is a price of information. Reporting a finite-`M` figure as one would be
> reporting that the uninformed arm was crippled.

### The deal does not matter

Stratified on the trump count in the **opening deal** — fixed before any card is played, so it cannot be an
effect of either policy — the delta is flat within sampling error: every bucket with usable volume sits
between +0.057 and +0.090, straddling the headline. Neither trump abundance nor hand homogeneity is
detectable.

Deck 36 gives +7.48 points [+0.0660, +0.0832]; deck 52 gives +7.79 points [+0.0696, +0.0861]. The effect
is a property of the game, not of one deck.

## Robustness

| check | result |
|---|---|
| seeds | 5 independent runs: +0.0628 to +0.0888 — **all positive, none crossing zero** |
| instrument gates | 16 gates run before a measurement is used; two were found to be testing the wrong thing and fixed |
| data quality | 0 anomalies in 2,280,032 games across both decks |
| pool stability | every figure from a process pool is gated: 1 worker and 8 must return identical win counts |
| effective resolution | the uniform search averages **76.8 distinct hypotheses per decision** out of a nominal 100 |
| self-play | the search arms score 0.4935-0.5046 against themselves, and up to 0.6776 against `GREEDY` at depth 4 |

## Fork This and Recompute It

The most useful thing a reader can do with this repository is re-measure the conclusion.

> [!TIP]
> The instrument is frozen: `(3.0, 2.0, 0.5, 0.3, 0.5)`, selected on panel strength against a fixed
> five-opponent panel, with the delta recorded and never used. The evidence is in
> `analysis/data/selection.json`; the rule and the per-opponent intervals are there, not in this prose.
> An earlier README warned that a stronger vector existed and was not adopted — that warning is withdrawn,
> because the vector was re-measured, selected by the pre-registered rule, and frozen.

To recompute every published number you must **first produce the inputs**, which are not committed:
`datasets/primary`, `datasets/deck52`, and the experiment transcripts under `results/` are gitignored.
A clean checkout cannot run the aggregation steps until those exist; the dataset commands are shown
below, and the experiment scripts are catalogued in `docs/`.

```bash
# 0. Produce the generated inputs (~50 minutes per deck, plus the experiment blocks)
DATASET_NAME=primary DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=36 \
  .venv/bin/python _dataset.py
DATASET_NAME=deck52 DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=52 \
  .venv/bin/python _dataset.py
# The depth/ceiling/weight/memory/seed/self-play transcripts under results/ come from the
# scripts named in docs/; they are not regenerated by the two commands above.

# 1. Rebuild every experiment aggregate from the local transcripts
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
  build_run_aggregates('results', 'analysis/data')"

# 2. Rebuild the dataset queries for both decks
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/primary', 'analysis/data', deck_size=36)"
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/deck52', 'analysis/data_deck52', deck_size=52)"

# 3. Rebuild the pages and figures from both aggregate directories
.venv/bin/python -m reports.build analysis/data reports/out analysis/data_deck52

# 4. Reproduce the selection decision. Pass the PRE-correction vector: the default is now the
# adopted one, so a bare `decide` would compare the frozen vector with itself.
.venv/bin/python tools/remeasure/select.py decide --frozen 3.0,2.0,0.5,0.3,1.5

# 5. Check that every number quoted here is the number in the aggregates
.venv/bin/python reports/verify_readme.py
```

`analysis/data/price_of_information.json` should reproduce +0.0747586 [+0.0660456, +0.0832463]. A different
number means the code or the dataset changed, and the README must be regenerated rather than reinterpreted.

## Testing

```bash
.venv/bin/python -m pytest          # selects 565: 564 passed, 1 skipped
.venv/bin/python -m pytest -m ''    # includes the perf test: 565 passed, 1 skipped
node --test site/tests/             # 295 site tests
```

The suite is not a formality. It holds the properties that produced confident wrong answers during
development: that a run's seat order cannot cancel itself, that two workers and one worker play the same
games, that a figure follows its data, that a stale numba cache cannot masquerade as a changed parameter,
that the phase profile accounts for every game exactly once, and that a level-2 row identifies exactly one
game.

## Limitations

- **Depth is capped at 4.** Depth 5 would cost about twenty-five times depth 1 and was removed from the
  research entirely rather than deferred.
- **The 52-card check is measured at depth 2 only.** It tests the deck, not the depth interaction.
- **The oracle's advantage over the informed arm depends on depth.** At depth 2 the gap is +0.0026 and
  its interval includes zero, so the two are tied within noise. At depth 4 the gap is +0.0221
  [+0.0124, +0.0318] and the oracle is stronger. The informed arm is not a pure lower bound: the measured
  +0.0780 / +0.0730 sits at the oracle's own ceiling of +0.0669 / +0.0691.
- **The particle count cannot be varied.** It is a compiled constant, so nothing here supports a claim
  about it in either direction.
- **Per-phase attribution is inadmissible, not merely unmeasured.** Every phase variable is produced by the
  policies' own actions, so conditioning the delta on it selects on the treatment. "When in a game does
  information pay" is structurally unanswerable with a paired outcome per game.
- **No mechanism is attached to the trump curve.** Whether trumps matter through hand homogeneity or
  through the trump hierarchy is untested. The curve is reported; the cause is not.
- **One seed per configuration** for the depth curve and the ceilings. Five seeds were run for the headline
  only.
- **Earlier results are withdrawn.** All v2 search and CONSERVATIVE results are withdrawn and replaced
  by engine v3. The v2 tree is reproducible from the pre-fix commit, but it was measured **after** the
  draw pile was hidden and **before** the compact-deck-hypothesis fix; it is not a live dataset and must
  not be cited or pooled with v3.

## Recommendations

- **Publish from depth 2.** It is the pre-registered operating point, its interval excludes zero, and the
  effect is already at the oracle's ceiling there.
- **Treat the evaluator as the dominant lever.** A 9.0× spread in policy strength from weights alone is
  larger than anything information contributes. Any future work should tune evaluation before it adds depth.
- **Do not quote a single number for this effect.** It is a function of depth (+0.0730 to +0.1026), of the
  evaluation vector (-0.0433 to +0.0792 across twelve), and of the opponent (from +0.0002 against
  `RANDOM` to +0.0748 against `SEARCH_UNIFORM`). The range is the finding.
- **Close the oracle gap before claiming the ceiling.** The oracle beats the informed arm by +0.0221 at
  depth 4; a better informed policy would convert more of the same knowledge.

## Project Structure

```
durak/            engine, rules, search, telemetry, strategies
analysis/         DuckDB queries over Parquet; run-transcript aggregation
reports/          figure rendering and the HTML pages
site/             browser demo: landing page, play page, JS engine, assets, Node tests
tools/            fixture exporters and the weight-selection remeasure scripts
tests/            566 collected; default run selects 565
docs/             research plan, hypotheses, run catalogue, experiment log
docs/design/      design reports and browser screenshots
assets/figures/   committed PNGs, byte-reproducible across renders
results/          run transcripts, gitignored
datasets/         generated datasets, gitignored
```

## License

MIT.
