# Model Defect Correction and Full Re-measurement: Design

**Date:** 2026-11-30
**Status:** Approved; executed (2026-12-05); the ledger is authoritative.
**Unblocks:** `docs/superpowers/plans/2026-11-30-browser-play.md` (the corrected aggregates exist and the browser play plan is active).
**Supersedes:** The "no published number changes" constraint in the browser-play spec, for
the duration of this correction. After this stage, the browser spec is updated with the
corrected numbers.

---

## 1. Why this stage exists

The plan review for the browser demo found two defects in the Python models. Both were
confirmed by running the current engine:

1. **Zero-padded deck hypotheses.** `durak/strategies/search_policy.py::_deck_hypotheses`
   allocates `(k, n_unseen)` and writes only `n_unseen - hand_size` cards. The remaining
   `hand_size` entries are zeros. `durak/leaf.py::_prepare` sets
   `deck_len = hypo_deck.shape[0]`, and `_refill_one` consumes the pile from the end, so the
   search's simulated refills draw card id `0` (6♠ in a 36-card deck) instead of the
   hypothesized cards. This affects `SEARCH_UNIFORM`, `SEARCH_INFORMED`, `SUITS`, and both
   `ORACLE` arms.
2. **Wrong marginal indexing.** `durak/strategies/conservative.py::_estimated_opponent_resources`
   reads `marginals[i]` for `i in range(u_len)` while pairing it with `unseen[i]`.
   `opponent.marginals_and_entropy` returns a **card-indexed** array, so the helper reads the
   marginal of card id `i`, not of `unseen[i]`. The result is currently unused by
   `policy_conservative`, so this fix is latent (Section 6.3).

The owner chose to stop the browser work, fix both defects, re-select the evaluation weights
on the corrected search, and re-measure the full publication set. The alternative — mirroring
the defects in the browser — would make the demo faithful to published numbers that are known
to be wrong. That is rejected.

## 2. Goals

- Fix both defects, with regression tests that fail on the pre-fix code and pass after.
- Re-select the evaluation-weight vector on the corrected search, by **absolute strength
  against the fixed panel**, never by the headline delta.
- Freeze the selected vector, bump the engine version, and re-measure every published result
  that depends on the search or on `CONSERVATIVE`.
- Rebuild every aggregate, figure, HTML report, and README number from the corrected data.
- Leave a reproducible, committed chain for the re-measurement.
- Return the browser-play spec and plan with the corrected numbers, or mark them blocked.

## 3. Non-goals

- No rule changes. `RULES_VERSION` stays 2.
- No schema changes. `SCHEMA_VERSION` stays 4.
- No new strategies or `SUITS` work in this stage. `SUITS` remains unimplemented until the
  corrected engine is frozen; it will be built on top of it.
- No browser implementation until this stage passes its gates.
- No tuning of the headline. The weight selection is pre-registered and does not read the
  delta.

## 4. Anti-goals

- Selecting a weight vector because it produces a larger or smaller headline.
- Mixing pre-fix and post-fix rows in one dataset or aggregate.
- Reporting a corrected number while leaving an old figure or report in place.
- Keeping the old weight-surface claims as if they described the corrected engine.
- Re-running only the headline and leaving the depth curve, oracle, or sensitivity analyses
  describing the defective search.

## 5. Defect 1: zero-padded deck hypotheses

### 5.1 The fix

`_deck_hypotheses` must return a compact array of width `n_unseen - hand_size`, with the
non-hand cards at the front in the shared shuffled order and **no trailing zeros**. The last
entry is the next card drawn by `_refill_one`, matching the existing "next card last"
convention.

Do not change `durak/leaf.py::_prepare` or `_refill_one`: they already consume the pile from
the end. The defect is the hypothesis width, not the leaf.

### 5.2 Regression tests

- `test_deck_hypotheses_have_no_padding`: for fixed states, assert
  `shape == (k, n_unseen - hand_size)`, every row is a subset of the non-hand unseen cards,
  no entry is a padded zero that is not a real card, and the rows are sorted as before.
- `test_the_search_refills_from_the_hypothesized_deck`: build a position whose next refill is
  decisive; assert the leaf/search line draws a card from the hypothesis rather than card id
  `0`. The test must fail on the pre-fix code.
- `test_deck_hypotheses_are_deterministic`: same stream state, same arrays.
- Update any existing test that encoded the padded shape. Do not weaken a test to make it
  pass; if it encoded the defect, change it to assert the corrected contract and say why in
  the test docstring.

### 5.3 Impact

Every search-based policy, the oracle pair, and every dataset row those policies touch.
`CHEATER_DOC` uses its own path and the true deck; it is not directly changed, but its games
change because its opponents change.

## 6. Defect 2: CONSERVATIVE marginal indexing

### 6.1 The fix

In `_estimated_opponent_resources`:

- pass `state.initial_deck` to `marginals_and_entropy(particles, unseen, state.initial_deck)`,
  so the array is sized by the deck rather than by the highest unseen card;
- read `marginals[int(unseen[i])]`, not `marginals[i]`.

The sign and aggregation of the trumps/high-card estimate do not change; only the card the
marginal belongs to changes.

### 6.2 Regression tests

- `test_conservative_reads_the_marginal_of_the_unseen_card`: construct a position where
  `unseen[i] != i` and the position-indexed and card-indexed estimates differ. Assert the
  fixed function returns the card-indexed estimate. The test must fail on the pre-fix code.
- `test_conservative_marginal_array_is_deck_sized`: call with an unseen set whose highest card
  is below `initial_deck - 1`; assert the marginal array is sized by `state.initial_deck` and the
  card-indexed estimate is unchanged. This is a domain guard, not an IndexError regression: the
  pre-fix code sizes to the highest unseen card and does not raise.
- Keep the existing threshold tests unchanged.

### 6.3 Impact

**The current result is unused, so this fix is latent.** `policy_conservative` assigns
`est_trumps, _ = _estimated_opponent_resources(...)` and never reads `est_trumps`;
`est_high` is discarded. The helper has no other caller. The wrong marginal therefore cannot
change a CONSERVATIVE action, and no published CONSERVATIVE number is expected to move from
this fix alone.

The fix is still made: the helper is part of the model's stated behaviour, and a future change
that starts consulting it must not inherit a silent indexing bug. But the CORRECTION's measured
movement comes from the deck-hypothesis fix, not from this one. The stage report must say so,
and the before/after probe must not attribute its delta to both.

Making `CONSERVATIVE` actually consult the estimate is a separate, pre-registered behaviour
change with its own evidence. It is not in this stage.

## 7. Versioning

- `ENGINE_VERSION` becomes **3**. The simulation behaviour changes; a v2 dataset must never be
  pooled with a v3 one.
- `RULES_VERSION` stays **2**. No rule changes.
- `SCHEMA_VERSION` stays **4**. No column changes.
- `README.md` badges and the sources blocks move from engine v2 to v3.
- The pre-fix v2 dataset is reproducible from the pre-fix commit and is **not** kept as a
  second live dataset; the probe is the before/after evidence.

## 8. Weight re-selection

### 8.1 Pre-registration

The protocol is fixed before any corrected sweep number is seen:

- **Panel:** `RANDOM`, `GREEDY`, `AUTO_DEFEND`, `CONSERVATIVE`, `CHEATER_DOC`. Fixed members;
  they do not consult the weights.
- **Metric:** `panel_mean`, the mean of `SEARCH_UNIFORM`'s win rate against the five panel
  members, both seat orders. Selection is on absolute strength.
- **Delta:** recorded at every vector, printed, and **never** used for selection.
- **Seed:** the same seed used by the existing sweep (`SWEEP_SEED=1`).
- **Depth:** the project's operating depth, 2.

### 8.2 Candidate set and scales

1. **Rays:** the existing 12 vectors in `_weight_sweep.py`, at 10,000 games per opponent and
   4,000 delta games.
2. **Surface:** the existing 9 points in `_run_surface.sh`, at 3,000 games per opponent and
   1,500 delta games. The surface is a screening step; its rates are not directly comparable
   with the ray scale.
3. **Finalists:** the top two vectors by `panel_mean` across the rays and surface, plus the
   current frozen `(3.0, 2.0, 0.5, 0.3, 1.5)` if it is not already one of them, re-measured
   at 10,000 games per opponent and 4,000 delta games.

### 8.3 Selection rule

The rule is fixed before any corrected number is seen and is implementable from the finalist
transcripts:

- The **candidate** is the finalist with the highest `panel_mean`.
- The **comparison** is the candidate against the current frozen vector
  `(3.0, 2.0, 0.5, 0.3, 1.5)`. The second-ranked finalist is recorded for context; it does not
  decide.
- **Indistinguishable** means: for **every one of the five panel opponents**, the candidate's
  and the frozen vector's 95% Wilson intervals for that opponent overlap. This is a
  conservative, per-opponent criterion; it does not pretend that five correlated rates have a
  single Wilson interval.
- If the candidate and the frozen vector are indistinguishable, keep the frozen vector and
  record that the corrected search did not establish a stronger instrument.
- Otherwise adopt the candidate.
- If the frozen vector is itself the candidate, keep it.
- The delta is recorded and never used to select.

The 12 rays and 9 surface points were chosen under the defective engine. The protocol is kept
so the correction does not turn into a new tuning exercise, but the candidate set is legacy and
is not guaranteed to bracket the corrected optimum. That limitation is published.

The full selection table (label, weights, per-opponent rates and intervals, panel mean, delta,
decision) is recorded in `analysis/data/weight_sweep.json`, `weight_surface.json`, and the
README's sensitivity section.

### 8.4 Freeze

- Write the selected vector to `durak/evaluation.py::SELECTED_WEIGHTS` with a docstring that
  states the corrected-engine selection, the panel, the scale, and the fact that the delta was
  not the criterion.
- `durak/config.py::DEFAULT_EVAL_WEIGHTS` imports it; no second literal.
- The pre-fix "a stronger vector exists and is not adopted" warning is withdrawn and replaced
  by the corrected selection evidence.

## 9. Re-measurement matrix

All runs use a private `NUMBA_CACHE_DIR` per configuration. Numba freezes module globals at
compile time and does not invalidate its cache when a global changes; sharing a cache silently
runs the first configuration compiled.

| Result | Command family | Output consumed by |
|---|---|---|
| Before/after probe | `_depth_curve.py 2 4000 1`, private cache, pre-fix and post-fix | stage report, `IMPROVEMENTS.md` |
| Weight rays | `_weight_sweep.py` × 12, 10k/4k | `results/weights/*.txt` → `analysis/data/weight_sweep.json` |
| Weight surface | `_weight_sweep.py` × 9, 3k/1.5k | `results/surface/*.txt` → `analysis/data/weight_surface.json` |
| Finalists | `_weight_sweep.py` × 3, 10k/4k | `results/headtohead/*.txt` → selection table |
| Primary dataset, 36 | `_dataset.py`, 26,512 games/pairing, deck 36 | `datasets/primary` → `analysis/data` |
| Primary dataset, 52 | `_dataset.py`, 26,512 games/pairing, deck 52 | `datasets/deck52` → `analysis/data_deck52` |
| Depth curve | `_depth_curve.py` depths 1-4, 8,000/4,000/2,000/1,000 | `results/curves/curve_pooled_d*.txt` → `analysis/data/depth_curve.json` |
| Oracle ceiling | `_oracle_ceiling.py` at oracle depths 2 and 4 | `results/blocks/r2_oracle_depth2.txt`, `r2_oracle.txt` → `analysis/data/oracle_ceiling.json` |
| Memory horizon | `_depth_curve.py` at M = 0,2,4,8,16,1000000 | `results/memory/M*.txt` → `analysis/data/memory_horizon.json` |
| Seed robustness | `_depth_curve.py` seeds 1-5 | `results/seeds/seed*.txt` → `analysis/data/seed_robustness.json` |
| Self-play | `_selfplay.py` depths 1-4 | `results/blocks/r10_selfplay.txt` → `analysis/data/self_play.json` |
| Aggregates | `analysis.queries.build_all`, `analysis.runs.build_run_aggregates` | `analysis/data`, `analysis/data_deck52` |
| Figures and reports | `reports.build` | `assets/figures`, `reports/out` |
| README | `reports.verify_readme.py` plus a content update | `README.md` |

The primary dataset is built fresh: remove `datasets/primary` and `datasets/deck52` first so a
v2 row cannot survive into the v3 aggregates. Remove the corresponding `results/` families
(`weights`, `surface`, `curves`, `blocks`, `memory`, `seeds`) before their runs so a stale v2
transcript cannot be mistaken for a v3 one. The old aggregates, figures, and reports remain in
git history; the probe is the explicit before/after evidence.

Two pieces of provenance are part of the fix, not bookkeeping:

- `analysis/schema.sql` hardcodes the published version triple in three macros. Its
  `current_engine_version()` must become 3 in the same commit as `durak/versions.py`; a stale
  macro makes every view return zero rows and every report empty.
- `_dataset.py` builds a `Settings()` with default `deck_size=36` and `seed=0` while the
  manifest records the requested deck and seed 1. The corrected run must construct the settings
  from the actual run values, and the aggregate's `meta.json` must show `deck_size` equal to
  the deck that was played and `seed` equal to the run seed.

Every run transcript must print the engine version, the depth, and the weights it ran with, so
`check.py` can reject a v2 transcript. The analysis run aggregates must carry an
`engine_version` field for the same reason.

### 9.1 Existing scripts

The existing `_run_weights.sh`, `_run_surface.sh`, `_run_curve.sh`, `_run_memory.sh`, and
`_selfplay.py` are the reference implementations. They are not committed. This stage adds a
committed `tools/remeasure/` chain that writes the exact paths `analysis/runs.py` consumes:

- `run_weights.sh`
- `run_surface.sh`
- `run_finalists.sh <label:weights> <label:weights> <label:weights>`
- `run_dataset.sh`
- `run_curve.sh`
- `run_oracle.sh`
- `run_memory_seeds.sh`
- `run_selfplay.sh`
- `aggregate.sh`
- `check.py`

The chain is idempotent where possible, writes nothing to `/tmp`, and refuses to start if a
private `NUMBA_CACHE_DIR` is missing for the sweeps.

### 9.2 Reports and README completeness

Rebuilding the aggregates is not enough. The published pages and prose carry claims that are
not generated from a single dataset query:

- The deck-52 rate lives in `analysis/data_deck52`, while `reports/build.py` reads only
  `analysis/data` and prints "The 36 vs 52 deck check was not run". The corrected reports must
  merge the deck-52 aggregate, not contradict the README.
- `reports/build.py` and `reports/figures.py` contain static caveats and titles written for the
  pre-fix result (for example "a stronger vector exists" and "the search arms lose essentially
  every game"). Each must be re-derived or removed.
- The README's effective-resolution number is computed only inside the figure module; it needs a
  committed aggregate and a verifier check.
- The phase total and the game count differ by a factor of two in the published document. The
  correction must establish whether that is a per-seat count or a double count, and label it
  correctly.

A page that is generated from the corrected aggregates but still prints a stale caveat is not
a corrected page.

## 10. Evidence and acceptance

1. Regression tests fail on the pre-fix commit and pass after each fix, with command output
   recorded.
2. The before/after probe uses the same seed and games and reports the headline delta and the
   panel rates for both.
3. Every corrected run prints `RESULT` lines; every depth point has an interval; the dataset
   reports zero anomalies; the pool-stability gates pass.
4. `analysis/data/meta.json` records engine v3, rules v2, schema v4, the selected weights, the
   played deck, and the run seed. `analysis/schema.sql`'s three macros equal the version
   constants.
5. `analysis/data_deck52/meta.json` records the same engine version, deck 52, and seed 1.
6. Every run aggregate carries an `engine_version`; no v2 aggregate remains unlabelled.
7. `pytest` is green, including the new regression tests and the schema/version test.
8. `reports.verify_readme.py` passes with every README claim updated to the corrected
   aggregates. No old number remains in the README, figures, or reports.
9. The reports merge the deck-52 aggregate and contain no static caveat or title that
   contradicts the corrected result.
10. `reports/out` and `assets/figures` are rebuilt from the corrected aggregates. Rebuilding
    from the same transcripts reproduces them; aggregates may differ only in `wall_seconds`.
11. The weight-selection table is published, the selected vector is frozen in one place, and
    the raw sweep top is not presented as the vector the code plays when the tie-break kept
    the frozen one.
12. `IMPROVEMENTS.md` records both defects, states that the CONSERVATIVE fix is latent, the
    fix, the re-measure, and the pre-fix numbers that are withdrawn.
13. The browser-play spec and plan either carry the corrected numbers and are unblocked, or
    are explicitly blocked with the missing input named.

## 11. Risks

| Risk | Mitigation |
|---|---|
| A long run silently uses a stale Numba cache | private `NUMBA_CACHE_DIR` per configuration; the scripts clear the source caches; the RESULT lines and depth checks are gates |
| A pre-fix dataset row survives | remove the dataset directories before the run; meta records one version triple; the analysis filters on it |
| A pre-fix transcript survives | remove the relevant `results/` families before their runs; every transcript prints the engine version; `check.py` rejects a mismatch |
| The engine version moves but `analysis/schema.sql` still says 2 | update all three macros in the same commit; `tests/test_equivalence.py` is a gate |
| The CONSERVATIVE fix is credited with a movement it cannot cause | state that its result is unused; attribute the probe to the deck fix; keep the unit test |
| A mixed v2/v3 aggregate is committed | stamp `engine_version` into every run aggregate; commit a family only after its run; do not present an intermediate tree as complete |
| The new selection is read as fitting the headline | the protocol is pre-registered; the delta is recorded but never the criterion; the selection table is published |
| A corrected run changes the headline sign | report it; do not switch back. The project's value is the measurement, not the sign |
| The re-measure is run at a different scale | every command carries the published scale; the README and `meta.json` record it |
| Old figures/reports remain beside new aggregates | `reports.build` overwrites; `verify_readme` and the figure hash test catch drift; static caveats are audited |
| The reports contradict the deck-52 aggregate | pass both aggregate directories to the report builder; the deck check reads both |
| The raw sweep top contradicts the frozen vector | the selection decision is recorded; the figure marks the frozen vector, not the raw top |
| The browser work resumes on stale numbers | the browser spec/plan are blocked until the corrected aggregates exist and the numbers are updated |
| The stage runs for hours and loses work | all outputs go to `results/`, `datasets/`, or committed files; nothing under `/tmp`; a `check.py` reports missing artefacts |

## 12. Resumption criteria for the browser stage

The browser plan is unblocked only when:

- both defects are fixed and the regression tests are green;
- the weight vector is frozen and engine v3 is stamped in the aggregates;
- the primary 36 and 52 datasets are rebuilt at the published scale with zero anomalies;
- the depth curve, oracle, memory, seeds, and self-play are re-run or explicitly parked with a
  written ruling;
- the README, figures, and reports are rebuilt and `verify_readme` passes;
- the browser spec and plan contain the corrected headline numbers and the corrected
  per-opponent notes, or a final task names the exact fields to update.

Until then, `docs/superpowers/plans/2026-11-30-browser-play.md` is paused. Its Task 0 (docs
commit) and any implementation task must not run.
