# Model Defect Correction and Full Re-measurement: Implementation Plan

> **Status (2026-12-05):** **Executed.** The correction is complete on engine v3; the ledger
> `IMPROVEMENTS.md` is the authoritative record of defects and their corrected values, and the browser
> plan is **active**. The task checkboxes below are retained as the execution history, not as a live
> worklist.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the zero-padded deck hypotheses and the wrong CONSERVATIVE marginal indexing, re-select the evaluation weights by absolute strength on the corrected search, and rebuild every published result, figure, report, and README number with engine v3.

**Architecture:** Two surgical Python fixes with regression tests. A pre-registered weight re-selection on the corrected search. A committed `tools/remeasure/` chain that runs the corrected dataset, the depth curve, the oracle, memory, seeds, and self-play, writes the exact paths `analysis/runs.py` consumes, then rebuilds aggregates, figures, reports, and the README. The browser stage was paused until the corrected aggregates existed and is now active.

**Tech Stack:** Python 3.14, Numba, NumPy, DuckDB, Parquet, pytest, Matplotlib, shell.

**Spec:** `docs/superpowers/specs/2026-11-30-model-defect-correction-design.md`

## Global Constraints

- No rule changes: `RULES_VERSION` stays 2.
- No schema changes: `SCHEMA_VERSION` stays 4.
- `ENGINE_VERSION` becomes 3 after both fixes.
- The weight selection is on `panel_mean` (absolute strength against the fixed panel), never on the delta. The protocol in the spec is fixed before any corrected sweep number is seen.
- Panel: `RANDOM`, `GREEDY`, `AUTO_DEFEND`, `CONSERVATIVE`, `CHEATER_DOC`.
- The frozen vector BEFORE the correction was `(3.0, 2.0, 0.5, 0.3, 1.5)`. The pre-registered rule keeps it when the candidate and the frozen vector are indistinguishable on every one of the five panel opponents; the executed decision instead adopted `(3.0, 2.0, 0.5, 0.3, 0.5)` because CHEATER_DOC was disjoint. See `analysis/data/selection.json`.
- Every long run gets a private `NUMBA_CACHE_DIR`; `@njit` freezes globals at compile time and the on-disk cache does not invalidate on a global change.
- Nothing is written under `/tmp`. Outputs go to `results/`, `datasets/`, `analysis/data/`, `assets/figures/`, and `reports/out/`.
- The old v2 dataset is not kept live. Remove `datasets/primary` and `datasets/deck52` before the rebuild. The pre-fix numbers stay in git history; the probe is the before/after evidence.
- The browser implementation resumed after the corrected aggregates landed; it is now active.
- One task, one commit. Long runs commit only tracked artifacts (scripts, aggregates, figures, reports, docs); `datasets/` and `results/` are gitignored.
- Every "done" claim needs a command, an artifact, or a test count.

## Review Focus

1. **A fix changes the public result in the wrong direction** (the headline shrinks or flips). Expected: report it; do not tune it back. The weight protocol must not read the delta.
2. **A stale v2 row or a stale Numba cache contaminates a v3 run.** Expected: one version triple in `meta.json`; private caches; a depth/weights reach check per run.
3. **A regression test passes on the pre-fix code** because it tests a shape, not the behavior. Expected: the deck test fails with the padded array; the CONSERVATIVE test fails when `unseen[i] != i`.
4. **The README keeps an old number** after the aggregates move. Expected: `reports/verify_readme.py` is updated and passes; no v2 headline in the README, figures, or reports.
5. **The browser plan resumes on the defective models or stale numbers.** Expected: the browser plan's "mirror the defect" paragraphs are removed and its numbers are updated in the correction's final task.

---

## Task 0: Commit the correction design and plan; pause the browser plan

**Files:**
- Create: `docs/superpowers/specs/2026-11-30-model-defect-correction-design.md`
- Create: `docs/superpowers/plans/2026-11-30-model-defect-correction.md`
- Modify: `docs/superpowers/specs/2026-11-30-browser-play-design.md` (add a status note only)
- Modify: `docs/superpowers/plans/2026-11-30-browser-play.md` (add a status note only)

- [ ] **Step 1: Add the pause notice to both browser documents**

At the top of the browser spec and plan, after the title/status, add:

```markdown
> **PAUSED (2026-11-30):** the Python engine has two model defects under correction in
> `docs/superpowers/specs/2026-11-30-model-defect-correction-design.md`. Do not implement this
> document until that stage's resumption criteria are met.
```

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-11-30-model-defect-correction-design.md \
  docs/superpowers/plans/2026-11-30-model-defect-correction.md \
  docs/superpowers/specs/2026-11-30-browser-play-design.md \
  docs/superpowers/plans/2026-11-30-browser-play.md
git commit -m "docs: plan the model defect correction and pause the browser work"
```

---

## Task 1: Probe the pre-fix headline

**Files:**
- Create: `results/probe/before_depth2.txt` (gitignored)
- Create: `results/probe/probe.log` (gitignored)

- [ ] **Step 1: Run the pre-fix probe**

```bash
mkdir -p results/probe .numba_cache/probe_before
rm -rf .numba_cache/probe_before durak/__pycache__ durak/strategies/__pycache__
NUMBA_CACHE_DIR="$PWD/.numba_cache/probe_before" CURVE_WORKERS=8 \
  .venv/bin/python _depth_curve.py 2 4000 1 > results/probe/before_depth2.txt 2>&1
echo "probe before exit=$? $(date -Is)" | tee -a results/probe/probe.log
grep -E "^  (informed|DELTA|uniform)|^RESULT" results/probe/before_depth2.txt
```

Expected: a `RESULT depth=2 delta=...` line and a pool-stability line. If the run hits the pool gate or errors, stop and report; do not continue to the fixes.

- [ ] **Step 2: Record the commit and the numbers**

```bash
git rev-parse HEAD | tee -a results/probe/probe.log
grep -E "DELTA|informed vs|uniform  vs" results/probe/before_depth2.txt | tee -a results/probe/probe.log
```

The probe is not a publication number. It is the before/after comparison.

---

## Task 2: Fix the deck hypotheses

**Files:**
- Modify: `durak/strategies/search_policy.py:90-145`
- Test: `tests/test_deck_hypotheses.py`

No existing test encodes the padded width: `tests/test_search.py` uses a true-deck fixture
path, `tests/test_deck_hidden.py` passes full pile arrays, and `tests/test_oracle.py` pins the
unseen set, not the padding. All RED evidence for this fix is new.

**Interfaces:**
- `_deck_hypotheses(state, particles, observer, rng_state) -> np.ndarray` shape `(k, n_unseen - hand_size)`, dtype `int16`, non-hand cards in the shared shuffled order, no trailing zeros.
- `leaf._prepare` and `_refill_one` are unchanged.

- [ ] **Step 1: Write the failing tests**

In `tests/test_deck_hypotheses.py`:

```python
def test_deck_hypotheses_have_no_padding():
    # For fixed states and particle sets:
    # shape == (k, n_unseen - hand_size)
    # every row's multiset equals the non-hand unseen cards exactly
    # (this catches extra zero padding even though card id 0 is a real card)
    # the row is the non-hand cards in the shared shuffled order

def test_the_next_refill_card_is_the_last_hypothesized_card():
    # Build a state whose next refill is decisive.
    # Assert the last entry of each hypothesis is the last non-hand card,
    # and that a leaf fed this hypothesis draws it, not card id 0.

def test_deck_hypotheses_are_deterministic():
    # Same state/particles/rng state -> identical arrays.
```

The first test must fail on the current code with a shape like `(k, 30)` instead of `(k, 24)` and a trailing zero run.

- [ ] **Step 2: Run RED**

Run: `.venv/bin/python -m pytest tests/test_deck_hypotheses.py -q -n 0`
Expected: FAIL on the shape/padding assertions.

- [ ] **Step 3: Implement the compact array**

In `_deck_hypotheses`, allocate `(k, n_unseen - width)` instead of `(k, n_unseen)` (the width is `particles.shape[1]`). Keep the shared shuffle and the write order. If the non-hand width is zero, return a `(k, 0)` array.

Do not touch `leaf._prepare` or `_refill_one`. Do not reverse the array; the leaf consumes from the end and the last non-hand card is the next draw.

- [ ] **Step 4: Run GREEN and the search/leaf/oracle suites**

Run: `.venv/bin/python -m pytest tests/test_deck_hypotheses.py tests/test_search.py tests/test_leaf.py tests/test_oracle.py tests/test_particles.py -q -n 0`
Expected: PASS. If an existing test fails because it encoded the padded shape, fix the test to assert the compact contract and explain why in its docstring. Do not change the leaf or the search to satisfy a stale test.

- [ ] **Step 5: Commit**

```bash
git add durak/strategies/search_policy.py tests/test_deck_hypotheses.py tests/test_search.py \
  tests/test_leaf.py tests/test_oracle.py
git commit -m "fix: build deck hypotheses at their real width, without zero padding"
```

---

## Task 3: Fix the CONSERVATIVE marginal indexing

**Files:**
- Modify: `durak/strategies/conservative.py:78-97`
- Test: `tests/test_conservative.py`

**Interfaces:**
- `_estimated_opponent_resources(state, player, k, rng)` calls
  `marginals_and_entropy(particles, unseen, state.initial_deck)` and reads
  `marginals[int(unseen[i])]`.

- [ ] **Step 1: Write the failing test**

```python
def test_conservative_reads_the_marginal_of_the_unseen_card():
    # Build a position where unseen[i] != i for several i.
    # Compute the expected trumps/high from a manual card-indexed marginal.
    # Assert _estimated_opponent_resources returns the card-indexed estimate.
    # Assert it differs from the position-indexed estimate on this fixture.

def test_conservative_marginal_array_is_deck_sized():
    # Call the helper with an unseen set whose highest card is below initial_deck - 1.
    # Assert the marginal array is sized by state.initial_deck and the
    # trumps/high estimate is the card-indexed one.
```

The first test must fail on the current code. The second is a guard on the array domain, not an
IndexError regression: the pre-fix code does not raise, because it sizes the array to the
highest unseen card and reads `marginals[i]` with `i < u_len`. State that in the test docstring.

**This fix is latent.** `policy_conservative` assigns `est_trumps` and never reads it, and
discards `est_high`; the helper has no other caller. The fix corrects a helper that a future
change may consult, but it cannot change a CONSERVATIVE action or a published number today.
Do not claim otherwise in the stage report.

- [ ] **Step 2: Run RED**

Run: `.venv/bin/python -m pytest tests/test_conservative.py -q -n 0`
Expected: FAIL on the card-indexed estimate.

- [ ] **Step 3: Implement the fix**

Pass `state.initial_deck` to `marginals_and_entropy` and change the read to
`marginals[int(unseen[i])]`. Keep the constants, the branch structure, and the sign of the estimate unchanged.

- [ ] **Step 4: Run GREEN and the conservative/legality suites**

Run: `.venv/bin/python -m pytest tests/test_conservative.py tests/test_legality.py tests/test_particles.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add durak/strategies/conservative.py tests/test_conservative.py
git commit -m "fix: read the conservative marginal of the unseen card, not its position"
```

---

## Task 4: Probe the post-fix headline and record the impact

**Files:**
- Create: `results/probe/after_depth2.txt` (gitignored)
- Modify: `results/probe/probe.log`

- [ ] **Step 1: Run the post-fix probe**

```bash
rm -rf .numba_cache/probe_after durak/__pycache__ durak/strategies/__pycache__
NUMBA_CACHE_DIR="$PWD/.numba_cache/probe_after" CURVE_WORKERS=8 \
  .venv/bin/python _depth_curve.py 2 4000 1 > results/probe/after_depth2.txt 2>&1
echo "probe after exit=$? $(date -Is)" | tee -a results/probe/probe.log
grep -E "^  (informed|DELTA|uniform)|^RESULT" results/probe/after_depth2.txt
```

- [ ] **Step 2: Write the before/after table**

Add to the stage report and `IMPROVEMENTS.md`:

| probe | informed | uniform | delta | notes |
|---|---|---|---|---|
| before | … | … | … | pre-fix |
| after | … | … | … | corrected engine |

State explicitly that the probe is not a publication number and that the full re-measure is
next. Attribute any movement to the deck-hypothesis fix: the CONSERVATIVE fix is latent and
cannot move a CONSERVATIVE action on its own.

---

## Task 5: Bump the engine version

**Files:**
- Modify: `durak/versions.py`
- Modify: `analysis/schema.sql` (the `current_engine_version()` macro)
- Test: `tests/test_config.py`, `tests/test_equivalence.py` (the schema-macro drift gate)

- [ ] **Step 1: Write the failing version test**

Add to `tests/test_config.py`:

```python
def test_engine_version_marks_the_model_fix():
    assert ENGINE_VERSION == 3
```

Run: `.venv/bin/python -m pytest tests/test_config.py -q -n 0`
Expected: FAIL with `2 != 3`.

- [ ] **Step 2: Bump and document**

```python
ENGINE_VERSION = 3
# 3: compact deck hypotheses (no trailing zero padding). The CONSERVATIVE marginal fix is
#    latent; it cannot move an action today. Every v2 search number is withdrawn; v2 datasets
#    must not be pooled with v3.
```

In `analysis/schema.sql`:

```sql
CREATE OR REPLACE MACRO current_engine_version() AS 3;
```

Do not change the rules or schema macros.

- [ ] **Step 3: Run GREEN including the schema-macro gate**

Run: `.venv/bin/python -m pytest tests/test_config.py tests/test_equivalence.py tests/test_telemetry.py tests/test_invariants.py -q -n 0`
Expected: PASS. `test_the_published_views_filter_to_the_current_versions` must pass; without
the schema edit every view returns zero rows and the dataset rebuild silently produces empty
aggregates.

- [ ] **Step 4: Commit**

```bash
git add durak/versions.py analysis/schema.sql tests/test_config.py
git commit -m "fix: bump the engine version and the published view macros"
```

---

## Task 6: Add the committed re-measurement chain

**Files:**
- Create: `tools/remeasure/__init__.py`
- Create: `tools/remeasure/run_weights.sh`
- Create: `tools/remeasure/run_surface.sh`
- Create: `tools/remeasure/run_finalists.sh`
- Create: `tools/remeasure/run_dataset.sh`
- Create: `tools/remeasure/run_curve.sh`
- Create: `tools/remeasure/run_oracle.sh`
- Create: `tools/remeasure/run_memory_seeds.sh`
- Create: `tools/remeasure/run_selfplay.sh`
- Create: `tools/remeasure/aggregate.sh`
- Create: `tools/remeasure/select.py`
- Create: `tools/remeasure/check.py`
- Modify: `analysis/runs.py` (parse `strength vs`, stamp `engine_version`)
- Modify: `_dataset.py` (settings provenance; used by Task 9)
- Modify: `_depth_curve.py`, `_weight_sweep.py`, `_oracle_ceiling.py`, `_selfplay.py` (print `engine={ENGINE_VERSION}` in the header and `RESULT` line; print `weights={WEIGHTS}` where the run plays the search, and `oracle_weights={ORACLE_WEIGHTS}` for the oracle)
- Test: `tests/test_remeasure_tools.py`
- Test: `tests/test_runs.py` (new; parser and engine stamp)

**Interfaces:**
- `select.py screen --root results` reads `results/weights/*.txt` and `results/surface/*.txt`, parses `RESULT` and `strength vs` lines, ranks by `panel_mean`, prints the top two plus the current frozen vector, and prints the exact `run_finalists.sh` command. It **never** sorts by `delta`.
- `select.py decide --root results` reads `results/headtohead/*.txt`. The candidate is the finalist with the highest `panel_mean`. If the candidate's and the frozen vector's 95% Wilson intervals overlap on all five panel opponents, it recommends the frozen vector; otherwise it recommends the candidate. The second-ranked finalist is printed for context only.
- `run_finalists.sh label:weights [label:weights ...]` accepts two or three finalists, runs `_weight_sweep.py` at 10,000/4,000 with a private cache per label, and writes `results/headtohead/<label>.txt`. The caller always includes the frozen vector; if it is already one of the top two, the third argument is omitted.
- `check.py` verifies the required artifacts and `RESULT` markers. Every family must print
  `engine=3` and its depth; weight/finalist transcripts must also print the weights. Scope the
  weights assertion to those families rather than requiring it from depth/oracle/self-play.
- All scripts `cd` to the repository root and refuse to run without the required env/tools.

- [ ] **Step 1: Write the failing selector and parser tests**

`tests/test_remeasure_tools.py`:

```python
def test_screen_ranks_by_panel_mean_not_delta(tmp_path):
    # Synthetic results root: A has higher panel_mean and a worse delta,
    # B has a higher delta and a lower panel_mean. Assert screen picks A.

def test_decide_keeps_frozen_when_all_five_intervals_overlap(tmp_path):
    # The candidate and the frozen vector have overlapping per-opponent intervals
    # on all five opponents. Assert the decision is the frozen vector.

def test_decide_takes_the_candidate_when_one_interval_is_disjoint(tmp_path):
    # One panel opponent's intervals are disjoint. Assert the candidate wins.
```

`tests/test_runs.py`:

```python
def test_strength_lines_are_parsed_into_win_rates_and_intervals(tmp_path):
    # A weight transcript with "strength vs RANDOM ..." lines, including an
    # asymmetric Wilson interval.
    # Assert win_rates["RANDOM"] and intervals["RANDOM"] equal the parsed values.
    # The tie-break depends on the intervals; a rates-only test would miss a bad parse.

def test_every_run_family_carries_the_engine_version(tmp_path):
    # Write a minimal transcript set; assert each family document has engine_version == 3.
```

Run: `.venv/bin/python -m pytest tests/test_remeasure_tools.py tests/test_runs.py -q -n 0`
Expected: FAIL with missing modules/fields.

- [ ] **Step 2: Extend the run aggregates before writing the scripts**

In `analysis/runs.py`:

- Accept the `strength vs <NAME> <rate> 95% CI [lo, hi]` line and emit
  `win_rates[NAME]` plus `intervals[NAME]`. `_curve_point` currently accepts only
  `informed vs`/`uniform vs`; the weight transcripts use `strength vs`.
- Add `engine_version` (from `durak.versions.ENGINE_VERSION`) to every family document.
- Add `families=None` to `build_run_aggregates(...)`: when given, write only those families.
  Without it, a task that has rebuilt one family would recreate every other family from still-v2
  `results/` transcripts and stamp them engine 3. Tasks 11-13 pass one family each; Task 14
  rebuilds all of them.
- Add a `selection` field to `weight_sweep` and `weight_surface` that reads a committed
  `analysis/data/selection.json` when present (the frozen vector, the decision, the rule), so
  the raw `selected` top cannot silently contradict the vector the code plays.
- Update the surface note to the actual 3,000/1,500 scale.

- [ ] **Step 3: Write the scripts and the selector**

`select.py` (standard library only) parses:

```
RESULT label=... weights=... depth=2 delta=+0.0000 panel_mean=0.0000 ...
strength vs RANDOM         0.xxxx  95% CI [lo, hi]  (wins/decided, capped)
```

It computes each variant's panel mean and keeps the five per-opponent intervals. It prints a
table sorted by `panel_mean` descending, marks the current frozen vector, and prints the
finalist command with the top two plus the frozen vector if absent. It must not read the delta
for ordering; include the delta only as a recorded column.

`run_weights.sh`:

```bash
set -eu
cd "$(dirname "$0")/../.."
export SWEEP_GAMES=10000
export SWEEP_DELTA_GAMES=4000
export SWEEP_PROBE=30
export SWEEP_WORKERS="${SWEEP_WORKERS:-8}"
export SWEEP_SEED=1
rm -rf results/weights
mkdir -p results/weights .numba_cache
# 12 variants; each gets its own cache.
# ... same list as _run_weights.sh ...
```

`run_surface.sh` is identical with `SWEEP_GAMES=3000`, `SWEEP_DELTA_GAMES=1500`, and
`results/surface`. Do not rely on the script's 6,000/3,000 defaults.

`run_finalists.sh` loops over the three `label:weights` arguments at 10,000/4,000 and writes
`results/headtohead/<label>.txt`. `run_dataset.sh`:

```bash
rm -rf datasets/primary datasets/deck52
DATASET_NAME=primary DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=36 \
  DURAK_WORKERS="${DURAK_WORKERS:-8}" .venv/bin/python _dataset.py \
  > results/rebuild/dataset_36.txt 2>&1
DATASET_NAME=deck52 DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=52 \
  DURAK_WORKERS="${DURAK_WORKERS:-8}" .venv/bin/python _dataset.py \
  > results/rebuild/dataset_52.txt 2>&1
```

In `_dataset.py`, construct the settings from the run values instead of the defaults:

```python
assert len(DECK_SIZES) == 1, "this correction runs one deck per dataset; do not mix decks"
settings = replace(
    Settings(),
    games_per_pairing=GAMES_PER_PAIRING,
    deck_size=DECK_SIZES[0],
    seed=1,  # matches RunManifest(seed=1)
)
assert settings.deck_size == DECK_SIZES[0]
assert settings.seed == 1
```

Each runner creates its output directory before redirecting:
`mkdir -p results/rebuild`, `results/curves`, `results/blocks`, `results/memory`,
`results/seeds` as appropriate. The repository is a fresh clone with no `results/` tree.

The old code recorded `deck_size: 36`, `seed: 0` even for the deck-52 run, which is why the
published deck-52 `meta.json` names the wrong deck and seed. Task 9 asserts the corrected
values.

`run_curve.sh` sets `DURAK_SEARCH_DEPTH=$d` per depth (before the process starts), clears the
source caches, and writes `results/curves/curve_pooled_d{1,2,3,4}.txt` with 8,000/4,000/2,000/
1,000 games. `run_oracle.sh` runs the depth-2 file with
`DURAK_ORACLE_DEPTH=2 DURAK_SEARCH_DEPTH=2 ORACLE_GAMES=20000` and a private cache, then the
depth-4 file with `DURAK_ORACLE_DEPTH=4 DURAK_SEARCH_DEPTH=2 ORACLE_GAMES=20000` and its own
cache, writing `results/blocks/r2_oracle_depth2.txt` and `r2_oracle.txt`. The engine reads
`DURAK_ORACLE_DEPTH`, not `ORACLE_DEPTH`; setting the wrong name silently plays the default
depth 4. Do not let the depth-4 run inherit a search depth or a game count from another run.
`run_memory_seeds.sh` runs `_depth_curve.py 2 4000 1` with `DURAK_MEMORY_PLY=m` and
`NUMBA_CACHE_DIR=.numba_cache/mem_$m` for each `m`, then five seeds with their own caches.
`run_selfplay.sh` sets `DURAK_SEARCH_DEPTH=$d` and `NUMBA_CACHE_DIR=.numba_cache/self_$d` per
depth and appends all depths to `results/blocks/r10_selfplay.txt`.
Each runner removes its own stale transcripts before writing: `run_curve.sh` removes
`results/curves/curve_pooled_d*.txt`, `run_oracle.sh` removes `results/blocks/r2_oracle*.txt`,
`run_memory_seeds.sh` removes `results/memory` and `results/seeds`, and `run_selfplay.sh`
truncates `results/blocks/r10_selfplay.txt` before appending the four depths.
`aggregate.sh` runs `build_all` for both decks, `build_run_aggregates`, and `reports.build`.
`check.py` asserts every transcript's engine version, depth, and weights, and that the dataset
manifests are engine 3 with zero anomalies.

- [ ] **Step 4: Run GREEN**

Run: `.venv/bin/python -m pytest tests/test_remeasure_tools.py tests/test_runs.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tools/remeasure tests/test_remeasure_tools.py tests/test_runs.py analysis/runs.py \
  _dataset.py _depth_curve.py _weight_sweep.py _oracle_ceiling.py _selfplay.py
git commit -m "chore: add the corrected re-measurement chain and run-aggregate stamps"
```

---

## Task 7: Run the weight rays and the surface

**Files:**
- Create: `results/weights/*.txt` (gitignored)
- Create: `results/surface/*.txt` (gitignored)
- Create: `results/weights/sweep.log`, `results/surface/surface.log` (gitignored)

- [ ] **Step 1: Run the twelve rays**

```bash
mkdir -p results/logs
bash tools/remeasure/run_weights.sh 2>&1 | tee results/logs/weights.log
```

Expected: twelve per-variant files with a `RESULT ... panel_mean=... delta=...` line. Check:

```bash
.venv/bin/python tools/remeasure/select.py screen --root results
```

- [ ] **Step 2: Run the surface**

```bash
bash tools/remeasure/run_surface.sh 2>&1 | tee results/logs/surface.log
.venv/bin/python tools/remeasure/select.py screen --root results
```

Expected: nine surface files, each with a `RESULT` line. The selector prints the top two plus the frozen vector and the finalist command.

- [ ] **Step 3: Gate**

Do not proceed if any vector lacks a `RESULT` line or the selector reports fewer than two candidates. Record the table in the stage report. The delta column is recorded and ignored for selection.

---

## Task 8: Run the finalists, select, and freeze the vector

**Files:**
- Modify: `durak/evaluation.py` (`SELECTED_WEIGHTS`)
- Modify: `durak/evaluation.py` docstring
- Create: `analysis/data/selection.json` (the frozen vector and the decision)
- Create: `results/headtohead/*.txt` (gitignored)

Do not touch `README.md` here. Its other numbers are still v2 until Task 14; committing a
single updated selection claim would leave a misleading half-updated README.

- [ ] **Step 1: Run the finalists**

Use the exact command printed by `tools/remeasure/select.py screen --root results`, for
example:

```bash
bash tools/remeasure/run_finalists.sh \
  "label_a:3.0,2.0,0.5,0.3,1.5" \
  "label_b:..." \
  "label_c:..."
```

The three vectors are the top two by `panel_mean` plus the current frozen vector
`(3.0, 2.0, 0.5, 0.3, 1.5)` if it is not already among them.

- [ ] **Step 2: Apply the pre-registered selection rule**

```bash
.venv/bin/python tools/remeasure/select.py decide --root results \
  --frozen 3.0,2.0,0.5,0.3,1.5
```

The `--frozen` flag is required for a reproducible record: after the freeze,
`select.py` defaults to `SELECTED_WEIGHTS`, which is now the adopted candidate, and
re-running without the flag would compare the candidate with itself. The committed
`analysis/data/selection.json` records `previous_frozen` for the same reason.

The rule is the one implemented and tested in Task 6:

- The candidate is the finalist with the highest `panel_mean`.
- If the candidate and the frozen vector `(3.0, 2.0, 0.5, 0.3, 1.5)` have overlapping 95%
  Wilson intervals on **every one of the five panel opponents**, keep the frozen vector.
- Otherwise adopt the candidate.
- The delta is recorded and ignored.

Write the selection table into the stage report: label, weights, per-opponent rates and
intervals, panel mean, delta (recorded, not used), decision.

- [ ] **Step 3: Freeze the winner and record the decision**

Update `SELECTED_WEIGHTS` and its docstring. State the corrected-engine panel, the scale, the
candidate set, the panel mean, and that the delta was not the criterion. Do not keep a second
literal in `config.py`.

Write `analysis/data/selection.json` with the frozen weights, the raw top, the decision, and
the rule. `analysis/runs.py` reads it into `weight_sweep.json`, so the aggregator's raw
`selected` field cannot contradict the vector the code actually plays. The figure module must
mark the frozen vector, not the raw top.

- [ ] **Step 4: Run the existing evaluation/config/search tests**

Run: `.venv/bin/python -m pytest tests/test_config.py tests/test_search.py tests/test_oracle.py -q -n 0`
Expected: PASS. If a test pins the old vector's decisions, update it to the new frozen vector
with a comment naming the correction.

- [ ] **Step 5: Commit**

```bash
git add durak/evaluation.py analysis/data/selection.json
git commit -m "feat: re-freeze the evaluation vector on the corrected search"
```

---

## Task 9: Rebuild the primary datasets

**Files:**
- Create: `datasets/primary` (gitignored)
- Create: `datasets/deck52` (gitignored)
- Create: `results/rebuild/dataset_36.txt`, `dataset_52.txt` (gitignored)
- Consume: the `_dataset.py` settings fix committed in Task 6

- [ ] **Step 1: Remove the old datasets**

```bash
rm -rf datasets/primary datasets/deck52
```

This prevents a v2 row from surviving into the v3 aggregates. The pre-fix data is
reproducible from the pre-fix commit.

- [ ] **Step 2: Build both decks at the published scale**

```bash
bash tools/remeasure/run_dataset.sh 2>&1 | tee results/rebuild/dataset.log
```

Expected: `games 1140016 anomalies 0` for deck 36 and the same count for deck 52. If anomalies
are non-zero, stop; a dataset with anomalies is not a result.

- [ ] **Step 3: Verify the version and deck**

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from durak.evaluation import SELECTED_WEIGHTS
for name, deck in (("primary", 36), ("deck52", 52)):
    meta = json.loads((Path("datasets") / name / "manifest.json").read_text())
    settings = meta["settings"]
    print(name, meta["engine_version"], meta["deck_sizes"], settings)
    assert meta["engine_version"] == 3, meta["engine_version"]
    assert meta["deck_sizes"] == [deck], meta["deck_sizes"]
    assert settings["deck_size"] == deck, settings["deck_size"]
    assert settings["seed"] == 1, settings["seed"]
    assert tuple(settings["eval_weights"]) == tuple(SELECTED_WEIGHTS), settings["eval_weights"]
PY
```

The `settings.deck_size` and `settings.seed` checks catch the pre-existing provenance bug
(the old deck-52 manifest recorded `deck_size: 36`, `seed: 0`).

---

## Task 10: Rebuild the dataset aggregates and invalidate the v2 run aggregates

**Files:**
- Modify: `analysis/data/*.json` (the dataset-derived documents)
- Modify: `analysis/data_deck52/*.json`
- Delete: `analysis/data/{depth_curve,oracle_ceiling,weight_sweep,weight_surface,memory_horizon,seed_robustness,self_play}.json`

- [ ] **Step 1: Rebuild both deck aggregates**

```bash
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/primary', 'analysis/data', deck_size=36)"
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/deck52', 'analysis/data_deck52', deck_size=52)"
```

- [ ] **Step 2: Invalidate the v2 run aggregates**

The experiment families are re-run in Tasks 11-13, and the figures/reports are rebuilt once in
Task 14. Leaving the v2 `depth_curve.json`, `oracle_ceiling.json`, `weight_sweep.json`,
`weight_surface.json`, `memory_horizon.json`, `seed_robustness.json`, and `self_play.json` in
place beside the v3 dataset aggregates would be exactly the mixed state the spec forbids. Delete
them; Tasks 11-13 recreate each with an `engine_version: 3` stamp. Do not run `reports.build`
until Task 14.

```bash
rm -f analysis/data/depth_curve.json analysis/data/oracle_ceiling.json \
      analysis/data/weight_sweep.json analysis/data/weight_surface.json \
      analysis/data/memory_horizon.json analysis/data/seed_robustness.json \
      analysis/data/self_play.json
```

- [ ] **Step 3: Commit the corrected dataset aggregates and the deletions**

```bash
git add analysis/data analysis/data_deck52
git commit -m "data: rebuild the primary aggregates and retire the v2 run documents"
```

---

## Task 11: Re-run the depth curve

**Files:**
- Create: `results/curves/curve_pooled_d{1,2,3,4}.txt` (gitignored)
- Modify: `analysis/data/depth_curve.json`

- [ ] **Step 1: Run the four depths**

```bash
bash tools/remeasure/run_curve.sh 2>&1 | tee results/curves/run.log
```

Expected: each `curve_pooled_d*.txt` has one `RESULT depth=N delta=...` and a pool-stable
line. The interval is printed; do not suppress a wide one.

- [ ] **Step 2: Aggregate**

```bash
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
  build_run_aggregates('results', 'analysis/data', families=['depth_curve'])"
```

- [ ] **Step 3: Commit**

```bash
git add analysis/data/depth_curve.json
git commit -m "data: re-measure the depth curve on the corrected engine"
```

---

## Task 12: Re-run the oracle ceiling

**Files:**
- Create: `results/blocks/r2_oracle_depth2.txt`, `results/blocks/r2_oracle.txt` (gitignored)
- Modify: `analysis/data/oracle_ceiling.json`

- [ ] **Step 1: Run both oracle depths**

```bash
bash tools/remeasure/run_oracle.sh 2>&1 | tee results/blocks/oracle.log
```

Expected: both readings carry the `ORACLE vs ORACLE_UNIFORM` line, the depth-reach probe
passes, and the worker-invariance probe passes.

- [ ] **Step 2: Aggregate**

```bash
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
  build_run_aggregates('results', 'analysis/data', families=['oracle_ceiling'])"
```

- [ ] **Step 3: Commit**

```bash
git add analysis/data/oracle_ceiling.json
git commit -m "data: re-measure the oracle ceiling on the corrected engine"
```

---

## Task 13: Re-run memory, seeds, and self-play

**Files:**
- Create: `results/memory/M*.txt`, `results/seeds/seed*.txt`, `results/blocks/r10_selfplay.txt` (gitignored)
- Modify: `analysis/data/memory_horizon.json`, `seed_robustness.json`, `self_play.json`

- [ ] **Step 1: Run memory and seeds**

```bash
mkdir -p results/logs
bash tools/remeasure/run_memory_seeds.sh 2 4000 2>&1 | tee results/logs/memory_seeds.log
```

Expected: six memory points and five seed files, each with a `RESULT`/`DELTA` line.

- [ ] **Step 2: Run self-play at all four depths**

```bash
bash tools/remeasure/run_selfplay.sh 2>&1 | tee results/blocks/selfplay.log
```

Expected: `SELFPLAY depth=N arm=...` and `vs GREEDY depth=N arm=...` lines for both arms at
depths 1-4.

- [ ] **Step 3: Aggregate**

```bash
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
  build_run_aggregates('results', 'analysis/data', \
    families=['memory_horizon', 'seed_robustness', 'self_play'])"
```

- [ ] **Step 4: Commit**

```bash
git add analysis/data/memory_horizon.json analysis/data/seed_robustness.json \
  analysis/data/self_play.json
git commit -m "data: re-measure memory, seed robustness, and self-play"
```

---

## Task 14: Update the README and its verifier

**Files:**
- Modify: `README.md`
- Modify: `reports/build.py`
- Modify: `reports/figures.py`
- Modify: `reports/verify_readme.py`
- Modify: `analysis/runs.py` (selection decision)
- Modify: `analysis/queries.py` (effective-resolution aggregate, phase-total definition)
- Modify: `durak/config.py` and `durak/strategies/search_policy.py` (stale "not tuned"/"incumbent" wording)
- Modify: `IMPROVEMENTS.md`
- Test: `tests/test_reports.py`
- Test: `tests/test_queries.py` (if a new aggregate is added)

- [ ] **Step 1: Rebuild every transcript aggregate, figure, and report once**

Now that Tasks 10-13 have produced the dataset and all experiment families, build the final
consistent set:

```bash
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
  build_run_aggregates('results', 'analysis/data')"
.venv/bin/python -m reports.build analysis/data reports/out
```

Expected: every family is `OK` (not `MISSING`), the three HTML pages are rewritten, and the
figures under `assets/figures` are rebuilt. The sources block carries engine v3.

- [ ] **Step 2: Merge the deck-52 aggregate and audit the static claims**

`reports.build` currently reads only `analysis/data`; `analysis/data/deck_split.json` therefore
reports deck 52 as missing, and the page prints "The 36 vs 52 deck check was not run" while the
README quotes a deck-52 rate. Fix this in the report builder:

- pass both aggregate directories to the report/figures builder (or read
  `analysis/data_deck52` by default);
- merge the deck-52 price/interval and the deck-split row into the page and the
  `deck_split.png` figure;
- re-derive or remove every static caveat/title written for the pre-fix result, including
  "a stronger vector exists" and the claim that the search arms lose essentially every game;
- make `reports/figures.py::weight_surface` mark the frozen vector from
  `analysis/data/selection.json` (or `durak.evaluation.SELECTED_WEIGHTS`), not the raw
  `weight_surface.json["selected"]` top;
- rewrite `reports/figures.py::advantage_against_each`'s title and the README's per-opponent
  claim with the aggregate truth: the corrected gaps are SEARCH_UNIFORM +0.0748, CHEATER_DOC
  +0.0379, GREEDY +0.0138, AUTO_DEFEND +0.0069, CONSERVATIVE +0.0029, RANDOM +0.0002.
  **"Pays against every opponent" remains true.** An earlier note claimed CHEATER_DOC −0.0379;
  that was the project's orientation bug returning (reading `win_rate_b`, the opponent's rate,
  instead of the search arm's rate). The raw counts are informed 24,243 vs uniform 22,235 of
  53,024, i.e. +0.0379. Do not publish the inverted sign;
- add a committed aggregate for the effective hypothesis resolution in
  `analysis/queries.py` (it currently lives only inside `reports/figures.py` and is computed
  from `datasets/primary`, so it belongs in `build_all`, not in the transcript aggregator);
  rebuild `analysis/data` with `build_all` after the query change;
- establish whether the phase-ending total is a per-seat count or a double count, fix
  `analysis/queries.phase_profile` or its label, and add an invariant against
  `data_quality.games`;
- add `verify_readme` checks for the deck-52 rate, the effective resolution, the phase total,
  the per-opponent gaps, and the frozen vector.

Add tests to `tests/test_reports.py` and `tests/test_queries.py` for the merged deck row, the
absence of the "not run" note when both aggregates exist, the effective-resolution field, and
the phase-total invariant.

After the query/report changes, rebuild the dataset aggregates and the pages again:

```bash
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/primary', 'analysis/data', deck_size=36)"
.venv/bin/python -c "from analysis.queries import build_all; \
  build_all('datasets/deck52', 'analysis/data_deck52', deck_size=52)"
.venv/bin/python -m reports.build analysis/data reports/out analysis/data_deck52
```

The `reports.build` invocation must accept the third aggregate directory; update its argument
parser and the figure builder so the deck-52 row is real rather than a "not run" note.

- [ ] **Step 3: Read the corrected aggregates**

```bash
cat analysis/data/price_of_information.json
cat analysis/data/depth_curve.json
cat analysis/data/oracle_ceiling.json
cat analysis/data/weight_sweep.json
cat analysis/data/weight_surface.json
cat analysis/data/memory_horizon.json
cat analysis/data/seed_robustness.json
cat analysis/data/self_play.json
cat analysis/data_deck52/price_of_information.json
```

- [ ] **Step 4: Update every affected README claim**

Replace, not append:

- the headline, interval, p-value, wins, and paired-game count;
- the per-opponent gap table;
- the depth-curve table and its intervals;
- the measured-vs-ceiling table and the oracle consistency claim;
- the endgame and phase numbers if they moved;
- the weight-sweep spread, the selected vector, and the selection evidence;
- the memory-horizon and seed-robustness numbers;
- the deck-36/52 split;
- the test badge and every pytest count;
- the engine badge from v2 to v3;
- the "Fork This and Recompute It" section: the old "stronger vector exists and is not
  adopted" warning is withdrawn; the new selection is frozen and the corrected re-measure
  commands replace it;
- the Limitations and Recommendations that referred to the old vector or the pre-fix
  numbers.

No old number may remain. If a claim cannot be re-derived from the corrected aggregates,
delete it rather than keep it.

Also fix the two docstrings that now contradict the frozen vector:
`durak/config.py` still says the weights are "deliberately NOT tuned against opponents", and
`durak/strategies/search_policy.py` still calls the default "the incumbent". Both must state
that the default is the panel-selected vector and link the selection evidence.

- [ ] **Step 5: Update `reports/verify_readme.py`**

Point every claim at the corrected aggregate and its own formatting. Add checks for the new
selection table and the engine version. Run:

```bash
.venv/bin/python reports/verify_readme.py
```

Expected: every row `ok`, zero disagreements.

- [ ] **Step 6: Record the defects and the withdrawal in `IMPROVEMENTS.md`**

Add an entry at the top with:

- the zero-padded deck hypothesis and its effect;
- the CONSERVATIVE marginal indexing and its lack of measured effect;
- the before/after probe numbers;
- the selected vector and the selection evidence;
- the statement that all v2 search/CONSERVATIVE numbers are withdrawn and that the v3
  aggregates replace them.

- [ ] **Step 7: Run the full suite and commit**

```bash
.venv/bin/python -m pytest -q
git add README.md reports/build.py reports/figures.py reports/verify_readme.py \
  analysis/runs.py analysis/data analysis/data_deck52 assets/figures reports/out \
  IMPROVEMENTS.md tests/test_reports.py tests/test_queries.py
git commit -m "docs: publish the corrected numbers and withdraw the v2 model results"
```

---

## Task 15: Update and unblock the browser documents

**Files:**
- Modify: `docs/superpowers/specs/2026-11-30-browser-play-design.md`
- Modify: `docs/superpowers/plans/2026-11-30-browser-play.md`

- [ ] **Step 1: Replace the hardcoded numbers**

Use the corrected `analysis/data` values for the headline, interval, p-value, paired games,
per-opponent gaps, endgame/phase percentages, and engine version. Replace every old number in
both documents.

- [ ] **Step 2: Remove the "mirror the defect" instructions**

The browser plan's Task 5 and Task 6 currently require reproducing the zero-padding and the
wrong marginal indexing. Delete those paragraphs and the padded-deck fixture requirement. The
browser mirrors the corrected Python: compact deck hypotheses and card-indexed marginals.
Update the fixture counts if the corrected engine changes the branch coverage.

- [ ] **Step 3: Restore the version and status**

Remove the `PAUSED` notice. The browser plan's Task 1 no longer says `ENGINE_VERSION` stays 2;
the corrected engine is v3.

- [ ] **Step 4: Run the document checks**

Search both documents for the old numbers and the words "zero-padded", "trailing zeros",
"marginal indexing", and "mirror the defect". Every remaining mention must be a correction
note, not an instruction to reproduce a defect.

```bash
grep -n "6.03\|53,024\|8.5e-44\|zero-padded\|trailing zeros\|marginal indexing" \
  docs/superpowers/specs/2026-11-30-browser-play-design.md \
  docs/superpowers/plans/2026-11-30-browser-play.md
```

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-30-browser-play-design.md \
  docs/superpowers/plans/2026-11-30-browser-play.md
git commit -m "docs: update the browser plan with the corrected engine numbers"
```

---

## Stage Gate and Final Review

After Task 15:

1. Run the full suite: `.venv/bin/python -m pytest -q`.
2. Run the artifact check: `.venv/bin/python tools/remeasure/check.py`. It must report every
   family OK, the datasets at engine 3 with zero anomalies, and the aggregates at engine 3.
3. Run `reports/verify_readme.py` and `reports.verify_readme`-equivalent figure checks.
4. Rebuild the figures and reports from the committed aggregates and assert byte-identical
   outputs. Aggregates compared across a re-run are equal after removing `wall_seconds`, which
   is transcript wall time and cannot be reproduced. State the criterion exactly; do not claim
   byte-identical aggregates when the clock is in them.
5. Dispatch a fresh final reviewer over the whole correction branch with:
   - the correction spec and plan;
   - the pre-fix and post-fix probe transcripts;
   - the weight-selection table and the pre-registration;
   - the dataset manifests, `meta.json`, and anomaly counts;
   - the corrected README, figures, and reports;
   - the browser plan's updated numbers.
6. Fix only Critical/Important findings in one wave; run a scoped re-review.
7. Park every residual with a written ruling in `IMPROVEMENTS.md`.
8. Only then resume `docs/superpowers/plans/2026-11-30-browser-play.md`.

## Self-Review Notes

- **Spec coverage:** the two fixes (Tasks 2-3), version bump (Task 5), weight re-selection
  (Tasks 6-8), datasets (Task 9), aggregates/figures/reports (Tasks 10-13), README/verifier
  (Task 14), browser unblock (Task 15), final review (stage gate).
- **Pre-registration:** the selection rule is fixed in the spec and `select.py` sorts by
  `panel_mean`, not `delta`; the finalist tie-break is written before the runs.
- **Version isolation:** datasets are removed before the rebuild; each run has a private
  Numba cache; `meta.json` records one version triple.
- **Evidence:** every long run writes a transcript with `RESULT` lines; `check.py` refuses a
  missing family; the probe is the before/after record.
- **Proportion:** the plan names commands, output paths, and acceptance checks; it does not
  paste the existing measurement scripts, which the implementer adapts into `tools/remeasure/`.
