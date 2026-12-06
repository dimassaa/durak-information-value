# Defects and findings

Every defect this project hit, what it was, and whether it is fixed. Written as it happened rather than
retrospectively tidied, because the sequence is part of the evidence: several of these were only
discoverable because an earlier one had already been fixed, and two of my own corrections were wrong the
first time and are kept below with the counter-example that corrected them.

**How to read a status.**

| status | meaning |
|---|---|
| `resolved` | the defect is fixed. Where the fix was silent — a gate that now catches it — that is said, because a fix without a guard is a fix that returns. |
| `SUPERSEDED` | a claim that was wrong and is retained because deleting it would erase the reason a later number exists. |
| `OPEN` | still true, and someone owes it a decision. |

**Labels.** Stage-prefixed entries are the early findings, kept with their stage number. Numbered entries
are `D-NNN`, with the original number in parentheses where renumbering changed it — so an ID in a commit
message or a report still resolves.

**The one OPEN item** is D-073, and it is a decision rather than a bug: `update_particles` and
`_filter_particles` are dead code in the live path, and deleting them or wiring them in as a measurable
alternative arm is the owner's call.

## Model-defect correction (2026-12-01, engine v3)

Two model defects were found after the v2 publication. **All v2 search and CONSERVATIVE numbers are
withdrawn**; the engine-v3 aggregates replace them. The pre-fix numbers remain in git history and in
`results/probe/`, and are cited nowhere else.

### Zero-padded deck hypotheses

`_deck_hypotheses` allocated `(k, n_unseen)` and filled only `n_unseen - hand_size` columns, leaving a
trailing run of zeros. Card id 0 is a real card, so the search read every unfilled slot as the same
physical card: the hypothesis set was malformed, and the two arms' beliefs were built over a deck wider
than the one being played. The fix allocates `(k, n_unseen - width)` and returns `(k, 0)` when no
non-hand card remains. A regression test pins the compact width; the pre-fix code fails it with a
`(k, 30)` shape against the expected `(k, 24)`.

Before/after probe (`_depth_curve.py 2 4000 1`, 8,000 head-to-head games at depth 2):

| probe | informed | uniform | delta | notes |
|---|---|---|---|---|
| before | 0.5356 | 0.4643 | +0.0713 [+0.0558, +0.0867] | pre-fix, engine v2 |
| after | 0.5379 | 0.4622 | +0.0757 [+0.0603, +0.0912] | corrected engine v3 |

The same probe's panel arms, which show the mechanism rather than the aggregate:

| probe | informed vs GREEDY | uniform vs GREEDY | informed vs AUTO_DEFEND | uniform vs AUTO_DEFEND |
|---|---|---|---|---|
| before | 0.5376 | 0.5148 | 0.7312 | 0.7039 |
| after | 0.6178 | 0.6000 | 0.7738 | 0.7568 |

The probe is the before/after evidence, not a publication number. The movement is attributable to the
deck-hypothesis width fix; the CONSERVATIVE fix below is latent and cannot move a CONSERVATIVE action on
its own. The **after** probe ran before the `ENGINE_VERSION` bump, but its behaviour is the v3 model:
the version bump only stamps what the fixed code already does.

### CONSERVATIVE marginal indexing

`policy_conservative` indexed the unseen cards by the card's POSITION in the unseen array instead of by
the card id, so the marginal it built was attached to the wrong cards whenever the unseen set was not
`0..n-1`. The fix indexes by card id. It is **latent on this dataset**: no reachable position changes a
CONSERVATIVE action, and the probe attributes no movement to it. It is recorded because a wrong marginal
is a wrong policy even when it happens not to fire.

### Frozen vector and the selection evidence

The evaluation vector is `(3.0, 2.0, 0.5, 0.3, 0.5)`, re-frozen on the corrected engine. Selection was on
absolute strength against a fixed five-opponent panel (`RANDOM`, `GREEDY`, `AUTO_DEFEND`, `CONSERVATIVE`,
`CHEATER_DOC`) at 10,000 games per opponent, never on the measured delta. The rule keeps the previous
vector only if the candidate's and the previous vector's 95% Wilson intervals overlap on all five
opponents; four overlap and `CHEATER_DOC` does not, so `grid_deck_0.5` was adopted at panel mean 0.7368
against 0.7271 for `cards_3x`. The deltas (+0.0752 candidate, +0.0742 previous) are recorded in
`analysis/data/selection.json` and were never the criterion. The weight documents now name the frozen
vector as `selected`; the raw top of the ray screen is kept as `top_ray` so `cards_3x` is not presented
as the instrument.

### Defects found while rebuilding the reports (Task 14)

- **The phase-ending total was doubled.** `phase_profile` counted level-2 ROWS at each game's final
  round, and that round carries one row per player, so the endings summed to 2,280,032 against 1,140,016
  games — exactly a factor of two. `COUNT(DISTINCT ...)` and an invariant against `data_quality.games`
  now make the claim "99.95% of games end late" a per-game statement. The late count is 1,139,449.
- **The per-opponent sign "flip" was the orientation bug returning.** A derived correction claimed
  informed was worse than uniform against `CHEATER_DOC` by 0.0379. That value is `win_rate_b` on rows
  where the search arm is the first-named side — i.e. the CHEATER_DOC rate, not the search arm's. The
  committed counts are 24,243 informed wins against 22,235 uniform, both out of 53,024, so the gap is
  **+0.0379** and the advantage is positive against all six opponents. `reports/verify_readme.py` now
  checks the sign from the matchup matrix rather than trusting prose.
- **The deck-52 row was invisible to the reports.** `reports.build` read one aggregate directory, so it
  printed "not run" beside a README that quoted a deck-52 rate. The builder now takes both aggregate
  directories and merges the second deck's own row; nothing is recomputed.
- **The self-play KPI was the marginal rate.** `pairwise_matchups` selected strategies that ever
  self-played and then counted ALL their games, unpivoting both seats. `RANDOM vs RANDOM` published
  0.1662 — RANDOM's marginal win rate over 371,168 games — instead of the seat-0 self-play rate
  (13,213 of 26,512 = 0.4984 on deck 36; 13,357 of 26,512 = 0.5038 on deck 52). The query now counts only
  games with `strategy_p0 = strategy_p1`, and a mixed fixture (self-play plus RANDOM-vs-other) pins it.
- **The data-quality gate undercounted.** It unioned only `winner < 0` and `flag_redeals_exceeded`, so an
  illegal move or a card-conservation violation could pass a gate whose job is to stop the report. It now
  unions `flag_anomaly_any`, `flag_illegal_move`, `flag_card_conservation_violation`,
  `flag_both_players_empty`, `flag_round_cap_hit`, and `flag_redeals_exceeded` with `winner < 0`, and
  returns each count beside the total.
- **The depth-2 oracle claim overreached.** The `ORACLE vs SEARCH_INFORMED` depth-2 gap is +0.0026 with
  CI [0.4964, 0.5062], which contains 0.5: a tie within noise, not an oracle advantage. Only depth 4
  (+0.0221, [0.0124, 0.0318]) supports the advantage. The aggregate now carries the interval and the
  README/report-1 wording distinguishes a tie from a finding. Calling the measured delta a "lower bound"
  was also wrong: +0.0780/+0.0730 is above the oracle's own +0.0669/+0.0691.
- **`marginals_and_entropy`'s padded-buffer fragility.** The deck-sized marginal is built from
  `np.zeros(size)`, which is safe, but the neighbouring particle arrays come from `np.empty` and rely on
  every slot being written before a sort or a read. The deck-hypothesis width bug was exactly an unwritten
  `np.empty` tail read as card id 0. The function is correct today; the fragility is recorded because an
  early return or a short write would surface as negative card ids or a plausible entropy, not an
  exception. A zero-initialised buffer or an explicit write-count assertion is the future hardening.
- **`durak/leaf.py`'s STOP/TAKE docstring conflated the role flip.** `_refill_and_roles` said the original
  attacker keeps attacking after a TAKE. Both STOP and TAKE set `attacker = 1 - attacker`; they differ
  only in which hand grew. The docstring now states that, since the old wording is the same wrong reading
  that `rules._do_take` corrected and a future reader could reproduce the bug from it.

## Index

| # | status | one-line statement |
|---|---|---|
| M | resolved | **Model-defect correction (2026-12-01, engine v3):** the deck-hypothesis width and CONSERVATIVE marginal fixes; all v2 search/CONSERVATIVE numbers withdrawn; self-play, oracle-CI, data-quality, phase-total, and selection-evidence fixes from the final review. See the section above the Index. |
| 1 | resolved | **D-001** (was 13) rules._do_take handed the turn to the taker; the take rule was wrong for two stages b |
| 2 | resolved | **D-002** (was 14) tests/test_rules.py::test_take_does_not_swap_roles asserted `state.attacker == 1` --  |
| 3 | resolved | **D-003** (was 15) Numba's on-disk cache went stale after the rules fix and silently masked four real te |
| 4 | resolved | **D-004** (was 16) tests/test_invariants.py calibrated its transition floor (>15M) while AUTO_DEFEND sti |
| 5 | resolved | **D-005** (was 17) `Settings.particle_count` looked like a live knob and reached nothing; `particle_swee |
| 6 | resolved | **D-006** (was 18) CONSERVATIVE's 20.7% take rate and 0.11 win rate against GREEDY say the hand rules ar |
| 7 | resolved | **D-007** (was 19) njit rejects a Python class holding constants ("Untyped global name") and rejects imp |
| 8 | resolved | **D-008** (was 20) numba 0.68 (Python 3.14) cannot lower a write into a structured array inside a `prang |
| 9 | resolved | **D-009** (was 21) Level-1 rows carried neither `pairing_index` nor `first_attacker_regime`, so a datase |
| 10 | resolved | **D-010** (was 22) Telemetry levels used to NEST: levels 2 and 3 were written under `games/`, so `read_p |
| 11 | resolved | **D-011** (was 23) `write_manifest(out_dir)` overwrote the run's `manifest.json` with the dataset invent |
| 12 | resolved | **D-012** (was 24) A process pool over blocks must be measured from a real file, not a heredoc: `spawn`/ |
| 13 | resolved | **D-013** (was 25) FIXED |
| 14 | resolved | **D-014** (was 26) `wilson_interval` existed in `durak/runner.py` and was also required in `analysis/sta |
| 15 | resolved | **D-015** (was 27) Holm-Bonferroni's running maximum runs from the SMALLEST p-value upwards |
| 16 | resolved | **D-016** (was 28) `winner` in the telemetry is a SEAT (0 or 1), not a strategy id |
| 17 | resolved | **D-017** (was 29) `analysis/schema.sql`'s version macros went stale when `SCHEMA_VERSION` moved to 2: e |
| 18 | resolved | **D-018** (was 30) `mcnemar_exact` computed the tail as `sum(C(n,k)) / 2**n` and raised OverflowError on |
| 19 | resolved | **D-019** (was 31) `price_of_information` measured each arm's rate against the WHOLE field, which mixes  |
| 20 | resolved | **D-020** (was 32) `_paired_deltas` grouped by `game_index` alone |
| 21 | resolved | **D-021** (was 33) Serialisation rounded floats to six DECIMAL PLACES, which turned a p-value of 2.302e- |
| 22 | resolved | **D-022** (was 34) A build that only renames an out path fails in a way that looks like a bug in the ren |
| 23 | resolved | **D-023** (was 35) A long-running collection writes its aggregates when it FINISHES, so an `analysis/` d |
| 24 | resolved | **D-024** (was 36) `leaf.py` credited the cards picked up by a TAKE to the OPPONENT instead of the playe |
| 25 | resolved | **D-025** (was 37) The Stage-12 transfer correction was masking bug 36 rather than being independent of  |
| 26 | resolved | **D-026** (was 38) A take really is worth +1 on the count term, because the opponent now holds one more  |
| 27 | resolved | **D-027** (was 39) `benchmarks/bench_engine.py` measured CPU time per policy with no guard against runni |
| 28 | resolved | **D-028** (was 40) STAGE 06 item closed: `next_below` is annotated `np.uint64` and every call site (`opp |
| 29 | resolved | **D-029** (was 41) **RESOLVED 2026-10-09, `a939b18` — DATA DEFECT, and it invalidates every level-2 and  |
| 30 | resolved | **D-030** (was 42) **RESOLVED 2026-10-09 — MISLEADING FIELD NAMES in `rules_and_dealing`.** `first_attac |
| 31 | resolved | **D-031** (was 43) **RESOLVED 2026-10-09 — a level-2 counter is misleading by construction.** `ROUND_DTY |
| 32 | resolved | **D-032** (was 44) **RESOLVED 2026-10-16 — no rule for what an unmeasured comparison looks like.** The p |
| 33 | SUPERSEDED | **D-033** (was 45) **RETRACTED — the earlier claim on this file that the delta is U-shaped in "informati |
| 34 | resolved | **D-034** (was 46) **The real stratification: information is worth more when trumps are scarce.** Delta  |
| 35 | resolved | **D-035** (was 47) **METHOD RULE worth stating in the spec, because I broke it twice in one session.** W |
| 36 | resolved | **D-036** (was 48) The determinism tests fail spuriously on a COLD Numba cache, and that is a fragility  |
| 37 | resolved | **D-037** (was 49) RULE AUDIT against three independent external sources (ru.wikipedia "Дурак", treegame |
| 38 | resolved | **D-038** (was 50) TWO RULES THE ENGINE LACKS, both real ambiguities rather than conventions |
| 39 | resolved | **D-039** (was 51) **DEPTH 2 VERDICT: it fixed the pathology and did not close the gap.** Take rate 0.21 |
| 40 | resolved | **D-040** (was 52) **UNEXPLAINED, needs an answer before the next run: the search's marginal win rate co |
| 41 | SUPERSEDED | **D-041** (was 52) **THE PUBLISHED HEADLINE +0.0799 IS WITHDRAWN |
| 42 | SUPERSEDED | **D-042** (was 53) The depth-2 leaf's earlier before/after figures came from a harness that passed `Info |
| 43 | resolved | **D-043** (was 54) `prange` OVER THE PARTICLE LOOP WORKS, and the limitation that blocked it in the engi |
| 44 | resolved | **D-044** (was 55) **BUT the speedup is 1.65x, not the order of magnitude `docs/PLAN.md` claimed |
| 45 | resolved | **D-045** (was 56) **`prange` BREAKS BIT-REPRODUCIBILITY, and this must be resolved before it is adopted |
| 46 | resolved | **D-046** (was 57) **DEPTH IS A PARAMETER, NOT A CODE PATH — the decisive gate passed on 2026-10-07.** T |
| 47 | resolved | **D-047** (was 58) What the refactor therefore needs, beyond the leaf loop: the two ply enumerations are |
| 48 | resolved | **D-048** (was 59) **DEPTH IS A PARAMETER IN THE LEAF -- DONE AND VERIFIED.** `leaf_profile_after_n(stat |
| 49 | resolved | **D-049** (was 60) **RESOLVED — the constraint was honoured, not lifted |
| 50 | resolved | **D-050** (was 61) DEPTH-4 COVERAGE WRITTEN, and it paid for itself immediately by finding a real bug |
| 51 | resolved | **D-051** (was 62) THE ITERATIVE SEARCH IS VERIFIED AGAINST THE MODEL, not just against the suite |
| 52 | resolved | **D-052** (was 63) **NUMBA'S DISK CACHE DOES NOT INVALIDATE WHEN A MODULE GLOBAL CHANGES VALUE, so chang |
| 53 | resolved | **D-053** (was 64) The depth-curve harness itself had the seat/arm error this project has now hit three  |
| 54 | resolved | **D-054** (was 65) **THE DRAW PILE IS NOT HIDDEN INFORMATION IN THIS ENGINE, so "the value of perfect kn |
| 55 | resolved | **D-055** (was 66) **THE OPPONENT'S HAND IS ALSO NOT HIDDEN INFORMATION, and this one bears on the headl |
| 56 | resolved | **D-056** (was 67) **THE ORACLE DOES NOT EXIST AS A STRONGER PLAYER, AND THE VALUE OF PERFECT KNOWLEDGE  |
| 57 | resolved | **D-057** (was 68) **A SHARED NUMBA CACHE DIRECTORY MAKES TWO CONCURRENT EXPERIMENTS SILENTLY PLAY EACH  |
| 58 | resolved | **D-058** (was 69) **A "does the depth reach the policy?" check built by comparing chosen ACTIONS is not |
| 59 | resolved | **D-059** (was 70) **Registering a strategy is not additive, and `pairing_grid`/`RunManifest` reject an  |
| 60 | resolved | **D-060** (was 65) **THE "loser holds 30+ cards" spike is `AUTO_ATTACK`, not an engine bug -- but it con |
| 61 | resolved | **D-061** (was 66) THE DECK IS NOT HIDDEN FROM THE SEARCH, and the leaf reads the actual next card |
| 62 | resolved | **D-062** (was 67) CONSEQUENCE: in the current implementation the opponent's hand is NOT hidden informat |
| 63 | resolved | **D-063** (was 68) STEP 1 AUDIT, run on the 57,000-game pilot (2026-10-08) |
| 64 | resolved | **D-064** (was 69) The degenerate-baseline contamination is now QUANTIFIED, and it is exactly one pairin |
| 65 | resolved | **D-065** (was 70) **RESOLVED: `AUTO_ATTACK` stays in the test set and leaves the tournament field.** It |
| 66 | resolved | **D-066** (was 71) **MEMORY HORIZON IMPLEMENTED, and its regression gate passed from both sides.** `DURA |
| 67 | resolved | **D-067** (was 72) `EVAL_WEIGHTS` is now read from `DURAK_EVAL_WEIGHTS` (comma-separated, five terms, sa |
| 68 | resolved | **D-068** (was 73) **`pairing_index` IS NOW ON LEVELS 2 AND 3; the join gate passes.** Level-2 rows and  |
| 69 | resolved | **D-069** (was 74) SIX FIXES CLOSED, three of which had to precede any measurement rather than follow it |
| 70 | resolved | **D-070** (was 75) RESOLVED 2026-10-09, `1d9a0bf` and the follow-up |
| 71 | SUPERSEDED | **D-071** (was 76) **Item 75 is CLOSED, and it was WRONG twice before it was right.** `distinct_hypothes |
| 72 | resolved | **D-072** (was 77) **A per-game MINIMUM of the distinct count was implemented, measured, and rejected.** |
| 73 | OPEN | **D-073** (was 78) **UNFIXED, and it is a design question rather than a bug: `update_particles` and `_fi |
| 74 | resolved | **D-074** (was 79) **PROCESS DEFECT, mine, recorded because the trap is general: my own additivity gate  |
| 75 | resolved | **D-075** (was 80) **TRAP, already armed in schema version 4, and it will be walked into.** `distinct_hy |
| 76 | SUPERSEDED | **D-076** (was 81) WITHDRAWN, at the user's direction, as not worth measuring |
| 77 | SUPERSEDED | **D-077** (was 82) **CORRECTION TO ITEM 82 ITSELF, and this one has a counter-example I produced myself. |
| 78 | resolved | **D-078** (was 83) **A run that is silent is not a run that is stuck, and this cost a wrong conclusion.* |
| 79 | resolved | **D-079** (was 84) **THE ORACLE DID NOT RUN AT ALL, for two reasons, and neither was a measurement.** (a |
| 80 | resolved | **D-080** (was 85) **`play_block` being serial cost roughly an order of magnitude.** `engine.py` records |
| 81 | resolved | **D-081** (was 86) **THE POOL REWRITE CHANGED THE GAMES, and its own gate was constructed so that it cou |
| 82 | resolved | **D-082** (was 87) **`pgrep -f` ON A SCRIPT NAME DEADLOCKED THE QUEUE, and it matched the waiter itself. |
| 83 | resolved | **D-083** (was 88) **A stale sentinel is worse than no sentinel.** `results/RUNS_COMPLETE.md` had been w |
| 84 | resolved | **D-084** (was 89) **A guard's premise expired and the guard outlived it.** `test_the_reports_measure_fr |
| 85 | resolved | **D-085** (was 90) **R6 measured: the information effect does not vary with trump composition.** Stratif |
| 86 | resolved | **D-086** (was 91) **R8 measured, and its honest answer is a refusal plus the reason.** 50.5% of all rou |
| 87 | resolved | **D-087** (was 92) **A PIN THAT WAS SUPPOSED TO PREVENT A LEAK INSTEAD PRODUCED EMPTY DOCUMENTS.** `PRIM |
| 88 | resolved | **D-088** (was 93) **AND THE FIX ITSELF HAD THE SAME SHAPE OF BUG, which is the part worth keeping.** Th |
| 89 | resolved | **D-089** (was 94) **A GATE THAT EXAMINED A DIFFERENT VECTOR THAN THE ONE BEING MEASURED, on every surfa |
| 90 | SUPERSEDED | **D-090** (was 95) R4 found a candidate at half scale; the final 10,000-game re-measure adopted it. See the model-defect section. The sur |
| 91 | SUPERSEDED | **D-091** (was 96) R13 measured the v2 decks; engine v3 gives +0.0748 on 36 and +0.0779 on 52. See the model-defect section. 86,000 games across both decks, zero anomalies, four Parquet files |

## Index: the early stage entries

These carry a stage number rather than a `D-` label, because several were written before the numbered series existed. Same status rule applies.

| stage | one-line statement |
|---|---|
| 01 |  `pyproject.toml` declares `durak.strategies`, `analysis`, and |
| 02 |  `durak.rng` installs a NumPy overflow-warning filter scoped by message. |
| 04 |  CORRECTED at Stage 05, do not act on the original text.** The original |
| 05 |  RESOLVED: the stall was the take-rule bug, not the rules.** `GREEDY` capped out in 11 of 400 ga |
| 05 |  spec section 3.5's termination argument ("once the draw pile is empty the |
| 06 |  the win rule makes the endgame far more degenerate than the spec's "noted as a |
| 06 |  `durak.rng`'s `game_stream_states` was the third site of the uint64-at-the- |
| 06 |  spec section 6.1 does not record where the remaining cards are at the end of a |
| 07 |  DONE.** The `NUMBA_DISABLE_JIT=1` full suite has now been run to completion (320 passed, exit 0 |
| 07 |  spec section 6.1 does not describe the two telemetry-completeness flags added in |
| 07 |  `durak.engine.play_block` returns round and move records as NumPy arrays sized |
| 08 |  RESOLVED at the take-rule fix.** `GREEDY` fails to terminate in 5.0% of 36-card games and 7.6%  |
| 08 |  `ROTATION_BALANCED` calls `play_block` once per game because the first-attacker |
| 08 |  the benchmark runs with `-n 0`. Under xdist each worker is a separate process, so |
| 08 |  spec section 8.4's rotation-balanced regime required an engine feature |
| 09 |  a single-seed tolerance test on a Monte-Carlo quantity can pass against a real bug. |
| 09 |  particle depletion means `particle_count` is a diversity budget, not a sample size. |
| 09 |  `informativeness` is the entropy of the *normalised* marginal, which measures how |
| 09 |  spec 5.2 specifies `apply_observation(particles, state, observation, settings)`. |
| 09 |  the size constraint admits exactly one branch per observation, which means the |
| 10 |  an `@njit` function called from Python cannot construct a `GameState`. |
| 10 |  `@njit` silently ignores Python-level default arguments. A function with a |
| 10 |  the draft evaluation had the trumps and high-card terms |
| 10 |  throw-in legality requires a *rank* match with a card already on the |
| 10 |  `TypeError: cannot unpack non-iterable GameState object` is |
| 10 |  a pure-`evaluate` test **fails under pytest but passes |
| 10 |  three search-behaviour failures share one symptom: the |
| 10 |  passing a pre-substituted scratch buffer to `enumerate_responses` |
| 10 |  the leaf evaluation is **correct**, verified by hand: |
| 10 |  the full `NUMBA_DISABLE_JIT=1` suite takes **31 minutes**, not the ~11 previously |
| 10 |  RESEARCH DECISION NEEDED, this bears on the headline result.** At depth 1 the informed |
| 10 |  `legal_actions` offered the defender `TAKE` with an empty table, which `apply_action` |
| 10 |  process failure worth recording.** A `TypeError: cannot unpack non-iterable GameState |
| 10 |  `enumerate_responses` and `responses_in` now differ deliberately: the first *overwrites* |
| 11 |  exact Numba constraint, probe-verified: an `@njit` function called from Python |
| 11 |  a module-level cached scratch for the search is **not** an option and should |
| 11 |  putting the search's working buffers inside `GameState` as |
| 11 |  the `GameState` constructor is compiled as part of the jitclass, |
| 11 |  the chosen option was implemented before checking it against the one constraint |
| 11 |  the `GameState` construction limit, final form. An njit function |
| 11 |  four options were designed, one was chosen, two more |

## Entries

Non-critical findings raised during development, appended as they are found. Each
line is prefixed with the stage that produced it and resolved in a later stage.

Resolution priority is the project owner's call, not the implementer's.

- **Stage 01** — `pyproject.toml` declares `durak.strategies`, `analysis`, and
  `reports` as packages before those directories exist (Tasks 5, 17, 19). Harmless
  for test runs from the source tree; will matter if the package is ever built
  with an isolated build backend before those stages land. *(Resolved at Stage 04
  for `durak.strategies`; `analysis` and `reports` still outstanding.)* **CLOSED** — both packages now
  exist and import cleanly; the pyproject declaration is accurate.*

- **Stage 02** — `durak.rng` installs a NumPy overflow-warning filter scoped by message.
  A `pytest -W error::RuntimeWarning` run therefore fails under `NUMBA_DISABLE_JIT=1` by
  design (command-line filters take precedence). If a future contributor runs the suite
  that way and reads the failure as a bug, this line explains it.

- **Stage 04 — CORRECTED at Stage 05, do not act on the original text.** The original
  entry said 44% of `RANDOM` games never terminate and that a capped-game scoring rule was
  blocking the headline result. **That was wrong.** **CLOSED:** the dominant cause turned out to be the take-rule bug, not the trump representation; see the ledger. The 44% is superseded by the take fix.

  The 44% was caused by the trump
  representation bug fixed in Stage 05, not by the rules. `RANDOM` vs `RANDOM` is now
  0.5028 over 6,000 games with zero capped games.

- **Stage 05 — RESOLVED: the stall was the take-rule bug, not the rules.** `GREEDY` capped out in 11 of 400 games (2.75%) and `AUTO_DEFEND` in 20 of 400 (5%). `RANDOM` reaches it 0 times in 400, so the project's only exact assertion is
  unaffected. Two follow-ups, both the study owner's call: the engine (Task 6) must record
  capped games as flagged anomalies rather than losses, and every report must publish the
  per-strategy termination rate beside the win rate. Whether to close the hole in the rules
  with a take cap is a spec question, carried to the rules report.

- **Stage 05** — spec section 3.5's termination argument ("once the draw pile is empty the
  attacker's hand can only shrink") is not sound in general. It now holds empirically for
  `RANDOM` because trumps beat off-suit cards and hands therefore shrink, but a real stall
  configuration exists (see the entry above). The spec statement should be corrected to say
  termination is bounded by the round cap, not guaranteed by the rules.

- **Stage 06** — the win rule makes the endgame far more degenerate than the spec's "noted as a
  limitation" suggests. Measured: **68% of 36-card games and 70% of 52-card games** end with the
  winner attacking their last card, so the defender never responds and its entire hand was
  irrelevant. The primary comparison is between search strategies that share this rule, so the
  effect is common-mode rather than differential — but the rules report must state the number, not
  gesture at it. Why the 52-card figure is slightly *higher* is not established.

- **Stage 06** — `durak.rng`'s `game_stream_states` was the third site of the uint64-at-the-
  compiled-boundary defect. Two earlier ones are documented above. The pattern is now: any
  function taking a seed or stream state from Python must mask or wrap it before passing it into
  compiled code. A grep for `_fold(` and `next_below(` call sites across the codebase would be
  worth doing once at the end rather than discovering these one per stage.

- **Stage 06** — spec section 6.1 does not record where the remaining cards are at the end of a
  game (draw pile, discard, table). Five end-state fields were added to the schema so card
  conservation can be verified from the dataset alone rather than by re-running the game.
  Additive: no spec field renamed or removed. The spec's telemetry table should be updated.

- **Stage 07 — DONE.** The `NUMBA_DISABLE_JIT=1` full suite has now been run to completion (320 passed, exit 0). It takes ~11 minutes, which is why it has not become routine. The per-file runs and the
  subprocess equivalence probe cover the same ground more cheaply, but the full interpreted pass is
  the project's formal cross-mode gate and must be run before Task 14 (the `prange` port), whose
  entire purpose is that guarantee. Running it in the background while working is the practical
  answer.

- **Stage 07** — spec section 6.1 does not describe the two telemetry-completeness flags added in
  Stage 7 (`flag_round_records_truncated`, `flag_move_records_truncated`), nor the five end-state
  fields from Stage 6. Both additions are necessary — without them a bounded dataset is
  indistinguishable from a complete one, and card conservation cannot be checked from the data.
  The spec's telemetry tables should be updated to match.

- **Stage 07** — `durak.engine.play_block` returns round and move records as NumPy arrays sized
  `game_count * limit` before trimming. For a 10,000-game tournament that is a 3,000,000-row
  allocation for moves and 3,000,000 for rounds even though level 3 is sampled 1-in-20. Fine at
  current block sizes (Task 8 splits into blocks); worth revisiting if block sizes grow.

- **Stage 08 — RESOLVED at the take-rule fix.** `GREEDY` fails to terminate in 5.0% of 36-card games and 7.6% of 52-card games
  (measured over 2,000 and 1,000 games respectively; `AUTO_DEFEND` was 5% in Stage 6). This is
  **not yet diagnosed**. Either it is a property of the rules, in which case every win rate needs a
  stated treatment of undecided games and Task 11's definitions must settle it; or it is a defect in
  `GREEDY`'s defence rule. Stage 08 deliberately did not guess which. It must be settled before any
  win rate is published, and before Stage 10's dataset scale is chosen, because a 5–8% stall rate
  inflates the cost of every run containing those policies by an order of magnitude.

- **Stage 08** — `ROTATION_BALANCED` calls `play_block` once per game because the first-attacker
  override is a single parameter but the rotation alternates on the game index. Correct, and
  roughly 3–5x slower than necessary: per-call overhead dominates at ~40 µs/game. The fix is to
  pass the *regime* into `play_block` and resolve the seat inside the compiled loop. Deferred to
  Task 15, where per-call overhead is the whole problem being solved.

- **Stage 08** — the benchmark runs with `-n 0`. Under xdist each worker is a separate process, so
  `time.process_time()` measures the worker rather than the benchmark and the numbers are
  meaningless. The `-m perf` marker is excluded from the default suite by `addopts`, but nothing
  stops someone running `-m perf` in parallel and getting plausible wrong figures. The benchmark
  module should detect a non-zero xdist worker count and skip with a clear message.

- **Stage 08** — spec section 8.4's rotation-balanced regime required an engine feature
  (`first_attacker_override` in `deal_state`) that the spec did not mention as a rules-layer change.
  The spec's rule section should state that the first attacker is overridable for experimental
  control, since it is now part of the rules surface and someone reading only the spec would not
  know it exists.

- **Stage 09** — a single-seed tolerance test on a Monte-Carlo quantity can pass against a real bug.
  `test_the_empirical_marginal_matches_the_analytic_uniform_prior` asserted each card's marginal
  against `m/U` within 0.02 at one RNG seed, and **passed** while the prior carried a real bias
  (per-card std 0.058 against a multinomial 0.0025). At that seed the largest deviation happened to
  land inside the band. The rewrite asserts the *signature* — across-card spread and the entropy
  deficit — over several seeds. The general rule: assert a seed-stable statistical signature, not a
  per-draw tolerance, and prefer a quantity that separates signal from noise by orders of magnitude.

- **Stage 09** — particle depletion means `particle_count` is a diversity budget, not a sample size.
  Systematic resampling duplicates survivors instead of re-drawing, so after two reveals ~480
  distinct hypotheses carry 20,000 particles and the resampled counts land on a lattice of 179. The
  filter is correct there, but posterior spread is not a standard error and must not be presented as
  one. Any report quoting uncertainty from the particle filter needs a diversity diagnostic —
  distinct-hypothesis count per step — alongside it, and none exists yet.

- **Stage 09** — `informativeness` is the entropy of the *normalised* marginal, which measures how
  many bits remain to identify the unseen set and is **blind to asymmetry**: a filter that knows the
  hand exactly scores the same as one that knows nothing. Report 1 uses this as the phase curve's
  input, so the curve must be read against round index and cards-left as well, and the report should
  say so on its face rather than in a footnote.

- **Stage 09** — spec 5.2 specifies `apply_observation(particles, state, observation, settings)`.
  Implemented as `(particles, observation, soft_penalty_lambda)`, because no Python object crosses
  into `nopython` and `state` is only needed when drawing the prior. The spec's telemetry and
  interface tables should be corrected to match, so a later reader does not "fix" it back.

- **Stage 09** — the size constraint admits exactly one branch per observation, which means the
  filter cannot be walked into an exact hand; it can only start there. `particle_count` sweeps (a
  planned sweep, `durak/config.py:particle_count`) should measure *diversity* at each step, not just
  the accuracy of the final marginal, or they will report that larger k helps without capturing why
  it stops helping.

- **Stage 10 (blocked)** — an `@njit` function called from Python cannot construct a `GameState`.
  Isolated by probe: passing a state in, copying `.deck`/`.hands`, and calling `rules.apply_action`
  from Python all work; calling `GameState(...)` inside a compiled function raises
  `TypeError: invalid number of args: expected 8, got 7` from Numba's `ArgPacker`. The engine's
  `deal_state` constructs and *is* called from Python, so this is not a blanket prohibition -- it
  appears to depend on whether the jitclass is already resolved when the calling dispatcher is built.
  That dependency must be pinned down before the search is written, because every design in the
  search depends on who is allowed to create states. Task 10 is blocked on it; see the ledger.

- **Stage 10 (blocked)** — `@njit` silently ignores Python-level default arguments. A function with a
  defaulted `tunables` raises `TypeError: not enough arguments: expected N, got N-1` from inside the
  dispatcher rather than applying the default. Every public entry point that needs a default must be
  a thin Python wrapper over an underscore-prefixed compiled implementation.

- **Stage 10 (bug found, work reverted)** — the draft evaluation had the trumps and high-card terms
  inverted. Fewer cards is good, so the card-count term reads opponent-minus-player; but *more* trumps
  and *more* high cards are also good, so those must read player-minus-opponent. As written the search
  shed its trumps first, and two of the five weights were reversed. `test_more_trumps_scores_positive`
  caught it. The lesson is worth keeping regardless of the code: with an even number of terms and a
  shared "opponent minus player" pattern, sign errors in the minority of terms are invisible until a
  test asserts each term's direction individually.

- **Stage 10 (test design)** — throw-in legality requires a *rank* match with a card already on the
  table (or, with `throwin_defense_ranks`, with a defense on it). A search fixture whose attacker's
  cards do not share a rank with `table_attacks` offers no throw-ins at all, and a test asserting "the
  search stops rather than throwing" then passes vacuously. Every decision fixture must be built around
  the table card's rank, and must assert that the throw-ins it expects actually exist.

- **Stage 10 (blocked, second attempt)** — `TypeError: cannot unpack non-iterable GameState object` is
  **not** caused by a `-> tuple` return annotation. Removing it (first to out-parameters, then to a
  single inlined loop with scalar accumulators) did not fix it. The error originates in the search
  module, not the evaluation module, and `enumerate_responses` — which does the same
  `_copy_into` + `apply_action` + `legal_actions` sequence from Python — passes. Bisect next with a
  Python-visible wrapper around `action_value` alone and no candidate loop.

- **Stage 10 (blocked, second attempt)** — a pure-`evaluate` test **fails under pytest but passes
  standalone** with the same fixtures and the same module. Until that is explained, do not debug the
  evaluation: try `-p no:cacheprovider -n 0` with a cleared `__pycache__` first. "Fails in the suite,
  passes in a script" is almost always a stale Numba cache entry or test-order pollution, and chasing
  the logic first wastes the whole diagnosis.

- **Stage 10 (blocked, second attempt)** — three search-behaviour failures share one symptom: the
  search chose THROW where STOP was right, chose the off-suit card where the unbeatable trump was
  right, and found the free card 0/120 times. All three are what a search that **never sees a BEAT
  reply** would produce, since it would conclude the opponent can only take. The first diagnostic
  should be whether the reply set inside a hypothesis actually contains the beat — not the weights.

- **Stage 10 (bug in my test)** — passing a pre-substituted scratch buffer to `enumerate_responses`
  silently does nothing: the function unconditionally re-copies the state first. Both particle
  hypotheses therefore produced the identical reply set `{TAKE}`, and the particle-sensitivity test
  failed for a reason that had nothing to do with the search. Any function taking a scratch and
  populating it should say whether it overwrites it.

- **Stage 10 (confirmed, carry forward)** — the leaf evaluation is **correct**, verified by hand:
  hands (2 vs 3), trump suit 0, weights (1.0, 2.0, 0.5, 0.3, 1.5) give 1.8 attacker / 1.2 defender with
  a full draw pile and 0.3 attacker with an empty one, exactly matching `1*(3-2) + 0.5*(1-0) + 0.3`,
  `1.8 - 2*0.3`, and `1.8 + 1.5*(2-3)`. Antisymmetry is exact. Do not re-derive it.

- **Stage 10** — the full `NUMBA_DISABLE_JIT=1` suite takes **31 minutes**, not the ~11 previously
  recorded. Against 58-64 seconds compiled that is about 30x, not the ~90x guessed when the estimate was
  first made. The cost is per-action interpreted dispatch in the engine, so it grows with test count
  rather than with anything expensive in the engine itself — meaning it gets *worse* as the suite grows,
  and must be run in the background from the start of a session rather than scheduled at the end of one.
  That misestimate is why this gate stayed open across three stages: it was quoted as a 10-minute job
  and quietly never scheduled.

- **Stage 10 — RESEARCH DECISION NEEDED, this bears on the headline result.** At depth 1 the informed
  arm **over-attacks by construction**: after a throw-in that gets beaten both hands are unchanged, so
  the leaf evaluation cannot distinguish it from not throwing; after a take the attacker has shed a card,
  which scores as an improvement; and STOP in a defended round makes the attacker pick up the table,
  which scores as a loss. So throwing dominates stopping even when every throw-in can be answered.

  Two ways out, and the second changes the spec:
  (a) depth 2, or
  (b) a leaf evaluation that charges for cards committed to the table — which **adds a sixth term to
      spec 5.4's five**.

  This is not a bug fix and was not taken unilaterally. It matters because an informed arm that
  over-attacks still measures something real, but not "the value of knowledge" — and the project's
  primary question is exactly that. Task 12 should decide this before win rates are published, and the
  choice belongs in the manifest either way.

- **Stage 10** — `legal_actions` offered the defender `TAKE` with an empty table, which `apply_action`
  rejects. Unreachable in normal play, but the two functions must agree exactly because the search
  enumerates every action `legal_actions` returns and applies each one. Any future helper that enumerates
  and then applies will hit the same class of disagreement, so `legal_actions`'s docstring now states the
  invariant and what an empty array means.

- **Stage 10 — process failure worth recording.** A `TypeError: cannot unpack non-iterable GameState
  object` consumed two sessions and three wrong hypotheses (`-> tuple` annotation, stale `__pycache__`,
  Numba call-graph). It was `state, _ = setup()` unpacking a bare lambda's return in the test itself. Each
  hypothesis was a reasonable story; none was evidence. **Read the traceback's own frames** — they named a
  lambda inside the test module — before hypothesising about a library. Two of the same file's "corrections"
  were also wrong twice: a role-term assertion that was simply false about the rules (recorded as a
  "cache anomaly" instead of being derived), and a "free card" fixture where nothing was free.

- **Stage 10** — `enumerate_responses` and `responses_in` now differ deliberately: the first *overwrites*
  the caller's buffer with the state it is given, the second acts on a buffer the caller already prepared.
  A silent overwrite in a performance helper cost a particle-sensitivity test its entire reason for
  existing. Every helper taking a scratch buffer documents which it does.

- **Stage 11 (blocked)** — exact Numba constraint, probe-verified: an `@njit` function called from Python
  may **never** construct a `GameState`. It may pass state objects around and copy into caller-allocated
  buffers, but creating one — inline, via a helper, with one argument or many — raises
  `TypeError: invalid number of args: expected 8, got 7`. The single shape that constructs successfully
  takes **no state argument**, which is why `setup_game` works and a policy cannot.

  Stage 10 recorded this as "no inline construction", which was too narrow and cost an extra round of
  hypotheses. Recorded the full matrix this time so it is not re-derived.

- **Stage 11 (blocked)** — a module-level cached scratch for the search is **not** an option and should
  never be written: Task 14 runs the tournament in a `prange`, and a buffer shared across threads is a
  silent correctness bug rather than a performance one. If a future change introduces one, it will pass
  every single-threaded test in the suite and corrupt the dataset.

- **Stage 11 (option tested and refuted)** — putting the search's working buffers inside `GameState` as
  *flattened fields* does not work, and the reason is worth not re-deriving: the search calls `evaluate`,
  `legal_actions` and `apply_action`, all of which take a `GameState`, so a buffer must **be** one. A set of
  `spare_a_*` / `spare_b_*` fields is not. Where the buffers are allocated is irrelevant — only their type is.
  The rules-level part works (50 extra fields, 296 tests pass, `check_invariants` unaffected), so the failure
  is entirely at the search boundary.

- **Stage 11 (learned while implementing)** — the `GameState` constructor is compiled as part of the jitclass,
  so it rejects `setattr` with an f-string, loops over a global tuple of strings, and plain-Python helpers
  that allocate arrays (`Untyped global name '_blank_spare'`). Anything added to `GameState.__init__` must be
  written out explicitly. Noted in case a future option needs allocation there.

- **Stage 11 (process)** — the chosen option was implemented before checking it against the one constraint
  that mattered. The constraint was already known and written down from Stage 10: an njit entry point cannot
  construct a `GameState`. Asking "where should the buffers live" was the wrong question; "the search needs
  `GameState` **objects**" was the right one, and it rules out every allocation-location answer.

- **Stage 11 (all options blocked)** — the `GameState` construction limit, final form. An njit function
  reached from Python that constructs a `GameState` raises
  `TypeError: invalid number of args: expected 8, got 7`. Ruled out by direct test: a state argument (fails
  with zero, one, or two), helper indirection, which frame constructs, `cache=True` vs `False`, and
  parameter annotations.

  **`rules.deal_state` constructs a `GameState`, is annotated, is `cache=True`, is reached from Python via
  `setup_game`, and works.** That contradiction is the entire remaining problem: one structural difference
  separates it from functions that fail, and it has not been identified. Options (a), (a'), (b) and (c) are
  all blocked on finding it, not merely unattempted.

  Leading candidate: `deal_state` calls other `@njit` helpers **in the same module**, and every failing
  helper imports `HAND_CAPACITY` and `EMPTY` and constructs alone. Moving one failing constructor into
  `durak/rules.py` beside `deal_state`, unchanged otherwise, is a ten-minute test that would reopen two
  options at once.

- **Stage 11 (process, and the expensive lesson)** — four options were designed, one was chosen, two more
  were ruled out by tests, and the option that was chosen *first* failed for a reason that was already
  written down in the ledger from the stage before. The question "where should the buffers live" was never
  the right question; "the search needs `GameState` **objects** that cannot be created" is, and it was
  answerable from Stage 10's own notes without a single new experiment. When a constraint is already
  recorded, read it before designing around it.
1. **D-001** (was 13) rules._do_take handed the turn to the taker; the take rule was wrong for two stages before anyone checked it against the actual game. It surfaced as "27-35% of search games never finish" and was misdiagnosed three times -- first as a particle-filter defect, then as the deck-exhausted evaluation term, then as "a transfer reads as progress". The correct fix was to compare the rule against the rulebook, which nobody did before building an analysis on top of it. A rules engine deserves a test that states each rule in the words of the game, not only in arithmetic.
2. **D-002** (was 14) tests/test_rules.py::test_take_does_not_swap_roles asserted `state.attacker == 1` -- the opposite of what its own name said. The contradiction was invisible because the name and the assertion were both read past. Test names that state the rule are worth writing, and asserting the opposite of the name is worse than having no test.
3. **D-003** (was 15) Numba's on-disk cache went stale after the rules fix and silently masked four real test failures plus a compiled-vs-interpreted divergence. Any change to a `@njit(cache=True)` module needs its __pycache__ cleared before the suite result is trusted.
4. **D-004** (was 16) tests/test_invariants.py calibrated its transition floor (>15M) while AUTO_DEFEND still stalled, so the floor measured the bug rather than the invariant; after the fix the same 5,000 games yield 300,000 transitions. Volume assertions that are met by pathological behaviour have to be re-derived when the pathology is removed.
5. **D-005** (was 17) `Settings.particle_count` looked like a live knob and reached nothing; `particle_sweep` reported it as a three-row robustness table and every row was the same number. A setting that is recorded for reproducibility must not also imply it configures the engine. `__post_init__` now refuses any value that disagrees with `search_policy.PARTICLE_COUNT`, so the disagreement is loud.
6. **D-006** (was 18) CONSERVATIVE's 20.7% take rate and 0.11 win rate against GREEDY say the hand rules are too passive to be a useful strength reference. Its own tests pass, because they pin the thresholds rather than the behaviour those thresholds produce: every rule fires, and together they lose. A strategy test suite should also pin that the policy is competitive against the reference it exists to be compared with, or a conservative strategy that is simply weak will sit in the dataset indistinguishable from a strong one.
7. **D-007** (was 19) njit rejects a Python class holding constants ("Untyped global name") and rejects imports inside a compiled function ("Unsupported opcode IMPORT_NAME"). Thresholds in a compiled policy must be module-level ints, and helpers must be the `@njit` variants (`_prior_particles`, `_unseen_into`), not the public Python wrappers that take an RngStream.
8. **D-008** (was 20) numba 0.68 (Python 3.14) cannot lower a write into a structured array inside a `prange` body: `@njit(parallel=True)` with `out[i]["a"] = i` raises `NotImplementedError` from `parfors/parfor.py`. Plain 1-D array writes inside prange work. The engine's telemetry is structured arrays written from inside the game loop, so Task 14's `prange` block runner is not reachable without redesigning the telemetry layout to per-column 1-D arrays assembled serially afterwards. A stale Numba `cache=True` artefact made this look like a silent 1.00x speedup rather than a compile failure -- check `nopython_signatures` before believing a benchmark.
9. **D-009** (was 21) Level-1 rows carried neither `pairing_index` nor `first_attacker_regime`, so a dataset holding several regimes could not be read by regime at all. Both regimes sat in one directory with nothing to tell them apart. Schema version 2 adds them; the regime is stamped by the runner because `njit` cannot write a string into a row.
10. **D-010** (was 22) Telemetry levels used to NEST: levels 2 and 3 were written under `games/`, so `read_parquet(out_dir / "games")` returned 1,061 rows where 48 games existed. Levels must be siblings, and `analysis/schema.sql` globs each level's own directory.
11. **D-011** (was 23) `write_manifest(out_dir)` overwrote the run's `manifest.json` with the dataset inventory, which has no `run_id` -- the reproducibility contract destroyed by the call meant to describe the data. The two documents need separate paths.
12. **D-012** (was 24) A process pool over blocks must be measured from a real file, not a heredoc: `spawn`/`forkserver` re-import `__main__` from its path, so a piped script makes the pool fail with BrokenProcessPool and looks like a pool bug.
13. **D-013** (was 25) FIXED. `write_parquet(ensure_empty=True)` writes a zero-row file carrying the level's schema, so a run with `record_rounds=False` no longer breaks every view in `analysis/schema.sql`. Pinned by `test_a_dataset_without_rounds_or_moves_still_loads_in_every_view`.
14. **D-014** (was 26) `wilson_interval` existed in `durak/runner.py` and was also required in `analysis/stats.py` by the plan. Two copies of one formula drift silently, so the runner now imports the statistics module's version. Importing from a top-level `analysis` package inside `durak` is the one layering exception in the project and is stated where it is written.
15. **D-015** (was 27) Holm-Bonferroni's running maximum runs from the SMALLEST p-value upwards. Implemented the other way round it looks plausible and passes a naive fixture: it returns [1.0, 1.0, 1.0, 0.8] for [0.5, 0.6, 0.7, 0.8], where the largest raw p-value gets the smallest adjusted value. The monotonicity test caught it after the hand-worked fixture in the sibling test had been written to match the bug.
16. **D-016** (was 28) `winner` in the telemetry is a SEAT (0 or 1), not a strategy id. Three analysis queries were first written as `winner = strategy_p0`, which is true only for strategies numbered 0 or 1 -- `AUTO_ATTACK` is -- so every win rate came out 0.0 or 1.0 and looked like a real number. Centralised into `queries._participation`, which turns each game into one row per participant and resolves the seat there.
17. **D-017** (was 29) `analysis/schema.sql`'s version macros went stale when `SCHEMA_VERSION` moved to 2: every view returned zero rows, so the queries reported `None` and the reports would have shown empty figures. The macros are named constants for exactly this reason, and the comment at their definition now says so.
18. **D-018** (was 30) `mcnemar_exact` computed the tail as `sum(C(n,k)) / 2**n` and raised OverflowError once n passed about 1023. A 20,000-game cell has thousands of discordant pairs, so the exact test died on the very dataset it exists to judge. Now summed in log space with `lgamma`.
19. **D-019** (was 31) `price_of_information` measured each arm's rate against the WHOLE field, which mixes the information effect with how strong each arm's other opponents were: it read +0.012 on the 8-strategy pilot where the head-to-head reads +0.082. It is now a head-to-head metric over the cells where the two arms play each other.
20. **D-020** (was 32) `_paired_deltas` grouped by `game_index` alone. In an eight-strategy tournament the same index occurs in many cells, so unrelated games were merged and the bootstrap interval collapsed to (0.0, 0.0) -- a broken join that looked exactly like a vanishing effect. Now grouped within the head-to-head cells.
21. **D-021** (was 33) Serialisation rounded floats to six DECIMAL PLACES, which turned a p-value of 2.302e-07 into 0.0 and printed `0.000e+00` in the report's KPI tile -- the significance of the headline silently deleted. Rounding is now to six SIGNIFICANT digits. A test on the arithmetic alone cannot catch this: the number was correct in the query and wrong on the page.
22. **D-022** (was 34) A build that only renames an out path fails in a way that looks like a bug in the renderer. `build_report_one(aggregate_dir, out_path)` takes a FILE path; three tests passed a directory and the failure surfaced as NotADirectoryError.
23. **D-023** (was 35) A long-running collection writes its aggregates when it FINISHES, so an `analysis/` directory can be older than the code that produced it. The primary run was started before the significant-digits fix and wrote p = 0.0; the same data through `build_all` afterwards gives 1.95615e-57. The fix is in the query layer, so re-deriving the aggregates from the existing Parquet is enough -- no need to replay a million games.
24. **D-024** (was 36) `leaf.py` credited the cards picked up by a TAKE to the OPPONENT instead of the player. Since the evaluation reads `cards_opponent - cards_player`, handing the opponent cards RAISED the player's score, so taking beat every alternative and the search took 49.9% of its defensive actions, finishing with 10.5 cards against GREEDY's 0.42 and losing 100% of its games to a plain heuristic. Fixed; the take rate fell to 21.2% and the differential tests against the engine are EXACT again.
25. **D-025** (was 37) The Stage-12 transfer correction was masking bug 36 rather than being independent of it: it was derived from the same wrong attribution, so it cancelled the error instead of exposing it. Removing it -- rather than extending it -- is what restored exact engine agreement.
26. **D-026** (was 38) A take really is worth +1 on the count term, because the opponent now holds one more card to shed while the thrower has moved closer to empty. Any "taking must be penalised" rule is wrong; what the leaf cannot see is the cost that arrives later, when the same opponent attacks again with the larger hand. Depth 1 has no way to represent it, which is the strongest argument yet for the depth-2 change.
27. **D-027** (was 39) `benchmarks/bench_engine.py` measured CPU time per policy with no guard against running under xdist, where each worker is a separate process and the figures describe the worker rather than the work. The suite's default `addopts` excludes `-m perf`, so it only bit when the benchmark was run deliberately in parallel -- exactly when a plausible wrong throughput would be believed. Both perf tests now skip under `PYTEST_XDIST_WORKER`.
28. **D-028** (was 40) STAGE 06 item closed: `next_below` is annotated `np.uint64` and every call site (`opponent.py:172`, `policies.py:272,275`, `rules.py:429,990`) already passes a uint64. There is no uint64-at-the-boundary crossing outside `rng.py`. The suggested grep found nothing.
29. **D-029** (was 41) **RESOLVED 2026-10-09, `a939b18` — DATA DEFECT, and it invalidates every level-2 and level-3 number in the dataset.** `game_index` is CELL-LOCAL, not a game key. The 57-cell primary run has 1,140,000 games over only 20,000 distinct `(run_id, game_index)` pairs: every cell reuses indices 0..19999. The true level-1 key is `(run_id, pairing_index, game_index)`, which is unique across all 1,140,000 rows. But levels 2 and 3 carry only `(run_id, game_index)` and NO `pairing_index`, so `analysis/schema.sql`'s join of `rounds`/`moves` to `games` on `(run_id, game_index)` fans out by 57: 39,073,046 round rows become 2,227,163,622, and 4,717,176 move rows become 268,879,032. Any per-strategy round- or move-level aggregate is an average over 57 unrelated games, and no level-2 quantity can be attributed to a strategy at all. Verified by running a single-pairing tournament, where `game_index` is unique and the fan-out disappears -- so the defect is the missing `pairing_index`, not a bad key. The `round_phases` view is affected. Fixing it means stamping `pairing_index` onto the round and move schemas (a schema version bump) and re-deriving; until then the reports measure from level 1 only, which is unaffected because those columns live on the game row.
30. **D-030** (was 42) **RESOLVED 2026-10-09 — MISLEADING FIELD NAMES in `rules_and_dealing`.** `first_attacker_p0_wins` and `first_attacker_p1_wins` are computed as `COUNT(*) FILTER (WHERE winner = 0)` and `... winner = 1`, so they count SEAT wins, not wins by the first attacker. On the primary dataset they read 570,154 / 569,846, i.e. a clean 50/50, which reads as "the first attacker wins half its games". The dataset's actual first-attacker win rate is 0.47999 (547,194 of 1,140,000, `first_attacker = winner`) -- the first attacker LOSES about half again as often as it wins. Under the run's only regime, `RULE_DERIVED`, the first attacker is decided by the rules and is not seat 0, so the two numbers answer different questions and the field names assert the wrong one. Report 3 states the discrepancy on the page rather than silently repeating the count, but the names in `analysis/queries.py` should be changed to `seat0_wins`/`seat1_wins` and a real `first_attacker_wins` added.
31. **D-031** (was 43) **RESOLVED 2026-10-09 — a level-2 counter is misleading by construction.** `ROUND_DTYPE.n_attacks` is 1 in all 39,073,046 rows. This is not a bug in the counter: `round_attacks` increments only on `ATTACK` and throw-ins are counted separately in `n_throw_ins`, and a Durak round opens with exactly one attack. But the column name invites the reading "cards laid in this round", and a report built on it would understate round activity by the throw-in count. The rounds level also emits one extra record per game relative to `games.rounds` (39,073,046 rows against `sum(games.rounds)` = 37,933,046, a difference of exactly one per game), from the end-of-game flush writing `state.round_idx` where the in-game flush writes `state.round_idx - 1`. Harmless for totals; a per-game round count derived from level 2 is wrong by one.
32. **D-032** (was 44) **RESOLVED 2026-10-16 — no rule for what an unmeasured comparison looks like.** The plan's 36-vs-52 deck split and the `throwin_defense_ranks` sweep are both sensitivity checks, and the primary dataset has neither: only the 36-card deck was played and the sweep was never run. Emitting a zero for either would put a fabricated point on a chart beside real numbers with nothing to distinguish them. `deck_split` now emits `missing_decks` and `rule_variant_comparison` emits `available: false`, and the reports render prose in place of the missing series. The general rule -- a missing measurement is reported as missing, never as zero -- is worth stating in the spec, because it is the failure mode that produces a plausible wrong chart rather than an empty one.
33. **D-033** (was 45) **RETRACTED — the earlier claim on this file that the delta is U-shaped in "informational density" and crosses zero was an artifact, not a finding.** Informational density is `(voluntary takes + beaten cards) / actions`, both counts of actions TAKEN, so it is produced by the very policies being compared. Bucketing an outcome on it is conditioning on post-treatment variation. Direct test: within a single game the two arms' defensive rates differ by -0.0072 (95% CI [-0.0081, -0.0062]), so density is a function of the treatment and cannot serve as an exogenous bucket. On the endogenous bucket the delta looked U-shaped and reached -0.025 with an interval excluding zero; re-stratifying on the number of trumps in the OPENING DEAL -- fixed before any move is made -- the U disappears entirely and the delta is monotone and positive everywhere. Recorded because the artifact was committed here as a finding before it was checked, and because "information is worth *nothing* in some regimes" was close to being published.
34. **D-034** (was 46) **The real stratification: information is worth more when trumps are scarce.** Delta by trumps in the opening deal, over the 40,000 head-to-head games: 0 trumps +0.166 [+0.142, +0.191], 1 +0.120 [+0.111, +0.129], 2 +0.088 [+0.083, +0.093], 3 +0.080 [+0.075, +0.085], 4 +0.045 [+0.041, +0.050], 5+ +0.043 [+0.036, +0.051]. Monotone, every interval excludes zero, a 3.9x spread and no sign change. This is a legitimate pre-treatment stratification, so unlike the density bucket it may be reported as a fact about the game's structure. The MECHANISM is not established: the plausible reading is that with no trump hierarchy every card's identity matters, while abundant trumps make hands homogeneous and the information less discriminating -- but that has not been tested and no report may assert it.
35. **D-035** (was 47) **METHOD RULE worth stating in the spec, because I broke it twice in one session.** When comparing two
policies, the stratifying variable must be fixed before any move is made. `informational density`,
`rounds`, `actions` and `takes` are all counts of actions taken, so they are functions of the treatment;
bucketing the outcome on them selects differentially between arms and manufactures a curve, including a
spurious one that crosses zero. The test that catches it is cheap and should be routine: compare the two
arms on the stratifier *inside a single game*. If they differ, the stratifier is post-treatment. Pre-treatment
handles in this dataset are `initial_trumps_p0/p1`, `both_have_trumps`, `redeals` and `first_attacker`.
36. **D-036** (was 48) The determinism tests fail spuriously on a COLD Numba cache, and that is a fragility of the test harness rather than a property of the data. Both `test_worker_count_does_not_change_the_dataset` and `test_block_boundaries_do_not_change_the_dataset` spawn worker processes, and when every worker compiles a `cache=True` function at the same instant Numba races on the cache index and one process dies with `KeyError` inside `numba/core/caching.py`. Reproduced on 2026-10-07 by deleting `__pycache__` immediately before a full run; all four cases pass on a warm cache. The project's own instructions tell contributors to clear `__pycache__` before trusting a result, so the two habits actively collide. Either the workers should pre-warm the cache once in the parent before the pool is created, or `cache=True` should be dropped from the engine functions that workers compile.
37. **D-037** (was 49) RULE AUDIT against three independent external sources (ru.wikipedia "Дурак", treegame.ru, gambiter.ru, stavchess.ru, lenta.ru), 2026-10-07. Eight rules match the engine: six-card hands, trump taken as the SUIT of the revealed card, the trump card left in the draw pile and drawn last, beating by higher same suit or by trump, the undefeated trump ace (holds by construction, since the ace is highest in its own suit and a foreign suit does not beat a trump), refill with the attacker drawing first and the defender last, never discarding down, and redeal on six trumps in one hand. ONE discrepancy: the sources name the NEXT card of the draw pile as the reveal, the engine takes `draw_pile[-1]`, the last. Both readings are in circulation ("следующая (или последняя)") and a uniform shuffle makes them statistically identical, so no result depends on it -- but it was previously justified only by internal reasoning and is now externally sourced.
38. **D-038** (was 50) TWO RULES THE ENGINE LACKS, both real ambiguities rather than conventions. (a) Several sources cap the FIRST defence round at five cards ("первый отбой 5 карт"), while the engine applies a flat `THROWIN_CAP = 6` in every round. (b) mohs.ru permits throwing in more cards than the defender holds once the draw pile is empty; the engine's cap is unconditional, which changes exactly the endgame where 24.6% of games end with the loser still holding 32-35 cards. Neither has been implemented or measured.
39. **D-039** (was 51) **DEPTH 2 VERDICT: it fixed the pathology and did not close the gap.** Take rate 0.214 -> 0.125/0.133, the search's final hand 10.15/0.00 -> 4.88/1.23, and the win rate against `AUTO_DEFEND` 0.008 -> 0.196. The hypothesis it tested was right: depth 1 could not see the deferred cost of a take, and depth 2 can. Cost is +12% wall clock (35.9s -> 40.3s per 1000 games). BUT against `GREEDY` the search still wins 0.004-0.009, essentially unchanged from 0.005-0.008 at depth 1, and against `RANDOM` it wins 0.276 -- losing to a random player three games in four. So the remaining weakness is not structural but qualitative: this policy class is simply weaker than a plain heuristic, and the depth hypothesis was only part of the problem. The weight vector remains the untested suspect and is now the next thing to try.
40. **D-040** (was 52) **UNEXPLAINED, needs an answer before the next run: the search's marginal win rate contradicts its head-to-head rate against `RANDOM`.** In the primary dataset `SEARCH_INFORMED` has a marginal rate of 0.5128 against a `RANDOM` marginal of 0.3964, which reads as the search beating random. Measured head to head at depth 2, the informed search wins 0.276 against `RANDOM`. Both cannot be a fair summary of the same matchup. The most likely cause is that the marginal rate inherited the seat-versus-strategy confusion documented elsewhere in this file, but that is a hypothesis and must be checked rather than assumed -- and if the marginal rate is wrong, every field-wide number in the reports is wrong with it.
41. **D-041** (was 52) **THE PUBLISHED HEADLINE +0.0799 IS WITHDRAWN. It is not reproducible with the current code, and the reason is that the dataset predates both the leaf fix and depth 2.** Measured with ONE harness, so the three numbers are comparable with each other:
      old dataset (pre-leaf-fix, depth 1), 40,000 games via `queries._paired_deltas`   +0.0799  CI [+0.0702, +0.0894]
      current code, depth 1,                   20,000 games, same harness                +0.0176  CI [+0.0078, +0.0274]
      current code, depth 2,                   20,000 games, same harness                -0.0527  CI [-0.0625, -0.0429]
    The control run is what established this: replaying depth 1 through a fresh harness produced +0.0176, not +0.0799, and only then was it clear that the published figure describes code that no longer exists. The direction of travel is the finding: **every improvement made to the search so far has reduced the measured information effect**, from +0.080 to +0.018 with the leaf fix and on to -0.053 with depth 2. Two readings remain open and the data does not yet choose between them: (a) depth makes perfect knowledge genuinely less useful, because a rational player already does nearly the same thing; (b) at depth 1 the effect was largely an artifact of a weak evaluation, and a competent player converts knowledge into play differently. Reading (b) predicts the depth curve is non-monotone, falling then recovering, and it is testable at depths 3 and 4. Until that is measured, NO number may be published as the price of information, including +0.0799.
42. **D-042** (was 53) The depth-2 leaf's earlier before/after figures came from a harness that passed `InfoMode.NONE` to both arms, so `SEARCH_INFORMED` and `SEARCH_UNIFORM` rows were the same policy measured twice, and it reported `games: 1500` beside `trials_a: 1000`. Its win rates are void. Its action-mix and hand-size figures were never independently reproduced -- the level-3 write returned empty in the confirmation run, because `play_block` only records moves for SAMPLED games -- so the reported take-rate drop from 0.214 to 0.125 is UNVERIFIED. It is plausible and consistent with the hand sizes, but it is not a measurement.
43. **D-043** (was 54) `prange` OVER THE PARTICLE LOOP WORKS, and the limitation that blocked it in the engine does NOT apply here. Probed on 2026-10-07: numba accepts the jitclass `GameState` being read inside a `prange` region, lowers both the float and the int reduction, and accepts per-particle scratch read from a 2-D buffer row. The engine's block was blocked by structured-array writes; the particle array is a plain 2-D int, which is why it passes. Item 4a of `docs/PLAN.md` is therefore feasible.
44. **D-044** (was 55) **BUT the speedup is 1.65x, not the order of magnitude `docs/PLAN.md` claimed. The plan was wrong and is corrected there.** Measured 0.163 ms -> 0.099 ms per call on 12 threads. The reason is granularity, not feasibility: one particle's work is about 1.6 microseconds, so the cost of ENTERING a parallel region dominates, and the region is currently entered once per candidate action, about 5.5 times per decision. The fix is structural: enter the region ONCE per decision by parallelising over particles for all candidate actions together, writing per-particle partial sums into a `(k, n_actions)` array and reducing after the loop. That removes 4.5 of the 5.5 entries and is the difference between 1.65x and something closer to the thread count.
45. **D-045** (was 56) **`prange` BREAKS BIT-REPRODUCIBILITY, and this must be resolved before it is adopted.** Serial and parallel evaluation of the same position agreed to 2.0e-14, not exactly. A parallel reduction sums in a different order. With a five-term weighted evaluation, a 1e-14 difference is enough to flip an argmax tie and change the chosen action, which would make the dataset depend on the thread count and break the project's strongest reproducibility guarantee. Three options: sum the partials in a fixed index order after the region (deterministic but adds a serial pass); keep both paths and require the dataset to record which one produced it; or use a fixed-size accumulator per thread and reduce in thread-index order. Whichever is chosen, a test must assert that the same position yields the same action under 1 thread and under N, or the guarantee is gone silently.
46. **D-046** (was 57) **DEPTH IS A PARAMETER, NOT A CODE PATH — the decisive gate passed on 2026-10-07.** The two existing leaves are the same body with their plies written out, so a single loop that alternates `player, opponent, player, ...` reproduces both: 360/360 two-ply comparisons and 272/272 three-ply comparisons came out EXACTLY equal, not approximately equal, which is the bar — one ULP of difference would mean the refactor silently changed the model. Semantics that had to be carried into the loop, all taken from the written bodies rather than invented: a ply that empties a hand ends the game immediately and skips the rest; a ply that ends the round stops the sequence; the refill happens once at the end and only if the round ended; `moved_p` and `moved_o` accumulate per ACTOR, not per ply parity.
47. **D-047** (was 58) What the refactor therefore needs, beyond the leaf loop: the two ply enumerations are also hard-coded to a fixed ply count (`second_plies` after one ply, `third_plies` after two) and must become ONE function parameterised by the ply count, or the search still cannot recurse. The search itself becomes a two-function mutual recursion — an "opponent node" that averages over replies and an "own node" that maximises over the acting player's moves — with the leaf as the `depth_left == 0` case. Depth then arrives from the run configuration and is written into the manifest, and MUST appear next to every published number, because depth 4 against depth 1 compares two different policies.
48. **D-048** (was 59) **DEPTH IS A PARAMETER IN THE LEAF -- DONE AND VERIFIED.** `leaf_profile_after_n(state, player, nplies, ...)` plays any ply count in a loop, and `plies_after(state, player, nplies, ...)` enumerates whoever moves next, replacing `leaf_profile_after`/`leaf_profile_after_ply3`/`second_plies`/`third_plies`, which are now thin named wrappers over them. `plies_after` covers a case neither written-out enumerator had: after a refill the table is empty and the attacker opens with any card, reachable at ply five, so a generalisation that omitted it would pass every depth-1 and depth-2 test and be blind at depth 4. Full suite green, including every determinism test.
49. **D-049** (was 60) **RESOLVED — the constraint was honoured, not lifted. The search side must NOT be recursive. Numba compiles a recursive `@njit` function in the pytest process and then kills every spawned worker.** `_line_value` called itself for the mutual recursion and every process-pool test failed with `BrokenProcessPool`, while the same tests pass in-process and at HEAD. Three things were ruled out by measurement, not by reasoning: it is not the xdist workers (`-n0` still failed), it is not a cold Numba cache (a single-process warm-up did not help, and warming only covers one compilation signature anyway), and it is not the runtime recursion (`SEARCH_DEPTH = 1` failed identically to depth 2). So the failure is in COMPILING the recursive function inside a `spawn` child. The depth parameter must therefore be realised as a BOUNDED LOOP over an explicit stack of plies, with the "own node maximises, opponent node averages" distinction carried by ply parity rather than by which function is executing. That is the next piece of work and it is not started.
50. **D-050** (was 61) DEPTH-4 COVERAGE WRITTEN, and it paid for itself immediately by finding a real bug. `tests/test_depth_plies.py` now checks the four-ply leaf against `rules.apply_action` applied four times, and `plies_after` at three plies. Two findings, and the second is the one that matters:
  (a) the draft shape ATTACK, BEAT, STOP, ATTACK was WRONG. A line is ONE ROUND: a ply that ends the round or empties a hand ends the LINE, and the leaf stops there. That is the model, not a shortcut, and it is why the written-out depth-2 body could `break` and still match the engine. An attempted change that made the leaf cross the round boundary was WRITTEN AND REVERTED -- the engine disagrees with continuing, at 1.3 against 0.7 on the pinned stop test. The correct depth-4 shape is ATTACK, BEAT, THROW, BEAT, all inside one round.
  (b) the real bug: the leaf's loop `break`s on a round end, which is fine at depths 1 to 3 because the round-ending ply is always the last one there, but it silently dropped any later ply. Found by differential assertion, and the arithmetic identified it exactly -- the engine disagreed by 1.0 on the card-count term and 0.3 on the role term, i.e. one unplayed card and a stale attacker.
51. **D-051** (was 62) THE ITERATIVE SEARCH IS VERIFIED AGAINST THE MODEL, not just against the suite. Depth-2 information effect after the refactor: -0.0618, 95% CI [-0.0716, -0.0520], against -0.0527 [-0.0625, -0.0429] before it. The intervals overlap and the conclusion is unchanged -- the effect is negative at depth 2 either way -- but note honestly that the two runs played the SAME games, so they are not independent samples and the overlap does not establish equivalence. A strictly identical number was not obtained, which means the policy is not bit-identical to the recursion it replaced. The most likely cause is the shared enumeration path now used by both leaves, but that is a hypothesis: it is not established, and it is small enough that it does not change any conclusion.
52. **D-052** (was 63) **NUMBA'S DISK CACHE DOES NOT INVALIDATE WHEN A MODULE GLOBAL CHANGES VALUE, so changing a constant silently runs the OLD compiled policy.** Measured 2026-10-07: with `SEARCH_DEPTH` reassigned per depth and `__pycache__` left alone, depths 1, 2, 3 and 4 returned IDENTICAL results (delta -0.0125 four times) -- a perfectly flat curve, which reads as a real finding. Clearing `durak/__pycache__` and `durak/strategies/__pycache__` before each depth gave -0.0125 at depth 1 and -0.0525 at depth 3, so the depth was being applied only in the second case. Two consequences: (a) `SEARCH_DEPTH` is now read from `DURAK_SEARCH_DEPTH` at import, because `@njit` freezes globals at compile time and a process that compiled at depth 2 keeps depth 2 whatever the variable is reassigned to; (b) every earlier measurement that changed a global without clearing the cache is suspect and should be re-run. This is the third distinct way stale compilation has silently produced a confident wrong answer here, after a cold-cache pool race and a cache-masked benchmark. The rule is now: clear the cache before any run whose result you intend to trust, AND treat "identical numbers across a parameter sweep" as evidence of a broken sweep until proven otherwise.
53. **D-053** (was 64) The depth-curve harness itself had the seat/arm error this project has now hit three times: the info modes were passed as a fixed pair to both seat orders, so the mirror game handed the UNIFORM arm the truth and the two directions cancelled to a flat +0.0000. Info modes must follow the ARM, not the seat. A flat zero across a paired comparison is a harness cancelling itself, not a null result.
54. **D-054** (was 65) **THE DRAW PILE IS NOT HIDDEN INFORMATION IN THIS ENGINE, so "the value of perfect knowledge of the deck order" is exactly zero here BY CONSTRUCTION rather than by measurement.** Measured 2026-10-08 while building the oracle (PLAN item 6), whose brief was "the opponent's hand exactly AND the order of the deck". `GameState.deck` is a public array of the remaining cards in draw order, every policy is handed the state, and `leaf._prepare` copies that array verbatim into the leaf's working copy, so `_refill_one` inside the leaf draws the TRUE next cards. Verified over 720 positions from real games (`deck_len` 2 to 24, never empty) and by a discriminating differential test rather than an inspection: `tests/test_oracle.py::test_the_leaf_draws_the_real_deck_order` builds two states differing ONLY in the order of their draw pile and requires the leaf to score them differently, with a control that scoring is unchanged when the pile is rebuilt from itself. Consequence: `SEARCH_UNIFORM` already knows the order of the deck, an oracle that "adds" it would be byte-identical to `SEARCH_INFORMED`, and no experiment here can measure a price for deck-order knowledge. It is zero by construction. If a future study wants that price, the draw pile must first be hidden from policies, which is a change to what `GameState` exposes and not a change to any strategy.
55. **D-055** (was 66) **THE OPPONENT'S HAND IS ALSO NOT HIDDEN INFORMATION, and this one bears on the headline rather than on the oracle.** Cards are conserved (0 anomalies in 1.14M games) and everything except the opponent's hand is visible, so `complement(own hand, table, discard, deck)` IS the opponent's hand: verified in 720/720 positions from real games. `opponent._unseen_into` subtracts the observer's own hand, the table and the discard -- NOT the draw pile -- so its candidate set is `hand_size(opponent) + deck_len` cards, i.e. 30 at the opening, of which 24 are sitting face up in the draw pile. `SEARCH_UNIFORM` draws a size-6 subset of that 30 and calls it inference; `SEARCH_INFORMED` is handed the answer. The project's own docstring states the intended model ("the observer knows their own hand, every card on the table, and the discard pile"), so the docstring and the engine disagree about what is observable. This is not fixed here: correcting the prior would move `SEARCH_UNIFORM` underneath an experiment currently running against it, and it would collapse the measured delta to exactly zero, because a correctly-specified uninformed arm would compute the same set difference the informed arm is handed. **The headline number is therefore a comparison between the exact answer and a random guess drawn from a set that includes 24 publicly visible cards, and it cannot be described as the value of epistemic knowledge about an opponent until the engine either hides the draw pile or the uninformed arm is given the prior the visibility actually permits.** Highest-priority item on this list.
56. **D-056** (was 67) **THE ORACLE DOES NOT EXIST AS A STRONGER PLAYER, AND THE VALUE OF PERFECT KNOWLEDGE OF THE OPPONENT'S HAND IS NEGATIVE AT DEPTH 4 TOO: -0.0707, 95% CI [-0.0806, -0.0609].** Measured 2026-10-08, `ORACLE_DEPTH=4` against `SEARCH_DEPTH=2`, 36-card deck, `RULE_DERIVED`, 20,000 games per direction, both seat orders, 0 capped games in any cell, winner resolved through the seat the arm occupied, worker-count invariance checked before the long runs, private `NUMBA_CACHE_DIR`, and the depth proven to reach the policy in-process:
      ORACLE vs GREEDY            0.0076  [0.0068, 0.0085]
      ORACLE vs CONSERVATIVE      0.2501  [0.2459, 0.2544]
      ORACLE vs AUTO_DEFEND       0.1976  [0.1938, 0.2016]
      ORACLE vs RANDOM            0.2860  [0.2816, 0.2904]
      ORACLE vs SEARCH_INFORMED   0.4848  [0.4799, 0.4897]   DELTA -0.0304
      ORACLE vs SEARCH_UNIFORM    0.4582  [0.4533, 0.4631]   DELTA -0.0836
      ORACLE vs ORACLE_UNIFORM    0.4646  [0.4597, 0.4695]   DELTA -0.0707
      SEARCH_INFORMED vs GREEDY   0.0057  [0.0050, 0.0065]
      SEARCH_UNIFORM  vs GREEDY   0.0052  [0.0045, 0.0059]
      ORACLE_UNIFORM  vs GREEDY   0.0070  [0.0063, 0.0079]
    Three readings, none of them flattering to the plan's expectation that the oracle would be strong. (a) Depth 4 over one exact particle is WORSE than depth 2 over the same hand (-0.0304), so a deeper search over a static leaf commits harder to a leaf that is wrong further from the horizon. (b) 100 sampled hypotheses at depth 2 beat one exact hypothesis at depth 4 (-0.0836), so averaging over a belief set does work an exact belief does not substitute for. (c) **At matched depth and matched class, the belief is the ONLY difference, and perfect knowledge of the opponent's hand is worth -0.0707** -- against -0.0527 to -0.0618 at depth 2, so the sign is stable across depths and the magnitude is if anything larger where the player is more competent. (a) and (b) are candidate mechanisms for each other and neither is established. What the three together establish, and what matters for the headline, is that **there is no ceiling above the existing arms**: against GREEDY the whole class -- depth 2 or depth 4, informed or uninformed -- sits at 0.005-0.008. A headline of about +0.08 (the withdrawn figure) or -0.05 (depth 2) therefore cannot be described as "a fraction of the attainable", because there is nothing above it to be a fraction of and the ratio is undefined rather than small. Item 5 of the plan (the weight sweep) is the only remaining route to a class where the question has a non-degenerate answer, and item 66 above has to be resolved before any of it can be reported as a statement about information.
57. **D-057** (was 68) **A SHARED NUMBA CACHE DIRECTORY MAKES TWO CONCURRENT EXPERIMENTS SILENTLY PLAY EACH OTHER'S DEPTH -- worse than the `rm -rf __pycache__` remedy, because it cannot be noticed from inside the process.** Measured 2026-10-08: a level-1 outcome fingerprint of the search arms, taken with `DURAK_SEARCH_DEPTH=2` and `SEARCH_DEPTH` correctly reporting 2, reproduced the DEPTH-1 fingerprint exactly, because a depth-curve experiment running concurrently had written the cache first. The re-run with `NUMBA_CACHE_DIR` pointed at a private directory reproduced depth 1 at depth 1 and depth 2 at depth 2, which both confirmed the story and proved the poisoning was the cache and not the code. Note what makes this dangerous: the process printed the right `SEARCH_DEPTH`, so an assertion that the *variable* is correct passes while the *compiled code* is from another run. The rule is now `NUMBA_CACHE_DIR` per experiment -- strictly better than clearing `__pycache__`, since it needs no coordination with a concurrent run and cannot be undone by someone else's `rm -rf`. `_oracle_ceiling.py` refuses to start without one.
58. **D-058** (was 69) **A "does the depth reach the policy?" check built by comparing chosen ACTIONS is not sharp enough, and reported a bug that was not there.** The natural check -- count positions where the oracle and the arms choose different actions -- found zero differences over ten real positions and aborted the run with "the oracle is not searching deeper". False alarm: at depths 2 and 4 those ten positions simply happen to have the same argmax. The sharp check is byte-level: play `ORACLE` and `SEARCH_INFORMED` against the same opponent with the same seeds and require different outcome bytes, which is exactly what a cache collision destroys and what a genuinely deeper search cannot. Two rules from this: a discriminating test must be able to fail for the reason it claims (the action-comparison one cannot), and "the arms agree on every sampled position" is a statement about the sample, not about the model.
59. **D-059** (was 70) **Registering a strategy is not additive, and `pairing_grid`/`RunManifest` reject an unregistered id, so "add a strategy" necessarily touches `strategies/base.py`, `strategies/registry.py`, `strategies/__init__.py` and `engine.choose_action`.** Recorded because it is a structural coupling worth knowing before the next strategy is added while an experiment is running: the four edits are the minimum, and an unregistered id is unusable in a tournament even though `play_block` will accept it. Inertness can be PROVEN rather than argued: a level-1 outcome fingerprint over the pre-existing strategies is unchanged by the registration (identical SHA-256 with the edits stashed and un-stashed, at depth 1 and at depth 2). That is the check to run whenever a strategy is added to a repository with a concurrent experiment; it takes two minutes and it settles the question instead of leaving it to an argument about whether an added branch can change a number.
60. **D-060** (was 65) **THE "loser holds 30+ cards" spike is `AUTO_ATTACK`, not an engine bug -- but it contaminates every descriptive statistic that pools it.** Measured 2026-10-07, 1500 games per matchup, level 1 only:

    | matchup                  | mean loser hand | share >=30 | beats by loser |
    |--------------------------|-----------------|------------|----------------|
    | AUTO_ATTACK vs GREEDY    | 34.00           | 100.0%     | 0.00           |
    | AUTO_ATTACK vs AUTO_DEFEND| 34.00           | 100.0%     | 0.00           |
    | GREEDY vs AUTO_DEFEND    | 6.06            | 0.0%       | 10.12          |
    | GREEDY vs CONSERVATIVE   | 9.15            | 0.0%       | 8.92           |
    | RANDOM vs GREEDY         | 11.56           | 0.0%       | 8.92           |

    `AUTO_ATTACK` never defends: it attacks one card, the opponent beats it, the roles swap, the opponent attacks, and `AUTO_ATTACK` takes. So it never beats anything (0.00, exactly), it accumulates, and it loses 99.99% of its games with 34 cards in hand. Every other matchup has a mean between 6 and 12 and no game above 30. The rule engine is fine.

    The CONSEQUENCE is the defect: the dataset's 24.6% of games ending with the loser on 32-35 cards, the "loser's median hand 13" KPI, and the binned loser-hand chart are all produced by this one degenerate baseline. Descriptive statistics that pool a null opponent describe the null opponent. Fix: either exclude degenerate strategies from pooled descriptive statistics or report them separately and label them, and never let a KPI tile or a chart be dominated by them.
61. **D-061** (was 66) THE DECK IS NOT HIDDEN FROM THE SEARCH, and the leaf reads the actual next card. `leaf._refill_one` takes `deck[0]` and shifts the array, so the leaf simulates knowing the exact draw order. A real observer knows only the pile's SIZE. The leak is SYMMETRIC -- both arms see future draws -- so it does not bias the information delta directly, but it makes the game unreal, and it contradicts the prior: `opponent._unseen_into` treats the draw pile as unknown (it excludes only the observer's hand, the table and the discard), which is right for a real game and wrong for one where the pile is public.
62. **D-062** (was 67) CONSEQUENCE: in the current implementation the opponent's hand is NOT hidden information at all. With the deck public, the complement of the visible cards is exactly the opponent's hand, so "perfect knowledge of the hand" is derivable rather than learned. Either the deck must be made genuinely hidden -- which is what makes the particle filter's work real and the question answerable -- or the answer is zero by construction. The oracle subagent predicted that correcting the prior collapses the delta to exactly zero, and its reasoning matches this independently.
63. **D-063** (was 68) STEP 1 AUDIT, run on the 57,000-game pilot (2026-10-08). Six sweeps, because all six known instrument defects were found by a sweep and not by a test. Results: card conservation 0 mismatches across all eight strategies; anomalies 0 for every strategy individually, not only in aggregate; rounds per game mean 18.0-28.6 with p95 at most 38 and max 67; undecided games 0; round cap never hit. The instrument is sound on these axes.
64. **D-064** (was 69) The degenerate-baseline contamination is now QUANTIFIED, and it is exactly one pairing. Pooled over all eight strategies the loser ends on 34+ cards in 24.6% of games, with mean loser hand 14.28 and median 9. **Excluding `AUTO_ATTACK` those become 0.0%, 7.86 and 7.** Only two strategies ever appear as a 30+ loser and only ever against each other: `AUTO_ATTACK` 7002 games and `AUTO_DEFEND` 7003, each exactly half of its appearances. So the spike the report 3 chart is built on is the `AUTO_ATTACK` pairing, not a property of the game. Every pooled descriptive statistic in every report must exclude that pairing or label it.

65. **D-065** (was 70) **RESOLVED: `AUTO_ATTACK` stays in the test set and leaves the tournament field.** Its own docstring calls it "a throwaway driver: it generates games for the engine and the invariant tests before the real policies exist", and it is worthless as a strategy: it never throws in, never beats, and always takes, so it CANNOT win a game in which anybody defends. Measured 100.0% losses with a mean loser hand of 34.00 and 0.00 beats. Kept because its triviality is the point -- an anomaly in one of its games points at the engine rather than at a policy -- and removed from tournaments and from every pooled descriptive statistic, where it contributed 24.6% of games and tripled the mean loser hand.
66. **D-066** (was 71) **MEMORY HORIZON IMPLEMENTED, and its regression gate passed from both sides.** `DURAK_MEMORY_PLY` bounds how many discarded cards a model accounts for; older ones return to the opponent's candidate set and the filter must then place them, which is the uncertainty being modelled. Fingerprint over a 4,200-game level-1 dataset, SHA-256 of the full CSV: the code BEFORE the change gives `4b8a038c244c5fa5`; the code AFTER it with the default horizon gives `4b8a038c244c5fa5` — bit identical, so the default provably reduces to the old behaviour; and the same code at `DURAK_MEMORY_PLY=6` gives `b52a4d42e88a491b`, so the bound actually binds. The middle row is the one that matters: a parameter that changes every belief in the project is only shippable if it demonstrably reduces to the previous behaviour at its default.
67. **D-067** (was 72) `EVAL_WEIGHTS` is now read from `DURAK_EVAL_WEIGHTS` (comma-separated, five terms, same order) instead of being a module constant, for the same reason: `@njit` freezes globals at compile time, so a twelve-variant sweep over a constant would have measured the same policy twelve times. Gate passed on 30 positions rather than one: card count x5 changes the chosen action in 9 of 30, high cards x4 in 13 of 30, pure card count in 21 of 30. A single position gave the same action under all three and would have hidden the substitution entirely.
68. **D-068** (was 73) **`pairing_index` IS NOW ON LEVELS 2 AND 3; the join gate passes.** Level-2 rows and the moves schema carry it, `SCHEMA_VERSION` is 3, and the SQL macro `current_schema_version()` was updated with it -- the drift that the version filter depends on, and which has silently produced empty reports twice before. Gate evidence, on a 350-game tournament: 7,252 level-2 rows belong to exactly **350 distinct games**, so every round row now identifies its game uniquely; and **50 `game_index` values still collide across cells**, which is the defect itself made visible rather than asserted. Joining on `(run_id, game_index)` alone still fans out; joining on the new key does not. Phase analysis is unblocked for the first time.
69. **D-069** (was 74) SIX FIXES CLOSED, three of which had to precede any measurement rather than follow it. (1) `ROUND_DTYPE.n_attacks` renamed `n_attack_openings`: it counted ATTACK actions only, so a Durak round -- which opens with exactly one attack -- read 1 in every row of every dataset, and the name invited "cards laid this round". (2) The end-of-game round flush wrote `state.round_idx` where the in-game flush wrote `state.round_idx - 1`, so levels emitted one extra record per game (39,073,046 rows against 37,933,046 rounds); any per-game round count taken from level 2 was out by one. (3) `AUTO_ATTACK` is now REFUSED by `RunManifest.__post_init__`, in code rather than by convention, because it contributed 24.6% of games and nearly tripled the mean loser's final hand. It stays registered: the invariant suites call `play_block` directly and need a driver whose anomalies point at the engine. (4) The cold-Numba-cache pool race is fixed by warming the cache in the parent under a lock file before the pool is created, which cost two runs in one session; verified by a pilot on a deliberately cold cache that then succeeded first try. (5) `opponent.distinct_hypotheses` exists, the companion every quoted interval was missing: particle depletion makes a posterior spread not a standard error, and the count is what makes the spread interpretable. (6) Report 1 now states ABOVE the charts that the delta is a measurement at one depth, one weight vector, one rule reading and one trump distribution, and records that +0.0799 was withdrawn and why.
70. **D-070** (was 75) RESOLVED 2026-10-09, `1d9a0bf` and the follow-up. Originally deferred with this text: `distinct_hypotheses` is computed and tested but NOT yet recorded as a telemetry column, so a run still does not emit it and the intervals in existing datasets are still uncalibrated. Wiring it needs a level-1 field, an engine write and a schema version -- the same shape of change as `pairing_index`, and it must not be done while a measurement is in flight.
71. **D-071** (was 76) **Item 75 is CLOSED, and it was WRONG twice before it was right.** `distinct_hypotheses` is now recorded: level 1 carries `distinct_hypotheses_sum` and `search_decisions` from schema version 4, so their ratio is the effective hypotheses per decision. Two corrections are owed, because the wrong version was written down first. (a) The stated CONSEQUENCE was false. "The intervals in existing datasets are uncalibrated" is wrong: every interval the reports quote is a paired bootstrap or a McNemar test over game OUTCOMES, and no property of the search's internal belief can bias a resampling interval over who won. I had conflated the search's internal uncertainty with the estimator's sampling uncertainty. (b) The stated MECHANISM was also wrong, in a way worth recording because the right story is counter-intuitive. Accumulated particle depletion is real for `update_particles` -- roughly 480 distinct hypotheses under 20000 particles, measured -- but `policy_search` rebuilds the particle set from scratch on every call, so there is no carry-over to deplete. What the live search loses is single-draw collision plus the memory-bounded candidate set. MEASURED, 150 games of the uniform arm at the default horizon: **78.91 effective hypotheses per decision against a nominal 100**, range 61.13 to 89.93, and never below 50 in any game. The nominal budget overstates real resolution by about a fifth.
72. **D-072** (was 77) **A per-game MINIMUM of the distinct count was implemented, measured, and rejected.** It came out as exactly 1 in 100 games out of 100. Not a defect: when the opponent holds one card and every other card is accounted for, there is genuinely one admissible hand, the hundred draws coincide by construction, and the search is certain for the right reason. A per-game minimum is therefore dominated by the one decision where certainty is correct and reports nothing about the rest of the game. Recorded rather than deleted because the trap is reusable: an extremum over a trajectory is the wrong summary when one end of the trajectory is correct by construction. A sum and a count survive it, because their ratio is a mean. Zero is the sentinel and is unambiguous only because there are two columns -- zero decisions means no particle strategy played, whereas decisions counted with a zero sum would mean total collapse.
73. **D-073** (was 78) **UNFIXED, and it is a design question rather than a bug: `update_particles` and `_filter_particles` are dead code in the live path.** Nothing in `durak/` or `tests/` calls them; the search redraws from the prior every decision. That is a defensible design -- the fresh draw is exact with respect to the memory-bounded observation set and far simpler than carrying a set across decisions -- but it means a whole filter/reweight/resample machinery, and the measured depletion result that motivated it, is retained at zero cost to correctness and full cost to a reader trying to work out which belief representation the search actually uses. NOT deleted on my own initiative, because deletion is a functional change. It is a call for the user: either wire it in as an alternative arm worth measuring, or delete it with its stage report.
74. **D-074** (was 79) **PROCESS DEFECT, mine, recorded because the trap is general: my own additivity gate reported a false alarm on first run.** Fingerprints of every pre-existing level-1 column differed between the previous commit and the change, which looked exactly like the class of silent behaviour change this gate exists to catch. The cause was the gate, not the code: it hashed `schema_version`, which an additive schema change bumps on purpose. Excluding the version stamps made the fingerprints identical (`4e1036ae98955094`). Every fingerprint gate in this project must exclude version stamps, or a correct additive change will be reported as a behaviour change and a real one will be dismissed as a gate bug. Both sides stable across repeat runs were checked before the cause was looked for -- without that check the conclusion would have been luck.
75. **D-075** (was 80) **TRAP, already armed in schema version 4, and it will be walked into.** `distinct_hypotheses_sum / search_decisions` mixes two arms whose values are three orders of magnitude apart in meaning: the uniform arm averages about 79 distinct hypotheses per decision, and the informed arm records exactly 1 by construction, because its belief is the truth and there is nothing to sample. Pooled over a dataset without filtering by arm, the smoke run's mean came out at 39.04 -- a number that describes neither arm. Always filter by `strategy_p0`/`strategy_p1`, and read the ratio as "effective hypotheses per decision FOR THAT ARM".
76. **D-076** (was 81) WITHDRAWN, at the user's direction, as not worth measuring. The five-card first-defence rule variant (R14) is struck from the plan entirely. It would have needed a `RuleTunables` field and a branch in `_throwin_legal` AND in `leaf._throwin_legal_in` -- a second implementation that must agree with the first, where changing one without the other is a silent model divergence its own differential tests would not catch. That hazard is not incurred. R13 no longer depends on it. The divergence between the sources and the implementation still EXISTS and is still recorded in `PLAN.md` and `RESEARCH.md`; what is withdrawn is the measurement, not the fact.
77. **D-077** (was 82) **CORRECTION TO ITEM 82 ITSELF, and this one has a counter-example I produced myself.** I first wrote that editing a running bash script is safe inside an already-parsed loop, on the evidence of a three-iteration experiment in which iterations 2 and 3 printed the pre-edit text. That experiment could not have detected the effect: I edited the FIRST line of the loop body, which the shell had already parsed. The evidence was consistent with safety and proved nothing. An hour later the weight sweep produced the disproof -- `sweep.log` holds exactly one `RESULT` line, for the twelfth and final vector, and the committed script greps `^RESULT`, which cannot match an indented line. That line can only exist because the shell re-read the tail of the loop body from a version of the file that briefly contained a fixed pattern. So the true rule is narrower than either version I gave: bash reads a loop body INCREMENTALLY, and an edit is invisible only if the shell has already parsed past it. The tail of a running loop's body is exactly what has not been parsed yet. The proof is sharper than the missing log line: the sweep script exited with code 2 while all twelve of its vectors exited 0, because the trailing `echo` was re-read at a shifted offset and became a syntax error. No data was lost -- the per-variant transcripts are written by `timeout ... > file` and cannot be affected -- and the completion gate survived only because it had already been rebuilt to read those transcripts instead of a marker printed by the script. Consequence: never edit a running script at all, and treat "the experiment passed" as evidence only about the part of the file the experiment touched.
78. **D-078** (was 83) **A run that is silent is not a run that is stuck, and this cost a wrong conclusion.** The depth curve prints a line per depth only when that depth FINISHES, and the loop running now predates the `--line-buffered` fix, so roughly twenty minutes of correct computation look like a hang. The check that settles it in one second is CPU time rather than elapsed time: `ps -o times,pcpu` showed 531s of CPU at 531s elapsed and 550s at 551s, i.e. 99.9% of one core, which cannot be a deadlock. Elapsed time would have shown nothing. Measure progress by consumed CPU, never by wall clock alone.
79. **D-079** (was 84) **THE ORACLE DID NOT RUN AT ALL, for two reasons, and neither was a measurement.** (a) A stale call site: `expectimax` gained a `hypo_decks` parameter when the draw pile was hidden, and `_oracle_ceiling.py`'s depth-reach probe still called it with the old five-argument arity, so the weight vector arrived where the deck hypotheses were expected and Numba failed typing `leaf._prepare` on `float64.shape` -- deep inside a compiled function, from a harness line that had not executed since the signature changed. (b) A silent divergence the tests were hiding: `policy_oracle` and `policy_oracle_uniform` imported `EVAL_WEIGHTS`, so when the R3 sweep froze a different vector as the project's instrument, the published delta would have been measured with one vector and the ceiling claiming to bound it with another. `tests/test_oracle.py::test_the_oracle_is_the_shared_search_at_the_configured_depth` compared the oracle against the shared search using `EVAL_WEIGHTS` and passed precisely BECAUSE both used the incumbent -- the test encoded the same wrong assumption as the code it was checking. Fixed by deriving `ORACLE_WEIGHTS` FROM `search_policy.WEIGHTS` (so a ceiling can never bound a different instrument than the arms) and by giving the probe the oracle's own deck hypotheses. The lesson worth keeping: a harness call site that no test exercises is not verified code, and a test that duplicates the assumption of the code it checks is a test that cannot fail.
80. **D-080** (was 85) **`play_block` being serial cost roughly an order of magnitude.** `engine.py` records that `prange` "arrives in Task 14", so the only parallelism available is a process pool over blocks -- which `run_tournament` has and `_depth_curve.py` did not. The same engine and the same games therefore measured 339 games/s through the pilot and about 2 games/s at depth 4 through the curve, and the machine sat 89% idle while I read that as normal. The pool version is gated: one worker and eight must return identical win counts, because a block decomposition that shifted a single game would move the interval by a hair and produce a plausible, wrong curve.
81. **D-081** (was 86) **THE POOL REWRITE CHANGED THE GAMES, and its own gate was constructed so that it could not see it.** A game's seed derives from `(run_seed, pairing_index, game_index)`. The serial `head_to_head` made one `play_block` call with `pairing_index=0`; the pooled one cuts the same games into blocks with `pairing_index=700/701`. Same depth, same weights, same seed argument -- a different set of deals. The pool gate compares one worker against eight INSIDE the block decomposition, so it proves the decomposition is order-independent and says nothing about whether the decomposition matches the old call. Consequence: depths 1-3 of the re-measured curve shared deal set 0 and depth 4 did not, at the very point where the interval is widest. Detected by cross-check rather than by any test: the memory sweep's unbounded arm and the seed sweep's first seed both returned +0.0460 at depth 3 while the curve's depth 3 said +0.0590, and two independently written harnesses agreeing with each other against a third is a difference, not noise. Fix: re-measure all four depths on one harness. The general rule -- a performance rewrite that partitions work must prove it preserves the work's IDENTITY, not merely its order.
82. **D-082** (was 87) **`pgrep -f` ON A SCRIPT NAME DEADLOCKED THE QUEUE, and it matched the waiter itself.** A chain launched from a shell wrapper whose command line contains the wrapper's own heredoc has, in that command line, the literal text of every pattern in the script -- including the `pgrep -f "_run_block5.sh"` inside its own wait loop. So block6 waited for a process that could never exit, for 36 minutes, on a machine that was 7% busy. The pattern had worked four times before, which is exactly why it survived: a guard that always passes is not evidence until it fails once in the way you did not predict. Waiting is now by PID file and `kill -0`, which cannot match the waiter. General form: never identify a process by text that a launching command line may itself contain; identify it by a PID the process wrote down.
83. **D-083** (was 88) **A stale sentinel is worse than no sentinel.** `results/RUNS_COMPLETE.md` had been written while block6 was in fact stuck, because the watcher's own `ps | grep -cE "_run_(block1|block2|memory|weights)\.sh"` could not see a chain that had been added since. Fixed in both places: the watcher waits on PID files, and the sentinel is regenerated from scratch. The checker's chain detection is now a glob over `_run_*.sh` rather than a list, because a list omits whatever was added last -- and the omission shows up as a false "ALL RUNS COMPLETE".
84. **D-084** (was 89) **A guard's premise expired and the guard outlived it.** `test_the_reports_measure_from_level_one_only` banned any query mentioning `FROM rounds` or `FROM moves`, because those levels carried no `pairing_index` and a join to `games` fanned out 57-fold. Schema version 3 stamped `pairing_index` onto levels 2 and 3 and the join became exact -- 7,252 level-2 rows belong to exactly 350 distinct games -- so the ban now forbids correct work. It would have forbidden `phase_profile` outright, and that document's entire content is the statement that a per-phase delta is NOT admissible, which cannot be made without touching the level at all. Rewritten to the invariant that survives: any query reaching level 2 or 3 together with level 1 must join on `pairing_index`, and the ban is gone. A guard whose justification has been overtaken should be rewritten to its reason, not deleted and not left in place.
85. **D-085** (was 90) **R6 measured: the information effect does not vary with trump composition.** Stratified on the opening deal's total trumps, which is fixed before any card is played and therefore cannot be an effect of either arm. Nine buckets over 1,140,016 games; every bucket with usable volume sits between +0.0441 and +0.0793 with intervals that all contain roughly +0.06, so the curve is flat and H4 is NOT supported. The mechanism stays unattached: whether trumps matter through hand homogeneity or through the trump hierarchy is untested, and the document says so in its own `caution` field rather than leaving a reader to supply one.
86. **D-086** (was 91) **R8 measured, and its honest answer is a refusal plus the reason.** **SUPERSEDED by the Task 14 correction below: the denominator 2,280,032 was a per-seat double count. The v3 aggregate reads 49.3% of rounds late and 1,139,449 of 1,140,016 games ending there — still 99.95%, but per game.** The original entry: 50.5% of all rounds occur in the LATE phase with a mean of 0.9 cards left in the draw pile, and 2,278,820 of 2,280,032 games END there -- 99.95% of games are decided once the pile is empty. That also explains why the bounded-memory sweep moved the uniform arm so little: with an empty pile there is nothing left to remember for. But the per-phase DELTA is not reported and cannot be, because every phase variable is produced by the arms' own actions, so conditioning the delta on it selects on the treatment. That is the same error that made this project retract a curve once. The only admissible stratifier is the opening deal, and that is R6.
87. **D-087** (was 92) **A PIN THAT WAS SUPPOSED TO PREVENT A LEAK INSTEAD PRODUCED EMPTY DOCUMENTS.** `PRIMARY_DECK_SIZE = 36` exists so the 52-card deck cannot enter the headline, and it worked: building aggregates from the 52-card dataset wrote 17 documents whose `price_of_information` had `"deck_size": 36`, `"n": 0` and `delta: null`. Not a zero result -- an ABSENT one, in the shape least likely to be noticed. Fixed by `deck_scope()`, which temporarily repoints the pin, plus `_assert_deck_present()`, which raises with the deck sizes that are actually there.
88. **D-088** (was 93) **AND THE FIX ITSELF HAD THE SAME SHAPE OF BUG, which is the part worth keeping.** The first version wrapped only the presence CHECK in the scope; the queries ran after the `with` block exited and the pin was already restored. The gate PASSED and the documents were still empty. A passing test that guards something it does not guard is more dangerous than no test, because it is read as evidence. When a scoped resource has to cover a whole operation, the scope must wrap the operation, not its preconditions -- and the check that proves it is best run end to end against a real dataset, which is how this was found.
89. **D-089** (was 94) **A GATE THAT EXAMINED A DIFFERENT VECTOR THAN THE ONE BEING MEASURED, on every surface run.** `_weight_sweep.py`'s inertness gate iterated `VARIANTS`, the R3 ray-sweep's own twelve-point list. On R3 that set IS what is being measured, so the gate did its job. The surface sweep measures a different set, and all nine surface runs printed the identical warning about `deck_3x` -- an R3 vector, not the one under test. So the only check that could catch a no-op vector never looked at any of the nine, and all nine passed it. Fixed: the gate now parses `DURAK_EVAL_WEIGHTS` and compares THAT against the incumbent. Re-checked after the fix: `grid_deck_0.5` differs from the incumbent on 8 of 30 positions, so the surface point is legitimate. The reusable lesson: a gate parameterised by a list is only checking that list, and when the caller changes the thing being measured the gate keeps passing.
90. **D-090** (was 95) **SUPERSEDED by the model-defect correction: R4 measured at half scale found a CANDIDATE, and it is not yet a finding.** The finalists were then re-measured at one scale (10,000 games per opponent); the candidate `grid_deck_0.5` reached panel mean 0.7368 against the previous frozen `cards_3x` at 0.7271, and was adopted. The original entry: the surface's best point is `(3.0, 2.0, 0.5, 0.3, 0.5)` with panel mean 0.7032 against the frozen `(3.0, 2.0, 0.5, 0.3, 1.5)` at 0.6880 -- but the surface ran 3,000 games per opponent against the ray sweep's 10,000, so the surface rate carries roughly twice the interval width and the gap is about one and a half combined sigma. Declaring a better instrument from that would be picking a winner on noise. Both vectors must be re-measured at ONE scale before anything is frozen, and the choice of that scale is a decision rather than a detail.
91. **D-091** (was 96) **SUPERSEDED by the model-defect correction: R13 measured.** 86,000 games across both decks, zero anomalies, four Parquet files. It is the sensitivity grid, so it bounds how much the headline can move with the deck; the v2 per-deck headline read +0.0603 on 36 and +0.0562 on 52, replaced by engine v3 at +0.0748 and +0.0779.
97. **THE README QUOTED A MATRIX BACKWARDS, and the error inverted a published conclusion.** `pairwise_matchups` stores ONE row per unordered pair with both seat orders folded in, so `win_rate_a` is the rate of `strategy_a` — and `strategy_a` is not always the strategy the reader has in mind. I read the row for `RANDOM` vs `SEARCH_INFORMED` as "informed 0.274" when it is RANDOM's rate, i.e. informed 0.726. On that reading I concluded the informed arm's advantage existed ONLY against the uninformed arm and that it was slightly WORSE against four of five other opponents. The truth is the mirror: informed beats every opponent, by +0.001 against GREEDY up to +0.060 against the uninformed arm. Two independent things caught it: the marginal rates in `tournament_overview` put informed (0.6707) ABOVE uninformed (0.6495) overall, which the wrong reading made impossible; and building the figure made the impossible bars visible. This is the project's own seat-vs-strategy trap, in a new costume — the identifier is right, the ORIENTATION is the trap, and a ratio chart hides it because 1-0.726 and 0.726 look equally like "a number near 0.27 vs 0.73".
98. **A verification script compared two differently-formatted strings, so it could pass a wrong README and fail a right one.** The first version of `reports/verify_readme.py` asserted `f"{point:+.2f}" == "+6.03"`, which compares `+0.06` with `+6.03`. It reported the README as wrong on a claim that was right. A checker is a piece of evidence; an evidence item that disagrees with the truth about the truth is worse than none, because it is trusted. Both numbers are now formatted the same way on both sides.
99. **A per-game MINIMUM, a hard-coded deck pin, and a rewrite that dropped a public function all failed the same way: silently, and only against partial input.** The figures module promised "a figure whose input is incomplete disappears rather than taking the build down" and then raised `KeyError` on the partial fixture. The deck pin produced seventeen documents full of `null`. The figures rewrite deleted `build_figures`, which three tests and the report builder import. None of the three was found by reading the code; two were found by running against the deliberately incomplete fixture, which is the case that exists precisely to be awkward.
100. **THE REPORT PAGES PULLED CHART.JS FROM A CDN, AND THAT WAS BOTH A DEPENDENCY AND THE LOOK.** Every figure was a canvas drawn at view time by a library fetched from jsdelivr. A page that fetches a chart library is blank wherever the address fails -- a corporate proxy, a restricted preview, an email client, or five years from now -- and a canvas cannot be read by a screen reader, printed at the right size, or copied into a note. Replaced with inline SVG rendered from the same payload shape by one adapter, which means ten call sites and their tests did not have to be rewritten and the dependency disappeared in the only place it can be guaranteed to. `test_a_rendered_page_reaches_out_to_nothing` now asserts the property over the whole document rather than one known URL, so a dependency added later fails too.
101. **A CHART TYPE DROPPED ITSELF OFF THE PAGE, TAKING ITS CONCLUSION WITH IT.** The renderer supports bars and returned an empty string for the one `doughnut` spec, so that chart AND its title vanished -- and the title was the finding, not a caption. Two lessons: an unsupported input must degrade to something readable rather than to nothing, and a research figure must not be a pie, because the angle of a slice is the encoding the eye reads worst. The two-category comparison is now bars, and the same numbers and the same sentence are on the page.
102. **THE LABEL OF A SINGLE-SERIES CHART DISAPPEARED WITH THE LEGEND.** A chart's dataset label was only ever rendered inside a legend, and a legend only appears with two or more series, so a one-series chart lost its units: the number survived and the thing it counted did not. Now a single series prints its label as a subtitle. The same class of loss as the one above -- the drawing code carried meaning that only existed somewhere else -- and both were invisible until a test asserted on a string that had gone missing.
103. **THE FIXTURE WAS NOT IN THE SHAPE PRODUCTION EMITS.** `tests/test_reports.py::_document` built its chart as `{"labels": [...], "values": [...]}`, which Chart.js never accepted and the SVG renderer cannot read either. It passed because nothing read it. A fixture that does not match production is a test of the fixture; it was corrected to the real payload shape and the chart assertions became meaningful rather than vacuous.

## Decisions: browser stage (2026-12-06)

Choices made during Tasks 1-12 that shaped the delivered demo. They are recorded because reversing
them changes behaviour, not because they are open questions.

- **Prototype-first first screen.** Image generation was unavailable (billing), so the approved
  first screen is the rendered HTML/CSS prototype rather than a brand-kit or opening-target image.
  The play screenshot is a real capture; no generated illustration is claimed.
- **Test-only `roundCap` hook.** The capped-game branch is exercised through a test-only reduced
  cap; the default `MAX_ROUNDS` is untouched. Consequence: the capped path has a JS test but no
  reduced-cap Python replay.
- **Runtime-only deployment.** The Pages workflow publishes `site/index.html`, `site/play`, and
  `site/assets`; tests and `package.json` are not shipped. Consequence: the deployed tree carries
  no Node metadata or test fixtures.
- **No artificial inter-move delay.** The session applies a model loop atomically instead of
  inventing a 200 ms intermediate state. Consequence: model moves appear at computation speed.
- **Hero crop inside the approved frame.** The real 1440×900 screenshot uses `object-fit: cover`
  inside the approved 4:3.2 frame. Consequence: the sides of the capture are cropped.
- **Compact play header.** The play page uses the compact header variant (wordmark, “Back to
  study”, Rules) because it has no primary navigation list to collapse. Consequence: there is no
  mobile menu on the play page by design.
- **Board stays visible behind the result.** The result section renders below the board rather than
  replacing it, so the revealed opponent hand remains in context. Consequence: result actions sit
  below a still-visible final board.

## Risks: browser stage (2026-12-06)

Residual risks for the play page. These are not defects in the delivered browser behaviour and do
not change the published aggregates.

- **SUITS `mean_hypotheses` is not publishable yet.** `opponent.distinct_hypotheses` compares only
  adjacent rows, so colliding priors inflate the SUITS arm's mean by 10–50×. Decisions are
  unaffected, but the aggregate is not a valid statistic until the counter is fixed.
- **Worker-unavailable path is implemented but not browser-exercised.** The page
  blocks with a "serve over HTTP" alert and disables Deal when `Worker` is
  missing or the module worker fails. Verify in a browser with workers disabled.
- **p95 is measured unthrottled only.** The Task 9 browser run recorded p95 2 ms
  for GREEDY and SEARCH_INFORMED in headless Chromium. The 4× CPU-throttle p95
  target remains unverified.
- **APCA is not measured for the play page.** The final contrast test owns it; no
  APCA compliance is claimed.
- **390 hand residual risk.** The hand now wraps at ≤720 px instead of clipping
  its last legal card. A take-heavy hand above twelve cards adds rows and page
  height; re-check it on a long 52-card game.

## Deferred: browser stage (2026-12-06)

Non-blocking items from Tasks 1-11, each with the date it was deferred and its consequence. None
blocks the published demo or the study. All fixtures are generated from corrected engine v3; the
two engine defects fixed on 2026-12-01 are not browser behaviour the mirror must reproduce.

**Task 1 — SUITS and legality.**

- `opponent.distinct_hypotheses` compares only adjacent rows, inflating SUITS `mean_hypotheses`
  10–50× on colliding priors (2026-12-06). Consequence: do not publish SUITS `mean_hypotheses`;
  decisions are unaffected.
- No direct test that id 10 engages the SUITS branch, and no statistical uniformity test of the
  suit prior (2026-12-06). Consequence: branch selection and prior calibration rest on aggregate
  vectors.
- The legality sweep runs SUITS with information mode `NONE` rather than its own mode
  (2026-12-06). Consequence: SUITS is not exercised over arbitrary legal states.
- The `_suit_particles` guard for an observed suit count above the unseen pool has no test
  (2026-12-06). Consequence: a tracking bug would hit an unexercised raising branch.
- The mirrored JS `suitParticles` guard (`RangeError`, `site/assets/js/policies/particle.js`) has no
  test either (2026-12-06). Consequence: the Python `ValueError` guard is recorded but the JS
  counterpart is not pinned; a divergence between the two guards would be silent.
- RED evidence for Task 1 is absent from the report (2026-12-06). Consequence: the test-first order
  is not auditable from the record.

**Task 2 — card model, RNG, and deal.**

- JS hands are unpadded while Python pads to `HAND_CAPACITY`; canonical serialization truncates
  (2026-12-06). Consequence: `applyAction` must splice/append, and future code must canonicalize
  before assuming fixed-width slots.
- No serialized Python fixture exists for `emptyState` (2026-12-06). Consequence: its parity is
  asserted only through later state vectors.
- No Python deal vector covers `firstAttackerOverride` because Python's `setup_game` has no such
  parameter (2026-12-06). Consequence: the override is JS-tested only.

**Task 3 — rules differential.**

- Constructed fixture states are not all deal-reachable (`deckLen` 30–33, trump marker/table,
  default `both_have_trumps`) (2026-12-06). Consequence: legal transitions are covered, deal
  reachability is not.
- Invariant bits 2–8 have no deliberately invalid fixture; only bits 0–1 are directly exercised
  (2026-12-06). Consequence: a broken winner/capacity/deck/round/trump invariant passes the JS
  suite.
- Bit 5 checks the unpadded deck length, matching the JS representation (2026-12-06).
  Consequence: a Python-padded deck fixture would need translation before comparison.

**Task 4 — golden games and basic policies.**

- The capped-game fixture is not replayed through a reduced-cap Python `play_block` (2026-12-06).
  Consequence: the capped path is pinned by JS only.
- The golden cross-check covers 16 games (2026-12-06). Consequence: that is a sample of the policy
  space, not a proof over it.
- `durak/engine.py` still carries a stale comment about GREEDY capping (2026-12-06). Consequence:
  a reader may infer a cap the corrected engine does not hit.
- `viewFor`'s public field subset was not fixed by the brief; the draw-pile order is deliberately
  omitted (2026-12-06). Consequence: Task 8 pinned the exact 16 keys, so any widening is a reviewed
  change.

**Task 5 — particles and CONSERVATIVE.**

- No Python golden exists for `marginalsAndEntropy` or `estimatedOpponentResources`; the
  card-indexed property is pinned by a hand-built JS expectation (2026-12-06). Consequence: a
  marginal tracking divergence would pass until a scoring policy consumes it.
- `build_particle_vectors` does not assert the settings it exports under (2026-12-06).
  Consequence: a non-default run could emit fixtures that look valid.
- `unseenCards` has no `MEMORY_PLY` horizon; it relies on the exporter refusing a non-default
  horizon (2026-12-06). Consequence: a future browser policy that cannot rely on that check needs
  the horizon ported.
- The CONSERVATIVE goldens validate the policy's rules, not the particle aggregate, because the
  policy discards the estimate (2026-12-06). Consequence: particle correctness depends on the
  separate vectors and unit tests.
- The Task 5 recovery cannot prove RED preceded implementation; the prior session's test-first log
  was lost with the crash (2026-12-06). Consequence: that task's ordering is not auditable.
- The Task 5 report's wording about the unused estimate is imprecise (2026-12-06). Consequence:
  documentation only; the code is unaffected.

**Task 6 — leaf, expectimax, and search.**

- `search.test` asserts `>= 20` cases rather than the exact count (2026-12-06). Consequence: cases
  can be added or lost without the test noticing.
- The Task 6 report says one differing position where four differed (2026-12-06). Consequence: the
  written provenance count is wrong; the committed fixtures are unaffected.
- The exporter imports private `durak` helpers (2026-12-06). Consequence: renaming a private helper
  breaks fixture generation at import time.
- The stale `leaf.py` STOP/TAKE docstring was fixed in the engine-v3 correction, not in Task 6
  (2026-12-06). Consequence: no residual remains; recorded so the deferral resolves.

**Task 7 — SUITS.**

- All eight suit vectors are single-suit (2026-12-06). Consequence: the SUITS prior is unverified
  on mixed-suit observations.
- `suits.test` asserts `>= 8` vectors rather than the exact count (2026-12-06). Consequence:
  fixture-count drift is silent.

**Task 8 — session and worker.**

- The session uses `structuredClone` with no fallback (2026-12-06). Consequence: a browser without
  it fails instead of degrading; the worker path already round-trips canonical JSON.
- The UI must render the human's turn from `view`, not from event presence, because `start()`
  returns no events when P0 attacks (2026-12-06). Consequence: an event-driven renderer would show
  an idle board; Task 9 follows the `view` rule.

**Task 9 — play page.**

- The worker-unavailable path is implemented but not browser-exercised (2026-12-06).
  Consequence: a browser with `Worker` disabled is untested; see `## Risks`.
- p95 is unthrottled only; the 4× CPU-throttle target is unverified (2026-12-06). Consequence:
  throttled latency is unknown.
- APCA is not measured for the play page (2026-12-06). Consequence: no APCA compliance is claimed
  for play; see `## Risks`.
- A take-heavy hand above twelve cards is not re-checked on a long 52-card game (2026-12-06).
  Consequence: the wrapped hand can grow the page beyond the tested height.
- The committed `play-390.png` shows a four-card hand, so the six-card wrap is covered by the
  report and a live check, not a test (2026-12-06). Consequence: no regression test for the wrap.
- The optional 200 ms inter-move delay was omitted (2026-12-06). Consequence: model replies appear
  at computation speed.

**Task 10 — first screen.**

- Image generation was unavailable (billing), so the brand-kit and opening-target images do not
  exist (2026-12-06). Consequence: the rendered first screen is the design reference; no generated
  illustration is claimed.

**Task 11 — landing page.**

- The second quote anchors to `#the-headline` while the quoted sentence sits in Exploratory
  Analysis (2026-12-06). Consequence: that link lands on the wrong section.
- External links are allowlisted and parsed but not fetched (2026-12-06). Consequence: a dead
  external target would not be caught by the staging check.
- The hero screenshot is cropped by `object-fit: cover` inside the approved frame (2026-12-06).
  Consequence: the sides of the 1440×900 capture are not shown.
