# Browser Play Against the Models: Implementation Plan

**Status:** Active after the corrected engine (2026-12-05).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a static site where a human plays the repository's Durak policies in the browser, plus a new Python `SUITS` policy that knows only the suits of the opponent's hand, with JS/Python parity proven by exported golden games and a rules differential.

**Architecture:** Python stays normative. A new `SUITS` information mode is added to the existing particle-filter search. A dependency-free JS mirror of the rules, RNG, and the six playable policies runs the game client-side. A Python exporter writes fixtures from the real engine; `node --test` replays complete games and every legal action of sampled positions and must match byte for byte. The landing page follows `docs/DESIGN.md`; its first screen is approved before the rest is built.

**Tech Stack:** Python 3.14, Numba, NumPy, pytest; vanilla HTML/CSS/ES modules; Node's built-in test runner; Web Worker; GitHub Pages.

**Spec:** `docs/superpowers/specs/2026-11-30-browser-play-design.md`

## Global Constraints

- Python is normative. The JS engine is a mirror; a divergence is a defect.
- Static site only: no backend, no database, no framework, no bundler, no runtime dependencies, no CDN.
- Site language is English; code, comments, and commits follow the repository's existing English style.
- Deck 36 is the default; 52 is selectable in setup.
- Playable opponents are exactly `RANDOM` (2), `GREEDY` (3), `CONSERVATIVE` (4), `SEARCH_UNIFORM` (5), `SEARCH_INFORMED` (6), `SUITS` (10).
- `SUITS` is registered and playable but never enters the published tournament grid, README headline, or existing datasets.
- No existing published number changes. The corrected engine is `ENGINE_VERSION = 3`; `SUITS` adds a previously unregistered id and must leave ids 0-9 byte-identical, so it does not bump the engine to 4. No rules or schema version bump.
- No fabricated testimonials, prices, logos, users, or strength ratings. Every number traces to `README.md`, `analysis/data/`, or `assets/figures/`.
- Kenney Playing Cards Pack is CC0; credit "Kenney" and `kenney.nl` in `README.md` and the site footer.
- Fonts are vendored locally (EB Garamond, Host Grotesk, OFL). No Google Fonts request at runtime.
- Internal URLs are relative. External links only under `https://github.com/dimassaa/durak-information-value`, with `rel="noopener"`.
- Model decisions run in a Web Worker. p95 targets: ≤250 ms unthrottled, ≤750 ms at 4× CPU throttle, hard ceiling 1500 ms. Never reduce particles or depth silently.
- `SEARCH_DEPTH=2`, `PARTICLE_COUNT=100`, weights `(3.0, 2.0, 0.5, 0.3, 0.5)`, `HIGH_RANK=5`, `MEMORY_PLY` default, `soft_penalty_lambda=0`, `throwin_defense_ranks=true`.
- Every task is TDD: failing test, RED evidence, implementation, GREEN evidence, focused tests, commit. One task, one commit.
- Full pytest suite green at stage gates. Node tests are reported separately and never folded into the pytest count.
- No new Python or JavaScript dependencies.

## Review Focus

These are the failure modes the spec implies and the tasks must pin:

1. **A human chooses a legal move no policy ever chooses** (voluntary take, early stop, throw-in at the cap). Expected: the JS rules accept exactly the legal list and produce the same state as Python. Pinned in Tasks 3 and 4.
2. **The opponent's hidden hand leaks into the human's view** before the game ends. Expected: the public view and DOM contain only the opponent's hand size. Pinned in Tasks 8 and 9.
3. **The depth-2, 100-particle search freezes the page or takes seconds on a phone.** Expected: a painted thinking state and the latency gates. Pinned in Tasks 8 and 9.
4. **GitHub Pages subpath breaks a route, asset, or worker URL.** Expected: every internal URL works under `/durak-information-value/`. Pinned in Tasks 11 and 12.
5. **The landing states a false claim**, such as a strength rating for `GREEDY`, a measured result for `SUITS`, or a testimonial from a person. Expected: exact labels and source-traced numbers. Pinned in Tasks 1, 10, and 11.

---

## File Structure

```
site/
  package.json                     private, type=module, test script, no deps
  index.html                       landing
  play/index.html                  game
  assets/
    cards/                         Kenney "Cards (large)" PNGs + License.txt
    fonts/                         EB Garamond + Host Grotesk WOFF2 + OFL texts
    figures/                       copies of the research figures the page uses
    shots/                         the real play-screen capture used in the hero
    css/base.css                   tokens, reset, type, header, footer
    css/site.css                   landing sections
    css/play.css                   game surface and board
    js/cards.js                    encoding, labels, sprite names, beats
    js/rng.js                      splitmix64, next_below, streams, seed derivation
    js/rules.js                    state, deal, legal actions, apply, invariants, canonical JSON
    js/engine.js                   dispatch, game loop, public view
    js/session.js                  pure controller: human move, model turns, async decide
    js/policies/basic.js           RANDOM, GREEDY
    js/policies/particle.js        unseen set, priors, marginals
    js/policies/conservative.js    CONSERVATIVE
    js/policies/leaf.js            leaf arithmetic
    js/policies/search.js          expectimax, SEARCH_UNIFORM, SEARCH_INFORMED, SUITS
    js/strategy-map.js             playable id -> name and info mode
    js/model-worker.js             worker entry + testable request handler
    js/game-ui.js                  play-page DOM binding
    js/landing.js                  landing menu/FAQ behaviour
  tests/
    *.test.js                      node --test suites
    fixtures/*.json                committed Python-generated fixtures
tools/
  export_web_fixtures.py           Python -> JSON fixtures
docs/design/
  brand-kit.png                    generated visual reference
  opening-target.png               generated opening reference
  shots/                           prototype and final screenshots
.github/workflows/pages.yml        test, then deploy site/
```

Task ownership is disjoint, with one contract dependency: **Task 2 must run after Task 1**, because `core.json` derives `strategyModes` from `registered_ids()` and the JS strategy map includes id 10. Do not run them in parallel.

Task 10 may run in parallel with Task 9: Task 10 touches only `site/index.html`, `site/assets/css/site.css`, `docs/design/`, and `site/assets/js/landing.js`; Task 9 touches `site/play/index.html`, `site/assets/css/play.css`, `site/assets/js/{game-ui,board-render}.js`, and its tests. `site/assets/css/base.css` and all image/font assets come from Task 2, so neither depends on the other. Task 10's checkpoint must still complete before Task 11.

---

## Task 0: Commit the approved design and plan

**Files:**
- Create: `docs/DESIGN.md` (already present, untracked)
- Create: `docs/superpowers/specs/2026-11-30-browser-play-design.md`
- Create: `docs/superpowers/plans/2026-11-30-browser-play.md`

- [ ] **Step 1: Commit the documents**

```bash
git add docs/DESIGN.md docs/superpowers/specs/2026-11-30-browser-play-design.md \
  docs/superpowers/plans/2026-11-30-browser-play.md
git commit -m "docs: approve the browser-play design and plan"
```

Do not stage the local orchestration playbook (`.local.md`) or unrelated untracked files.

## Task 1: Python `SUITS` information mode and strategy

**Files:**
- Modify: `durak/strategies/base.py`
- Modify: `durak/opponent.py`
- Modify: `durak/strategies/search_policy.py`
- Modify: `durak/strategies/registry.py`
- Modify: `durak/strategies/__init__.py`
- Modify: `durak/engine.py:235-280`
- Modify: `durak/runner.py:81-105`
- Test: `tests/test_suits.py`
- Test: `tests/test_runner.py`
- Test: `tests/test_legality.py`

**Interfaces:**
- Consumes: `durak.opponent._unseen_into`, `durak.rng.next_below`, `durak.cards.suit_of`, `durak.rules.legal_actions`.
- Produces:
  - `InfoMode.SUITS = 3`; `StrategyId.SUITS = 10`.
  - `opponent._suit_particles(state, opponent: int, k: int, rng_state: np.uint64) -> tuple[np.ndarray, np.uint64]`, shape `(k, hand_size)`, dtype `int16`, sorted rows.
  - `opponent.suit_particles(state, opponent: int, k: int, rng: RngStream) -> np.ndarray` (Python wrapper, advances `rng`).
  - `search_policy.INFO_SUITS = int(InfoMode.SUITS)`.
  - `strategies.SUITS = 10`, `strategies.INFO_SUITS = 3`.
  - `runner.info_modes_for` maps id 10 to `INFO_SUITS`.

`ENGINE_VERSION` is already 3 after the model-defect correction. `SUITS` adds id 10 only: it must leave ids 0-9 byte-identical and must not bump the engine to 4.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_suits.py` with these tests. Use `tests/support.py` helpers where they exist; otherwise build positions with `rules.setup_game`.

```python
def test_suit_particles_match_the_true_suit_counts():
    # For 36 and 52: draw 50 particles, assert each row's per-suit count
    # equals Counter(suit_of(c) for c in state.hands[1, :state.hand_sizes[1]]).

def test_suit_particles_are_size_consistent_sorted_and_from_unseen():
    # Each row has hand_sizes[1] cards, is sorted ascending,
    # and every card is in opponent.unseen_cards(state, 1).

def test_suit_prior_is_not_the_truth():
    # Build a position where more than one hand has the observed suit counts.
    # Draw 200 particles; assert at least two distinct rows.

def test_rank_information_is_not_smuggled_in():
    # Take a state; swap two same-suit cards between the opponent's hand and the deck,
    # leaving the union of unseen cards unchanged. With the same RNG seed,
    # assert the particle arrays are identical.

def test_suit_prior_is_deterministic():
    # Two RngStream(1234) draws produce identical arrays.

def test_suit_policy_returns_only_legal_actions():
    # Over 20 positions from a real game, assert the five-argument call
    # policy_search(state, player, strategy_id, INFO_SUITS, rng_state)
    # returns an action in legal_actions(state, player).

def test_suit_policy_does_not_write_the_rng_back():
    # Record state.rng_p0/rng_p1 around the five-argument call; assert unchanged.

def test_suits_is_registered_and_mapped_to_its_mode():
    # get_policy(SUITS) is policy_search; policy_names()[10] == "SUITS";
    # info_modes_for(Pairing(..., strategy_p0=SUITS, ...)) == (INFO_SUITS, INFO_SUITS).
```

Add to `tests/test_runner.py`:

```python
def test_info_modes_for_maps_every_registered_id_explicitly():
    # The real mapping is pinned, including the surprising ones:
    # RANDOM/GREEDY/AUTO_ATTACK/AUTO_DEFEND/CONSERVATIVE/ORACLE/ORACLE_UNIFORM -> NONE
    # SEARCH_UNIFORM -> PARTICLES
    # CHEATER_DOC/SEARCH_INFORMED -> TRUTH
    # SUITS -> SUITS
    # Do NOT change CONSERVATIVE's manifest mode: policy_conservative infers from the
    # particle filter regardless of info_mode, but its recorded mode is NONE today and
    # changing it would change every future CONSERVATIVE dataset's info_mode column.
```

Add `SUITS` to the `IMPLEMENTED` set in `tests/test_legality.py`; `test_policy_names_cover_every_implemented_id` asserts `registered_ids()` equals that set, so registering id 10 without this edit fails.

- [ ] **Step 2: Run the tests to verify RED**

Run: `.venv/bin/python -m pytest tests/test_suits.py tests/test_runner.py -q -n 0`
Expected: FAIL with `AttributeError: SUITS` / `ImportError` for the new names.

- [ ] **Step 3: Implement the mode and the prior**

In `durak/strategies/base.py`:

```python
class StrategyId(IntEnum):
    ...
    SUITS = 10

class InfoMode(IntEnum):
    ...
    SUITS = 3
```

In `durak/opponent.py`, add the compiled draw and the Python wrapper. The algorithm:

1. `unseen, u_len = _unseen_into(state, 1 - opponent, unseen)`.
2. `m = hand_sizes[opponent]`.
3. Count `target[s]` for `s in 0..3` from the opponent's true hand. This is the only information the mode receives.
4. For each suit `s`, collect the unseen card ids with `suit_of(card) == s` into that suit's pool.
5. For each particle `i`:
   - copy each suit's pool;
   - for `j in range(target[s])`: `pick, rng_state = next_below(rng_state, pool_len - j)`, swap `pool[j]` with `pool[j + pick]`;
   - append the first `target[s]` cards to the row;
   - sort the row ascending.
6. Return `(particles, rng_state)`.

Validate at the top that every `target[s] <= pool_len[s]`; raise `ValueError` otherwise. Add a docstring explaining that the target counts are the entire observation and the prior is uniform over all hands consistent with them.

In `durak/strategies/search_policy.py`, import the new draw (`from durak.opponent import _suit_particles`), add `INFO_SUITS = int(InfoMode.SUITS)`, and a branch:

```python
if info_mode == INFO_TRUTH:
    particles = _truth_particles(state, opponent)
elif info_mode == INFO_SUITS:
    particles, _ = _suit_particles(state, opponent, PARTICLE_COUNT, np.uint64(rng_state))
else:
    particles = _prior_particles(state, opponent, PARTICLE_COUNT, np.uint64(rng_state))
```

Do not write the advanced stream back into `state.rng_p0` / `state.rng_p1`; the existing search arms do not.

In `durak/strategies/registry.py`, add `int(StrategyId.SUITS): policy_search` and `"SUITS"`.

In `durak/strategies/__init__.py`, export `SUITS = int(StrategyId.SUITS)` and `INFO_SUITS = int(InfoMode.SUITS)`.

In `durak/engine.py`, add `if strategy_id == 10: return policy_search(...)` before the final raise.

In `durak/runner.py`, import `SUITS` and `INFO_SUITS`, and extend `mode_for`:

```python
if strategy_id == SUITS:
    return INFO_SUITS
```

before the `NONE` fallback.

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_suits.py tests/test_runner.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Run the existing search/particle/runner suites**

Run: `.venv/bin/python -m pytest tests/test_search.py tests/test_particles.py tests/test_runner.py tests/test_oracle.py tests/test_legality.py -q -n 0`
Expected: PASS, proving ids 0-9 are untouched and the registry/legality table is consistent.

- [ ] **Step 6: Commit**

```bash
git add durak/strategies/base.py durak/opponent.py durak/strategies/search_policy.py \
  durak/strategies/registry.py durak/strategies/__init__.py durak/engine.py durak/runner.py \
  tests/test_suits.py tests/test_runner.py tests/test_legality.py
git commit -m "feat: add a suit-only information mode and strategy"
```

---

## Task 2: JS cards, RNG, deal, and the fixture exporter's core

**Files:**
- Create: `site/package.json`
- Create: `site/assets/js/cards.js`
- Create: `site/assets/js/rng.js`
- Create: `site/assets/js/rules.js` (state shape, `emptyState`, `dealState`, `setupGame`, `actingPlayer`, `canonicalState`, `fromCanonicalState`)
- Create: `site/assets/js/strategy-map.js`
- Create: `site/assets/css/base.css` (tokens, reset, type scale, header, footer; no landing sections)
- Create: `tools/export_web_fixtures.py`
- Create: `site/tests/fixtures/core.json`
- Create: `site/tests/rng.test.js`
- Create: `site/tests/cards.test.js`
- Create: `site/tests/deal.test.js`
- Create: `site/tests/constants.test.js`
- Create: `site/tests/assets.test.js`
- Create: `tests/test_web_fixtures.py`
- Create: `site/assets/cards/*` + `LICENSE.txt`
- Create: `site/assets/fonts/*` + OFL licence files
- Create: `site/assets/figures/{advantage_against_each,phase_profile,matchup_matrix}.png`

**Interfaces:**
- Consumes: Python `durak.cards`, `durak.rng`, `durak.rules.deal_state/setup_game`, `durak.strategies`, `durak.runner.info_modes_for`; the Kenney zip; Google Fonts; `assets/figures/`.
- Produces:
  - `cards.js`: `NUM_SUITS`, `DECK_SIZES`, `rankOf(card)`, `suitOf(card)`, `printedRank(card, deckSize)`, `cardId(rankOffset, suit)`, `buildDeck(deckSize)`, `beats(a, b, trump)`, `cardLabel(card, deckSize)`, `cardName(card, deckSize)` (e.g. "Ace of spades"), `cardSprite(card, deckSize)` using Kenney's two-digit file names (`06`, `10`, `A`).
  - `rng.js`: `MASK`, `GAMMA`, `mixSeed3(runSeed, pairingIndex, gameIndex) -> bigint`, `mixSeedStream(base, index) -> bigint`, `gameStreamStates(runSeed, pairingIndex, gameIndex) -> {deal, p0, p1}`, `nextU64(state) -> {value, state}`, `nextBelow(state, bound) -> {value, state}`, `shuffleInPlace(cards, state) -> bigint`.
  - `rules.js`: `ATTACK=0`, `THROW=1`, `STOP=2`, `BEAT=3`, `TAKE=4`, `EMPTY=-1`, `HAND_TARGET=6`, `THROWIN_CAP=6`, `MAX_REDEALS=100`, `MAX_ROUNDS=10000`, `packAction`, `unpackAction`, `actionKind`, `actionCard`, `emptyState(deckSize)`, `dealState(deckSize, dealStream, p0Stream, p1Stream, throwinDefenseRanks=true, forceRedeal=false, firstAttackerOverride=-1)`, `setupGame({deckSize, runSeed, pairingIndex=0, gameIndex=0, throwinDefenseRanks=true, forceRedeal=false, firstAttackerOverride=-1})`, `actingPlayer(state)`, `canonicalState(state)`, `fromCanonicalState(obj)`.
  - `strategy-map.js`: `PLAYABLE_STRATEGIES = {2:{name:"RANDOM", infoMode:0, knowledge:"none"}, 3:{name:"GREEDY", infoMode:0, knowledge:"none"}, 4:{name:"CONSERVATIVE", infoMode:0, knowledge:"infers"}, 5:{name:"SEARCH_UNIFORM", infoMode:1, knowledge:"infers"}, 6:{name:"SEARCH_INFORMED", infoMode:2, knowledge:"hand"}, 10:{name:"SUITS", infoMode:3, knowledge:"suits"}}`, `infoModeFor(strategyId)`. The `infoMode` follows `runner.info_modes_for` exactly, including `CONSERVATIVE -> 0`; `knowledge` is a separate UI label and is not the experimental mode.
  - `base.css`: the exact tokens from spec Section 8, a reset, the type scale, and the header/footer primitives. It is created here so the play page and the landing share one identity without waiting for Task 10.
  - `tools/export_web_fixtures.py`: `canonical_state(state) -> dict`, `build_core() -> dict`, `write_fixtures(out_dir: Path)`, CLI `python tools/export_web_fixtures.py`.
  - `core.json` keys: `constants`, `strategyModes`, `rngVectors`, `dealVectors`.

- [ ] **Step 1: Vendor the card, font, and figure assets**

Cards:

```bash
mkdir -p site/assets/cards
unzip -o -q kenney_playing-cards-pack.zip -d /tmp/opencode/kenney
cp "/tmp/opencode/kenney/PNG/Cards (large)"/*.png site/assets/cards/
cp /tmp/opencode/kenney/License.txt site/assets/cards/LICENSE.txt
```

Keep the filenames. `cardSprite` maps `card_spades_A.png` etc.

Fonts: request `https://fonts.googleapis.com/css2?family=EB+Garamond:wght@500&family=Host+Grotesk:wght@400;500;600&display=swap` with a modern browser user agent, download the WOFF2 files, and save:

- `site/assets/fonts/eb-garamond-500.woff2`
- `site/assets/fonts/host-grotesk-400.woff2`
- `site/assets/fonts/host-grotesk-500.woff2`
- `site/assets/fonts/host-grotesk-600.woff2`
- `site/assets/fonts/OFL-EBGaramond.txt`, `site/assets/fonts/OFL-HostGrotesk.txt`

If Google serves only TTF, save the TTF files and record the fallback in `docs/design/README.md` when Task 10 creates it.

Figures:

```bash
mkdir -p site/assets/figures
cp assets/figures/advantage_against_each.png assets/figures/phase_profile.png \
  assets/figures/matchup_matrix.png site/assets/figures/
```

- [ ] **Step 2: Write the failing Node tests**

`site/tests/assets.test.js`:

```js
test("all 52 card sprites and the card back exist", () => {
  // For both decks and every card id, cardSprite() names an existing file.
  // card_back.png and card_empty.png exist.
});

test("the fonts and their licences exist", () => {
  // Four WOFF2 (or TTF) files and two OFL texts exist.
});

test("copied figures are byte-identical to the published ones", () => {
  // sha256(site/assets/figures/x.png) === sha256(assets/figures/x.png)
});
```

`site/tests/constants.test.js`:

```js
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as rules from "../assets/js/rules.js";
import { PLAYABLE_STRATEGIES } from "../assets/js/strategy-map.js";

const core = JSON.parse(readFileSync(new URL("./fixtures/core.json", import.meta.url)));

test("JS constants equal the Python constants", () => {
  assert.equal(rules.HAND_TARGET, core.constants.handTarget);
  assert.equal(rules.THROWIN_CAP, core.constants.throwinCap);
  assert.equal(rules.MAX_REDEALS, core.constants.maxRedeals);
  assert.equal(rules.MAX_ROUNDS, core.constants.maxRounds);
});

test("playable strategy info modes match the Python mapping", () => {
  for (const [id, entry] of Object.entries(PLAYABLE_STRATEGIES)) {
    assert.equal(entry.infoMode, core.strategyModes[id]);
  }
});
```

`site/tests/rng.test.js`: for every `core.rngVectors` entry, assert `nextBelow(BigInt(vector.state), vector.bound)` equals `{value, state}`; assert `mixSeed3` and `gameStreamStates` match.

`site/tests/cards.test.js`: labels for `0`, `35`, `51` in their decks; sprite names; a truth table for `beats` covering same-suit higher, same-suit lower, trump vs non-trump, non-trump vs trump, trump vs trump.

`site/tests/deal.test.js`: for every `core.dealVectors` entry, rebuild with `setupGame({deckSize, runSeed, pairingIndex, gameIndex})` and compare the full `canonicalState` to the fixture; this exercises `dealState`, not just deserialization. Add a round-trip: `canonicalState(fromCanonicalState(canonicalState(state)))` deep-equals `canonicalState(state)`.

`tests/test_web_fixtures.py`:

```python
def test_core_fixture_is_reproducible():
    # build_core() twice, json.dumps(sort_keys=True, indent=2) equal.
    # Read site/tests/fixtures/core.json and compare parsed JSON.

def test_core_fixture_covers_both_decks_and_every_registered_mode():
    # dealVectors includes 36 and 52; strategyModes covers every registered id.
```

- [ ] **Step 3: Run the tests to verify RED**

Run: `node --test site/tests/assets.test.js site/tests/rng.test.js site/tests/cards.test.js site/tests/deal.test.js site/tests/constants.test.js`
Expected: FAIL with `Cannot find module` / missing exports.

Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: FAIL with `ImportError` / missing `core.json`.

- [ ] **Step 4: Implement the exporter and the JS primitives**

`site/package.json`:

```json
{
  "private": true,
  "type": "module",
  "scripts": { "test": "node --test tests/" }
}
```

Port `durak/cards.py` and `durak/rng.py` exactly. `nextBelow` uses BigInt:

```js
const limit = MASK - (MASK % BigInt(bound));
for (let i = 0; i < 64; i++) {
  const draw = finalise(state);
  state = (state + GAMMA) & MASK;
  if (draw <= limit) return { value: Number(draw % BigInt(bound)), state };
}
return { value: 0, state };
```

Port `deal_state` from `durak/rules.py` exactly: shuffle ascending deck, deal alternating from the top, bottom card is the trump card, redeal while a hand holds all six trumps up to 100, choose the first attacker by the rule, set the flags. Use plain arrays and the camelCase state fields listed in the spec.

`tools/export_web_fixtures.py` imports the Python modules and writes sorted JSON. It must work from a fresh clone, so put the repository root on `sys.path` before importing `durak`:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from durak.config import get_settings

def dump(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
```

Add `canonical_state(state) -> dict` to the exporter, using the exact field list and truncation rules from spec 7.2.1. Convert every NumPy scalar with `int(...)`, truncate hands to `hand_sizes`, deck to `deck_len`, discard to `discard_len`, table arrays to their counts, and write `rng_state`/`rng_p0`/`rng_p1` as decimal strings. Exclude `distinct_hypotheses_sum` and `search_decisions`. Use this serializer for `core.json`, `rules.json`, and every golden state. `json.dumps` cannot serialize `np.int8`/`np.uint64`, so a raw state will fail the determinism test.

The JS `setupGame` accepts `firstAttackerOverride`, but Python's `setup_game` does not. The exporter must use `durak.rules.deal_state(..., first_attacker_override=...)` directly for any override vector, or omit override vectors from `core.json`. Document which in a comment.

`build_core()`:

- `constants`: `handTarget`, `throwinCap`, `maxRedeals`, `maxRounds`, `searchDepth`, `particleCount`, `evalWeights`, `selectedWeights`, `highRank`, `memoryPly`, `softPenaltyLambda`, `throwinDefenseRanks`.
- `strategyModes`: `{str(id): info_modes_for(Pairing(...))[0] for id in registered_ids()}` using a same-id pairing.
- `rngVectors`: at least 20 entries `{state, bound, value, next}` from `RngStream`, including bounds 1, 2, 36, 52, 100; at least one entry whose first candidate is rejected (`draw > limit`), found by scanning states/bounds; `mixSeed3` vectors `{parts, value}`; and `{runSeed, pairingIndex, gameIndex, deal, p0, p1}` for `gameStreamStates`.
- `dealVectors`: at least 6 seeds per deck, each `{deckSize, runSeed, pairingIndex, gameIndex, state}`. The JS test rebuilds with `setupGame` and compares the canonical state; it must not consume a serialized state, or the deal port is untested.

Before writing, assert the production settings the fixtures depend on:

```python
from durak.evaluation import HIGH_RANK, SELECTED_WEIGHTS
from durak.opponent import MEMORY_PLY
from durak.strategies.search_policy import PARTICLE_COUNT, SEARCH_DEPTH, WEIGHTS

settings = get_settings()
assert SEARCH_DEPTH == 2
assert PARTICLE_COUNT == 100
assert WEIGHTS == SELECTED_WEIGHTS
assert HIGH_RANK == 5
assert MEMORY_PLY == 1_000_000
assert settings.soft_penalty_lambda == 0.0
assert settings.throwin_defense_ranks is True
```

Raise a clear `RuntimeError` if any differs; do not stamp a constant the engine is not using. The mirror supports the default memory horizon only; a non-default `DURAK_MEMORY_PLY` must fail here rather than silently diverge in the browser.

- [ ] **Step 5: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/assets.test.js site/tests/rng.test.js site/tests/cards.test.js site/tests/deal.test.js site/tests/constants.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add site/package.json site/assets/css/base.css site/assets/js/cards.js site/assets/js/rng.js \
  site/assets/js/rules.js site/assets/js/strategy-map.js site/assets/cards site/assets/fonts \
  site/assets/figures kenney_playing-cards-pack.zip \
  tools/export_web_fixtures.py site/tests/fixtures/core.json site/tests/assets.test.js \
  site/tests/rng.test.js site/tests/cards.test.js site/tests/deal.test.js \
  site/tests/constants.test.js tests/test_web_fixtures.py
git commit -m "feat: mirror the card model, rng, and deal in javascript"
```

---

## Task 3: JS legal actions, action application, invariants, and the rules differential

**Files:**
- Modify: `site/assets/js/rules.js`
- Create: `site/tests/rules.test.js`
- Create: `site/tests/rules-differential.test.js`
- Create: `site/tests/fixtures/rules.json`
- Modify: `tools/export_web_fixtures.py`
- Modify: `tests/test_web_fixtures.py`

**Interfaces:**
- Consumes: Task 2 state and deal.
- Produces:
  - `legalActions(state, player) -> number[]` in the same order as Python.
  - `applyAction(state, action) -> void`.
  - `checkInvariants(state) -> number` (bitmask; same bit order as Python).
  - `canonicalState(state)` includes the fields in spec 7.2.1, keys sorted, arrays truncated, BigInt values as decimal strings.
  - `fromCanonicalState(obj) -> state`.
  - Fixture `rules.json`: `{ "cases": [ { "name", "state", "legal", "after": { "<action>": <state> } } ] }`.

- [ ] **Step 1: Write the failing tests**

`site/tests/rules.test.js`:

```js
test("legal actions follow the rules' enumeration order", () => {
  // Attacker with an empty table: one ATTACK per hand slot, in hand order.
  // Attacker with a fully answered table: THROW for each legal rank match, then STOP.
  // Defender facing an unbeaten attack: BEAT for each beater in hand order, then TAKE.
  // Defender facing an empty table: [].
});

test("win is checked before refill", () => {
  // Last-card attack: applying ATTACK sets winner and leaves the deck untouched.
  // Last-card beat: applying BEAT sets winner and leaves the deck untouched.
});

test("take keeps the original attacker and refills attacker-first", () => {
  // After TAKE: table empty, defender hand grew, attacker unchanged,
  // roundIdx + 1, and the first refill card went to the original attacker.
});

test("stop swaps roles and refills the previous attacker first", () => {
  // After STOP: table discarded, attacker == 1 - previous, roundIdx + 1.
});

test("throw-in cap and defense-rank settings match the rules", () => {
  // table_attack_count + 1 > min(defender hand, 6) refuses the throw.
  // A rank present only on a defense card is throwable when throwinDefenseRanks is true.
});
```

`site/tests/rules-differential.test.js`:

```js
const fixtures = JSON.parse(readFileSync(new URL("./fixtures/rules.json", import.meta.url)));

// The fixture is written by json.dumps(sort_keys=True), so parsing preserves sorted keys.
// Compare serialized strings, not objects, so key order is part of the contract.
function firstDiff(actual, expected) {
  for (const key of Object.keys(expected)) {
    if (JSON.stringify(actual[key]) !== JSON.stringify(expected[key])) {
      return `first differing key: ${key}`;
    }
  }
  return "no differing key; check for extra keys";
}

for (const c of fixtures.cases) {
  test(`rules differential: ${c.name}`, () => {
    const state = fromCanonicalState(c.state);
    assert.deepEqual(legalActions(state, actingPlayer(state)), c.legal);
    for (const action of c.legal) {
      const copy = fromCanonicalState(c.state);
      applyAction(copy, action);
      assert.equal(checkInvariants(copy), 0);
      assert.equal(
        JSON.stringify(canonicalState(copy)),
        JSON.stringify(c.after[String(action)]),
        firstDiff(canonicalState(copy), c.after[String(action)]),
      );
    }
  });
}
```

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/rules.test.js site/tests/rules-differential.test.js`
Expected: FAIL with missing `legalActions` / `rules.json`.

- [ ] **Step 3: Implement the rules mirror and the exporter**

Port `legal_actions`, `_throwin_legal`, `apply_action`, `_do_attack`, `_do_throw`, `_do_beat`, `_do_take`, `_any_legal_beat`, `_do_stop`, `_begin_next_round`, `_refill_for`, `_refill_one`, and `check_invariants` from `durak/rules.py` exactly. Keep the Python function names in comments where a rule is easy to invert. Preserve hand order on removal (splice) and draw from `deck[0]` (shift), because the golden actions depend on both.

Add `canonicalState` / `fromCanonicalState` exactly to spec 7.2.1.

Extend `tools/export_web_fixtures.py` with `build_rules_cases()`:

- Generate a corpus by playing at least 40 games with a first-legal-move driver over both decks, collecting every state and its legal actions.
- Select cases by predicate and name them:
  - `opening-attack`, `throw-in`, `throw-in-cap`, `throw-in-defense-rank`, `beat`, `voluntary-take`, `forced-take`, `stop`, `last-card-attack-win`, `last-card-beat-win`, `empty-deck`, `deck-36`, `deck-52`.
- Add `redeal-cap-fallback` from `setup_game(..., force_redeal=True, redeal_limit=1)`. A single forced redeal with the default limit of 100 does **not** set `flag_redeals_exceeded`; the limit must be 1 to exercise the cap.
- Fail loudly if a required name is missing.
- For each case, emit the canonical state, the legal actions, and the canonical state after each action.
- Cap the file at 2 MB. If it grows larger, sample only the extra corpus; always keep every named case above.

Add to `tests/test_web_fixtures.py`:

```python
def test_rules_fixture_has_every_required_branch():
    # The names above are all present.

def test_rules_fixture_is_reproducible():
    # build_rules_cases() equals the committed rules.json.
```

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/rules.test.js site/tests/rules-differential.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/rules.js site/tests/rules.test.js site/tests/rules-differential.test.js \
  site/tests/fixtures/rules.json tools/export_web_fixtures.py tests/test_web_fixtures.py
git commit -m "feat: mirror durak rules and prove them against python positions"
```

---

## Task 4: JS game loop, RANDOM, GREEDY, and full-game parity

**Files:**
- Create: `site/assets/js/engine.js`
- Create: `site/assets/js/policies/basic.js`
- Create: `site/tests/policies-basic.test.js`
- Create: `site/tests/golden-basic.test.js`
- Create: `site/tests/fixtures/golden-basic.json`
- Modify: `tools/export_web_fixtures.py`
- Modify: `tests/test_web_fixtures.py`

**Interfaces:**
- Consumes: Task 3 `legalActions`, `applyAction`, `setupGame`, `actingPlayer`.
- Produces:
  - `basic.js`: `policyRandom(state, player) -> action` (advances the player's RNG stream in the state), `policyGreedy(state, player) -> action`.
  - `engine.js`: `chooseAction(state, player, strategyId, infoMode) -> action`, `playGame({deckSize, strategyP0, strategyP1, infoP0, infoP1, runSeed, pairingIndex, gameIndex}) -> {actions, winner, state}`, `viewFor(state, player)`.
  - `golden-basic.json`: `{ "cases": [ { "name", "deckSize", "strategyP0", "strategyP1", "infoP0", "infoP1", "runSeed", "pairingIndex", "gameIndex", "actions", "winner", "finalHandSizes" } ] }`.

- [ ] **Step 1: Write the failing tests**

`site/tests/policies-basic.test.js`:

```js
test("RANDOM draws uniformly from the legal list and advances its own stream", () => {
  // Fixed state and rngP0; expected index from a Python vector.
  // The other player's stream is unchanged.
});

test("GREEDY beats with the lowest beater, attacks lowest non-trump, throws legal ranks, stops", () => {
  // Four constructed positions, one assertion each.
});
```

`site/tests/golden-basic.test.js`:

```js
for (const c of fixtures.cases) {
  test(`golden: ${c.name}`, () => {
    const result = playGame(c);
    assert.deepEqual(result.actions, c.actions);
    assert.equal(result.winner, c.winner);
    assert.deepEqual(result.state.handSizes, c.finalHandSizes);
  });
}
```

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/policies-basic.test.js site/tests/golden-basic.test.js`
Expected: FAIL with missing modules/fixture.

- [ ] **Step 3: Implement the policies, loop, and exporter**

Port `policy_random` and `policy_greedy` from `durak/strategies/policies.py`. RANDOM must advance `state.rngP0` or `state.rngP1` exactly as Python advances `state.rng_p0/rng_p1`; every other basic policy does not touch a stream.

`playGame`:

```js
const MAX_ACTIONS_PER_GAME = 4 * MAX_ROUNDS + 64; // 40064, mirrors engine.py
const state = setupGame({ deckSize, runSeed, pairingIndex, gameIndex });
const actions = [];
while (state.winner === EMPTY) {
  // Mirror engine._play_one: the loop is bounded by MAX_ACTIONS_PER_GAME and the round cap
  // is checked at a round start. Both end the game as a flagged anomaly, leaving
  // winner == EMPTY (-1); neither is an exception.
  if (actions.length >= MAX_ACTIONS_PER_GAME) break;
  if (actingPlayer(state) === state.attacker && state.tableAttackCount === 0 &&
      state.roundIdx >= MAX_ROUNDS) {
    break;
  }
  const player = actingPlayer(state);
  const strategy = player === 0 ? strategyP0 : strategyP1;
  const info = player === 0 ? infoP0 : infoP1;
  const action = chooseAction(state, player, strategy, info);
  actions.push(action);
  applyAction(state, action);
}
return { actions, winner: state.winner, state };
```

`winner == -1` means "no winner", the same sentinel the engine uses for an undecided/capped game. The golden fixture must include at least one game that hits the round cap so this branch is pinned; generate candidates until one is found, or document the seed search in the exporter.

`viewFor(state, player)` returns only public fields plus `hand` for `player`, `opponentHandSize`, `table`, `legal`, `currentPlayer`, `canAct`, `winner`, and, only when `winner !== EMPTY`, `opponentHand`. It must not include `hands`.

Exporter `build_golden_basic()`:

- Use a Python step loop (`setup_game`, `acting_player`, `choose_action`, `apply_action`) to collect actions and final state.
- Cases: RANDOM vs RANDOM, RANDOM vs GREEDY, GREEDY vs RANDOM, GREEDY vs GREEDY at both decks = 8 distinct games; run each with 2 different run seeds = 16 cases. RANDOM vs RANDOM has no distinct seat order; do not double-count it.
- Include at least one game that hits the round cap (`winner == -1`); find it by scanning seeds and record that seed in the fixture name.
- Cross-check three cases against `play_block(..., record_moves=True, sample_modulus=1)` and assert the action lists agree.
- Use `runner.info_modes_for` for the info modes.

Add `tests/test_web_fixtures.py` coverage: at least 16 cases, both decks, both basic strategies in both seats, and at least one capped game.

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/policies-basic.test.js site/tests/golden-basic.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/engine.js site/assets/js/policies/basic.js \
  site/tests/policies-basic.test.js site/tests/golden-basic.test.js \
  site/tests/fixtures/golden-basic.json tools/export_web_fixtures.py tests/test_web_fixtures.py
git commit -m "feat: play complete javascript games with the information-free policies"
```

---

## Task 5: JS particle filter and CONSERVATIVE

**Files:**
- Create: `site/assets/js/policies/particle.js`
- Create: `site/assets/js/policies/conservative.js`
- Modify: `site/assets/js/engine.js`
- Create: `site/tests/particle.test.js`
- Create: `site/tests/conservative.test.js`
- Create: `site/tests/golden-conservative.test.js`
- Create: `site/tests/fixtures/particles.json`
- Create: `site/tests/fixtures/golden-conservative.json`
- Modify: `tools/export_web_fixtures.py`
- Modify: `tests/test_web_fixtures.py`

**Interfaces:**
- Consumes: Task 4 engine, Task 2 RNG, Python `durak/opponent.py`, `durak/strategies/conservative.py`.
- Produces:
  - `particle.js`: `unseenCards(state, opponent) -> number[]`, `drawParticles(unseen, handSize, k, rngState) -> {particles, rngState}`, `priorParticles(state, opponent, k, rngState) -> {particles, rngState}`, `marginalsAndEntropy(particles, unseen, initialDeck) -> {marginals, entropy}`, `distinctHypotheses(particles) -> number`.
  - `conservative.js`: `policyConservative(state, player) -> action`.
  - `particles.json`: fixed `{state, opponent, k, rngState, particles}` vectors.
  - `golden-conservative.json`: games with `CONSERVATIVE` in either seat.

- [ ] **Step 1: Write the failing tests**

`site/tests/particle.test.js`:

```js
test("uniform prior vectors match python exactly", () => {
  // For each fixture: unseenCards, drawParticles, priorParticles arrays equal.
});

test("prior is size-consistent, from unseen, sorted, and roughly uniform", () => {
  // 2000 particles at a fixed seed: each card's marginal within 0.05 of m/U.
  // The exact fixture-array comparison is the hard gate; this is a coarse sanity check.
});

test("distinct hypotheses counts unique rows", () => { ... });
```

`site/tests/conservative.test.js`:

```js
test("never spends a trump while reserve >= 2 and the take is cheap", () => { ... });
test("spends a trump when the take is expensive", () => { ... });
test("attacks with a non-trump and refuses to throw a trump", () => { ... });
```

`site/tests/golden-conservative.test.js`: same replay loop as Task 4.

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/particle.test.js site/tests/conservative.test.js site/tests/golden-conservative.test.js`
Expected: FAIL.

- [ ] **Step 3: Implement the prior, the policy, and the fixtures**

Port `_unseen_into`, `_draw_particles`, `_prior_particles`, `marginals_and_entropy`, `distinct_hypotheses` from `durak/opponent.py` and `durak/strategies/search_policy.py`. The particle rows are arrays of card ids, sorted ascending. `_draw_particles` uses the partial Fisher-Yates with `pick = j + next_below(u_len - j)`; do not sample with replacement.

Port `policy_conservative` from `durak/strategies/conservative.py` exactly, including `TRUMP_RESERVE_FLOOR=2`, `CHEAP_TAKE_CARDS=2`, `HIGH_CARD_RANK_FLOOR=7`. It reads the player's stream state but does not write it back.

**Card-indexed marginals, not slot-indexed.** `marginals_and_entropy` returns a *card-indexed* array. Python's `_estimated_opponent_resources` passes `state.initial_deck` as the array length and reads `marginals[int(unseen[i])]`, so it reads the marginal of the card id, not of its slot in the unseen list. The JS port takes `(particles, unseen, initialDeck)` and does the same. Do not reproduce the earlier slot-indexed read: that was the defect corrected at engine v3, and a corrected-JS port must match the current Python, not the old behaviour.

Extend `chooseAction` in `engine.js` with `if (strategyId === 4) return policyConservative(state, player);`.

Exporter:

- `build_particle_vectors()`: 8 states (both decks, varied hand sizes), each with `k=20` and a fixed stream; emit the exact particle arrays. Include one state where `unseen[i] !== i`, so the card-indexed marginal read is exercised rather than agreeing with the slot index by accident.
- `build_golden_conservative()`: 4 distinct matchups (CONSERVATIVE vs GREEDY and GREEDY vs CONSERVATIVE, both decks) × 2 seeds = 8 cases.

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/particle.test.js site/tests/conservative.test.js site/tests/golden-conservative.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/policies/particle.js site/assets/js/policies/conservative.js \
  site/tests/particle.test.js site/tests/conservative.test.js \
  site/tests/golden-conservative.test.js site/tests/fixtures/particles.json \
  site/tests/fixtures/golden-conservative.json tools/export_web_fixtures.py \
  tests/test_web_fixtures.py
git commit -m "feat: mirror the particle prior and the conservative policy"
```

---

## Task 6: JS leaf, expectimax, and the two search arms

**Files:**
- Create: `site/assets/js/policies/leaf.js`
- Create: `site/assets/js/policies/search.js`
- Modify: `site/assets/js/engine.js`
- Create: `site/tests/search.test.js`
- Create: `site/tests/golden-search.test.js`
- Create: `site/tests/fixtures/search-vectors.json`
- Create: `site/tests/fixtures/golden-search.json`
- Modify: `tools/export_web_fixtures.py`
- Modify: `tests/test_web_fixtures.py`

**Interfaces:**
- Consumes: Tasks 2-5; Python `durak/leaf.py`, `durak/search.py`, `durak/strategies/search_policy.py`.
- Produces:
  - `leaf.js`: `leafProfileAfterN(state, player, nplies, kinds, cards, handP, handO, hypoDeck, weights) -> number`, `pliesAfter(state, player, nplies, inKinds, inCards, handP, handO, hypoDeck, outKinds, outCards) -> number`, `replyCardsIn(hand, trump, target) -> number[]`.
  - `search.js`: `truthParticles(state, opponent) -> number[][]`, `deckHypotheses(state, particles, observer, rngState) -> {decks, rngState}` where each deck is the compact pile of width `unseen.length - handSize` (the unseen cards the hypothesized hand does not claim, in one shared shuffled order; no padding); `expectimax(state, player, particles, hypoDecks, weights, depth) -> action`; `policySearch(state, player, infoMode) -> action`.
  - `search-vectors.json`: `{ "cases": [ { "state", "infoMode", "rngP1", "action" } ] }`.
  - `golden-search.json`: games with `SEARCH_UNIFORM` / `SEARCH_INFORMED`.

- [ ] **Step 1: Write the failing tests**

`site/tests/search.test.js`:

```js
test("fixed search vectors match python", () => {
  // For each case: fromCanonicalState, call policySearch(state, 1, infoMode),
  // assert the packed action equals c.action.
});

test("search does not modify the state", () => {
  // canonicalState before and after policySearch at both info modes.
});

test("deck hypotheses are the compact pile", () => {
  // From a fixed state and particle set, assert each hypothesized deck has width
  // unseen.length - handSize, contains only cards the particle's assumed hand does
  // not claim, and carries no padding.
  // Then assert the chosen action matches the Python action produced from the same pile.
});
```

Do not invent a "construct an exact tie" test; exact leaf-value ties are rare and the test would be flaky. The strict `>` tie-break is one line, and the parity vectors plus the compact-pile vector are the gate.

`site/tests/golden-search.test.js`: same replay loop.

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/search.test.js site/tests/golden-search.test.js`
Expected: FAIL.

- [ ] **Step 3: Implement the leaf and search mirror**

Port `durak/leaf.py` and `durak/search.py` function for function. Preserve:

- the five differential terms and their signs;
- `HIGH_RANK=5`;
- the acting player's own plies maximised and the opponent's plies averaged;
- the strict `>` tie-break;
- `RESPONSE_CAP=64` raising rather than truncating;
- the per-particle `hypo_decks`; the search never reads `state.deck` directly except through `deckHypotheses`;
- depth 2 and weights `(3.0, 2.0, 0.5, 0.3, 0.5)`.

**The Python deck hypothesis is the compact pile.** `_deck_hypotheses` draws one shared shuffle of the unseen set and returns, for each particle, the cards the hypothesized hand does not claim, in that order: width `n_unseen - hand_size`. `_prepare` sets `deck_len` to that width and `_refill_one` consumes from the **end**, so a refill draws the hypothesized next card. An earlier version padded each row back to `n_unseen`; `_prepare` then read the padding as cards and every refill drew card id `0`. That defect is fixed at engine v3, and the fixtures must be regenerated from the corrected engine: do not add padding, do not set the width to `n_unseen`, and do not reverse the array.

In `search.js`, the branch is the only difference between the arms:

```js
const stream = player === 0 ? state.rngP0 : state.rngP1;
if (infoMode === INFO_TRUTH) particles = truthParticles(state, opponent);
else particles = priorParticles(state, opponent, PARTICLE_COUNT, stream).particles;
const { decks } = deckHypotheses(state, particles, player, stream);
return expectimax(state, player, particles, decks, WEIGHTS, SEARCH_DEPTH);
```

Use the acting player's stream (`rngP0` or `rngP1`) as the source, but do not write it back. Extend `chooseAction` in `engine.js` with ids 5 and 6 calling `policySearch(state, player, infoMode)`.

Exporter:

- `build_search_vectors()`: 20 positions sampled from real games, with both info modes and the player's stream; emit the expected action. Include at least one position per deck and one where the two arms choose differently.
- `build_golden_search()`: 10 distinct cases: each arm vs GREEDY in both seats and both decks (2 × 2 × 2 = 8), plus SEARCH_INFORMED vs SEARCH_UNIFORM in both directions at 36 (2).

Add `tests/test_web_fixtures.py` coverage: both arms, both decks, both seats, and at least one position where the arms differ.

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/search.test.js site/tests/golden-search.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/policies/leaf.js site/assets/js/policies/search.js \
  site/tests/search.test.js site/tests/golden-search.test.js \
  site/tests/fixtures/search-vectors.json site/tests/fixtures/golden-search.json \
  tools/export_web_fixtures.py tests/test_web_fixtures.py
git commit -m "feat: mirror the leaf and expectimax search in javascript"
```

---

## Task 7: JS `SUITS` and its parity fixtures

**Files:**
- Modify: `site/assets/js/policies/particle.js`
- Modify: `site/assets/js/policies/search.js`
- Modify: `site/assets/js/engine.js`
- Create: `site/tests/suits.test.js`
- Create: `site/tests/golden-suits.test.js`
- Create: `site/tests/fixtures/suits-vectors.json`
- Create: `site/tests/fixtures/golden-suits.json`
- Modify: `tools/export_web_fixtures.py`
- Modify: `tests/test_web_fixtures.py`

**Interfaces:**
- Consumes: Task 1 Python `SUITS`, Task 6 search.
- Produces:
  - `particle.js`: `suitParticles(state, opponent, k, rngState) -> {particles, rngState}`.
  - `search.js`: `INFO_SUITS = 3`; `policySearch` branches to `suitParticles`.
  - `suits-vectors.json`: fixed `{state, k, rngState, particles}`.
  - `golden-suits.json`: games with `SUITS` in either seat.

- [ ] **Step 1: Write the failing tests**

`site/tests/suits.test.js`:

```js
test("suit prior vectors match python exactly", () => {
  // For each fixture: suitParticles arrays equal.
});

test("each particle has the true suit counts, is sorted, and comes from unseen", () => { ... });
test("suit prior is not the truth and is deterministic", () => { ... });
```

`site/tests/golden-suits.test.js`: same replay loop.

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/suits.test.js site/tests/golden-suits.test.js`
Expected: FAIL.

- [ ] **Step 3: Implement the suit prior and the branch**

Port `_suit_particles` from Task 1 exactly: suit order 0..3, partial Fisher-Yates per suit, sorted rows, no stream write-back. Add the `INFO_SUITS` branch to `policySearch`, and extend `chooseAction` in `engine.js` with id 10 calling `policySearch(state, player, INFO_SUITS)`.

Exporter:

- `build_suit_vectors()`: 8 states, `k=20`, fixed streams.
- `build_golden_suits()`: 6 distinct cases: SUITS vs GREEDY in both seats and both decks (2 × 2 = 4), plus SUITS vs SEARCH_UNIFORM at 36 in both directions (2).

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `.venv/bin/python tools/export_web_fixtures.py`
Run: `node --test site/tests/suits.test.js site/tests/golden-suits.test.js`
Run: `.venv/bin/python -m pytest tests/test_web_fixtures.py -q -n 0`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/policies/particle.js site/assets/js/policies/search.js \
  site/tests/suits.test.js site/tests/golden-suits.test.js \
  site/tests/fixtures/suits-vectors.json site/tests/fixtures/golden-suits.json \
  tools/export_web_fixtures.py tests/test_web_fixtures.py
git commit -m "feat: add the suit-only opponent to the browser engine"
```

---

## Task 8: Session controller, model worker, and the hidden-hand boundary

**Files:**
- Create: `site/assets/js/session.js`
- Create: `site/assets/js/model-worker.js`
- Create: `site/tests/session.test.js`
- Create: `site/tests/worker.test.js`
- Modify: `site/assets/js/engine.js`

**Interfaces:**
- Consumes: Task 4-7 `chooseAction`, `viewFor`, `applyAction`, `legalActions`, `PLAYABLE_STRATEGIES`.
- Produces:
  - `session.js`: `createSession({deckSize=36, opponentId, seed, decide, firstAttackerOverride=-1}) -> session`; `session.start() -> Promise<{events, view, over}>`; `session.humanMove(action) -> Promise<{events, view, over}>`; `session.view() -> view`; `session.result() -> {winner, yourHand, opponentHand, seed, opponentId, deckSize}`. `firstAttackerOverride` is a test hook only; production leaves it at `-1`.
  - `decide` is `async (stateClone, player, strategyId, infoMode) -> {action, rngP0, rngP1}`. The session passes a `structuredClone(state)`, never its live state, and **adopts the returned RNG states** before applying the action. This is required because `RANDOM` advances its stream; a worker choosing on a clone would otherwise lose that advance and the next decision would reuse the old stream.
  - `model-worker.js`: `handleModelRequest(message, choose = chooseAction) -> response`; browser entry sets `self.onmessage`.
  - Worker protocol: request `{type:"choose", requestId, state, strategyId, infoMode}`; response `{type:"action", requestId, action, rngP0, rngP1}` with RNG decimals as strings, or `{type:"error", requestId, message}`.
  - `humanMove` throws if `winner !== EMPTY` or `actingPlayer(state) !== 0`.

- [ ] **Step 1: Write the failing tests**

`site/tests/session.test.js`:

```js
test("a model action is applied until it is the human's turn", async () => {
  // decide returns the first legal action; start() applies model moves
  // until currentPlayer == 0 or the game is over.
});

test("the session adopts the worker's advanced rng state", async () => {
  // A stub decide returns {action, rngP0: "123", rngP1: "456"}.
  // After the model turn, the live state's rngP1 is 456n; the next decide
  // receives that value in its clone.
});

test("the human view never contains the opponent's hand before the game ends", async () => {
  const session = createSession({ opponentId: 3, seed: 1, decide: firstLegal });
  const { view } = await session.start();
  assert.equal(view.opponentHand, undefined);
  assert.equal("hands" in view, false);
  // Assert the view has opponentHandSize only, and no array of opponent cards.
});

test("the result reveals both hands only after the game ends", async () => { ... });

test("humanMove rejects an out-of-turn or illegal action", async () => {
  // createSession({..., firstAttackerOverride: 1}) gives the model the opening.
  // assert.rejects(session.humanMove(firstLegalAction), /not your turn/);
  // Then at the human's turn, assert.rejects(session.humanMove(-1), /illegal/).
});

test("an illegal model action is rejected loudly", async () => {
  // decide returns {action: -1}; assert the promise rejects with a message naming the action.
});
```

`site/tests/worker.test.js`:

```js
test("handleModelRequest returns the chosen action and the advanced rng", () => {
  const response = handleModelRequest({type:"choose", requestId:1, state, strategyId:2, infoMode:0});
  assert.equal(response.type, "action");
  assert.equal(response.requestId, 1);
  assert.ok(legalActions(fromCanonicalState(state), 1).includes(response.action));
  assert.equal(typeof response.rngP0, "string");
  assert.equal(typeof response.rngP1, "string");
});

test("handleModelRequest returns a structured error", () => {
  const response = handleModelRequest({type:"choose", requestId:2, state: {}, strategyId:3, infoMode:0});
  assert.equal(response.type, "error");
  assert.equal(response.requestId, 2);
});
```

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/session.test.js site/tests/worker.test.js`
Expected: FAIL.

- [ ] **Step 3: Implement the session loop and the worker**

The session owns the live state. The two entry points are deliberately different:

- `start()` validates only that the game is not over, then runs the model loop. It must be allowed to run model moves when the first-attacker rule gives P1 the opening.
- `humanMove(action)` validates `winner === EMPTY` and `actingPlayer(state) === 0`, and that `action` is in `legalActions(state, 0)`; throws named errors otherwise; applies the human action and pushes an event; then runs the model loop.

The model loop:

1. While `winner === EMPTY` and `actingPlayer(state) === 1`:
   - `const decision = await decide(structuredClone(state), 1, opponentId, infoMode)`;
   - `state.rngP0 = BigInt(decision.rngP0); state.rngP1 = BigInt(decision.rngP1);`
   - validate `decision.action` is in `legalActions(state, 1)` **after** adopting the RNG;
   - `applyAction`, push an event `{actor:1, action, kind, card}`.
2. Return the events, `viewFor(state, 0)`, and `winner !== EMPTY`.

`result()` builds the final reveal from the live state only when the game is over; otherwise throw.

`model-worker.js`:

```js
export function handleModelRequest(message, choose = chooseAction) {
  try {
    if (message?.type !== "choose") throw new Error("unsupported message type");
    const state = fromCanonicalState(message.state);
    const action = choose(state, 1, message.strategyId, message.infoMode);
    return {
      type: "action",
      requestId: message.requestId,
      action,
      rngP0: state.rngP0.toString(),
      rngP1: state.rngP1.toString(),
    };
  } catch (error) {
    return { type: "error", requestId: message?.requestId, message: String(error?.message ?? error) };
  }
}

if (typeof DedicatedWorkerGlobalScope !== "undefined" &&
    self instanceof DedicatedWorkerGlobalScope) {
  self.onmessage = (event) => self.postMessage(handleModelRequest(event.data));
}
```

The guard must be the dedicated-worker scope, not `typeof self`; `self` is `window` on the main thread, and importing this module from `game-ui.js` must not install a window `onmessage` handler. The worker receives a canonical state, not a live object, so the UI↔worker boundary is explicit and testable. The returned RNG states are the worker's post-decision stream, and the session must adopt them before the next decision.

- [ ] **Step 4: Run the tests to verify GREEN**

Run: `node --test site/tests/session.test.js site/tests/worker.test.js`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add site/assets/js/session.js site/assets/js/model-worker.js site/assets/js/engine.js \
  site/tests/session.test.js site/tests/worker.test.js
git commit -m "feat: add the session controller and model worker boundary"
```

---

## Task 9: Play page, board UI, and the worker client

**Files:**
- Create: `site/play/index.html`
- Create: `site/assets/css/play.css` (includes `--felt: #0e1a14`)
- Create: `site/assets/js/game-ui.js`
- Create: `site/assets/js/board-render.js` (pure card/board descriptors, no DOM)
- Create: `site/tests/ui-static.test.js`
- Create: `site/tests/board-render.test.js`
- Consumes assets from Task 2: `site/assets/cards/`, `site/assets/fonts/`, `site/assets/css/base.css`.

**Interfaces:**
- Consumes: Task 8 `createSession`, `handleModelRequest`, `viewFor`, `PLAYABLE_STRATEGIES`, `cardLabel`, `cardSprite`.
- Produces:
  - A page with stable element ids: `#setup`, `#opponent-grid`, `#deck-choice`, `#deal`, `#board`, `#opponent-hand`, `#table`, `#player-hand`, `#actions`, `#status`, `#model-panel`, `#result`, `#rules`, `#seed`.
  - `game-ui.js` starts the session, wires the worker, renders the view, and handles keyboard play.
  - `board-render.js`: `opponentHandDescriptors(view) -> [{kind:"back"}]` with length `view.opponentHandSize` and no card ids; `playerHandDescriptors(view) -> [{card, label, name, sprite, legal}]`; `tableDescriptors(view) -> {attacks, defenses}`.
  - `ui-static.test.js` asserts required ids (including `#seed`), `aria-live`, no external `src`, and that every referenced asset exists. It also scans CSS for `url(...)` and `@import` and rejects `http(s):` or absolute paths.
  - `board-render.test.js` asserts the opponent descriptors contain only backs, never a card id or label, before the game ends.

- [ ] **Step 1: Write the failing static test**

```js
test("the play page has the required accessible structure", () => {
  const html = readFileSync(new URL("../play/index.html", import.meta.url), "utf8");
  for (const id of ["setup","opponent-grid","deck-choice","deal","board",
    "opponent-hand","table","player-hand","actions","status","model-panel","result","rules","seed"]) {
    assert.match(html, new RegExp(`id="${id}"`));
  }
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /<button[^>]*id="deal"/);
});

test("play page assets are local and exist", () => {
  // Parse src/href; assert no "http" src; resolve every local path under site/.
});
```

- [ ] **Step 2: Run the test to verify RED**

Run: `node --test site/tests/ui-static.test.js`
Expected: FAIL with missing `play/index.html`.

- [ ] **Step 3: Build the page and the UI**

Structure:

- Setup: an opponent grid of six cards, each with name, knowledge sentence, and a measured note only where one exists. Deck segmented control (36/52). Deal pill.
- Board: opponent hand face-down, deck/trump, table pairs, player hand, action bar, status, log.
- Side panel: model name, knowledge badge, what it knows, thinking state.
- Result: outcome, revealed hand, replay/change/read method.
- Rules drawer: plain-English rules and a GitHub link.

Rendering rules:

- Cards are `<button class="card" data-card="...">` with `aria-label` from `cardName()` (for example "Ace of spades"), `background-image` from `cardSprite`, `image-rendering: pixelated`.
- The game surface uses `--felt: #0e1a14`, with `#f9f8f9` text and mint only for your turn, legal cards, and the win state.
- Legal cards get `data-legal="true"`; illegal cards are `disabled` with reduced opacity but readable.
- `Take` and `Stop` are separate buttons, shown only when legal.
- The status line is `aria-live="polite"`; the model thinking state says "Model is thinking" and does not move the board.
- The worker client wraps `handleModelRequest` in a module worker and adopts the returned `rngP0`/`rngP1` through the session's `decide` contract. If `Worker` is unavailable, show a blocking error explaining that the page must be served over HTTP; do not fall back to a synchronous search that freezes the page.
- The setup screen writes the seed to `#seed`; allow `?seed=` and `?opponent=` for reproducibility.
- `prefers-reduced-motion` removes card flights; a 200 ms presentation delay between consecutive model moves is allowed only when motion is not reduced.

- [ ] **Step 4: Run the static test to verify GREEN**

Run: `node --test site/tests/ui-static.test.js`
Expected: PASS.

- [ ] **Step 5: Browser check and screenshots**

Run: `python -m http.server 8000 -d site`
Use the `agent-browser` skill:

1. Open `http://localhost:8000/play/`.
2. Play a complete game against `GREEDY` at 36 and one against `SEARCH_INFORMED` at 36.
3. Inspect `#opponent-hand` during play: it must contain only card backs and a count, with no card ids, ranks, suits, or labels. Inspect it again after the result: the reveal is then allowed.
4. At 390×844, assert no horizontal page scroll and the hand is usable.
5. Capture the play screen at 1440×900 to `site/assets/shots/play-hero.png` and a 390 shot to `docs/design/shots/play-390.png`.
6. Record the console output and the p95 decision time from the browser performance marks (add marks around the worker round trip).

- [ ] **Step 6: Commit**

```bash
git add site/play/index.html site/assets/css/play.css site/assets/js/game-ui.js \
  site/assets/js/board-render.js site/tests/ui-static.test.js site/tests/board-render.test.js \
  site/assets/shots/play-hero.png docs/design/shots/play-390.png
git commit -m "feat: add the playable board and its worker client"
```

---

## Task 10: Brand kit, opening target, first-screen prototype, and the checkpoint

**Files:**
- Create: `docs/design/brand-kit.png`
- Create: `docs/design/opening-target.png`
- Create: `docs/design/README.md`
- Create: `site/index.html` (first screen only)
- Consume: `site/assets/css/base.css` from Task 2
- Create: `site/assets/css/site.css` (first screen only)
- Create: `site/assets/js/landing.js` (menu only)
- Create: `docs/design/shots/landing-1440.png`
- Create: `docs/design/shots/landing-390.png`

**Interfaces:**
- Consumes: `docs/DESIGN.md`, the spec's Section 8 tokens, and the assets vendored in Task 2.
- Produces: the approved visual direction and the first screen. Later tasks modify `site/index.html`, `site.css`, and `landing.js`.

- [ ] **Step 1: Generate the brand kit**

Use the image-generation tool with a prompt derived from `docs/DESIGN.md` and spec Section 8. The sheet must show:

- exact palette swatches with hex values;
- EB Garamond display and Host Grotesk body roles at their sizes;
- the neutral primary pill and the mint in-product accent;
- 16 px surface corners, hairline, raised surface;
- imagery treatment: research figure frame and browser frame;
- the wordmark treatment.

Inspect the generated sheet against the tokens. Regenerate until the palette and type roles are correct. Save to `docs/design/brand-kit.png`.

If the implementing agent has no image-generation tool, the controller generates the two references and hands the implementer the files; the implementer records that split in `docs/design/README.md`. If image generation is unavailable entirely, follow `docs/DESIGN.md`'s prototype-first fallback: state the limitation, build the static prototype first, and do not fabricate a target image.

- [ ] **Step 2: Generate the opening target**

Use the brand kit as a reference. Prompt for a complete desktop opening at 1440: header, display headline, one paragraph, two actions, key numbers, and a large browser-framed product area containing a labelled placeholder. Finished copy, no annotations, no device mockups beyond the browser frame. Save to `docs/design/opening-target.png`. Inspect against `docs/DESIGN.md`; regenerate on a material departure.

- [ ] **Step 3: Build the first-screen prototype**

`site/index.html` contains only the header and hero, with the **final** copy from spec 7.7 — the headline, paragraph, two actions, trust caption, and key numbers are written, not lorem ipsum — and the framing from the target. `base.css` (from Task 2) supplies the tokens, reset, type scale, header, and footer primitives. `site.css` contains the hero. Use a labelled `<div class="product-frame" data-placeholder="true">` for the product area.

`landing.js` implements only the mobile menu toggle (button with `aria-expanded`, Escape closes). No FAQ yet.

- [ ] **Step 4: Render and compare at both widths**

Run: `python -m http.server 8000 -d site`
Use the `agent-browser` skill:

1. Open `http://localhost:8000/` at 1440×900 and 390×844.
2. Capture full-page and first-screen shots to `docs/design/shots/landing-1440.png` and `landing-390.png`.
3. Compare to the target: layout family, dominant alignment, headline breaks, spacing, hierarchy, no clipping, no horizontal scroll.
4. Fix and re-capture.

- [ ] **Step 5: Commit and stop for the checkpoint**

```bash
git add docs/design site/index.html site/assets/css/site.css site/assets/js/landing.js
git commit -m "feat: establish the site identity and the first screen"
```

Report to the controller with the two screenshots and the target. **Stop. The controller shows the owner and waits for approval before Task 11.** Do not build the remaining landing sections in this task.

---

## Task 11: Full landing page, real hero, and static quality gates

**Files:**
- Modify: `site/index.html`
- Modify: `site/assets/css/site.css`
- Modify: `site/assets/js/landing.js`
- Replace: `site/assets/figures/*` if the selected figures change
- Create: `site/assets/shots/play-hero.png` if Task 9 did not
- Create: `site/tests/static.test.js`
- Create: `site/tests/contrast.test.js`
- Create: `docs/design/shots/landing-final-1440.png`
- Create: `docs/design/shots/landing-final-390.png`

**Interfaces:**
- Consumes: Task 10 approved identity and first screen; Task 9 real play screenshot.
- Produces: all ten spec sections, a real hero screenshot, and the static/contrast gates.

- [ ] **Step 1: Write the failing static and contrast tests**

`site/tests/static.test.js`:

```js
test("the landing has all ten sections and six FAQ items", () => {
  // ids: header, hero, stack, features, process, quotes, opponents, faq, closing, footer
  // six <details> in #faq.
});

test("the hero uses the real play screenshot, not the placeholder", () => {
  // #hero img[src] ends with "shots/play-hero.png"; no data-placeholder remains.
});

test("every internal link resolves and every external link is allowlisted", () => {
  // relative href/src resolve under site/; external href starts with
  // "https://github.com/dimassaa/durak-information-value"; no external src.
});

test("the opponent columns list exactly the six playable models", () => {
  // RANDOM, GREEDY, CONSERVATIVE, SEARCH_UNIFORM, SEARCH_INFORMED, SUITS.
});

test("the copy contains the published headline numbers and no invented rating", () => {
  // "+0.0748", "+7.48", "53,024", "1.94e-66", "Kenney" present.
  // "SUITS" is described as "knows the suits only" and "new, not benchmarked".
  // No testimonial from a named person; no price; no model-strength rating.
});
```

`site/tests/contrast.test.js`:

```js
const pairs = [
  ["#f9f8f9", "#000000", "body"],
  ["#e5e5e4", "#000000", "body"],
  ["#d6d6d5", "#000000", "body"],
  ["#f9f8f9", "#0b0b0b", "body"],
  ["#d6d6d5", "#0b0b0b", "body"],
  ["#fcfcfd", "#1c1c1c", "body"],
  ["#040404", "#efedef", "body"],
  ["#f9f8f9", "#0e1a14", "body"],   // felt text
  ["#6ee3ad", "#0e1a14", "display"] // in-product accent
];

test("every token text pairing clears WCAG AA", () => {
  // Compute the WCAG ratio for each pair; assert >= 4.5 (body) or >= 3 (large/display).
});

test("every token text pairing clears the APCA floor", () => {
  // Implement APCA 0.1.9 per the reference; assert Lc >= 75 body, >= 60 larger, >= 45 display.
  // Record the computed values in the test output.
});
```

`play.css` already defines `--felt: #0e1a14` from Task 9; the contrast test reads that token. If a pair fails, change the token, not the threshold.

- [ ] **Step 2: Run the tests to verify RED**

Run: `node --test site/tests/static.test.js site/tests/contrast.test.js`
Expected: FAIL with missing sections/assets.

- [ ] **Step 3: Build the remaining sections**

Follow spec 7.7 exactly. Use the approved identity. Content rules:

- Hero numbers: +0.0748 points (+7.48), 53,024 paired games, p=1.94e-66, with a link to the method.
- Features: *One search, two beliefs* with `advantage_against_each.png` or `matchup_matrix.png`; *The game is decided after the draw pile empties* with `phase_profile.png`; *Play the policies behind the headline* with the real play screenshot.
- Quotes: three sentences that appear **verbatim** in the current `README.md`, attributed to "The study", linked to the source:
  - "The value of information is concentrated in asymmetry, not in the knowledge itself."
  - "The information margin is not the same thing as the strength margin, and the two are reported separately throughout."
  - "The opening is nearly irrelevant; the game is decided once nobody can draw."
  No avatars. "It pays six times more…" and "A stronger evaluation therefore produced a smaller headline" are withdrawn with the v2 results and must not be used.
- Opponents: the three-column ladder. Only the measured value-of-information gaps, labelled "Knowing your hand was worth +0.0138 against GREEDY", +0.0029 against CONSERVATIVE, +0.0002 against RANDOM, and +0.0748 against SEARCH_UNIFORM. `SEARCH_INFORMED` has no gap; `SUITS` is "new, not benchmarked". In the third column, label `SUITS` explicitly **"knows the suits only"** and `SEARCH_INFORMED` **"knows the whole hand"**, so the column cannot imply that `SUITS` knows ranks. Mark "Start here" on the fair-game column. If the copy says the effect pays against every opponent, it must name the study's six opponents in the gap table (`SEARCH_UNIFORM`, `GREEDY`, `AUTO_DEFEND`, `CONSERVATIVE`, `RANDOM`, `CHEATER_DOC`); `AUTO_DEFEND` and `CHEATER_DOC` are not playable; their gaps are positive (`AUTO_DEFEND` +0.0069, `CHEATER_DOC` +0.0379).
- FAQ: six questions from spec 7.7.
- Closing and footer: Play and GitHub actions, licence, Kenney credit, no cookies/analytics.
- Hero: replace the placeholder with `site/assets/shots/play-hero.png` inside the browser frame. Keep the approved composition.

- [ ] **Step 4: Run the static and contrast tests to verify GREEN**

Run: `node --test site/tests/static.test.js site/tests/contrast.test.js`
Expected: PASS. Record the contrast values in the stage report.

- [ ] **Step 5: Browser QA at both widths**

Run: `python -m http.server 8000 -d site`
Use the `agent-browser` skill:

1. Capture full-page and first-screen at 1440×900 and 390×844.
2. Complete a keyboard-only game from the landing Play action.
3. Check console on both pages.
4. Stage exactly what the Pages workflow publishes, not the whole repo site:
   ```bash
   rm -rf /tmp/opencode/pages && mkdir -p /tmp/opencode/pages/durak-information-value
   cp -r site/index.html site/play site/assets /tmp/opencode/pages/durak-information-value/
   python -m http.server 8001 -d /tmp/opencode/pages
   ```
   Open `http://localhost:8001/durak-information-value/`, click every nav link and the Play action, start a game, and make at least one model move so the worker loads. Assert no 404, no worker error, and no request outside the subpath origin.
5. Record any issue with file:line.

- [ ] **Step 6: Commit**

```bash
git add site/index.html site/assets/css/site.css site/assets/js/landing.js \
  site/assets/figures site/assets/shots site/tests/static.test.js site/tests/contrast.test.js \
  docs/design/shots
git commit -m "feat: complete the landing page with the real play screen"
```

---

## Task 12: Deployment, README, and the stage gate

**Files:**
- Create: `.github/workflows/pages.yml`
- Modify: `README.md`
- Modify: `IMPROVEMENTS.md`

**Interfaces:**
- Consumes: all prior tasks.
- Produces: a Pages workflow that tests before deploying; README play link and Kenney credit; updated test count; deferred-minor record.

- [ ] **Step 1: Add the Pages workflow**

```yaml
name: pages
on:
  push:
    branches: [master]
    paths: ["site/**", ".github/workflows/pages.yml"]
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
      - run: node --test site/tests/
  deploy:
    needs: test
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - name: Stage the runtime site without tests or package metadata
        run: |
          mkdir -p _site
          cp -r site/index.html site/play site/assets _site/
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: _site
      - id: deployment
        uses: actions/deploy-pages@v4
```

- [ ] **Step 2: Update the README**

Add a "Play in the browser" section near the top:

- URL: `https://dimassaa.github.io/durak-information-value/`
- Local: `python -m http.server -d site 8000`, then `/play/`
- Opponent list and the information ladder in one line.
- Credit: "Card sprites: Kenney Playing Cards Pack (CC0), kenney.nl".
- Note that the site is a JS mirror verified against Python fixtures, and that `SUITS` is new and not benchmarked.

Update:

- Every pytest count in the README (badge, Quick Start, Tech Stack table, Testing section) from the real count. Run `.venv/bin/python -m pytest --collect-only -q -n 0 | tail -1` and parse the leading integer, not the whole string. Do not include Node tests in that number; add a separate line: `node --test site/tests/`.
- The Project Structure block: add `site/`, `tools/`, `docs/design/`.

- [ ] **Step 3: Record deferred minors**

Append every deferred minor from Tasks 1-11 to `IMPROVEMENTS.md` with a date and a one-line consequence. Do not silently drop any. The two earlier Python defects — padded deck hypotheses and slot-indexed marginals — are already fixed at engine v3; do not record them as behaviour the browser must reproduce. The fixtures are generated from the corrected Python, so `build_particle_vectors` and `build_search_vectors` pin the corrected behaviour.

- [ ] **Step 4: Run the full gates**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS, count matches the README.

Run: `node --test site/tests/`
Expected: PASS, including at least 24 golden games and the rules differential.

Run: `.venv/bin/python tools/export_web_fixtures.py && git diff --exit-code -- site/tests/fixtures`
Expected: no diff; committed fixtures are reproducible.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/pages.yml README.md IMPROVEMENTS.md
git commit -m "chore: publish the browser demo and document how to run it"
```

---

## Stage Gate and Final Review

After Task 12:

1. Run the full pytest suite and the full Node suite from the committed tree.
2. Capture the final screenshots at 1440 and 390, first screen and full page, for both pages.
3. Dispatch a fresh final reviewer over the whole branch with:
   - the spec and this plan;
   - the base and head SHAs;
   - the test evidence and screenshot paths;
   - the explicit checks: spec coverage, JS/Python parity, hidden-hand boundary, SUITS isolation, latency, accessibility, subpath links, README claims, and fabricated content.
4. Fix only Critical/Important findings in one wave, then run a scoped re-review.
5. Park every residual with a written ruling and record it in `IMPROVEMENTS.md`.
6. Delete the scratch workspace and report the stage summary to the owner.

## Self-Review Notes

- **Spec coverage:** every spec section maps to a task: SUITS (1), JS engine (2-7), session/worker (8), game UI (9), identity/first screen (10), landing/quality gates (11), deployment/docs (12), final review (stage gate).
- **Type consistency:** state fields are camelCase everywhere; Python names remain snake_case; `canonicalState`/`fromCanonicalState` are the only serialization boundary; policies share the `(state, player, ...)` shape (`policySearch` adds `infoMode`); only `policyRandom` mutates the RNG, and the session adopts the worker's RNG result; `chooseAction` is the only dispatch point.
- **Fixture ownership:** each task writes its own fixture file; no two tasks edit the same fixture concurrently.
- **Review Focus coverage:** arbitrary human moves (Task 3), hidden hand (Task 8, 9), latency (Task 8, 9), subpath (Task 11, 12), false claims (Task 1, 10, 11).
- **Proportion:** the plan names interfaces and test assertions; it does not paste the rules, leaf, or search bodies, which the implementer ports from the named Python files under the parity gate.
