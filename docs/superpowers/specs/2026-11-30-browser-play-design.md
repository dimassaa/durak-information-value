# Browser Play Against the Models: Design

**Date:** 2026-11-30
**Status:** Approved; active after the model-defect correction (2026-12-05)
**Supersedes:** The "out of scope" ruling on web application / human play in
`docs/superpowers/specs/2026-10-05-durak-information-value-design.md` (Section 2.2).
Everything else in that document remains in force.

---

## 1. Intent

The repository answers one question: **how much is perfect knowledge of the opponent's hand
worth in two-player Durak?** Its models are published as win rates and intervals, but a reader
cannot feel the difference between a model that infers a hand and one that reads it.

This project adds a public, static website with two jobs:

1. A landing page that states the finding, shows the evidence, and sends the reader into the
   game.
2. A playable page where a human plays the repository's own policies in the browser, choosing
   an opponent whose information set is shown before the deal.

The site is a demonstration of the study, not a new experiment. It may not invent numbers,
people, or claims. Every published figure on it traces to `README.md`, `analysis/data/`, or
`assets/figures/`.

The source request, quoted from the project's lineage, is:

> If anyone would like to add the option to play against these models in a browser, or perhaps
> include a model that for instance only knows the suits of the opponent's cards, please feel
> free to open a PR.

Both halves are in scope: browser play against the existing models, and one new model that
knows only the suits of the opponent's hand.

## 2. Goals

- A reader can play a complete game against `GREEDY`, `RANDOM`, `CONSERVATIVE`,
  `SEARCH_UNIFORM`, `SEARCH_INFORMED`, or `SUITS` at 36 or 52 cards, with no server and no
  account.
- The browser game enforces the same rules as `durak/rules.py`, and the policies make the same
  decisions as their Python counterparts. This is proven, not asserted: JS replays exported
  Python games move for move and must match.
- `SUITS` is a real Python strategy with tests, not a browser-only costume. It is registered and
  playable, but it is **not** added to the published tournament and no existing published number
  changes.
- The landing page follows the visual identity and section order of `docs/DESIGN.md`, using only
  honest content: the real stack, the real figures, the study's own statements, and the real
  opponents.
- The site is deployable to GitHub Pages from a subpath, with no CDN, no analytics, and no
  external runtime.
- The Kenney Playing Cards Pack is used for the cards and credited in `README.md` and the site
  footer. The pack is CC0; attribution is requested by the author, not required by the licence.

## 3. Non-goals

- No backend, database, accounts, leaderboards, matchmaking, or multiplayer.
- No port of `AUTO_ATTACK`, `AUTO_DEFEND`, `CHEATER_DOC`, `ORACLE`, or `ORACLE_UNIFORM`.
- No change to the published dataset, figures, reports, or headline; no re-measurement.
- No new rule variants: the game plays the repository's podkidnoy rules only.
- No localisation. The site is English, matching the repository.
- No tracking, cookies, or third-party requests.
- No offline `file://` target. ES modules and Web Workers require an HTTP origin; local use is
  `python -m http.server` and production is GitHub Pages.

## 4. Anti-goals

The following would make the work a failure even if it technically runs:

- A JS engine that "mostly" agrees with Python. A single silent divergence makes the demo a
  different game and discredits the study.
- Lowering particle count, search depth, or deck size to make the browser fast, while still
  labelling the opponent `SEARCH_INFORMED`.
- Fabricated testimonials, customer logos, prices, or user counts to fill the landing template.
- Presenting `SUITS` as a measured result before it has been measured.
- A build step, package manager runtime, or CDN introduced into the published page.

## 5. Constraints

- Python is normative. `durak/` stays the single source of truth for rules, strategies, RNG, and
  constants.
- The JS port is a mirror, not a fork. A divergence is a defect in the mirror.
- The site is static: HTML, CSS, ES modules, local images and fonts. No bundler, no framework,
  no runtime dependency.
- Node is used only for tests and local tooling. Node is not required to serve the site.
- The published site must work under a repository subpath
  (`https://<owner>.github.io/durak-information-value/`). All internal URLs are relative.
- Existing Python test suite must remain green. New Python tests follow pytest conventions.
- Existing code style, comment discipline, and commit conventions apply.

## 6. Owner decisions

These are fixed; a builder should not reopen them without a new ruling.

| Decision | Value |
|---|---|
| Runtime | Static site; engine and policies ported to JS |
| Opponent roster | `GREEDY`, `RANDOM`, `CONSERVATIVE`, `SEARCH_UNIFORM`, `SEARCH_INFORMED`, `SUITS` |
| SUITS | Real Python strategy (`InfoMode.SUITS`, `StrategyId 10`) and mirrored in JS |
| Site scope | Landing page + separate `/play` page |
| Language | English |
| Deck | 36 by default; 52 selectable in game setup |
| Seat | Human is P0; the engine's first-attacker rule decides who opens |
| Hero image | A real screenshot of the built game in a browser frame |
| Card art | Kenney Playing Cards Pack, local, credited |

## 7. Architecture

### 7.1 Repository layout

```
site/
  index.html                 landing page
  play/index.html            game page
  assets/
    cards/                   extracted Kenney "Cards (large)" PNGs + LICENSE.txt
    fonts/                   self-hosted EB Garamond and Host Grotesk (OFL)
    figures/                 copies of the committed research figures used by the page
    css/base.css             tokens, reset, type, header, footer
    css/site.css             landing sections
    css/play.css             game surface and board
    js/
      cards.js               card encoding, labels, sprite lookup
      rng.js                 splitmix64, next_below, streams, seed derivation
      rules.js               state shape, deal, legal actions, apply action, invariants
      engine.js              game loop, policy dispatch, public session API
      session.js             pure session controller: human move, model turns, views
      policies/
        basic.js             RANDOM, GREEDY
        particle.js          unseen set, uniform prior, suit-constrained prior, marginals
        conservative.js      CONSERVATIVE
        leaf.js              leaf arithmetic
        search.js            expectimax, SEARCH_UNIFORM, SEARCH_INFORMED, SUITS
      model-worker.js        Web Worker wrapper around policy selection
      game-ui.js             play page DOM binding and rendering
      landing.js             navigation, FAQ, mobile menu
  tests/                     node --test suites and committed JSON fixtures
  package.json               private, type=module, test script; no dependencies
tools/
  export_web_fixtures.py     Python -> JSON golden games for JS parity
.github/workflows/pages.yml  test, then deploy site/ to GitHub Pages
```

`site/` is served as-is. There is no `dist/`, no hashing step, and no generated CSS.

### 7.2 The parity contract

The JS engine is accepted only if it reproduces Python on fixed inputs.

**Fixture generation.** `tools/export_web_fixtures.py` uses the real Python engine to play a
panel of complete games. For each game it records:

- deck size, both strategy ids, both info modes, run seed, pairing index, game index;
- the ordered list of packed actions, reconstructed from level-3 telemetry
  (`action_type`, `card_id`) or from a direct step loop;
- the winner and final hand sizes.

The exporter uses exactly the production settings: `throwin_defense_ranks=true`,
`soft_penalty_lambda=0`, `MEMORY_PLY` default, `SEARCH_DEPTH=2`, `PARTICLE_COUNT=100`. It must
fail loudly if any of those differ from the values it stamps into the fixture file.

**Panel.** At least 24 games, covering:

- every one of the six opponents as P1 against `GREEDY` as P0, and the reverse seat order;
- both deck sizes;
- `SEARCH_INFORMED` against `SEARCH_UNIFORM` in both directions;
- `SUITS` against each of `GREEDY` and `SEARCH_UNIFORM`;
- at least one game that reaches an empty draw pile and one that ends by a take.

**JS replay.** The test starts each game from the same seed and coordinates, plays it through the
JS engine with the JS policies, and asserts the action list and winner match exactly. A mismatch
fails with the first divergent index, the state at that point, the expected action, and the
actual action.

**Rules differential for arbitrary human moves.** Full-game replay proves only the moves the
policies happened to choose. A human may choose any legal action, including branches no policy
visits, so the exporter also emits a state-transition fixture:

- a canonical JSON state (Section 7.2.1), the ordered legal-action list, and the canonical
  resulting state for every legal action;
- states sampled from the golden games, plus constructed edge positions covering: opening
  attack, throw-in, throw-in cap, defense-rank throw-in, beat, voluntary take, forced take, stop,
  a last-card attack win, a last-card beat win, an empty draw pile, a redeal-cap fallback, and
  both deck sizes.

The JS test reconstructs each state, asserts the legal-action list and its order, applies every
action, and compares the resulting canonical state. This is the test that makes "same rules for
the human" true rather than plausible.

**7.2.1 Canonical state JSON.** The shared state shape is the engine's play state, with variable
arrays truncated to their live counts and research telemetry excluded:

```
deckSize, initialDeck, deck[0..deckLen), deckLen,
trump, trumpCard, attacker, roundIdx, winner, redeals,
hands[2][0..handSize), handSizes[2],
discard[0..discardLen), discardLen,
tableAttacks[0..tableAttackCount), tableAttackCount,
tableDefenses[0..tableDefenseCount), tableDefenseCount,
bothHaveTrumps, firstAttackerRandomFallback,
flagRedealsExceeded, lastTakeVoluntary, throwinDefenseRanks,
rngState, rngP0, rngP1
```

`distinctHypothesesSum` and `searchDecisions` are research telemetry and are excluded; they do
not affect the rules. RNG values are decimal strings because they exceed 2^53. The Python
exporter and the JS engine both sort object keys and truncate arrays before comparison, so a
diff names the first field that differs.

**Coverage of hard branches.** The JS policy tests additionally include direct unit cases for:

- `next_below` rejection and bounded draws against Python-generated vectors;
- deal output for fixed seeds;
- legal-action ordering (tie-break depends on it);
- the uniform prior's exactness (size, unseen set, sorted rows);
- the suit-constrained prior's exact suit counts;
- `CONSERVATIVE`'s take/beat and trump-reserve branches;
- the search's tie-break and the "acting player maximises, opponent averages" plies.

The parity suite is the gate. A change to either engine that is not accompanied by regenerated
fixtures and a green replay is rejected.

### 7.3 Python: the SUITS strategy

**Definition.** `SUITS` knows the exact multiset of suits in the opponent's *current* hand. It
does not know the ranks. It knows nothing else the uniform-prior arm does not already know.
The observation is refreshed at every decision, including after takes and draws.

**Prior.** The candidate set is the unseen set already used by the particle filter. Within that
set, hypotheses are drawn uniformly from all hands of the correct size whose suit counts equal
the observed counts. This is the uniform prior conditioned on the suit multiset, not a heuristic
guess. Every hand consistent with the observation is equally likely.

**Implementation.** Add `InfoMode.SUITS = 3` and `StrategyId.SUITS = 10`. Add a
suit-constrained particle draw in `durak/opponent.py` (or `search_policy.py` if the draw needs
the state), and a third branch in `policy_search`:

```
if info_mode == INFO_TRUTH:      # existing
elif info_mode == INFO_SUITS:    # new
else:                            # existing uniform prior
```

The two existing arms keep their exact code paths. The deck-hypothesis construction, the
expectimax call, the evaluation weights, the depth, the tie-break, and the action ordering are
unchanged and shared by all three modes.

**Determinism.** The suit-constrained draw consumes the player's RNG state in a fixed order:
suit 0 to 3, each a partial Fisher-Yates over the unseen cards of that suit. The chosen cards are
sorted into the canonical particle order. The existing search arms read the acting player's
stream state but do **not** write the advanced state back into `state.rng_p0/rng_p1`; `SUITS`
must behave the same way, and the behaviour is pinned by a test. A changed stream protocol would
change every later decision in the game and break parity.

**Registration and scope.** Add to `durak/strategies/registry.py`
(`_POLICIES[10] = policy_search`, `_NAMES[10] = "SUITS"`), export the constants, and extend
`choose_action` with id 10.

`durak/runner.py::info_modes_for` must also map id 10 to `InfoMode.SUITS`. Today every
unrecognised id falls through to `InfoMode.NONE`, which would make a runner-driven `SUITS` game
silently run the wrong branch while its manifest says `SUITS` — exactly the silent mislabel the
parity suite exists to catch. The exporter uses the production mapping, not a hardcoded one, and
a test asserts the mapping for all registered ids.

Do **not** add `SUITS` to the published tournament grid, the README headline, or any existing
dataset. Do not renumber any id.

**Version stamps.** The corrected engine is `ENGINE_VERSION = 3`. `SUITS` adds a previously
unregistered id and must leave every existing policy's decisions untouched; tests must pin that,
and the change must not bump the engine to 4. If a reviewer demonstrates any behavioural change
to ids 0-9 on fixed seeds, the ruling is reversed and the version is bumped again.

**Tests.** New pytest coverage must assert:

- every particle has the exact suit counts of the true opponent hand;
- every particle is drawn from the unseen set, has the correct size, and is sorted;
- the prior is not the truth: on a position with more than one consistent hand, the particle
  set contains at least two distinct hands;
- rank information is not smuggled in: two opponent hands with the same suit counts but
  different ranks produce the same prior distribution over the candidate set (statistically, over
  a fixed seed the support is identical; the true hand is not forced into the set);
- the same RNG state produces the same particles;
- the policy returns only legal actions across the legality suite;
- ids 0-9 produce byte-identical decisions on a fixed panel after the change;
- `runner.info_modes_for` maps id 10 to `InfoMode.SUITS` and every other registered id to its
  existing mode.

### 7.4 JS engine scope

The JS engine implements only what the six opponents need:

- deck sizes 36 and 52, ranks 6..14 and 2..14;
- the repository's rules: six-card hands, bottom-card trump, redeal cap, first-attacker rule,
  win-before-refill, take/stop resolution, throw-in cap and rank match, defense-rank variant
  fixed to `true`, round cap;
- the three RNG streams and the exact seed derivation;
- `RANDOM`, `GREEDY`, `CONSERVATIVE`, `SEARCH_UNIFORM`, `SEARCH_INFORMED`, `SUITS`;
- particle filter: unseen set, uniform prior, suit-constrained prior, marginals;
- leaf arithmetic and expectimax at depth 2 with 100 particles;
- evaluation weights `(3.0, 2.0, 0.5, 0.3, 0.5)` and `HIGH_RANK = 5`.

The engine exposes a small session API:

```
createGame({ deckSize, opponentId, seed? }) -> state
legalMoves(state) -> [{ action, kind, card, label }]
applyMove(state, action) -> state
currentPlayer(state) -> 0 | 1
isOver(state) -> boolean
viewFor(state, player) -> public view
```

The public view for the human never contains the opponent's hand. The full state stays inside
the engine and the worker.

### 7.5 Model decisions and responsiveness

Model moves run in a module Web Worker. The UI sends a full serialized state plus the opponent's
strategy id and info mode; the worker returns a packed action or a structured error. This keeps
the main thread free during a 100-particle depth-2 search, including on a throttled phone.

While the worker is thinking, the board shows a thinking state and disables only actions that
would race the model, not unrelated controls. A worker failure surfaces as a recoverable error
with a retry; it must not leave the game silently stuck.

Performance is a gate, not an aspiration. On the reference machine (Chrome stable, 1440×900,
2020-era laptop) the p95 decision time for the heaviest opponent must be:

- **≤ 250 ms** unthrottled;
- **≤ 750 ms** with 4× CPU throttling;
- **1,500 ms is the hard ceiling.** If the full-fidelity search cannot meet it, the stage is
  blocked and the owner decides. The particle count and depth are not silently reduced.

Optimisation is in scope inside those limits: typed arrays, reusable buffers, no allocation in
the inner loops, precomputed legal-action lists, and an early exit when a single legal action
exists. The thresholds and the measured numbers are recorded in the stage report.

The worker is a thin adapter. Policy correctness lives in the engine and is tested without the
worker. The adapter gets one protocol test.

### 7.6 Game flow

1. Setup: choose an opponent and a deck. The model card states what that opponent knows, in one
   sentence, and whether its strength is measured.
2. Deal: the engine shuffles, deals, applies the redeal rule, and selects the first attacker.
3. Play: the engine lists legal moves. The UI maps card clicks to the matching action and shows
   buttons for cardless moves (`Take`, `Stop`). The human may act only when the engine says it
   is their turn.
4. Model turn: the worker chooses; the engine applies; repeat until the human's turn or game
   over. A model may act several times in a round.
5. Result: win or loss, the opponent's revealed hand, the final table, and a short explanation
   of what the opponent knew. Actions: play again, change opponent, read the method.
6. A rules drawer explains the exact rules in plain English, in the page itself, and links out
   to the normative spec on GitHub (see 7.10).

The human is always seat 0. The engine's first-attacker rule decides whether they open; the UI
says who attacks first and why.

### 7.7 Landing page

Section order follows `docs/DESIGN.md`; content is adapted only where the template would require
fiction. The visual identity is described in Section 8.

1. **Header.** Wordmark, navigation (Study, Method, Play, GitHub), a Play pill, and a menu button
   that opens the same navigation at narrow widths.
2. **Hero.** Eyebrow, display headline, one paragraph, primary action "Play the models", secondary
   action "Read the finding". A large browser-framed screenshot of the real play page. A trust
   caption and the three headline numbers: **+0.0748 win-rate points (+7.48)**, **53,024 paired
   games**, **p = 1.94e-66**. The exact delta is +0.0747586, 95% CI
   [+0.0660456, +0.0832463], from 28,494 informed wins against 24,530 uniform wins. The sentence
   around them says what they mean and links to the method.
3. **Stack row.** Six text wordmarks: Python, Numba, NumPy, DuckDB, Parquet, pytest. Caption
   states that the published reports have no CDN, no web fonts, no external runtime. This is the
   honest replacement for a customer-logo cloud.
4. **Features, three alternating rows.** Each row is a real artifact plus one claim:
   - *One search, two beliefs.* Use `matchup_matrix.png` or `advantage_against_each.png`. The
     informed and uniform arms are the same function; the hand source is the only difference.
     Quote the +0.0748 gap against `SEARCH_UNIFORM`.
   - *The game is decided after the draw pile empties.* Use `phase_profile.png`. 99.95% of games
     end in the late phase; 84.7% of all games are settled by a last card the loser never
     answered.
   - *Play the policies behind the headline.* Use the real game screenshot. Six opponents across
     four information sets, one rule set. This is not the published field: the test-only drivers,
     `CHEATER_DOC`, and both `ORACLE` arms are deliberately absent, and the copy must not imply
     otherwise.
5. **Process, three steps.** *Measure* (full round-robin, both seat orders), *Bound* (oracle
   ceiling at the same depth), *Stress* (five seeds, two decks, twelve weight vectors). Each step
   has a number, a heading, and two or three lines.
6. **From the study, three quotes.** Replace testimonials with sentences that appear verbatim in
   the current `README.md`, attributed to "The study" and linked to the source section:
   - "The value of information is concentrated in asymmetry, not in the knowledge itself."
   - "The information margin is not the same thing as the strength margin, and the two are
     reported separately throughout."
   - "The opening is nearly irrelevant; the game is decided once nobody can draw."
   No avatars, no invented people, no shortened paraphrase. The earlier lines "It pays six times
   more…" and "A stronger evaluation therefore produced a smaller headline" are not in the
   corrected README; they were withdrawn with the v2 results and must not be used.
7. **Choose your opponent, three columns.** Replace pricing with the information ladder:
   - *Knows nothing*: `RANDOM`, `GREEDY`.
   - *Infers*: `CONSERVATIVE`, `SEARCH_UNIFORM`.
   - *Knows more*: `SUITS` — **knows the suits only**; `SEARCH_INFORMED` — **knows the whole
     hand**.
   Each column lists what the model sees, one measured note where one exists, and a Play action.
   The only per-opponent number allowed is the project's own value-of-information gap, labelled
   exactly as such: **"Knowing your hand was worth +0.0138 against `GREEDY`"**, and likewise
   +0.0029 against `CONSERVATIVE`, +0.0002 against `RANDOM`, and +0.0748 against
   `SEARCH_UNIFORM`. It is never presented as a model-strength rating. `SEARCH_INFORMED` is the
   informed arm itself and has no gap; `SUITS` is labelled "new, not benchmarked". If the copy
   says the effect pays against every opponent, it refers to the study's six opponents in the
   gap table — `SEARCH_UNIFORM`, `GREEDY`, `AUTO_DEFEND`, `CONSERVATIVE`, `RANDOM`, and
   `CHEATER_DOC` (all positive; `AUTO_DEFEND` +0.0069, `CHEATER_DOC` +0.0379) — not to the
   playable roster: `AUTO_DEFEND` and `CHEATER_DOC` are not playable. Mark "Start here" on the
   fair-game column, not on the strongest model.
8. **FAQ, six questions.** What Durak is; what "knowing the hand" means here; whether the browser
   game is the same engine; why `SEARCH_INFORMED` can see the human's cards; what `SUITS` knows;
   which deck and rules are used. Each answer is two to four sentences.
9. **Closing banner.** Inverted ground, one display line, two actions (Play, GitHub).
10. **Footer.** Project links, licence, Kenney credit, "no cookies, no analytics", copyright.

### 7.8 Play page

- Same header language as the landing, but compact; a back link to the study.
- Setup state: opponent grid, deck segmented control, model knowledge card, Deal button.
- Board state: opponent hand face-down, deck/trump indicator, table pairs, human hand face-up,
  action bar, status line, move log.
- Side panel: model name, knowledge badge, what it knows, thinking state.
- Result state: outcome, revealed hand, replay/change/read actions.
- Rules drawer and keyboard help.
- No layout shift when the model thinks; the board keeps its dimensions.

### 7.9 Assets and attribution

- Extract the Kenney `PNG/Cards (large)` set from `kenney_playing-cards-pack.zip` into
  `site/assets/cards/`. Keep the original filenames. Include Kenney's `License.txt` beside them.
- Use the 64×64 sprites at their native size or integer multiples; render with
  `image-rendering: pixelated` so the art stays crisp.
- Commit the source zip as provenance, or document its checksum if it is left out. The extracted
  set is what the site loads.
- Vendor EB Garamond and Host Grotesk as local WOFF2 files with their OFL licence files. No
  Google Fonts request at runtime.
- Copy only the research figures the page actually uses into `site/assets/figures/`; do not
  reference `../assets/figures/` from the site, because the deployed artifact is `site/` alone.

### 7.10 Links and the normative rules

- Internal navigation and every asset URL are relative and must resolve inside `site/`.
- External links are allowed only to the project's own GitHub repository, under
  `https://github.com/dimassaa/durak-information-value`. They use `target="_blank"` and
  `rel="noopener"`.
- The rules drawer carries a plain-English summary in the page. Its "normative rules" link points
  to the design spec on GitHub; the normative rules are not duplicated into `site/`.
- The link/asset check enforces the distinction: no absolute or external `src`; external `href`
  only under the allowlisted project prefix; every relative `href`/`src` resolves.

### 7.11 Design workflow and the first-screen checkpoint

`docs/DESIGN.md` is a design-harness prompt, and its image-first workflow is in force for the
landing page, with one adaptation required by the real product:

1. Generate a brand-kit sheet from the brief: exact palette, type roles, button and control
   treatments, corners, imagery treatment, wordmark.
2. Generate a complete desktop opening composition using that kit. The product area is a framed
   placeholder in this target image, because the game does not exist yet.
3. Build a static HTML/CSS prototype of the first screen at 1440 and 390, using the target image
   and a clearly labelled placeholder in the browser frame. Capture both widths.
4. **Stop and show the owner the plan, the brand kit, and the rendered first screen.** Wait for
   approval before building the rest of the landing.
5. Build the engine and the game page. Capture the real play screen and replace the placeholder
   in the approved composition. The composition and identity do not change; only the content of
   the frame becomes real.
6. Build the remaining sections and finish without further stops.

The checkpoint is about the landing page, not about the engine. Engine work may proceed in
parallel with the checkpoint only if it touches no landing files, per the parallel work contract.

## 8. Visual identity

The identity is `docs/DESIGN.md`'s look, applied to this subject. The page is an editorial
black-and-ivory surface; the product is the only place with full colour.

**Ground and text.** Page `#000000`; alternate ground/surface `#0b0b0b`; primary text
`#f9f8f9`; secondary `#e5e5e4`; muted `#d6d6d5`; inverse ground `#efedef`; inverse text
`#040404`; hairline `#1d1d1d`; accent `#6ee3ad`; primary action fill `#1c1c1c`; action label
`#fcfcfd`.

**Accent discipline.** The accent is a product colour. On the landing page it appears only
inside product imagery, the knowledge ladder, or a single in-product state; the main action is
the neutral `#1c1c1c` pill. The page does not become a mint-themed SaaS page.

**Type.** Display: EB Garamond, weight 500, 96px at 1440 and 72px at 390, tight leading, explicit
line breaks. Body: Host Grotesk, 16px, generous leading. A small caps/uppercase label face for
eyebrows and metadata. Few sizes, clear steps; one size leads each screen.

**Shape and depth.** 16px surface corners; pill controls; one light, consistent shadows and rims;
raised cards on the surface ground. No dividers; grouping comes from space and shared edges.

**Layout.** 1200px container, 24px page margins both sides at every width. Section padding
96/64 at 1440 and 64/48 at 390. One background. The first screen states what the page is in real
text.

**Imagery.** Real figures and a real screenshot, framed and cropped for their role. No 3D renders,
because none exist; the design's "3D renders" note is overridden by the "use the assets you have"
floor. Screenshots use a browser frame; research figures use a hairline surface frame. No
invented photography.

**Game surface.** A deep, near-black green table inside the black shell, with the coloured Kenney
cards as the only saturated element. Mint marks your turn, legal cards, and the win state. Every
text-on-felt pairing must clear the contrast floors below.

## 9. Accessibility and quality floors

- WCAG 2 AA: 4.5:1 for normal text, 3:1 for large text, measured on the rendered colours.
- APCA: Lc 75 for fluent body text, Lc 60 for larger content, Lc 45 for large display. Record
  both instruments separately; an APCA result is not a WCAG claim.
- Full keyboard play: every card and control reachable, visible focus, no drag-only action, no
  keyboard trap. A keyboard-only game must be completable.
- Status changes announced with `aria-live`; the thinking state is not a silent freeze.
- `prefers-reduced-motion` removes card flights and non-essential transitions while preserving
  the finished state.
- Touch targets at least 44×44 CSS px; the hand stays usable at 390px.
- No horizontal page scroll at 390px. The hand may scroll within its own region.
- No layout shift when the model thinks, when the log grows, or when a card is played.
- Contrast and keyboard evidence recorded in the stage report, with commands or checks that can
  be repeated.

## 10. Testing and evidence

**Python**

- Existing suite green.
- New `SUITS` tests as listed in 7.3.
- Fixture exporter is deterministic: regenerating the committed fixtures produces byte-identical
  files.
- Fixture coverage test: every required strategy, seat, and deck appears; the panel includes the
  required endgame cases.
- The test count in `README.md` and its badge are updated from the actual suite, not guessed.
  Node tests are reported separately and never folded into the pytest count.

**JavaScript**

- `node --test site/tests` green.
- Parity: every golden game matches exactly, action for action, including winner.
- Rules differential: every sampled state's legal-action list and every action's resulting
  canonical state match Python.
- RNG vectors, deal vectors, legal-action ordering, prior exactness, suit-prior exactness,
  conservative branches, search tie-break.
- Worker protocol test.
- A static link/asset check: every relative `href`/`src` resolves inside `site/`; external links
  are allowed only under the project GitHub prefix; no external `src`.
- Copied research figures are byte-identical to their sources in `assets/figures/` (sha256
  comparison), so the landing cannot drift from the published figures.
- A contrast check computes the token pairings and asserts the floors.

**Browser**

- Full manual game against each of the six opponents, at least one at 36 and one at 52.
- 1440×900 and 390×844 screenshots of the landing and play pages, first screen and full page.
- Keyboard-only game to completion.
- Console clean on both pages.
- Deployed-path check: serve `site/` under `/durak-information-value/` and verify all routes and
  assets load.

## 11. Deployment

- `.github/workflows/pages.yml` runs the Node tests, then uploads `site/` as the Pages artifact.
  A failed parity test blocks deployment.
- Pages source is GitHub Actions. The owner enables it once in repository settings.
- `README.md` gains a "Play in the browser" section with the expected Pages URL, the local
  command (`python -m http.server -d site`), the opponent list, and the Kenney credit.
- If Pages is not enabled, the link is still correct for the documented URL; the README says the
  site is deployed from `site/` by the workflow.

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| JS rules or policies drift from Python | Golden full-game parity on both seats, both decks, all six strategies; CI blocks deploy; first divergent move is reported with state |
| Search blocks the UI on phones | Model decisions run in a Web Worker; thinking state; measure p95 under CPU throttling and report it |
| The port silently drops a rule branch | Rules differential over sampled and constructed states, every legal action, resulting state compared; plus unit cases for takes, empty draw pile, throw-ins, and the last-card win |
| Subpath hosting breaks links | Relative URLs only; serve under the real subpath before declaring done |
| Landing invents content | No testimonials/prices/logos as facts; quotes attributed to the study; every number traced |
| `SUITS` contaminates the published study | Not in the tournament grid or headline; existing arms pinned unchanged; labelled "new, not benchmarked" |
| Fonts or sprites are fetched remotely | Vendored locally; link/asset check rejects absolute and external URLs |
| README test badge goes stale | Updated from the real count at stage close; Node suite reported separately |
| Scope outgrows a session | Parity-first task order; landing and game can land in separate stages; checkpoint after the first screen |

## 13. Acceptance criteria

1. `pytest` green, with the new `SUITS` and fixture tests; the README count and badge match the
   real number.
2. `node --test site/tests` green, including at least 24 golden games with zero mismatches and
   the rules differential over sampled and constructed positions.
3. A complete game is playable against each of the six opponents, at both deck sizes, with no
   illegal move, no stuck state, and a correct result.
4. The opponent's hand is absent from the human's view until the game ends.
5. `SEARCH_INFORMED` demonstrably uses the human's hand, and `SUITS` demonstrably uses only suit
   counts; both are stated in the UI.
6. The landing page follows the section order and identity, with real figures and no invented
   social proof or pricing.
7. 1440 and 390 screenshots exist for both pages, full page and first screen; no clipping, no
   horizontal scroll, no stranded labels.
8. Keyboard-only play is completable; contrast and APCA results are recorded; reduced motion is
   honoured.
9. The site works from `/durak-information-value/` with all assets local.
10. `README.md` links to the site and credits Kenney; `docs/` records the new spec and plan.
11. `IMPROVEMENTS.md` contains every deferred minor that matters.
12. The brand kit and the rendered first screen were shown to the owner and approved before the
    rest of the landing was built.
13. Model-move latency meets the 7.5 thresholds, and the measured numbers are recorded.

## 14. Left to the builder

- Exact copy for the landing sections, FAQ, rules drawer, and model descriptions, within the
  facts and structure above.
- Which real figure sits in which feature row, and the crop.
- The composition of the final hero screenshot and the browser frame treatment.
- CSS organisation, class naming, and the exact responsive breakpoints.
- The shape of the worker message protocol and its version field.
- The precise fixture seeds and the split of games across the panel, provided coverage in 7.2
  holds.
- The number and wording of move-log entries.
- Whether a small session-only win/loss tally is included; it must not persist or transmit.
