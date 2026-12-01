# Asset vendoring report

Date: 2026-12-01. Scope: `site/assets/`, `site/tests/assets.test.js`, and this
note. No Python, game code, or landing markup was touched.

## Cards

Extracted `PNG/Cards (large)` from the read-only source
`/home/dimass/opencode/durak/kenney_playing-cards-pack.zip` (Kenney, *Playing
Cards Pack*, 2020). Copied all 56 PNGs with their original filenames to
`site/assets/cards/`: the 52-card set, `card_back.png`, `card_empty.png`, and
the two jokers. The archive's `License.txt` was copied to
`site/assets/cards/LICENSE.txt` unchanged (CC0 1.0).

The sprites are 64×64 indexed PNGs; the pack has no larger raster variant.

## Fonts

Downloaded from the Google Fonts CSS API (`fonts.googleapis.com` /
`fonts.gstatic.com`), Latin subset only, and saved as WOFF2 under
`site/assets/fonts/`:

- `eb-garamond-500.woff2` — EB Garamond 500, static.
- `host-grotesk-400.woff2`, `host-grotesk-500.woff2`,
  `host-grotesk-600.woff2` — Host Grotesk. Google served one variable font
  (wght 300–800), so each static instance was produced with
  `fontTools.varLib.instancer`. The variable original is not shipped.

No TTF fallback was needed: all four faces are valid WOFF2 (`wOF2` signature).
Licence texts come from the `google/fonts` repository:

- `OFL-EBGaramond.txt` — SIL Open Font License 1.1, Copyright 2017 The EB
  Garamond Project Authors.
- `OFL-HostGrotesk.txt` — SIL Open Font License 1.1, Copyright 2023 The Host
  Grotesk Project Authors.

`site/assets/css/base.css` declares the faces with local `url()`s and no remote
or CDN reference.

## Figures

Copied from this checkout's `assets/figures/`, unchanged:

- `advantage_against_each.png`
- `phase_profile.png`
- `matchup_matrix.png`

The test recomputes SHA-256 for each copy and the source and asserts equality.

## Test output

Command: `node --test site/tests/assets.test.js` (run from the worktree root).

```
✔ every 36-card sprite exists and is a PNG (6.923532ms)
✔ every 52-card sprite exists and is a PNG (1.947885ms)
✔ the card back exists and is a PNG (0.158341ms)
✔ the Kenney CC0 licence is vendored with the sprites (0.023199ms)
✔ the self-hosted WOFF2 faces and their OFL licences exist (0.362225ms)
✔ base.css references only local assets that exist (0.409528ms)
✔ the copied figure advantage_against_each.png is byte-identical to assets/figures (1.338704ms)
✔ the copied figure phase_profile.png is byte-identical to assets/figures (0.480143ms)
✔ the copied figure matchup_matrix.png is byte-identical to assets/figures (0.743885ms)
ℹ tests 9
ℹ suites 0
ℹ pass 9
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 73.863406
```

(Individual timings vary between runs; the counts and pass/fail result do not.)

## Fix pass (2026-12-01)

Addressed the review findings without adding landing or game code.

- **ESM test.** Added `site/package.json` with `"type": "module"` and
  `"test": "node --test tests/"`. Converted `site/tests/assets.test.js` from
  `require` to ESM imports (`node:test`, `node:assert/strict`, `node:fs`,
  `node:crypto`, `node:path`, `node:url`).
- **Kenney provenance.** Verified the source zip digest:
  `sha256sum /home/dimass/opencode/durak/kenney_playing-cards-pack.zip` →
  `b93b0313818e9c8f6acc24b008efdec1d8a6360b13afe953beed23881588be3c`, now
  recorded in `README.md` along with the fact that the source zip is not
  committed and the extracted `PNG/Cards (large)` set is what ships.
- **Accent discipline.** Global `:focus-visible` and `::selection` now use
  ivory/ink. Mint is scoped to `.product :focus-visible` and
  `.product ::selection`, for the game surface only.
- **Stronger tests.** The suite now pins all 11 Section 8 colour tokens, checks
  the four font files have distinct SHA-256 values, parses the four required
  `@font-face` family/weight pairs, builds the 36-card ranks as the 6..A tail of
  the 52-card list, asserts `card_empty.png`, records the unused jokers, and
  rejects remote `url()`, `@import`, and `src`/`href` references.
- **Cheap minors.** Hover shades are derived state tokens
  (`--color-action-hover`, `--color-action-pressed`,
  `--color-action-quiet-hover`); added `.pixelated` and documented integer
  scaling for the 64×64 cards; `README.md` now records that image generation was
  unavailable (billing), the prototype-first workflow is in use, and no
  brand-kit/opening-target files exist.

Command: `node --test site/tests/assets.test.js` (run from the worktree root).

```
✔ every 36-card sprite exists and is a PNG (3.930639ms)
✔ every 52-card sprite exists and is a PNG (1.71781ms)
✔ the card back and empty-card placeholder exist and are PNGs (0.187466ms)
✔ the joker sprites are vendored but unused by either game deck (0.196675ms)
✔ the Kenney CC0 licence is vendored with the sprites (0.303682ms)
✔ the self-hosted WOFF2 faces and their OFL licences exist (0.372257ms)
✔ the four font files are distinct and base.css declares their faces (1.343225ms)
✔ base.css pins the Section 8 colour tokens (0.644076ms)
✔ base.css references only local assets that exist (0.596343ms)
✔ the copied figure advantage_against_each.png is byte-identical to assets/figures (0.474992ms)
✔ the copied figure phase_profile.png is byte-identical to assets/figures (0.264415ms)
✔ the copied figure matchup_matrix.png is byte-identical to assets/figures (0.464383ms)
ℹ tests 12
ℹ suites 0
ℹ pass 12
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 75.891769
```
