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
