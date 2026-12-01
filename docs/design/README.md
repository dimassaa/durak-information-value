# Design references

`brand-kit.png` and `opening-target.png` are generated visual references produced by
the controller for Task 10. They live here for review and are never copied into
`site/`; the site consumes only the tokens in `site/assets/css/base.css`.

## Asset provenance

- **Cards** — Kenney, *Playing Cards Pack* (2020). The 64×64 sprites and the
  `card_back` come from `PNG/Cards (large)` in
  `kenney_playing-cards-pack.zip`; filenames are unchanged. Licence: CC0 1.0,
  vendored as `site/assets/cards/LICENSE.txt`. Credit is not required but is
  given in the site footer.
- **Fonts** — EB Garamond 500 and Host Grotesk 400/500/600, self-hosted as WOFF2
  under `site/assets/fonts/`. Both are licensed under the SIL Open Font License
  1.1. The EB Garamond file is the Google Fonts Latin subset; Host Grotesk was
  served as a variable font and instantiated statically at 400, 500, and 600 with
  fontTools. Licence texts: `OFL-EBGaramond.txt` (The EB Garamond Project
  Authors) and `OFL-HostGrotesk.txt` (The Host Grotesk Project Authors). No font
  is fetched from a CDN at runtime.
- **Figures** — `advantage_against_each.png`, `phase_profile.png`, and
  `matchup_matrix.png` are copied unchanged from the study's `assets/figures/`.
  `site/tests/assets.test.js` compares their SHA-256 digests so the landing
  cannot drift from the published figures.

See `assets-report.md` for the exact download and copy steps.
