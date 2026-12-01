# Design references

No `brand-kit.png` or `opening-target.png` exists. Image generation was
unavailable (billing), so the **prototype-first** workflow is in use: build the
first screen directly from the Section 8 tokens and review the rendered result.
Those reference images are not a prerequisite for implementation.

## Asset provenance

- **Cards** — Kenney, *Playing Cards Pack* (2020). The source
  `kenney_playing-cards-pack.zip` is **not committed**; its SHA-256 is
  `b93b0313818e9c8f6acc24b008efdec1d8a6360b13afe953beed23881588be3c`.
  The extracted `PNG/Cards (large)` set is what ships, with filenames unchanged.
  These are 64×64 indexed PNGs; scale them at integer multiples and add
  `.pixelated` to keep the pixel art crisp. The 52-card set, `card_back.png`,
  and `card_empty.png` are used. The two jokers ship with the pack for
  completeness but neither the 36- nor the 52-card Durak deck uses them.
  Licence: CC0 1.0, vendored as `site/assets/cards/LICENSE.txt`. Credit is not
  required but is given in the site footer.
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
