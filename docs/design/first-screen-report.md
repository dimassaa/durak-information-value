# First-screen prototype report

Date: 2026-12-01. Scope: header and hero only. No landing sections, play page, or
game code were added.

## What was built

- `site/index.html` — wordmark, nav (Study, Method, Play, GitHub), Play pill, menu
  button, and the hero: eyebrow, headline, one paragraph, two actions, trust
  caption, three provisional key numbers, and the browser-framed placeholder.
- `site/assets/css/site.css` — header and hero layout on top of the `base.css`
  tokens. No new palette colours.
- `site/assets/js/landing.js` — mobile menu only: `aria-expanded`, panel open,
  Escape closes, focus returns to the button, outside click closes.
- `site/assets/css/base.css` — `.on-inverse` selection is now ink-on-ivory so the
  highlight remains visible; product selection still uses mint.

The `docs/DESIGN.md` wireframe link opened in the browser at 1440. It was used
for the opening's layout family: left-aligned display copy with two actions and
one large framed product area on the right. Image generation remains unavailable
(billing), so this is the prototype-first fallback described in the design docs;
no brand-kit or opening-target images were produced.

## Screenshots

- `docs/design/shots/landing-prototype-1440.png`,
  `landing-prototype-390.png` — the checkpoint prototype, kept as history. These
  predate Task 11: the product area is a placeholder and the numbers are the
  withdrawn v2 values.
- `docs/design/shots/landing-first-1440.png` — final first screen at 1440×900.
- `docs/design/shots/landing-first-390.png` — final first screen at 390×844.

The full-page final shots live in
`docs/design/shots/landing-final-1440.png` and `landing-final-390.png`.

## Checks

Served with `python3 -m http.server 8000 -d site` and driven with
`agent-browser`.

| Check | 1440×900 | 390×844 |
|---|---|---|
| horizontal overflow (`scrollWidth - clientWidth`) | 0 | 0 |
| full-page height | 1078 px | 1515 px |
| container width / page margin | 1200 px / 24 px | 342 px / 24 px |
| hero padding (top / bottom) | 96 / 64 px | 64 / 48 px |
| display size | 96 px | 72 px |
| hero body size | 16 px | 16 px |
| header Play pill | 48 px tall, 15 px label, 77 px wide | same |
| hero primary action | 56 px tall, 17 px label, 191 px wide | 342 × 56 px (full width) |
| secondary action | 44 px tall, 14 px label, 156 px wide | 342 × 44 px (unchanged size) |
| nav vs menu | nav visible, menu hidden | nav hidden, menu visible |

- Fonts: `document.fonts.status === "loaded"`; EB Garamond 500 and Host Grotesk
  are served from `site/assets/fonts/`.
- Headline lines at 1440: 589, 562, and 439 px, all inside the 660 px copy column.
  At 390 the four narrow lines fit the 342 px column (widest: "knowing your",
  336 px), so no line is a lone orphan. The narrow-line break was checked at
  390, 401, 402, 420, 430, and 520 px; every width renders four lines with no
  wrap and no horizontal overflow.
- Skip link: Tab at both 1440 and 390 focuses the pill at `top: 24px` with height
  46 px; `elementFromPoint` returns `skip-link` and its computed `z-index` is 50,
  so the wordmark no longer paints through it.
- Key-number copy: the +6.03 label is "Win-rate points, whole-field average".
  The note reads "The gap is the whole-field average from the published study;
  read the method in the README for its interval, depth, and ceiling." The
  lower-bound claim is gone.
- Menu: opening sets `aria-expanded="true"`, shows the nav, and moves focus to
  "Study"; Escape returns it to `false` and puts focus back on the button. At
  1440 the menu button is `display: none` and the nav is `display: flex`.
- Console and page-error logs are empty. Every resource entry is on
  `http://localhost:8000/`; there are no external requests, and no external
  `src`. External links use the project GitHub prefix with
  `target="_blank" rel="noopener"`.
- axe-core (`wcag2a`, `wcag2aa`) at 1440 reports 0 violations, 0 incomplete,
  18 passes.
- Token contrast checks (computed from the rendered token values):
  primary/page 19.82:1, secondary/page 16.66:1, muted/page 14.44:1,
  action label/fill 16.62:1, accent/surface 12.42:1, inverse text/ground 17.60:1.
  APCA is **not yet measured** in this checkpoint; the final landing contrast
  test owns it. No APCA compliance is claimed here.
- `node --test site/tests/assets.test.js`: 12 tests, 12 pass, including the
  pinned Section 8 tokens in the edited `base.css`.

## Deviations and open points

- The product area is a labelled placeholder, not a screenshot, as required by
  this checkpoint. Mint appears only inside it (the "Play page" mark and dot).
- The key numbers are marked `data-provisional="true"` on the proof block, and
  the two numbers repeated in the lede (+6.03 and 53,024) now carry the same
  attribute so a later aggregate replacement cannot miss them. They are the
  current published values, not corrected aggregates.
- Buttons: the header Play pill is 48 px tall with a 15 px label; the hero
  primary is 56 px tall with a 17 px label and is the largest control on the
  page; the secondary stays at the base 44 px / 14 px label. At 390 the hero
  primary is full width (342 × 56 px) and the header Play pill (77 × 48 px) keeps
  an 8 px gap from the 44 px menu button, with the wordmark ending at 137 px and
  the Play pill starting at 237 px: no collision.
- At 1440×900 the method note ends at 884 px and the number row starts at 924 px,
  so the first viewport ends cleanly above the numbers. The full hero is 1078 px;
  `docs/DESIGN.md` allows the opening to extend below an ordinary viewport.
- Play actions point at the future `play/` route. The play page does not exist
  yet, so those two links are not resolvable in this checkpoint.
- The narrow four-line headline break uses `letter-spacing: -0.06em` from 401–430
  px and `-0.072em` at ≤400 px to keep "knowing your" inside the column; the
  3-line break returns above 520 px.
