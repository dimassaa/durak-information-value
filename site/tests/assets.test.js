import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");

const SUITS = ["clubs", "diamonds", "hearts", "spades"];
const RANKS_52 = [
  "02",
  "03",
  "04",
  "05",
  "06",
  "07",
  "08",
  "09",
  "10",
  "J",
  "Q",
  "K",
  "A",
];
// The 36-card deck is the 6..A tail of the 52-card rank order, not a
// separately maintained list that could drift from it.
const RANKS_36 = RANKS_52.slice(RANKS_52.indexOf("06"));

const TOKENS = {
  "color-page": "#000000",
  "color-surface": "#0b0b0b",
  "color-primary": "#f9f8f9",
  "color-secondary": "#e5e5e4",
  "color-muted": "#d6d6d5",
  "color-inverse-ground": "#efedef",
  "color-inverse-text": "#040404",
  "color-accent": "#6ee3ad",
  "color-action": "#1c1c1c",
  "color-action-label": "#fcfcfd",
  "color-hairline": "#1d1d1d",
};

const FONT_FACES = [
  "eb-garamond-500.woff2",
  "host-grotesk-400.woff2",
  "host-grotesk-500.woff2",
  "host-grotesk-600.woff2",
];

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const WOFF2_SIGNATURE = Buffer.from("wOF2", "ascii");

function readBaseCss() {
  const cssPath = path.join(siteDir, "assets", "css", "base.css");
  assertNonEmpty(cssPath);
  return { cssPath, css: fs.readFileSync(cssPath, "utf8") };
}

function sha256(file) {
  return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

function assertNonEmpty(file) {
  assert.ok(fs.existsSync(file), `missing ${path.relative(repoDir, file)}`);
  assert.ok(fs.statSync(file).size > 0, `empty ${path.relative(repoDir, file)}`);
}

function assertPng(file) {
  assertNonEmpty(file);
  const head = fs.readFileSync(file).subarray(0, PNG_SIGNATURE.length);
  assert.deepEqual(head, PNG_SIGNATURE, `not a PNG: ${path.relative(repoDir, file)}`);
}

function cardSpritePath(suit, rank) {
  return path.join(siteDir, "assets", "cards", `card_${suit}_${rank}.png`);
}

for (const [deck, ranks] of [
  [36, RANKS_36],
  [52, RANKS_52],
]) {
  test(`every ${deck}-card sprite exists and is a PNG`, () => {
    assert.equal(ranks.length, deck === 36 ? 9 : 13);
    for (const suit of SUITS) {
      for (const rank of ranks) {
        assertPng(cardSpritePath(suit, rank));
      }
    }
  });
}

test("the card back and empty-card placeholder exist and are PNGs", () => {
  assertPng(path.join(siteDir, "assets", "cards", "card_back.png"));
  assertPng(path.join(siteDir, "assets", "cards", "card_empty.png"));
});

test("the joker sprites are vendored but unused by either game deck", () => {
  // Kenney ships two jokers; Durak's 36- and 52-card decks never reference
  // them. Keep the files so the pack stays complete, but do not test them as
  // required game sprites.
  for (const joker of ["card_joker_black.png", "card_joker_red.png"]) {
    assertPng(path.join(siteDir, "assets", "cards", joker));
  }
});

test("the Kenney CC0 licence is vendored with the sprites", () => {
  const licence = path.join(siteDir, "assets", "cards", "LICENSE.txt");
  assertNonEmpty(licence);
  assert.match(fs.readFileSync(licence, "utf8"), /Creative Commons Zero|CC0/);
});

test("the self-hosted WOFF2 faces and their OFL licences exist", () => {
  const fontsDir = path.join(siteDir, "assets", "fonts");
  for (const face of FONT_FACES) {
    const file = path.join(fontsDir, face);
    assertNonEmpty(file);
    const head = fs.readFileSync(file).subarray(0, WOFF2_SIGNATURE.length);
    assert.deepEqual(head, WOFF2_SIGNATURE, `not a WOFF2 file: ${face}`);
  }

  for (const licence of ["OFL-EBGaramond.txt", "OFL-HostGrotesk.txt"]) {
    const file = path.join(fontsDir, licence);
    assertNonEmpty(file);
    assert.match(fs.readFileSync(file, "utf8"), /SIL OPEN FONT LICENSE/);
  }
});

test("the four font files are distinct and base.css declares their faces", () => {
  const fontsDir = path.join(siteDir, "assets", "fonts");
  const hashes = FONT_FACES.map((face) => sha256(path.join(fontsDir, face)));
  assert.equal(new Set(hashes).size, FONT_FACES.length, "font files are not distinct");

  const { css } = readBaseCss();
  const declared = new Set();
  for (const [, block] of css.matchAll(/@font-face\s*{([^}]*)}/g)) {
    const family = block.match(/font-family:\s*["']([^"']+)["']/)?.[1];
    const weight = block.match(/font-weight:\s*(\d+)/)?.[1];
    if (family && weight) {
      declared.add(`${family} ${weight}`);
    }
  }

  assert.deepEqual([...declared].sort(), [
    "EB Garamond 500",
    "Host Grotesk 400",
    "Host Grotesk 500",
    "Host Grotesk 600",
  ]);
});

test("base.css pins the Section 8 colour tokens", () => {
  const { css } = readBaseCss();
  for (const [name, expected] of Object.entries(TOKENS)) {
    const match = css.match(new RegExp(`--${name}\\s*:\\s*(#[0-9a-fA-F]{6})\\s*;`));
    assert.ok(match, `missing token --${name}`);
    assert.equal(match[1].toLowerCase(), expected, `--${name} drifted from Section 8`);
  }
});

test("base.css references only local assets that exist", () => {
  const { cssPath, css } = readBaseCss();

  assert.doesNotMatch(css, /url\(\s*["']?(?:https?:)?\/\//i, "base.css has a remote url()");
  assert.doesNotMatch(
    css,
    /@import\s+(?:url\(\s*)?["']?(?:https?:)?\/\//i,
    "base.css has a remote @import",
  );
  assert.doesNotMatch(
    css,
    /(?:src|href)\s*=\s*["']?(?:https?:)?\/\//i,
    "base.css has a remote src/href",
  );

  const urls = [...css.matchAll(/url\(\s*["']?([^"')]+)["']?\s*\)/g)].map(
    (match) => match[1],
  );
  assert.ok(urls.length > 0, "base.css declares no font URLs");
  for (const url of urls) {
    assert.ok(
      fs.existsSync(path.resolve(path.dirname(cssPath), url)),
      `base.css points at missing asset: ${url}`,
    );
  }
});

for (const figure of [
  "advantage_against_each.png",
  "phase_profile.png",
  "matchup_matrix.png",
]) {
  test(`the copied figure ${figure} is byte-identical to assets/figures`, () => {
    const source = path.join(repoDir, "assets", "figures", figure);
    const copy = path.join(siteDir, "assets", "figures", figure);
    assertNonEmpty(copy);
    assert.equal(sha256(copy), sha256(source), `${figure} drifted from its source`);
  });
}
