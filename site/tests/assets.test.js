"use strict";

const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

const siteDir = path.resolve(__dirname, "..");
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
const RANKS_36 = ["06", "07", "08", "09", "10", "J", "Q", "K", "A"];

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const WOFF2_SIGNATURE = Buffer.from("wOF2", "ascii");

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

function cardSpritePath(deck, suit, rank) {
  return path.join(siteDir, "assets", "cards", `card_${suit}_${rank}.png`);
}

for (const [deck, ranks] of [
  [36, RANKS_36],
  [52, RANKS_52],
]) {
  test(`every ${deck}-card sprite exists and is a PNG`, () => {
    for (const suit of SUITS) {
      for (const rank of ranks) {
        assertPng(cardSpritePath(deck, suit, rank));
      }
    }
  });
}

test("the card back exists and is a PNG", () => {
  assertPng(path.join(siteDir, "assets", "cards", "card_back.png"));
});

test("the Kenney CC0 licence is vendored with the sprites", () => {
  const licence = path.join(siteDir, "assets", "cards", "LICENSE.txt");
  assertNonEmpty(licence);
  assert.match(fs.readFileSync(licence, "utf8"), /Creative Commons Zero|CC0/);
});

test("the self-hosted WOFF2 faces and their OFL licences exist", () => {
  const fontsDir = path.join(siteDir, "assets", "fonts");
  const faces = [
    "eb-garamond-500.woff2",
    "host-grotesk-400.woff2",
    "host-grotesk-500.woff2",
    "host-grotesk-600.woff2",
  ];

  for (const face of faces) {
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

test("base.css references only local assets that exist", () => {
  const cssPath = path.join(siteDir, "assets", "css", "base.css");
  assertNonEmpty(cssPath);
  const css = fs.readFileSync(cssPath, "utf8");

  assert.doesNotMatch(css, /url\(\s*["']?(?:https?:)?\/\//i, "base.css has a remote url()");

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
