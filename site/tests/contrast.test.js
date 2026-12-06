import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const playCss = readFileSync(
  path.join(siteDir, "assets", "css", "play.css"),
  "utf8",
);
const felt = playCss.match(/--felt:\s*(#[0-9a-fA-F]{6})/i)?.[1]?.toLowerCase();
assert.equal(felt, "#0e1a14", "play.css must define the felt token");

const pairs = [
  ["#f9f8f9", "#000000", "body"],
  ["#e5e5e4", "#000000", "body"],
  ["#d6d6d5", "#000000", "body"],
  ["#f9f8f9", "#0b0b0b", "body"],
  ["#d6d6d5", "#0b0b0b", "body"],
  ["#fcfcfd", "#1c1c1c", "body"],
  ["#040404", "#efedef", "body"],
  ["#f9f8f9", felt, "body"],
  ["#6ee3ad", felt, "display"],
  ["#6ee3ad", "#0b0b0b", "badge"],
];

function channel(hex, index) {
  return parseInt(hex.slice(1 + index * 2, 3 + index * 2), 16) / 255;
}

function relativeLuminance(hex) {
  const [r, g, b] = [0, 1, 2].map((index) => {
    const value = channel(hex, index);
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function wcagRatio(foreground, background) {
  const a = relativeLuminance(foreground);
  const b = relativeLuminance(background);
  const [light, dark] = a > b ? [a, b] : [b, a];
  return (light + 0.05) / (dark + 0.05);
}

/*
 * APCA 0.1.9 (SAPC) constants and polarity. The algorithm is reproduced from
 * the published 0.1.9 reference; Lc is signed (positive = dark on light,
 * negative = light on dark), so the floor is applied to its magnitude.
 */
function apcaY(hex) {
  return (
    0.2126729 * channel(hex, 0) ** 2.4 +
    0.7151522 * channel(hex, 1) ** 2.4 +
    0.072175 * channel(hex, 2) ** 2.4
  );
}

function apcaLc(textHex, backgroundHex) {
  const blkThrs = 0.022;
  const blkClmp = 1.414;
  const deltaYmin = 0.0005;
  const loClip = 0.1;
  const scaleBoW = 1.14;
  const scaleWoB = 1.14;
  const loBoWoffset = 0.027;
  const loWoBoffset = 0.027;
  const normBG = 0.56;
  const normTXT = 0.57;
  const revTXT = 0.62;
  const revBG = 0.65;

  let textY = apcaY(textHex);
  let backgroundY = apcaY(backgroundHex);
  if (textY < blkThrs) {
    textY += (blkThrs - textY) ** blkClmp;
  }
  if (backgroundY < blkThrs) {
    backgroundY += (blkThrs - backgroundY) ** blkClmp;
  }
  if (Math.abs(backgroundY - textY) < deltaYmin) {
    return 0;
  }

  if (backgroundY > textY) {
    const sapc =
      (backgroundY ** normBG - textY ** normTXT) * scaleBoW;
    return (sapc < loClip ? 0 : sapc - loBoWoffset) * 100;
  }

  const sapc = (backgroundY ** revBG - textY ** revTXT) * scaleWoB;
  return (sapc > -loClip ? 0 : sapc + loWoBoffset) * 100;
}

test("every token text pairing clears WCAG AA", (t) => {
  for (const [foreground, background, kind] of pairs) {
    const ratio = wcagRatio(foreground, background);
    const floor = kind === "display" ? 3 : 4.5;
    t.diagnostic(`${foreground} on ${background}: ${ratio.toFixed(2)}:1`);
    assert.ok(
      ratio >= floor,
      `${foreground} on ${background} is ${ratio.toFixed(2)}:1, below ${floor}:1`,
    );
  }
});

test("every token text pairing clears the APCA 0.1.9 floor", (t) => {
  for (const [foreground, background, kind] of pairs) {
    const lc = apcaLc(foreground, background);
    const floor = kind === "display" ? 45 : 75;
    t.diagnostic(`${foreground} on ${background}: Lc ${lc.toFixed(1)}`);
    assert.ok(
      Math.abs(lc) >= floor,
      `${foreground} on ${background} is Lc ${lc.toFixed(1)}, below |Lc| ${floor}`,
    );
  }
});
