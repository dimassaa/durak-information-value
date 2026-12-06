import assert from "node:assert/strict";
import crypto from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const htmlPath = path.join(siteDir, "index.html");
const html = readFileSync(htmlPath, "utf8");

const GITHUB_PROJECT = "/dimassaa/durak-information-value";
const SECTION_IDS = [
  "header",
  "hero",
  "stack",
  "features",
  "process",
  "quotes",
  "opponents",
  "faq",
  "closing",
  "footer",
];

function section(id) {
  const marker = `id="${id}"`;
  const start = html.indexOf(marker);
  assert.notEqual(start, -1, `missing #${id}`);
  const open = html.lastIndexOf("<", start);
  const close = html.indexOf("</section>", start);
  const footerClose = html.indexOf("</footer>", start);
  const headerClose = html.indexOf("</header>", start);
  const end = Math.min(
    ... [close, footerClose, headerClose].filter((index) => index !== -1),
  );
  return html.slice(open, end === Infinity ? html.length : end);
}

function sha256(file) {
  return crypto.createHash("sha256").update(readFileSync(file)).digest("hex");
}

function isProjectUrl(target) {
  try {
    const url = new URL(target);
    return (
      url.origin === "https://github.com" &&
      (url.pathname === GITHUB_PROJECT ||
        url.pathname.startsWith(`${GITHUB_PROJECT}/`))
    );
  } catch {
    return false;
  }
}

test("the landing has all ten sections in order and six FAQ items", () => {
  let previous = -1;
  for (const id of SECTION_IDS) {
    const position = html.indexOf(`id="${id}"`);
    assert.notEqual(position, -1, `missing #${id}`);
    assert.ok(position > previous, `#${id} is out of order`);
    previous = position;
  }

  const faq = section("faq");
  assert.equal([...faq.matchAll(/<details\b/g)].length, 6, "expected six FAQ details");
});

test("the hero uses the real play screenshot, not the placeholder", () => {
  const hero = section("hero");
  const image = hero.match(/<img[^>]+src="([^"]+)"/);
  assert.ok(image, "hero has no image");
  assert.ok(
    image[1].endsWith("shots/play-hero.png"),
    `hero image is ${image[1]}, not the real play screenshot`,
  );
  assert.doesNotMatch(hero, /data-placeholder/, "hero still contains the placeholder");
});

test("every internal link resolves and every external link is allowlisted", () => {
  for (const match of html.matchAll(/\bsrc="([^"]+)"/g)) {
    const src = match[1];
    assert.ok(!/^(?:https?:)?\/\//i.test(src), `external src: ${src}`);
    assert.ok(!src.startsWith("/"), `absolute src: ${src}`);
  }

  for (const match of html.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    const target = match[1];
    if (target.startsWith("#") || target.startsWith("data:")) {
      continue;
    }
    if (/^https?:/i.test(target)) {
      assert.ok(
        isProjectUrl(target),
        `external link outside the project prefix: ${target}`,
      );
      continue;
    }
    assert.ok(!target.startsWith("/"), `absolute path: ${target}`);
    const local = target.split(/[?#]/)[0];
    if (local.length === 0) {
      continue;
    }
    assert.ok(existsSync(path.resolve(siteDir, local)), `missing local asset: ${target}`);
  }
});

test("the opponent columns list exactly the six playable models", () => {
  const opponents = section("opponents");
  const models = [...opponents.matchAll(/data-model="([^"]+)"/g)]
    .map((match) => match[1])
    .sort();
  assert.deepEqual(models, [
    "CONSERVATIVE",
    "GREEDY",
    "RANDOM",
    "SEARCH_INFORMED",
    "SEARCH_UNIFORM",
    "SUITS",
  ]);
});

test("the copy contains the published headline numbers and no invented rating", () => {
  for (const required of ["+0.0748", "+7.48", "53,024", "1.94e-66", "Kenney"]) {
    assert.ok(html.includes(required), `missing published value ${required}`);
  }
  assert.match(html, /knows the suits only/i);
  assert.match(html, /new, not benchmarked/i);
  assert.doesNotMatch(html, /testimonial|avatar|pricing|\$\d|\bstars?\b|\brating\b/i);
  assert.doesNotMatch(
    html,
    /\+6\.03|8\.5e-44|six times|stronger evaluation/i,
    "withdrawn v2 number or quote is still present",
  );

  const field = section("opponents");
  for (const opponent of [
    "SEARCH_UNIFORM",
    "CHEATER_DOC",
    "GREEDY",
    "AUTO_DEFEND",
    "CONSERVATIVE",
    "RANDOM",
  ]) {
    assert.ok(field.includes(opponent), `published-field table missing ${opponent}`);
  }
  for (const gap of ["+0.0748", "+0.0379", "+0.0138", "+0.0069", "+0.0029", "+0.0002"]) {
    assert.ok(field.includes(gap), `published-field table missing gap ${gap}`);
  }
});

test("the copied figures are byte-identical to their sources", () => {
  for (const figure of [
    "advantage_against_each.png",
    "phase_profile.png",
    "matchup_matrix.png",
  ]) {
    const source = path.join(repoDir, "assets", "figures", figure);
    const copy = path.join(siteDir, "assets", "figures", figure);
    assert.ok(existsSync(copy), `missing copied figure ${figure}`);
    assert.equal(sha256(copy), sha256(source), `${figure} drifted from its source`);
  }
});

test("the landing CSS has no remote or absolute url() or @import", () => {
  const cssDir = path.join(siteDir, "assets", "css");
  for (const file of readdirSync(cssDir).filter((name) => name.endsWith(".css"))) {
    const cssPath = path.join(cssDir, file);
    const css = readFileSync(cssPath, "utf8");

    for (const match of css.matchAll(/url\(\s*["']?([^"')]+)["']?\s*\)/g)) {
      const target = match[1].trim();
      assert.ok(!/^(?:https?:)?\/\//i.test(target), `${file} has a remote url(): ${target}`);
      assert.ok(!target.startsWith("/"), `${file} has an absolute url(): ${target}`);
      assert.ok(
        existsSync(path.resolve(cssDir, target)),
        `${file} points at a missing asset: ${target}`,
      );
    }

    for (const match of css.matchAll(/@import\s+(?:url\(\s*)?["']?([^"')]+)["']?/g)) {
      const target = match[1].trim();
      assert.ok(!/^(?:https?:)?\/\//i.test(target), `${file} has a remote @import: ${target}`);
      assert.ok(!target.startsWith("/"), `${file} has an absolute @import: ${target}`);
    }
  }
});
