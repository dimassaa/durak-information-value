import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const playDir = path.join(siteDir, "play");
const htmlPath = path.join(playDir, "index.html");

const GITHUB_PREFIX = "https://github.com/dimassaa/durak-information-value";

function readHtml() {
  return readFileSync(htmlPath, "utf8");
}

test("the play page has the required accessible structure", () => {
  const html = readHtml();
  for (const id of [
    "setup",
    "opponent-grid",
    "deck-choice",
    "deal",
    "board",
    "opponent-hand",
    "table",
    "player-hand",
    "actions",
    "status",
    "model-panel",
    "result",
    "rules",
    "seed",
  ]) {
    assert.match(html, new RegExp(`id="${id}"`), `missing #${id}`);
  }
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /<button[^>]*id="deal"/);
});

test("play page assets are local and exist", () => {
  const html = readHtml();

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
      assert.ok(target.startsWith(GITHUB_PREFIX), `external link outside the project: ${target}`);
      continue;
    }
    assert.ok(!target.startsWith("/"), `absolute path: ${target}`);
    const local = target.split(/[?#]/)[0];
    if (local.length === 0) {
      continue;
    }
    const resolved = path.resolve(playDir, local);
    assert.ok(existsSync(resolved), `missing local asset: ${target}`);
  }
});

test("play CSS has no remote or absolute url() or @import", () => {
  const cssDir = path.join(siteDir, "assets", "css");
  const playCss = readFileSync(path.join(cssDir, "play.css"), "utf8");
  assert.match(playCss, /--felt:\s*#0e1a14/i, "play.css must define the felt token");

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

test("the setup uses the corrected information-value gaps", () => {
  const js = readFileSync(
    new URL("../assets/js/game-ui.js", import.meta.url),
    "utf8",
  );
  for (const value of ["+0.0002", "+0.0138", "+0.0029", "+0.0748"]) {
    assert.match(js, new RegExp(`worth \\${value} against`), `missing corrected gap ${value}`);
  }
  assert.doesNotMatch(
    js,
    /worth \+0\.(?:014 against RANDOM|001 against GREEDY|008 against CONSERVATIVE|060 against SEARCH_UNIFORM)/,
    "withdrawn v2 gap label is still present",
  );
});
