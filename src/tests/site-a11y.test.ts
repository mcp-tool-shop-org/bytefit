import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const siteDistIndex = join(root, "site", "dist", "index.html");
const siteDistHandbookIndex = join(root, "site", "dist", "handbook", "index.html");

function readUtf8(relPath: string): string {
  return readFileSync(join(root, relPath), "utf8");
}

test("starlight-custom.css scopes dark/light cyan tokens without unlayered :root override", () => {
  const css = readUtf8("site/src/styles/starlight-custom.css");

  assert.ok(
    !css.includes(":root {") && !css.includes(":root{"),
    "starlight-custom.css must not contain an unlayered :root { override",
  );
  assert.ok(
    css.includes(":root:not([data-theme='light'])"),
    "starlight-custom.css must scope dark cyan tokens to :root:not([data-theme='light'])",
  );
  assert.ok(
    css.includes(":root[data-theme='light']"),
    "starlight-custom.css must define light-mode tokens on :root[data-theme='light']",
  );

  for (const token of ["#083344", "#06b6d4", "#67e8f9", "#cffafe", "#0e7490", "#164e63"]) {
    assert.ok(css.includes(token), `starlight-custom.css missing expected color token ${token}`);
  }
});

test("site/astro.config.mjs sets empty alt on logo so brand name is announced once", () => {
  const config = readUtf8("site/astro.config.mjs");
  assert.ok(
    config.includes("alt: ''"),
    "site/astro.config.mjs must set logo alt to empty string '' alongside Starlight sr-only title",
  );
});

test("site/package.json pins @mcptoolshop/site-theme to ^2.4.1", () => {
  const pkg = JSON.parse(readUtf8("site/package.json")) as {
    dependencies?: Record<string, string>;
  };
  assert.equal(
    pkg.dependencies?.["@mcptoolshop/site-theme"],
    "^2.4.1",
    "site/package.json must depend on @mcptoolshop/site-theme ^2.4.1",
  );
});

test("dependabot.yml groups /site security updates while keeping open-pull-requests-limit: 0", () => {
  const dependabot = readUtf8(".github/dependabot.yml");
  const siteBlockStart = dependabot.indexOf('directory: "/site"');
  assert.ok(siteBlockStart !== -1, ".github/dependabot.yml must configure directory: \"/site\"");

  const siteBlock = dependabot.slice(siteBlockStart);
  assert.ok(
    siteBlock.includes("open-pull-requests-limit: 0"),
    "/site dependabot entry must preserve open-pull-requests-limit: 0",
  );
  assert.ok(
    siteBlock.includes("applies-to: security-updates"),
    "/site dependabot entry must group security updates with applies-to: security-updates",
  );
});

test("site/src/pages/index.astro closes mobile details menu on Escape and hash links", () => {
  const indexAstro = readUtf8("site/src/pages/index.astro");
  assert.ok(
    indexAstro.includes("header details") &&
      indexAstro.includes("Escape") &&
      indexAstro.includes('a[href^="#"]'),
    "site/src/pages/index.astro must dismiss mobile <details> menu on Escape and hash-link clicks",
  );
});

test("built site HTML (when present) satisfies landing and handbook a11y contracts", () => {
  if (!existsSync(siteDistIndex)) {
    return;
  }

  const landingHtml = readFileSync(siteDistIndex, "utf8");
  assert.ok(
    !landingHtml.includes("&amp;lt;") && !landingHtml.includes("&amp;gt;"),
    "site/dist/index.html must not contain double-escaped HTML entities",
  );
  assert.ok(
    landingHtml.includes('aria-hidden="true"'),
    "site/dist/index.html header monogram badge must carry aria-hidden=\"true\"",
  );
  assert.ok(
    landingHtml.includes('tabindex="0"'),
    "site/dist/index.html scrollable code blocks must carry tabindex=\"0\"",
  );

  if (existsSync(siteDistHandbookIndex)) {
    const handbookHtml = readFileSync(siteDistHandbookIndex, "utf8");
    const logoIdx = handbookHtml.indexOf("site-title");
    assert.ok(logoIdx !== -1, "built handbook header must contain site-title link");
    const imgIdx = handbookHtml.indexOf("<img", logoIdx);
    const imgEnd = imgIdx !== -1 ? handbookHtml.indexOf(">", imgIdx) : -1;
    assert.ok(imgIdx !== -1 && imgEnd !== -1, "built handbook header must render logo <img>");
    const logoImgTag = handbookHtml.slice(imgIdx, imgEnd + 1);
    assert.ok(
      logoImgTag.includes('alt=""') || logoImgTag.includes(" alt "),
      `built handbook header logo must render with empty alt attribute (got: ${logoImgTag})`,
    );
    assert.ok(
      handbookHtml.includes("sr-only") && handbookHtml.includes("bytefit"),
      "built handbook header must keep Starlight sr-only bytefit title",
    );
  }
});
