import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const siteDistIndex = join(root, "site", "dist", "index.html");
const siteDistHandbookIndex = join(root, "site", "dist", "handbook", "index.html");
const siteDistCliRef = join(root, "site", "dist", "handbook", "cli-reference", "index.html");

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

  assert.ok(
    css.includes("--ec-focusBrd: #67e8f9;") &&
      css.includes("--ec-focusBrd: #0e7490;") &&
      css.includes("html:root:not([data-theme='light']) .expressive-code:not([data-theme='light'])") &&
      css.includes("html:root[data-theme='light'] .expressive-code:not([data-theme='dark'])") &&
      css.includes(".expressive-code pre:focus-visible"),
    "starlight-custom.css must override --ec-focusBrd (>= 3.0:1) for Expressive Code blocks in both themes",
  );
});

test("site/astro.config.mjs sets empty alt on logo and wires Starlight Search/MarkdownContent WCAG overrides", () => {
  const config = readUtf8("site/astro.config.mjs");
  assert.ok(
    config.includes("alt: ''"),
    "site/astro.config.mjs must set logo alt to empty string '' alongside Starlight sr-only title",
  );
  assert.ok(
    config.includes("Search: './src/components/Search.astro'") &&
      config.includes("MarkdownContent: './src/components/MarkdownContent.astro'"),
    "site/astro.config.mjs must wire Starlight Search and MarkdownContent WCAG 2.2 AA overrides",
  );
});

test("site/package.json pins @mcptoolshop/site-theme >= ^2.4.2, configures astro check, and overrides @astrojs/astro2tsx 0.1.5", () => {
  const pkg = JSON.parse(readUtf8("site/package.json")) as {
    scripts?: Record<string, string>;
    dependencies?: Record<string, string>;
    devDependencies?: Record<string, string>;
    overrides?: Record<string, string>;
  };
  assert.equal(
    pkg.dependencies?.["@mcptoolshop/site-theme"],
    "^2.4.2",
    "site/package.json must depend on @mcptoolshop/site-theme ^2.4.2",
  );
  assert.equal(
    pkg.scripts?.["check"],
    "astro check",
    "site/package.json must expose a check script running astro check",
  );
  assert.ok(
    typeof pkg.devDependencies?.["@astrojs/check"] === "string",
    "site/package.json must include @astrojs/check in devDependencies",
  );
  assert.ok(
    typeof pkg.devDependencies?.["typescript"] === "string",
    "site/package.json must include typescript in devDependencies",
  );
  assert.equal(
    pkg.overrides?.["@astrojs/astro2tsx"],
    "0.1.5",
    "site/package.json must pin @astrojs/astro2tsx to 0.1.5 so astro check does not crash on 0.1.6",
  );
  const lock = JSON.parse(readUtf8("site/package-lock.json")) as {
    packages?: Record<string, { version?: string }>;
  };
  const astro2tsxEntries = Object.entries(lock.packages ?? {}).filter(([k]) =>
    k.endsWith("node_modules/@astrojs/astro2tsx"),
  );
  assert.ok(astro2tsxEntries.length > 0, "site/package-lock.json must contain @astrojs/astro2tsx");
  for (const [k, entry] of astro2tsxEntries) {
    assert.equal(entry.version, "0.1.5", `site/package-lock.json must lock ${k} at 0.1.5`);
  }
});

test("dependabot.yml enables monthly grouped updates across all ecosystems without disabling PRs", () => {
  const dependabot = readUtf8(".github/dependabot.yml");
  assert.ok(
    !dependabot.includes("open-pull-requests-limit: 0"),
    ".github/dependabot.yml must not disable updates with open-pull-requests-limit: 0",
  );
  assert.ok(
    dependabot.includes('interval: "monthly"'),
    ".github/dependabot.yml must schedule monthly updates",
  );

  const siteBlockStart = dependabot.indexOf('directory: "/site"');
  assert.ok(siteBlockStart !== -1, '.github/dependabot.yml must configure directory: "/site"');

  const siteBlock = dependabot.slice(siteBlockStart);
  assert.ok(
    siteBlock.includes("open-pull-requests-limit: 3"),
    "/site dependabot entry must set open-pull-requests-limit: 3",
  );
  assert.ok(
    siteBlock.includes("applies-to: version-updates"),
    "/site dependabot entry must group version updates",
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
    'site/dist/index.html header monogram badge must carry aria-hidden="true"',
  );
  assert.ok(
    landingHtml.includes('tabindex="0"'),
    'site/dist/index.html scrollable code blocks must carry tabindex="0"',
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

  if (existsSync(siteDistCliRef)) {
    const cliRefHtml = readFileSync(siteDistCliRef, "utf8");
    assert.ok(
      cliRefHtml.includes('class="st-table-wrap" tabindex="0" role="group"'),
      "built handbook tables must be wrapped in keyboard-focusable .st-table-wrap containers",
    );
  }
});

test("pages.yml audits and typechecks the site before deploy and ci.yml detects pages.yml changes via three-dot PR diff", () => {
  const pagesYml = readUtf8(".github/workflows/pages.yml");
  const auditIdx = pagesYml.indexOf("npm audit --audit-level=moderate");
  const checkIdx = pagesYml.indexOf("npm run check");
  const buildIdx = pagesYml.indexOf("npm run build");
  assert.ok(auditIdx !== -1, "pages.yml must run npm audit --audit-level=moderate");
  assert.ok(checkIdx !== -1, "pages.yml must run npm run check");
  assert.ok(buildIdx !== -1 && auditIdx < buildIdx && checkIdx < buildIdx, "pages.yml must audit and typecheck before build");

  const ciYml = readUtf8(".github/workflows/ci.yml");
  assert.ok(
    ciYml.includes(".github/workflows/pages.yml"),
    "ci.yml site change detection must include .github/workflows/pages.yml",
  );
  assert.ok(
    ciYml.includes("${PR_BASE_SHA}...${HEAD_SHA}"),
    "ci.yml pull_request site change detection must use three-dot diff against PR base SHA",
  );
});
