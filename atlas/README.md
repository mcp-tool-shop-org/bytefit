# bytefit: how it works

Mapped at 2026-12-29 from commit 5b623d4 by Atlas 1.28.0.

## What this is

6 parts, mostly TypeScript (53 files), CSS (2), JavaScript (2), Astro (1) and PowerShell (1). Work enters through 6 doors; ci, Deploy site to GitHub Pages, Release, @mcptoolshop/bytefit and bytefit each reach 1 part, and ci is followed because a pull request goes through it. It publishes to npm. It deploys a site to GitHub Pages. People run bytefit. People import @mcptoolshop/bytefit.

## What changed since 2026-12-29 (13dd234)

- ci now also runs src/tests/site-a11y.test.ts.
- Release now also runs src/tests/site-a11y.test.ts.
- .github/dependabot.yml is now read by src/tests/site-a11y.test.ts.
- site/ is now read by src/tests/site-a11y.test.ts.
- site/astro.config.mjs is now read by src/tests/site-a11y.test.ts.
- And 3 more new writers and readers of places.
- 1 file added and 10 changed content, across 4 parts.

## What comes in

1. **ci.** On a pull request; on a push touching 11 paths; or by hand. Runs src/tests/catalog.test.ts, src/tests/cli.test.ts, src/tests/docs-drift.test.ts and 16 more; builds src/.
2. **Deploy site to GitHub Pages.** On a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
3. **Release.** When a tag matching `v*` is pushed; or by hand. Runs src/tests/catalog.test.ts, src/tests/cli.test.ts, src/tests/docs-drift.test.ts and 16 more; builds src/.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`23 19 * * 6`), Saturday at 19:23 UTC; or by hand. Runs no file this map can see.
5. **@mcptoolshop/bytefit** (the package people import). Loads src/index.ts.
6. **bytefit** (a command people run). Runs src/cli.ts.

## What happens through ci

1. The workflow runs 19 files in src; it builds src/ in src.
2. It uploads coverage to Codecov.

## Who reads the results

ci writes nothing this map can see.

## The other doors

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site.

**Release** runs src/tests/catalog.test.ts, src/tests/cli.test.ts, src/tests/docs-drift.test.ts and 16 more, builds src/, uploads dist-tarballs/* and files named at run time to the release, and publishes to npm and creates a GitHub release (on a run by hand, only with dry_run false).

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**@mcptoolshop/bytefit** (the package people import) loads src/index.ts.

**bytefit** (a command people run) runs src/cli.ts.

## What breaks what

- **src** is imported by no other part and sits on the path of 4 doors.

## What tends to change together

No two source files changed together often enough to name.

Window: 180 days; a pair counts from 3 shared commits, since the window holds fewer than 30 qualifying commits.

## What no test touches

Every code part is imported by at least one test.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/, docs/, the repository root and site/. Nothing in this repository writes to them. The data in assets/ is written by no code this map names.

## Where to start

.github/workflows/ci.yml → src/index.ts → src/constants.ts → src/types.ts

Read those in order to follow one pull request end to end.

## What this map cannot see

- 2 reads go to a path their caller passes, not to this repository.
- 1 write and 1 read go to a temporary directory or a path their caller passes, not to this repository.
- 1 read goes to the home directory (.ollama/) or a path its caller passes, not to this repository.
- Statistics confidence is low: fewer than 30 qualifying commits in the window, and fewer than 25 source files reach 10 revisions.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
