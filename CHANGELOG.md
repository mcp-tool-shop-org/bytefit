# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/) and the project adheres to
[SemVer](https://semver.org/).

## [1.0.5] - 2027-01-02

### Performance & Reliability
- **Cached Windows RAM Probe & macOS `nvidia-smi` Bypass (`src/probe/`, `#35`):** Memoized Windows total/available RAM probing across repeated loadout plans and skipped unnecessary `nvidia-smi` spawns on macOS hosts.

### CI & Accessibility
- **Docs `astro check` Override, Expressive Code Focus Contrast & Audit Pin (`site/`, `#34`, `#35`, `#36`):** Pinned `@astrojs/astro2tsx` `0.1.5` for clean `astro check` execution, restored Expressive Code keyboard focus-ring contrast under WCAG 2.2 AA, hardened Pages deployment workflows, and bumped the `minimatch` security override to `11.0.31`.

## [1.0.4] - 2026-12-29

### Fixed
- **Release workflow local tarball path (`.github/workflows/release.yml`):** Prefixed `TARBALL` with `./` so `npm publish` treats `dist-tarballs/*.tgz` as a local archive instead of a GitHub repo shorthand (`[2d80ac0e]`).

## [1.0.3] - 2026-12-29

### Fixed
- **WS08 Round-2 hardening & site accessibility (`#26`):** Hardened CLI/catalog safety and test coverage (`143/143` tests, `95.38%`), upgraded `@mcptoolshop/site-theme` to `2.4.3`, and applied WCAG 2.2 AA contrast overrides across the handbook site.

## [1.0.2] - 2026-12-29

### Security
- Added `src/catalog/safe-io.ts` enforcing strict path containment, streaming byte caps across HTTP 200/206 responses, request timeout cleanup, and allowlisted HTTPS redirects.
- Hardened root and `/site` dependency trees (`semver >= 7.8.6`, `@mcptoolshop/site-theme@^2.4.1`, `domutils`, `css-what`, `postcss-selector-parser`) clearing all moderate and high `npm audit` findings and added grouped `/site` Dependabot security updates.

### Performance
- Replaced multi-pass GGUF inspection with a single-pass streaming reader (`parseGgufStream` with `skipPrefixes: ["tokenizer."]`, fixed-width array offset seeks, zero offset-0 re-reads).
- Parallelized hardware probing with catalog loading, added two-phase `plan <id>` single-model hydration, and tightened `ollamaFetch` fast-fail handling with zero leaked timers.

### Accessibility
- Fixed Starlight light-mode WCAG 2.2 AA cyan contrast tokens (`#0e7490` / `#164e63` / `#cffafe`), cleared duplicate handbook logo alt text (`logo.alt: ''`), and added mobile `<details>` Escape/hash-link dismissal.

## [1.0.1] - 2026-12-08

### Security
- Hardened supply-chain & CI workflows for OpenSSF Scorecard and Best Practices passing compliance (SHA-pinned GitHub Actions, Dependabot configuration, hardened permissions, `SECURITY.md` / `CONTRIBUTING.md`).
- Added SLSA build provenance attestation, keyless Cosign signing (`.sigstore.json`), and OIDC trusted publishing to the release workflow.
- Remediated transitive dependency advisories (`glob`, `minimatch`, `cross-spawn`, `devalue`, `brace-expansion`).

### Added
- Property-based fuzz tests (`src/tests/fuzz.test.ts`) using `fast-check` and tighter input/bounds hardening across parsers and planners.
- Codecov OIDC coverage/JUnit reporting and `@dogfood-lab/atlas` structure verification in CI.

### Fixed
- Guarded `usableBytes()` against extreme float64 overflow/negative inputs surfaced by property-based fuzz testing.
- Fixed `release.yml` job `needs:` arrays (`publish-npm` and `publish-release`) to include `verify` so `needs.verify.outputs.*` resolves on tag pushes, and added manual `workflow_dispatch` support.
- Migrated `site/` to Astro 7 and ensured PR CI triggers run without path gating.

## [1.0.0] — 2026-06-01

First stable release. bytefit plans local-LLM loadouts end-to-end: probe your hardware, rank your
models, and emit ready-to-run arguments — refusing anything that would page to disk.

### Added
- **`bytefit` CLI** — `probe`, `recommend`, and `plan <model>`, with `--json`, `--ctx`,
  `--use-case`, `--backend`, `--dir`, `--hf`, and `--experimental`, plus `--help` and meaningful
  exit codes (0 ok · 1 not found / refused · 2 usage).
- **Model catalogs** — installed Ollama models (exact parameter and MoE active-param counts), a
  local `.gguf` folder (`--dir`), and a Hugging Face GGUF repo without downloading weights
  (`--hf <repo>`, opt-in).
- **Hardware probe** — VRAM / RAM / measured NVMe across NVIDIA, AMD, and Apple Silicon, selecting
  the largest GPU on multi-GPU machines and reporting honest free memory.
- **Loadout planning** — quant + KV-cache type + context length + offload policy, a
  memory-bandwidth tok/s prediction, and ready-to-run llama.cpp / Ollama / LM Studio arguments
  (including fractional MoE expert offload via `--n-cpu-moe`).
- **Anti-paging admission** — refuses configurations that would page to disk, with a structured
  `{ code, message, hint }` reason and a non-zero exit code, rather than launch a silently-paging job.
- Quant-quality guidance (warns on unsafe sub-4-bit quants), honest KV estimates when a GGUF omits
  attention metadata, and a single memory-headroom model that won't over-refuse on small cards.

### Calibrated predictor (measured on RTX 5090, grounded in `docs/research-grounding.md`)
- Dense decode tok/s confirmed within ~3% of measurement (η≈0.70). **MoE batch=1** uses an active-byte
  efficiency curve — a flat factor over-predicted ~3.6× (e.g. a 36B/3.6B-active model: 490 → 132 tok/s,
  measured 137). **Sliding-window architectures** (Gemma-class) model only the global layers at full
  context — was over-estimating KV up to ~5× and falsely refusing models that fit (gemma-31B@32k:
  DEGRADED-7 → FITS-52 tok/s, measured 62). **Per-layer GQA arrays** (Qwen3-MoE/Next, Gemma) are parsed
  correctly. Capability ranking won't prefer a sub-4-bit bigger model over a safe higher-bit smaller one.
  Speculative-decoding guidance is gated by architecture (dense ~1.7–2.5×; low-active MoE → self-speculative).
- The experimental NVMe bench is labeled `estimated` (it can't bypass the OS page cache) and capped; the
  unknown-GPU bandwidth fallback is a genuine conservative floor.

### Security
- No telemetry. No external network by default; the optional `--hf` fetch is opt-in, read-only,
  Range-bounded, and never downloads weights. Untrusted GGUF headers are bounds-checked.

### Notes
- Zero runtime dependencies. First-class Windows / macOS / Linux support. Node ≥ 20.
- The `--experimental` MoE disk-streaming tier is gated R&D, not a stability promise.
