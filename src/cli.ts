#!/usr/bin/env node
import { realpathSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  probe,
  catalogFromOllama,
  catalogFromDir,
  catalogFromHuggingFace,
  indexOllamaModels,
  indexLocalDir,
  indexHuggingFaceRepo,
  recommend,
  plan,
  emit,
  GiB,
  type Backend,
  type CatalogEntry,
  type CatalogIndexEntry,
  type PlanOptions,
  type ProbeOptions,
  type ProbeResult,
  type UseCase,
} from "./index.js";

type Flags = Record<string, string | boolean>;

export interface CliDeps {
  probe: (opts?: ProbeOptions) => Promise<ProbeResult>;
  catalogFromOllama: () => Promise<CatalogEntry[]>;
  catalogFromDir: (dir: string) => Promise<CatalogEntry[]>;
  catalogFromHuggingFace: (repo: string) => Promise<CatalogEntry[]>;
  indexOllamaModels: () => Promise<CatalogIndexEntry[]>;
  indexLocalDir: (dir: string) => Promise<CatalogIndexEntry[]>;
  indexHuggingFaceRepo: (repo: string) => Promise<CatalogIndexEntry[]>;
  log: (line: string) => void;
  error: (line: string) => void;
}

const DEFAULT_DEPS: CliDeps = {
  probe,
  catalogFromOllama: () => catalogFromOllama(),
  catalogFromDir: (dir) => catalogFromDir(dir),
  catalogFromHuggingFace: (repo) => catalogFromHuggingFace(repo),
  indexOllamaModels: () => indexOllamaModels(),
  indexLocalDir: (dir) => indexLocalDir(dir),
  indexHuggingFaceRepo: (repo) => indexHuggingFaceRepo(repo),
  log: (line) => console.log(line),
  error: (line) => console.error(line),
};

/** Flags that never take a value (so they can't swallow the following positional, e.g. the model id). */
const BOOLEAN_FLAGS = new Set(["json", "experimental", "help", "h"]);
/** Flags that always consume the next token as their value (even one starting with "-", e.g. `--ctx -5`). */
const VALUE_FLAGS = new Set(["dir", "hf", "ctx", "use-case", "backend"]);

const VALID_BACKENDS: readonly Backend[] = ["llama.cpp", "ollama", "lmstudio"];
const VALID_USE_CASES: readonly UseCase[] = ["reasoning", "chat", "bulk"];

function isBackend(v: string): v is Backend {
  return v === "llama.cpp" || v === "ollama" || v === "lmstudio";
}

function isUseCase(v: string): v is UseCase {
  return v === "reasoning" || v === "chat" || v === "bulk";
}

function parseArgs(argv: string[]): { cmd: string; positional: string[]; flags: Flags } {
  const flags: Flags = Object.create(null) as Flags;
  const positional: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === undefined) continue;
    if (a === "-h" || a === "-help") {
      flags["help"] = true; // short help flag (parseArgs only special-cased --double-dash before, so -h fell through to positional)
      continue;
    }
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const next = argv[i + 1];
      // A boolean flag NEVER consumes the next token; a value flag always does; an unknown flag uses the
      // heuristic (consume unless the next token looks like another flag). This stops `plan --json <model>`
      // from swallowing the model id into `flags["json"]`.
      const takesValue = next !== undefined && !BOOLEAN_FLAGS.has(key) && (VALUE_FLAGS.has(key) || !next.startsWith("-"));
      if (takesValue) {
        flags[key] = next;
        i++;
      } else {
        flags[key] = true;
      }
    } else {
      positional.push(a);
    }
  }
  return { cmd: positional.shift() ?? "recommend", positional, flags };
}

const gi = (n: number): string => (n / GiB).toFixed(1);
const gbps = (n: number): string => (n / 1e9).toFixed(0);

function planOptions(flags: Flags): PlanOptions {
  const o: PlanOptions = {};
  const ctx = flags["ctx"];
  if (typeof ctx === "string") o.contextLength = Number(ctx);
  const uc = flags["use-case"];
  if (typeof uc === "string" && isUseCase(uc)) o.useCase = uc;
  if (flags["experimental"] === true) o.experimentalDisk = true;
  return o;
}

/** Run enabled catalog sources concurrently while preserving deterministic output order (Ollama, --dir, --hf). */
async function gatherCatalog(flags: Flags, deps: CliDeps): Promise<CatalogEntry[]> {
  const tasks: Array<Promise<CatalogEntry[]>> = [deps.catalogFromOllama()];
  const dir = flags["dir"];
  const hf = flags["hf"];
  if (typeof dir === "string") tasks.push(deps.catalogFromDir(dir));
  if (typeof hf === "string") tasks.push(deps.catalogFromHuggingFace(hf));
  const groups = await Promise.all(tasks);
  return groups.flat();
}

/** Run enabled lightweight indexers concurrently while preserving deterministic order (Ollama, --dir, --hf). */
async function indexCatalog(flags: Flags, deps: CliDeps): Promise<CatalogIndexEntry[]> {
  const tasks: Array<Promise<CatalogIndexEntry[]>> = [deps.indexOllamaModels()];
  const dir = flags["dir"];
  const hf = flags["hf"];
  if (typeof dir === "string") tasks.push(deps.indexLocalDir(dir));
  if (typeof hf === "string") tasks.push(deps.indexHuggingFaceRepo(hf));
  const groups = await Promise.all(tasks);
  return groups.flat();
}

function printHelp(log: (line: string) => void): void {
  log(`bytefit — hardware-aware local-LLM loadout planner

Usage:
  bytefit probe                      Detect GPU / VRAM / RAM / NVMe and print the hardware profile
  bytefit recommend [options]        Rank installed models best-first for this machine
  bytefit plan <model-id> [options]  Plan one model (quant + KV + offload + runtime args), or refuse

Options:
  --json                 Machine-readable JSON output
  --dir <path>           Also scan a folder of .gguf files (in addition to Ollama)
  --hf <repo>            Also rank a Hugging Face GGUF repo without downloading (opt-in network)
  --ctx <n>              Context length in tokens (default 8192)
  --use-case <c>         reasoning | chat | bulk (default chat) — gates the quant floor
  --backend <b>          llama.cpp | ollama | lmstudio (plan only; default llama.cpp)
  --experimental         Allow the experimental MoE disk-streaming tier (MoE only)
  -h, --help             Show this help

Models are read from Ollama (OLLAMA_HOST, default 127.0.0.1:11434) and any --dir folder.
Exit codes: 0 ok · 1 not found / refused · 2 usage error.`);
}

export async function runCli(argv: string[], depsOverride?: Partial<CliDeps>): Promise<number> {
  const deps: CliDeps = depsOverride ? { ...DEFAULT_DEPS, ...depsOverride } : DEFAULT_DEPS;
  const { cmd, positional, flags } = parseArgs(argv);
  const json = flags["json"] === true;

  if (cmd === "help" || flags["help"] === true || flags["h"] === true) {
    printHelp(deps.log);
    return 0;
  }

  // Reject bare value flags with no following token (usage error, exit 2).
  for (const key of VALUE_FLAGS) {
    if (flags[key] === true || flags[key] === "") {
      deps.error(`missing value for --${key}`);
      return 2;
    }
  }

  // Reject a bad --ctx at the boundary (usage error, exit 2) instead of feeding NaN/negative/0 into
  // the planner.
  const rawCtx = flags["ctx"];
  if (rawCtx !== undefined) {
    const c = typeof rawCtx === "string" ? Number(rawCtx) : NaN;
    if (!Number.isInteger(c) || c <= 0 || c > 1_048_576) {
      deps.error(`bad --ctx '${String(rawCtx)}' — expected a positive integer up to 1048576`);
      return 2;
    }
  }
  // Reject an unrecognized --use-case at the boundary (it gates the quant floor) — parity with --backend/--ctx.
  const rawUseCase = flags["use-case"];
  if (typeof rawUseCase === "string" && !isUseCase(rawUseCase)) {
    deps.error(`bad --use-case '${rawUseCase}' — expected: ${VALID_USE_CASES.join(" | ")}`);
    return 2;
  }

  if (cmd === "probe") {
    const hw = await deps.probe({ measureDisk: flags["experimental"] === true });
    if (json) {
      deps.log(JSON.stringify(hw, null, 2));
      return 0;
    }
    deps.log(`${hw.gpu.name}  ${gi(hw.vramBytes)} GiB VRAM (${gi(hw.vramFreeBytes)} free) @ ${gbps(hw.vramBandwidthBytesPerSec)} GB/s`);
    deps.log(`RAM  ${gi(hw.ramBytes)} GiB (${gi(hw.ramFreeBytes)} free) @ ${(hw.ramBandwidthBytesPerSec / 1e9).toFixed(1)} GB/s`);
    if (hw.nvmeReadBytesPerSec) deps.log(`NVMe ${(hw.nvmeReadBytesPerSec / 1e9).toFixed(2)} GB/s`);
    for (const n of hw.notes) deps.log(`note: ${n}`);
    return 0;
  }

  if (cmd === "recommend") {
    let hw: ProbeResult;
    let cat: CatalogEntry[];
    try {
      [hw, cat] = await Promise.all([
        deps.probe({ measureDisk: flags["experimental"] === true }),
        gatherCatalog(flags, deps),
      ]);
    } catch (err) {
      deps.error(`failed to read catalog: ${err instanceof Error ? err.message : String(err)}`);
      return 1;
    }
    const recs = recommend(hw, cat.map((e) => e.model), planOptions(flags));
    if (json) {
      deps.log(JSON.stringify(recs.map((r) => r.loadout), null, 2));
      return 0;
    }
    deps.log(`${hw.gpu.name} / ${gi(hw.vramBytes)} GiB VRAM / ${gi(hw.ramBytes)} GiB RAM — ${cat.length} models, ${recs.length} runnable:\n`);
    if (cat.length === 0) deps.log("No models found — is Ollama running? (run `ollama serve`) Or pass --dir <gguf-folder>.\n");
    for (const r of recs) {
      const l = r.loadout;
      // Surface the KV upper-bound caveat here (not just in `plan`): when a GGUF omits head_count_kv we
      // assume no-GQA (max KV), which can force a conservative DEGRADED verdict — say so where it shows.
      const kvCaveat = l.reasoning.some((s) => s.includes("upper bound")) ? "  * KV upper-bound (may fit a faster tier)" : "";
      deps.log(
        `  ${l.modelId.padEnd(24)} ${l.verdict.toUpperCase().padEnd(9)} ${l.quant} ${l.kvCacheType} ctx${l.contextLength}  ~${(l.predictedTokensPerSec ?? 0).toFixed(0)} tok/s  [${l.placement?.tier}]${kvCaveat}`,
      );
    }
    for (const n of hw.notes) deps.log(`note: ${n}`);
    return 0;
  }

  if (cmd === "plan") {
    const id = positional[0];
    if (!id) {
      deps.error("usage: bytefit plan <model-id> [--backend llama.cpp|ollama|lmstudio] [--ctx N] [--use-case chat|reasoning|bulk] [--experimental]");
      return 2;
    }
    const rawBackend = flags["backend"];
    const backendArg = typeof rawBackend === "string" ? rawBackend : "llama.cpp";
    if (!isBackend(backendArg)) {
      deps.error(`unknown backend '${backendArg}' (use: ${VALID_BACKENDS.join(" | ")})`);
      return 2;
    }
    let hw: ProbeResult;
    let indexed: CatalogIndexEntry[];
    try {
      [hw, indexed] = await Promise.all([
        deps.probe({ measureDisk: flags["experimental"] === true }),
        indexCatalog(flags, deps),
      ]);
    } catch (err) {
      deps.error(`failed to read catalog: ${err instanceof Error ? err.message : String(err)}`);
      return 1;
    }
    // Deterministic resolution: exact id wins; otherwise a prefix must be UNIQUE (no arbitrary pick).
    const exact = indexed.find((e) => e.id === id);
    const prefixed = indexed.filter((e) => e.id.startsWith(id));
    const matched = exact ?? (prefixed.length === 1 ? prefixed[0] : undefined);
    if (!matched) {
      if (prefixed.length > 1) {
        deps.error(`model '${id}' is ambiguous — matches: ${prefixed.map((e) => e.id).join(", ")}`);
        return 2;
      }
      deps.error(
        indexed.length
          ? `model '${id}' not found. Available: ${indexed.map((e) => e.id).join(", ")}`
          : `model '${id}' not found — catalog is empty. Is Ollama running? (run \`ollama serve\`) or pass --dir <gguf-folder>.`,
      );
      return 1;
    }
    const entry = await matched.resolve();
    if (!entry) {
      const others = indexed.filter((e) => e.id !== matched.id).map((e) => e.id);
      deps.error(
        others.length
          ? `model '${id}' not found. Available: ${others.join(", ")}`
          : `model '${id}' not found — catalog is empty. Is Ollama running? (run \`ollama serve\`) or pass --dir <gguf-folder>.`,
      );
      return 1;
    }
    const lo = plan({ hardware: hw, model: entry.model, options: planOptions(flags) });
    const out = emit(lo, backendArg);
    const exitCode = lo.verdict === "refused" ? 1 : 0;
    if (json) {
      deps.log(JSON.stringify({ loadout: lo, command: out }, null, 2));
      return exitCode;
    }

    deps.log(
      `${lo.modelId}: ${lo.verdict.toUpperCase()}${lo.quant ? ` ${lo.quant} ${lo.kvCacheType} ctx${lo.contextLength}` : ""}${lo.predictedTokensPerSec ? ` ~${lo.predictedTokensPerSec.toFixed(0)} tok/s` : ""}`,
    );
    for (const line of lo.reasoning) deps.log(`  - ${line}`);
    if (lo.refusal) deps.log(`  REFUSED [${lo.refusal.code}]: ${lo.refusal.message}\n  hint: ${lo.refusal.hint}`);
    deps.log(`\n${out.backend}:`);
    if (out.commandLine) deps.log(`  ${out.commandLine}`);
    if (out.env && Object.keys(out.env).length) deps.log(`  env: ${Object.entries(out.env).map(([k, v]) => `${k}=${v}`).join(" ")}`);
    if (out.options && Object.keys(out.options).length) deps.log(`  options: ${JSON.stringify(out.options)}`);
    for (const w of out.warnings) deps.log(`  ! ${w}`);
    return exitCode;
  }

  deps.error(`unknown command '${cmd}' (use: probe | recommend | plan <model>)`);
  return 2;
}

function isMainModule(): boolean {
  const arg1 = process.argv[1];
  if (!arg1) return false;
  try {
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(arg1);
  } catch {
    return resolve(fileURLToPath(import.meta.url)) === resolve(arg1);
  }
}

if (isMainModule()) {
  runCli(process.argv.slice(2))
    .then((code) => process.exit(code))
    .catch((err) => {
      // Redacted structured error by default; the full stack (with host paths) only under BYTEFIT_DEBUG.
      if (process.env["BYTEFIT_DEBUG"]) console.error(err);
      else
        console.error(
          `bytefit: internal error [RUNTIME_ERROR]: ${err instanceof Error ? err.message : String(err)}\n  hint: re-run with BYTEFIT_DEBUG=1 for the full stack.`,
        );
      process.exit(1);
    });
}
