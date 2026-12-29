import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { spawn, spawnSync } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { runCli, type CliDeps } from "../cli.js";
import { GiB, GgufValueType, type CatalogEntry, type CatalogIndexEntry, type ProbeResult } from "../index.js";
import { buildGguf, type GgufKV } from "./gguf-fixture.js";

// The CLI is the user-facing contract: exit codes (0 ok / 1 not-found-or-refused / 2 usage) and arg
// parsing were entirely untested. Spawn the built CLI so the real entry path is exercised end-to-end.
const CLI = fileURLToPath(new URL("../cli.js", import.meta.url));
const run = (args: string[], env?: NodeJS.ProcessEnv) =>
  spawnSync(process.execPath, [CLI, ...args], {
    encoding: "utf8",
    timeout: 30_000,
    ...(env ? { env: { ...process.env, ...env } } : {}),
  });

function runAsync(
  args: string[],
  env?: NodeJS.ProcessEnv,
): Promise<{ status: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [CLI, ...args], {
      ...(env ? { env: { ...process.env, ...env } } : {}),
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (d: string) => { stdout += d; });
    child.stderr.on("data", (d: string) => { stderr += d; });
    child.on("error", reject);
    child.on("close", (status) => resolve({ status, stdout, stderr }));
  });
}

const FAKE_HW: ProbeResult = {
  gpu: {
    vendor: "nvidia",
    name: "Test GPU 24G",
    vramTotalBytes: 24 * GiB,
    vramFreeBytes: 22 * GiB,
    bandwidthBytesPerSec: 900e9,
    bandwidthConfidence: "measured",
  },
  vramBytes: 24 * GiB,
  vramFreeBytes: 22 * GiB,
  vramBandwidthBytesPerSec: 900e9,
  ramBytes: 64 * GiB,
  ramFreeBytes: 56 * GiB,
  ramBandwidthBytesPerSec: 80e9,
  ramConfidence: "estimated",
  nvmeConfidence: "unknown",
  notes: [],
};

function fakeEntry(id: string, source: "ollama" | "local" | "huggingface"): CatalogEntry {
  return {
    id,
    source,
    model: {
      id,
      totalParams: 7e9,
      isMoE: false,
      arch: { layers: 32, kvHeads: 8, headDim: 128 },
      builds: [{ quant: "Q4_K_M", sizeBytes: 4.5 * GiB }],
    },
  };
}

test("--help / -h / help all exit 0 and print usage", () => {
  for (const arg of ["--help", "-h", "help"]) {
    const r = run([arg]);
    assert.equal(r.status, 0, `${arg} should exit 0`);
    assert.match(r.stdout, /hardware-aware local-LLM loadout planner/, `${arg} prints usage`);
  }
});

test("plan with no model id is a usage error (exit 2)", () => {
  assert.equal(run(["plan"]).status, 2);
});

test("an unknown command exits 2 with a message", () => {
  const r = run(["frobnicate"]);
  assert.equal(r.status, 2);
  assert.match(r.stderr, /unknown command/);
});

test("an unknown backend exits 2 before probing", () => {
  const r = run(["plan", "some-model", "--backend", "nonsense"]);
  assert.equal(r.status, 2);
  assert.match(r.stderr, /unknown backend/);
});

test("a bad --ctx is rejected at the boundary (exit 2), never fed to the planner", () => {
  for (const ctx of ["abc", "-5", "0", "1e999"]) {
    assert.equal(run(["plan", "m", "--ctx", ctx]).status, 2, `--ctx ${ctx} should exit 2`);
  }
});

test("an unrecognized --use-case is rejected at the boundary (exit 2)", () => {
  assert.equal(run(["recommend", "--use-case", "bogus"]).status, 2);
});

test("a boolean flag before the model id does not swallow it (exit != 2 usage error)", () => {
  // If --json swallowed the id, plan would have no positional and exit 2 'usage'. A bogus id instead
  // reaches resolution and exits 1 (not found) — proving the id was parsed, not eaten by the flag.
  const r = run(["plan", "--json", "definitely-not-a-real-model-zzz"]);
  assert.notEqual(r.status, 2, "the model id must be parsed, not consumed by --json");
});

test("recommend runs probe and all enabled catalog sources concurrently while preserving deterministic source order", async () => {
  const events: string[] = [];
  let finished = 0;
  const startAndDelay = async <T>(label: string, ms: number, value: T): Promise<T> => {
    events.push(`start:${label}`);
    await new Promise((r) => setTimeout(r, ms));
    finished++;
    events.push(`end:${label}`);
    return value;
  };

  const logs: string[] = [];
  const deps: Partial<CliDeps> = {
    probe: () => startAndDelay("probe", 60, FAKE_HW),
    // Reverse finish delays: hf finishes first, then dir, then ollama.
    catalogFromOllama: () => startAndDelay("ollama", 50, [fakeEntry("o-model", "ollama")]),
    catalogFromDir: () => startAndDelay("dir", 30, [fakeEntry("d-model", "local")]),
    catalogFromHuggingFace: () => startAndDelay("hf", 10, [fakeEntry("h-model", "huggingface")]),
    log: (s) => logs.push(s),
    error: () => {},
  };

  const code = await runCli(["recommend", "--dir", "/models", "--hf", "org/repo", "--json"], deps);
  assert.equal(code, 0);
  assert.equal(finished, 4);

  // All 4 tasks must have started before the first one ended.
  const firstEndIdx = events.findIndex((e) => e.startsWith("end:"));
  const startedBeforeFirstEnd = events.slice(0, firstEndIdx);
  assert.deepEqual(startedBeforeFirstEnd.sort(), ["start:dir", "start:hf", "start:ollama", "start:probe"]);

  // Deterministic order: all 3 models present (same score => stable order: ollama, dir, hf).
  const parsed = JSON.parse(logs.join("\n")) as Array<{ modelId: string }>;
  assert.deepEqual(parsed.map((x) => x.modelId), ["o-model", "d-model", "h-model"]);
});

test("plan runs probe + lightweight index concurrently and hydrates ONLY the matched model (0 on missing/ambiguous)", async () => {
  const hydrated: string[] = [];
  const makeIdx = (id: string, source: "ollama" | "local" | "huggingface"): CatalogIndexEntry => ({
    id,
    source,
    resolve: async () => {
      hydrated.push(id);
      return fakeEntry(id, source);
    },
  });

  const events: string[] = [];
  const delayIdx = async (label: string, ms: number, items: CatalogIndexEntry[]): Promise<CatalogIndexEntry[]> => {
    events.push(`start:${label}`);
    await new Promise((r) => setTimeout(r, ms));
    events.push(`end:${label}`);
    return items;
  };

  const baseDeps = (out: string[], err: string[]): Partial<CliDeps> => ({
    probe: async () => {
      events.push("start:probe");
      await new Promise((r) => setTimeout(r, 40));
      events.push("end:probe");
      return FAKE_HW;
    },
    indexOllamaModels: () => delayIdx("ollama", 35, [makeIdx("alpha:7b", "ollama"), makeIdx("beta:7b", "ollama")]),
    indexLocalDir: () => delayIdx("dir", 20, [makeIdx("beta-local.gguf", "local"), makeIdx("gamma.gguf", "local")]),
    indexHuggingFaceRepo: () => delayIdx("hf", 5, [makeIdx("org/hf-model", "huggingface")]),
    log: (s) => out.push(s),
    error: (s) => err.push(s),
  });

  // 1. Unique match hydrates ONLY the matched model, with probe + index overlapping.
  {
    const out: string[] = [];
    const err: string[] = [];
    const code = await runCli(["plan", "gamma", "--dir", "/m", "--hf", "org/hf-model", "--json"], baseDeps(out, err));
    assert.equal(code, 0, err.join("\n"));
    assert.deepEqual(hydrated, ["gamma.gguf"], "must hydrate ONLY the uniquely matched model");
    const firstEndIdx = events.findIndex((e) => e.startsWith("end:"));
    assert.deepEqual(events.slice(0, firstEndIdx).sort(), ["start:dir", "start:hf", "start:ollama", "start:probe"]);
  }

  // 2. Missing model hydrates ZERO models and lists all discovered IDs in deterministic order (ollama, dir, hf).
  {
    hydrated.length = 0;
    const out: string[] = [];
    const err: string[] = [];
    const code = await runCli(["plan", "missing", "--dir", "/m", "--hf", "org/hf-model"], baseDeps(out, err));
    assert.equal(code, 1);
    assert.deepEqual(hydrated, [], "missing model must hydrate ZERO entries");
    assert.equal(
      err[0],
      "model 'missing' not found. Available: alpha:7b, beta:7b, beta-local.gguf, gamma.gguf, org/hf-model",
    );
  }

  // 3. Ambiguous prefix hydrates ZERO models and preserves exact ambiguity error.
  {
    hydrated.length = 0;
    const out: string[] = [];
    const err: string[] = [];
    const code = await runCli(["plan", "beta", "--dir", "/m", "--hf", "org/hf-model"], baseDeps(out, err));
    assert.equal(code, 2);
    assert.deepEqual(hydrated, [], "ambiguous prefix must hydrate ZERO entries");
    assert.equal(err[0], "model 'beta' is ambiguous — matches: beta:7b, beta-local.gguf");
  }
});

test("real CLI subprocess: plan hydrates only the single matched model across mock Ollama + local --dir", async () => {
  const showCalls: string[] = [];
  const server = createServer((req, res) => {
    if (req.url === "/api/tags") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          models: [
            { name: "alpha:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
            { name: "beta:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
            { name: "beta:14b", size: 9_000_000_000, details: { quantization_level: "Q4_K_M" } },
          ],
        }),
      );
      return;
    }
    if (req.url === "/api/show") {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { model: string };
        showCalls.push(parsed.model);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            model_info: {
              "general.architecture": "qwen3",
              "general.parameter_count": 7_000_000_000,
              "qwen3.block_count": 32,
              "qwen3.attention.head_count": 32,
              "qwen3.attention.head_count_kv": 8,
              "qwen3.attention.key_length": 128,
            },
          }),
        );
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address() as AddressInfo;

  const tmp = await mkdtemp(join(tmpdir(), "bytefit-cli-e2e-"));
  const emptyModels = await mkdtemp(join(tmpdir(), "bytefit-cli-ollama-"));
  const ggufEntries: GgufKV[] = [
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "general.parameter_count", type: GgufValueType.UINT64, value: 7_000_000_000 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 8 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  ];
  await writeFile(join(tmp, "local-a.gguf"), buildGguf(ggufEntries));
  const env = { OLLAMA_HOST: `http://127.0.0.1:${port}`, OLLAMA_MODELS: emptyModels };

  try {
    // Missing model -> exit 1, zero /api/show calls, deterministic listing order.
    showCalls.length = 0;
    const missing = await runAsync(["plan", "nope", "--dir", tmp], env);
    assert.equal(missing.status, 1);
    assert.deepEqual(showCalls, []);
    assert.match(missing.stderr, /Available: alpha:7b, beta:7b, beta:14b, local-a\.gguf/);

    // Ambiguous prefix -> exit 2, zero /api/show calls.
    showCalls.length = 0;
    const ambig = await runAsync(["plan", "beta", "--dir", tmp], env);
    assert.equal(ambig.status, 2);
    assert.deepEqual(showCalls, []);
    assert.match(ambig.stderr, /model 'beta' is ambiguous — matches: beta:7b, beta:14b/);

    // Matched Ollama model -> exit 0, hydrates ONLY alpha:7b.
    showCalls.length = 0;
    const okOllama = await runAsync(["plan", "alpha:7b", "--dir", tmp, "--json"], env);
    assert.equal(okOllama.status, 0, okOllama.stderr);
    assert.deepEqual(showCalls, ["alpha:7b"]);

    // Matched local model -> exit 0, ZERO /api/show calls.
    showCalls.length = 0;
    const okLocal = await runAsync(["plan", "local-a.gguf", "--dir", tmp, "--json"], env);
    assert.equal(okLocal.status, 0, okLocal.stderr);
    assert.deepEqual(showCalls, []);
  } finally {
    server.closeAllConnections();
    await new Promise<void>((r) => server.close(() => r()));
    await rm(tmp, { recursive: true, force: true });
    await rm(emptyModels, { recursive: true, force: true });
  }
});
