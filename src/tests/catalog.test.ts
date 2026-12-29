import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { writeFile, rm, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  quantFromLabel,
  ollamaManifestPath,
  blobPathFromManifest,
  catalogFromGgufFile,
  catalogFromDir,
  catalogFromOllama,
  indexOllamaModels,
  indexLocalDir,
  GgufValueType,
} from "../index.js";
import { buildGguf, type GgufKV } from "./gguf-fixture.js";

const SAMPLE_ENTRIES: GgufKV[] = [
  { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
  { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
  { key: "general.parameter_count", type: GgufValueType.UINT64, value: 30_000_000_000 },
  { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 48 },
  { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
  { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 4 },
  { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
];

test("quantFromLabel maps Ollama labels to our QuantType", () => {
  assert.equal(quantFromLabel("Q4_K_M"), "Q4_K_M");
  assert.equal(quantFromLabel("q8_0"), "Q8_0");
  assert.equal(quantFromLabel("Q4_0"), undefined); // valid GGUF quant, but not modeled by bytefit
  assert.equal(quantFromLabel(undefined), undefined);
});

test("ollamaManifestPath resolves name:tag under the library namespace", () => {
  assert.equal(
    ollamaManifestPath(join("/m"), "qwen3.6:27b"),
    join("/m", "manifests", "registry.ollama.ai", "library", "qwen3.6", "27b"),
  );
  assert.equal(
    ollamaManifestPath(join("/m"), "qwen3.6"),
    join("/m", "manifests", "registry.ollama.ai", "library", "qwen3.6", "latest"),
  );
});

test("ollamaManifestPath throws on path traversal, separators, null bytes, and drive prefixes", () => {
  const base = join("/m");
  for (const bad of [
    "../../etc/passwd:latest",
    "foo/..:latest",
    "foo:../bar",
    "foo\\bar:latest",
    "foo\0bar:latest",
    "C:evil:latest",
    "",
    ":latest",
    "foo:",
    "/abs/model:latest",
  ]) {
    assert.throws(() => ollamaManifestPath(base, bad), Error, `expected reject for '${bad}'`);
  }
});

test("blobPathFromManifest finds the model-layer digest", () => {
  const manifest = { layers: [{ mediaType: "application/vnd.ollama.image.model", digest: "sha256:abc123" }] };
  assert.equal(blobPathFromManifest(join("/m"), manifest), join("/m", "blobs", "sha256-abc123"));
  assert.equal(blobPathFromManifest(join("/m"), { layers: [] }), undefined);
});

test("blobPathFromManifest returns undefined on malformed or traversal digests", () => {
  const base = join("/m");
  for (const digest of [
    "sha256:../../secret",
    "../etc:abc123",
    "sha256:",
    "sha256:not-hex!",
    `sha256:${"a".repeat(129)}`,
    "sha256:abc\0def",
    "sha256:..\\..\\secret",
  ]) {
    const manifest = { layers: [{ mediaType: "application/vnd.ollama.image.model", digest }] };
    assert.equal(blobPathFromManifest(base, manifest), undefined, `expected undefined for digest '${digest}'`);
  }
});

test("catalogFromGgufFile builds a CatalogEntry from a local file", async () => {
  const dir = await mkdtemp(join(tmpdir(), "bytefit-cat-"));
  const path = join(dir, "qwen3-30b.gguf");
  await writeFile(path, buildGguf(SAMPLE_ENTRIES));
  try {
    const entry = await catalogFromGgufFile(path);
    assert.ok(entry);
    assert.equal(entry.source, "local");
    assert.equal(entry.model.arch.layers, 48);
    assert.equal(entry.model.arch.kvHeads, 4);
    assert.equal(entry.model.builds[0]?.quant, "Q4_K_M");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("catalogFromOllama safely handles traversal model names without unhandled throws and preserves order with bounded concurrency", async () => {
  let inFlightShow = 0;
  let maxInFlightShow = 0;
  const models = [
    { name: "../../etc/passwd:latest", size: 1_000_000_000, details: { quantization_level: "Q4_K_M" } },
    ...Array.from({ length: 10 }, (_, i) => ({
      name: `model-${i}:7b`,
      size: 4_000_000_000 + i,
      details: { quantization_level: "Q4_K_M" },
    })),
  ];

  const fetchImpl = (async (url: string, init?: RequestInit) => {
    if (url.endsWith("/api/tags")) {
      return new Response(JSON.stringify({ models }), { status: 200 });
    }
    if (url.endsWith("/api/show")) {
      inFlightShow++;
      maxInFlightShow = Math.max(maxInFlightShow, inFlightShow);
      const parsed = JSON.parse(String(init?.body ?? "{}")) as { model: string };
      // Vary delay inversely to verify deterministic input-order preservation.
      const idx = Number(parsed.model.match(/model-(\d+)/)?.[1] ?? 0);
      await new Promise((r) => setTimeout(r, (10 - idx) * 5));
      inFlightShow--;
      if (parsed.model.includes("..")) {
        return new Response(JSON.stringify({}), { status: 200 });
      }
      return new Response(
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
        { status: 200 },
      );
    }
    return new Response("not found", { status: 404 });
  }) as unknown as typeof fetch;

  const emptyModelsDir = await mkdtemp(join(tmpdir(), "bytefit-ollama-"));
  try {
    const entries = await catalogFromOllama({ host: "http://127.0.0.1:11434", modelsDir: emptyModelsDir, fetchImpl });
    assert.ok(maxInFlightShow <= 6, `expected bounded concurrency <= 6, observed ${maxInFlightShow}`);
    assert.deepEqual(
      entries.map((e) => e.id),
      Array.from({ length: 10 }, (_, i) => `model-${i}:7b`),
    );

    // Lightweight index calls /api/tags only (zero /api/show calls).
    let showCalls = 0;
    const indexFetch = (async (url: string) => {
      if (url.endsWith("/api/tags")) return new Response(JSON.stringify({ models: models.slice(1, 4) }), { status: 200 });
      showCalls++;
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;
    const indexed = await indexOllamaModels({ host: "http://127.0.0.1:11434", modelsDir: emptyModelsDir, fetchImpl: indexFetch });
    assert.deepEqual(indexed.map((e) => e.id), ["model-0:7b", "model-1:7b", "model-2:7b"]);
    assert.equal(showCalls, 0);
  } finally {
    await rm(emptyModelsDir, { recursive: true, force: true });
  }
});

test("ollamaFetch skips 400ms retry on ECONNREFUSED/ENOTFOUND, retries once on transient errors, and leaks zero timers", async () => {
  // 1. Mock ECONNREFUSED via err.cause.code -> single attempt, no 400ms retry.
  let refusedCalls = 0;
  const refusedFetch = (async () => {
    refusedCalls++;
    const cause = Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" });
    throw Object.assign(new TypeError("fetch failed"), { cause });
  }) as unknown as typeof fetch;

  const t0 = Date.now();
  const r1 = await catalogFromOllama({ host: "http://127.0.0.1:11434", fetchImpl: refusedFetch });
  const elapsedRefused = Date.now() - t0;
  assert.deepEqual(r1, []);
  assert.equal(refusedCalls, 1, "ECONNREFUSED must not trigger retry");
  assert.ok(elapsedRefused < 350, `expected fast-fail without 400ms sleep, took ${elapsedRefused}ms`);

  // 2. Mock transient error on attempt 1 -> retries once and succeeds.
  let transientCalls = 0;
  const transientFetch = (async () => {
    transientCalls++;
    if (transientCalls === 1) throw new Error("socket hang up");
    return new Response(JSON.stringify({ models: [] }), { status: 200 });
  }) as unknown as typeof fetch;
  const r2 = await catalogFromOllama({ host: "http://127.0.0.1:11434", fetchImpl: transientFetch });
  assert.deepEqual(r2, []);
  assert.equal(transientCalls, 2, "transient warmup error must still retry once");

  // 3. Real closed loopback port in a subprocess: exits promptly with zero leaked 8s timers.
  const probeSrv = createServer();
  await new Promise<void>((r) => probeSrv.listen(0, "127.0.0.1", r));
  const closedPort = (probeSrv.address() as AddressInfo).port;
  await new Promise<void>((r) => probeSrv.close(() => r()));

  const indexModuleUrl = new URL("../index.js", import.meta.url).href;
  const script = `import { catalogFromOllama } from ${JSON.stringify(indexModuleUrl)};
const res = await catalogFromOllama({ host: "http://127.0.0.1:${closedPort}" });
if (!Array.isArray(res) || res.length !== 0) process.exit(2);`;
  const start = Date.now();
  const proc = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
    encoding: "utf8",
    timeout: 6_000,
    cwd: fileURLToPath(new URL("..", import.meta.url)),
  });
  const wallMs = Date.now() - start;
  assert.equal(proc.status, 0, `subprocess failed: ${proc.stderr}`);
  assert.ok(wallMs < 3_000, `subprocess hung for ${wallMs}ms (leaked 8s timer!)`);
});

test("catalogFromDir and indexLocalDir preserve deterministic order across multiple GGUF files", async () => {
  const dir = await mkdtemp(join(tmpdir(), "bytefit-local-dir-"));
  const names = ["a-model.gguf", "b-model.gguf", "c-model.gguf", "d-model.gguf", "notes.txt"];
  try {
    for (const n of names) {
      if (n.endsWith(".gguf")) await writeFile(join(dir, n), buildGguf(SAMPLE_ENTRIES));
      else await writeFile(join(dir, n), "ignored");
    }
    const indexed = await indexLocalDir(dir);
    const full = await catalogFromDir(dir);
    assert.deepEqual(
      full.map((e) => e.id),
      indexed.map((e) => e.id),
    );
    assert.equal(full.length, 4);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
