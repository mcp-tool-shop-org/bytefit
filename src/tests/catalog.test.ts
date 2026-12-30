import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { mkdir, writeFile, rm, mkdtemp } from "node:fs/promises";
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

const SHOW_OK_BODY = JSON.stringify({
  model_info: {
    "general.architecture": "qwen3",
    "general.parameter_count": 7_000_000_000,
    "qwen3.block_count": 32,
    "qwen3.attention.head_count": 32,
    "qwen3.attention.head_count_kv": 8,
    "qwen3.attention.key_length": 128,
  },
});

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

test("blobPathFromManifest finds the model-layer digest and guards malformed runtime shapes", () => {
  const manifest = { layers: [{ mediaType: "application/vnd.ollama.image.model", digest: "sha256:abc123" }] };
  assert.equal(blobPathFromManifest(join("/m"), manifest), join("/m", "blobs", "sha256-abc123"));
  assert.equal(blobPathFromManifest(join("/m"), { layers: [] }), undefined);

  // Runtime-invalid shapes passed via untrusted callers must return undefined, never throw TypeError.
  const badManifests: unknown[] = [
    null,
    undefined,
    "string",
    [],
    { layers: "not-an-array" },
    { layers: [null, 42, { mediaType: "application/vnd.ollama.image.model", digest: 123 }] },
  ];
  for (const bad of badManifests) {
    assert.equal(blobPathFromManifest(join("/m"), bad as { layers?: Array<{ mediaType?: string; digest?: string }> }), undefined);
  }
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

test("catalogFromOllama reads authoritative local blob GGUF and falls back to /api/show on corrupt manifests", async () => {
  const modelsDir = await mkdtemp(join(tmpdir(), "bytefit-ollama-blob-"));
  try {
    // 1. Valid local manifest + blob GGUF -> resolves from blob with ZERO /api/show calls.
    const validManifest = ollamaManifestPath(modelsDir, "good:30b");
    await mkdir(join(modelsDir, "manifests", "registry.ollama.ai", "library", "good"), { recursive: true });
    await mkdir(join(modelsDir, "blobs"), { recursive: true });
    await writeFile(
      validManifest,
      JSON.stringify({ layers: [{ mediaType: "application/vnd.ollama.image.model", digest: "sha256:deadbeef" }] }),
    );
    await writeFile(join(modelsDir, "blobs", "sha256-deadbeef"), buildGguf(SAMPLE_ENTRIES));

    // 2. Corrupt manifests (wrong JSON shape: layers is a string, null, non-JSON) -> fall back to /api/show without throwing.
    const corruptShapes: Array<[string, string]> = [
      ["badshape:7b", JSON.stringify({ layers: "not-an-array" })],
      ["badnull:7b", "null"],
      ["badjson:7b", "{not valid json"],
    ];
    for (const [name, content] of corruptShapes) {
      const mPath = ollamaManifestPath(modelsDir, name);
      const repo = name.split(":")[0] ?? name;
      await mkdir(join(modelsDir, "manifests", "registry.ollama.ai", "library", repo), { recursive: true });
      await writeFile(mPath, content);
    }

    const showCalls: string[] = [];
    const fetchImpl = ((url: string, init?: RequestInit) => {
      if (url.endsWith("/api/tags")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              models: [
                { name: "good:30b", size: 18_000_000_000, details: { quantization_level: "Q4_K_M" } },
                { name: "badshape:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
                { name: "badnull:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
                { name: "badjson:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
              ],
            }),
            { status: 200 },
          ),
        );
      }
      if (url.endsWith("/api/show")) {
        const parsed = JSON.parse(typeof init?.body === "string" ? init.body : "{}") as { model: string };
        showCalls.push(parsed.model);
        return Promise.resolve(new Response(SHOW_OK_BODY, { status: 200 }));
      }
      return Promise.resolve(new Response("not found", { status: 404 }));
    }) as unknown as typeof fetch;

    const entries = await catalogFromOllama({ host: "http://127.0.0.1:11434", modelsDir, fetchImpl });
    assert.deepEqual(
      entries.map((e) => e.id),
      ["good:30b", "badshape:7b", "badnull:7b", "badjson:7b"],
    );
    assert.equal(entries[0]?.model.arch.layers, 48, "valid blob GGUF resolved directly");
    assert.equal(entries[0]?.note, undefined, "blob resolution needs no /api/show note");
    assert.deepEqual(showCalls.sort(), ["badjson:7b", "badnull:7b", "badshape:7b"]);
  } finally {
    await rm(modelsDir, { recursive: true, force: true });
  }
});

test("catalogFromOllama safely ignores malformed /api/tags and /api/show payloads without throwing", async () => {
  const modelsDir = await mkdtemp(join(tmpdir(), "bytefit-ollama-malformed-"));
  try {
    // 1. Various malformed /api/tags bodies -> return [].
    for (const tagsBody of ["null", "[]", JSON.stringify({ models: "oops" }), JSON.stringify({ models: [null, 42, { name: "" }, { name: 99 }] })]) {
      const fetchImpl = (() => Promise.resolve(new Response(tagsBody, { status: 200 }))) as unknown as typeof fetch;
      const entries = await catalogFromOllama({ host: "http://127.0.0.1:11434", modelsDir, fetchImpl });
      assert.deepEqual(entries, []);
    }

    // 2. Malformed /api/show bodies + mixed valid/invalid model_info fields never throw TypeError.
    const mixedFetch = ((url: string, init?: RequestInit) => {
      if (url.endsWith("/api/tags")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              models: [
                null,
                { name: 123 },
                { name: "null-show:7b", size: "bad-size", details: "bad-details" },
                { name: "bad-info:7b", details: { quantization_level: 123 } },
                { name: "mixed-info:7b", size: 4_500_000_000, details: { quantization_level: "Q4_K_M" } },
              ],
            }),
            { status: 200 },
          ),
        );
      }
      const parsed = JSON.parse(typeof init?.body === "string" ? init.body : "{}") as { model: string };
      if (parsed.model === "null-show:7b") return Promise.resolve(new Response("null", { status: 200 }));
      if (parsed.model === "bad-info:7b") return Promise.resolve(new Response(JSON.stringify({ model_info: "not-an-object" }), { status: 200 }));
      return Promise.resolve(
        new Response(
          JSON.stringify({
            model_info: {
              "invalid.nested": { unsupported: true },
              "invalid.null": null,
              "general.architecture": "qwen3",
              "general.parameter_count": 7_000_000_000,
              "qwen3.block_count": 32,
              "qwen3.attention.head_count": 32,
              "qwen3.attention.head_count_kv": 8,
              "qwen3.attention.key_length": 128,
            },
          }),
          { status: 200 },
        ),
      );
    }) as unknown as typeof fetch;

    const entries = await catalogFromOllama({ host: "http://127.0.0.1:11434", modelsDir, fetchImpl: mixedFetch });
    assert.deepEqual(entries.map((e) => e.id), ["mixed-info:7b"]);
  } finally {
    await rm(modelsDir, { recursive: true, force: true });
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
      const parsed = JSON.parse(typeof init?.body === "string" ? init.body : "{}") as { model: string };
      // Vary delay inversely to verify deterministic input-order preservation.
      const idx = Number(parsed.model.match(/model-(\d+)/)?.[1] ?? 0);
      await new Promise((r) => setTimeout(r, (10 - idx) * 5));
      inFlightShow--;
      if (parsed.model.includes("..")) {
        return new Response(JSON.stringify({}), { status: 200 });
      }
      return new Response(SHOW_OK_BODY, { status: 200 });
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
    const indexFetch = ((url: string) => {
      if (url.endsWith("/api/tags")) return Promise.resolve(new Response(JSON.stringify({ models: models.slice(1, 4) }), { status: 200 }));
      showCalls++;
      return Promise.resolve(new Response("{}", { status: 200 }));
    }) as unknown as typeof fetch;
    const indexed = await indexOllamaModels({ host: "http://127.0.0.1:11434", modelsDir: emptyModelsDir, fetchImpl: indexFetch });
    assert.deepEqual(indexed.map((e) => e.id), ["model-0:7b", "model-1:7b", "model-2:7b"]);
    assert.equal(showCalls, 0);
  } finally {
    await rm(emptyModelsDir, { recursive: true, force: true });
  }
});

test("ollamaFetch skips 400ms retry on ECONNREFUSED/ENOTFOUND, honors timeoutMs, retries once on transient errors, and leaks zero timers", async () => {
  // 1. Mock ECONNREFUSED via err.cause.code -> single attempt, no 400ms retry.
  let refusedCalls = 0;
  const refusedFetch = (() => {
    refusedCalls++;
    const cause = Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" });
    return Promise.reject(Object.assign(new TypeError("fetch failed"), { cause }));
  }) as unknown as typeof fetch;

  const t0 = Date.now();
  const r1 = await catalogFromOllama({ host: "http://127.0.0.1:11434", fetchImpl: refusedFetch });
  const elapsedRefused = Date.now() - t0;
  assert.deepEqual(r1, []);
  assert.equal(refusedCalls, 1, "ECONNREFUSED must not trigger retry");
  assert.ok(elapsedRefused < 350, `expected fast-fail without 400ms sleep, took ${elapsedRefused}ms`);

  // 2. Mock transient error on attempt 1 -> retries once and succeeds.
  let transientCalls = 0;
  const transientFetch = (() => {
    transientCalls++;
    if (transientCalls === 1) return Promise.reject(new Error("socket hang up"));
    return Promise.resolve(new Response(JSON.stringify({ models: [] }), { status: 200 }));
  }) as unknown as typeof fetch;
  const r2 = await catalogFromOllama({ host: "http://127.0.0.1:11434", fetchImpl: transientFetch });
  assert.deepEqual(r2, []);
  assert.equal(transientCalls, 2, "transient warmup error must still retry once");

  // 3. Stalled server aborts promptly under timeoutMs.
  const slowServer = createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.write('{"models":');
    // Never ends.
  });
  await new Promise<void>((r) => slowServer.listen(0, "127.0.0.1", r));
  const slowPort = (slowServer.address() as AddressInfo).port;
  try {
    const startSlow = Date.now();
    const resSlow = await catalogFromOllama({ host: `http://127.0.0.1:${slowPort}`, timeoutMs: 80 });
    assert.deepEqual(resSlow, []);
    assert.ok(Date.now() - startSlow < 2_500, "stalled Ollama fetch must abort via timeoutMs");
  } finally {
    slowServer.closeAllConnections();
    await new Promise<void>((r) => slowServer.close(() => r()));
  }

  // 4. Real closed loopback port in a subprocess: exits promptly with zero leaked 8s timers.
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

test("catalogFromDir and indexLocalDir preserve deterministic order, skip corrupt .gguf files, and propagate ENOENT", async () => {
  const dir = await mkdtemp(join(tmpdir(), "bytefit-local-dir-"));
  const names = ["a-model.gguf", "b-model.gguf", "corrupt.gguf", "c-model.gguf", "notes.txt"];
  try {
    for (const n of names) {
      if (n === "corrupt.gguf") await writeFile(join(dir, n), "not a valid gguf");
      else if (n.endsWith(".gguf")) await writeFile(join(dir, n), buildGguf(SAMPLE_ENTRIES));
      else await writeFile(join(dir, n), "ignored");
    }
    const indexed = await indexLocalDir(dir);
    assert.equal(indexed.length, 4);
    const full = await catalogFromDir(dir);
    assert.deepEqual(
      full.map((e) => e.id),
      ["a-model.gguf", "b-model.gguf", "c-model.gguf"],
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }

  // Missing directory must reject (not silently return []).
  const missing = join(tmpdir(), `bytefit-no-such-local-${process.pid}-${Date.now()}`);
  await assert.rejects(() => indexLocalDir(missing), { code: "ENOENT" });
  await assert.rejects(() => catalogFromDir(missing), { code: "ENOENT" });
});
