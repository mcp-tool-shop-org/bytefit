import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import {
  catalogFromHuggingFace,
  indexHuggingFaceRepo,
  quantFromFilename,
  parseGguf,
  ggufToModelInfo,
  GgufValueType,
} from "../index.js";
import { buildGguf, type GgufKV } from "./gguf-fixture.js";

test("quantFromFilename extracts the quant token from common GGUF names", () => {
  assert.equal(quantFromFilename("qwen2.5-14b-instruct-q4_k_m.gguf"), "Q4_K_M");
  assert.equal(quantFromFilename("Meta-Llama-3-8B.IQ4_XS.gguf"), "IQ4_XS");
  assert.equal(quantFromFilename("model.Q8_0.gguf"), "Q8_0");
  assert.equal(quantFromFilename("not-a-model.md"), undefined);
});

test("catalogFromHuggingFace lists builds + reads one header via a mocked Range fetch (no download)", async () => {
  const header = buildGguf([
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "general.parameter_count", type: GgufValueType.UINT64, value: 14_000_000_000 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 48 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 40 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 8 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  ] as GgufKV[]);

  let rangeRequested = false;
  const fetchImpl = ((url: string, init?: RequestInit) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(
        new Response(
          JSON.stringify([
            { type: "file", path: "model-Q4_K_M.gguf", size: 9_000_000_000 },
            { type: "file", path: "model-Q8_0.gguf", size: 15_000_000_000 },
            { type: "file", path: "README.md", size: 1234 },
          ]),
          { status: 200 },
        ),
      );
    }
    const headers = init?.headers as Record<string, string> | undefined;
    if (headers?.["Range"]) rangeRequested = true;
    return Promise.resolve(new Response(new Uint8Array(header), { status: 206 }));
  }) as unknown as typeof fetch;

  const entries = await catalogFromHuggingFace("org/qwen3-14b", { endpoint: "https://hf.test", fetchImpl });
  assert.equal(entries.length, 1);
  assert.equal(entries[0]?.source, "huggingface");
  assert.equal(entries[0]?.model.arch.layers, 48);
  assert.equal(entries[0]?.model.arch.kvHeads, 8); // real GQA, not assumed
  assert.deepEqual(entries[0]?.model.builds.map((b) => b.quant).sort(), ["Q4_K_M", "Q8_0"]);
  assert.ok(rangeRequested, "used a Range request, not a full download");
});

test("catalogFromHuggingFace drops malformed tree entries safely without throwing TypeError", async () => {
  const header = buildGguf([
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "general.parameter_count", type: GgufValueType.UINT64, value: 7_000_000_000 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 8 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  ]);

  const fetchImpl = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(
        new Response(
          JSON.stringify([
            null,
            42,
            "not-an-object",
            [],
            { type: 123, path: "bad-type-Q4_K_M.gguf" },
            { type: "file", path: 456 },
            { type: "file", path: "bad-size-Q4_K_M.gguf", size: "nine-gigs" },
            { type: "file", path: "valid-Q4_K_M.gguf", size: 4_500_000_000 },
          ]),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response(new Uint8Array(header), { status: 206 }));
  }) as unknown as typeof fetch;

  const entries = await catalogFromHuggingFace("org/mixed-tree", { fetchImpl });
  assert.equal(entries.length, 1);
  assert.deepEqual(entries[0]?.model.builds, [{ quant: "Q4_K_M", sizeBytes: 4_500_000_000 }]);
});

test("catalogFromHuggingFace aborts stalled tree and Range fetches via timeoutMs", async () => {
  const server = createServer((req, res) => {
    if (req.url === "/api/models/org/slow-tree/tree/main") {
      res.writeHead(200, { "content-type": "application/json" });
      res.write("[");
      return; // never ends
    }
    if (req.url === "/api/models/org/slow-range/tree/main") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: 4_500_000_000 }]));
      return;
    }
    if (req.url?.includes("/resolve/")) {
      res.writeHead(206, { "content-type": "application/octet-stream", "content-range": "bytes 0-1023/4500000000" });
      res.write(Buffer.from("GGUF"));
      return; // stalls mid-header
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address() as AddressInfo;
  const endpoint = `http://127.0.0.1:${port}`;

  try {
    const t0 = Date.now();
    assert.deepEqual(await catalogFromHuggingFace("org/slow-tree", { endpoint, timeoutMs: 100 }), []);
    assert.deepEqual(await catalogFromHuggingFace("org/slow-range", { endpoint, timeoutMs: 100 }), []);
    assert.ok(Date.now() - t0 < 2_000, "both stalled HF requests must abort promptly via timeoutMs");
  } finally {
    server.closeAllConnections();
    await new Promise<void>((r) => server.close(() => r()));
  }
});

test("catalogFromHuggingFace returns [] for a repo with no GGUFs", async () => {
  const fetchImpl = (() =>
    Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "config.json", size: 100 }]), { status: 200 }))) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/no-gguf", { fetchImpl }), []);
});

test("catalogFromHuggingFace refuses a server that ignores Range and returns a full body (no OOM)", async () => {
  // A CDN/proxy may answer a Range request with 200 + the FULL multi-GB file; buffering it would OOM.
  const fetchImpl = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: 9_000_000_000 }]), { status: 200 }));
    }
    // Status 200 (not 206) with >16 MiB body — streaming reader must refuse before buffering.
    return Promise.resolve(new Response(new Uint8Array(17 << 20), { status: 200 }));
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/ignores-range", { fetchImpl }), []);
});

test("catalogFromHuggingFace rejects invalid repo, revision, remote file paths, and non-loopback HTTP endpoints", async () => {
  let fetchCalls = 0;
  const spyFetch = (() => {
    fetchCalls++;
    return Promise.resolve(new Response("[]", { status: 200 }));
  }) as unknown as typeof fetch;

  for (const badRepo of [
    "../evil",
    "onlyone",
    "a/b/c",
    "org/..",
    "org/name?foo=1",
    "org/name#frag",
    "org/name\0bad",
    "org/a\\b",
    ".hidden/repo",
  ]) {
    assert.deepEqual(await catalogFromHuggingFace(badRepo, { fetchImpl: spyFetch }), [], `bad repo ${badRepo}`);
  }

  for (const badRev of ["../main", "main?x=1", "main#x", "a\\b", "main\0", ""]) {
    assert.deepEqual(
      await catalogFromHuggingFace("org/good", { revision: badRev, fetchImpl: spyFetch }),
      [],
      `bad revision ${badRev}`,
    );
  }

  // Non-loopback cleartext HTTP endpoint must be rejected without fetching.
  assert.deepEqual(
    await catalogFromHuggingFace("org/good", { endpoint: "http://evil.example", fetchImpl: spyFetch }),
    [],
  );
  assert.equal(fetchCalls, 0, "invalid repo/revision/endpoint must never invoke fetch");

  // Remote tree paths with traversal, backslashes, empty segments, or null bytes are skipped.
  const badPathsFetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(
        new Response(
          JSON.stringify([
            { type: "file", path: "../secret-Q4_K_M.gguf", size: 100 },
            { type: "file", path: "./model-Q4_K_M.gguf", size: 100 },
            { type: "file", path: "sub\\model-Q4_K_M.gguf", size: 100 },
            { type: "file", path: "a//model-Q4_K_M.gguf", size: 100 },
            { type: "file", path: "bad\0-Q4_K_M.gguf", size: 100 },
          ]),
          { status: 200 },
        ),
      );
    }
    return Promise.reject(new Error(`unexpected header fetch for invalid path: ${url}`));
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/bad-paths", { fetchImpl: badPathsFetch }), []);
});

test("catalogFromHuggingFace streams multi-MiB headers with contiguous non-overlapping Range requests (zero byte-0 re-reads)", async () => {
  // Build a ~2.5 MiB GGUF header (2 MiB FLOAT32 tokenizer.scores + arch metadata after it + tensors).
  const bigScores = new Array<number>(524_288).fill(0.25); // 2 MiB
  const entries: GgufKV[] = [
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "tokenizer.ggml.scores", type: GgufValueType.ARRAY, subtype: GgufValueType.FLOAT32, value: bigScores },
    { key: "tokenizer.ggml.tokens", type: GgufValueType.ARRAY, subtype: GgufValueType.STRING, value: Array.from({ length: 10_000 }, (_, i) => `tok_${i}`) },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 48 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 4 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  ];
  const tensors = [
    { name: "token_embd.weight", dims: [2048, 2048] },
    { name: "blk.0.attn_q.weight", dims: [4096, 4096] },
  ];
  const fullGguf = buildGguf(entries, { tensors });
  const expectedInfo = ggufToModelInfo(parseGguf(fullGguf));
  assert.ok(fullGguf.length > 2_100_000, `expected >2.1 MiB fixture, got ${fullGguf.length}`);

  const seenRanges: Array<{ start: number; end: number }> = [];
  const seenUrls: string[] = [];

  const server = createServer((req, res) => {
    seenUrls.push(req.url ?? "");
    if (req.url === "/api/models/org/big-header/tree/main") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify([
          { type: "file", path: "sub dir/my model-Q4_K_M.gguf", size: fullGguf.length },
        ]),
      );
      return;
    }
    if (req.url === "/org/big-header/resolve/main/sub%20dir/my%20model-Q4_K_M.gguf") {
      const rangeHeader = req.headers.range ?? "";
      const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
      if (!m) {
        res.writeHead(400);
        res.end();
        return;
      }
      const start = Number(m[1]);
      const end = Math.min(Number(m[2]), fullGguf.length - 1);
      seenRanges.push({ start, end });
      const slice = fullGguf.subarray(start, end + 1);
      res.writeHead(206, {
        "content-type": "application/octet-stream",
        "content-range": `bytes ${start}-${end}/${fullGguf.length}`,
        "content-length": String(slice.length),
      });
      res.end(slice);
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address() as AddressInfo;
  const endpoint = `http://127.0.0.1:${port}`;

  try {
    // 1. Lightweight index does ONLY the tree request, zero Range requests.
    const indexed = await indexHuggingFaceRepo("org/big-header", { endpoint });
    assert.equal(indexed.length, 1);
    assert.equal(seenRanges.length, 0, "indexHuggingFaceRepo must not issue Range requests");

    // 2. Resolving streams contiguous non-overlapping ranges with zero byte-0 re-reads.
    const entry = await indexed[0]!.resolve();
    assert.ok(entry);
    assert.equal(entry.model.arch.layers, expectedInfo.layers);
    assert.equal(entry.model.arch.kvHeads, expectedInfo.kvHeads);
    assert.equal(entry.model.totalParams, expectedInfo.totalParams);

    assert.ok(seenRanges.length >= 3, `expected >=3 sequential Range requests, got ${seenRanges.length}`);
    assert.equal(seenRanges[0]!.start, 0);
    for (let i = 1; i < seenRanges.length; i++) {
      assert.equal(
        seenRanges[i]!.start,
        seenRanges[i - 1]!.end + 1,
        `Range ${i} must be contiguous and non-overlapping: ${JSON.stringify(seenRanges)}`,
      );
      assert.ok(seenRanges[i]!.start > 0, "must never re-read from byte 0");
    }
    assert.ok(seenUrls.includes("/org/big-header/resolve/main/sub%20dir/my%20model-Q4_K_M.gguf"));
  } finally {
    server.closeAllConnections();
    await new Promise<void>((r) => server.close(() => r()));
  }
});

test("catalogFromHuggingFace enforces oversized 206, oversized tree JSON, Content-Range consistency, small 200 EOF, and redirect allowlist", async () => {
  const smallHeader = buildGguf([
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "general.parameter_count", type: GgufValueType.UINT64, value: 7_000_000_000 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 8 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  ]);

  // 1. HTTP 200 <= 16 MiB is accepted as a complete EOF buffer.
  const small200Fetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: smallHeader.length }]), { status: 200 }));
    }
    return Promise.resolve(new Response(new Uint8Array(smallHeader), { status: 200 }));
  }) as unknown as typeof fetch;
  const ok200 = await catalogFromHuggingFace("org/small200", { fetchImpl: small200Fetch });
  assert.equal(ok200.length, 1);

  // 2. Oversized HTTP 206 (>16 MiB) is rejected while streaming.
  const big206Fetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: 20 << 20 }]), { status: 200 }));
    }
    return Promise.resolve(
      new Response(new Uint8Array(17 << 20), {
        status: 206,
        headers: { "content-range": `bytes 0-${(17 << 20) - 1}/${20 << 20}` },
      }),
    );
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/big206", { fetchImpl: big206Fetch }), []);

  // 3. Oversized tree JSON (>16 MiB) is rejected.
  const bigTreeFetch = (() =>
    Promise.resolve(new Response(new Uint8Array(17 << 20), { status: 200 }))) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/bigtree", { fetchImpl: bigTreeFetch }), []);

  // 4. Mismatched Content-Range start offset on 206 is rejected.
  const badRangeFetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: 100_000 }]), { status: 200 }));
    }
    return Promise.resolve(
      new Response(new Uint8Array(smallHeader), {
        status: 206,
        headers: { "content-range": `bytes 500-${500 + smallHeader.length - 1}/100000` },
      }),
    );
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/badrange", { fetchImpl: badRangeFetch }), []);

  // 5. Redirect allowlist: huggingface.co -> *.hf.co succeeds; evil.example and http downgrade fail.
  const redirectAllowFetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: smallHeader.length }]), { status: 200 }));
    }
    if (url.startsWith("https://huggingface.co/")) {
      return Promise.resolve(new Response(null, { status: 302, headers: { location: "https://cdn-lfs-us-1.hf.co/blob.gguf" } }));
    }
    return Promise.resolve(
      new Response(new Uint8Array(smallHeader), {
        status: 206,
        headers: { "content-range": `bytes 0-${smallHeader.length - 1}/${smallHeader.length}` },
      }),
    );
  }) as unknown as typeof fetch;
  assert.equal((await catalogFromHuggingFace("org/redir-ok", { fetchImpl: redirectAllowFetch })).length, 1);

  const redirectEvilFetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: smallHeader.length }]), { status: 200 }));
    }
    return Promise.resolve(new Response(null, { status: 302, headers: { location: "https://evil.example/blob.gguf" } }));
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/redir-evil", { fetchImpl: redirectEvilFetch }), []);

  const redirectDowngradeFetch = ((url: string) => {
    if (url.includes("/api/models/")) {
      return Promise.resolve(new Response(JSON.stringify([{ type: "file", path: "model-Q4_K_M.gguf", size: smallHeader.length }]), { status: 200 }));
    }
    return Promise.resolve(new Response(null, { status: 302, headers: { location: "http://huggingface.co/blob.gguf" } }));
  }) as unknown as typeof fetch;
  assert.deepEqual(await catalogFromHuggingFace("org/redir-down", { fetchImpl: redirectDowngradeFetch }), []);
});
