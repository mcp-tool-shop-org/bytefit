import { test } from "node:test";
import assert from "node:assert/strict";
import { open, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  parseGguf,
  parseGgufStream,
  createFileByteSource,
  computeParams,
  ggufToModelInfo,
  parseSizeLabel,
  readGgufMetadata,
  GgufValueType,
  GgufError,
  GgufTruncatedError,
  type ByteSource,
} from "../index.js";
import { buildGguf, type GgufKV } from "./gguf-fixture.js";

const moe: GgufKV[] = [
  { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
  { key: "general.file_type", type: GgufValueType.UINT32, value: 15 }, // Q4_K_M
  { key: "general.parameter_count", type: GgufValueType.UINT64, value: 30_500_000_000 },
  { key: "general.size_label", type: GgufValueType.STRING, value: "30B" },
  { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 48 },
  { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
  { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 4 },
  { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
  { key: "qwen3.embedding_length", type: GgufValueType.UINT32, value: 2048 },
  { key: "qwen3.context_length", type: GgufValueType.UINT32, value: 32768 },
  { key: "qwen3.expert_count", type: GgufValueType.UINT32, value: 128 },
  { key: "qwen3.expert_used_count", type: GgufValueType.UINT32, value: 8 },
  { key: "tokenizer.ggml.tokens", type: GgufValueType.ARRAY, subtype: GgufValueType.STRING, value: ["<a>", "<b>", "<c>"] },
];

test("parseGguf round-trips header + KV (incl. string arrays)", () => {
  const h = parseGguf(buildGguf(moe));
  assert.equal(h.version, 3);
  assert.equal(h.kvCount, moe.length);
  assert.equal(h.metadata.get("general.architecture"), "qwen3");
  assert.equal(h.metadata.get("qwen3.expert_count"), 128);
  assert.deepEqual(h.metadata.get("tokenizer.ggml.tokens"), ["<a>", "<b>", "<c>"]);
});

test("parseGguf supports skipPrefixes while preserving identical model info and param counts", () => {
  const tensors = [
    { name: "token_embd.weight", dims: [100, 100] },
    { name: "blk.0.ffn_down_exps.weight", dims: [100, 100, 128] },
  ];
  const entries: GgufKV[] = [
    ...moe,
    { key: "tokenizer.ggml.scores", type: GgufValueType.ARRAY, subtype: GgufValueType.FLOAT32, value: [0.1, 0.2, 0.3] },
  ];
  const buf = buildGguf(entries, { tensors });
  const full = parseGguf(buf);
  const skipped = parseGguf(buf, { skipPrefixes: ["tokenizer."] });

  assert.ok(full.metadata.has("tokenizer.ggml.tokens"));
  assert.equal(skipped.metadata.has("tokenizer.ggml.tokens"), false);
  assert.equal(skipped.metadata.has("tokenizer.ggml.scores"), false);
  assert.deepEqual(ggufToModelInfo(skipped), ggufToModelInfo(full));
  assert.deepEqual(computeParams(skipped.metadata, skipped.tensors), computeParams(full.metadata, full.tensors));
});

test("ggufToModelInfo maps an MoE model", () => {
  const info = ggufToModelInfo(parseGguf(buildGguf(moe)));
  assert.equal(info.architecture, "qwen3");
  assert.equal(info.layers, 48);
  assert.equal(info.kvHeads, 4);
  assert.equal(info.headDim, 128);
  assert.equal(info.isMoE, true);
  assert.equal(info.expertCount, 128);
  assert.equal(info.activeExperts, 8);
  assert.equal(info.quant, "Q4_K_M");
  assert.equal(info.totalParams, 30_500_000_000);
  assert.equal(info.contextLength, 32768);
});

test("headDim falls back to embedding_length / head_count; dense has no experts", () => {
  const dense: GgufKV[] = [
    { key: "general.architecture", type: GgufValueType.STRING, value: "llama" },
    { key: "llama.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "llama.embedding_length", type: GgufValueType.UINT32, value: 4096 },
    { key: "llama.block_count", type: GgufValueType.UINT32, value: 32 },
  ];
  const info = ggufToModelInfo(parseGguf(buildGguf(dense)));
  assert.equal(info.headDim, 128); // 4096 / 32
  assert.equal(info.kvHeads, 32); // falls back to head_count when no GQA key
  assert.equal(info.isMoE, false);
  assert.equal(info.expertCount, 0);
});

test("parseSizeLabel handles K/M/B/T", () => {
  assert.equal(parseSizeLabel("7B"), 7e9);
  assert.equal(parseSizeLabel("30.5B"), 30.5e9);
  assert.equal(parseSizeLabel("671B"), 671e9);
  assert.equal(parseSizeLabel("1.5T"), 1.5e12);
  assert.equal(parseSizeLabel(undefined), undefined);
});

test("bad magic throws GgufError; truncated buffer throws GgufTruncatedError", () => {
  assert.throws(() => parseGguf(Buffer.alloc(24)), GgufError);
  const buf = buildGguf(moe);
  assert.throws(() => parseGguf(buf.subarray(0, 28)), GgufTruncatedError);
});

test("computeParams: exact total + MoE activated params from tensor info", () => {
  const entries: GgufKV[] = [
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "qwen3.expert_count", type: GgufValueType.UINT32, value: 128 },
    { key: "qwen3.expert_used_count", type: GgufValueType.UINT32, value: 8 },
  ];
  const tensors = [
    { name: "token_embd.weight", dims: [100, 100] }, // 10,000 always-on
    { name: "blk.0.ffn_down_exps.weight", dims: [100, 100, 128] }, // 1,280,000 (all 128 experts)
  ];
  const info = ggufToModelInfo(parseGguf(buildGguf(entries, { tensors })));
  assert.equal(info.totalParams, 10_000 + 1_280_000);
  assert.equal(info.activatedParams, 10_000 + 1_280_000 * (8 / 128)); // 90,000
  assert.equal(info.isMoE, true);
});

test("readGgufMetadata reads metadata from a real file", async () => {
  const path = join(tmpdir(), `bytefit-test-${process.pid}.gguf`);
  await writeFile(path, buildGguf(moe));
  try {
    const info = ggufToModelInfo(await readGgufMetadata(path));
    assert.equal(info.architecture, "qwen3");
    assert.equal(info.quant, "Q4_K_M");
    assert.equal(info.isMoE, true);
  } finally {
    await rm(path, { force: true });
  }
});

test("parseGgufStream reads multi-MiB local header in a single pass, seeks past skipped scalar arrays, and matches parseGguf identically", async () => {
  const scores = new Array<number>(524_288).fill(0.5); // 2 MiB FLOAT32 array
  const tokens = Array.from({ length: 20_000 }, (_, i) => `tok_${i}`);
  const entries: GgufKV[] = [
    { key: "general.architecture", type: GgufValueType.STRING, value: "qwen3" },
    { key: "tokenizer.ggml.scores", type: GgufValueType.ARRAY, subtype: GgufValueType.FLOAT32, value: scores },
    { key: "tokenizer.ggml.tokens", type: GgufValueType.ARRAY, subtype: GgufValueType.STRING, value: tokens },
    { key: "general.file_type", type: GgufValueType.UINT32, value: 15 },
    { key: "qwen3.block_count", type: GgufValueType.UINT32, value: 48 },
    { key: "qwen3.attention.head_count", type: GgufValueType.UINT32, value: 32 },
    { key: "qwen3.attention.head_count_kv", type: GgufValueType.UINT32, value: 4 },
    { key: "qwen3.attention.key_length", type: GgufValueType.UINT32, value: 128 },
    { key: "qwen3.expert_count", type: GgufValueType.UINT32, value: 128 },
    { key: "qwen3.expert_used_count", type: GgufValueType.UINT32, value: 8 },
  ];
  const tensors = [
    { name: "token_embd.weight", dims: [1024, 1024] },
    { name: "blk.0.ffn_gate_exps.weight", dims: [512, 512, 128] },
  ];
  const fullBuf = buildGguf(entries, { tensors });
  const expectedHeader = parseGguf(fullBuf);
  const expectedInfo = ggufToModelInfo(expectedHeader);
  const expectedParams = computeParams(expectedHeader.metadata, expectedHeader.tensors);

  const path = join(tmpdir(), `bytefit-stream-${process.pid}.gguf`);
  await writeFile(path, fullBuf);

  const offsets: number[] = [];
  let totalBytesRead = 0;

  try {
    const fh = await open(path, "r");
    try {
      const { size } = await fh.stat();
      const baseSource = createFileByteSource(fh, size);
      const spySource: ByteSource = {
        totalSize: baseSource.totalSize,
        seekable: baseSource.seekable,
        chunkSize: baseSource.chunkSize,
        async readAt(offset: number, length: number): Promise<Buffer> {
          offsets.push(offset);
          const chunk = await baseSource.readAt(offset, length);
          totalBytesRead += chunk.length;
          return chunk;
        },
      };

      const streamed = await parseGgufStream(spySource, { skipPrefixes: ["tokenizer."] });
      assert.equal(streamed.metadata.has("tokenizer.ggml.scores"), false);
      assert.equal(streamed.metadata.has("tokenizer.ggml.tokens"), false);
      assert.deepEqual(ggufToModelInfo(streamed), expectedInfo);
      assert.deepEqual(computeParams(streamed.metadata, streamed.tensors), expectedParams);

      // Single-pass invariant: strictly increasing offsets, ZERO byte-0 re-reads.
      assert.equal(offsets[0], 0);
      for (let i = 1; i < offsets.length; i++) {
        assert.ok(offsets[i]! > offsets[i - 1]!, `expected monotonically increasing offsets: ${JSON.stringify(offsets)}`);
        assert.ok(offsets[i]! > 0, "must never re-read from offset 0");
      }

      // Seek invariant: skipping the 2 MiB FLOAT32 array avoids reading its payload bytes from disk.
      assert.ok(
        totalBytesRead < fullBuf.length - 1_500_000,
        `expected seek to skip ~2 MiB scalar array payload, read ${totalBytesRead} of ${fullBuf.length} bytes`,
      );
    } finally {
      await fh.close();
    }
  } finally {
    await rm(path, { force: true });
  }
});
