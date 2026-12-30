import { test } from "node:test";
import assert from "node:assert/strict";
import { isAbsolute, relative, resolve } from "node:path";
import fc from "fast-check";
import {
  BITS_PER_WEIGHT,
  KV_BYTES_PER_ELEM,
  activeWeightBytesPerToken,
  appleBandwidth,
  blobPathFromManifest,
  bytesPerParam,
  catalogFromHuggingFace,
  emit,
  ggufModelInfoFromMetadata,
  ggufToModelInfo,
  kvBytesPerToken,
  kvBytesTotal,
  moeDecodeEfficiency,
  nvidiaBandwidth,
  ollamaManifestPath,
  parseGguf,
  parseMemInfo,
  parseNvidiaSmiCsv,
  parseSizeLabel,
  parseVmStat,
  parseWin32Memory,
  pickPrimaryGpu,
  placeAndAdmit,
  plan,
  predictTokensPerSec,
  quantFromFilename,
  quantFromLabel,
  quantQualityRank,
  ramBandwidthBytesPerSec,
  recommend,
  selectQuant,
  smallestQuant,
  toModelMeta,
  usableBytes,
  GgufError,
  GGUF_MAGIC,
  GgufValueType,
  type GgufValue,
  type Hardware,
  type KVCacheType,
  type ModelMeta,
  type QuantType,
} from "../index.js";

const QUANT_TYPES = Object.keys(BITS_PER_WEIGHT) as QuantType[];
const KV_TYPES = Object.keys(KV_BYTES_PER_ELEM) as KVCacheType[];

const arbQuant = fc.constantFrom(...QUANT_TYPES);
const arbKvType = fc.constantFrom(...KV_TYPES);
const arbProtoKey = fc.constantFrom("__proto__", "constructor", "toString", "valueOf", "hasOwnProperty");

function u32(n: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n >>> 0, 0);
  return b;
}

function u64(n: bigint): Buffer {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(n, 0);
  return b;
}

function gstr(s: string): Buffer {
  const raw = Buffer.from(s, "utf8");
  return Buffer.concat([u64(BigInt(raw.length)), raw]);
}

test("fuzz: parseGguf never crashes on arbitrary bytes or GGUF-prefixed payloads", () => {
  fc.assert(
    fc.property(fc.uint8Array({ minLength: 0, maxLength: 512 }), (bytes) => {
      try {
        const header = parseGguf(Buffer.from(bytes));
        assert.ok(header.version === 2 || header.version === 3);
        assert.ok(header.metadata instanceof Map);
        assert.ok(Array.isArray(header.tensors));
      } catch (err) {
        assert.ok(err instanceof GgufError, `expected GgufError, got ${String(err)}`);
      }
    }),
    { numRuns: 300 },
  );

  fc.assert(
    fc.property(
      fc.constantFrom(2, 3),
      fc.uint8Array({ minLength: 0, maxLength: 256 }),
      (version, tail) => {
        const buf = Buffer.concat([u32(GGUF_MAGIC), u32(version), Buffer.from(tail)]);
        try {
          const header = parseGguf(buf);
          const info = ggufToModelInfo(header);
          assert.equal(typeof info.isMoE, "boolean");
        } catch (err) {
          assert.ok(err instanceof GgufError, `expected GgufError, got ${String(err)}`);
        }
      },
    ),
    { numRuns: 300 },
  );
});

test("fuzz: structured GGUF header round-trips through parseGguf -> ggufToModelInfo -> toModelMeta", () => {
  fc.assert(
    fc.property(
      fc.integer({ min: 1, max: 128 }),
      fc.integer({ min: 1, max: 64 }),
      fc.integer({ min: 1, max: 64 }),
      fc.integer({ min: 32, max: 256 }),
      fc.integer({ min: 512, max: 131072 }),
      fc.oneof(fc.string({ minLength: 1, maxLength: 16 }), arbProtoKey),
      (layers, heads, rawKvHeads, headDim, ctx, archName) => {
        const kvHeads = Math.min(heads, rawKvHeads);
        const kvs: Array<[string, number, Buffer]> = [
          ["general.architecture", GgufValueType.STRING, gstr(archName)],
          [`${archName}.block_count`, GgufValueType.UINT32, u32(layers)],
          [`${archName}.attention.head_count`, GgufValueType.UINT32, u32(heads)],
          [`${archName}.attention.head_count_kv`, GgufValueType.UINT32, u32(kvHeads)],
          [`${archName}.attention.key_length`, GgufValueType.UINT32, u32(headDim)],
          [`${archName}.context_length`, GgufValueType.UINT32, u32(ctx)],
          ["general.file_type", GgufValueType.UINT32, u32(15)],
        ];
        const parts: Buffer[] = [
          u32(GGUF_MAGIC),
          u32(3),
          u64(1n),
          u64(BigInt(kvs.length)),
        ];
        for (const [k, t, val] of kvs) {
          parts.push(gstr(k), u32(t), val);
        }
        // Single tensor: [headDim, headDim]
        parts.push(
          gstr("blk.0.attn_q.weight"),
          u32(2),
          u64(BigInt(headDim)),
          u64(BigInt(headDim)),
          u32(0),
          u64(0n),
        );

        const header = parseGguf(Buffer.concat(parts));
        const info = ggufToModelInfo(header);
        assert.equal(info.layers, layers);
        assert.equal(info.kvHeads, kvHeads);
        assert.equal(info.headDim, headDim);

        const meta = toModelMeta(info, "fuzz-model");
        assert.ok(meta !== undefined);
        assert.ok(Number.isFinite(meta.totalParams) && meta.totalParams > 0);
      },
    ),
    { numRuns: 150 },
  );
});

test("fuzz: ggufModelInfoFromMetadata & parseSizeLabel reject NaN/Infinity/negative poisoning", () => {
  const arbWeirdVal: fc.Arbitrary<GgufValue> = fc.oneof(
    fc.double({ noDefaultInfinity: false, noNaN: false }),
    fc.integer({ min: -1000, max: 1000 }),
    fc.string({ maxLength: 32 }),
    fc.boolean(),
    fc.array(fc.oneof(fc.double({ noDefaultInfinity: false, noNaN: false }), fc.boolean(), fc.string()), {
      maxLength: 16,
    }),
  );

  fc.assert(
    fc.property(
      fc.string({ minLength: 1, maxLength: 16 }),
      arbWeirdVal,
      arbWeirdVal,
      arbWeirdVal,
      arbWeirdVal,
      arbWeirdVal,
      arbWeirdVal,
      arbWeirdVal,
      (arch, layers, heads, kvHeads, keyLen, embedLen, win, paramCount) => {
        const md = new Map<string, GgufValue>([
          ["general.architecture", arch],
          [`${arch}.block_count`, layers],
          [`${arch}.attention.head_count`, heads],
          [`${arch}.attention.head_count_kv`, kvHeads],
          [`${arch}.attention.key_length`, keyLen],
          [`${arch}.embedding_length`, embedLen],
          [`${arch}.attention.sliding_window`, win],
          ["general.parameter_count", paramCount],
        ]);
        const info = ggufModelInfoFromMetadata(md, []);
        for (const num of [
          info.layers,
          info.headCount,
          info.kvHeads,
          info.headDim,
          info.embeddingLength,
          info.totalParams,
          info.slidingWindow,
          info.slidingWindowGlobalLayers,
        ]) {
          if (num !== undefined) {
            assert.ok(Number.isFinite(num), `non-finite field in GgufModelInfo: ${String(num)}`);
          }
        }
      },
    ),
    { numRuns: 250 },
  );

  fc.assert(
    fc.property(fc.string({ maxLength: 64 }), (label) => {
      const parsed = parseSizeLabel(label);
      if (parsed !== undefined) {
        assert.ok(Number.isFinite(parsed) && parsed >= 0, `bad parseSizeLabel(${label})=${parsed}`);
      }
    }),
    { numRuns: 250 },
  );
});

test("fuzz: quant lookups and selection resist prototype keys and NaN budgets/sizes", () => {
  fc.assert(
    fc.property(fc.oneof(fc.string({ maxLength: 32 }), arbProtoKey), (input) => {
      const q1 = quantFromLabel(input);
      const q2 = quantFromFilename(input);
      if (q1 !== undefined) assert.ok(QUANT_TYPES.includes(q1));
      if (q2 !== undefined) assert.ok(QUANT_TYPES.includes(q2));

      const bpp = bytesPerParam(input as QuantType);
      const rank = quantQualityRank(input as QuantType);
      assert.ok(Number.isNaN(bpp) || (Number.isFinite(bpp) && bpp > 0));
      assert.equal(typeof rank, "number");
    }),
    { numRuns: 200 },
  );

  fc.assert(
    fc.property(
      fc.array(
        fc.record(
          {
            quant: arbQuant,
            sizeBytes: fc.double({ min: -1e12, max: 1e13, noDefaultInfinity: false, noNaN: false }),
            dynamic: fc.boolean(),
          },
          { requiredKeys: ["quant", "dynamic"] },
        ),
        { minLength: 0, maxLength: 8 },
      ),
      fc.double({ min: -1e12, max: 1e13, noDefaultInfinity: false, noNaN: false }),
      fc.boolean(),
      (builds, budget, requireFloor) => {
        const model: ModelMeta = {
          id: "fuzz",
          totalParams: 7e9,
          isMoE: false,
          arch: { layers: 32, kvHeads: 8, headDim: 128 },
          builds,
        };
        const chosen = selectQuant(model, budget, { requireFloor });
        if (chosen !== undefined) {
          assert.ok(Number.isFinite(budget), "selectQuant must never succeed on non-finite budget");
          assert.ok(Number.isFinite(chosen.weightBytes) && chosen.weightBytes >= 0);
          assert.ok(chosen.weightBytes <= budget);
        }
        const smallest = smallestQuant(model);
        if (smallest !== undefined) {
          assert.ok(Number.isFinite(smallest.weightBytes) && smallest.weightBytes >= 0);
        }
      },
    ),
    { numRuns: 250 },
  );
});

test("fuzz: planner, roofline, footprint, and placement invariants hold without NaN", () => {
  const arbHardware: fc.Arbitrary<Hardware> = fc.record(
    {
      vramBytes: fc.double({ min: 0, max: 256e9, noDefaultInfinity: false, noNaN: false }),
      vramFreeBytes: fc.double({ min: -1e9, max: 256e9, noDefaultInfinity: false, noNaN: false }),
      vramBandwidthBytesPerSec: fc.double({ min: -1e9, max: 5e12, noDefaultInfinity: false, noNaN: false }),
      ramBytes: fc.double({ min: 0, max: 1e12, noDefaultInfinity: false, noNaN: false }),
      ramFreeBytes: fc.double({ min: -1e9, max: 1e12, noDefaultInfinity: false, noNaN: false }),
      ramBandwidthBytesPerSec: fc.double({ min: -1e9, max: 1e12, noDefaultInfinity: false, noNaN: false }),
      nvmeReadBytesPerSec: fc.double({ min: -1e9, max: 2e10, noDefaultInfinity: false, noNaN: false }),
    },
    {
      requiredKeys: [
        "vramBytes",
        "vramFreeBytes",
        "vramBandwidthBytesPerSec",
        "ramBytes",
        "ramFreeBytes",
        "ramBandwidthBytesPerSec",
      ],
    },
  );

  const arbModel: fc.Arbitrary<ModelMeta> = fc.record(
    {
      id: fc.string({ minLength: 1, maxLength: 24 }),
      totalParams: fc.double({ min: 1e6, max: 1e12, noDefaultInfinity: true, noNaN: true }),
      activatedParams: fc.double({ min: 1e6, max: 1e12, noDefaultInfinity: true, noNaN: true }),
      isMoE: fc.boolean(),
      expertCount: fc.integer({ min: 0, max: 256 }),
      activeExperts: fc.integer({ min: 1, max: 16 }),
      arch: fc.record(
        {
          layers: fc.integer({ min: 1, max: 160 }),
          kvHeads: fc.integer({ min: 1, max: 64 }),
          headDim: fc.integer({ min: 32, max: 256 }),
          slidingWindow: fc.integer({ min: 128, max: 8192 }),
          slidingWindowGlobalLayers: fc.integer({ min: 0, max: 160 }),
        },
        { requiredKeys: ["layers", "kvHeads", "headDim"] },
      ),
      builds: fc.array(
        fc.record({
          quant: arbQuant,
          dynamic: fc.boolean(),
        }),
        { minLength: 1, maxLength: 6 },
      ),
    },
    { requiredKeys: ["id", "totalParams", "isMoE", "arch", "builds"] },
  );

  fc.assert(
    fc.property(
      arbHardware,
      arbModel,
      arbKvType,
      fc.double({ min: -100, max: 262144, noDefaultInfinity: false, noNaN: false }),
      fc.constantFrom<"chat" | "reasoning" | "bulk">("chat", "reasoning", "bulk"),
      fc.boolean(),
      (hardware, model, kvCacheType, contextLength, useCase, experimentalDisk) => {
        const lo = plan({
          hardware,
          model,
          options: { kvCacheType, contextLength, useCase, experimentalDisk },
        });
        assert.ok(["fits", "degraded", "refused"].includes(lo.verdict));
        if (lo.verdict !== "refused") {
          assert.ok(lo.placement !== undefined);
          assert.ok(lo.footprint !== undefined);
          assert.ok(Number.isFinite(lo.predictedTokensPerSec ?? 0));
          for (const val of Object.values(lo.footprint)) {
            assert.ok(Number.isFinite(val) && val >= 0, `invalid footprint value: ${val}`);
          }
        }
        const emitted = emit(lo, "llama.cpp");
        assert.equal(emitted.backend, "llama.cpp");
      },
    ),
    { numRuns: 200 },
  );

  fc.assert(
    fc.property(
      arbHardware,
      fc.array(arbModel, { maxLength: 6 }),
      (hardware, models) => {
        const recs = recommend(hardware, models);
        for (let i = 0; i < recs.length; i++) {
          assert.ok(Number.isFinite(recs[i]!.capabilityScore));
          if (i > 0) {
            assert.ok(recs[i - 1]!.capabilityScore >= recs[i]!.capabilityScore);
          }
        }
      },
    ),
    { numRuns: 100 },
  );

  fc.assert(
    fc.property(
      fc.double({ noDefaultInfinity: false, noNaN: false }),
      fc.double({ noDefaultInfinity: false, noNaN: false }),
      fc.double({ noDefaultInfinity: false, noNaN: false }),
      fc.double({ noDefaultInfinity: false, noNaN: false }),
      (free, total, headroom, frac) => {
        const u = usableBytes(free, total, headroom, frac);
        assert.ok(Number.isFinite(u) && u >= 0);
        const eff = moeDecodeEfficiency(free);
        assert.ok(Number.isFinite(eff) && eff > 0);
      },
    ),
    { numRuns: 200 },
  );

  fc.assert(
    fc.property(
      arbModel,
      arbKvType,
      fc.double({ min: -100, max: 131072, noDefaultInfinity: false, noNaN: false }),
      (model, kvType, ctx) => {
        const perTok = kvBytesPerToken(model, kvType);
        const total = kvBytesTotal(model, kvType, ctx);
        const act = activeWeightBytesPerToken(model, model.builds[0]!);
        assert.ok(Number.isFinite(perTok) && perTok >= 0);
        assert.ok(Number.isFinite(total) && total >= 0);
        assert.ok(Number.isFinite(act) && act >= 0);
      },
    ),
    { numRuns: 150 },
  );

  fc.assert(
    fc.property(
      arbHardware,
      arbModel,
      fc.double({ noDefaultInfinity: false, noNaN: false }),
      (hardware, model, kvTotal) => {
        const res = placeAndAdmit(hardware, model, model.builds[0]!, kvTotal, {
          vramHeadroomBytes: 1e9,
          ramHeadroomBytes: 2e9,
          experimentalDisk: false,
        });
        assert.ok(Number.isFinite(res.vramRequiredBytes));
        assert.ok(Number.isFinite(res.ramRequiredBytes));
        if (res.placement) {
          const tps = predictTokensPerSec(hardware, res.placement, kvTotal);
          assert.ok(Number.isFinite(tps) && tps >= 0);
        }
      },
    ),
    { numRuns: 150 },
  );
});

test("fuzz: hardware/manifest parsers never throw or produce NaN/Infinity", () => {
  fc.assert(
    fc.property(fc.string({ maxLength: 256 }), fc.integer({ min: -100, max: 65536 }), (text, pageSize) => {
      const gpus = parseNvidiaSmiCsv(text);
      for (const g of gpus) {
        assert.ok(Number.isFinite(g.vramTotalBytes) && g.vramTotalBytes >= 0);
        assert.ok(Number.isFinite(g.vramFreeBytes) && g.vramFreeBytes >= 0);
      }
      const primary = pickPrimaryGpu(gpus);
      if (primary) assert.ok(gpus.includes(primary));

      const mem = parseMemInfo(text);
      if (mem.totalBytes !== undefined) assert.ok(Number.isFinite(mem.totalBytes));
      if (mem.availableBytes !== undefined) assert.ok(Number.isFinite(mem.availableBytes));

      const vm = parseVmStat(text, pageSize);
      if (vm.availableBytes !== undefined) assert.ok(Number.isFinite(vm.availableBytes));

      const win = parseWin32Memory(text);
      if (win.mtPerSec !== undefined) assert.ok(Number.isFinite(win.mtPerSec) && win.mtPerSec > 0);
      assert.ok(Number.isFinite(win.dimmCount) && win.dimmCount >= 0);

      assert.ok(Number.isFinite(nvidiaBandwidth(text).bytesPerSec));
      assert.ok(Number.isFinite(appleBandwidth(text).bytesPerSec));
      assert.ok(Number.isFinite(ramBandwidthBytesPerSec(pageSize, 2, 64)));
    }),
    { numRuns: 250 },
  );

  fc.assert(
    fc.property(fc.string({ maxLength: 64 }), fc.string({ maxLength: 64 }), (dir, name) => {
      try {
        const p = ollamaManifestPath(dir, name);
        assert.equal(typeof p, "string");
        const rel = relative(resolve(dir), resolve(p));
        assert.ok(rel.length > 0 && !rel.startsWith("..") && !isAbsolute(rel));
      } catch (err) {
        assert.ok(err instanceof Error);
      }
      const b = blobPathFromManifest(dir, { layers: [{ mediaType: "application/vnd.ollama.image.model", digest: name }] });
      assert.ok(b === undefined || typeof b === "string");
    }),
    { numRuns: 100 },
  );
});

test("fuzz: catalogFromHuggingFace rejects malformed tree/header payloads safely", async () => {
  await fc.assert(
    fc.asyncProperty(
      fc.oneof(fc.constant(null), fc.array(fc.record({ type: fc.string(), path: fc.string(), size: fc.integer() }))),
      async (treeBody) => {
        const fakeFetch: typeof fetch = () =>
          Promise.resolve(new Response(JSON.stringify(treeBody), { status: 200, headers: { "content-type": "application/json" } }));
        const entries = await catalogFromHuggingFace("org/repo", { fetchImpl: fakeFetch });
        assert.ok(Array.isArray(entries));
      },
    ),
    { numRuns: 30 },
  );
});
