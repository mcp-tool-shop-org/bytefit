import { GgufValueType, GGUF_MAGIC } from "../gguf/index.js";

/** Minimal typed KV entries the fixture writer can encode (enough to exercise the parser). */
export type GgufKV =
  | { key: string; type: GgufValueType.STRING; value: string }
  | { key: string; type: GgufValueType.UINT32; value: number }
  | { key: string; type: GgufValueType.UINT64; value: number }
  | { key: string; type: GgufValueType.FLOAT32; value: number }
  | { key: string; type: GgufValueType.BOOL; value: boolean }
  | { key: string; type: GgufValueType.ARRAY; subtype: GgufValueType.STRING; value: string[] }
  | { key: string; type: GgufValueType.ARRAY; subtype: GgufValueType.BOOL; value: boolean[] }
  | {
      key: string;
      type: GgufValueType.ARRAY;
      subtype:
        | GgufValueType.UINT8
        | GgufValueType.INT8
        | GgufValueType.UINT16
        | GgufValueType.INT16
        | GgufValueType.UINT32
        | GgufValueType.INT32
        | GgufValueType.FLOAT32
        | GgufValueType.UINT64
        | GgufValueType.INT64
        | GgufValueType.FLOAT64;
      value: number[];
    };

export interface GgufTensorSpec {
  name: string;
  dims: number[];
  type?: number;
}

function u32(n: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n >>> 0, 0);
  return b;
}
function u64(n: number): Buffer {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n), 0);
  return b;
}
function f32(n: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeFloatLE(n, 0);
  return b;
}
function gstr(s: string): Buffer {
  const sb = Buffer.from(s, "utf8");
  return Buffer.concat([u64(sb.length), sb]);
}

function encodeValue(kv: GgufKV): Buffer {
  switch (kv.type) {
    case GgufValueType.STRING:
      return gstr(kv.value);
    case GgufValueType.UINT32:
      return u32(kv.value);
    case GgufValueType.UINT64:
      return u64(kv.value);
    case GgufValueType.FLOAT32:
      return f32(kv.value);
    case GgufValueType.BOOL:
      return Buffer.from([kv.value ? 1 : 0]);
    case GgufValueType.ARRAY: {
      if (kv.subtype === GgufValueType.STRING) {
        return Buffer.concat([u32(kv.subtype), u64(kv.value.length), ...kv.value.map(gstr)]);
      }
      if (kv.subtype === GgufValueType.BOOL) {
        const body = Buffer.allocUnsafe(kv.value.length);
        for (let i = 0; i < kv.value.length; i++) body.writeUInt8(kv.value[i] ? 1 : 0, i);
        return Buffer.concat([u32(kv.subtype), u64(kv.value.length), body]);
      }
      const nums = kv.value;
      switch (kv.subtype) {
        case GgufValueType.UINT8: {
          const body = Buffer.allocUnsafe(nums.length);
          for (let i = 0; i < nums.length; i++) body.writeUInt8(nums[i] ?? 0, i);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.INT8: {
          const body = Buffer.allocUnsafe(nums.length);
          for (let i = 0; i < nums.length; i++) body.writeInt8(nums[i] ?? 0, i);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.UINT16: {
          const body = Buffer.allocUnsafe(nums.length * 2);
          for (let i = 0; i < nums.length; i++) body.writeUInt16LE(nums[i] ?? 0, i * 2);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.INT16: {
          const body = Buffer.allocUnsafe(nums.length * 2);
          for (let i = 0; i < nums.length; i++) body.writeInt16LE(nums[i] ?? 0, i * 2);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.UINT32: {
          const body = Buffer.allocUnsafe(nums.length * 4);
          for (let i = 0; i < nums.length; i++) body.writeUInt32LE((nums[i] ?? 0) >>> 0, i * 4);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.INT32: {
          const body = Buffer.allocUnsafe(nums.length * 4);
          for (let i = 0; i < nums.length; i++) body.writeInt32LE(nums[i] ?? 0, i * 4);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.FLOAT32: {
          const body = Buffer.allocUnsafe(nums.length * 4);
          for (let i = 0; i < nums.length; i++) body.writeFloatLE(nums[i] ?? 0, i * 4);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.UINT64: {
          const body = Buffer.allocUnsafe(nums.length * 8);
          for (let i = 0; i < nums.length; i++) body.writeBigUInt64LE(BigInt(nums[i] ?? 0), i * 8);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.INT64: {
          const body = Buffer.allocUnsafe(nums.length * 8);
          for (let i = 0; i < nums.length; i++) body.writeBigInt64LE(BigInt(nums[i] ?? 0), i * 8);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
        case GgufValueType.FLOAT64: {
          const body = Buffer.allocUnsafe(nums.length * 8);
          for (let i = 0; i < nums.length; i++) body.writeDoubleLE(nums[i] ?? 0, i * 8);
          return Buffer.concat([u32(kv.subtype), u64(nums.length), body]);
        }
      }
    }
  }
}

/** Encode a valid GGUF buffer (header + KV section + optional tensor-info) for round-trip testing. */
export function buildGguf(entries: GgufKV[], opts: { version?: number; tensors?: GgufTensorSpec[] } = {}): Buffer {
  const tensors = opts.tensors ?? [];
  const parts: Buffer[] = [u32(GGUF_MAGIC), u32(opts.version ?? 3), u64(tensors.length), u64(entries.length)];
  for (const e of entries) {
    parts.push(gstr(e.key), u32(e.type), encodeValue(e));
  }
  for (const t of tensors) {
    parts.push(gstr(t.name), u32(t.dims.length));
    for (const d of t.dims) parts.push(u64(d));
    parts.push(u32(t.type ?? 0), u64(0)); // type + data offset
  }
  return Buffer.concat(parts);
}
