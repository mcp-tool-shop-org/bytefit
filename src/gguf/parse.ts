import { GgufValueType, GGUF_MAGIC, type GgufValue, type GgufHeader, type GgufTensorInfo } from "./types.js";

export class GgufError extends Error {}
/** Thrown when the buffer or byte stream ends mid-parse. */
export class GgufTruncatedError extends GgufError {}

export const MAX_ARRAY_DEPTH = 64; // real GGUF arrays are flat; only a crafted file nests them
export const MAX_ARRAY_ELEMENTS = 1 << 23; // ~8.4M — far above any real vocab/merges array, bounds allocation
export const MAX_TENSOR_DIM = 2 ** 32; // a single tensor axis can't plausibly exceed this; guards u64→Number overflow
export const MAX_STRING_BYTES = 64 << 20; // 64 MiB hard cap on any single GGUF string
export const MAX_KV_COUNT = 1 << 20; // ~1M hard cap on KV entries
export const MAX_TENSOR_COUNT = 1 << 20; // ~1M hard cap on tensor entries
export const MAX_TENSOR_DIMS = 64; // GGUF spec caps dims at 4; 64 bounds untrusted headers

const DEFAULT_STREAM_CHUNK = 256 << 10; // 256 KiB
const MAX_STREAM_SKIP_CHUNK = 1 << 20; // 1 MiB
const EMPTY_BUF = Buffer.alloc(0);

/** Fixed byte width for every scalar GGUF value type (excludes variable-length STRING and ARRAY). */
export const GGUF_SCALAR_BYTE_SIZE: Partial<Record<GgufValueType, number>> = {
  [GgufValueType.UINT8]: 1,
  [GgufValueType.INT8]: 1,
  [GgufValueType.BOOL]: 1,
  [GgufValueType.UINT16]: 2,
  [GgufValueType.INT16]: 2,
  [GgufValueType.UINT32]: 4,
  [GgufValueType.INT32]: 4,
  [GgufValueType.FLOAT32]: 4,
  [GgufValueType.UINT64]: 8,
  [GgufValueType.INT64]: 8,
  [GgufValueType.FLOAT64]: 8,
};

export interface ParseGgufOptions {
  /** Skip decoding values for metadata keys starting with any of these prefixes (e.g. `["tokenizer."]`). */
  skipPrefixes?: readonly string[];
}

export interface ByteSource {
  /** Read up to `length` bytes starting at `offset`. Returns an empty Buffer at EOF. */
  readAt(offset: number, length: number): Promise<Buffer>;
  /** Known total byte length of the resource, if available (used for EOF validation on skip). */
  readonly totalSize?: number | undefined;
  /**
   * When true, skipping unread bytes advances the logical offset directly without calling `readAt`
   * on the skipped payload (local files). When false, skips advance sequentially via `readAt`.
   */
  readonly seekable?: boolean;
  /** Preferred read chunk size in bytes (default 256 KiB). */
  readonly chunkSize?: number;
}

function validateMagic(magic: number): void {
  if (magic !== GGUF_MAGIC) {
    throw new GgufError(`not a GGUF file (magic 0x${magic.toString(16).padStart(8, "0")})`);
  }
}

function validateVersion(version: number): void {
  if (version < 2 || version > 3) {
    throw new GgufError(`unsupported GGUF version ${version}`);
  }
}

function validateArrayDepth(depth: number): void {
  if (depth > MAX_ARRAY_DEPTH) {
    // Legitimate GGUF arrays are flat; only a crafted file nests them. Cap the recursion so a deeply-
    // nested array throws a structured GgufError instead of an uncaught RangeError stack overflow.
    throw new GgufError(`GGUF array nesting too deep (>${MAX_ARRAY_DEPTH})`);
  }
}

function validateArrayCount(count: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > MAX_ARRAY_ELEMENTS) {
    throw new GgufError(`GGUF array too large (${count} > ${MAX_ARRAY_ELEMENTS})`);
  }
  return count;
}

function validateTensorDim(name: string, dim: number): number {
  // A dim is a logical axis size (not a byte count, so it may exceed remaining bytes); reject only the
  // values that poison param counting: non-safe-integer or absurdly large (real dims are < ~1e6).
  if (!Number.isSafeInteger(dim) || dim < 0 || dim > MAX_TENSOR_DIM) {
    throw new GgufError(`tensor '${name}' dim ${dim} out of range`);
  }
  return dim;
}

function shouldSkipKey(key: string, skipPrefixes?: readonly string[]): boolean {
  if (!skipPrefixes || skipPrefixes.length === 0) return false;
  for (const prefix of skipPrefixes) {
    if (key.startsWith(prefix)) return true;
  }
  return false;
}

function parseValueType(raw: number): GgufValueType {
  if (Number.isInteger(raw) && raw >= 0 && raw <= 12) {
    return raw;
  }
  throw new GgufError(`unknown GGUF value type ${raw}`);
}

function scalarByteSize(type: GgufValueType): number | undefined {
  return GGUF_SCALAR_BYTE_SIZE[type];
}

class SyncReader {
  offset = 0;
  constructor(private readonly buf: Buffer) {}

  private ensure(n: number): void {
    if (!Number.isSafeInteger(n) || n < 0 || this.offset + n > this.buf.length) {
      throw new GgufTruncatedError(`need ${n} bytes at offset ${this.offset}, buffer has ${this.buf.length}`);
    }
  }

  private remaining(): number {
    return this.buf.length - this.offset;
  }

  /**
   * Reject an absurd length/count field before it drives a loop or allocation. Each element/byte
   * consumes >=1 byte, so a valid count can never exceed the bytes remaining; values past 2^53 are
   * also rejected (u64->Number loses precision there).
   */
  bounded(n: number, what: string): number {
    if (!Number.isSafeInteger(n) || n < 0 || n > this.remaining()) {
      throw new GgufTruncatedError(`${what} ${n} is out of range (remaining ${this.remaining()} bytes)`);
    }
    return n;
  }

  skip(n: number): void {
    this.ensure(n);
    this.offset += n;
  }

  u8(): number { this.ensure(1); const v = this.buf.readUInt8(this.offset); this.offset += 1; return v; }
  i8(): number { this.ensure(1); const v = this.buf.readInt8(this.offset); this.offset += 1; return v; }
  u16(): number { this.ensure(2); const v = this.buf.readUInt16LE(this.offset); this.offset += 2; return v; }
  i16(): number { this.ensure(2); const v = this.buf.readInt16LE(this.offset); this.offset += 2; return v; }
  u32(): number { this.ensure(4); const v = this.buf.readUInt32LE(this.offset); this.offset += 4; return v; }
  i32(): number { this.ensure(4); const v = this.buf.readInt32LE(this.offset); this.offset += 4; return v; }
  f32(): number { this.ensure(4); const v = this.buf.readFloatLE(this.offset); this.offset += 4; return v; }
  f64(): number { this.ensure(8); const v = this.buf.readDoubleLE(this.offset); this.offset += 8; return v; }
  u64(): number { this.ensure(8); const v = this.buf.readBigUInt64LE(this.offset); this.offset += 8; return Number(v); }
  i64(): number { this.ensure(8); const v = this.buf.readBigInt64LE(this.offset); this.offset += 8; return Number(v); }

  str(): string {
    const len = this.bounded(this.u64(), "string length");
    this.ensure(len);
    const s = this.buf.toString("utf8", this.offset, this.offset + len);
    this.offset += len;
    return s;
  }

  skipStr(): void {
    const len = this.bounded(this.u64(), "string length");
    this.skip(len);
  }
}

function readValueSync(r: SyncReader, type: GgufValueType, depth = 0): GgufValue {
  validateArrayDepth(depth);
  switch (type) {
    case GgufValueType.UINT8: return r.u8();
    case GgufValueType.INT8: return r.i8();
    case GgufValueType.UINT16: return r.u16();
    case GgufValueType.INT16: return r.i16();
    case GgufValueType.UINT32: return r.u32();
    case GgufValueType.INT32: return r.i32();
    case GgufValueType.FLOAT32: return r.f32();
    case GgufValueType.BOOL: return r.u8() !== 0;
    case GgufValueType.STRING: return r.str();
    case GgufValueType.UINT64: return r.u64();
    case GgufValueType.INT64: return r.i64();
    case GgufValueType.FLOAT64: return r.f64();
    case GgufValueType.ARRAY: {
      const sub = parseValueType(r.u32());
      const rawCount = r.u64();
      const count = r.bounded(rawCount, "array length");
      validateArrayCount(count);
      const arr: GgufValue[] = [];
      for (let i = 0; i < count; i++) arr.push(readValueSync(r, sub, depth + 1));
      return arr;
    }
  }
}

function skipValueSync(r: SyncReader, type: GgufValueType, depth = 0): void {
  validateArrayDepth(depth);
  const fixedSize = scalarByteSize(type);
  if (fixedSize !== undefined) {
    r.skip(fixedSize);
    return;
  }
  if (type === GgufValueType.STRING) {
    r.skipStr();
    return;
  }
  if (type === GgufValueType.ARRAY) {
    const sub = parseValueType(r.u32());
    const rawCount = r.u64();
    const count = validateArrayCount(rawCount);
    r.bounded(count, "array length");
    const elemSize = scalarByteSize(sub);
    if (elemSize !== undefined) {
      const totalBytes = r.bounded(count * elemSize, "array byte length");
      r.skip(totalBytes);
      return;
    }
    if (sub === GgufValueType.STRING) {
      for (let i = 0; i < count; i++) r.skipStr();
      return;
    }
    if (sub === GgufValueType.ARRAY) {
      for (let i = 0; i < count; i++) skipValueSync(r, sub, depth + 1);
      return;
    }
  }
}

/**
 * Parse a GGUF header (magic, version, counts, metadata KV section, and tensor info) from a buffer.
 * Stops at the end of the tensor-info section — tensor weights are never required.
 * Pass `opts.skipPrefixes` (e.g. `{ skipPrefixes: ["tokenizer."] }`) to skip allocating values for
 * matching keys while still enforcing all untrusted-input bounds.
 */
export function parseGguf(bytes: Buffer, opts?: ParseGgufOptions): GgufHeader {
  const skipPrefixes = opts?.skipPrefixes;
  const r = new SyncReader(bytes);
  validateMagic(r.u32());
  const version = r.u32();
  validateVersion(version);
  const tensorCount = r.bounded(r.u64(), "tensor count");
  const kvCount = r.bounded(r.u64(), "kv count");
  const metadata = new Map<string, GgufValue>();
  for (let i = 0; i < kvCount; i++) {
    const key = r.str();
    const valueType = parseValueType(r.u32());
    if (shouldSkipKey(key, skipPrefixes)) {
      skipValueSync(r, valueType);
    } else {
      metadata.set(key, readValueSync(r, valueType));
    }
  }
  const tensors: GgufTensorInfo[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = r.str();
    const nDims = r.bounded(r.u32(), "tensor dim count");
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      dims.push(validateTensorDim(name, r.u64()));
    }
    const type = r.u32();
    r.u64(); // tensor data offset — unused for metadata / param counting
    tensors.push({ name, dims, type });
  }
  return { version, tensorCount, kvCount, metadata, tensors };
}

class StreamReader {
  private pos = 0;
  private buf: Buffer = EMPTY_BUF;
  private bufStart = 0;
  private bufEnd = 0;
  private readonly chunkSize: number;

  constructor(private readonly source: ByteSource) {
    this.chunkSize = Math.max(4096, source.chunkSize ?? DEFAULT_STREAM_CHUNK);
  }

  private checkKnownEof(bytesNeeded: number, what: string): void {
    const total = this.source.totalSize;
    if (total !== undefined && this.pos + bytesNeeded > total) {
      throw new GgufTruncatedError(`${what}: need ${bytesNeeded} bytes at offset ${this.pos}, source has ${total}`);
    }
  }

  private async ensure(n: number): Promise<void> {
    if (!Number.isSafeInteger(n) || n < 0) {
      throw new GgufTruncatedError(`invalid read size ${n}`);
    }
    if (n === 0) return;
    if (this.pos + n <= this.bufEnd) return;
    this.checkKnownEof(n, "truncated GGUF");

    const carryLen = Math.max(0, this.bufEnd - this.pos);
    const parts: Buffer[] = [];
    if (carryLen > 0) {
      parts.push(this.buf.subarray(this.pos - this.bufStart));
    }
    let have = carryLen;
    let nextOffset = this.pos + have;

    while (have < n) {
      const needMore = n - have;
      const reqLen = Math.max(this.chunkSize, needMore);
      const chunk = await this.source.readAt(nextOffset, reqLen);
      if (chunk.length === 0) {
        throw new GgufTruncatedError(`need ${n} bytes at offset ${this.pos}, reached EOF after ${have} bytes`);
      }
      parts.push(chunk);
      have += chunk.length;
      nextOffset += chunk.length;
    }

    this.buf = parts.length === 1 && parts[0] !== undefined ? parts[0] : Buffer.concat(parts, have);
    this.bufStart = this.pos;
    this.bufEnd = this.pos + this.buf.length;
  }

  private validateStringLenAt(n: number, atPos: number): number {
    if (!Number.isSafeInteger(n) || n < 0) {
      this.pos = atPos;
      throw new GgufTruncatedError(`string length ${n} is out of range`);
    }
    if (n > MAX_STRING_BYTES) {
      this.pos = atPos;
      throw new GgufError(`string length ${n} exceeds maximum (${MAX_STRING_BYTES})`);
    }
    const total = this.source.totalSize;
    if (total !== undefined && atPos + n > total) {
      this.pos = atPos;
      throw new GgufTruncatedError(`string length: need ${n} bytes at offset ${atPos}, source has ${total}`);
    }
    return n;
  }

  boundedCount(n: number, maxAllowed: number, what: string): number {
    if (!Number.isSafeInteger(n) || n < 0) {
      throw new GgufTruncatedError(`${what} ${n} is out of range`);
    }
    if (n > maxAllowed) {
      throw new GgufError(`${what} ${n} exceeds maximum (${maxAllowed})`);
    }
    this.checkKnownEof(n, what);
    return n;
  }

  boundedStringLen(n: number): number {
    return this.validateStringLenAt(n, this.pos);
  }

  async skip(n: number): Promise<void> {
    if (!Number.isSafeInteger(n) || n < 0) {
      throw new GgufTruncatedError(`skip length ${n} is out of range`);
    }
    if (n === 0) return;
    const target = this.pos + n;
    if (!Number.isSafeInteger(target)) {
      throw new GgufTruncatedError(`skip offset overflow`);
    }
    this.checkKnownEof(n, "skip");

    if (target <= this.bufEnd) {
      this.pos = target;
      return;
    }

    if (this.source.seekable) {
      // Seekable source (local file): advance offset directly without reading skipped bytes.
      this.pos = target;
      this.buf = EMPTY_BUF;
      this.bufStart = target;
      this.bufEnd = target;
      return;
    }

    // Sequential source (remote HTTP Range): advance contiguously without re-reading earlier offsets.
    if (this.pos < this.bufEnd) {
      this.pos = this.bufEnd;
    }
    while (this.pos < target) {
      const remaining = target - this.pos;
      const reqLen = Math.max(this.chunkSize, Math.min(remaining, MAX_STREAM_SKIP_CHUNK));
      const chunk = await this.source.readAt(this.pos, reqLen);
      if (chunk.length === 0) {
        throw new GgufTruncatedError(`unexpected EOF while skipping ${n} bytes at offset ${this.pos}`);
      }
      this.bufStart = this.pos;
      this.buf = chunk;
      this.bufEnd = this.pos + chunk.length;
      this.pos = Math.min(target, this.bufEnd);
    }
  }

  async u8(): Promise<number> {
    await this.ensure(1);
    const v = this.buf.readUInt8(this.pos - this.bufStart);
    this.pos += 1;
    return v;
  }
  async i8(): Promise<number> {
    await this.ensure(1);
    const v = this.buf.readInt8(this.pos - this.bufStart);
    this.pos += 1;
    return v;
  }
  async u16(): Promise<number> {
    await this.ensure(2);
    const v = this.buf.readUInt16LE(this.pos - this.bufStart);
    this.pos += 2;
    return v;
  }
  async i16(): Promise<number> {
    await this.ensure(2);
    const v = this.buf.readInt16LE(this.pos - this.bufStart);
    this.pos += 2;
    return v;
  }
  async u32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readUInt32LE(this.pos - this.bufStart);
    this.pos += 4;
    return v;
  }
  async i32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readInt32LE(this.pos - this.bufStart);
    this.pos += 4;
    return v;
  }
  async f32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readFloatLE(this.pos - this.bufStart);
    this.pos += 4;
    return v;
  }
  async f64(): Promise<number> {
    await this.ensure(8);
    const v = this.buf.readDoubleLE(this.pos - this.bufStart);
    this.pos += 8;
    return v;
  }
  async u64(): Promise<number> {
    await this.ensure(8);
    const v = this.buf.readBigUInt64LE(this.pos - this.bufStart);
    this.pos += 8;
    return Number(v);
  }
  async i64(): Promise<number> {
    await this.ensure(8);
    const v = this.buf.readBigInt64LE(this.pos - this.bufStart);
    this.pos += 8;
    return Number(v);
  }

  async str(): Promise<string> {
    const len = this.boundedStringLen(await this.u64());
    await this.ensure(len);
    const start = this.pos - this.bufStart;
    const s = this.buf.toString("utf8", start, start + len);
    this.pos += len;
    return s;
  }

  async skipStr(): Promise<void> {
    const len = this.boundedStringLen(await this.u64());
    await this.skip(len);
  }

  /**
   * Batch-skip a STRING array, consuming all complete entries in the active chunk synchronously
   * and awaiting only when crossing buffer boundaries.
   */
  async skipStringArray(count: number): Promise<void> {
    let i = 0;
    while (i < count) {
      let rel = this.pos - this.bufStart;
      const bufLen = this.buf.length;
      while (i < count && rel + 8 <= bufLen) {
        const rawLen = Number(this.buf.readBigUInt64LE(rel));
        const len = this.validateStringLenAt(rawLen, this.bufStart + rel + 8);
        if (rel + 8 + len > bufLen) break;
        rel += 8 + len;
        i++;
      }
      this.pos = this.bufStart + rel;
      if (i < count) {
        await this.skipStr();
        i++;
      }
    }
  }

  /**
   * Batch-read a STRING array, decoding all complete entries in the active chunk synchronously
   * and awaiting only when crossing buffer boundaries.
   */
  async readStringArray(count: number): Promise<string[]> {
    const arr = new Array<string>(count);
    let i = 0;
    while (i < count) {
      let rel = this.pos - this.bufStart;
      const bufLen = this.buf.length;
      while (i < count && rel + 8 <= bufLen) {
        const rawLen = Number(this.buf.readBigUInt64LE(rel));
        const len = this.validateStringLenAt(rawLen, this.bufStart + rel + 8);
        if (rel + 8 + len > bufLen) break;
        arr[i] = this.buf.toString("utf8", rel + 8, rel + 8 + len);
        rel += 8 + len;
        i++;
      }
      this.pos = this.bufStart + rel;
      if (i < count) {
        arr[i] = await this.str();
        i++;
      }
    }
    return arr;
  }

  /**
   * Batch-read a fixed-width scalar array, decoding all complete elements in the active chunk
   * synchronously and awaiting only when refilling the buffer.
   */
  async readScalarArray(sub: GgufValueType, count: number): Promise<GgufValue[]> {
    const elemSize = scalarByteSize(sub);
    if (elemSize === undefined) {
      throw new GgufError(`unknown GGUF value type ${sub}`);
    }
    this.checkKnownEof(count * elemSize, "array byte length");
    const arr = new Array<GgufValue>(count);
    let i = 0;
    while (i < count) {
      const availElems = Math.floor((this.bufEnd - this.pos) / elemSize);
      if (availElems > 0) {
        const take = Math.min(count - i, availElems);
        let rel = this.pos - this.bufStart;
        switch (sub) {
          case GgufValueType.UINT8:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readUInt8(rel); rel += 1; }
            break;
          case GgufValueType.INT8:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readInt8(rel); rel += 1; }
            break;
          case GgufValueType.BOOL:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readUInt8(rel) !== 0; rel += 1; }
            break;
          case GgufValueType.UINT16:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readUInt16LE(rel); rel += 2; }
            break;
          case GgufValueType.INT16:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readInt16LE(rel); rel += 2; }
            break;
          case GgufValueType.UINT32:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readUInt32LE(rel); rel += 4; }
            break;
          case GgufValueType.INT32:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readInt32LE(rel); rel += 4; }
            break;
          case GgufValueType.FLOAT32:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readFloatLE(rel); rel += 4; }
            break;
          case GgufValueType.UINT64:
            for (let k = 0; k < take; k++) { arr[i++] = Number(this.buf.readBigUInt64LE(rel)); rel += 8; }
            break;
          case GgufValueType.INT64:
            for (let k = 0; k < take; k++) { arr[i++] = Number(this.buf.readBigInt64LE(rel)); rel += 8; }
            break;
          case GgufValueType.FLOAT64:
            for (let k = 0; k < take; k++) { arr[i++] = this.buf.readDoubleLE(rel); rel += 8; }
            break;
          default:
            throw new GgufError(`unknown GGUF value type ${sub}`);
        }
        this.pos = this.bufStart + rel;
      } else {
        await this.ensure(elemSize);
      }
    }
    return arr;
  }
}

async function readValueStream(r: StreamReader, type: GgufValueType, depth = 0): Promise<GgufValue> {
  validateArrayDepth(depth);
  switch (type) {
    case GgufValueType.UINT8: return r.u8();
    case GgufValueType.INT8: return r.i8();
    case GgufValueType.UINT16: return r.u16();
    case GgufValueType.INT16: return r.i16();
    case GgufValueType.UINT32: return r.u32();
    case GgufValueType.INT32: return r.i32();
    case GgufValueType.FLOAT32: return r.f32();
    case GgufValueType.BOOL: return (await r.u8()) !== 0;
    case GgufValueType.STRING: return r.str();
    case GgufValueType.UINT64: return r.u64();
    case GgufValueType.INT64: return r.i64();
    case GgufValueType.FLOAT64: return r.f64();
    case GgufValueType.ARRAY: {
      const sub = parseValueType(await r.u32());
      const count = validateArrayCount(await r.u64());
      r.boundedCount(count, MAX_ARRAY_ELEMENTS, "array length");
      if (count > 0) validateArrayDepth(depth + 1);
      if (sub === GgufValueType.STRING) {
        return r.readStringArray(count);
      }
      if (scalarByteSize(sub) !== undefined) {
        return r.readScalarArray(sub, count);
      }
      const arr: GgufValue[] = [];
      for (let i = 0; i < count; i++) arr.push(await readValueStream(r, sub, depth + 1));
      return arr;
    }
  }
}

async function skipValueStream(r: StreamReader, type: GgufValueType, depth = 0): Promise<void> {
  validateArrayDepth(depth);
  const fixedSize = scalarByteSize(type);
  if (fixedSize !== undefined) {
    await r.skip(fixedSize);
    return;
  }
  if (type === GgufValueType.STRING) {
    await r.skipStr();
    return;
  }
  if (type === GgufValueType.ARRAY) {
    const sub = parseValueType(await r.u32());
    const count = validateArrayCount(await r.u64());
    r.boundedCount(count, MAX_ARRAY_ELEMENTS, "array length");
    const elemSize = scalarByteSize(sub);
    if (elemSize !== undefined) {
      await r.skip(count * elemSize);
      return;
    }
    if (sub === GgufValueType.STRING) {
      await r.skipStringArray(count);
      return;
    }
    for (let i = 0; i < count; i++) await skipValueStream(r, sub, depth + 1);
  }
}

/**
 * Single-pass streaming GGUF header parser backed by a pluggable `ByteSource`.
 * Never re-reads from offset 0 or re-parses earlier KV entries; skips filtered values
 * without allocating decoded JS values (and seeks past unread scalar arrays on seekable sources).
 */
export async function parseGgufStream(source: ByteSource, opts?: ParseGgufOptions): Promise<GgufHeader> {
  const skipPrefixes = opts?.skipPrefixes;
  const r = new StreamReader(source);
  validateMagic(await r.u32());
  const version = await r.u32();
  validateVersion(version);
  const tensorCount = r.boundedCount(await r.u64(), MAX_TENSOR_COUNT, "tensor count");
  const kvCount = r.boundedCount(await r.u64(), MAX_KV_COUNT, "kv count");
  const metadata = new Map<string, GgufValue>();
  for (let i = 0; i < kvCount; i++) {
    const key = await r.str();
    const valueType = parseValueType(await r.u32());
    if (shouldSkipKey(key, skipPrefixes)) {
      await skipValueStream(r, valueType);
    } else {
      metadata.set(key, await readValueStream(r, valueType));
    }
  }
  const tensors: GgufTensorInfo[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = await r.str();
    const nDims = r.boundedCount(await r.u32(), MAX_TENSOR_DIMS, "tensor dim count");
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      dims.push(validateTensorDim(name, await r.u64()));
    }
    const type = await r.u32();
    await r.u64(); // tensor data offset — unused for metadata / param counting
    tensors.push({ name, dims, type });
  }
  return { version, tensorCount, kvCount, metadata, tensors };
}
