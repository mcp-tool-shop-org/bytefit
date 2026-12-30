import { open, type FileHandle } from "node:fs/promises";
import { parseGgufStream, GgufError, type ByteSource, type ParseGgufOptions } from "./parse.js";
import type { GgufHeader } from "./types.js";

const CHUNK_SIZE = 256 << 10; // 256 KiB streaming read window
const MAX_READ = 64 << 20; // 64 MiB total read budget across the header + tensor-info pass
const DEFAULT_SKIP_PREFIXES = ["tokenizer."] as const;
const EMPTY_BUF = Buffer.alloc(0);

/** Create a seekable `ByteSource` over an open `FileHandle` with a hard byte-read budget. */
export function createFileByteSource(fh: FileHandle, size: number, maxBytes = MAX_READ): ByteSource {
  let bytesRead = 0;
  return {
    totalSize: size,
    seekable: true,
    chunkSize: CHUNK_SIZE,
    async readAt(offset: number, length: number): Promise<Buffer> {
      if (offset >= size || length <= 0) return EMPTY_BUF;
      const remainingBudget = maxBytes - bytesRead;
      if (remainingBudget <= 0) {
        throw new GgufError(`GGUF header read exceeded ${maxBytes} byte budget`);
      }
      const toRead = Math.min(length, size - offset, remainingBudget);
      const buf = Buffer.allocUnsafe(toRead);
      let filled = 0;
      while (filled < toRead) {
        const { bytesRead: n } = await fh.read(buf, filled, toRead - filled, offset + filled);
        if (n === 0) break;
        filled += n;
      }
      bytesRead += filled;
      return filled === toRead ? buf : buf.subarray(0, filled);
    },
  };
}

/**
 * Read GGUF metadata from a local file in a single streaming pass (never re-reads offset 0 and
 * never loads tensor weight data). Skips `tokenizer.` keys by default (seeking past unread scalar
 * arrays without reading their bytes into memory); pass `{ skipPrefixes: [] }` to include them.
 */
export async function readGgufMetadata(path: string, opts?: ParseGgufOptions): Promise<GgufHeader> {
  const effectiveOpts: ParseGgufOptions =
    opts?.skipPrefixes !== undefined ? opts : { ...opts, skipPrefixes: DEFAULT_SKIP_PREFIXES };
  const fh = await open(path, "r");
  try {
    const { size } = await fh.stat();
    const source = createFileByteSource(fh, size, MAX_READ);
    return await parseGgufStream(source, effectiveOpts);
  } finally {
    await fh.close();
  }
}
