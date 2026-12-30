import { readdir } from "node:fs/promises";
import { join, basename } from "node:path";
import { readGgufMetadata, ggufToModelInfo } from "../gguf/index.js";
import { toModelMeta } from "./to-model-meta.js";
import { DEFAULT_CATALOG_CONCURRENCY, mapWithConcurrency } from "./safe-io.js";
import type { CatalogEntry, CatalogIndexEntry } from "./types.js";

const SKIP_TOKENIZER = { skipPrefixes: ["tokenizer."] } as const;

/** Build a catalog entry from a single local .gguf file. */
export async function catalogFromGgufFile(path: string): Promise<CatalogEntry | undefined> {
  const info = ggufToModelInfo(await readGgufMetadata(path, SKIP_TOKENIZER));
  const model = toModelMeta(info, basename(path));
  return model ? { id: basename(path), source: "local", model } : undefined;
}

/**
 * Lightweight directory index of `*.gguf` filenames without opening or parsing any file.
 * Propagates `readdir` errors (e.g. `ENOENT`, `EACCES`) so callers surface unreadable paths,
 * while individual unreadable/corrupt `.gguf` files are skipped when resolved.
 */
export async function indexLocalDir(dir: string): Promise<CatalogIndexEntry[]> {
  const names = await readdir(dir);
  return names
    .filter((name) => name.toLowerCase().endsWith(".gguf"))
    .map((name) => ({
      id: name,
      source: "local" as const,
      resolve: () => catalogFromGgufFile(join(dir, name)).catch(() => undefined),
    }));
}

/** Scan a directory for *.gguf files and build catalog entries with bounded concurrency (errors per-file skipped). */
export async function catalogFromDir(dir: string): Promise<CatalogEntry[]> {
  const indexed = await indexLocalDir(dir);
  const entries = await mapWithConcurrency(indexed, DEFAULT_CATALOG_CONCURRENCY, (item) => item.resolve());
  return entries.filter((e): e is CatalogEntry => e !== undefined);
}
