import { join, relative, resolve } from "node:path";
import { homedir } from "node:os";
import { readFile } from "node:fs/promises";
import type { QuantType } from "../types.js";
import { BITS_PER_WEIGHT } from "../constants.js";
import {
  readGgufMetadata,
  ggufToModelInfo,
  ggufModelInfoFromMetadata,
  type GgufModelInfo,
  type GgufValue,
} from "../gguf/index.js";
import { toModelMeta } from "./to-model-meta.js";
import {
  BoundedFetchError,
  DEFAULT_CATALOG_CONCURRENCY,
  fetchBoundedJson,
  isImmediateNetworkRefusal,
  mapWithConcurrency,
  resolveContainedPath,
} from "./safe-io.js";
import type { CatalogEntry, CatalogIndexEntry } from "./types.js";

const DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434";
const MODEL_LAYER = "application/vnd.ollama.image.model";
const OLLAMA_DIGEST_RE = /^[a-z0-9][a-z0-9+.-]*:[0-9a-fA-F]{1,128}$/;
const OLLAMA_FETCH_TIMEOUT_MS = 8_000;
const OLLAMA_MAX_JSON_BYTES = 16 << 20; // 16 MiB
const SKIP_TOKENIZER = { skipPrefixes: ["tokenizer."] } as const;

export interface OllamaCatalogOptions {
  host?: string;
  modelsDir?: string;
  /** Injectable fetch (for tests). */
  fetchImpl?: typeof fetch;
}

interface OllamaManifest {
  layers?: Array<{ mediaType?: string; digest?: string }>;
}
interface TagsResponse {
  models?: Array<{ name: string; size?: number; details?: { quantization_level?: string } }>;
}
interface ShowResponse {
  model_info?: Record<string, GgufValue>;
}

/** Map an Ollama `quantization_level` label (e.g. "Q4_K_M") to our QuantType, if modeled. */
export function quantFromLabel(label: string | undefined): QuantType | undefined {
  if (!label) return undefined;
  const up = label.toUpperCase();
  return Object.hasOwn(BITS_PER_WEIGHT, up) ? (up as QuantType) : undefined;
}

function joinContained(baseDir: string, ...segments: string[]): string {
  const target = resolveContainedPath(baseDir, ...segments);
  return join(baseDir, relative(resolve(baseDir), target));
}

/** registry.ollama.ai/{namespace}/{model}/{tag} manifest path for an Ollama model name. */
export function ollamaManifestPath(modelsDir: string, name: string): string {
  const colon = name.lastIndexOf(":");
  const repo = colon >= 0 ? name.slice(0, colon) : name;
  const tag = colon >= 0 ? name.slice(colon + 1) : "latest";
  const parts = repo.split("/");
  const model = parts.pop() ?? "";
  const namespaceParts = parts.length ? parts : ["library"];
  return joinContained(modelsDir, "manifests", "registry.ollama.ai", ...namespaceParts, model, tag);
}

/** Resolve the GGUF blob path from a parsed Ollama manifest (the model-layer digest). */
export function blobPathFromManifest(modelsDir: string, manifest: OllamaManifest): string | undefined {
  const digest = manifest.layers?.find((l) => l.mediaType === MODEL_LAYER)?.digest;
  if (!digest || !OLLAMA_DIGEST_RE.test(digest)) return undefined;
  try {
    return joinContained(modelsDir, "blobs", digest.replace(":", "-"));
  } catch {
    return undefined;
  }
}

function stripTrailingSlashes(value: string): string {
  let end = value.length;
  while (end > 0 && value.charCodeAt(end - 1) === 47) end--;
  return end === value.length ? value : value.slice(0, end);
}

function baseUrl(opts: OllamaCatalogOptions): string {
  const h = stripTrailingSlashes(opts.host ?? process.env.OLLAMA_HOST ?? DEFAULT_OLLAMA_HOST);
  return /^https?:\/\//.test(h) ? h : `http://${h}`;
}

async function ollamaFetch(
  url: string,
  body?: unknown,
  retries = 0,
  fetchImpl?: typeof fetch,
): Promise<unknown | undefined> {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return undefined;
  }
  const allowedHosts = [parsed.hostname];
  const allowHttpHosts = parsed.protocol === "http:" ? [parsed.hostname] : [];

  for (let attempt = 0; ; attempt++) {
    try {
      return await fetchBoundedJson(url, {
        maxBytes: OLLAMA_MAX_JSON_BYTES,
        timeoutMs: OLLAMA_FETCH_TIMEOUT_MS,
        allowedHosts,
        allowHttpHosts,
        method: body !== undefined ? "POST" : "GET",
        ...(body !== undefined
          ? { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }
          : {}),
        ...(fetchImpl ? { fetchImpl } : {}),
      });
    } catch (err) {
      if (err instanceof BoundedFetchError) return undefined;
      if (isImmediateNetworkRefusal(err)) return undefined;
      if (attempt >= retries) return undefined;
      await new Promise((r) => setTimeout(r, 400)); // the daemon may be warming up — back off and retry
    }
  }
}

/** Resolve one Ollama model to a catalog entry — authoritative blob GGUF first, /api/show fallback. */
async function resolveOllamaModel(
  base: string,
  modelsDir: string,
  m: NonNullable<TagsResponse["models"]>[number],
  fetchImpl?: typeof fetch,
): Promise<CatalogEntry | undefined> {
  const quant = quantFromLabel(m.details?.quantization_level);
  let info: GgufModelInfo | undefined;
  let note: string | undefined;

  let manifestPath: string | undefined;
  try {
    manifestPath = ollamaManifestPath(modelsDir, m.name);
  } catch {
    manifestPath = undefined;
  }

  const manifest = manifestPath
    ? await readFile(manifestPath, "utf8")
        .then((s) => JSON.parse(s) as OllamaManifest)
        .catch(() => undefined)
    : undefined;
  const blob = manifest ? blobPathFromManifest(modelsDir, manifest) : undefined;
  if (blob) {
    info = await readGgufMetadata(blob, SKIP_TOKENIZER).then(ggufToModelInfo).catch(() => undefined);
  }

  if (!info) {
    const show = (await ollamaFetch(`${base}/api/show`, { model: m.name }, 0, fetchImpl)) as ShowResponse | undefined;
    if (show?.model_info) {
      info = ggufModelInfoFromMetadata(new Map(Object.entries(show.model_info)));
      note = "metadata from /api/show (no tensor info — MoE active-param count unavailable)";
    }
  }
  if (!info) return undefined;

  const model = toModelMeta(info, m.name, {
    ...(m.size !== undefined ? { sizeBytes: m.size } : {}),
    ...(quant ? { quant } : {}),
  });
  if (!model) return undefined;
  return {
    id: m.name,
    source: "ollama",
    model,
    ...(m.size !== undefined ? { installedBytes: m.size } : {}),
    ...(note ? { note } : {}),
  };
}

/**
 * Lightweight Ollama index: calls `/api/tags` only (no manifest/GGUF reads and no `/api/show`).
 * Each returned entry can be hydrated on demand via `entry.resolve()`.
 */
export async function indexOllamaModels(opts: OllamaCatalogOptions = {}): Promise<CatalogIndexEntry[]> {
  const base = baseUrl(opts);
  const modelsDir = opts.modelsDir ?? process.env.OLLAMA_MODELS ?? join(homedir(), ".ollama", "models");
  const tags = (await ollamaFetch(`${base}/api/tags`, undefined, 1, opts.fetchImpl)) as TagsResponse | undefined;
  if (!tags?.models || !Array.isArray(tags.models)) return [];

  return tags.models
    .filter((m): m is NonNullable<TagsResponse["models"]>[number] => typeof m?.name === "string" && m.name.length > 0)
    .map((m) => ({
      id: m.name,
      source: "ollama" as const,
      resolve: () => resolveOllamaModel(base, modelsDir, m, opts.fetchImpl),
    }));
}

/**
 * Enumerate installed Ollama models. Metadata comes from the raw blob GGUF when reachable
 * (authoritative: exact params + expert counts), falling back to /api/show otherwise. Models are
 * resolved with bounded concurrency preserving deterministic order; the tags call retries once in
 * case the daemon is still warming up (and fast-fails on immediate connection refusal).
 */
export async function catalogFromOllama(opts: OllamaCatalogOptions = {}): Promise<CatalogEntry[]> {
  const indexed = await indexOllamaModels(opts);
  const entries = await mapWithConcurrency(indexed, DEFAULT_CATALOG_CONCURRENCY, (item) => item.resolve());
  return entries.filter((e): e is CatalogEntry => e !== undefined);
}
