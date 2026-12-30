import { join, relative, resolve } from "node:path";
import { homedir } from "node:os";
import { readFile } from "node:fs/promises";
import type { QuantType } from "../types.js";
import { BITS_PER_WEIGHT } from "../constants.js";
import {
  readGgufMetadata,
  ggufToModelInfo,
  ggufModelInfoFromMetadata,
  MAX_ARRAY_DEPTH,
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
  /** Request timeout in milliseconds (default 8000). */
  timeoutMs?: number;
  /** Injectable fetch (for tests). */
  fetchImpl?: typeof fetch;
}

interface OllamaManifestLayer {
  mediaType?: string;
  digest?: string;
}

interface OllamaManifest {
  layers?: OllamaManifestLayer[];
}

interface TagsModelItem {
  name: string;
  size?: number;
  details?: { quantization_level?: string };
}

interface TagsResponse {
  models?: TagsModelItem[];
}

interface ShowResponse {
  model_info?: Record<string, GgufValue>;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isGgufValue(v: unknown, depth = 0): v is GgufValue {
  if (typeof v === "number" || typeof v === "boolean" || typeof v === "string") {
    return true;
  }
  if (Array.isArray(v) && depth < MAX_ARRAY_DEPTH) {
    return v.every((el) => isGgufValue(el, depth + 1));
  }
  return false;
}

function parseOllamaManifest(raw: unknown): OllamaManifest | undefined {
  if (!isPlainObject(raw)) return undefined;
  const rawLayers = raw["layers"];
  if (rawLayers === undefined) return {};
  if (!Array.isArray(rawLayers)) return undefined;

  const layers: OllamaManifestLayer[] = [];
  for (const item of rawLayers) {
    if (!isPlainObject(item)) continue;
    const mediaType = item["mediaType"];
    const digest = item["digest"];
    const layer: OllamaManifestLayer = {
      ...(typeof mediaType === "string" ? { mediaType } : {}),
      ...(typeof digest === "string" ? { digest } : {}),
    };
    layers.push(layer);
  }
  return { layers };
}

function parseTagsResponse(raw: unknown): TagsResponse | undefined {
  if (!isPlainObject(raw)) return undefined;
  const rawModels = raw["models"];
  if (!Array.isArray(rawModels)) return undefined;

  const models: TagsModelItem[] = [];
  for (const item of rawModels) {
    if (!isPlainObject(item)) continue;
    const name = item["name"];
    if (typeof name !== "string" || name.length === 0) continue;
    const rawSize = item["size"];
    const size = typeof rawSize === "number" && Number.isFinite(rawSize) && rawSize >= 0 ? rawSize : undefined;
    const rawDetails = item["details"];
    let details: { quantization_level?: string } | undefined;
    if (isPlainObject(rawDetails)) {
      const ql = rawDetails["quantization_level"];
      if (typeof ql === "string") {
        details = { quantization_level: ql };
      }
    }
    models.push({
      name,
      ...(size !== undefined ? { size } : {}),
      ...(details !== undefined ? { details } : {}),
    });
  }
  return { models };
}

function parseShowResponse(raw: unknown): ShowResponse | undefined {
  if (!isPlainObject(raw)) return undefined;
  const rawInfo = raw["model_info"];
  if (rawInfo === undefined) return {};
  if (!isPlainObject(rawInfo)) return undefined;

  const modelInfo: Record<string, GgufValue> = {};
  for (const [k, v] of Object.entries(rawInfo)) {
    if (isGgufValue(v)) {
      modelInfo[k] = v;
    }
  }
  return { model_info: modelInfo };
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
  if (!isPlainObject(manifest)) return undefined;
  const rawLayers = manifest["layers"];
  if (!Array.isArray(rawLayers)) return undefined;
  let digest: string | undefined;
  for (const layer of rawLayers) {
    if (isPlainObject(layer) && layer["mediaType"] === MODEL_LAYER && typeof layer["digest"] === "string") {
      digest = layer["digest"];
      break;
    }
  }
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
  const h = stripTrailingSlashes(opts.host ?? process.env["OLLAMA_HOST"] ?? DEFAULT_OLLAMA_HOST);
  return /^https?:\/\//.test(h) ? h : `http://${h}`;
}

async function ollamaFetch(
  url: string,
  body?: unknown,
  retries = 0,
  opts: { fetchImpl?: typeof fetch; timeoutMs?: number } = {},
): Promise<unknown> {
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
        timeoutMs: opts.timeoutMs ?? OLLAMA_FETCH_TIMEOUT_MS,
        allowedHosts,
        allowHttpHosts,
        method: body !== undefined ? "POST" : "GET",
        ...(body !== undefined
          ? { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }
          : {}),
        ...(opts.fetchImpl ? { fetchImpl: opts.fetchImpl } : {}),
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
  m: TagsModelItem,
  fetchOpts: { fetchImpl?: typeof fetch; timeoutMs?: number },
): Promise<CatalogEntry | undefined> {
  const quant = quantFromLabel(m.details?.quantization_level);
  let info: GgufModelInfo | undefined;
  let note: string | undefined;

  let blob: string | undefined;
  try {
    const manifestPath = ollamaManifestPath(modelsDir, m.name);
    const rawText = await readFile(manifestPath, "utf8");
    const manifest = parseOllamaManifest(JSON.parse(rawText) as unknown);
    if (manifest) {
      blob = blobPathFromManifest(modelsDir, manifest);
    }
  } catch {
    blob = undefined;
  }

  if (blob) {
    info = await readGgufMetadata(blob, SKIP_TOKENIZER).then(ggufToModelInfo).catch(() => undefined);
  }

  if (!info) {
    const rawShow = await ollamaFetch(`${base}/api/show`, { model: m.name }, 0, fetchOpts);
    const show = parseShowResponse(rawShow);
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
  const modelsDir = opts.modelsDir ?? process.env["OLLAMA_MODELS"] ?? join(homedir(), ".ollama", "models");
  const fetchOpts = {
    ...(opts.fetchImpl !== undefined ? { fetchImpl: opts.fetchImpl } : {}),
    ...(opts.timeoutMs !== undefined ? { timeoutMs: opts.timeoutMs } : {}),
  };
  const rawTags = await ollamaFetch(`${base}/api/tags`, undefined, 1, fetchOpts);
  const tags = parseTagsResponse(rawTags);
  if (!tags?.models) return [];

  return tags.models.map((m) => ({
    id: m.name,
    source: "ollama" as const,
    resolve: () => resolveOllamaModel(base, modelsDir, m, fetchOpts),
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
