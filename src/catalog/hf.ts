import {
  parseGgufStream,
  ggufToModelInfo,
  GgufError,
  type ByteSource,
  type GgufModelInfo,
} from "../gguf/index.js";
import { quantFromLabel } from "./ollama.js";
import { toModelMeta } from "./to-model-meta.js";
import {
  BoundedFetchError,
  fetchBoundedBytes,
  fetchBoundedJson,
  isLoopbackHost,
} from "./safe-io.js";
import type { CatalogEntry, CatalogIndexEntry } from "./types.js";
import type { QuantBuild, QuantType } from "../types.js";

const HF_ENDPOINT = "https://huggingface.co";
const HF_TREE_MAX_BYTES = 16 << 20; // 16 MiB
const HF_HEADER_MAX_BYTES = 16 << 20; // 16 MiB total download budget across Range chunks
const HF_RANGE_CHUNK = 1 << 20; // 1 MiB sequential range window
const HF_TIMEOUT_MS = 15_000;
const SKIP_TOKENIZER = { skipPrefixes: ["tokenizer."] } as const;
const EMPTY_BUF = Buffer.alloc(0);

const REPO_SEGMENT_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;
const REVISION_SEGMENT_RE = /^[A-Za-z0-9._~+@^-]{1,128}$/;
const CONTENT_RANGE_RE = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i;

function hasControlChars(s: string): boolean {
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c <= 0x1f || c === 0x7f) return true;
  }
  return false;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export interface HfCatalogOptions {
  /** Endpoint override (default https://huggingface.co). */
  endpoint?: string;
  /** Branch / tag / commit (default "main"). */
  revision?: string;
  /** Request timeout in milliseconds (default 15000). */
  timeoutMs?: number;
  /** Injectable fetch (for tests). */
  fetchImpl?: typeof fetch;
}

interface HfTreeEntry {
  type: string;
  path: string;
  size?: number;
}

function parseHfTreeEntry(v: unknown): HfTreeEntry | undefined {
  if (!isPlainObject(v)) return undefined;
  const type = v["type"];
  const path = v["path"];
  if (typeof type !== "string" || typeof path !== "string") return undefined;
  const rawSize = v["size"];
  if (rawSize !== undefined && (typeof rawSize !== "number" || !Number.isFinite(rawSize))) {
    return undefined;
  }
  return {
    type,
    path,
    ...(rawSize !== undefined ? { size: rawSize } : {}),
  };
}

interface HfFetchPolicy {
  base: string;
  allowedHosts: string[];
  allowHttpHosts: string[];
}

function validateHfRepo(repo: string): [string, string] | undefined {
  if (!repo || hasControlChars(repo) || repo.includes("\\")) return undefined;
  const parts = repo.split("/");
  if (parts.length !== 2) return undefined;
  const [owner, name] = parts;
  if (!owner || !name) return undefined;
  if (!REPO_SEGMENT_RE.test(owner) || !REPO_SEGMENT_RE.test(name)) return undefined;
  if (owner.includes("..") || name.includes("..")) return undefined;
  return [owner, name];
}

function validateHfRevision(revision: string): string[] | undefined {
  if (!revision || hasControlChars(revision) || revision.includes("\\")) return undefined;
  const parts = revision.split("/");
  if (parts.length === 0) return undefined;
  for (const seg of parts) {
    if (!seg || seg === "." || seg === ".." || seg.includes("..") || !REVISION_SEGMENT_RE.test(seg)) {
      return undefined;
    }
  }
  return parts;
}

function validateHfFilePath(filePath: string): string[] | undefined {
  if (!filePath || hasControlChars(filePath) || filePath.includes("\\")) return undefined;
  const parts = filePath.split("/");
  if (parts.length === 0) return undefined;
  for (const seg of parts) {
    if (!seg || seg === "." || seg === "..") return undefined;
  }
  return parts;
}

function resolveHfFetchPolicy(endpointRaw: string): HfFetchPolicy | undefined {
  let parsed: URL;
  try {
    parsed = new URL(endpointRaw);
  } catch {
    return undefined;
  }
  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLoopbackHost(parsed.hostname))) {
    return undefined;
  }
  const allowedSet = new Set<string>(["huggingface.co", "*.hf.co", parsed.hostname.toLowerCase()]);
  const allowHttpHosts = parsed.protocol === "http:" ? [parsed.hostname.toLowerCase()] : [];
  const base = `${parsed.origin}${parsed.pathname.replace(/\/+$/, "")}`;
  return {
    base,
    allowedHosts: [...allowedSet],
    allowHttpHosts,
  };
}

/** Extract a bytefit QuantType from a GGUF filename, e.g. "…-Q4_K_M.gguf" or "….IQ4_XS.gguf". */
export function quantFromFilename(name: string): QuantType | undefined {
  const tokens = name.replace(/\.gguf$/i, "").split(/[.\-_/]/);
  for (let len = Math.min(3, tokens.length); len >= 1; len--) {
    for (let i = 0; i + len <= tokens.length; i++) {
      const q = quantFromLabel(tokens.slice(i, i + len).join("_"));
      if (q) return q;
    }
  }
  return undefined;
}

function parseContentRange(header: string): { start: number; end: number; total?: number } | undefined {
  const m = CONTENT_RANGE_RE.exec(header.trim());
  if (!m) return undefined;
  const start = Number(m[1]);
  const end = Number(m[2]);
  const total = m[3] === "*" ? undefined : Number(m[3]);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start) return undefined;
  if (total !== undefined && (!Number.isSafeInteger(total) || end >= total)) return undefined;
  return total !== undefined ? { start, end, total } : { start, end };
}

function createRemoteRangeByteSource(
  url: string,
  policy: HfFetchPolicy,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  maxBudget = HF_HEADER_MAX_BYTES,
): ByteSource {
  let bytesDownloaded = 0;
  let totalSize: number | undefined;
  let eof = false;

  return {
    seekable: false,
    chunkSize: HF_RANGE_CHUNK,
    get totalSize(): number | undefined {
      return totalSize;
    },
    async readAt(offset: number, length: number): Promise<Buffer> {
      if (eof || length <= 0 || (totalSize !== undefined && offset >= totalSize)) {
        return EMPTY_BUF;
      }
      const remainingBudget = maxBudget - bytesDownloaded;
      if (remainingBudget <= 0) {
        throw new GgufError(`HF ${url} header exceeded ${maxBudget} byte download budget`);
      }

      let reqLen = Math.min(length, remainingBudget);
      if (totalSize !== undefined) {
        reqLen = Math.min(reqLen, totalSize - offset);
      }
      if (reqLen <= 0) return EMPTY_BUF;

      const rangeEnd = offset + reqLen - 1;
      const res = await fetchBoundedBytes(url, {
        maxBytes: remainingBudget,
        timeoutMs,
        headers: { Range: `bytes=${offset}-${rangeEnd}` },
        allowedHosts: policy.allowedHosts,
        allowHttpHosts: policy.allowHttpHosts,
        fetchImpl,
      });

      if (res.status === 416) {
        eof = true;
        return EMPTY_BUF;
      }

      if (res.status === 200) {
        // Server returned the full file; fetchBoundedBytes already proved it fits within remainingBudget.
        bytesDownloaded += res.bytes.length;
        totalSize = res.bytes.length;
        eof = true;
        if (offset === 0) return res.bytes;
        return offset < res.bytes.length ? res.bytes.subarray(offset) : EMPTY_BUF;
      }

      if (res.status !== 206) {
        throw new BoundedFetchError(`HF HTTP ${res.status} for ${res.url}`, res.status);
      }

      const contentRange = res.headers.get("content-range");
      if (contentRange !== null) {
        const parsed = parseContentRange(contentRange);
        if (!parsed || parsed.start !== offset) {
          throw new BoundedFetchError(
            `HF HTTP 206 Content-Range mismatch at offset ${offset}: '${contentRange}'`,
            206,
          );
        }
        if (parsed.total !== undefined) {
          totalSize = parsed.total;
        }
      } else if (offset > 0) {
        throw new BoundedFetchError(
          `HF HTTP 206 missing Content-Range header at non-zero offset ${offset}`,
          206,
        );
      }

      bytesDownloaded += res.bytes.length;
      if (res.bytes.length === 0 || (totalSize !== undefined && offset + res.bytes.length >= totalSize)) {
        eof = true;
      }
      return res.bytes;
    },
  };
}

/** Read just the GGUF header of a remote file via sequential non-overlapping HTTP Ranges. */
async function readRemoteGgufHeader(
  url: string,
  policy: HfFetchPolicy,
  fetchImpl: typeof fetch,
  timeoutMs: number,
): Promise<GgufModelInfo> {
  const source = createRemoteRangeByteSource(url, policy, fetchImpl, timeoutMs, HF_HEADER_MAX_BYTES);
  const header = await parseGgufStream(source, SKIP_TOKENIZER);
  return ggufToModelInfo(header);
}

/**
 * Lightweight Hugging Face index: validates repo/revision/endpoint and fetches ONLY the tree API
 * (no HTTP Range GGUF header reads). Returns 0 or 1 index entry whose `resolve()` hydrates the
 * single model entry on demand.
 */
export async function indexHuggingFaceRepo(
  repo: string,
  opts: HfCatalogOptions = {},
): Promise<CatalogIndexEntry[]> {
  const repoParts = validateHfRepo(repo);
  if (!repoParts) return [];
  const revisionParts = validateHfRevision(opts.revision ?? "main");
  if (!revisionParts) return [];
  const policy = resolveHfFetchPolicy(opts.endpoint ?? HF_ENDPOINT);
  if (!policy) return [];

  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeoutMs = opts.timeoutMs ?? HF_TIMEOUT_MS;
  const encodedRepo = `${encodeURIComponent(repoParts[0])}/${encodeURIComponent(repoParts[1])}`;
  const encodedRevision = revisionParts.map(encodeURIComponent).join("/");
  const treeUrl = `${policy.base}/api/models/${encodedRepo}/tree/${encodedRevision}`;

  const rawTree = await fetchBoundedJson(treeUrl, {
    maxBytes: HF_TREE_MAX_BYTES,
    timeoutMs,
    allowedHosts: policy.allowedHosts,
    allowHttpHosts: policy.allowHttpHosts,
    fetchImpl,
  }).catch(() => undefined);

  if (!Array.isArray(rawTree)) return [];

  // Single-file GGUFs only; skip sharded (-00002-of-00003) parts whose sizes aren't aggregated here.
  const candidates: Array<{ file: HfTreeEntry; pathSegments: string[]; quant: QuantType }> = [];
  for (const rawItem of rawTree) {
    const item = parseHfTreeEntry(rawItem);
    if (!item || item.type !== "file") continue;
    if (!/\.gguf$/i.test(item.path) || /-\d{5}-of-\d{5}\.gguf$/i.test(item.path)) continue;
    const pathSegments = validateHfFilePath(item.path);
    if (!pathSegments) continue;
    const quant = quantFromFilename(item.path);
    if (!quant) continue;
    candidates.push({ file: item, pathSegments, quant });
  }
  if (candidates.length === 0) return [];

  candidates.sort((a, b) => (a.file.size ?? 0) - (b.file.size ?? 0));
  const builds: QuantBuild[] = candidates.map((c) => ({
    quant: c.quant,
    ...(c.file.size !== undefined && c.file.size > 0 ? { sizeBytes: c.file.size } : {}),
  }));
  const firstBuild = builds[0];
  if (!firstBuild) return [];

  const resolveEntry = async (): Promise<CatalogEntry | undefined> => {
    let info: GgufModelInfo | undefined;
    for (const c of candidates) {
      const encodedPath = c.pathSegments.map(encodeURIComponent).join("/");
      const url = `${policy.base}/${encodedRepo}/resolve/${encodedRevision}/${encodedPath}`;
      info = await readRemoteGgufHeader(url, policy, fetchImpl, timeoutMs).catch(() => undefined);
      if (info) break;
    }
    if (!info) return undefined;

    const model = toModelMeta(info, repo, { quant: firstBuild.quant });
    if (!model) return undefined;
    model.builds = builds; // expose every available quant, not just the one whose header we read
    return {
      id: repo,
      source: "huggingface",
      model,
      note: "metadata from huggingface.co (weights not downloaded)",
    };
  };

  return [{ id: repo, source: "huggingface", resolve: resolveEntry }];
}

/**
 * Build a catalog entry for a Hugging Face GGUF repo WITHOUT downloading the weights: list the repo's
 * .gguf files (one build per quant, sizes from the tree API) and Range-read a single header for the
 * architecture. OPT-IN network — only reached when the user passes `--hf <repo>` (see SECURITY.md).
 */
export async function catalogFromHuggingFace(repo: string, opts: HfCatalogOptions = {}): Promise<CatalogEntry[]> {
  const indexed = await indexHuggingFaceRepo(repo, opts);
  const first = indexed[0];
  if (!first) return [];
  const entry = await first.resolve();
  return entry ? [entry] : [];
}
