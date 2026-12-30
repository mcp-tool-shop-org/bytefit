import { isAbsolute, relative, resolve, sep } from "node:path";

export const DEFAULT_CATALOG_CONCURRENCY = 6;
export const DEFAULT_FETCH_TIMEOUT_MS = 15_000;
export const DEFAULT_MAX_REDIRECTS = 5;

const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);
const NON_RETRYABLE_NET_CODES = new Set(["ECONNREFUSED", "ENOTFOUND", "EHOSTUNREACH"]);
const WINDOWS_DRIVE_PREFIX_RE = /^[a-zA-Z]:/;
const EMPTY_BUF = Buffer.alloc(0);

export class PathContainmentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PathContainmentError";
  }
}

export class BoundedFetchError extends Error {
  readonly status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "BoundedFetchError";
    if (status !== undefined) this.status = status;
  }
}

export interface BoundedFetchOptions {
  maxBytes: number;
  timeoutMs?: number;
  headers?: Record<string, string>;
  allowedHosts: readonly string[];
  allowHttpHosts?: readonly string[];
  maxRedirects?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  method?: string;
  body?: string;
}

export interface BoundedBytesResult {
  status: number;
  ok: boolean;
  headers: Headers;
  url: string;
  bytes: Buffer;
}

/**
 * Resolve `segments` under `baseDir`, rejecting traversal, separators, null bytes,
 * drive prefixes, and any resolved path that escapes `path.resolve(baseDir)`.
 */
export function resolveContainedPath(baseDir: string, ...segments: string[]): string {
  if (!baseDir || baseDir.includes("\0")) {
    throw new PathContainmentError("invalid base directory");
  }
  if (segments.length === 0) {
    throw new PathContainmentError("at least one path segment is required");
  }
  for (const seg of segments) {
    if (seg.length === 0) {
      throw new PathContainmentError("empty path segment");
    }
    if (seg.includes("\0")) {
      throw new PathContainmentError("null byte in path segment");
    }
    if (seg === "." || seg === "..") {
      throw new PathContainmentError(`traversal segment '${seg}' is not allowed`);
    }
    if (seg.includes("/") || seg.includes("\\")) {
      throw new PathContainmentError(`path separator in segment '${seg}' is not allowed`);
    }
    if (WINDOWS_DRIVE_PREFIX_RE.test(seg) || isAbsolute(seg)) {
      throw new PathContainmentError(`absolute or drive-prefixed segment '${seg}' is not allowed`);
    }
  }

  const resolvedBase = resolve(baseDir);
  const resolvedTarget = resolve(resolvedBase, ...segments);
  const rel = relative(resolvedBase, resolvedTarget);
  if (
    !rel ||
    rel === "." ||
    rel === ".." ||
    rel.startsWith(`..${sep}`) ||
    rel.startsWith("../") ||
    rel.startsWith("..\\") ||
    isAbsolute(rel)
  ) {
    throw new PathContainmentError(`resolved path escapes base directory`);
  }
  return resolvedTarget;
}

/** True when a hostname is a local loopback address (`localhost`, `127.0.0.1`, `[::1]`). */
export function isLoopbackHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "::1" || h === "[::1]";
}

function normalizeHostToken(token: string): string {
  const lower = token.trim().toLowerCase();
  if (lower.startsWith("[") && lower.endsWith("]")) {
    return lower.slice(1, -1);
  }
  return lower;
}

function matchesHostPattern(url: URL, rawPattern: string): boolean {
  const pattern = rawPattern.trim().toLowerCase();
  if (!pattern) return false;

  const hostname = normalizeHostToken(url.hostname);
  if (pattern.startsWith("*.")) {
    const suffix = pattern.slice(1); // ".hf.co"
    return hostname.endsWith(suffix) && hostname.length > suffix.length;
  }
  if (pattern.startsWith(".")) {
    return hostname.endsWith(pattern) && hostname.length > pattern.length;
  }
  // Support optional host:port pattern (excluding bare IPv6 literals with multiple colons).
  const firstColon = pattern.indexOf(":");
  const lastColon = pattern.lastIndexOf(":");
  if (firstColon > 0 && firstColon === lastColon) {
    return url.host.toLowerCase() === pattern;
  }
  return hostname === normalizeHostToken(pattern);
}

function matchesAnyHost(url: URL, patterns: readonly string[]): boolean {
  return patterns.some((p) => matchesHostPattern(url, p));
}

function validateTargetUrl(
  rawUrl: string,
  allowedHosts: readonly string[],
  allowHttpHosts: readonly string[],
  previousProtocol?: string,
): URL {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new BoundedFetchError(`invalid URL: ${rawUrl}`);
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new BoundedFetchError(`unsupported protocol '${parsed.protocol}'`);
  }
  if (previousProtocol === "https:" && parsed.protocol === "http:") {
    throw new BoundedFetchError(`refusing HTTPS to HTTP downgrade to ${parsed.origin}`);
  }
  if (!matchesAnyHost(parsed, allowedHosts)) {
    throw new BoundedFetchError(`host '${parsed.hostname}' is not in allowedHosts`);
  }
  if (parsed.protocol === "http:" && !matchesAnyHost(parsed, allowHttpHosts)) {
    throw new BoundedFetchError(`cleartext HTTP to '${parsed.hostname}' is not permitted`);
  }
  return parsed;
}

function stripCrossOriginHeaders(headers: Record<string, string> | undefined): Record<string, string> | undefined {
  if (!headers) return undefined;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(headers)) {
    const lk = k.toLowerCase();
    if (lk === "authorization" || lk === "cookie") continue;
    out[k] = v;
  }
  return out;
}

/**
 * Detect immediate network refusal errors (`ECONNREFUSED`, `ENOTFOUND`, `EHOSTUNREACH`),
 * inspecting `err.code`, nested `err.cause`, and `AggregateError.errors` from Node fetch/undici.
 */
export function isImmediateNetworkRefusal(err: unknown, depth = 0): boolean {
  if (!err || typeof err !== "object" || depth > 5) return false;
  const rec = err as { code?: unknown; cause?: unknown; errors?: unknown };
  if (typeof rec.code === "string" && NON_RETRYABLE_NET_CODES.has(rec.code)) return true;
  if (rec.cause && isImmediateNetworkRefusal(rec.cause, depth + 1)) return true;
  if (Array.isArray(rec.errors) && rec.errors.length > 0) {
    return rec.errors.every((sub) => isImmediateNetworkRefusal(sub, depth + 1));
  }
  return false;
}

function abortError(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  if (reason instanceof Error) return reason;
  return new DOMException(typeof reason === "string" ? reason : "The operation was aborted", "AbortError");
}

/**
 * Fetch a bounded byte response with:
 * - Total deadline timer cleared in `finally` AFTER body streaming completes (zero leaked timers)
 * - Manual redirect validation (max hops, allowlisted hosts, no HTTPS -> HTTP downgrade)
 * - Streaming byte cap enforced for every HTTP status (including 200 and 206), aborting before OOM
 */
export async function fetchBoundedBytes(url: string, opts: BoundedFetchOptions): Promise<BoundedBytesResult> {
  const { maxBytes, allowedHosts } = opts;
  if (!Number.isFinite(maxBytes) || maxBytes < 0) {
    throw new BoundedFetchError(`invalid maxBytes: ${String(maxBytes)}`);
  }
  const timeoutMs = opts.timeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new BoundedFetchError(`invalid timeoutMs: ${String(timeoutMs)}`);
  }
  const maxRedirects = opts.maxRedirects ?? DEFAULT_MAX_REDIRECTS;
  if (!Number.isInteger(maxRedirects) || maxRedirects < 0) {
    throw new BoundedFetchError(`invalid maxRedirects: ${String(maxRedirects)}`);
  }
  const allowHttpHosts = opts.allowHttpHosts ?? [];
  const fetchImpl = opts.fetchImpl ?? fetch;

  let currentUrl = validateTargetUrl(url, allowedHosts, allowHttpHosts);
  let method = opts.method ?? "GET";
  let headers = opts.headers;
  let body = opts.body;

  const ctrl = new AbortController();
  const onExternalAbort = (): void => {
    ctrl.abort(opts.signal?.reason);
  };
  if (opts.signal) {
    if (opts.signal.aborted) {
      ctrl.abort(opts.signal.reason);
    } else {
      opts.signal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timer = setTimeout(() => {
    ctrl.abort(new DOMException(`Request timed out after ${timeoutMs}ms`, "TimeoutError"));
  }, timeoutMs);

  try {
    let res: Response;
    for (let hop = 0; ; hop++) {
      if (ctrl.signal.aborted) {
        throw abortError(ctrl.signal);
      }
      res = await fetchImpl(currentUrl.toString(), {
        method,
        ...(headers ? { headers } : {}),
        ...(body !== undefined ? { body } : {}),
        redirect: "manual",
        signal: ctrl.signal,
      });

      if (!REDIRECT_STATUSES.has(res.status)) break;

      await res.body?.cancel().catch(() => {});
      if (hop >= maxRedirects) {
        throw new BoundedFetchError(`too many redirects (>${maxRedirects})`, res.status);
      }
      const location = res.headers.get("location");
      if (!location) {
        throw new BoundedFetchError(`redirect ${res.status} missing Location header`, res.status);
      }
      let nextRaw: string;
      try {
        nextRaw = new URL(location, currentUrl).toString();
      } catch {
        throw new BoundedFetchError(`invalid redirect Location: ${location}`, res.status);
      }
      const nextUrl = validateTargetUrl(nextRaw, allowedHosts, allowHttpHosts, currentUrl.protocol);
      if (nextUrl.origin !== currentUrl.origin) {
        headers = stripCrossOriginHeaders(headers);
      }
      if (res.status === 303 && method !== "GET" && method !== "HEAD") {
        method = "GET";
        body = undefined;
      }
      currentUrl = nextUrl;
    }

    // Pre-check Content-Length before reading any chunks.
    const clHeader = res.headers.get("content-length");
    if (clHeader !== null) {
      const cl = Number(clHeader);
      if (Number.isFinite(cl) && cl > maxBytes) {
        await res.body?.cancel().catch(() => {});
        throw new BoundedFetchError(
          `response Content-Length ${cl} exceeds limit of ${maxBytes} bytes`,
          res.status,
        );
      }
    }

    if (!res.body) {
      return {
        status: res.status,
        ok: res.ok,
        headers: res.headers,
        url: currentUrl.toString(),
        bytes: EMPTY_BUF,
      };
    }

    const reader = res.body.getReader();
    const onReaderAbort = (): void => {
      void reader.cancel(ctrl.signal.reason).catch(() => {});
    };
    ctrl.signal.addEventListener("abort", onReaderAbort, { once: true });

    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      for (;;) {
        if (ctrl.signal.aborted) {
          throw abortError(ctrl.signal);
        }
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        total += value.byteLength;
        if (total > maxBytes) {
          const limitErr = new BoundedFetchError(
            `response body exceeded limit of ${maxBytes} bytes`,
            res.status,
          );
          await reader.cancel(limitErr).catch(() => {});
          ctrl.abort(limitErr);
          throw limitErr;
        }
        chunks.push(value);
      }
    } finally {
      ctrl.signal.removeEventListener("abort", onReaderAbort);
      reader.releaseLock();
    }

    let bytes: Buffer;
    if (total === 0) {
      bytes = EMPTY_BUF;
    } else if (chunks.length === 1 && chunks[0] !== undefined) {
      const c = chunks[0];
      bytes = Buffer.from(c.buffer, c.byteOffset, c.byteLength);
    } else {
      bytes = Buffer.concat(chunks, total);
    }

    return {
      status: res.status,
      ok: res.ok,
      headers: res.headers,
      url: currentUrl.toString(),
      bytes,
    };
  } finally {
    clearTimeout(timer);
    if (opts.signal) opts.signal.removeEventListener("abort", onExternalAbort);
  }
}

/** Fetch and parse a bounded JSON document via `fetchBoundedBytes`. */
export async function fetchBoundedJson(url: string, opts: BoundedFetchOptions): Promise<unknown> {
  const res = await fetchBoundedBytes(url, opts);
  if (!res.ok) {
    throw new BoundedFetchError(`HTTP ${res.status} for ${res.url}`, res.status);
  }
  return JSON.parse(res.bytes.toString("utf8")) as unknown;
}

/**
 * Run an async mapper over `items` with at most `concurrency` in-flight calls,
 * preserving deterministic input order in the returned array.
 */
export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const limit = Math.max(1, Math.min(Math.floor(concurrency), items.length));
  const results = new Array<R>(items.length);
  let nextIndex = 0;

  async function worker(): Promise<void> {
    while (nextIndex < items.length) {
      const idx = nextIndex++;
      results[idx] = await fn(items[idx] as T, idx);
    }
  }

  await Promise.all(Array.from({ length: limit }, () => worker()));
  return results;
}
