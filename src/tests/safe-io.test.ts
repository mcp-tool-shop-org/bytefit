import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { resolve } from "node:path";
import * as rootExports from "../index.js";
import * as catalogExports from "../catalog/index.js";
import {
  BoundedFetchError,
  PathContainmentError,
  fetchBoundedBytes,
  fetchBoundedJson,
  mapWithConcurrency,
  resolveContainedPath,
} from "../catalog/safe-io.js";

test("safe-io is strictly internal (not re-exported from catalog or root barrel)", () => {
  for (const name of ["resolveContainedPath", "fetchBoundedBytes", "fetchBoundedJson", "mapWithConcurrency"]) {
    assert.equal(name in catalogExports, false, `${name} must not be exported from catalog/index`);
    assert.equal(name in rootExports, false, `${name} must not be exported from src/index`);
  }
});

test("resolveContainedPath resolves safe segments and rejects traversal, separators, null bytes, and drive/UNC paths", () => {
  const base = resolve("/tmp/bytefit-base");
  assert.equal(resolveContainedPath(base, "manifests", "library", "qwen"), resolve(base, "manifests", "library", "qwen"));

  const badSegments: string[][] = [
    [],
    [""],
    ["."],
    [".."],
    ["ok", "..", "escape"],
    ["a/b"],
    ["a\\b"],
    ["foo\0bar"],
    ["C:foo"],
    ["C:\\Windows\\System32"],
    ["/etc/passwd"],
    ["\\\\server\\share\\file"],
  ];
  for (const segs of badSegments) {
    assert.throws(() => resolveContainedPath(base, ...segs), PathContainmentError, `expected reject for ${JSON.stringify(segs)}`);
  }
  assert.throws(() => resolveContainedPath("", "ok"), PathContainmentError);
  assert.throws(() => resolveContainedPath("/tmp/\0bad", "ok"), PathContainmentError);
});

test("fetchBoundedBytes aborts oversized streaming HTTP 200 and HTTP 206 before buffering the full payload", async () => {
  let chunksWritten200 = 0;
  let chunksWritten206 = 0;

  const server = createServer((req, res) => {
    const chunk = Buffer.alloc(16 * 1024, 0x41);
    if (req.url === "/big-200-chunked") {
      // Chunked transfer with NO Content-Length header; streams up to 4 MiB unless client aborts.
      res.writeHead(200, { "content-type": "application/octet-stream" });
      let i = 0;
      const push = (): void => {
        if (res.destroyed || i >= 256) {
          res.end();
          return;
        }
        i++;
        chunksWritten200++;
        if (res.write(chunk)) {
          setImmediate(push);
        } else {
          res.once("drain", push);
        }
      };
      push();
      return;
    }
    if (req.url === "/big-206") {
      res.writeHead(206, {
        "content-type": "application/octet-stream",
        "content-range": "bytes 0-4194303/4194304",
      });
      let i = 0;
      const push = (): void => {
        if (res.destroyed || i >= 256) {
          res.end();
          return;
        }
        i++;
        chunksWritten206++;
        if (res.write(chunk)) {
          setImmediate(push);
        } else {
          res.once("drain", push);
        }
      };
      push();
      return;
    }
    if (req.url === "/declared-cl") {
      res.writeHead(200, { "content-length": String(10 * 1024 * 1024) });
      res.end();
      return;
    }
    if (req.url === "/slow") {
      res.writeHead(200, { "content-type": "application/octet-stream" });
      res.write(Buffer.from("partial"));
      // Deliberately never ends so timeout triggers.
      return;
    }
    if (req.url === "/ok-json") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true, count: 42 }));
      return;
    }
    res.writeHead(404);
    res.end("missing");
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address() as AddressInfo;
  const base = `http://127.0.0.1:${port}`;
  const allow = { allowedHosts: ["127.0.0.1"], allowHttpHosts: ["127.0.0.1"] };

  try {
    await assert.rejects(
      () => fetchBoundedBytes(`${base}/big-200-chunked`, { ...allow, maxBytes: 64 * 1024 }),
      BoundedFetchError,
    );
    assert.ok(chunksWritten200 < 256, `expected early stream abort on 200 (wrote ${chunksWritten200} chunks)`);

    await assert.rejects(
      () => fetchBoundedBytes(`${base}/big-206`, { ...allow, maxBytes: 64 * 1024 }),
      BoundedFetchError,
    );
    assert.ok(chunksWritten206 < 256, `expected early stream abort on 206 (wrote ${chunksWritten206} chunks)`);

    await assert.rejects(
      () => fetchBoundedBytes(`${base}/declared-cl`, { ...allow, maxBytes: 64 * 1024 }),
      BoundedFetchError,
    );

    await assert.rejects(
      () => fetchBoundedBytes(`${base}/slow`, { ...allow, maxBytes: 64 * 1024, timeoutMs: 120 }),
      (err: unknown) => err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError"),
    );

    const parsed = await fetchBoundedJson(`${base}/ok-json`, { ...allow, maxBytes: 64 * 1024 });
    assert.deepEqual(parsed, { ok: true, count: 42 });

    await assert.rejects(
      () => fetchBoundedJson(`${base}/missing`, { ...allow, maxBytes: 64 * 1024 }),
      (err: unknown) => err instanceof BoundedFetchError && err.status === 404,
    );
  } finally {
    server.closeAllConnections();
    await new Promise<void>((r) => server.close(() => r()));
  }
});

test("fetchBoundedBytes enforces host allowlist, HTTPS->HTTP downgrade block, and maxRedirects", async () => {
  const seenUrls: string[] = [];
  const fetchImpl = ((url: string) => {
    seenUrls.push(url);
    if (url === "https://huggingface.co/start") {
      return Promise.resolve(
        new Response(null, {
          status: 302,
          headers: { location: "https://cas-bridge.xethub.hf.co/blob" },
        }),
      );
    }
    if (url === "https://cas-bridge.xethub.hf.co/blob") {
      return Promise.resolve(new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 }));
    }
    if (url === "https://huggingface.co/to-evil") {
      return Promise.resolve(
        new Response(null, {
          status: 302,
          headers: { location: "https://evil.example/payload" },
        }),
      );
    }
    if (url === "https://huggingface.co/downgrade") {
      return Promise.resolve(
        new Response(null, {
          status: 302,
          headers: { location: "http://127.0.0.1/downgraded" },
        }),
      );
    }
    if (url.startsWith("https://huggingface.co/hop/")) {
      const n = Number(url.split("/").pop());
      if (n < 6) {
        return Promise.resolve(
          new Response(null, {
            status: 302,
            headers: { location: `https://huggingface.co/hop/${n + 1}` },
          }),
        );
      }
      return Promise.resolve(new Response("done", { status: 200 }));
    }
    return Promise.resolve(new Response("not found", { status: 404 }));
  }) as unknown as typeof fetch;

  const opts = {
    maxBytes: 1024,
    allowedHosts: ["huggingface.co", "*.hf.co", "127.0.0.1"],
    allowHttpHosts: ["127.0.0.1"],
    fetchImpl,
  };

  // Allowlisted redirect to *.hf.co succeeds.
  const ok = await fetchBoundedBytes("https://huggingface.co/start", opts);
  assert.equal(ok.status, 200);
  assert.deepEqual([...ok.bytes], [1, 2, 3, 4]);
  assert.equal(ok.url, "https://cas-bridge.xethub.hf.co/blob");

  // Cross-host redirect to non-allowlisted host fails before contacting evil.example.
  await assert.rejects(() => fetchBoundedBytes("https://huggingface.co/to-evil", opts), BoundedFetchError);
  assert.ok(!seenUrls.some((u) => u.includes("evil.example")));

  // HTTPS -> HTTP downgrade fails even though 127.0.0.1 is in allowHttpHosts.
  await assert.rejects(() => fetchBoundedBytes("https://huggingface.co/downgrade", opts), BoundedFetchError);
  assert.ok(!seenUrls.some((u) => u.startsWith("http://127.0.0.1")));

  // 5 redirects succeed (hop 1 -> 6 = 5 redirects), 6 redirects fail (hop 0 -> 6 = 6 redirects).
  const fiveHops = await fetchBoundedBytes("https://huggingface.co/hop/1", opts);
  assert.equal(fiveHops.bytes.toString("utf8"), "done");
  await assert.rejects(() => fetchBoundedBytes("https://huggingface.co/hop/0", opts), BoundedFetchError);

  // Initial cleartext HTTP to non-allowHttpHosts host rejected.
  await assert.rejects(
    () => fetchBoundedBytes("http://huggingface.co/start", opts),
    BoundedFetchError,
  );
});

test("mapWithConcurrency caps in-flight work and preserves deterministic input order", async () => {
  const delays = [50, 10, 40, 5, 30, 15, 25, 20, 35, 1];
  let inFlight = 0;
  let maxInFlight = 0;

  const out = await mapWithConcurrency(delays, 3, async (ms, idx) => {
    inFlight++;
    maxInFlight = Math.max(maxInFlight, inFlight);
    await new Promise((r) => setTimeout(r, ms));
    inFlight--;
    return `item-${idx}`;
  });

  assert.ok(maxInFlight <= 3, `expected max concurrency <= 3, observed ${maxInFlight}`);
  assert.equal(maxInFlight, 3);
  assert.deepEqual(
    out,
    delays.map((_, idx) => `item-${idx}`),
  );
});
