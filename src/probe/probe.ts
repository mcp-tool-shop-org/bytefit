import { promisify } from "node:util";
import { execFile as execFileCb } from "node:child_process";
import { randomBytes } from "node:crypto";
import { totalmem, freemem, platform, tmpdir, homedir } from "node:os";
import { constants as fsConstants } from "node:fs";
import { readFile, readdir, mkdtemp, mkdir, open, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import type { Hardware } from "../types.js";
import { MiB, NVME_RANDOM_ACCESS_DISCOUNT, NVME_EFFECTIVE_RANDOM_CEILING_BYTES_PER_SEC } from "../constants.js";
import type { GpuInfo, RamInfo, ProbeResult, ProbeOptions, ProbeEnv, ProbeFileHandle, Confidence } from "./types.js";
import { nvidiaBandwidth, appleBandwidth } from "./gpu-tables.js";
import {
  parseNvidiaSmiCsv,
  pickPrimaryGpu,
  parseMemInfo,
  parseVmStat,
  parseWin32Memory,
  ramBandwidthBytesPerSec,
} from "./parsers.js";

const execFileAsync = promisify(execFileCb);

const DRM_CARD_RE = /^card(\d+)$/;
const WIN32_RAM_CACHE_FILE = "win32-ram-speed-v1.json";
const WIN32_RAM_CACHE_VERSION = 1;
const WIN32_RAM_CACHE_TTL_MS = 24 * 60 * 60 * 1000;

interface Win32RamCacheRecord {
  version: number;
  totalBytes: number;
  bandwidthBytesPerSec: number;
  confidence: Confidence;
  cachedAtMs: number;
}

function defaultWin32CacheDir(): string | undefined {
  const localAppData = process.env["LOCALAPPDATA"]?.trim();
  if (localAppData) return join(localAppData, "bytefit");
  const home = homedir();
  return home ? join(home, ".cache", "bytefit") : undefined;
}

/** Run a system binary with fixed args (no shell). Returns stdout, or undefined if it fails/absent. */
async function defaultExecFile(cmd: string, args: string[]): Promise<string | undefined> {
  try {
    const { stdout } = await execFileAsync(cmd, args, { timeout: 8000, windowsHide: true });
    return stdout;
  } catch {
    return undefined;
  }
}

const DEFAULT_ENV: ProbeEnv = {
  platform,
  totalmem,
  freemem,
  tmpdir,
  execFile: defaultExecFile,
  readFile: (path, encoding) => readFile(path, encoding),
  readdir: (path) => readdir(path),
  mkdtemp: (prefix) => mkdtemp(prefix),
  open: (path, flags, mode) => open(path, flags, mode),
  rm: (path, opts) => rm(path, opts),
  hrtimeNs: () => process.hrtime.bigint(),
  cacheDir: defaultWin32CacheDir,
  mkdir: (path, opts) => mkdir(path, opts),
  rename: (oldPath, newPath) => rename(oldPath, newPath),
  now: () => Date.now(),
};

function resolveEnv(override?: Partial<ProbeEnv>): ProbeEnv {
  if (!override) return DEFAULT_ENV;
  // Injected test/caller overrides disable the host disk cache unless cacheDir is explicitly supplied.
  return {
    ...DEFAULT_ENV,
    cacheDir: () => undefined,
    ...override,
  };
}

async function readWin32RamCache(env: ProbeEnv, totalBytes: number): Promise<number | undefined> {
  const dir = env.cacheDir?.();
  if (!dir) return undefined;
  try {
    const raw = await env.readFile(join(dir, WIN32_RAM_CACHE_FILE), "utf8");
    const parsed = JSON.parse(raw) as Partial<Win32RamCacheRecord>;
    const now = env.now ? env.now() : Date.now();
    if (
      parsed.version !== WIN32_RAM_CACHE_VERSION ||
      parsed.totalBytes !== totalBytes ||
      parsed.confidence !== "estimated" ||
      typeof parsed.bandwidthBytesPerSec !== "number" ||
      !Number.isFinite(parsed.bandwidthBytesPerSec) ||
      parsed.bandwidthBytesPerSec <= 0 ||
      typeof parsed.cachedAtMs !== "number" ||
      !Number.isFinite(parsed.cachedAtMs)
    ) {
      return undefined;
    }
    const ageMs = now - parsed.cachedAtMs;
    if (ageMs < 0 || ageMs > WIN32_RAM_CACHE_TTL_MS) return undefined;
    return parsed.bandwidthBytesPerSec;
  } catch {
    return undefined;
  }
}

async function writeWin32RamCache(env: ProbeEnv, totalBytes: number, bandwidthBytesPerSec: number): Promise<void> {
  const dir = env.cacheDir?.();
  if (!dir || !env.mkdir || !env.rename) return;
  const target = join(dir, WIN32_RAM_CACHE_FILE);
  const tmpPath = join(dir, `.ram-speed-${process.pid}-${randomBytes(6).toString("hex")}.tmp`);
  let fh: ProbeFileHandle | undefined;
  try {
    await env.mkdir(dir, { recursive: true, mode: 0o700 });
    const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | (fsConstants.O_NOFOLLOW ?? 0);
    fh = await env.open(tmpPath, flags, 0o600);
    const payload: Win32RamCacheRecord = {
      version: WIN32_RAM_CACHE_VERSION,
      totalBytes,
      bandwidthBytesPerSec,
      confidence: "estimated",
      cachedAtMs: env.now ? env.now() : Date.now(),
    };
    const buf = Buffer.from(JSON.stringify(payload), "utf8");
    await fh.write(buf, 0, buf.length, 0);
    await fh.close();
    fh = undefined;
    await env.rename(tmpPath, target);
  } catch {
    if (fh !== undefined) {
      await fh.close().catch(() => {});
    }
    await env.rm(tmpPath, { force: true }).catch(() => {});
  }
}

// Probe reports HONEST free VRAM (raw nvidia-smi / sysfs). The usable-memory backoff — a fixed
// headroom floor plus a fraction-of-total cap — lives in one place, `usableBytes` (footprint.ts),
// so the planner can't double-count it (was: a 0.90 here + a 1.5 GiB subtraction downstream).

export async function probeGpu(envOverride?: Partial<ProbeEnv>): Promise<GpuInfo> {
  const env = resolveEnv(envOverride);

  // Apple Silicon / macOS — unified memory; check platform first so macOS never spawns nvidia-smi.
  if (env.platform() === "darwin") {
    const brand = (await env.execFile("sysctl", ["-n", "machdep.cpu.brand_string"]))?.trim() ?? "Apple Silicon";
    const total = env.totalmem();
    const vram = Math.floor(total * 0.75); // ~recommendedMaxWorkingSetSize
    const bw = appleBandwidth(brand);
    return {
      vendor: "apple",
      name: brand,
      vramTotalBytes: vram,
      vramFreeBytes: Math.min(vram, env.freemem()),
      bandwidthBytesPerSec: bw.bytesPerSec,
      bandwidthConfidence: bw.confidence,
    };
  }

  // NVIDIA — Windows/Linux hosts with nvidia-smi on PATH.
  const smi = await env.execFile("nvidia-smi", ["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]);
  if (smi) {
    const gpus = parseNvidiaSmiCsv(smi);
    const g = pickPrimaryGpu(gpus);
    if (g) {
      const bw = nvidiaBandwidth(g.name);
      const note =
        gpus.length > 1
          ? `${gpus.length} NVIDIA GPUs detected; planning against the largest (${g.name}). Multi-GPU tensor-split is not modeled yet — treat the others as spare.`
          : undefined;
      return {
        vendor: "nvidia",
        name: g.name,
        vramTotalBytes: g.vramTotalBytes,
        vramFreeBytes: g.vramFreeBytes,
        bandwidthBytesPerSec: bw.bytesPerSec,
        bandwidthConfidence: bw.confidence,
        ...(note !== undefined ? { note } : {}),
      };
    }
  }

  // AMD on Linux — kernel sysfs (no subprocess), scanning all /sys/class/drm/card* entries.
  if (env.platform() === "linux") {
    const entries = await env.readdir("/sys/class/drm").catch(() => [] as string[]);
    const cards = entries
      .map((entry) => {
        const m = DRM_CARD_RE.exec(entry);
        return m?.[1] !== undefined ? { name: entry, index: Number(m[1]) } : undefined;
      })
      .filter((c): c is { name: string; index: number } => c !== undefined)
      .sort((a, b) => a.index - b.index);

    const amdGpus: Array<{ card: string; vramTotalBytes: number; vramFreeBytes: number }> = [];
    for (const card of cards) {
      const base = `/sys/class/drm/${card.name}/device`;
      const total = await env
        .readFile(`${base}/mem_info_vram_total`, "utf8")
        .then((s) => Number(s.trim()))
        .catch(() => NaN);
      if (Number.isFinite(total) && total > 0) {
        const used = await env
          .readFile(`${base}/mem_info_vram_used`, "utf8")
          .then((s) => Number(s.trim()))
          .catch(() => NaN);
        const free = Number.isFinite(used) && used >= 0 ? Math.max(0, total - used) : total;
        amdGpus.push({ card: card.name, vramTotalBytes: total, vramFreeBytes: free });
      }
    }

    const primary = pickPrimaryGpu(amdGpus);
    if (primary) {
      const note =
        amdGpus.length > 1
          ? `${amdGpus.length} AMD GPUs detected; planning against the largest (${primary.card}). Multi-GPU tensor-split is not modeled yet — treat the others as spare.`
          : undefined;
      return {
        vendor: "amd",
        name: "AMD GPU (sysfs)",
        vramTotalBytes: primary.vramTotalBytes,
        vramFreeBytes: primary.vramFreeBytes,
        bandwidthBytesPerSec: 200 * 1_000_000_000, // no AMD bandwidth table yet — err low so an unlisted card never over-predicts
        bandwidthConfidence: "unknown",
        ...(note !== undefined ? { note } : {}),
      };
    }
  }

  return { vendor: "none", name: "none (CPU-only)", vramTotalBytes: 0, vramFreeBytes: 0, bandwidthBytesPerSec: 0, bandwidthConfidence: "unknown" };
}

export async function probeRam(envOverride?: Partial<ProbeEnv>): Promise<RamInfo> {
  const env = resolveEnv(envOverride);
  const totalBytes = env.totalmem();
  let freeBytes = env.freemem(); // correct on Windows (ullAvailPhys); refined below on Linux/macOS
  const p = env.platform();

  if (p === "linux") {
    const parsed = parseMemInfo(await env.readFile("/proc/meminfo", "utf8").catch(() => ""));
    if (parsed.availableBytes !== undefined) freeBytes = parsed.availableBytes;
  } else if (p === "darwin") {
    const vm = await env.execFile("vm_stat", []);
    if (vm) {
      const parsed = parseVmStat(vm);
      if (parsed.availableBytes !== undefined) freeBytes = parsed.availableBytes;
    }
  }

  let bandwidthBytesPerSec = 0;
  let bandwidthConfidence: Confidence = "unknown";
  if (p === "win32") {
    const cached = await readWin32RamCache(env, totalBytes);
    if (cached !== undefined) {
      bandwidthBytesPerSec = cached;
      bandwidthConfidence = "estimated";
    } else {
      const csv = await env.execFile("powershell", [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        'Get-CimInstance Win32_PhysicalMemory | ForEach-Object { "$($_.ConfiguredClockSpeed),$($_.Speed),$($_.DataWidth)" }',
      ]);
      if (csv) {
        const { mtPerSec, dimmCount, dataWidthBits } = parseWin32Memory(csv);
        if (mtPerSec !== undefined) {
          const channels = Math.min(Math.max(dimmCount, 1), 2); // consumer boards are dual-channel
          bandwidthBytesPerSec = ramBandwidthBytesPerSec(mtPerSec, channels, dataWidthBits);
          bandwidthConfidence = "estimated";
          await writeWin32RamCache(env, totalBytes, bandwidthBytesPerSec);
        }
      }
    }
  }
  if (bandwidthBytesPerSec === 0) {
    bandwidthBytesPerSec = 64 * 1_000_000_000; // DDR5 dual-channel-ish fallback
    bandwidthConfidence = "unknown";
  }

  return { totalBytes, freeBytes, bandwidthBytesPerSec, bandwidthConfidence };
}

async function probeNvme(opts: ProbeOptions, env: ProbeEnv): Promise<{ bytesPerSec?: number; confidence: Confidence }> {
  if (!opts.measureDisk) return { confidence: "unknown" };

  let benchDir: string | undefined;
  let fh: ProbeFileHandle | undefined;
  try {
    benchDir = await env.mkdtemp(join(opts.diskBenchDir ?? env.tmpdir(), "bytefit-bench-"));
    const file = join(benchDir, "bench.bin");
    const flags = fsConstants.O_RDWR | fsConstants.O_CREAT | fsConstants.O_EXCL | (fsConstants.O_NOFOLLOW ?? 0);
    fh = await env.open(file, flags, 0o600);

    const sizeMiB = 64;
    const buf = Buffer.alloc(MiB);
    for (let i = 0; i < sizeMiB; i++) {
      await fh.write(buf, 0, MiB, i * MiB);
    }
    await fh.sync();

    const start = env.hrtimeNs();
    const rbuf = Buffer.alloc(MiB);
    let read = 0;
    for (let i = 0; i < sizeMiB; i++) {
      const { bytesRead } = await fh.read(rbuf, 0, MiB, i * MiB);
      read += bytesRead;
    }
    const seconds = Number(env.hrtimeNs() - start) / 1e9;
    if (!Number.isFinite(seconds) || seconds <= 0 || read <= 0) {
      return { confidence: "unknown" };
    }

    // SPEC §3.1: random expert-access reads run ~3–6× below sequential; discount the sequential read.
    // Critically, a portable Node read can't bypass the OS page cache (the 64 MiB we just wrote is still
    // resident), so the raw figure over-reads vs the device — cap it at a conservative effective-random
    // ceiling and label it "estimated", never "measured" (the disk-tier admission must not trust a
    // cache-served number as a measured fact).
    const effective = Math.min(
      read / seconds / NVME_RANDOM_ACCESS_DISCOUNT,
      NVME_EFFECTIVE_RANDOM_CEILING_BYTES_PER_SEC,
    );
    return { bytesPerSec: effective, confidence: "estimated" };
  } catch {
    return { confidence: "unknown" };
  } finally {
    if (fh !== undefined) {
      await fh.close().catch(() => {});
    }
    if (benchDir !== undefined) {
      await env.rm(benchDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}

/**
 * Probe the machine into a Hardware struct the core can plan against, plus confidence/notes.
 * Each sub-probe degrades gracefully (missing binary / unreadable path → conservative fallback).
 */
export async function probe(opts: ProbeOptions = {}): Promise<ProbeResult> {
  const env = resolveEnv(opts.env);
  const [gpu, ram, nvme] = await Promise.all([probeGpu(env), probeRam(env), probeNvme(opts, env)]);

  const notes: string[] = [];
  if (gpu.vendor === "none") notes.push("No GPU detected — CPU-only; weights run from RAM.");
  else if (gpu.bandwidthConfidence === "unknown") notes.push(`GPU '${gpu.name}' not in the bandwidth table — bandwidth (and so tok/s) is a conservative estimate.`);
  if (gpu.note) notes.push(gpu.note);
  if (ram.bandwidthConfidence !== "estimated") notes.push("RAM speed not detected — bandwidth is a rough estimate.");

  const hw: Hardware = {
    vramBytes: gpu.vramTotalBytes,
    vramFreeBytes: gpu.vramFreeBytes,
    vramBandwidthBytesPerSec: gpu.bandwidthBytesPerSec,
    ramBytes: ram.totalBytes,
    ramFreeBytes: ram.freeBytes,
    ramBandwidthBytesPerSec: ram.bandwidthBytesPerSec,
    ...(nvme.bytesPerSec !== undefined ? { nvmeReadBytesPerSec: nvme.bytesPerSec } : {}),
  };

  return { ...hw, gpu, ramConfidence: ram.bandwidthConfidence, nvmeConfidence: nvme.confidence, notes };
}
