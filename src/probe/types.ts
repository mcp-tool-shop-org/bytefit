import type { Hardware } from "../types.js";

export type Confidence = "measured" | "estimated" | "unknown";

export type GpuVendor = "nvidia" | "amd" | "apple" | "intel" | "none";

export interface GpuInfo {
  vendor: GpuVendor;
  name: string;
  vramTotalBytes: number;
  /** Honest free VRAM (raw nvidia-smi / sysfs). The usable backoff is applied later in usableBytes. */
  vramFreeBytes: number;
  bandwidthBytesPerSec: number;
  bandwidthConfidence: Confidence;
  /** Optional advisory (e.g. multi-GPU: which card was chosen). Surfaced in ProbeResult.notes. */
  note?: string;
}

export interface RamInfo {
  totalBytes: number;
  /** Usable free RAM (Linux MemAvailable / macOS free+inactive / Windows ullAvailPhys). */
  freeBytes: number;
  bandwidthBytesPerSec: number;
  bandwidthConfidence: Confidence;
}

/** A probed Hardware struct (directly usable by the core) plus provenance/confidence detail. */
export interface ProbeResult extends Hardware {
  gpu: GpuInfo;
  ramConfidence: Confidence;
  nvmeConfidence: Confidence;
  notes: string[];
}

/** Minimal FileHandle surface required by `probeNvme` (matches `node:fs/promises` `FileHandle`). */
export interface ProbeFileHandle {
  write(buffer: Buffer, offset?: number, length?: number, position?: number | null): Promise<{ bytesWritten: number }>;
  read(buffer: Buffer, offset?: number, length?: number, position?: number | null): Promise<{ bytesRead: number }>;
  sync(): Promise<void>;
  close(): Promise<void>;
}

/** Injectable OS/FS adapter for deterministic cross-platform probing and tests. */
export interface ProbeEnv {
  platform: () => NodeJS.Platform;
  totalmem: () => number;
  freemem: () => number;
  tmpdir: () => string;
  execFile: (cmd: string, args: string[]) => Promise<string | undefined>;
  readFile: (path: string, encoding: BufferEncoding) => Promise<string>;
  readdir: (path: string) => Promise<string[]>;
  mkdtemp: (prefix: string) => Promise<string>;
  open: (path: string, flags: number, mode: number) => Promise<ProbeFileHandle>;
  rm: (path: string, opts?: { recursive?: boolean; force?: boolean }) => Promise<void>;
  hrtimeNs: () => bigint;
  cacheDir?: () => string | undefined;
  mkdir?: (path: string, opts?: { recursive?: boolean; mode?: number }) => Promise<string | undefined>;
  rename?: (oldPath: string, newPath: string) => Promise<void>;
  now?: () => number;
}

export interface ProbeOptions {
  /** Measure NVMe read with a timed temp-file benchmark (writes ~64 MiB). Off by default. */
  measureDisk?: boolean;
  /** Scratch directory for the disk benchmark (defaults to os.tmpdir()). */
  diskBenchDir?: string;
  /** Optional OS/FS adapter override (for deterministic tests). */
  env?: Partial<ProbeEnv>;
}
