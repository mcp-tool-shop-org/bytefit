const MIB = 1024 * 1024;
const DEFAULT_MACOS_PAGE_SIZE = 4096;

/** Parse `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits` (MiB). */
export function parseNvidiaSmiCsv(
  csv: string,
): Array<{ name: string; vramTotalBytes: number; vramFreeBytes: number }> {
  const out: Array<{ name: string; vramTotalBytes: number; vramFreeBytes: number }> = [];
  for (const line of csv.split(/\r?\n/)) {
    const t = line.trim();
    if (!t) continue;
    const parts = t.split(",").map((s) => s.trim());
    if (parts.length < 3) continue;
    const name = parts[0] ?? "";
    const totalStr = parts[1] ?? "";
    const freeStr = parts[2] ?? "";
    if (!name || totalStr === "" || freeStr === "") continue;
    const total = Number(totalStr);
    const free = Number(freeStr);
    if (!Number.isFinite(total) || total < 0 || !Number.isFinite(free) || free < 0) continue;
    const vramTotalBytes = total * MIB;
    const vramFreeBytes = free * MIB;
    if (!Number.isFinite(vramTotalBytes) || !Number.isFinite(vramFreeBytes)) continue;
    out.push({ name, vramTotalBytes, vramFreeBytes });
  }
  return out;
}

/**
 * Pick the GPU bytefit will plan against: the largest by total VRAM. Beats taking `[0]` blindly,
 * which on a multi-GPU box (or an iGPU listed before the discrete card) plans against the wrong one.
 */
export function pickPrimaryGpu<T extends { vramTotalBytes: number }>(gpus: T[]): T | undefined {
  return gpus.slice().sort((a, b) => b.vramTotalBytes - a.vramTotalBytes)[0];
}

/** Parse Linux /proc/meminfo for MemTotal & MemAvailable (reported in kB) → bytes. */
export function parseMemInfo(text: string): { totalBytes?: number; availableBytes?: number } {
  const kb = (key: string): number | undefined => {
    const m = new RegExp(`^${key}:\\s+(\\d+)\\s*kB`, "m").exec(text);
    if (!m || m[1] === undefined) return undefined;
    const bytes = Number(m[1]) * 1024;
    return Number.isFinite(bytes) ? bytes : undefined;
  };
  const totalBytes = kb("MemTotal");
  const availableBytes = kb("MemAvailable");
  return {
    ...(totalBytes !== undefined ? { totalBytes } : {}),
    ...(availableBytes !== undefined ? { availableBytes } : {}),
  };
}

/**
 * Parse macOS `vm_stat`: usable ≈ (free + inactive) pages × page size.
 * When `pageSizeBytes` is omitted, reads `(page size of N bytes)` from the `vm_stat` header
 * (16384 on Apple Silicon, 4096 on Intel Macs), falling back to 4096 if absent.
 */
export function parseVmStat(text: string, pageSizeBytes?: number): { availableBytes?: number } {
  let effectivePageSize: number;
  if (pageSizeBytes !== undefined) {
    if (!Number.isFinite(pageSizeBytes) || pageSizeBytes <= 0) return {};
    effectivePageSize = pageSizeBytes;
  } else {
    const headerMatch = /page size of\s+(\d+)\s+bytes/i.exec(text);
    const parsedPageSize = headerMatch?.[1] !== undefined ? Number(headerMatch[1]) : NaN;
    effectivePageSize =
      Number.isFinite(parsedPageSize) && parsedPageSize > 0 ? parsedPageSize : DEFAULT_MACOS_PAGE_SIZE;
  }

  const pages = (key: string): number | undefined => {
    const m = new RegExp(`${key}:\\s+(\\d+)\\.`, "m").exec(text);
    if (!m || m[1] === undefined) return undefined;
    const val = Number(m[1]);
    return Number.isFinite(val) ? val : undefined;
  };
  const free = pages("Pages free");
  const inactive = pages("Pages inactive");
  if (free === undefined && inactive === undefined) return {};
  const availableBytes = ((free ?? 0) + (inactive ?? 0)) * effectivePageSize;
  return Number.isFinite(availableBytes) ? { availableBytes } : {};
}

/** RAM bandwidth from effective transfer rate (MT/s), channel count, and per-channel width (bits). */
export function ramBandwidthBytesPerSec(mtPerSec: number, channels: number, dataWidthBits = 64): number {
  if (
    !Number.isFinite(mtPerSec) || mtPerSec <= 0 ||
    !Number.isFinite(channels) || channels <= 0 ||
    !Number.isFinite(dataWidthBits) || dataWidthBits <= 0
  ) {
    return 0;
  }
  const bw = mtPerSec * (dataWidthBits / 8) * channels * 1_000_000;
  return Number.isFinite(bw) ? bw : 0;
}

/**
 * Parse our Win32_PhysicalMemory query CSV ("ConfiguredClockSpeed,Speed,DataWidth" per DIMM).
 * Win32 reports these already in MT/s (DDR5-4800 → 4800), so no doubling is applied.
 */
export function parseWin32Memory(csv: string): { mtPerSec?: number; dimmCount: number; dataWidthBits: number } {
  let mt = 0;
  let dimmCount = 0;
  let dataWidthBits = 64;
  for (const line of csv.split(/\r?\n/)) {
    const t = line.trim();
    if (!t) continue;
    const parts = t.split(",").map((s) => s.trim());
    const configured = Number(parts[0]);
    const speed = Number(parts[1]);
    const dw = Number(parts[2]);
    const eff = Number.isFinite(configured) && configured > 0 ? configured : speed;
    if (Number.isFinite(eff) && eff > 0) {
      mt = Math.max(mt, eff);
      dimmCount++;
    }
    if (Number.isFinite(dw) && dw > 0) dataWidthBits = dw;
  }
  return {
    ...(mt > 0 ? { mtPerSec: mt } : {}),
    dimmCount,
    dataWidthBits,
  };
}
