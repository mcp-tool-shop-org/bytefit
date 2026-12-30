import { test } from "node:test";
import assert from "node:assert/strict";
import { constants as fsConstants } from "node:fs";
import { mkdtemp, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  probe,
  probeGpu,
  probeRam,
  parseNvidiaSmiCsv,
  pickPrimaryGpu,
  parseMemInfo,
  parseVmStat,
  parseWin32Memory,
  ramBandwidthBytesPerSec,
  nvidiaBandwidth,
  appleBandwidth,
  GiB,
  type ProbeEnv,
  type ProbeFileHandle,
} from "../index.js";

const MIB = 1024 * 1024;

function stubEnv(overrides: Partial<ProbeEnv> = {}): Partial<ProbeEnv> {
  return {
    platform: () => "linux",
    totalmem: () => 64 * GiB,
    freemem: () => 32 * GiB,
    tmpdir: () => "/tmp",
    execFile: () => Promise.resolve(undefined),
    readFile: () => Promise.reject(new Error("ENOENT")),
    readdir: () => Promise.resolve([]),
    mkdtemp: (prefix) => Promise.resolve(`${prefix}abc123`),
    open: () => Promise.reject(new Error("not mocked")),
    rm: () => Promise.resolve(),
    hrtimeNs: () => 0n,
    ...overrides,
  };
}

test("parseNvidiaSmiCsv parses name + VRAM (MiB → bytes)", () => {
  const rows = parseNvidiaSmiCsv("NVIDIA GeForce RTX 5090, 32607, 29000\n");
  assert.equal(rows.length, 1);
  assert.equal(rows[0]?.name, "NVIDIA GeForce RTX 5090");
  assert.equal(rows[0]?.vramTotalBytes, 32607 * MIB);
  assert.equal(rows[0]?.vramFreeBytes, 29000 * MIB);
});

test("nvidiaBandwidth matches longest name substring", () => {
  assert.equal(nvidiaBandwidth("NVIDIA GeForce RTX 5090").bytesPerSec, 1792e9);
  assert.equal(nvidiaBandwidth("NVIDIA GeForce RTX 3060 Ti").bytesPerSec, 448e9); // beats "rtx 3060"
  assert.equal(nvidiaBandwidth("Some Unlisted GPU").confidence, "unknown");
});

test("appleBandwidth matches chip tier", () => {
  assert.equal(appleBandwidth("Apple M4 Max").bytesPerSec, 546e9);
  assert.equal(appleBandwidth("Apple M1 Pro").bytesPerSec, 200e9); // beats "m1"
  assert.equal(appleBandwidth("Apple M5 Max").bytesPerSec, 512e9);
});

test("parseMemInfo reads MemTotal/MemAvailable (kB → bytes)", () => {
  const r = parseMemInfo("MemTotal:       65802500 kB\nMemFree:         1200000 kB\nMemAvailable:   32000000 kB\n");
  assert.equal(r.totalBytes, 65802500 * 1024);
  assert.equal(r.availableBytes, 32000000 * 1024);
});

test("parseVmStat sums free + inactive pages and auto-detects page size from header", () => {
  const noHeader = "Mach Virtual Memory Statistics:\nPages free:                          100000.\nPages inactive:                       50000.\n";
  assert.equal(parseVmStat(noHeader, 16384).availableBytes, (100000 + 50000) * 16384);
  assert.equal(parseVmStat(noHeader).availableBytes, (100000 + 50000) * 4096);

  const intelHeader = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 1000.\nPages inactive: 500.\n";
  assert.equal(parseVmStat(intelHeader).availableBytes, 1500 * 4096);

  const appleSiliconHeader = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1000.\nPages inactive: 500.\n";
  assert.equal(parseVmStat(appleSiliconHeader).availableBytes, 1500 * 16384);
});

test("ramBandwidthBytesPerSec: DDR5-4800 dual-channel ≈ 76.8 GB/s", () => {
  assert.equal(ramBandwidthBytesPerSec(4800, 2, 64), 76.8e9);
});

test("parseWin32Memory takes the effective MT/s and counts DIMMs", () => {
  const r = parseWin32Memory("4800,5600,64\n4800,5600,64\n");
  assert.equal(r.mtPerSec, 4800);
  assert.equal(r.dimmCount, 2);
  assert.equal(r.dataWidthBits, 64);
});

test("parseNvidiaSmiCsv parses multiple GPUs", () => {
  const rows = parseNvidiaSmiCsv("NVIDIA GeForce RTX 4060, 8192, 8000\nNVIDIA GeForce RTX 5090, 32607, 29000\n");
  assert.equal(rows.length, 2);
});

test("pickPrimaryGpu picks the largest-VRAM GPU, not whichever is listed first", () => {
  const rows = parseNvidiaSmiCsv("NVIDIA GeForce RTX 4060, 8192, 8000\nNVIDIA GeForce RTX 5090, 32607, 29000\n");
  assert.equal(pickPrimaryGpu(rows)?.name, "NVIDIA GeForce RTX 5090");
});

test("parseNvidiaSmiCsv / pickPrimaryGpu degrade gracefully on empty or garbage output", () => {
  assert.equal(parseNvidiaSmiCsv("").length, 0);
  assert.equal(parseNvidiaSmiCsv("\n\n   \n").length, 0);
  assert.equal(parseNvidiaSmiCsv("garbage without commas").length, 0);
  assert.equal(pickPrimaryGpu(parseNvidiaSmiCsv("")), undefined);
});

test("unknown GPU bandwidth is a real conservative floor (<= the lowest listed card)", () => {
  const unknown = nvidiaBandwidth("Some Unlisted GPU 9000").bytesPerSec;
  for (const name of ["RTX 4060", "RTX 3060", "RTX 5090", "A100"]) {
    assert.ok(nvidiaBandwidth(name).bytesPerSec >= unknown, `${name} must be >= the unknown floor`);
  }
  assert.ok(unknown <= 272e9, "unknown floor must be <= the lowest listed card (rtx 4060 = 272 GB/s)");
});

test("disk benchmark is capped + labeled estimated, isolates in private mkdtemp dir, and resists predictable PID symlinks", async () => {
  const dir = await mkdtemp(join(tmpdir(), "bytefit-probe-sec-"));
  const victim = join(dir, "victim.txt");
  const predictable = join(dir, `bytefit-bench-${process.pid}.bin`);
  await writeFile(victim, "DO_NOT_OVERWRITE", "utf8");
  let symlinkCreated = false;
  try {
    await symlink(victim, predictable);
    symlinkCreated = true;
  } catch {
    // Windows without Developer Mode may disallow symlinks; place a regular file at the predictable name instead.
    await writeFile(predictable, "DO_NOT_DELETE", "utf8");
  }

  try {
    const r = await probe({ measureDisk: true, diskBenchDir: dir });
    assert.notEqual(r.nvmeConfidence, "measured");
    if (r.nvmeReadBytesPerSec !== undefined) {
      assert.ok(r.nvmeReadBytesPerSec <= 2e9, `nvme effective must be capped, got ${r.nvmeReadBytesPerSec}`);
    }

    // Neither the victim file nor the predictable PID filename/symlink may be clobbered or deleted.
    assert.equal(await readFile(victim, "utf8"), "DO_NOT_OVERWRITE");
    if (!symlinkCreated) {
      assert.equal(await readFile(predictable, "utf8"), "DO_NOT_DELETE");
    }

    // Private temporary directory must be cleaned up with zero leftovers.
    const entries = await readdir(dir);
    assert.equal(
      entries.filter((e) => e.startsWith("bytefit-bench-") && e !== `bytefit-bench-${process.pid}.bin`).length,
      0,
      `expected temp bench dir cleanup, remaining: ${JSON.stringify(entries)}`,
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("disk benchmark gracefully returns unknown when diskBenchDir is nonexistent/unwritable", async () => {
  const missingDir = join(tmpdir(), `bytefit-no-such-dir-${process.pid}-${Date.now()}`);
  const r = await probe({ measureDisk: true, diskBenchDir: missingDir });
  assert.equal(r.nvmeConfidence, "unknown");
  assert.equal(r.nvmeReadBytesPerSec, undefined);
});

test("ProbeEnv: multi-GPU NVIDIA, Apple Silicon unified memory, Intel macOS 4 KiB vm_stat, Linux AMD card1+, Windows RAM, and CPU-only", async () => {
  // 1. Multi-GPU NVIDIA picks largest card and surfaces advisory note.
  const multiNvidia = await probe({
    env: stubEnv({
      execFile: (cmd) =>
        Promise.resolve(
          cmd === "nvidia-smi"
            ? "NVIDIA GeForce RTX 4060, 8192, 7500\nNVIDIA GeForce RTX 5090, 32607, 30000\n"
            : undefined,
        ),
    }),
  });
  assert.equal(multiNvidia.gpu.vendor, "nvidia");
  assert.equal(multiNvidia.gpu.name, "NVIDIA GeForce RTX 5090");
  assert.ok(multiNvidia.notes.some((n) => n.includes("2 NVIDIA GPUs detected")));

  // 2. Apple Silicon unified memory + 16 KiB vm_stat.
  const appleMac = await probe({
    env: stubEnv({
      platform: () => "darwin",
      totalmem: () => 64 * GiB,
      freemem: () => 20 * GiB,
      execFile: (cmd) => {
        if (cmd === "sysctl") return Promise.resolve("Apple M4 Max\n");
        if (cmd === "vm_stat") {
          return Promise.resolve(
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 500000.\nPages inactive: 250000.\n",
          );
        }
        return Promise.resolve(undefined);
      },
    }),
  });
  assert.equal(appleMac.gpu.vendor, "apple");
  assert.equal(appleMac.gpu.name, "Apple M4 Max");
  assert.equal(appleMac.gpu.vramTotalBytes, Math.floor(64 * GiB * 0.75));
  assert.equal(appleMac.ramFreeBytes, 750_000 * 16384);

  // 3. Intel macOS 4 KiB vm_stat parsing.
  const intelRam = await probeRam(
    stubEnv({
      platform: () => "darwin",
      totalmem: () => 32 * GiB,
      freemem: () => 4 * GiB,
      execFile: (cmd) =>
        Promise.resolve(
          cmd === "vm_stat"
            ? "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 1000000.\nPages inactive: 500000.\n"
            : undefined,
        ),
    }),
  );
  assert.equal(intelRam.freeBytes, 1_500_000 * 4096);

  // 4. Linux AMD scanning card1 & card2 (card0 has no VRAM) picks largest and reads /proc/meminfo.
  const linuxAmd = await probe({
    env: stubEnv({
      platform: () => "linux",
      readdir: (p) =>
        Promise.resolve(p === "/sys/class/drm" ? ["card0", "card1", "card2", "renderD128", "version"] : []),
      readFile: (p) => {
        if (p === "/sys/class/drm/card1/device/mem_info_vram_total") return Promise.resolve(String(16 * GiB));
        if (p === "/sys/class/drm/card1/device/mem_info_vram_used") return Promise.resolve(String(2 * GiB));
        if (p === "/sys/class/drm/card2/device/mem_info_vram_total") return Promise.resolve(String(24 * GiB));
        if (p === "/proc/meminfo") return Promise.resolve("MemTotal: 67108864 kB\nMemAvailable: 50000000 kB\n");
        return Promise.reject(new Error("ENOENT"));
      },
    }),
  });
  assert.equal(linuxAmd.gpu.vendor, "amd");
  assert.equal(linuxAmd.gpu.vramTotalBytes, 24 * GiB);
  assert.equal(linuxAmd.gpu.vramFreeBytes, 24 * GiB); // missing mem_info_vram_used falls back to total
  assert.equal(linuxAmd.ramFreeBytes, 50_000_000 * 1024);
  assert.ok(linuxAmd.notes.some((n) => n.includes("2 AMD GPUs detected")));

  // 5. Windows PowerShell RAM speed parsing.
  const winRam = await probeRam(
    stubEnv({
      platform: () => "win32",
      execFile: (cmd) => Promise.resolve(cmd === "powershell" ? "5600,5600,64\n5600,5600,64\n" : undefined),
    }),
  );
  assert.equal(winRam.bandwidthConfidence, "estimated");
  assert.equal(winRam.bandwidthBytesPerSec, ramBandwidthBytesPerSec(5600, 2, 64));

  // 6. CPU-only fallback when no GPU found.
  const cpuOnly = await probe({ env: stubEnv() });
  assert.equal(cpuOnly.gpu.vendor, "none");
  assert.ok(cpuOnly.notes.some((n) => n.includes("CPU-only")));
  assert.equal((await probeGpu(stubEnv())).vendor, "none");
});

test("ProbeEnv: probeNvme uses single exclusive O_CREAT|O_EXCL handle, closes before rm on I/O errors, and guards seconds<=0 / read===0", async () => {
  const events: string[] = [];
  let openFlags = 0;
  let openMode = 0;
  let openCount = 0;
  let tick = 0n;

  const makeHandle = (mode: "ok" | "fail-write" | "fail-read" | "zero-read"): ProbeFileHandle => ({
    write: () => {
      if (mode === "fail-write") return Promise.reject(new Error("ENOSPC"));
      return Promise.resolve({ bytesWritten: MIB });
    },
    sync: () => Promise.resolve(),
    read: () => {
      if (mode === "fail-read") return Promise.reject(new Error("EIO"));
      return Promise.resolve({ bytesRead: mode === "zero-read" ? 0 : MIB });
    },
    close: () => {
      events.push("close");
      return Promise.resolve();
    },
  });

  // 1. Success path: single open with O_RDWR | O_CREAT | O_EXCL, mode 0o600, close before rm.
  const ok = await probe({
    measureDisk: true,
    env: stubEnv({
      open: (_p, flags, mode) => {
        openCount++;
        openFlags = flags;
        openMode = mode;
        return Promise.resolve(makeHandle("ok"));
      },
      rm: () => {
        events.push("rm");
        return Promise.resolve();
      },
      hrtimeNs: () => {
        tick += 50_000_000n; // 50ms elapsed
        return tick;
      },
    }),
  });
  assert.equal(openCount, 1, "must open scratch file once (no second reopen)");
  assert.equal(openFlags & fsConstants.O_RDWR, fsConstants.O_RDWR);
  assert.equal(openFlags & fsConstants.O_CREAT, fsConstants.O_CREAT);
  assert.equal(openFlags & fsConstants.O_EXCL, fsConstants.O_EXCL);
  assert.equal(openMode, 0o600);
  assert.deepEqual(events, ["close", "rm"]);
  assert.equal(ok.nvmeConfidence, "estimated");

  // 2. Write error: handle closed BEFORE rm, returns unknown.
  events.length = 0;
  const writeErr = await probe({
    measureDisk: true,
    env: stubEnv({
      open: () => Promise.resolve(makeHandle("fail-write")),
      rm: () => {
        events.push("rm");
        return Promise.resolve();
      },
    }),
  });
  assert.deepEqual(events, ["close", "rm"]);
  assert.equal(writeErr.nvmeConfidence, "unknown");

  // 3. Read error: handle closed BEFORE rm, returns unknown.
  events.length = 0;
  const readErr = await probe({
    measureDisk: true,
    env: stubEnv({
      open: () => Promise.resolve(makeHandle("fail-read")),
      rm: () => {
        events.push("rm");
        return Promise.resolve();
      },
    }),
  });
  assert.deepEqual(events, ["close", "rm"]);
  assert.equal(readErr.nvmeConfidence, "unknown");

  // 4. Zero elapsed time or zero bytes read returns unknown (never Infinity or 0).
  const zeroTime = await probe({
    measureDisk: true,
    env: stubEnv({
      open: () => Promise.resolve(makeHandle("ok")),
      hrtimeNs: () => 100n, // constant timestamp -> seconds === 0
    }),
  });
  assert.equal(zeroTime.nvmeConfidence, "unknown");
  assert.equal(zeroTime.nvmeReadBytesPerSec, undefined);

  const zeroRead = await probe({
    measureDisk: true,
    env: stubEnv({
      open: () => Promise.resolve(makeHandle("zero-read")),
      hrtimeNs: () => (tick += 50_000_000n),
    }),
  });
  assert.equal(zeroRead.nvmeConfidence, "unknown");
  assert.equal(zeroRead.nvmeReadBytesPerSec, undefined);

  // 5. mkdtemp failure never invokes rm.
  let rmCalled = false;
  const mkdtempFail = await probe({
    measureDisk: true,
    env: stubEnv({
      mkdtemp: () => Promise.reject(new Error("EACCES")),
      rm: () => {
        rmCalled = true;
        return Promise.resolve();
      },
    }),
  });
  assert.equal(rmCalled, false);
  assert.equal(mkdtempFail.nvmeConfidence, "unknown");
});
