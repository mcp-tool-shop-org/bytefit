import { test } from "node:test";
import assert from "node:assert/strict";
import { plan, emit, emitLlamaCpp, emitOllama, emitLmStudio } from "../index.js";
import { weak, omen, qwen14b, qwen30bA3b, deepseekR1 } from "./fixtures.js";

test("llama.cpp emit for a VRAM-fit loadout: -ngl + KV type + flash-attn, no fitter override", () => {
  const lo = plan({ hardware: omen, model: qwen14b, options: { useCase: "chat" } });
  const cmd = emitLlamaCpp(lo, { modelPath: "/m/qwen14b.gguf" });
  const line = cmd.args?.join(" ") ?? "";
  assert.ok(cmd.args?.includes("-ngl"));
  assert.ok(line.includes("-ctk q8_0") && line.includes("-ctv q8_0"));
  assert.ok(line.includes("-fa on"));
  assert.ok(!line.includes("--fit off")); // VRAM tier doesn't disable the fitter
  assert.ok(!cmd.args?.includes("-ot"));
  // Safe tokens stay unquoted in commandLine.
  assert.ok(cmd.commandLine?.startsWith("llama-server -m /m/qwen14b.gguf "));
});

test("llama.cpp emit for a partial MoE offload: fractional --n-cpu-moe + --fit off + --mlock", () => {
  const lo = plan({ hardware: weak, model: qwen30bA3b, options: { useCase: "chat" } });
  assert.equal(lo.verdict, "degraded");
  assert.equal(lo.placement?.tier, "vram+ram");
  const cmd = emitLlamaCpp(lo);
  const line = cmd.args?.join(" ") ?? "";
  assert.ok(/--n-cpu-moe \d+/.test(line), `expected --n-cpu-moe N, got: ${line}`);
  assert.ok(!line.includes("-ot"), "partial offload uses --n-cpu-moe, not a blanket -ot");
  // MoE keeps ALL layers (attention + shared) on GPU; only experts leave via --n-cpu-moe.
  assert.ok(/-ngl 999\b/.test(line), `MoE offload must emit -ngl 999 (all layers), got: ${line}`);
  assert.ok(line.includes("--fit off"));
  assert.ok(line.includes("--mlock"));
  // Default <path-to-...gguf> placeholder is single-quoted so < and > are never shell redirections.
  assert.ok(cmd.commandLine?.includes("'<path-to-qwen3-30b-a3b.gguf>'"));
});

test("llama.cpp emit for the streaming disk tier pins ALL experts with -ot and quotes the glob", () => {
  const lo = plan({ hardware: omen, model: deepseekR1, options: { experimentalDisk: true } });
  assert.equal(lo.placement?.tier, "disk");
  const cmd = emitLlamaCpp(lo);
  const line = cmd.args?.join(" ") ?? "";
  assert.ok(line.includes("-ot"), "every layer's experts leave the GPU on the disk tier");
  assert.ok(!line.includes("--n-cpu-moe"));
  assert.ok(cmd.commandLine?.includes("-ot '.ffn_.*_exps.*=CPU'"), `expected quoted -ot glob, got: ${cmd.commandLine}`);
});

test("ollama emit warns about inexpressible MoE expert placement", () => {
  const cmd = emitOllama(plan({ hardware: weak, model: qwen30bA3b, options: { useCase: "chat" } }));
  assert.equal(cmd.env?.["OLLAMA_FLASH_ATTENTION"], "1");
  assert.ok(cmd.warnings.some((w) => w.includes("can't pin MoE experts")));
});

test("lmstudio emit: --gpu max on a VRAM fit; warns it can't set KV type", () => {
  const cmd = emitLmStudio(plan({ hardware: omen, model: qwen14b, options: { useCase: "chat" } }));
  assert.ok(cmd.args?.includes("max"));
  assert.ok(cmd.warnings.some((w) => w.includes("KV-cache")));
  assert.ok(cmd.commandLine?.startsWith("lms load qwen2.5-14b --gpu max "));
});

test("emit on a refused loadout returns warnings and no args", () => {
  const lo = plan({ hardware: omen, model: deepseekR1, options: { useCase: "chat" } });
  assert.equal(lo.verdict, "refused");
  const cmd = emit(lo, "llama.cpp");
  assert.equal(cmd.args, undefined);
  assert.ok(cmd.warnings[0]?.startsWith("Refused"));
});

test("emitLlamaCpp and emitLmStudio POSIX-quote untrusted shell metacharacters while keeping raw args", () => {
  const payloads = [
    { raw: "model $(whoami).gguf", expected: "'model $(whoami).gguf'" },
    { raw: "o'reilly; rm -rf /", expected: "'o'\\''reilly; rm -rf /'" },
    { raw: "bad`id`|cat</etc/passwd>out", expected: "'bad`id`|cat</etc/passwd>out'" },
    { raw: "glob*.gguf?a&b", expected: "'glob*.gguf?a&b'" },
    { raw: "", expected: "''" },
  ];

  const baseLo = plan({ hardware: omen, model: qwen14b, options: { useCase: "chat" } });

  for (const { raw, expected } of payloads) {
    const llamaCmd = emitLlamaCpp(baseLo, { modelPath: raw, binary: "my llama'bin" });
    assert.equal(llamaCmd.args?.[1], raw, "llama.cpp raw args must stay unquoted");
    assert.ok(
      llamaCmd.commandLine?.startsWith(`'my llama'\\''bin' -m ${expected} `),
      `llama.cpp commandLine must safely quote binary and modelPath, got: ${llamaCmd.commandLine}`,
    );

    const lmCmd = emitLmStudio({ ...baseLo, modelId: raw });
    assert.equal(lmCmd.args?.[1], raw, "lmstudio raw args must stay unquoted");
    assert.ok(
      lmCmd.commandLine?.startsWith(`lms load ${expected} `),
      `lmstudio commandLine must safely quote modelId, got: ${lmCmd.commandLine}`,
    );
  }
});

test("emitLlamaCpp and emitLmStudio escape control characters and emit a warning", () => {
  const baseLo = plan({ hardware: omen, model: qwen14b, options: { useCase: "chat" } });
  const evilName = "evil\nrm -rf /\r\t\x00'\\";

  const llamaCmd = emitLlamaCpp(baseLo, { modelPath: evilName });
  assert.equal(llamaCmd.args?.[1], evilName, "raw args preserves original string");
  assert.ok(
    llamaCmd.commandLine !== undefined &&
      !llamaCmd.commandLine.includes("\n") &&
      !llamaCmd.commandLine.includes("\r") &&
      !llamaCmd.commandLine.includes("\0"),
    "commandLine must contain no raw control chars",
  );
  assert.ok(llamaCmd.commandLine.includes("$'evil\\nrm -rf /\\r\\t\\x00\\'\\\\'"), `got: ${llamaCmd.commandLine}`);
  assert.ok(llamaCmd.warnings.some((w) => w.includes("control characters")));

  const lmCmd = emitLmStudio({ ...baseLo, modelId: evilName });
  assert.equal(lmCmd.args?.[1], evilName);
  assert.ok(
    lmCmd.commandLine !== undefined &&
      !lmCmd.commandLine.includes("\n") &&
      !lmCmd.commandLine.includes("\r") &&
      !lmCmd.commandLine.includes("\0"),
  );
  assert.ok(lmCmd.warnings.some((w) => w.includes("control characters")));
});
