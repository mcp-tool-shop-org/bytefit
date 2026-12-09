import type { ModelMeta, QuantBuild, KVCacheType } from "./types.js";
import { KV_BYTES_PER_ELEM } from "./constants.js";
import { bytesPerParam, buildWeightBytes } from "./quant.js";

function nonNegFinite(n: number): boolean {
  return Number.isFinite(n) && n >= 0;
}

/** KV-cache bytes consumed per token of context (K and V across all layers). */
export function kvBytesPerToken(model: ModelMeta, kvType: KVCacheType): number {
  if (!Object.hasOwn(KV_BYTES_PER_ELEM, kvType)) return 0;
  const { layers, kvHeads, headDim } = model.arch;
  if (!nonNegFinite(layers) || !nonNegFinite(kvHeads) || !nonNegFinite(headDim)) return 0;
  return 2 * layers * kvHeads * headDim * KV_BYTES_PER_ELEM[kvType];
}

export function kvBytesTotal(model: ModelMeta, kvType: KVCacheType, contextLength: number): number {
  if (!Object.hasOwn(KV_BYTES_PER_ELEM, kvType)) return 0;
  const { layers, kvHeads, headDim, slidingWindow, slidingWindowGlobalLayers } = model.arch;
  if (!nonNegFinite(layers) || !nonNegFinite(kvHeads) || !nonNegFinite(headDim) || !nonNegFinite(contextLength)) {
    return 0;
  }
  const perElemPerLayer = 2 * kvHeads * headDim * KV_BYTES_PER_ELEM[kvType];
  // Sliding-window archs (Gemma-class): only the GLOBAL layers cache the full context; the local layers
  // cap their KV at the window. Modeling every layer at full context over-estimates KV up to ~5x at long
  // context and falsely refuses a model that actually fits (research-grounding #37: Gemma 3, 5 local:1
  // global, window 1024 -> 27B at 32k = 16.0 GiB naive vs 3.1 GiB real).
  if (slidingWindow && Number.isFinite(slidingWindow) && slidingWindow > 0 && slidingWindowGlobalLayers !== undefined && Number.isFinite(slidingWindowGlobalLayers)) {
    const nGlobal = Math.min(layers, Math.max(0, slidingWindowGlobalLayers));
    const nLocal = layers - nGlobal;
    return perElemPerLayer * (nGlobal * contextLength + nLocal * Math.min(contextLength, slidingWindow));
  }
  return perElemPerLayer * layers * contextLength;
}

/**
 * Active weight bytes read per decoded token (= activated params * bytes/param).
 * Dense models read all params; MoE models read only the activated subset — this is why
 * MoE stretches hardware further than a dense model of the same total size.
 */
export function activeWeightBytesPerToken(model: ModelMeta, build: QuantBuild): number {
  const bpp = bytesPerParam(build.quant);
  const activated = model.activatedParams ?? model.totalParams;
  if (!Number.isFinite(bpp) || !nonNegFinite(activated)) return 0;
  return bpp * activated;
}

/**
 * Usable memory on a tier: honest free minus a fixed headroom (CUDA context / compute buffers / OS),
 * but never more than `usableFraction` of total (fragmentation / page-cache guardband). The min folds
 * the fixed-floor and percentage models into one — no stacked backoff, which silently over-refuses.
 */
export function usableBytes(
  freeBytes: number,
  totalBytes: number,
  fixedHeadroomBytes: number,
  usableFraction: number,
): number {
  if (
    !nonNegFinite(freeBytes) ||
    !nonNegFinite(totalBytes) ||
    !nonNegFinite(fixedHeadroomBytes) ||
    !nonNegFinite(usableFraction)
  ) {
    return 0;
  }
  const result = Math.max(0, Math.min(freeBytes - fixedHeadroomBytes, totalBytes * usableFraction));
  return Number.isFinite(result) ? result : 0;
}

export { buildWeightBytes };
