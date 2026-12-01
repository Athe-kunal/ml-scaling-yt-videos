// Roofline model for one GEMM  C[M×N] = A[M×K] · B[K×N]  on one GPU.
// Peaks are dense (no 2:4 sparsity) spec-sheet numbers, in TFLOP/s; bandwidth in TB/s.
//   H100 SXM: NVIDIA H100 datasheet.  GB200: one Blackwell GPU = NVIDIA GB200 NVL72 totals ÷ 72.

export const PRECISIONS = [
  { id: 'tf32', label: 'TF32', bytes: 4 },     // fp32 storage, tensor-core math
  { id: 'bf16', label: 'BF16', bytes: 2 },
  { id: 'fp8', label: 'FP8', bytes: 1 },
  { id: 'fp4', label: 'FP4', bytes: 0.5 },
]

export const GPUS = [
  { id: 'h100', label: 'H100 SXM', bw: 3.35, peak: { tf32: 494.7, bf16: 989.4, fp8: 1978.9, fp4: null } },
  { id: 'gb200', label: 'GB200 (per GPU)', bw: 8.0, peak: { tf32: 1250, bf16: 2500, fp8: 5000, fp4: 10000 } },
]

// NVFP4 stores one FP8 scale per block of 16 values: +1 byte / 16 elements
export const NVFP4_SCALE = 1 / 16

export function elemBytes(prec, { scales = true } = {}) {
  const p = PRECISIONS.find((x) => x.id === prec)
  return p.bytes + (prec === 'fp4' && scales ? NVFP4_SCALE : 0)
}

/** FLOPs, bytes moved (A and B read once, C written once) and arithmetic intensity. */
export function gemm({ M, N, K }, prec, { outBytes = 2, scales = true } = {}) {
  const b = elemBytes(prec, { scales })
  const flops = 2 * M * N * K
  const bytes = b * (M * K + K * N) + outBytes * M * N
  return { flops, bytes, intensity: flops / bytes }
}

/** Ridge point: the intensity (FLOP/byte) where the memory roof meets the compute roof. */
export function ridge(gpu, prec) {
  const peak = gpu.peak[prec]
  return peak == null ? null : peak / gpu.bw    // TFLOP/s ÷ TB/s = FLOP/byte
}

/** Attainable TFLOP/s at intensity I: min(peak, bandwidth × I). */
export function attainable(gpu, prec, I) {
  const peak = gpu.peak[prec]
  return peak == null ? null : Math.min(peak, gpu.bw * I)
}

/** Everything the page shows for one (gpu, precision, shape). */
export function analyse(gpu, prec, shape, opts) {
  const g = gemm(shape, prec, opts)
  const peak = gpu.peak[prec]
  if (peak == null) return { ...g, supported: false }
  const tMem = g.bytes / (gpu.bw * 1e12)
  const tCompute = g.flops / (peak * 1e12)
  return {
    ...g,
    supported: true,
    ridge: ridge(gpu, prec),
    perf: attainable(gpu, prec, g.intensity),
    bound: g.intensity < ridge(gpu, prec) ? 'memory' : 'compute',
    tMem,
    tCompute,
    time: Math.max(tMem, tCompute),
  }
}
