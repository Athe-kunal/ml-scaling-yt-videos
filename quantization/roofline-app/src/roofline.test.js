import { test } from 'node:test'
import assert from 'node:assert/strict'
import { GPUS, gemm, ridge, analyse, elemBytes } from './roofline.js'

const [H100, GB200] = GPUS
const close = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} vs ${b}`)

test('ridge points = peak / bandwidth', () => {
  close(ridge(H100, 'bf16'), 989.4 / 3.35)        // ≈ 295 FLOP/B
  close(ridge(H100, 'fp8'), 2 * ridge(H100, 'bf16'), 1e-3)
  assert.equal(ridge(H100, 'fp4'), null)          // Hopper has no FP4 tensor cores
  close(ridge(GB200, 'fp4'), 1250)
})

test('square GEMM intensity = n/3 for bf16 in and out', () => {
  const n = 4096
  close(gemm({ M: n, N: n, K: n }, 'bf16').intensity, n / 3)
})

test('decode (M=1): intensity ≈ 2 / bytes per weight', () => {
  const s = { M: 1, N: 8192, K: 8192 }
  close(gemm(s, 'bf16').intensity, 1, 1e-3)
  close(gemm(s, 'fp8').intensity, 2, 1e-3)
  close(gemm(s, 'fp4', { scales: false }).intensity, 4, 1e-3)
  close(elemBytes('fp4'), 0.5625)
})

test('memory-bound decode: FP8 halves the time but stays memory bound', () => {
  const s = { M: 8, N: 8192, K: 8192 }
  const b = analyse(H100, 'bf16', s), f = analyse(H100, 'fp8', s)
  assert.equal(b.bound, 'memory'); assert.equal(f.bound, 'memory')
  close(f.time / b.time, 0.5, 1e-2)
})

test('large GEMM is compute bound and its time tracks peak', () => {
  const s = { M: 8192, N: 8192, K: 8192 }
  const a = analyse(GB200, 'bf16', s)
  assert.equal(a.bound, 'compute')
  close(a.perf, 2500)
})
