---
id: 02-transformer-engine-linear
title: "NVFP4 the TransformerEngine way: recipe, quantizer, NVFP4Tensor, _Linear"
difficulty: boss
runtime: torch
timeout_s: 120
entrypoint: te_linear_end_to_end
paper_refs: ["blog Part 2: NVFP4 Recipe", "blog Part 2: NVFP4 Modules and Tensor Management", "blog Part 2: NVFP4 Computation Flow (FProp, DGrad, WGrad)", "TransformerEngine: recipe NVFP4BlockScaling, nvfp4_tensor.py, module/linear.py"]
---

## Context

Page 01 built the math of NVFP4. This page rebuilds the same linear layer the way TransformerEngine (TE) organises it. The kernel deep dive is left out. Every GEMM here runs on the **stored** data: packed uint8 codes, E4M3 `scale_inv` and FP32 amax. There are no dequantised values.

`te_linear_end_to_end` at the top runs the whole flow. The bottom of the file is **given**, already written. It holds page 01's functions (quantise, RNE, SR, encode, pack, the blockwise GEMM, the Hadamard matrix) and three small helpers that join them up:
- `quantize_blocks(x, tile_shape, rounding, generator)` → `(packed, scale_inv, amax)`. With 16×16 tiles each scale is written on all 16 of its rows, so `scale_inv` is always (rows, K/16).
- `dequantize_blocks(data, scale_inv, amax)`.
- `nvfp4_gemm(a, b)`: $a\,b^\top$ from two `(data, scale_inv, amax)` triples, both packed along K. This is the TN layout cuBLASLt's block-scaled GEMM uses.

You only write what TransformerEngine adds on top of them.

Shapes: $x$ is (M, K) with M tokens, $W$ is (N, K), $\partial y$ is (M, N). Two FP4 codes share each byte.

---

## 0. The whole flow

`te_linear_end_to_end(seed=0, steps=150)` → dict with keys `recipe, x, w, dy, qx, qw, y, out, saved, dx, dw, layer, losses`. It does five things:

1. `NVFP4BlockScaling()`.
2. Quantise x with the input settings and W with the weight settings, keeping both layouts.
3. `y = nvfp4_gemm(qx.rowwise(), qw.rowwise())`.
4. `linear_forward`, then `linear_backward`.
5. Train `Linear(64, 16)` with Adam inside `with autocast(recipe=recipe)`.

## 1. The recipe

One `QParams(random_hadamard_transform, stochastic_rounding, fp4_2d_quantization)` per tensor role:

| role | field | RHT | SR | 2D |
|---|---|---|---|---|
| x | `fp4_quant_fwd_inp` | yes (used only for the columnwise copy) | no | no |
| W | `fp4_quant_fwd_weight` | no | no | **yes** |
| ∂y | `fp4_quant_bwd_grad` | yes (columnwise) | **yes** | no |

`NVFP4BlockScaling(disable_rht, disable_stochastic_rounding, disable_2d_quantization)` builds the three QParams in `__post_init__`.

## 2. NVFP4Tensor: two copies of one tensor

- **Rowwise** = the tensor as it is, (M, K) → data (M, K/2), `scale_inv` (M, K/16), `amax_rowwise`.
- **Columnwise** = the transpose, stored row-major: (K, M) → data (K, M/2), `scale_inv` (K, M/16), `amax_columnwise`. If the role has RHT, the transpose is rotated **before** amax and quantisation, in blocks of 16 along M.

`NVFP4Tensor`:
  - `rowwise()` and `columnwise()` → `(data, scale_inv, amax)`;
  - `update_usage(rowwise_usage, columnwise_usage)` drops the data, scales and amax of the copy you no longer need;
  - `dequantize()` reads the rowwise copy, or else undoes the rotation of the columnwise copy with $H^\top$ and transposes it back.

**Why two copies?** The GEMM reduces along the packed dimension, and every operand is reduced along a different axis:

| GEMM | computes | A | B |
|---|---|---|---|
| Fprop | $y = xW^\top$ | x rowwise | W rowwise |
| Dgrad | $\partial x = \partial y\,W$ | ∂y rowwise | W **columnwise** |
| Wgrad | $\partial W = \partial y^\top x$ | ∂y **columnwise** | x **columnwise** |

## 3. NVFP4Quantizer

`NVFP4Quantizer(qparams, rowwise=True, columnwise=True, generator)(x)` → `NVFP4Tensor`:
- 2D → tiles of (16, 16), else (1, 16). SR → `stochastic_round`, else RNE.
- The rowwise copy first, then the columnwise copy, from the same generator. That order fixes which random numbers each copy gets.
- With 16×16 tiles, the two copies of W are exact transposes: $Q(W)^\top = Q(W^\top)$. With 1×16 they are not.

## 4. Forward, backward, and what is cached

- `linear_forward(inp, weight, recipe, generator, needs_dgrad, needs_wgrad)` → `(out, (qx, qw))`:
  - x gets a columnwise copy only if Wgrad will run; W gets one only if Dgrad will run;
  - after Fprop, drop both rowwise copies. Backward only reads the columnwise ones.
- `linear_backward(grad_output, saved, recipe, generator, needs_dgrad, needs_wgrad)` → `(dgrad, wgrad)`:
  - quantise ∂y (rowwise for Dgrad, columnwise for Wgrad);
  - Dgrad = ∂y rowwise × the **saved** W columnwise;
  - Wgrad = ∂y columnwise × x columnwise. Both sides are rotated by the same H, so the rotation cancels.
  - Return `None` for a GEMM that isn't needed.
- `_Linear(torch.autograd.Function)`:
  - forward reads `ctx.needs_input_grad` for x and W;
  - backward returns `(dgrad, wgrad, None, None)`.

TE's module `Linear` keeps W's rowwise copy, which matters with gradient accumulation; the functional API drops it, as here.

## 5. autocast and Linear

- `autocast(enabled=True, recipe=None)`: a context manager that sets the recipe for the block and restores the previous state afterwards. Its default recipe is `NVFP4BlockScaling()`.
- `Linear(in, out, bias=False, generator)`: weight $\sim \mathcal N(0, 1/\text{in})$ drawn from `generator`, zero bias;
  - takes inputs of any leading shape;
  - runs `_Linear` under autocast and a plain FP32 matmul outside it;
  - adds the bias afterwards.
