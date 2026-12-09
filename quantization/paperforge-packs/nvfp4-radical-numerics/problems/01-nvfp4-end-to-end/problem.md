---
id: 01-nvfp4-end-to-end
title: "NVFP4 end to end: from bits to a trained linear layer"
difficulty: boss
runtime: torch
timeout_s: 120
entrypoint: nvfp4_end_to_end
paper_refs: ["blog: NVFP4 Part 1 (every code block)", "paper Eq. 1–6, §4, App. B–E", "TransformerEngine quantization_nvfp4.py"]
---

## Context

This page follows the Radical Numerics post in order. Each step is one function or group of functions, and each later step uses the earlier ones. `nvfp4_end_to_end` at the top of the file runs the whole conversion by calling them in order:

0. The main function: one tensor through every step, then a whole model converted and trained.
1. Read any FP format from its bits. This is where 448 and 6 come from.
2. The other direction: cast FP32 into a format by hand (scale, round, saturate). FP8 with one per-tensor scale.
3. Two-level scaling: quantise, round to nearest even, encode as 4-bit codes, dequantise. Then the affine view: one scale and one zero point per block, with NVFP4 as the case z = 0.
4. The blockwise FP4 GEMM.
5. The random Hadamard transform.
6. Stochastic rounding.
7. The NVFP4 linear layer: Fprop, Dgrad and Wgrad, 2D weight blocks, selective precision.

The blog's code has a few bugs. The tests catch each one, and they are noted in the steps below.

---

## 0. The whole conversion

`nvfp4_end_to_end(seed=0, steps=200)` → dict. It seeds torch's global RNG too, because `nn.Linear` draws its init from it, so the same seed gives the same run. It only calls functions from steps 1–7:

1. `all_values(2, 1, "none")` and `max_normal(4, 3, "fn")`: the E2M1 grid and 448.
2. `quantize_fp8_e4m3(x)` and `dequantize_fp8`: plain FP8 with one scale per tensor, the baseline NVFP4 improves on.
3. `x` (32×64) → `blockwise_quantize_nvfp4` → `round_to_nearest_even` → `encode_fp4_codes` → `pack_fp4`. The result is 32×32 bytes, 32×4 E4M3 scales and one FP32 amax.
4. `unpack_fp4` → `cast_from_fp4` → `dequantize_fp4` gives `x_hat`.
5. `x_pos = x.clamp(min=0)` (one-sided, like a ReLU output) through `block_affine_fake_quant`, once symmetric (`x_pos_sym`, z = 0) and once asymmetric (`x_pos_asym`). The zero point lowers the error.
6. `quantize_nvfp4(w)` and `blockwise_quantized_gemm_ref` compute $y = x w^\top$ from the codes.
7. `apply_rht` and `rht_blocks`: $(xH)(wH)^\top = xw^\top$.
8. `stochastic_round` on a gradient of 0.1s gives 0 or 0.5, with mean 0.1.
9. `convert_to_nvfp4` turns a 4-Linear MLP into `["bf16", "nvfp4", "nvfp4", "bf16"]`. Training uses Adam; once `precision_at` says so, `set_precision(model, "bf16")` switches it over.

Returned keys: `e2m1, e4m3_max, x_fp8, x_scale_inv, x_fp8_hat, x, w, encode_scales, decode_scales, global_amax, codes, packed, x_hat, x_pos, x_pos_sym, x_pos_asym, y, y_exact, y_rotated, dy_sr, model, precisions, losses`.

## 1. FP formats from bits

$$v = (-1)^S\, 2^{E-\text{bias}}\,(1 + M/2^m)\ \ (E>0), \qquad v = (-1)^S\, 2^{1-\text{bias}}\, M/2^m\ \ (E=0), \qquad \text{bias} = 2^{e-1}-1$$

The formats differ in their special codes:
- **ieee** (fp32, fp16, bf16, E5M2): the all-ones exponent is Inf or NaN.
- **fn** (E4M3): the all-ones exponent is a normal binade, and only `S.1111.111` is NaN. So the max is $2^8 \cdot 1.75 = 448$.
- **none** (E2M1): every code is a number. The max is 6.

Functions:
- `decode(bits, e, m, special)` → float. `math.inf` / `math.nan` for specials.
- `all_values(e, m, special)` → float64 tensor; entry $i$ = `decode(i, …)`.
- `min_subnormal(e, m)`.
- `max_normal(e, m, special)`. Don't enumerate all codes.
- `binades(e, m, special)` $= \log_2(\text{max}/\text{min subnormal})$: fp32 277, bf16 261, fp16 40, E5M2 31.8, E4M3 17.8, E2M1 3.6.

## 2. FP32 → a format: scale, round, saturate

$$E = \max(\lfloor \log_2 |v| \rfloor,\ 1-\text{bias}), \qquad \text{step} = 2^{E-m}, \qquad q = \text{RNE}(|v|/\text{step})\cdot\text{step}$$

Floats are symmetric around 0, so there is **no zero point**: one scale and a sign bit are enough. (Step 3 shows what a zero point would add.) The step doubles in every binade, and the floor $1-\text{bias}$ keeps the subnormals on one even grid. Overflow depends on the format:
- **ieee** → ±Inf;
- **fn** → NaN (E4M3 has no Inf), or 448 with `saturate`. That is what `torch.to(float8_e4m3fn)` and the hardware's `satfinite` do;
- **none** (E2M1) → saturates to 6.

Functions:
- `encode(v, e, m, special, saturate=False)` → bits. The exact inverse of `decode`:
  - ties go to the even code;
  - rounding can carry into the next binade (1.97 → 2.0 in E4M3);
  - −0.0 keeps its sign; NaN → all-ones.
- `cast_to_e4m3(x)` → FP32 values on the E4M3 grid, vectorised and saturating:
  - `torch.frexp` gives the exponent, clamped at −6;
  - the step is $2^{E-3}$, the rounding is `torch.round`, and the result is clamped to 448;
  - NaN passes through.
  - It must match `torch.to(float8_e4m3fn)` exactly. **Every NVFP4 block scale goes through this cast** in step 3.
- `quantize_fp8_e4m3(x)` → `(q: float8_e4m3fn, scale_inv)`, with scale $= 448/\text{amax}$ so that the largest value lands on 448. Without it, small tensors underflow to 0.
- `dequantize_fp8(q, scale_inv)` $= q \cdot \text{scale\_inv}$.

## 3. Two-level scaling

$$S_{enc} = \frac{6\cdot 448}{\text{amax}(x)}, \quad s_b = \text{E4M3}\Big(\frac{\text{amax}_b}{6}\, S_{enc}\Big), \quad S_{enc,b} = \frac{1}{\text{fp32}(s_b)\, S_{dec}}, \quad q = \text{RNE}\big(\text{clamp}(x\, S_{enc,b}, \pm 6)\big), \quad \hat x = q\, s_b\, S_{dec}$$

Here $S_{dec} = 1/S_{enc}$.

Functions:
- `blockwise_quantize_nvfp4(x, tile_shape=(1, 16))` → `scaled_x` (M, N), `encode_scales`, `decode_scales` (`float8_e4m3fn`), `global_amax`.
  - Scales have one entry per tile: shape `(M/ty, N/tx)`.
  - The encode scale comes from the **rounded** E4M3 scale.
  - An all-zero x gives zeros. The blog's code reads `tile_y` but never uses it.
- `round_to_nearest_even(x)`: nearest E2M1 value. Ties go to the even code: 0.25→0, 0.75→1, 2.5→2, 5→4. The sign is kept, −0.0 included.
- `encode_fp4_codes(q)`: values → uint8 codes 0–15, with −0.0 → 8. The blog never writes this function.
- `pack_fp4(codes)`: two codes per byte, the first one in the low nibble. `unpack_fp4(packed)` undoes it.
- `dequantize_fp4(qx, decode_scales, global_amax, tile_shape)`.
- `nvfp4_fake_quant(x, tile_shape)`: quantise → RNE → dequantise.

M and N must be multiples of the tile. **Scale underflow:** a block whose amax is below about $2^{-9}/448 \approx 5\cdot10^{-6}$ of the tensor amax gets an E4M3 scale of 0. The whole block is then stored as zeros, with no NaN. The blog and TransformerEngine behave the same way.

**Blog example:** amax 15.011, block scale exactly 448, encode scale 0.3997. Then 3.2002 → 1.2791 → 1.5 → 3.7528.

**Lesson example:** amax 7.2 in a tensor whose amax is 20. The block scale 161.28 rounds to E4M3 **160**. The encode scale is 0.84, and −7.2 → −6.048 → clamped to −6.

### The affine view: scale and zero point

Integer quantisers (INT8, INT4) map a block onto the grid with a scale **and** a zero point:

$$q = \text{round}\Big(\frac{x}{s} + z\Big), \qquad \hat x = (q - z)\, s$$

The block's range $[x_{\min}, x_{\max}]$ is mapped onto the grid's range $[q_{\min}, q_{\max}] = [-6, 6]$:

| | scale $s$ | zero point $z$ |
|---|---|---|
| **symmetric** (NVFP4) | $\max(\lvert x_{\min}\rvert, \lvert x_{\max}\rvert) / q_{\max}$ | $0$ |
| **asymmetric** | $(x_{\max} - x_{\min}) / (q_{\max} - q_{\min})$ | $q_{\min} - x_{\min}/s$ |

NVFP4 is the symmetric row. Its $s$ is the block's decode scale $\text{amax}_b/6$, except that NVFP4 also rounds $s$ to E4M3 and splits it into two levels. The asymmetric row slides the grid so that $x_{\min}$ lands on $-6$ and $x_{\max}$ on $+6$. A one-sided block (a ReLU output, or values around +3) then uses all 15 FP4 values instead of half of them.

**Why NVFP4 has no zero point anyway:**
- The FP4 grid is dense near 0, and activations and weights are mostly centred, so z = 0 puts the dense part where the data is.
- With a zero point, the GEMM needs correction terms ($\sum_t (q^x_t - z^x)(q^w_t - z^w)$ expands into 4 sums).
- Here $z$ is a real number, not a grid value, so $x = 0$ is in general no longer exact. Integer formats round $z$ to an integer for exactly this reason.

Functions:
- `affine_params(x_min, x_max, q_min=-6, q_max=6, symmetric=True)` → `(s, z)` as float32 tensors. If $s = 0$ (a constant or all-zero block), use $s = 1$.
- `affine_quantize(x, s, z)`: add $z$ **before** rounding, clamp to ±6, then `round_to_nearest_even`. The result is on the E2M1 grid.
- `affine_dequantize(q, s, z)` $= (q - z)\,s$.
- `block_affine_fake_quant(x, symmetric=True, block=16)`: one $(s, z)$ per row block of 16, from the block's min and max; quantise and dequantise.

## 4. Blockwise GEMM

$$y_{ij} = \alpha \sum_k s^x_{i,k}\, s^w_{j,k} \sum_{t \in k} q^x_{it} q^w_{jt}, \qquad \alpha = \frac{\text{amax}_x\, \text{amax}_w}{(6\cdot 448)^2}$$

Functions:
- `FP4_VALUES`: the 16-entry table, indexed by code.
- `cast_from_fp4(codes, out_dtype)`.
- `quantize_nvfp4(x)` → `(codes, decode_scales, global_amax)`.
- `gemm(A, B, out_dtype)`.
- `blockwise_quantized_gemm_ref(qx, qw, sx, sw, amax_x, amax_w, out_dtype)`:
  - `qw` is (N, K), so the result is $y = x w^\top$.
  - Block scales are applied inside the K loop, α once at the end.
  - Assert that K is a multiple of 16.

The blog's GEMM can't take its own quantiser's output: it expects codes but gets values, and its scale shapes differ.

## 5. Random Hadamard transform

$$H_{2n} = \tfrac{1}{\sqrt2}\begin{bmatrix} H_n & H_n\\ H_n & -H_n\end{bmatrix}, \qquad H = \mathrm{diag}(s)\, H_{16}, \qquad (AH)(BH)^\top = AB^\top$$

Functions:
- `build_hadamard_matrix(n, dtype)`. Pass `dtype` into the recursion; the blog drops it.
- `get_wgrad_sign_vector(device, dtype)`: the fixed vector `WGRAD_SIGNS`.
- `apply_rht(n=16, dtype, randomize=True)` → the matrix.
- `rht_blocks(x, H)`: rotate every 16-wide block of the last dim.
- `compute_stats(t)` → `max`, `mean`, `max/mean`, `std`.
- `outlier_toy(n=64, seed=42)`. The blog's toy: max/mean 10.73 → 2.45, std 1.615 unchanged.

A measured caveat: on random data, a 16-point RHT does **not** lower reconstruction error or single-GEMM error. NVFP4's blocks of 16 already isolate local outliers. The paper's evidence for RHT on Wgrad is training loss at scale.

## 6. Stochastic rounding

$$P(\text{hi}) = \frac{v-\text{lo}}{\text{hi}-\text{lo}}, \qquad \mathbb E[\mathrm{SR}(v)] = v$$

Functions:
- `fp4_neighbours(a)` → `(lo, hi)`.
- `stochastic_round(x, generator)`:
  - Assert that the input is within ±6.
  - Draw with `torch.rand(x.shape, generator=generator)`.

The blog's version takes the two nearest values from a table that holds both +0 and −0, so 0.1 always becomes 0. The correct result is 0.5 with probability 0.2.

## 7. The NVFP4 linear layer

| GEMM | computes | blocks | rounding | RHT |
|---|---|---|---|---|
| Fprop | $y = xW^\top$ | x 1×16, W **16×16** | RNE | no |
| Dgrad | $\partial x = \partial y\, W$ | ∂y 1×16, the **same** Q(W) | SR on ∂y | no |
| Wgrad | $\partial W = \partial y^\top x$ | 1×16 along tokens | SR on ∂y, RNE on x | yes, both |

16×16 weight tiles make $Q(W)^\top = Q(W^\top)$, so forward and backward use the same weights.

Functions:
- `nvfp4_quant(x, tile_shape, rounding="rne"|"sr", generator)`: any other `rounding` is an error.
- The token count T must be a multiple of 16: Wgrad rotates and quantises along tokens.
- `fprop(x, w)` → `(y, wq)`.
- `dgrad(dy, wq, generator)`.
- `wgrad_operands(x, dy, generator)` → `(a, b)`: `a` is (N, T), `b` is (K, T).
- `wgrad(x, dy, generator)` = `a @ b.T`.
- `NVFP4LinearFn`:
  - forward saves `x` and `wq`;
  - backward runs `dgrad` first, then `wgrad`, both with `ctx.generator`.
- `NVFP4Linear(in, out, generator, bias=False, precision="nvfp4")`:
  - an FP32 `weight` of shape (out, in);
  - takes inputs of any leading shape;
  - with `precision="bf16"`, runs `(x.bf16 @ w.bf16ᵀ).float()`;
  - adds the bias after the matmul.
- `NVFP4Linear.from_linear(linear, generator, precision)`: copies the weight and bias.
- `layer_precisions(n_blocks, first_bf16=2, last_bf16=8)` and `precision_at(step, total, switch_at=0.82)`. In the paper's 12B run, 16% of the blocks stay BF16, and training switches to BF16 at 8.2T of 10T tokens.
- `convert_to_nvfp4(model, first_bf16, last_bf16, generator)`: replaces every `nn.Linear`, nested ones included, following `layer_precisions`.
- `set_precision(model, precision)`: the late switch for every layer.

## What the tests check

The 96 tests are grouped by step. Their names say what each one checks, for example:
- `test_e4m3_matches_torch_on_all_256_codes`
- `test_encode_e4m3_matches_torch_cast`
- `test_cast_to_e4m3_matches_torch`
- `test_blog_1x16_example_table`
- `test_encode_scale_comes_from_the_rounded_block_scale`
- `test_zero_point_wins_on_one_sided_and_shifted_blocks`
- `test_gemm_equals_the_dequantised_matmul`
- `test_rotation_cancels_inside_the_gemm`
- `test_near_zero_values_sometimes_round_up_to_half`
- `test_2d_quantisation_commutes_with_transpose`
- `test_dgrad_rounds_the_gradient_stochastically_and_reuses_the_forward_weight`
- `test_tiny_regression_trains`
- `test_convert_replaces_every_linear_following_layer_precisions`
- `test_end_to_end_model_is_converted_trained_and_switched_to_bf16`
