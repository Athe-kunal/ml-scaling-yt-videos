# NVFP4, end to end: the Radical Numerics code on one page

Source: [NVFP4 Part 1](https://www.radicalnumerics.ai/blog/nvfp4-part1) (Radical Numerics, Jan 2026), checked against
NVIDIA's paper [arXiv 2509.25149](https://arxiv.org/abs/2509.25149) and TransformerEngine's `quantization_nvfp4.py`.

## The method in 5 lines

1. FP4 (E2M1) has only 15 distinct values (±0, ±0.5 … ±6), so each value needs a scale.
2. NVFP4 uses two levels of scale: one FP32 scale per tensor maps the largest value onto 6·448, and one E4M3 scale per block of 16.
3. The GEMM multiplies FP4 × FP4 in FP32. It applies both block scales inside the K loop and the tensor scale α once at the end.
4. Training adds three fixes:
   - a 16×16 random Hadamard transform on the Wgrad inputs;
   - stochastic rounding on gradients;
   - 16×16 blocks for weights, so forward and backward see the same quantised W.
5. Sensitive layers stay in BF16 and the master weights stay in FP32.

## One problem, six steps

`01-nvfp4-end-to-end` follows the post in order, one function per concept, nothing merged. The main function `nvfp4_end_to_end` comes first. It calls everything below it in order, so the walkthrough starts there and steps into each function.

| Step | Functions | Blog |
|---|---|---|
| 0. Main | `nvfp4_end_to_end` | the whole post |
| 1. FP formats from bits | `decode`, `all_values`, `min_subnormal`, `max_normal`, `binades` | blocks 1–4 |
| 2. Two-level scaling | `blockwise_quantize_nvfp4`, `round_to_nearest_even`, `encode_fp4_codes`, `pack_fp4`, `unpack_fp4`, `dequantize_fp4`, `nvfp4_fake_quant` | blocks 5–7, 2D blocks |
| 3. Blockwise GEMM | `FP4_VALUES`, `cast_from_fp4`, `quantize_nvfp4`, `gemm`, `blockwise_quantized_gemm_ref` | block 8 |
| 4. Random Hadamard transform | `build_hadamard_matrix`, `get_wgrad_sign_vector`, `apply_rht`, `rht_blocks`, `compute_stats`, `outlier_toy` | blocks 9–11 |
| 5. Stochastic rounding | `fp4_neighbours`, `stochastic_round` | block 12 |
| 6. NVFP4 linear layer | `nvfp4_quant`, `fprop`, `dgrad`, `wgrad_operands`, `wgrad`, `NVFP4LinearFn`, `NVFP4Linear` (+`from_linear`), `layer_precisions`, `precision_at`, `convert_to_nvfp4`, `set_precision` | Recipe Summary, Selective Precision |

## Tests and mutants

- 74 tests, grouped by step. They reproduce the blog's own numbers:
  - the 1×16 table (amax 15.011, encode scale 0.3997);
  - the RHT toy (max/mean 10.73 → 2.45, std 1.615).
- The lesson example: 161.28 → E4M3 160, encode scale 0.84, −7.2 clamped to −6.
- 45 mutants, each a realistic mistake, all caught. Four are the blog's own bugs:
  - SR picks two zeros for |x| < 0.25;
  - the GEMM is fed values instead of codes;
  - `tile_y` is ignored;
  - `dtype` is dropped in the Hadamard recursion.

## Measured caveat (for the video)

On random data, a 16-point RHT does not lower NVFP4's reconstruction error or a single GEMM's error:
- Gaussian: ties;
- Student-t, Laplace, sparse spikes: worse.

The paper's support for RHT on Wgrad comes from training-loss ablations at scale.

## Run

`make nvfp4-drills` (PaperForge, port 5175) · `make nvfp4-drills-validate`
