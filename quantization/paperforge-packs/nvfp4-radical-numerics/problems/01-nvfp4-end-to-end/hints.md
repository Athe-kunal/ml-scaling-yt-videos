Split the code into three fields with shifts and masks: sign is the top bit, then `e` exponent bits, then `m` mantissa bits. The bias is $2^{e-1}-1$.
---
Exponent field 0 is the subnormal binade: no implicit 1, and the exponent is $1-\text{bias}$ (not $-\text{bias}$), so it continues smoothly from the smallest normal.
---
Only IEEE formats reserve the all-ones exponent for Inf/NaN. E4M3 ("fn" = finite) uses it as a normal binade, and only `S.1111.111` is NaN, which is why its max is $2^8 \cdot 1.75 = 448$, not 240. E2M1 has no special codes at all.
---
`max_normal` is the largest finite code: exponent $2^e-2$ with full mantissa (ieee), exponent $2^e-1$ with mantissa $2^m-2$ (fn), or everything ones (none). Binades $= \log_2(\text{max normal}/\text{min subnormal})$.
---
Level 1 is one FP32 number for the whole tensor: $S_{enc} = 6 \cdot 448 / \text{amax}$. It maps the tensor's largest value onto the largest value an (E4M3 scale × E2M1 value) pair can hold.
---
Level 2: per block of 16, $\text{amax}_b / 6 \cdot S_{enc}$, clamped to 448 and cast with `.to(torch.float8_e4m3fn)`. That cast *rounds* (161.28 → 160).
---
The encode scale must come from the **rounded** E4M3 value: $S_{enc,b} = 1 / (\text{fp32}(s_b) \cdot S_{dec})$. If the scale rounded down, the block's largest value lands slightly above 6, hence the clamp.
---
RNE on a non-uniform grid: compute distances to the 8 magnitudes, keep the nearest; on a tie pick the one with an even index (even mantissa bit). `torch.copysign` keeps the sign, including −0.0. Codes: index into the magnitudes + 8 if `torch.signbit`.
---
Zero point: pick $s$ and $z$ so the two block ends hit the two grid ends: $x_{\min}/s + z = -6$ and $x_{\max}/s + z = 6$. Subtracting the two gives $s = (x_{\max}-x_{\min})/12$; putting $s$ back into the first gives $z = -6 - x_{\min}/s$. Symmetric is $z = 0$ with $s = \text{amax}/6$.
---
`affine_quantize` rounds $x/s + z$, not $x/s$: the shift happens before rounding, so $q$ stays on the E2M1 grid. Dequantise with $(q - z)\,s$, undoing the shift before the scale. In `block_affine_fake_quant`, take min/max over the last axis of `x.view(M, N // 16, 16)` with `keepdim=True` so $s$ and $z$ broadcast.
---
`codes` are indices: `FP4_VALUES[codes.long()]`. The GEMM never sees the scaled values, only codes plus scales.
---
For K block $k$, every output $(i, j)$ gets $s^x_{i,k}\, s^w_{j,k} \sum_{t \in k} q^x_{it} q^w_{jt}$. That's `torch.outer(sx[:, k], sw[:, k]) * (x_blk @ w_blk.T)`. Each block has different scales, so they must be applied before blocks are added together.
---
Both tensors were divided by their own $S_{dec} = \text{amax}/2688$, so multiply once at the end by $\alpha = \text{amax}_x \cdot \text{amax}_w / 2688^2$.
---
Sylvester: $H_{2n} = \frac{1}{\sqrt2}\begin{bmatrix} H_n & H_n \\ H_n & -H_n\end{bmatrix}$. Pass `dtype` down to the recursive call (the blog doesn't).
---
NVIDIA uses one fixed sign vector, not a fresh random draw. Both GEMM operands must be rotated by the **same** matrix, or $H H^\top \neq I$ and the product changes.
---
`rht_blocks`: reshape the last dim into (K/16, 16) blocks and multiply each block (as a row vector) by H: `x.reshape(*lead, K // 16, 16) @ H`. Then $(AH)(BH)^\top = A H H^\top B^\top = AB^\top$.
---
Work on magnitudes. `torch.searchsorted(FP4_POS, a, right=True) - 1` is the index of the largest grid value ≤ a. Clamp it so that `hi` exists at a = 6.
---
$P(\text{hi}) = (a - \text{lo}) / (\text{hi} - \text{lo})$. FP4 gaps are 0.5, 1 or 2, so the blog's $x - \lfloor x\rfloor$ is only right where the gap is 1.
---
Draw `u = torch.rand(x.shape, generator=generator)` and take `hi` where `u < p`. Then `torch.copysign` brings the sign back. Don't search a table that holds both +0 and −0 for "the two nearest": for |x| < 0.25 those are the two zeros, and 0.5 is never picked.
---
`x.view(M // ty, ty, N // tx, tx)` keeps the tiles as squares of W: element $(i, j)$ sits at `[i // ty, i % ty, j // tx, j % tx]`. The tile amax reduces dims (1, 3).
---
Broadcast the per-tile scales back with `scales[:, None, :, None]`. With `(1, 16)` this must give exactly the step 2 result.
---
Transposing W transposes its grid of 16×16 squares too: the same 256 numbers share one scale either way. That's why `Q(W)ᵀ == Q(Wᵀ)` holds bit for bit.
---
`nvfp4_quant` is `nvfp4_fake_quant` with a choice of rounding: the given `round_to_nearest_even` or `stochastic_round`. Everything else is "which tensor, which tiles, which rounding".
---
Fprop: `wq = nvfp4_quant(w, (16, 16))`, `y = nvfp4_quant(x) @ wq.T`, both RNE. Return `wq` so backward can reuse it: Dgrad is `nvfp4_quant(dy, rounding="sr") @ wq`, the **same** quantised W.
---
Wgrad $\partial W = \partial y^\top x$ reduces over tokens. Transpose both to put tokens last, rotate with `rht_blocks(·, apply_rht())`, quantise ∂yᵀ with SR and xᵀ with RNE (1×16 along tokens), then `a @ b.T`. H cancels because both sides use the same H.
---
In `backward`: `dx = dgrad(...)` first, then `dw = wgrad(...)`, both from `ctx.generator`, and return `None` for the generator. Selective precision: first 2 and last 8 of 62 blocks are BF16, and the late switch happens at 82% of steps (8.2T of 10T tokens).
---
`pack_fp4`: two codes per byte, the first in the low nibble: `(codes[..., 1::2] << 4) | codes[..., 0::2]`. `unpack_fp4` stacks `p & 0xF` and `p >> 4` on a new last dim and flattens it.
---
`convert_to_nvfp4`: collect `named_modules()` (not `named_children()`, or Linears inside blocks are missed), zip with `layer_precisions`, and `setattr` on `model.get_submodule(parent)`. `from_linear` must copy the weight and bias.
---
`NVFP4Linear.forward`: flatten to `(-1, in_features)`. The BF16 path is `(x.bfloat16() @ w.bfloat16().T).float()`. Add the bias after the matmul, then reshape back.
---
`nvfp4_end_to_end` only calls the functions below it, in step order. In the training loop, call `set_precision(model, "bf16")` once `precision_at(step, steps)` says `"bf16"`.
---
`encode`: `math.frexp(a)[1] - 1` is the exact ⌊log₂ a⌋ (no float trouble from `math.log2`). Clamp it at `1 - bias` so subnormals share the bottom binade's step. Python's `round` already breaks ties to even.
---
After rounding, recompute the exponent from the **rounded** value: 1.97 rounds to 2.0, which sits in the next binade. Below $2^{1-\text{bias}}$ write E = 0 and M = a / 2^(1−bias−m).
---
`cast_to_e4m3`: `E = (torch.frexp(a).exponent - 1).clamp(min=-6)`, `step = 2^(E-3)`, `torch.round(a / step) * step`, clamp at 448, then `copysign`. Keep NaN with `torch.where(torch.isnan(x), x, …)`.
---
`quantize_fp8_e4m3`: scale = 448 / amax (1 if amax is 0), cast `x * scale`, store as `float8_e4m3fn`, and return `1 / scale` as `scale_inv`.
