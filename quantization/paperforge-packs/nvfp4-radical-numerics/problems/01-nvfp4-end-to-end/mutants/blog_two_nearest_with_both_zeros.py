"""The blog's SR: two nearest of a table with +0 and -0, so |x| < 0.25 always rounds to 0."""
import math

import torch
from torch import nn


# ============================================================ 0. The whole conversion, step by step
def nvfp4_end_to_end(seed: int = 0, steps: int = 200) -> dict:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    x = torch.randn(32, 64, generator=g)
    w = torch.randn(48, 64, generator=g) / 8

    # 1. the two small formats NVFP4 is built from
    e2m1 = all_values(2, 1, "none")
    e4m3_max = max_normal(4, 3, "fn")

    # 2. FP32 -> FP8 E4M3 with one per-tensor scale
    x_fp8, x_scale_inv = quantize_fp8_e4m3(x)
    x_fp8_hat = dequantize_fp8(x_fp8, x_scale_inv)

    # 3. x -> NVFP4: scale, round, encode, pack
    scaled_x, encode_scales, decode_scales, global_amax = blockwise_quantize_nvfp4(x)
    qx = round_to_nearest_even(scaled_x)
    codes = encode_fp4_codes(qx)
    packed = pack_fp4(codes)

    # 4. NVFP4 -> x
    x_hat = dequantize_fp4(cast_from_fp4(unpack_fp4(packed)), decode_scales, global_amax)

    # 5. the affine view of one block: scale s and zero point z (NVFP4 is z = 0)
    x_pos = x.clamp(min=0)
    x_pos_sym = block_affine_fake_quant(x_pos, symmetric=True)
    x_pos_asym = block_affine_fake_quant(x_pos, symmetric=False)

    # 6. y = x wᵀ straight from the codes
    qw, sw, amax_w = quantize_nvfp4(w)
    y = blockwise_quantized_gemm_ref(codes, qw, decode_scales, sw, global_amax, amax_w)

    # 7. the Hadamard rotation cancels inside the GEMM
    H = apply_rht()
    y_rotated = rht_blocks(x, H) @ rht_blocks(w, H).T

    # 8. stochastic rounding keeps small gradients unbiased
    dy = torch.full((16, 64), 0.1)
    dy_sr = stochastic_round(dy, g)

    # 9. convert a model and train it with the NVFP4 recipe
    teacher = torch.randn(16, 64, generator=g) / 8
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                          nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16))
    model = convert_to_nvfp4(model, first_bf16=1, last_bf16=1, generator=g)
    precisions = [m.precision for m in model if isinstance(m, NVFP4Linear)]
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for step in range(steps):
        if precision_at(step, steps) == "bf16":
            set_precision(model, "bf16")
        xb = torch.randn(64, 64, generator=g)
        loss = ((model(xb) - xb @ teacher.T) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    return {
        "e2m1": e2m1, "e4m3_max": e4m3_max, "x_fp8": x_fp8, "x_scale_inv": x_scale_inv, "x_fp8_hat": x_fp8_hat,
        "x": x, "w": w, "encode_scales": encode_scales, "decode_scales": decode_scales,
        "global_amax": global_amax, "codes": codes, "packed": packed, "x_hat": x_hat,
        "x_pos": x_pos, "x_pos_sym": x_pos_sym, "x_pos_asym": x_pos_asym,
        "y": y, "y_exact": x @ w.T, "y_rotated": y_rotated,
        "dy_sr": dy_sr, "model": model, "precisions": precisions, "losses": losses,
    }


# ============================================================ 1. FP formats from bits
def decode(bits: int, e: int, m: int, special: str = "ieee") -> float:
    bias = 2 ** (e - 1) - 1
    s = (bits >> (e + m)) & 1
    E = (bits >> m) & (2 ** e - 1)
    M = bits & (2 ** m - 1)
    sign = -1.0 if s else 1.0

    top = E == 2 ** e - 1
    if special == "ieee" and top:
        return sign * math.inf if M == 0 else math.nan
    if special == "fn" and top and M == 2 ** m - 1:
        return math.nan

    if E == 0:
        return sign * 2.0 ** (1 - bias) * (M / 2 ** m)
    return sign * 2.0 ** (E - bias) * (1 + M / 2 ** m)


def all_values(e: int, m: int, special: str = "ieee") -> torch.Tensor:
    return torch.tensor([decode(b, e, m, special) for b in range(2 ** (1 + e + m))], dtype=torch.float64)


def min_subnormal(e: int, m: int) -> float:
    return decode(1, e, m)


def max_normal(e: int, m: int, special: str = "ieee") -> float:
    E_max = {"ieee": 2 ** e - 2, "fn": 2 ** e - 1, "none": 2 ** e - 1}[special]
    M_max = {"ieee": 2 ** m - 1, "fn": 2 ** m - 2, "none": 2 ** m - 1}[special]
    return decode((E_max << m) | M_max, e, m, special)


def binades(e: int, m: int, special: str = "ieee") -> float:
    return math.log2(max_normal(e, m, special) / min_subnormal(e, m))


# ============================================================ 2. FP32 -> a format: scale, round, saturate
def encode(v: float, e: int, m: int, special: str = "ieee", saturate: bool = False) -> int:
    bias = 2 ** (e - 1) - 1
    sign = (1 if math.copysign(1.0, v) < 0 else 0) << (e + m)
    if math.isnan(v):
        assert special != "none", "E2M1 has no NaN"
        return 2 ** (1 + e + m) - 1

    a = abs(v)
    if a != math.inf:
        E = max(math.frexp(a)[1] - 1, 1 - bias)
        step = 2.0 ** (E - m)
        a = round(a / step) * step

    if a > max_normal(e, m, special):
        if saturate or special == "none":
            a = max_normal(e, m, special)
        elif special == "ieee":
            return sign | ((2 ** e - 1) << m)
        else:
            return sign | (2 ** (e + m) - 1)

    if a < 2.0 ** (1 - bias):
        return sign | int(a / 2.0 ** (1 - bias - m))
    E = math.frexp(a)[1] - 1
    return sign | ((E + bias) << m) | int(a / 2.0 ** (E - m) - 2 ** m)


def cast_to_e4m3(x: torch.Tensor) -> torch.Tensor:
    a = x.abs().to(torch.float32)
    E = (torch.frexp(a).exponent - 1).clamp(min=-6)
    step = torch.exp2((E - 3).to(torch.float32))
    q = (torch.round(a / step) * step).clamp(max=448.0)
    return torch.where(torch.isnan(x), x, torch.copysign(q, x))


def quantize_fp8_e4m3(x: torch.Tensor):
    amax = x.abs().amax()
    scale = 448.0 / amax if amax > 0 else torch.tensor(1.0)
    return cast_to_e4m3(x * scale).to(torch.float8_e4m3fn), 1.0 / scale


def dequantize_fp8(q: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale_inv


# ============================================================ 3. Two-level scaling: quantise, round, encode, dequantise
FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = 448.0
FLOAT32_MAX = torch.tensor(torch.finfo(torch.float32).max)
NVFP4_BLOCKSIZE = 16
FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def blockwise_quantize_nvfp4(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE)):
    M, N = x.shape
    ty, tx = tile_shape
    assert M % ty == 0 and N % tx == 0
    x = x.to(torch.float32)

    global_amax = x.abs().amax()
    if global_amax > 0:
        global_encode_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / global_amax
    else:
        global_encode_scale = torch.tensor(1.0)
    global_encode_scale = torch.minimum(global_encode_scale, FLOAT32_MAX)
    global_decode_scale = 1.0 / global_encode_scale

    tiles = x.view(M // ty, ty, N // tx, tx)
    tile_amax = tiles.abs().amax(dim=(1, 3))
    decode_scales = tile_amax / FLOAT4_E2M1_MAX * global_encode_scale
    decode_scales = cast_to_e4m3(decode_scales).to(torch.float8_e4m3fn)

    encode_scales = 1.0 / (decode_scales.to(torch.float32) * global_decode_scale)
    encode_scales = torch.minimum(encode_scales, FLOAT32_MAX)

    scaled_x = tiles * encode_scales[:, None, :, None]
    scaled_x = scaled_x.clamp(-FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX).reshape(M, N)
    return scaled_x, encode_scales, decode_scales, global_amax


def round_to_nearest_even(x: torch.Tensor) -> torch.Tensor:
    d = (x.abs()[..., None] - FP4_POS).abs()
    nearest = d == d.amin(dim=-1, keepdim=True)
    odd = torch.arange(8) % 2
    idx = torch.where(nearest, odd, 2).argmin(dim=-1)
    return torch.copysign(FP4_POS[idx], x)


def encode_fp4_codes(q: torch.Tensor) -> torch.Tensor:
    idx = (q.abs()[..., None] == FP4_POS).to(torch.uint8).argmax(dim=-1)
    return (idx + 8 * torch.signbit(q).long()).to(torch.uint8)


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    assert codes.shape[-1] % 2 == 0
    return (codes[..., 1::2] << 4) | codes[..., 0::2]


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)


def dequantize_fp4(qx: torch.Tensor, decode_scales: torch.Tensor, global_amax: torch.Tensor,
                   tile_shape=(1, NVFP4_BLOCKSIZE)) -> torch.Tensor:
    M, N = qx.shape
    ty, tx = tile_shape
    global_decode_scale = global_amax / (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX)
    tile_scales = decode_scales.to(torch.float32) * global_decode_scale
    return (qx.view(M // ty, ty, N // tx, tx) * tile_scales[:, None, :, None]).reshape(M, N)


def nvfp4_fake_quant(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE)) -> torch.Tensor:
    scaled_x, _, decode_scales, global_amax = blockwise_quantize_nvfp4(x, tile_shape)
    return dequantize_fp4(round_to_nearest_even(scaled_x), decode_scales, global_amax, tile_shape)


# ---- the affine view: one scale s and one zero point z per block (NVFP4 is the case z = 0)
def affine_params(x_min, x_max, q_min: float = -FLOAT4_E2M1_MAX, q_max: float = FLOAT4_E2M1_MAX,
                  symmetric: bool = True):
    x_min = torch.as_tensor(x_min, dtype=torch.float32)
    x_max = torch.as_tensor(x_max, dtype=torch.float32)
    if symmetric:
        s = torch.maximum(x_min.abs(), x_max.abs()) / q_max
    else:
        s = (x_max - x_min) / (q_max - q_min)
    s = torch.where(s > 0, s, torch.ones_like(s))
    z = torch.zeros_like(s) if symmetric else q_min - x_min / s
    return s, z


def affine_quantize(x: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return round_to_nearest_even((x / s + z).clamp(-FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX))


def affine_dequantize(q: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return (q - z) * s


def block_affine_fake_quant(x: torch.Tensor, symmetric: bool = True, block: int = NVFP4_BLOCKSIZE) -> torch.Tensor:
    M, N = x.shape
    xb = x.to(torch.float32).view(M, N // block, block)
    s, z = affine_params(xb.amin(-1, keepdim=True), xb.amax(-1, keepdim=True), symmetric=symmetric)
    return affine_dequantize(affine_quantize(xb, s, z), s, z).view(M, N)


# ============================================================ 4. Blockwise FP4 GEMM
FP4_VALUES = torch.cat([FP4_POS, -FP4_POS])


def cast_from_fp4(codes: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return FP4_VALUES[codes.to(torch.long)].to(out_dtype)


def quantize_nvfp4(x: torch.Tensor):
    scaled_x, _, decode_scales, global_amax = blockwise_quantize_nvfp4(x)
    return encode_fp4_codes(round_to_nearest_even(scaled_x)), decode_scales, global_amax


def gemm(A: torch.Tensor, B: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return A.to(out_dtype) @ B.to(out_dtype)


def blockwise_quantized_gemm_ref(qx, qw, sx, sw, global_amax_x, global_amax_w,
                                 out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x = cast_from_fp4(qx)
    w = cast_from_fp4(qw)
    sx = sx.to(torch.float32)
    sw = sw.to(torch.float32)

    MAX_NORMS_SQ = (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX) ** 2
    alpha = global_amax_x * global_amax_w / MAX_NORMS_SQ

    M, K = x.shape
    N, K_w = w.shape
    assert K == K_w and K % NVFP4_BLOCKSIZE == 0

    y = torch.zeros(M, N, dtype=torch.float32)
    for k in range(K // NVFP4_BLOCKSIZE):
        ks = slice(k * NVFP4_BLOCKSIZE, (k + 1) * NVFP4_BLOCKSIZE)
        y += torch.outer(sx[:, k], sw[:, k]) * gemm(x[:, ks], w[:, ks].T)

    return (alpha * y).to(out_dtype)


# ============================================================ 5. Random Hadamard transform
WGRAD_SIGNS = [1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1]


def build_hadamard_matrix(n: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    assert n > 0 and (n & (n - 1)) == 0, "n must be a power of 2"
    if n == 1:
        return torch.ones(1, 1, dtype=dtype)
    h = build_hadamard_matrix(n // 2, dtype)
    return torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0) / 2 ** 0.5


def get_wgrad_sign_vector(device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(WGRAD_SIGNS, dtype=dtype, device=device)


def apply_rht(n: int = 16, dtype: torch.dtype = torch.float32, randomize: bool = True) -> torch.Tensor:
    H = build_hadamard_matrix(n, dtype)
    if randomize:
        assert n == len(WGRAD_SIGNS)
        H = torch.diag(get_wgrad_sign_vector(dtype=dtype)) @ H
    return H


def rht_blocks(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    n = H.shape[0]
    *lead, K = x.shape
    assert K % n == 0
    return (x.reshape(*lead, K // n, n) @ H).reshape(*lead, K)


def compute_stats(t: torch.Tensor) -> dict:
    a = t.abs()
    return {"max": a.max().item(), "mean": a.mean().item(), "max/mean": (a.max() / a.mean()).item(), "std": t.std().item()}


def outlier_toy(n: int = 64, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g) * 0.5
    x[7], x[23], x[51] = 8.0, -7.0, 6.0
    return x


# ============================================================ 6. Stochastic rounding
def fp4_neighbours(a: torch.Tensor):
    i = (torch.searchsorted(FP4_POS, a, right=True) - 1).clamp(max=6)
    return FP4_POS[i], FP4_POS[i + 1]


def stochastic_round(x: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    assert x.abs().max() <= 6.0, "scale and clamp to the FP4 range first"
    vals = torch.cat([FP4_POS, -FP4_POS])
    dist = (x.reshape(-1, 1) - vals[None]).abs()
    nearest_dist, nearest_idx = dist.topk(k=2, dim=-1, largest=False)
    nb = vals[nearest_idx]
    den = (nb[:, 1] - nb[:, 0]).abs()[:, None]
    den = torch.where(den == 0, torch.ones_like(den), den)
    prob = (1 - nearest_dist / den).abs()
    pick = torch.multinomial(prob + 1e-12, 1, generator=generator)
    return vals[nearest_idx.gather(1, pick)].reshape(x.shape)


# ============================================================ 7. The NVFP4 linear layer: Fprop, Dgrad, Wgrad
def nvfp4_quant(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE), rounding: str = "rne",
                generator: torch.Generator = None) -> torch.Tensor:
    assert rounding in ("rne", "sr")
    scaled_x, _, decode_scales, global_amax = blockwise_quantize_nvfp4(x, tile_shape)
    q = round_to_nearest_even(scaled_x) if rounding == "rne" else stochastic_round(scaled_x, generator)
    return dequantize_fp4(q, decode_scales, global_amax, tile_shape)


def fprop(x: torch.Tensor, w: torch.Tensor):
    wq = nvfp4_quant(w, (16, 16))
    return nvfp4_quant(x) @ wq.T, wq


def dgrad(dy: torch.Tensor, wq: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    return nvfp4_quant(dy, rounding="sr", generator=generator) @ wq


def wgrad_operands(x: torch.Tensor, dy: torch.Tensor, generator: torch.Generator = None):
    H = apply_rht()
    a = nvfp4_quant(rht_blocks(dy.T.contiguous(), H), rounding="sr", generator=generator)
    b = nvfp4_quant(rht_blocks(x.T.contiguous(), H))
    return a, b


def wgrad(x: torch.Tensor, dy: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    a, b = wgrad_operands(x, dy, generator)
    return a @ b.T


class NVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, generator):
        y, wq = fprop(x, w)
        ctx.save_for_backward(x, wq)
        ctx.generator = generator
        return y

    @staticmethod
    def backward(ctx, dy):
        x, wq = ctx.saved_tensors
        dx = dgrad(dy, wq, ctx.generator)
        dw = wgrad(x, dy, ctx.generator)
        return dx, dw, None


class NVFP4Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, generator: torch.Generator = None,
                 bias: bool = False, precision: str = "nvfp4"):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.generator = generator
        self.precision = precision

    @classmethod
    def from_linear(cls, linear: nn.Linear, generator: torch.Generator = None, precision: str = "nvfp4"):
        layer = cls(linear.in_features, linear.out_features, generator, linear.bias is not None, precision)
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, self.in_features)
        if self.precision == "bf16":
            y = (x2.bfloat16() @ self.weight.bfloat16().T).float()
        else:
            y = NVFP4LinearFn.apply(x2, self.weight, self.generator)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


def layer_precisions(n_blocks: int, first_bf16: int = 2, last_bf16: int = 8) -> list:
    return ["bf16" if i < first_bf16 or i >= n_blocks - last_bf16 else "nvfp4" for i in range(n_blocks)]


def precision_at(step: int, total_steps: int, switch_at: float = 0.82) -> str:
    return "nvfp4" if step < switch_at * total_steps else "bf16"


def convert_to_nvfp4(model: nn.Module, first_bf16: int = 2, last_bf16: int = 8,
                     generator: torch.Generator = None) -> nn.Module:
    linears = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    for (name, linear), p in zip(linears, layer_precisions(len(linears), first_bf16, last_bf16)):
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, NVFP4Linear.from_linear(linear, generator, p))
    return model


def set_precision(model: nn.Module, precision: str) -> None:
    for m in model.modules():
        if isinstance(m, NVFP4Linear):
            m.precision = precision

if __name__ == "__main__":
    r = nvfp4_end_to_end()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print("E2M1 values", r["e2m1"][:8].tolist(), "· E4M3 max", r["e4m3_max"])
    print("x", tuple(r["x"].shape), r["x"].dtype, "->", tuple(r["packed"].shape), r["packed"].dtype,
          "+", tuple(r["decode_scales"].shape), r["decode_scales"].dtype, "+ amax", round(r["global_amax"].item(), 3))
    print("x_hat rel err", rel(r["x_hat"], r["x"]))
    print("GEMM rel err", rel(r["y"], r["y_exact"]), "· rotated GEMM rel err", rel(r["y_rotated"], r["y_exact"]))
    print("SR mean of 0.1:", r["dy_sr"].mean().item())
    print("layers", r["precisions"], "· loss", round(r["losses"][0], 4), "->", round(r["losses"][-1], 4))
