"""Measures amax and quantises before rotating, then rotates the stored values."""
import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn


# ============================================================ 0. One TransformerEngine-style Linear, step by step
def te_linear_end_to_end(seed: int = 0, steps: int = 150) -> dict:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(32, 64, generator=g)
    w = torch.randn(48, 64, generator=g) / 8
    dy = torch.randn(32, 48, generator=g) / 100

    # 1. the recipe: which tensor gets RHT, SR, 2D blocks
    recipe = NVFP4BlockScaling()

    # 2. quantise x and W once, keeping both layouts
    qx = NVFP4Quantizer(recipe.fp4_quant_fwd_inp, generator=g)(x)
    qw = NVFP4Quantizer(recipe.fp4_quant_fwd_weight, generator=g)(w)

    # 3. Fprop from the two rowwise copies
    y = nvfp4_gemm(qx.rowwise(), qw.rowwise())

    # 4. one forward and backward, keeping only what backward needs
    out, saved = linear_forward(x, w, recipe, g)
    dx, dw = linear_backward(dy, saved, recipe, g)

    # 5. train a Linear under autocast
    teacher = torch.randn(16, 64, generator=g) / 8
    layer = Linear(64, 16, generator=g)
    opt = torch.optim.Adam(layer.parameters(), lr=3e-3)
    losses = []
    for _ in range(steps):
        xb = torch.randn(64, 64, generator=g)
        with autocast(enabled=True, recipe=recipe):
            loss = ((layer(xb) - xb @ teacher.T) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    return {"recipe": recipe, "x": x, "w": w, "dy": dy, "qx": qx, "qw": qw, "y": y,
            "out": out, "saved": saved, "dx": dx, "dw": dw, "layer": layer, "losses": losses}


# ============================================================ 1. The recipe
@dataclass
class QParams:
    random_hadamard_transform: bool = False
    stochastic_rounding: bool = False
    fp4_2d_quantization: bool = False


@dataclass
class NVFP4BlockScaling:
    disable_rht: bool = False
    disable_stochastic_rounding: bool = False
    disable_2d_quantization: bool = False
    fp4_quant_fwd_inp: QParams = field(init=False)
    fp4_quant_fwd_weight: QParams = field(init=False)
    fp4_quant_bwd_grad: QParams = field(init=False)

    def __post_init__(self):
        self.fp4_quant_fwd_inp = QParams(random_hadamard_transform=not self.disable_rht)
        self.fp4_quant_fwd_weight = QParams(fp4_2d_quantization=not self.disable_2d_quantization)
        self.fp4_quant_bwd_grad = QParams(random_hadamard_transform=not self.disable_rht,
                                          stochastic_rounding=not self.disable_stochastic_rounding)


# ============================================================ 2. NVFP4Tensor: rowwise and columnwise copies
@dataclass
class NVFP4Tensor:
    shape: tuple
    rht: bool = False
    rowwise_data: torch.Tensor = None
    rowwise_scale_inv: torch.Tensor = None
    amax_rowwise: torch.Tensor = None
    columnwise_data: torch.Tensor = None
    columnwise_scale_inv: torch.Tensor = None
    amax_columnwise: torch.Tensor = None

    def rowwise(self):
        return self.rowwise_data, self.rowwise_scale_inv, self.amax_rowwise

    def columnwise(self):
        return self.columnwise_data, self.columnwise_scale_inv, self.amax_columnwise

    def update_usage(self, rowwise_usage: bool = True, columnwise_usage: bool = True) -> None:
        if not rowwise_usage:
            self.rowwise_data = self.rowwise_scale_inv = self.amax_rowwise = None
        if not columnwise_usage:
            self.columnwise_data = self.columnwise_scale_inv = self.amax_columnwise = None

    def dequantize(self) -> torch.Tensor:
        if self.rowwise_data is not None:
            return dequantize_blocks(*self.rowwise())
        xt = dequantize_blocks(*self.columnwise())
        if self.rht:
            xt = rht_blocks(xt, apply_rht().T)
        return xt.T


# ============================================================ 3. NVFP4Quantizer
class NVFP4Quantizer:
    def __init__(self, qparams: QParams, rowwise: bool = True, columnwise: bool = True,
                 generator: torch.Generator = None):
        self.qparams = qparams
        self.rowwise = rowwise
        self.columnwise = columnwise
        self.generator = generator

    def __call__(self, x: torch.Tensor) -> NVFP4Tensor:
        x = x.detach().to(torch.float32)
        tile_shape = (16, 16) if self.qparams.fp4_2d_quantization else (1, 16)
        rounding = "sr" if self.qparams.stochastic_rounding else "rne"
        out = NVFP4Tensor(tuple(x.shape), rht=self.qparams.random_hadamard_transform)
        if self.rowwise:
            out.rowwise_data, out.rowwise_scale_inv, out.amax_rowwise = quantize_blocks(
                x, tile_shape, rounding, self.generator)
        if self.columnwise:
            xt = x.T.contiguous()
            out.columnwise_data, out.columnwise_scale_inv, out.amax_columnwise = quantize_blocks(
                xt, tile_shape, rounding, self.generator)
            if out.rht:
                xt = rht_blocks(dequantize_blocks(*out.columnwise()), apply_rht())
                out.columnwise_data, out.columnwise_scale_inv, _ = quantize_blocks(xt, tile_shape, "rne")
        return out


# ============================================================ 4. Fprop, Dgrad, Wgrad and what is cached
def linear_forward(inp: torch.Tensor, weight: torch.Tensor, recipe: NVFP4BlockScaling,
                   generator: torch.Generator = None, needs_dgrad: bool = True, needs_wgrad: bool = True):
    qx = NVFP4Quantizer(recipe.fp4_quant_fwd_inp, rowwise=True, columnwise=needs_wgrad, generator=generator)(inp)
    qw = NVFP4Quantizer(recipe.fp4_quant_fwd_weight, rowwise=True, columnwise=needs_dgrad, generator=generator)(weight)
    out = nvfp4_gemm(qx.rowwise(), qw.rowwise())
    qx.update_usage(rowwise_usage=False)
    qw.update_usage(rowwise_usage=False)
    return out, (qx, qw)


def linear_backward(grad_output: torch.Tensor, saved, recipe: NVFP4BlockScaling,
                    generator: torch.Generator = None, needs_dgrad: bool = True, needs_wgrad: bool = True):
    qx, qw = saved
    qdy = NVFP4Quantizer(recipe.fp4_quant_bwd_grad, rowwise=needs_dgrad, columnwise=needs_wgrad,
                         generator=generator)(grad_output)
    dgrad = nvfp4_gemm(qdy.rowwise(), qw.columnwise()) if needs_dgrad else None
    wgrad = nvfp4_gemm(qdy.columnwise(), qx.columnwise()) if needs_wgrad else None
    return dgrad, wgrad


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight, recipe, generator):
        ctx.needs = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        out, ctx.saved = linear_forward(inp, weight, recipe, generator, *ctx.needs)
        ctx.recipe, ctx.generator = recipe, generator
        return out

    @staticmethod
    def backward(ctx, grad_output):
        dgrad, wgrad = linear_backward(grad_output, ctx.saved, ctx.recipe, ctx.generator, *ctx.needs)
        ctx.saved = None
        return dgrad, wgrad, None, None


# ============================================================ 5. autocast and the Linear module
_AUTOCAST = {"enabled": False, "recipe": None}


@contextmanager
def autocast(enabled: bool = True, recipe: NVFP4BlockScaling = None):
    prev = dict(_AUTOCAST)
    _AUTOCAST.update(enabled=enabled, recipe=recipe or NVFP4BlockScaling())
    try:
        yield
    finally:
        _AUTOCAST.update(prev)


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, generator: torch.Generator = None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features, generator=generator) / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.generator = generator

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = inp.reshape(-1, self.in_features)
        if _AUTOCAST["enabled"]:
            y = _Linear.apply(x, self.weight, _AUTOCAST["recipe"], self.generator)
        else:
            y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*inp.shape[:-1], self.out_features)


# ============================================================ given: page 01's building blocks, and the
# three helpers that store them the TE way (packed codes, scale_inv per row, amax) and multiply them
def quantize_blocks(x: torch.Tensor, tile_shape=(1, 16), rounding: str = "rne",
                    generator: torch.Generator = None):
    scaled_x, _, decode_scales, amax = blockwise_quantize_nvfp4(x, tile_shape)
    q = round_to_nearest_even(scaled_x) if rounding == "rne" else stochastic_round(scaled_x, generator)
    return pack_fp4(encode_fp4_codes(q)), decode_scales.repeat_interleave(tile_shape[0], dim=0), amax


def dequantize_blocks(data: torch.Tensor, scale_inv: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    q = cast_from_fp4(unpack_fp4(data))
    M, K = q.shape
    s = scale_inv.to(torch.float32) * amax / (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX)
    return (q.view(M, K // 16, 16) * s[..., None]).reshape(M, K)


def nvfp4_gemm(a, b, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    (a_data, a_scale_inv, a_amax), (b_data, b_scale_inv, b_amax) = a, b
    return blockwise_quantized_gemm_ref(unpack_fp4(a_data), unpack_fp4(b_data), a_scale_inv, b_scale_inv,
                                        a_amax, b_amax, out_dtype)


FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = 448.0
FLOAT32_MAX = torch.tensor(torch.finfo(torch.float32).max)
NVFP4_BLOCKSIZE = 16
FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_VALUES = torch.cat([FP4_POS, -FP4_POS])
WGRAD_SIGNS = [1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1]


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
    decode_scales = decode_scales.clamp(max=FLOAT8_E4M3_MAX).to(torch.float8_e4m3fn)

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


def cast_from_fp4(codes: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return FP4_VALUES[codes.to(torch.long)].to(out_dtype)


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


def fp4_neighbours(a: torch.Tensor):
    i = (torch.searchsorted(FP4_POS, a, right=True) - 1).clamp(max=6)
    return FP4_POS[i], FP4_POS[i + 1]


def stochastic_round(x: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    assert x.abs().max() <= 6.0, "scale and clamp to the FP4 range first"
    a = x.abs()
    lo, hi = fp4_neighbours(a)
    p_hi = (a - lo) / (hi - lo)
    u = torch.rand(x.shape, generator=generator)
    return torch.copysign(torch.where(u < p_hi, hi, lo), x)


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


if __name__ == "__main__":
    r = te_linear_end_to_end()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    qx, qw = r["qx"], r["qw"]
    print("recipe", r["recipe"])
    print("qx rowwise", tuple(qx.rowwise_data.shape), tuple(qx.rowwise_scale_inv.shape),
          "· columnwise (xᵀ, RHT)", tuple(qx.columnwise_data.shape), tuple(qx.columnwise_scale_inv.shape))
    print("qw 16x16: Q(W) rowwise == Q(Wᵀ) columnwise transposed:", torch.equal(qw.dequantize(), dequantize_blocks(*qw.columnwise()).T))
    print("Fprop rel err", rel(r["y"], r["x"] @ r["w"].T))
    print("saved for backward: x rowwise", r["saved"][0].rowwise_data, "· x columnwise", tuple(r["saved"][0].columnwise_data.shape))
    print("Dgrad rel err", rel(r["dx"], r["dy"] @ r["w"]), "· Wgrad rel err", rel(r["dw"], r["dy"].T @ r["x"]))
    print("loss", round(r["losses"][0], 4), "->", round(r["losses"][-1], 4))
