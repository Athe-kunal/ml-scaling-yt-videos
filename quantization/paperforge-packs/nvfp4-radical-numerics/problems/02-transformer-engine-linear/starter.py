import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn


# ============================================================ 0. One TransformerEngine-style Linear, step by step
def te_linear_end_to_end(seed: int = 0, steps: int = 150) -> dict:
    # 1. the recipe: which tensor gets RHT, SR, 2D blocks
    # 2. quantise x and W once, keeping both layouts
    # 3. Fprop from the two rowwise copies
    # 4. one forward and backward, keeping only what backward needs
    # 5. train a Linear under autocast
    raise NotImplementedError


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
        raise NotImplementedError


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
        raise NotImplementedError

    def columnwise(self):
        raise NotImplementedError

    def update_usage(self, rowwise_usage: bool = True, columnwise_usage: bool = True) -> None:
        raise NotImplementedError

    def dequantize(self) -> torch.Tensor:
        raise NotImplementedError


# ============================================================ 3. NVFP4Quantizer
class NVFP4Quantizer:
    def __init__(self, qparams: QParams, rowwise: bool = True, columnwise: bool = True,
                 generator: torch.Generator = None):
        raise NotImplementedError

    def __call__(self, x: torch.Tensor) -> NVFP4Tensor:
        raise NotImplementedError


# ============================================================ 4. Fprop, Dgrad, Wgrad and what is cached
def linear_forward(inp: torch.Tensor, weight: torch.Tensor, recipe: NVFP4BlockScaling,
                   generator: torch.Generator = None, needs_dgrad: bool = True, needs_wgrad: bool = True):
    raise NotImplementedError


def linear_backward(grad_output: torch.Tensor, saved, recipe: NVFP4BlockScaling,
                    generator: torch.Generator = None, needs_dgrad: bool = True, needs_wgrad: bool = True):
    raise NotImplementedError


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight, recipe, generator):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError


# ============================================================ 5. autocast and the Linear module
_AUTOCAST = {"enabled": False, "recipe": None}


@contextmanager
def autocast(enabled: bool = True, recipe: NVFP4BlockScaling = None):
    raise NotImplementedError
    yield


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, generator: torch.Generator = None):
        super().__init__()
        raise NotImplementedError

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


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
