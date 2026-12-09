import math

import torch
from torch import nn


# ============================================================ 0. The whole conversion, step by step
def nvfp4_end_to_end(seed: int = 0, steps: int = 200) -> dict:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)                      # nn.Linear init uses the global RNG
    x = torch.randn(32, 64, generator=g)          # activations: M=32, K=64
    w = torch.randn(48, 64, generator=g) / 8      # weight: N=48, K=64

    # 1. the two small formats NVFP4 is built from
    e2m1 = all_values(2, 1, "none")               # the 16 FP4 values (with ±0)
    e4m3_max = max_normal(4, 3, "fn")             # 448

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

    # 5. y = x wᵀ straight from the codes
    qw, sw, amax_w = quantize_nvfp4(w)
    y = blockwise_quantized_gemm_ref(codes, qw, decode_scales, sw, global_amax, amax_w)

    # 6. the Hadamard rotation cancels inside the GEMM
    H = apply_rht()
    y_rotated = rht_blocks(x, H) @ rht_blocks(w, H).T

    # 7. stochastic rounding keeps small gradients unbiased
    dy = torch.full((16, 64), 0.1)
    dy_sr = stochastic_round(dy, g)

    # 8. convert a model and train it with the NVFP4 recipe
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
        "y": y, "y_exact": x @ w.T, "y_rotated": y_rotated,
        "dy_sr": dy_sr, "model": model, "precisions": precisions, "losses": losses,
    }


# ============================================================ 1. FP formats from bits
def decode(bits: int, e: int, m: int, special: str = "ieee") -> float:
    # e -> exponent
    # m -> mantissa
    # E2M1 has e = 2
    bias = 2 ** (e-1) - 1
    # 0101 dropped to 0
    s = (bits >> (e + m)) & 1 # to bit
    # In decimal, 0b0101 = 5, and 5 >> 3 = 5 // 2³ = 5 // 8 = 0.
    # [s | E | m ]
    E = (bits >> m) & (2 ** e - 1)
    M = bits & ( 2 **m - 1)
    sign = -1.0 if s else 1.0

    top = E == 2 ** e - 1
    if special == "ieee" and top:
        return sign * math.inf if M == 0 else math.nan
    # torch.float8_e4m3fn (finite and NaN)
    # only all ones is mantissa
    if special == "fn" and top and M == 2 ** m -1:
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
    return math.log2(max_normal(e, m, special) / min_subnormal(e,m))


# ============================================================ 2. FP32 -> a format: scale, round, saturate
def encode(v: float, e: int, m: int, special: str = "ieee", saturate: bool = False) -> int:
    


def cast_to_e4m3(x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def quantize_fp8_e4m3(x: torch.Tensor):
    raise NotImplementedError


def dequantize_fp8(q: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


# ============================================================ 3. Two-level scaling: quantise, round, encode, dequantise
FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = 448.0
FLOAT32_MAX = torch.tensor(torch.finfo(torch.float32).max)
NVFP4_BLOCKSIZE = 16
FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def blockwise_quantize_nvfp4(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE)):
    raise NotImplementedError


def round_to_nearest_even(x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def encode_fp4_codes(q: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def dequantize_fp4(qx: torch.Tensor, decode_scales: torch.Tensor, global_amax: torch.Tensor,
                   tile_shape=(1, NVFP4_BLOCKSIZE)) -> torch.Tensor:
    raise NotImplementedError


def nvfp4_fake_quant(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE)) -> torch.Tensor:
    raise NotImplementedError


# ============================================================ 4. Blockwise FP4 GEMM
FP4_VALUES = None


def cast_from_fp4(codes: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    raise NotImplementedError


def quantize_nvfp4(x: torch.Tensor):
    raise NotImplementedError


def gemm(A: torch.Tensor, B: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    raise NotImplementedError


def blockwise_quantized_gemm_ref(qx, qw, sx, sw, global_amax_x, global_amax_w,
                                 out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    raise NotImplementedError


# ============================================================ 5. Random Hadamard transform
WGRAD_SIGNS = [1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1]


def build_hadamard_matrix(n: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    raise NotImplementedError


def get_wgrad_sign_vector(device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    raise NotImplementedError


def apply_rht(n: int = 16, dtype: torch.dtype = torch.float32, randomize: bool = True) -> torch.Tensor:
    raise NotImplementedError


def rht_blocks(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def compute_stats(t: torch.Tensor) -> dict:
    raise NotImplementedError


def outlier_toy(n: int = 64, seed: int = 42) -> torch.Tensor:
    raise NotImplementedError


# ============================================================ 6. Stochastic rounding
def fp4_neighbours(a: torch.Tensor):
    raise NotImplementedError


def stochastic_round(x: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    raise NotImplementedError


# ============================================================ 7. The NVFP4 linear layer: Fprop, Dgrad, Wgrad
def nvfp4_quant(x: torch.Tensor, tile_shape=(1, NVFP4_BLOCKSIZE), rounding: str = "rne",
                generator: torch.Generator = None) -> torch.Tensor:
    raise NotImplementedError


def fprop(x: torch.Tensor, w: torch.Tensor):
    raise NotImplementedError


def dgrad(dy: torch.Tensor, wq: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    raise NotImplementedError


def wgrad_operands(x: torch.Tensor, dy: torch.Tensor, generator: torch.Generator = None):
    raise NotImplementedError


def wgrad(x: torch.Tensor, dy: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    raise NotImplementedError


class NVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, generator):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, dy):
        raise NotImplementedError


class NVFP4Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, generator: torch.Generator = None,
                 bias: bool = False, precision: str = "nvfp4"):
        super().__init__()
        raise NotImplementedError

    @classmethod
    def from_linear(cls, linear: nn.Linear, generator: torch.Generator = None, precision: str = "nvfp4"):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def layer_precisions(n_blocks: int, first_bf16: int = 2, last_bf16: int = 8) -> list:
    raise NotImplementedError


def precision_at(step: int, total_steps: int, switch_at: float = 0.82) -> str:
    raise NotImplementedError


def convert_to_nvfp4(model: nn.Module, first_bf16: int = 2, last_bf16: int = 8,
                     generator: torch.Generator = None) -> nn.Module:
    raise NotImplementedError


def set_precision(model: nn.Module, precision: str) -> None:
    raise NotImplementedError

if __name__ == "__main__":
    r = nvfp4_end_to_end()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print("E2M1 values", r["e2m1"][:8].tolist(), "· E4M3 max", r["e4m3_max"])
    print("FP8 E4M3, one scale", round(r["x_scale_inv"].item(), 5), "· rel err", rel(r["x_fp8_hat"], r["x"]))
    print("x", tuple(r["x"].shape), r["x"].dtype, "->", tuple(r["packed"].shape), r["packed"].dtype,
          "+", tuple(r["decode_scales"].shape), r["decode_scales"].dtype, "+ amax", round(r["global_amax"].item(), 3))
    print("x_hat rel err", rel(r["x_hat"], r["x"]))
    print("GEMM rel err", rel(r["y"], r["y_exact"]), "· rotated GEMM rel err", rel(r["y_rotated"], r["y_exact"]))
    print("SR mean of 0.1:", r["dy_sr"].mean().item())
    print("layers", r["precisions"], "· loss", round(r["losses"][0], 4), "->", round(r["losses"][-1], 4))
