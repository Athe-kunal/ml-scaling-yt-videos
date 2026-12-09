import math

import numpy as np
import pytest
import torch
from torch import nn

from solution import (NVFP4Linear, affine_dequantize, affine_params, affine_quantize, block_affine_fake_quant, cast_to_e4m3, dequantize_fp8, encode, quantize_fp8_e4m3, convert_to_nvfp4, nvfp4_end_to_end, pack_fp4, set_precision, unpack_fp4, all_values, apply_rht, binades, blockwise_quantize_nvfp4, blockwise_quantized_gemm_ref, build_hadamard_matrix, cast_from_fp4, compute_stats, decode, dequantize_fp4, dgrad, encode_fp4_codes, fp4_neighbours, fprop, get_wgrad_sign_vector, layer_precisions, max_normal, min_subnormal, nvfp4_fake_quant, nvfp4_quant, outlier_toy, precision_at, quantize_nvfp4, rht_blocks, round_to_nearest_even, stochastic_round, wgrad, wgrad_operands)


# ============================================================ 1. FP formats from bits

s1_FP4_TABLE = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def s1_assert_same(got, ref, name):
    got, ref = torch.as_tensor(got, dtype=torch.float64), torch.as_tensor(ref, dtype=torch.float64)
    assert got.shape == ref.shape, f"{name}: shape {tuple(got.shape)} vs {tuple(ref.shape)}"
    nan_g, nan_r = torch.isnan(got), torch.isnan(ref)
    bad = (nan_g != nan_r).nonzero().flatten().tolist()
    assert not bad, f"{name}: NaN mismatch at codes {bad[:6]} (got {got[bad[:3]].tolist()}, want {ref[bad[:3]].tolist()})"
    ok = ~nan_r
    diff = (got[ok] != ref[ok]).nonzero().flatten()
    codes = ok.nonzero().flatten()[diff].tolist()
    assert not codes, f"{name}: wrong value at codes {codes[:6]}: got {got[codes[:3]].tolist()}, want {ref[codes[:3]].tolist()}"


def test_e4m3_matches_torch_on_all_256_codes():
    ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    s1_assert_same(all_values(4, 3, "fn"), ref, "E4M3 (fn: no Inf, only S.1111.111 is NaN)")


def test_e5m2_matches_torch_including_inf():
    ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2).double()
    s1_assert_same(all_values(5, 2, "ieee"), ref, "E5M2 (IEEE specials)")


def test_fp16_matches_numpy_on_all_65536_codes():
    ref = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    s1_assert_same(all_values(5, 10, "ieee"), torch.from_numpy(ref), "fp16")


def test_bf16_matches_the_top_half_of_fp32():
    ref = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)
    s1_assert_same(all_values(8, 7, "ieee"), torch.from_numpy(ref), "bf16")


def test_e2m1_is_the_fp4_table_with_signed_zero():
    v = all_values(2, 1, "none")
    assert v.tolist() == s1_FP4_TABLE, f"E2M1 codes 0..15 should decode to {s1_FP4_TABLE}, got {v.tolist()}"
    assert torch.signbit(v[8]), "code 1000 is -0.0, not +0.0"
    assert torch.isfinite(v).all(), "E2M1 has no Inf or NaN codes"


def test_extremes_of_the_formats_nvfp4_uses():
    assert min_subnormal(4, 3) == 2.0 ** -9, f"E4M3 min subnormal should be 2^-9, got {min_subnormal(4, 3)}"
    assert max_normal(4, 3, "fn") == 448.0, f"E4M3 max should be 448 (exponent 1111 is a normal binade), got {max_normal(4, 3, 'fn')}"
    assert max_normal(5, 2, "ieee") == 57344.0, f"E5M2 max should be 57344, got {max_normal(5, 2, 'ieee')}"
    assert max_normal(2, 1, "none") == 6.0, f"E2M1 max should be 6, got {max_normal(2, 1, 'none')}"
    assert min_subnormal(2, 1) == 0.5, f"E2M1 min subnormal should be 0.5, got {min_subnormal(2, 1)}"


def test_binades_table_from_the_blog():
    want = {"fp32": (8, 23, "ieee", 277.0), "fp16": (5, 10, "ieee", 40.0), "bf16": (8, 7, "ieee", 261.0),
            "e4m3": (4, 3, "fn", 17.8), "e5m2": (5, 2, "ieee", 31.8), "e2m1": (2, 1, "none", 3.6)}
    for name, (e, m, sp, b) in want.items():
        got = binades(e, m, sp)
        assert abs(got - b) < 0.1, f"{name}: {got:.2f} binades, want ≈ {b}"


def test_decode_is_sign_symmetric():
    for e, m, sp in [(4, 3, "fn"), (2, 1, "none"), (5, 2, "ieee")]:
        n = 1 << (e + m)
        for b in range(n):
            a, c = decode(b, e, m, sp), decode(b | n, e, m, sp)
            assert (math.isnan(a) and math.isnan(c)) or c == -a, f"code {b} and its negative disagree: {a} vs {c}"


# ============================================================ 2. FP32 -> a format

def s2b_e4m3_grid():
    v = torch.tensor([decode(b, 4, 3, "fn") for b in range(127)], dtype=torch.float32)
    return v


def s2b_probe_values():
    grid = s2b_e4m3_grid()
    mids = (grid[1:] + grid[:-1]) / 2
    g = torch.Generator().manual_seed(0)
    rnd = torch.exp2(torch.rand(4000, generator=g) * 24 - 14)
    v = torch.cat([grid, mids, mids.nextafter(torch.tensor(0.0)), mids.nextafter(torch.tensor(1e9)), rnd,
                   torch.tensor([0.0, 448.0, 449.0, 463.9, 464.0, 480.0, 1e6, math.inf, 2.0 ** -10, 2.0 ** -9 * 0.5])])
    return torch.cat([v, -v])


@pytest.mark.parametrize("e,m,special", [(4, 3, "fn"), (5, 2, "ieee"), (2, 1, "none"), (5, 10, "ieee"), (8, 7, "ieee")])
def test_encode_inverts_decode_on_every_code(e, m, special):
    for b in range(2 ** (1 + e + m)):
        v = decode(b, e, m, special)
        if not math.isnan(v):
            assert encode(v, e, m, special) == b, (b, v)


def test_encode_e4m3_matches_torch_cast():
    v = s2b_probe_values()
    ref = v.to(torch.float8_e4m3fn).view(torch.uint8)
    got = torch.tensor([encode(x, 4, 3, "fn", saturate=True) for x in v.tolist()], dtype=torch.uint8)
    bad = (got != ref).nonzero()
    assert bad.numel() == 0, [(v[i].item(), got[i].item(), ref[i].item()) for i in bad[:5, 0]]


def test_encode_fp16_matches_numpy():
    g = torch.Generator().manual_seed(1)
    v = (torch.randn(3000, generator=g, dtype=torch.float64) * torch.exp2(torch.randint(-26, 17, (3000,), generator=g).double())).numpy()
    v = np.concatenate([v, [65504.0, 65519.9, 65520.0, 1e6, 2.0 ** -25, 2.0 ** -25 * 1.5, 2.0 ** -26]])
    ref = v.astype(np.float16).view(np.uint16).astype(int)
    got = np.array([encode(float(x), 5, 10) for x in v])
    assert (got == ref).all(), [(v[i], got[i], ref[i]) for i in np.nonzero(got != ref)[0][:5]]


def test_encode_rounds_ties_to_even():
    assert decode(encode(1.0625, 4, 3, "fn"), 4, 3, "fn") == 1.0
    assert decode(encode(1.1875, 4, 3, "fn"), 4, 3, "fn") == 1.25
    assert decode(encode(2.5, 2, 1, "none"), 2, 1, "none") == 2.0
    assert decode(encode(0.25, 2, 1, "none"), 2, 1, "none") == 0.0


def test_encode_rounding_can_carry_into_the_next_binade():
    assert decode(encode(1.97, 4, 3, "fn"), 4, 3, "fn") == 2.0
    assert encode(1.97, 4, 3, "fn") == 0b0_1000_000


def test_encode_subnormals_and_underflow():
    tiny = 2.0 ** -9
    assert encode(tiny, 4, 3, "fn") == 1
    assert encode(tiny * 1.5, 4, 3, "fn") == 2
    assert encode(tiny * 0.5, 4, 3, "fn") == 0
    assert encode(tiny * 0.51, 4, 3, "fn") == 1
    assert encode(-0.0, 4, 3, "fn") == 0b1_0000_000


def test_encode_overflow_rules():
    assert encode(464.0, 4, 3, "fn") == 0b0_1111_110, "464 is a tie between 448 and 480: even mantissa wins"
    assert encode(470.0, 4, 3, "fn") == 0b0_1111_111, "fn has no Inf: overflow is NaN"
    assert encode(470.0, 4, 3, "fn", saturate=True) == 0b0_1111_110
    assert encode(math.inf, 4, 3, "fn", saturate=True) == 0b0_1111_110
    assert encode(65520.0, 5, 10) == 0x7C00 and encode(-1e9, 5, 10) == 0xFC00
    assert encode(65520.0, 5, 10, saturate=True) == 0x7BFF
    assert encode(7.0, 2, 1, "none") == 0b0_11_1
    assert math.isnan(decode(encode(math.nan, 4, 3, "fn"), 4, 3, "fn"))


def test_cast_to_e4m3_matches_torch():
    v = s2b_probe_values()
    got = cast_to_e4m3(v)
    assert got.dtype == torch.float32
    assert torch.equal(got, v.to(torch.float8_e4m3fn).float())
    assert torch.equal(torch.signbit(cast_to_e4m3(torch.tensor([-0.0, -1e-9]))), torch.tensor([True, True]))
    assert torch.isnan(cast_to_e4m3(torch.tensor([math.nan]))).all()


def test_cast_to_e4m3_lands_exactly_on_the_grid():
    v = s2b_probe_values()
    q = cast_to_e4m3(v)
    assert torch.equal(q.to(torch.float8_e4m3fn).float(), q), "a second cast must not move it"


def test_fp8_per_tensor_scale_maps_amax_to_448():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(64, 64, generator=g) * 0.01
    q, scale_inv = quantize_fp8_e4m3(x)
    assert q.dtype == torch.float8_e4m3fn
    assert q.float().abs().max() == 448.0
    assert torch.allclose(scale_inv, x.abs().max() / 448)
    x_hat = dequantize_fp8(q, scale_inv)
    assert torch.equal(x_hat, q.float() * scale_inv)
    normal = x.abs() >= 2.0 ** -6 * scale_inv
    assert ((x_hat - x).abs()[normal] <= x.abs()[normal] * 2.0 ** -4 + 1e-12).all(), "within half an E4M3 step"


def test_fp8_scale_rescues_small_tensors():
    x = torch.full((16,), 1e-4) * torch.arange(1, 17)
    assert (x.to(torch.float8_e4m3fn).float() == 0).sum() > 0, "unscaled, small values underflow"
    q, s = quantize_fp8_e4m3(x)
    assert (dequantize_fp8(q, s) != 0).all()
    q0, s0 = quantize_fp8_e4m3(torch.zeros(8))
    assert torch.equal(dequantize_fp8(q0, s0), torch.zeros(8))


# ============================================================ 3. Two-level scaling

s2_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
s2_TABLE = torch.cat([s2_GRID, -s2_GRID])
s2_BLOG_X = [0.0, 0.25, 0.5, 0.75356, 1.251245, 3.2002, 4.5032, 15.011,
          0.012, -0.312, -5.50055, 10.06, -1.2526, 3.025, 2.5114, 7.0162]
s2_BLOG_Q = [0, 0, 0, 0.5, 0.5, 1.5, 2.0, 6.0, 0, -0.0, -2.0, 4.0, -0.5, 1.0, 1.0, 3.0]
s2_BLOG_DQ = [0, 0, 0, 1.2509, 1.2509, 3.7528, 5.0037, 15.0110, 0, 0, -5.0037, 10.0073, -1.2509, 2.5018, 2.5018, 7.5055]
s2_LESSON_BLOCK = [0.12, -0.5, 3.1, 0.07, -1.9, 0.0, 2.4, -0.33, 0.9, -7.2, 0.15, 1.05, -0.6, 4.4, 0.01, -2.2]


def s2_lesson_tensor():
    """Lesson block in block 0; block 1 holds the tensor amax 20."""
    return torch.tensor([s2_LESSON_BLOCK + [20.0] + [0.0] * 15])


def s2_roundtrip(x):
    s, _, d, a = blockwise_quantize_nvfp4(x)
    return dequantize_fp4(round_to_nearest_even(s), d, a)


def test_blog_1x16_example_table():
    x = torch.tensor([s2_BLOG_X])
    s, enc, dec, amax = blockwise_quantize_nvfp4(x)
    assert abs(amax.item() - 15.011) < 1e-4, f"global amax {amax.item()}"
    assert abs(enc.flatten()[0].item() - 0.3997) < 1e-4, f"encode scale {enc.flatten()[0].item():.5f}, blog prints 0.3997"
    q = round_to_nearest_even(s)
    assert q[0].tolist() == s2_BLOG_Q, f"quantised values {q[0].tolist()}"
    dq = dequantize_fp4(q, dec, amax)
    assert torch.allclose(dq[0], torch.tensor(s2_BLOG_DQ), atol=1e-3), f"dequantised {dq[0].tolist()}"


def test_block_scales_are_stored_as_real_e4m3():
    x = torch.randn(4, 64)
    _, enc, dec, _ = blockwise_quantize_nvfp4(x)
    assert dec.dtype == torch.float8_e4m3fn, f"decode scales must be torch.float8_e4m3fn, got {dec.dtype}"
    assert dec.shape == (4, 4), f"one scale per 1x16 block: want (4, 4), got {tuple(dec.shape)}"
    assert enc.shape == (4, 4) and enc.dtype == torch.float32


def test_encode_scale_comes_from_the_rounded_block_scale():
    _, enc, dec, _ = blockwise_quantize_nvfp4(s2_lesson_tensor())
    assert dec[0, 0].float().item() == 160.0, \
        f"7.2/6 x 2688/20 = 161.28 must round to E4M3 160, got {dec[0, 0].float().item()}"
    assert abs(enc[0, 0].item() - 0.84) < 1e-6, \
        f"encode scale must be 1/(160 x 20/2688) = 0.84 (from the ROUNDED scale), got {enc[0, 0].item():.6f}"


def test_scaled_values_are_clamped_to_plus_minus_6():
    s, _, _, _ = blockwise_quantize_nvfp4(s2_lesson_tensor())
    assert s[0, 9].item() == -6.0, f"-7.2 x 0.84 = -6.048 must clamp to -6, got {s[0, 9].item():.4f}"
    assert s.abs().max() <= 6.0


def test_round_to_nearest_even_breaks_ties_to_even_codes():
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    got = round_to_nearest_even(torch.cat([ties, -ties]))
    assert got.tolist() == torch.cat([want, -want]).tolist(), f"ties {ties.tolist()} -> {got[:7].tolist()}"


def test_round_to_nearest_even_is_nearest_on_the_fp4_grid():
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(4000, generator=g) * 12 - 6)
    q = round_to_nearest_even(x)
    assert torch.isin(q.abs(), s2_GRID).all(), "outputs must be E2M1 values"
    best = (x[:, None].abs() - s2_GRID).abs().amin(-1)
    assert torch.allclose((x - q).abs(), best), "not the nearest FP4 value"
    assert (torch.sign(q) * torch.sign(x) >= 0).all(), "sign must be kept"


def test_codes_index_the_fp4_table():
    q = torch.cat([s2_GRID, -s2_GRID])
    codes = encode_fp4_codes(q)
    assert codes.dtype == torch.uint8
    assert codes.tolist() == list(range(16)), f"codes {codes.tolist()} (−0.0 is code 8)"
    q2 = round_to_nearest_even(torch.randn(256) * 3)
    assert torch.equal(s2_TABLE[encode_fp4_codes(q2).long()], q2)


def test_all_zero_tensor_is_safe():
    x = torch.zeros(2, 32)
    s, enc, dec, amax = blockwise_quantize_nvfp4(x)
    dq = dequantize_fp4(round_to_nearest_even(s), dec, amax)
    assert torch.isfinite(s).all() and torch.isfinite(dq).all() and (dq == 0).all(), "amax = 0 must give zeros, not NaN"


def test_error_is_within_half_a_step_of_each_block():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 64, generator=g) * torch.logspace(-2, 2, 8)[:, None]
    dq = s2_roundtrip(x)
    amax_b = x.view(8, 4, 16).abs().amax(-1, keepdim=True)
    err = (x - dq).view(8, 4, 16).abs()
    assert (err <= amax_b / 6 * 1.07 + 1e-6).all(), f"worst error / (block amax/6) = {(err / (amax_b / 6)).max():.3f}"


def test_blocks_are_quantised_independently():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 48, generator=g)
    x[0, 16] = 50.0
    y = x.clone()
    y[0, 32:] *= 0.01
    assert torch.equal(s2_roundtrip(x)[0, :32], s2_roundtrip(y)[0, :32]), "changing block 2 changed blocks 0-1"


def test_input_is_not_modified():
    x = torch.randn(2, 32)
    x0 = x.clone()
    blockwise_quantize_nvfp4(x)
    assert torch.equal(x, x0)


# ============================================================ 3. Two-level scaling: the affine view (scale and zero point)

s3a_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def s3a_ref(x, symmetric):
    """Independent reference: per block of 16, s and z from min/max, nearest FP4 value, (q - z)·s."""
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        for j in range(0, x.shape[1], 16):
            b = x[i, j:j + 16].double()
            lo, hi = b.min(), b.max()
            if symmetric:
                s, z = max(abs(lo), abs(hi)) / 6, 0.0
            else:
                s = (hi - lo) / 12
                s = s if s > 0 else torch.tensor(1.0, dtype=torch.float64)
                z = -6 - lo / s
            s = s if s > 0 else torch.tensor(1.0, dtype=torch.float64)
            v = (b / s + z).clamp(-6, 6)
            q = s3a_GRID.double()[(v.abs()[:, None] - s3a_GRID.double()).abs().argmin(-1)] * v.sign()
            out[i, j:j + 16] = ((q - z) * s).float()
    return out


def test_symmetric_params_are_amax_over_6_with_zero_point_0():
    s, z = affine_params(torch.tensor(-3.0), torch.tensor(1.5), symmetric=True)
    assert s.item() == pytest.approx(0.5) and z.item() == 0.0, \
        f"symmetric: s = max(|x_min|, |x_max|)/6 = 3/6 = 0.5 and z = 0; got s={s.item()}, z={z.item()}"


def test_asymmetric_params_map_min_and_max_to_the_grid_ends():
    s, z = affine_params(torch.tensor(0.2), torch.tensor(2.6), symmetric=False)
    assert s.item() == pytest.approx(0.2, rel=1e-6), f"s = (x_max - x_min)/(6 - (-6)) = 2.4/12 = 0.2; got {s.item()}"
    assert z.item() == pytest.approx(-7.0, rel=1e-6), f"z = q_min - x_min/s = -6 - 1 = -7; got {z.item()}"
    assert (0.2 / s + z).item() == pytest.approx(-6.0, abs=1e-5), "x_min must land on q_min = -6"
    assert (2.6 / s + z).item() == pytest.approx(6.0, abs=1e-5), "x_max must land on q_max = +6"


def test_affine_quantize_lands_on_the_fp4_grid():
    g = torch.Generator().manual_seed(3)
    x = torch.rand(64, generator=g) * 5 + 1
    s, z = affine_params(x.min(), x.max(), symmetric=False)
    q = affine_quantize(x, s, z)
    assert torch.isin(q.abs(), s3a_GRID).all(), \
        "q must be an E2M1 value: add z BEFORE rounding, so x/s + z is what gets rounded"


def test_asymmetric_round_trip_keeps_the_block_endpoints():
    g = torch.Generator().manual_seed(4)
    x = torch.rand(16, generator=g) * 3 + 2
    s, z = affine_params(x.min(), x.max(), symmetric=False)
    x_hat = affine_dequantize(affine_quantize(x, s, z), s, z)
    for i in (x.argmin(), x.argmax()):
        assert x_hat[i].item() == pytest.approx(x[i].item(), rel=1e-5), \
            f"x_min and x_max sit exactly on ±6, so (q - z)·s must give them back; {x[i].item()} -> {x_hat[i].item()}"


@pytest.mark.parametrize("symmetric", [True, False])
def test_block_affine_matches_the_reference(symmetric):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(8, 64, generator=g) * 2 + 0.7
    got = block_affine_fake_quant(x, symmetric=symmetric)
    ref = s3a_ref(x, symmetric)
    assert torch.allclose(got, ref, atol=1e-5), \
        f"{'symmetric' if symmetric else 'asymmetric'}: max diff {(got - ref).abs().max().item():.3g}; one s and z per block of 16"


def test_constant_and_zero_blocks_are_safe():
    x = torch.cat([torch.zeros(1, 16), torch.full((1, 16), 2.5)], dim=0)
    for symmetric in (True, False):
        out = block_affine_fake_quant(x, symmetric=symmetric)
        assert torch.isfinite(out).all(), "a block with x_max == x_min gives s = 0; use s = 1 instead of dividing by 0"
        assert torch.allclose(out[0], torch.zeros(16)), "an all-zero block must stay zero"
    assert torch.allclose(block_affine_fake_quant(x, symmetric=False)[1], torch.full((16,), 2.5)), \
        "asymmetric: a constant block sits on q_min and comes back exactly"


def test_zero_point_wins_on_one_sided_and_shifted_blocks():
    g = torch.Generator().manual_seed(6)
    x = torch.randn(64, 256, generator=g)
    for name, t, ratio in [("ReLU output", x.clamp(min=0), 0.6), ("shifted by +3", x + 3, 0.15)]:
        e_sym = (block_affine_fake_quant(t, symmetric=True) - t).pow(2).mean()
        e_asym = (block_affine_fake_quant(t, symmetric=False) - t).pow(2).mean()
        assert e_asym < ratio * e_sym, \
            f"{name}: asymmetric MSE {e_asym:.4g} should be < {ratio}× symmetric {e_sym:.4g}; z lets the block use all 15 values"


def test_symmetric_affine_is_nvfp4_without_the_scale_rounding():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(16, 64, generator=g)
    sym = block_affine_fake_quant(x, symmetric=True)
    nv = nvfp4_fake_quant(x)
    assert not torch.equal(sym, nv), "NVFP4 rounds each block scale to E4M3; the FP32-scale version must differ somewhere"
    assert (sym - x).pow(2).mean() <= (nv - x).pow(2).mean() * 1.2, \
        "with z = 0 and an FP32 scale this is NVFP4's block step minus the E4M3 rounding: errors must be close"


# ============================================================ 4. Blockwise GEMM

s3_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def s3_ref_fake_quant(x):
    """Independent NVFP4 reference: fp64 maths, torch's own E4M3 cast."""
    x = x.double()
    M, N = x.shape
    amax = x.abs().max()
    s_enc = 2688.0 / amax
    xb = x.view(M, N // 16, 16)
    s_b = (xb.abs().amax(-1) / 6 * s_enc).clamp(max=448).float().to(torch.float8_e4m3fn).double()
    v = (xb / (s_b[..., None] / s_enc)).clamp(-6, 6)
    d = (v.abs()[..., None] - s3_GRID.double()).abs()
    near = d == d.amin(-1, keepdim=True)
    idx = torch.where(near, torch.arange(8) % 2, 2).argmin(-1)
    q = torch.copysign(s3_GRID.double()[idx], v)
    return (q * (s_b[..., None] / s_enc)).view(M, N)


def s3_run(x, w, **kw):
    qx, sx, ax = quantize_nvfp4(x)
    qw, sw, aw = quantize_nvfp4(w)
    return blockwise_quantized_gemm_ref(qx, qw, sx, sw, ax, aw, **kw)


def test_cast_from_fp4_decodes_all_16_codes():
    got = cast_from_fp4(torch.arange(16, dtype=torch.uint8))
    assert got.tolist() == torch.cat([s3_GRID, -s3_GRID]).tolist(), f"{got.tolist()}"
    assert torch.signbit(got[8]), "code 8 is -0.0"


def test_quantize_returns_codes_and_e4m3_scales():
    qx, sx, ax = quantize_nvfp4(torch.randn(3, 32))
    assert qx.dtype == torch.uint8 and int(qx.max()) < 16, f"codes must be uint8 0..15, got {qx.dtype}"
    assert sx.shape == (3, 2) and sx.dtype == torch.float8_e4m3fn
    assert ax.ndim == 0


@pytest.mark.parametrize("M,N,K", [(4, 8, 64), (5, 3, 32), (16, 16, 128)])
def test_gemm_equals_the_dequantised_matmul(M, N, K):
    g = torch.Generator().manual_seed(M * 100 + K)
    x = torch.randn(M, K, generator=g) * torch.logspace(-3, 3, K // 16).repeat_interleave(16)
    w = torch.randn(N, K, generator=g)
    want = s3_ref_fake_quant(x) @ s3_ref_fake_quant(w).T
    got = s3_run(x, w).double()
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6 * want.abs().max()), \
        f"max rel err {((got - want).abs().max() / want.abs().max()):.2e}: are both block scales applied inside the K loop and alpha once?"


def test_power_of_two_rescaling_passes_straight_through():
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(4, 32, generator=g), torch.randn(6, 32, generator=g)
    assert torch.allclose(s3_run(x * 8, w / 4), s3_run(x, w) * 2, rtol=1e-6), "alpha must carry amax_x·amax_w/2688²"


def test_close_to_the_fp32_matmul():
    g = torch.Generator().manual_seed(4)
    x, w = torch.randn(32, 256, generator=g), torch.randn(32, 256, generator=g)
    exact = x @ w.T
    rel = ((s3_run(x, w) - exact).norm() / exact.norm()).item()
    assert rel < 0.15, f"relative error {rel:.3f}"


def test_rejects_k_that_is_not_a_multiple_of_16():
    qx = torch.zeros(2, 24, dtype=torch.uint8)
    s = torch.ones(2, 2).to(torch.float8_e4m3fn)
    with pytest.raises(AssertionError):
        blockwise_quantized_gemm_ref(qx, qx, s, s, torch.tensor(1.0), torch.tensor(1.0))


def test_out_dtype():
    y = s3_run(torch.randn(2, 16), torch.randn(3, 16), out_dtype=torch.bfloat16)
    assert y.dtype == torch.bfloat16


# ============================================================ 5. Random Hadamard transform

s4_TE_SIGNS = [1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1]


@pytest.mark.parametrize("n", [1, 2, 4, 16, 64])
def test_hadamard_is_orthogonal_with_entries_plus_minus_one_over_sqrt_n(n):
    H = build_hadamard_matrix(n, torch.float64)
    assert torch.allclose(H @ H.T, torch.eye(n, dtype=torch.float64), atol=1e-12), "H Hᵀ must be I: normalise by 1/√2 per level"
    assert torch.allclose(H.abs(), torch.full((n, n), n ** -0.5, dtype=torch.float64)), "entries must be ±1/√n"
    assert torch.allclose(H[0], H[0].abs()), "Sylvester construction: first row all positive"


def test_dtype_reaches_every_level_of_the_recursion():
    for dt in (torch.float64, torch.float16):
        assert build_hadamard_matrix(8, dt).dtype == dt, f"asked for {dt}, got {build_hadamard_matrix(8, dt).dtype} (blog bug)"


def test_rejects_sizes_that_are_not_powers_of_two():
    with pytest.raises(AssertionError):
        build_hadamard_matrix(12)


def test_sign_vector_is_the_fixed_transformer_engine_vector():
    s1, s2 = get_wgrad_sign_vector(), get_wgrad_sign_vector()
    assert s1.tolist() == s4_TE_SIGNS, "use NVIDIA's single hard-coded sign vector"
    assert torch.equal(s1, s2), "the signs must be the same on every call: both GEMM operands need the same H"


def test_randomised_matrix_is_diag_s_times_h_and_still_orthogonal():
    H = apply_rht(16, torch.float64)
    want = torch.diag(torch.tensor(s4_TE_SIGNS, dtype=torch.float64)) @ build_hadamard_matrix(16, torch.float64)
    assert torch.allclose(H, want), "apply_rht(randomize=True) = diag(s) @ H16"
    assert torch.allclose(H @ H.T, torch.eye(16, dtype=torch.float64), atol=1e-12)
    assert torch.equal(apply_rht(16, randomize=False), build_hadamard_matrix(16))


@pytest.mark.parametrize("M,N,K", [(16, 32, 64), (7, 5, 48)])
def test_rotation_cancels_inside_the_gemm(M, N, K):
    g = torch.Generator().manual_seed(K)
    A = torch.randn(M, K, generator=g, dtype=torch.float64)
    B = torch.randn(N, K, generator=g, dtype=torch.float64)
    HA, HB = apply_rht(16, torch.float64), apply_rht(16, torch.float64)
    got = rht_blocks(A, HA) @ rht_blocks(B, HB).T
    assert torch.allclose(got, A @ B.T, atol=1e-10), \
        f"(AH)(BH)ᵀ != ABᵀ, max err {(got - A @ B.T).abs().max():.2e}: same H for both, rotate along K"


def test_rotation_stays_inside_each_block_of_16():
    x = torch.zeros(2, 48, dtype=torch.float64)
    x[1, 20] = 1.0
    y = rht_blocks(x, apply_rht(16, torch.float64))
    nz = (y != 0).nonzero().tolist()
    assert all(r == 1 and 16 <= c < 32 for r, c in nz) and len(nz) == 16, "a value in block 1 of row 1 must spread over exactly that block"


def test_rht_blocks_works_on_any_leading_shape():
    x = torch.randn(2, 3, 32)
    H = apply_rht()
    assert torch.allclose(rht_blocks(x, H)[1, 2], rht_blocks(x[1, 2][None], H)[0])


def test_blog_toy_stats_reproduce():
    x = outlier_toy()
    a, b = compute_stats(x), compute_stats(x @ build_hadamard_matrix(64))
    assert abs(a["max/mean"] - 10.732) < 2e-3 and abs(b["max/mean"] - 2.452) < 2e-3, \
        f"max/mean {a['max/mean']:.3f} -> {b['max/mean']:.3f}, blog: 10.732 -> 2.452"
    assert abs(a["std"] - 1.615) < 1e-3 and abs(b["std"] - 1.615) < 1e-3, "std 1.615 both"
    assert abs(b["max"] - 3.397) < 1e-3


def test_rotation_keeps_energy_and_lowers_kurtosis():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(64, 256, generator=g, dtype=torch.float64)
    x[torch.rand(64, 256, generator=g) < 0.02] *= 20
    y = rht_blocks(x, apply_rht(16, torch.float64))
    assert torch.allclose((y ** 2).sum(-1), (x ** 2).sum(-1)), "an orthogonal map keeps the sum of squares"
    kurt = lambda t: ((t - t.mean()) ** 4).mean() / t.var() ** 2
    assert kurt(y) < kurt(x) / 3, f"kurtosis {kurt(x):.1f} -> {kurt(y):.1f}: mixing should make blocks more Gaussian"


# ============================================================ 6. Stochastic rounding

s5_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
s5_N = 200_000


def s5_neighbours_ref(v):
    a = abs(v)
    lo = max(g for g in s5_GRID.tolist() if g <= a)
    hi = min(g for g in s5_GRID.tolist() if g >= a)
    return lo, hi


def s5_draws(v, seed=0):
    return stochastic_round(torch.full((s5_N,), v), torch.Generator().manual_seed(seed))


def test_neighbours_bracket_the_value():
    a = torch.tensor([0.0, 0.1, 0.5, 0.7, 2.604, 3.0, 4.9, 6.0])
    lo, hi = fp4_neighbours(a)
    for v, l, h in zip(a.tolist(), lo.tolist(), hi.tolist()):
        assert l <= v <= h and l in s5_GRID.tolist() and h in s5_GRID.tolist(), f"{v}: ({l}, {h})"


def test_outputs_are_one_of_the_two_neighbours():
    for v in [0.1, -0.7, 2.604, -4.9, 5.5]:
        lo, hi = s5_neighbours_ref(v)
        out = set(s5_draws(v).abs().unique().tolist())
        assert out <= {lo, hi}, f"{v} rounded to {out}, allowed {{{lo}, {hi}}}"


def test_values_on_the_grid_never_move():
    x = torch.cat([s5_GRID, -s5_GRID]).repeat(1000)
    assert torch.equal(stochastic_round(x, torch.Generator().manual_seed(1)), x)


@pytest.mark.parametrize("v", [0.1, 0.2, 0.6, 1.2, 1.9, 2.604, 3.3, 4.9, 5.5, -0.1, -2.7, -5.1])
def test_unbiased_everywhere(v):
    lo, hi = s5_neighbours_ref(v)
    m = s5_draws(v).mean().item()
    assert abs(m - v) < 0.01 * (hi - lo) + 2e-3, f"E[SR({v})] = {m:.4f}"


def test_near_zero_values_sometimes_round_up_to_half():
    p = (s5_draws(0.1).abs() == 0.5).float().mean().item()
    assert abs(p - 0.2) < 0.005, f"P(0.1 -> 0.5) = {p:.4f}, want 0.2 (the blog's code always returns 0 here)"


def test_probability_uses_the_real_gap():
    p = (s5_draws(2.604) == 3.0).float().mean().item()
    assert abs(p - 0.604) < 0.005, f"P(2.604 -> 3) = {p:.4f}, want 0.604"
    p = (s5_draws(4.9) == 6.0).float().mean().item()
    assert abs(p - 0.45) < 0.005, f"P(4.9 -> 6) = {p:.4f}, want (4.9-4)/(6-4) = 0.45, not 0.9"


def test_same_generator_seed_same_result():
    x = torch.randn(1000).clamp(-6, 6)
    a = stochastic_round(x, torch.Generator().manual_seed(7))
    b = stochastic_round(x, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_rejects_values_outside_the_fp4_range():
    with pytest.raises(AssertionError):
        stochastic_round(torch.tensor([7.0]))


def test_rne_drifts_and_sr_does_not():
    x = torch.full((s5_N,), 2.604)
    sr = s5_draws(2.604).sum().item()
    rne = 3.0 * s5_N
    exact = x.sum().item()
    assert abs(sr - exact) < 0.01 * abs(rne - exact), f"SR sum off by {sr - exact:.0f}, RNE by {rne - exact:.0f}"


# ============================================================ 7. The NVFP4 linear layer: 2D weight blocks

s6_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def s6_rne(v):
    d = (v.abs()[..., None] - s6_GRID).abs()
    idx = torch.where(d == d.amin(-1, keepdim=True), torch.arange(8) % 2, 2).argmin(-1)
    return torch.copysign(s6_GRID[idx], v)


def s6_ref_fake_quant(x, ty, tx):
    """Independent reference: loop over tiles, fp64."""
    x = x.double()
    s_enc = 2688.0 / x.abs().max()
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], ty):
        for j in range(0, x.shape[1], tx):
            t = x[i:i + ty, j:j + tx]
            s_b = (t.abs().max() / 6 * s_enc).clamp(max=448).float().to(torch.float8_e4m3fn).double()
            out[i:i + ty, j:j + tx] = s6_rne((t / (s_b / s_enc)).clamp(-6, 6)) * (s_b / s_enc)
    return out


def s6_weights(M=32, N=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(M, N, generator=g) * torch.logspace(-1, 1, M)[:, None]


def test_1x16_tiles_match_the_reference():
    W = s6_weights()
    assert torch.allclose(nvfp4_fake_quant(W, (1, 16)).double(), s6_ref_fake_quant(W, 1, 16), atol=1e-6)


def test_16x16_tiles_match_the_reference():
    W = s6_weights(seed=1)
    got = nvfp4_fake_quant(W, (16, 16)).double()
    assert torch.allclose(got, s6_ref_fake_quant(W, 16, 16), atol=1e-6), "each 16x16 square of W must share one scale"


def test_one_e4m3_scale_per_256_weights():
    W = s6_weights(48, 32)
    _, enc, dec, _ = blockwise_quantize_nvfp4(W, (16, 16))
    assert dec.shape == (3, 2) and dec.dtype == torch.float8_e4m3fn, f"want (3, 2) e4m3, got {tuple(dec.shape)} {dec.dtype}"
    assert enc.shape == (3, 2)


def test_2d_quantisation_commutes_with_transpose():
    W = s6_weights(seed=2)
    a = nvfp4_fake_quant(W, (16, 16)).T
    b = nvfp4_fake_quant(W.T.contiguous(), (16, 16))
    assert torch.equal(a, b), f"Q(W)ᵀ != Q(Wᵀ) in {(a != b).sum()} entries: fprop and dgrad would see different s6_weights"


def test_1d_quantisation_does_not_commute():
    W = s6_weights(seed=3)
    a = nvfp4_fake_quant(W, (1, 16)).T
    b = nvfp4_fake_quant(W.T.contiguous(), (1, 16))
    assert (a != b).float().mean() > 0.2, "with 1x16 blocks the row and column blockings must disagree"


def test_2d_costs_some_accuracy():
    W = s6_weights(64, 64, seed=4)
    e1 = ((nvfp4_fake_quant(W, (1, 16)) - W) ** 2).mean()
    e2 = ((nvfp4_fake_quant(W, (16, 16)) - W) ** 2).mean()
    assert e2 > e1, f"one scale per 256 s6_weights should be coarser: mse 1x16 {e1:.4g}, 16x16 {e2:.4g}"


# ============================================================ 7. The NVFP4 linear layer: Fprop, Dgrad, Wgrad

s7_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
s7_TE_SIGNS = torch.tensor([1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1], dtype=torch.float64)


def s7_hadamard(n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0) / 2 ** 0.5
    return h


s7_H16 = torch.diag(s7_TE_SIGNS) @ s7_hadamard(16)


def s7_rot(x):
    M, K = x.shape
    return (x.double().reshape(M, K // 16, 16) @ s7_H16).reshape(M, K)


def s7_scaled_tiles(x, ty, tx):
    """Independent reference: per-tile (scaled values in [-6, 6], real scale)."""
    x = x.double()
    s_enc = 2688.0 / x.abs().max()
    v, s = torch.empty_like(x), torch.empty_like(x)
    for i in range(0, x.shape[0], ty):
        for j in range(0, x.shape[1], tx):
            t = x[i:i + ty, j:j + tx]
            s_b = (t.abs().max() / 6 * s_enc).clamp(max=448).float().to(torch.float8_e4m3fn).double() / s_enc
            v[i:i + ty, j:j + tx] = (t / s_b).clamp(-6, 6)
            s[i:i + ty, j:j + tx] = s_b
    return v, s


def s7_ref_rne(x, ty=1, tx=16):
    v, s = s7_scaled_tiles(x, ty, tx)
    d = (v.abs()[..., None] - s7_GRID).abs()
    idx = torch.where(d == d.amin(-1, keepdim=True), torch.arange(8) % 2, 2).argmin(-1)
    return torch.copysign(s7_GRID[idx], v) * s


def s7_ref_sr_mean(x):
    """E[SR quantisation] = the clamped scaled value times its scale."""
    v, s = s7_scaled_tiles(x, 1, 16)
    return v * s


def s7_data(T=32, K=32, N=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, K, generator=g), torch.randn(N, K, generator=g), torch.randn(T, N, generator=g)


def s7_rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def test_fprop_is_x_1x16_times_w_16x16_with_rne():
    x, w, _ = s7_data()
    y, wq = fprop(x, w)
    assert torch.allclose(wq.double(), s7_ref_rne(w, 16, 16), atol=1e-6), "W must be quantised in 16x16 tiles with RNE"
    assert torch.allclose(y.double(), s7_ref_rne(x) @ s7_ref_rne(w, 16, 16).T, atol=1e-4), \
        "y = Q_1x16(x) Q_16x16(W)ᵀ, both RNE, no rotation in the forward pass"


def test_dgrad_rounds_the_gradient_stochastically_and_reuses_the_forward_weight():
    x, w, _ = s7_data(seed=1)
    _, wq = fprop(x, w)
    dy = torch.full((32, 16), 0.04)
    dy[:, 0] = 1.0
    g = torch.Generator().manual_seed(0)
    mean = sum(dgrad(dy, wq, g) for _ in range(400)) / 400
    want = s7_ref_sr_mean(dy) @ s7_ref_rne(w, 16, 16)
    assert s7_rel(mean, want) < 0.03, \
        f"E[dx] off by {s7_rel(mean, want):.3f}: SR on ∂y (RNE would flush 0.04 to 0) and the same 16x16 Q(W) as fprop"


def test_wgrad_rotates_both_operands_along_tokens():
    x, _, dy = s7_data(T=64, seed=2)
    a, b = wgrad_operands(x, dy, torch.Generator().manual_seed(0))
    assert a.shape == (16, 64) and b.shape == (32, 64), f"a = Q(∂yᵀ H) (N, T), b = Q(xᵀ H) (K, T); got {tuple(a.shape)}, {tuple(b.shape)}"
    assert torch.allclose(b.double(), s7_ref_rne(s7_rot(x.T.contiguous())), atol=1e-5), "b = RNE NVFP4 of xᵀ rotated in 16-token blocks"
    assert s7_rel(a, s7_rot(dy.T.contiguous())) < 0.2 < s7_rel(a, dy.T), "a must be ∂yᵀ rotated by the same H"


def test_wgrad_gradient_operand_is_unbiased():
    x, _, dy = s7_data(T=64, seed=3)
    g = torch.Generator().manual_seed(1)
    mean = sum(wgrad_operands(x, dy, g)[0] for _ in range(300)) / 300
    want = s7_ref_sr_mean(s7_rot(dy.T.contiguous()))
    rne_err = (s7_ref_rne(s7_rot(dy.T.contiguous())) - want).abs().mean()
    assert (mean.double() - want).abs().mean() < 0.3 * rne_err, "the ∂y operand of Wgrad must use stochastic rounding"


def test_wgrad_is_close_to_the_exact_weight_gradient():
    x, _, dy = s7_data(T=128, seed=4)
    dw = wgrad(x, dy, torch.Generator().manual_seed(2))
    assert dw.shape == (16, 32)
    assert s7_rel(dw, dy.T @ x) < 0.2, f"relative error {s7_rel(dw, dy.T @ x):.3f}"


def test_module_backward_matches_the_parts():
    x, w, dy = s7_data(seed=5)
    layer = NVFP4Linear(32, 16, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        layer.weight.copy_(w)
    xr = x.clone().requires_grad_()
    y = layer(xr)
    y.backward(dy)
    g = torch.Generator().manual_seed(9)
    y_ref, wq = fprop(x, w)
    dx_ref = dgrad(dy, wq, g)
    dw_ref = wgrad(x, dy, g)
    assert torch.allclose(y, y_ref), "forward must be fprop"
    assert torch.allclose(xr.grad, dx_ref), "x.grad must be dgrad(∂y, Q(W)), drawn first from the layer's generator"
    assert torch.allclose(layer.weight.grad, dw_ref), "weight.grad must be wgrad(x, ∂y), drawn second"


def test_master_weights_and_gradients_stay_fp32():
    layer = NVFP4Linear(32, 16)
    x = torch.randn(16, 32)
    layer(x).sum().backward()
    assert layer.weight.dtype == torch.float32 and layer.weight.grad.dtype == torch.float32


def test_tiny_regression_trains():
    g = torch.Generator().manual_seed(0)
    teacher = torch.randn(16, 32, generator=g) / 32 ** 0.5
    layer = NVFP4Linear(32, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        layer.weight.zero_()
    opt = torch.optim.SGD(layer.parameters(), lr=0.3)
    losses = []
    for _ in range(150):
        x = torch.randn(64, 32, generator=g)
        loss = ((layer(x) - x @ teacher.T) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert last < 0.1 * first, f"loss {first:.3f} -> {last:.3f}"


def test_selective_precision_keeps_first_2_and_last_8_blocks_in_bf16():
    p = layer_precisions(62)
    assert p[:2] == ["bf16"] * 2 and p[-8:] == ["bf16"] * 8 and set(p[2:-8]) == {"nvfp4"}
    assert abs(p.count("bf16") / 62 - 0.16) < 0.01


def test_late_switch_to_bf16():
    assert precision_at(0, 10_000) == "nvfp4"
    assert precision_at(8_100, 10_000) == "nvfp4"
    assert precision_at(8_200, 10_000) == "bf16"
    assert precision_at(9_999, 10_000) == "bf16"


# ============================================================ 3. Two-level scaling: packing two codes per byte

def test_pack_puts_the_first_code_in_the_low_nibble():
    codes = torch.tensor([[1, 2, 15, 8]], dtype=torch.uint8)
    packed = pack_fp4(codes)
    assert packed.dtype == torch.uint8 and packed.tolist() == [[0x21, 0x8F]]


def test_unpack_inverts_pack_on_every_byte():
    every_byte = torch.arange(256, dtype=torch.uint8)[None]
    assert torch.equal(pack_fp4(unpack_fp4(every_byte)), every_byte)
    codes = torch.randint(0, 16, (4, 3, 32), dtype=torch.uint8)
    assert torch.equal(unpack_fp4(pack_fp4(codes)), codes)
    assert pack_fp4(codes).shape == (4, 3, 16)


# ============================================================ 7. The NVFP4 linear layer: converting a model

def s8_model():
    torch.manual_seed(0)
    block = lambda: nn.Sequential(nn.Linear(32, 32), nn.ReLU())
    return nn.Sequential(nn.Linear(32, 32), nn.ModuleList([block() for _ in range(10)]), nn.Linear(32, 16, bias=False))


def test_from_linear_copies_weights_and_bias():
    lin = nn.Linear(32, 16)
    layer = NVFP4Linear.from_linear(lin, precision="bf16")
    assert torch.equal(layer.weight, lin.weight) and torch.equal(layer.bias, lin.bias)
    assert layer.precision == "bf16"
    assert NVFP4Linear.from_linear(nn.Linear(32, 16, bias=False)).bias is None


def test_convert_replaces_every_linear_following_layer_precisions():
    model = s8_model()
    weights = [m.weight.detach().clone() for m in model.modules() if isinstance(m, nn.Linear)]
    model = convert_to_nvfp4(model)
    layers = [m for m in model.modules() if isinstance(m, (nn.Linear, NVFP4Linear))]
    assert len(layers) == 12 and all(isinstance(m, NVFP4Linear) for m in layers), "nested Linears must be replaced too"
    assert [m.precision for m in layers] == layer_precisions(12)
    assert all(torch.equal(m.weight, w) for m, w in zip(layers, weights))


def test_bf16_layers_run_a_plain_bf16_matmul():
    lin = nn.Linear(32, 16)
    layer = NVFP4Linear.from_linear(lin, precision="bf16")
    x = torch.randn(16, 32)
    ref = (x.bfloat16() @ lin.weight.bfloat16().T).float() + lin.bias
    assert torch.equal(layer(x), ref)


def test_bias_is_added_after_the_nvfp4_matmul():
    lin = nn.Linear(32, 16)
    with torch.no_grad():
        lin.bias.uniform_(-1, 1)
    layer = NVFP4Linear.from_linear(lin)
    x = torch.randn(16, 32)
    assert torch.allclose(layer(x), fprop(x, lin.weight.detach())[0] + lin.bias)


def test_set_precision_flips_every_layer():
    model = convert_to_nvfp4(s8_model())
    set_precision(model, "bf16")
    assert {m.precision for m in model.modules() if isinstance(m, NVFP4Linear)} == {"bf16"}


def test_layer_takes_batch_by_sequence_inputs():
    layer = NVFP4Linear(32, 16, generator=torch.Generator().manual_seed(0))
    x = torch.randn(2, 16, 32)
    y = layer(x)
    assert y.shape == (2, 16, 16)
    assert torch.allclose(y, layer(x.reshape(32, 32)).reshape(2, 16, 16))


# ============================================================ 0. the whole conversion

@pytest.fixture(scope="module")
def s0_run():
    return nvfp4_end_to_end(seed=0, steps=100)


def test_end_to_end_formats(s0_run):
    assert s0_run["e2m1"][:8].tolist() == s1_FP4_TABLE[:8] and s0_run["e4m3_max"] == 448.0


def test_end_to_end_storage_is_packed_bytes_plus_e4m3_scales(s0_run):
    r = s0_run
    assert r["packed"].dtype == torch.uint8 and r["packed"].shape == (32, 32)
    assert r["decode_scales"].dtype == torch.float8_e4m3fn and r["decode_scales"].shape == (32, 4)
    assert torch.equal(unpack_fp4(r["packed"]), r["codes"])
    assert torch.equal(r["x_hat"], nvfp4_fake_quant(r["x"]))


def test_end_to_end_gemm_and_rotation(s0_run):
    r = s0_run
    w_hat = nvfp4_fake_quant(r["w"])
    assert torch.allclose(r["y"], r["x_hat"] @ w_hat.T, rtol=1e-4, atol=1e-4)
    assert torch.allclose(r["y_rotated"], r["y_exact"], atol=1e-4)


def test_end_to_end_stochastic_rounding(s0_run):
    v = s0_run["dy_sr"]
    assert set(v.unique().tolist()) == {0.0, 0.5}
    assert abs(v.mean().item() - 0.1) < 0.03


def test_end_to_end_model_is_converted_trained_and_switched_to_bf16(s0_run):
    r = s0_run
    assert r["precisions"] == ["bf16", "nvfp4", "nvfp4", "bf16"]
    assert {m.precision for m in r["model"] if isinstance(m, NVFP4Linear)} == {"bf16"}, "the last 18% of steps run in BF16"
    first, last = sum(r["losses"][:10]) / 10, sum(r["losses"][-10:]) / 10
    assert last < 0.2 * first, f"loss {first:.3f} -> {last:.3f}"


def test_end_to_end_zero_point_step(s0_run):
    r = s0_run
    assert torch.equal(r["x_pos"], r["x"].clamp(min=0)), "step 5 quantises the ReLU of x"
    assert torch.allclose(r["x_pos_sym"], s3a_ref(r["x_pos"], True), atol=1e-5), "x_pos_sym: symmetric, z = 0"
    assert torch.allclose(r["x_pos_asym"], s3a_ref(r["x_pos"], False), atol=1e-5), "x_pos_asym: asymmetric, z from x_min"
    e_sym = (r["x_pos_sym"] - r["x_pos"]).pow(2).mean()
    e_asym = (r["x_pos_asym"] - r["x_pos"]).pow(2).mean()
    assert e_asym < e_sym, f"the zero point should lower the error on one-sided data: {e_asym:.4g} vs {e_sym:.4g}"


def test_end_to_end_fp8_per_tensor_cast(s0_run):
    r = s0_run
    assert r["x_fp8"].dtype == torch.float8_e4m3fn and r["x_fp8"].float().abs().max() == 448.0
    assert torch.equal(r["x_fp8"].float(), (r["x"] * (448 / r["x"].abs().max())).to(torch.float8_e4m3fn).float())
    assert torch.equal(r["x_fp8_hat"], r["x_fp8"].float() * r["x_scale_inv"])


def test_same_seed_same_run():
    a, b = nvfp4_end_to_end(seed=3, steps=5), nvfp4_end_to_end(seed=3, steps=5)
    assert a["losses"] == b["losses"]
