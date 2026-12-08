import pytest
import torch

from solution import (Linear, NVFP4BlockScaling, NVFP4Quantizer, NVFP4Tensor, QParams, _Linear, autocast,
                      dequantize_blocks, linear_backward, linear_forward, nvfp4_gemm, quantize_blocks,
                      te_linear_end_to_end)

r_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
r_SIGNS = [1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1]


def r_H():
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 16:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (torch.diag(torch.tensor(r_SIGNS, dtype=torch.float64)) @ h / 4).float()


def r_rot(x):
    M, K = x.shape
    return (x.reshape(M, K // 16, 16) @ r_H()).reshape(M, K)


def r_round(v, rounding, g):
    a = v.abs().double()
    if rounding == "rne":
        d = (a[..., None] - r_GRID).abs()
        best = d.amin(-1, keepdim=True)
        idx = torch.where(d <= best + 1e-12, torch.arange(8) % 2, 2).argmin(-1)
        out = r_GRID[idx]
    else:
        i = (torch.searchsorted(r_GRID, a, right=True) - 1).clamp(max=6)
        lo, hi = r_GRID[i], r_GRID[i + 1]
        u = torch.rand(v.shape, generator=g)
        out = torch.where(u < ((a - lo) / (hi - lo)).float(), hi, lo)
    return torch.copysign(out.float(), v)


def r_fake(x, ty=1, tx=16, rounding="rne", g=None):
    x = x.float()
    M, K = x.shape
    amax = x.abs().amax()
    s_enc = 6 * 448 / amax
    t = x.view(M // ty, ty, K // tx, tx)
    s = (t.abs().amax(dim=(1, 3)) / 6 * s_enc).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = r_round((t / (s / s_enc)[:, None, :, None]).clamp(-6, 6), rounding, g)
    return (q * (s / s_enc)[:, None, :, None]).reshape(M, K)


def r_data(M=32, K=64, N=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(M, K, generator=g), torch.randn(N, K, generator=g) / 8, torch.randn(M, N, generator=g) / 100


def close(a, b, tol=1e-5):
    return torch.allclose(a, b, rtol=tol, atol=tol * b.abs().max().item())


# ============================================================ 1. the recipe

def test_recipe_defaults_match_transformer_engine():
    r = NVFP4BlockScaling()
    assert r.fp4_quant_fwd_inp == QParams(random_hadamard_transform=True)
    assert r.fp4_quant_fwd_weight == QParams(fp4_2d_quantization=True)
    assert r.fp4_quant_bwd_grad == QParams(random_hadamard_transform=True, stochastic_rounding=True)


def test_disable_flags_turn_each_feature_off():
    r = NVFP4BlockScaling(disable_rht=True)
    assert not r.fp4_quant_fwd_inp.random_hadamard_transform and not r.fp4_quant_bwd_grad.random_hadamard_transform
    assert not NVFP4BlockScaling(disable_stochastic_rounding=True).fp4_quant_bwd_grad.stochastic_rounding
    assert not NVFP4BlockScaling(disable_2d_quantization=True).fp4_quant_fwd_weight.fp4_2d_quantization


# ============================================================ 2–3. NVFP4Tensor and the quantizer

def test_rowwise_input_is_1x16_rne_and_not_rotated():
    x, _, _ = r_data()
    qx = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_inp)(x)
    assert qx.rowwise_data.shape == (32, 32) and qx.rowwise_scale_inv.shape == (32, 4)
    assert qx.amax_rowwise == x.abs().amax()
    assert close(dequantize_blocks(*qx.rowwise()), r_fake(x))


def test_columnwise_is_the_transpose_rotated_then_quantised():
    x, _, _ = r_data()
    qx = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_inp)(x)
    assert qx.columnwise_data.shape == (64, 16) and qx.columnwise_scale_inv.shape == (64, 2)
    assert close(dequantize_blocks(*qx.columnwise()), r_fake(r_rot(x.T.contiguous())))


def test_columnwise_amax_is_taken_after_the_rotation():
    x, _, _ = r_data()
    x[3, 5] = 40.0
    qx = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_inp)(x)
    assert torch.allclose(qx.amax_columnwise, r_rot(x.T.contiguous()).abs().amax())
    assert qx.amax_columnwise < qx.amax_rowwise


def test_columnwise_without_rht_when_disabled():
    x, _, _ = r_data()
    qx = NVFP4Quantizer(NVFP4BlockScaling(disable_rht=True).fp4_quant_fwd_inp)(x)
    assert close(dequantize_blocks(*qx.columnwise()), r_fake(x.T.contiguous()))


def test_weight_2d_layouts_are_exact_transposes():
    _, w, _ = r_data()
    qw = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_weight)(w)
    assert qw.columnwise_data.shape == (64, 24)
    assert torch.equal(dequantize_blocks(*qw.columnwise()).T, dequantize_blocks(*qw.rowwise()))
    assert close(dequantize_blocks(*qw.rowwise()), r_fake(w, 16, 16))


def test_1d_weight_layouts_disagree():
    _, w, _ = r_data()
    qw = NVFP4Quantizer(NVFP4BlockScaling(disable_2d_quantization=True).fp4_quant_fwd_weight)(w)
    assert not torch.equal(dequantize_blocks(*qw.columnwise()).T, dequantize_blocks(*qw.rowwise()))


def test_dequantize_from_columnwise_undoes_the_rotation():
    x, _, _ = r_data()
    qx = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_inp)(x)
    qx.update_usage(rowwise_usage=False)
    ref = (r_fake(r_rot(x.T.contiguous())).reshape(64, 2, 16) @ r_H().T).reshape(64, 32).T
    assert qx.dequantize().shape == (32, 64) and close(qx.dequantize(), ref, 1e-4)


def test_usage_flags_skip_the_unneeded_copy():
    x, _, _ = r_data()
    p = NVFP4BlockScaling().fp4_quant_fwd_inp
    q = NVFP4Quantizer(p, rowwise=False)(x)
    assert q.rowwise_data is None and q.rowwise_scale_inv is None and q.amax_rowwise is None
    q = NVFP4Quantizer(p, columnwise=False)(x)
    assert q.columnwise_data is None and q.columnwise_scale_inv is None and q.amax_columnwise is None


def test_update_usage_discards_data_scales_and_amax():
    x, _, _ = r_data()
    q = NVFP4Quantizer(QParams())(x)
    q.update_usage(rowwise_usage=False)
    assert q.rowwise() == (None, None, None) and q.columnwise_data is not None
    q.update_usage(columnwise_usage=False)
    assert q.columnwise() == (None, None, None)


def test_gradient_quantiser_draws_rowwise_then_columnwise():
    _, _, dy = r_data()
    q = NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_bwd_grad, generator=torch.Generator().manual_seed(3))(dy)
    g = torch.Generator().manual_seed(3)
    row = r_fake(dy, rounding="sr", g=g)
    col = r_fake(r_rot(dy.T.contiguous()), rounding="sr", g=g)
    assert close(dequantize_blocks(*q.rowwise()), row) and close(dequantize_blocks(*q.columnwise()), col)


def test_input_is_not_modified():
    x, _, _ = r_data()
    x0 = x.clone()
    NVFP4Quantizer(NVFP4BlockScaling().fp4_quant_fwd_inp)(x)
    assert torch.equal(x, x0)


# ============================================================ 4. forward, backward, caching

def test_forward_is_fprop_from_rowwise_copies():
    x, w, _ = r_data()
    out, _ = linear_forward(x, w, NVFP4BlockScaling())
    assert close(out, r_fake(x) @ r_fake(w, 16, 16).T, 1e-4)


def test_forward_caches_only_the_columnwise_copies():
    x, w, _ = r_data()
    _, (qx, qw) = linear_forward(x, w, NVFP4BlockScaling())
    assert isinstance(qx, NVFP4Tensor) and isinstance(qw, NVFP4Tensor)
    assert qx.rowwise() == (None, None, None) and qw.rowwise() == (None, None, None)
    assert qx.columnwise_data is not None and qw.columnwise_data is not None


def test_forward_skips_copies_backward_will_not_use():
    x, w, _ = r_data()
    _, (qx, qw) = linear_forward(x, w, NVFP4BlockScaling(), needs_dgrad=False)
    assert qw.columnwise_data is None and qx.columnwise_data is not None
    _, (qx, qw) = linear_forward(x, w, NVFP4BlockScaling(), needs_wgrad=False)
    assert qx.columnwise_data is None and qw.columnwise_data is not None


def r_backward(x, w, dy, seed):
    g = torch.Generator().manual_seed(seed)
    dy_row = r_fake(dy, rounding="sr", g=g)
    dy_col = r_fake(r_rot(dy.T.contiguous()), rounding="sr", g=g)
    return dy_row @ r_fake(w, 16, 16), dy_col @ r_fake(r_rot(x.T.contiguous())).T


def test_dgrad_and_wgrad_match_the_recipe():
    x, w, dy = r_data(seed=1)
    _, saved = linear_forward(x, w, NVFP4BlockScaling())
    dx, dw = linear_backward(dy, saved, NVFP4BlockScaling(), torch.Generator().manual_seed(7))
    dx_ref, dw_ref = r_backward(x, w, dy, 7)
    assert dx.shape == (32, 64) and close(dx, dx_ref, 1e-4), "Dgrad = SR(∂y) rowwise × the saved 2D Q(W)"
    assert dw.shape == (48, 64) and close(dw, dw_ref, 1e-4), "Wgrad = SR(RHT ∂yᵀ) × RNE(RHT xᵀ), columnwise"


def test_backward_is_close_to_the_exact_gradients():
    x, w, dy = r_data(seed=2)
    _, saved = linear_forward(x, w, NVFP4BlockScaling())
    dx, dw = linear_backward(dy, saved, NVFP4BlockScaling(), torch.Generator().manual_seed(0))
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert rel(dx, dy @ w) < 0.3 and rel(dw, dy.T @ x) < 0.3


def test_backward_skips_unneeded_gemms():
    x, w, dy = r_data()
    _, saved = linear_forward(x, w, NVFP4BlockScaling(), needs_dgrad=False)
    dx, dw = linear_backward(dy, saved, NVFP4BlockScaling(), needs_dgrad=False)
    assert dx is None and dw is not None


def test_autograd_function_uses_forward_and_backward():
    x, w, dy = r_data(seed=3)
    xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
    y = _Linear.apply(xr, wr, NVFP4BlockScaling(), torch.Generator().manual_seed(4))
    y.backward(dy)
    out, saved = linear_forward(x, w, NVFP4BlockScaling())
    dx, dw = linear_backward(dy, saved, NVFP4BlockScaling(), torch.Generator().manual_seed(4))
    assert torch.equal(y, out) and torch.equal(xr.grad, dx) and torch.equal(wr.grad, dw)


def test_frozen_input_gets_no_gradient():
    x, w, dy = r_data()
    wr = w.clone().requires_grad_()
    _Linear.apply(x, wr, NVFP4BlockScaling(), None).backward(dy)
    assert wr.grad is not None and x.grad is None


# ============================================================ 5. autocast and Linear

def test_linear_is_a_plain_matmul_outside_autocast():
    layer = Linear(64, 48, bias=True)
    x = torch.randn(32, 64)
    assert torch.allclose(layer(x), x @ layer.weight.T + layer.bias)


def test_linear_inside_autocast_is_the_nvfp4_forward():
    layer = Linear(64, 48)
    x = torch.randn(2, 16, 64)
    with autocast(recipe=NVFP4BlockScaling()):
        y = layer(x)
    ref, _ = linear_forward(x.reshape(32, 64), layer.weight, NVFP4BlockScaling())
    assert y.shape == (2, 16, 48) and torch.allclose(y.reshape(32, 48), ref)


def test_autocast_restores_the_previous_state():
    layer = Linear(64, 48)
    x = torch.randn(32, 64)
    with autocast():
        with autocast(enabled=False):
            assert torch.allclose(layer(x), x @ layer.weight.T)
        assert not torch.allclose(layer(x), x @ layer.weight.T)
    assert torch.allclose(layer(x), x @ layer.weight.T)


def test_master_weights_and_gradients_stay_fp32():
    layer = Linear(64, 48)
    with autocast():
        layer(torch.randn(32, 64)).sum().backward()
    assert layer.weight.dtype == torch.float32 and layer.weight.grad.dtype == torch.float32


# ============================================================ 0. the whole flow

@pytest.fixture(scope="module")
def s0_run():
    return te_linear_end_to_end(seed=0, steps=100)


def test_end_to_end_quantises_both_layouts(s0_run):
    r = s0_run
    assert close(dequantize_blocks(*r["qx"].rowwise()), r_fake(r["x"]))
    assert close(dequantize_blocks(*r["qx"].columnwise()), r_fake(r_rot(r["x"].T.contiguous())))
    assert close(dequantize_blocks(*r["qw"].rowwise()), r_fake(r["w"], 16, 16))
    assert close(r["y"], r_fake(r["x"]) @ r_fake(r["w"], 16, 16).T, 1e-4)


def test_end_to_end_forward_backward(s0_run):
    r = s0_run
    qx, qw = r["saved"]
    assert qx.rowwise_data is None and qw.rowwise_data is None
    assert torch.allclose(r["out"], r["y"])
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert rel(r["dx"], r["dy"] @ r["w"]) < 0.3 and rel(r["dw"], r["dy"].T @ r["x"]) < 0.3


def test_end_to_end_trains_under_autocast(s0_run):
    losses = s0_run["losses"]
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert last < 0.2 * first, f"loss {first:.3f} -> {last:.3f}"


def test_same_seed_same_run():
    a, b = te_linear_end_to_end(seed=3, steps=5), te_linear_end_to_end(seed=3, steps=5)
    assert a["losses"] == b["losses"] and torch.equal(a["layer"].weight, b["layer"].weight)


def test_bias_and_3d_input_backward_under_autocast():
    g = torch.Generator().manual_seed(0)
    layer = Linear(64, 48, bias=True, generator=g)
    g_ref = torch.Generator()
    g_ref.set_state(g.get_state())
    x = torch.randn(2, 16, 64, requires_grad=True)
    dy = torch.randn(2, 16, 48) / 100
    with autocast():
        y = layer(x)
    y.backward(dy)
    _, saved = linear_forward(x.detach().reshape(32, 64), layer.weight.detach(), NVFP4BlockScaling())
    dx, dw = linear_backward(dy.reshape(32, 48), saved, NVFP4BlockScaling(), g_ref)
    assert x.grad.shape == (2, 16, 64) and torch.allclose(x.grad.reshape(32, 64), dx)
    assert torch.allclose(layer.weight.grad, dw)
    assert torch.allclose(layer.bias.grad, dy.sum(dim=(0, 1)))
