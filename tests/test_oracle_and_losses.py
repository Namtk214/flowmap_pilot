"""Gate G0 tests: NumPy oracle parity, FP64 gradcheck, permutation, scaling, clones, and gradient combination."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pilot.losses import combine_group_gradients, diversity_loss, diversity_loss_with_diagnostics
from tests.flowmap_checks import bures, centered


def test_appendix_oracle_script_passes():
    oracle = Path(__file__).parent / "flowmap_checks.py"
    proc = subprocess.run([sys.executable, str(oracle)], capture_output=True, text=True, check=True)
    assert "PASS:" in proc.stdout


def test_pytorch_matches_numpy_oracle_100_random_fp64():
    rng = np.random.default_rng(20261219)
    for _ in range(100):
        # M7: same feature dim d=19
        h_np = rng.normal(size=(8, 19))
        ref_np = rng.normal(size=(8, 19))
        m7_oracle = bures(h_np, ref_np, mode="cov", scale=1.0)
        m7_torch = diversity_loss(
            "M7",
            torch.from_numpy(h_np).to(torch.float64),
            torch.from_numpy(ref_np).to(torch.float64),
            eps=1e-8,
        ).item()
        assert np.isclose(m7_torch, m7_oracle, atol=1e-7, rtol=1e-5)

        # M10: cross-space d_h=17, d_ref=29, with H0 scale matching
        h10_np = rng.normal(size=(8, 17))
        h0_np = rng.normal(size=(8, 17)) * 0.5 + 0.3
        dref_np = rng.normal(size=(8, 29))
        xh0 = centered(h0_np)
        yd = centered(dref_np)
        scale = float((xh0 * xh0).sum() / ((yd * yd).sum() + 1e-8))
        m10_oracle = bures(h10_np, dref_np, mode="gram", scale=scale)
        m10_torch, diag = diversity_loss_with_diagnostics(
            "M10",
            torch.from_numpy(h10_np).to(torch.float64),
            torch.from_numpy(dref_np).to(torch.float64),
            h0=torch.from_numpy(h0_np).to(torch.float64),
            eps=1e-8,
        )
        assert np.isclose(m10_torch.item(), m10_oracle, atol=1e-7, rtol=1e-5)
        assert np.isclose(diag.trace_y, (xh0 * xh0).sum(), rtol=1e-5, atol=1e-7)


def test_m10_scales_y_after_normalization_not_before():
    """Verify M10 scales Y after row L2-normalization (scaling raw ref before normalization would cancel out)."""
    rng = np.random.default_rng(123)
    h = torch.from_numpy(rng.normal(size=(8, 16))).double()
    dref = torch.from_numpy(rng.normal(size=(8, 24))).double()
    # Construct two h0 with very different Gram traces (spread vs concentrated around a unit axis)
    h0_spread = torch.eye(8, 16, dtype=torch.float64)
    base_dir = torch.zeros(1, 16, dtype=torch.float64)
    base_dir[0, 0] = 1.0
    h0_tight = base_dir + 0.05 * torch.from_numpy(rng.normal(size=(8, 16))).double()

    loss_spread, d_spread = diversity_loss_with_diagnostics("M10", h, dref, h0=h0_spread)
    loss_tight, d_tight = diversity_loss_with_diagnostics("M10", h, dref, h0=h0_tight)

    # Multiplying raw dref by 100x must NOT change M10 loss (proves ref is normalized first, then Y scaled).
    loss_scaled_raw, _ = diversity_loss_with_diagnostics("M10", h, dref * 100.0, h0=h0_spread)
    assert abs(loss_spread.item() - loss_scaled_raw.item()) < 1e-12
    # Different H0 traces must change scaled trace_y and therefore M10 loss!
    assert d_spread.trace_y > 5.0 * d_tight.trace_y
    assert abs(loss_spread.item() - loss_tight.item()) > 1e-2


def test_gradcheck_fp64_m7_and_m10():
    """FP64 autograd gradcheck at non-degenerate full-rank points."""
    torch.manual_seed(7)
    h7 = torch.randn(8, 13, dtype=torch.float64, requires_grad=True)
    ref7 = torch.randn(8, 13, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: diversity_loss("M7", x, ref7, eps=1e-8),
        (h7,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    h10 = torch.randn(8, 11, dtype=torch.float64, requires_grad=True)
    ref10 = torch.randn(8, 15, dtype=torch.float64)
    h0 = torch.randn(8, 11, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: diversity_loss("M10", x, ref10, h0=h0, eps=1e-8),
        (h10,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_inactive_when_branches_equal_and_permutations():
    torch.manual_seed(42)
    h = torch.randn(8, 16, dtype=torch.float64)
    ref_other = torch.randn(8, 20, dtype=torch.float64)

    # Identical branches -> loss ~ 0
    assert diversity_loss("M7", h, h).item() < 1e-10
    assert diversity_loss("M10", h, h, h0=h).item() < 1e-10

    # Simultaneous permutation preserves both M7 and M10
    perm = torch.tensor([3, 0, 7, 2, 5, 1, 6, 4])
    ref_same_dim = torch.randn(8, 16, dtype=torch.float64)
    l7_orig = diversity_loss("M7", h, ref_same_dim).item()
    l7_perm = diversity_loss("M7", h[perm], ref_same_dim[perm]).item()
    assert abs(l7_orig - l7_perm) < 1e-10

    l10_orig = diversity_loss("M10", h, ref_other, h0=ref_same_dim).item()
    l10_perm = diversity_loss("M10", h[perm], ref_other[perm], h0=ref_same_dim[perm]).item()
    assert abs(l10_orig - l10_perm) < 1e-10

    # Reference-only permutation changes Gram (M10), while covariance (M7) is slot-order invariant
    l7_ref_only = diversity_loss("M7", h, ref_same_dim[perm]).item()
    assert abs(l7_orig - l7_ref_only) < 1e-10

    l10_ref_only = diversity_loss("M10", h, h[perm], h0=h).item()
    assert l10_ref_only > 1e-2


def test_all_clone_and_degenerate_reference_errors():
    torch.manual_seed(9)
    ref = torch.randn(8, 16, dtype=torch.float64)
    h_clone = torch.ones(8, 16, dtype=torch.float64)

    # All-clone guided features should yield loss ~ 1 (valid, finite)
    l_m7 = diversity_loss("M7", h_clone, ref).item()
    l_m10 = diversity_loss("M10", h_clone, ref, h0=ref).item()
    assert np.isclose(l_m7, 1.0, atol=1e-6)
    assert np.isclose(l_m10, 1.0, atol=1e-6)

    # Degenerate reference (all identical rows or zeros) MUST raise clear ValueError
    with pytest.raises(ValueError, match="Degenerate reference"):
        diversity_loss("M7", ref, h_clone)
    with pytest.raises(ValueError, match="Degenerate reference"):
        diversity_loss("M10", ref, h_clone, h0=ref)
    with pytest.raises(ValueError, match="Degenerate H0 reference"):
        diversity_loss("M10", ref, ref, h0=h_clone)
    with pytest.raises(ValueError, match="Degenerate reference"):
        diversity_loss("M7", ref, torch.zeros_like(ref))


def test_ascent_direction_on_linear_reward_and_gating():
    torch.manual_seed(11)
    w = torch.randn(8, 4, 4, 4)
    z = torch.randn(8, 4, 4, 4, requires_grad=True)
    # Linear reward r(z) = sum_slots <w_i, z_i>
    r = (w * z).sum(dim=(1, 2, 3))
    gR = torch.autograd.grad(r.sum(), z)[0]
    gD = torch.zeros_like(gR)

    comb = combine_group_gradients(gR, gD, loss_value=0.0, beta=0.3, loss_gate=1e-6, eps=1e-8)
    assert comb.scale_a == 0.0
    assert comb.diversity_active is False

    # FMRG-J update: z_next = z - dt * (u + step_size * g_min), with u=0 -> z + dt * step_size * gR
    dt = 0.1
    step_size = 1.0
    z_next = z.detach() - dt * (step_size * comb.g_min)
    r_before = (w * z.detach()).sum(dim=(1, 2, 3))
    r_after = (w * z_next).sum(dim=(1, 2, 3))
    assert (r_after > r_before).all()

    # Active gating when loss > 1e-6 and RMS(gD) > 1e-8
    gD_active = torch.randn_like(gR) * 0.01
    comb_act = combine_group_gradients(gR, gD_active, loss_value=0.1, beta=0.3, loss_gate=1e-6, eps=1e-8)
    assert comb_act.diversity_active is True
    expected_a = comb_act.rms_gR / comb_act.rms_gD
    assert np.isclose(comb_act.scale_a, expected_a, rtol=1e-6)
    expected_g_ascent = gR - 0.3 * expected_a * gD_active
    assert torch.allclose(comb_act.g_ascent, expected_g_ascent, atol=1e-6)
    assert torch.allclose(comb_act.g_min, -expected_g_ascent, atol=1e-6)

    # Gate off when loss <= 1e-6 even if gD is nonzero
    comb_gated = combine_group_gradients(gR, gD_active, loss_value=1e-6, beta=0.3, loss_gate=1e-6, eps=1e-8)
    assert comb_gated.scale_a == 0.0
    assert comb_gated.diversity_active is False

    # Non-finite gradient must halt batch with FloatingPointError
    bad = gR.clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        combine_group_gradients(bad, gD_active, loss_value=0.1)
