"""PyTorch Bures diversity losses (M7 covariance / M10 Gram) and group RMS gradient balancer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_Q_BASIS_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_centering_basis(k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached reduced orthonormal basis Q of shape [k, k-1] spanning the zero-mean subspace."""
    key = (int(k), str(device), dtype)
    q = _Q_BASIS_CACHE.get(key)
    if q is None:
        eye = torch.eye(k, device=device, dtype=dtype)
        q = torch.linalg.qr((eye - 1.0 / k)[:, :-1], mode="reduced").Q
        _Q_BASIS_CACHE[key] = q
    return q


def _autocast_disabled_ctx(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    # Fallback context for other devices (e.g. mps) where amp autocast may differ
    from contextlib import nullcontext

    return nullcontext()


@dataclass
class DiversityDiagnostics:
    method: str
    raw_loss: float
    clamped_loss: float
    trace_x: float
    trace_y: float
    trace_h0: Optional[float]
    trace_dref_raw: Optional[float]
    scale_ratio: float
    singular_values: List[float]


def diversity_loss_with_diagnostics(
    method: str,
    h: torch.Tensor,
    ref: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    neg_tolerance: float = -1e-4,
) -> Tuple[torch.Tensor, DiversityDiagnostics]:
    """Compute M7 (covariance Bures) or M10 (Gram Bures) diversity loss with diagnostics.

    Matches Section 7 reference kernel exactly:
      - Runs outside autocast in FP32 (or FP64 when h is FP64 for gradcheck).
      - Expects pooled features [K=8, d] (L2-normalized internally; do NOT pre-center).
      - Always detaches `ref` and `h0`.
      - For M10, scales reference Y AFTER normalization using sqrt(tr(G_H0) / (tr(G_Dref) + eps)).
      - Raises ValueError on degenerate reference (tr(Y^T Y) <= eps or non-finite) or raw < -1e-4.
    """
    if h.ndim != 2 or ref.ndim != 2:
        raise ValueError(f"Expected 2D [K, d] features, got h={tuple(h.shape)}, ref={tuple(ref.shape)}")
    k = int(h.shape[0])
    if k != 8 or int(ref.shape[0]) != k:
        raise ValueError(f"Expected K=8 particles for both h and ref, got h={k}, ref={ref.shape[0]}")
    if method not in {"M7", "M10"}:
        raise ValueError(f"Unsupported diversity loss method: {method!r}")
    if method == "M7" and h.shape[1] != ref.shape[1]:
        raise ValueError(f"M7 requires matching feature dims, got h={h.shape[1]} vs ref={ref.shape[1]}")
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite values in guided feature tensor h.")

    dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    inv_sqrt_km1 = 1.0 / math.sqrt(k - 1)

    with _autocast_disabled_ctx(h.device):
        q = _get_centering_basis(k, h.device, dtype)

        def factor(a: torch.Tensor) -> torch.Tensor:
            a_cast = F.normalize(a.to(device=h.device, dtype=dtype), dim=-1, eps=1e-12)
            return (q.T @ a_cast) * inv_sqrt_km1

        x = factor(h)

        trace_h0_val: Optional[float] = None
        trace_dref_raw_val: Optional[float] = None
        scale_ratio_val = 1.0

        with torch.no_grad():
            ref_det = ref.detach()
            if not torch.isfinite(ref_det).all():
                raise ValueError("Degenerate reference: non-finite values in reference features.")
            y = factor(ref_det)
            ty_raw = y.square().sum()
            if not torch.isfinite(ty_raw) or float(ty_raw.item()) <= eps:
                raise ValueError("Degenerate reference: inspect cache before scoring")

            if method == "M10":
                if h0 is None:
                    raise ValueError("M10 requires h0 reference tensor from M0 at the same step.")
                h0_det = h0.detach()
                if h0_det.ndim != 2 or int(h0_det.shape[0]) != k or not torch.isfinite(h0_det).all():
                    raise ValueError("Degenerate h0 reference: inspect cache before scoring")
                y_h0 = factor(h0_det)
                tr_h0 = y_h0.square().sum()
                if not torch.isfinite(tr_h0) or float(tr_h0.item()) <= eps:
                    raise ValueError("Degenerate H0 reference: inspect cache before scoring")
                scale = tr_h0 / (ty_raw + eps)
                y = y * scale.sqrt()
                trace_h0_val = float(tr_h0.item())
                trace_dref_raw_val = float(ty_raw.item())
                scale_ratio_val = float(scale.item())

            ty = y.square().sum()
            if not torch.isfinite(ty) or float(ty.item()) <= eps:
                raise ValueError("Degenerate reference: inspect cache before scoring")

            if method == "M10":
                w, v = torch.linalg.eigh(y @ y.T)
                w_sqrt = w.clamp_min(0.0).sqrt()[:, None]
                vt = v.T

        if method == "M7":
            cross = x @ y.T
        else:
            cross = w_sqrt * (vt @ x)

        svals = torch.linalg.svdvals(cross)
        tx = x.square().sum()
        raw = (tx + ty - 2.0 * svals.sum()) / (ty + eps)

        if not torch.isfinite(raw):
            raise ValueError("Non-finite raw diversity loss.")
        raw_float = float(raw.item())
        if raw_float < neg_tolerance:
            raise ValueError(
                f"Raw diversity loss {raw_float:.6e} < {neg_tolerance:.1e} for {method}; "
                "investigate numerical instability rather than silently clamping."
            )

        clamped = raw.clamp_min(0.0)
        diag = DiversityDiagnostics(
            method=method,
            raw_loss=raw_float,
            clamped_loss=float(clamped.item()),
            trace_x=float(tx.item()),
            trace_y=float(ty.item()),
            trace_h0=trace_h0_val,
            trace_dref_raw=trace_dref_raw_val,
            scale_ratio=scale_ratio_val,
            singular_values=[float(s) for s in svals.detach().cpu().tolist()],
        )
        return clamped, diag


def diversity_loss(
    method: str,
    h: torch.Tensor,
    ref: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Reference PyTorch Bures diversity loss matching Section 7 signature."""
    loss, _ = diversity_loss_with_diagnostics(method=method, h=h, ref=ref, h0=h0, eps=eps)
    return loss


@dataclass
class CombinedGradientResult:
    g_ascent: torch.Tensor       # gR - beta * a * gD (direction maximizing R and minimizing L_div)
    g_min: torch.Tensor          # -gR + beta * a * gD (minimization gradient for FMRG-J branch)
    rms_gR: float
    rms_gD: float
    scale_a: float
    diversity_active: bool
    norm_before: float
    norm_after: float
    norm_ratio: float
    cosine_gR_neg_gD: Optional[float]


def combine_group_gradients(
    gR: torch.Tensor,
    gD: torch.Tensor,
    loss_value: float,
    beta: float = 0.3,
    loss_gate: float = 1e-6,
    eps: float = 1e-8,
) -> CombinedGradientResult:
    """Combine group reward ascent gradient `gR` and diversity loss gradient `gD`.

    Implements Section 3 & 6.2:
      - `a = stopgrad(RMS(gR) / max(RMS(gD), eps))` computed across all 8 particles together.
      - If `loss_value <= loss_gate` or `RMS(gD) <= eps`, sets `a = 0` to avoid amplifying noise.
      - Ascent direction: `gR - beta * a * gD`.
      - Minimization branch gradient (for FMRG-J): `-gR + beta * a * gD`.
      - Halts immediately with FloatingPointError if any gradient entry is non-finite.
    """
    if gR.shape != gD.shape:
        raise ValueError(f"Gradient shape mismatch: gR={tuple(gR.shape)} vs gD={tuple(gD.shape)}")
    if not torch.isfinite(gR).all():
        raise FloatingPointError("Non-finite values in reward gradient gR; halting batch.")
    if not torch.isfinite(gD).all():
        raise FloatingPointError("Non-finite values in diversity gradient gD; halting batch.")

    gR_f = gR.detach().float()
    gD_f = gD.detach().float()

    rms_gR = float(torch.sqrt(gR_f.square().mean()).item())
    rms_gD = float(torch.sqrt(gD_f.square().mean()).item())

    if float(loss_value) <= float(loss_gate) or rms_gD <= float(eps):
        scale_a = 0.0
        diversity_active = False
    else:
        scale_a = float(rms_gR / max(rms_gD, float(eps)))
        diversity_active = bool(beta > 0.0 and scale_a > 0.0)

    g_ascent = gR_f - (float(beta) * scale_a) * gD_f
    g_min = -g_ascent

    if not torch.isfinite(g_ascent).all():
        raise FloatingPointError("Non-finite values in combined gradient; halting batch.")

    norm_before = float(torch.linalg.vector_norm(gR_f).item())
    norm_after = float(torch.linalg.vector_norm(g_ascent).item())
    norm_ratio = float(norm_after / max(norm_before, float(eps)))

    norm_gD = float(torch.linalg.vector_norm(gD_f).item())
    if norm_before > 1e-12 and norm_gD > 1e-12:
        cos_val = float(torch.sum(gR_f * (-gD_f)).item() / (norm_before * norm_gD))
    else:
        cos_val = None

    return CombinedGradientResult(
        g_ascent=g_ascent.to(dtype=gR.dtype),
        g_min=g_min.to(dtype=gR.dtype),
        rms_gR=rms_gR,
        rms_gD=rms_gD,
        scale_a=scale_a,
        diversity_active=diversity_active,
        norm_before=norm_before,
        norm_after=norm_after,
        norm_ratio=norm_ratio,
        cosine_gR_neg_gD=cos_val,
    )
