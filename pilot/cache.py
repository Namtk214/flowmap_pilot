"""Per-prompt M0 reference cache (H0, D0_final, times, optional diagnostic latents)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from pilot.storage import (
    atomic_write_json,
    atomic_write_safetensors,
    load_safetensors,
    sha256_file,
)


@dataclass
class M0RefCache:
    prompt_id: str
    cache_fingerprint: str
    H0: torch.Tensor               # [J, K, dH], float32 detached
    D0_final: torch.Tensor         # [K, dD], float32 detached
    times: torch.Tensor            # [J, 3], float32 [t_cur, t_next_solver, target_of_lookahead]
    meta: Dict[str, Any]
    z_pre_corr: Optional[torch.Tensor] = None  # optional [J, K, C, H_lat, W_lat] for 2-prompt checks


def ref_cache_paths(run_dir: Path, prompt_id: str) -> tuple[Path, Path]:
    base = run_dir / "cache" / prompt_id
    return base / "ref.safetensors", base / "ref_meta.json"


def save_m0_ref_cache(
    run_dir: Path,
    prompt_id: str,
    cache_fingerprint: str,
    noise_sha256: str,
    H0: torch.Tensor,
    D0_final: torch.Tensor,
    times: torch.Tensor,
    schedule_trace: List[Dict[str, Any]],
    hook_info: Dict[str, Any],
    extra_ref_cost: Dict[str, Any],
    z_pre_corr: Optional[torch.Tensor] = None,
) -> M0RefCache:
    """Persist detached M0 reference tensors and metadata atomically."""
    h0_det = H0.detach().cpu().to(torch.float32).contiguous()
    d0_det = D0_final.detach().cpu().to(torch.float32).contiguous()
    times_det = times.detach().cpu().to(torch.float32).contiguous()

    if h0_det.ndim != 3:
        raise ValueError(f"Expected H0 [J, K, dH], got {tuple(h0_det.shape)}")
    if d0_det.ndim != 2 or d0_det.shape[0] != h0_det.shape[1]:
        raise ValueError(f"Expected D0_final [K, dD] matching K={h0_det.shape[1]}, got {tuple(d0_det.shape)}")
    if times_det.ndim != 2 or times_det.shape != (h0_det.shape[0], 3):
        raise ValueError(f"Expected times [J, 3] with J={h0_det.shape[0]}, got {tuple(times_det.shape)}")
    if not (torch.isfinite(h0_det).all() and torch.isfinite(d0_det).all() and torch.isfinite(times_det).all()):
        raise ValueError("Refusing to cache non-finite M0 reference tensors.")

    tensors: Dict[str, torch.Tensor] = {
        "H0": h0_det,
        "D0_final": d0_det,
        "times": times_det,
    }
    z_det = None
    if z_pre_corr is not None:
        z_det = z_pre_corr.detach().cpu().to(torch.float32).contiguous()
        tensors["z_pre_corr"] = z_det

    ref_path, meta_path = ref_cache_paths(run_dir, prompt_id)
    ref_sha = atomic_write_safetensors(
        ref_path,
        tensors,
        metadata={
            "prompt_id": prompt_id,
            "cache_fingerprint": cache_fingerprint,
            "noise_sha256": noise_sha256,
        },
    )

    meta: Dict[str, Any] = {
        "schema": "m0_ref_cache_v1",
        "prompt_id": prompt_id,
        "cache_fingerprint": cache_fingerprint,
        "noise_sha256": noise_sha256,
        "ref_safetensors_sha256": ref_sha,
        "J": int(h0_det.shape[0]),
        "k": int(h0_det.shape[1]),
        "dH": int(h0_det.shape[2]),
        "dD": int(d0_det.shape[1]),
        "has_z_pre_corr": z_det is not None,
        "hook_info": hook_info,
        "schedule_trace": schedule_trace,
        "extra_ref_cost": extra_ref_cost,
    }
    atomic_write_json(meta_path, meta)

    return M0RefCache(
        prompt_id=prompt_id,
        cache_fingerprint=cache_fingerprint,
        H0=h0_det,
        D0_final=d0_det,
        times=times_det,
        meta=meta,
        z_pre_corr=z_det,
    )


def load_m0_ref_cache(
    run_dir: Path,
    prompt_id: str,
    expected_fingerprint: str,
    expected_noise_sha256: Optional[str] = None,
) -> Optional[M0RefCache]:
    """Load and verify cached M0 references; returns None if absent or invalidated."""
    ref_path, meta_path = ref_cache_paths(run_dir, prompt_id)
    if not (ref_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if meta.get("prompt_id") != prompt_id:
        return None
    if meta.get("cache_fingerprint") != expected_fingerprint:
        return None
    if expected_noise_sha256 is not None and meta.get("noise_sha256") != expected_noise_sha256:
        return None
    if sha256_file(ref_path) != meta.get("ref_safetensors_sha256"):
        return None

    try:
        tensors = load_safetensors(ref_path)
    except Exception:
        return None

    for req_key in ("H0", "D0_final", "times"):
        if req_key not in tensors:
            return None

    h0 = tensors["H0"].detach().to(torch.float32)
    d0 = tensors["D0_final"].detach().to(torch.float32)
    times = tensors["times"].detach().to(torch.float32)
    if not (torch.isfinite(h0).all() and torch.isfinite(d0).all() and torch.isfinite(times).all()):
        return None
    if h0.requires_grad or d0.requires_grad or times.requires_grad:
        return None

    z_pre = tensors.get("z_pre_corr")
    if z_pre is not None:
        z_pre = z_pre.detach().to(torch.float32)

    return M0RefCache(
        prompt_id=prompt_id,
        cache_fingerprint=expected_fingerprint,
        H0=h0,
        D0_final=d0,
        times=times,
        meta=meta,
        z_pre_corr=z_pre,
    )
