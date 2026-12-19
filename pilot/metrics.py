"""Statistical evaluation metrics, LOO sensitivity, correlations, and paired bootstrap."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata, spearmanr


def compute_true_median(values: Sequence[float]) -> float:
    """True statistical median (average of two middle values for even N)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def select_winner_slot(rewards: Sequence[float]) -> int:
    """Argmax slot index; ties deterministically choose the lowest slot index."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Invalid rewards array for winner selection.")
    return int(np.argmax(arr))


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation returning NaN for constant or too-short inputs."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError(f"Mismatched shapes for Spearman: {xa.shape} vs {ya.shape}")
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 2 or np.ptp(xa) == 0.0 or np.ptp(ya) == 0.0:
        return float("nan")
    val = float(spearmanr(xa, ya).statistic)
    return val if np.isfinite(val) else float("nan")


def build_distance_matrix(
    pair_rows: Sequence[Tuple[int, int, float]],
    k: int = 8,
) -> np.ndarray:
    """Build symmetric [K, K] distance matrix with zero diagonal from i<j pair rows."""
    mat = np.zeros((k, k), dtype=np.float64)
    seen = set()
    for i, j, d in pair_rows:
        ii, jj = int(i), int(j)
        if not (0 <= ii < jj < k):
            raise ValueError(f"Expected 0 <= i < j < {k}, got ({ii}, {jj})")
        if (ii, jj) in seen:
            raise ValueError(f"Duplicate pair ({ii}, {jj})")
        seen.add((ii, jj))
        val = float(d)
        mat[ii, jj] = val
        mat[jj, ii] = val
    expected_pairs = k * (k - 1) // 2
    if len(seen) != expected_pairs:
        raise ValueError(f"Incomplete distance matrix: got {len(seen)} pairs, expected {expected_pairs}")
    return mat


def per_prompt_group_metrics(
    reward: Sequence[float],
    dist: np.ndarray,
    rho: float,
    held: Optional[Dict[str, Sequence[float]]] = None,
    png_shas: Optional[Sequence[str]] = None,
    winner_slot_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute per-prompt Group8 + locked Top1 + LOO metrics matching Section 10 oracle."""
    r = np.asarray(reward, dtype=np.float64)
    d = np.asarray(dist, dtype=np.float64)
    n = len(r)
    if (
        n < 3
        or r.shape != (n,)
        or d.shape != (n, n)
        or not np.isfinite(r).all()
        or not np.isfinite(d).all()
        or not np.allclose(d, d.T, atol=1e-7)
        or not np.allclose(d.diagonal(), 0.0, atol=1e-7)
    ):
        raise ValueError("Invalid group inputs for per_prompt_group_metrics.")

    best = int(winner_slot_override) if winner_slot_override is not None else select_winner_slot(r)
    iu = np.triu_indices(n, 1)
    pairs = d[iu]
    min_pair_idx = int(np.argmin(pairs))
    closest_pair = (int(iu[0][min_pair_idx]), int(iu[1][min_pair_idx]))

    nearest = np.min(np.where(np.eye(n, dtype=bool), np.inf, d), axis=1)
    mean_to_others = d.sum(axis=1) / float(n - 1)

    sat = float(np.mean(r >= rho)) if np.isfinite(rho) else float("nan")
    all_sat = float(r.min() >= rho) if np.isfinite(rho) else float("nan")

    dup_rate = float("nan")
    unique_hashes = None
    if png_shas is not None and len(png_shas) == n:
        dup_pairs = 0
        total_pairs = n * (n - 1) // 2
        for a_i in range(n):
            for b_i in range(a_i + 1, n):
                if png_shas[a_i] == png_shas[b_i]:
                    dup_pairs += 1
        dup_rate = float(dup_pairs / total_pairs)
        unique_hashes = int(len(set(png_shas)))

    out: Dict[str, Any] = {
        "slot": best,
        "top1": float(r[best]),
        "mean": float(r.mean()),
        "worst": float(r.min()),
        "sat": sat,
        "all_sat": all_sat,
        "diversity": float(pairs.mean()),
        "minimum": float(pairs.min()),
        "closest_pair_i": closest_pair[0],
        "closest_pair_j": closest_pair[1],
        "nn": float(nearest.mean()),
        "nn_min": float(nearest.min()),
        "within": safe_spearman(r, mean_to_others),
        "near_corr": safe_spearman(r, nearest),
        "duplicate_hash_rate": dup_rate,
        "unique_png_hashes": unique_hashes,
    }

    for name, h_vals in (held or {}).items():
        ha = np.asarray(h_vals, dtype=np.float64)
        if ha.shape != r.shape:
            raise ValueError(f"Held-out metric {name} shape {ha.shape} != reward shape {r.shape}")
        if np.isfinite(ha).all():
            out[f"{name}_top1"] = float(ha[best])
            out[f"{name}_mean"] = float(ha.mean())
            out[f"{name}_min"] = float(ha.min())
        else:
            out[f"{name}_top1"] = float("nan")
            out[f"{name}_mean"] = float("nan")
            out[f"{name}_min"] = float("nan")

    loo_rows: List[Dict[str, Any]] = []
    for i in range(n):
        keep = np.arange(n) != i
        reduced = float(d[np.ix_(keep, keep)][np.triu_indices(n - 1, 1)].mean())
        loo_rows.append(
            {
                "removed": int(i),
                "div": reduced,
                "delta": float(pairs.mean() - reduced),
                "worst": float(r[keep].min()),
                "mean": float(r[keep].mean()),
            }
        )
    out["loo"] = loo_rows
    out["loo_max_abs_delta"] = float(max(abs(v["delta"]) for v in loo_rows))
    loo_worsts = [v["worst"] for v in loo_rows]
    out["loo_min_reward_range"] = float(max(loo_worsts) - min(loo_worsts))
    return out


def make_bootstrap_indices(n_prompts: int, draws: int = 10000, seed: int = 20261219) -> np.ndarray:
    """Shared bootstrap prompt resampling indices of shape [draws, n_prompts]."""
    if n_prompts < 1:
        raise ValueError(f"n_prompts must be >= 1, got {n_prompts}")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_prompts, size=(int(draws), int(n_prompts)))


def paired_bootstrap_summary(
    a: Sequence[float],
    b: Sequence[float],
    draws: int = 10000,
    seed: int = 20261219,
    indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Paired delta (a - b) with descriptive percentile 95% bootstrap CI over prompts."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim != 1 or aa.shape != bb.shape:
        raise ValueError(f"Unmatched prompt arrays: {aa.shape} vs {bb.shape}")

    valid = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[valid]
    bb = bb[valid]
    n = int(aa.size)
    if n == 0:
        return {
            "n_valid": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_delta": float("nan"),
            "median_delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": float("nan"),
        }

    delta = aa - bb
    wins = int(np.sum(aa > bb))
    ties = int(np.sum(aa == bb))
    losses = int(np.sum(aa < bb))
    win_rate = float(np.mean((aa > bb) + 0.5 * (aa == bb)))

    if n < 2:
        ci_low = float("nan")
        ci_high = float("nan")
    else:
        if indices is not None and indices.shape[1] == n:
            idx = indices
        else:
            idx = make_bootstrap_indices(n, draws=draws, seed=seed)
        sims = delta[idx].mean(axis=1)
        ci_low, ci_high = [float(x) for x in np.percentile(sims, [2.5, 97.5])]

    return {
        "n_valid": n,
        "mean_a": float(aa.mean()),
        "mean_b": float(bb.mean()),
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": win_rate,
    }


def bootstrap_spearman(
    x: Sequence[float],
    y: Sequence[float],
    draws: int = 10000,
    seed: int = 20261219,
    indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Spearman correlation across prompts plus descriptive bootstrap CI (dropping constant draws)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or xa.shape != ya.shape:
        raise ValueError(f"Unmatched arrays for bootstrap_spearman: {xa.shape} vs {ya.shape}")

    valid = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[valid], ya[valid]
    n = int(xa.size)
    point = safe_spearman(xa, ya) if n >= 2 else float("nan")

    if n < 2 or not np.isfinite(point):
        return {
            "n_valid_prompts": n,
            "spearman": float("nan"),
            "bootstrap_draws": int(draws),
            "n_valid_bootstraps": 0,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }

    idx = indices if (indices is not None and indices.shape[1] == n) else make_bootstrap_indices(n, draws, seed)
    xb = xa[idx]
    yb = ya[idx]
    non_const = (np.ptp(xb, axis=1) > 0.0) & (np.ptp(yb, axis=1) > 0.0)
    rx = rankdata(xb, axis=1, method="average")
    ry = rankdata(yb, axis=1, method="average")
    rx_c = rx - rx.mean(axis=1, keepdims=True)
    ry_c = ry - ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx_c * rx_c).sum(axis=1) * (ry_c * ry_c).sum(axis=1))
    valid_rows = non_const & (denom > 0.0)
    boot_vals = np.where(
        valid_rows,
        (rx_c * ry_c).sum(axis=1) / np.where(valid_rows, denom, 1.0),
        np.nan,
    )

    finite_boot = boot_vals[np.isfinite(boot_vals)]
    if finite_boot.size > 0:
        ci_low, ci_high = [float(v) for v in np.percentile(finite_boot, [2.5, 97.5])]
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "n_valid_prompts": n,
        "spearman": float(point),
        "bootstrap_draws": int(idx.shape[0]),
        "n_valid_bootstraps": int(finite_boot.size),
        "ci_low": ci_low,
        "ci_high": ci_high,
    }
