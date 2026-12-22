"""Offline report generation: CSV tables, LOO, correlations, costs, scatter plots, contact sheets, report.md."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from pilot.config import resolve_manifest_path, resolve_run_dir
from pilot.manifest import load_manifest
from pilot.metrics import (
    bootstrap_spearman,
    build_distance_matrix,
    compute_true_median,
    make_bootstrap_indices,
    paired_bootstrap_summary,
    per_prompt_group_metrics,
)
from pilot.storage import (
    atomic_write_csv,
    atomic_write_text,
    group_done_path,
    group_image_dir,
    read_jsonl,
)

COMPARISONS: List[Tuple[str, str]] = [
    ("M1", "M0"),
    ("M7", "M0"),
    ("M10", "M0"),
    ("M7", "M1"),
    ("M10", "M1"),
    ("M10", "M7"),
]


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "NA"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{digits}f}"


def _build_failures_table(
    run_dir: Path,
    manifest_rows: List[Dict[str, Any]],
    methods: List[str],
    cand_df: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    # Explicit failure logs
    failures_jsonl = run_dir / "failures.jsonl"
    if failures_jsonl.exists():
        for rec in read_jsonl(failures_jsonl):
            rows.append(
                {
                    "prompt_id": rec.get("prompt_id"),
                    "method": rec.get("method"),
                    "stage": rec.get("stage", "run"),
                    "status": "failed",
                    "error_type": rec.get("error_type"),
                    "error_message": rec.get("error_message"),
                    "timestamp_utc": rec.get("timestamp_utc"),
                }
            )

    # Incomplete / missing groups from manifest
    present_counts = cand_df.groupby(["prompt_id", "method"]).size().to_dict() if not cand_df.empty else {}
    for m_row in manifest_rows:
        pid = str(m_row["prompt_id"])
        for method in methods:
            cnt = int(present_counts.get((pid, method), 0))
            if cnt != k:
                rows.append(
                    {
                        "prompt_id": pid,
                        "method": method,
                        "stage": "completeness",
                        "status": "incomplete",
                        "error_type": "MissingGroupOrSlots",
                        "error_message": f"Expected {k} evaluated candidates, found {cnt}",
                        "timestamp_utc": "",
                    }
                )
    if not rows:
        return pd.DataFrame(
            columns=["prompt_id", "method", "stage", "status", "error_type", "error_message", "timestamp_utc"]
        )
    return pd.DataFrame(rows)


def _build_costs_table(
    run_dir: Path,
    manifest_rows: List[Dict[str, Any]],
    methods: List[str],
    eval_status: Dict[str, Any],
) -> pd.DataFrame:
    versions_p = run_dir / "versions.json"
    versions = json.loads(versions_p.read_text(encoding="utf-8")) if versions_p.exists() else {}
    model_load_s = float(versions.get("model_load_seconds", 0.0))
    warmup_s = float(versions.get("warmup_seconds", 0.0))

    per_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    for m_row in manifest_rows:
        pid = str(m_row["prompt_id"])
        for method in methods:
            dp = group_done_path(run_dir, method, pid)
            if dp.exists():
                try:
                    d = json.loads(dp.read_text(encoding="utf-8"))
                    if d.get("status") == "complete" and isinstance(d.get("cost"), dict):
                        per_method[method].append(d["cost"])
                except Exception:
                    pass

    def _agg(items: List[Dict[str, Any]], key: str) -> float:
        return float(sum(float(it.get(key, 0.0)) for it in items))

    def _peak(items: List[Dict[str, Any]], key: str) -> float:
        return float(max((float(it.get(key, 0.0)) for it in items), default=0.0))

    m0_items = per_method.get("M0", [])
    m1_items = per_method.get("M1", [])
    m7_items = per_method.get("M7", [])
    m10_items = per_method.get("M10", [])

    # Selection cost for M0 Bo8 (share of ImageReward offline selection proportional to M0 groups)
    sel_score_s = float(eval_status.get("selection_score_seconds", 0.0))
    tot_groups = max(1, sum(len(v) for v in per_method.values()))
    m0_sel_est_s = sel_score_s * (len(m0_items) / tot_groups)
    m1_sel_est_s = sel_score_s * (len(m1_items) / tot_groups)

    m0_wall = _agg(m0_items, "wall_seconds")
    m0_ref_extra = _agg(m0_items, "extra_ref_seconds")
    m1_wall = _agg(m1_items, "wall_seconds")
    m7_wall = _agg(m7_items, "wall_seconds")
    m10_wall = _agg(m10_items, "wall_seconds")

    cost_rows = [
        {
            "category": "M0_pure_Bo8",
            "groups": len(m0_items),
            "wall_seconds": round(m0_wall + m0_sel_est_s, 4),
            "generation_seconds": round(m0_wall, 4),
            "selection_seconds_est": round(m0_sel_est_s, 4),
            "extra_ref_seconds": 0.0,
            "model_load_seconds": round(model_load_s, 4),
            "warmup_seconds": round(warmup_s, 4),
            "peak_vram_mb": round(_peak(m0_items, "peak_memory_mb"), 2),
            "nfe_transformer": int(_agg(m0_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m0_items, "nfe_decoder")),
            "nfe_dino": 0,
            "nfe_reward": len(m0_items) * 8,
            "vjp_count": 0,
            "notes": "Pure M0 Bo8 generation + offline ImageReward selection share (excludes extra DINO cache & held-out evaluators).",
        },
        {
            "category": "M0_extra_ref_cache",
            "groups": len(m0_items),
            "wall_seconds": round(m0_ref_extra, 4),
            "generation_seconds": 0.0,
            "selection_seconds_est": 0.0,
            "extra_ref_seconds": round(m0_ref_extra, 4),
            "model_load_seconds": 0.0,
            "warmup_seconds": 0.0,
            "peak_vram_mb": round(_peak(m0_items, "peak_memory_mb"), 2),
            "nfe_transformer": 0,
            "nfe_decoder": 0,
            "nfe_dino": int(_agg(m0_items, "nfe_dino")),
            "nfe_reward": 0,
            "vjp_count": 0,
            "notes": "Extra reference cache extraction on M0 (DINOv2-L/14 CLS on decoded float RGB; H0 captured in-pass with 0 extra transformer NFE).",
        },
        {
            "category": "M7_guided_with_cache",
            "groups": len(m7_items),
            "wall_seconds": round(m7_wall, 4),
            "generation_seconds": round(m7_wall, 4),
            "selection_seconds_est": 0.0,
            "extra_ref_seconds": 0.0,
            "model_load_seconds": 0.0,
            "warmup_seconds": 0.0,
            "peak_vram_mb": round(_peak(m7_items, "peak_memory_mb"), 2),
            "nfe_transformer": int(_agg(m7_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m7_items, "nfe_decoder")),
            "nfe_dino": 0,
            "nfe_reward": int(_agg(m7_items, "nfe_reward")),
            "vjp_count": int(_agg(m7_items, "vjp_count")),
            "notes": "M7 guided generation reusing cached M0 H0[j].",
        },
        {
            "category": "M10_guided_with_cache",
            "groups": len(m10_items),
            "wall_seconds": round(m10_wall, 4),
            "generation_seconds": round(m10_wall, 4),
            "selection_seconds_est": 0.0,
            "extra_ref_seconds": 0.0,
            "model_load_seconds": 0.0,
            "warmup_seconds": 0.0,
            "peak_vram_mb": round(_peak(m10_items, "peak_memory_mb"), 2),
            "nfe_transformer": int(_agg(m10_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m10_items, "nfe_decoder")),
            "nfe_dino": 0,
            "nfe_reward": int(_agg(m10_items, "nfe_reward")),
            "vjp_count": int(_agg(m10_items, "vjp_count")),
            "notes": "M10 guided generation reusing cached M0 D0_final and H0[j] scale.",
        },
        {
            "category": "M7_standalone_incl_ref",
            "groups": len(m7_items),
            "wall_seconds": round(m7_wall + m0_wall, 4),
            "generation_seconds": round(m7_wall + m0_wall, 4),
            "selection_seconds_est": 0.0,
            "extra_ref_seconds": 0.0,
            "model_load_seconds": round(model_load_s, 4),
            "warmup_seconds": round(warmup_s, 4),
            "peak_vram_mb": round(max(_peak(m7_items, "peak_memory_mb"), _peak(m0_items, "peak_memory_mb")), 2),
            "nfe_transformer": int(_agg(m7_items, "nfe_transformer") + _agg(m0_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m7_items, "nfe_decoder")),
            "nfe_dino": 0,
            "nfe_reward": int(_agg(m7_items, "nfe_reward")),
            "vjp_count": int(_agg(m7_items, "vjp_count")),
            "notes": "Standalone M7 upper-bound estimate including M0 forward pass for H0 (shared M0 generation wall time).",
        },
        {
            "category": "M10_standalone_incl_ref",
            "groups": len(m10_items),
            "wall_seconds": round(m10_wall + m0_wall + m0_ref_extra, 4),
            "generation_seconds": round(m10_wall + m0_wall, 4),
            "selection_seconds_est": 0.0,
            "extra_ref_seconds": round(m0_ref_extra, 4),
            "model_load_seconds": round(model_load_s, 4),
            "warmup_seconds": round(warmup_s, 4),
            "peak_vram_mb": round(max(_peak(m10_items, "peak_memory_mb"), _peak(m0_items, "peak_memory_mb")), 2),
            "nfe_transformer": int(_agg(m10_items, "nfe_transformer") + _agg(m0_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m10_items, "nfe_decoder") + _agg(m0_items, "nfe_decoder")),
            "nfe_dino": int(_agg(m0_items, "nfe_dino")),
            "nfe_reward": int(_agg(m10_items, "nfe_reward")),
            "vjp_count": int(_agg(m10_items, "vjp_count")),
            "notes": "Standalone M10 including M0 generation + DINOv2 reference extraction.",
        },
        {
            "category": "full_campaign_M0_once",
            "groups": len(m0_items) + len(m7_items) + len(m10_items),
            "wall_seconds": round(m0_wall + m0_ref_extra + m7_wall + m10_wall, 4),
            "generation_seconds": round(m0_wall + m7_wall + m10_wall, 4),
            "selection_seconds_est": round(sel_score_s, 4),
            "extra_ref_seconds": round(m0_ref_extra, 4),
            "model_load_seconds": round(model_load_s, 4),
            "warmup_seconds": round(warmup_s, 4),
            "peak_vram_mb": round(
                max(_peak(m0_items, "peak_memory_mb"), _peak(m7_items, "peak_memory_mb"), _peak(m10_items, "peak_memory_mb")),
                2,
            ),
            "nfe_transformer": int(_agg(m0_items, "nfe_transformer") + _agg(m7_items, "nfe_transformer") + _agg(m10_items, "nfe_transformer")),
            "nfe_decoder": int(_agg(m0_items, "nfe_decoder") + _agg(m7_items, "nfe_decoder") + _agg(m10_items, "nfe_decoder")),
            "nfe_dino": int(_agg(m0_items, "nfe_dino")),
            "nfe_reward": int(_agg(m7_items, "nfe_reward") + _agg(m10_items, "nfe_reward")),
            "vjp_count": int(_agg(m7_items, "vjp_count") + _agg(m10_items, "vjp_count")),
            "notes": "Entire campaign (M0 computed once + cache + M7 + M10). Offline held-out evaluators excluded from sampling cost.",
        },
    ]
    if "M1" in methods:
        cost_rows.insert(
            2,
            {
                "category": "M1_reward_guided_Bo8",
                "groups": len(m1_items),
                "wall_seconds": round(m1_wall + m1_sel_est_s, 4),
                "generation_seconds": round(m1_wall, 4),
                "selection_seconds_est": round(m1_sel_est_s, 4),
                "extra_ref_seconds": 0.0,
                "model_load_seconds": round(model_load_s, 4),
                "warmup_seconds": round(warmup_s, 4),
                "peak_vram_mb": round(_peak(m1_items, "peak_memory_mb"), 2),
                "nfe_transformer": int(_agg(m1_items, "nfe_transformer")),
                "nfe_decoder": int(_agg(m1_items, "nfe_decoder")),
                "nfe_dino": 0,
                "nfe_reward": int(_agg(m1_items, "nfe_reward")) + len(m1_items) * 8,
                "vjp_count": int(_agg(m1_items, "vjp_count")),
                "notes": "Pure FMRG-J reward-guided Bo8 (independent particles, 1 VJP/particle/step, no M0 ref cache).",
            },
        )
    return pd.DataFrame(cost_rows)


def _render_scatter_plots(
    per_prompt_df: pd.DataFrame,
    out_path: Path,
    methods: List[str],
) -> None:
    """Plot (1) method mean DreamSim vs mean min reward (no frontier interpolation) and (2) per-prompt deltas vs M0."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150)

    colors = {"M0": "#334155", "M1": "#dc2626", "M7": "#2563eb", "M10": "#d97706"}
    markers = {"M0": "o", "M1": "D", "M7": "s", "M10": "^"}

    # Panel 1: one mean point per method (no frontier interpolation!)
    ax1 = axes[0]
    m0_sub = per_prompt_df[per_prompt_df["method"] == "M0"]
    m0_ds_mean = float(m0_sub["dreamsim_mean"].mean()) if not m0_sub.empty else float("nan")
    if np.isfinite(m0_ds_mean):
        ax1.axvline(0.95 * m0_ds_mean, color="#94a3b8", linestyle="--", linewidth=1.2, label="95% M0 DreamSim")

    for method in methods:
        sub = per_prompt_df[per_prompt_df["method"] == method]
        if sub.empty:
            continue
        x = float(sub["dreamsim_mean"].mean())
        y = float(sub["min_reward"].mean())
        ax1.scatter(
            [x],
            [y],
            s=110,
            color=colors.get(method, "#000000"),
            marker=markers.get(method, "o"),
            label=f"{method} (n={len(sub)})",
            zorder=4,
        )
        ax1.annotate(
            f" {method}",
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=10,
            fontweight="bold",
        )
    ax1.set_title("Group-8 Mean DreamSim vs Mean Min ImageReward")
    ax1.set_xlabel("Mean Pairwise DreamSim Distance (28 pairs)")
    ax1.set_ylabel("Mean Min ImageReward (worst-of-8)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8)

    # Panel 2: per-prompt ΔDreamSim vs ΔMin ImageReward relative to M0
    ax2 = axes[1]
    ax2.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    piv_ds = per_prompt_df.pivot(index="prompt_id", columns="method", values="dreamsim_mean")
    piv_min = per_prompt_df.pivot(index="prompt_id", columns="method", values="min_reward")
    if "M0" in piv_ds.columns and "M0" in piv_min.columns:
        for method in [m for m in ("M1", "M7", "M10") if m in piv_ds.columns]:
            common = piv_ds[["M0", method]].dropna().index.intersection(piv_min[["M0", method]].dropna().index)
            if len(common) == 0:
                continue
            dx = piv_ds.loc[common, method] - piv_ds.loc[common, "M0"]
            dy = piv_min.loc[common, method] - piv_min.loc[common, "M0"]
            ax2.scatter(
                dx.to_numpy(),
                dy.to_numpy(),
                s=45,
                alpha=0.85,
                color=colors.get(method, "#000000"),
                marker=markers.get(method, "o"),
                label=f"{method} - M0 (n={len(common)})",
            )
    ax2.set_title("Per-Prompt Trade-off vs M0 (ΔDreamSim vs ΔMin Reward)")
    ax2.set_xlabel("ΔDreamSim (Guided - M0)")
    ax2.set_ylabel("ΔMin ImageReward (Guided - M0)")
    ax2.grid(True, alpha=0.25)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, format="png")
    plt.close(fig)
    tmp_path.replace(out_path)


def _render_contact_sheet(
    run_dir: Path,
    prompt_row: Dict[str, Any],
    methods: List[str],
    cand_df: pd.DataFrame,
    out_path: Path,
    k: int = 8,
    tile_size: int = 192,
) -> None:
    """Render 3x8 (M0/M7/M10 x slots 0..7 in seed order) contact sheet with winner borders & rewards."""
    pid = str(prompt_row["prompt_id"])
    prompt_text = str(prompt_row["prompt"])
    order = int(prompt_row["order"])

    header_h = 64
    label_w = 72
    pad = 8
    caption_h = 22
    cell_w = tile_size + pad
    cell_h = tile_size + caption_h + pad

    canvas_w = label_w + k * cell_w + pad
    canvas_h = header_h + len(methods) * cell_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    wrapped = textwrap.fill(f"[{order:02d}] {pid[:12]} | {prompt_text}", width=130)
    header_lines = wrapped.splitlines()[:3]
    draw.text((10, 8), "\n".join(header_lines), fill=(15, 23, 42), font=font)

    row_colors = {"M0": (51, 65, 85), "M1": (220, 38, 38), "M7": (37, 99, 235), "M10": (217, 119, 6)}

    for r_idx, method in enumerate(methods):
        y0 = header_h + r_idx * cell_h
        draw.text((12, y0 + tile_size // 2 - 8), method, fill=row_colors.get(method, (0, 0, 0)), font=font)
        sub = cand_df[(cand_df["prompt_id"] == pid) & (cand_df["method"] == method)]
        by_slot = {int(row.slot): row for row in sub.itertuples(index=False)}

        for slot in range(k):
            x0 = label_w + slot * cell_w
            img_p = group_image_dir(run_dir, method, pid) / f"{slot}.png"
            rec = by_slot.get(slot)
            is_winner = bool(rec.winner) if rec is not None else False
            r_val = float(rec.image_reward) if rec is not None else float("nan")

            if img_p.exists():
                tile = Image.open(img_p).convert("RGB").resize((tile_size, tile_size), Image.Resampling.BICUBIC)
                canvas.paste(tile, (x0, y0))
            else:
                draw.rectangle([x0, y0, x0 + tile_size, y0 + tile_size], fill=(226, 232, 240))
                draw.text((x0 + 24, y0 + tile_size // 2), "MISSING", fill=(185, 28, 28), font=font)

            if is_winner:
                for b in range(4):
                    draw.rectangle(
                        [x0 - b, y0 - b, x0 + tile_size + b, y0 + tile_size + b],
                        outline=(22, 163, 74),
                    )
            else:
                draw.rectangle([x0, y0, x0 + tile_size, y0 + tile_size], outline=(203, 213, 225))

            tag = f"s{slot} r={_fmt(r_val, 3)}" + (" *WIN" if is_winner else "")
            draw.text(
                (x0 + 2, y0 + tile_size + 4),
                tag,
                fill=(22, 101, 52) if is_winner else (30, 41, 59),
                font=font,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp_path, format="JPEG", quality=92)
    tmp_path.replace(out_path)


def run_report(
    cfg: Dict[str, Any],
    limit: Optional[int] = None,
    run_dir_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Generate all pilot tables, LOO, correlations, costs, scatter plots, contact sheets, and report.md."""
    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    manifest_rows = load_manifest(manifest_path, limit=limit)
    methods = [str(m) for m in cfg["methods"]]
    k = int(cfg["data"]["k"])
    n_expected_prompts = len(manifest_rows)
    eval_cfg = cfg["evaluation"]
    draws = int(eval_cfg.get("bootstrap_draws", 10000))
    boot_seed = int(eval_cfg.get("seed", 20261219))

    cand_path = run_dir / "candidates.parquet"
    pairs_path = run_dir / "pairs.parquet"
    status_path = run_dir / "eval_status.json"
    if not cand_path.exists() or not pairs_path.exists():
        raise FileNotFoundError(
            f"Missing candidates.parquet or pairs.parquet under {run_dir}. Run select & evaluate first."
        )

    cand_df = pd.read_parquet(cand_path)
    pairs_df = pd.read_parquet(pairs_path)
    eval_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    manifest_pids = [str(r["prompt_id"]) for r in manifest_rows]
    order_map = {str(r["prompt_id"]): int(r["order"]) for r in manifest_rows}
    cand_df = cand_df[cand_df["prompt_id"].isin(manifest_pids)].copy()
    pairs_df = pairs_df[pairs_df["prompt_id"].isin(manifest_pids)].copy()

    # Compute rho from M0 all final images using true even-length median (average of 2 middle values).
    m0_cands = cand_df[cand_df["method"] == "M0"]
    m0_complete_pids = sorted(
        pid for pid, g in m0_cands.groupby("prompt_id") if len(g) == k
    )
    m0_all_complete = len(m0_complete_pids) == n_expected_prompts
    if m0_complete_pids:
        rho = compute_true_median(m0_cands[m0_cands["prompt_id"].isin(m0_complete_pids)]["image_reward"].tolist())
    else:
        rho = float("nan")

    # Per-prompt group metrics and 8-row LOO table.
    per_prompt_records: List[Dict[str, Any]] = []
    loo_records: List[Dict[str, Any]] = []

    for m_row in manifest_rows:
        pid = str(m_row["prompt_id"])
        for method in methods:
            g_cand = cand_df[(cand_df["prompt_id"] == pid) & (cand_df["method"] == method)].sort_values("slot")
            g_pairs = pairs_df[(pairs_df["prompt_id"] == pid) & (pairs_df["method"] == method)]
            if len(g_cand) != k or len(g_pairs) != k * (k - 1) // 2:
                continue

            rewards = g_cand["image_reward"].to_numpy(dtype=np.float64)
            png_shas = g_cand["png_sha"].astype(str).tolist()
            win_slots = g_cand.loc[g_cand["winner"].astype(bool), "slot"].tolist()
            winner_slot = int(win_slots[0]) if len(win_slots) == 1 else select_winner_slot(rewards)

            held = {
                "hpsv3": g_cand["hpsv3"].to_numpy(dtype=np.float64),
                "pickscore": g_cand["pickscore"].to_numpy(dtype=np.float64),
                "clip_cos": g_cand["clip_cos"].to_numpy(dtype=np.float64),
            }

            d_ds = build_distance_matrix(
                [(int(r.i), int(r.j), float(r.dreamsim)) for r in g_pairs.itertuples(index=False)], k=k
            )
            d_lp = build_distance_matrix(
                [(int(r.i), int(r.j), float(r.lpips)) for r in g_pairs.itertuples(index=False)], k=k
            )
            d_dn = build_distance_matrix(
                [(int(r.i), int(r.j), float(r.dino_dist)) for r in g_pairs.itertuples(index=False)], k=k
            )

            m_ds = per_prompt_group_metrics(rewards, d_ds, rho=rho, held=held, png_shas=png_shas, winner_slot_override=winner_slot)
            m_lp = per_prompt_group_metrics(rewards, d_lp, rho=rho, held=None, png_shas=None, winner_slot_override=winner_slot)
            m_dn = per_prompt_group_metrics(rewards, d_dn, rho=rho, held=None, png_shas=None, winner_slot_override=winner_slot)

            per_prompt_records.append(
                {
                    "order": order_map[pid],
                    "prompt_id": pid,
                    "method": method,
                    "winner_slot": m_ds["slot"],
                    "top1_reward": m_ds["top1"],
                    "mean_reward": m_ds["mean"],
                    "min_reward": m_ds["worst"],
                    "sat": m_ds["sat"],
                    "all_sat": m_ds["all_sat"],
                    "hpsv3_top1": m_ds["hpsv3_top1"],
                    "hpsv3_mean": m_ds["hpsv3_mean"],
                    "hpsv3_min": m_ds["hpsv3_min"],
                    "pickscore_top1": m_ds["pickscore_top1"],
                    "pickscore_mean": m_ds["pickscore_mean"],
                    "pickscore_min": m_ds["pickscore_min"],
                    "clip_cos_top1": m_ds["clip_cos_top1"],
                    "clip_cos_mean": m_ds["clip_cos_mean"],
                    "clip_cos_min": m_ds["clip_cos_min"],
                    "dreamsim_mean": m_ds["diversity"],
                    "dreamsim_min_pair": m_ds["minimum"],
                    "dreamsim_nn_mean": m_ds["nn"],
                    "dreamsim_nn_min": m_ds["nn_min"],
                    "dreamsim_closest_i": m_ds["closest_pair_i"],
                    "dreamsim_closest_j": m_ds["closest_pair_j"],
                    "dreamsim_within_corr": m_ds["within"],
                    "dreamsim_near_corr": m_ds["near_corr"],
                    "dreamsim_loo_max_abs_delta": m_ds["loo_max_abs_delta"],
                    "loo_min_reward_range": m_ds["loo_min_reward_range"],
                    "lpips_mean": m_lp["diversity"],
                    "lpips_min_pair": m_lp["minimum"],
                    "lpips_nn_mean": m_lp["nn"],
                    "lpips_within_corr": m_lp["within"],
                    "lpips_loo_max_abs_delta": m_lp["loo_max_abs_delta"],
                    "dino_dist_mean": m_dn["diversity"],
                    "dino_dist_min_pair": m_dn["minimum"],
                    "dino_dist_nn_mean": m_dn["nn"],
                    "dino_dist_within_corr": m_dn["within"],
                    "dino_dist_loo_max_abs_delta": m_dn["loo_max_abs_delta"],
                    "duplicate_hash_rate": m_ds["duplicate_hash_rate"],
                    "unique_png_hashes": m_ds["unique_png_hashes"],
                }
            )

            for idx_slot in range(k):
                l_ds = m_ds["loo"][idx_slot]
                l_lp = m_lp["loo"][idx_slot]
                l_dn = m_dn["loo"][idx_slot]
                loo_records.append(
                    {
                        "prompt_id": pid,
                        "method": method,
                        "removed_slot": idx_slot,
                        "dreamsim_div7": l_ds["div"],
                        "dreamsim_delta": l_ds["delta"],
                        "lpips_div7": l_lp["div"],
                        "lpips_delta": l_lp["delta"],
                        "dino_dist_div7": l_dn["div"],
                        "dino_dist_delta": l_dn["delta"],
                        "min_reward_7": l_ds["worst"],
                        "mean_reward_7": l_ds["mean"],
                    }
                )

    per_prompt_df = pd.DataFrame(per_prompt_records)
    loo_df = pd.DataFrame(loo_records)

    # Intersection of prompts valid across ALL configured methods (paired evaluation set!).
    if not per_prompt_df.empty:
        method_prompt_sets = [
            set(per_prompt_df.loc[per_prompt_df["method"] == m, "prompt_id"].tolist())
            for m in methods
        ]
        common_pids = sorted(set.intersection(*method_prompt_sets), key=lambda p: order_map[p]) if method_prompt_sets else []
    else:
        common_pids = []

    shared_boot_indices = (
        make_bootstrap_indices(len(common_pids), draws=draws, seed=boot_seed)
        if len(common_pids) >= 2
        else None
    )

    def _aligned_series(method: str, col: str, pids: List[str]) -> np.ndarray:
        sub = per_prompt_df[(per_prompt_df["method"] == method) & (per_prompt_df["prompt_id"].isin(pids))].set_index("prompt_id")
        return np.array([float(sub.loc[p, col]) for p in pids], dtype=np.float64)

    # 1. Top1.csv (locked winners only; NO diversity columns assigned to Bo8 top-1!)
    top1_metrics = [
        ("image_reward", "top1_reward"),
        ("hpsv3", "hpsv3_top1"),
        ("pickscore", "pickscore_top1"),
        ("clip_cos", "clip_cos_top1"),
    ]
    top1_rows: List[Dict[str, Any]] = []
    for m_a, m_b in COMPARISONS:
        if m_a not in methods or m_b not in methods:
            continue
        pair_pids = sorted(
            set(per_prompt_df.loc[per_prompt_df["method"] == m_a, "prompt_id"])
            & set(per_prompt_df.loc[per_prompt_df["method"] == m_b, "prompt_id"]),
            key=lambda p: order_map[p],
        ) if not per_prompt_df.empty else []
        idx_mat = shared_boot_indices if (pair_pids == common_pids) else None
        for metric_label, col in top1_metrics:
            if not pair_pids:
                stats = paired_bootstrap_summary([], [], draws=draws, seed=boot_seed)
            else:
                va = _aligned_series(m_a, col, pair_pids)
                vb = _aligned_series(m_b, col, pair_pids)
                stats = paired_bootstrap_summary(va, vb, draws=draws, seed=boot_seed, indices=idx_mat)
            top1_rows.append(
                {
                    "comparison": f"{m_a}_minus_{m_b}",
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric_label,
                    **stats,
                }
            )
    top1_df = pd.DataFrame(top1_rows)

    # 2. Group8.csv (method summaries + paired deltas on all 8 pre-selection images)
    group8_metrics = [
        ("min_reward", "min_reward"),
        ("mean_reward", "mean_reward"),
        ("sat", "sat"),
        ("all_sat", "all_sat"),
        ("dreamsim_mean", "dreamsim_mean"),
        ("dreamsim_min_pair", "dreamsim_min_pair"),
        ("dreamsim_nn_mean", "dreamsim_nn_mean"),
        ("dreamsim_nn_min", "dreamsim_nn_min"),
        ("lpips_mean", "lpips_mean"),
        ("dino_dist_mean", "dino_dist_mean"),
        ("hpsv3_mean", "hpsv3_mean"),
        ("pickscore_mean", "pickscore_mean"),
        ("clip_cos_mean", "clip_cos_mean"),
        ("duplicate_hash_rate", "duplicate_hash_rate"),
        ("dreamsim_loo_max_abs_delta", "dreamsim_loo_max_abs_delta"),
        ("loo_min_reward_range", "loo_min_reward_range"),
    ]
    group8_rows: List[Dict[str, Any]] = []
    # Method-level summaries over common intersection prompts
    for method in methods:
        for metric_label, col in group8_metrics:
            vals = _aligned_series(method, col, common_pids) if common_pids else np.array([], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            group8_rows.append(
                {
                    "row_type": "method_summary",
                    "comparison": method,
                    "method_a": method,
                    "method_b": "",
                    "metric": metric_label,
                    "n_valid": int(finite.size),
                    "mean_a": float(finite.mean()) if finite.size > 0 else float("nan"),
                    "mean_b": float("nan"),
                    "mean_delta": float("nan"),
                    "median_delta": float(np.median(finite)) if finite.size > 0 else float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "wins": 0,
                    "ties": 0,
                    "losses": 0,
                    "win_rate": float("nan"),
                }
            )
    # Paired deltas
    for m_a, m_b in COMPARISONS:
        if m_a not in methods or m_b not in methods:
            continue
        pair_pids = sorted(
            set(per_prompt_df.loc[per_prompt_df["method"] == m_a, "prompt_id"])
            & set(per_prompt_df.loc[per_prompt_df["method"] == m_b, "prompt_id"]),
            key=lambda p: order_map[p],
        ) if not per_prompt_df.empty else []
        idx_mat = shared_boot_indices if (pair_pids == common_pids) else None
        for metric_label, col in group8_metrics:
            if not pair_pids:
                stats = paired_bootstrap_summary([], [], draws=draws, seed=boot_seed)
            else:
                va = _aligned_series(m_a, col, pair_pids)
                vb = _aligned_series(m_b, col, pair_pids)
                stats = paired_bootstrap_summary(va, vb, draws=draws, seed=boot_seed, indices=idx_mat)
            group8_rows.append(
                {
                    "row_type": "paired_delta",
                    "comparison": f"{m_a}_minus_{m_b}",
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric_label,
                    **stats,
                }
            )
    group8_df = pd.DataFrame(group8_rows)

    # 3. Correlations.csv
    corr_rows: List[Dict[str, Any]] = []
    div_cols = [("dreamsim", "dreamsim_mean"), ("lpips", "lpips_mean"), ("dino_dist", "dino_dist_mean")]
    rew_cols = [("min_reward", "min_reward"), ("mean_reward", "mean_reward")]

    for method in methods:
        m_pids = common_pids if common_pids else (
            sorted(per_prompt_df.loc[per_prompt_df["method"] == method, "prompt_id"].tolist(), key=lambda p: order_map[p])
            if not per_prompt_df.empty else []
        )
        idx_mat = shared_boot_indices if (m_pids == common_pids) else None

        # Across-prompt level correlations: Spearman(D, min/mean reward)
        for d_name, d_col in div_cols:
            for r_name, r_col in rew_cols:
                x = _aligned_series(method, d_col, m_pids) if m_pids else np.array([])
                y = _aligned_series(method, r_col, m_pids) if m_pids else np.array([])
                res = bootstrap_spearman(x, y, draws=draws, seed=boot_seed, indices=idx_mat)
                corr_rows.append(
                    {
                        "kind": "across_prompts_level",
                        "method": method,
                        "x_metric": d_name,
                        "y_metric": r_name,
                        **res,
                    }
                )

        # Across-prompt delta correlations vs M0 (M0 explicitly NA!)
        for d_name, d_col in div_cols:
            for r_name, r_col in rew_cols:
                if method == "M0" or "M0" not in methods or not m_pids:
                    corr_rows.append(
                        {
                            "kind": "across_prompts_delta_vs_M0",
                            "method": method,
                            "x_metric": f"delta_{d_name}",
                            "y_metric": f"delta_{r_name}",
                            "n_valid_prompts": 0,
                            "spearman": float("nan"),
                            "bootstrap_draws": draws,
                            "n_valid_bootstraps": 0,
                            "ci_low": float("nan"),
                            "ci_high": float("nan"),
                        }
                    )
                else:
                    dx = _aligned_series(method, d_col, m_pids) - _aligned_series("M0", d_col, m_pids)
                    dy = _aligned_series(method, r_col, m_pids) - _aligned_series("M0", r_col, m_pids)
                    res = bootstrap_spearman(dx, dy, draws=draws, seed=boot_seed, indices=idx_mat)
                    corr_rows.append(
                        {
                            "kind": "across_prompts_delta_vs_M0",
                            "method": method,
                            "x_metric": f"delta_{d_name}",
                            "y_metric": f"delta_{r_name}",
                            **res,
                        }
                    )

        # Within-group median Spearman across prompts (drop constant groups & report valid count)
        for w_name, w_col in (
            ("dreamsim_mean_to_others", "dreamsim_within_corr"),
            ("dreamsim_nearest", "dreamsim_near_corr"),
            ("lpips_mean_to_others", "lpips_within_corr"),
            ("dino_dist_mean_to_others", "dino_dist_within_corr"),
        ):
            vals = _aligned_series(method, w_col, m_pids) if m_pids else np.array([])
            finite = vals[np.isfinite(vals)]
            corr_rows.append(
                {
                    "kind": "within_group_median",
                    "method": method,
                    "x_metric": "image_reward",
                    "y_metric": w_name,
                    "n_valid_prompts": int(finite.size),
                    "spearman": float(np.median(finite)) if finite.size > 0 else float("nan"),
                    "bootstrap_draws": 0,
                    "n_valid_bootstraps": 0,
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                }
            )
    corr_df = pd.DataFrame(corr_rows)

    failures_df = _build_failures_table(run_dir, manifest_rows, methods, cand_df, k=k)
    costs_df = _build_costs_table(run_dir, manifest_rows, methods, eval_status)

    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(reports_dir / "per_prompt.csv", per_prompt_df)
    atomic_write_csv(reports_dir / "Top1.csv", top1_df)
    atomic_write_csv(reports_dir / "Group8.csv", group8_df)
    atomic_write_csv(reports_dir / "Correlations.csv", corr_df)
    atomic_write_csv(reports_dir / "loo.csv", loo_df)
    atomic_write_csv(reports_dir / "costs.csv", costs_df)
    atomic_write_csv(reports_dir / "failures.csv", failures_df)

    # Scatter plot
    scatter_path = reports_dir / "scatter.png"
    if not per_prompt_df.empty:
        _render_scatter_plots(per_prompt_df, scatter_path, methods)

    # Contact sheets (one per prompt in manifest)
    sheets_dir = reports_dir / "sheets"
    sheet_paths: List[Path] = []
    for m_row in manifest_rows:
        pid = str(m_row["prompt_id"])
        sp = sheets_dir / f"{pid}.jpg"
        _render_contact_sheet(run_dir, m_row, methods, cand_df, sp, k=k)
        sheet_paths.append(sp)

    # Decision rule evaluation (Section 4.5): min reward high with DreamSim >= 95% M0
    decision_lines: List[str] = []
    if common_pids and "M0" in methods:
        m0_ds = float(_aligned_series("M0", "dreamsim_mean", common_pids).mean())
        m0_min_r = float(_aligned_series("M0", "min_reward", common_pids).mean())
        qualifying = []
        for m in [x for x in ("M1", "M7", "M10") if x in methods]:
            m_ds = float(_aligned_series(m, "dreamsim_mean", common_pids).mean())
            m_min_r = float(_aligned_series(m, "min_reward", common_pids).mean())
            ds_ratio = m_ds / m0_ds if m0_ds > 0 else float("nan")
            meets = bool(np.isfinite(ds_ratio) and ds_ratio >= 0.95 and m_min_r > m0_min_r)
            decision_lines.append(
                f"- **{m}**: mean DreamSim={_fmt(m_ds)} ({_fmt(ds_ratio * 100.0, 1)}% of M0), "
                f"mean min ImageReward={_fmt(m_min_r)} (Δ={_fmt(m_min_r - m0_min_r)}) -> "
                f"{'MEETS >=95% M0 DreamSim & higher min reward' if meets else 'TRADE-OFF (does not meet both thresholds)'}"
            )
            if meets:
                qualifying.append((m_min_r, m))
        if not qualifying:
            decision_lines.append(
                "- **Decision**: Neither guided method meets both thresholds simultaneously; reporting trade-off without forcing selection."
            )
        else:
            qualifying.sort(reverse=True)
            decision_lines.append(
                f"- **Qualifying directions (max 2)**: {', '.join(m for _, m in qualifying)}."
            )
    else:
        decision_lines.append("- Insufficient paired prompts to evaluate decision thresholds.")

    # Render report.md
    eval_meta = eval_status.get("evaluators", {})
    pending_evals = [name for name, info in eval_meta.items() if isinstance(info, dict) and info.get("status") == "pending"]

    md_lines: List[str] = [
        f"# Flow Map Pilot Report — `{cfg['run']}`",
        "",
        "## 1. Completion & Scope",
        f"- Manifest prompts requested: **{n_expected_prompts}**; paired valid intersection across `{methods}`: **{len(common_pids)}**.",
        f"- Total evaluated candidates: **{len(cand_df)}**; total pair records: **{len(pairs_df)}**; total LOO rows: **{len(loo_df)}**; contact sheets: **{len(sheet_paths)}**.",
        f"- Failures / incomplete entries (`failures.csv`): **{len(failures_df)}**.",
        f"- Locked winner set SHA256: `{eval_status.get('winner_set_sha256', 'N/A')}`.",
        f"- M0 reference threshold `rho` (true median of M0 final ImageReward): **{_fmt(rho)}** "
        + (
            "(all requested M0 prompts complete)."
            if m0_all_complete
            else "(WARNING: M0 incomplete — canonical 20-prompt SAT is NOT claimed!)."
        ),
        f"- Held-out evaluator status: "
        + (f"PENDING: {', '.join(pending_evals)} (never substituted with guidance reward)." if pending_evals else "All evaluators complete."),
        "",
        "## 2. Top-1 Winner Comparison (`Top1.csv`, locked by ImageReward before held-out)",
        "",
        "| Comparison | Metric | n | Mean A | Mean B | Mean Δ | Median Δ | 95% Bootstrap CI | W / T / L |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in top1_df.itertuples(index=False):
        md_lines.append(
            f"| {r.comparison} | {r.metric} | {r.n_valid} | {_fmt(r.mean_a)} | {_fmt(r.mean_b)} | "
            f"{_fmt(r.mean_delta)} | {_fmt(r.median_delta)} | [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}] | "
            f"{r.wins}/{r.ties}/{r.losses} |"
        )
    if top1_df.empty and len(methods) == 1 and common_pids:
        m_only = methods[0]
        for metric_label, col in top1_metrics:
            vals = _aligned_series(m_only, col, common_pids)
            fin = vals[np.isfinite(vals)]
            mean_v = float(fin.mean()) if fin.size else float("nan")
            med_v = float(np.median(fin)) if fin.size else float("nan")
            md_lines.append(f"| {m_only} | {metric_label} | {int(fin.size)} | {_fmt(mean_v)} | NA | NA | {_fmt(med_v)} | [NA, NA] | 0/0/0 |")

    md_lines.extend(
        [
            "",
            "## 3. Group-8 Pre-Selection Paired Comparison (`Group8.csv`)",
            "",
            "| Comparison | Metric | n | Mean A | Mean B | Mean Δ | Median Δ | 95% Bootstrap CI | W / T / L |",
            "|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    g8_paired = group8_df[group8_df["row_type"] == "paired_delta"]
    g8_to_render = g8_paired if not g8_paired.empty else group8_df[group8_df["row_type"] == "method_summary"]
    for r in g8_to_render.itertuples(index=False):
        md_lines.append(
            f"| {r.comparison} | {r.metric} | {r.n_valid} | {_fmt(r.mean_a)} | {_fmt(r.mean_b)} | "
            f"{_fmt(r.mean_delta)} | {_fmt(r.median_delta)} | [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}] | "
            f"{r.wins}/{r.ties}/{r.losses} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Decision Check (Min Reward vs >=95% M0 DreamSim)",
            *decision_lines,
            "",
            "## 5. Cost Summary (`costs.csv`)",
            "",
            "| Category | Groups | Wall (s) | Peak VRAM (MB) | NFE Transf. | NFE Dec. | NFE DINO | NFE Reward | VJPs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in costs_df.itertuples(index=False):
        md_lines.append(
            f"| {r.category} | {r.groups} | {_fmt(r.wall_seconds, 2)} | {_fmt(r.peak_vram_mb, 1)} | "
            f"{r.nfe_transformer} | {r.nfe_decoder} | {r.nfe_dino} | {r.nfe_reward} | {r.vjp_count} |"
        )

    md_lines.extend(
        [
            "",
            "## 6. Visualizations",
            "- Scatter & per-prompt trade-off plot: `reports/scatter.png`",
            f"- Contact sheets (3 rows M0/M7/M10 × 8 slots in seed order): `reports/sheets/` ({len(sheet_paths)} sheets)",
            "",
            "## 7. Methodological Limitations",
            "- M7 (covariance Bures on hidden vs M0 hidden) and M10 (Gram Bures on hidden vs M0 DINOv2 final) change both the Bures formulation and the reference representation simultaneously; this pilot cannot isolate those two factors individually.",
            "- No reward-only (beta=0) control group is run across the 20 prompts, so diversity shifts cannot be attributed exclusively to the Bures term.",
            "- Single hyperparameter setting (`step_size=1.0`, `beta=0.3`); strength-sweep / Pareto frontier interpolation is not valid and not plotted.",
            "- Bootstrap CIs on 20 prompts are exploratory descriptive intervals; this is a standalone 512² K=8 pilot and numbers are not directly comparable to published paper tables.",
            "- Offline held-out evaluators are excluded from sampling cost accounting.",
            "",
        ]
    )
    atomic_write_text(reports_dir / "report.md", "\n".join(md_lines))

    return {
        "reports_dir": str(reports_dir),
        "n_common_prompts": len(common_pids),
        "rho_m0": rho,
        "m0_all_complete": m0_all_complete,
        "n_failures": len(failures_df),
        "pending_evaluators": pending_evals,
        "sheets_count": len(sheet_paths),
    }
