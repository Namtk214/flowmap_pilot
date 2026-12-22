"""Gate G1 (2-prompt) and Gate G2 (20-prompt) validation checks and GPU-hour projection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from PIL import Image

from pilot.cache import load_m0_ref_cache
from pilot.config import m0_cache_fingerprint, method_fingerprint, resolve_manifest_path, resolve_run_dir
from pilot.evaluate import compute_winner_set_sha256
from pilot.manifest import load_manifest, load_prompt_noise
from pilot.storage import (
    group_done_path,
    group_image_dir,
    group_steps_path,
    read_jsonl,
    verify_group_done,
)


def validate_run(
    cfg: Dict[str, Any],
    limit: Optional[int] = None,
    run_dir_override: Optional[str | Path] = None,
    expected_resolution: Optional[int] = None,
    extra_fingerprint_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Gate G1 (`limit=2`) or Gate G2 (`limit=20` / full manifest) integrity & diagnostics."""
    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    rows = load_manifest(manifest_path, limit=limit)
    methods = [str(m) for m in cfg["methods"]]
    k = int(cfg["data"]["k"])
    res = int(expected_resolution if expected_resolution is not None else cfg["generator"]["resolution"])

    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "prompts_checked": len(rows),
        "methods": methods,
        "expected_groups": len(rows) * len(methods),
        "expected_pngs": len(rows) * len(methods) * k,
        "valid_groups": 0,
        "valid_pngs": 0,
    }

    per_prompt_seconds: Dict[str, float] = {}
    m0_ref_ok = 0

    for row in rows:
        pid = str(row["prompt_id"])
        prompt = str(row["prompt"])
        noise_sha = str(row["noise_sha256"])
        per_prompt_seconds[pid] = 0.0

        # 1. Verify cached initial noise checksum
        try:
            noise = load_prompt_noise(run_dir, pid, expected_noise_sha256=noise_sha)
            if int(noise.shape[0]) != k:
                errors.append(f"[{pid}] Noise K={noise.shape[0]} != {k}")
        except Exception as exc:
            errors.append(f"[{pid}] Initial noise check failed: {exc}")

        # 2. Verify M0 reference cache (only required when M0, M7, or M10 is in methods)
        needs_m0_ref = "M0" in methods or any(m in methods for m in ("M7", "M10"))
        if needs_m0_ref:
            cache_fp = m0_cache_fingerprint(cfg, pid, prompt, noise_sha, extra=extra_fingerprint_meta)
            ref_cache = load_m0_ref_cache(run_dir, pid, cache_fp, expected_noise_sha256=noise_sha)
            if ref_cache is None:
                errors.append(f"[{pid}] Missing or invalid M0 ref cache (fingerprint mismatch or corrupt).")
            else:
                m0_ref_ok += 1
                if ref_cache.H0.requires_grad or ref_cache.D0_final.requires_grad:
                    errors.append(f"[{pid}] M0 reference tensors must be detached.")

        # 3. Verify each method group
        for method in methods:
            fp = method_fingerprint(cfg, method, pid, prompt, noise_sha, extra=extra_fingerprint_meta)
            ok = verify_group_done(run_dir, method, pid, fp, k=k, expected_noise_sha256=noise_sha)
            if not ok:
                errors.append(f"[{method}/{pid}] Group done.json / PNG / steps hash verification failed.")
                continue
            checks["valid_groups"] += 1

            # Verify PNG geometry & RGB mode
            img_dir = group_image_dir(run_dir, method, pid)
            for slot in range(k):
                p = img_dir / f"{slot}.png"
                with Image.open(p) as im:
                    if im.mode != "RGB" or im.size != (res, res):
                        errors.append(
                            f"[{method}/{pid}/slot{slot}] PNG mode/size={im.mode}/{im.size}, expected RGB/({res},{res})."
                        )
                    else:
                        checks["valid_pngs"] += 1

            # Inspect done.json cost & steps.jsonl diagnostics
            done = json.loads(group_done_path(run_dir, method, pid).read_text(encoding="utf-8"))
            cost = done.get("cost", {})
            per_prompt_seconds[pid] += float(cost.get("wall_seconds", 0.0)) + float(cost.get("extra_ref_seconds", 0.0))

            steps = read_jsonl(group_steps_path(run_dir, method, pid))
            corr_steps = [s for s in steps if s.get("is_correction")]
            if not corr_steps:
                errors.append(f"[{method}/{pid}] No correction steps logged in steps.jsonl.")
                continue

            for st in steps:
                if int(st.get("nan_count", 0)) > 0:
                    errors.append(f"[{method}/{pid}] NaN detected at step {st.get('step_index')}.")

            if method == "M7":
                # Gate G1: M7 step j=0 loss must be ~0 before reward shifts z.
                l0 = float(corr_steps[0].get("L_raw", 999.0))
                if abs(l0) > 1e-3:
                    errors.append(
                        f"[M7/{pid}] Step j=0 L_raw={l0:.6e} is not near 0; check t/target/hook/dtype/seed."
                    )
                if len(corr_steps) > 1:
                    later_active = sum(1 for st in corr_steps[1:] if st.get("diversity_active"))
                    if later_active == 0 and float(cfg["loss"]["beta"]) > 0:
                        warnings.append(
                            f"[M7/{pid}] No diversity updates were active after step j=0; diagnose gD/hidden graph."
                        )

            if method == "M10":
                if int(cost.get("nfe_dino", 0)) != 0:
                    errors.append(f"[M10/{pid}] Expected nfe_dino==0 during M10 generation (must read cache only).")
                for st in corr_steps:
                    tx_h0 = st.get("trace_h0")
                    ty = st.get("trace_y")
                    if tx_h0 is not None and ty is not None and float(tx_h0) > 1e-8:
                        rel_err = abs(float(ty) - float(tx_h0)) / float(tx_h0)
                        if rel_err > 1e-3:
                            errors.append(
                                f"[M10/{pid}] Step j={st.get('j')} scaled trace_y={ty:.6f} != trace_h0={tx_h0:.6f}."
                            )
                active_cnt = sum(1 for st in corr_steps if st.get("diversity_active"))
                if active_cnt == 0 and float(cfg["loss"]["beta"]) > 0:
                    warnings.append(f"[M10/{pid}] No diversity updates were active across M10 steps.")

            if method == "M1":
                if int(cost.get("nfe_dino", 0)) != 0:
                    errors.append(f"[M1/{pid}] Expected nfe_dino==0 during M1 generation.")
                if any(bool(st.get("diversity_active", False)) for st in corr_steps):
                    errors.append(f"[M1/{pid}] Expected diversity_active==False across all M1 steps.")

            if method in ("M1", "M7", "M10"):
                for st in corr_steps:
                    rms_r = float(st.get("rms_gR", 0.0))
                    if not torch.isfinite(torch.tensor(rms_r)) or rms_r == 0.0:
                        warnings.append(f"[{method}/{pid}] Step j={st.get('j')} has zero or non-finite rms_gR={rms_r}.")

    checks["m0_ref_caches_valid"] = m0_ref_ok

    # Optional downstream artifact checks (winners, pairs, reports) if already produced.
    winners_p = run_dir / "winners.jsonl"
    if winners_p.exists():
        winners = read_jsonl(winners_p)
        sub_pids = {str(r["prompt_id"]) for r in rows}
        sub_winners = [w for w in winners if str(w["prompt_id"]) in sub_pids]
        checks["winners_found"] = len(sub_winners)
        if winners:
            rec_sha = winners[0].get("winner_set_sha256")
            act_sha = compute_winner_set_sha256(winners)
            if rec_sha != act_sha:
                errors.append(f"winners.jsonl lock hash mismatch: recorded={rec_sha}, actual={act_sha}.")
        if len(sub_winners) != checks["expected_groups"]:
            warnings.append(
                f"winners.jsonl has {len(sub_winners)} rows for checked prefix, expected {checks['expected_groups']}."
            )

    pairs_p = run_dir / "pairs.parquet"
    if pairs_p.exists():
        pairs_df = pd.read_parquet(pairs_p)
        sub_pids = {str(r["prompt_id"]) for r in rows}
        sub_pairs = pairs_df[pairs_df["prompt_id"].isin(sub_pids)]
        expected_pairs = checks["expected_groups"] * (k * (k - 1) // 2)
        checks["pairs_found"] = int(len(sub_pairs))
        checks["expected_pairs"] = int(expected_pairs)
        if len(sub_pairs) != expected_pairs:
            warnings.append(f"pairs.parquet has {len(sub_pairs)} rows for checked prefix, expected {expected_pairs}.")

    reports_dir = run_dir / "reports"
    if reports_dir.exists():
        loo_p = reports_dir / "loo.csv"
        if loo_p.exists():
            loo_df = pd.read_csv(loo_p)
            sub_pids = {str(r["prompt_id"]) for r in rows}
            sub_loo = loo_df[loo_df["prompt_id"].isin(sub_pids)]
            checks["loo_rows_found"] = int(len(sub_loo))
            checks["expected_loo_rows"] = int(checks["expected_groups"] * k)
        sheets_dir = reports_dir / "sheets"
        if sheets_dir.exists():
            sub_pids = {str(r["prompt_id"]) for r in rows}
            checks["sheets_found"] = sum(1 for pid in sub_pids if (sheets_dir / f"{pid}.jpg").exists())

    # GPU-hours projection for remaining prompts (Section 1 formula)
    total_prompts_cfg = int(cfg["data"]["prompts"])
    remaining = max(0, total_prompts_cfg - len(rows))
    if per_prompt_seconds:
        avg_prompt_sec = sum(per_prompt_seconds.values()) / len(per_prompt_seconds)
        checks["avg_seconds_per_prompt_3methods"] = round(avg_prompt_sec, 4)
        checks["projected_remaining_gpu_hours"] = round(remaining * avg_prompt_sec / 3600.0, 4)

    checks["errors"] = errors
    checks["warnings"] = warnings
    checks["passed"] = len(errors) == 0 and checks["valid_groups"] == checks["expected_groups"]
    return checks
