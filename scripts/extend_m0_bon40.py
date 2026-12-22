#!/usr/bin/env python3
"""Extend existing M0 (slots 0..7) to N=40 (slots 8..39), score new images, merge, and run iso-compute eval vs M10_norm.

Leaves the locked base run (`runs/fmrg20_m0_m10_norm/`) completely untouched by writing
all extended artifacts under `<run_dir>/bon40/`.

Usage (on GPU server):
  python scripts/extend_m0_bon40.py generate --config configs/pilot_m10_norm.yaml --target-n 40
  python scripts/extend_m0_bon40.py score    --config configs/pilot_m10_norm.yaml --target-n 40 --hpsv3-python /venv/hpsv3/bin/python
  python scripts/extend_m0_bon40.py merge-eval --config configs/pilot_m10_norm.yaml --target-n 40

Or run everything sequentially:
  python scripts/extend_m0_bon40.py all --config configs/pilot_m10_norm.yaml --target-n 40 --hpsv3-python /venv/hpsv3/bin/python
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pilot.config import load_config, resolve_manifest_path, resolve_run_dir
from pilot.evaluate import (
    CLIPCosineEvaluator,
    DINODistanceEvaluator,
    DreamSimEvaluator,
    HPSv3Evaluator,
    LPIPSAlexEvaluator,
    MockOfflineEvaluatorBundle,
    PickScoreEvaluator,
)
from pilot.flux import FluxFlowMapAdapter, MockFluxFlowMapAdapter
from pilot.manifest import (
    default_latent_shape_unpacked,
    derive_slot_seed,
    generate_prompt_noise,
    load_manifest,
)
from pilot.metrics import (
    paired_bootstrap_summary,
    build_distance_matrix,
    compute_true_median,
    per_prompt_group_metrics,
    select_winner_slot,
)
from pilot.reward import DINOv2Extractor, ImageRewardScorer, MockDINOv2Extractor, MockImageRewardScorer
from pilot.storage import (
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_png,
    atomic_write_safetensors,
    atomic_write_text,
    group_image_dir,
    load_safetensors,
    sha256_file,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 3)
    return 0.0


def _bon_root(run_dir: Path, target_n: int) -> Path:
    return run_dir / f"bon{target_n}"


def _slot_png_path(run_dir: Path, bon_dir: Path, prompt_id: str, slot: int, base_k: int = 8) -> Path:
    if slot < base_k:
        return group_image_dir(run_dir, "M0", prompt_id) / f"{slot}.png"
    return bon_dir / "images" / "M0" / prompt_id / f"{slot}.png"


def _nested_milestones(base_k: int, target_n: int) -> List[int]:
    milestones = [n for n in [8, 16, 24, 32, 40] if base_k <= n <= target_n]
    if base_k not in milestones:
        milestones.insert(0, base_k)
    if target_n not in milestones:
        milestones.append(target_n)
    return sorted(set(milestones))


def _ensure_extended_noise(
    bon_dir: Path,
    prompt_row: Dict[str, Any],
    start_slot: int,
    target_n: int,
    resolution: int,
) -> Tuple[List[int], torch.Tensor, str]:
    pid = str(prompt_row["prompt_id"])
    repeat = int(prompt_row.get("repeat", 0))
    seeds = [derive_slot_seed(pid, slot, repeat=repeat) for slot in range(start_slot, target_n)]
    latent_shape = tuple(int(x) for x in prompt_row.get("latent_shape", default_latent_shape_unpacked(resolution)))
    noise_path = bon_dir / "noise" / f"{pid}_slots_{start_slot}_{target_n - 1}.safetensors"
    meta_path = bon_dir / "noise" / f"{pid}_slots_{start_slot}_{target_n - 1}.json"
    if noise_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("seeds") == seeds:
            tensors = load_safetensors(noise_path)
            return seeds, tensors["noise"].float(), str(meta["noise_sha256"])

    noise, noise_sha = generate_prompt_noise(seeds, latent_shape)
    atomic_write_safetensors(noise_path, {"noise": noise})
    atomic_write_json(
        meta_path,
        {
            "prompt_id": pid,
            "start_slot": start_slot,
            "end_slot": target_n - 1,
            "seeds": seeds,
            "latent_shape": list(latent_shape),
            "noise_sha256": noise_sha,
        },
    )
    return seeds, noise, noise_sha


# =============================================================================
# Stage 1: Generate M0 slots [8 .. target_n - 1]
# =============================================================================


def cmd_generate(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    if target_n <= base_k:
        raise ValueError(f"target_n ({target_n}) must be > base k ({base_k})")

    bon_dir = _bon_root(run_dir, target_n)
    bon_dir.mkdir(parents=True, exist_ok=True)
    gen_cfg = cfg["generator"]
    resolution = int(gen_cfg["resolution"])
    guidance_scale = float(gen_cfg["guidance_scale"])
    microbatch = int(args.microbatch or gen_cfg.get("microbatch", 1))
    sample_mode = str(gen_cfg["sample_mode"])

    # Determine which prompts still need generation
    pending_rows: List[Dict[str, Any]] = []
    skipped_pids: List[str] = []
    for row in rows:
        pid = str(row["prompt_id"])
        done_p = bon_dir / "images" / "M0" / pid / f"done_{base_k}_{target_n - 1}.json"
        if done_p.exists() and not args.no_resume:
            done = json.loads(done_p.read_text(encoding="utf-8"))
            ok = done.get("status") == "complete"
            if ok:
                for slot in range(base_k, target_n):
                    p = _slot_png_path(run_dir, bon_dir, pid, slot, base_k=base_k)
                    if not p.exists() or sha256_file(p) != done.get("png_sha256", {}).get(str(slot)):
                        ok = False
                        break
            if ok:
                skipped_pids.append(pid)
                continue
        pending_rows.append(row)

    if not pending_rows:
        summary = {
            "stage": "generate",
            "bon_dir": str(bon_dir),
            "completed": [],
            "skipped": skipped_pids,
            "target_n": target_n,
        }
        print(json.dumps(summary, indent=2))
        return summary

    prompts_to_precompute = [str(r["prompt"]) for r in pending_rows]
    t_load0 = time.perf_counter()
    if args.mock:
        adapter = MockFluxFlowMapAdapter(device="cpu", resolution=resolution)
    else:
        adapter = FluxFlowMapAdapter(cfg=cfg, prompts_to_precompute=prompts_to_precompute, device=args.device)
    model_load_sec = time.perf_counter() - t_load0

    adapter.set_grad_checkpointing(False)
    schedule = adapter.get_schedule(gen_cfg)
    corr_steps = [s for s in schedule if s.is_correction]
    tail_steps = [s for s in schedule if s.is_tail]

    completed_pids: List[str] = []
    for row in pending_rows:
        pid = str(row["prompt_id"])
        prompt_text = str(row["prompt"])
        seeds, z0_f32, noise_sha = _ensure_extended_noise(
            bon_dir=bon_dir,
            prompt_row=row,
            start_slot=base_k,
            target_n=target_n,
            resolution=resolution,
        )
        n_new = target_n - base_k
        prompt_state = adapter.get_prompt_state(prompt_text)

        if adapter.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(adapter.device)
        _sync_device(adapter.device)
        t0 = time.perf_counter()

        nfe_transformer = 0
        nfe_decoder = 0
        png_shas: Dict[str, str] = {}
        img_dir = bon_dir / "images" / "M0" / pid
        img_dir.mkdir(parents=True, exist_ok=True)

        # Process in chunks of `microbatch` end-to-end to keep VRAM bounded (even for 32 new images).
        with torch.no_grad():
            for offset in range(0, n_new, microbatch):
                end = min(n_new, offset + microbatch)
                z = z0_f32[offset:end].to(device=adapter.device, dtype=adapter.dtype).clone()

                for step in corr_steps:
                    out = adapter.predict_lookahead_and_hidden(
                        z=z,
                        t_cur=step.t_cur,
                        t_next_target=step.target_of_lookahead,
                        prompt_state=prompt_state,
                        guidance_scale=guidance_scale,
                        capture_hidden=False,
                        require_grad=False,
                    )
                    nfe_transformer += end - offset
                    if sample_mode == "flow_map2":
                        out_s = adapter.predict_lookahead_and_hidden(
                            z=z,
                            t_cur=step.t_cur,
                            t_next_target=step.t_next_solver,
                            prompt_state=prompt_state,
                            guidance_scale=guidance_scale,
                            capture_hidden=False,
                            require_grad=False,
                        )
                        u_step = out_s.velocity.detach()
                        nfe_transformer += end - offset
                    else:
                        u_step = out.velocity.detach()
                    z = (z - step.dt * u_step).detach().to(dtype=adapter.dtype)

                for step in tail_steps:
                    out = adapter.predict_lookahead_and_hidden(
                        z=z,
                        t_cur=step.t_cur,
                        t_next_target=step.target_of_lookahead,
                        prompt_state=prompt_state,
                        guidance_scale=guidance_scale,
                        capture_hidden=False,
                        require_grad=False,
                    )
                    nfe_transformer += end - offset
                    z = (z - step.dt * out.velocity.detach()).detach().to(dtype=adapter.dtype)

                imgs = adapter.decode_latents(z).detach().float()
                nfe_decoder += end - offset
                for local_i in range(end - offset):
                    slot = base_k + offset + local_i
                    out_png = img_dir / f"{slot}.png"
                    atomic_write_png(out_png, imgs[local_i])
                    png_shas[str(slot)] = sha256_file(out_png)

        _sync_device(adapter.device)
        wall_s = time.perf_counter() - t0
        atomic_write_json(
            img_dir / f"done_{base_k}_{target_n - 1}.json",
            {
                "status": "complete",
                "prompt_id": pid,
                "start_slot": base_k,
                "end_slot": target_n - 1,
                "n_new": n_new,
                "seeds": seeds,
                "noise_sha256": noise_sha,
                "png_sha256": png_shas,
                "wall_seconds": round(wall_s, 6),
                "peak_memory_mb": _peak_memory_mb(adapter.device),
                "nfe_transformer": int(nfe_transformer),
                "nfe_decoder": int(nfe_decoder),
                "microbatch": microbatch,
            },
        )
        completed_pids.append(pid)
        print(
            f"[generate] {len(completed_pids)}/{len(pending_rows)} pid={pid[:10]} "
            f"slots={base_k}..{target_n - 1} wall={wall_s:.2f}s peak_vram={_peak_memory_mb(adapter.device):.1f}MB",
            flush=True,
        )

    del adapter
    _free_gpu()
    summary = {
        "stage": "generate",
        "bon_dir": str(bon_dir),
        "target_n": target_n,
        "model_load_seconds": round(model_load_sec, 4),
        "completed": completed_pids,
        "skipped": skipped_pids,
    }
    atomic_write_json(bon_dir / "generate_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# Stage 2: Score new slots [8 .. target_n - 1] + Top-8-of-N pairwise diversity
# =============================================================================


def cmd_score(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    bon_dir = _bon_root(run_dir, target_n)
    bon_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu" if args.mock else str(args.device)

    # 1. Build or resume new_candidates dataframe for slots [base_k .. target_n - 1]
    cand_path = bon_dir / f"new_candidates_{base_k}_{target_n - 1}.parquet"
    if cand_path.exists() and not args.no_resume:
        new_df = pd.read_parquet(cand_path)
    else:
        records = []
        for row in rows:
            pid = str(row["prompt_id"])
            prompt_text = str(row["prompt"])
            repeat = int(row.get("repeat", 0))
            for slot in range(base_k, target_n):
                p = _slot_png_path(run_dir, bon_dir, pid, slot, base_k=base_k)
                if not p.exists():
                    raise FileNotFoundError(f"Missing generated M0 PNG: {p}")
                records.append(
                    {
                        "prompt_id": pid,
                        "method": "M0",
                        "slot": int(slot),
                        "seed": int(derive_slot_seed(pid, slot, repeat=repeat)),
                        "png_sha": sha256_file(p),
                        "prompt": prompt_text,
                        "path": str(p),
                        "image_reward": np.nan,
                        "hpsv3": np.nan,
                        "pickscore": np.nan,
                        "clip_cos": np.nan,
                    }
                )
        new_df = pd.DataFrame(records)
        atomic_write_parquet(cand_path, new_df)

    # Helper to load PIL images on demand
    paths_list = new_df["path"].tolist()
    prompts_list = new_df["prompt"].tolist()

    eval_timings: Dict[str, Any] = {}
    mock_bundle: Optional[MockOfflineEvaluatorBundle] = None
    if args.mock:
        mock_bundle = MockOfflineEvaluatorBundle(MockDINOv2Extractor(device="cpu"), include_hpsv3=True)

    # 2a. ImageReward-v1.0
    if new_df["image_reward"].isna().any():
        t0 = time.perf_counter()
        scorer = MockImageRewardScorer(device="cpu") if args.mock else ImageRewardScorer(device=device, dtype=torch.float32)
        scores = []
        for p, pr in zip(paths_list, prompts_list):
            with Image.open(p) as im:
                scores.append(float(scorer.score_pil([im.convert("RGB")], pr)[0]))
        new_df["image_reward"] = scores
        atomic_write_parquet(cand_path, new_df)
        eval_timings["ImageReward-v1.0"] = round(time.perf_counter() - t0, 3)
        del scorer
        _free_gpu()
        print(f"[score] ImageReward-v1.0 complete ({len(scores)} imgs, {eval_timings['ImageReward-v1.0']}s)", flush=True)

    # 2b. PickScore_v1
    if new_df["pickscore"].isna().any():
        t0 = time.perf_counter()
        ev = mock_bundle if args.mock else PickScoreEvaluator(device=device)
        imgs = [Image.open(p).convert("RGB") for p in paths_list]
        scores = ev.score_pickscore(imgs, prompts_list) if args.mock else ev.score_batch(imgs, prompts_list)
        for im in imgs:
            im.close()
        new_df["pickscore"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, new_df)
        eval_timings["PickScore_v1"] = round(time.perf_counter() - t0, 3)
        if not args.mock:
            del ev
            _free_gpu()
        print(f"[score] PickScore_v1 complete ({len(scores)} imgs, {eval_timings['PickScore_v1']}s)", flush=True)

    # 2c. CLIP_ViT_L14
    if new_df["clip_cos"].isna().any():
        t0 = time.perf_counter()
        ev = mock_bundle if args.mock else CLIPCosineEvaluator(device=device)
        imgs = [Image.open(p).convert("RGB") for p in paths_list]
        scores = ev.score_clip(imgs, prompts_list) if args.mock else ev.score_batch(imgs, prompts_list)
        for im in imgs:
            im.close()
        new_df["clip_cos"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, new_df)
        eval_timings["CLIP_ViT_L14"] = round(time.perf_counter() - t0, 3)
        if not args.mock:
            del ev
            _free_gpu()
        print(f"[score] CLIP_ViT_L14 complete ({len(scores)} imgs, {eval_timings['CLIP_ViT_L14']}s)", flush=True)

    # 2d. HPSv3 (optional skip via --skip-hpsv3, otherwise runs with --hpsv3-python)
    if not args.skip_hpsv3 and new_df["hpsv3"].isna().any():
        t0 = time.perf_counter()
        if args.mock:
            scores = mock_bundle.score_hpsv3(paths_list, prompts_list)
        else:
            ev = HPSv3Evaluator(device=device, hpsv3_python=args.hpsv3_python)
            scores = ev.score_paths(paths_list, prompts_list)
            del ev
            _free_gpu()
        new_df["hpsv3"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, new_df)
        eval_timings["HPSv3"] = round(time.perf_counter() - t0, 3)
        print(f"[score] HPSv3 complete ({len(scores)} imgs, {eval_timings['HPSv3']}s)", flush=True)

    # 3. Compute exact pairwise diversity (DreamSim, LPIPS, DINOv2) for Top-8 of each milestone N!
    #    First load existing M0 slots 0..7 ImageReward so we know exact Top-8 slots for N in {8,16,24,32,40}.
    base_cand_df = pd.read_parquet(run_dir / "candidates.parquet")
    base_m0 = base_cand_df[base_cand_df["method"] == "M0"].copy()
    merged_ir = pd.concat(
        [
            base_m0[["prompt_id", "slot", "image_reward"]],
            new_df[["prompt_id", "slot", "image_reward"]],
        ],
        ignore_index=True,
    )

    milestones = _nested_milestones(base_k, target_n)
    # Determine exact unique slots & exact unique pairs needed per prompt across all Top-8-of-N sets.
    top8_slots_by_pm: Dict[Tuple[str, int], List[int]] = {}
    unique_pairs_by_prompt: Dict[str, List[Tuple[int, int]]] = {}
    unique_slots_by_prompt: Dict[str, List[int]] = {}
    for row in rows:
        pid = str(row["prompt_id"])
        sub = merged_ir[merged_ir["prompt_id"] == pid].sort_values("slot")
        pair_set = set()
        slot_set = set()
        for n_val in milestones:
            sub_n = sub[sub["slot"] < n_val]
            if len(sub_n) < n_val:
                raise RuntimeError(f"Prompt {pid} has only {len(sub_n)} M0 slots, expected {n_val}")
            # Sort by (-image_reward, slot) deterministically, pick Top-8, then keep ascending slot order.
            top8 = (
                sub_n.sort_values(by=["image_reward", "slot"], ascending=[False, True])
                .head(base_k)["slot"]
                .astype(int)
                .tolist()
            )
            top8 = sorted(top8)
            top8_slots_by_pm[(pid, n_val)] = top8
            slot_set.update(top8)
            for idx_a in range(len(top8)):
                for idx_b in range(idx_a + 1, len(top8)):
                    pair_set.add((top8[idx_a], top8[idx_b]))
        unique_pairs_by_prompt[pid] = sorted(pair_set)
        unique_slots_by_prompt[pid] = sorted(slot_set)

    pair_cache_path = bon_dir / f"unique_pairs_{target_n}.parquet"
    if pair_cache_path.exists() and not args.no_resume:
        pair_df = pd.read_parquet(pair_cache_path)
    else:
        pair_recs = []
        for pid, pairs in unique_pairs_by_prompt.items():
            for sa, sb in pairs:
                pair_recs.append(
                    {
                        "prompt_id": pid,
                        "slot_i": int(sa),
                        "slot_j": int(sb),
                        "dreamsim": np.nan,
                        "lpips": np.nan,
                        "dino_dist": np.nan,
                    }
                )
        pair_df = pd.DataFrame(pair_recs)
        atomic_write_parquet(pair_cache_path, pair_df)

    def _run_pairwise(col: str, make_eval_fn):
        if not pair_df[col].isna().any():
            return
        t0 = time.perf_counter()
        ev = make_eval_fn()
        val_map: Dict[Tuple[str, int, int], float] = {}
        for row in rows:
            pid = str(row["prompt_id"])
            slots = unique_slots_by_prompt[pid]
            imgs = [Image.open(_slot_png_path(run_dir, bon_dir, pid, s, base_k=base_k)).convert("RGB") for s in slots]
            if args.mock:
                if col == "dreamsim":
                    dmap = ev.pairwise_dreamsim(imgs)
                elif col == "lpips":
                    dmap = ev.pairwise_lpips(imgs)
                else:
                    dmap = ev.pairwise_dino(imgs)
            else:
                dmap = ev.pairwise_distances(imgs)
            for im in imgs:
                im.close()
            for idx_a, sa in enumerate(slots):
                for idx_b in range(idx_a + 1, len(slots)):
                    sb = slots[idx_b]
                    val_map[(pid, sa, sb)] = float(dmap[(idx_a, idx_b)])
        pair_df[col] = [val_map[(r.prompt_id, int(r.slot_i), int(r.slot_j))] for r in pair_df.itertuples(index=False)]
        atomic_write_parquet(pair_cache_path, pair_df)
        eval_timings[col] = round(time.perf_counter() - t0, 3)
        if not args.mock:
            del ev
            _free_gpu()
        print(f"[score] pairwise {col} complete ({len(pair_df)} unique pairs, {eval_timings[col]}s)", flush=True)

    _run_pairwise("dreamsim", lambda: mock_bundle if args.mock else DreamSimEvaluator(device=device))
    _run_pairwise("lpips", lambda: mock_bundle if args.mock else LPIPSAlexEvaluator(device=device))
    _run_pairwise(
        "dino_dist",
        lambda: mock_bundle
        if args.mock
        else DINODistanceEvaluator(DINOv2Extractor(crop_size=int(cfg["loss"]["dino_crop"]), device=device)),
    )

    summary = {
        "stage": "score",
        "bon_dir": str(bon_dir),
        "n_new_scored": len(new_df),
        "n_unique_pairs_scored": len(pair_df),
        "timings_seconds": eval_timings,
    }
    atomic_write_json(bon_dir / "score_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# Stage 3: Merge with base run & evaluate iso-compute BoN / Top-8-of-N vs M10_norm
# =============================================================================


def cmd_merge_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    bon_dir = _bon_root(run_dir, target_n)
    reports_dir = bon_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg["evaluation"]
    draws = int(eval_cfg.get("bootstrap_draws", 10000))
    boot_seed = int(eval_cfg.get("seed", 20261219))
    milestones = _nested_milestones(base_k, target_n)

    base_cand_df = pd.read_parquet(run_dir / "candidates.parquet")
    base_pairs_df = pd.read_parquet(run_dir / "pairs.parquet")
    new_df = pd.read_parquet(bon_dir / f"new_candidates_{base_k}_{target_n - 1}.parquet")
    unique_pairs_df = pd.read_parquet(bon_dir / f"unique_pairs_{target_n}.parquet")

    # 1. Merge M0 slots 0..7 (from base run) + slots 8..target_n-1 (from bon_dir)
    cols_keep = ["prompt_id", "method", "slot", "seed", "png_sha", "image_reward", "hpsv3", "pickscore", "clip_cos"]
    base_m0 = base_cand_df[base_cand_df["method"] == "M0"][cols_keep].copy()
    base_m10 = base_cand_df[base_cand_df["method"] == "M10"][cols_keep].copy()
    merged_m0 = pd.concat([base_m0, new_df[cols_keep]], ignore_index=True)
    merged_m0 = merged_m0.sort_values(["prompt_id", "slot"]).reset_index(drop=True)
    atomic_write_parquet(bon_dir / f"merged_m0_{target_n}.parquet", merged_m0)

    # Canonical rho_M0 from the original M0 K=8 final images (identical to base report!)
    rho_m0 = compute_true_median(base_m0["image_reward"].astype(float).tolist())

    # Build fast pair lookup for extended M0 and for base M10
    m0_pair_lookup: Dict[Tuple[str, int, int], Tuple[float, float, float]] = {}
    for r in unique_pairs_df.itertuples(index=False):
        m0_pair_lookup[(str(r.prompt_id), int(r.slot_i), int(r.slot_j))] = (
            float(r.dreamsim),
            float(r.lpips),
            float(r.dino_dist),
        )
    # Also seed from base pairs for slots 0..7 in case anything overlaps
    for r in base_pairs_df[base_pairs_df["method"] == "M0"].itertuples(index=False):
        key = (str(r.prompt_id), int(r.i), int(r.j))
        if key not in m0_pair_lookup:
            m0_pair_lookup[key] = (float(r.dreamsim), float(r.lpips), float(r.dino_dist))

    m10_pair_lookup: Dict[Tuple[str, int, int], Tuple[float, float, float]] = {}
    for r in base_pairs_df[base_pairs_df["method"] == "M10"].itertuples(index=False):
        m10_pair_lookup[(str(r.prompt_id), int(r.i), int(r.j))] = (
            float(r.dreamsim),
            float(r.lpips),
            float(r.dino_dist),
        )

    # Compute per-prompt metrics for M10_norm and for each milestone N in {8, 16, 24, 32, 40}
    pids = [str(r["prompt_id"]) for r in rows]
    top1_by_label: Dict[str, Dict[str, List[float]]] = {}
    group8_by_label: Dict[str, Dict[str, List[float]]] = {}

    def _init_buckets(label: str) -> None:
        top1_by_label[label] = {m: [] for m in ["image_reward", "hpsv3", "pickscore", "clip_cos"]}
        group8_by_label[label] = {
            m: []
            for m in [
                "min_reward",
                "mean_reward",
                "sat",
                "all_sat",
                "dreamsim_mean",
                "dreamsim_min_pair",
                "dreamsim_nn_mean",
                "lpips_mean",
                "dino_dist_mean",
                "hpsv3_mean",
                "pickscore_mean",
                "clip_cos_mean",
            ]
        }

    labels_m0 = [f"M0_N{n}" for n in milestones]
    for lb in labels_m0 + ["M10_norm"]:
        _init_buckets(lb)

    for pid in pids:
        # M10_norm
        sub_m10 = base_m10[base_m10["prompt_id"] == pid].sort_values("slot")
        r_m10 = sub_m10["image_reward"].astype(float).tolist()
        w_m10 = select_winner_slot(r_m10)
        for m in ["image_reward", "hpsv3", "pickscore", "clip_cos"]:
            top1_by_label["M10_norm"][m].append(float(sub_m10[m].iloc[w_m10]))

        ds_pairs = [(i, j, m10_pair_lookup[(pid, i, j)][0]) for i in range(base_k) for j in range(i + 1, base_k)]
        lp_pairs = [(i, j, m10_pair_lookup[(pid, i, j)][1]) for i in range(base_k) for j in range(i + 1, base_k)]
        dn_pairs = [(i, j, m10_pair_lookup[(pid, i, j)][2]) for i in range(base_k) for j in range(i + 1, base_k)]
        ds_mat = build_distance_matrix(ds_pairs, k=base_k)
        gm = per_prompt_group_metrics(
            reward=r_m10,
            dist=ds_mat,
            rho=rho_m0,
            held={
                "hpsv3": sub_m10["hpsv3"].astype(float).tolist(),
                "pickscore": sub_m10["pickscore"].astype(float).tolist(),
                "clip_cos": sub_m10["clip_cos"].astype(float).tolist(),
            },
            png_shas=sub_m10["png_sha"].astype(str).tolist(),
            winner_slot_override=w_m10,
        )
        b = group8_by_label["M10_norm"]
        b["min_reward"].append(float(gm["worst"]))
        b["mean_reward"].append(float(gm["mean"]))
        b["sat"].append(float(gm["sat"]))
        b["all_sat"].append(float(gm["all_sat"]))
        b["dreamsim_mean"].append(float(gm["diversity"]))
        b["dreamsim_min_pair"].append(float(gm["minimum"]))
        b["dreamsim_nn_mean"].append(float(gm["nn"]))
        b["lpips_mean"].append(float(np.mean([x[2] for x in lp_pairs])))
        b["dino_dist_mean"].append(float(np.mean([x[2] for x in dn_pairs])))
        b["hpsv3_mean"].append(float(gm["hpsv3_mean"]))
        b["pickscore_mean"].append(float(gm["pickscore_mean"]))
        b["clip_cos_mean"].append(float(gm["clip_cos_mean"]))

        # M0 milestones (Top-1 BoN & Top-8 of N)
        sub_m0_all = merged_m0[merged_m0["prompt_id"] == pid].sort_values("slot")
        for n_val in milestones:
            lb = f"M0_N{n_val}"
            sub_n = sub_m0_all[sub_m0_all["slot"] < n_val].reset_index(drop=True)
            w_n = select_winner_slot(sub_n["image_reward"].astype(float).tolist())
            for m in ["image_reward", "hpsv3", "pickscore", "clip_cos"]:
                top1_by_label[lb][m].append(float(sub_n[m].iloc[w_n]))

            # Top-8 of N (sorted ascending by slot after picking top-8 by ImageReward)
            top8_df = (
                sub_n.sort_values(by=["image_reward", "slot"], ascending=[False, True])
                .head(base_k)
                .sort_values("slot")
                .reset_index(drop=True)
            )
            slots8 = top8_df["slot"].astype(int).tolist()
            ds_p8, lp_p8, dn_p8 = [], [], []
            for ia in range(base_k):
                for ib in range(ia + 1, base_k):
                    sa, sb = slots8[ia], slots8[ib]
                    d_ds, d_lp, d_dn = m0_pair_lookup[(pid, sa, sb)]
                    ds_p8.append((ia, ib, d_ds))
                    lp_p8.append((ia, ib, d_lp))
                    dn_p8.append((ia, ib, d_dn))
            ds_mat8 = build_distance_matrix(ds_p8, k=base_k)
            r8 = top8_df["image_reward"].astype(float).tolist()
            gm8 = per_prompt_group_metrics(
                reward=r8,
                dist=ds_mat8,
                rho=rho_m0,
                held={
                    "hpsv3": top8_df["hpsv3"].astype(float).tolist(),
                    "pickscore": top8_df["pickscore"].astype(float).tolist(),
                    "clip_cos": top8_df["clip_cos"].astype(float).tolist(),
                },
                png_shas=top8_df["png_sha"].astype(str).tolist(),
            )
            b8 = group8_by_label[lb]
            b8["min_reward"].append(float(gm8["worst"]))
            b8["mean_reward"].append(float(gm8["mean"]))
            b8["sat"].append(float(gm8["sat"]))
            b8["all_sat"].append(float(gm8["all_sat"]))
            b8["dreamsim_mean"].append(float(gm8["diversity"]))
            b8["dreamsim_min_pair"].append(float(gm8["minimum"]))
            b8["dreamsim_nn_mean"].append(float(gm8["nn"]))
            b8["lpips_mean"].append(float(np.mean([x[2] for x in lp_p8])))
            b8["dino_dist_mean"].append(float(np.mean([x[2] for x in dn_p8])))
            b8["hpsv3_mean"].append(float(gm8["hpsv3_mean"]))
            b8["pickscore_mean"].append(float(gm8["pickscore_mean"]))
            b8["clip_cos_mean"].append(float(gm8["clip_cos_mean"]))

    # Compute paired bootstrap tables: M10_norm minus M0_N{n}
    top1_rows = []
    for n_val in milestones:
        lb = f"M0_N{n_val}"
        for m in ["image_reward", "hpsv3", "pickscore", "clip_cos"]:
            st = paired_bootstrap_summary(top1_by_label["M10_norm"][m], top1_by_label[lb][m], draws=draws, seed=boot_seed)
            top1_rows.append({"comparison": f"M10_norm_minus_{lb}", "N": n_val, "metric": m, **st})
    pd.DataFrame(top1_rows).to_csv(reports_dir / "BoN_Top1.csv", index=False)

    group8_metrics = list(group8_by_label["M10_norm"].keys())
    group8_rows = []
    for n_val in milestones:
        lb = f"M0_N{n_val}"
        for m in group8_metrics:
            st = paired_bootstrap_summary(group8_by_label["M10_norm"][m], group8_by_label[lb][m], draws=draws, seed=boot_seed)
            group8_rows.append({"comparison": f"M10_norm_minus_{lb}", "N": n_val, "metric": m, **st})
    pd.DataFrame(group8_rows).to_csv(reports_dir / "BoN_Top8.csv", index=False)

    # Estimate wall-clock & NFE-eq for each milestone N from base costs.csv + new done files
    costs_df = pd.read_csv(run_dir / "reports/costs.csv")
    m10_stand_wall = float(costs_df.loc[costs_df["category"] == "M10_standalone_incl_ref", "wall_seconds"].iloc[0])
    m0_bo8_wall = float(costs_df.loc[costs_df["category"] == "M0_pure_Bo8", "wall_seconds"].iloc[0])
    # Check actual measured wall time of new M0 slots
    new_walls = []
    for pid in pids:
        dp = bon_dir / "images" / "M0" / pid / f"done_{base_k}_{target_n - 1}.json"
        if dp.exists():
            new_walls.append(float(json.loads(dp.read_text(encoding="utf-8")).get("wall_seconds", 0.0)))
    new_total_wall = sum(new_walls)
    sec_per_img_new = new_total_wall / max(len(pids) * (target_n - base_k), 1)
    est_wall_by_n = {}
    for n_val in milestones:
        if n_val == base_k:
            est_wall_by_n[n_val] = m0_bo8_wall
        else:
            est_wall_by_n[n_val] = m0_bo8_wall + (n_val - base_k) * len(pids) * sec_per_img_new

    # Write Markdown report (Metric = vertical axis / rows, Method = horizontal axis / columns)
    def _mean(bucket: Dict[str, List[float]], m: str) -> str:
        arr = np.asarray(bucket[m], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return f"{float(arr.mean()):.4f}" if arr.size else "NaN"

    iso_n = max(milestones)
    top1_iso = {r["metric"]: r for r in top1_rows if r["N"] == iso_n}
    g8_iso = {r["metric"]: r for r in group8_rows if r["N"] == iso_n}

    md = [
        f"# Iso-Compute Benchmark: `M0 BoN (N={','.join(map(str, milestones))})` vs `M10_norm` (`n={len(pids)}` prompts)",
        "",
        f"- **Base run**: `{run_dir}` (`rho_M0 = {rho_m0:.4f}`, `K = {base_k}`)",
        f"- **Extended M0 pool**: `slot 0..{target_n - 1}` (`{len(pids) * target_n}` total M0 images, nested `0..7 ⊂ 0..15 ⊂ ... ⊂ 0..{target_n - 1}`)",
        f"- **Reference iso-compute milestone**: `N = {iso_n}` (`~{est_wall_by_n[iso_n]:.1f}s` vs `M10_norm` standalone `{m10_stand_wall:.1f}s`)",
        "",
        "## 1. Top-1 Winner (`Best-of-N` vs `M10_norm Top-1`, Metric = trục tung, Method = trục hoành)",
        "",
        "| Metric | " + " | ".join(f"`Bo{n}`" for n in milestones) + f" | **`M10_norm`** | `Δ (M10 - Bo{iso_n})` | 95% CI | W/T/L |",
        "|---|" + "|".join("---:" for _ in milestones) + "|---:|---:|---|---|",
    ]
    for m in ["image_reward", "hpsv3", "pickscore", "clip_cos"]:
        st = top1_iso[m]
        ci = f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]" if np.isfinite(st["ci_low"]) else "NaN"
        wtl = f"{st['wins']}/{st['ties']}/{st['losses']}"
        md.append(
            f"| `{m}` | "
            + " | ".join(f"`{_mean(top1_by_label[f'M0_N{n}'], m)}`" for n in milestones)
            + f" | **`{_mean(top1_by_label['M10_norm'], m)}`** | `{st['mean_delta']:+.4f}` | `{ci}` | `{wtl}` |"
        )

    md += [
        "",
        "## 2. Group-8 Set Quality & Diversity (`Top-8 of N` vs `M10_norm Group-8`, Metric = trục tung, Method = trục hoành)",
        "",
        "| Metric | " + " | ".join(f"`Top8/{n}`" for n in milestones) + f" | **`M10_norm`** | `Δ (M10 - Top8/{iso_n})` | 95% CI | W/T/L |",
        "|---|" + "|".join("---:" for _ in milestones) + "|---:|---:|---|---|",
    ]
    for m in group8_metrics:
        st = g8_iso[m]
        ci = f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]" if np.isfinite(st["ci_low"]) else "NaN"
        wtl = f"{st['wins']}/{st['ties']}/{st['losses']}"
        md.append(
            f"| `{m}` | "
            + " | ".join(f"`{_mean(group8_by_label[f'M0_N{n}'], m)}`" for n in milestones)
            + f" | **`{_mean(group8_by_label['M10_norm'], m)}`** | `{st['mean_delta']:+.4f}` | `{ci}` | `{wtl}` |"
        )

    md += [
        "",
        "## 3. Compute Accounting (20 prompts)",
        "",
        "| Metric | " + " | ".join(f"`M0 N={n}`" for n in milestones) + " | **`M10_norm` (standalone)** |",
        "|---|" + "|".join("---:" for _ in milestones) + "|---:|",
        "| `Total Images` | " + " | ".join(f"`{len(pids) * n}`" for n in milestones) + f" | `{len(pids) * base_k}` (+`{len(pids) * base_k}` M0 ref) |",
        "| `Est. Wall (s)` | " + " | ".join(f"`{est_wall_by_n[n]:.1f}`" for n in milestones) + f" | **`{m10_stand_wall:.1f}`** |",
        "| `NFE-eq (1 VJP ≈ 2 fwd)` | " + " | ".join(f"`{len(pids) * n * 5}`" for n in milestones) + " | `~4000` |",
    ]

    report_md_path = reports_dir / f"bon{target_n}_vs_m10_norm.md"
    atomic_write_text(report_md_path, "\n".join(md) + "\n")

    # Generate 2-panel scaling figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Panel 1: Top-1 ImageReward vs N (with M10_norm horizontal reference)
    xs = milestones
    ys_ir = [float(np.nanmean(top1_by_label[f"M0_N{n}"]["image_reward"])) for n in xs]
    m10_ir = float(np.nanmean(top1_by_label["M10_norm"]["image_reward"]))
    axes[0].plot(xs, ys_ir, "o-", linewidth=2, color="#2563eb", label="M0 Best-of-N (Top-1)")
    axes[0].axhline(m10_ir, color="#0f766e", linestyle="--", linewidth=2, label=f"M10_norm Top-1 ({m10_ir:.3f})")
    axes[0].set_title("Top-1 ImageReward Scaling vs N")
    axes[0].set_xlabel("N (M0 candidates per prompt)")
    axes[0].set_ylabel("Mean Top-1 ImageReward")
    axes[0].set_xticks(xs)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Panel 2: Group-8 Quality (mean_reward) vs Diversity (dreamsim_mean)
    g8_x = [float(np.nanmean(group8_by_label[f"M0_N{n}"]["dreamsim_mean"])) for n in xs]
    g8_y = [float(np.nanmean(group8_by_label[f"M0_N{n}"]["mean_reward"])) for n in xs]
    m10_dx = float(np.nanmean(group8_by_label["M10_norm"]["dreamsim_mean"]))
    m10_dy = float(np.nanmean(group8_by_label["M10_norm"]["mean_reward"]))
    axes[1].plot(g8_x, g8_y, "o-", linewidth=2, color="#2563eb", label="M0 Top-8 of N")
    for n_val, x_pt, y_pt in zip(xs, g8_x, g8_y):
        axes[1].annotate(f"N={n_val}", (x_pt, y_pt), textcoords="offset points", xytext=(6, 4), fontsize=9)
    axes[1].scatter([m10_dx], [m10_dy], s=140, marker="*", color="#0f766e", zorder=5, label="M10_norm (K=8)")
    axes[1].set_title("Group-8 Quality vs Diversity (Top-8 of N vs M10_norm)")
    axes[1].set_xlabel("Mean DreamSim Diversity (higher = more diverse)")
    axes[1].set_ylabel("Mean Group-8 ImageReward (higher = better)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(reports_dir / f"bon{target_n}_scaling.png", dpi=160)
    plt.close(fig)

    summary = {
        "stage": "merge-eval",
        "report_md": str(report_md_path),
        "plot_png": str(reports_dir / f"bon{target_n}_scaling.png"),
        "rho_m0": round(rho_m0, 6),
        "n_prompts": len(pids),
        "milestones": milestones,
    }
    print(json.dumps(summary, indent=2))
    return summary


def cmd_all(args: argparse.Namespace) -> None:
    cmd_generate(args)
    cmd_score(args)
    cmd_merge_eval(args)
    if args.push_hf_repo:
        import subprocess

        cfg = load_config(args.config)
        run_dir = resolve_run_dir(cfg, args.run_dir)
        push_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "push_bon_to_hf.py"),
            "push",
            "--run-dir",
            str(run_dir),
            "--repo",
            str(args.push_hf_repo),
            "--path-in-repo",
            str(args.hf_path_in_repo),
            "--target-n",
            str(args.target_n),
        ]
        if args.delete_local_after_push:
            push_cmd.append("--delete-local-images")
        subprocess.run(push_cmd, check=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extend M0 to Bo40, score, merge, and run iso-compute eval vs M10_norm.")
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", required=True, help="Path to pilot YAML config (e.g. configs/pilot_m10_norm.yaml)")
        sp.add_argument("--run-dir", default=None, help="Optional override for run directory")
        sp.add_argument("--target-n", type=int, default=40, help="Target total M0 images per prompt (default: 40)")
        sp.add_argument("--limit", type=int, default=None, help="Optional limit on number of prompts")
        sp.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
        sp.add_argument("--microbatch", type=int, default=None, help="Override M0 microbatch size (e.g. 1, 2, 4)")
        sp.add_argument("--hpsv3-python", default=None, help="Path to isolated HPSv3 venv python")
        sp.add_argument("--skip-hpsv3", action="store_true", help="Skip HPSv3 during score")
        sp.add_argument("--no-resume", action="store_true", help="Recompute instead of resuming")
        sp.add_argument("--mock", action="store_true", help="Use deterministic CPU mock models for testing")
        sp.add_argument("--push-hf-repo", default=None, help="Optional HF dataset repo to push M0 BoN after all()")
        sp.add_argument("--hf-path-in-repo", default="fmrg20_m0_bon", help="Subfolder inside HF dataset repo")
        sp.add_argument("--delete-local-after-push", action="store_true", help="Delete local M0 PNGs after verified HF push")

    for name, fn in [
        ("generate", cmd_generate),
        ("score", cmd_score),
        ("merge-eval", cmd_merge_eval),
        ("all", cmd_all),
    ]:
        sp = sub.add_parser(name)
        _add_common(sp)
        sp.set_defaults(func=fn)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
