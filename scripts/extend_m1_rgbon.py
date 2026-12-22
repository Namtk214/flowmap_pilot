#!/usr/bin/env python3
"""Standalone Reward-Guided Best-of-N baseline (M1: FMRG-J reward-only, N=8..16/18/32+).

Generates independent FMRG reward-guided trajectories (`g_min = -gR`, 1 VJP/particle/step,
no hidden hooks, no M0 reference cache), scores all 7 evaluators, summarizes scaling across
nested N milestones (`RGBo8`, `RGBo12`, `RGBo16`, ...), and optionally pushes to HuggingFace.

Usage (on GPU server):
  python scripts/extend_m1_rgbon.py generate --config configs/pilot_m1_norm.yaml --target-n 16
  python scripts/extend_m1_rgbon.py score    --config configs/pilot_m1_norm.yaml --target-n 16 --hpsv3-python /venv/hpsv3/bin/python
  python scripts/extend_m1_rgbon.py eval     --config configs/pilot_m1_norm.yaml --target-n 16

Or run end-to-end:
  HF_TOKEN=... python scripts/extend_m1_rgbon.py all \
    --config configs/pilot_m1_norm.yaml \
    --target-n 16 \
    --hpsv3-python /venv/hpsv3/bin/python \
    --push-hf-repo Namthukhoa214/Test-time-scaling \
    --hf-path-in-repo fmrg20_m1_rgbon \
    --delete-local-after-push
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from pilot.guided import compute_reward_only_step_gradients
from pilot.manifest import (
    default_latent_shape_unpacked,
    derive_slot_seed,
    generate_prompt_noise,
    load_manifest,
)
from pilot.metrics import (
    build_distance_matrix,
    per_prompt_group_metrics,
    select_winner_slot,
)
from pilot.reward import (
    DINOv2Extractor,
    ImageRewardScorer,
    MockDINOv2Extractor,
    MockImageRewardScorer,
)
from pilot.storage import (
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_png,
    atomic_write_safetensors,
    atomic_write_text,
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


def _rgbon_root(run_dir: Path, target_n: int) -> Path:
    return run_dir / f"rgbon{target_n}"


def _slot_png_path(rgbon_dir: Path, prompt_id: str, slot: int) -> Path:
    return rgbon_dir / "images" / "M1" / prompt_id / f"{slot}.png"


def _nested_rg_milestones(base_k: int, target_n: int) -> List[int]:
    candidates = [8, 12, 16, 24, 32, 40]
    ms = [n for n in candidates if base_k <= n <= target_n]
    if base_k not in ms:
        ms.insert(0, base_k)
    if target_n not in ms:
        ms.append(target_n)
    return sorted(set(ms))


def _ensure_rg_noise(
    run_dir: Path,
    rgbon_dir: Path,
    prompt_row: Dict[str, Any],
    base_k: int,
    target_n: int,
    resolution: int,
) -> Tuple[List[int], torch.Tensor, str]:
    """Build deterministic initial noise [target_n, C, H_lat, W_lat] matching slots 0..7 exactly."""
    pid = str(prompt_row["prompt_id"])
    repeat = int(prompt_row.get("repeat", 0))
    base_seeds = [int(s) for s in prompt_row["seeds"]]
    if len(base_seeds) != base_k:
        raise ValueError(f"Manifest row {pid} has {len(base_seeds)} seeds, expected {base_k}")

    extra_seeds = [derive_slot_seed(pid, slot, repeat=repeat) for slot in range(base_k, target_n)]
    seeds = base_seeds + extra_seeds
    latent_shape = tuple(int(x) for x in prompt_row.get("latent_shape", default_latent_shape_unpacked(resolution)))

    noise_path = rgbon_dir / "noise" / f"{pid}_slots_0_{target_n - 1}.safetensors"
    meta_path = rgbon_dir / "noise" / f"{pid}_slots_0_{target_n - 1}.json"
    if noise_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("seeds") == seeds:
            tensors = load_safetensors(noise_path)
            return seeds, tensors["noise"].float(), str(meta["noise_sha256"])

    noise, noise_sha = generate_prompt_noise(seeds, latent_shape)
    base_noise_p = run_dir / "cache" / pid / "noise.safetensors"
    if base_noise_p.exists():
        base_z = load_safetensors(base_noise_p)["noise"].float()
        if not torch.equal(noise[:base_k], base_z):
            raise RuntimeError(f"Base slot 0..{base_k - 1} noise mismatch against {base_noise_p}")

    atomic_write_safetensors(noise_path, {"noise": noise})
    atomic_write_json(
        meta_path,
        {
            "prompt_id": pid,
            "start_slot": 0,
            "end_slot": target_n - 1,
            "seeds": seeds,
            "latent_shape": list(latent_shape),
            "noise_sha256": noise_sha,
        },
    )
    return seeds, noise, noise_sha


# =============================================================================
# Stage 1: Generate M1 (Reward-Guided FMRG) for slots [0 .. target_n - 1]
# =============================================================================


def cmd_generate(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = Path(args.manifest) if args.manifest else resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    if target_n < base_k:
        raise ValueError(f"target_n ({target_n}) must be >= base k ({base_k})")

    rgbon_dir = _rgbon_root(run_dir, target_n)
    rgbon_dir.mkdir(parents=True, exist_ok=True)
    gen_cfg = cfg["generator"]
    loss_cfg = cfg["loss"]
    resolution = int(gen_cfg["resolution"])
    guidance_scale = float(gen_cfg["guidance_scale"])
    step_size = float(gen_cfg["step_size"])
    sample_mode = str(gen_cfg["sample_mode"])
    grad_norm_mode = str(gen_cfg["grad_norm_mode"])
    grad_checkpointing = bool(gen_cfg.get("grad_checkpointing", True))
    microbatch = int(args.microbatch or gen_cfg.get("microbatch", 1))
    eps = float(loss_cfg["eps"])

    if grad_norm_mode not in ("none", "normalize"):
        raise ValueError(f"Unsupported grad_norm_mode: {grad_norm_mode!r}")

    pending_rows: List[Dict[str, Any]] = []
    skipped_pids: List[str] = []
    for row in rows:
        pid = str(row["prompt_id"])
        done_p = rgbon_dir / "images" / "M1" / pid / f"done_0_{target_n - 1}.json"
        if done_p.exists() and not args.no_resume:
            done = json.loads(done_p.read_text(encoding="utf-8"))
            ok = (
                done.get("status") == "complete"
                and done.get("grad_norm_mode") == grad_norm_mode
                and float(done.get("step_size", -1.0)) == step_size
            )
            if ok:
                for slot in range(target_n):
                    p = _slot_png_path(rgbon_dir, pid, slot)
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
            "rgbon_dir": str(rgbon_dir),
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
        reward_scorer = MockImageRewardScorer(device="cpu")
    else:
        adapter = FluxFlowMapAdapter(cfg=cfg, prompts_to_precompute=prompts_to_precompute, device=args.device)
        reward_scorer = ImageRewardScorer(device=args.device, dtype=torch.float32)
    model_load_sec = time.perf_counter() - t_load0

    adapter.set_grad_checkpointing(grad_checkpointing)
    schedule = adapter.get_schedule(gen_cfg)
    corr_steps = [s for s in schedule if s.is_correction]
    tail_steps = [s for s in schedule if s.is_tail]

    completed_pids: List[str] = []
    for row in pending_rows:
        pid = str(row["prompt_id"])
        prompt_text = str(row["prompt"])
        seeds, z0_f32, noise_sha = _ensure_rg_noise(
            run_dir=run_dir,
            rgbon_dir=rgbon_dir,
            prompt_row=row,
            base_k=base_k,
            target_n=target_n,
            resolution=resolution,
        )
        prompt_state = adapter.get_prompt_state(prompt_text)

        if adapter.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(adapter.device)
        _sync_device(adapter.device)
        t0 = time.perf_counter()

        nfe_transformer = 0
        nfe_decoder = 0
        nfe_reward = 0
        vjp_count = 0
        png_shas: Dict[str, str] = {}
        img_dir = rgbon_dir / "images" / "M1" / pid
        img_dir.mkdir(parents=True, exist_ok=True)

        # Independent per-particle FMRG-J updates (chunked by microbatch for constant low VRAM).
        for offset in range(0, target_n, microbatch):
            end = min(target_n, offset + microbatch)
            z = z0_f32[offset:end].to(device=adapter.device, dtype=adapter.dtype).clone()

            for step in corr_steps:
                res = compute_reward_only_step_gradients(
                    adapter=adapter,
                    reward_scorer=reward_scorer,
                    z=z,
                    step=step,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    microbatch=end - offset,
                    sample_mode=sample_mode,
                )
                gR_f = res["gR"].detach().float()
                if not torch.isfinite(gR_f).all():
                    raise FloatingPointError(f"Non-finite reward gradient in M1 pid={pid} slots={offset}..{end - 1}")

                u_det = res["u_step"].detach()
                grad_dir = (-gR_f).to(device=z.device, dtype=torch.float32)
                if grad_norm_mode == "normalize":
                    spatial_dims = tuple(range(1, grad_dir.ndim))
                    g_norm = torch.linalg.vector_norm(grad_dir, dim=spatial_dims, keepdim=True)
                    u_norm = torch.linalg.vector_norm(u_det.float(), dim=spatial_dims, keepdim=True)
                    grad_dir = torch.where(
                        g_norm > eps,
                        grad_dir / (g_norm + 1e-8) * u_norm,
                        torch.zeros_like(grad_dir),
                    )
                grad_zt = (step_size * grad_dir).to(device=z.device, dtype=z.dtype)
                z = (z.detach() - step.dt * (u_det + grad_zt)).detach().to(dtype=adapter.dtype)
                if not torch.isfinite(z).all():
                    raise FloatingPointError(f"Non-finite latent in M1 pid={pid} slots={offset}..{end - 1}")

                nfe_transformer += int(res["nfe_transformer"])
                nfe_decoder += int(res["nfe_decoder"])
                nfe_reward += int(res["nfe_reward"])
                vjp_count += int(res["vjp_count"])

            with torch.no_grad():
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
                    slot = offset + local_i
                    out_png = img_dir / f"{slot}.png"
                    atomic_write_png(out_png, imgs[local_i])
                    png_shas[str(slot)] = sha256_file(out_png)

        _sync_device(adapter.device)
        wall_s = time.perf_counter() - t0
        atomic_write_json(
            img_dir / f"done_0_{target_n - 1}.json",
            {
                "status": "complete",
                "method": "M1",
                "prompt_id": pid,
                "start_slot": 0,
                "end_slot": target_n - 1,
                "n_generated": target_n,
                "grad_norm_mode": grad_norm_mode,
                "step_size": step_size,
                "seeds": seeds,
                "noise_sha256": noise_sha,
                "png_sha256": png_shas,
                "wall_seconds": round(wall_s, 6),
                "peak_memory_mb": _peak_memory_mb(adapter.device),
                "nfe_transformer": int(nfe_transformer),
                "nfe_decoder": int(nfe_decoder),
                "nfe_reward": int(nfe_reward),
                "vjp_count": int(vjp_count),
                "microbatch": microbatch,
            },
        )
        completed_pids.append(pid)
        print(
            f"[generate-M1] {len(completed_pids)}/{len(pending_rows)} pid={pid[:10]} "
            f"slots=0..{target_n - 1} wall={wall_s:.2f}s peak_vram={_peak_memory_mb(adapter.device):.1f}MB",
            flush=True,
        )

    del adapter, reward_scorer
    _free_gpu()
    summary = {
        "stage": "generate",
        "rgbon_dir": str(rgbon_dir),
        "target_n": target_n,
        "model_load_seconds": round(model_load_sec, 4),
        "completed": completed_pids,
        "skipped": skipped_pids,
    }
    atomic_write_json(rgbon_dir / "generate_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# Stage 2: Score all M1 slots [0 .. target_n - 1] + Top-8-of-N pairwise diversity
# =============================================================================


def cmd_score(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = Path(args.manifest) if args.manifest else resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    rgbon_dir = _rgbon_root(run_dir, target_n)
    rgbon_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu" if args.mock else str(args.device)

    cand_path = rgbon_dir / f"merged_m1_{target_n}.parquet"
    if cand_path.exists() and not args.no_resume:
        m1_df = pd.read_parquet(cand_path)
    else:
        records = []
        for row in rows:
            pid = str(row["prompt_id"])
            prompt_text = str(row["prompt"])
            repeat = int(row.get("repeat", 0))
            base_seeds = [int(s) for s in row["seeds"]]
            for slot in range(target_n):
                p = _slot_png_path(rgbon_dir, pid, slot)
                if not p.exists():
                    raise FileNotFoundError(f"Missing generated M1 PNG: {p}")
                seed = base_seeds[slot] if slot < base_k else derive_slot_seed(pid, slot, repeat=repeat)
                records.append(
                    {
                        "prompt_id": pid,
                        "method": "M1",
                        "slot": int(slot),
                        "seed": int(seed),
                        "png_sha": sha256_file(p),
                        "prompt": prompt_text,
                        "path": str(p),
                        "image_reward": np.nan,
                        "hpsv3": np.nan,
                        "pickscore": np.nan,
                        "clip_cos": np.nan,
                    }
                )
        m1_df = pd.DataFrame(records)
        atomic_write_parquet(cand_path, m1_df)

    paths_list = m1_df["path"].tolist()
    prompts_list = m1_df["prompt"].tolist()

    eval_timings: Dict[str, Any] = {}
    mock_bundle: Optional[MockOfflineEvaluatorBundle] = None
    if args.mock:
        mock_bundle = MockOfflineEvaluatorBundle(MockDINOv2Extractor(device="cpu"), include_hpsv3=True)

    # 1. ImageReward-v1.0
    if m1_df["image_reward"].isna().any():
        t0 = time.perf_counter()
        scorer = MockImageRewardScorer(device="cpu") if args.mock else ImageRewardScorer(device=device, dtype=torch.float32)
        scores = []
        for p, pr in zip(paths_list, prompts_list):
            with Image.open(p) as im:
                scores.append(float(scorer.score_pil([im.convert("RGB")], pr)[0]))
        m1_df["image_reward"] = scores
        atomic_write_parquet(cand_path, m1_df)
        eval_timings["ImageReward-v1.0"] = round(time.perf_counter() - t0, 3)
        del scorer
        _free_gpu()
        print(f"[score-M1] ImageReward-v1.0 complete ({len(scores)} imgs, {eval_timings['ImageReward-v1.0']}s)", flush=True)

    # 2. PickScore_v1
    if m1_df["pickscore"].isna().any():
        t0 = time.perf_counter()
        ev = mock_bundle if args.mock else PickScoreEvaluator(device=device)
        imgs = [Image.open(p).convert("RGB") for p in paths_list]
        scores = ev.score_pickscore(imgs, prompts_list) if args.mock else ev.score_batch(imgs, prompts_list)
        for im in imgs:
            im.close()
        m1_df["pickscore"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, m1_df)
        eval_timings["PickScore_v1"] = round(time.perf_counter() - t0, 3)
        if not args.mock:
            del ev
            _free_gpu()
        print(f"[score-M1] PickScore_v1 complete ({len(scores)} imgs, {eval_timings['PickScore_v1']}s)", flush=True)

    # 3. CLIP_ViT_L14
    if m1_df["clip_cos"].isna().any():
        t0 = time.perf_counter()
        ev = mock_bundle if args.mock else CLIPCosineEvaluator(device=device)
        imgs = [Image.open(p).convert("RGB") for p in paths_list]
        scores = ev.score_clip(imgs, prompts_list) if args.mock else ev.score_batch(imgs, prompts_list)
        for im in imgs:
            im.close()
        m1_df["clip_cos"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, m1_df)
        eval_timings["CLIP_ViT_L14"] = round(time.perf_counter() - t0, 3)
        if not args.mock:
            del ev
            _free_gpu()
        print(f"[score-M1] CLIP_ViT_L14 complete ({len(scores)} imgs, {eval_timings['CLIP_ViT_L14']}s)", flush=True)

    # 4. HPSv3
    if not args.skip_hpsv3 and m1_df["hpsv3"].isna().any():
        t0 = time.perf_counter()
        if args.mock:
            assert mock_bundle is not None
            scores = mock_bundle.score_hpsv3(paths_list, prompts_list)
        else:
            ev = HPSv3Evaluator(device=device, hpsv3_python=args.hpsv3_python)
            scores = ev.score_paths(paths_list, prompts_list)
            del ev
            _free_gpu()
        m1_df["hpsv3"] = [float(x) for x in scores]
        atomic_write_parquet(cand_path, m1_df)
        eval_timings["HPSv3"] = round(time.perf_counter() - t0, 3)
        print(f"[score-M1] HPSv3 complete ({len(scores)} imgs, {eval_timings['HPSv3']}s)", flush=True)

    # 5. Pairwise diversity (DreamSim, LPIPS, DINOv2) across unique Top-8-of-N pairs
    milestones = _nested_rg_milestones(base_k, target_n)
    unique_pairs_by_prompt: Dict[str, List[Tuple[int, int]]] = {}
    unique_slots_by_prompt: Dict[str, List[int]] = {}
    for row in rows:
        pid = str(row["prompt_id"])
        sub = m1_df[m1_df["prompt_id"] == pid].sort_values("slot")
        pair_set = set()
        slot_set = set()
        for n_val in milestones:
            sub_n = sub[sub["slot"] < n_val]
            if len(sub_n) < n_val:
                raise RuntimeError(f"Prompt {pid} has only {len(sub_n)} M1 slots, expected {n_val}")
            top8 = (
                sub_n.sort_values(by=["image_reward", "slot"], ascending=[False, True])
                .head(base_k)["slot"]
                .astype(int)
                .tolist()
            )
            top8 = sorted(top8)
            slot_set.update(top8)
            for idx_a in range(len(top8)):
                for idx_b in range(idx_a + 1, len(top8)):
                    pair_set.add((top8[idx_a], top8[idx_b]))
        unique_pairs_by_prompt[pid] = sorted(pair_set)
        unique_slots_by_prompt[pid] = sorted(slot_set)

    pair_cache_path = rgbon_dir / f"unique_pairs_{target_n}.parquet"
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
            imgs = [Image.open(_slot_png_path(rgbon_dir, pid, s)).convert("RGB") for s in slots]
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
        print(f"[score-M1] pairwise {col} complete ({len(pair_df)} unique pairs, {eval_timings[col]}s)", flush=True)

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
        "rgbon_dir": str(rgbon_dir),
        "n_scored": len(m1_df),
        "n_unique_pairs_scored": len(pair_df),
        "timings_seconds": eval_timings,
    }
    atomic_write_json(rgbon_dir / "score_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# Stage 3: Standalone Summary Report across Reward-Guided Best-of-N milestones
# =============================================================================


def cmd_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = Path(args.manifest) if args.manifest else resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    base_k = int(cfg["data"]["k"])
    target_n = int(args.target_n)
    rgbon_dir = _rgbon_root(run_dir, target_n)
    reports_dir = rgbon_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    milestones = _nested_rg_milestones(base_k, target_n)
    m1_df = pd.read_parquet(rgbon_dir / f"merged_m1_{target_n}.parquet")
    m1_pairs_df = pd.read_parquet(rgbon_dir / f"unique_pairs_{target_n}.parquet")
    rho_val = float(args.rho) if args.rho is not None else float("nan")

    m1_pair_lookup: Dict[Tuple[str, int, int], Tuple[float, float, float]] = {}
    for r in m1_pairs_df.itertuples(index=False):
        m1_pair_lookup[(str(r.prompt_id), int(r.slot_i), int(r.slot_j))] = (
            float(r.dreamsim),
            float(r.lpips),
            float(r.dino_dist),
        )

    pids = [str(r["prompt_id"]) for r in rows]
    top1_metrics = ["image_reward", "hpsv3", "pickscore", "clip_cos"]
    group8_metrics = [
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
    top1_by_label: Dict[str, Dict[str, List[float]]] = {f"RGBo{n}": {m: [] for m in top1_metrics} for n in milestones}
    group8_by_label: Dict[str, Dict[str, List[float]]] = {f"RGBo{n}": {m: [] for m in group8_metrics} for n in milestones}

    for pid in pids:
        sub_all = m1_df[m1_df["prompt_id"] == pid].sort_values("slot")
        for n_rg in milestones:
            lb = f"RGBo{n_rg}"
            sub_n = sub_all[sub_all["slot"] < n_rg].reset_index(drop=True)
            w_idx = select_winner_slot(sub_n["image_reward"].astype(float).tolist())
            for m in top1_metrics:
                top1_by_label[lb][m].append(float(sub_n[m].iloc[w_idx]))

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
                    d_ds, d_lp, d_dn = m1_pair_lookup[(pid, sa, sb)]
                    ds_p8.append((ia, ib, d_ds))
                    lp_p8.append((ia, ib, d_lp))
                    dn_p8.append((ia, ib, d_dn))
            ds_mat8 = build_distance_matrix(ds_p8, k=base_k)
            gm = per_prompt_group_metrics(
                reward=top8_df["image_reward"].astype(float).tolist(),
                dist=ds_mat8,
                rho=rho_val,
                held={
                    "hpsv3": top8_df["hpsv3"].astype(float).tolist(),
                    "pickscore": top8_df["pickscore"].astype(float).tolist(),
                    "clip_cos": top8_df["clip_cos"].astype(float).tolist(),
                },
                png_shas=top8_df["png_sha"].astype(str).tolist(),
            )
            b = group8_by_label[lb]
            b["min_reward"].append(float(gm["worst"]))
            b["mean_reward"].append(float(gm["mean"]))
            b["sat"].append(float(gm["sat"]))
            b["all_sat"].append(float(gm["all_sat"]))
            b["dreamsim_mean"].append(float(gm["diversity"]))
            b["dreamsim_min_pair"].append(float(gm["minimum"]))
            b["dreamsim_nn_mean"].append(float(gm["nn"]))
            b["lpips_mean"].append(float(np.mean([x[2] for x in lp_p8])))
            b["dino_dist_mean"].append(float(np.mean([x[2] for x in dn_p8])))
            b["hpsv3_mean"].append(float(gm["hpsv3_mean"]))
            b["pickscore_mean"].append(float(gm["pickscore_mean"]))
            b["clip_cos_mean"].append(float(gm["clip_cos_mean"]))

    # Save standalone CSV summaries
    top1_rows = []
    for n_rg in milestones:
        lb = f"RGBo{n_rg}"
        for m in top1_metrics:
            arr = np.asarray(top1_by_label[lb][m], dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            top1_rows.append(
                {
                    "method": lb,
                    "N": n_rg,
                    "metric": m,
                    "n_valid": int(fin.size),
                    "mean": float(fin.mean()) if fin.size else float("nan"),
                    "median": float(np.median(fin)) if fin.size else float("nan"),
                }
            )
    pd.DataFrame(top1_rows).to_csv(reports_dir / "RGBoN_Top1_summary.csv", index=False)

    group8_rows = []
    for n_rg in milestones:
        lb = f"RGBo{n_rg}"
        for m in group8_metrics:
            arr = np.asarray(group8_by_label[lb][m], dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            group8_rows.append(
                {
                    "method": lb,
                    "N": n_rg,
                    "metric": m,
                    "n_valid": int(fin.size),
                    "mean": float(fin.mean()) if fin.size else float("nan"),
                    "median": float(np.median(fin)) if fin.size else float("nan"),
                }
            )
    pd.DataFrame(group8_rows).to_csv(reports_dir / "RGBoN_Top8_summary.csv", index=False)

    rg_walls = []
    for pid in pids:
        dp = rgbon_dir / "images" / "M1" / pid / f"done_0_{target_n - 1}.json"
        if dp.exists():
            rg_walls.append(float(json.loads(dp.read_text(encoding="utf-8")).get("wall_seconds", 0.0)))
    rg_total_wall = sum(rg_walls)
    sec_per_rg_img = rg_total_wall / max(len(pids) * target_n, 1)

    def _mean(bucket: Dict[str, List[float]], m: str) -> str:
        arr = np.asarray(bucket[m], dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        return f"{float(fin.mean()):.4f}" if fin.size else "NA"

    col_labels = [f"RGBo{n}" for n in milestones]
    md = [
        f"# Reward-Guided Best-of-N Baseline (`M1`, `N={','.join(map(str, milestones))}`, `n={len(pids)}` prompts)",
        "",
        f"- **Directory**: `{rgbon_dir}` (`grad_norm_mode = {cfg['generator']['grad_norm_mode']}`, `step_size = {cfg['generator']['step_size']}`)",
        "- **Algorithm**: Independent per-particle FMRG-J Reward Guidance (`g_min = -gR`, 5 Transformer NFEs + 3 VJPs = 11 NFE-eq/image)",
        "",
        "## 1. Top-1 Winner (`RGBoN`, Metric = trục tung, Method = trục hoành)",
        "",
        "| Metric | " + " | ".join(f"`{lb}`" for lb in col_labels) + " |",
        "|---|" + "|".join("---:" for _ in col_labels) + "|",
    ]
    for m in top1_metrics:
        md.append(f"| `{m}` | " + " | ".join(f"`{_mean(top1_by_label[lb], m)}`" for lb in col_labels) + " |")

    md += [
        "",
        "## 2. Top-8 Group Quality & Diversity (`RG-Top8/N`, Metric = trục tung, Method = trục hoành)",
        "",
        "| Metric | " + " | ".join(f"`{lb}`" for lb in col_labels) + " |",
        "|---|" + "|".join("---:" for _ in col_labels) + "|",
    ]
    for m in group8_metrics:
        if m in ("sat", "all_sat") and not np.isfinite(rho_val):
            continue
        md.append(f"| `{m}` | " + " | ".join(f"`{_mean(group8_by_label[lb], m)}`" for lb in col_labels) + " |")

    md += [
        "",
        f"## 3. Compute Accounting ({len(pids)} prompts)",
        "",
        "| Metric | " + " | ".join(f"`RGBo{n}`" for n in milestones) + " |",
        "|---|" + "|".join("---:" for _ in milestones) + "|",
        "| `Total Guided Images` | " + " | ".join(f"`{len(pids) * n}`" for n in milestones) + " |",
        "| `Measured/Est. Wall (s)` | " + " | ".join(f"`{len(pids) * n * sec_per_rg_img:.1f}`" for n in milestones) + " |",
        "| `Transformer NFEs` | " + " | ".join(f"`{len(pids) * n * 5}`" for n in milestones) + " |",
        "| `VJPs` | " + " | ".join(f"`{len(pids) * n * 3}`" for n in milestones) + " |",
        "| `NFE-eq (1 VJP ≈ 2 fwd)` | " + " | ".join(f"`{len(pids) * n * 11}`" for n in milestones) + " |",
    ]

    report_md_path = reports_dir / f"rgbon{target_n}_summary.md"
    atomic_write_text(report_md_path, "\n".join(md) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    xs = milestones
    ys_t1 = [float(np.nanmean(top1_by_label[f"RGBo{n}"]["image_reward"])) for n in xs]
    axes[0].plot(xs, ys_t1, "D-", linewidth=2, color="#dc2626", label="Reward-Guided BoN (Top-1)")
    axes[0].set_title("Reward-Guided Best-of-N Top-1 Scaling")
    axes[0].set_xlabel("N (Reward-Guided candidates per prompt)")
    axes[0].set_ylabel("Mean Top-1 ImageReward")
    axes[0].set_xticks(xs)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    gx = [float(np.nanmean(group8_by_label[f"RGBo{n}"]["dreamsim_mean"])) for n in xs]
    gy = [float(np.nanmean(group8_by_label[f"RGBo{n}"]["mean_reward"])) for n in xs]
    axes[1].plot(gx, gy, "D-", linewidth=2, color="#dc2626", label="RG-Top8/N")
    for n_val, xp, yp in zip(xs, gx, gy):
        axes[1].annotate(f"N={n_val}", (xp, yp), textcoords="offset points", xytext=(6, 4), fontsize=9)
    axes[1].set_title("Reward-Guided Top-8 Quality vs Diversity")
    axes[1].set_xlabel("Mean DreamSim Diversity")
    axes[1].set_ylabel("Mean Top-8 ImageReward")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(reports_dir / f"rgbon{target_n}_scaling.png", dpi=160)
    plt.close(fig)

    summary = {
        "stage": "eval",
        "report_md": str(report_md_path),
        "plot_png": str(reports_dir / f"rgbon{target_n}_scaling.png"),
        "n_prompts": len(pids),
        "milestones": milestones,
    }
    print(json.dumps(summary, indent=2))
    return summary


def cmd_all(args: argparse.Namespace) -> None:
    cmd_generate(args)
    cmd_score(args)
    cmd_eval(args)
    if args.push_hf_repo:
        cfg = load_config(args.config)
        run_dir = resolve_run_dir(cfg, args.run_dir)
        push_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "push_bon_to_hf.py"),
            "push",
            "--run-dir",
            str(run_dir),
            "--method",
            "M1",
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
    p = argparse.ArgumentParser(description="Standalone Reward-Guided Best-of-N (M1 / FMRG reward-only) runner.")
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/pilot_m1_norm.yaml)")
        sp.add_argument("--run-dir", default=None, help="Optional override for output run directory")
        sp.add_argument("--manifest", default=None, help="Optional override path to manifest.jsonl")
        sp.add_argument("--target-n", type=int, default=16, help="Total Reward-Guided particles per prompt (default: 16)")
        sp.add_argument("--rho", type=float, default=None, help="Optional SAT threshold rho (e.g. 0.8230)")
        sp.add_argument("--limit", type=int, default=None, help="Optional limit on number of prompts")
        sp.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
        sp.add_argument("--microbatch", type=int, default=None, help="Override microbatch size")
        sp.add_argument("--hpsv3-python", default=None, help="Path to isolated HPSv3 venv python")
        sp.add_argument("--skip-hpsv3", action="store_true", help="Skip HPSv3 during score")
        sp.add_argument("--no-resume", action="store_true", help="Recompute instead of resuming")
        sp.add_argument("--mock", action="store_true", help="Use deterministic CPU mock models for testing")
        sp.add_argument("--push-hf-repo", default=None, help="Optional HF dataset repo to push M1 images/scores")
        sp.add_argument("--hf-path-in-repo", default="fmrg20_m1_rgbon", help="Subfolder inside HF dataset repo")
        sp.add_argument("--delete-local-after-push", action="store_true", help="Delete local M1 PNGs after verified HF push")

    for name, fn in [
        ("generate", cmd_generate),
        ("score", cmd_score),
        ("eval", cmd_eval),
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
