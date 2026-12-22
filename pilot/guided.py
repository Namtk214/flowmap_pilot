"""Unified M0 / M7 / M10 FMRG-J trajectory runner with exact microbatched group VJP and resume."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from pilot.cache import M0RefCache, load_m0_ref_cache, save_m0_ref_cache
from pilot.config import (
    build_resolved_config,
    collect_versions,
    m0_cache_fingerprint,
    method_fingerprint,
    resolve_manifest_path,
    resolve_run_dir,
)
from pilot.flux import BaseFlowMapAdapter, PromptState, StepSpec
from pilot.losses import combine_group_gradients, diversity_loss_with_diagnostics
from pilot.manifest import load_manifest, load_prompt_noise
from pilot.reward import BaseDINOExtractor, BaseRewardScorer
from pilot.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_png,
    atomic_write_yaml,
    group_image_dir,
    group_steps_path,
    record_group_failure,
    verify_group_done,
    write_group_done,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    return 0.0


@dataclass
class GroupRunResult:
    method: str
    prompt_id: str
    skipped: bool
    images_rgb01: Optional[torch.Tensor]  # [K, 3, H, W] float32 if freshly executed
    step_logs: List[Dict[str, Any]]
    cost_summary: Dict[str, Any]
    ref_cache: Optional[M0RefCache] = None


def _run_tail_steps(
    adapter: BaseFlowMapAdapter,
    z: torch.Tensor,
    tail_steps: List[StepSpec],
    prompt_state: PromptState,
    guidance_scale: float,
    microbatch: int,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], int]:
    """Run trailing unguided flow-map steps to t=0 identically for M0, M7, and M10."""
    k = int(z.shape[0])
    nfe_transformer = 0
    tail_logs: List[Dict[str, Any]] = []

    with torch.no_grad():
        for step in tail_steps:
            _sync_device(adapter.device)
            t0 = time.perf_counter()
            u_chunks = []
            for s0 in range(0, k, microbatch):
                s1 = min(k, s0 + microbatch)
                out = adapter.predict_lookahead_and_hidden(
                    z=z[s0:s1],
                    t_cur=step.t_cur,
                    t_next_target=step.target_of_lookahead,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    capture_hidden=False,
                    require_grad=False,
                )
                u_chunks.append(out.velocity.detach())
                nfe_transformer += s1 - s0
            u_all = torch.cat(u_chunks, dim=0)
            z = (z - step.dt * u_all).detach().to(dtype=adapter.dtype)
            _sync_device(adapter.device)
            tail_logs.append(
                {
                    "j": None,
                    "step_index": step.step_index,
                    "t_cur": step.t_cur,
                    "t_next_solver": step.t_next_solver,
                    "target_of_lookahead": step.target_of_lookahead,
                    "is_correction": False,
                    "is_tail": True,
                    "nfe_transformer": k,
                    "nfe_decoder": 0,
                    "nfe_reward": 0,
                    "vjp_count": 0,
                    "nan_count": int((~torch.isfinite(z)).sum().item()),
                    "peak_memory_mb": _peak_memory_mb(adapter.device),
                    "seconds": round(time.perf_counter() - t0, 6),
                }
            )
    return z, tail_logs, nfe_transformer


def _decode_final_images(
    adapter: BaseFlowMapAdapter,
    z_final: torch.Tensor,
    microbatch: int,
) -> Tuple[torch.Tensor, int]:
    k = int(z_final.shape[0])
    imgs = []
    with torch.no_grad():
        for s0 in range(0, k, microbatch):
            s1 = min(k, s0 + microbatch)
            imgs.append(adapter.decode_latents(z_final[s0:s1]).detach().float())
    return torch.cat(imgs, dim=0), k


def run_m0_prompt(
    cfg: Dict[str, Any],
    adapter: BaseFlowMapAdapter,
    dino_extractor: BaseDINOExtractor,
    prompt_row: Dict[str, Any],
    run_dir: Path,
    save_debug_latents: bool = False,
    resume: bool = True,
    extra_fingerprint_meta: Optional[Dict[str, Any]] = None,
) -> GroupRunResult:
    """Execute M0 (unguided trajectory matching guided transitions), cache H0 & D0_final, save 8 PNGs."""
    gen_cfg = cfg["generator"]
    prompt_id = str(prompt_row["prompt_id"])
    prompt_text = str(prompt_row["prompt"])
    seeds = [int(s) for s in prompt_row["seeds"]]
    noise_sha = str(prompt_row["noise_sha256"])
    k = len(seeds)
    microbatch = int(gen_cfg["microbatch"])
    guidance_scale = float(gen_cfg["guidance_scale"])

    cache_fp = m0_cache_fingerprint(cfg, prompt_id, prompt_text, noise_sha, extra=extra_fingerprint_meta)
    group_fp = method_fingerprint(cfg, "M0", prompt_id, prompt_text, noise_sha, extra=extra_fingerprint_meta)

    if resume:
        existing_ref = load_m0_ref_cache(run_dir, prompt_id, cache_fp, expected_noise_sha256=noise_sha)
        if existing_ref is not None and verify_group_done(
            run_dir, "M0", prompt_id, group_fp, k=k, expected_noise_sha256=noise_sha
        ):
            return GroupRunResult(
                method="M0",
                prompt_id=prompt_id,
                skipped=True,
                images_rgb01=None,
                step_logs=[],
                cost_summary={"skipped_resumed": True},
                ref_cache=existing_ref,
            )

    adapter.set_grad_checkpointing(False)
    z0_f32 = load_prompt_noise(run_dir, prompt_id, expected_noise_sha256=noise_sha)
    z = z0_f32.to(device=adapter.device, dtype=adapter.dtype).clone()
    prompt_state = adapter.get_prompt_state(prompt_text)

    schedule = adapter.get_schedule(gen_cfg)
    corr_steps = [s for s in schedule if s.is_correction]
    tail_steps = [s for s in schedule if s.is_tail]

    _reset_peak_memory(adapter.device)
    _sync_device(adapter.device)
    t_gen_start = time.perf_counter()

    h0_list: List[torch.Tensor] = []
    times_list: List[List[float]] = []
    z_pre_list: List[torch.Tensor] = []
    step_logs: List[Dict[str, Any]] = []
    last_hook_info: Dict[str, Any] = {}
    nfe_transformer = 0

    with torch.no_grad():
        for step in corr_steps:
            _sync_device(adapter.device)
            t_step0 = time.perf_counter()
            if save_debug_latents:
                z_pre_list.append(z.detach().cpu().float())

            u_chunks = []
            h_chunks = []
            for s0 in range(0, k, microbatch):
                s1 = min(k, s0 + microbatch)
                out = adapter.predict_lookahead_and_hidden(
                    z=z[s0:s1],
                    t_cur=step.t_cur,
                    t_next_target=step.target_of_lookahead,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    capture_hidden=True,
                    require_grad=False,
                )
                assert out.hidden is not None and out.hook_info is not None
                u_chunks.append(out.velocity.detach())
                h_chunks.append(out.hidden.detach().float())
                last_hook_info = out.hook_info.to_dict()
                nfe_transformer += s1 - s0

            u_all = torch.cat(u_chunks, dim=0)
            h_all = torch.cat(h_chunks, dim=0)
            h0_list.append(h_all.cpu())
            times_list.append([step.t_cur, step.t_next_solver, step.target_of_lookahead])

            # Exact M0 transition (same as guided with correction disabled; flow_map1 uses u_step = u).
            if str(gen_cfg["sample_mode"]) == "flow_map2":
                u_step_chunks = []
                for s0 in range(0, k, microbatch):
                    s1 = min(k, s0 + microbatch)
                    out_s = adapter.predict_lookahead_and_hidden(
                        z=z[s0:s1],
                        t_cur=step.t_cur,
                        t_next_target=step.t_next_solver,
                        prompt_state=prompt_state,
                        guidance_scale=guidance_scale,
                        capture_hidden=False,
                        require_grad=False,
                    )
                    u_step_chunks.append(out_s.velocity.detach())
                    nfe_transformer += s1 - s0
                u_step = torch.cat(u_step_chunks, dim=0)
            else:
                u_step = u_all

            z = (z - step.dt * u_step).detach().to(dtype=adapter.dtype)
            _sync_device(adapter.device)
            step_logs.append(
                {
                    "j": step.correction_idx,
                    "step_index": step.step_index,
                    "t_cur": step.t_cur,
                    "t_next_solver": step.t_next_solver,
                    "target_of_lookahead": step.target_of_lookahead,
                    "is_correction": True,
                    "is_tail": False,
                    "trace_x": None,
                    "trace_y": None,
                    "L_raw": 0.0,
                    "L": 0.0,
                    "r": None,
                    "rms_gR": 0.0,
                    "rms_gD": 0.0,
                    "a": 0.0,
                    "diversity_active": False,
                    "cosine_gR_neg_gD": None,
                    "norm_update": 0.0,
                    "vjp_count": 0,
                    "nfe_transformer": k if str(gen_cfg["sample_mode"]) != "flow_map2" else 2 * k,
                    "nfe_decoder": 0,
                    "nfe_reward": 0,
                    "nan_count": int((~torch.isfinite(z)).sum().item()),
                    "peak_memory_mb": _peak_memory_mb(adapter.device),
                    "seconds": round(time.perf_counter() - t_step0, 6),
                }
            )

    z_final, tail_logs, tail_nfe = _run_tail_steps(
        adapter=adapter,
        z=z,
        tail_steps=tail_steps,
        prompt_state=prompt_state,
        guidance_scale=guidance_scale,
        microbatch=microbatch,
    )
    step_logs.extend(tail_logs)
    nfe_transformer += tail_nfe

    images_rgb01, nfe_decoder = _decode_final_images(adapter, z_final, microbatch=microbatch)
    _sync_device(adapter.device)
    pure_bo8_gen_seconds = time.perf_counter() - t_gen_start
    gen_peak_mem_mb = _peak_memory_mb(adapter.device)

    # Extra reference extraction cost: DINOv2-L/14 CLS on decoded RGB float BEFORE PNG quantization.
    _sync_device(adapter.device)
    t_dino0 = time.perf_counter()
    with torch.no_grad():
        d0_final = dino_extractor.extract_tensor(images_rgb01, microbatch=k).detach().cpu().float()
    _sync_device(adapter.device)
    dino_ref_seconds = time.perf_counter() - t_dino0

    H0 = torch.stack(h0_list, dim=0)  # [J, K, dH]
    times_tensor = torch.tensor(times_list, dtype=torch.float32)  # [J, 3]
    z_pre_tensor = torch.stack(z_pre_list, dim=0) if z_pre_list else None

    extra_ref_cost = {
        "dino_seconds": round(dino_ref_seconds, 6),
        "nfe_dino": k,
        "hook_extra_transformer_nfe": 0,  # captured in-pass during M0 lookahead
    }
    ref_cache = save_m0_ref_cache(
        run_dir=run_dir,
        prompt_id=prompt_id,
        cache_fingerprint=cache_fp,
        noise_sha256=noise_sha,
        H0=H0,
        D0_final=d0_final,
        times=times_tensor,
        schedule_trace=[s.to_dict() for s in schedule],
        hook_info=last_hook_info,
        extra_ref_cost=extra_ref_cost,
        z_pre_corr=z_pre_tensor,
    )

    # Save 8 final PNGs atomically.
    img_dir = group_image_dir(run_dir, "M0", prompt_id)
    for slot in range(k):
        atomic_write_png(img_dir / f"{slot}.png", images_rgb01[slot])

    atomic_write_jsonl(group_steps_path(run_dir, "M0", prompt_id), step_logs)
    cost_summary = {
        "method": "M0",
        "prompt_id": prompt_id,
        "wall_seconds": round(pure_bo8_gen_seconds, 6),
        "extra_ref_seconds": round(dino_ref_seconds, 6),
        "total_seconds_with_ref": round(pure_bo8_gen_seconds + dino_ref_seconds, 6),
        "peak_memory_mb": gen_peak_mem_mb,
        "nfe_transformer": int(nfe_transformer),
        "nfe_decoder": int(nfe_decoder),
        "nfe_dino": int(k),
        "nfe_reward": 0,
        "vjp_count": 0,
        "J": len(corr_steps),
        "microbatch": microbatch,
    }
    write_group_done(
        run_dir=run_dir,
        method="M0",
        prompt_id=prompt_id,
        fingerprint=group_fp,
        seeds=seeds,
        noise_sha256=noise_sha,
        cost_summary=cost_summary,
        extra={"hook_info": last_hook_info, "cache_fingerprint": cache_fp},
    )

    return GroupRunResult(
        method="M0",
        prompt_id=prompt_id,
        skipped=False,
        images_rgb01=images_rgb01,
        step_logs=step_logs,
        cost_summary=cost_summary,
        ref_cache=ref_cache,
    )


def compute_guided_step_gradients(
    method: str,
    adapter: BaseFlowMapAdapter,
    reward_scorer: BaseRewardScorer,
    z: torch.Tensor,
    step: StepSpec,
    prompt_state: PromptState,
    ref_tensor: torch.Tensor,
    h0_tensor: Optional[torch.Tensor],
    guidance_scale: float,
    microbatch: int,
    sample_mode: str,
    loss_gate: float,
    eps: float,
) -> Dict[str, Any]:
    """Compute exact 8-particle (gR, gD, u_step, rewards, L_div, diagnostics).

    Supports both full-batch (`microbatch == K`, single graph) and memory-bounded
    microbatching (`microbatch < K`, exact 2-pass group VJP per Section 7).
    Never computes Gram/Bures loss on a single slot!
    """
    k = int(z.shape[0])
    if k != 8:
        raise ValueError(f"Expected group size K=8, got {k}")
    if microbatch < 1 or microbatch > k or (k % microbatch != 0):
        raise ValueError(f"microbatch ({microbatch}) must divide K ({k})")

    z_frozen = z.detach()
    nfe_transformer = 0
    nfe_decoder = 0
    nfe_reward = 0
    vjp_count = 0
    max_replay_diff = 0.0
    last_hook_info: Dict[str, Any] = {}

    if microbatch == k:
        # Full-batch single graph path.
        z_in = z_frozen.clone().requires_grad_(True)
        out = adapter.predict_lookahead_and_hidden(
            z=z_in,
            t_cur=step.t_cur,
            t_next_target=step.target_of_lookahead,
            prompt_state=prompt_state,
            guidance_scale=guidance_scale,
            capture_hidden=True,
            require_grad=True,
        )
        assert out.hidden is not None and out.hook_info is not None
        last_hook_info = out.hook_info.to_dict()
        nfe_transformer += k

        img01 = adapter.decode_latents(out.zhat)
        nfe_decoder += k
        rewards = reward_scorer.score_tensor(img01, prompt_state.prompt)
        nfe_reward += k

        L_div, div_diag = diversity_loss_with_diagnostics(
            method=method,
            h=out.hidden,
            ref=ref_tensor.detach(),
            h0=h0_tensor.detach() if h0_tensor is not None else None,
            eps=eps,
        )
        run_div_grad = div_diag.clamped_loss > loss_gate

        gR = torch.autograd.grad(rewards.sum(), z_in, retain_graph=run_div_grad)[0].detach()
        vjp_count += k
        if run_div_grad:
            gD = torch.autograd.grad(L_div, z_in, retain_graph=False)[0].detach()
            vjp_count += k
        else:
            gD = torch.zeros_like(gR)

        u_lookahead = out.velocity.detach()
        rewards_det = rewards.detach().float()
    else:
        # Exact 2-pass microbatched group VJP (Section 7).
        # Pass 1: collect detached guided hidden features across all 8 slots (no_grad).
        f_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for s0 in range(0, k, microbatch):
                s1 = s0 + microbatch
                out1 = adapter.predict_lookahead_and_hidden(
                    z=z_frozen[s0:s1],
                    t_cur=step.t_cur,
                    t_next_target=step.target_of_lookahead,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    capture_hidden=True,
                    require_grad=False,
                )
                assert out1.hidden is not None
                f_chunks.append(out1.hidden.detach().float())
                nfe_transformer += s1 - s0

        gh = torch.cat(f_chunks, dim=0).detach().float().requires_grad_(True)
        L_div, div_diag = diversity_loss_with_diagnostics(
            method=method,
            h=gh,
            ref=ref_tensor.detach(),
            h0=h0_tensor.detach() if h0_tensor is not None else None,
            eps=eps,
        )
        run_div_grad = div_diag.clamped_loss > loss_gate
        if run_div_grad:
            v_all = torch.autograd.grad(L_div, gh, retain_graph=False)[0].detach().float()
        else:
            v_all = torch.zeros_like(gh)

        # Pass 2: replay chunks with grad enabled; compute gR_chunk and VJP gD_chunk.
        gR_chunks: List[torch.Tensor] = []
        gD_chunks: List[torch.Tensor] = []
        r_chunks: List[torch.Tensor] = []
        u_chunks: List[torch.Tensor] = []

        for chunk_idx, s0 in enumerate(range(0, k, microbatch)):
            s1 = s0 + microbatch
            z_chunk = z_frozen[s0:s1].detach().clone().requires_grad_(True)
            out2 = adapter.predict_lookahead_and_hidden(
                z=z_chunk,
                t_cur=step.t_cur,
                t_next_target=step.target_of_lookahead,
                prompt_state=prompt_state,
                guidance_scale=guidance_scale,
                capture_hidden=True,
                require_grad=True,
            )
            assert out2.hidden is not None and out2.hook_info is not None
            last_hook_info = out2.hook_info.to_dict()
            nfe_transformer += s1 - s0

            diff_c = float((out2.hidden.detach().float() - f_chunks[chunk_idx]).abs().max().item())
            max_replay_diff = max(max_replay_diff, diff_c)

            img_chunk = adapter.decode_latents(out2.zhat)
            nfe_decoder += s1 - s0
            r_chunk = reward_scorer.score_tensor(img_chunk, prompt_state.prompt)
            nfe_reward += s1 - s0

            gR_c = torch.autograd.grad(r_chunk.sum(), z_chunk, retain_graph=run_div_grad)[0].detach()
            vjp_count += s1 - s0
            if run_div_grad:
                gD_c = torch.autograd.grad(
                    out2.hidden.float(),
                    z_chunk,
                    grad_outputs=v_all[s0:s1].to(device=out2.hidden.device, dtype=torch.float32),
                    retain_graph=False,
                )[0].detach()
                vjp_count += s1 - s0
            else:
                gD_c = torch.zeros_like(gR_c)

            gR_chunks.append(gR_c)
            gD_chunks.append(gD_c)
            r_chunks.append(r_chunk.detach().float())
            u_chunks.append(out2.velocity.detach())

        gR = torch.cat(gR_chunks, dim=0)
        gD = torch.cat(gD_chunks, dim=0)
        rewards_det = torch.cat(r_chunks, dim=0)
        u_lookahead = torch.cat(u_chunks, dim=0)

    if sample_mode == "flow_map2":
        u_step_chunks = []
        with torch.no_grad():
            for s0 in range(0, k, microbatch):
                s1 = min(k, s0 + microbatch)
                out_s = adapter.predict_lookahead_and_hidden(
                    z=z_frozen[s0:s1],
                    t_cur=step.t_cur,
                    t_next_target=step.t_next_solver,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    capture_hidden=False,
                    require_grad=False,
                )
                u_step_chunks.append(out_s.velocity.detach())
                nfe_transformer += s1 - s0
        u_step = torch.cat(u_step_chunks, dim=0)
    else:
        u_step = u_lookahead

    return {
        "gR": gR,
        "gD": gD,
        "u_step": u_step,
        "rewards": rewards_det,
        "div_diag": div_diag,
        "hook_info": last_hook_info,
        "nfe_transformer": nfe_transformer,
        "nfe_decoder": nfe_decoder,
        "nfe_reward": nfe_reward,
        "vjp_count": vjp_count,
        "max_replay_diff": max_replay_diff,
    }


def run_guided_prompt(
    method: str,
    cfg: Dict[str, Any],
    adapter: BaseFlowMapAdapter,
    reward_scorer: BaseRewardScorer,
    ref_cache: M0RefCache,
    prompt_row: Dict[str, Any],
    run_dir: Path,
    resume: bool = True,
    extra_fingerprint_meta: Optional[Dict[str, Any]] = None,
) -> GroupRunResult:
    """Execute M7 or M10 FMRG-J guided generation starting from original cached noise."""
    if method not in {"M7", "M10"}:
        raise ValueError(f"Expected guided method M7 or M10, got {method!r}")

    gen_cfg = cfg["generator"]
    loss_cfg = cfg["loss"]
    prompt_id = str(prompt_row["prompt_id"])
    prompt_text = str(prompt_row["prompt"])
    seeds = [int(s) for s in prompt_row["seeds"]]
    noise_sha = str(prompt_row["noise_sha256"])
    k = len(seeds)

    microbatch = int(gen_cfg["microbatch"])
    guidance_scale = float(gen_cfg["guidance_scale"])
    step_size = float(gen_cfg["step_size"])
    sample_mode = str(gen_cfg["sample_mode"])
    grad_norm_mode = str(gen_cfg["grad_norm_mode"])
    grad_checkpointing = bool(gen_cfg.get("grad_checkpointing", True))
    beta = float(loss_cfg["beta"])
    eps = float(loss_cfg["eps"])
    loss_gate = float(loss_cfg["loss_gate"])

    if grad_norm_mode not in ("none", "normalize"):
        raise ValueError(f"Unsupported grad_norm_mode: {grad_norm_mode!r}; expected 'none' or 'normalize'")

    group_fp = method_fingerprint(cfg, method, prompt_id, prompt_text, noise_sha, extra=extra_fingerprint_meta)
    if resume and verify_group_done(
        run_dir, method, prompt_id, group_fp, k=k, expected_noise_sha256=noise_sha
    ):
        return GroupRunResult(
            method=method,
            prompt_id=prompt_id,
            skipped=True,
            images_rgb01=None,
            step_logs=[],
            cost_summary={"skipped_resumed": True},
        )

    # Verify detached M0 references before running.
    if ref_cache.H0.requires_grad or ref_cache.D0_final.requires_grad:
        raise RuntimeError("M0 reference cache tensors must be detached.")

    z0_f32 = load_prompt_noise(run_dir, prompt_id, expected_noise_sha256=noise_sha)
    z = z0_f32.to(device=adapter.device, dtype=adapter.dtype).clone()
    prompt_state = adapter.get_prompt_state(prompt_text)

    schedule = adapter.get_schedule(gen_cfg)
    corr_steps = [s for s in schedule if s.is_correction]
    tail_steps = [s for s in schedule if s.is_tail]
    if len(corr_steps) != int(ref_cache.H0.shape[0]):
        raise RuntimeError(
            f"Correction step count J={len(corr_steps)} does not match M0 cache J={ref_cache.H0.shape[0]}."
        )

    adapter.set_grad_checkpointing(grad_checkpointing)
    _reset_peak_memory(adapter.device)
    _sync_device(adapter.device)
    t_start = time.perf_counter()

    step_logs: List[Dict[str, Any]] = []
    tot_nfe_transformer = 0
    tot_nfe_decoder = 0
    tot_nfe_reward = 0
    tot_vjp = 0
    active_diversity_steps = 0
    last_hook_info: Dict[str, Any] = {}

    try:
        for step in corr_steps:
            assert step.correction_idx is not None
            j = step.correction_idx
            _sync_device(adapter.device)
            t_step0 = time.perf_counter()

            # Verify time alignment with M0 cache.
            cached_t_cur = float(ref_cache.times[j, 0].item())
            if abs(cached_t_cur - step.t_cur) > 1e-5:
                raise RuntimeError(
                    f"Time mismatch at step j={j}: current t_cur={step.t_cur} vs M0 cache {cached_t_cur}"
                )

            if method == "M7":
                ref_t = ref_cache.H0[j].detach().to(device=adapter.device, dtype=torch.float32)
                h0_t = None
            else:
                ref_t = ref_cache.D0_final.detach().to(device=adapter.device, dtype=torch.float32)
                h0_t = ref_cache.H0[j].detach().to(device=adapter.device, dtype=torch.float32)

            res = compute_guided_step_gradients(
                method=method,
                adapter=adapter,
                reward_scorer=reward_scorer,
                z=z,
                step=step,
                prompt_state=prompt_state,
                ref_tensor=ref_t,
                h0_tensor=h0_t,
                guidance_scale=guidance_scale,
                microbatch=microbatch,
                sample_mode=sample_mode,
                loss_gate=loss_gate,
                eps=eps,
            )
            div_diag = res["div_diag"]
            last_hook_info = res["hook_info"]

            comb = combine_group_gradients(
                gR=res["gR"],
                gD=res["gD"],
                loss_value=div_diag.clamped_loss,
                beta=beta,
                loss_gate=loss_gate,
                eps=eps,
            )
            if comb.diversity_active:
                active_diversity_steps += 1

            # Exact FMRG-J GD update (matching vendor/fmrg/fluxfm_sampler_reward.py):
            #   grad_dir = -gR + beta * a * gD
            #   if grad_norm_mode == "normalize":
            #       grad_dir = (grad_dir / (||grad_dir||_sample + 1e-8)) * ||u_step||_sample
            #   grad_zt = step_size * grad_dir
            #   guided_velocity = u_step.detach() + grad_zt
            #   z_next = z - dt * guided_velocity
            u_det = res["u_step"].detach()
            grad_dir = comb.g_min.to(device=z.device, dtype=torch.float32)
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
            guided_velocity = u_det + grad_zt
            z_next = (z.detach() - step.dt * guided_velocity).detach().to(dtype=adapter.dtype)

            nan_count = int((~torch.isfinite(z_next)).sum().item())
            if nan_count > 0:
                raise FloatingPointError(f"Non-finite latent after {method} step j={j} (nan_count={nan_count})")

            norm_update = float(torch.linalg.vector_norm((step.dt * grad_zt).float()).item())
            z = z_next

            tot_nfe_transformer += int(res["nfe_transformer"])
            tot_nfe_decoder += int(res["nfe_decoder"])
            tot_nfe_reward += int(res["nfe_reward"])
            tot_vjp += int(res["vjp_count"])

            _sync_device(adapter.device)
            step_logs.append(
                {
                    "j": j,
                    "step_index": step.step_index,
                    "t_cur": step.t_cur,
                    "t_next_solver": step.t_next_solver,
                    "target_of_lookahead": step.target_of_lookahead,
                    "is_correction": True,
                    "is_tail": False,
                    "trace_x": div_diag.trace_x,
                    "trace_y": div_diag.trace_y,
                    "trace_h0": div_diag.trace_h0,
                    "trace_dref_raw": div_diag.trace_dref_raw,
                    "scale_ratio": div_diag.scale_ratio,
                    "L_raw": div_diag.raw_loss,
                    "L": div_diag.clamped_loss,
                    "singular_values": div_diag.singular_values,
                    "r": [float(v) for v in res["rewards"].cpu().tolist()],
                    "rms_gR": comb.rms_gR,
                    "rms_gD": comb.rms_gD,
                    "a": comb.scale_a,
                    "diversity_active": comb.diversity_active,
                    "norm_gR": comb.norm_before,
                    "norm_combined": comb.norm_after,
                    "norm_ratio": comb.norm_ratio,
                    "cosine_gR_neg_gD": comb.cosine_gR_neg_gD,
                    "norm_update": norm_update,
                    "max_replay_diff": res["max_replay_diff"],
                    "vjp_count": int(res["vjp_count"]),
                    "nfe_transformer": int(res["nfe_transformer"]),
                    "nfe_decoder": int(res["nfe_decoder"]),
                    "nfe_reward": int(res["nfe_reward"]),
                    "nan_count": nan_count,
                    "peak_memory_mb": _peak_memory_mb(adapter.device),
                    "seconds": round(time.perf_counter() - t_step0, 6),
                }
            )
    finally:
        adapter.set_grad_checkpointing(False)

    z_final, tail_logs, tail_nfe = _run_tail_steps(
        adapter=adapter,
        z=z,
        tail_steps=tail_steps,
        prompt_state=prompt_state,
        guidance_scale=guidance_scale,
        microbatch=microbatch,
    )
    step_logs.extend(tail_logs)
    tot_nfe_transformer += tail_nfe

    images_rgb01, dec_nfe = _decode_final_images(adapter, z_final, microbatch=microbatch)
    tot_nfe_decoder += dec_nfe
    _sync_device(adapter.device)
    wall_seconds = time.perf_counter() - t_start

    img_dir = group_image_dir(run_dir, method, prompt_id)
    for slot in range(k):
        atomic_write_png(img_dir / f"{slot}.png", images_rgb01[slot])

    atomic_write_jsonl(group_steps_path(run_dir, method, prompt_id), step_logs)
    cost_summary = {
        "method": method,
        "prompt_id": prompt_id,
        "wall_seconds": round(wall_seconds, 6),
        "peak_memory_mb": _peak_memory_mb(adapter.device),
        "nfe_transformer": int(tot_nfe_transformer),
        "nfe_decoder": int(tot_nfe_decoder),
        "nfe_dino": 0,  # M7 and M10 never run DINO during generation!
        "nfe_reward": int(tot_nfe_reward),
        "vjp_count": int(tot_vjp),
        "J": len(corr_steps),
        "active_diversity_steps": int(active_diversity_steps),
        "microbatch": microbatch,
    }
    write_group_done(
        run_dir=run_dir,
        method=method,
        prompt_id=prompt_id,
        fingerprint=group_fp,
        seeds=seeds,
        noise_sha256=noise_sha,
        cost_summary=cost_summary,
        extra={"hook_info": last_hook_info, "m0_cache_fingerprint": ref_cache.cache_fingerprint},
    )

    return GroupRunResult(
        method=method,
        prompt_id=prompt_id,
        skipped=False,
        images_rgb01=images_rgb01,
        step_logs=step_logs,
        cost_summary=cost_summary,
    )


def compute_reward_only_step_gradients(
    adapter: BaseFlowMapAdapter,
    reward_scorer: BaseRewardScorer,
    z: torch.Tensor,
    step: StepSpec,
    prompt_state: PromptState,
    guidance_scale: float,
    microbatch: int,
    sample_mode: str,
) -> Dict[str, Any]:
    """Single-pass per-particle FMRG-J reward gradient (M1: no hidden hook, no Pass-1 replay, 1 VJP/particle)."""
    k = int(z.shape[0])
    z_frozen = z.detach()
    nfe_transformer = 0
    nfe_decoder = 0
    nfe_reward = 0
    vjp_count = 0

    gR_chunks: List[torch.Tensor] = []
    r_chunks: List[torch.Tensor] = []
    u_chunks: List[torch.Tensor] = []

    for s0 in range(0, k, microbatch):
        s1 = min(k, s0 + microbatch)
        z_chunk = z_frozen[s0:s1].detach().clone().requires_grad_(True)
        out = adapter.predict_lookahead_and_hidden(
            z=z_chunk,
            t_cur=step.t_cur,
            t_next_target=step.target_of_lookahead,
            prompt_state=prompt_state,
            guidance_scale=guidance_scale,
            capture_hidden=False,
            require_grad=True,
        )
        nfe_transformer += s1 - s0

        img_chunk = adapter.decode_latents(out.zhat)
        nfe_decoder += s1 - s0
        r_chunk = reward_scorer.score_tensor(img_chunk, prompt_state.prompt)
        nfe_reward += s1 - s0

        gR_c = torch.autograd.grad(r_chunk.sum(), z_chunk, retain_graph=False)[0].detach()
        vjp_count += s1 - s0

        gR_chunks.append(gR_c)
        r_chunks.append(r_chunk.detach().float())
        u_chunks.append(out.velocity.detach())

    gR = torch.cat(gR_chunks, dim=0)
    rewards_det = torch.cat(r_chunks, dim=0)
    u_lookahead = torch.cat(u_chunks, dim=0)

    if sample_mode == "flow_map2":
        u_step_chunks = []
        with torch.no_grad():
            for s0 in range(0, k, microbatch):
                s1 = min(k, s0 + microbatch)
                out_s = adapter.predict_lookahead_and_hidden(
                    z=z_frozen[s0:s1],
                    t_cur=step.t_cur,
                    t_next_target=step.t_next_solver,
                    prompt_state=prompt_state,
                    guidance_scale=guidance_scale,
                    capture_hidden=False,
                    require_grad=False,
                )
                u_step_chunks.append(out_s.velocity.detach())
                nfe_transformer += s1 - s0
        u_step = torch.cat(u_step_chunks, dim=0)
    else:
        u_step = u_lookahead

    return {
        "gR": gR,
        "u_step": u_step,
        "rewards": rewards_det,
        "nfe_transformer": nfe_transformer,
        "nfe_decoder": nfe_decoder,
        "nfe_reward": nfe_reward,
        "vjp_count": vjp_count,
    }


def run_reward_guided_prompt(
    cfg: Dict[str, Any],
    adapter: BaseFlowMapAdapter,
    reward_scorer: BaseRewardScorer,
    prompt_row: Dict[str, Any],
    run_dir: Path,
    resume: bool = True,
    extra_fingerprint_meta: Optional[Dict[str, Any]] = None,
) -> GroupRunResult:
    """Execute M1 (pure FMRG-J Reward-Guided Best-of-K, independent particles, no M0 ref cache needed)."""
    method = "M1"
    gen_cfg = cfg["generator"]
    loss_cfg = cfg["loss"]
    prompt_id = str(prompt_row["prompt_id"])
    prompt_text = str(prompt_row["prompt"])
    seeds = [int(s) for s in prompt_row["seeds"]]
    noise_sha = str(prompt_row["noise_sha256"])
    k = len(seeds)

    microbatch = int(gen_cfg["microbatch"])
    guidance_scale = float(gen_cfg["guidance_scale"])
    step_size = float(gen_cfg["step_size"])
    sample_mode = str(gen_cfg["sample_mode"])
    grad_norm_mode = str(gen_cfg["grad_norm_mode"])
    grad_checkpointing = bool(gen_cfg.get("grad_checkpointing", True))
    eps = float(loss_cfg["eps"])

    if grad_norm_mode not in ("none", "normalize"):
        raise ValueError(f"Unsupported grad_norm_mode: {grad_norm_mode!r}; expected 'none' or 'normalize'")

    group_fp = method_fingerprint(cfg, method, prompt_id, prompt_text, noise_sha, extra=extra_fingerprint_meta)
    if resume and verify_group_done(
        run_dir, method, prompt_id, group_fp, k=k, expected_noise_sha256=noise_sha
    ):
        return GroupRunResult(
            method=method,
            prompt_id=prompt_id,
            skipped=True,
            images_rgb01=None,
            step_logs=[],
            cost_summary={"skipped_resumed": True},
        )

    z0_f32 = load_prompt_noise(run_dir, prompt_id, expected_noise_sha256=noise_sha)
    z = z0_f32.to(device=adapter.device, dtype=adapter.dtype).clone()
    prompt_state = adapter.get_prompt_state(prompt_text)

    schedule = adapter.get_schedule(gen_cfg)
    corr_steps = [s for s in schedule if s.is_correction]
    tail_steps = [s for s in schedule if s.is_tail]

    adapter.set_grad_checkpointing(grad_checkpointing)
    _reset_peak_memory(adapter.device)
    _sync_device(adapter.device)
    t_start = time.perf_counter()

    step_logs: List[Dict[str, Any]] = []
    tot_nfe_transformer = 0
    tot_nfe_decoder = 0
    tot_nfe_reward = 0
    tot_vjp = 0

    for step in corr_steps:
        assert step.correction_idx is not None
        j = step.correction_idx
        _sync_device(adapter.device)
        t_step0 = time.perf_counter()

        res = compute_reward_only_step_gradients(
            adapter=adapter,
            reward_scorer=reward_scorer,
            z=z,
            step=step,
            prompt_state=prompt_state,
            guidance_scale=guidance_scale,
            microbatch=microbatch,
            sample_mode=sample_mode,
        )
        gR_f = res["gR"].detach().float()
        if not torch.isfinite(gR_f).all():
            raise FloatingPointError(f"Non-finite values in M1 reward gradient gR at step j={j}")

        rms_gR = float(torch.sqrt(gR_f.square().mean()).item())
        norm_gR = float(torch.linalg.vector_norm(gR_f).item())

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
        guided_velocity = u_det + grad_zt
        z_next = (z.detach() - step.dt * guided_velocity).detach().to(dtype=adapter.dtype)

        nan_count = int((~torch.isfinite(z_next)).sum().item())
        if nan_count > 0:
            raise FloatingPointError(f"Non-finite latent after M1 step j={j} (nan_count={nan_count})")

        norm_update = float(torch.linalg.vector_norm((step.dt * grad_zt).float()).item())
        z = z_next

        tot_nfe_transformer += int(res["nfe_transformer"])
        tot_nfe_decoder += int(res["nfe_decoder"])
        tot_nfe_reward += int(res["nfe_reward"])
        tot_vjp += int(res["vjp_count"])

        _sync_device(adapter.device)
        step_logs.append(
            {
                "j": j,
                "step_index": step.step_index,
                "t_cur": step.t_cur,
                "t_next_solver": step.t_next_solver,
                "target_of_lookahead": step.target_of_lookahead,
                "is_correction": True,
                "is_tail": False,
                "L_raw": 0.0,
                "L": 0.0,
                "r": [float(v) for v in res["rewards"].cpu().tolist()],
                "rms_gR": rms_gR,
                "rms_gD": 0.0,
                "a": 0.0,
                "diversity_active": False,
                "norm_gR": norm_gR,
                "norm_combined": norm_gR,
                "norm_ratio": 1.0,
                "cosine_gR_neg_gD": None,
                "norm_update": norm_update,
                "vjp_count": int(res["vjp_count"]),
                "nfe_transformer": int(res["nfe_transformer"]),
                "nfe_decoder": int(res["nfe_decoder"]),
                "nfe_reward": int(res["nfe_reward"]),
                "nan_count": nan_count,
                "peak_memory_mb": _peak_memory_mb(adapter.device),
                "seconds": round(time.perf_counter() - t_step0, 6),
            }
        )

    z_final, tail_logs, tail_nfe = _run_tail_steps(
        adapter=adapter,
        z=z,
        tail_steps=tail_steps,
        prompt_state=prompt_state,
        guidance_scale=guidance_scale,
        microbatch=microbatch,
    )
    step_logs.extend(tail_logs)
    tot_nfe_transformer += tail_nfe

    images_rgb01, dec_nfe = _decode_final_images(adapter, z_final, microbatch=microbatch)
    tot_nfe_decoder += dec_nfe
    _sync_device(adapter.device)
    wall_seconds = time.perf_counter() - t_start

    img_dir = group_image_dir(run_dir, method, prompt_id)
    for slot in range(k):
        atomic_write_png(img_dir / f"{slot}.png", images_rgb01[slot])

    atomic_write_jsonl(group_steps_path(run_dir, method, prompt_id), step_logs)
    cost_summary = {
        "method": method,
        "prompt_id": prompt_id,
        "wall_seconds": round(wall_seconds, 6),
        "peak_memory_mb": _peak_memory_mb(adapter.device),
        "nfe_transformer": int(tot_nfe_transformer),
        "nfe_decoder": int(tot_nfe_decoder),
        "nfe_dino": 0,
        "nfe_reward": int(tot_nfe_reward),
        "vjp_count": int(tot_vjp),
        "J": len(corr_steps),
        "active_diversity_steps": 0,
        "microbatch": microbatch,
    }
    write_group_done(
        run_dir=run_dir,
        method=method,
        prompt_id=prompt_id,
        fingerprint=group_fp,
        seeds=seeds,
        noise_sha256=noise_sha,
        cost_summary=cost_summary,
        extra={"reward_only": True},
    )

    return GroupRunResult(
        method=method,
        prompt_id=prompt_id,
        skipped=False,
        images_rgb01=images_rgb01,
        step_logs=step_logs,
        cost_summary=cost_summary,
    )


def run_pilot_generation(
    cfg: Dict[str, Any],
    adapter: BaseFlowMapAdapter,
    reward_scorer: BaseRewardScorer,
    dino_extractor: BaseDINOExtractor,
    limit: Optional[int] = None,
    resume: bool = True,
    run_dir_override: Optional[str | Path] = None,
    model_load_seconds: float = 0.0,
    warmup_seconds: float = 0.0,
    extra_fingerprint_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run M0 (if needed) then M7 and M10 sequentially for each prompt in the manifest prefix."""
    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    rows = load_manifest(manifest_path, limit=limit)

    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_yaml(run_dir / "resolved.yaml", build_resolved_config(cfg))
    atomic_write_json(
        run_dir / "versions.json",
        collect_versions(
            cfg,
            extra={
                "model_load_seconds": round(float(model_load_seconds), 4),
                "warmup_seconds": round(float(warmup_seconds), 4),
                "adapter_class": type(adapter).__name__,
                "reward_class": type(reward_scorer).__name__,
                "dino_class": type(dino_extractor).__name__,
            },
        ),
    )

    adapter.precompute_prompts([str(r["prompt"]) for r in rows])

    methods = [str(m) for m in cfg["methods"]]
    summary: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "prompts_requested": len(rows),
        "completed": [],
        "skipped": [],
        "failed": [],
        "model_load_seconds": round(float(model_load_seconds), 6),
        "warmup_seconds": round(float(warmup_seconds), 6),
    }

    for idx, row in enumerate(rows):
        pid = str(row["prompt_id"])
        seeds = [int(s) for s in row["seeds"]]
        ref_cache: Optional[M0RefCache] = None

        # Always ensure M0 runs first (either requested or needed for M7/M10 reference cache).
        if "M0" in methods or any(m in methods for m in ("M7", "M10")):
            try:
                m0_res = run_m0_prompt(
                    cfg=cfg,
                    adapter=adapter,
                    dino_extractor=dino_extractor,
                    prompt_row=row,
                    run_dir=run_dir,
                    save_debug_latents=(idx < 2),
                    resume=resume,
                    extra_fingerprint_meta=extra_fingerprint_meta,
                )
                ref_cache = m0_res.ref_cache
                (summary["skipped"] if m0_res.skipped else summary["completed"]).append(("M0", pid))
            except Exception as exc:
                record_group_failure(run_dir, "M0", pid, seeds, exc, stage="run")
                summary["failed"].append(("M0", pid, f"{type(exc).__name__}: {exc}"))
                continue  # Cannot run M7/M10 for this prompt without M0 reference cache.

        # M1 (pure FMRG reward-guided Bo8) runs independently without M0 reference cache.
        if "M1" in methods:
            try:
                m1_res = run_reward_guided_prompt(
                    cfg=cfg,
                    adapter=adapter,
                    reward_scorer=reward_scorer,
                    prompt_row=row,
                    run_dir=run_dir,
                    resume=resume,
                    extra_fingerprint_meta=extra_fingerprint_meta,
                )
                (summary["skipped"] if m1_res.skipped else summary["completed"]).append(("M1", pid))
            except Exception as exc:
                record_group_failure(run_dir, "M1", pid, seeds, exc, stage="run")
                summary["failed"].append(("M1", pid, f"{type(exc).__name__}: {exc}"))

        for guided_m in [m for m in methods if m in ("M7", "M10")]:
            assert ref_cache is not None
            try:
                g_res = run_guided_prompt(
                    method=guided_m,
                    cfg=cfg,
                    adapter=adapter,
                    reward_scorer=reward_scorer,
                    ref_cache=ref_cache,
                    prompt_row=row,
                    run_dir=run_dir,
                    resume=resume,
                    extra_fingerprint_meta=extra_fingerprint_meta,
                )
                (summary["skipped"] if g_res.skipped else summary["completed"]).append((guided_m, pid))
            except Exception as exc:
                record_group_failure(run_dir, guided_m, pid, seeds, exc, stage="run")
                summary["failed"].append((guided_m, pid, f"{type(exc).__name__}: {exc}"))

    atomic_write_json(run_dir / "run_summary.json", summary)
    return summary
