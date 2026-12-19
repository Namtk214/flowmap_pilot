"""Gate G0 tests: schedule parity, block-12 hook + non-reentrant checkpointing, microbatch vs full-batch VJP, M0 & beta=0 parity."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from pilot.config import load_config
from pilot.flux import MockFluxFlowMapAdapter, build_fmrg_schedule
from pilot.guided import compute_guided_step_gradients, run_guided_prompt, run_m0_prompt
from pilot.hooks import JointBlock12ImageAttnHook, enable_non_reentrant_checkpointing
from pilot.manifest import build_manifest, load_prompt_noise
from pilot.reward import MockDINOv2Extractor, MockImageRewardScorer
from pilot.storage import atomic_write_jsonl, group_steps_path, read_jsonl


def test_locked_fmrg_schedule_matches_pinned_upstream():
    """Verify num_steps=16, early_stop=4, unguided_steps=2, flow_map1, res=512 yields J=3 + 2 tail = 5 NFE."""
    sched = build_fmrg_schedule(
        num_steps=16,
        early_stop=4,
        unguided_steps=2,
        sample_mode="flow_map1",
        resolution=512,
        vae_scale_factor=8,
    )
    corr = [s for s in sched if s.is_correction]
    tail = [s for s in sched if s.is_tail]
    assert len(corr) == 3
    assert len(tail) == 2
    assert len(sched) == 5

    # Correction steps lookahead to 0.0, monotone decreasing t_cur from 1.0
    assert np.isclose(corr[0].t_cur, 1.0, atol=1e-6)
    for s in corr:
        assert s.target_of_lookahead == 0.0
        assert s.t_cur > s.t_next_solver > 0.0
    # Tail splits t_before_last (= corr[-1].t_next_solver) into 2 equal flow-map steps down to 0.0
    t_tail_start = corr[-1].t_next_solver
    assert np.isclose(tail[0].t_cur, t_tail_start, atol=1e-6)
    assert np.isclose(tail[0].t_next_solver, t_tail_start / 2.0, atol=1e-6)
    assert np.isclose(tail[1].t_cur, t_tail_start / 2.0, atol=1e-6)
    assert tail[1].t_next_solver == 0.0
    assert tail[1].target_of_lookahead == 0.0


def test_block12_hook_non_reentrant_checkpointing_and_token_assert():
    """Hook resolves transformer_blocks[12].attn, preserves graph under non-reentrant ckpt, removes hook after forward."""
    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, num_layers=19, device="cpu")
    ps = adapter.get_prompt_state("a red fox in snow")
    z = torch.randn(2, *adapter.latent_shape_unpacked)

    # Uncheckpointed reference
    adapter.set_grad_checkpointing(False)
    z_ref = z.clone().requires_grad_(True)
    out_ref = adapter.predict_lookahead_and_hidden(z_ref, 1.0, 0.0, ps, capture_hidden=True, require_grad=True)
    assert out_ref.hidden is not None and out_ref.hook_info is not None
    assert out_ref.hook_info.resolved_module_path == "transformer.transformer_blocks[12].attn"
    assert out_ref.hook_info.block_index_0based == 12
    assert out_ref.hook_info.raw_shape == (2, adapter.expected_num_img_tokens, 32)
    assert out_ref.hidden.requires_grad is True
    g_u_ref = torch.autograd.grad(out_ref.zhat.sum(), z_ref, retain_graph=True)[0]
    g_h_ref = torch.autograd.grad(out_ref.hidden.sum(), z_ref)[0]

    # Non-reentrant checkpointed pass must match uncheckpointed gradients to numerical precision
    enable_non_reentrant_checkpointing(adapter.transformer)
    z_cp = z.clone().requires_grad_(True)
    out_cp = adapter.predict_lookahead_and_hidden(z_cp, 1.0, 0.0, ps, capture_hidden=True, require_grad=True)
    assert out_cp.hidden is not None and out_cp.hidden.requires_grad is True
    # Hook must be cleanly removed after forward
    assert len(adapter.transformer.transformer_blocks[12].attn._forward_hooks) == 0
    g_u_cp = torch.autograd.grad(out_cp.zhat.sum(), z_cp, retain_graph=True)[0]
    g_h_cp = torch.autograd.grad(out_cp.hidden.sum(), z_cp)[0]

    assert torch.allclose(g_u_cp, g_u_ref, atol=1e-6)
    assert torch.allclose(g_h_cp, g_h_ref, atol=1e-6)

    # Wrong expected_num_img_tokens (e.g., matching text stream len instead) must fail loudly
    with pytest.raises(ValueError, match="Image token count mismatch"):
        with JointBlock12ImageAttnHook(adapter.transformer, expected_num_img_tokens=adapter.txt_tokens, block_idx=12):
            _ = adapter.transformer(
                adapter._pack_latents(z),
                ps.prompt_embeds.expand(2, -1, -1),
                torch.ones(2),
                torch.zeros(2),
                torch.full((2,), 3.5),
            )


@pytest.mark.parametrize("method", ["M7", "M10"])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_full_batch_vs_microbatch_1_2_4_exact_gradient_equivalence(method, grad_ckpt):
    """Microbatch 1, 2, 4 must produce identical gR, gD, rewards, and L_div as full-batch 8."""
    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, num_layers=19, device="cpu")
    reward_scorer = MockImageRewardScorer(device="cpu")
    adapter.set_grad_checkpointing(grad_ckpt)

    ps = adapter.get_prompt_state("a ceramic teacup on oak wood")
    sched = adapter.get_schedule({"num_steps": 16, "early_stop": 4, "unguided_steps": 2, "sample_mode": "flow_map1"})
    step0 = [s for s in sched if s.is_correction][0]

    gen = torch.Generator().manual_seed(999)
    z = torch.randn((8, *adapter.latent_shape_unpacked), generator=gen)
    ref_h = torch.randn((8, 32), generator=gen)
    ref_d = torch.randn((8, 64), generator=gen)

    ref_t = ref_h if method == "M7" else ref_d
    h0_t = None if method == "M7" else ref_h

    full = compute_guided_step_gradients(
        method=method,
        adapter=adapter,
        reward_scorer=reward_scorer,
        z=z,
        step=step0,
        prompt_state=ps,
        ref_tensor=ref_t,
        h0_tensor=h0_t,
        guidance_scale=3.5,
        microbatch=8,
        sample_mode="flow_map1",
        loss_gate=1e-6,
        eps=1e-8,
    )

    for mb in (1, 2, 4):
        chunked = compute_guided_step_gradients(
            method=method,
            adapter=adapter,
            reward_scorer=reward_scorer,
            z=z,
            step=step0,
            prompt_state=ps,
            ref_tensor=ref_t,
            h0_tensor=h0_t,
            guidance_scale=3.5,
            microbatch=mb,
            sample_mode="flow_map1",
            loss_gate=1e-6,
            eps=1e-8,
        )
        assert abs(chunked["div_diag"].clamped_loss - full["div_diag"].clamped_loss) < 1e-6
        assert torch.allclose(chunked["rewards"], full["rewards"], atol=1e-5)
        assert torch.allclose(chunked["gR"], full["gR"], atol=1e-5, rtol=1e-4)
        assert torch.allclose(chunked["gD"], full["gD"], atol=1e-5, rtol=1e-4)
        assert chunked["max_replay_diff"] < 1e-5


def test_m0_matches_unguided_sampler_and_m7_m10_step_invariants(tmp_path: Path):
    """Prove M0 matches upstream unguided transition loop, M7 step 0 loss ~ 0, M10 scale & no DINO grad, beta=0 matches pure reward."""
    cfg = load_config(Path(__file__).parent.parent / "configs" / "pilot.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["dtype"] = "float32"
    cfg["generator"]["microbatch"] = 2

    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, device="cpu")
    reward_scorer = MockImageRewardScorer(device="cpu")
    dino = MockDINOv2Extractor(feature_dim=64, crop_size=32, device="cpu")

    in_jsonl = tmp_path / "prompts.jsonl"
    atomic_write_jsonl(in_jsonl, [{"source_id": f"s{i:02d}", "prompt": f"Test prompt number {i}"} for i in range(20)])
    run_dir = tmp_path / "run"
    _, rows = build_manifest(cfg, in_jsonl, run_dir_override=run_dir, latent_shape=adapter.latent_shape_unpacked)
    row0 = rows[0]

    # 1. Run M0 and verify exact parity with direct unguided step_size=0 loop
    m0_res = run_m0_prompt(cfg, adapter, dino, row0, run_dir, save_debug_latents=True, resume=False)
    assert m0_res.ref_cache is not None
    assert m0_res.ref_cache.H0.shape == (3, 8, 32)
    assert m0_res.ref_cache.D0_final.shape == (8, 64)
    assert not m0_res.ref_cache.H0.requires_grad
    assert not m0_res.ref_cache.D0_final.requires_grad

    # Direct reference unguided loop (step_size=0)
    z_ref = load_prompt_noise(run_dir, row0["prompt_id"], row0["noise_sha256"]).clone()
    ps = adapter.get_prompt_state(row0["prompt"])
    sched = adapter.get_schedule(cfg["generator"])
    with torch.no_grad():
        for st in sched:
            out = adapter.predict_lookahead_and_hidden(z_ref, st.t_cur, st.target_of_lookahead, ps, capture_hidden=False)
            z_ref = z_ref - st.dt * out.velocity
        img_ref = adapter.decode_latents(z_ref)
    assert torch.allclose(m0_res.images_rgb01, img_ref, atol=1e-6)

    # 2. Run M7: step j=0 loss must be ~0 (identical z to M0), step j=1 must be > 0 after reward shifts z
    m7_res = run_guided_prompt("M7", cfg, adapter, reward_scorer, m0_res.ref_cache, row0, run_dir, resume=False)
    m7_steps = [s for s in read_jsonl(group_steps_path(run_dir, "M7", row0["prompt_id"])) if s["is_correction"]]
    assert m7_steps[0]["L_raw"] < 1e-6
    assert m7_steps[0]["diversity_active"] is False
    assert m7_steps[1]["L"] > 1e-6
    assert m7_steps[1]["diversity_active"] is True

    # 3. Run M10: nfe_dino == 0 during M10, trace_y matches trace_h0, non-zero diversity activity
    m10_res = run_guided_prompt("M10", cfg, adapter, reward_scorer, m0_res.ref_cache, row0, run_dir, resume=False)
    assert m10_res.cost_summary["nfe_dino"] == 0
    m10_steps = [s for s in read_jsonl(group_steps_path(run_dir, "M10", row0["prompt_id"])) if s["is_correction"]]
    for st in m10_steps:
        assert np.isclose(st["trace_y"], st["trace_h0"], rtol=1e-4)
    assert any(st["diversity_active"] for st in m10_steps)

    # 4. Unit test with beta=0 matches pure FMRG-J GD branch (reward_consistency_xt with use_adam=False, grad_norm_mode=none)
    cfg_b0 = copy.deepcopy(cfg)
    cfg_b0["loss"]["beta"] = 0.0
    run_dir_b0 = tmp_path / "run_b0"
    _, rows_b0 = build_manifest(cfg_b0, in_jsonl, run_dir_override=run_dir_b0, latent_shape=adapter.latent_shape_unpacked)
    m0_b0 = run_m0_prompt(cfg_b0, adapter, dino, rows_b0[0], run_dir_b0, resume=False)
    g_b0 = run_guided_prompt("M7", cfg_b0, adapter, reward_scorer, m0_b0.ref_cache, rows_b0[0], run_dir_b0, resume=False)

    # Pure reward-only reference loop (minimization loss = 2 - r, grad = -gR, grad_zt = step_size * grad)
    z_pure = load_prompt_noise(run_dir_b0, rows_b0[0]["prompt_id"], rows_b0[0]["noise_sha256"]).clone()
    step_size = float(cfg_b0["generator"]["step_size"])
    for st in sched:
        if st.is_correction:
            z_in = z_pure.detach().clone().requires_grad_(True)
            out = adapter.predict_lookahead_and_hidden(z_in, st.t_cur, st.target_of_lookahead, ps, capture_hidden=False)
            img = adapter.decode_latents(out.zhat)
            r = reward_scorer.score_tensor(img, rows_b0[0]["prompt"])
            loss_min = (2.0 - r).sum()
            grad = torch.autograd.grad(loss_min, z_in)[0]
            grad_zt = step_size * grad
            z_pure = (z_pure.detach() - st.dt * (out.velocity.detach() + grad_zt)).detach()
        else:
            with torch.no_grad():
                out = adapter.predict_lookahead_and_hidden(z_pure, st.t_cur, st.target_of_lookahead, ps, capture_hidden=False)
                z_pure = z_pure - st.dt * out.velocity
    with torch.no_grad():
        img_pure = adapter.decode_latents(z_pure)
    assert torch.allclose(g_b0.images_rgb01, img_pure, atol=1e-5)


def test_grad_norm_mode_normalize_matches_upstream_fmrg(tmp_path: Path):
    """Verify grad_norm_mode='normalize' rescales per-particle grad to ||u_step|| and matches upstream FMRG-J when beta=0."""
    cfg = load_config(Path(__file__).parent.parent / "configs" / "pilot_norm.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["dtype"] = "float32"
    cfg["generator"]["microbatch"] = 2
    cfg["loss"]["beta"] = 0.0

    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, device="cpu")
    reward_scorer = MockImageRewardScorer(device="cpu")
    dino = MockDINOv2Extractor(feature_dim=64, crop_size=32, device="cpu")

    in_jsonl = tmp_path / "prompts.jsonl"
    atomic_write_jsonl(in_jsonl, [{"source_id": f"s{i:02d}", "prompt": f"Norm test prompt {i}"} for i in range(20)])
    run_dir = tmp_path / "run_norm"
    _, rows = build_manifest(cfg, in_jsonl, run_dir_override=run_dir, latent_shape=adapter.latent_shape_unpacked)
    row0 = rows[0]

    m0 = run_m0_prompt(cfg, adapter, dino, row0, run_dir, resume=False)
    g_norm = run_guided_prompt("M10", cfg, adapter, reward_scorer, m0.ref_cache, row0, run_dir, resume=False)

    # Reference upstream FMRG-J loop with grad_norm_mode='normalize', use_adam=False, num_optim_iters=1
    z_ref = load_prompt_noise(run_dir, row0["prompt_id"], row0["noise_sha256"]).clone()
    ps = adapter.get_prompt_state(row0["prompt"])
    sched = adapter.get_schedule(cfg["generator"])
    step_size = float(cfg["generator"]["step_size"])

    for st in sched:
        if st.is_correction:
            z_in = z_ref.detach().clone().requires_grad_(True)
            out = adapter.predict_lookahead_and_hidden(z_in, st.t_cur, st.target_of_lookahead, ps, capture_hidden=False)
            img = adapter.decode_latents(out.zhat)
            r = reward_scorer.score_tensor(img, row0["prompt"])
            grad = torch.autograd.grad((2.0 - r).sum(), z_in)[0]
            vel_norm = torch.linalg.vector_norm(out.velocity.detach(), dim=(1, 2, 3), keepdim=True)
            g_n = torch.linalg.vector_norm(grad, dim=(1, 2, 3), keepdim=True)
            grad_scaled = grad / (g_n + 1e-8) * vel_norm
            grad_zt = step_size * grad_scaled
            z_ref = (z_ref.detach() - st.dt * (out.velocity.detach() + grad_zt)).detach()
        else:
            with torch.no_grad():
                out = adapter.predict_lookahead_and_hidden(z_ref, st.t_cur, st.target_of_lookahead, ps, capture_hidden=False)
                z_ref = z_ref - st.dt * out.velocity

    with torch.no_grad():
        img_ref = adapter.decode_latents(z_ref)
    assert torch.allclose(g_norm.images_rgb01, img_ref, atol=1e-5)

    # Verify normalized update norm is substantially larger than unnormalized ('none')
    cfg_none = copy.deepcopy(cfg)
    cfg_none["generator"]["grad_norm_mode"] = "none"
    run_dir_none = tmp_path / "run_none"
    _, rows_none = build_manifest(cfg_none, in_jsonl, run_dir_override=run_dir_none, latent_shape=adapter.latent_shape_unpacked)
    m0_none = run_m0_prompt(cfg_none, adapter, dino, rows_none[0], run_dir_none, resume=False)
    g_none = run_guided_prompt("M10", cfg_none, adapter, reward_scorer, m0_none.ref_cache, rows_none[0], run_dir_none, resume=False)
    upd_norm = [s["norm_update"] for s in g_norm.step_logs if s["is_correction"]][0]
    upd_none = [s["norm_update"] for s in g_none.step_logs if s["is_correction"]][0]
    assert upd_norm > 5.0 * upd_none
