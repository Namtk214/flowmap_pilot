"""CLI entry point implementing all pilot contract subcommands."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from pilot.config import collect_versions, load_config, resolve_manifest_path, resolve_run_dir
from pilot.evaluate import MockOfflineEvaluatorBundle, run_evaluate, run_select
from pilot.flux import FluxFlowMapAdapter, MockFluxFlowMapAdapter
from pilot.guided import compute_guided_step_gradients, run_pilot_generation
from pilot.manifest import build_manifest, load_manifest, load_prompt_noise
from pilot.report import run_report
from pilot.reward import DINOv2Extractor, ImageRewardScorer, MockDINOv2Extractor, MockImageRewardScorer
from pilot.storage import atomic_write_jsonl
from pilot.validate import validate_run


def _cmd_preflight(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    repo_root = Path(__file__).resolve().parent.parent
    versions = collect_versions(cfg, repo_root=repo_root)

    checks: Dict[str, Any] = {
        "config_valid": True,
        "config_hash": versions["config_hash"],
        "fmrg_commit_pinned": versions["fmrg_commit_pinned"],
        "fmrg_commit_checkout": versions["fmrg_commit_checkout"],
        "fmrg_commit_match": (
            versions["fmrg_commit_pinned"] is not None
            and versions["fmrg_commit_pinned"] == versions["fmrg_commit_checkout"]
        ),
        "cuda_available": versions["hardware"]["gpu"]["cuda_available"],
        "gpu_devices": versions["hardware"]["gpu"]["devices"],
        "lora_path": str(cfg["generator"]["lora"]),
        "lora_exists": (Path(cfg["generator"]["lora"]) / "pytorch_lora_weights.safetensors").exists()
        or Path(cfg["generator"]["lora"]).is_file(),
        "lora_sha256": versions["model_revisions"]["lora_safetensors_sha256"],
        "manifest_exists": resolve_manifest_path(cfg, args.run_dir).exists(),
        "hf_token_present": bool(
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or (Path.home() / ".cache" / "huggingface" / "token").exists()
        ),
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / (1024**3), 2),
        "packages": versions["packages"],
    }

    # Check vendor/fmrg working tree is clean (never silently modified)
    fmrg_dir = repo_root / "vendor" / "fmrg"
    if fmrg_dir.exists():
        try:
            status = subprocess.check_output(
                ["git", "-C", str(fmrg_dir), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            checks["fmrg_checkout_clean"] = status == ""
        except Exception:
            checks["fmrg_checkout_clean"] = None
    else:
        checks["fmrg_checkout_clean"] = False

    if args.check_hub:
        hub_access: Dict[str, str] = {}
        try:
            from huggingface_hub import HfApi

            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            api = HfApi(token=token)
            for repo_id, rtype in (
                (cfg["generator"]["model"], "model"),
                ("yuvalkirstain/pickapic_v2", "dataset"),
                ("yuvalkirstain/PickScore_v1", "model"),
                ("openai/clip-vit-large-patch14", "model"),
            ):
                try:
                    info = api.repo_info(repo_id=repo_id, repo_type=rtype)
                    hub_access[repo_id] = f"ok@{info.sha}"
                except Exception as exc:
                    hub_access[repo_id] = f"blocked:{type(exc).__name__}"
        except Exception as exc:
            hub_access["_error"] = f"{type(exc).__name__}: {exc}"
        checks["hub_access"] = hub_access

    blockers: List[str] = []
    if not checks["fmrg_commit_match"]:
        blockers.append("vendor/fmrg checkout missing or does not match fmrg.commit")
    if checks["fmrg_checkout_clean"] is False:
        blockers.append("vendor/fmrg has uncommitted modifications")
    if not checks["cuda_available"]:
        blockers.append("No CUDA GPU detected (CPU-only machine: run tests and dry-run locally, real pilot on GPU)")
    if not checks["lora_exists"]:
        blockers.append(f"FlowMap 512 LoRA weights missing at {checks['lora_path']}")
    for req_pkg in ("diffusers", "transformers", "peft", "ImageReward", "lpips", "dreamsim"):
        if versions["packages"].get(req_pkg) is None:
            blockers.append(f"Missing GPU/eval package: {req_pkg}")
    if versions["packages"].get("hpsv3") is None:
        checks["hpsv3_note"] = "hpsv3 not in current env (install separately or pass --hpsv3-python to evaluate)"

    checks["gpu_ready"] = len(blockers) == 0
    checks["blockers"] = blockers
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    if args.strict and not checks["gpu_ready"]:
        return 2
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    manifest_path, rows = build_manifest(
        cfg=cfg,
        input_path=args.input,
        existing_manifest_path=args.existing_manifest,
        run_dir_override=args.run_dir,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "manifest_path": str(manifest_path),
                "num_prompts": len(rows),
                "k": int(cfg["data"]["k"]),
                "first_prompt_id": rows[0]["prompt_id"],
                "first_noise_sha256": rows[0]["noise_sha256"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    device = args.device
    real_run_dir = resolve_run_dir(cfg)
    real_existed_before = real_run_dir.exists()

    # Use isolated temp workspace so dry-run NEVER writes into real runs/ directory.
    if args.keep_dir is not None:
        tmp_root = Path(args.keep_dir)
        tmp_root.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        tmp_root = Path(tempfile.mkdtemp(prefix="flowmap_pilot_dryrun_"))
        cleanup = True

    try:
        # 1. Create synthetic 20-prompt fixture JSONL (never used for real pilot).
        fixture_input = tmp_root / "fixture_prompts.jsonl"
        fixture_records = [
            {"source_id": f"fix_{i:03d}", "prompt": f"Synthetic dry-run fixture scene number {i} with distinct lighting"}
            for i in range(25)
        ]
        atomic_write_jsonl(fixture_input, fixture_records)

        # Clone config with small spatial resolution & fewer bootstrap draws for fast CPU dry-run.
        dry_cfg = copy.deepcopy(cfg)
        dry_cfg["generator"]["resolution"] = 64
        dry_cfg["generator"]["dtype"] = "float32"
        dry_cfg["generator"]["microbatch"] = 1
        dry_cfg["evaluation"]["bootstrap_draws"] = 200
        dry_run_dir = tmp_root / "dry_run_outputs"

        adapter = MockFluxFlowMapAdapter(
            resolution=64,
            latent_channels=16,
            vae_scale_factor=8,
            hidden_dim=32,
            device=device,
            dtype=torch.float32,
        )
        reward_scorer = MockImageRewardScorer(device=device)
        dino_extractor = MockDINOv2Extractor(feature_dim=64, crop_size=32, device=device)

        manifest_path, manifest_rows = build_manifest(
            cfg=dry_cfg,
            input_path=fixture_input,
            run_dir_override=dry_run_dir,
            latent_shape=adapter.latent_shape_unpacked,
        )
        assert len(manifest_rows) == 20

        # 2. Verify full-batch (8) vs microbatch (1) exact gradient equivalence on fixture prompt 0.
        row0 = manifest_rows[0]
        z0 = load_prompt_noise(dry_run_dir, row0["prompt_id"], row0["noise_sha256"]).to(device)
        ps0 = adapter.get_prompt_state(row0["prompt"])
        sched = adapter.get_schedule(dry_cfg["generator"])
        step0 = [s for s in sched if s.is_correction][0]
        with torch.no_grad():
            ref_h = torch.randn((8, 32), generator=torch.Generator().manual_seed(77)).to(device)
            ref_d = torch.randn((8, 64), generator=torch.Generator().manual_seed(88)).to(device)
        adapter.set_grad_checkpointing(True)
        g_full = compute_guided_step_gradients(
            method="M10",
            adapter=adapter,
            reward_scorer=reward_scorer,
            z=z0,
            step=step0,
            prompt_state=ps0,
            ref_tensor=ref_d,
            h0_tensor=ref_h,
            guidance_scale=3.5,
            microbatch=8,
            sample_mode="flow_map1",
            loss_gate=1e-6,
            eps=1e-8,
        )
        g_mb1 = compute_guided_step_gradients(
            method="M10",
            adapter=adapter,
            reward_scorer=reward_scorer,
            z=z0,
            step=step0,
            prompt_state=ps0,
            ref_tensor=ref_d,
            h0_tensor=ref_h,
            guidance_scale=3.5,
            microbatch=1,
            sample_mode="flow_map1",
            loss_gate=1e-6,
            eps=1e-8,
        )
        adapter.set_grad_checkpointing(False)
        max_gR_diff = float((g_full["gR"] - g_mb1["gR"]).abs().max().item())
        max_gD_diff = float((g_full["gD"] - g_mb1["gD"]).abs().max().item())
        if max_gR_diff > 1e-5 or max_gD_diff > 1e-5:
            raise AssertionError(
                f"Dry-run microbatch vs full-batch mismatch: gR={max_gR_diff:.3e}, gD={max_gD_diff:.3e}"
            )

        # 3. Run 2-prompt G1 fixture end-to-end: generation -> validate -> select -> evaluate -> report.
        gen_summary = run_pilot_generation(
            cfg=dry_cfg,
            adapter=adapter,
            reward_scorer=reward_scorer,
            dino_extractor=dino_extractor,
            limit=2,
            resume=True,
            run_dir_override=dry_run_dir,
        )
        if gen_summary["failed"]:
            raise RuntimeError(f"Dry-run generation had failures: {gen_summary['failed']}")

        # Verify resume skips all 6 groups cleanly without rewriting.
        resume_summary = run_pilot_generation(
            cfg=dry_cfg,
            adapter=adapter,
            reward_scorer=reward_scorer,
            dino_extractor=dino_extractor,
            limit=2,
            resume=True,
            run_dir_override=dry_run_dir,
        )
        if len(resume_summary["skipped"]) != 6 or len(resume_summary["completed"]) != 0:
            raise AssertionError(f"Dry-run resume did not skip all 6 groups: {resume_summary}")

        sel_status = run_select(
            cfg=dry_cfg,
            reward_scorer=reward_scorer,
            device=device,
            limit=2,
            run_dir_override=dry_run_dir,
        )
        mock_bundle = MockOfflineEvaluatorBundle(dino_extractor=dino_extractor, include_hpsv3=True)
        eval_status = run_evaluate(
            cfg=dry_cfg,
            device=device,
            resume=True,
            run_dir_override=dry_run_dir,
            mock_bundle=mock_bundle,
        )
        rep_status = run_report(
            cfg=dry_cfg,
            limit=2,
            run_dir_override=dry_run_dir,
        )
        val_status = validate_run(
            cfg=dry_cfg,
            limit=2,
            run_dir_override=dry_run_dir,
            expected_resolution=64,
        )
        if not val_status["passed"]:
            raise AssertionError(f"Dry-run Gate G1 validation failed: {val_status['errors']}")

        # Guarantee real pilot output directory was not created/polluted.
        if not real_existed_before and real_run_dir.exists():
            raise AssertionError(f"Dry-run polluted real run_dir: {real_run_dir}")

        out = {
            "status": "PASS",
            "device": device,
            "isolated_dir": str(tmp_root) if not cleanup else "<cleaned_temp_dir>",
            "manifest_prompts": len(manifest_rows),
            "schedule_steps": len(sched),
            "correction_steps_J": len([s for s in sched if s.is_correction]),
            "microbatch_vs_full_max_gR_diff": max_gR_diff,
            "microbatch_vs_full_max_gD_diff": max_gD_diff,
            "groups_completed": len(gen_summary["completed"]),
            "groups_skipped_on_resume": len(resume_summary["skipped"]),
            "winners_locked_sha256": sel_status["winner_set_sha256"],
            "evaluators": list(eval_status["evaluators"].keys()),
            "report_sheets": rep_status["sheets_count"],
            "gate_g1_passed": val_status["passed"],
            "real_run_dir_untouched": True,
        }
        print(json.dumps(out, indent=2))
        return 0
    finally:
        if cleanup and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    manifest_path = resolve_manifest_path(cfg, args.run_dir)
    rows = load_manifest(manifest_path, limit=args.limit)
    prompts = [str(r["prompt"]) for r in rows]

    t_load0 = time.perf_counter()
    if args.mock:
        adapter = MockFluxFlowMapAdapter(
            resolution=int(cfg["generator"]["resolution"]),
            device=args.device,
            dtype=torch.float32,
        )
        reward_scorer = MockImageRewardScorer(device=args.device)
        dino_extractor = MockDINOv2Extractor(device=args.device)
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for real FLUX.1-dev Flow Map inference. "
                "On CPU-only machines, run `python -m pytest -q` and `python -m pilot dry-run --config configs/pilot.yaml --device cpu`."
            )
        adapter = FluxFlowMapAdapter(cfg=cfg, prompts_to_precompute=prompts, device=args.device)
        reward_scorer = ImageRewardScorer(device=args.device, dtype=torch.float32)
        dino_extractor = DINOv2Extractor(
            model_name=str(cfg["loss"]["dino"]),
            crop_size=int(cfg["loss"]["dino_crop"]),
            device=args.device,
        )
    model_load_s = time.perf_counter() - t_load0

    # Separate tiny warmup pass from timed generation on GPU
    warmup_s = 0.0
    if not args.mock and args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        t_wu0 = time.perf_counter()
        with torch.no_grad():
            z_wu = torch.zeros((1, *adapter.latent_shape_unpacked), device=adapter.device, dtype=adapter.dtype)
            ps_wu = adapter.get_prompt_state(prompts[0])
            _ = adapter.predict_lookahead_and_hidden(
                z=z_wu,
                t_cur=1.0,
                t_next_target=0.0,
                prompt_state=ps_wu,
                guidance_scale=float(cfg["generator"]["guidance_scale"]),
                capture_hidden=True,
                require_grad=False,
            )
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_wu0

    summary = run_pilot_generation(
        cfg=cfg,
        adapter=adapter,
        reward_scorer=reward_scorer,
        dino_extractor=dino_extractor,
        limit=args.limit,
        resume=args.resume,
        run_dir_override=run_dir,
        model_load_seconds=model_load_s,
        warmup_seconds=warmup_s,
    )
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    res = validate_run(
        cfg=cfg,
        limit=args.limit,
        run_dir_override=args.run_dir,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def _cmd_select(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    scorer = MockImageRewardScorer(device=args.device) if args.mock else None
    status = run_select(
        cfg=cfg,
        reward_scorer=scorer,
        device=args.device,
        limit=args.limit,
        run_dir_override=args.run_dir,
    )
    print(json.dumps(status, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mock_bundle = None
    if args.mock:
        mock_bundle = MockOfflineEvaluatorBundle(
            dino_extractor=MockDINOv2Extractor(device=args.device),
            include_hpsv3=not args.skip_hpsv3,
        )
    status = run_evaluate(
        cfg=cfg,
        device=args.device,
        resume=args.resume,
        skip_hpsv3=args.skip_hpsv3,
        hpsv3_python=args.hpsv3_python,
        run_dir_override=args.run_dir,
        mock_bundle=mock_bundle,
    )
    print(json.dumps(status, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    status = run_report(
        cfg=cfg,
        limit=args.limit,
        run_dir_override=args.run_dir,
    )
    print(json.dumps(status, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pilot",
        description="Flow Map Reward Guidance (FMRG-J) 20-prompt Bo8 Pilot CLI (M0, M7, M10).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # preflight
    p_pre = sub.add_parser("preflight", help="Check environment, pinned FMRG commit, GPU/VRAM, weights, and hub access.")
    p_pre.add_argument("--config", required=True, type=str)
    p_pre.add_argument("--run-dir", default=None, type=str)
    p_pre.add_argument("--check-hub", action="store_true", help="Verify HuggingFace repo accessibility online.")
    p_pre.add_argument("--strict", action="store_true", help="Exit non-zero if any GPU/model blocker exists.")
    p_pre.set_defaults(func=_cmd_preflight)

    # manifest
    p_man = sub.add_parser("manifest", help="Build deterministic 20-prompt manifest and per-slot noise cache.")
    p_man.add_argument("--config", required=True, type=str)
    p_man.add_argument("--input", required=True, type=str, help="Input Pick-a-Pic JSONL file.")
    p_man.add_argument("--existing-manifest", default=None, type=str, help="Optional dev manifest to preserve prefix.")
    p_man.add_argument("--run-dir", default=None, type=str)
    p_man.set_defaults(func=_cmd_manifest)

    # dry-run
    p_dry = sub.add_parser("dry-run", help="Run isolated CPU mock fixture across all stages without writing to real runs/.")
    p_dry.add_argument("--config", required=True, type=str)
    p_dry.add_argument("--device", default="cpu", type=str)
    p_dry.add_argument("--keep-dir", default=None, type=str, help="Optional path to keep isolated dry-run outputs.")
    p_dry.set_defaults(func=_cmd_dry_run)

    # run
    p_run = sub.add_parser("run", help="Run M0 (auto if missing), M7, and M10 generation on manifest prefix.")
    p_run.add_argument("--config", required=True, type=str)
    p_run.add_argument("--limit", default=None, type=int)
    p_run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--device", default="cuda", type=str)
    p_run.add_argument("--run-dir", default=None, type=str)
    p_run.add_argument("--mock", action="store_true", help="Use CPU mock backbone (testing only).")
    p_run.set_defaults(func=_cmd_run)

    # validate
    p_val = sub.add_parser("validate", help="Run Gate G1/G2 checks and GPU-hour projection.")
    p_val.add_argument("--config", required=True, type=str)
    p_val.add_argument("--limit", default=None, type=int)
    p_val.add_argument("--run-dir", default=None, type=str)
    p_val.set_defaults(func=_cmd_validate)

    # select
    p_sel = sub.add_parser("select", help="Score final PNGs with ImageReward-v1.0 and lock winners before held-out.")
    p_sel.add_argument("--config", required=True, type=str)
    p_sel.add_argument("--limit", default=None, type=int)
    p_sel.add_argument("--device", default="cuda", type=str)
    p_sel.add_argument("--run-dir", default=None, type=str)
    p_sel.add_argument("--mock", action="store_true", help="Use CPU mock ImageReward scorer (testing only).")
    p_sel.set_defaults(func=_cmd_select)

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Run offline held-out & pairwise diversity evaluators after winners are locked.")
    p_ev.add_argument("--config", required=True, type=str)
    p_ev.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_ev.add_argument("--skip-hpsv3", action="store_true", help="Defer HPSv3 and mark pending while running PickScore.")
    p_ev.add_argument("--hpsv3-python", default=None, type=str, help="Optional isolated Python binary for HPSv3 env.")
    p_ev.add_argument("--device", default="cuda", type=str)
    p_ev.add_argument("--run-dir", default=None, type=str)
    p_ev.add_argument("--mock", action="store_true", help="Use CPU mock evaluators (testing only).")
    p_ev.set_defaults(func=_cmd_evaluate)

    # report
    p_rep = sub.add_parser("report", help="Compile CSV tables, LOO, correlations, costs, plots, sheets, and report.md.")
    p_rep.add_argument("--config", required=True, type=str)
    p_rep.add_argument("--limit", default=None, type=int)
    p_rep.add_argument("--run-dir", default=None, type=str)
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
