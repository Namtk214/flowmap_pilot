"""Unit and end-to-end tests for M1 (pure FMRG Reward-Guided Best-of-N baseline)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import torch

from pilot.config import load_config
from pilot.evaluate import MockOfflineEvaluatorBundle, run_evaluate, run_select
from pilot.flux import MockFluxFlowMapAdapter
from pilot.guided import compute_reward_only_step_gradients, run_pilot_generation
from pilot.manifest import build_manifest
from pilot.report import run_report
from pilot.reward import MockDINOv2Extractor, MockImageRewardScorer
from pilot.validate import validate_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_m1_cfg(tmp_path: Path, grad_norm_mode: str = "normalize", microbatch: int = 2) -> dict:
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "pilot_m1_norm.yaml"))
    run_dir = tmp_path / "m1_run"
    cfg["run"] = "test_m1_standalone"
    cfg["manifest"] = str(run_dir / "manifest.jsonl")
    cfg["methods"] = ["M1"]
    cfg["data"]["prompts"] = 2
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["grad_norm_mode"] = grad_norm_mode
    cfg["generator"]["microbatch"] = microbatch
    cfg["loss"]["dino_crop"] = 32
    cfg["evaluation"]["bootstrap_draws"] = 100
    return cfg


def _seed_two_prompts(tmp_path: Path, cfg: dict) -> Path:
    src_jsonl = tmp_path / "prompts.jsonl"
    src_jsonl.write_text(
        '{"source_id": "1", "prompt": "a red lighthouse in a storm"}\n'
        '{"source_id": "2", "prompt": "golden retriever astronaut portrait"}\n',
        encoding="utf-8",
    )
    build_manifest(cfg, input_path=src_jsonl)
    return Path(cfg["manifest"]).parent


def test_m1_step_gradient_and_microbatch_invariance():
    adapter = MockFluxFlowMapAdapter(device="cpu", resolution=64)
    scorer = MockImageRewardScorer(device="cpu")
    pstate = adapter.get_prompt_state("cyberpunk tea shop")
    gen_cfg = load_config(REPO_ROOT / "configs" / "pilot_m1_norm.yaml")["generator"]
    step0 = [s for s in adapter.get_schedule(gen_cfg) if s.is_correction][0]

    torch.manual_seed(42)
    z = torch.randn(8, 16, 8, 8, dtype=torch.float32)

    res_mb1 = compute_reward_only_step_gradients(
        adapter=adapter,
        reward_scorer=scorer,
        z=z,
        step=step0,
        prompt_state=pstate,
        guidance_scale=3.5,
        microbatch=1,
        sample_mode="flow_map1",
    )
    res_mb8 = compute_reward_only_step_gradients(
        adapter=adapter,
        reward_scorer=scorer,
        z=z,
        step=step0,
        prompt_state=pstate,
        guidance_scale=3.5,
        microbatch=8,
        sample_mode="flow_map1",
    )

    assert res_mb1["nfe_transformer"] == 8
    assert res_mb1["nfe_decoder"] == 8
    assert res_mb1["nfe_reward"] == 8
    assert res_mb1["vjp_count"] == 8
    assert torch.allclose(res_mb1["gR"], res_mb8["gR"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(res_mb1["u_step"], res_mb8["u_step"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(res_mb1["rewards"], res_mb8["rewards"], atol=1e-5, rtol=1e-4)


def test_m1_standalone_pipeline_without_m0(tmp_path: Path):
    cfg = _make_m1_cfg(tmp_path, grad_norm_mode="normalize", microbatch=4)
    run_dir = _seed_two_prompts(tmp_path, cfg)

    adapter = MockFluxFlowMapAdapter(device="cpu", resolution=64)
    scorer = MockImageRewardScorer(device="cpu")
    dino = MockDINOv2Extractor(crop_size=32, device="cpu")
    mock_evals = MockOfflineEvaluatorBundle(dino, include_hpsv3=True)

    gen_summary = run_pilot_generation(cfg, adapter=adapter, reward_scorer=scorer, dino_extractor=dino)
    assert len(gen_summary["completed"]) == 2
    assert len(gen_summary["failed"]) == 0
    # Verify M0 was NEVER run or cached
    assert not (run_dir / "images" / "M0").exists()

    sel = run_select(cfg, reward_scorer=scorer, device="cpu")
    assert sel["winners_locked"] is True
    assert sel["num_groups"] == 2
    assert sel["num_candidates"] == 16

    ev = run_evaluate(cfg, mock_bundle=mock_evals, device="cpu")
    assert all(v.get("status") == "complete" for v in ev["evaluators"].values())

    rep = run_report(cfg)
    assert rep["pending_evaluators"] == []
    assert (run_dir / "reports" / "report.md").exists()
    assert "M1_reward_guided_Bo8" in (run_dir / "reports" / "costs.csv").read_text(encoding="utf-8")

    val = validate_run(cfg, expected_resolution=64)
    assert val["passed"] is True, val["errors"]
    assert val["valid_groups"] == 2
    assert val["valid_pngs"] == 16


def test_extend_m1_rgbon_script_standalone_mock(tmp_path: Path):
    cfg = _make_m1_cfg(tmp_path, grad_norm_mode="normalize", microbatch=4)
    run_dir = _seed_two_prompts(tmp_path, cfg)
    cfg_path = tmp_path / "m1_test.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "extend_m1_rgbon.py"),
        "all",
        "--config",
        str(cfg_path),
        "--target-n",
        "12",
        "--limit",
        "2",
        "--mock",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rg_dir = run_dir / "rgbon12"
    assert (rg_dir / "merged_m1_12.parquet").exists()
    assert (rg_dir / "unique_pairs_12.parquet").exists()
    assert (rg_dir / "reports" / "RGBoN_Top1_summary.csv").exists()
    assert (rg_dir / "reports" / "RGBoN_Top8_summary.csv").exists()
    assert (rg_dir / "reports" / "rgbon12_summary.md").exists()
    assert (rg_dir / "reports" / "rgbon12_scaling.png").exists()
