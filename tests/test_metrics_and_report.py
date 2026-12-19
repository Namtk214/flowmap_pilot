"""Gate G0 tests: metric parity with oracle, even-N median, winner lock, pending HPSv3, LOO, and reports."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pilot.config import load_config
from pilot.evaluate import MockOfflineEvaluatorBundle, run_evaluate, run_select
from pilot.flux import MockFluxFlowMapAdapter
from pilot.guided import run_pilot_generation
from pilot.manifest import build_manifest
from pilot.metrics import (
    compute_true_median,
    paired_bootstrap_summary,
    per_prompt_group_metrics,
    safe_spearman,
    select_winner_slot,
)
from pilot.report import run_report
from pilot.reward import MockDINOv2Extractor, MockImageRewardScorer
from pilot.storage import atomic_write_jsonl
from tests.flowmap_checks import paired as oracle_paired
from tests.flowmap_checks import per_prompt as oracle_per_prompt


def test_metrics_match_oracle_and_even_median():
    angles = np.arange(8) * np.pi / 4
    ref = np.c_[np.cos(angles), np.sin(angles), np.zeros((8, 2))]
    d = np.linalg.norm(ref[:, None] - ref[None, :], axis=-1)
    r = np.arange(8, dtype=float)

    om = oracle_per_prompt(r, d, 3.5, {"held": -r})
    pm = per_prompt_group_metrics(r, d, 3.5, {"held": -r})
    for key in ("slot", "top1", "mean", "worst", "sat", "all_sat", "diversity", "minimum", "nn", "held_top1", "held_mean", "held_min"):
        assert np.isclose(pm[key], om[key], atol=1e-12)
    assert np.isclose(pm["within"], om["within"], atol=1e-12) if np.isfinite(om["within"]) else np.isnan(pm["within"])
    assert np.isclose(np.mean([v["delta"] for v in pm["loo"]]), 0.0, atol=1e-12)

    # Tie-breaking winner -> lowest slot
    assert select_winner_slot([1.0, 2.5, 2.5, 0.0, 2.5, -1.0, 0.5, 2.0]) == 1
    assert select_winner_slot(np.ones(8)) == 0

    # Even-N true median (average of 2 middle elements, unlike torch.median lower element!)
    even_vals = [1.0, 2.0, 4.0, 10.0]
    assert compute_true_median(even_vals) == 3.0
    assert float(torch.median(torch.tensor(even_vals)).item()) == 2.0  # confirms why torch.median must NOT be used!

    # Constant vector Spearman -> NaN
    assert np.isnan(safe_spearman([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]))

    # Paired bootstrap parity with oracle
    a = np.array([1.2, 2.4, 0.5, 3.1, 1.9, 2.2])
    b = np.array([1.0, 2.1, 0.7, 2.9, 1.9, 2.0])
    op = oracle_paired(a, b, draws=5000, seed=20261219)
    pp = paired_bootstrap_summary(a, b, draws=5000, seed=20261219)
    assert np.isclose(pp["mean_delta"], op["delta"], atol=1e-12)
    assert np.isclose(pp["win_rate"], op["win"], atol=1e-12)
    assert np.allclose([pp["ci_low"], pp["ci_high"]], op["ci"], atol=0.05)


def test_winner_lock_pending_hpsv3_and_full_report_artifacts(tmp_path: Path):
    cfg = load_config(Path(__file__).parent.parent / "configs" / "pilot.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["dtype"] = "float32"
    cfg["generator"]["microbatch"] = 4
    cfg["evaluation"]["bootstrap_draws"] = 200

    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, device="cpu")
    reward = MockImageRewardScorer(device="cpu")
    dino = MockDINOv2Extractor(feature_dim=64, crop_size=32, device="cpu")

    in_path = tmp_path / "p20.jsonl"
    atomic_write_jsonl(in_path, [{"source_id": f"p{i:02d}", "prompt": f"Studio photograph {i}"} for i in range(20)])
    run_dir = tmp_path / "pilot_run"
    build_manifest(cfg, in_path, run_dir_override=run_dir, latent_shape=adapter.latent_shape_unpacked)

    run_pilot_generation(cfg, adapter, reward, dino, limit=2, resume=True, run_dir_override=run_dir)

    # Evaluate MUST fail before winners are locked via select
    with pytest.raises(FileNotFoundError, match="Locked winners not found"):
        run_evaluate(cfg, device="cpu", run_dir_override=run_dir, mock_bundle=MockOfflineEvaluatorBundle(dino))

    sel = run_select(cfg, reward_scorer=reward, device="cpu", limit=2, run_dir_override=run_dir)
    assert sel["winners_locked"] is True
    assert sel["num_groups"] == 6

    # Evaluate with HPSv3 unavailable -> PickScore completes, HPSv3 marked pending (NaN, NOT substituted!)
    bundle_no_hps = MockOfflineEvaluatorBundle(dino_extractor=dino, include_hpsv3=False)
    ev1 = run_evaluate(cfg, device="cpu", resume=True, run_dir_override=run_dir, mock_bundle=bundle_no_hps)
    assert ev1["evaluators"]["PickScore_v1"]["status"] == "complete"
    assert ev1["evaluators"]["HPSv3"]["status"] == "pending"

    cands = pd.read_parquet(run_dir / "candidates.parquet")
    assert cands["pickscore"].notna().all()
    assert cands["hpsv3"].isna().all()  # NEVER substituted with ImageReward!

    # Resume evaluate once HPSv3 is available -> fills HPSv3 without recomputing PickScore
    bundle_full = MockOfflineEvaluatorBundle(dino_extractor=dino, include_hpsv3=True)
    ev2 = run_evaluate(cfg, device="cpu", resume=True, run_dir_override=run_dir, mock_bundle=bundle_full)
    assert ev2["evaluators"]["PickScore_v1"].get("resumed") is True
    assert ev2["evaluators"]["HPSv3"]["status"] == "complete"

    # Tampering with winners.jsonl MUST block evaluate
    w_path = run_dir / "winners.jsonl"
    orig_text = w_path.read_text(encoding="utf-8")
    w_path.write_text(orig_text.replace('"winner_slot": ', '"winner_slot": 999 #'), encoding="utf-8")
    with pytest.raises(Exception):
        run_evaluate(cfg, device="cpu", resume=True, run_dir_override=run_dir, mock_bundle=bundle_full)
    w_path.write_text(orig_text, encoding="utf-8")

    # Generate full report and check every artifact
    rep = run_report(cfg, limit=2, run_dir_override=run_dir)
    reports_dir = run_dir / "reports"
    for fname in (
        "per_prompt.csv",
        "Top1.csv",
        "Group8.csv",
        "Correlations.csv",
        "loo.csv",
        "costs.csv",
        "failures.csv",
        "report.md",
        "scatter.png",
    ):
        assert (reports_dir / fname).exists(), f"Missing report artifact: {fname}"

    assert len(pd.read_csv(reports_dir / "loo.csv")) == 6 * 8
    assert len(list((reports_dir / "sheets").glob("*.jpg"))) == 2
    assert rep["sheets_count"] == 2

    # Verify M0 delta-delta correlation is NaN (never correlated against itself!)
    corr_df = pd.read_csv(reports_dir / "Correlations.csv")
    m0_deltas = corr_df[(corr_df["method"] == "M0") & (corr_df["kind"] == "across_prompts_delta_vs_M0")]
    assert m0_deltas["spearman"].isna().all()
