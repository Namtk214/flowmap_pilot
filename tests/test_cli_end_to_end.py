"""Gate G0 end-to-end CLI smoke tests (preflight, manifest, dry-run isolation, mock pipeline, validate)."""

from __future__ import annotations

import json
from pathlib import Path

from pilot.cli import main as cli_main
from pilot.storage import atomic_write_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = str(REPO_ROOT / "configs" / "pilot.yaml")


def test_cli_preflight_runs_cleanly(capsys):
    rc = cli_main(["preflight", "--config", CFG_PATH])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config_valid"] is True
    assert payload["fmrg_commit_match"] is True
    assert payload["fmrg_checkout_clean"] is True


def test_cli_dry_run_cpu_isolated(capsys):
    real_runs = REPO_ROOT / "runs" / "fmrg20_m0_m7_m10"
    existed_before = real_runs.exists()

    rc = cli_main(["dry-run", "--config", CFG_PATH, "--device", "cpu"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASS"
    assert payload["manifest_prompts"] == 20
    assert payload["correction_steps_J"] == 3
    assert payload["schedule_steps"] == 5
    assert payload["groups_completed"] == 6
    assert payload["groups_skipped_on_resume"] == 6
    assert payload["gate_g1_passed"] is True
    assert payload["real_run_dir_untouched"] is True
    if not existed_before:
        assert not real_runs.exists()


def test_cli_manifest_and_mock_end_to_end(tmp_path: Path, capsys):
    # Write smaller resolution config copy for fast CPU CLI smoke test
    import yaml

    cfg = yaml.safe_load(Path(CFG_PATH).read_text(encoding="utf-8"))
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["dtype"] = "float32"
    cfg["generator"]["microbatch"] = 4
    cfg["evaluation"]["bootstrap_draws"] = 100
    cfg_file = tmp_path / "pilot_test.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    in_jsonl = tmp_path / "pickapic_mock.jsonl"
    atomic_write_jsonl(in_jsonl, [{"source_id": f"id_{i:02d}", "prompt": f"CLI test scene {i}"} for i in range(20)])
    run_dir = tmp_path / "cli_run"

    assert cli_main(["manifest", "--config", str(cfg_file), "--input", str(in_jsonl), "--run-dir", str(run_dir)]) == 0
    _ = capsys.readouterr()

    assert (
        cli_main(["run", "--config", str(cfg_file), "--limit", "2", "--resume", "--device", "cpu", "--mock", "--run-dir", str(run_dir)])
        == 0
    )
    _ = capsys.readouterr()

    assert cli_main(["validate", "--config", str(cfg_file), "--limit", "2", "--run-dir", str(run_dir)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["passed"] is True
    assert val_out["valid_groups"] == 6
    assert val_out["valid_pngs"] == 48

    assert cli_main(["select", "--config", str(cfg_file), "--limit", "2", "--device", "cpu", "--mock", "--run-dir", str(run_dir)]) == 0
    _ = capsys.readouterr()

    assert (
        cli_main(["evaluate", "--config", str(cfg_file), "--resume", "--device", "cpu", "--mock", "--run-dir", str(run_dir)])
        == 0
    )
    _ = capsys.readouterr()

    assert cli_main(["report", "--config", str(cfg_file), "--limit", "2", "--run-dir", str(run_dir)]) == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["sheets_count"] == 2
    assert (run_dir / "reports" / "report.md").exists()
