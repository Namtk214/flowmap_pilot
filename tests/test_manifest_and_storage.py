"""Gate G0 tests: manifest deduplication, shuffle invariance, dev manifest preservation, cache fingerprints, and resume safety."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import pytest
import torch

from pilot.config import load_config, m0_cache_fingerprint, method_fingerprint
from pilot.flux import MockFluxFlowMapAdapter
from pilot.guided import run_guided_prompt, run_m0_prompt
from pilot.manifest import build_manifest, load_manifest, load_prompt_noise, normalize_prompt_key
from pilot.reward import MockDINOv2Extractor, MockImageRewardScorer
from pilot.storage import atomic_write_jsonl, group_image_dir, verify_group_done


def _base_cfg():
    cfg = load_config(Path(__file__).parent.parent / "configs" / "pilot.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["generator"]["resolution"] = 64
    cfg["generator"]["dtype"] = "float32"
    cfg["generator"]["microbatch"] = 2
    return cfg


def test_manifest_dedup_normalization_and_shuffle_invariance(tmp_path: Path):
    cfg = _base_cfg()
    # Include NFC/NFD accents, whitespace variations, casefold duplicates, and caption fallback
    records = [
        {"source_id": "z_dup", "prompt": "  Café   in   PARIS  "},
        {"source_id": "a_keep", "caption": "Cafe\u0301 in paris"},  # NFD -> same NFC key, smaller source_id!
        {"source_id": "empty_1", "prompt": "   "},
    ]
    for i in range(25):
        records.append({"source_id": f"src_{i:03d}", "prompt": f"Unique architectural study {i}"})

    p1 = tmp_path / "in1.jsonl"
    p2 = tmp_path / "in2.jsonl"
    atomic_write_jsonl(p1, records)
    shuffled = list(records)
    random.Random(2026).shuffle(shuffled)
    atomic_write_jsonl(p2, shuffled)

    _, rows1 = build_manifest(cfg, p1, run_dir_override=tmp_path / "r1", latent_shape=(16, 8, 8))
    _, rows2 = build_manifest(cfg, p2, run_dir_override=tmp_path / "r2", latent_shape=(16, 8, 8))

    assert len(rows1) == 20
    assert rows1 == rows2  # Exact order, prompt_id, source_id, seeds, and noise_sha256 invariant to shuffle!

    # Check if the cafe prompt made top 20 (or test directly with 20 total unique prompts)
    records_20 = records[:3] + [{"source_id": f"src_{i:03d}", "prompt": f"Unique study {i}"} for i in range(19)]
    p3 = tmp_path / "in20.jsonl"
    atomic_write_jsonl(p3, records_20)
    _, rows3 = build_manifest(cfg, p3, run_dir_override=tmp_path / "r3", latent_shape=(16, 8, 8))
    cafe_rows = [r for r in rows3 if normalize_prompt_key(r["prompt"]) == "café in paris"]
    assert len(cafe_rows) == 1
    assert cafe_rows[0]["source_id"] == "a_keep"
    assert cafe_rows[0]["prompt"] == "Cafe\u0301 in paris"  # preserves original raw prompt string!

    # Noise tensors identical across runs and across slot chunkings 1/2/8
    n1 = load_prompt_noise(tmp_path / "r1", rows1[0]["prompt_id"], rows1[0]["noise_sha256"])
    n2 = load_prompt_noise(tmp_path / "r2", rows2[0]["prompt_id"], rows2[0]["noise_sha256"])
    assert torch.equal(n1, n2)
    for mb in (1, 2, 8):
        chunks = [n1[s : s + mb] for s in range(0, 8, mb)]
        assert torch.equal(torch.cat(chunks, dim=0), n1)


def test_manifest_preserves_existing_dev_manifest_and_halts_below_20(tmp_path: Path):
    cfg = _base_cfg()
    existing = [
        {
            "prompt_id": "legacy_dev_001",
            "source_id": "dev_src_1",
            "split": "train",
            "prompt": "Existing dev prompt one",
            "order": 0,
            "seeds": [10, 11, 12, 13, 14, 15, 16, 17],
        },
        {
            "prompt_id": "legacy_dev_002",
            "source_id": "dev_src_2",
            "split": "train",
            "prompt": "Existing dev prompt two",
            "order": 1,
            "seeds": [20, 21, 22, 23, 24, 25, 26, 27],
        },
    ]
    ex_path = tmp_path / "old_manifest.jsonl"
    atomic_write_jsonl(ex_path, existing)

    # Pool includes duplicate of existing prompt (different case/spacing) + 18 new prompts
    pool = [{"source_id": "dup", "prompt": "  existing   dev prompt ONE "}] + [
        {"source_id": f"new_{i:02d}", "prompt": f"Brand new prompt {i}"} for i in range(18)
    ]
    in_path = tmp_path / "pool.jsonl"
    atomic_write_jsonl(in_path, pool)

    _, rows = build_manifest(
        cfg, in_path, existing_manifest_path=ex_path, run_dir_override=tmp_path / "r_ex", latent_shape=(16, 8, 8)
    )
    assert len(rows) == 20
    assert rows[0]["prompt_id"] == "legacy_dev_001"
    assert rows[0]["seeds"] == [10, 11, 12, 13, 14, 15, 16, 17]
    assert rows[1]["prompt_id"] == "legacy_dev_002"
    assert rows[1]["seeds"] == [20, 21, 22, 23, 24, 25, 26, 27]
    # No duplicate of "existing dev prompt one" in rows[2:]
    keys = [normalize_prompt_key(r["prompt"]) for r in rows]
    assert len(set(keys)) == 20

    # Fewer than 20 valid unique prompts MUST raise ValueError (never fabricate)
    short_path = tmp_path / "short.jsonl"
    atomic_write_jsonl(short_path, [{"source_id": f"x{i}", "prompt": f"Only {i}"} for i in range(19)])
    with pytest.raises(ValueError, match="Insufficient valid unique prompts"):
        build_manifest(cfg, short_path, run_dir_override=tmp_path / "r_short", latent_shape=(16, 8, 8))


def test_beta_change_preserves_m0_cache_and_resume_integrity(tmp_path: Path):
    cfg = _base_cfg()
    cfg_beta = copy.deepcopy(cfg)
    cfg_beta["loss"]["beta"] = 0.6

    pid = "p0"
    prompt = "a lighthouse in fog"
    nsha = "deadbeef"
    assert m0_cache_fingerprint(cfg, pid, prompt, nsha) == m0_cache_fingerprint(cfg_beta, pid, prompt, nsha)
    assert method_fingerprint(cfg, "M0", pid, prompt, nsha) == method_fingerprint(cfg_beta, "M0", pid, prompt, nsha)
    assert method_fingerprint(cfg, "M7", pid, prompt, nsha) != method_fingerprint(cfg_beta, "M7", pid, prompt, nsha)
    assert method_fingerprint(cfg, "M10", pid, prompt, nsha) != method_fingerprint(cfg_beta, "M10", pid, prompt, nsha)

    # Interrupt / resume test: valid group is skipped without overwrite; corrupted PNG forces rerun
    adapter = MockFluxFlowMapAdapter(resolution=64, hidden_dim=32, device="cpu")
    reward = MockImageRewardScorer(device="cpu")
    dino = MockDINOv2Extractor(feature_dim=64, crop_size=32, device="cpu")

    in_path = tmp_path / "p20.jsonl"
    atomic_write_jsonl(in_path, [{"source_id": f"s{i:02d}", "prompt": f"Prompt item {i}"} for i in range(20)])
    run_dir = tmp_path / "run_resume"
    _, rows = build_manifest(cfg, in_path, run_dir_override=run_dir, latent_shape=adapter.latent_shape_unpacked)
    row0 = rows[0]

    m0_1 = run_m0_prompt(cfg, adapter, dino, row0, run_dir, resume=True)
    assert m0_1.skipped is False
    png0 = group_image_dir(run_dir, "M0", row0["prompt_id"]) / "0.png"
    mtime_before = png0.stat().st_mtime_ns

    m0_2 = run_m0_prompt(cfg, adapter, dino, row0, run_dir, resume=True)
    assert m0_2.skipped is True
    assert png0.stat().st_mtime_ns == mtime_before  # Not overwritten on resume!

    m7_1 = run_guided_prompt("M7", cfg, adapter, reward, m0_2.ref_cache, row0, run_dir, resume=True)
    assert m7_1.skipped is False
    m7_2 = run_guided_prompt("M7", cfg, adapter, reward, m0_2.ref_cache, row0, run_dir, resume=True)
    assert m7_2.skipped is True

    # Corrupt one PNG -> verify_group_done must return False and resume must regenerate
    m7_png3 = group_image_dir(run_dir, "M7", row0["prompt_id"]) / "3.png"
    m7_png3.write_bytes(b"corrupted")
    fp_m7 = method_fingerprint(cfg, "M7", row0["prompt_id"], row0["prompt"], row0["noise_sha256"])
    assert verify_group_done(run_dir, "M7", row0["prompt_id"], fp_m7, k=8) is False

    m7_3 = run_guided_prompt("M7", cfg, adapter, reward, m0_2.ref_cache, row0, run_dir, resume=True)
    assert m7_3.skipped is False
    assert verify_group_done(run_dir, "M7", row0["prompt_id"], fp_m7, k=8) is True
