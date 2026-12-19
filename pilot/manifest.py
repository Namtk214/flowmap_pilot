"""Deterministic 20-prompt manifest builder and per-slot noise cache generator."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from pilot.config import resolve_manifest_path, resolve_run_dir
from pilot.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_safetensors,
    load_safetensors,
    read_jsonl,
    sha256_tensor_float32,
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_prompt_key(text: str) -> str:
    """Normalize prompt text for deduplication: NFC -> trim -> collapse spaces -> casefold."""
    s = unicodedata.normalize("NFC", text)
    s = s.strip()
    s = _WHITESPACE_RE.sub(" ", s)
    return s.casefold()


def prompt_id_from_key(norm_key: str) -> str:
    """Full lowercase UTF-8 SHA256 hex digest of normalized prompt key."""
    return hashlib.sha256(norm_key.encode("utf-8")).hexdigest()


def sort_hash_from_key(norm_key: str, seed_salt: str = "20261219") -> str:
    """SHA256(f'{seed_salt}|{norm_key}') lowercase hex digest."""
    return hashlib.sha256(f"{seed_salt}|{norm_key}".encode("utf-8")).hexdigest()


def derive_slot_seed(prompt_id: str, slot: int, repeat: int = 0) -> int:
    """Lower 63 bits of SHA256(f'{prompt_id}|{repeat}|{slot}')."""
    digest_hex = hashlib.sha256(f"{prompt_id}|{repeat}|{slot}".encode("utf-8")).hexdigest()
    return int(digest_hex, 16) & ((1 << 63) - 1)


def default_latent_shape_unpacked(
    resolution: int = 512,
    latent_channels: int = 16,
    vae_scale_factor: int = 8,
) -> Tuple[int, int, int]:
    """Unpacked FLUX latent spatial shape (C, H_lat, W_lat) for a single sample."""
    h_lat = 2 * (int(resolution) // (vae_scale_factor * 2))
    w_lat = 2 * (int(resolution) // (vae_scale_factor * 2))
    return (latent_channels, h_lat, w_lat)


def generate_prompt_noise(
    seeds: List[int],
    latent_shape: Tuple[int, int, int],
) -> Tuple[torch.Tensor, str]:
    """Generate float32 unpacked initial noise [K, C, H_lat, W_lat] using per-slot CPU Generators."""
    c, h, w = latent_shape
    slots: List[torch.Tensor] = []
    for seed in seeds:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        z_slot = torch.randn((1, c, h, w), generator=gen, dtype=torch.float32)
        slots.append(z_slot)
    noise = torch.cat(slots, dim=0).contiguous()
    return noise, sha256_tensor_float32(noise)


def _extract_source_id_and_prompt(rec: Dict[str, Any]) -> Tuple[str, str]:
    raw_prompt = rec.get("prompt")
    if raw_prompt is None:
        raw_prompt = rec.get("caption")
    if not isinstance(raw_prompt, str):
        return "", ""
    source_id = rec.get("source_id")
    if source_id is None:
        source_id = rec.get("id")
    if source_id is None:
        source_id = rec.get("uid")
    if source_id is None:
        raise ValueError(f"Input record missing source_id/id/uid: {rec}")
    return str(source_id), raw_prompt


def select_unique_prompts(
    input_records: List[Dict[str, Any]],
    num_prompts: int = 20,
    k: int = 8,
    repeat: int = 0,
    seed_salt: str = "20261219",
    split: str = "train",
    dataset: str = "pick_a_pic",
    existing_manifest: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Deterministically deduplicate, preserve existing dev manifest, and sort top-up prompts."""
    selected: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    if existing_manifest:
        for row in existing_manifest:
            if len(selected) >= num_prompts:
                break
            raw_prompt = row.get("prompt", "")
            norm_key = normalize_prompt_key(raw_prompt)
            if not norm_key or norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)
            pid = str(row["prompt_id"])
            seeds = [int(s) for s in row["seeds"]]
            if len(seeds) != k:
                raise ValueError(f"Existing manifest row {pid} has {len(seeds)} seeds, expected {k}")
            selected.append(
                {
                    "prompt_id": pid,
                    "source_id": str(row.get("source_id", pid)),
                    "split": str(row.get("split", split)),
                    "dataset": str(row.get("dataset", dataset)),
                    "prompt": raw_prompt,
                    "order": len(selected),
                    "seeds": seeds,
                    "repeat": int(row.get("repeat", repeat)),
                    "key_normalized": norm_key,
                    "sort_hash": sort_hash_from_key(norm_key, seed_salt=seed_salt),
                    "from_existing_manifest": True,
                }
            )

    # Deduplicate candidate pool: keep record with lexicographically smallest source_id per key.
    best_by_key: Dict[str, Tuple[str, str]] = {}
    for rec in input_records:
        source_id, raw_prompt = _extract_source_id_and_prompt(rec)
        norm_key = normalize_prompt_key(raw_prompt)
        if not norm_key or norm_key in seen_keys:
            continue
        prev = best_by_key.get(norm_key)
        if prev is None or source_id < prev[0]:
            best_by_key[norm_key] = (source_id, raw_prompt)

    candidates: List[Tuple[str, str, str, str]] = []
    for norm_key, (source_id, raw_prompt) in best_by_key.items():
        sh = sort_hash_from_key(norm_key, seed_salt=seed_salt)
        pid = prompt_id_from_key(norm_key)
        candidates.append((sh, pid, source_id, raw_prompt))

    candidates.sort(key=lambda item: (item[0], item[1]))

    needed = num_prompts - len(selected)
    if len(candidates) < needed:
        raise ValueError(
            f"Insufficient valid unique prompts: found {len(selected) + len(candidates)}, "
            f"need {num_prompts}. Refusing to substitute synthetic prompts."
        )

    for sh, pid, source_id, raw_prompt in candidates[:needed]:
        norm_key = normalize_prompt_key(raw_prompt)
        seeds = [derive_slot_seed(pid, slot=slot, repeat=repeat) for slot in range(k)]
        selected.append(
            {
                "prompt_id": pid,
                "source_id": source_id,
                "split": split,
                "dataset": dataset,
                "prompt": raw_prompt,
                "order": len(selected),
                "seeds": seeds,
                "repeat": repeat,
                "key_normalized": norm_key,
                "sort_hash": sh,
                "from_existing_manifest": False,
            }
        )

    return selected


def build_manifest(
    cfg: Dict[str, Any],
    input_path: str | Path,
    existing_manifest_path: Optional[str | Path] = None,
    run_dir_override: Optional[str | Path] = None,
    latent_shape: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Path, List[Dict[str, Any]]]:
    """Build manifest.jsonl and materialize per-prompt float32 noise caches."""
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input prompts JSONL not found: {in_path}")

    input_records = read_jsonl(in_path)
    existing_rows = None
    if existing_manifest_path is not None:
        ex_p = Path(existing_manifest_path)
        if ex_p.exists():
            existing_rows = read_jsonl(ex_p)

    data_cfg = cfg["data"]
    gen_cfg = cfg["generator"]
    num_prompts = int(data_cfg["prompts"])
    k = int(data_cfg["k"])
    repeat = int(data_cfg.get("repeat", 0))
    seed_salt = str(data_cfg.get("seed_salt", "20261219"))
    split = str(data_cfg.get("split", "train"))
    dataset = str(data_cfg.get("dataset", "pick_a_pic"))

    selected = select_unique_prompts(
        input_records=input_records,
        num_prompts=num_prompts,
        k=k,
        repeat=repeat,
        seed_salt=seed_salt,
        split=split,
        dataset=dataset,
        existing_manifest=existing_rows,
    )

    l_shape = latent_shape or default_latent_shape_unpacked(
        resolution=int(gen_cfg["resolution"]),
        latent_channels=16,
        vae_scale_factor=8,
    )

    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    cache_root = run_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    for row in selected:
        pid = row["prompt_id"]
        seeds = row["seeds"]
        noise, noise_sha = generate_prompt_noise(seeds=seeds, latent_shape=l_shape)
        prompt_cache_dir = cache_root / pid
        prompt_cache_dir.mkdir(parents=True, exist_ok=True)
        noise_path = prompt_cache_dir / "noise.safetensors"

        # If noise already exists, verify exact tensor checksum; rewrite atomically if absent or changed.
        write_noise = True
        if noise_path.exists():
            try:
                existing_tensors = load_safetensors(noise_path)
                if "noise" in existing_tensors and sha256_tensor_float32(existing_tensors["noise"]) == noise_sha:
                    write_noise = False
            except Exception:
                write_noise = True

        if write_noise:
            atomic_write_safetensors(
                noise_path,
                {
                    "noise": noise,
                    "seeds": torch.tensor(seeds, dtype=torch.int64),
                },
                metadata={
                    "prompt_id": pid,
                    "noise_sha256": noise_sha,
                    "latent_shape": json.dumps(list(l_shape)),
                    "dtype": "float32",
                },
            )

        manifest_row = {
            "prompt_id": pid,
            "source_id": row["source_id"],
            "split": row["split"],
            "dataset": row["dataset"],
            "prompt": row["prompt"],
            "order": int(row["order"]),
            "seeds": [int(s) for s in seeds],
            "noise_sha256": noise_sha,
            "sort_hash": row["sort_hash"],
            "repeat": int(row["repeat"]),
            "latent_shape": list(l_shape),
        }
        manifest_rows.append(manifest_row)

    atomic_write_jsonl(manifest_path, manifest_rows)

    # Also write manifest provenance metadata sidecar.
    input_meta_path = in_path.with_suffix(".meta.json")
    input_meta = json.loads(input_meta_path.read_text(encoding="utf-8")) if input_meta_path.exists() else None
    atomic_write_json(
        run_dir / "manifest_meta.json",
        {
            "manifest_path": str(manifest_path),
            "input_path": str(in_path),
            "existing_manifest_path": str(existing_manifest_path) if existing_manifest_path else None,
            "num_prompts": len(manifest_rows),
            "k": k,
            "seed_salt": seed_salt,
            "latent_shape": list(l_shape),
            "input_metadata": input_meta,
        },
    )
    return manifest_path, manifest_rows


def load_manifest(
    manifest_path: str | Path,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load locked manifest rows, optionally taking the prefix of length `limit`."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    rows = read_jsonl(p)
    rows.sort(key=lambda r: int(r["order"]))
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        rows = rows[:limit]
    return rows


def load_prompt_noise(
    run_dir: Path,
    prompt_id: str,
    expected_noise_sha256: Optional[str] = None,
) -> torch.Tensor:
    """Load cached float32 unpacked noise tensor [K, C, H_lat, W_lat] and verify SHA256."""
    noise_path = run_dir / "cache" / prompt_id / "noise.safetensors"
    if not noise_path.exists():
        raise FileNotFoundError(f"Missing cached noise tensor for {prompt_id}: {noise_path}")
    tensors = load_safetensors(noise_path)
    noise = tensors["noise"].to(torch.float32)
    actual_sha = sha256_tensor_float32(noise)
    if expected_noise_sha256 is not None and actual_sha != expected_noise_sha256:
        raise ValueError(
            f"Noise SHA256 mismatch for {prompt_id}: expected {expected_noise_sha256}, got {actual_sha}"
        )
    return noise
