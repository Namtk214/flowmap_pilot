"""Configuration loading, validation, canonical hashing, and environment metadata."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

VALID_METHODS = ("M0", "M1", "M7", "M10")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj deterministically to UTF-8 JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load and validate pilot YAML config."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(cfg).__name__}")
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate locked pilot configuration invariants."""
    for key in ("run", "manifest", "methods", "data", "generator", "loss", "evaluation"):
        if key not in cfg:
            raise ValueError(f"Missing required top-level config key: {key}")

    methods = cfg["methods"]
    if not isinstance(methods, list) or not methods:
        raise ValueError("methods must be a non-empty list")
    unknown = [m for m in methods if m not in VALID_METHODS]
    if unknown:
        raise ValueError(f"Unsupported methods {unknown}; pilot only supports {VALID_METHODS}")

    data = cfg["data"]
    if int(data.get("k", 0)) != 8:
        raise ValueError(f"Pilot requires data.k == 8, got {data.get('k')}")
    if int(data.get("prompts", 0)) < 1:
        raise ValueError(f"data.prompts must be >= 1, got {data.get('prompts')}")

    gen = cfg["generator"]
    if gen.get("sample_mode") not in ("flow_map1", "flow_map2", "flow_matching"):
        raise ValueError(f"Unsupported sample_mode: {gen.get('sample_mode')}")
    if gen.get("grad_mode") != "jac":
        raise ValueError(f"Pilot requires grad_mode == 'jac', got {gen.get('grad_mode')}")
    if gen.get("grad_norm_mode", "none") not in ("none", "normalize"):
        raise ValueError(
            f"Unsupported grad_norm_mode: {gen.get('grad_norm_mode')!r}; expected 'none' or 'normalize'"
        )
    if int(gen.get("warmup_steps", 0)) != 0 or int(gen.get("warmup_particles", 1)) != 1:
        raise ValueError("Pilot locks warmup_steps=0 and warmup_particles=1")
    mb = int(gen.get("microbatch", 1))
    if mb < 1 or mb > int(data["k"]) or (int(data["k"]) % mb != 0):
        raise ValueError(f"generator.microbatch ({mb}) must divide k ({data['k']})")

    loss = cfg["loss"]
    if float(loss.get("eps", 1e-8)) <= 0:
        raise ValueError("loss.eps must be > 0")
    if float(loss.get("beta", 0.3)) < 0:
        raise ValueError("loss.beta must be >= 0")


def config_hash(cfg: Dict[str, Any]) -> str:
    """Full lowercase SHA256 hash of canonical config."""
    return sha256_hex(canonical_json_bytes(cfg))


def resolve_run_dir(cfg: Dict[str, Any], run_dir_override: Optional[str | Path] = None) -> Path:
    if run_dir_override is not None:
        return Path(run_dir_override)
    return Path(cfg["manifest"]).parent


def resolve_manifest_path(cfg: Dict[str, Any], run_dir_override: Optional[str | Path] = None) -> Path:
    if run_dir_override is not None:
        return Path(run_dir_override) / "manifest.jsonl"
    return Path(cfg["manifest"])


def m0_cache_fingerprint(
    cfg: Dict[str, Any],
    prompt_id: str,
    prompt: str,
    noise_sha256: str,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Fingerprint for M0 reference cache (H0, D0_final, times).

    Invalidated by prompt, noise, model/LoRA weights, schedule, resolution,
    dtype, hook, pooling, DINO model/preprocessing. Explicitly independent
    of guidance-only knobs such as `loss.beta`, `generator.step_size`,
    `loss.loss_gate`, `generator.grad_norm_mode`, and `generator.microbatch`.
    """
    gen = cfg["generator"]
    loss = cfg["loss"]
    payload: Dict[str, Any] = {
        "schema": "m0_cache_v1",
        "prompt_id": prompt_id,
        "prompt": prompt,
        "noise_sha256": noise_sha256,
        "k": int(cfg["data"]["k"]),
        "model": gen["model"],
        "lora": gen["lora"],
        "resolution": int(gen["resolution"]),
        "guidance_scale": float(gen["guidance_scale"]),
        "sample_mode": gen["sample_mode"],
        "num_steps": int(gen["num_steps"]),
        "early_stop": int(gen["early_stop"]),
        "unguided_steps": int(gen["unguided_steps"]),
        "warmup_steps": int(gen.get("warmup_steps", 0)),
        "warmup_particles": int(gen.get("warmup_particles", 1)),
        "dtype": str(gen["dtype"]),
        "hook": str(loss["hook"]),
        "pooling": "mean_tokens_fp32_l2norm",
        "dino": str(loss["dino"]),
        "dino_crop": int(loss["dino_crop"]),
        "dino_preprocess": "bicubic_antialias_rgb01_imagenet",
    }
    if extra:
        payload["extra"] = extra
    return sha256_hex(canonical_json_bytes(payload))


def method_fingerprint(
    cfg: Dict[str, Any],
    method: str,
    prompt_id: str,
    prompt: str,
    noise_sha256: str,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Method-specific fingerprint used in done.json for safe resume."""
    base = m0_cache_fingerprint(cfg, prompt_id, prompt, noise_sha256, extra=extra)
    if method == "M0":
        return sha256_hex(canonical_json_bytes({"schema": "group_m0_v1", "base": base}))
    gen = cfg["generator"]
    loss = cfg["loss"]
    if method == "M1":
        # Pure per-particle FMRG reward guidance: independent of beta, loss_gate, hook, and DINO.
        m1_payload: Dict[str, Any] = {
            "schema": "group_m1_v1",
            "method": "M1",
            "prompt_id": prompt_id,
            "prompt": prompt,
            "noise_sha256": noise_sha256,
            "k": int(cfg["data"]["k"]),
            "model": gen["model"],
            "lora": gen["lora"],
            "resolution": int(gen["resolution"]),
            "guidance_scale": float(gen["guidance_scale"]),
            "sample_mode": gen["sample_mode"],
            "num_steps": int(gen["num_steps"]),
            "early_stop": int(gen["early_stop"]),
            "unguided_steps": int(gen["unguided_steps"]),
            "warmup_steps": int(gen.get("warmup_steps", 0)),
            "warmup_particles": int(gen.get("warmup_particles", 1)),
            "dtype": str(gen["dtype"]),
            "grad_mode": gen["grad_mode"],
            "grad_norm_mode": gen["grad_norm_mode"],
            "num_optim_iters": int(gen["num_optim_iters"]),
            "step_size": float(gen["step_size"]),
            "lmbda": float(gen["lmbda"]),
            "use_adam": bool(gen.get("use_adam", False)),
            "reward": str(loss["reward"]),
            "eps": float(loss["eps"]),
        }
        if extra:
            m1_payload["extra"] = extra
        return sha256_hex(canonical_json_bytes(m1_payload))
    payload = {
        "schema": "group_guided_v1",
        "method": method,
        "base": base,
        "grad_mode": gen["grad_mode"],
        "grad_norm_mode": gen["grad_norm_mode"],
        "num_optim_iters": int(gen["num_optim_iters"]),
        "step_size": float(gen["step_size"]),
        "lmbda": float(gen["lmbda"]),
        "use_adam": bool(gen.get("use_adam", False)),
        "reward": str(loss["reward"]),
        "beta": float(loss["beta"]),
        "eps": float(loss["eps"]),
        "loss_gate": float(loss["loss_gate"]),
    }
    return sha256_hex(canonical_json_bytes(payload))


def _git_sha(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _git_dirty(repo_dir: Path) -> Optional[bool]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return None


def collect_versions(
    cfg: Dict[str, Any],
    repo_root: Optional[Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect reproducible software, hardware, repo, and config metadata."""
    import torch

    root = repo_root or Path(__file__).resolve().parent.parent
    fmrg_commit_file = root / "fmrg.commit"
    fmrg_pinned = fmrg_commit_file.read_text(encoding="utf-8").strip() if fmrg_commit_file.exists() else None
    fmrg_dir = root / "vendor" / "fmrg"
    fmrg_actual = _git_sha(fmrg_dir) if fmrg_dir.exists() else None

    pkg_versions: Dict[str, Optional[str]] = {}
    for name in (
        "torch",
        "torchvision",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "PIL",
        "safetensors",
        "yaml",
        "matplotlib",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "datasets",
        "huggingface_hub",
        "timm",
        "lpips",
        "dreamsim",
        "ImageReward",
        "hpsv3",
        "open_clip",
        "clip",
    ):
        try:
            mod = __import__(name)
            pkg_versions[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pkg_versions[name] = None

    gpu_info: Dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [],
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpu_info["devices"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                }
            )

    lora_path = Path(cfg["generator"]["lora"])
    lora_sha256 = None
    lora_file = lora_path / "pytorch_lora_weights.safetensors" if lora_path.is_dir() else lora_path
    if lora_file.exists() and lora_file.is_file():
        h = hashlib.sha256()
        with lora_file.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lora_sha256 = h.hexdigest()

    versions: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash(cfg),
        "repo_sha": _git_sha(root),
        "repo_dirty": _git_dirty(root),
        "fmrg_commit_pinned": fmrg_pinned,
        "fmrg_commit_checkout": fmrg_actual,
        "model_revisions": {
            "generator_model": cfg["generator"]["model"],
            "lora_path": str(cfg["generator"]["lora"]),
            "lora_safetensors_sha256": lora_sha256,
            "reward": cfg["loss"]["reward"],
            "dino": cfg["loss"]["dino"],
            "held_out": list(cfg["evaluation"]["held_out"]),
        },
        "hook": {
            "name": cfg["loss"]["hook"],
            "module_path_expected": "transformer.transformer_blocks[12].attn",
            "stream": "image_stream_output_0_pre_residual",
            "pooling": "mean_tokens_fp32_then_l2_normalize",
        },
        "preprocess": {
            "imagereward": "differentiable_resize224_bicubic_antialias_centercrop224_clip_norm",
            "dino": "torch_resize224_bicubic_antialias_rgb01_imagenet_norm",
            "lpips": "alex_rgb_minus1_1",
        },
        "precision": {
            "generator_dtype": cfg["generator"]["dtype"],
            "loss_dtype": "float32",
            "noise_dtype": "float32",
        },
        "scheduler": {
            "type": "FlowMatchEulerDiscreteScheduler_mu_shift",
            "sample_mode": cfg["generator"]["sample_mode"],
            "num_steps": int(cfg["generator"]["num_steps"]),
            "early_stop": int(cfg["generator"]["early_stop"]),
            "unguided_steps": int(cfg["generator"]["unguided_steps"]),
            "use_adam": bool(cfg["generator"].get("use_adam", False)),
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "cpu_count": os.cpu_count(),
            "gpu": gpu_info,
        },
        "packages": pkg_versions,
    }
    if extra:
        versions.update(extra)
    return versions


def build_resolved_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return config copy with explicit resolved defaults recorded."""
    resolved = copy.deepcopy(cfg)
    resolved.setdefault("generator", {})
    resolved["generator"].setdefault("use_adam", False)
    resolved["resolved_config_hash"] = config_hash(cfg)
    return resolved
