"""Atomic file I/O, checksums, group completion markers, and failure logging."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor_float32(tensor: torch.Tensor) -> str:
    """Deterministic SHA256 over little-endian float32 tensor bytes + shape."""
    arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
    h = hashlib.sha256()
    h.update(str(tuple(arr.shape)).encode("utf-8"))
    h.update(b"|float32|")
    h.update(arr.tobytes())
    return h.hexdigest()


def _make_tmp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    return Path(tmp_name)


def atomic_write_bytes(path: str | Path, data: bytes) -> str:
    """Write bytes to temp file, verify SHA256, fsync, and atomically rename."""
    target = Path(path)
    expected = sha256_bytes(data)
    tmp = _make_tmp_path(target)
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        actual = sha256_file(tmp)
        if actual != expected:
            raise IOError(f"Checksum mismatch writing {target}: expected {expected}, got {actual}")
        os.replace(tmp, target)
        return actual
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: str | Path, text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2) -> str:
    text = json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text)


def atomic_write_yaml(path: str | Path, obj: Any) -> str:
    text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    return atomic_write_text(path, text)


def atomic_write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> str:
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in records]
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def atomic_write_safetensors(
    path: str | Path,
    tensors: Dict[str, torch.Tensor],
    metadata: Optional[Dict[str, str]] = None,
) -> str:
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        clean_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        safetensors_save_file(clean_tensors, str(tmp), metadata=clean_meta or None)
        digest = sha256_file(tmp)
        os.replace(tmp, target)
        return digest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def load_safetensors(path: str | Path) -> Dict[str, torch.Tensor]:
    return safetensors_load_file(str(path))


def tensor_rgb01_to_pil(img_chw: torch.Tensor) -> Image.Image:
    """Convert [3, H, W] float tensor in [0, 1] to RGB uint8 PIL image."""
    if img_chw.ndim != 3 or img_chw.shape[0] != 3:
        raise ValueError(f"Expected [3, H, W] tensor, got {tuple(img_chw.shape)}")
    arr = img_chw.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    uint8 = np.rint(arr * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(uint8, mode="RGB")


def atomic_write_png(path: str | Path, img: Image.Image | torch.Tensor) -> str:
    """Write RGB PNG atomically and return its SHA256 digest."""
    target = Path(path)
    pil_img = tensor_rgb01_to_pil(img) if isinstance(img, torch.Tensor) else img.convert("RGB")
    tmp = _make_tmp_path(target)
    try:
        pil_img.save(tmp, format="PNG")
        digest = sha256_file(tmp)
        os.replace(tmp, target)
        return digest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_parquet(path: str | Path, df: pd.DataFrame) -> str:
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        df.to_parquet(tmp, index=False)
        digest = sha256_file(tmp)
        os.replace(tmp, target)
        return digest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_csv(path: str | Path, df: pd.DataFrame) -> str:
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        df.to_csv(tmp, index=False)
        digest = sha256_file(tmp)
        os.replace(tmp, target)
        return digest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def group_image_dir(run_dir: Path, method: str, prompt_id: str) -> Path:
    return run_dir / "images" / method / prompt_id


def group_log_dir(run_dir: Path, method: str, prompt_id: str) -> Path:
    return run_dir / "logs" / method / prompt_id


def group_done_path(run_dir: Path, method: str, prompt_id: str) -> Path:
    return group_log_dir(run_dir, method, prompt_id) / "done.json"


def group_steps_path(run_dir: Path, method: str, prompt_id: str) -> Path:
    return group_log_dir(run_dir, method, prompt_id) / "steps.jsonl"


def write_group_done(
    run_dir: Path,
    method: str,
    prompt_id: str,
    fingerprint: str,
    seeds: List[int],
    noise_sha256: str,
    cost_summary: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify all k PNGs and steps.jsonl exist, then atomically write done.json."""
    img_dir = group_image_dir(run_dir, method, prompt_id)
    steps_path = group_steps_path(run_dir, method, prompt_id)
    if not steps_path.exists():
        raise FileNotFoundError(f"Missing steps.jsonl before writing done.json: {steps_path}")

    png_hashes: Dict[str, str] = {}
    for slot in range(len(seeds)):
        p = img_dir / f"{slot}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing slot {slot} PNG before writing done.json: {p}")
        png_hashes[str(slot)] = sha256_file(p)

    payload: Dict[str, Any] = {
        "schema": "group_done_v1",
        "status": "complete",
        "method": method,
        "prompt_id": prompt_id,
        "fingerprint": fingerprint,
        "k": len(seeds),
        "seeds": [int(s) for s in seeds],
        "noise_sha256": noise_sha256,
        "png_sha256": png_hashes,
        "steps_sha256": sha256_file(steps_path),
        "cost": cost_summary,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload["extra"] = extra

    atomic_write_json(group_done_path(run_dir, method, prompt_id), payload)
    return payload


def verify_group_done(
    run_dir: Path,
    method: str,
    prompt_id: str,
    expected_fingerprint: str,
    k: int = 8,
    expected_noise_sha256: Optional[str] = None,
) -> bool:
    """Return True iff done.json, fingerprint, steps.jsonl, and all k PNG hashes verify."""
    done_p = group_done_path(run_dir, method, prompt_id)
    if not done_p.exists():
        return False
    try:
        data = json.loads(done_p.read_text(encoding="utf-8"))
    except Exception:
        return False

    if data.get("status") != "complete":
        return False
    if data.get("method") != method or data.get("prompt_id") != prompt_id:
        return False
    if data.get("fingerprint") != expected_fingerprint:
        return False
    if int(data.get("k", -1)) != k:
        return False
    if expected_noise_sha256 is not None and data.get("noise_sha256") != expected_noise_sha256:
        return False

    steps_p = group_steps_path(run_dir, method, prompt_id)
    if not steps_p.exists() or sha256_file(steps_p) != data.get("steps_sha256"):
        return False

    png_hashes = data.get("png_sha256", {})
    if not isinstance(png_hashes, dict) or len(png_hashes) != k:
        return False

    img_dir = group_image_dir(run_dir, method, prompt_id)
    for slot in range(k):
        p = img_dir / f"{slot}.png"
        if not p.exists():
            return False
        if sha256_file(p) != png_hashes.get(str(slot)):
            return False
    return True


def record_group_failure(
    run_dir: Path,
    method: str,
    prompt_id: str,
    seeds: List[int],
    exc: BaseException,
    stage: str = "run",
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save isolated retry/failure record with traceback and seed metadata."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    retry_dir = group_log_dir(run_dir, method, prompt_id) / "retries"
    retry_dir.mkdir(parents=True, exist_ok=True)
    record: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "method": method,
        "prompt_id": prompt_id,
        "seeds": [int(s) for s in seeds],
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    if extra:
        record["extra"] = extra
    retry_path = retry_dir / f"failure_{ts}.json"
    atomic_write_json(retry_path, record)

    failures_log = run_dir / "failures.jsonl"
    existing = read_jsonl(failures_log) if failures_log.exists() else []
    existing.append(record)
    atomic_write_jsonl(failures_log, existing)
    return retry_path
