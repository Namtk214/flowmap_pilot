#!/usr/bin/env python3
"""Push ONLY M0 (Best-of-N) images + rewards/scores/metadata to a HuggingFace dataset repo,
and optionally delete local M0 PNGs after verifying the upload.

Reads HuggingFace token from `HF_TOKEN` env var (never hardcoded or printed).

Examples:
  HF_TOKEN=... python scripts/push_bon_to_hf.py push \
    --run-dir runs/fmrg20_m0_m10_norm \
    --repo Namthukhoa214/Test-time-scaling \
    --path-in-repo fmrg20_m0_bon \
    --delete-local-images

  HF_TOKEN=... python scripts/push_bon_to_hf.py pull \
    --run-dir runs/fmrg20_m0_m10_norm \
    --repo Namthukhoa214/Test-time-scaling \
    --path-in-repo fmrg20_m0_bon
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from huggingface_hub import HfApi, snapshot_download


def _get_token(arg_token: Optional[str]) -> str:
    tok = (arg_token or os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HuggingFace token. Set HF_TOKEN environment variable or pass --token.")
    return tok


def _collect_local_method_pngs(
    run_dir: Path,
    method: str = "M0",
    target_n: Optional[int] = None,
    ext_prefix: str = "bon",
) -> List[tuple[str, int, Path]]:
    """Return list of (prompt_id, slot, path) for all local PNGs of `method` (base + optional ext<N>)."""
    found: Dict[tuple[str, int], Path] = {}
    base_dir = run_dir / "images" / method
    if base_dir.exists():
        for pid_dir in sorted(base_dir.iterdir()):
            if not pid_dir.is_dir():
                continue
            for p in sorted(pid_dir.glob("*.png")):
                if p.stem.isdigit():
                    found[(pid_dir.name, int(p.stem))] = p

    bon_dirs: List[Path] = []
    if target_n is not None:
        for pref in (ext_prefix, "bon", "rgbon"):
            cand = run_dir / f"{pref}{target_n}" / "images" / method
            if cand.exists() and cand not in bon_dirs:
                bon_dirs.append(cand)
    else:
        for pat in (f"{ext_prefix}*", "bon*", "rgbon*"):
            for bd in sorted(run_dir.glob(pat)):
                cand = bd / "images" / method
                if cand.exists() and cand not in bon_dirs:
                    bon_dirs.append(cand)

    for bdir in bon_dirs:
        for pid_dir in sorted(bdir.iterdir()):
            if not pid_dir.is_dir():
                continue
            for p in sorted(pid_dir.glob("*.png")):
                if p.stem.isdigit():
                    found[(pid_dir.name, int(p.stem))] = p

    return [(pid, slot, path) for (pid, slot), path in sorted(found.items())]


def cmd_push(args: argparse.Namespace) -> Dict[str, Any]:
    token = _get_token(args.token)
    run_dir = Path(args.run_dir).resolve()
    repo_id = str(args.repo)
    path_in_repo = str(args.path_in_repo).strip("/")
    target_n = int(args.target_n) if args.target_n is not None else None

    method = str(getattr(args, "method", "M0")).upper()
    m_low = method.lower()
    ext_prefix = "rgbon" if method == "M1" else "bon"
    png_items = _collect_local_method_pngs(run_dir, method=method, target_n=target_n, ext_prefix=ext_prefix)
    if not png_items:
        raise RuntimeError(f"No {method} PNG images found under {run_dir}")

    manifest_path = run_dir / "manifest.jsonl"
    prompt_map: Dict[str, str] = {}
    if manifest_path.exists():
        for ln in manifest_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                prompt_map[str(r["prompt_id"])] = str(r["prompt"])

    # Determine which candidates table to export (prefer merged_<m>_<N>.parquet if present)
    bon_dir = (run_dir / f"{ext_prefix}{target_n}") if target_n is not None else None
    if bon_dir is None or not bon_dir.exists():
        bon_cands = sorted(run_dir.glob(f"{ext_prefix}*"))
        bon_dir = bon_cands[-1] if bon_cands else None

    merged_cand_path: Optional[Path] = None
    if bon_dir is not None:
        m_files = sorted(bon_dir.glob(f"merged_{m_low}_*.parquet")) + sorted(bon_dir.glob(f"candidates_{m_low}_*.parquet"))
        if m_files:
            merged_cand_path = m_files[-1]

    if merged_cand_path is not None and merged_cand_path.exists():
        cand_m0 = pd.read_parquet(merged_cand_path)
    elif (run_dir / "candidates.parquet").exists():
        cdf = pd.read_parquet(run_dir / "candidates.parquet")
        cand_m0 = cdf[cdf["method"] == method].copy()
    else:
        cand_m0 = pd.DataFrame()

    if not cand_m0.empty:
        cand_m0["prompt"] = cand_m0["prompt_id"].map(prompt_map)
        cand_m0["image_relpath"] = [
            f"images/{pid}/{int(slot)}.png" for pid, slot in zip(cand_m0["prompt_id"], cand_m0["slot"])
        ]
        cand_m0 = cand_m0.sort_values(["prompt_id", "slot"]).reset_index(drop=True)

    with tempfile.TemporaryDirectory(prefix="hf_bon_stage_") as td:
        stage = Path(td)
        img_stage = stage / "images"
        meta_stage = stage / "metadata"
        img_stage.mkdir(parents=True, exist_ok=True)
        meta_stage.mkdir(parents=True, exist_ok=True)

        # Stage ONLY M0 PNGs (via hardlink if same filesystem, else copy)
        expected_relpaths: List[str] = []
        for pid, slot, src_p in png_items:
            dst_p = img_stage / pid / f"{slot}.png"
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src_p, dst_p)
            except OSError:
                shutil.copy2(src_p, dst_p)
            expected_relpaths.append(f"{path_in_repo}/images/{pid}/{slot}.png")

        # Stage metadata (strictly selected method)
        if manifest_path.exists():
            shutil.copy2(manifest_path, meta_stage / "manifest.jsonl")
        if not cand_m0.empty:
            cand_m0.to_parquet(meta_stage / f"candidates_{m_low}.parquet", index=False)
            cand_m0.to_csv(meta_stage / f"candidates_{m_low}.csv", index=False)

        pairs_path = run_dir / "pairs.parquet"
        if pairs_path.exists():
            pdf = pd.read_parquet(pairs_path)
            pdf_m0 = pdf[pdf["method"] == method].copy()
            if not pdf_m0.empty:
                pdf_m0.to_parquet(meta_stage / f"pairs_{m_low}.parquet", index=False)

        winners_path = run_dir / "winners.jsonl"
        if winners_path.exists():
            w_m0 = [
                ln
                for ln in winners_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("method") == method
            ]
            if w_m0:
                (meta_stage / f"winners_{m_low}.jsonl").write_text("\n".join(w_m0) + "\n", encoding="utf-8")

        costs_path = run_dir / "reports" / "costs.csv"
        if costs_path.exists():
            shutil.copy2(costs_path, meta_stage / "costs.csv")

        if bon_dir is not None:
            for extra in sorted(bon_dir.glob("unique_pairs_*.parquet")):
                shutil.copy2(extra, meta_stage / extra.name)
            bon_rep = bon_dir / "reports"
            if bon_rep.exists():
                shutil.copytree(bon_rep, meta_stage / f"{ext_prefix}_reports")

        max_slot = max(slot for _, slot, _ in png_items)
        n_prompts = len({pid for pid, _, _ in png_items})
        method_desc = (
            "unguided 5-NFE FLUX.1-dev + FlowMap LoRA, `CFG=3.5`"
            if method == "M0"
            else "reward-guided FMRG-J (ImageReward-v1.0, 1 VJP/particle/step, no diversity term) on FLUX.1-dev + FlowMap LoRA"
        )
        readme = (
            f"# Best-of-N (`{method}`) — `{path_in_repo}`\n\n"
            f"- **Prompts**: `{n_prompts}`\n"
            f"- **Images uploaded**: `{len(png_items)}` PNGs (`slot 0..{max_slot}`, `512x512`)\n"
            f"- **Method**: `{method}` only ({method_desc})\n"
            f"- **Scores included**: `metadata/candidates_{m_low}.parquet` & `metadata/candidates_{m_low}.csv` "
            f"(`image_reward`, `hpsv3`, `pickscore`, `clip_cos`), `metadata/manifest.jsonl`, `metadata/costs.csv`.\n"
        )
        (stage / "README.md").write_text(readme, encoding="utf-8")

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        commit_info = api.upload_folder(
            folder_path=str(stage),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {method} Best-of-N ({len(png_items)} PNGs, slots 0..{max_slot}) + rewards & metadata",
        )

        # Verify uploaded PNGs exist on HF before any local deletion
        remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
        missing_remote = [rp for rp in expected_relpaths if rp not in remote_files]
        if missing_remote:
            raise RuntimeError(
                f"Upload verification failed: {len(missing_remote)} files missing on HF (e.g. {missing_remote[0]}). "
                "Local files were NOT deleted."
            )

    deleted_files = 0
    freed_bytes = 0
    if args.delete_local_images:
        for _, _, src_p in png_items:
            if src_p.exists():
                freed_bytes += src_p.stat().st_size
                src_p.unlink()
                deleted_files += 1
        # Also optionally clean extra duplicate M0 directories specified via --also-delete-dir
        for extra_dir_str in args.also_delete_dir or []:
            ed = Path(extra_dir_str).resolve()
            if ed.exists() and ed.is_dir():
                for p in ed.rglob("*.png"):
                    freed_bytes += p.stat().st_size
                    p.unlink()
                    deleted_files += 1

    result = {
        "status": "ok",
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "uploaded_pngs": len(png_items),
        "n_prompts": n_prompts,
        "max_slot": max_slot,
        "commit_url": getattr(commit_info, "commit_url", str(commit_info)),
        "deleted_local_pngs": deleted_files,
        "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
    }
    print(json.dumps(result, indent=2))
    return result


def cmd_pull(args: argparse.Namespace) -> Dict[str, Any]:
    token = _get_token(args.token)
    run_dir = Path(args.run_dir).resolve()
    repo_id = str(args.repo)
    path_in_repo = str(args.path_in_repo).strip("/")
    method = str(getattr(args, "method", "M0")).upper()
    ext_prefix = "rgbon" if method == "M1" else "bon"
    base_k = int(args.base_k)
    target_n = int(args.target_n)

    with tempfile.TemporaryDirectory(prefix="hf_bon_pull_") as td:
        snap = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                token=token,
                allow_patterns=[f"{path_in_repo}/images/*/*.png"],
                local_dir=td,
            )
        )
        src_imgs = snap / path_in_repo / "images"
        restored = 0
        if src_imgs.exists():
            for pid_dir in sorted(src_imgs.iterdir()):
                if not pid_dir.is_dir():
                    continue
                for p in sorted(pid_dir.glob("*.png")):
                    if not p.stem.isdigit():
                        continue
                    slot = int(p.stem)
                    if method == "M0" and slot < base_k:
                        dst = run_dir / "images" / method / pid_dir.name / p.name
                    else:
                        dst = run_dir / f"{ext_prefix}{target_n}" / "images" / method / pid_dir.name / p.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
                    restored += 1

    result = {"status": "ok", "restored_pngs": restored, "run_dir": str(run_dir)}
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Push/pull M0 Best-of-N images & rewards to/from HuggingFace Dataset.")
    sub = p.add_subparsers(dest="command", required=True)

    sp_push = sub.add_parser("push")
    sp_push.add_argument("--run-dir", default="runs/fmrg20_m0_m10_norm")
    sp_push.add_argument("--method", default="M0", choices=["M0", "M1"])
    sp_push.add_argument("--repo", default="Namthukhoa214/Test-time-scaling")
    sp_push.add_argument("--path-in-repo", default="fmrg20_m0_bon")
    sp_push.add_argument("--target-n", type=int, default=None)
    sp_push.add_argument("--token", default=None)
    sp_push.add_argument("--delete-local-images", action="store_true")
    sp_push.add_argument("--also-delete-dir", action="append", default=[])
    sp_push.set_defaults(func=cmd_push)

    sp_pull = sub.add_parser("pull")
    sp_pull.add_argument("--run-dir", default="runs/fmrg20_m0_m10_norm")
    sp_pull.add_argument("--method", default="M0", choices=["M0", "M1"])
    sp_pull.add_argument("--repo", default="Namthukhoa214/Test-time-scaling")
    sp_pull.add_argument("--path-in-repo", default="fmrg20_m0_bon")
    sp_pull.add_argument("--base-k", type=int, default=8)
    sp_pull.add_argument("--target-n", type=int, default=40)
    sp_pull.add_argument("--token", default=None)
    sp_pull.set_defaults(func=cmd_pull)

    args = p.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
