"""Offline candidate selection (winner locking) and sequential frozen evaluator suite."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from pilot.config import canonical_json_bytes, resolve_manifest_path, resolve_run_dir, sha256_hex
from pilot.manifest import load_manifest
from pilot.metrics import select_winner_slot
from pilot.reward import BaseDINOExtractor, BaseRewardScorer, DINOv2Extractor, ImageRewardScorer, pil_to_rgb01_tensor
from pilot.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_parquet,
    group_done_path,
    group_image_dir,
    read_jsonl,
    sha256_file,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _discover_completed_groups(
    run_dir: Path,
    manifest_rows: List[Dict[str, Any]],
    methods: List[str],
    k: int = 8,
) -> List[Tuple[Dict[str, Any], str, Dict[str, Any]]]:
    """Return list of (manifest_row, method, done_data) for groups with valid done.json & k PNGs."""
    found = []
    for row in manifest_rows:
        pid = str(row["prompt_id"])
        for method in methods:
            done_p = group_done_path(run_dir, method, pid)
            if not done_p.exists():
                continue
            try:
                done = json.loads(done_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if done.get("status") != "complete" or int(done.get("k", -1)) != k:
                continue
            img_dir = group_image_dir(run_dir, method, pid)
            ok = True
            for slot in range(k):
                p = img_dir / f"{slot}.png"
                if not p.exists() or sha256_file(p) != done.get("png_sha256", {}).get(str(slot)):
                    ok = False
                    break
            if ok:
                found.append((row, method, done))
    return found


def compute_winner_set_sha256(winner_records: List[Dict[str, Any]]) -> str:
    """Canonical SHA256 locking the full winner set before held-out evaluation."""
    canonical = sorted(
        [
            {
                "prompt_id": str(r["prompt_id"]),
                "method": str(r["method"]),
                "winner_slot": int(r["winner_slot"]),
                "image_reward": round(float(r["image_reward"]), 8),
                "sha256": str(r["sha256"]),
            }
            for r in winner_records
        ],
        key=lambda x: (x["prompt_id"], x["method"]),
    )
    return sha256_hex(canonical_json_bytes(canonical))


def run_select(
    cfg: Dict[str, Any],
    reward_scorer: Optional[BaseRewardScorer] = None,
    device: str = "cuda",
    limit: Optional[int] = None,
    run_dir_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Score all completed final PNGs with ImageReward-v1.0 and lock Bo8 / guided winners.

    CRITICAL PROTOCOL RULE (Section 4 & 8):
      Winners MUST be scored and locked in `winners.jsonl` (with `winner_set_sha256`)
      BEFORE HPSv3 or PickScore are loaded or evaluated.
    """
    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    rows = load_manifest(manifest_path, limit=limit)
    methods = [str(m) for m in cfg["methods"]]
    k = int(cfg["data"]["k"])

    groups = _discover_completed_groups(run_dir, rows, methods, k=k)
    if not groups:
        raise RuntimeError(f"No completed groups found under {run_dir}; run generation first.")

    owns_scorer = reward_scorer is None
    t_load0 = time.perf_counter()
    if reward_scorer is None:
        reward_scorer = ImageRewardScorer(device=device, dtype=torch.float32)
    load_sec = time.perf_counter() - t_load0

    candidate_rows: List[Dict[str, Any]] = []
    winner_drafts: List[Dict[str, Any]] = []
    t_score0 = time.perf_counter()

    try:
        for row, method, done in groups:
            pid = str(row["prompt_id"])
            prompt = str(row["prompt"])
            seeds = [int(s) for s in row["seeds"]]
            img_dir = group_image_dir(run_dir, method, pid)
            png_paths = [img_dir / f"{slot}.png" for slot in range(k)]
            pil_images = [Image.open(p).convert("RGB") for p in png_paths]
            png_shas = [str(done["png_sha256"][str(slot)]) for slot in range(k)]

            scores = reward_scorer.score_pil(pil_images, prompt)
            if len(scores) != k or not all(np.isfinite(s) for s in scores):
                raise RuntimeError(f"Non-finite ImageReward scores for {method}/{pid}: {scores}")

            winner_slot = select_winner_slot(scores)
            winner_drafts.append(
                {
                    "prompt_id": pid,
                    "method": method,
                    "winner_slot": int(winner_slot),
                    "image_reward": float(scores[winner_slot]),
                    "sha256": png_shas[winner_slot],
                }
            )
            for slot in range(k):
                candidate_rows.append(
                    {
                        "prompt_id": pid,
                        "method": method,
                        "slot": int(slot),
                        "seed": int(seeds[slot]),
                        "png_sha": png_shas[slot],
                        "image_reward": float(scores[slot]),
                        "hpsv3": np.nan,
                        "pickscore": np.nan,
                        "clip_cos": np.nan,
                        "winner": bool(slot == winner_slot),
                    }
                )
    finally:
        if owns_scorer:
            del reward_scorer
            _free_gpu()

    score_sec = time.perf_counter() - t_score0
    winner_set_sha = compute_winner_set_sha256(winner_drafts)
    for w in winner_drafts:
        w["winner_set_sha256"] = winner_set_sha

    atomic_write_jsonl(run_dir / "winners.jsonl", winner_drafts)

    cand_df = pd.DataFrame(candidate_rows)
    # Preserve any previously evaluated held-out columns ONLY if the locked winner set & png_shas match.
    cand_path = run_dir / "candidates.parquet"
    if cand_path.exists():
        try:
            old_df = pd.read_parquet(cand_path)
            old_status_p = run_dir / "eval_status.json"
            if old_status_p.exists():
                old_status = json.loads(old_status_p.read_text(encoding="utf-8"))
                if old_status.get("winner_set_sha256") == winner_set_sha:
                    merge_cols = ["prompt_id", "method", "slot", "png_sha"]
                    keep_cols = merge_cols + [c for c in ("hpsv3", "pickscore", "clip_cos") if c in old_df.columns]
                    merged = cand_df.drop(columns=["hpsv3", "pickscore", "clip_cos"]).merge(
                        old_df[keep_cols], on=merge_cols, how="left"
                    )
                    for c in ("hpsv3", "pickscore", "clip_cos"):
                        if c not in merged.columns:
                            merged[c] = np.nan
                    cand_df = merged[
                        [
                            "prompt_id",
                            "method",
                            "slot",
                            "seed",
                            "png_sha",
                            "image_reward",
                            "hpsv3",
                            "pickscore",
                            "clip_cos",
                            "winner",
                        ]
                    ]
        except Exception:
            pass

    atomic_write_parquet(cand_path, cand_df)

    eval_status = {
        "winners_locked": True,
        "winner_set_sha256": winner_set_sha,
        "num_groups": len(winner_drafts),
        "num_candidates": len(cand_df),
        "selection_load_seconds": round(load_sec, 6),
        "selection_score_seconds": round(score_sec, 6),
        "evaluators": {
            "ImageReward-v1.0": {"status": "complete", "n_scored": len(cand_df)},
            "PickScore_v1": {"status": "pending"},
            "CLIP_ViT_L14": {"status": "pending"},
            "HPSv3": {"status": "pending"},
            "DreamSim": {"status": "pending"},
            "LPIPS_Alex": {"status": "pending"},
            "DINOv2_L14": {"status": "pending"},
        },
    }
    atomic_write_json(run_dir / "eval_status.json", eval_status)
    return eval_status


# =============================================================================
# Frozen Offline Evaluator Implementations (Real GPU + CPU Mocks)
# =============================================================================


class PickScoreEvaluator:
    """PickScore_v1 raw scaled image-text logit per (image, prompt) pair (NO group softmax)."""

    def __init__(self, device: str = "cuda", cache_dir: Optional[str] = None) -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device)
        cd = cache_dir or os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", cache_dir=cd)
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1", cache_dir=cd).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def score_batch(self, images: List[Image.Image], prompts: List[str]) -> List[float]:
        scores: List[float] = []
        logit_scale = self.model.logit_scale.exp().float()
        # Group by unique prompt to avoid redundant text encoding while scoring each pair independently.
        for im, pr in zip(images, prompts):
            img_in = self.processor(images=im.convert("RGB"), return_tensors="pt").to(self.device)
            txt_in = self.processor(
                text=pr, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            img_f = self.model.get_image_features(**img_in)
            if not isinstance(img_f, torch.Tensor):
                img_f = getattr(img_f, "image_embeds", getattr(img_f, "pooler_output", img_f))
            txt_f = self.model.get_text_features(**txt_in)
            if not isinstance(txt_f, torch.Tensor):
                txt_f = getattr(txt_f, "text_embeds", getattr(txt_f, "pooler_output", txt_f))
            img_f = F.normalize(img_f.float(), dim=-1, eps=1e-12)
            txt_f = F.normalize(txt_f.float(), dim=-1, eps=1e-12)
            raw_logit = (logit_scale * (img_f @ txt_f.T)).squeeze().item()
            scores.append(float(raw_logit))
        return scores


class CLIPCosineEvaluator:
    """CLIP ViT-L/14 cosine similarity between normalized image and text embeddings."""

    def __init__(self, device: str = "cuda", cache_dir: Optional[str] = None) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(device)
        cd = cache_dir or os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        model_id = "openai/clip-vit-large-patch14"
        self.processor = CLIPProcessor.from_pretrained(model_id, cache_dir=cd)
        self.model = CLIPModel.from_pretrained(model_id, cache_dir=cd).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def score_batch(self, images: List[Image.Image], prompts: List[str]) -> List[float]:
        scores: List[float] = []
        for im, pr in zip(images, prompts):
            img_in = self.processor(images=im.convert("RGB"), return_tensors="pt").to(self.device)
            txt_in = self.processor(
                text=pr, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            img_f = self.model.get_image_features(**img_in)
            if not isinstance(img_f, torch.Tensor):
                img_f = getattr(img_f, "image_embeds", getattr(img_f, "pooler_output", img_f))
            txt_f = self.model.get_text_features(**txt_in)
            if not isinstance(txt_f, torch.Tensor):
                txt_f = getattr(txt_f, "text_embeds", getattr(txt_f, "pooler_output", txt_f))
            img_f = F.normalize(img_f.float(), dim=-1, eps=1e-12)
            txt_f = F.normalize(txt_f.float(), dim=-1, eps=1e-12)
            scores.append(float((img_f @ txt_f.T).squeeze().item()))
        return scores


class HPSv3Evaluator:
    """Frozen HPSv3 evaluator (supports in-process or isolated external Python env per Section 5)."""

    def __init__(self, device: str = "cuda", hpsv3_python: Optional[str] = None) -> None:
        self.device = str(device)
        self.hpsv3_python = hpsv3_python
        self.inferencer = None
        if hpsv3_python is None:
            from hpsv3 import HPSv3RewardInferencer

            self.inferencer = HPSv3RewardInferencer(device=self.device)

    def score_paths(self, image_paths: List[str], prompts: List[str]) -> List[float]:
        if self.hpsv3_python is not None:
            script = (
                "import json, sys\n"
                "from hpsv3 import HPSv3RewardInferencer\n"
                "req = json.loads(sys.stdin.read())\n"
                "inf = HPSv3RewardInferencer(device=req['device'])\n"
                "out = []\n"
                "for p, pr in zip(req['paths'], req['prompts']):\n"
                "    r = inf.reward(image_paths=[p], prompts=[pr])\n"
                "    val = r[0][0].item() if hasattr(r[0][0], 'item') else float(r[0][0])\n"
                "    out.append(float(val))\n"
                "print(json.dumps({'scores': out}))\n"
            )
            payload = json.dumps({"device": self.device, "paths": image_paths, "prompts": prompts})
            proc = subprocess.run(
                [self.hpsv3_python, "-c", script],
                input=payload,
                capture_output=True,
                text=True,
                check=True,
            )
            last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
            return [float(x) for x in json.loads(last_line)["scores"]]

        scores = []
        assert self.inferencer is not None
        for p, pr in zip(image_paths, prompts):
            r = self.inferencer.reward(image_paths=[p], prompts=[pr])
            val = r[0][0].item() if hasattr(r[0][0], "item") else float(r[0][0])
            scores.append(float(val))
        return scores


class DreamSimEvaluator:
    """Official DreamSim distance evaluator, caching embeddings if API supports it."""

    def __init__(self, device: str = "cuda") -> None:
        from dreamsim import dreamsim

        self.device = torch.device(device)
        self.model, self.preprocess = dreamsim(pretrained=True, device=str(self.device))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def pairwise_distances(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        n = len(images)
        tensors = [self.preprocess(im.convert("RGB")).to(self.device) for im in images]
        out: Dict[Tuple[int, int], float] = {}
        if hasattr(self.model, "embed"):
            embs = [F.normalize(self.model.embed(t).float(), dim=-1, eps=1e-12) for t in tensors]
            for i in range(n):
                for j in range(i + 1, n):
                    # Verify against official cosine distance definition used by DreamSim.
                    dist = float((1.0 - (embs[i] * embs[j]).sum(dim=-1)).clamp_min(0.0).item())
                    out[(i, j)] = dist
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    dist = float(self.model(tensors[i], tensors[j]).squeeze().item())
                    out[(i, j)] = dist
        return out


class LPIPSAlexEvaluator:
    """Official LPIPS-Alex distance on RGB scaled to [-1, 1]."""

    def __init__(self, device: str = "cuda") -> None:
        import lpips

        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="alex").eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def pairwise_distances(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        t01 = pil_to_rgb01_tensor(images, device=self.device)
        tm11 = t01 * 2.0 - 1.0  # RGB [-1, 1]
        n = len(images)
        out: Dict[Tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                d = float(self.model(tm11[i : i + 1], tm11[j : j + 1]).squeeze().item())
                out[(i, j)] = d
        return out


class DINODistanceEvaluator:
    """Offline DINOv2-L/14 cosine distance (1 - cos) using the exact same preprocessing as M10."""

    def __init__(self, extractor: BaseDINOExtractor) -> None:
        self.extractor = extractor

    @torch.no_grad()
    def pairwise_distances(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        feats = self.extractor.extract_pil(images, microbatch=len(images)).float().cpu()
        sim = feats @ feats.T
        n = len(images)
        out: Dict[Tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                out[(i, j)] = float(max(0.0, 1.0 - float(sim[i, j].item())))
        return out


# =============================================================================
# Deterministic CPU Mock Offline Evaluators (for dry-run & unit tests)
# =============================================================================


class MockOfflineEvaluatorBundle:
    """Deterministic CPU mock suite for PickScore, CLIP, HPSv3, DreamSim, LPIPS, and DINO."""

    def __init__(self, dino_extractor: BaseDINOExtractor, include_hpsv3: bool = True) -> None:
        self.dino_eval = DINODistanceEvaluator(dino_extractor)
        self.include_hpsv3 = include_hpsv3

    @staticmethod
    def _prompt_proj(tag: str, prompt: str, dim: int = 12) -> np.ndarray:
        seed = int(hashlib.sha256(f"{tag}|{prompt}".encode("utf-8")).hexdigest()[:16], 16) & ((1 << 31) - 1)
        rng = np.random.default_rng(seed)
        v = rng.normal(size=(dim,))
        return v / max(np.linalg.norm(v), 1e-12)

    @staticmethod
    def _img_feat(im: Image.Image) -> np.ndarray:
        arr = np.asarray(im.convert("RGB").resize((16, 16)), dtype=np.float64) / 255.0
        means = arr.mean(axis=(0, 1))
        stds = arr.std(axis=(0, 1))
        q_tl = arr[:8, :8].mean(axis=(0, 1))
        q_br = arr[8:, 8:].mean(axis=(0, 1))
        f = np.concatenate([means, stds, q_tl, q_br])
        return f / max(np.linalg.norm(f), 1e-12)

    def score_pickscore(self, images: List[Image.Image], prompts: List[str]) -> List[float]:
        return [float(20.0 + 5.0 * np.dot(self._img_feat(im), self._prompt_proj("pick", pr))) for im, pr in zip(images, prompts)]

    def score_clip(self, images: List[Image.Image], prompts: List[str]) -> List[float]:
        return [float(0.3 + 0.25 * np.dot(self._img_feat(im), self._prompt_proj("clip", pr))) for im, pr in zip(images, prompts)]

    def score_hpsv3(self, image_paths: List[str], prompts: List[str]) -> List[float]:
        if not self.include_hpsv3:
            raise ImportError("Mock HPSv3 disabled to test pending behavior")
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        return [float(5.0 + 2.0 * np.dot(self._img_feat(im), self._prompt_proj("hpsv3", pr))) for im, pr in zip(imgs, prompts)]

    def pairwise_dreamsim(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        feats = [self._img_feat(im) for im in images]
        out: Dict[Tuple[int, int], float] = {}
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                out[(i, j)] = float(max(0.0, 1.0 - float(np.dot(feats[i], feats[j]))))
        return out

    def pairwise_lpips(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        arrs = [np.asarray(im.convert("RGB").resize((32, 32)), dtype=np.float64) / 127.5 - 1.0 for im in images]
        out: Dict[Tuple[int, int], float] = {}
        for i in range(len(arrs)):
            for j in range(i + 1, len(arrs)):
                out[(i, j)] = float(np.sqrt(np.mean((arrs[i] - arrs[j]) ** 2)) * 0.5)
        return out

    def pairwise_dino(self, images: List[Image.Image]) -> Dict[Tuple[int, int], float]:
        return self.dino_eval.pairwise_distances(images)


def _verify_locked_winners(run_dir: Path) -> Tuple[List[Dict[str, Any]], pd.DataFrame, str]:
    winners_path = run_dir / "winners.jsonl"
    cand_path = run_dir / "candidates.parquet"
    if not winners_path.exists() or not cand_path.exists():
        raise FileNotFoundError(
            f"Locked winners not found under {run_dir}. Run `python -m pilot select --config ...` first."
        )
    winners = read_jsonl(winners_path)
    if not winners:
        raise ValueError("winners.jsonl is empty.")
    recorded_sha = winners[0].get("winner_set_sha256")
    actual_sha = compute_winner_set_sha256(winners)
    if recorded_sha != actual_sha:
        raise ValueError(
            f"Winner lock hash mismatch in winners.jsonl: recorded={recorded_sha}, actual={actual_sha}."
        )

    cand_df = pd.read_parquet(cand_path)
    w_map = {(str(w["prompt_id"]), str(w["method"])): int(w["winner_slot"]) for w in winners}
    for (pid, method), g in cand_df.groupby(["prompt_id", "method"]):
        win_slots = g.loc[g["winner"].astype(bool), "slot"].tolist()
        expected = w_map.get((str(pid), str(method)))
        if expected is None or win_slots != [expected]:
            raise ValueError(
                f"candidates.parquet winner mismatch for ({pid}, {method}): got {win_slots}, locked {expected}"
            )
    return winners, cand_df, actual_sha


def run_evaluate(
    cfg: Dict[str, Any],
    device: str = "cuda",
    resume: bool = True,
    skip_hpsv3: bool = False,
    hpsv3_python: Optional[str] = None,
    run_dir_override: Optional[str | Path] = None,
    mock_bundle: Optional[MockOfflineEvaluatorBundle] = None,
) -> Dict[str, Any]:
    """Run offline held-out and pairwise diversity evaluators sequentially after winners are locked.

    Priority order (Section 4):
      1. PickScore_v1 (all candidates, raw logit)
      2. CLIP ViT-L/14 cosine (all candidates)
      3. HPSv3 (marked `pending` with resume command if unavailable/skipped; NEVER substituted!)
      4. DreamSim pairwise distances (28 pairs per group)
      5. LPIPS-Alex pairwise distances (28 pairs per group)
      6. DINOv2-L/14 cosine distance (28 pairs per group, matching M10 pipeline)
    """
    run_dir = resolve_run_dir(cfg, run_dir_override)
    manifest_path = resolve_manifest_path(cfg, run_dir_override)
    manifest_rows = load_manifest(manifest_path)
    prompt_by_id = {str(r["prompt_id"]): str(r["prompt"]) for r in manifest_rows}
    k = int(cfg["data"]["k"])

    _, cand_df, winner_set_sha = _verify_locked_winners(run_dir)
    status_path = run_dir / "eval_status.json"
    eval_status = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.exists()
        else {"winners_locked": True, "winner_set_sha256": winner_set_sha, "evaluators": {}}
    )
    eval_status["winner_set_sha256"] = winner_set_sha
    evaluators_meta: Dict[str, Any] = eval_status.setdefault("evaluators", {})

    # Prepare candidate image path list.
    cand_df = cand_df.sort_values(["prompt_id", "method", "slot"]).reset_index(drop=True)
    img_paths = [
        str(group_image_dir(run_dir, str(row.method), str(row.prompt_id)) / f"{int(row.slot)}.png")
        for row in cand_df.itertuples(index=False)
    ]
    prompts = [prompt_by_id[str(row.prompt_id)] for row in cand_df.itertuples(index=False)]

    def _run_candidate_metric(
        col: str,
        label: str,
        scorer_fn: Callable[[List[str], List[str]], List[float]],
        allow_pending: bool = False,
    ) -> None:
        if resume and col in cand_df.columns and cand_df[col].notna().all():
            evaluators_meta[label] = {"status": "complete", "resumed": True, "n_scored": int(len(cand_df))}
            return
        t0 = time.perf_counter()
        try:
            missing_mask = ~cand_df[col].notna() if (resume and col in cand_df.columns) else np.ones(len(cand_df), dtype=bool)
            idxs = np.where(missing_mask)[0].tolist()
            sub_paths = [img_paths[i] for i in idxs]
            sub_prompts = [prompts[i] for i in idxs]
            vals = scorer_fn(sub_paths, sub_prompts)
            if len(vals) != len(idxs):
                raise RuntimeError(f"{label} returned {len(vals)} scores for {len(idxs)} images.")
            for i_row, v in zip(idxs, vals):
                cand_df.loc[i_row, col] = float(v)
            atomic_write_parquet(run_dir / "candidates.parquet", cand_df)
            evaluators_meta[label] = {
                "status": "complete",
                "n_scored": int(cand_df[col].notna().sum()),
                "seconds": round(time.perf_counter() - t0, 4),
            }
        except Exception as exc:
            if not allow_pending:
                raise
            evaluators_meta[label] = {
                "status": "pending",
                "reason": f"{type(exc).__name__}: {exc}",
                "resume_command": "python -m pilot evaluate --config configs/pilot.yaml --resume",
            }
        finally:
            _free_gpu()

    # 1. PickScore_v1 (prioritized over HPSv3)
    def _score_pickscore(paths: List[str], prs: List[str]) -> List[float]:
        imgs = [Image.open(p).convert("RGB") for p in paths]
        if mock_bundle is not None:
            return mock_bundle.score_pickscore(imgs, prs)
        ev = PickScoreEvaluator(device=device)
        try:
            return ev.score_batch(imgs, prs)
        finally:
            del ev
            _free_gpu()

    _run_candidate_metric("pickscore", "PickScore_v1", _score_pickscore, allow_pending=False)

    # 2. CLIP ViT-L/14 cosine
    def _score_clip(paths: List[str], prs: List[str]) -> List[float]:
        imgs = [Image.open(p).convert("RGB") for p in paths]
        if mock_bundle is not None:
            return mock_bundle.score_clip(imgs, prs)
        ev = CLIPCosineEvaluator(device=device)
        try:
            return ev.score_batch(imgs, prs)
        finally:
            del ev
            _free_gpu()

    _run_candidate_metric("clip_cos", "CLIP_ViT_L14", _score_clip, allow_pending=False)

    # 3. HPSv3 (mark pending cleanly if unavailable or skipped; NEVER substitute guidance reward)
    if skip_hpsv3:
        if not (resume and cand_df["hpsv3"].notna().all()):
            evaluators_meta["HPSv3"] = {
                "status": "pending",
                "reason": "Skipped by --skip-hpsv3 flag; prioritized PickScore_v1.",
                "resume_command": "python -m pilot evaluate --config configs/pilot.yaml --resume",
            }
    else:
        def _score_hpsv3(paths: List[str], prs: List[str]) -> List[float]:
            if mock_bundle is not None:
                return mock_bundle.score_hpsv3(paths, prs)
            ev = HPSv3Evaluator(device=device, hpsv3_python=hpsv3_python)
            try:
                return ev.score_paths(paths, prs)
            finally:
                del ev
                _free_gpu()

        _run_candidate_metric("hpsv3", "HPSv3", _score_hpsv3, allow_pending=True)

    # Pairwise diversity metrics: initialize or load existing pairs.parquet
    pairs_path = run_dir / "pairs.parquet"
    group_keys = sorted(
        {(str(r.prompt_id), str(r.method)) for r in cand_df.itertuples(index=False)}
    )
    pair_skeleton = []
    for pid, method in group_keys:
        for i in range(k):
            for j in range(i + 1, k):
                pair_skeleton.append({"prompt_id": pid, "method": method, "i": i, "j": j})
    pairs_df = pd.DataFrame(pair_skeleton)
    for col in ("dreamsim", "lpips", "dino_dist"):
        pairs_df[col] = np.nan

    if resume and pairs_path.exists():
        try:
            old_pairs = pd.read_parquet(pairs_path)
            merge_cols = ["prompt_id", "method", "i", "j"]
            keep = merge_cols + [c for c in ("dreamsim", "lpips", "dino_dist") if c in old_pairs.columns]
            pairs_df = pairs_df[merge_cols].merge(old_pairs[keep], on=merge_cols, how="left")
            for col in ("dreamsim", "lpips", "dino_dist"):
                if col not in pairs_df.columns:
                    pairs_df[col] = np.nan
        except Exception:
            pass

    def _run_pair_metric(
        col: str,
        label: str,
        factory: Callable[[], Callable[[List[Image.Image]], Dict[Tuple[int, int], float]]],
    ) -> None:
        if resume and pairs_df[col].notna().all():
            evaluators_meta[label] = {"status": "complete", "resumed": True, "n_pairs": int(len(pairs_df))}
            return
        t0 = time.perf_counter()
        pair_fn = factory()
        try:
            for pid, method in group_keys:
                mask = (pairs_df["prompt_id"] == pid) & (pairs_df["method"] == method)
                if resume and pairs_df.loc[mask, col].notna().all():
                    continue
                img_dir = group_image_dir(run_dir, method, pid)
                imgs = [Image.open(img_dir / f"{slot}.png").convert("RGB") for slot in range(k)]
                dmap = pair_fn(imgs)
                for idx_row in pairs_df.index[mask]:
                    ii = int(pairs_df.at[idx_row, "i"])
                    jj = int(pairs_df.at[idx_row, "j"])
                    pairs_df.at[idx_row, col] = float(dmap[(ii, jj)])
            atomic_write_parquet(pairs_path, pairs_df)
            evaluators_meta[label] = {
                "status": "complete",
                "n_pairs": int(pairs_df[col].notna().sum()),
                "seconds": round(time.perf_counter() - t0, 4),
            }
        finally:
            del pair_fn
            _free_gpu()

    # 4. DreamSim
    def _make_dreamsim():
        if mock_bundle is not None:
            return mock_bundle.pairwise_dreamsim
        ev = DreamSimEvaluator(device=device)
        return ev.pairwise_distances

    _run_pair_metric("dreamsim", "DreamSim", _make_dreamsim)

    # 5. LPIPS-Alex
    def _make_lpips():
        if mock_bundle is not None:
            return mock_bundle.pairwise_lpips
        ev = LPIPSAlexEvaluator(device=device)
        return ev.pairwise_distances

    _run_pair_metric("lpips", "LPIPS_Alex", _make_lpips)

    # 6. DINOv2-L/14 cosine distance (exact same preprocessing as M10)
    def _make_dino():
        if mock_bundle is not None:
            return mock_bundle.pairwise_dino
        extractor = DINOv2Extractor(
            model_name=str(cfg["loss"]["dino"]),
            crop_size=int(cfg["loss"]["dino_crop"]),
            device=device,
        )
        ev = DINODistanceEvaluator(extractor)
        return ev.pairwise_distances

    _run_pair_metric("dino_dist", "DINOv2_L14", _make_dino)

    atomic_write_parquet(run_dir / "candidates.parquet", cand_df)
    atomic_write_parquet(pairs_path, pairs_df)
    atomic_write_json(status_path, eval_status)
    return eval_status
