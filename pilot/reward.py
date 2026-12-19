"""ImageReward-v1.0 differentiable/offline scorer, DINOv2-L/14 feature extractor, and CPU mocks."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_imagereward_tensor(image_01: torch.Tensor, image_size: int = 224) -> torch.Tensor:
    """Differentiable ImageReward/CLIP preprocessing from RGB float tensor [B, 3, H, W] in [0, 1].

    Mirrors Resize(224, BICUBIC, antialias=True) -> CenterCrop(224) -> CLIP Normalize
    without PIL or torch.no_grad so gradients flow cleanly back to decoded latents.
    """
    if image_01.ndim != 4 or image_01.shape[1] != 3:
        raise ValueError(f"Expected [B, 3, H, W] tensor, got {tuple(image_01.shape)}")
    x = image_01.float()
    _, _, h, w = x.shape
    if h != image_size or w != image_size:
        if h <= w:
            new_h = image_size
            new_w = max(image_size, int(round(image_size * w / h)))
        else:
            new_w = image_size
            new_h = max(image_size, int(round(image_size * h / w)))
        x = F.interpolate(x, size=(new_h, new_w), mode="bicubic", align_corners=False, antialias=True)
        top = (new_h - image_size) // 2
        left = (new_w - image_size) // 2
        x = x[:, :, top : top + image_size, left : left + image_size]

    mean = x.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def preprocess_dino_tensor(image_01: torch.Tensor, image_size: int = 224) -> torch.Tensor:
    """Square bicubic antialias resize to 224x224 + ImageNet normalization on RGB [0, 1]."""
    if image_01.ndim != 4 or image_01.shape[1] != 3:
        raise ValueError(f"Expected [B, 3, H, W] tensor, got {tuple(image_01.shape)}")
    x = image_01.float()
    if x.shape[-2] != image_size or x.shape[-1] != image_size:
        x = F.interpolate(
            x, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True
        )
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def pil_to_rgb01_tensor(images: List[Image.Image], device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert a list of RGB PIL images to float32 [B, 3, H, W] in [0, 1]."""
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images]
    stacked = np.stack(arrs, axis=0)  # [B, H, W, 3]
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous().to(device=device)


class BaseRewardScorer:
    """Interface for single-reward ImageReward scoring (higher = better)."""

    name: str

    def score_tensor(self, image_01: torch.Tensor, prompt: str) -> torch.Tensor:
        """Return differentiable standardized reward vector of shape [B] (higher = better)."""
        raise NotImplementedError

    @torch.no_grad()
    def score_pil(self, images: List[Image.Image], prompt: str) -> List[float]:
        raise NotImplementedError


class ImageRewardScorer(BaseRewardScorer):
    """Frozen ImageReward-v1.0 scorer matching vendor/fmrg ImageRewardReward, returning raw standardized r [B]."""

    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        cache_dir: Optional[str] = None,
        vendor_fmrg_dir: Optional[Path] = None,
    ) -> None:
        self.name = "ImageReward-v1.0"
        self.device = torch.device(device)
        self.dtype = dtype
        self.cache_dir = cache_dir or os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

        repo_root = Path(__file__).resolve().parent.parent
        fmrg_dir = vendor_fmrg_dir or (repo_root / "vendor" / "fmrg")
        if fmrg_dir.exists() and str(fmrg_dir) not in sys.path:
            sys.path.insert(0, str(fmrg_dir))
        try:
            import imagereward_compat  # noqa: F401
        except Exception:
            pass

        import ImageReward as RM

        self.model = RM.load("ImageReward-v1.0", download_root=self.cache_dir)
        self.model = self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def score_tensor(self, image_01: torch.Tensor, prompt: str) -> torch.Tensor:
        """Compute standardized ImageReward vector [B] (higher = better) with gradients preserved.

        Repeats `prompt` B times so multi-image chunks work identically to single-image calls.
        Matches vendor/fmrg ImageRewardReward.forward before `(2 - rewards).mean()`.
        """
        bsz = int(image_01.shape[0])
        img_pre = preprocess_imagereward_tensor(image_01, image_size=224).to(
            device=self.device, dtype=self.dtype
        )
        text_input = self.model.blip.tokenizer(
            [prompt] * bsz,
            padding="max_length",
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(self.device)
        image_embeds = self.model.blip.visual_encoder(img_pre)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
        text_output = self.model.blip.text_encoder(
            text_input.input_ids,
            attention_mask=text_input.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        txt_features = text_output.last_hidden_state[:, 0, :].to(device=self.device, dtype=self.dtype)
        rewards = self.model.mlp(txt_features)
        rewards = (rewards - self.model.mean) / self.model.std
        return rewards.reshape(bsz).float()

    @torch.no_grad()
    def score_pil(self, images: List[Image.Image], prompt: str) -> List[float]:
        """Score final PNGs via official ImageReward API (matches offline scorer)."""
        scores = []
        for im in images:
            scores.append(float(self.model.score(prompt, im.convert("RGB"))))
        return scores

    @torch.no_grad()
    def verify_sign_alignment(self, images: List[Image.Image], prompt: str) -> dict:
        """Compare differentiable tensor path vs official PIL scorer and verify sign alignment."""
        t_img = pil_to_rgb01_tensor(images, device=self.device)
        tensor_scores = self.score_tensor(t_img, prompt).detach().cpu().tolist()
        pil_scores = self.score_pil(images, prompt)
        diffs = [abs(a - b) for a, b in zip(tensor_scores, pil_scores)]
        order_inverted = False
        if len(tensor_scores) >= 2 and (max(pil_scores) - min(pil_scores)) > 1e-6:
            from scipy.stats import spearmanr

            rho = float(spearmanr(tensor_scores, pil_scores).statistic)
            if np.isfinite(rho) and rho < 0.0:
                order_inverted = True
        return {
            "tensor_scores": tensor_scores,
            "pil_scores": pil_scores,
            "max_abs_diff": max(diffs) if diffs else 0.0,
            "order_inverted": order_inverted,
        }


class BaseDINOExtractor:
    """Interface for frozen DINOv2-L/14 CLS normalized feature extraction."""

    name: str
    crop_size: int

    @torch.no_grad()
    def extract_tensor(self, image_01: torch.Tensor, microbatch: int = 8) -> torch.Tensor:
        """Return detached L2-normalized FP32 CLS features [B, dD] from RGB [0, 1] tensor."""
        raise NotImplementedError

    @torch.no_grad()
    def extract_pil(self, images: List[Image.Image], microbatch: int = 8) -> torch.Tensor:
        raise NotImplementedError


class DINOv2Extractor(BaseDINOExtractor):
    """Frozen eval DINOv2-L/14 CLS post-LayerNorm L2-normalized extractor."""

    def __init__(
        self,
        model_name: str = "dinov2_vitl14",
        crop_size: int = 224,
        device: str = "cuda",
    ) -> None:
        self.name = model_name
        self.crop_size = int(crop_size)
        self.device = torch.device(device)
        self.backend = "torch_hub"
        try:
            self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        except Exception:
            import timm

            self.backend = "timm"
            timm_map = {
                "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
                "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
            }
            self.model = timm.create_model(
                timm_map.get(model_name, model_name),
                pretrained=True,
                num_classes=0,
            )
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_tensor(self, image_01: torch.Tensor, microbatch: int = 8) -> torch.Tensor:
        bsz = int(image_01.shape[0])
        mb = max(1, min(int(microbatch), bsz))
        feats: List[torch.Tensor] = []
        for s in range(0, bsz, mb):
            chunk = preprocess_dino_tensor(image_01[s : s + mb], image_size=self.crop_size).to(
                device=self.device, dtype=torch.float32
            )
            if hasattr(self.model, "forward_features") and self.backend == "torch_hub":
                out = self.model.forward_features(chunk)
                cls = out["x_norm_clstoken"] if isinstance(out, dict) and "x_norm_clstoken" in out else self.model(chunk)
            else:
                cls = self.model(chunk)
            cls = F.normalize(cls.float(), dim=-1, eps=1e-12)
            feats.append(cls.detach())
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def extract_pil(self, images: List[Image.Image], microbatch: int = 8) -> torch.Tensor:
        t_img = pil_to_rgb01_tensor(images, device=self.device)
        return self.extract_tensor(t_img, microbatch=microbatch)


# =============================================================================
# Deterministic CPU Mocks for Gate G0 Tests & Dry-Run
# =============================================================================


class MockImageRewardScorer(BaseRewardScorer):
    """Deterministic differentiable nonlinear mock ImageReward scorer for CPU tests/dry-run."""

    def __init__(self, device: str = "cpu", seed: int = 20261219) -> None:
        self.name = "MockImageReward-v1.0"
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 101)
            self.net = nn.Sequential(
                nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
                nn.Linear(16 * 4, 24),
                nn.Tanh(),
            ).to(self.device)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def _prompt_vec(self, prompt: str) -> torch.Tensor:
        seed = int(hashlib.sha256(f"reward|{prompt}".encode("utf-8")).hexdigest()[:16], 16) & ((1 << 63) - 1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn((24,), generator=g, dtype=torch.float32)
        return F.normalize(v, dim=0, eps=1e-12).to(self.device)

    def score_tensor(self, image_01: torch.Tensor, prompt: str) -> torch.Tensor:
        # Use smaller resize (32x32) for fast CPU tests while keeping exact differentiable CLIP-norm math.
        x = image_01.float()
        if x.shape[-2] != 32 or x.shape[-1] != 32:
            x = F.interpolate(x, size=(32, 32), mode="bicubic", align_corners=False, antialias=True)
        mean = x.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(CLIP_STD).view(1, 3, 1, 1)
        x = (x - mean) / std
        feat = self.net(x)
        pv = self._prompt_vec(prompt)
        # High-frequency bounded nonlinearity keeps mock scores in realistic ImageReward range (~[-3, +3])
        # while giving realistic Jacobian RMS so step_size=1.0 noticeably updates z and exercises M7 diversity.
        high_freq = torch.sin(80.0 * feat)
        raw = (high_freq @ pv) * 2.0
        return raw.reshape(image_01.shape[0])

    @torch.no_grad()
    def score_pil(self, images: List[Image.Image], prompt: str) -> List[float]:
        t = pil_to_rgb01_tensor(images, device=self.device)
        return [float(v) for v in self.score_tensor(t, prompt).detach().cpu().tolist()]


class MockDINOv2Extractor(BaseDINOExtractor):
    """Deterministic frozen mock DINOv2-L/14 CLS feature extractor for CPU tests/dry-run."""

    def __init__(self, feature_dim: int = 64, crop_size: int = 32, device: str = "cpu", seed: int = 20261219) -> None:
        self.name = "MockDINOv2-L14"
        self.crop_size = int(crop_size)
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 202)
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
                nn.Linear(32 * 4, feature_dim),
                nn.LayerNorm(feature_dim),
            ).to(self.device)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_tensor(self, image_01: torch.Tensor, microbatch: int = 8) -> torch.Tensor:
        bsz = int(image_01.shape[0])
        mb = max(1, min(int(microbatch), bsz))
        out = []
        for s in range(0, bsz, mb):
            x = preprocess_dino_tensor(image_01[s : s + mb], image_size=self.crop_size).to(
                device=self.device, dtype=torch.float32
            )
            cls = F.normalize(self.net(x).float(), dim=-1, eps=1e-12)
            out.append(cls.detach())
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def extract_pil(self, images: List[Image.Image], microbatch: int = 8) -> torch.Tensor:
        t = pil_to_rgb01_tensor(images, device=self.device)
        return self.extract_tensor(t, microbatch=microbatch)
