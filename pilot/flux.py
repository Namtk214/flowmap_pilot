"""FLUX.1-dev Flow Map LoRA adapter (wrapping pinned vendor/fmrg) + CPU nonlinear mock adapter."""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pilot.hooks import (
    HookCaptureInfo,
    JointBlock12ImageAttnHook,
    enable_non_reentrant_checkpointing,
)


@dataclass(frozen=True)
class StepSpec:
    step_index: int
    t_cur: float
    t_next_solver: float
    target_of_lookahead: float
    is_correction: bool
    is_tail: bool
    correction_idx: Optional[int] = None

    @property
    def dt(self) -> float:
        return self.t_cur - self.t_next_solver

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "t_cur": float(self.t_cur),
            "t_next_solver": float(self.t_next_solver),
            "target_of_lookahead": float(self.target_of_lookahead),
            "is_correction": self.is_correction,
            "is_tail": self.is_tail,
            "correction_idx": self.correction_idx,
        }


@dataclass
class PromptState:
    prompt: str
    prompt_embeds: torch.Tensor          # [1, L_txt, D_txt]
    pooled_prompt_embeds: torch.Tensor   # [1, D_pool]
    text_ids: torch.Tensor               # [L_txt, 3]


@dataclass
class LookaheadOutput:
    velocity: torch.Tensor               # u(z_t, t_cur, target, c), same shape as z
    zhat: torch.Tensor                   # z_t - t_cur * u
    hidden: Optional[torch.Tensor]       # [B, dH] L2-normalized pooled block-12 image-attn feature
    hook_info: Optional[HookCaptureInfo]


def calculate_flux_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return float(image_seq_len * m + b)


def compute_shifted_timesteps(
    num_steps: int,
    image_seq_len: int,
    scheduler: Optional[Any] = None,
    device: str | torch.device = "cpu",
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> List[float]:
    """Compute exact FLUX FlowMatchEulerDiscreteScheduler timesteps in [1..0].

    Uses the real pipeline scheduler when available (exact upstream parity with
    vendor/fmrg/fluxfm_sampler_reward.py); falls back to the exact closed-form
    exponential time-shift formula when running CPU tests without diffusers.
    """
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    if scheduler is not None:
        cfg = scheduler.config
        mu = calculate_flux_shift(
            image_seq_len=image_seq_len,
            base_seq_len=cfg.get("base_image_seq_len", base_seq_len),
            max_seq_len=cfg.get("max_image_seq_len", max_seq_len),
            base_shift=cfg.get("base_shift", base_shift),
            max_shift=cfg.get("max_shift", max_shift),
        )
        scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)
        ts = (scheduler.timesteps.detach().cpu().float() / 1000.0).tolist()
        ts.append(0.0)
        return [float(x) for x in ts]

    mu = calculate_flux_shift(image_seq_len, base_seq_len, max_seq_len, base_shift, max_shift)
    exp_mu = math.exp(mu)
    ts = []
    for s in sigmas:
        s_f = float(s)
        t_val = exp_mu / (exp_mu + (1.0 / s_f - 1.0)) if s_f < 1.0 else 1.0
        ts.append(float(np.float32(t_val)))
    ts.append(0.0)
    return ts


def build_fmrg_schedule(
    num_steps: int,
    early_stop: int,
    unguided_steps: int,
    sample_mode: str,
    resolution: int,
    vae_scale_factor: int = 8,
    scheduler: Optional[Any] = None,
    device: str | torch.device = "cpu",
) -> List[StepSpec]:
    """Mirror exact transition schedule of vendor/fmrg/fluxfm_sampler_reward.py::sample_reward_guided.

    Verified against pinned commit be485ba40f1d1c163b95ad61112aca6baa13ed22:
      - time_steps = [timesteps / 1000.0, 0.0]
      - if 0 < early_stop < num_steps:
            time_steps = time_steps[:early_stop] + [0.0]; actual_steps = early_stop
      - loop i in 0..actual_steps-1:
            if unguided_steps > 1 and i == actual_steps - 1:
                t_before_last = time_steps[i]; break
            correction step with lookahead target 0.0 (flow_map1/2) or t_cur (flow_matching)
      - if early_stop > 0:
            if unguided_steps > 1:
                dt_ug = t_before_last / unguided_steps
                (unguided_steps - 1) steps of dt_ug, then final jump (dt_ug -> 0.0)
            else:
                final jump (time_steps[actual_steps] -> 0.0)
    For locked pilot config (num_steps=16, early_stop=4, unguided_steps=2, flow_map1, res=512):
      - 3 correction steps (J=3, i=0,1,2) + 2 tail steps = 5 total steps (5 NFE).
    """
    latent_h = 2 * (int(resolution) // (vae_scale_factor * 2))
    latent_w = 2 * (int(resolution) // (vae_scale_factor * 2))
    image_seq_len = (latent_h // 2) * (latent_w // 2)

    time_steps = compute_shifted_timesteps(
        num_steps=num_steps,
        image_seq_len=image_seq_len,
        scheduler=scheduler,
        device=device,
    )

    n_keep_end = early_stop if (early_stop > 0 and early_stop < num_steps) else num_steps
    if n_keep_end < num_steps:
        time_steps = time_steps[:n_keep_end] + [0.0]
        actual_steps = n_keep_end
    else:
        actual_steps = num_steps

    steps: List[StepSpec] = []
    t_before_last: Optional[float] = None
    last_t_next: float = time_steps[0]
    corr_idx = 0

    for i in range(actual_steps):
        t_cur = float(time_steps[i])
        t_next = float(time_steps[i + 1])

        if unguided_steps > 1 and i == actual_steps - 1:
            t_before_last = t_cur
            break

        target = 0.0 if sample_mode in ("flow_map1", "flow_map2") else t_cur
        steps.append(
            StepSpec(
                step_index=len(steps),
                t_cur=t_cur,
                t_next_solver=t_next,
                target_of_lookahead=target,
                is_correction=True,
                is_tail=False,
                correction_idx=corr_idx,
            )
        )
        corr_idx += 1
        last_t_next = t_next

    if early_stop > 0:
        if unguided_steps > 1 and t_before_last is not None:
            t_remain = t_before_last
            dt_ug = t_remain / float(unguided_steps)
            for ug_i in range(unguided_steps - 1):
                t_cur_ug = t_remain - ug_i * dt_ug
                t_next_ug = t_cur_ug - dt_ug
                steps.append(
                    StepSpec(
                        step_index=len(steps),
                        t_cur=float(t_cur_ug),
                        t_next_solver=float(t_next_ug),
                        target_of_lookahead=float(t_next_ug),
                        is_correction=False,
                        is_tail=True,
                        correction_idx=None,
                    )
                )
            final_t = dt_ug
        else:
            final_t = last_t_next

        steps.append(
            StepSpec(
                step_index=len(steps),
                t_cur=float(final_t),
                t_next_solver=0.0,
                target_of_lookahead=0.0,
                is_correction=False,
                is_tail=True,
                correction_idx=None,
            )
        )

    return steps


def _parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_str.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[key]


class BaseFlowMapAdapter:
    """Common interface for real FLUX FlowMap adapter and CPU nonlinear mock adapter."""

    device: torch.device
    dtype: torch.dtype
    resolution: int
    vae_scale_factor: int
    latent_channels: int
    hook_block_idx: int
    transformer: nn.Module

    @property
    def latent_shape_unpacked(self) -> Tuple[int, int, int]:
        h_lat = 2 * (int(self.resolution) // (self.vae_scale_factor * 2))
        w_lat = 2 * (int(self.resolution) // (self.vae_scale_factor * 2))
        return (self.latent_channels, h_lat, w_lat)

    @property
    def expected_num_img_tokens(self) -> int:
        _, h_lat, w_lat = self.latent_shape_unpacked
        return (h_lat // 2) * (w_lat // 2)

    def get_schedule(self, gen_cfg: Dict[str, Any]) -> List[StepSpec]:
        raise NotImplementedError

    def precompute_prompts(self, prompts: List[str]) -> None:
        raise NotImplementedError

    def get_prompt_state(self, prompt: str) -> PromptState:
        raise NotImplementedError

    def set_grad_checkpointing(self, enabled: bool) -> None:
        raise NotImplementedError

    def predict_lookahead_and_hidden(
        self,
        z: torch.Tensor,
        t_cur: float,
        t_next_target: float,
        prompt_state: PromptState,
        guidance_scale: float = 3.5,
        capture_hidden: bool = True,
        require_grad: bool = False,
    ) -> LookaheadOutput:
        raise NotImplementedError

    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Decode unpacked latent [B, C, H_lat, W_lat] -> RGB float tensor [B, 3, H, W] in [0, 1]."""
        raise NotImplementedError


class FluxFlowMapAdapter(BaseFlowMapAdapter):
    """Production adapter wrapping pinned vendor/fmrg FluxFlowMapSampler without modifying upstream."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        prompts_to_precompute: List[str],
        device: str = "cuda",
        vendor_fmrg_dir: Optional[Path] = None,
    ) -> None:
        gen_cfg = cfg["generator"]
        self.device = torch.device(device)
        self.dtype = _parse_dtype(str(gen_cfg["dtype"]))
        self.resolution = int(gen_cfg["resolution"])
        self.hook_block_idx = 12
        self._prompt_states: Dict[str, PromptState] = {}

        repo_root = Path(__file__).resolve().parent.parent
        fmrg_dir = vendor_fmrg_dir or (repo_root / "vendor" / "fmrg")
        if not fmrg_dir.exists():
            raise FileNotFoundError(
                f"Pinned vendor FMRG checkout not found at {fmrg_dir}. "
                "Clone https://github.com/jrrhuang/fmrg.git into vendor/fmrg and checkout fmrg.commit."
            )
        if str(fmrg_dir) not in sys.path:
            sys.path.insert(0, str(fmrg_dir))

        # Apply upstream transformers 5.x compatibility shim before importing sampler/ImageReward.
        import imagereward_compat  # noqa: F401
        from fluxfm_sampler_reward import FluxFlowMapSampler

        if not prompts_to_precompute:
            raise ValueError("FluxFlowMapAdapter requires at least one prompt to precompute embeddings.")

        self.sampler = FluxFlowMapSampler(
            model_id=str(gen_cfg["model"]),
            lora_path=str(gen_cfg["lora"]),
            device=str(self.device),
            dtype=self.dtype,
            prompt=prompts_to_precompute[0],
            additional_prompts=prompts_to_precompute[1:] if len(prompts_to_precompute) > 1 else None,
        )
        self.pipeline = self.sampler.pipeline
        self.transformer = self.pipeline.transformer
        self.vae = self.sampler.vae
        self.vae_scale_factor = int(self.sampler.vae_scale_factor)
        self.latent_channels = int(self.transformer.config.in_channels // 4)

        # Freeze all generator weights strictly.
        self.transformer.eval()
        self.vae.eval()
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for p in self.vae.parameters():
            p.requires_grad_(False)

        # Cache PromptState tensors (single copy on CPU, expanded identically per slot on device).
        for p_text, (embeds_cpu, pooled_cpu) in self.sampler.prompt_cache.items():
            text_ids = torch.zeros(embeds_cpu.shape[1], 3, dtype=self.dtype)
            self._prompt_states[p_text] = PromptState(
                prompt=p_text,
                prompt_embeds=embeds_cpu.detach().cpu(),
                pooled_prompt_embeds=pooled_cpu.detach().cpu(),
                text_ids=text_ids,
            )

    def get_schedule(self, gen_cfg: Dict[str, Any]) -> List[StepSpec]:
        return build_fmrg_schedule(
            num_steps=int(gen_cfg["num_steps"]),
            early_stop=int(gen_cfg["early_stop"]),
            unguided_steps=int(gen_cfg["unguided_steps"]),
            sample_mode=str(gen_cfg["sample_mode"]),
            resolution=self.resolution,
            vae_scale_factor=self.vae_scale_factor,
            scheduler=self.pipeline.scheduler,
            device=self.device,
        )

    def precompute_prompts(self, prompts: List[str]) -> None:
        missing = [p for p in prompts if p not in self._prompt_states]
        if missing:
            raise RuntimeError(
                f"Prompts not precomputed before text encoders were freed: {len(missing)} missing."
            )

    def get_prompt_state(self, prompt: str) -> PromptState:
        if prompt not in self._prompt_states:
            raise KeyError(f"Prompt embeddings not cached for prompt: {prompt[:60]!r}")
        st = self._prompt_states[prompt]
        return PromptState(
            prompt=st.prompt,
            prompt_embeds=st.prompt_embeds.to(device=self.device, dtype=self.dtype),
            pooled_prompt_embeds=st.pooled_prompt_embeds.to(device=self.device, dtype=self.dtype),
            text_ids=st.text_ids.to(device=self.device, dtype=self.dtype),
        )

    def set_grad_checkpointing(self, enabled: bool) -> None:
        if enabled:
            enable_non_reentrant_checkpointing(self.transformer)
        elif hasattr(self.transformer, "disable_gradient_checkpointing"):
            self.transformer.disable_gradient_checkpointing()

    def predict_lookahead_and_hidden(
        self,
        z: torch.Tensor,
        t_cur: float,
        t_next_target: float,
        prompt_state: PromptState,
        guidance_scale: float = 3.5,
        capture_hidden: bool = True,
        require_grad: bool = False,
    ) -> LookaheadOutput:
        batch_size = z.shape[0]
        device = z.device
        h_lat, w_lat = int(z.shape[2]), int(z.shape[3])
        h_img = h_lat * self.vae_scale_factor
        w_img = w_lat * self.vae_scale_factor

        # Broadcast single prompt embedding identically across all slots in this chunk.
        prompt_embeds = prompt_state.prompt_embeds.expand(batch_size, -1, -1)
        pooled_embeds = prompt_state.pooled_prompt_embeds.expand(batch_size, -1)
        text_ids = prompt_state.text_ids

        # Exact upstream packing & image IDs matching FluxFlowMapSampler.predict_vector.
        latent_image_ids = self.pipeline._prepare_latent_image_ids(
            batch_size, h_lat // 2, w_lat // 2, device, z.dtype
        )
        z_packed = self.pipeline._pack_latents(z, batch_size, z.shape[1], h_lat, w_lat)
        if z_packed.shape[1] != self.expected_num_img_tokens:
            raise RuntimeError(
                f"Packed token count {z_packed.shape[1]} != expected {self.expected_num_img_tokens}"
            )

        timestep = torch.tensor([float(t_cur) * 1000.0], device=device, dtype=z.dtype).expand(batch_size)
        timestep2 = torch.tensor([float(t_next_target) * 1000.0], device=device, dtype=z.dtype).expand(batch_size)

        if self.transformer.config.guidance_embeds:
            guidance = torch.full([batch_size], float(guidance_scale), device=device, dtype=torch.float32)
        else:
            guidance = None

        hidden: Optional[torch.Tensor] = None
        hook_info: Optional[HookCaptureInfo] = None

        if capture_hidden:
            with JointBlock12ImageAttnHook(
                self.transformer,
                expected_num_img_tokens=self.expected_num_img_tokens,
                block_idx=self.hook_block_idx,
                require_grad=require_grad,
            ) as hook:
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=z_packed,
                        timestep=torch.stack([timestep / 1000.0, timestep2 / 1000.0], dim=-1),
                        guidance=guidance,
                        pooled_projections=pooled_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
            hidden, hook_info = hook.get_feature()
        else:
            with self.transformer.cache_context("cond"):
                noise_pred = self.transformer(
                    hidden_states=z_packed,
                    timestep=torch.stack([timestep / 1000.0, timestep2 / 1000.0], dim=-1),
                    guidance=guidance,
                    pooled_projections=pooled_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]

        velocity = self.pipeline._unpack_latents(noise_pred, h_img, w_img, self.vae_scale_factor)
        zhat = z - float(t_cur) * velocity
        return LookaheadOutput(velocity=velocity, zhat=zhat, hidden=hidden, hook_info=hook_info)

    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable VAE decode matching FluxFlowMapSampler.decode -> RGB [0, 1]."""
        decoded_m1_1 = self.sampler.decode(z.to(dtype=self.vae.dtype))
        return ((decoded_m1_1.float() + 1.0) / 2.0).clamp(0.0, 1.0)


# =============================================================================
# CPU Nonlinear Mock FLUX FlowMap Backbone (for Gate G0 tests & CPU dry-run)
# =============================================================================


class _MockDualStreamAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.img_q = nn.Linear(dim, dim, bias=False)
        self.img_k = nn.Linear(dim, dim, bias=False)
        self.img_v = nn.Linear(dim, dim, bias=False)
        self.txt_proj = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=True)

    def forward(self, img_tokens: torch.Tensor, txt_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Nonlinear cross-token attention returning (image_stream, text_stream) pre-residual.
        q = self.img_q(img_tokens)
        k = self.img_k(img_tokens)
        v = self.img_v(img_tokens)
        attn_w = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]), dim=-1)
        ctx = self.txt_proj(txt_tokens).mean(dim=1, keepdim=True)
        img_out = self.to_out(attn_w @ v + 0.15 * torch.tanh(ctx))
        txt_out = torch.tanh(self.txt_proj(txt_tokens))
        return img_out, txt_out


class _MockJointBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm1_ctx = nn.LayerNorm(dim)
        self.attn = _MockDualStreamAttn(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = self.norm1(hidden_states + temb.unsqueeze(1))
        t_in = self.norm1_ctx(encoder_hidden_states)
        img_attn, txt_attn = self.attn(h_in, t_in)
        hidden_states = hidden_states + 0.25 * img_attn
        hidden_states = hidden_states + 0.25 * self.ff(hidden_states)
        encoder_hidden_states = encoder_hidden_states + 0.1 * txt_attn
        return encoder_hidden_states, hidden_states


class _MockFluxTransformer(nn.Module):
    """19-block dual-stream mock FLUX transformer supporting real block-12 hook & non-reentrant ckpt."""

    _supports_gradient_checkpointing = True

    def __init__(self, in_channels: int = 16, dim: int = 32, num_layers: int = 19, txt_dim: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels * 4  # packed channels (2x2 patchify)
        self.dim = dim
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

        self.x_embedder = nn.Linear(self.in_channels, dim)
        self.context_embedder = nn.Linear(txt_dim, dim)
        self.time_embedder = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.transformer_blocks = nn.ModuleList([_MockJointBlock(dim) for _ in range(num_layers)])
        self.proj_out = nn.Linear(dim, self.in_channels)

    def enable_gradient_checkpointing(self, gradient_checkpointing_func=None) -> None:
        self.gradient_checkpointing = True
        if gradient_checkpointing_func is not None:
            self._gradient_checkpointing_func = gradient_checkpointing_func
        else:
            self._gradient_checkpointing_func = lambda mod, *args: torch.utils.checkpoint.checkpoint(
                mod.__call__, *args, use_reentrant=False
            )

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        t_cur: torch.Tensor,
        t_next: torch.Tensor,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        h = self.x_embedder(hidden_states)
        c = self.context_embedder(encoder_hidden_states)
        t_in = torch.stack([t_cur, t_next, guidance / 10.0], dim=-1).to(h.dtype)
        temb = self.time_embedder(t_in)
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing and self._gradient_checkpointing_func is not None:
                c, h = self._gradient_checkpointing_func(block, h, c, temb)
            else:
                c, h = block(h, c, temb)
        return self.proj_out(h)


class _MockVAE(nn.Module):
    def __init__(self, latent_channels: int = 16, out_resolution: int = 64) -> None:
        super().__init__()
        self.scaling_factor = 0.3611
        self.shift_factor = 0.1159
        self.out_resolution = out_resolution
        self.conv = nn.Sequential(
            nn.Conv2d(latent_channels, 12, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 3, kernel_size=3, padding=1),
        )

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z_scaled = (z / self.scaling_factor) + self.shift_factor
        x = self.conv(z_scaled)
        if x.shape[-2] != self.out_resolution or x.shape[-1] != self.out_resolution:
            x = F.interpolate(
                x,
                size=(self.out_resolution, self.out_resolution),
                mode="bilinear",
                align_corners=False,
            )
        return torch.tanh(x)  # [-1, 1]


class MockFluxFlowMapAdapter(BaseFlowMapAdapter):
    """Deterministic nonlinear CPU mock FLUX FlowMap adapter for Gate G0 tests and dry-run."""

    def __init__(
        self,
        resolution: int = 64,
        latent_channels: int = 16,
        vae_scale_factor: int = 8,
        hidden_dim: int = 32,
        num_layers: int = 19,
        txt_tokens: int = 11,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        model_seed: int = 20261219,
        schedule_resolution: int = 512,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.resolution = int(resolution)
        self.schedule_resolution = int(schedule_resolution)
        self.vae_scale_factor = int(vae_scale_factor)
        self.latent_channels = int(latent_channels)
        self.hook_block_idx = 12
        self.txt_tokens = int(txt_tokens)
        self.txt_dim = int(hidden_dim)

        gen = torch.Generator(device="cpu").manual_seed(model_seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(model_seed)
            self.transformer = _MockFluxTransformer(
                in_channels=self.latent_channels,
                dim=hidden_dim,
                num_layers=num_layers,
                txt_dim=self.txt_dim,
            ).to(device=self.device, dtype=self.dtype)
            self.vae = _MockVAE(
                latent_channels=self.latent_channels,
                out_resolution=self.resolution,
            ).to(device=self.device, dtype=self.dtype)
        _ = gen

        self.transformer.eval()
        self.vae.eval()
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for p in self.vae.parameters():
            p.requires_grad_(False)

        self._prompt_states: Dict[str, PromptState] = {}

    def get_schedule(self, gen_cfg: Dict[str, Any]) -> List[StepSpec]:
        return build_fmrg_schedule(
            num_steps=int(gen_cfg["num_steps"]),
            early_stop=int(gen_cfg["early_stop"]),
            unguided_steps=int(gen_cfg["unguided_steps"]),
            sample_mode=str(gen_cfg["sample_mode"]),
            resolution=self.schedule_resolution,
            vae_scale_factor=8,
            scheduler=None,
            device=self.device,
        )

    def _encode_prompt(self, prompt: str) -> PromptState:
        seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], 16) & ((1 << 63) - 1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        pe = torch.randn((1, self.txt_tokens, self.txt_dim), generator=g, dtype=torch.float32)
        pooled = pe.mean(dim=1)
        tids = torch.zeros((self.txt_tokens, 3), dtype=torch.float32)
        return PromptState(prompt=prompt, prompt_embeds=pe, pooled_prompt_embeds=pooled, text_ids=tids)

    def precompute_prompts(self, prompts: List[str]) -> None:
        for p in prompts:
            if p not in self._prompt_states:
                self._prompt_states[p] = self._encode_prompt(p)

    def get_prompt_state(self, prompt: str) -> PromptState:
        if prompt not in self._prompt_states:
            self._prompt_states[prompt] = self._encode_prompt(prompt)
        st = self._prompt_states[prompt]
        return PromptState(
            prompt=st.prompt,
            prompt_embeds=st.prompt_embeds.to(device=self.device, dtype=self.dtype),
            pooled_prompt_embeds=st.pooled_prompt_embeds.to(device=self.device, dtype=self.dtype),
            text_ids=st.text_ids.to(device=self.device, dtype=self.dtype),
        )

    def set_grad_checkpointing(self, enabled: bool) -> None:
        if enabled:
            enable_non_reentrant_checkpointing(self.transformer)
        else:
            self.transformer.disable_gradient_checkpointing()

    @staticmethod
    def _pack_latents(z: torch.Tensor) -> torch.Tensor:
        b, c, h, w = z.shape
        z = z.view(b, c, h // 2, 2, w // 2, 2)
        z = z.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
        return z

    @staticmethod
    def _unpack_latents(z_packed: torch.Tensor, c: int, h: int, w: int) -> torch.Tensor:
        b = z_packed.shape[0]
        z = z_packed.view(b, h // 2, w // 2, c, 2, 2)
        z = z.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
        return z

    def predict_lookahead_and_hidden(
        self,
        z: torch.Tensor,
        t_cur: float,
        t_next_target: float,
        prompt_state: PromptState,
        guidance_scale: float = 3.5,
        capture_hidden: bool = True,
        require_grad: bool = False,
    ) -> LookaheadOutput:
        b, c, h_lat, w_lat = z.shape
        z_packed = self._pack_latents(z)
        prompt_embeds = prompt_state.prompt_embeds.expand(b, -1, -1)
        t1 = torch.full((b,), float(t_cur), device=z.device, dtype=z.dtype)
        t2 = torch.full((b,), float(t_next_target), device=z.device, dtype=z.dtype)
        g = torch.full((b,), float(guidance_scale), device=z.device, dtype=z.dtype)

        hidden: Optional[torch.Tensor] = None
        hook_info: Optional[HookCaptureInfo] = None

        if capture_hidden:
            with JointBlock12ImageAttnHook(
                self.transformer,
                expected_num_img_tokens=self.expected_num_img_tokens,
                block_idx=self.hook_block_idx,
                require_grad=require_grad,
            ) as hook:
                noise_pred = self.transformer(z_packed, prompt_embeds, t1, t2, g)
            hidden, hook_info = hook.get_feature()
        else:
            noise_pred = self.transformer(z_packed, prompt_embeds, t1, t2, g)

        velocity = self._unpack_latents(noise_pred, c, h_lat, w_lat)
        zhat = z - float(t_cur) * velocity
        return LookaheadOutput(velocity=velocity, zhat=zhat, hidden=hidden, hook_info=hook_info)

    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        decoded_m1_1 = self.vae.decode(z.to(dtype=self.dtype))
        return ((decoded_m1_1.float() + 1.0) / 2.0).clamp(0.0, 1.0)
