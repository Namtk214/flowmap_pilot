"""Joint block 12 image-stream attention hook and non-reentrant checkpointing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


@dataclass
class HookCaptureInfo:
    resolved_module_path: str
    block_index_0based: int
    raw_shape: Tuple[int, int, int]
    pooled_shape: Tuple[int, int]
    output_tuple_len: int
    requires_grad: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resolved_module_path": self.resolved_module_path,
            "block_index_0based": self.block_index_0based,
            "raw_shape": list(self.raw_shape),
            "pooled_shape": list(self.pooled_shape),
            "output_tuple_len": self.output_tuple_len,
            "requires_grad": self.requires_grad,
        }


def resolve_joint_block_attn(
    transformer: nn.Module,
    block_idx: int = 12,
) -> Tuple[nn.Module, str, int]:
    """Resolve joint dual-stream block `block_idx` attention module directly from module list.

    Follows SatisDive / diffusers FLUX layout (`transformer.transformer_blocks[block_idx].attn`)
    without guessing indices from string names.
    """
    if not hasattr(transformer, "transformer_blocks"):
        raise AttributeError(
            "Transformer does not expose `transformer_blocks` (dual-stream joint blocks)."
        )
    blocks = list(transformer.transformer_blocks)
    if block_idx < 0 or block_idx >= len(blocks):
        raise IndexError(
            f"Joint block index {block_idx} out of range for {len(blocks)} transformer_blocks."
        )
    block = blocks[block_idx]
    if not hasattr(block, "attn"):
        raise AttributeError(
            f"Joint block transformer_blocks[{block_idx}] has no `.attn` submodule."
        )
    return block.attn, f"transformer.transformer_blocks[{block_idx}].attn", int(block_idx)


def enable_non_reentrant_checkpointing(transformer: nn.Module) -> None:
    """Enable gradient checkpointing with `use_reentrant=False` so `autograd.grad` works through hooks."""
    if not hasattr(transformer, "enable_gradient_checkpointing"):
        return

    def _non_reentrant_ckpt(module: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return torch_checkpoint(module.__call__, *args, use_reentrant=False, **kwargs)

    try:
        transformer.enable_gradient_checkpointing(gradient_checkpointing_func=_non_reentrant_ckpt)
    except TypeError:
        # Fallback for custom/older modules whose enable_gradient_checkpointing takes no kwargs.
        transformer.enable_gradient_checkpointing()
        if hasattr(transformer, "_gradient_checkpointing_func"):
            transformer._gradient_checkpointing_func = _non_reentrant_ckpt


class JointBlock12ImageAttnHook:
    """Single-lookahead forward hook capturing mean-pooled, L2-normalized image-stream attention output.

    Captures `output[0]` from `transformer.transformer_blocks[block_idx].attn` (pre-gate,
    pre-residual image stream) while rejecting the text stream (`output[1]`).
    Removes the hook immediately on exit after forward so backward recomputation
    during activation checkpointing cannot overwrite or mutate the captured tensor.
    """

    def __init__(
        self,
        transformer: nn.Module,
        expected_num_img_tokens: int,
        block_idx: int = 12,
        require_grad: bool = False,
        eps: float = 1e-12,
    ) -> None:
        self.transformer = transformer
        self.expected_num_img_tokens = int(expected_num_img_tokens)
        self.block_idx = int(block_idx)
        self.require_grad = bool(require_grad)
        self.eps = float(eps)

        self.target_module, self.resolved_path, self.resolved_idx = resolve_joint_block_attn(
            transformer, block_idx=self.block_idx
        )
        self._handle: Optional[Any] = None
        self._raw_image_stream: Optional[torch.Tensor] = None
        self._raw_tuple_len: int = 0
        self.feature: Optional[torch.Tensor] = None
        self.info: Optional[HookCaptureInfo] = None
        self._call_count: int = 0

    def _hook_fn(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        # Guard against accidental overwrite on recompute if hook wasn't removed yet.
        if self._call_count > 0:
            raise RuntimeError(
                f"JointBlock12ImageAttnHook on {self.resolved_path} fired multiple times "
                f"({self._call_count + 1}) within a single lookahead pass."
            )
        self._call_count += 1

        if isinstance(output, (tuple, list)):
            tuple_len = len(output)
            if tuple_len < 2:
                raise RuntimeError(
                    f"Expected dual-stream tuple (image, text, ...) from {self.resolved_path}, "
                    f"got tuple of length {tuple_len}."
                )
            image_stream = output[0]
            text_stream = output[1]
            if not isinstance(image_stream, torch.Tensor):
                raise TypeError(
                    f"Expected tensor at output[0] of {self.resolved_path}, got {type(image_stream).__name__}."
                )
            if not isinstance(text_stream, torch.Tensor):
                raise TypeError(
                    f"Expected tensor at output[1] (text stream) of {self.resolved_path}, "
                    f"got {type(text_stream).__name__}."
                )
        else:
            raise RuntimeError(
                f"Expected dual-stream output tuple from {self.resolved_path}, got {type(output).__name__}. "
                "Refusing to guess image vs text stream."
            )

        if image_stream.ndim != 3:
            raise ValueError(
                f"Expected 3D image attention output [B, L_img, dH] from {self.resolved_path}, "
                f"got shape {tuple(image_stream.shape)}."
            )

        _, l_img, _ = image_stream.shape
        if l_img != self.expected_num_img_tokens:
            raise ValueError(
                f"Image token count mismatch at {self.resolved_path}: got L_img={l_img}, "
                f"expected packed image tokens={self.expected_num_img_tokens} "
                f"(raw shape={tuple(image_stream.shape)}). Check whether text stream was selected."
            )

        # IMPORTANT: Do NOT run any tensor ops inside the forward hook!
        # Under non-reentrant activation checkpointing (`use_reentrant=False`),
        # creating new autograd ops inside a checkpointed block changes the number
        # of saved tensors between original forward and backward recomputation
        # (once the hook is removed), raising `CheckpointError`.
        # Store only the reference here; perform FP32 pooling + L2 norm outside in get_feature().
        self._raw_image_stream = image_stream
        self._raw_tuple_len = tuple_len

    def __enter__(self) -> "JointBlock12ImageAttnHook":
        self._handle = self.target_module.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def get_feature(self) -> Tuple[torch.Tensor, HookCaptureInfo]:
        if self._raw_image_stream is None:
            raise RuntimeError(
                f"Hook on {self.resolved_path} did not capture any tensor during forward pass."
            )
        if self.feature is None or self.info is None:
            image_stream = self._raw_image_stream
            b, l_img, d_h = image_stream.shape
            # Compute FP32 token mean pool -> L2-normalize OUTSIDE the checkpointed block.
            pooled = image_stream.float().mean(dim=1)
            normed = F.normalize(pooled, dim=-1, eps=self.eps)

            if self.require_grad and not normed.requires_grad:
                raise RuntimeError(
                    f"Captured hidden feature from {self.resolved_path} lost its autograd graph "
                    "(requires_grad=False). Check activation checkpointing (must use use_reentrant=False) "
                    "and forward output path; never attach requires_grad_() artificially."
                )

            self.feature = normed
            self.info = HookCaptureInfo(
                resolved_module_path=self.resolved_path,
                block_index_0based=self.resolved_idx,
                raw_shape=(int(b), int(l_img), int(d_h)),
                pooled_shape=(int(normed.shape[0]), int(normed.shape[1])),
                output_tuple_len=self._raw_tuple_len,
                requires_grad=bool(normed.requires_grad),
            )
        return self.feature, self.info
