"""
Inference-only horizontal fusion of the DiT's same-input GEMMs.

JointAttention computes wq/wk/wv/gate from one input and SwiGLU computes
w1/w3 from one input. At this model's sizes each projection GEMM is
occupancy-bound (widening out_features barely changes kernel time), so
concatenating the weights and running one GEMM per group removes most of the
per-projection kernel time from every sampling step.

The fused weights are *copies* installed as non-persistent buffers
(``JointAttention._fused_qkvg`` / ``SwiGLU._fused_w13``); ``None`` (the
training default) selects the unfused path. Two invariants:

- The buffers must mirror the *effective* base weights. Fusion bypasses the
  per-module LoRA wrappers, so it is only valid while every fused
  projection's effective weight equals its base weight - adapters merged,
  disabled, or absent. The runtime re-syncs after every base-weight mutation
  (LoRA load/merge/unmerge/hot-swap) and disables fusion when it cannot
  guarantee validity.
- Once CUDA graphs are captured, refreshes must keep the buffer *storage*
  (in-place ``copy_``), exactly like in-place LoRA hot-swap keeps the base
  weight storage. ``install_fused_gemm`` replaces storage only when the
  shape/dtype/device changed, which cannot happen within one runtime.
"""

from __future__ import annotations

import torch
from torch import nn

from .model import DiffusionBlock, JointAttention, SwiGLU

DISABLE_ENV = "IRODORI_DISABLE_FUSED_GEMM"

_ATTN_MEMBERS = ("wq", "wk", "wv", "gate")
_MLP_MEMBERS = ("w1", "w3")


class FusedGemmUnavailable(RuntimeError):
    """The model's structure does not permit safe weight fusion."""


def _base_linear(module: nn.Module) -> nn.Linear:
    # PEFT's lora.Linear keeps the wrapped module in .base_layer; a plain
    # nn.Linear is its own base. Anything else (e.g. a ModulesToSaveWrapper
    # that swapped the whole projection) has an effective weight we cannot
    # see here, so fusion must not proceed.
    base = getattr(module, "base_layer", module)
    if not isinstance(base, nn.Linear):
        raise FusedGemmUnavailable(
            f"cannot resolve a base nn.Linear behind {type(module).__name__}"
        )
    return base


def _iter_fusion_groups(model: nn.Module):
    for module in model.modules():
        if not isinstance(module, DiffusionBlock):
            continue
        if not isinstance(module.attention, JointAttention) or not isinstance(
            module.mlp, SwiGLU
        ):
            raise FusedGemmUnavailable(
                "DiffusionBlock children were replaced "
                f"(attention={type(module.attention).__name__}, "
                f"mlp={type(module.mlp).__name__})"
            )
        yield module.attention, "_fused_qkvg", _ATTN_MEMBERS
        yield module.mlp, "_fused_w13", _MLP_MEMBERS


@torch.no_grad()
def install_fused_gemm(model: nn.Module) -> int:
    """
    (Re)build every fused buffer from the current effective base weights.
    Returns the number of fusion groups synced. Raises FusedGemmUnavailable
    when the structure prevents safe fusion (caller should fall back to the
    unfused path and drop captured graphs).
    """
    groups = 0
    for holder, buffer_name, members in _iter_fusion_groups(model):
        weights = [_base_linear(getattr(holder, name)).weight for name in members]
        fused = torch.cat(weights, dim=0)
        existing = getattr(holder, buffer_name)
        if (
            existing is not None
            and existing.shape == fused.shape
            and existing.dtype == fused.dtype
            and existing.device == fused.device
        ):
            existing.copy_(fused)
        else:
            setattr(holder, buffer_name, fused)
        groups += 1
    if groups == 0:
        raise FusedGemmUnavailable("model has no DiffusionBlock to fuse")
    return groups


def remove_fused_gemm(model: nn.Module) -> None:
    """Uninstall every fused buffer, restoring the unfused forward path."""
    for module in model.modules():
        if isinstance(module, JointAttention):
            module._fused_qkvg = None
        elif isinstance(module, SwiGLU):
            module._fused_w13 = None
