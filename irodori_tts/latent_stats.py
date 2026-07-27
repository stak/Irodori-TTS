"""
Per-channel latent statistics for a character.

The mean and standard deviation of a DACVAE latent taken per channel over time
summarize much of a speaker's static timbre. Performance transfer uses them as
the target to normalize a performance source toward (see
SamplingRequest.perf_normalize), and they are cheap enough to ship with every
LoRA checkpoint: two scalars per latent channel, so a few hundred bytes.

Writing them next to a LoRA checkpoint means inference can find them from the
adapter directory alone, instead of the caller having to keep the training
dataset around and point at it explicitly.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

LATENT_STATS_NAME = "latent_stats.safetensors"
LATENT_STATS_MEAN_KEY = "latent_mean"
LATENT_STATS_STD_KEY = "latent_std"


def compute_latent_stats(
    latents: Iterable[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Per-channel (mean, std, frame count) pooled over an iterable of latents.

    Each latent is (time, latent_dim). Accumulated in streaming fashion so the
    whole dataset never has to be resident. The standard deviation uses the
    unbiased (n-1) estimator, matching torch.std on the pooled frames.
    """
    total = None
    total_sq = None
    count = 0
    for latent in latents:
        flat = latent.reshape(-1, latent.shape[-1]).double()
        if total is None:
            total = torch.zeros(flat.shape[-1], dtype=torch.float64)
            total_sq = torch.zeros(flat.shape[-1], dtype=torch.float64)
        total += flat.sum(0)
        total_sq += (flat * flat).sum(0)
        count += flat.shape[0]

    if total is None or count < 2:
        raise ValueError(
            f"Need at least 2 latent frames to estimate statistics, got {count}."
        )
    mean = total / count
    variance = (total_sq - count * mean * mean) / (count - 1)
    std = variance.clamp_min(0.0).sqrt()
    return mean.float(), std.float(), count


def save_latent_stats(
    path: str | Path,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    frames: int | None = None,
    utterances: int | None = None,
    source: str | None = None,
) -> None:
    """Write statistics to a safetensors file, recording how they were measured."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        key: json.dumps(value)
        for key, value in (
            ("frames", frames),
            ("utterances", utterances),
            ("source", source),
            ("latent_dim", int(mean.numel())),
        )
        if value is not None
    }
    save_safetensors_file(
        {
            LATENT_STATS_MEAN_KEY: mean.detach().cpu().contiguous().float(),
            LATENT_STATS_STD_KEY: std.detach().cpu().contiguous().float(),
        },
        str(target),
        metadata=metadata,
    )


def load_latent_stats(
    path: str | Path, *, latent_dim: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read a statistics file written by save_latent_stats."""
    source = Path(path)
    raw = load_safetensors_file(source, device="cpu")
    missing = [
        key for key in (LATENT_STATS_MEAN_KEY, LATENT_STATS_STD_KEY) if key not in raw
    ]
    if missing:
        raise ValueError(f"Latent statistics file is missing {missing}: {source}")
    mean = raw[LATENT_STATS_MEAN_KEY].float().flatten()
    std = raw[LATENT_STATS_STD_KEY].float().flatten()
    if mean.numel() != std.numel():
        raise ValueError(
            f"Latent statistics mean/std length mismatch ({mean.numel()} vs {std.numel()}): {source}"
        )
    if latent_dim is not None and mean.numel() != int(latent_dim):
        raise ValueError(
            f"Latent statistics have {mean.numel()} channels but the model expects "
            f"{int(latent_dim)}: {source}"
        )
    return mean, std


def find_latent_stats(directory: str | Path) -> Path | None:
    """Locate the statistics file inside a checkpoint/adapter directory."""
    candidate = Path(directory) / LATENT_STATS_NAME
    return candidate if candidate.is_file() else None


def iter_dataset_latents(dataset) -> Iterator[torch.Tensor]:
    """
    Yield every latent in a LatentTextDataset without building model batches.

    Reading a whole character dataset costs about a second (~2.4k utterances,
    40 MB), which is nothing against a training run, and sampling a subset
    measurably shifts the estimate -- so this deliberately has no cap.

    The dataset caches its manifest handle, and DataLoader forks its workers
    from whoever calls this. A handle left open here is inherited by every
    worker as one shared file description: they seek on a single offset and
    read each other's lines, which kills training on the first batch with a
    JSONDecodeError (and, on speaker-conditioned multi-speaker sets, can pair a
    line with the wrong speaker_id without any error at all). Close it on the
    way out so every worker opens its own.
    """
    if not hasattr(dataset, "_manifest_fp"):
        raise AttributeError(
            f"{type(dataset).__name__} no longer exposes _manifest_fp; the "
            "fork-safety close below needs updating before this can be used "
            "ahead of a forking DataLoader."
        )
    try:
        for index in range(len(dataset)):
            item = dataset._read_item(index)
            yield dataset._load_latent(item["latent_path"])
    finally:
        fp = dataset._manifest_fp
        if fp is not None and not fp.closed:
            fp.close()
