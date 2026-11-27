"""Opt-in training health: three gradient sectors and clipping/skip windows."""

from __future__ import annotations

import math

import torch


def gradient_sectors(model):
    """Disjoint, exhaustive groups; backbone includes PixelDiT attention/MLPs.

    Run after DDP synchronization and before clipping. No extra forward/backward
    pass or distributed collective is needed.
    """
    groups: dict[str, list[torch.nn.Parameter]] = {"noise_modulation": [], "backbone": [], "output": []}
    for name, param in model.named_parameters():
        if any(
            x in name
            for x in (
                "spatial_modulation",
                "global_modulations",
                "noise_modulation",
                "surface_fusion",
                "latent_projection",
                "latent_mlp",
                "global_latent_projections",
            )
        ):
            group = "noise_modulation"
        elif name.startswith(
            (
                "unpatchify_modules.",
                "final_modulations.",
                "final_norms.",
                "pixel_decoder.head.",
                "pixel_decoder.final_norm.",
                "unet.conv_out.",  # SongUNetFM fine-grid head
                "cell_head.",  # SongUNetFM coarse-cell head
                "conv_out.",  # bare SongUNet
            )
        ):
            group = "output"
        else:
            group = "backbone"
        groups[group].append(param)
    return groups


def sector_norms(groups):
    result = {}
    for name, params in groups.items():
        gradients = [p.grad.detach() for p in params if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))) if gradients else 0.0
        result[f"train/grad_sector/{name}"] = float(norm)
    return result


class OperationalMetrics:
    """Window counters; observe every attempted update, flush at log cadence."""

    def __init__(self, model, every=200):
        if every < 1:
            raise ValueError("operational_metrics_every must be positive")
        self.every = every
        self.groups = gradient_sectors(model)
        self.attempts = self.clipped = self.skipped = 0

    def observe_update(self, norm, clip, skipped):
        self.attempts += 1
        self.clipped += int(clip > 0 and math.isfinite(norm) and norm > clip)
        self.skipped += int(skipped)

    def flush(self):
        metrics = {
            "train/clipped_fraction": self.clipped / max(self.attempts, 1),
            "train/skipped_updates_window": self.skipped,
        }
        self.attempts = self.clipped = self.skipped = 0
        return metrics
