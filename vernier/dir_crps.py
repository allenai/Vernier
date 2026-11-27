"""Ensemble wind-direction fair CRPS on observed non-calm winds (obs speed >= 1.6 m/s).

Port of Ando's ``val_non_calm/ens/dir/crps`` (``vernier/non_calm_metrics.py`` + ``vernier/wind_crps.py``
``circular_fair_crps_map`` at e88babcc), so a model scored on this branch reports the same number
as Vernier-Prob's Table 2 direction fCRPS. Logged here as ``val_ens/dir/crps`` (degrees) with
``val_ens/dir/count`` = the scored station-hours.
"""

from __future__ import annotations

import math

import torch

DIR_MIN_OBS_SPEED = 1.6  # m/s, observed speed gate: the paper's direction cohort. val_wind/dir/* and val_wind/gated/*
# use val.wind_dir.min_speed, which defaults to this (configs/val.yaml, and the fallback when the key is absent) since
# 2026-11-20. A cfg.yaml saved before then records 2.0: rescore it with val.wind_dir.min_speed=1.6.


def circular_fair_crps_map(
    members: torch.Tensor,
    target: torch.Tensor,
    uniform: torch.Tensor | None = None,
    target_uniform: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fair circular CRPS in radians, K leading; uniform flags replace calm directions.

    A uniform direction has expected distance pi/2 to any point or independent
    uniform direction. Do not drop calm predictions from the observation count.
    Pair terms stream over unordered pairs, avoiding a K*K*grid allocation.
    """
    if members.shape[1:] != target.shape or members.shape[0] < 2:
        raise ValueError("Circular fair CRPS needs K>=2 and members shaped (K, *target.shape)")

    def distance(a, b):
        return torch.remainder(a - b + math.pi, 2 * math.pi).sub(math.pi).abs()

    obs_dist = distance(members, target)
    if uniform is not None:
        obs_dist = torch.where(uniform, math.pi / 2, obs_dist)
    if target_uniform is not None:
        obs_dist = torch.where(target_uniform, math.pi / 2, obs_dist)
    score = obs_dist.mean(0)
    k = members.shape[0]
    for i in range(k):
        for j in range(i):
            pair_dist = distance(members[i], members[j])
            if uniform is not None:
                pair_dist = torch.where(uniform[i] | uniform[j], math.pi / 2, pair_dist)
            score = score - pair_dist / (k * (k - 1))
    return score


@torch.no_grad()
def dir_crps_sums(members: torch.Tensor, target: torch.Tensor) -> dict[str, tuple[float, float]]:
    """Score (K,N,2) physical u/v members against (N,2) targets already gated on observed speed.

    Meteorological bearings; a zero-speed member has uniform direction. Returns sum/count pairs
    (degrees) for validation's pooled finalize; empty when K < 2 or nothing is scored.
    """
    valid = torch.isfinite(target).all(-1) & torch.isfinite(members).all(0).all(-1)
    x, y = members[:, valid].double(), target[valid].double()
    k, n = x.shape[:2]
    if k < 2 or not n:
        return {}
    theta = torch.atan2(-x[..., 0], -x[..., 1])
    obs_theta = torch.atan2(-y[:, 0], -y[:, 1])
    uniform = x.square().sum(-1) == 0
    crps = circular_fair_crps_map(theta, obs_theta, uniform) * (180 / math.pi)
    # Uniform members contribute a zero resultant vector, not a spurious atan2(0,0) bearing.
    c = torch.where(uniform, 0.0, theta.cos()).mean(0)
    s = torch.where(uniform, 0.0, theta.sin()).mean(0)
    circ_var = (1 - torch.hypot(c, s)).clamp(0, 1)
    return {
        "val_ens/dir/crps": (float(crps.sum()), float(n)),
        "val_ens/dir/circular_variance": (float(circ_var.sum()), float(n)),
    }
