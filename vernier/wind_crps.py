"""Replace component station CRPS with derived or joint-vector wind scores.

The model still predicts u/v. W2 uses speed and circular direction CRPS; W3
uses vector ES plus speed CRPS. W4 uses frozen-prior-weighted direction CRPS;
W5 scores a polar lift with ES plus speed CRPS. Only legacy W2 has a calm gate.
See wiki/losses.md for scales, count pooling, and scoring-rule references.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from omegaconf import DictConfig, OmegaConf

from vernier.derived_losses import physical_prediction_fields
from vernier.fgn_mode import ensemble_enabled
from vernier.metrics import crps_fair_map, masked_fair_crps_sums


@dataclass(frozen=True)
class WindCRPSSpec:
    source_variables: tuple[str, ...]
    speed_scale: float
    direction_scale_rad: float
    min_speed: float
    speed_weight: float
    direction_weight: float


@dataclass(frozen=True)
class JointWindSpec:
    source_variables: tuple[str, ...]
    speed_scale: float
    speed_weight: float
    energy_weight: float
    energy_epsilon: float


@dataclass(frozen=True)
class PolarWindSpec(JointWindSpec):
    lift_epsilon: float


@dataclass(frozen=True)
class SpeedDirectionSpec:
    source_variables: tuple[str, ...]
    speed_scale: float
    speed_weight: float
    direction_weight: float
    prior_weight_floor: float


WindScoreSpec = WindCRPSSpec | JointWindSpec | SpeedDirectionSpec


def validate_wind_crps_config(cfg: DictConfig) -> str:
    mode = str(OmegaConf.select(cfg, "fgn.crps_mode", default="components"))
    if mode not in {"components", "derived", "joint_wind", "speed_dir_proper", "polar"}:
        raise ValueError("fgn.crps_mode must be components, derived, joint_wind, speed_dir_proper or polar")
    if mode != "components":
        if not ensemble_enabled(cfg) or int(cfg.fgn.get("num_train_ensemble_members", 0)) < 2:
            raise ValueError(f"fgn.crps_mode={mode} requires probabilistic FGN with K>=2")
        if str(cfg.fgn.get("station_loss", "fair_crps")) != "fair_crps":
            raise ValueError(f"fgn.crps_mode={mode} requires fgn.station_loss=fair_crps")
        if bool(OmegaConf.select(cfg, "derived.enabled", default=False)):
            raise ValueError(
                f"fgn.crps_mode={mode} replaces u/v; set derived.enabled=false to avoid duplicate supervision"
            )
        if float(OmegaConf.select(cfg, "ws.weight", default=0.0)) > 0:
            raise ValueError(f"fgn.crps_mode={mode} is incompatible with legacy ws.weight")
        if OmegaConf.select(cfg, "sims.xt_source", default="stations") != "stations":
            raise ValueError(f"fgn.crps_mode={mode} supports station targets only")
    if mode == "speed_dir_proper" and (
        OmegaConf.select(cfg, "phys_head.variant") != "physics_mean" or cfg.get("objective") != "regression"
    ):
        raise ValueError("speed_dir_proper requires the frozen physics_mean prior with objective=regression")
    if twcrps_loss_config(cfg) is not None and mode == "components":
        raise ValueError(
            "fgn.twcrps.weight>0 adds to a wind replacement score; set fgn.crps_mode to derived, joint_wind, "
            "speed_dir_proper or polar"
        )
    return mode


def twcrps_loss_config(cfg: DictConfig) -> tuple[float, float] | None:
    """(weight, threshold in m/s) of the optional twCRPS speed term, or None when off (weight 0).

    The term is weight * fair CRPS(max(s_k, t)/s0, max(s, t)/s0) on member and observed speed:
    a proper threshold-weighted CRPS. Calm hours stay in the loss; there only members above t
    are penalized. Only wind_speed is supported, as the single entry of fgn.twcrps.thresholds.
    """
    tw = OmegaConf.select(cfg, "fgn.twcrps", default=None) or {}
    weight = float(tw.get("weight", 0.0) or 0.0)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("fgn.twcrps.weight must be finite and nonnegative")
    if weight == 0:
        return None
    thresholds = dict(tw.get("thresholds") or {"wind_speed": 1.6})
    if set(thresholds) != {"wind_speed"}:
        raise ValueError(f"fgn.twcrps.thresholds supports exactly one entry, wind_speed; got {sorted(thresholds)}")
    threshold = float(thresholds["wind_speed"])
    if not math.isfinite(threshold):
        raise ValueError("fgn.twcrps.thresholds.wind_speed must be finite (m/s)")
    return weight, threshold


def build_wind_crps_spec(
    cfg: DictConfig, source_variables: list[str], *, source_scales: tuple[float, ...] | None = None
) -> WindScoreSpec | None:
    mode = validate_wind_crps_config(cfg)
    if mode == "components":
        return None
    if len(set(source_variables)) != len(source_variables) or not {"u10", "v10"} <= set(source_variables):
        raise ValueError("Derived wind CRPS requires unique source variables including u10 and v10")
    config_key = "derived_wind" if mode == "derived" else mode
    wc = cfg.fgn.get(config_key) or {}
    speed_scale = wc.get("speed_scale")
    if speed_scale is None:
        if source_scales is None:
            from vernier.data.transforms import _mean_std

            stats_name = (
                str(cfg.get("residual_stats_name", "stations_residual"))
                if cfg.get("target_mode", "absolute") in ("residual", "mean_residual")
                else str(cfg.get("target_abs_stats_name", "stations"))
            )
            source_scales = tuple(_mean_std(stats_name, source_variables)[1])
        if len(source_scales) != len(source_variables):
            raise ValueError("Derived wind CRPS source scales must match the source variables")
        su, sv = (source_scales[source_variables.index(v)] for v in ("u10", "v10"))
        if not math.isclose(su, sv, rel_tol=1e-6):
            raise ValueError(f"Unequal u/v scales require explicit fgn.{config_key}.speed_scale")
        speed_scale = su
    speed_scale = float(speed_scale)
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise ValueError(f"fgn.{config_key}.speed_scale must be finite and positive")
    lw = cfg.get("loss_weights") or {}
    if any(not math.isfinite(float(w)) or float(w) < 0 for w in lw.values()):
        raise ValueError("Wind loss_weights must be finite and nonnegative")
    if mode == "speed_dir_proper":
        floor = float(wc.get("prior_weight_floor", 0.1))
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError("speed_dir_proper.prior_weight_floor must be finite and positive")
        return SpeedDirectionSpec(
            tuple(source_variables),
            speed_scale,
            float(lw.get("wind_speed", 2.0)),
            float(lw.get("wind_direction", 1.0)),
            floor,
        )
    if mode in {"joint_wind", "polar"}:
        energy_weight = float(wc.get("energy_weight", 1.23 if mode == "polar" else 4 / math.pi))
        energy_epsilon = float(wc.get("energy_epsilon", 1e-4))
        if any(not math.isfinite(v) or v <= 0 for v in (energy_weight, energy_epsilon)):
            raise ValueError(f"{mode} energy_weight and energy_epsilon must be finite and positive")
        if mode == "polar":
            lift_epsilon = float(wc.get("lift_epsilon", 0.01))
            if not math.isfinite(lift_epsilon) or lift_epsilon <= 0:
                raise ValueError("polar.lift_epsilon must be finite and positive")
            return PolarWindSpec(
                tuple(source_variables),
                speed_scale,
                float(lw.get("wind_speed", 1.0)),
                energy_weight,
                energy_epsilon,
                lift_epsilon,
            )
        return JointWindSpec(
            tuple(source_variables), speed_scale, float(lw.get("wind_speed", 1.0)), energy_weight, energy_epsilon
        )
    direction_scale_deg = float(wc.get("direction_scale_deg", 90.0))
    min_speed = float(wc.get("min_speed", 1.6))
    if any(not math.isfinite(s) or s <= 0 for s in (speed_scale, direction_scale_deg)):
        raise ValueError("Derived wind CRPS speed_scale and direction_scale_deg must be finite and positive")
    if not math.isfinite(min_speed) or min_speed < 0:
        raise ValueError("fgn.derived_wind.min_speed must be finite and nonnegative")
    return WindCRPSSpec(
        tuple(source_variables),
        speed_scale,
        math.radians(direction_scale_deg),
        min_speed,
        float(lw.get("wind_speed", 1.0)),
        float(lw.get("wind_direction", 1.0)),
    )


def joint_wind_fair_energy_map(members: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    """Pointwise fair ES; final axis is u/v or a 3-D polar lift, leading K>=2.

    The same smooth negative-type distance is used for observation and pair
    terms. Its rationalized form avoids cancellation near zero, has finite
    gradients for coincident vectors, and preserves rotation invariance.
    Accumulate in FP32 (FP64 for gradchecks); never allocate a K*K*grid tensor.
    """
    if members.shape[1:] != target.shape or members.shape[0] < 2 or target.shape[-1] not in (2, 3):
        raise ValueError("Joint wind fair ES needs K>=2 and matching vectors with a final axis of size 2 or 3")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Joint wind energy_epsilon must be finite and positive")
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    members, target = members.to(dtype), target.to(dtype)

    def distance(a, b):
        squared = (a - b).square().sum(-1)
        # sqrt(squared + epsilon**2) - epsilon, without subtractive cancellation.
        return squared / ((squared + epsilon**2).sqrt() + epsilon)

    score = distance(members, target).mean(0)
    k = members.shape[0]
    for i in range(k):
        for j in range(i):
            score = score - distance(members[i], members[j]) / (k * (k - 1))
    return score  # Fair finite-ensemble scores may be negative; do not clamp.


def polar_wind_lift(wind: torch.Tensor, epsilon: float = 0.01) -> torch.Tensor:
    """Lift normalized u/v to (r, a(r)*cos(theta), a(r)*sin(theta)), c0=1.

    a(r)=sqrt(r+epsilon**2)-epsilon. Rationalize a(r)/r so no direction or
    division by speed is needed at zero. The radial norm uses PyTorch's zero
    subgradient at the origin; the angular coordinates have finite gradients.
    """
    if wind.shape[-1] != 2 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Polar lift needs a final u/v axis of size 2 and finite positive epsilon")
    wind = wind.to(torch.float64 if wind.dtype == torch.float64 else torch.float32)
    radius = torch.linalg.vector_norm(wind, dim=-1, keepdim=True)
    angular = wind / ((radius + epsilon**2).sqrt() + epsilon)
    return torch.cat((radius, angular), dim=-1)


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


def wind_crps_sums(
    members: torch.Tensor,
    target: torch.Tensor,
    physical_members: torch.Tensor,
    physical_target: torch.Tensor,
    mask: torch.Tensor | None,
    spec: WindScoreSpec,
    weights: torch.Tensor | None = None,
    *,
    prior_wind: torch.Tensor | None = None,
    twcrps: tuple[float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw count pooling across non-wind CRPS and replacement wind scores.

    W2 counts speed + eligible direction. W3 counts two vector slots plus one
    speed slot per paired wind observation, including calm winds and zero
    speed weight, matching W1's five-coordinate count for complete S2 targets.
    W4 counts one speed + one direction; W5 keeps W3's counts. Neither gates
    on speed. W4 requires the fixed physical prior, shaped (B,2,T,H,W), u/v order.

    Members/target are normalized model outputs; physical_* are absolute m/s
    fields, reconstructed once using the existing physics/target codec.
    """
    if target.ndim != 5 or members.ndim != 6 or members.shape[1:] != target.shape or members.shape[0] < 2:
        raise ValueError("Derived wind CRPS needs (K,B,C,T,H,W), K>=2, and matching targets")
    if physical_members.shape != members.shape or physical_target.shape != target.shape:
        raise ValueError("Derived wind CRPS physical fields must match the model fields")
    if target.shape[1] != len(spec.source_variables):
        raise ValueError("Derived wind CRPS source variables must match the channels")
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    members, target = members.to(dtype), target.to(dtype)
    physical_members, physical_target = physical_members.to(dtype), physical_target.to(dtype)
    valid = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool().expand_as(target)
    valid = valid & torch.isfinite(target)
    iu, iv = (spec.source_variables.index(v) for v in ("u10", "v10"))
    retained = [i for i in range(target.shape[1]) if i not in (iu, iv)]
    if weights is not None and weights.shape != (target.shape[1],):
        raise ValueError("Derived wind CRPS source weights must match the channels")
    # Source u/v are excluded, including singly observed components. Speed and
    # direction require BOTH observations; non-wind channels keep their own masks.
    joint = valid[:, [iu, iv]].all(1) & torch.isfinite(physical_target[:, [iu, iv]]).all(1)
    uv = torch.where(joint[None, :, None], physical_members[:, :, [iu, iv]], 0.0)
    obs_uv = torch.where(joint[:, None], physical_target[:, [iu, iv]], 0.0)
    speed = torch.linalg.vector_norm(uv, dim=2)
    obs_speed = torch.linalg.vector_norm(obs_uv, dim=1)
    speed_score = crps_fair_map(speed / spec.speed_scale, obs_speed / spec.speed_scale)
    numerator = spec.speed_weight * (speed_score * joint).sum()
    count = joint.to(dtype).sum()
    if twcrps is not None:
        # Optional emphasis on the non-calm part of the speed forecast, every case kept. It adds
        # no count slot, so the existing terms keep their relative weights (W3 stays at W1's count).
        tw_weight, threshold = twcrps
        tw_score = crps_fair_map(
            speed.clamp_min(threshold) / spec.speed_scale, obs_speed.clamp_min(threshold) / spec.speed_scale
        )
        numerator = numerator + tw_weight * (tw_score * joint).sum()
    if isinstance(spec, JointWindSpec):
        vectors = (uv / spec.speed_scale).movedim(2, -1)
        obs_vectors = (obs_uv / spec.speed_scale).movedim(1, -1)
        if isinstance(spec, PolarWindSpec):
            vectors = polar_wind_lift(vectors, spec.lift_epsilon)
            obs_vectors = polar_wind_lift(obs_vectors, spec.lift_epsilon)
        energy_score = joint_wind_fair_energy_map(
            vectors,
            obs_vectors,
            spec.energy_epsilon,
        )
        numerator = numerator + spec.energy_weight * (energy_score * joint).sum()
        count = 3 * count
    if retained:
        m = valid[:, retained]
        other_num, other_count = masked_fair_crps_sums(
            torch.where(m[None], members[:, :, retained], 0.0),
            torch.where(m, target[:, retained], 0.0),
            m,
            weights[retained] if weights is not None else None,
        )
        numerator, count = numerator + other_num, count + other_count

    if isinstance(spec, JointWindSpec):
        return numerator, count

    if isinstance(spec, SpeedDirectionSpec):
        if prior_wind is None or prior_wind.shape != obs_uv.shape:
            raise ValueError("speed_dir_proper needs the physical frozen prior with shape (B,2,T,H,W)")
        if prior_wind.requires_grad:
            raise ValueError("speed_dir_proper prior must be frozen, not a learned prediction or ensemble mean")
        prior = torch.where(joint[:, None], prior_wind.to(dtype), 0.0)
        if not torch.isfinite(prior).all():
            raise ValueError("speed_dir_proper prior must be finite at valid wind observations")
        prior_speed = torch.linalg.vector_norm(prior, dim=1) / spec.speed_scale
        direction_weight = (prior_speed.square() + spec.prior_weight_floor**2).sqrt()
        # No speed gate: only exactly zero winds have undefined direction.
        # Average over uniform bearings there, keeping BOTH slots and all pair terms.
        uniform = speed == 0
        obs_uniform = obs_speed == 0
        safe = joint[None] & ~uniform
        obs_safe = joint & ~obs_uniform
        theta = torch.atan2(torch.where(safe, -uv[:, :, 0], 0.0), torch.where(safe, -uv[:, :, 1], 1.0))
        obs_theta = torch.atan2(torch.where(obs_safe, -obs_uv[:, 0], 0.0), torch.where(obs_safe, -obs_uv[:, 1], 1.0))
        direction_score = circular_fair_crps_map(theta, obs_theta, uniform, obs_uniform)
        numerator = numerator + spec.direction_weight * (direction_weight * direction_score * joint).sum()
        return numerator, count + joint.to(dtype).sum()

    # Never call atan2(0,0), even on masked cells: its backward is undefined.
    # Below numerical precision (1e-6 m/s), a member has uniform direction,
    # rather than an invented compass bearing. Speed CRPS still scores it.
    eps = 1e-6
    direction_valid = joint & (obs_speed >= spec.min_speed) & (obs_speed > eps)
    uniform = speed <= eps
    safe = direction_valid[None] & ~uniform
    theta = torch.atan2(torch.where(safe, -uv[:, :, 0], 0.0), torch.where(safe, -uv[:, :, 1], 1.0))
    obs_theta = torch.atan2(
        torch.where(direction_valid, -obs_uv[:, 0], 0.0), torch.where(direction_valid, -obs_uv[:, 1], 1.0)
    )
    direction_score = circular_fair_crps_map(theta, obs_theta, uniform) / spec.direction_scale_rad
    numerator = numerator + spec.direction_weight * (direction_score * direction_valid).sum()
    return numerator, count + direction_valid.to(dtype).sum()


def wind_crps_prediction_sums(
    cfg: DictConfig,
    spec: WindScoreSpec,
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    weights: torch.Tensor | None = None,
    **reconstruction,
) -> tuple[torch.Tensor, torch.Tensor]:
    physical, observed = physical_prediction_fields(cfg, spec.source_variables, members, target, mask, **reconstruction)
    prior_wind = None
    if isinstance(spec, SpeedDirectionSpec):
        ph_out = reconstruction.get("ph_out")
        if ph_out is None or ph_out.get("u_prior") is None:
            raise ValueError("speed_dir_proper requires the frozen u_prior from predict_phys_head")
        prior_wind = torch.stack(ph_out["u_prior"], dim=1)
    return wind_crps_sums(
        members, target, physical, observed, mask, spec, weights, prior_wind=prior_wind, twcrps=twcrps_loss_config(cfg)
    )
