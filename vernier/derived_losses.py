"""Opt-in, model-independent supervision of differentiable derived variables.

The caller supplies full physical fields, never residual magnitudes. No model
channels/parameters or sampling are added. Data dependencies come from the same
registry as the loaders; only entries with a torch implementation are trainable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from vernier.data.derived import DERIVED_VARS, prediction_derived_variables
from vernier.fgn_mode import ensemble_enabled


@dataclass(frozen=True)
class DerivedLossSpec:
    variables: tuple[str, ...]
    source_variables: tuple[str, ...]
    loss: str
    energy_normalization: str
    channel_weights: tuple[float, ...]
    warmup_steps: int
    t_power: float
    joint: bool = False  # Integrated station objective (marginal CRPS or joint ES), not an auxiliary term.
    scales: tuple[float, ...] = ()
    # Speed + direction ("polar") wind objective, standalone L2 only: adds
    # polar_direction_weight * |v_obs|^2 * (1 - cos dtheta) to the wind_speed term. The squared vector error
    # is (|v^| - |v|)^2 + 2 |v^| |v| (1 - cos dtheta): its direction part scales with the PREDICTED speed, so
    # under direction uncertainty shorter vectors lower it (the hedging that slows a u/v-trained model).
    # Weighting the direction part by the OBSERVED speed instead keeps direction supervised without that
    # incentive; weight 2 matches the vector error at |v^| = |v|. |v^| is softened by polar_eps (m/s), which leaves a
    # small pull toward LONGER vectors: with the direction exactly right the per-cell optimum speed is about +0.13 /
    # +0.10 / +0.05 / +0.025 m/s above observed speeds of 1 / 2 / 5 / 10 m/s at polar_eps 0.5 (less under direction error).
    polar_direction_weight: float = 0.0
    polar_eps: float = 0.5
    # L1 speed + direction (Ando's W4 point form, owner 2026-11-09): with the standalone L1 wind_speed term, adds
    # l1_direction_weight * w * |dtheta| to it, dtheta = the shortest-arc angle between the predicted and the
    # observed vector in [-pi, pi] (|dtheta| in [0, pi]) and w the OBSERVED (l1_direction_speed=obs) or the frozen
    # PRIOR (=prior) wind speed [m/s] -- never the predicted one, so shortening the vector cannot lower it; w |dtheta|
    # ~ the cross-track error in m/s. Its gradient on the predicted (u, v), |v^|^-1, is capped at polar_eps (the loss
    # value is exact); an exactly calm prediction or observation scores pi/2 (the uniform-direction expectation).
    l1_direction_weight: float = 0.0
    l1_direction_speed: str = "obs"


def build_derived_loss_spec(
    cfg: DictConfig, source_variables: list[str], *, source_scales: tuple[float, ...] | None = None
) -> DerivedLossSpec | None:
    dc = cfg.get("derived") or {}
    if "weight" in dc:
        raise ValueError("derived.weight was removed; use derived.enabled and per-variable loss_weights")
    enabled = bool(dc.get("enabled", False))
    if not enabled:
        return None  # Old configs and default-off runs remain untouched.
    configured_variables = dc.get("variables")
    variables = tuple(
        prediction_derived_variables(source_variables) if configured_variables is None else configured_variables
    )
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("derived.variables must be nonempty and unique")
    for name in variables:
        entry = DERIVED_VARS.get(name)
        if entry is None or entry.torch_fn is None:
            raise ValueError(f"derived variable {name!r} has no differentiable scoring implementation")
        if name in source_variables or not set(entry.deps) <= set(source_variables):
            raise ValueError(f"derived {name} needs output dependencies {entry.deps}, not an extra output channel")
    if "wind_speed" in variables and float(OmegaConf.select(cfg, "ws.weight", default=0.0)) > 0:
        raise ValueError("Use derived or legacy ws, not both (duplicate wind-speed supervision)")
    is_fgn = ensemble_enabled(cfg)

    def _resolve_regression_loss(c) -> str:
        from vernier.train import resolve_regression_loss  # lazy: vernier.train imports this module

        return resolve_regression_loss(c)

    inherited = (
        str(OmegaConf.select(cfg, "fgn.station_loss", default="fair_crps"))
        if is_fgn
        else _resolve_regression_loss(cfg)
        if cfg.get("objective") == "regression"
        else "l2"
    )
    loss = str(dc.get("loss") or inherited).lower()
    loss = {"fcrps": "fair_crps", "fes": "fair_energy"}.get(loss, loss)
    if loss not in ("l1", "l2", "fair_crps", "fair_energy"):
        raise ValueError("derived.loss must be l1, l2, fair_crps or fair_energy")
    norm = str(
        dc.get("energy_normalization") or OmegaConf.select(cfg, "fgn.energy_normalization", default="sqrt_count")
    )
    if norm not in ("sqrt_count", "none", "count"):
        raise ValueError("derived.energy_normalization must be sqrt_count, none or count")
    if loss.startswith("fair_") and (not is_fgn or int(cfg.fgn.num_train_ensemble_members) < 2):
        raise ValueError("Fair derived losses require an FGN training ensemble (K>=2); no extra FM draws are made")
    if (cfg.get("sims") or {}).get("xt_source", "stations") != "stations":
        raise ValueError("derived currently supervises station targets; dense sims/bandsplit should use legacy ws")
    channel_weights = tuple(float((cfg.get("loss_weights") or {}).get(v, 1.0)) for v in variables)
    if any(not math.isfinite(w) or w < 0 for w in channel_weights):
        raise ValueError("derived variable loss_weights must be finite and nonnegative")
    t_power = float(dc.get("t_power", 2.0))
    if not math.isfinite(t_power) or t_power < 0:
        raise ValueError("derived.t_power must be finite and nonnegative")
    polar_w = float(dc.get("polar_direction_weight", 0.0) or 0.0)
    polar_eps = float(dc.get("polar_eps", 0.5) if dc.get("polar_eps") is not None else 0.5)
    if not math.isfinite(polar_w) or polar_w < 0:
        raise ValueError("derived.polar_direction_weight must be finite and nonnegative")
    if not math.isfinite(polar_eps) or polar_eps <= 0:
        raise ValueError("derived.polar_eps must be finite and positive")
    if polar_w > 0:
        if "wind_speed" not in variables or not {"u10", "v10"} <= set(source_variables):
            raise ValueError("derived.polar_direction_weight needs derived wind_speed over u10/v10")
        if loss != "l2":
            raise ValueError("derived.polar_direction_weight is defined for the standalone L2 wind_speed term only")
    l1d_w = float(dc.get("l1_direction_weight", 0.0) or 0.0)
    l1d_speed = str(dc.get("l1_direction_speed", "obs") or "obs")
    if not math.isfinite(l1d_w) or l1d_w < 0:
        raise ValueError("derived.l1_direction_weight must be finite and nonnegative")
    if l1d_speed not in ("obs", "prior"):
        raise ValueError("derived.l1_direction_speed must be obs or prior")
    if l1d_w > 0:
        if "wind_speed" not in variables or not {"u10", "v10"} <= set(source_variables):
            raise ValueError("derived.l1_direction_weight needs derived wind_speed over u10/v10")
        if loss != "l1":
            raise ValueError("derived.l1_direction_weight is defined for the standalone L1 wind_speed term only")
    joint = loss in ("fair_crps", "fair_energy")
    scales: tuple[float, ...] = ()
    if joint:
        if str(OmegaConf.select(cfg, "fgn.station_loss", default="fair_crps")) != loss:
            raise ValueError(f"Integrated derived {loss} requires fgn.station_loss={loss}")
        if loss == "fair_energy" and norm != str(
            OmegaConf.select(cfg, "fgn.energy_normalization", default="sqrt_count")
        ):
            raise ValueError("Joint fES has one energy_normalization; derived and fgn settings must agree")
        if int(dc.get("warmup_steps", 1)) != 1:
            raise ValueError("Integrated fair scores have no separate derived warmup; use derived.warmup_steps=1")
        lw = cfg.get("loss_weights") or {}
        if any(not math.isfinite(float(lw.get(v, 1))) or float(lw.get(v, 1)) < 0 for v in source_variables):
            raise ValueError("Joint variable loss_weights must be finite and nonnegative")
        # Use the actual physics codec when present; otherwise the same source
        # stats as the model target. Speed's default is the shared u/v scale,
        # NOT statistics of hypot(z_u,z_v), which is the wrong physical quantity.
        if source_scales is None:
            from vernier.data.transforms import _mean_std

            stats_name = (
                str(cfg.get("residual_stats_name", "stations_residual"))
                if cfg.get("target_mode", "absolute") in ("residual", "mean_residual")
                else str(cfg.get("target_abs_stats_name", "stations"))
            )
            source_scales = tuple(_mean_std(stats_name, source_variables)[1])
        if len(source_scales) != len(source_variables):
            raise ValueError("Integrated fair-score source scales must match the source variables")
        resolved = []
        for name in variables:
            value = (dc.get("scales") or {}).get(name)
            if value is None:
                if name != "wind_speed":
                    raise ValueError(f"Integrated fair scores need an explicit positive derived.scales.{name}")
                su, sv = [source_scales[source_variables.index(v)] for v in ("u10", "v10")]
                if not math.isclose(su, sv, rel_tol=1e-6):
                    raise ValueError("Default wind-speed scale requires equal u/v normalization scales")
                value = su
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("derived.scales values must be finite and positive")
            resolved.append(value)
        scales = tuple(resolved)
    return DerivedLossSpec(
        variables,
        tuple(source_variables),
        loss,
        norm,
        channel_weights,
        max(1, int(dc.get("warmup_steps", 1))),
        t_power,
        joint,
        scales,
        polar_w,
        polar_eps,
        l1d_w,
        l1d_speed,
    )


def _derived_fields(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    spec: DerivedLossSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive physical fields after joint dependency masking; NaN-safe gradients."""
    if target.ndim != 5 or members.ndim != 6 or members.shape[1:] != target.shape:
        raise ValueError("derived losses need (K,B,C,T,H,W)/(B,C,T,H,W)")
    if members.shape[0] < 1 or target.shape[1] != len(spec.source_variables):
        raise ValueError("derived source channels or member count do not match")
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    members, target = members.to(dtype), target.to(dtype)
    valid = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool().expand_as(target)
    xs, ys, masks = [], [], []
    for name in spec.variables:
        entry = DERIVED_VARS[name]
        indices = [spec.source_variables.index(dep) for dep in entry.deps]
        joint = valid[:, indices].all(1) & torch.isfinite(target[:, indices]).all(1)
        px = [torch.where(joint.unsqueeze(0), members[:, :, i], 0.0) for i in indices]
        py = [torch.where(joint, target[:, i], 0.0) for i in indices]
        assert entry.torch_fn is not None
        xs.append(entry.torch_fn(*px))
        ys.append(entry.torch_fn(*py))
        masks.append(joint)
    return torch.stack(xs, 2), torch.stack(ys, 1), torch.stack(masks, 1)


def derived_loss_sums(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    spec: DerivedLossSpec,
    *,
    time: torch.Tensor | None = None,
    prior: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar L1/L2 derived supervision, in physical units. ``prior`` = the frozen prior wind ``(B, 2, T, H, W)``
    [m/s] (u10, v10), needed by ``l1_direction_speed=prior`` only.

    Fair scores use joint_derived_inputs below, once for scaled source and
    derived coordinates together. No standalone derived fair-score path exists.
    """
    if spec.joint or spec.loss not in {"l1", "l2"}:
        raise ValueError(
            "Standalone derived loss supports only L1/L2; fair scores must use the integrated station objective"
        )
    x, y, m = _derived_fields(members, target, mask, spec)
    dtype = x.dtype
    w = x.new_tensor(spec.channel_weights)
    error = x - y.unsqueeze(0)
    score = (error.abs() if spec.loss == "l1" else error.square()).mean(0)
    if spec.polar_direction_weight > 0:
        score = score + spec.polar_direction_weight * _polar_direction_term(members, target, m, spec)
    if spec.l1_direction_weight > 0:
        score = score + spec.l1_direction_weight * _l1_direction_term(members, target, m, spec, prior)
    score = score * w.view(1, -1, 1, 1, 1)
    weighted_mask = m.to(dtype)
    if time is not None:
        weighted_mask = weighted_mask * time.to(dtype).pow(spec.t_power).view(-1, 1, 1, 1, 1)
    return (score * weighted_mask).sum(), weighted_mask.sum()


def _polar_direction_term(
    members: torch.Tensor, target: torch.Tensor, joint: torch.Tensor, spec: DerivedLossSpec
) -> torch.Tensor:
    """``|v_obs|^2 (1 - cos dtheta)`` per cell for the wind_speed channel (zeros elsewhere), shaped like the
    per-variable score ``(B, V, T, H, W)`` and averaged over members. Written as
    ``|v_o|^2 - |v_o| (v^ . v_o) / sqrt(|v^|^2 + eps^2)`` so there is no division by the observed speed (calm
    stations weigh ~0) and the predicted-speed denominator is bounded below by ``polar_eps``; it is invariant to
    rescaling v^ only up to that softening: at ``polar_eps`` 0.5 m/s it still rewards a slightly longer v^ (per-cell optimum
    about +0.13 / +0.05 m/s above observed speeds of 1 / 5 m/s when the direction is exact)."""
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    j = spec.variables.index("wind_speed")
    iu, iv = spec.source_variables.index("u10"), spec.source_variables.index("v10")
    mj = joint[:, j]
    up = torch.where(mj.unsqueeze(0), members[:, :, iu].to(dtype), 0.0)
    vp = torch.where(mj.unsqueeze(0), members[:, :, iv].to(dtype), 0.0)
    uo = torch.where(mj, target[:, iu].to(dtype), 0.0)
    vo = torch.where(mj, target[:, iv].to(dtype), 0.0)
    so = torch.sqrt(uo * uo + vo * vo)
    sp = torch.sqrt(up * up + vp * vp + spec.polar_eps**2)
    term = (so.square().unsqueeze(0) - so.unsqueeze(0) * (up * uo.unsqueeze(0) + vp * vo.unsqueeze(0)) / sp).mean(0)
    out = [torch.zeros_like(term) for _ in spec.variables]
    out[j] = term
    return torch.stack(out, 1)


class _CappedAngle(torch.autograd.Function):
    """Signed angle from the predicted to the observed vector, ``atan2(u^ v - v^ u, u^ u + v^ v)`` in (-pi, pi] (no
    wrap seam: 179 vs -179 deg is 2 deg, +-180 is one direction). Exact forward; on the predicted (u, v) the backward
    uses ``max(|v^|^2, eps^2)`` for ``|v^|^2`` (dtheta/du^ = v^/|v^|^2, dtheta/dv^ = -u^/|v^|^2), so a near-calm
    prediction gets at most ``1/eps`` per radian instead of an unbounded kick. No gradient on the observation."""

    @staticmethod
    def forward(ctx, up, vp, uo, vo, eps):  # type: ignore[override]
        ctx.save_for_backward(up, vp)
        ctx.eps2 = float(eps) ** 2
        return torch.atan2(up * vo - vp * uo, up * uo + vp * vo)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        up, vp = ctx.saved_tensors
        d = (up * up + vp * vp).clamp_min(ctx.eps2)
        return g * vp / d, -g * up / d, None, None, None


def _l1_direction_term(
    members: torch.Tensor,
    target: torch.Tensor,
    joint: torch.Tensor,
    spec: DerivedLossSpec,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """``w |dtheta|`` per cell for the wind_speed channel (zeros elsewhere), shaped like the per-variable score
    ``(B, V, T, H, W)`` and averaged over members: w = the observed or the frozen prior wind speed [m/s]
    (``spec.l1_direction_speed``), dtheta from :class:`_CappedAngle`. A cell whose observed or predicted speed is
    exactly 0 scores the constant pi/2 (no gradient): the expected angle to a uniformly random direction."""
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    j = spec.variables.index("wind_speed")
    iu, iv = spec.source_variables.index("u10"), spec.source_variables.index("v10")
    mj = joint[:, j]
    up = torch.where(mj.unsqueeze(0), members[:, :, iu].to(dtype), 0.0)
    vp = torch.where(mj.unsqueeze(0), members[:, :, iv].to(dtype), 0.0)
    uo = torch.where(mj, target[:, iu].to(dtype), 0.0)
    vo = torch.where(mj, target[:, iv].to(dtype), 0.0)
    so = torch.sqrt(uo * uo + vo * vo)
    if spec.l1_direction_speed == "prior":
        if prior is None or prior.shape[1] != 2:
            raise ValueError("derived.l1_direction_speed=prior needs the prior wind (B, 2, T, H, W) [m/s]")
        pu, pv = prior[:, 0].to(dtype).detach(), prior[:, 1].to(dtype).detach()
        w = torch.where(mj, torch.sqrt(pu * pu + pv * pv), 0.0)
    else:
        w = so
    ang = _CappedAngle.apply(up, vp, uo.unsqueeze(0).expand_as(up), vo.unsqueeze(0).expand_as(vp), spec.polar_eps)
    calm = (up * up + vp * vp == 0) | (so == 0).unsqueeze(0)
    ad = torch.where(calm, torch.full_like(ang, math.pi / 2), ang.abs())
    term = (w.unsqueeze(0) * ad).mean(0)
    out = [torch.zeros_like(term) for _ in spec.variables]
    out[j] = term
    return torch.stack(out, 1)


def derived_loss(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    spec: DerivedLossSpec,
    *,
    time: torch.Tensor | None = None,
    distributed: bool = False,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unweighted loss with global-count normalization for DDP gradients."""
    numerator, count = derived_loss_sums(members, target, mask, spec, time=time, prior=prior)
    if distributed:
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        numerator = numerator * dist.get_world_size()
    # Fractional FM gate weights are legitimate counts; only guard zero.
    return numerator / torch.where(count > 0, count, torch.ones_like(count))


def physical_prediction_fields(
    cfg: DictConfig,
    source_variables: tuple[str, ...],
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    background: torch.Tensor | None = None,
    background_normalized: bool = True,
    residual_shift: torch.Tensor | None = None,
    ph_out: dict | None = None,
    ph_spec: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bridge model endpoints to the physical-only scorer, without a second solve.

    ``prediction`` is a direct regression output or an FM endpoint (NOT velocity).
    Physics-head outputs already expose full member winds; never add the mean a
    second time. Ordinary FM restores any prior target shift on both sides.
    """
    from vernier.data.transforms import denormalize, residual_to_absolute

    if ph_out is not None and source_variables == ("u10", "v10"):
        assert ph_spec is not None
        physical = torch.stack(ph_out["u_final"], dim=2 if prediction.ndim == 6 else 1)
        observed = ph_spec["head"].decode(target.float()) + torch.stack(ph_out["u_bg"], dim=1)
    else:

        def physical_field(z: torch.Tensor) -> torch.Tensor:
            if cfg.get("target_mode", "absolute") in ("residual", "mean_residual"):
                if background is None:
                    raise ValueError("Derived residual losses require the physical reconstruction background")
                return residual_to_absolute(
                    z.float() if residual_shift is None else z.float() + residual_shift,
                    background,
                    variables=list(source_variables),
                    dim=1,
                    hrrr_normalized=background_normalized,
                    mode=str(cfg.get("residual_mode", "nearest")),
                    resid_name=str(cfg.get("residual_stats_name", "stations_residual")),
                    hrrr_name=str(cfg.get("bg_stats_name", "hrrr_an")),
                )
            return denormalize(
                z.float(),
                str(cfg.get("target_abs_stats_name", "stations")),
                list(source_variables),
                dim=1,
            )

        physical = (
            torch.stack([physical_field(member) for member in prediction])
            if prediction.ndim == 6
            else physical_field(prediction)
        )
        observed = physical_field(target)
    if physical.ndim == 5:
        physical = physical.unsqueeze(0)
    return physical, observed


def joint_derived_inputs(
    members: torch.Tensor,
    target: torch.Tensor,
    physical_members: torch.Tensor,
    physical_target: torch.Tensor,
    mask: torch.Tensor | None,
    spec: DerivedLossSpec,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate source z-coordinates and scaled physical derived coordinates.

    No score is evaluated here. CRPS pools marginal scores over all valid source
    and derived coordinates; ES takes one joint norm per patch-time. Both reuse
    the same physical reconstruction, scales, dependency masks and named weights.
    """
    if not spec.joint or len(spec.scales) != len(spec.variables):
        raise ValueError("Integrated derived scores need a joint spec with resolved physical scales")
    dx, dy, dm = _derived_fields(physical_members, physical_target, mask, spec)
    source_valid = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool().expand_as(target)
    source_valid = source_valid & torch.isfinite(target)
    source_weights = (
        torch.ones(target.shape[1], device=dx.device, dtype=dx.dtype) if weights is None else weights.to(dx)
    )
    if source_weights.shape != (target.shape[1],):
        raise ValueError("Integrated score source weights must match the source channels")
    scale = dx.new_tensor(spec.scales).view(1, -1, 1, 1, 1)
    return (
        torch.cat((members.to(dx), dx / scale.unsqueeze(0)), dim=2),
        torch.cat((target.to(dy), dy / scale), dim=1),
        torch.cat((source_valid, dm), dim=1),
        torch.cat((source_weights, dx.new_tensor(spec.channel_weights))),
    )


def joint_derived_prediction_inputs(
    cfg: DictConfig,
    spec: DerivedLossSpec,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    weights: torch.Tensor | None = None,
    *,
    background: torch.Tensor | None = None,
    background_normalized: bool = True,
    ph_out: dict | None = None,
    ph_spec: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    physical, observed = physical_prediction_fields(
        cfg,
        spec.source_variables,
        prediction,
        target,
        mask,
        background=background,
        background_normalized=background_normalized,
        ph_out=ph_out,
        ph_spec=ph_spec,
    )
    return joint_derived_inputs(prediction, target, physical, observed, mask, spec, weights)


def derived_prediction_loss(
    cfg: DictConfig,
    spec: DerivedLossSpec,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    time: torch.Tensor | None = None,
    distributed: bool = False,
    background: torch.Tensor | None = None,
    background_normalized: bool = True,
    residual_shift: torch.Tensor | None = None,
    ph_out: dict | None = None,
    ph_spec: dict | None = None,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scalar L1/L2 objectives; fair scores must be integrated with the station term. ``prior``: the frozen prior
    wind (B, 2, T, H, W) [m/s] for ``l1_direction_speed=prior`` (else read from the physics head's ``u_mean``)."""
    if spec.joint:
        raise ValueError("Fair scores must be scored once with the source variables, never as an auxiliary loss")
    physical, observed = physical_prediction_fields(
        cfg,
        spec.source_variables,
        prediction,
        target,
        mask,
        background=background,
        background_normalized=background_normalized,
        residual_shift=residual_shift,
        ph_out=ph_out,
        ph_spec=ph_spec,
    )
    if spec.l1_direction_weight > 0 and spec.l1_direction_speed == "prior" and prior is None:
        if ph_out is None or ph_out.get("u_mean") is None:
            raise ValueError("derived.l1_direction_speed=prior needs a physics-head prior (ph_out['u_mean'])")
        prior = torch.stack(ph_out["u_mean"], dim=1)
    return derived_loss(physical, observed, mask, spec, time=time, distributed=distributed, prior=prior)
