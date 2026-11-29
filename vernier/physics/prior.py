"""The differentiable wind prior.

``compute_wind_prior`` takes PHYSICAL m/s and returns PHYSICAL m/s. Residualization and z-scoring
are the caller's job (``vernier.prior_spec.build_prior_spec``); nothing here touches a stats table.

Pipeline:
  1. interp   the coarse background wind on the fine grid, with the run's ``residual_mode`` so the
              prior and the residual target share one baseline operator
              (:func:`construct_wind_preprojection`).
  2. solve    the 3-D terrain-following mass-consistent projection
              (:func:`vernier.physics.projection3d.mass_project_mesh`), forced by the terrain the
              background cannot resolve, on a padded domain (:func:`project_wind`). Two solvers:
              ``mass`` (the projection alone) and ``lfsmom<N>`` (the projection followed by N
              rounds of layered upwind advection with surface drag, each re-projected).
  3. speed    the bulk speed factor ``exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0))``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.nn.functional as F

from vernier.physics.projection3d import _sigma_geometry, advect_step, mass_project_mesh

if TYPE_CHECKING:
    from vernier.data.wind_frame import WindRotation

# ``phys_head.solver`` values.
SOLVER_MODES: tuple[str, ...] = ("mass", "lfsmom2")


def solver_knobs(mode: str) -> dict:
    """The ``prior.momentum_*`` values of a ``phys_head.solver`` mode: ``mass`` runs no momentum
    round; ``lfsmom<N>`` runs N rounds with the surface drag at its physical scale over a 10 m
    surface layer. Raises ``KeyError`` for a mode outside :data:`SOLVER_MODES`."""
    mode = str(mode)
    if mode not in SOLVER_MODES:
        raise KeyError(f"unknown solver mode {mode!r}: expected one of {list(SOLVER_MODES)}")
    if mode == "mass":
        return {"momentum_iters": 0, "momentum_drag": 0.0, "momentum_drag_h": 10.0}
    return {"momentum_iters": int(mode[len("lfsmom") :]), "momentum_drag": 1.0, "momentum_drag_h": 10.0}


def gauss_blur_hw(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on the trailing (H, W) dims, replicate-padded,
    differentiable. sigma in pixels of t's own grid; sigma <= 0 returns t."""
    if sigma <= 0:
        return t
    k = int(max(3, 2 * round(3 * sigma) + 1))
    xs = torch.arange(k, device=t.device, dtype=torch.float32) - (k - 1) / 2
    g1 = torch.exp(-0.5 * (xs / float(sigma)) ** 2)
    g1 = (g1 / g1.sum()).view(1, 1, 1, k)
    *lead, h, w = t.shape
    f = t.reshape(-1, 1, h, w).float()
    f = F.pad(f, (k // 2, k // 2, 0, 0), mode="replicate")
    f = F.conv2d(f, g1)
    f = F.pad(f, (0, 0, k // 2, k // 2), mode="replicate")
    f = F.conv2d(f, g1.transpose(-1, -2))
    return f.reshape(*lead, h, w).to(t.dtype)


def solve_terrain_anomaly(elevation_m: torch.Tensor, dx: float, l_coarse: float) -> torch.Tensor:
    """``h - box(h, l_coarse)`` [m], the terrain the wind solve is forced with — the thermo dh box
    (:func:`vernier.physics.thermo.smooth_elevation`) but with ODD-REFLECTION padding (``2 h_edge - h_mirror``)
    instead of replicate: a plane is exactly its own box mean, so a uniform regional slope gives a zero
    anomaly all the way to the field's edge (replicate padding leaves a ±39 m dip/bump within the box
    half-width of the edge of a 10 % plane, which the solve turns into a tile-wide speed gradient)."""
    from vernier.physics.thermo import _box_size

    k = _box_size(dx, l_coarse)
    if k <= 1:
        return torch.zeros_like(elevation_m, dtype=torch.float32)
    *lead, h, w = elevation_m.shape
    x = elevation_m.float().reshape(-1, 1, h, w)
    p = k // 2
    if p >= min(h, w):
        raise ValueError(f"solve_terrain_anomaly: box half-width {p} px >= field size {h}x{w}")
    xp = 2.0 * F.pad(x, (p, p, p, p), mode="replicate") - F.pad(x, (p, p, p, p), mode="reflect")
    sm = F.avg_pool2d(F.avg_pool2d(xp, kernel_size=(k, 1), stride=1), kernel_size=(1, k), stride=1)
    return (x - sm).reshape(*lead, h, w)


def upsample_hw(t: torch.Tensor, hw: tuple[int, int], mode: str = "nearest") -> torch.Tensor:
    """Spatially upsample the last two dims to ``hw`` — semantics IDENTICAL to
    ``vernier.data.transforms._upsample_hw`` (nearest = block replication;
    bilinear/bicubic with ``align_corners=False``). Reimplemented here (same
    F.interpolate call) so ``vernier.physics`` stays importable without torchvision;
    tests pin the two against each other when torchvision is available."""
    if mode not in ("nearest", "bilinear", "bicubic"):
        raise ValueError(f"upsample mode must be 'nearest', 'bilinear', or 'bicubic', got {mode!r}")
    *lead, h, w = t.shape
    kw = {} if mode == "nearest" else {"align_corners": False}
    up = F.interpolate(t.float().reshape(-1, 1, h, w), size=tuple(hw), mode=mode, **kw)
    return up.reshape(*lead, *tuple(hw))


class ConstructAux(TypedDict):
    """What :func:`project_wind` needs from the construction: the interpolated background (the
    speed feature of the learned alpha) and the skin-air temperature contrast on the fine grid
    (None unless both temperatures are given)."""

    u_i: torch.Tensor
    v_i: torch.Tensor
    dtemp: torch.Tensor | None


def interp_background(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    hw: tuple[int, int],
    upsample_mode: str = "nearest",
) -> tuple[torch.Tensor, torch.Tensor]:
    """The background wind on the fine grid ``hw``: interpolated with ``upsample_mode``, or passed
    through (``.float()`` only) when it is already on that grid."""
    tgt_hw = (int(hw[0]), int(hw[1]))
    u_i = u_lr.float() if tuple(u_lr.shape[-2:]) == tgt_hw else upsample_hw(u_lr, tgt_hw, upsample_mode)
    v_i = v_lr.float() if tuple(v_lr.shape[-2:]) == tgt_hw else upsample_hw(v_lr, tgt_hw, upsample_mode)
    return u_i, v_i


@dataclass
class WindPriorConfig:
    """Free parameters of the wind prior, mirrored 1:1 by the ``prior:`` config node. The calibrated
    scalars (``H0``, ``proj3d_alpha``, ``speed_k0``, ``speed_k1``) are fitted once against station
    observations and pinned in the configs; they are never fitted during training.

    The calibrated fields accept a python float or a 0-dim torch tensor with requires_grad (a
    calibration differentiates the whole pipeline with respect to them)."""

    H0: float = 1500.0  # [m] lid CLEARANCE above the highest terrain of the solve domain — CALIBRATED
    # (z_top = max(h) + H0)
    proj3d_layers: int = 3  # sigma layers between the terrain and the lid
    proj3d_vgrowth: float = 1.0  # geometric vertical stretch dz_k = dz_0 * vgrowth^k; > 1 thins the layers near
    # the ground, where the 10 m wind lives. Differentiable.
    proj3d_alpha: float = 1.0  # vertical / horizontal adjustment ratio of the solve — CALIBRATED.
    # alpha -> 0: blocked flow deflects HORIZONTALLY around terrain; alpha -> inf: mass escapes VERTICALLY
    # (flow over). Used under alpha_source='fixed'; a learned alpha replaces it.
    proj3d_iters: int = 200  # CG iteration cap of the solve
    proj3d_tol: float = 1e-4  # CG relative-residual stop (per batch element)
    proj3d_anom_l: float = 3000.0  # [m] box width of the terrain anomaly h - box(h, proj3d_anom_l) the solve is
    # forced with (plus the tile mean): only terrain the 3 km background cannot see forces the solve, so a regional
    # slope the background already resolves does not turn into a tile-wide speed gradient.
    proj3d_remove: str = "full"  # WHICH divergence the mass solve removes. full = the whole 3-D divergence of the
    # interpolated wind, including the 3 km background's own (fronts, sea breezes, a cyclone's inflow); that
    # correction grows with distance from the domain centre, so neighbouring tiles disagree. terrain = only the
    # terrain-induced part: the same solve run twice, on the real terrain and on flat terrain at the tile-mean
    # elevation with the same mean column depth, and the difference of the two corrections added to the
    # interpolated wind, so the background's own divergence is kept. Twice the solve cost; mass solver only.
    proj3d_terrain_sigma_px: float = 0.0  # Gaussian sigma [fine px] on the terrain the SOLVE sees (after the anomaly /
    # padding). The 100 m DEM has knife-edge crests 1-2 px wide and the potential-flow solve puts the whole crest
    # speed-up on them; real 10 m flow separates and mixes at that scale, so ~1-1.5 px keeps ridges and valleys but
    # spreads the speed-up over the crest. 0 = off.
    proj3d_pad_px: int = 0  # grow the solve domain by this many px a side and crop the result back, so the
    # lambda = 0 lateral boundary sits off the tile. Terrain from the terrain halo when one is passed (its margin
    # must be >= the pad), else replicate; the winds are replicate-padded. 0 = off.
    momentum_iters: int = 0  # momentum rounds after the mass solve: advect every sigma layer with its own wind
    # (projection3d.advect_step) and re-project the full column, carrying the vertical velocity between rounds.
    # 0 = the mass solver. The surface output is the column's own bottom layer. Cost: (1 + momentum_iters) solves.
    momentum_c: float | torch.Tensor = 0.5  # advection pseudo-step as a FRACTION of a pixel along the local
    # streamline (tau = c dx / max(|U|, momentum_floor)); dimensionless, c < 1 keeps the iteration stable.
    momentum_floor: float = 0.5  # tau denominator floor [m/s]: caps the pseudo-step in calm air
    momentum_drag: float = 0.0  # surface-drag multiplier of the momentum rounds: the sink
    # -tau * momentum_drag * Cd / momentum_drag_h * |U| u on the sigma layers whose centre lies within momentum_drag_h
    # above ground (the bottom layer always). 0 = off; 1 = the physical scale.
    momentum_drag_h: float = 10.0  # [m] depth of the layer the drag acts on
    alpha_source: str = "fixed"  # fixed | learned. fixed: the scalar proj3d_alpha. learned: an AlphaNet
    # (vernier/physics/alpha_net.py) maps the per-pixel atmospheric state (dtemp, slope, cos_zen, cloud, speed) to
    # alpha; needs the lat / lon / doy / hour meta, and the dtemp channel is zero-filled when absent.
    alpha_net: object | None = None  # the AlphaNet module for alpha_source='learned' (set in code: a module
    # cannot come from YAML)
    speed_k0: float | torch.Tensor = 0.0  # BULK SPEED FACTOR: the delivered wind is scaled by
    speed_k1: float | torch.Tensor = 0.0  # exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0)) after the solve — the
    # station speed bias of the 3 km background (10 m winds run fast, most at night) gets its own two scalars, so
    # the structure parameters (proj3d_alpha, H0) are not bent to slow the wind. Uniform per pixel up to the 3 km
    # dtemp field: it changes no fine-scale structure. Both 0 = off. dtemp absent -> exp(speed_k0) only. CALIBRATED.
    stab_dT0: float = 3.0  # [K] sensitivity scale of the stability tanh (a shape constant, not calibrated)

    def __post_init__(self) -> None:
        if int(self.proj3d_layers) < 2:
            raise ValueError(f"prior.proj3d_layers must be >= 2, got {self.proj3d_layers}")
        if int(self.proj3d_iters) < 1:
            # a 0-iteration CG returns zeros: the projection would silently do nothing
            raise ValueError(f"prior.proj3d_iters must be >= 1, got {self.proj3d_iters}")
        if self.proj3d_remove not in ("full", "terrain"):
            raise ValueError(f"prior.proj3d_remove must be full|terrain, got {self.proj3d_remove!r}")
        if int(self.momentum_iters) < 0:
            raise ValueError(f"prior.momentum_iters must be >= 0, got {self.momentum_iters}")
        if self.proj3d_remove == "terrain" and int(self.momentum_iters) != 0:
            raise ValueError("prior.proj3d_remove=terrain is implemented for the mass solver (momentum_iters=0)")
        if float(self.proj3d_anom_l) <= 0.0:
            raise ValueError(f"prior.proj3d_anom_l must be > 0 m, got {self.proj3d_anom_l}")
        if float(self.proj3d_terrain_sigma_px) < 0:
            raise ValueError(f"prior.proj3d_terrain_sigma_px must be >= 0, got {self.proj3d_terrain_sigma_px}")
        if int(self.proj3d_pad_px) < 0:
            raise ValueError(f"prior.proj3d_pad_px must be >= 0, got {self.proj3d_pad_px}")
        if self.alpha_source not in ("fixed", "learned"):
            raise ValueError(f"prior.alpha_source must be fixed|learned, got {self.alpha_source!r}")
        if self.alpha_source == "learned" and self.alpha_net is None:
            raise ValueError("prior.alpha_source='learned' needs an AlphaNet on prior.alpha_net")
        if float(self.momentum_drag) < 0.0:
            raise ValueError(f"prior.momentum_drag must be >= 0, got {self.momentum_drag}")
        if int(self.momentum_iters) > 0 and float(self.momentum_drag) > 0.0 and float(self.momentum_drag_h) <= 0:
            raise ValueError(f"prior.momentum_drag_h must be > 0 m under momentum drag, got {self.momentum_drag_h}")


def construct_wind_preprojection(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    hw: tuple[int, int],
    upsample_mode: str = "nearest",
    t2m: torch.Tensor | None = None,
    skin_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ConstructAux]:
    """The wind the projection starts from: the background on the fine grid, plus the
    intermediates :func:`project_wind` needs. ``compute_wind_prior`` is this followed by
    :func:`project_wind`.

    Args (units in brackets):
      u_lr, v_lr     (..., h, w)   background wind [m/s], coarse OR already-fine grid (upsampled
                                   to ``hw`` iff the spatial dims differ, with ``upsample_mode``
                                   == the run's ``residual_mode``).
      hw                           fine grid shape.
      t2m, skin_t    (..., h, w)   2 m air / surface skin temperature [K], coarse OR fine
                                   (upsampled like the wind). Their contrast
                                   ``dtemp = skin_t - t2m`` feeds the learned alpha and the
                                   speed factor; None unless BOTH are passed.

    Returns ``(u, v, aux)`` with ``aux = {u_i, v_i, dtemp}``; ``u``/``v`` are copies of
    ``u_i``/``v_i``, so a caller may add a correction to them without changing ``aux``."""
    tgt_hw = (int(hw[0]), int(hw[1]))
    u_i, v_i = interp_background(u_lr, v_lr, tgt_hw, upsample_mode)
    dtemp = None
    if t2m is not None and skin_t is not None:
        st = skin_t.float() if tuple(skin_t.shape[-2:]) == tgt_hw else upsample_hw(skin_t, tgt_hw, upsample_mode)
        at = t2m.float() if tuple(t2m.shape[-2:]) == tgt_hw else upsample_hw(t2m, tgt_hw, upsample_mode)
        dtemp = st - at
    return u_i.clone(), v_i.clone(), ConstructAux(u_i=u_i, v_i=v_i, dtemp=dtemp)


def compute_wind_prior(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    elevation_m: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: WindPriorConfig,
    upsample_mode: str = "nearest",
    meta: dict[str, torch.Tensor] | None = None,
    t2m: torch.Tensor | None = None,
    skin_t: torch.Tensor | None = None,
    diag: dict | None = None,
    rotation: WindRotation | None = None,
    elevation_halo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PHYSICAL m/s wind prior at ``hw`` on the fine grid: the interpolated background
    (:func:`construct_wind_preprojection`, which documents the wind and temperature args) followed
    by the solve and the speed factor (:func:`project_wind`, which documents ``elevation_m``,
    ``meta``, ``diag`` and ``elevation_halo``).

    ``rotation`` (a :class:`vernier.data.wind_frame.WindRotation`, ``hrrr_wind_frame: earth``): the
    wind inputs are EARTH-relative; they are rotated to the GRID frame the solve differentiates in,
    and the solved wind is rotated back to earth. ``None`` = grid frame throughout."""
    if rotation is not None:
        u_lr, v_lr = rotation.to_grid(u_lr, v_lr)
    u, v, aux = construct_wind_preprojection(u_lr, v_lr, hw, upsample_mode=upsample_mode, t2m=t2m, skin_t=skin_t)
    u, v = project_wind(
        u,
        v,
        elevation_m,
        hw,
        dx,
        cfg,
        u_i=aux["u_i"],
        v_i=aux["v_i"],
        dtemp=aux["dtemp"],
        meta=meta,
        diag=diag,
        elevation_halo=elevation_halo,
    )
    if rotation is not None:
        u, v = rotation.to_earth(u, v)
    return u, v


def _apply_speed_factor(
    u: torch.Tensor, v: torch.Tensor, cfg: WindPriorConfig, dtemp: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bulk speed factor ``exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0))`` (WindPriorConfig.speed_k0/k1) on the
    delivered wind: a positive scalar field, so it commutes with the earth/grid rotation and leaves directions and the
    fine structure's shape untouched. Both 0 = no-op. Applied at the END of :func:`project_wind`, the ONE function
    both the prior (compute_wind_prior) and the physics head (WindPhysicsHead.solve, the training mean) call."""
    k0, k1 = cfg.speed_k0, cfg.speed_k1
    if not (torch.is_tensor(k0) or torch.is_tensor(k1) or float(k0) != 0.0 or float(k1) != 0.0):
        return u, v
    lg = torch.as_tensor(k0, dtype=u.dtype, device=u.device)
    if dtemp is not None:
        lg = lg + torch.as_tensor(k1, dtype=u.dtype, device=u.device) * torch.tanh(
            torch.broadcast_to(dtemp.float(), u.shape) / float(cfg.stab_dT0)
        )
    f = torch.exp(lg)
    return u * f, v * f


def project_wind(
    u: torch.Tensor,
    v: torch.Tensor,
    elevation_m: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: WindPriorConfig,
    *,
    u_i: torch.Tensor,
    v_i: torch.Tensor,
    dtemp: torch.Tensor | None = None,
    meta: dict[str, torch.Tensor] | None = None,
    diag: dict | None = None,
    elevation_halo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mass-consistent solve (+ the momentum rounds under ``momentum_iters > 0``) and the bulk
    speed factor: the FINAL dense operation on every delivered field, shared by the prior and the
    physics head.

    ``u``/``v`` are the wind [m/s] on the fine grid ``hw`` the solve starts from; ``u_i``/``v_i``/
    ``dtemp`` are :func:`construct_wind_preprojection`'s ``aux`` (the interpolated background: the
    speed feature of the learned alpha; the skin-air contrast: its stability feature and the speed
    factor's driver). ``elevation_m`` is the terrain elevation [m], broadcastable to the wind;
    ``dx`` the grid spacing [m].

    ``meta`` = ``{'lat', 'lon', 'doy', 'hour'}`` per-sample scalars (hour in UTC), broadcastable to
    the leading dims: required under ``alpha_source='learned'`` (the solar zenith feature).

    ``diag`` (optional dict) receives convergence telemetry from the FINAL solve —
    ``cg_iters`` / ``cg_rel_res`` (:func:`vernier.physics.projection3d.mass_project_mesh`) —
    plus ``mom_rounds`` / ``mom_rel_change`` describing the momentum rounds.

    ``elevation_halo`` (optional, physical m, ``(..., H+2m, W+2m)``): the same terrain grown by a
    margin ``m`` (the loader's ``terrain_halo``). The anomaly box and the padded solve domain then
    see real terrain instead of replicate padding. Its core is overwritten with ``elevation_m``."""
    tgt_hw = (int(hw[0]), int(hw[1]))
    ele = torch.broadcast_to(elevation_m.float(), u.shape)
    alpha: float | torch.Tensor = cfg.proj3d_alpha
    if cfg.alpha_source == "learned":
        # Per-pixel alpha from the AlphaNet. Gradients reach the net through the solve's implicit-diff dL/dalpha.
        if meta is None or any(k not in meta for k in ("lat", "lon", "doy", "hour")):
            raise ValueError("compute_wind_prior: alpha_source='learned' needs meta = {lat, lon, doy, hour}")
        from vernier.physics.alpha_net import build_alpha_features
        from vernier.physics.solar import cos_solar_zenith

        speed10 = torch.sqrt(u_i.square() + v_i.square())
        cz_l = cos_solar_zenith(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
        sp_flat = speed10.reshape(-1, 1, *tgt_hw)
        dt_l = torch.broadcast_to(dtemp, speed10.shape).reshape(-1, 1, *tgt_hw) if dtemp is not None else None
        feats = build_alpha_features(sp_flat, elevation_m, dx, cz_l.reshape(-1, 1, 1, 1), dtemp=dt_l)
        alpha = cfg.alpha_net(feats)  # type: ignore[operator]  # validated non-None in __post_init__

    # SOLVE DOMAIN: the forcing terrain (its sub-background-grid anomaly) on a domain padded by proj3d_pad_px,
    # so the lambda = 0 sides sit off the tile.
    pad = int(cfg.proj3d_pad_px)
    hh0, ww0 = tgt_hw

    def _pad_hw(x):
        if not torch.is_tensor(x) or pad == 0 or x.ndim < 2 or tuple(x.shape[-2:]) != tgt_hw:
            return x
        lead = tuple(x.shape[:-2])
        y = F.pad(x.reshape(-1, 1, hh0, ww0), (pad, pad, pad, pad), mode="replicate")
        return y.reshape(*lead, hh0 + 2 * pad, ww0 + 2 * pad)

    if elevation_halo is not None:
        hp = elevation_halo.float()
        m = (int(hp.shape[-1]) - ww0) // 2
        if int(hp.shape[-2]) != hh0 + 2 * m or int(hp.shape[-1]) != ww0 + 2 * m or m < pad:
            raise ValueError(
                f"project_wind: terrain halo {tuple(hp.shape[-2:])} does not wrap the {hh0}x{ww0} tile "
                f"with a >= proj3d_pad_px={pad} px margin"
            )
        lead = torch.broadcast_shapes(tuple(ele.shape[:-2]), tuple(hp.shape[:-2]))
        full_e = hp.expand(*lead, hh0 + 2 * m, ww0 + 2 * m).clone()
        full_e[..., m : m + hh0, m : m + ww0] = ele.expand(*lead, hh0, ww0)
    else:
        m, full_e = pad, _pad_hw(ele)
    # sub-background-grid terrain + the tile mean (the lid is max(h) + H0, so a physical
    # offset keeps H0 meaningful; the operator only sees relative heights)
    base = ele.mean(dim=(-2, -1), keepdim=True)
    full_e = solve_terrain_anomaly(full_e, dx, float(cfg.proj3d_anom_l)) + base
    o = m - pad
    ele = full_e[..., o : o + hh0 + 2 * pad, o : o + ww0 + 2 * pad]
    ele = torch.broadcast_to(ele, (*u.shape[:-2], hh0 + 2 * pad, ww0 + 2 * pad))
    u, v, alpha = _pad_hw(u), _pad_hw(v), _pad_hw(alpha)
    if float(cfg.proj3d_terrain_sigma_px) > 0:
        # smooth the solve terrain (on the padded domain when padded, so the tile edge sees real terrain)
        ele = gauss_blur_hw(ele.contiguous(), float(cfg.proj3d_terrain_sigma_px))

    def _mesh_project(uu: torch.Tensor, vv: torch.Tensor, ele_solve=None, H0_solve=None, **kw) -> tuple:
        return mass_project_mesh(
            uu,
            vv,
            ele if ele_solve is None else ele_solve,
            dx,
            n_layers=int(cfg.proj3d_layers),
            H0=cfg.H0 if H0_solve is None else H0_solve,
            alpha=alpha,
            vgrowth=cfg.proj3d_vgrowth,
            iters=int(cfg.proj3d_iters),
            tol=float(cfg.proj3d_tol),
            diag=diag,  # each solve overwrites: the telemetry describes the LAST (delivered) one
            **kw,
        )

    if int(cfg.momentum_iters) == 0:
        if cfg.proj3d_remove == "terrain":
            # Terrain-only removal: the flat-terrain solve of the same wind removes just the
            # background's own divergence; subtracting its correction keeps that divergence, so the delivered
            # correction is the terrain-induced part only. The flat tile sits at the tile-mean elevation with
            # the lid raised by max(h) - mean(h), i.e. the same mean column depth as the real solve.
            u_c, v_c = u, v
            lead = tuple(ele.shape[:-2])
            e_mean = ele.mean(dim=(-2, -1), keepdim=True)
            rise = (ele.amax(dim=(-2, -1)) - ele.mean(dim=(-2, -1))).reshape(-1)
            H0_flat = (cfg.H0.reshape(-1) if isinstance(cfg.H0, torch.Tensor) else float(cfg.H0)) + rise
            u_t, v_t = _mesh_project(u_c, v_c)
            u_f, v_f = _mesh_project(u_c, v_c, ele_solve=e_mean.expand(*lead, *ele.shape[-2:]), H0_solve=H0_flat)
            u, v = u_c + (u_t - u_f), v_c + (v_t - v_f)
        else:
            u, v = _mesh_project(u, v)
        if diag is not None:
            diag["mom_rounds"] = 0
    else:
        # Momentum rounds: alternate the advection of every layer (with its own wind) and the mass projection of
        # the full column (u3, v3, w). The vertical velocity w is carried between rounds as the column's
        # divergence reservoir, and each re-projection is WARM-STARTED with the previous multiplier.
        u_srf, v_srf, u3, v3, zl, lam_prev, w3 = _mesh_project(u, v, return_column=True)
        n_lay, hh, ww = int(u3.shape[1]), int(u3.shape[-2]), int(u3.shape[-1])
        drag3 = None
        if float(cfg.momentum_drag) > 0.0:
            # surface drag momentum_drag * Cd / momentum_drag_h [1/m], with the neutral log-law drag coefficient
            # at 10 m over a roughness length of 1 m: Cd = (kappa / ln(10 / 1))^2
            cd = (0.4 / torch.log(torch.tensor(10.0, device=u3.device))) ** 2
            drag_h = float(cfg.momentum_drag_h)
            drag_f = float(cfg.momentum_drag) * cd / drag_h
            # the sink belongs to the surface layer: keep it only on layers whose centre is within the drag depth
            # above ground (layer 0 always). Terrain-following layers: z_k = g + s_k D, so the per-pixel column
            # depth is (z_1 - z_0) / (s_1 - s_0) and the AGL height s_k D.
            _ds, _se, s_c = _sigma_geometry(n_lay, cfg.proj3d_vgrowth, u3.device, torch.float32)
            zl = zl.float().reshape(-1, n_lay, hh, ww)  # layer-centre heights [m]
            depth = (zl[:, 1:2] - zl[:, 0:1]) / (s_c[1] - s_c[0])
            keep = s_c.view(1, -1, 1, 1) * depth <= drag_h
            keep[:, 0] = True
            drag3 = torch.broadcast_to(drag_f, u.shape).reshape(-1, 1, hh, ww) * keep.to(torch.float32)
        rel_change = None
        for _ in range(int(cfg.momentum_iters)):
            u3_prev, v3_prev = u3, v3
            u3n, v3n = advect_step(u3, v3, dx, c=cfg.momentum_c, speed_floor=float(cfg.momentum_floor), drag=drag3)
            u_srf, v_srf, u3, v3, _zl, lam_prev, w3 = _mesh_project(
                u, v, u_col=u3n, v_col=v3n, w_col=w3, lam_init=lam_prev, return_column=True
            )
            if diag is not None:
                with torch.no_grad():
                    num = (u3 - u3_prev).square().sum((1, 2, 3)) + (v3 - v3_prev).square().sum((1, 2, 3))
                    den = (u3_prev.square().sum((1, 2, 3)) + v3_prev.square().sum((1, 2, 3))).clamp_min(1e-30)
                    rel_change = float((num / den).sqrt().max())
        if diag is not None:
            diag["mom_rounds"], diag["mom_rel_change"] = int(cfg.momentum_iters), rel_change
        u, v = u_srf, v_srf
    if pad > 0:  # crop the padded solve back to the tile
        u = u[..., pad : pad + tgt_hw[0], pad : pad + tgt_hw[1]]
        v = v[..., pad : pad + tgt_hw[0], pad : pad + tgt_hw[1]]
    return _apply_speed_factor(u, v, cfg, dtemp)
