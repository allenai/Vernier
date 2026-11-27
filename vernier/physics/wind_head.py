"""The frozen wind-physics pipeline — construction + mesh solve, ONE implementation.

The surviving recipe (wiki/physics/head/wind_head.md) is PHYSICS_MEAN: the pipeline runs
FIRST, detached, and delivers the mean —

  physics_mean : A = solve(construct(HRRR_an));  delivered = A + δ  (no solve after δ)

Every stage IS the code :func:`vernier.physics.prior.compute_wind_prior` runs
(:func:`interp_background` / :func:`construct_wind_preprojection` / :func:`project_wind`),
so a zero neural residual reproduces the calibrated yawenz physics bit-for-bit. The
vertical mesh solve — mass-only or mass+momentum, selected by ``solver_mode`` — is the
FINAL dense operation of the mean: no gains, filters or learned projections after it.
(The 2026-08 trainable-head variants — simple_1pass / proposal_1pass / 2pass, which fed
δ INTO the solve — used this same class; resurrect them from branch
andos/20260821/wf3d-runaway.)

The head owns NO learnable parameters (the physics is pinned and frozen) and is
deliberately not an ``nn.Module``. All composition happens in PHYSICAL m/s; the neural
residual is decoded with a SCALE only — never a normalization mean, since a mean added to
a correction would bias the field — and the delivered wind is encoded back into the
station-residual target space against the RAW interpolated background (:meth:`encode`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vernier.physics.prior import (
    ConstructAux,
    WindPriorConfig,
    construct_wind_preprojection,
    project_wind,
)
from vernier.physics.prior_pins import registry_modes, solver_knobs

if TYPE_CHECKING:
    from vernier.data.wind_frame import WindRotation

# The knobs `solver_mode` pins. `momentum_tol` is included even though `mode_signature`
# ignores it: the full-stack early stop is part of the mode's identity, and a preset that
# silently ran without it would not be the calibrated recipe.
_SOLVER_KNOBS = (
    "momentum_iters",
    "momentum_tol",
    "momentum_scheme",
    "momentum_visc",
    "momentum_drag",
    "momentum_drag_h",
    "momentum_layers",
)


@dataclass
class PhysCtx:
    """Per-batch PHYSICAL-unit context the construction/solve stages read. Tensors are
    broadcastable to the wind's leading dims, on the fine grid ``hw`` (terrain/roughness)
    or on the coarse grid (``t2m``/``skin_t``/``cloud`` — upsampled inside the stages,
    exactly as :func:`compute_wind_prior` does).

    ``rotation`` (``hrrr_wind_frame: earth``, wiki/data/wind_frame.md): the winds handed to
    :meth:`WindPhysicsHead.construct` / :meth:`WindPhysicsHead.solve` are EARTH-relative; each
    stage rotates its wind inputs to the GRID frame (the construction's slope / roughness-edge
    terms and the mesh solve differentiate along the projection axes) and its wind outputs back
    to earth. The ``aux`` intermediates stay in the grid frame. ``None`` = grid frame
    throughout (the legacy pipeline, byte-identical)."""

    elevation_m: torch.Tensor
    z0: torch.Tensor
    d: torch.Tensor
    z0_coarse: torch.Tensor
    hw: tuple[int, int]
    dx: float
    meta: dict[str, torch.Tensor] | None = None
    t2m: torch.Tensor | None = None
    skin_t: torch.Tensor | None = None
    cloud: torch.Tensor | None = None
    rotation: WindRotation | None = None
    # prior.terrain_halo: the same terrain grown by a margin (physical m), read by the padded / anomaly-forced
    # mesh solve (WindPriorConfig.proj3d_pad_px / proj3d_forcing) exactly as compute_wind_prior reads it
    elevation_halo: torch.Tensor | None = None


class WindPhysicsHead:
    """``interp`` -> ``construct`` -> ``solve``, plus the scale-only residual codec.
    Variants insert their neural residual between stages; the stages themselves are
    shared verbatim with the prior."""

    def __init__(
        self,
        cfg: WindPriorConfig,
        resid_std: tuple[float, float],
        upsample_mode: str = "bicubic",
        solver_mode: str = "fsmom2",
    ) -> None:
        if cfg.projection != "mesh":
            raise ValueError(
                f"WindPhysicsHead requires prior.projection='mesh' — the vertical mesh solvers are the only "
                f"supported final operation (the layers/unit/depth family is not a head path), got {cfg.projection!r}"
            )
        if cfg.jh_enabled:
            raise ValueError(
                "WindPhysicsHead: prior.jh_enabled=true — Jackson-Hunt is not part of the yawenz mesh "
                "construction (it is redundant under projection=mesh); pin prior.jh_enabled=false"
            )
        known = registry_modes()
        if solver_mode not in known:
            raise ValueError(
                f"phys_head.solver={solver_mode!r} has no calibrated row in configs/prior_pins.yaml "
                f"(available: {sorted(known)}) — calibrate it (scripts/calibrate_prior.py) or pick one of those"
            )
        want = solver_knobs(solver_mode)
        got = {k: getattr(cfg, k) for k in _SOLVER_KNOBS}
        bad = {k: (got[k], want[k]) for k in _SOLVER_KNOBS if type(want[k])(got[k]) != want[k]}
        if bad:
            raise ValueError(
                f"solver mode {solver_mode!r} pins { {k: want[k] for k in bad} } but the prior config carries "
                f"{ {k: got[k] for k in bad} } — select the mode with phys_head.solver, never by editing the "
                "prior.momentum_* keys directly (they would desync from the calibrated pin row)"
            )
        su, sv = float(resid_std[0]), float(resid_std[1])
        if not (su > 0.0 and sv > 0.0):
            raise ValueError(f"WindPhysicsHead: residual stds must be > 0, got ({su}, {sv})")
        self.cfg = cfg
        self.solver_mode = str(solver_mode)
        self.upsample_mode = str(upsample_mode)
        self.resid_std = (su, sv)

    # --- stages (all PHYSICAL m/s) ---

    def construct(
        self, u: torch.Tensor, v: torch.Tensor, ctx: PhysCtx
    ) -> tuple[torch.Tensor, torch.Tensor, ConstructAux]:
        """Stages 1-4: the yawenz pre-solve construction (roughness log-profile with the
        de-blocked z0c reference, plus the optional stability/diurnal/veg terms) — NO mass
        or momentum solve. Accepts the coarse background OR an already-fine field (the
        interp then folds to identity). Returns ``(u_p, v_p, aux)``: the unprojected
        physics proposal plus the intermediates :meth:`solve` needs. With ``ctx.rotation``
        the winds in and out are earth-relative and ``aux`` is grid-relative."""
        rot = ctx.rotation
        if rot is not None:
            u, v = rot.to_grid(u, v)
        u_p, v_p, aux = construct_wind_preprojection(
            u,
            v,
            ctx.elevation_m,
            ctx.z0,
            ctx.d,
            ctx.z0_coarse,
            ctx.hw,
            ctx.dx,
            self.cfg,
            upsample_mode=self.upsample_mode,
            meta=ctx.meta,
            t2m=ctx.t2m,
            skin_t=ctx.skin_t,
        )
        if rot is not None:
            u_p, v_p = rot.to_earth(u_p, v_p)
        return u_p, v_p, aux

    def solve(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        ctx: PhysCtx,
        aux: ConstructAux,
        diag: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 5: the vertical mesh mass(+momentum) solve — the FINAL dense operation on
        every delivered field. ``diag`` receives CG/momentum convergence telemetry. With
        ``ctx.rotation`` the winds in and out are earth-relative (the solve itself runs on
        grid-relative components; ``aux`` is grid-relative as :meth:`construct` left it)."""
        rot = ctx.rotation
        if rot is not None:
            u, v = rot.to_grid(u, v)
        u_s, v_s = project_wind(
            u,
            v,
            ctx.elevation_m,
            ctx.z0,
            ctx.d,
            ctx.hw,
            ctx.dx,
            self.cfg,
            u_i=aux["u_i"],
            v_i=aux["v_i"],
            dtemp=aux["dtemp"],
            u_up_i=aux["u_up_i"],
            v_up_i=aux["v_up_i"],
            blh_i=aux["blh_i"],
            meta=ctx.meta,
            t2m=ctx.t2m,
            cloud=ctx.cloud,
            diag=diag,
            elevation_halo=ctx.elevation_halo,
        )
        if rot is not None:
            u_s, v_s = rot.to_earth(u_s, v_s)
        return u_s, v_s

    # --- station-residual target space (scale-only — never a mean) ---

    def encode(self, u: torch.Tensor, v: torch.Tensor, u_bg: torch.Tensor, v_bg: torch.Tensor) -> torch.Tensor:
        """PHYSICAL (u, v) -> z-scored residual against the RAW interpolated background,
        stacked ``(B, 2, ...)`` to match the station residual target."""
        su, sv = self.resid_std
        return torch.stack([(u - u_bg) / su, (v - v_bg) / sv], dim=1)

    def decode(self, r_z: torch.Tensor) -> torch.Tensor:
        """Scale-only residual decode (``r_z`` channel-first ``(B, 2, ...)``) by the
        residual target stds. NO mean is ever added to a correction."""
        su, sv = self.resid_std
        return r_z * r_z.new_tensor([su, sv]).view(1, 2, *([1] * (r_z.ndim - 2)))
