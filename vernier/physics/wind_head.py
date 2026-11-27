"""The frozen wind-physics pipeline — interpolation + solve, ONE implementation.

The physics runs FIRST, detached, and delivers the mean:

  A = solve(construct(background));  delivered = A + δ  (no solve after δ)

Every stage IS the code :func:`vernier.physics.prior.compute_wind_prior` runs
(:func:`construct_wind_preprojection` / :func:`project_wind`), so a zero neural residual
reproduces the calibrated prior bit-for-bit. The solve — mass-only or mass + momentum
rounds, selected by ``solver_mode`` — is the FINAL dense operation of the mean: no gains,
filters or learned projections after it.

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
    solver_knobs,
)

if TYPE_CHECKING:
    from vernier.data.wind_frame import WindRotation


@dataclass
class PhysCtx:
    """Per-batch PHYSICAL-unit context the construction/solve stages read. Tensors are
    broadcastable to the wind's leading dims, on the fine grid ``hw`` (terrain) or on the
    coarse grid (``t2m``/``skin_t`` — upsampled inside the stages, exactly as
    :func:`compute_wind_prior` does).

    ``rotation`` (``hrrr_wind_frame: earth``): the winds handed to
    :meth:`WindPhysicsHead.construct` / :meth:`WindPhysicsHead.solve` are EARTH-relative; each
    stage rotates its wind inputs to the GRID frame (the solve differentiates along the
    projection axes) and its wind outputs back to earth. The ``aux`` intermediates stay in the
    grid frame. ``None`` = grid frame throughout."""

    elevation_m: torch.Tensor
    hw: tuple[int, int]
    dx: float
    meta: dict[str, torch.Tensor] | None = None
    t2m: torch.Tensor | None = None
    skin_t: torch.Tensor | None = None
    rotation: WindRotation | None = None
    # prior.terrain_halo: the same terrain grown by a margin (physical m), read by the padded,
    # anomaly-forced solve exactly as compute_wind_prior reads it
    elevation_halo: torch.Tensor | None = None


class WindPhysicsHead:
    """``construct`` -> ``solve``, plus the scale-only residual codec. The stages are shared
    verbatim with the prior."""

    def __init__(
        self,
        cfg: WindPriorConfig,
        resid_std: tuple[float, float],
        upsample_mode: str = "bicubic",
        solver_mode: str = "mass",
    ) -> None:
        try:
            want = solver_knobs(solver_mode)
        except KeyError as e:
            raise ValueError(f"phys_head.solver: {e.args[0]}") from None
        got = {k: getattr(cfg, k) for k in want}
        bad = {k: (got[k], want[k]) for k in want if type(want[k])(got[k]) != want[k]}
        if bad:
            raise ValueError(
                f"solver mode {solver_mode!r} sets { {k: want[k] for k in bad} } but the prior config carries "
                f"{ {k: got[k] for k in bad} } — select the mode with phys_head.solver, never by editing the "
                "prior.momentum_* keys directly (they would desync from the solver the constants were fitted for)"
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
        """The wind the solve starts from: the background on the fine grid (an already-fine
        field passes through). Returns ``(u_p, v_p, aux)``: that wind plus the intermediates
        :meth:`solve` needs. With ``ctx.rotation`` the winds in and out are earth-relative and
        ``aux`` is grid-relative."""
        rot = ctx.rotation
        if rot is not None:
            u, v = rot.to_grid(u, v)
        u_p, v_p, aux = construct_wind_preprojection(
            u, v, ctx.hw, upsample_mode=self.upsample_mode, t2m=ctx.t2m, skin_t=ctx.skin_t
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
        """The mass (+ momentum) solve and the speed factor — the FINAL dense operation on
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
            ctx.hw,
            ctx.dx,
            self.cfg,
            u_i=aux["u_i"],
            v_i=aux["v_i"],
            dtemp=aux["dtemp"],
            meta=ctx.meta,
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
