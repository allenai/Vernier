"""WindNinja's Monin-Obukhov machinery — Path A component 2.

Ports the non-neutral vertical-profile physics from firelab/windninja:

* ``psi`` — the stability function (windProfile.cpp / cellDiurnal.cpp
  ``stability_function``): stable = the "improved" Van Ulden & Holtslag (1985)
  form ``-17(1 - exp(-0.29 z/L))``; unstable = the standard Businger-Dyer form.
* ``obukhov_length`` — the surface-energy-budget iteration from
  ``cellDiurnal::compute_Qh``: Holtslag-vanUlden net radiation
  ``Qstar = ((1-albedo)Qsw + c1 T^6 - 5.67e-8 T^4 + c2 CC)/(1+c3)``
  (c1 = 5.31e-13, c2 = 60, c3 = 0.12), sensible heat flux
  ``Qh = bowen/(1+bowen) (Qstar (1-cg) + anthropogenic)``, then the CALMET
  friction-velocity iteration (unstable) or the Van Ulden-Holtslag theta*
  iteration (stable) for ``L``.
* ``mo_psi_factor`` — the similarity profile ratio
  ``p(z) = (ln(z/z0) - psi(z/L)) / (ln(z_ref/z0) - psi(z_ref/L))``
  (windProfile.cpp ``monin_obukov``) — the non-neutral replacement for the
  neutral log-law factors in the mesh solve's ``mo_init`` column. This is the
  "stability-dependent MO Psi" the code comments have promised as v2.

Simplifications vs the C++ (documented, deliberate):

* Vectorized FIXED-ITERATION solves (default 20) instead of while-loops with
  ``stop_crit = 0.01`` — the iteration contracts fast; 20 exceeds what the
  C++ typically takes.
* Scalar surface properties (albedo/bowen/cg/anthropogenic) with WindNinja's
  forest-class defaults (ninja.cpp:4105) instead of per-cell LANDFIRE grids —
  the L sensitivity to these is far below its sensitivity to Qsw and speed.
* ``zm = z_ref`` (the input-wind height above the zero-plane), matching the
  repo's existing height convention (z_ref already above the displacement).
* Air density/heat capacity at standard pressure: ``rho = 348.4/T``,
  ``cp = 1005`` (WindNinja's air.prp table, linearized).

Everything is torch, batched, and gated off by default.
"""

from __future__ import annotations

import math

import torch

__all__ = ["psi", "obukhov_length", "mo_psi_factor", "wn_bl_height"]

_K = 0.4  # von Karman
_G = 9.81
_C1, _C2, _C3 = 5.31e-13, 60.0, 0.12  # Holtslag-vanUlden net radiation constants
_SPEED_FLOOR = 1.788  # m/s — WN's "4 mph" nocturnal u* floor (cellDiurnal.cpp)


def psi(z_over_l: torch.Tensor, stable: torch.Tensor) -> torch.Tensor:
    """WindNinja's stability function, vectorized. ``stable`` is a boolean mask
    (L >= 0). Stable: -17(1 - exp(-0.29 zeta)) (VU&H 1985). Unstable:
    Businger-Dyer ``2 ln((1+x)/2) + ln((1+x^2)/2) - 2 atan(x) + pi/2`` with
    ``x = (1 - 16 zeta)^(1/4)``."""
    zeta = z_over_l
    st = -17.0 * (1.0 - torch.exp(-0.29 * zeta.clamp_min(0.0)))
    x = (1.0 - 16.0 * zeta.clamp_max(0.0)).clamp_min(1e-6).pow(0.25)
    un = 2.0 * torch.log((1.0 + x) / 2.0) + torch.log((1.0 + x * x) / 2.0) - 2.0 * torch.atan(x) + math.pi / 2.0
    return torch.where(stable, st, un)


def obukhov_length(
    qsw: torch.Tensor,
    cloud_frac: torch.Tensor,
    air_temp: torch.Tensor,
    speed: torch.Tensor,
    z0: torch.Tensor,
    z_ref: float = 10.0,
    albedo: float | torch.Tensor = 0.1,
    bowen: float | torch.Tensor = 1.0,
    cg: float | torch.Tensor = 0.15,
    anthropogenic: float = 0.0,
    iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel Monin-Obukhov length [m] from the WindNinja energy budget.

    All inputs broadcastable; ``cloud_frac`` in [0,1], ``air_temp`` [K],
    ``speed`` the 10 m wind [m/s], ``z0`` [m]. Returns ``(L, u_star)`` with
    WN's conventions: L large (1e6) where Qh == 0; positive = stable, negative
    = unstable. ``u_star`` is the friction velocity of the selected branch.
    """
    t = air_temp.clamp(200.0, 340.0)
    cc = cloud_frac.clamp(0.0, 1.0)
    qstar = ((1.0 - albedo) * qsw + _C1 * t.pow(6) - 5.67e-8 * t.pow(4) + _C2 * cc) / (1.0 + _C3)
    qh = (bowen / (1.0 + bowen)) * (qstar * (1.0 - cg) + anthropogenic)
    spd = speed.clamp_min(_SPEED_FLOOR)
    z0c = z0.clamp_min(1e-4)
    zm = torch.as_tensor(float(z_ref), device=spd.device, dtype=torch.float32)
    ln_ratio = torch.log(zm / z0c)
    rho = 348.4 / t
    cp = 1005.0

    u_star0 = (_K * spd) / ln_ratio  # neutral first guess
    stable_true = torch.ones_like(qh, dtype=torch.bool)
    unstable_false = torch.zeros_like(qh, dtype=torch.bool)

    # --- unstable branch (Qh > 0): CALMET iteration ---
    u_star = u_star0
    l_un = torch.full_like(qh, -1e6)
    for _ in range(int(iters)):
        l_un = (-(rho * cp * t) * u_star.pow(3) / (_K * _G * qh.clamp_min(1e-3))).clamp(-1e6, -1.0)
        denom = ln_ratio - psi(zm / l_un, unstable_false) + psi(z0c / l_un, unstable_false)
        u_star = (_K * spd) / denom.clamp_min(0.1)
    l_unstable = l_un

    # --- stable branch (Qh < 0): Van Ulden-Holtslag theta* iteration ---
    d3 = (-qsw * (1.0 - albedo) + 96.0 - 60.0 * cc) / 2870.0
    u_star = u_star0
    l_st = torch.full_like(qh, 1e6)
    for _ in range(int(iters)):
        v_star = u_star / 50.0
        v2, v3 = v_star.pow(2), v_star.pow(3)
        theta_star = t * (
            ((15.0 * v2 + 6600.0 * v3).pow(2) + d3 * v2 + 1.55 * v3).clamp_min(0.0).sqrt() - 15.0 * v2 - 6600.0 * v3
        )
        l_st = (u_star.pow(2) / ((_K * _G * theta_star.clamp_min(1e-6)) / t)).clamp(1.0, 1e6)
        denom = ln_ratio - psi(zm / l_st, stable_true) + psi(z0c / l_st, stable_true)
        u_star = (_K * spd) / denom.clamp_min(0.1)
    l_stable = l_st

    big = torch.full_like(qh, 1e6)
    l_out = torch.where(qh > 0.0, l_unstable, torch.where(qh < 0.0, l_stable, big))
    # matching u* for the selected branch (needed for the ABL-height cap)
    denom = ln_ratio - psi(zm / l_out, l_out >= 0) + psi(z0c / l_out, l_out >= 0)
    u_star_out = (_K * spd) / denom.clamp_min(0.1)
    return l_out, u_star_out


def wn_bl_height(u_star: torch.Tensor, l_mo: torch.Tensor, lat_deg: torch.Tensor) -> torch.Tensor:
    """WindNinja's boundary-layer height (cellDiurnal::compute_Bl_height):
    neutral/unstable ``0.2 u*/f`` (Blackadar & Tennekes 1968), stable
    ``0.4 sqrt(u* |L| / f)`` (Zilitinkevich 1972), ``f = 1.4544e-4 |sin(lat)|``
    (clamped >= 1e-5 as an equator guard the C++ omits). The MO similarity
    profile is VALID ONLY BELOW this height — windProfile.cpp holds velocity
    constant above it; mo_psi_factor's ``bl_height`` cap reproduces that."""
    f = (1.4544e-4 * torch.sin(torch.deg2rad(lat_deg)).abs()).clamp_min(1e-5)
    neutral = 0.2 * u_star / f
    stable = 0.4 * (u_star * l_mo.abs().clamp_max(1e5) / f).clamp_min(0.0).sqrt()
    is_stable = (l_mo >= 0.0) & (l_mo < 1e5)
    return torch.where(is_stable, stable, neutral).clamp(50.0, 5000.0)


def mo_psi_factor(
    z_agl: torch.Tensor,
    z0: torch.Tensor,
    d: torch.Tensor,
    l_mo: torch.Tensor,
    z_ref: float = 10.0,
    eps: float = 1e-3,
    bl_height: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-neutral similarity profile factor ``u(z)/u(z_ref)`` — windProfile.cpp
    ``monin_obukov`` with the repo's height convention (``z_ref`` already above
    the zero-plane; layer heights subtract ``d``):

        p(z) = (ln(z_eff/z0) - psi(z_eff/L)) / (ln(zr_eff/z0) - psi(z_ref/L))

    ``l_mo`` sign selects the psi branch per pixel (WN: L >= 0 -> stable form).
    Reduces to the neutral log factor as |L| -> inf. Shapes broadcast; returns
    the factor clamped >= 0."""
    z0c = z0.clamp_min(1e-6)
    dd = d.clamp_min(0.0)
    z_above = (z_agl - dd).clamp_min(0.0)
    if bl_height is not None:
        # WindNinja's ABL cap (windProfile.cpp): the similarity law applies only
        # below the boundary-layer top; velocity is CONSTANT above (p(z) = p(BL)).
        # Without this the stable psi form grows the column without bound — the
        # measured S-ratio 3-5x explosion of the uncapped port.
        z_above = torch.minimum(z_above, bl_height.clamp_min(float(z_ref)))
    z_eff = z_above + z0c
    zr_eff = float(z_ref) + z0c
    stable = l_mo >= 0.0
    l_safe = torch.where(l_mo.abs() < 1.0, torch.sign(l_mo.clamp(-1, 1) + 1e-9) * 1.0, l_mo)
    num = torch.log(z_eff / z0c) - psi(z_eff / l_safe, stable)
    den = (torch.log(zr_eff / z0c) - psi(float(z_ref) / l_safe, stable)).clamp_min(eps)
    return (num / den).clamp_min(0.0)
