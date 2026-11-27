"""WindNinja's terrain-aware solar geometry — Path A fidelity items.

Replaces the flat-surface ``sinPsi = cos(zenith)`` simplification in the WN
stability/energy-budget ports with what the C++ actually computes (``Solar`` /
``solpos`` + ``Shade`` in firelab/windninja):

* ``solar_azimuth`` — sun azimuth from north, clockwise-positive-east, using the
  same low-precision declination/hour-angle conventions as
  :func:`vernier.physics.solar.cos_solar_zenith` (one shared convention, one shared
  error budget).
* ``slope_corrected_sinpsi`` — incidence of the beam on the LOCAL SLOPE
  (``cos(theta_i) = cosS cosZ + sinS sinZ cos(az_sun - aspect)``, clamped at 0)
  with a batched TERRAIN SHADING ray-march: a cell is shaded when the elevation
  angle to any up-sun sample exceeds the sun's elevation (WindNinja's ``Shade``
  does the same march cell-by-cell on the CPU).

Simplifications vs the C++ (documented): a fixed logarithmic set of up-sun
sample distances (default 16 samples to ~3 km) instead of an exact DDA march to
the DEM edge — horizon effects beyond a few km matter only within minutes of
sunrise/sunset, where Qsw is negligible anyway; ``grid_sample`` border padding
treats off-crop terrain as edge-valued.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["solar_azimuth", "slope_corrected_sinpsi", "wn_surface_props"]


def solar_azimuth(
    lat_deg: torch.Tensor,
    lon_deg: torch.Tensor,
    doy: torch.Tensor,
    hour_utc: torch.Tensor,
) -> torch.Tensor:
    """Sun azimuth [rad] from NORTH, clockwise (east = +pi/2), same conventions
    as ``cos_solar_zenith`` (declination cosine formula, longitude solar time)."""
    d2r = math.pi / 180.0
    lat = lat_deg.float() * d2r
    decl = -23.44 * d2r * torch.cos(2.0 * math.pi * (doy.float() + 10.0) / 365.0)
    h_sol = hour_utc.float() + lon_deg.float() / 15.0
    hh = (h_sol - 12.0) * 15.0 * d2r
    # horizontal sun vector components (unit up to a common positive factor):
    east = -torch.cos(decl) * torch.sin(hh)  # afternoon (hh > 0) -> sun in the west
    north = torch.sin(decl) * torch.cos(lat) - torch.cos(decl) * torch.sin(lat) * torch.cos(hh)
    return torch.atan2(east, north)


def slope_corrected_sinpsi(
    elevation_m: torch.Tensor,
    dx: float,
    cos_zen: torch.Tensor,
    az_sun: torch.Tensor,
    n_steps: int = 16,
    max_dist_m: float = 3000.0,
) -> torch.Tensor:
    """WindNinja-style ``sinPsi``: beam incidence on the local slope, zeroed where
    terrain shading blocks the sun.

    ``elevation_m`` (N, 1, H, W) [m]; ``cos_zen``/``az_sun`` per-sample scalars
    broadcastable to (N, 1, 1, 1). Returns (N, 1, H, W) in [0, 1]."""
    n, _, h, w = elevation_m.shape
    ele = elevation_m.float()
    # slope/aspect from central differences (replicate edges)
    ep = F.pad(ele, (1, 1, 1, 1), mode="replicate")
    hx = 0.5 * (ep[..., 1:-1, 2:] - ep[..., 1:-1, :-2]) / float(dx)  # d h / d east
    hy = 0.5 * (ep[..., 2:, 1:-1] - ep[..., :-2, 1:-1]) / float(dx)  # d h / d north (y ascending north)
    slope = torch.atan(torch.sqrt(hx.square() + hy.square()))
    aspect = torch.atan2(-hx, -hy)  # downslope azimuth from north, east-positive

    cz = torch.broadcast_to(cos_zen.float(), (n, 1, 1, 1))
    az = torch.broadcast_to(az_sun.float(), (n, 1, 1, 1))
    sin_zen = (1.0 - cz.square()).clamp_min(0.0).sqrt()
    cos_inc = torch.cos(slope) * cz + torch.sin(slope) * sin_zen * torch.cos(az - aspect)
    sin_psi = cos_inc.clamp_min(0.0)

    # --- terrain shading: elevation angle to up-sun samples vs sun elevation ---
    if n_steps > 0:
        tan_elev_sun = (cz / sin_zen.clamp_min(1e-3)).clamp(-10.0, 10.0)  # tan of solar elevation
        # normalized grid coords: x right (west->east = increasing w), y down; our
        # rows ascend NORTH in y-coords, so +north = -grid_y direction.
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=ele.device),
            torch.linspace(-1.0, 1.0, w, device=ele.device),
            indexing="ij",
        )
        base = torch.stack([xs, ys], dim=-1).expand(n, h, w, 2)
        e_hat = torch.sin(az).view(n, 1, 1, 1)  # east component of up-sun direction
        n_hat = torch.cos(az).view(n, 1, 1, 1)
        shaded = torch.zeros((n, 1, h, w), dtype=torch.bool, device=ele.device)
        dists = torch.logspace(math.log10(2.0 * dx), math.log10(max_dist_m), n_steps, device=ele.device)
        for dist in dists:
            off_x = (e_hat * dist / (0.5 * w * dx)).squeeze(1)  # grid units
            off_y = (-n_hat * dist / (0.5 * h * dx)).squeeze(1)  # +north = -grid y
            gg = base + torch.stack([off_x.expand(n, h, w), off_y.expand(n, h, w)], dim=-1)
            ele_up = F.grid_sample(ele, gg, mode="bilinear", padding_mode="border", align_corners=True)
            shaded |= (ele_up - ele) / dist > tan_elev_sun
        sin_psi = torch.where(shaded, torch.zeros_like(sin_psi), sin_psi)
    return sin_psi


def wn_surface_props(z0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pixel (albedo, bowen, cg) from the roughness length, using WindNinja's
    surface-property classes (ninja.cpp:4095ff — forest 0.10/1.0/0.15, urban/shrub
    0.18/1.5/0.25, grass/barren 0.30/1.0/0.15). z0 is the class proxy we carry
    (the NLCD child ships z0, not the class id); tier thresholds follow the
    z0 = 0.1 x canopy-height convention the C++ uses."""
    z = z0.float()
    forest = z >= 0.5
    shrub = (z >= 0.1) & (z < 0.5)
    albedo = torch.where(forest, 0.10, torch.where(shrub, 0.18, 0.30))
    bowen = torch.where(forest, 1.0, torch.where(shrub, 1.5, 1.0))
    cg = torch.where(forest, 0.15, torch.where(shrub, 0.25, 0.15))
    return albedo, bowen, cg
