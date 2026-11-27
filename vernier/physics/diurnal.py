"""Diurnal slope-flow parameterization (Scire-type; wiki/prior.md).

WindNinja's production runs have ``diurnal_winds = true``, so the legacy
reference contains anabatic/katabatic slope flows — ROTATIONAL structure the
interpolated HRRR lacks (the mass solve's own horizontal adjustment is
irrotational). This module carries that content in the prior with a deliberately
crude, 1-coefficient shape whose amplitude ``c_d`` is CALIBRATED against
stations/WindNinja (scripts/calibrate_prior.py):

    Q      = clamp(cos_zenith, min=0) - c_night        in [-c_night, 1]
    f(s)   = |grad h| / (1 + |grad h|^2)               saturating slope gain
    u_d    = c_d * sign(Q) * sqrt(|Q|) * f * s_dir

with ``s_dir`` the UPSLOPE unit vector for Q > 0 (daytime anabatic) and the
DOWNSLOPE unit vector for Q < 0 (nocturnal katabatic). Known honest limitation
(assessed in wiki/prior.md): real nocturnal drainage is valley-integrated and
nonlocal — this local formula under-represents it; if the calibration report's
hour-of-day slices show a nighttime gap, that is the first module to upgrade.

FLIP-SAFETY: the slope vector is derived from the ELEVATION field by central
differences — NOT from the terrain-normal channels, whose east/north components
are not sign-flipped by StreamRandomFlip (only u10/v10 are), so a normals-based
slope would break under augmentation. Elevation is a scalar field and flips
cleanly; the resulting mirrored slope flow is self-consistent with the mirrored
target/HRRR.
"""

from __future__ import annotations

import torch

from vernier.physics.projection import _central_dx, _central_dy
from vernier.physics.solar import cos_solar_zenith


def diurnal_slope_wind(
    elevation_m: torch.Tensor,
    dx: float,
    lat_deg: torch.Tensor,
    lon_deg: torch.Tensor,
    doy: torch.Tensor,
    hour_utc: torch.Tensor,
    c_d: float,
    c_night: float = 0.15,
    *,
    dtemp: torch.Tensor | None = None,
    c_temp: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diurnal slope-wind components ``(u_d, v_d)`` [m/s].

    ``elevation_m``: ``(..., H, W)`` PHYSICAL metres. ``dx``: grid spacing [m].
    ``lat_deg/lon_deg/doy/hour_utc``: per-sample scalars broadcastable against
    the leading dims (e.g. ``(B, 1, 1, 1, 1)`` against ``(B, 1, T, H, W)``).

    TWO forcings, either/both (each with its own amplitude; 0 disables):
      ``c_d``   [m/s]  the SOLAR-ZENITH proxy ``Q = clamp(cos_zenith,0) - c_night``
                       (needs lat/lon/doy/hour). Legacy driver.
      ``c_temp``[m/s / sqrt(K)] the PHYSICAL BUOYANCY driver ``Q = dtemp`` where
                       ``dtemp = skin_t - t2m`` [K] (surface-minus-air contrast):
                       ``dtemp > 0`` (surface warmer, daytime) -> anabatic/upslope,
                       ``dtemp < 0`` (surface cooler, nocturnal) -> katabatic/downslope.
                       This is what actually powers slope flow, and it inherits
                       cloud/snow/season for free (unlike zenith). Preferred when
                       ``dtemp`` is available; ``c_d`` may stay 0.

    Both branches share the saturating slope gain ``f = |grad h|/(1+|grad h|^2)``
    and the ``sign(Q)*sqrt(|Q|)`` buoyancy scaling. Flat terrain -> exactly zero.
    Returns zeros iff BOTH amplitudes are 0 (tests/physics/test_diurnal.py)."""
    cd_off = (not torch.is_tensor(c_d)) and c_d == 0.0
    ct_off = ((not torch.is_tensor(c_temp)) and c_temp == 0.0) or dtemp is None
    if cd_off and ct_off:
        z = torch.zeros_like(elevation_m.float())
        return z, z.clone()
    ele = elevation_m.float()
    gx = _central_dx(ele) / dx  # dh/dx (east)
    gy = _central_dy(ele) / dx  # dh/dy (north)
    gmag = torch.sqrt(gx.square() + gy.square())
    f = gmag / (1.0 + gmag.square())  # saturating gain in tan(beta)
    # upslope unit vector (+grad h direction); zero where flat
    inv = 1.0 / gmag.clamp_min(1e-9)
    sx, sy = gx * inv, gy * inv
    signed = torch.zeros_like(gmag)  # along-slope signed magnitude, +upslope / -downslope
    if not cd_off:
        q = cos_solar_zenith(lat_deg, lon_deg, doy, hour_utc).clamp_min(0.0) - c_night
        signed = signed + torch.sign(q) * (c_d * torch.sqrt(q.abs()) * f)
    if not ct_off:
        assert dtemp is not None  # ct_off already folds in the dtemp-is-None case
        qt = dtemp.float()
        signed = signed + torch.sign(qt) * (c_temp * torch.sqrt(qt.abs()) * f)
    flat = gmag <= 1e-9
    u_d = torch.where(flat, torch.zeros_like(signed * sx), signed * sx)
    v_d = torch.where(flat, torch.zeros_like(signed * sy), signed * sy)
    return u_d, v_d
