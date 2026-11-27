"""Solar geometry — cosine of the solar zenith angle.

One zenith computation for the physics side (the learned stability alpha, the skin-temperature
head). (The model-side ``SolarInsolationEmbedder`` in ``vernier/models/embed.py`` learns its own
embedding from raw ``lat``/``doy`` scalars and does not compute a zenith angle.)

Units contract: ``lat``/``lon`` in DEGREES (lon east-positive), ``doy`` in
[1, 366], ``hour_utc`` in [0, 24) fractional hours. All arguments broadcast
against each other (typically per-sample ``(B,)`` scalars, or ``(B, 1, 1, 1, 1)``
against field-shaped tensors).
"""

from __future__ import annotations

import math

import torch


def cos_solar_zenith(
    lat_deg: torch.Tensor,
    lon_deg: torch.Tensor,
    doy: torch.Tensor,
    hour_utc: torch.Tensor,
) -> torch.Tensor:
    """cos(solar zenith), NOT clamped — negative values mean the sun is below the
    horizon (night). Standard low-precision astronomy (declination from the
    cosine formula, true-solar-time from longitude, no equation-of-time term —
    it omits ±15 min):

        decl  = -23.44 deg * cos(2*pi * (doy + 10) / 365)
        h_sol = hour_utc + lon_deg / 15            (local solar hour)
        H     = 15 deg * (h_sol - 12)              (hour angle)
        cos_z = sin(lat) sin(decl) + cos(lat) cos(decl) cos(H)
    """
    d2r = math.pi / 180.0
    lat = lat_deg.float() * d2r
    decl = -23.44 * d2r * torch.cos(2.0 * math.pi * (doy.float() + 10.0) / 365.0)
    h_sol = hour_utc.float() + lon_deg.float() / 15.0
    hour_angle = (h_sol - 12.0) * 15.0 * d2r
    return torch.sin(lat) * torch.sin(decl) + torch.cos(lat) * torch.cos(decl) * torch.cos(hour_angle)
