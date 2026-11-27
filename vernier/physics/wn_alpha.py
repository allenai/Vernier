"""WindNinja's cloud-cover stability alpha — an exact port (Path A, component 1).

Reproduces the alpha field WindNinja's wxModel-initialized runs use
(``Stability::Set2dWxInitializationAlpha`` + ``SetAlphaField`` in
firelab/windninja ``src/ninja/stability.cpp``): incident shortwave from the
Holtslag & van Ulden (1983) formula, a Pasquill-Gifford class from (Qsw, 10 m
wind speed, cloud cover), and the fixed class->alpha table. ``alpha`` here is
WindNinja's ``alphaH/alphaV`` — IDENTICAL semantics to the mesh solve's alpha
(stable -> small -> flow-around; their range 0.2 (F) .. 5.0 (A), neutral D = 1).

Simplifications vs the C++ (documented, deliberate):

* ``sinPsi`` uses the FLAT-surface solar elevation (``cos_solar_zenith``), not
  WindNinja's slope/aspect-corrected solpos + terrain ray-cast shading. The
  Pasquill classification buckets Qsw into three coarse day bands (>600, >350,
  >0 W/m^2), so slope correction moves the class only near band edges on steep
  slopes; shading matters most at low sun where Qsw is small in both versions.
* Per-sample scalar solar position (the crop is ~14-51 km; WindNinja also uses
  one solar position per DEM).

The mapping is PIECEWISE CONSTANT (a lookup table): gradients are zero almost
everywhere, so this is a PARITY feature, not a calibratable one — that is the
point (run WindNinja's exact stability model inside WF). Use the fixed
``proj3d_alpha`` + ``stab_alpha_k`` path when you want a calibrated alpha.

The WN table already encodes stability; do NOT stack ``stab_alpha_k`` on top
(``compute_wind_prior`` enforces that alpha_source='cloud' bypasses it).
"""

from __future__ import annotations

import torch

__all__ = ["holtslag_qsw", "pasquill_alpha", "wn_cloud_alpha"]

# Holtslag & van Ulden (1983) constants — cellDiurnal.cpp:93-96.
_A1, _A2, _B1, _B2 = 990.0, -30.0, -0.75, 3.4

# Pasquill class -> alphaH/alphaV — stability.cpp SetAlphaField.
_ALPHA = {"A": 5.0, "AB": 4.25, "B": 3.5, "BC": 2.75, "C": 2.0, "CD": 1.5, "D": 1.0, "E": 0.5, "F": 0.2}


def holtslag_qsw(cos_zen: torch.Tensor, cloud_frac: torch.Tensor) -> torch.Tensor:
    """Incident shortwave [W/m^2]: ``(a1·sinPsi + a2)·(1 + b1·CC^b2)``, clamped >= 0
    (cellDiurnal::compute_Qsw). ``sinPsi`` = sine of solar elevation = cos(zenith),
    clamped at 0 below the horizon (the shaded/at-night branch). ``cloud_frac`` in
    [0, 1]."""
    sin_psi = cos_zen.clamp_min(0.0)
    cc = cloud_frac.clamp(0.0, 1.0)
    return ((_A1 * sin_psi + _A2) * (1.0 + _B1 * cc.pow(_B2))).clamp_min(0.0)


def pasquill_alpha(qsw: torch.Tensor, speed: torch.Tensor, cloud_frac: torch.Tensor) -> torch.Tensor:
    """The exact WindNinja class table (stability.cpp SetAlphaField), vectorized.

    Day bands by insolation, night split by cloud cover; classes keyed on the 10 m
    wind speed [m/s]. Returns alpha = alphaH/alphaV, same shape as the inputs.
    """
    s = speed
    cc = cloud_frac.clamp(0.0, 1.0)

    def pick(*pairs: tuple[torch.Tensor | None, float]) -> torch.Tensor:
        # cascade of (condition, class-alpha): first true wins; last entry is the default
        out = torch.full_like(s, pairs[-1][1])
        for cond, val in reversed(pairs[:-1]):
            assert cond is not None
            out = torch.where(cond, torch.full_like(s, val), out)
        return out

    strong = pick((s < 2.0, _ALPHA["A"]), (s < 3.0, _ALPHA["AB"]), (s < 5.0, _ALPHA["B"]), (None, _ALPHA["C"]))
    moderate = pick(
        (s < 2.0, _ALPHA["AB"]),
        (s < 3.0, _ALPHA["B"]),
        (s < 5.0, _ALPHA["BC"]),
        (s < 6.0, _ALPHA["CD"]),
        (None, _ALPHA["D"]),
    )
    slight = pick((s < 2.0, _ALPHA["B"]), (s < 5.0, _ALPHA["C"]), (None, _ALPHA["D"]))
    night_cloudy = pick((s < 3.0, _ALPHA["E"]), (None, _ALPHA["D"]))
    night_clear = pick((s < 3.0, _ALPHA["F"]), (s < 5.0, _ALPHA["E"]), (None, _ALPHA["D"]))

    night = torch.where(cc > 0.5, night_cloudy, night_clear)
    out = torch.where(qsw > 600.0, strong, torch.where(qsw > 350.0, moderate, torch.where(qsw > 0.0, slight, night)))
    return out


def wn_cloud_alpha(
    cloud: torch.Tensor,
    speed10: torch.Tensor,
    cos_zen: torch.Tensor,
    cloud_is_percent: bool = True,
) -> torch.Tensor:
    """cloud (broadcastable to speed10; HRRR TCDC ships as PERCENT in our zarr —
    the store attr says units '1' but no conversion is applied at ingest) +
    10 m speed [m/s] + cos(solar zenith) -> WindNinja alpha field."""
    cc = cloud.float() / 100.0 if cloud_is_percent else cloud.float()
    cc = cc.clamp(0.0, 1.0)
    cz = torch.as_tensor(cos_zen, device=speed10.device, dtype=torch.float32)
    qsw = holtslag_qsw(torch.broadcast_to(cz, speed10.shape), torch.broadcast_to(cc, speed10.shape))
    return pasquill_alpha(qsw, speed10.float(), torch.broadcast_to(cc, speed10.shape))
