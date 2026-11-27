"""Roughness physics: NLCD -> (z0, d) mapping and the log-profile adjustment.

This is the module that replaces (and upgrades) WindNinja's vegetation handling.
The production WindNinja pipeline (``windninja/compute_tile_vegetation.py``)
reduces vegetation to ONE dominant NLCD class per 50 km tile — a tile-constant
roughness. Here z0/d are per-PIXEL (100 m), derived from the same NLCD source,
so roughness-transition structure (forest edges, burn scars, ag mosaics) exists
in the prior at all.

Units contract: every roughness length / displacement height is PHYSICAL metres;
every wind is PHYSICAL m/s. z-space conversions are the caller's job
(train.py ``build_prior_spec`` / the loader) — see wiki/losses.md "z-space".
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# NLCD (Annual NLCD land-cover, legacy class codes) -> (z0 [m], displacement d [m]).
#
# The three vegetated WindNinja classes are pinned to WindNinja's own constants so
# the prior reproduces the legacy reference on homogeneous tiles: grass z0=0.01,
# brush z0=0.43, trees z0=1.0 (firelab/windninja vegetation classes; the tile
# pipeline maps NLCD 41/42/43/90 -> trees, 51/52 -> brush, 71..74/81/82/95 ->
# grass — see windninja/compute_tile_vegetation.py). VERIFY against the WindNinja
# source before the calibration run and record the source file/commit here.
# Displacement d ~ 2/3 canopy height for forest (15 m canopy -> d = 10 m); the
# non-WindNinja classes (water/ice/developed/barren) use standard literature
# values (WMO/Wieringa) — WindNinja's tile pipeline never emitted those, so they
# are a pure upgrade with no legacy value to match.
NLCD_Z0_D_TABLE: dict[int, tuple[float, float]] = {
    11: (0.0002, 0.0),  # open water
    12: (0.0010, 0.0),  # perennial ice/snow
    21: (0.10, 0.0),  # developed, open space
    22: (0.35, 0.0),  # developed, low intensity
    23: (0.60, 0.0),  # developed, medium intensity
    24: (1.00, 5.0),  # developed, high intensity
    31: (0.01, 0.0),  # barren land
    41: (1.00, 10.0),  # deciduous forest      (WindNinja "trees")
    42: (1.00, 10.0),  # evergreen forest      (WindNinja "trees")
    43: (1.00, 10.0),  # mixed forest          (WindNinja "trees")
    51: (0.43, 0.0),  # dwarf scrub           (WindNinja "brush")
    52: (0.43, 0.0),  # shrub/scrub           (WindNinja "brush")
    71: (0.01, 0.0),  # grassland/herbaceous  (WindNinja "grass")
    72: (0.01, 0.0),  # sedge/herbaceous      (WindNinja "grass")
    73: (0.01, 0.0),  # lichens               (WindNinja "grass")
    74: (0.01, 0.0),  # moss                  (WindNinja "grass")
    81: (0.03, 0.0),  # pasture/hay
    82: (0.05, 0.0),  # cultivated crops
    90: (0.80, 5.0),  # woody wetlands
    95: (0.11, 0.0),  # emergent herbaceous wetlands
}
_DEFAULT_Z0_D = (0.03, 0.0)  # unknown class -> open-country default


def nlcd_to_z0_d(nlcd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map an integer NLCD class raster to ``(z0, d)`` float tensors [m], via a
    dense lookup table (vectorized; unknown codes get the open-country default).
    Used by ``scripts/make_roughness_zarr.py`` — training never sees raw NLCD."""
    codes = nlcd.long().clamp(min=0)
    n = int(max(codes.max().item(), max(NLCD_Z0_D_TABLE)) + 1)
    z0_lut = torch.full((n,), _DEFAULT_Z0_D[0], dtype=torch.float32, device=nlcd.device)
    d_lut = torch.full((n,), _DEFAULT_Z0_D[1], dtype=torch.float32, device=nlcd.device)
    for code, (z0, d) in NLCD_Z0_D_TABLE.items():
        z0_lut[code] = z0
        d_lut[code] = d
    return z0_lut[codes], d_lut[codes]


def coarse_z0_logmean(z0_fine: torch.Tensor, block: int) -> torch.Tensor:
    """Effective COARSE roughness from a fine z0 map: the log-mean aggregate
    ``exp(mean(ln z0))`` over ``block x block`` fine cells (the standard
    logarithmic blending of roughness for a homogeneous-profile approximation),
    returned ON THE FINE GRID — each fine pixel carries its parent block's
    aggregate, so the loader needs no second grid. Trailing partial blocks are
    handled by replicate-padding to a multiple of ``block``.

    v1 self-consistent stand-in for HRRR's own surface-roughness field (a
    data-only swap later, behind the same variable name — wiki/prior.md)."""
    if block < 1:
        raise ValueError(f"coarse_z0_logmean: block must be >= 1, got {block}")
    *lead, h, w = z0_fine.shape
    x = torch.log(z0_fine.float().clamp_min(1e-6)).reshape(-1, 1, h, w)
    ph, pw = (-h) % block, (-w) % block
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    x = F.avg_pool2d(x, kernel_size=block, stride=block)
    x = F.interpolate(x, scale_factor=block, mode="nearest")[..., :h, :w]
    return torch.exp(x).reshape(*lead, h, w)


def stability_factor(
    dtemp: torch.Tensor,
    stab_k: float,
    dT0: float = 3.0,
) -> torch.Tensor:
    """Bounded near-surface stability multiplier on the roughness deviation
    (dimensionless, centred on 1). WindNinja weights its vertical mass adjustment
    by a stability class; a full Monin-Obukhov Psi needs the sensible heat flux
    (forecast-only in HRRR), so this is the pragmatic bulk analogue keyed on the
    surface-air contrast ``dtemp = skin_t - t2m`` [K]:

        stab = 1 + stab_k * tanh(-dtemp / dT0)

    ``dtemp < 0`` (nocturnal, surface COOLER -> STABLE) -> ``stab > 1`` (stronger
    shear -> the per-pixel roughness slowdown/speedup is amplified); ``dtemp > 0``
    (daytime, UNSTABLE) -> ``stab < 1`` (mixing erodes the shear). ``tanh`` bounds
    it to ``1 +/- stab_k`` so it never blows up in very stable conditions (the
    classic Psi-function failure mode) and stays differentiable. ``dT0`` [K] is a
    FIXED sensitivity scale (a shape constant, not calibrated physics). Caller
    applies it as ``r_eff = 1 + (r - 1) * stab`` and MUST skip the whole term when
    ``stab_k == 0`` to keep the neutral reference bit-exact (see vernier.physics.prior).
    The result is clamped to >= 0 so ``stab_k > 1`` under strong daytime heating
    cannot go negative and FLIP the sign of the roughness deviation — the physical
    floor is "mixing fully erodes the deviation" (stab = 0), never an inversion."""
    k = stab_k if torch.is_tensor(stab_k) else torch.as_tensor(float(stab_k))
    return (1.0 + k * torch.tanh(-dtemp.float() / float(dT0))).clamp_min(0.0)


def log_profile_ratio(
    z0_fine: torch.Tensor,
    d_fine: torch.Tensor,
    z0_coarse: torch.Tensor,
    z_out: float = 10.0,
    h_b: float = 100.0,
    eps: float = 1e-3,
    coarse_d: bool = False,
) -> torch.Tensor:
    """Neutral-stability roughness speed factor (dimensionless, multiplies BOTH
    wind components — direction preserved).

    Assume the wind at the blending height ``h_b`` is horizontally homogeneous at
    the HRRR scale (the coarse profile carries the input wind from ``z_out`` up to
    ``h_b``); re-descend to ``z_out`` through the LOCAL profile with displacement:

        factor = [ln(h_b / z0_c) * ln(z_out / z0_f)]
               / [ln(z_out / z0_c) * ln((h_b - d_f) / z0_f)]

    HEIGHT CONVENTION: ``z_out`` is measured above the LOCAL ZERO-PLANE
    displacement ``d_f`` (i.e. ~above the canopy in forest) — matching
    WindNinja's vegetation-height handling of output wind height, and matching
    where forest anemometers actually sit. The naive above-ground convention
    ``z_out - d_f`` degenerates to ~zero wind wherever ``d_f >= z_out`` (every
    forest pixel at 10 m), which is useless as a prior baseline.

    ``z0_c == z0_f`` (and ``d_f == 0``) -> factor == 1 exactly; rougher-than-
    aggregate pixels slow down, smoother speed up. ``h_b`` is a CALIBRATED
    scalar (scripts/calibrate_prior.py). ``stability`` corrections
    (Monin-Obukhov Psi terms) are deliberately v2 — the diurnal module carries
    the leading stability-driven effect (slope flows).

    ``coarse_d`` (OPT-IN, default False): the coarse aggregate ``z0_coarse`` carries
    roughness but NOT displacement, so a HOMOGENEOUS-canopy tile (``z0_c == z0_f`` but
    ``d_f > 0``, e.g. a fully-forested block) returns ~1.023 instead of 1.0 — the
    numerator descends from ``h_b`` while the denominator descends from ``h_b - d_f``.
    With ``coarse_d=True`` the coarse profile subtracts ``d_f`` too (numerator uses the
    same ``h_b - d_f`` blending height), so a homogeneous tile returns EXACTLY 1.0. This
    CHANGES the baseline on homogeneous forest/developed tiles and therefore REQUIRES
    recalibration of ``a_jh`` / ``rough_gamma`` — keep it OFF (byte-identical to the
    current pinned prior) unless you re-run scripts/calibrate_prior.py.
    """
    # h_b may be a python float OR a 0-dim tensor WITH grad (scripts/calibrate_prior.py
    # fits it by Adam) — no float() casts on it below.
    z0f = z0_fine.float().clamp_min(1e-6)
    z0c = z0_coarse.float().clamp_min(1e-6)
    df = d_fine.float().clamp_min(0.0)
    hb = h_b if torch.is_tensor(h_b) else torch.as_tensor(float(h_b))
    z_eff = torch.maximum(torch.as_tensor(float(z_out)), z0f * (1.0 + eps))  # above zero-plane
    hb_eff = torch.maximum(hb - df, 2.0 * z_eff)  # blending height above zero-plane
    hb_num = hb_eff if coarse_d else hb  # opt-in: coarse profile shares the d_f-corrected height
    num = torch.log(hb_num / z0c) * torch.log(z_eff / z0f)
    den = torch.log(torch.as_tensor(float(z_out)) / z0c) * torch.log(hb_eff / z0f)
    return num / den.clamp_min(eps)
