"""Thermodynamic downscaling prior: 2 m temperature and dew point (wiki/prior.md).

The scalar-field sibling of ``compute_wind_prior`` — PHYSICAL Kelvin in, PHYSICAL
Kelvin out; residualization and z-scoring stay the CALLER's job (train.py
``build_prior_spec`` / scripts/calibrate_prior.py), so this module never touches
a stats table.

Physics (each term calibratable, each inert at 0 with a bit-exact interp
reference — the same neutral-reference contract as the wind prior):

  t2m  = t_i   - gamma_eff * dh   + cold-pool term
  td   = td_i  - gamma_td  * dh,  then capped at t2m (no supersaturation)
         (optional split: gamma_td below coarse terrain, gamma_td_up above it)

with ``t_i/td_i`` the coarse field lifted to the fine grid with the run's
``residual_mode`` (the SAME operator as the residual target's baseline) and
``dh = h_fine - smooth(h_fine)`` the sub-coarse-grid elevation anomaly: the
height the fine pixel sits above/below the terrain the coarse model actually
resolved. ``smooth`` is a separable box low-pass at the coarse model's effective
terrain scale (``l_coarse``, fixed shape constant — the calibrated gammas absorb
its amplitude error, exactly like ``jh_L_c``/``a_jh``).

  * ``gamma_eff = gamma_t + gamma_t_stab * tanh(dtemp / stab_dT0)`` — the free-air
    lapse rate bent by near-surface stability, keyed on the surface-air contrast
    ``dtemp = skin_t - t2m`` [K] (the same bulk driver as the wind prior's
    ``c_temp``/``stab_k``): daytime/unstable (dtemp > 0) steepens toward
    dry-adiabatic; nocturnal/stable (dtemp < 0) flattens and can INVERT
    (valley floors colder than ridges — the inversion sign zenith proxies miss).
  * cold pool: ``+ cold_pool_c * relu(tanh(-dtemp / stab_dT0)) * min(dh, 0)`` —
    EXTRA stable-hours cooling confined to below-coarse-terrain pixels (valleys),
    the drainage-pooling asymmetry a symmetric lapse cannot express (ridge tops
    stay near free-air at night; valleys decouple). NB near-collinear with
    ``gamma_t_stab`` at valley pixels — they separate on ridges; calibrate
    sequentially or check the grad correlation (scripts/calibrate_prior.py).
  * dew point: its own lapse ``gamma_td`` (mixing ratio falls with height much
    more slowly than temperature — canonical ~1.8 K/km vs 6.5 K/km), then the
    saturation guard ``td <= t2m``. The cap is a hard minimum: exact physics,
    subdifferentiable everywhere Adam cares about. Optional SPLIT lapse
    ``gamma_td_up`` (None = off): ``gamma_td`` then applies only where ``dh <= 0``
    (valleys) and ``gamma_td_up`` where ``dh > 0`` (ridges/peaks) — the single
    fitted lapse (~4.9 K/km, 2.7x canonical) helped valleys and hurt peaks by about
    the same amount on the 2026-10-19 50k prior-only val (wiki/physics).
  * coastal / marine layer: ``+ coast_t * exp(-dist/coast_L)`` (and ``coast_td``
    for td) — the spatially-structured NEAR-COAST mean bias of the coarse model
    (marine-layer depth / inversion errors) that a global residual mean cannot
    localize. SIGNED amplitudes, station-calibrated; driven by the static
    ``dist_coast_km`` child (ocean distance — lakes excluded;
    scripts/make_coastal_zarr.py). Motivated by the first CA calibration, where
    td station residuals anti-projected onto pure elevation terms.

FLIP-SAFETY: everything is derived from the scalar ELEVATION field; the box
low-pass uses a symmetric kernel + replicate padding, so it commutes with
spatial flips exactly (tests/physics/test_thermo.py).

TILE EDGES: the replicate padding is not terrain, so a bare tile's dh is biased within
``box_halo_px`` (15 px at 3 km / 100 m) of its edge. Under ``prior.terrain_halo`` the loader ships
the terrain with that margin (``terrain_halo``) and dh is computed on it and cropped back
(``elevation_anomaly(..., halo=)``; train.py ``prior_elevation_anomaly``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

# NLCD class -> daytime THERMAL SUSCEPTIBILITY (dimensionless, O(1), zero-ish mean over
# typical landscapes): how strongly a surface heats the 2 m air under solar forcing,
# relative to the landscape average — a Bowen-ratio-ordered heuristic (dry/sealed
# surfaces partition heat into sensible flux -> positive; evaporating/transpiring/
# water surfaces into latent flux -> negative). The prior consumes only the SUB-COARSE
# DEVIATION (lc - blockmean_3km(lc)) x a CALIBRATED amplitude, so the absolute scale
# is arbitrary — only the ORDERING is physics. Heuristic v1; refine against flux-site
# literature before trusting hard.
NLCD_THERMAL_TABLE: dict[int, float] = {
    11: -1.0,  # open water          (evaporation-dominated, thermally inert)
    12: -1.0,  # perennial ice/snow
    21: 0.5,  # developed, open space
    22: 0.7,  # developed, low intensity
    23: 0.9,  # developed, medium intensity
    24: 1.0,  # developed, high intensity (sealed, dry — urban heat)
    31: 1.0,  # barren land (dry, low heat capacity)
    41: -0.3,  # deciduous forest    (shaded, transpiring)
    42: -0.3,  # evergreen forest
    43: -0.3,  # mixed forest
    51: 0.4,  # dwarf scrub
    52: 0.4,  # shrub/scrub         (semi-arid, mostly sensible)
    71: 0.3,  # grassland/herbaceous
    72: 0.3,  # sedge/herbaceous
    73: 0.2,  # lichens
    74: 0.2,  # moss
    81: 0.0,  # pasture/hay
    82: -0.5,  # cultivated crops    (typically irrigated in CA — latent-dominated)
    90: -0.7,  # woody wetlands
    95: -0.8,  # emergent herbaceous wetlands
}
_DEFAULT_THERMAL = 0.0  # unknown class -> landscape-neutral


def nlcd_to_thermal(nlcd: torch.Tensor) -> torch.Tensor:
    """Map an integer NLCD class raster to the thermal-susceptibility float raster via
    a dense LUT (vectorized; unknown codes -> 0). Used by scripts/make_landcover_zarr.py
    — training never sees raw NLCD."""
    codes = nlcd.long().clamp(min=0)
    n = int(max(codes.max().item(), max(NLCD_THERMAL_TABLE)) + 1)
    lut = torch.full((n,), _DEFAULT_THERMAL, dtype=torch.float32, device=nlcd.device)
    for code, a in NLCD_THERMAL_TABLE.items():
        lut[code] = a
    return lut[codes]


@dataclass
class ThermoPriorConfig:
    """Free parameters of the thermo prior. The four CALIBRATED scalars —
    ``gamma_t``, ``gamma_t_stab``, ``gamma_td``, ``cold_pool_c`` — are fit by
    scripts/calibrate_prior.py (station-anchored, --fit-thermo/--fit-thermo-stab)
    and pinned in the master configs; never fit during training. Mirrored 1:1 by
    the Hydra ``prior.thermo:`` block.

    Calibrated fields accept a python float OR a 0-dim torch tensor with
    requires_grad (the calibration differentiates the pipeline w.r.t. them);
    every consumer is tensor-safe."""

    # Calibrated fields are declared `float | Tensor`: a python float in configs/training,
    # a 0-dim grad tensor during calibration (scripts/calibrate_prior.py).
    gamma_t: float | torch.Tensor = 0.0065  # free-air temperature lapse [K/m]  — CALIBRATED
    gamma_t_stab: float | torch.Tensor = 0.0  # stability bend of the lapse [K/m]; 0 = off — CALIBRATED
    # gamma_eff = gamma_t + gamma_t_stab * tanh(dtemp/stab_dT0): daytime steepens toward
    # dry-adiabatic (9.8e-3), nocturnal flattens/inverts. Needs t2m + skin_t; inert without.
    gamma_eff_max: float | None = None  # [K/m] upper cap on gamma_eff; None = uncapped
    # A super-adiabatic lapse (> 9.8e-3 K/m) survives only in the lowest tens of metres over hot
    # ground, not across the dh it is applied to here, so the daytime bend is capped. Hard
    # clamp: in the capped cells the bend gets no gradient.
    gamma_td: float | torch.Tensor = 0.0018  # dew-point lapse [K/m]             — CALIBRATED
    gamma_td_up: float | torch.Tensor | None = None  # td lapse ABOVE coarse terrain [K/m] — CALIBRATED
    # None = one lapse (gamma_td on both sides, bit-exact to before the split existed). Set:
    # td = td_i - gamma_td * min(dh, 0) - gamma_td_up * max(dh, 0), i.e. gamma_td covers the
    # valleys (dh <= 0) and gamma_td_up the ridges/peaks (dh > 0); continuous at dh = 0.
    td_valley_k: float | torch.Tensor = 0.0  # VALLEY MOISTURE [K] (2026-10-20); 0 = off — CALIBRATED
    td_valley_d: float = 150.0  # [m] its depth scale (fixed shape constant)
    # td += td_valley_k * tanh(relu(-dh) / td_valley_d): extra dew point below coarse terrain that grows ~linearly in
    # shallow valleys and SATURATES at td_valley_k in deep ones (moisture pooling / irrigated valley floors), instead of
    # a steep valley "lapse" that grows without bound (the free gamma_td fit sat at 5.8 K/km, ~3x thermodynamic).
    td_cap_grad: bool = True  # False: the td <= t2m cap uses t2m DETACHED, so td errors cannot move the t2m constants
    # through the cap during calibration (forward output identical; the 2026-10-20 thermo review H5).
    cold_pool_c: float | torch.Tensor = 0.0  # stable-hours valley cooling [K/m]; 0 = off — CALIBRATED
    # Extra cooling per metre of valley depth (dh < 0) gated by relu(tanh(-dtemp/dT0)):
    # the nocturnal drainage-pooling asymmetry. Needs t2m + skin_t; inert without.
    # NB near-collinear with gamma_t_stab on valley pixels — calibrate sequentially.
    coast_t: float | torch.Tensor = 0.0  # coastal t2m amplitude [K]; 0 = off — CALIBRATED, SIGNED
    coast_td: float | torch.Tensor = 0.0  # coastal td amplitude [K]; 0 = off — CALIBRATED, SIGNED
    # Marine-layer / coastal mean-bias terms: x += coast_x * exp(-dist_coast / coast_L).
    # The coarse model resolves the coastline at its own grid scale but carries a
    # SYSTEMATIC near-coast bias (marine-layer depth/inversion errors) that a global
    # residual mean cannot localize — this is the spatially-structured bias correction,
    # keyed on distance to the OCEAN (not lakes; scripts/make_coastal_zarr.py). Signed:
    # the calibration decides direction (canonical expectation: coast_t < 0 cooling,
    # coast_td > 0 moistening — the marine layer). Needs the `coastal` child; inert without.
    coast_L: float = 25000.0  # [m] coastal e-folding scale (fixed shape constant; the
    # amplitudes absorb scale error, like jh_L_c/a_jh — typical CA marine-layer reach)
    lc_t: float | torch.Tensor = 0.0  # land-cover thermal t2m amplitude [K]; 0 = off — CALIBRATED, SIGNED
    lc_td: float | torch.Tensor = 0.0  # land-cover thermal td amplitude [K]; 0 = off — CALIBRATED, SIGNED
    # DAY-GATED land-cover thermal contrast: x += lc_x * lc_dev * relu(tanh(dtemp/stab_dT0)),
    # where lc_dev = the SUB-COARSE deviation of the NLCD thermal-susceptibility raster
    # (lc_thermal - lc_thermal_coarse, the `landcover` child) — the coarse model already
    # resolves the 3 km-mean land cover, so only the deviation is missing structure (the
    # z0-vs-z0_coarse logic applied to heat). The dtemp gate turns the contrast on with
    # surface heating and off at night. Expected signs: lc_t > 0 (dry/sealed pixels run
    # warm), lc_td < 0 (the same pixels run dry). Needs `landcover` + `hrrr_thermo`
    # children; inert without either.
    stab_dT0: float = 3.0  # [K] tanh sensitivity scale (shape constant, NOT calibrated;
    # matches WindPriorConfig.stab_dT0 so "stable" means the same thing in both priors)
    l_coarse: float = 3000.0  # [m] coarse-model effective-terrain smoothing scale (fixed;
    # the HRRR grid step — gammas absorb the amplitude error, like jh_L_c/a_jh)
    td_cap: bool = True  # enforce td <= t2m (saturation guard) whenever both are computed

    def __post_init__(self) -> None:
        # The three fixed shape-constants are DIVISORS in the prior (dtemp / stab_dT0,
        # dist_coast / coast_L, and l_coarse sets the smoothing kernel). Zero or negative would
        # divide-by-zero / invert the physics silently — reject up front. Defaults are all > 0.
        for name in ("stab_dT0", "coast_L", "l_coarse", "td_valley_d"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"prior.thermo.{name} must be > 0, got {getattr(self, name)}")
        if self.gamma_eff_max is not None and float(self.gamma_eff_max) <= 0.0:
            raise ValueError(f"prior.thermo.gamma_eff_max must be > 0 or null, got {self.gamma_eff_max}")


def _box_size(dx: float, l_coarse: float) -> int:
    """Odd side [px] of the ``smooth_elevation`` box; 1 = no smoothing (``l_coarse <= dx``)."""
    n = int(round(float(l_coarse) / float(dx)))
    if n <= 1:
        return 1
    return n if n % 2 == 1 else n + 1


def box_halo_px(dx: float, l_coarse: float) -> int:
    """Half-width [px] of the ``smooth_elevation`` box (15 at 3000 m / 100 m): the terrain margin a
    tile needs on every side so that every in-tile pixel's box holds real terrain only. 0 when there
    is no smoothing. The loader's terrain halo (``prior.terrain_halo``) is sized from this."""
    return _box_size(dx, l_coarse) // 2


def smooth_elevation(elevation_m: torch.Tensor, dx: float, l_coarse: float) -> torch.Tensor:
    """Separable box low-pass of the fine DEM at physical scale ``l_coarse`` [m] —
    the stand-in for the coarse model's effective (resolved) terrain. Symmetric
    odd kernel + replicate padding => exactly flip-equivariant (unlike a strided
    block pooling, whose block grid shifts under a flip when H % block != 0).
    ``l_coarse <= dx`` returns the input unchanged (no sub-grid anomaly).

    NB the replicate padding is NOT terrain: within ``box_halo_px`` of the field's edge the box
    averages repeated edge pixels, so on a slope the smooth is biased (a uniform 10% plane gets
    dh = -39 m at the edge, nonzero ~14 px in). Pass a field with a real-terrain margin and crop
    back (``elevation_anomaly(..., halo=)``) to keep the tile free of it."""
    k = _box_size(dx, l_coarse)
    if k <= 1:
        return elevation_m.float()
    *lead, h, w = elevation_m.shape
    x = elevation_m.float().reshape(-1, 1, h, w)
    p = k // 2
    x = F.avg_pool2d(F.pad(x, (0, 0, p, p), mode="replicate"), kernel_size=(k, 1), stride=1)
    x = F.avg_pool2d(F.pad(x, (p, p, 0, 0), mode="replicate"), kernel_size=(1, k), stride=1)
    return x.reshape(*lead, h, w)


def elevation_anomaly(elevation_m: torch.Tensor, dx: float, l_coarse: float, halo: int = 0) -> torch.Tensor:
    """``dh = h_fine - smooth(h_fine)`` [m]: how far each fine pixel sits above
    (+) / below (-) the terrain the coarse model resolves. The single geometric
    driver of every thermo-prior term (and of the val_terrain strata).

    ``halo`` > 0: ``elevation_m`` carries a margin of ``halo`` px of real terrain on every side of
    the tile; dh is computed on the whole field and cropped back to the tile, so with
    ``halo >= box_halo_px(dx, l_coarse)`` no tile pixel's box reaches the replicate padding."""
    dh = elevation_m.float() - smooth_elevation(elevation_m, dx, l_coarse)
    if halo > 0:
        dh = dh[..., halo:-halo, halo:-halo]
    return dh


def _on(v) -> bool:
    """Tensor-safe 'knob is active' test (calibration passes 0-dim grad tensors)."""
    return torch.is_tensor(v) or float(v) != 0.0


def compute_thermo_prior(
    t_lr: torch.Tensor | None,
    td_lr: torch.Tensor | None,
    elevation_m: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: ThermoPriorConfig,
    upsample_mode: str = "nearest",
    t2m: torch.Tensor | None = None,
    skin_t: torch.Tensor | None = None,
    dist_coast_km: torch.Tensor | None = None,
    lc_dev: torch.Tensor | None = None,
    dh: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """PHYSICAL Kelvin (t2m, td) prior at ``hw`` on the fine grid.

    Args (units in brackets; z-space is the CALLER's problem):
      t_lr, td_lr    (..., h, w)   coarse-model 2 m temperature / dew point [K],
                                   coarse OR already-fine grid (upsampled to ``hw``
                                   iff spatial dims differ, with ``upsample_mode``
                                   == the run's ``residual_mode`` — non-negotiable,
                                   same contract as compute_wind_prior). Either may
                                   be None (that variable absent from the recipe);
                                   the matching output is None.
      elevation_m    (..., H, W)   terrain elevation [m], broadcastable to the
                                   fine field shape.
      t2m, skin_t    (..., h, w)   coarse 2 m air / surface skin temperature [K]
                                   (the prior-only ``hrrr_thermo`` child). Their
                                   contrast ``dtemp = skin_t - t2m`` drives
                                   ``gamma_t_stab`` and ``cold_pool_c``; both are
                                   inert unless BOTH temperatures are passed.
      dist_coast_km  (..., h, w)   distance to the OCEAN [km] (static ``coastal``
                                   child, scripts/make_coastal_zarr.py; km so the
                                   fp16 extras path never overflows). Drives the
                                   ``coast_t``/``coast_td`` marine-layer bias
                                   terms; both inert unless it is passed.
      dh             (..., H, W)   precomputed elevation anomaly [m] (broadcastable to
                                   the fine field shape), e.g. ``elevation_anomaly`` of a
                                   terrain field WITH a halo, cropped to the tile
                                   (train.py ``prior_elevation_anomaly``). None = computed
                                   here from ``elevation_m`` (replicate-padded at the edge).

    Neutral reference: with ALL knobs 0 both outputs ARE the interpolated inputs
    bit-exact. NB the ``td <= t2m`` cap engages whenever ANY t-side OR td-side
    term is active — so with every td knob at 0 but a t term on, td can still
    deviate from its baseline wherever the modified t drops below the
    interpolated td (physically intended: no supersaturation against the
    modified t). Only the fully-zero config never perturbs the baseline."""
    tgt_hw = (int(hw[0]), int(hw[1]))

    def _lift(x: torch.Tensor | None) -> torch.Tensor | None:
        if x is None:
            return None
        if tuple(x.shape[-2:]) == tgt_hw:
            return x.float()
        from vernier.physics.prior import upsample_hw

        return upsample_hw(x, tgt_hw, upsample_mode)

    t_i, td_i = _lift(t_lr), _lift(td_lr)

    coast_w = None  # exp(-dist/L) in [0,1]; 1 at the coast, ->0 inland
    if dist_coast_km is not None and (_on(cfg.coast_t) or _on(cfg.coast_td)):
        d_lift = _lift(dist_coast_km)
        assert d_lift is not None
        coast_w = torch.exp(-d_lift.clamp_min(0.0) * 1000.0 / float(cfg.coast_L))

    dtemp = None
    if t2m is not None and skin_t is not None:
        dtemp = _lift(skin_t) - _lift(t2m)  # type: ignore[operator]  # both lifted, non-None

    lc_day = None  # lc_dev x the daytime surface-heating gate; needs BOTH inputs
    if lc_dev is not None and dtemp is not None and (_on(cfg.lc_t) or _on(cfg.lc_td)):
        lcd = _lift(lc_dev)
        assert lcd is not None
        lc_day = lcd * torch.tanh(dtemp / float(cfg.stab_dT0)).clamp_min(0.0)

    t_on = t_i is not None and (
        _on(cfg.gamma_t)
        or _on(cfg.gamma_t_stab)
        or _on(cfg.cold_pool_c)
        or (coast_w is not None and _on(cfg.coast_t))
        or (lc_day is not None and _on(cfg.lc_t))
    )
    td_up_on = cfg.gamma_td_up is not None and _on(cfg.gamma_td_up)
    td_on = td_i is not None and (
        _on(cfg.gamma_td)
        or td_up_on
        or _on(cfg.td_valley_k)
        or (coast_w is not None and _on(cfg.coast_td))
        or (lc_day is not None and _on(cfg.lc_td))
    )
    if not t_on and not td_on:
        return t_i, td_i  # bit-exact neutral reference

    ref = t_i if t_i is not None else td_i
    assert ref is not None  # t_on/td_on imply at least one field
    if dh is None:
        ele = torch.broadcast_to(elevation_m.float(), ref.shape)
        dh = elevation_anomaly(ele, dx, cfg.l_coarse)
    else:
        dh = torch.broadcast_to(dh.float(), ref.shape)

    t = t_i
    if t_on:
        assert t_i is not None
        gamma_eff = cfg.gamma_t
        if _on(cfg.gamma_t_stab) and dtemp is not None:
            gamma_eff = gamma_eff + cfg.gamma_t_stab * torch.tanh(dtemp / float(cfg.stab_dT0))
        if cfg.gamma_eff_max is not None:
            cap = float(cfg.gamma_eff_max)
            gamma_eff = gamma_eff.clamp(max=cap) if isinstance(gamma_eff, torch.Tensor) else min(float(gamma_eff), cap)
        t = t_i - gamma_eff * dh
        if _on(cfg.cold_pool_c) and dtemp is not None:
            # relu(tanh(.)) in [0,1): 0 for unstable/neutral, saturating with stability;
            # min(dh,0) confines the extra cooling to below-coarse-terrain (valley) pixels.
            w_stab = torch.tanh(-dtemp / float(cfg.stab_dT0)).clamp_min(0.0)
            t = t + cfg.cold_pool_c * w_stab * torch.minimum(dh, torch.zeros_like(dh))
        if coast_w is not None and _on(cfg.coast_t):
            t = t + cfg.coast_t * coast_w
        if lc_day is not None and _on(cfg.lc_t):
            t = t + cfg.lc_t * lc_day

    td = td_i
    if td_on:
        assert td_i is not None
        if cfg.gamma_td_up is None:
            td = td_i - cfg.gamma_td * dh
        else:  # split lapse: gamma_td below coarse terrain, gamma_td_up above it
            zero = torch.zeros_like(dh)
            td = td_i - cfg.gamma_td * torch.minimum(dh, zero) - cfg.gamma_td_up * torch.maximum(dh, zero)
        if _on(cfg.td_valley_k):
            td = td + cfg.td_valley_k * torch.tanh((-dh).clamp_min(0.0) / float(cfg.td_valley_d))
        if coast_w is not None and _on(cfg.coast_td):
            td = td + cfg.coast_td * coast_w
        if lc_day is not None and _on(cfg.lc_td):
            td = td + cfg.lc_td * lc_day
    if cfg.td_cap and td is not None and t is not None:
        td = torch.minimum(td, t if cfg.td_cap_grad else t.detach())
    return t, td
