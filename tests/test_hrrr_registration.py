"""Registered HRRR lift (hrrr_registered) and the exact residual baseline (bg_lift).

The legacy pipeline formed the residual target with one HRRR lift (the whole coarse fetch upsampled
onto the whole fetch window, before the crop) and de-residualized / built the prior with another
(the cropped patch upsampled onto the crop). At 144 px the two disagree by half a coarse cell; at
240 px they agree except in a ~45 px edge band. These tests pin the replacement: a coarse patch
resampled onto a grid aligned with the crop (register_coarse), lifted with its halo (lift_halo),
and that single baseline shipped as ``bg_lift``."""

from __future__ import annotations

import pytest
import torch

from vernier.data.transforms import (
    ResidualTransform,
    StreamRandomCrop,
    _upsample_hw,
    lift_halo,
    register_coarse,
    sample_native,
)


def test_lift_halo_matches_core_upsample_inside_and_full_lift_everywhere():
    """At 240 px geometry (8 core cells, 30 px each): identical to the bare-core upsample in the
    interior, and identical EVERYWHERE to lifting a larger patch and cropping (Lift A's geometry)."""
    torch.manual_seed(0)
    patch = torch.randn(2, 1, 12, 12, dtype=torch.float64)  # 8x8 core + 2-cell halo
    core = patch[..., 2:10, 2:10]
    got = lift_halo(patch, 2, (240, 240), "bicubic").double()
    bare = _upsample_hw(core, (240, 240), "bicubic").double()
    assert torch.allclose(got[..., 45:195, 45:195], bare[..., 45:195, 45:195], atol=1e-5)
    assert (got[..., :10, :] - bare[..., :10, :]).abs().max() > 1e-3  # edge band: real neighbours differ
    full = _upsample_hw(patch, (360, 360), "bicubic").double()[..., 60:300, 60:300]
    assert torch.allclose(got, full, atol=1e-5)


def test_lift_halo_is_exact_for_linear_fields_at_non_integer_ratio():
    """At 144 px geometry (5 core cells, 28.8 px each) the sample positions are right: a linear
    field is reproduced exactly by the bilinear lift (bicubic with a=-0.75 is not linear-exact)."""
    n, halo, px = 5, 2, 144
    k = torch.arange(-halo, n + halo, dtype=torch.float64)
    patch = (0.7 * k[None, :] + 0.3 * k[:, None] + 2.0).expand(1, n + 2 * halo, n + 2 * halo)
    got = lift_halo(patch, halo, (px, px), "bilinear").double()[0]
    u = (torch.arange(px, dtype=torch.float64) + 0.5) * n / px - 0.5  # core-cell coordinate
    want = 0.7 * u[None, :] + 0.3 * u[:, None] + 2.0
    assert torch.allclose(got, want, atol=1e-4)


def _lin(x, y):
    return 0.001 * x + 0.002 * y + 5.0


def _native(phase_x: float, phase_y: float, n: int = 20, dx: float = 3000.0):
    """A native coarse fetch of a linear field, first cell centre at (-30 km + phase) from the centroid."""
    x0, y0 = -30000.0 + phase_x, -30000.0 + phase_y
    xs = x0 + dx * torch.arange(n, dtype=torch.float64)
    ys = y0 + dx * torch.arange(n, dtype=torch.float64)
    field = _lin(xs[None, :], ys[:, None])  # row 0 = south
    return field.reshape(1, 1, n, n), torch.tensor([x0, y0, dx, dx], dtype=torch.float64)


def test_register_coarse_places_cells_exactly():
    v, cgeo = _native(1234.0, -777.0)
    tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)  # 288 px fetch
    out = register_coarse(v, cgeo, tgeo, i=72, j=72, th=144, tw=144, n_r=5, n_c=5, halo=2, mode="bilinear")
    assert out.shape == (1, 1, 9, 9)
    centres = -7200.0 + (torch.arange(-2, 7, dtype=torch.float64) + 0.5) * 2880.0  # crop spans [-7.2, 7.2] km
    want = _lin(centres[None, :], centres[:, None])
    assert torch.allclose(out[0, 0].double(), want, atol=1e-3)
    with pytest.raises(ValueError, match="leaves the"):
        small, sgeo = _native(0.0, 0.0, n=8)  # a 24 km fetch cannot hold the 26 km registered grid
        register_coarse(small, sgeo, tgeo, i=72, j=72, th=144, tw=144, n_r=5, n_c=5, halo=2)


def _sample(phase=(1234.0, -777.0)):
    """A loader-like sample: 288 px station raster (3 stations) + a native coarse `lr` fetch."""
    v, cgeo = _native(*phase)
    tgt = torch.zeros(1, 1, 288, 288)
    msk = torch.zeros(1, 1, 288, 288, dtype=torch.bool)
    tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)
    stations = [(100, 90), (144, 144), (200, 180)]  # (row, col) inside the centre crop [72, 216)
    for r, c in stations:
        x, y = -14400.0 + 50.0 + 100.0 * c, -14400.0 + 50.0 + 100.0 * r
        tgt[0, 0, r, c] = _lin(x, y) + 0.5  # obs = background + 0.5 anomaly
        msk[0, 0, r, c] = True
    return {
        "stations_x": tgt,
        "stations_mask": msk,
        "stations_x__geo": tgeo,
        "lr": v.float(),
        "lr__geo": cgeo,
        "meta": {},
    }, stations


def _crop(register: bool, extra=()):
    keys = {"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0}
    mk = ["stations_mask"]
    for k in extra:
        keys[k] = 100.0
        mk.append(k)
    return StreamRandomCrop(
        target_key="stations_x",
        key_grid_res=keys,
        key_patch={"lr": (1, 1)},
        mask_keys=tuple(mk),
        target_res_px=144,
        crop_mode="center",
        register_keys={"lr": 2} if register else None,
    )


def _station_bg_errors(registered: bool, mode: str):
    """|bg at station - true background| for the registered vs the legacy (pre-crop residual,
    concentric slicing) pipeline, plus the residual + bg_lift round-trip error."""
    s, stations = _sample()
    if registered:
        s = StreamRandomCrop(
            target_key="stations_x",
            key_grid_res={"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0},
            key_patch={"lr": (1, 1)},
            mask_keys=("stations_mask",),
            target_res_px=144,
            crop_mode="center",
            register_keys={"lr": 2},
        )(s)
        assert s["lr"].shape[-2:] == (5, 5) and s["lr_halo"].shape[-2:] == (9, 9)
        s = ResidualTransform(
            target_key="stations_x",
            hrrr_key="lr",
            mode=mode,
            mask_key="stations_mask",
            halo_key="lr_halo",
            halo=2,
            store_bg_key="bg_lift",
        )(s)
        bg = s["bg_lift"]
    else:  # legacy: residual pre-crop on the whole fetch, then concentric slicing; validator re-lifts the patch
        s = ResidualTransform(target_key="stations_x", hrrr_key="lr", mode=mode, mask_key="stations_mask")(s)
        s = _crop(False)(s)
        bg = _upsample_hw(s["lr"], (144, 144), mode)  # Lift B: what the prior / validator used
    errs, trip = [], []
    for r, c in stations:
        rr, cc = r - 72, c - 72
        x, y = -14400.0 + 50.0 + 100.0 * c, -14400.0 + 50.0 + 100.0 * r
        errs.append(abs(float(bg[0, 0, rr, cc]) - _lin(x, y)))
        trip.append(abs(float(s["stations_x"][0, 0, rr, cc] + bg[0, 0, rr, cc]) - (_lin(x, y) + 0.5)))
    return max(errs), max(trip)


def test_registered_pipeline_places_the_background_and_round_trips():
    """Registered: bilinear is exact for the linear field; bicubic is within its interpolation
    error. Legacy at 144 px: the patch's lift is off by the half-cell shift (and the validator's
    round trip is broken by the two-lift mismatch). Here the field changes 3 units per 3 km cell."""
    err_lin, trip_lin = _station_bg_errors(True, "bilinear")
    assert err_lin < 2e-3 and trip_lin < 2e-3
    # bicubic LIFT (the recipes' residual_mode) on the bilinear-registered patch: only the cubic
    # kernel's own interpolation error remains (it is not linear-exact; the legacy lift has it too).
    err_cub, trip_cub = _station_bg_errors(True, "bicubic")
    assert err_cub < 0.2 and trip_cub < 2e-3
    err_leg, trip_leg = _station_bg_errors(False, "bicubic")
    assert err_leg > 1.0 and trip_leg > 1.0


def test_legacy_bg_lift_round_trip_is_exact():
    """Legacy order (residual pre-crop, then crop): with bg_lift shipped, residual + bg_lift
    recovers the observation exactly at every station, whatever the lift geometry."""
    s, stations = _sample()
    s = ResidualTransform(
        target_key="stations_x", hrrr_key="lr", mode="bicubic", mask_key="stations_mask", store_bg_key="bg_lift"
    )(s)
    s = _crop(False, extra=("bg_lift",))(s)
    assert s["bg_lift"].shape[-2:] == (144, 144)
    for r, c in stations:
        rr, cc = r - 72, c - 72
        obs = float(s["stations_x"][0, 0, rr, cc] + s["bg_lift"][0, 0, rr, cc])
        x, y = -14400.0 + 50.0 + 100.0 * c, -14400.0 + 50.0 + 100.0 * r
        assert abs(obs - (_lin(x, y) + 0.5)) < 1e-3


def test_exact_bg_field_guards():
    from vernier.prior_spec import _exact_bg_field

    with pytest.raises(KeyError):
        _exact_bg_field({}, (4, 4))
    with pytest.raises(ValueError):
        _exact_bg_field({"bg_lift": torch.zeros(1, 4, 1, 3, 3)}, (4, 4))
    assert _exact_bg_field({"bg_lift": torch.zeros(1, 4, 1, 4, 4)}, (4, 4)).shape == (1, 4, 1, 4, 4)


@pytest.mark.parametrize("y_desc", [False, True])
def test_zarr_emit_geo_reports_first_cell_centre(tmp_path, y_desc):
    """emit_geo: ``[x_first, y_first, dx, dy]`` relative to the query centroid, with row 0 =
    south whatever the store's y order (the data are flipped to south-up)."""
    np = pytest.importorskip("numpy")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    from vernier.data.dataset import ZarrDataset

    lcc = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
    n = 40
    x = np.arange(n, dtype=np.float64) * 3000.0 - 2_000_000.0 + 700.0
    y = np.arange(n, dtype=np.float64) * 3000.0 - 1_000_000.0 + 1300.0
    yy = y[::-1] if y_desc else y
    data = (yy[:, None] * 1e-3 + 0 * x[None, :]).astype(np.float32)  # value = y/1000: orientation probe
    path = str(tmp_path / f"geo_{int(y_desc)}.zarr")
    xr.Dataset({"v": (("y", "x"), data)}, coords={"y": ("y", yy), "x": ("x", x)}, attrs={"crs": lcc}).to_zarr(
        path, mode="w"
    )
    ds = ZarrDataset(
        path=path,
        crs=lcc,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=3000.0,
        normalize=False,
        data_vars={"c": ["v"]},
    )
    ds.emit_geo = True  # type: ignore[attr-defined]  # opt-in attribute read via getattr
    cx, cy = -2_000_000.0 + 60_000.0, -1_000_000.0 + 60_000.0
    out = ds[(slice(cx - 15_000.0, cx + 15_000.0), slice(cy - 15_000.0, cy + 15_000.0), slice(None, None))]
    geo = out["c__geo"]
    xs = x[(x >= cx - 15_000.0) & (x <= cx + 15_000.0)]
    ys = y[(y >= cy - 15_000.0) & (y <= cy + 15_000.0)]
    assert torch.allclose(geo, torch.tensor([xs.min() - cx, ys.min() - cy, 3000.0, 3000.0], dtype=torch.float64))
    assert float(out["c"][0, 0, 0, 0]) == pytest.approx(ys.min() * 1e-3, abs=1e-3)  # row 0 = southernmost


def test_register_out_of_fetch_error_is_skippable_and_nan_background_is_filled():
    """The out-of-fetch error carries the StreamRandomCrop tag FMSampleStream skips on; a missing
    coarse cell no longer drags the stored baseline toward 0 K (it feeds the prior under registration)."""
    small, sgeo = _native(0.0, 0.0, n=8)
    tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="StreamRandomCrop"):
        register_coarse(small, sgeo, tgeo, i=72, j=72, th=144, tw=144, n_r=5, n_c=5, halo=2)
    s, _ = _sample()
    s = _crop(True)(s)
    s["lr_halo"] = torch.full_like(s["lr_halo"], 280.0)
    s["lr_halo"][..., 4, 4] = float("nan")
    s = ResidualTransform(
        target_key="stations_x",
        hrrr_key="lr",
        mode="bicubic",
        mask_key="stations_mask",
        halo_key="lr_halo",
        halo=2,
        store_bg_key="bg_lift",
    )(s)
    bg = s["bg_lift"]
    assert torch.isfinite(bg).all() and float(bg.min()) > 279.0 and float(bg.max()) < 281.0


@pytest.mark.parametrize("halo", [2, 0], ids=["two_step_halo", "whole_fetch"])
def test_missing_coarse_cell_never_leaks_into_a_kept_station_baseline(halo):
    """A missing coarse cell is zero-filled (0 K) before the bicubic lift, so every fine cell whose
    kernel reaches it must leave supervision. The signed check ``lift(finite) >= 1`` let through the
    cells where the hole sits in a NEGATIVE lobe (there ``lift(finite) = 1 + |w| > 1``) and kept
    ``obs - (baseline + |w| * 280 K)`` as their residual (32 K at worst)."""
    n = 5 + 2 * halo
    k = torch.arange(n, dtype=torch.float64)
    clean = (280.0 + 0.4 * k[None, :] - 0.3 * k[:, None]).reshape(1, 1, n, n).float()
    patch = clean.clone()
    patch[..., n // 2, n // 2] = float("nan")
    hw = (144, 144)
    clean_up = lift_halo(clean, halo, hw, "bicubic") if halo else _upsample_hw(clean, hw, "bicubic")
    s = {
        "stations_x": clean_up + 0.5,  # a station at every pixel: obs = background + 0.5
        "stations_mask": torch.ones(1, 1, *hw, dtype=torch.bool),
        "lr": patch,
    }
    kw = {"halo_key": "lr", "halo": halo} if halo else {}
    s = ResidualTransform(target_key="stations_x", hrrr_key="lr", mode="bicubic", mask_key="stations_mask", **kw)(s)
    kept = s["stations_mask"][0, 0]
    err = (s["stations_x"][0, 0] - 0.5).abs()[kept]  # = |subtracted baseline - clean baseline|
    assert float(err.max()) < 1e-4, f"{int((err > 1e-4).sum())} kept cells off by up to {float(err.max()):.2f} K"
    assert bool(kept[0, 0]) and bool(kept[-1, -1]) and int((~kept).sum()) > 0  # the hole stays local


def test_eval_sample_metrics_runs_without_grad():
    """Regression: a helper inserted above it once stole its @torch.no_grad()."""
    import vernier.eval_metrics as eval_metrics

    assert hasattr(eval_metrics.eval_sample_metrics, "__wrapped__")


def test_prior_halo_inputs_start_wind_and_dtemp_from_halo_lifts():
    """prior.halo_inputs: the wind construction starts from bg_lift itself, and the stability
    dtemp's t2m / skin_t are halo lifts of their conditioners' registered patches — equal to the
    bare-core lift in the interior, reading the real halo cells at the edges."""
    from vernier.data.transforms import _upsample_hw, lift_halo
    from vernier.physics import WindPriorConfig
    from vernier.prior_spec import prior_physics_inputs

    g = torch.Generator().manual_seed(0)
    b, px, core, halo = 2, 32, 4, 2
    lr_halo = 280.0 + 3.0 * torch.randn(b, 3, 1, core + 2 * halo, core + 2 * halo, generator=g)  # u, v, t2m raw
    cond_halo = 285.0 + 3.0 * torch.randn(b, 2, 1, core + 2 * halo, core + 2 * halo, generator=g)  # ., skin_t
    inner = slice(halo, halo + core)
    m, s = 280.0, 5.0
    cond = {
        "terrain": torch.rand(b, 1, 1, px, px, generator=g),
        "hrrr": (lr_halo[..., inner, inner] - m) / s,  # z-scored cores, as the model sees them
        "hrrr_cond": (cond_halo[..., inner, inner] - m) / s,
    }
    bg_lift = lift_halo(lr_halo, halo, (px, px), "bicubic")
    batch = {
        "roughness": torch.full((b, 3, 1, px, px), 0.05),
        "bg_lift": bg_lift,
        "lr_halo": lr_halo,
        "hrrr_cond_halo": cond_halo,
    }
    spec = {
        "upsample_mode": "bicubic",
        "elev_idx": 0,
        "elev_mean": 0.0,
        "elev_std": 1.0,
        "hrrr_uv": (0, 1),
        "hrrr_mean": torch.full((1, 2, 1, 1, 1), m),
        "hrrr_std": torch.full((1, 2, 1, 1, 1), s),
        "rough_key": "roughness",
        "rough_idx": (0, 1, 2),
        "exact_bg": True,
        "halo_inputs": True,
        "dtemp_cond": {"t2m": ("hrrr", 2, m, s), "skin_t": ("hrrr_cond", 1, m, s)},
        "dtemp_halo": {"t2m": ("lr", 2), "skin_t": ("hrrr_cond", 1)},
    }
    pin = prior_physics_inputs(spec, batch, cond, WindPriorConfig())
    assert torch.equal(pin["uv_lr"], bg_lift[:, :2])
    assert torch.allclose(pin["t2m"], lift_halo(lr_halo[:, 2], halo, (px, px), "bicubic"))
    assert torch.allclose(pin["skin_t"], lift_halo(cond_halo[:, 1], halo, (px, px), "bicubic"))
    # interior = bare-core lift; the edge band differs (the halo is read, not replicated)
    bare = _upsample_hw(lr_halo[:, 2, :, inner, inner], (px, px), "bicubic")
    c = slice(px // 4 + 4, 3 * px // 4 - 4)
    assert torch.allclose(pin["t2m"][..., c, c], bare[..., c, c], atol=1e-4)
    assert (pin["t2m"][..., :2, :] - bare[..., :2, :]).abs().max() > 1e-3
    # flag off: the wind starts from the coarse core and dtemp is the core conditioners
    pin0 = prior_physics_inputs({**spec, "halo_inputs": False, "dtemp_halo": None}, batch, cond, WindPriorConfig())
    assert torch.equal(pin0["uv_lr"], pin0["uv"])  # the coarse pair
    assert pin0["t2m"].shape[-2:] == (core, core)
    # hrrr_lift: single_step: the `_fine` fields (already on the prior grid) win over the halo lifts
    lr_fine = 270.0 + torch.rand(b, 3, 1, px, px, generator=g)
    cond_fine = 290.0 + torch.rand(b, 2, 1, px, px, generator=g)
    pin1 = prior_physics_inputs(
        spec, {**batch, "lr_fine": lr_fine, "hrrr_cond_fine": cond_fine}, cond, WindPriorConfig()
    )
    assert torch.equal(pin1["t2m"], lr_fine[:, 2])
    assert torch.equal(pin1["skin_t"], cond_fine[:, 1])


# --- hrrr_lift: single_step (audit round 2, R2) ---------------------------------------------------
# two_step builds the 100 m background in two interpolations: register_coarse onto 5x5 cells of 2.88 km
# (bilinear, arbitrary phase), then lift_halo (bicubic). single_step samples the native 3 km cells once
# at the crop's pixel centres (sample_native). A plane wave on the native grid measures how much of
# HRRR's own 9-20 km structure reaches the 100 m crop.


def _wave_errors(lam_m: float, trials: int = 20, px: int = 144) -> dict[str, float]:
    """Mean relative RMS error vs the true wave at the crop's pixel centres, per lift."""
    gen = torch.Generator().manual_seed(0)
    kx, ky = 2 * torch.pi / lam_m * 0.955, 2 * torch.pi / lam_m * 0.296  # oblique, not grid-aligned
    out: dict[str, list[float]] = {"two_step": [], "single_step": []}
    for _ in range(trials):
        ph = torch.rand(2, generator=gen, dtype=torch.float64) * 3000.0
        n = 20
        x0, y0 = -28800.0 + float(ph[0]), -28800.0 + float(ph[1])
        xs = x0 + 3000.0 * torch.arange(n, dtype=torch.float64)
        ys = y0 + 3000.0 * torch.arange(n, dtype=torch.float64)
        v = torch.sin(kx * xs[None, :] + ky * ys[:, None] + 0.7).float().reshape(1, 1, n, n)
        cgeo = torch.tensor([x0, y0, 3000.0, 3000.0], dtype=torch.float64)
        tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)
        fx = -14400.0 + 50.0 + 100.0 * (72 + torch.arange(px, dtype=torch.float64))
        truth = torch.sin(kx * fx[None, :] + ky * fx[:, None] + 0.7)
        reg = register_coarse(v, cgeo, tgeo, i=72, j=72, th=px, tw=px, n_r=5, n_c=5, halo=2)
        lifted = {
            "two_step": lift_halo(reg, 2, (px, px), "bicubic")[0, 0].double(),
            "single_step": sample_native(v, cgeo, tgeo, i=72, j=72, th=px, tw=px)[0, 0].double(),
        }
        for k, a in lifted.items():
            out[k].append(float((a - truth).pow(2).mean().sqrt() / truth.std()))
    return {k: sum(v) / len(v) for k, v in out.items()}


def test_single_step_keeps_hrrr_scale_structure_that_two_step_loses():
    """12 km wave: two_step ~17 % error, single_step ~8 %; 15 km: ~10 % vs ~3 %."""
    e12, e15, e20 = _wave_errors(12000.0), _wave_errors(15000.0), _wave_errors(20000.0)
    assert e12["single_step"] < 0.10 and e15["single_step"] < 0.05 and e20["single_step"] < 0.03
    assert e12["two_step"] > 0.14 and e15["two_step"] > 0.08  # the loss the switch removes
    assert all(e["single_step"] < e["two_step"] for e in (e12, e15, e20))


def test_sample_native_is_exact_on_linear_fields_and_places_pixels():
    v, cgeo = _native(1234.0, -777.0)
    tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)
    out = sample_native(v, cgeo, tgeo, i=60, j=90, th=144, tw=144)
    assert out.shape == (1, 1, 144, 144)
    fx = -14400.0 + 50.0 + 100.0 * (90 + torch.arange(144, dtype=torch.float64))
    fy = -14400.0 + 50.0 + 100.0 * (60 + torch.arange(144, dtype=torch.float64))
    assert torch.allclose(out[0, 0].double(), _lin(fx[None, :], fy[:, None]), atol=1e-3)
    small, sgeo = _native(0.0, 0.0, n=6)  # 18 km of native cells cannot hold a 14.4 km crop + cubic support
    with pytest.raises(ValueError, match="StreamRandomCrop"):
        sample_native(small, sgeo, tgeo, i=72, j=72, th=144, tw=144)


def test_sample_native_keeps_a_missing_cell_local():
    v, cgeo = _native(0.0, 0.0)
    v[..., 10, 10] = float("nan")  # native cell centred at (0, 0) relative to the centroid
    tgeo = torch.tensor([-14400.0 + 50.0, -14400.0 + 50.0, 100.0, 100.0], dtype=torch.float64)
    out = sample_native(v, cgeo, tgeo, i=72, j=72, th=144, tw=144)[0, 0]
    bad = ~torch.isfinite(out)
    rows, cols = torch.nonzero(bad, as_tuple=True)
    assert bool(bad.any()) and bool(torch.isfinite(out[:8]).all())  # rows > 6 km away untouched
    # the hole only reaches pixels within the cubic support (2 native cells = 6 km) of that cell
    px = -7200.0 + 50.0 + 100.0 * cols.double()
    py = -7200.0 + 50.0 + 100.0 * rows.double()
    assert float(px.abs().max()) < 6000.0 and float(py.abs().max()) < 6000.0


def _single_step(phase, i0: int):
    """Crop at offset ``i0`` (both axes) of the 288 px fetch, single_step pipeline."""
    s, _ = _sample(phase)
    crop = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0},
        key_patch={"lr": (1, 1)},
        mask_keys=("stations_mask",),
        target_res_px=144,
        crop_mode="center",
        center_offset_px=(i0 - 72, i0 - 72),
        register_keys={"lr": 2},
        fine_lift=True,
    )
    s = crop(s)
    assert s["lr"].shape[-2:] == (5, 5) and s["lr_fine"].shape[-2:] == (144, 144)
    return ResidualTransform(
        target_key="stations_x",
        hrrr_key="lr",
        mode="bicubic",
        mask_key="stations_mask",
        halo_key="lr_halo",
        halo=2,
        store_bg_key="bg_lift",
        fine_key="lr_fine",
    )(s)


def test_single_step_background_is_the_fine_field_and_round_trips():
    s = _single_step((1234.0, -777.0), 72)
    assert torch.equal(s["bg_lift"], s["lr_fine"])
    fx = -7200.0 + 50.0 + 100.0 * torch.arange(144, dtype=torch.float64)
    assert torch.allclose(s["bg_lift"][0, 0].double(), _lin(fx[None, :], fx[:, None]), atol=1e-3)
    m = s["stations_mask"][0, 0]
    assert int(m.sum()) == 3
    obs = (s["stations_x"] + s["bg_lift"])[0, 0][m]
    assert torch.allclose(obs, s["bg_lift"][0, 0][m] + 0.5, atol=1e-4)


def test_single_step_background_does_not_depend_on_the_crop():
    """The same map pixel gets the same background from two crops at different offsets
    (two_step's 2.88 km cells move with the crop, so it does not)."""
    gen = torch.Generator().manual_seed(1)
    n = 20
    wave = torch.randn(1, 1, n, n, generator=gen)  # rough field: every scale present
    out = {}
    for name, i0 in (("a", 42), ("b", 102)):
        s, _ = _sample((1234.0, -777.0))
        s["lr"] = wave.clone()
        crop = StreamRandomCrop(
            target_key="stations_x",
            key_grid_res={"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0},
            key_patch={"lr": (1, 1)},
            mask_keys=("stations_mask",),
            target_res_px=144,
            crop_mode="center",
            center_offset_px=(i0 - 72, i0 - 72),
            register_keys={"lr": 2},
            fine_lift=True,
        )
        s = crop(s)
        out[name] = (s["lr_fine"][0, 0], lift_halo(s["lr_halo"], 2, (144, 144), "bicubic")[0, 0])
    # crop a covers fetch px [42, 186), crop b [102, 246): the overlap is fetch px [102, 186)
    fa, ta = (x[60:144, 60:144] for x in out["a"])
    fb, tb = (x[0:84, 0:84] for x in out["b"])
    assert torch.allclose(fa, fb, atol=1e-5)
    assert float((ta - tb).abs().max()) > 0.05


def test_hrrr_lift_resolves_from_the_run_config():
    from omegaconf import OmegaConf

    from vernier.data.fm_loader import _resolve_hrrr_lift

    assert _resolve_hrrr_lift(OmegaConf.create({"data": {}}).data, None) == "two_step"  # old saved cfg
    assert _resolve_hrrr_lift(OmegaConf.create({"hrrr_lift": "single_step", "data": {}}).data, None) == "single_step"
    assert _resolve_hrrr_lift({}, "two_step") == "two_step"
    with pytest.raises(ValueError, match="hrrr_lift"):
        _resolve_hrrr_lift({}, "three_step")
    with pytest.raises(ValueError, match="fine_lift"):
        StreamRandomCrop(
            target_key="stations_x",
            key_grid_res={"stations_x": 100.0},
            key_patch={},
            target_res_px=144,
            fine_lift=True,
        )
