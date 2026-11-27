"""HRRR wind frame (vernier/data/wind_frame.py, wiki/data/wind_frame.md): the grid->earth angle,
the rotation, the loader-side rotation at the read, the frame plumbing and its guards."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("xarray")
pytest.importorskip("zarr")
pyproj = pytest.importorskip("pyproj")
pytest.importorskip("shapely")

import xarray as xr  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from vernier.data.wind_frame import (  # noqa: E402
    HRRR_ANGLE_PARAMS,
    WindRotation,
    angle_params_from_attrs,
    cfg_wind_frame,
    cone_constant,
    grid_angle,
    max_centre_angle_error_deg,
    rotate_earth_to_grid,
    rotate_grid_to_earth,
)

# The HRRR LCC (vernier/data/hrrr_grid.yaml).
LCC = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
GRIB_ATTRS = {
    "GRIB_uvRelativeToGrid": 1,
    "GRIB_LoVInDegrees": 262.5,
    "GRIB_Latin1InDegrees": 38.5,
    "GRIB_Latin2InDegrees": 38.5,
    "GRIB_LaDInDegrees": 38.5,
}


# ---------------------------------------------------------------------------
# angle
# ---------------------------------------------------------------------------


def test_grid_angle_matches_pyproj_meridian_convergence():
    proj = pyproj.Proj(LCC)
    lon, lat = np.meshgrid(np.linspace(-134.0, -61.0, 37), np.linspace(21.0, 53.0, 17))
    want = proj.get_factors(lon, lat).meridian_convergence  # degrees
    got = np.degrees(grid_angle(lon, HRRR_ANGLE_PARAMS.lov, 38.5, 38.5))
    np.testing.assert_allclose(got, want, atol=1e-8)
    # 0-360 longitudes (the HRRR GRIB convention) give the same angle
    np.testing.assert_allclose(np.degrees(grid_angle(lon + 360.0, 262.5, 38.5, 38.5)), want, atol=1e-8)
    # the documented magnitudes: ~-15.5 deg at San Francisco, ~±22.7 deg at the domain edges
    assert np.degrees(grid_angle(-122.42, 262.5, 38.5, 38.5)) == pytest.approx(-15.5, abs=0.05)
    assert np.degrees(grid_angle(-134.12, 262.5, 38.5, 38.5)) == pytest.approx(-22.8, abs=0.1)


def test_secant_cone_constant_matches_pyproj():
    """Latin1 != Latin2 uses the secant formula; check it against pyproj too."""
    proj = pyproj.Proj("+proj=lcc +lat_0=40 +lon_0=-100 +lat_1=33 +lat_2=45 +R=6371229 +units=m +no_defs")
    lon, lat = np.meshgrid(np.linspace(-125.0, -70.0, 12), np.linspace(25.0, 50.0, 6))
    want = proj.get_factors(lon, lat).meridian_convergence
    np.testing.assert_allclose(np.degrees(grid_angle(lon, -100.0, 33.0, 45.0)), want, atol=1e-8)
    assert cone_constant(38.5, 38.5) == pytest.approx(np.sin(np.radians(38.5)))


def test_angle_zero_on_lov_meridian():
    assert grid_angle(-97.5, 262.5, 38.5, 38.5) == pytest.approx(0.0, abs=1e-15)
    assert grid_angle(262.5, -97.5, 38.5, 38.5) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("kind", ["numpy", "xarray", "torch"])
def test_rotation_round_trip_and_speed(kind):
    rng = np.random.default_rng(0)
    a = rng.uniform(-0.5, 0.5, size=(5, 7))
    uv = rng.normal(size=(2, 5, 7))
    u: Any = uv[0]
    v: Any = uv[1]
    c: Any = np.cos(a)
    s: Any = np.sin(a)
    if kind == "xarray":
        u, v, c, s = (xr.DataArray(t, dims=("y", "x")) for t in (u, v, c, s))
    elif kind == "torch":
        u, v, c, s = (torch.as_tensor(t) for t in (u, v, c, s))
    ue, ve = rotate_grid_to_earth(u, v, c, s)
    ug, vg = rotate_earth_to_grid(ue, ve, c, s)
    np.testing.assert_allclose(np.asarray(ug), np.asarray(u), atol=1e-12)
    np.testing.assert_allclose(np.asarray(vg), np.asarray(v), atol=1e-12)
    np.testing.assert_allclose(np.asarray(ue**2 + ve**2), np.asarray(u**2 + v**2), atol=1e-12)


def test_grid_axes_rotated_to_earth_point_where_the_projection_axes_point():
    """Finite differences on the projection: the +y grid axis ("grid north") rotated to earth is
    the true earth direction of +y, and true north rotated to the grid is the projected direction
    of increasing latitude — to 1e-6."""
    to_ll = pyproj.Transformer.from_crs(LCC, "EPSG:4326", always_xy=True)
    to_xy = pyproj.Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
    h = 1.0  # metres / central differences
    for lon, lat in [(-122.4, 37.8), (-70.0, 45.0), (-97.5, 30.0), (-130.0, 50.0), (-80.0, 25.0)]:
        x, y = to_xy.transform(lon, lat)
        a = grid_angle(lon, 262.5, 38.5, 38.5)
        c, s = np.cos(a), np.sin(a)
        # earth direction of the grid +y axis
        (lo1, lo2), (la1, la2) = to_ll.transform([x, x], [y - h, y + h])
        east = np.radians(lo2 - lo1) * np.cos(np.radians(lat))
        north = np.radians(la2 - la1)
        d = np.array([east, north]) / np.hypot(east, north)
        ue, ve = rotate_grid_to_earth(0.0, 1.0, c, s)
        np.testing.assert_allclose([ue, ve], d, atol=1e-6)
        # grid direction of true north
        dl = 1e-5  # degrees of latitude
        (x1, x2), (y1, y2) = to_xy.transform([lon, lon], [lat - dl, lat + dl])
        g = np.array([x2 - x1, y2 - y1]) / np.hypot(x2 - x1, y2 - y1)
        ug, vg = rotate_earth_to_grid(0.0, 1.0, c, s)
        np.testing.assert_allclose([ug, vg], g, atol=1e-6)


def test_wind_rotation_per_sample_broadcast():
    lon = torch.tensor([-122.4, -97.5, -70.0])
    rot = WindRotation.from_lon(lon)
    u = torch.randn(3, 2, 4, 5)
    v = torch.randn(3, 2, 4, 5)
    ug, vg = rot.to_grid(u, v)
    ue, ve = rot.to_earth(ug, vg)
    torch.testing.assert_close(ue, u, atol=1e-6, rtol=0)
    torch.testing.assert_close(ve, v, atol=1e-6, rtol=0)
    torch.testing.assert_close(ug[1], u[1])  # a = 0 on the LoV meridian
    a0 = float(np.radians(-15.5006))
    torch.testing.assert_close(ug[0], np.cos(a0) * u[0] - np.sin(a0) * v[0], atol=1e-4, rtol=0)


def test_centre_angle_error_bound():
    assert max_centre_angle_error_deg(14.4, 50.0) < 0.07
    assert max_centre_angle_error_deg(14.4 * 2, 50.0) < 0.25  # registered 2x fetch
    assert max_centre_angle_error_deg(55.0, 50.0) < 0.25


def test_angle_params_from_attrs():
    p = angle_params_from_attrs({"grib_grid_attrs": GRIB_ATTRS})
    assert p is not None and p.matches(HRRR_ANGLE_PARAMS) and p.lov == pytest.approx(-97.5)
    assert angle_params_from_attrs({"grib_grid_attrs": {**GRIB_ATTRS, "GRIB_uvRelativeToGrid": 0}}) is None
    assert angle_params_from_attrs({}) is None
    assert angle_params_from_attrs({"crs": LCC}) is None


# ---------------------------------------------------------------------------
# loader: rotation at the read
# ---------------------------------------------------------------------------

TIMES = pd.date_range("2024-01-01", periods=3, freq="h")
N = 12
DX = 3000.0


def _grid(x0: float, y0: float):
    x = x0 + np.arange(N, dtype=np.float64) * DX
    y = y0 + np.arange(N, dtype=np.float64) * DX
    xx, yy = np.meshgrid(x, y)
    lon, lat = pyproj.Transformer.from_crs(LCC, "EPSG:4326", always_xy=True).transform(xx, yy)
    return x, y, lon, lat


def _wind_fields(shape):
    rng = np.random.default_rng(1)
    return {k: rng.normal(scale=5.0, size=shape).astype(np.float32) for k in ("u10", "v10", "u80", "v80")}


# San Francisco-ish (a ~ -15.5 deg)
X0, Y0 = pyproj.Transformer.from_crs("EPSG:4326", LCC, always_xy=True).transform(-122.4, 37.8)


def _make_store(tmp_path, *, grib: bool = True, name: str = "hrrr.zarr"):
    x, y, lon, lat = _grid(X0, Y0)
    w = _wind_fields((len(TIMES), N, N))
    data = {k: (("time", "y", "x"), arr) for k, arr in w.items()}
    data["t2m"] = (("time", "y", "x"), np.full((len(TIMES), N, N), 280.0, dtype=np.float32))
    attrs: dict = {"crs": LCC}
    if grib:
        attrs["grib_grid_attrs"] = GRIB_ATTRS
    ds = xr.Dataset(
        data,
        coords={
            "time": ("time", TIMES),
            "y": ("y", y),
            "x": ("x", x),
            "longitude": (("y", "x"), np.where(lon < 0, lon + 360.0, lon)),  # GRIB 0-360
            "latitude": (("y", "x"), lat),
        },
        attrs=attrs,
    )
    path = str(tmp_path / name)
    ds.to_zarr(path, mode="w")
    return path, x, y, lon, w


def _child(path, vars_, **kw):
    from vernier.data.dataset import ZarrDataset

    return ZarrDataset(
        path=path,
        crs=LCC,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=DX,
        normalize=False,
        output_meta=False,
        data_vars={"lr": list(vars_)},
        **kw,
    )


def _query(x, y):
    return (slice(x[2], x[9]), slice(y[2], y[9]), slice(TIMES[0], TIMES[-1]))


def _expected_earth(w, lon, pu="u10", pv="v10"):
    a = np.radians(pyproj.Proj(LCC).get_factors(lon, 0 * lon + 37.8).meridian_convergence)  # depends on lon only
    c, s = np.cos(a), np.sin(a)
    ue = c * w[pu] + s * w[pv]
    ve = -s * w[pu] + c * w[pv]
    return ue[:, 2:10, 2:10], ve[:, 2:10, 2:10]


def test_loader_earth_rotates_grid_is_noop(tmp_path):
    path, x, y, lon, w = _make_store(tmp_path)
    q = _query(x, y)
    raw = _child(path, ["u10", "v10", "t2m"])[q]["lr"]
    np.testing.assert_allclose(raw[0].numpy(), w["u10"][:, 2:10, 2:10])  # grid mode = the store
    np.testing.assert_allclose(raw[1].numpy(), w["v10"][:, 2:10, 2:10])

    ds = _child(path, ["u10", "v10", "t2m", "u80", "v80"], rotate_wind=True)
    out = ds[q]["lr"]
    ue, ve = _expected_earth(w, lon)
    np.testing.assert_allclose(out[0].numpy(), ue, atol=1e-5)
    np.testing.assert_allclose(out[1].numpy(), ve, atol=1e-5)
    torch.testing.assert_close(out[2], raw[2])  # scalars untouched
    ue80, ve80 = _expected_earth(w, lon, "u80", "v80")
    np.testing.assert_allclose(out[3].numpy(), ue80, atol=1e-5)
    np.testing.assert_allclose(out[4].numpy(), ve80, atol=1e-5)
    # speed preserved
    torch.testing.assert_close(out[0] ** 2 + out[1] ** 2, raw[0] ** 2 + raw[1] ** 2, atol=1e-3, rtol=1e-5)

    # the lazy (cos, sin) cache is not pickled to DataLoader workers; a worker rebuilds it
    assert ds._wind_rot is not None
    clone = pickle.loads(pickle.dumps(ds))
    assert clone._wind_rot is None
    torch.testing.assert_close(clone[q]["lr"], out)


def test_loader_derived_wind_direction_uses_rotated_winds(tmp_path):
    from vernier.data.derived import DERIVED_VARS

    path, x, y, lon, w = _make_store(tmp_path)
    q = _query(x, y)
    out = _child(path, ["wind_direction", "wind_speed"], rotate_wind=True)[q]["lr"]
    ue, ve = _expected_earth(w, lon)
    np.testing.assert_allclose(out[0].numpy(), DERIVED_VARS["wind_direction"].fn(ue, ve), atol=1e-3)
    np.testing.assert_allclose(out[1].numpy(), DERIVED_VARS["wind_speed"].fn(ue, ve), atol=1e-4)
    raw_dir = _child(path, ["wind_direction"])[q]["lr"][0].numpy()
    assert np.abs(((raw_dir - out[0].numpy() + 180.0) % 360.0) - 180.0).mean() > 10.0  # ~15.5 deg apart


def test_forecast_child_rotates_through_window_swap(tmp_path):
    """ForecastZarrDataset swaps `_dataset` to an init-sliced view (and re-reads for lead offsets)."""
    from vernier.data.dataset import ForecastZarrDataset

    x, y, lon, _lat = _grid(X0, Y0)
    inits = pd.to_datetime(["2024-01-01 00:00"])
    leads = np.arange(4)
    rng = np.random.default_rng(2)
    u = rng.normal(size=(1, 4, N, N)).astype(np.float32)
    v = rng.normal(size=(1, 4, N, N)).astype(np.float32)
    ds = xr.Dataset(
        {"u10": (("init_time", "lead_hour", "y", "x"), u), "v10": (("init_time", "lead_hour", "y", "x"), v)},
        coords={
            "init_time": ("init_time", inits),
            "lead_hour": ("lead_hour", leads),
            "y": ("y", y),
            "x": ("x", x),
            "longitude": (("y", "x"), lon + 360.0),
        },
        attrs={"crs": LCC, "grib_grid_attrs": GRIB_ATTRS},
    )
    path = str(tmp_path / "fc.zarr")
    ds.to_zarr(path, mode="w")
    child = ForecastZarrDataset(
        path,
        crs=LCC,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=DX,
        normalize=False,
        output_meta=False,
        data_vars={"lr": ["u10", "v10"]},
        lead_offsets=[1],
        rotate_wind=True,
    )
    valid = inits[0] + pd.Timedelta(hours=1)
    out = child[(slice(x[2], x[9]), slice(y[2], y[9]), slice(valid, valid, (1, inits[0])))]["lr"]
    ue, ve = _expected_earth({"u10": u[0], "v10": v[0]}, lon)
    np.testing.assert_allclose(out[0, 0].numpy(), ue[2], atol=1e-5)  # lead 1+1 = 2 (offset frame)
    np.testing.assert_allclose(out[1, 0].numpy(), ve[2], atol=1e-5)


# ---------------------------------------------------------------------------
# plumbing: configure_wind_frame / flag resolution / guards
# ---------------------------------------------------------------------------


def test_configure_wind_frame(tmp_path):
    from vernier.data.fm_loader import configure_wind_frame

    path, *_ = _make_store(tmp_path)
    bare, *_ = _make_store(tmp_path, grib=False, name="bare.zarr")
    hrrr = _child(path, ["u10", "v10"])
    upper = _child(path, ["u80", "v80", "t2m"])
    speed = _child(bare, ["wind_speed"])  # frame-invariant: fine without metadata
    scalars = _child(bare, ["t2m"])
    out = configure_wind_frame({"hrrr": hrrr, "upper": upper, "speed": speed, "t": scalars}, "earth")
    assert hrrr.rotate_wind and upper.rotate_wind and not speed.rotate_wind and not scalars.rotate_wind
    assert out["rotated"] == ["hrrr", "upper"]

    # grid: nothing rotates (and a previous earth setting is undone)
    configure_wind_frame({"hrrr": hrrr}, "grid")
    assert not hrrr.rotate_wind

    # earth + a wind child whose store has no grid metadata -> raise ...
    with pytest.raises(ValueError, match="frame is unknown"):
        configure_wind_frame({"wn": _child(bare, ["u10", "v10"])}, "earth")
    with pytest.raises(ValueError, match="frame is unknown"):
        configure_wind_frame({"wn": _child(bare, ["wind_direction"])}, "earth")
    # ... unless the child declares its winds earth-relative (HRES / WeatherNext)
    hres = _child(bare, ["u10", "v10"], wind_frame="earth")
    out = configure_wind_frame({"hres": hres}, "earth")
    assert out["earth"] == ["hres"] and not hres.rotate_wind
    # grid mode never raises on missing metadata
    configure_wind_frame({"wn": _child(bare, ["u10", "v10"])}, "grid")


def test_hrrr_wind_frame_resolution():
    from vernier.data.fm_loader import _resolve_hrrr_wind_frame

    assert cfg_wind_frame(OmegaConf.create({})) == "grid"  # absent -> grid (old cfg.yaml rescore)
    assert cfg_wind_frame(OmegaConf.create({"hrrr_wind_frame": "earth"})) == "earth"
    with pytest.raises(ValueError):
        cfg_wind_frame(OmegaConf.create({"hrrr_wind_frame": "north"}))
    cfg = OmegaConf.create({"hrrr_wind_frame": "earth", "data": {"x": 1}})
    assert _resolve_hrrr_wind_frame(cfg.data, None) == "earth"
    assert _resolve_hrrr_wind_frame(cfg.data, "grid") == "grid"
    assert _resolve_hrrr_wind_frame(OmegaConf.create({"data": {}}).data, None) == "grid"
    assert _resolve_hrrr_wind_frame({}, None) == "grid"


# ---------------------------------------------------------------------------
# stores that carry their own earth-relative copies (vernier.data.hrrr_fullspan)
# ---------------------------------------------------------------------------


def _add_stored_earth(path: str, *, tag: str | None = "earth", finalize: bool = True) -> None:
    """u10_earth / v10_earth written by the store builder itself (the production path), then
    ``finalize`` (which certifies the earth pass: earth_done_fraction == 1)."""
    import argparse

    import zarr

    from vernier.data import hrrr_fullspan as hf

    zarr.open_group(path, mode="r+").attrs["grib_grid_attrs"] = {**GRIB_ATTRS, "GRIB_LaDInDegrees": 38.5}
    hf.cmd_earth(
        argparse.Namespace(
            store=path, init=True, run=True, y_chunks_per_task=1, t_range=None, shard=None, threads=2, band_threads=2
        )
    )
    if finalize:
        hf.cmd_finalize(argparse.Namespace(store=path, note="test", sources=None))
    if tag != "earth":
        g = zarr.open_group(path, mode="r+")
        for n in ("u10_earth", "v10_earth"):
            g[n].attrs["wind_frame"] = tag or ""
        zarr.consolidate_metadata(path)

