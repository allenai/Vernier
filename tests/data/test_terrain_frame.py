"""Terrain orientation frame (wiki/data/wind_frame.md): earth-relative aspect, earth-axis surface
normals, and the loader's terrain_frame check against hrrr_wind_frame."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("zarr")

from vernier.data.derived import DERIVED_VARS, _normal_e, _normal_n  # noqa: E402
from vernier.data.wind_frame import (  # noqa: E402
    HRRR_ANGLE_PARAMS,
    TERRAIN_FRAME_VARS,
    azimuth_grid_to_earth,
    check_terrain_frame,
    grid_angle,
    rotate_grid_to_earth,
)

P = HRRR_ANGLE_PARAMS
ROOT = Path(__file__).resolve().parents[2]


def _angle(lon):
    return grid_angle(np.asarray(lon, dtype=np.float64), P.lov, P.latin1, P.latin2)


def test_azimuth_rotation_matches_the_wind_rotation():
    rng = np.random.default_rng(0)
    az = rng.uniform(0, 360, 1000)
    lon = rng.uniform(-134, -61, 1000)
    a = _angle(lon)
    # a direction with grid components (sin az, cos az), rotated like the winds
    ue, ve = rotate_grid_to_earth(np.sin(np.radians(az)), np.cos(np.radians(az)), np.cos(a), np.sin(a))
    want = np.degrees(np.arctan2(ue, ve)) % 360.0
    got = azimuth_grid_to_earth(az, a)
    d = (got - want + 180.0) % 360.0 - 180.0
    assert np.abs(d).max() < 1e-9
    # sign: at San Francisco grid north points east of true north by ~15.5 deg -> a < 0 there
    assert float(np.degrees(_angle(-122.4))) == pytest.approx(-15.5, abs=0.3)
    # sentinel and NaN pass through
    np.testing.assert_array_equal(azimuth_grid_to_earth(np.array([-1.0]), np.array([0.3])), [-1.0])
    assert np.isnan(azimuth_grid_to_earth(np.array([np.nan]), np.array([0.3]))[0])


def test_earth_normals_are_the_rotated_grid_normals():
    rng = np.random.default_rng(1)
    slope = rng.uniform(0, 40, (30, 40)).astype(np.float32)
    asp = rng.uniform(0, 360, (30, 40)).astype(np.float32)
    asp[0, :5] = -1.0  # flat cells
    lon = np.broadcast_to(np.linspace(-125, -67, 40), (30, 40))
    a = _angle(lon)
    asp_e = azimuth_grid_to_earth(asp, a).astype(np.float32)
    ue, ve = rotate_grid_to_earth(_normal_e(slope, asp), _normal_n(slope, asp), np.cos(a), np.sin(a))
    ne = DERIVED_VARS["normal_e_earth"].fn(slope, asp_e)
    nn = DERIVED_VARS["normal_n_earth"].fn(slope, asp_e)
    np.testing.assert_allclose(ne, ue, atol=1e-5)
    np.testing.assert_allclose(nn, ve, atol=1e-5)
    assert DERIVED_VARS["normal_e_earth"].deps == ("slope", "aspect_earth")
    assert (ne[0, :5] == 0).all() and (nn[0, :5] == 0).all()  # flats stay (0, 0, 1)


class _Child:
    def __init__(self, vars_, ds):
        self._all_vars, self._dataset = list(vars_), ds


def _ds(aspect_earth=True, tag_earth="earth", tag_grid=None):
    z = np.zeros((2, 2), np.float32)
    d = xr.Dataset({"slope": (("y", "x"), z), "aspect": (("y", "x"), z)})
    if tag_grid:
        d["aspect"].attrs["frame"] = tag_grid
    if aspect_earth:
        d["aspect_earth"] = (("y", "x"), z)
        if tag_earth:
            d["aspect_earth"].attrs["frame"] = tag_earth
    return d


def test_terrain_frame_check():
    earth = {"terrain": _Child(["elevation", "normal_e_earth", "normal_n_earth", "normal_up"], _ds())}
    grid = {"terrain": _Child(["elevation", "normal_e", "normal_n", "normal_up"], _ds())}
    # legacy (key absent): unchecked, whatever the mix
    assert check_terrain_frame(grid, None, "earth") == {"frame": None, "checked": []}
    assert check_terrain_frame(earth, "earth", "earth") == {"frame": "earth", "checked": ["terrain"]}
    assert check_terrain_frame(grid, "grid", "grid")["checked"] == ["terrain"]
    with pytest.raises(ValueError, match="must share one frame"):
        check_terrain_frame(earth, "earth", "grid")
    with pytest.raises(ValueError, match="grid-frame"):
        check_terrain_frame(grid, "earth", "earth")
    with pytest.raises(ValueError, match="add_earth_aspect"):
        check_terrain_frame({"t": _Child(["normal_e_earth"], _ds(aspect_earth=False))}, "earth", "earth")
    with pytest.raises(ValueError, match="tagged"):
        check_terrain_frame({"t": _Child(["normal_e_earth"], _ds(tag_earth=None))}, "earth", "earth")
    with pytest.raises(ValueError, match="tagged"):
        check_terrain_frame({"t": _Child(["normal_e"], _ds(tag_grid="earth"))}, "grid", "grid")
    # children without directional terrain vars are not checked
    assert check_terrain_frame({"hrrr": _Child(["u10", "v10"], None)}, "earth", "earth")["checked"] == []
    assert set(TERRAIN_FRAME_VARS) >= {"normal_e", "normal_n", "normal_e_earth", "normal_n_earth"}

