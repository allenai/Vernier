"""Tests for `vernier.data.observation_operator`."""

from __future__ import annotations

import numpy as np
import pytest
from pyproj import CRS

from vernier.data.observation_operator import GridSpec, NearestGridCellOperator


@pytest.fixture
def grid_10x10_100m() -> GridSpec:
    return GridSpec(
        origin_x=0.0,
        origin_y=0.0,
        dx=100.0,
        dy=100.0,
        nx=10,
        ny=10,
        crs=CRS.from_epsg(3857),
    )


def test_gridspec_from_query_resolution():
    grid = GridSpec.from_query(
        x=slice(0.0, 1000.0),
        y=slice(0.0, 1000.0),
        res_m=100.0,
        crs=CRS.from_epsg(3857),
    )
    assert grid.nx == 10
    assert grid.ny == 10
    assert grid.origin_x == 0.0
    assert grid.dx == 100.0


def test_nearest_basic_assignment(grid_10x10_100m):
    op = NearestGridCellOperator()
    # Place a station at (40, 60) → cell (iy=0, ix=0) (origin is bottom-left).
    coords = np.array([[40.0, 60.0]])
    iy, ix, w = op.assign(coords, grid_10x10_100m)
    assert iy.shape == (1, 1)
    assert ix.shape == (1, 1)
    assert w.shape == (1, 1)
    assert int(iy[0, 0]) == 0
    assert int(ix[0, 0]) == 0
    assert float(w[0, 0]) == 1.0


def test_nearest_on_grid_line_picks_lower_cell(grid_10x10_100m):
    op = NearestGridCellOperator()
    # Station exactly on (200, 300) → floor → cell (iy=3, ix=2).
    coords = np.array([[200.0, 300.0]])
    iy, ix, _ = op.assign(coords, grid_10x10_100m)
    assert int(iy[0, 0]) == 3
    assert int(ix[0, 0]) == 2


def test_nearest_clips_out_of_bounds(grid_10x10_100m):
    op = NearestGridCellOperator()
    # Far above-right of the grid extent → should clip to (ny-1, nx-1).
    coords = np.array([[99_999.0, 88_888.0]])
    iy, ix, _ = op.assign(coords, grid_10x10_100m)
    assert int(iy[0, 0]) == grid_10x10_100m.ny - 1
    assert int(ix[0, 0]) == grid_10x10_100m.nx - 1


def test_nearest_weights_sum_to_one(grid_10x10_100m):
    op = NearestGridCellOperator()
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 1000, size=(50, 2))
    _, _, w = op.assign(coords, grid_10x10_100m)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
