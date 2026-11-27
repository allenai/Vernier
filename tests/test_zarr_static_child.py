"""Regression tests for ZarrDataset's STATIC-store variable stacking, which must
come back (C, T=1, H, W) with C folding the variable dim AND any extra per-variable
axis. Two shapes were wrong before: `squeeze(0).unsqueeze(1)` destroyed the variable
dim for V=1 ((1,H,W) -> (H,1,W)), surfacing as a malformed 1-row fetch on the coastal
dist_coast_km store; the plain `unsqueeze(1)` that replaced it left the AEF child's
64-long `band` axis sitting in the T slot, where fit_shape cropped it to one frame and
silently dropped 63 of the 64 embedding channels."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("xarray")
pytest.importorskip("zarr")
pytest.importorskip("pyproj")
pytest.importorskip("shapely")

import xarray as xr  # noqa: E402

LCC = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"


def _make_static_store(tmp_path, n_vars: int, n: int = 64):
    y = np.arange(n, dtype=np.float64) * 100.0 - 1_000_000.0
    x = np.arange(n, dtype=np.float64) * 100.0 - 2_000_000.0
    ds = xr.Dataset(
        {f"v{i}": (("y", "x"), np.full((n, n), float(i), dtype=np.float32)) for i in range(n_vars)},
        coords={"y": ("y", y), "x": ("x", x)},
        attrs={"crs": LCC},
    )
    path = str(tmp_path / f"static_{n_vars}var.zarr")
    ds.to_zarr(path, mode="w")
    return path, x, y


@pytest.mark.parametrize("n_vars", [1, 3])
def test_static_child_keeps_variable_dim(tmp_path, n_vars):
    from vernier.data.dataset import ZarrDataset

    path, x, y = _make_static_store(tmp_path, n_vars)
    ds = ZarrDataset(
        path=path,
        crs=LCC,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=100.0,
        normalize=False,
        data_vars={"child": [f"v{i}" for i in range(n_vars)]},
    )
    q = (slice(x[8], x[40]), slice(y[8], y[40]), slice(None, None))
    out = ds[q]["child"]
    assert out.ndim == 4, f"expected (V, 1, H, W), got {tuple(out.shape)}"
    assert out.shape[0] == n_vars and out.shape[1] == 1
    assert out.shape[2] > 1 and out.shape[3] > 1  # both spatial dims survive
    for i in range(n_vars):  # variable order preserved
        assert torch.all(out[i] == float(i))


def test_static_child_folds_extra_var_axis_into_channels(tmp_path):
    """The AEF layout: ONE variable carrying its channels on a `band` axis. Those
    bands are channels, not frames — they must land in C, not in the T slot."""
    from vernier.data.dataset import ZarrDataset

    n, n_band = 64, 8
    y = np.arange(n, dtype=np.float64) * 100.0 - 1_000_000.0
    x = np.arange(n, dtype=np.float64) * 100.0 - 2_000_000.0
    band = np.arange(n_band, dtype=np.float64)
    vals = np.broadcast_to(band[:, None, None], (n_band, n, n)).astype(np.float32)
    ds = xr.Dataset(
        {"embedding": (("band", "y", "x"), vals)},
        coords={"band": ("band", band), "y": ("y", y), "x": ("x", x)},
        attrs={"crs": LCC},
    )
    path = str(tmp_path / "static_band.zarr")
    ds.to_zarr(path, mode="w")

    child = ZarrDataset(
        path=path,
        crs=LCC,
        chunks=None,
        x_dim="x",
        y_dim="y",
        grid_res_m=100.0,
        normalize=False,
        data_vars={"surf": ["embedding"]},
    )
    out = child[(slice(x[8], x[40]), slice(y[8], y[40]), slice(None, None))]["surf"]
    assert out.ndim == 4, f"expected (C, 1, H, W), got {tuple(out.shape)}"
    assert out.shape[0] == n_band, f"the {n_band} bands must be channels, got C={out.shape[0]}"
    assert out.shape[1] == 1  # synthetic frame
    assert out.shape[2] > 1 and out.shape[3] > 1
    for b in range(n_band):  # band order preserved
        assert torch.all(out[b] == float(b))
