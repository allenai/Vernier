"""OlmoEarth embedding re-normalization (2026-10-14).

The AlphaEarth build re-normalizes each pixel after its 100 m average resample
(vernier.data.download_aef.normalize_vectors); the OlmoEarth builder did not, so the v1005 store's
pixel norms are < 1. Fixed twice: the builder now re-normalizes (future stores) and
AEFZarrDataset(l2_normalize=True) re-normalizes the dequantized vectors at load time (set in
the OlmoEarth child configs; absent -> unchanged, so old cfg.yamls rescore identically).
"""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

import vernier.data.dataset as dataset_mod
from vernier.data.dataset import AEFZarrDataset
from vernier.train import load_cfg

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _int8_sample() -> torch.Tensor:
    """(band=4, T=1, 3, 3) int8: short vectors, one all-nodata pixel, one all-zero pixel."""
    g = torch.Generator().manual_seed(0)
    q = torch.randint(-60, 60, (4, 1, 3, 3), generator=g, dtype=torch.int64).to(torch.int8)
    q[:, :, 0, 0] = AEFZarrDataset.INT8_NODATA  # nodata pixel
    q[:, :, 1, 1] = 0  # all-zero pixel
    return q


def _ds(tmp_path, monkeypatch, **kw) -> AEFZarrDataset:
    xr = pytest.importorskip("xarray")
    path = tmp_path / "emb.zarr"
    xr.Dataset(
        {"embedding": (("year", "band", "y", "x"), np.zeros((1, 4, 3, 3), np.int8))},
        coords={"year": [2024], "band": [1, 2, 3, 4], "y": [2.0, 1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    ).to_zarr(path)
    ds = AEFZarrDataset(str(path), crs="EPSG:3857", x_dim="x", y_dim="y", data_vars={"surf": ["embedding"]}, **kw)
    q = _int8_sample()
    # the parent read is not under test: hand back the raw int8 window
    monkeypatch.setattr(dataset_mod.ZarrDataset, "__getitem__", lambda self, query: {"surf": q.clone(), "meta": {}})
    monkeypatch.setattr(ds, "_target_year", lambda query: 2024)
    return ds


def test_normalized_vectors_have_unit_norm_and_nodata_stays_zero(tmp_path, monkeypatch):
    out = _ds(tmp_path, monkeypatch, l2_normalize=True)[None]["surf"]  # type: ignore[index]
    norm = out.pow(2).sum(0).sqrt()[0]  # (3, 3)
    assert float(norm[0, 0]) == 0.0 and out[:, :, 0, 0].count_nonzero() == 0  # all-nodata -> 0
    assert float(norm[1, 1]) == 0.0  # all-zero stays 0 (no NaN from 0/0)
    valid = torch.ones(3, 3, dtype=torch.bool)
    valid[0, 0] = valid[1, 1] = False
    torch.testing.assert_close(norm[valid], torch.ones(int(valid.sum())), rtol=0, atol=1e-6)
    assert torch.isfinite(out).all()
    # direction is unchanged: the normalized vector is the dequantized one rescaled
    raw = AEFZarrDataset._dequantize(_int8_sample())
    torch.testing.assert_close(out[:, 0, 2, 2] * raw[:, 0, 2, 2].norm(), raw[:, 0, 2, 2])


def test_flag_absent_means_unchanged(tmp_path, monkeypatch):
    ds = _ds(tmp_path, monkeypatch)
    assert ds.l2_normalize is False
    out = ds[None]["surf"]  # type: ignore[index]
    torch.testing.assert_close(out, AEFZarrDataset._dequantize(_int8_sample()), rtol=0, atol=0)
    assert float(out.pow(2).sum(0).sqrt().max()) < 1.0  # the short vectors stay short


def _builder():
    spec = importlib.util.spec_from_file_location("build_olmoearth_lcc", _ROOT / "scripts" / "build_olmoearth_lcc.py")
    assert spec is not None and spec.loader is not None
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b

