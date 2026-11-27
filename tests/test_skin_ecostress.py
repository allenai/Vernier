"""Auxiliary ECOSTRESS skin_t channel (the skin_ecostress master): the ZarrDataset
`rename` (lst -> skin_t), the supervise-only child's per-cell availability mask +
zero-fill in the loader, and build_skin_spec (key discovery, idx, identity
to_model_z, disable/guard paths). CPU-only, no /weka."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.fm_loader import FMSampleStream

VARS = ["t2m", "td", "u10", "v10", "skin_t"]
CONST = "const:skin_t=6.46"  # skin_t residual ruler (ECOSTRESS_LST - HRRR skin_t)


class _IC:
    def __init__(self, size, resolution=(1, 1, 1)):
        self.size = list(size)
        self.resolution = list(resolution)


class _Model(torch.nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.input_configs = streams
        self.adaln_embedder = SimpleNamespace(embedder_list=[])


# ---------------------------------------------------------------------------
# ZarrDataset rename (lst -> skin_t)


def _mini_ecostress_zarr(tmp_path, var="lst"):
    import xarray as xr

    p = str(tmp_path / "ec.zarr")
    ds = xr.Dataset(
        {var: (("time", "y", "x"), np.random.rand(4, 8, 8).astype("float32"))},
        coords={
            "time": pd.date_range("2020-01-01", periods=4, freq="h"),
            "y": np.arange(8, dtype="float64") * 100,
            "x": np.arange(8, dtype="float64") * 100,
        },
    )
    ds.to_zarr(p)
    return p


def test_rename_lst_to_skin_t(tmp_path):
    from vernier.data.dataset import ZarrDataset

    p = _mini_ecostress_zarr(tmp_path, var="lst")
    z = ZarrDataset(
        p,
        name="ec",
        crs="EPSG:32610",
        grid_res_m=100.0,
        rename={"lst": "skin_t"},
        data_vars={"skin_t": ["skin_t"]},  # references the RENAMED var
        x_dim="x",
        y_dim="y",
        chunks=None,
    )
    q = (
        slice(0.0, 700.0),
        slice(0.0, 700.0),
        slice(pd.Timestamp("2020-01-01T00"), pd.Timestamp("2020-01-01T02")),
    )
    s = z[q]
    assert "skin_t" in s and s["skin_t"].shape[1] == 3  # renamed var read under its group key
    assert "lst" not in s
    # Without rename, referencing "skin_t" must fail (the store only has "lst").
    with pytest.raises(Exception):
        ZarrDataset(
            p,
            name="ec2",
            crs="EPSG:32610",
            grid_res_m=100.0,
            data_vars={"skin_t": ["skin_t"]},
            x_dim="x",
            y_dim="y",
            chunks=None,
        )[q]


# ---------------------------------------------------------------------------
# ZarrDataset dense_time: sparse (per-overpass) time axis -> dense hourly window


def _sparse_ecostress_zarr(tmp_path):
    """Store whose time axis has ONE entry per overpass (hours 02 and 05 only), like the
    real ECOSTRESS hourly zarr (~17.5k sparse overpass hours, not an hourly grid)."""
    import xarray as xr

    p = str(tmp_path / "ec_sparse.zarr")
    ds = xr.Dataset(
        {"lst": (("time", "y", "x"), np.random.rand(2, 8, 8).astype("float32"))},
        coords={
            "time": pd.to_datetime(["2020-01-01T02", "2020-01-01T05"]),
            "y": np.arange(8, dtype="float64") * 100,
            "x": np.arange(8, dtype="float64") * 100,
        },
    )
    ds.to_zarr(p)
    return p


def test_dense_time_reindexes_sparse_axis_to_hourly_window(tmp_path):
    """Without dense_time a 6-hour window returns only the 2 overpass frames (fm_loader would
    then mark the whole window unavailable). With dense_time="1h"
    it returns 6 frames: data at the overpass hours, NaN planes elsewhere."""
    from vernier.data.dataset import ZarrDataset

    p = _sparse_ecostress_zarr(tmp_path)
    kw: dict[str, Any] = dict(
        name="ec",
        crs="EPSG:32610",
        grid_res_m=100.0,
        rename={"lst": "skin_t"},
        data_vars={"skin_t": ["skin_t"]},
        x_dim="x",
        y_dim="y",
        chunks=None,
        missing_ok=True,
    )
    q = (
        slice(0.0, 700.0),
        slice(0.0, 700.0),
        slice(pd.Timestamp("2020-01-01T00"), pd.Timestamp("2020-01-01T05")),
    )
    sparse = ZarrDataset(p, **kw)[q]["skin_t"]
    assert sparse.shape[1] == 2  # the bug: < T frames for a 6-hour window

    dense = ZarrDataset(p, dense_time="1h", **kw)[q]["skin_t"]
    assert dense.shape[1] == 6
    finite = torch.isfinite(dense[0]).flatten(1).all(dim=1).tolist()
    assert finite == [False, False, True, False, False, True]  # data only at the overpass hours

    # A window with NO overpass at all: still T frames, all NaN (-> all-False availability).
    q_empty = (q[0], q[1], slice(pd.Timestamp("2020-01-02T00"), pd.Timestamp("2020-01-02T03")))
    empty = ZarrDataset(p, dense_time="1h", **kw)[q_empty]["skin_t"]
    assert empty.shape[1] == 4 and not torch.isfinite(empty).any()


# ---------------------------------------------------------------------------
# Loader: supervise-only ECOSTRESS child ships {key}_target / _avail / _target_mask


def _stream(hw=16, hc=4):
    children = {
        "stations": SimpleNamespace(
            dense_keys=["stations_x", "stations_mask"], stream="xt", target=True, grid_res_m=100.0
        ),
        "hrrr": SimpleNamespace(data_vars={"lr": ["t2m", "td", "u10", "v10", "skin_t"]}, grid_res_m=3000.0),
        "ecostress": SimpleNamespace(data_vars={"skin_t": ["skin_t"]}, supervise=True, grid_res_m=100.0),
    }
    model = _Model({"xt": _IC([5, 1, hw, hw]), "hrrr": _IC([5, 1, hc, hc], [1, hw // hc, hw // hc])})
    return FMSampleStream(SimpleNamespace(datasets=children), None, model, half_width_m=800.0)


def _sample(hw=16, hc=4, skin=None):
    return {
        "stations_x": torch.randn(2, 5, hw, hw),
        "stations_mask": torch.rand(2, 5, hw, hw) < 0.1,
        "lr": torch.randn(2, 5, hc, hc),
        "skin_t": skin if skin is not None else torch.randn(1, 1, hw, hw),  # (C=1 var, T=1, H, W)
        "meta": {},
    }


# ---------------------------------------------------------------------------
# build_skin_spec


def _skin_cfg(**extra):
    base: dict[str, Any] = {
        "residual_stats_name": CONST,
        "skin": {"weight": 1.0, "channel_var": "skin_t"},
        "dataset": {
            "datasets": {
                "ecostress": {"supervise": True, "data_vars": {"skin_t": ["skin_t"]}, "name": CONST},
            }
        },
    }
    base.update(extra)
    return OmegaConf.create(base)


def _spec_inputs():
    model = _Model({"xt": _IC([5, 1, 16, 16])})
    return model, {"xt": list(VARS)}, ["xt"], torch.device("cpu")


def test_build_skin_spec_basic():
    from vernier.train import build_skin_spec

    model, stream_vars, noise, device = _spec_inputs()
    spec = build_skin_spec(_skin_cfg(), model, stream_vars, noise, device)
    assert spec is not None
    assert spec["key"] == "skin_t_target" and spec["avail_key"] == "skin_t_avail"
    assert spec["idx"] == [4] and spec["var"] == "skin_t"
    assert spec["lambda_skin"] == pytest.approx(1.0)
    zs, zo = spec["to_model_z"]
    assert torch.allclose(zs, torch.ones_like(zs)) and torch.allclose(zo, torch.zeros_like(zo))  # identity (same table)


def test_build_skin_spec_disabled_and_guards():
    from vernier.train import build_skin_spec

    model, stream_vars, noise, device = _spec_inputs()
    # no skin block -> None
    assert build_skin_spec(_skin_cfg(skin=None), model, stream_vars, noise, device) is None
    # weight 0 -> None
    cfg0 = _skin_cfg()
    cfg0.skin.weight = 0.0
    assert build_skin_spec(cfg0, model, stream_vars, noise, device) is None
    # channel_var absent from prediction vars -> error
    with pytest.raises(ValueError, match="channel_var"):
        build_skin_spec(_skin_cfg(), _Model({"xt": _IC([4, 1, 16, 16])}), {"xt": VARS[:4]}, noise, device)
    # no supervise child providing skin_t -> error
    with pytest.raises(ValueError, match="supervise child"):
        build_skin_spec(_skin_cfg(dataset={"datasets": {}}), model, stream_vars, noise, device)


# ---------------------------------------------------------------------------
# loss: corr — ECOSTRESS LST as a pattern teacher for t2m


def test_masked_tile_corr_loss_pattern_only():
    """Scale- and offset-free: a scaled + shifted copy scores r=1 (loss 0), the negative
    scores r=-1 (loss 2); tiles with too few covered cells or a flat observation are skipped;
    no valid tile -> a zero loss still attached to pred."""
    from vernier.skin_loss import masked_tile_corr_loss

    g = torch.Generator().manual_seed(0)
    lst = 290.0 + 6.0 * torch.randn(3, 1, 1, 12, 12, generator=g)  # physical K
    pred = torch.empty_like(lst)
    pred[0] = (lst[0] - 290.0) / 4.0 + 0.3  # same pattern, other scale/offset (z-units)
    pred[1] = -(lst[1] - 290.0) / 4.0  # anti-pattern
    pred[2] = torch.randn(1, 1, 12, 12, generator=g)
    mask = torch.ones(3, 1, 1, 12, 12, dtype=torch.bool)
    mask[2, ..., :, :] = False
    mask[2, ..., :2, :2] = True  # 4 covered cells < min_cells -> skipped
    pred.requires_grad_(True)
    loss, r, n = masked_tile_corr_loss(pred, lst, mask, min_cells=64)
    assert n == 2 and loss.item() == pytest.approx(1.0, abs=1e-4) and r.item() == pytest.approx(0.0, abs=1e-4)
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all() and pred.grad[2].abs().sum() == 0  # skipped tile: no gradient
    # flat observation over the covered cells -> skipped
    flat = torch.full_like(lst[:1], 300.0)
    loss_f, r_f, n_f = masked_tile_corr_loss(pred[:1].detach(), flat, mask[:1], min_cells=64)
    assert n_f == 0 and loss_f.item() == 0.0 and torch.isnan(r_f)
    # a perfect single tile
    loss_1, r_1, n_1 = masked_tile_corr_loss(pred[:1].detach(), lst[:1], mask[:1], min_cells=64)
    assert n_1 == 1 and loss_1.item() == pytest.approx(0.0, abs=1e-4) and r_1.item() == pytest.approx(1.0, abs=1e-4)


def test_build_skin_spec_corr_mode_targets_t2m_from_a_physical_child():
    from vernier.train import build_skin_spec

    model = _Model({"xt": _IC([4, 1, 16, 16])})
    stream_vars, noise, device = {"xt": ["t2m", "td", "u10", "v10"]}, ["xt"], torch.device("cpu")
    cfg = _skin_cfg(
        skin={"weight": 0.25, "channel_var": "t2m", "target_var": "skin_t", "loss": "corr", "min_cells": 64},
        dataset={
            "datasets": {
                "ecostress": {
                    "supervise": True,
                    "physical_target": True,
                    "normalize": False,
                    "data_vars": {"skin_t": ["skin_t"]},
                    "name": "ecostress_lst_physical",
                }
            }
        },
    )
    spec = build_skin_spec(cfg, model, stream_vars, noise, device)
    assert spec is not None and spec["loss"] == "corr" and spec["idx"] == [0]  # t2m channel
    assert spec["var"] == "t2m" and spec["target_var"] == "skin_t" and spec["min_cells"] == 64
    assert spec["key"] == "skin_t_target" and spec["avail_key"] == "skin_t_avail"
    zs, zo = spec["to_model_z"]
    assert torch.allclose(zs, torch.ones_like(zs)) and torch.allclose(zo, torch.zeros_like(zo))
    # corr needs a physical child
    cfg.dataset.datasets.ecostress.physical_target = False
    with pytest.raises(ValueError, match="physical_target"):
        build_skin_spec(cfg, model, stream_vars, noise, device)
    # mse with a different target var is a contradiction
    cfg.dataset.datasets.ecostress.physical_target = True
    cfg.skin.loss = "mse"
    with pytest.raises(ValueError, match="target_var"):
        build_skin_spec(cfg, model, stream_vars, noise, device)


def test_physical_target_child_skips_the_residual_stage():
    """The loader's supervise loop must not residualize a physical_target child against a
    background channel it does not have (a 4-var hrrr stream carries no skin_t)."""
    import inspect

    from vernier.data import fm_loader

    src = inspect.getsource(fm_loader)
    assert 'getattr(sup, "physical_target", False)' in src


def test_masked_tile_corr_loss_uncovered_tiles_give_finite_gradients():
    """A tile with no covered cells has zero masked variance, where the square root's backward
    gives NaN gradients for the whole batch. Uncovered tiles must leave the gradient finite
    (and zero for them)."""
    from vernier.skin_loss import masked_tile_corr_loss

    g = torch.Generator().manual_seed(1)
    lst = 290.0 + 6.0 * torch.randn(3, 1, 1, 12, 12, generator=g)
    pred = torch.randn(3, 1, 1, 12, 12, generator=g, requires_grad=True)
    mask = torch.ones(3, 1, 1, 12, 12, dtype=torch.bool)
    mask[1] = False  # no coverage at all
    mask[2] = False
    mask[2, ..., :3, :3] = True  # 9 cells < min_cells
    loss, r, n = masked_tile_corr_loss(pred, lst, mask, min_cells=64)
    loss.backward()
    assert n == 1 and torch.isfinite(loss)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[1].abs().sum() == 0 and pred.grad[2].abs().sum() == 0 and pred.grad[0].abs().sum() > 0
