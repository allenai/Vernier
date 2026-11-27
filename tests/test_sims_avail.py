"""Stage-3 sims regularizer for the mean_residual corrector (wiki/corrdiff_fc.md):
per-sample availability mask (loader), `missing_ok` empty-window fetches,
availability-masked CurlDiv matching, the all-unavailable gating math, and the
phys-only build_sims_spec branch. CPU-only, no /weka."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.fm_loader import FMSampleStream
from vernier.metrics import CurlDivLoss

VARS = ["t2m", "td", "u10", "v10"]
CONST = "const:t2m=4,td=5,u10=2.5,v10=2.5"


class _IC:
    def __init__(self, size, resolution=(1, 1, 1)):
        self.size = list(size)
        self.resolution = list(resolution)


class _Model(torch.nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.input_configs = streams
        self.adaln_embedder = SimpleNamespace(embedder_list=[])


def _stream(hw=16, hc=4):
    children = {
        "stations": SimpleNamespace(
            dense_keys=["stations_x", "stations_mask"], stream="xt", target=True, grid_res_m=100.0
        ),
        "hrrr": SimpleNamespace(data_vars={"lr": ["u10", "v10"]}, grid_res_m=3000.0),
        "sims": SimpleNamespace(data_vars={"sims": ["u10", "v10"]}, supervise=True, grid_res_m=100.0),
    }
    model = _Model({"xt": _IC([2, 1, hw, hw]), "hrrr": _IC([2, 1, hc, hc], [1, hw // hc, hw // hc])})
    return FMSampleStream(SimpleNamespace(datasets=children), None, model, half_width_m=800.0)


def _sample(hw=16, hc=4, sims=None):
    return {
        "stations_x": torch.randn(2, 1, hw, hw),
        "stations_mask": torch.rand(2, 1, hw, hw) < 0.1,
        "lr": torch.randn(2, 1, hc, hc),
        "sims": sims if sims is not None else torch.randn(2, 1, hw, hw),
        "meta": {},
    }


# ---------------------------------------------------------------------------
# Loader availability mask


# ---------------------------------------------------------------------------
# missing_ok on a real (tiny) zarr


def _mini_zarr(tmp_path):
    import xarray as xr

    p = str(tmp_path / "mini.zarr")
    ds = xr.Dataset(
        {v: (("time", "y", "x"), np.random.rand(4, 8, 8).astype("float32")) for v in ("u10", "v10")},
        coords={
            "time": pd.date_range("2020-01-01", periods=4, freq="h"),
            "y": np.arange(8, dtype="float64") * 100,
            "x": np.arange(8, dtype="float64") * 100,
        },
    )
    ds.to_zarr(p)
    return p


def test_missing_ok_returns_empty_frames_not_indexerror(tmp_path):
    from vernier.data.dataset import ZarrDataset

    p = _mini_zarr(tmp_path)
    kw: dict[str, Any] = dict(
        crs="EPSG:32610", grid_res_m=100.0, data_vars={"sims": ["u10", "v10"]}, x_dim="x", y_dim="y", chunks=None
    )
    q_out = (slice(0.0, 700.0), slice(0.0, 700.0), slice(pd.Timestamp("2021-06-01T00"), pd.Timestamp("2021-06-01T02")))
    z_ok = ZarrDataset(p, name="mini", missing_ok=True, **kw)
    s = z_ok[q_out]
    assert s["sims"].shape[1] == 0  # empty frames, no raise
    z_strict = ZarrDataset(p, name="mini2", **kw)
    with pytest.raises(IndexError):
        z_strict[q_out]  # default behavior preserved
    q_in = (slice(0.0, 700.0), slice(0.0, 700.0), slice(pd.Timestamp("2020-01-01T00"), pd.Timestamp("2020-01-01T02")))
    assert z_ok[q_in]["sims"].shape[1] == 3  # in-range fetch unchanged


def test_single_instant_query_is_in_range(tmp_path):
    """A zero-length time slice (the an_ref valid time) must read its one frame: pandas 3.1 made the right-closed
    (a, a] interval overlap nothing, so every such read raised IndexError and the sample was dropped."""
    from vernier.data.dataset import ZarrDataset

    z = ZarrDataset(
        _mini_zarr(tmp_path), name="mini", crs="EPSG:32610", grid_res_m=100.0, data_vars={"sims": ["u10", "v10"]},
        x_dim="x", y_dim="y", chunks=None,
    )  # fmt: skip
    a = pd.Timestamp("2020-01-01T01")
    assert z[(slice(0.0, 700.0), slice(0.0, 700.0), slice(a, a))]["sims"].shape[1] == 1


# ---------------------------------------------------------------------------
# Availability-masked CurlDiv matching


def test_curl_div_availability_mask_matches_manual_per_sample():
    torch.manual_seed(0)
    op = CurlDivLoss(band_weights=[0, 1, 1])
    e = torch.randn(3, 2, 1, 24, 24)
    avail = torch.ones(3, 1, 1, 24, 24)
    avail[1] = 0.0  # sample 1 fully unavailable
    per = op(e, mask=avail[:, 0])
    assert per.shape == (3,)
    assert per[1] == 0.0  # empty mask -> clamped denominator -> exact 0
    for b in (0, 2):
        solo = op(e[b : b + 1], mask=avail[b : b + 1, 0])
        assert torch.allclose(per[b], solo[0], atol=1e-6)


def test_all_unavailable_batch_contributes_zero_with_finite_grads():
    torch.manual_seed(1)
    op = CurlDivLoss()
    pred = torch.randn(2, 2, 1, 16, 16, requires_grad=True)
    sims = torch.randn(2, 2, 1, 16, 16)
    av = torch.zeros(2, 1, 1, 16, 16)
    per = op(pred - sims, mask=av[:, 0])
    avail_b = (av.mean(dim=(1, 2, 3, 4)) >= 0.5).float()
    keep = torch.rand(2).pow(2) * avail_b  # the loss-site t-gate x availability gate
    phys = (per * keep).sum() / keep.sum().clamp(min=1e-8)
    assert phys.item() == 0.0
    phys.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and (pred.grad == 0).all()


def test_absolute_matching_equals_scaled_residual_matching():
    # isotropy: with μ ≡ 0 and shared wind scale s, CurlDiv(s·x̂₁ − sims) == s²·CurlDiv(x̂₁ − sims/s)
    torch.manual_seed(2)
    op = CurlDivLoss()
    s = 2.5
    x1 = torch.randn(2, 2, 1, 16, 16)
    sims = torch.randn(2, 2, 1, 16, 16)
    assert torch.allclose(op(s * x1 - sims), (s**2) * op(x1 - sims / s), atol=1e-4)


# ---------------------------------------------------------------------------
# build_sims_spec: the phys-only mean_residual branch


def _spec_inputs():
    model = _Model({"xt": _IC([4, 1, 16, 16])})
    return model, {}, {"xt": list(VARS)}, ["xt"], torch.device("cpu")


def _mr_cfg(**extra):
    base = {
        "target_mode": "mean_residual",
        "mu_ckpt": "dummy_stage1.pt",  # presence gates the frozen-μ branch (never loaded here)
        "residual_stats_name": CONST,
        "sims": {"channel_vars": ["u10", "v10"], "avail_min_frac": 0.5},
        "dataset": {"datasets": {"sims": {"supervise": True, "normalize": False}}},
    }
    base.update(extra)
    return OmegaConf.create(base)


def test_build_sims_spec_mean_residual_phys_only():
    from vernier.train import build_sims_spec

    model, lw, stream_vars, noise, device = _spec_inputs()
    spec = build_sims_spec(_mr_cfg(), model, lw, stream_vars, noise, device)
    assert spec is not None and spec["phys_only"] and spec["space"] == "physical"
    assert spec["idx"] == [2, 3] and spec["avail_key"] == "sims_avail"
    assert spec["avail_min_frac"] == pytest.approx(0.5)
    # r̃-unit calibration: the shared isotropic const wind scale + the gain dial
    # (analysis-campaign semantics, so phys.weight/texture_gain transfer 1:1)
    assert spec["s_uv"] == pytest.approx(2.5) and spec["texture_gain"] == pytest.approx(1.0)
    cfg_g = _mr_cfg()
    cfg_g.sims.texture_gain = 2.0
    assert build_sims_spec(cfg_g, model, lw, stream_vars, noise, device)["texture_gain"] == pytest.approx(2.0)
    # no sims block -> None (plain stage-2 corrector)
    assert build_sims_spec(_mr_cfg(sims=None), model, lw, stream_vars, noise, device) is None


def test_build_sims_spec_mean_residual_guards():
    from vernier.train import build_sims_spec

    model, lw, stream_vars, noise, device = _spec_inputs()
    with pytest.raises(ValueError, match="normalize: false"):
        cfg = _mr_cfg()
        cfg.dataset.datasets.sims.normalize = True
        build_sims_spec(cfg, model, lw, stream_vars, noise, device)
    with pytest.raises(ValueError, match="xt_source"):
        build_sims_spec(_mr_cfg(xt_source="sims"), model, lw, stream_vars, noise, device)
    with pytest.raises(ValueError, match="Option-B key"):
        cfg = _mr_cfg()
        cfg.sims.p_mask = 0.5
        build_sims_spec(cfg, model, lw, stream_vars, noise, device)
    with pytest.raises(ValueError, match=r"\[u10, v10\]"):
        cfg = _mr_cfg()
        cfg.sims.channel_vars = ["v10", "u10"]
        build_sims_spec(cfg, model, lw, stream_vars, noise, device)
    with pytest.raises(ValueError, match="supervise child"):
        build_sims_spec(_mr_cfg(dataset={"datasets": {}}), model, lw, stream_vars, noise, device)
