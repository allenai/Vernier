"""Blob diagnostics: the shifted centre crop, the decoder impulse response and the val dump."""

from __future__ import annotations

import pytest
import torch

import vernier.train as train
from tests.test_sample_metrics import _tiny_model
from vernier.data.dummy import make_dummy_station_dataset
from vernier.data.transforms import StreamRandomCrop
from vernier.models.earthdit import ConvTokenDecoder


def _centre_crop(offset):
    return StreamRandomCrop(
        target_key="x",
        key_grid_res={"x": 100.0},
        key_patch={},
        target_res_px=32,
        crop_mode="center",
        center_offset_px=offset,
    )


def test_center_offset_shifts_the_crop_by_exact_pixels():
    field = torch.arange(96 * 96, dtype=torch.float32).reshape(1, 96, 96)
    base = _centre_crop((0, 0))({"x": field})["x"]
    shifted = _centre_crop((8, -4))({"x": field})["x"]
    assert torch.equal(shifted[:, :-8, 4:], base[:, 8:, :-4])  # same content, moved by (8, -4)
    with pytest.raises(ValueError, match="leaves the fetch"):
        _centre_crop((40, 0))({"x": field})


def test_impulse_response_is_local_to_the_perturbed_token():
    torch.manual_seed(0)
    dec = ConvTokenDecoder(dim=16, out_ch=2, patch=8, hidden=8).eval()
    torch.nn.init.normal_(dec.out.weight, std=0.5)  # the output conv is zero-initialised
    tokens = torch.randn(2, 16, 1, 12, 12)
    r = train.decoder_impulse_response(dec, tokens, None, n_dir=2)
    assert len(r["abs"]) == len(r["positions"]) and r["patch"] == 8
    pi, pj = r["positions"][0]
    m = r["abs"][0].sum(0)  # (H, W)
    cy, cx = pi * 8 + 4, pj * 8 + 4
    near = m[cy - 8 : cy + 8, cx - 8 : cx + 8].mean()
    far = m[:16, :16].mean()  # > 4 tokens away
    assert near > 0 and far < 0.05 * near


def test_decoder_internals_dump_for_the_covariate_head():
    from vernier.models.covariate_decoder import CovariateDecoder

    torch.manual_seed(0)
    dec = CovariateDecoder(16, 4, 8, list(range(6)), list(range(6, 10)), hidden=8, k=4).eval()
    for m in dec.output_heads():
        assert isinstance(m, torch.nn.Conv2d)
        torch.nn.init.normal_(m.weight, std=0.5)
    tok, skip = torch.randn(2, 16, 1, 12, 12), torch.randn(2, 10, 1, 96, 96)
    d = train.decoder_internals(dec, tok, skip)
    assert d is not None and d["c"].dtype == torch.float16 and d["c"].shape == (2, 4, 96, 96)
    assert d["terrain"].shape == (2, 1, 96, 96) and d["static_edge"].shape == (2, 1, 96, 96)
    assert train.decoder_internals(ConvTokenDecoder(dim=16, out_ch=2, patch=8, hidden=8), tok, None) is None


def test_diag_weather_covariates():
    from vernier.data.transforms import normalize_like

    vars4 = ["t2m", "td", "u10", "v10"]
    phys = torch.tensor([290.0, 280.0, 3.0, -4.0]).view(1, 4, 1, 1, 1).expand(2, 4, 1, 6, 6)
    cond = {
        "hrrr": normalize_like(phys, "hrrr_an", vars4, dim=1),
        "hrrr_cond": torch.randn(2, 6, 1, 18, 18),
    }
    meta = {"hour": torch.tensor([3, 15]), "lead_hour": torch.tensor([4, 4])}
    w = train._diag_weather(cond, meta, "hrrr", "hrrr_an", vars4)
    assert w["bg"].shape == (2, 4, 6, 6) and torch.allclose(
        w["bg"].float()[:, 2:].mean((0, 2, 3)), phys[0, 2:, 0, 0, 0], atol=0.05
    )
    assert w["hrrr_cond_mean"].shape == (2, 6) and w["hour"].tolist() == [3, 15] and "doy" not in w
    assert "bg" not in train._diag_weather(cond, meta, "hrrr", "hrrr_an", ["u10", "v10"])
