"""CenterScoreMask (val.score_center_px): only the stations inside the central N x N window of
the crop stay scored; everything else in the mask is zeroed, values untouched."""

from __future__ import annotations

import pytest
import torch

from vernier.data.transforms import CenterScoreMask


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_keeps_only_the_central_window(dtype):
    m = torch.ones(4, 1, 240, 240).to(dtype)
    x = torch.randn(4, 1, 240, 240)
    out = CenterScoreMask(mask_key="stations_mask", px=144)({"stations_mask": m.clone(), "stations_x": x})
    k = out["stations_mask"]
    assert k.dtype == dtype and k.shape == m.shape
    kept = k.to(torch.bool)
    assert int(kept[0, 0].sum()) == 144 * 144
    assert kept[:, :, 48:192, 48:192].all() and not kept[:, :, :48].any() and not kept[:, :, 192:].any()
    assert not kept[:, :, :, :48].any() and not kept[:, :, :, 192:].any()
    assert torch.equal(out["stations_x"], x)  # values untouched


def test_centre_matches_a_144_centre_crop_of_the_same_tile():
    """The kept window is exactly the centre crop a 144 px run takes of a tile with the same centre."""
    g = torch.Generator().manual_seed(0)
    m = (torch.rand(1, 1, 240, 240, generator=g) < 0.01).float()
    out = CenterScoreMask(mask_key="k", px=144)({"k": m.clone()})["k"]
    top = (240 - 144) // 2
    assert torch.equal(out[..., top : top + 144, top : top + 144], m[..., top : top + 144, top : top + 144])
    assert float(out.sum()) == float(m[..., top : top + 144, top : top + 144].sum())


def test_rejects_a_window_larger_than_the_crop():
    with pytest.raises(ValueError, match="exceeds"):
        CenterScoreMask(mask_key="k", px=300)({"k": torch.ones(1, 1, 240, 240)})
