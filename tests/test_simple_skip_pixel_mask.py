"""SimpleCovariateDecoder.skip_pixel_mask: training-only per-pixel masking of one skip input (Yawen's 26d882f, ported)."""

import pytest
import torch

from vernier.models.simple_decoder import SimpleCovariateDecoder

INPUTS = {"terrain": [0, 1, 2, 3], "aef": [4, 5, 6], "xt": [7, 8]}


def _dec(**kw) -> SimpleCovariateDecoder:
    torch.manual_seed(0)
    return SimpleCovariateDecoder(dim=16, out_ch=2, patch=4, inputs=INPUTS, hidden=8, k=4, bands=3, smooth_px=0.0, **kw)


def test_mask_fraction_shared_over_frames_and_zero_fill():
    dec = _dec(skip_pixel_mask={"aef": 0.5}).train()
    b, t, hw = 3, 2, 16
    sk = torch.rand(b * t, 9, hw, hw) + 1.0  # strictly positive: a zero is a masked pixel
    out = dec._mask_skip(sk.clone(), b, t)
    aef = out[:, 4:7]
    masked = (aef == 0).all(1)  # (B*T, H, W): the whole NoData vector is written
    assert 0.35 < masked.float().mean().item() < 0.65
    assert torch.equal(masked[0], masked[1]) and torch.equal(
        masked[2], masked[3]
    )  # one draw per sample, shared by frames
    assert not torch.equal(masked[0], masked[2])
    assert torch.equal(out[:, :4], sk[:, :4]) and torch.equal(out[:, 7:], sk[:, 7:])  # other inputs untouched


def test_token_mean_fill_is_the_cells_unmasked_mean():
    dec = _dec(skip_pixel_mask={"aef": 0.5}, skip_pixel_mask_fill="token_mean").train()
    b, t, hw = 2, 1, 8
    sk = torch.rand(b * t, 9, hw, hw) + 1.0
    torch.manual_seed(1)
    out = dec._mask_skip(sk.clone(), b, t)
    aef, ref = out[:, 4:7], sk[:, 4:7]
    masked = aef != ref
    for n in range(b * t):
        for i in range(0, hw, 4):
            for j in range(0, hw, 4):
                m = masked[n, 0, i : i + 4, j : j + 4]
                if m.any() and not m.all():
                    cell, keep = ref[n, :, i : i + 4, j : j + 4], ~m
                    mean = (cell * keep).sum((1, 2)) / keep.sum()
                    got = aef[n, :, i : i + 4, j : j + 4][:, m][:, 0]
                    assert torch.allclose(got, mean, atol=1e-5)


def test_eval_untouched_and_training_forward_runs():
    dec = _dec(skip_pixel_mask={"aef": 0.9})
    tokens, skip = torch.randn(2, 16, 1, 4, 4), torch.randn(2, 9, 1, 16, 16)
    dec.eval()
    a, b_ = dec(tokens, skip), dec(tokens, skip)
    assert torch.equal(a, b_)
    dec.train()
    y = dec(tokens, skip)
    assert torch.isfinite(y).all() and y.shape == a.shape


def test_refuses_bad_keys():
    with pytest.raises(ValueError, match="skip_pixel_mask keys"):
        _dec(skip_pixel_mask={"xt": 0.5})
    with pytest.raises(ValueError, match="skip_pixel_mask keys"):
        _dec(skip_pixel_mask={"aef": 1.0})
    with pytest.raises(ValueError, match="skip_pixel_mask_fill"):
        _dec(skip_pixel_mask={"aef": 0.5}, skip_pixel_mask_fill="mean")


def test_skip_dropout_zeroes_whole_samples_shared_over_frames():
    dec = _dec(skip_dropout={"aef": 0.5}).train()
    b, t, hw = 64, 2, 8
    sk = torch.rand(b * t, 9, hw, hw) + 1.0
    out = dec._drop_skip(sk.clone(), b, t)
    aef = out[:, 4:7]
    dropped = (aef == 0).flatten(1).all(1)  # (B*T,): the whole tile, every channel and pixel
    partial = (aef == 0).flatten(1).any(1) & ~dropped
    assert not partial.any()
    assert 0.3 < dropped.float().mean().item() < 0.7
    assert torch.equal(dropped[0::2], dropped[1::2])  # one draw per sample, shared by its frames
    assert torch.equal(out[:, :4], sk[:, :4]) and torch.equal(out[:, 7:], sk[:, 7:])


def test_skip_dropout_eval_untouched_and_refuses_bad_keys():
    dec = _dec(skip_dropout={"aef": 0.9})
    tokens, skip = torch.randn(2, 16, 1, 4, 4), torch.randn(2, 9, 1, 16, 16)
    dec.eval()
    assert torch.equal(dec(tokens, skip), dec(tokens, skip))
    dec.train()
    assert torch.isfinite(dec(tokens, skip)).all()
    with pytest.raises(ValueError, match="skip_dropout keys"):
        _dec(skip_dropout={"xt": 0.3})
    with pytest.raises(ValueError, match="skip_dropout keys"):
        _dec(skip_dropout={"aef": 1.0})


def test_fine_drop_zeroes_the_finest_band_for_a_fraction_of_samples():
    dec = _dec(fine_drop={"aef": 1}, fine_drop_p=0.5).train()
    for m in dec.output_heads():
        torch.nn.init.normal_(m.weight, std=0.1)
    b, t = 64, 2
    tokens, skip = torch.randn(b, 16, t, 4, 4), torch.randn(b, 9, t, 16, 16)
    with torch.no_grad():
        comp = dec.components(tokens, skip)
    z0 = (comp["aef_band_0"] == 0).flatten(1).all(1)  # (B*T,)
    z1 = (comp["aef_band_1"] == 0).flatten(1).all(1)
    assert 0.3 < z0.float().mean().item() < 0.7 and not z1.any()
    assert torch.equal(z0[0::2], z0[1::2])  # one draw per sample, shared by its frames
    assert not (comp["terrain_band_0"] == 0).flatten(1).all(1).any()
    dec.eval()
    with torch.no_grad():
        comp = dec.components(tokens, skip)
    assert not (comp["aef_band_0"] == 0).flatten(1).all(1).any()
    with pytest.raises(ValueError, match="fine_drop"):
        _dec(fine_drop={"aef": 3})
    with pytest.raises(ValueError, match="fine_drop"):
        _dec(fine_drop={"aef": 1}, fine_drop_p=1.0)
