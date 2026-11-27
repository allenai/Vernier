"""Single-stream band interpolant: Gaussian filter + band loss for ``x1 = r_sta + HF(r_sim)``.

The station residual enters RAW (no low-pass), so the obs level is exact (no dilution, no
kernel fill). The STATION loss term is full-field, masked to the sparse stations (level +
texture there); the SIM loss term is the high-pass on wind channels (texture, dense).
"""

from __future__ import annotations

import torch

from vernier.train import band_split_loss, gaussian_lowpass

B, C, T, H, W = 2, 2, 1, 16, 16
WIND = torch.tensor([0.0, 1.0]).view(1, C, 1, 1, 1)  # channel 1 = wind/sims, channel 0 = non-wind
SIGMA = 2.0


def _checkerboard(channel):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    cb = torch.zeros(B, C, T, H, W)
    cb[:, channel, 0] = ((-1.0) ** (yy + xx)).expand(B, H, W)
    return cb


def test_lowpass_preserves_constant():
    x = torch.full((B, C, T, H, W), 2.0)
    assert (gaussian_lowpass(x, SIGMA) - 2.0).abs().max() < 1e-5


def test_lowpass_kills_checkerboard():
    cb = _checkerboard(1)
    assert gaussian_lowpass(cb, SIGMA).abs().mean() < 1e-2  # high-freq removed by the blur


def _loss(v, u):
    return band_split_loss(v, u, mask=torch.ones(B, C, T, H, W), wind_mask=WIND, sigma=SIGMA)


def test_level_offset_on_wind_is_station_only():
    """A DC offset on wind shows in the (full-field) station term; the high-pass sim term ~ignores it."""
    v = torch.randn(B, C, T, H, W)
    u = v.clone()
    u[:, 1] += 1.3
    l_sta, l_sim = _loss(v, u)
    assert abs(l_sta.item() - 1.3**2 / C) < 1e-3  # full-field station term carries the level offset
    assert l_sim.item() < 1e-5  # high-pass drops the DC


def test_highfreq_on_wind_is_in_both_terms():
    """A high-frequency error on wind shows in BOTH terms now: the station term is FULL-field
    (not low-passed), and the sim term is the high-pass."""
    v = torch.randn(B, C, T, H, W)
    u = v + _checkerboard(1)
    l_sta, l_sim = _loss(v, u)
    assert l_sta.item() > 0.1  # full-field station term sees the texture too
    assert l_sim.item() > 0.1  # sim high-pass term supervises the texture


def test_nonwind_channel_is_full_field_station_only():
    """Non-wind channels: full-field station term, excluded from the (wind-only) sim term."""
    v = torch.randn(B, C, T, H, W)
    u = v.clone()
    u[:, 0] += 0.7
    l_sta, l_sim = _loss(v, u)
    assert abs(l_sta.item() - 0.7**2 / C) < 1e-3
    assert l_sim.item() < 1e-5


def test_band_split_loss_differentiable():
    v = torch.randn(B, C, T, H, W, requires_grad=True)
    u = torch.randn(B, C, T, H, W)
    l_sta, l_sim = _loss(v, u)
    (l_sta + l_sim).backward()
    assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0


def test_interpolant_keeps_raw_obs_no_dilution():
    """x1 = r_sta + HF(r_sim): the RAW station value is preserved (the fix — no low-pass/dilution)."""
    r_sta = torch.zeros(B, C, T, H, W)
    r_sta[:, 1, 0, 8, 8] = 5.0  # one 'station' obs on the wind channel; zero fill elsewhere
    r_sim = torch.zeros(B, C, T, H, W)
    r_sim[:, 1] = torch.randn(B, T, H, W)
    g_sim = gaussian_lowpass(r_sim, SIGMA)
    wind = WIND.bool()
    x1 = torch.where(wind, r_sta + (r_sim - g_sim), r_sta)
    assert torch.allclose(x1[:, 0], r_sta[:, 0])  # non-wind untouched
    assert torch.allclose(x1[:, 1] - (r_sim - g_sim)[:, 1], r_sta[:, 1])  # subtract sim HF -> exact raw r_sta
    assert abs(float(x1[0, 1, 0, 8, 8] - (r_sim - g_sim)[0, 1, 0, 8, 8]) - 5.0) < 1e-4  # obs exact, not diluted
    # contrast: low-passing the sparse station (the rejected composite) would dilute the spike
    assert float(gaussian_lowpass(r_sta, SIGMA)[0, 1, 0, 8, 8].abs()) < 1.0
