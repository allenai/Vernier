"""proj3d_forcing=anomaly + proj3d_pad_px (2026-10-20 wind-prior review, B1).

With the legacy full-elevation forcing and λ = 0 on the bare crop sides, a uniform regional slope (fully
resolved by the 3 km background) becomes a speed gradient anchored to the crop edges, and the same pixel
gets a different prior in different crops. The anomaly-forced, halo-padded solve removes both."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from vernier.physics import WindPriorConfig, compute_wind_prior
from vernier.physics.prior_pins import solver_knobs

H = W = 64
P = 15  # the loader's terrain halo at 100 m / 3 km
DX = 100.0


def _cfg(mode: str = "mass", **kw) -> WindPriorConfig:
    base = WindPriorConfig(
        projection="mesh",
        jh_enabled=False,
        proj3d_layers=8,
        proj3d_vgrowth=1.3,
        proj3d_iters=1000,
        proj3d_tol=1e-5,
        proj3d_precond="fastpoisson",
        h_b=150.0,
        H0=1000.0,
        rough_gamma=0.75,
        proj3d_alpha=0.5,
        z0c_smooth_px=4.0,
        **solver_knobs(mode),
    )
    return dataclasses.replace(base, **kw)


def _speed(big: torch.Tensor, cfg: WindPriorConfig) -> torch.Tensor:
    """big: (H+2P, W+2P) terrain with a P px halo; uniform 6 m/s westerly."""
    core = big[P:-P, P:-P].reshape(1, 1, H, W)
    u = torch.full((1, 1, H, W), 6.0)
    z = torch.full_like(u, 0.03)
    uo, vo = compute_wind_prior(
        u, torch.zeros_like(u), core, z, torch.zeros_like(z), z, (H, W), DX, cfg,
        upsample_mode="bicubic", elevation_halo=big.reshape(1, 1, H + 2 * P, W + 2 * P),
    )  # fmt: skip
    return torch.hypot(uo, vo)[0, 0]


def _plane(slope: float) -> torch.Tensor:
    xx = torch.arange(float(W + 2 * P))[None, :].expand(H + 2 * P, -1)
    return 1000.0 + slope * DX * xx


def _bumps(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(float(n)), torch.arange(float(n)), indexing="ij")
    out = 900.0 + 0.04 * DX * xx  # regional slope + sub-3 km hills
    for _ in range(25):
        cy, cx = (torch.rand(2, generator=g) * n).tolist()
        a = 150.0 + 250.0 * float(torch.rand(1, generator=g))
        out = out + a * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 5.0**2))
    return out


def test_defaults_are_the_legacy_solve():
    big = _bumps(H + 2 * P)
    a = _speed(big, _cfg())
    b = _speed(big, _cfg(proj3d_forcing="full", proj3d_pad_px=0))
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["mass", "fsmom6", "mdrag6"])
def test_uniform_slope_stays_uniform_under_anomaly_forcing(mode):
    big = _plane(0.10)
    legacy = _speed(big, _cfg(mode))
    fixed = _speed(big, _cfg(mode, proj3d_forcing="anomaly", proj3d_pad_px=P))
    # legacy: an edge-anchored gradient across the tile; fixed: (nearly) uniform
    assert float(legacy[:, -4:].mean() - legacy[:, :4].mean()) > 0.15 * float(legacy.mean())
    assert float(fixed.max() - fixed.min()) < 0.04 * float(fixed.mean())


def test_anomaly_forcing_makes_the_prior_crop_independent():
    n = H + 2 * P + 24
    big = _bumps(n, seed=1)

    def shifted(cfg, ox):
        return _speed(big[: H + 2 * P, ox : ox + W + 2 * P], cfg)

    # common footprint, 8 px clear of either tile's edge (an isolated hill within ~1.5 km of the padded solve
    # edge still feels λ = 0 — the review's edge-distance probe; tiles here are 64 px, not 144)
    res = []
    for cfg in (_cfg(), _cfg(proj3d_forcing="anomaly", proj3d_pad_px=P)):
        s0, s1 = shifted(cfg, 0), shifted(cfg, 24)
        d = (s0[8:-8, 24 + 8 : -8] - s1[8:-8, 8 : -24 - 8]).square().mean().sqrt()
        res.append(float(d))
    legacy, fixed_d = res
    assert legacy > 0.05, res
    assert fixed_d < 0.3 * legacy, res
    # the sub-3 km hills still shape the field
    fixed = shifted(_cfg(proj3d_forcing="anomaly", proj3d_pad_px=P), 0)
    assert float(fixed.std()) > 0.1


def test_halo_must_cover_the_pad():
    big = _plane(0.02)
    with pytest.raises(ValueError, match="proj3d_pad_px"):
        _speed(big, _cfg(proj3d_pad_px=P + 1))


def test_forcing_knobs_are_inert_outside_the_mesh_solve():
    """calibrate_prior's report builds its "no projection" ablation by replacing `projection` on the fitted mesh
    config — the slope-fix knobs must not make that raise (2026-10-20 refit crash)."""
    WindPriorConfig(projection="none", proj3d_forcing="anomaly", proj3d_pad_px=15)
    big = _plane(0.05)
    a = _speed(big, dataclasses.replace(_cfg(), projection="none"))
    b = _speed(big, dataclasses.replace(_cfg(proj3d_forcing="anomaly", proj3d_pad_px=P), projection="none"))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        WindPriorConfig(projection="mesh", proj3d_forcing="bogus")


def test_terrain_smoothing_is_opt_in_and_spreads_the_crest():
    """proj3d_terrain_sigma_px (2026-10-20): 0 = byte-identical; > 0 lowers a knife-edge crest's peak speed-up."""
    n = H + 2 * P
    xx = torch.arange(float(n))[None, :].expand(n, -1)
    big = 1000.0 + 300.0 * (1.0 - (xx - n / 2).abs() / 4.0).clamp_min(0.0)  # 1-2 px wide N-S ridge
    base = _cfg(proj3d_recon="face", proj3d_forcing="anomaly", proj3d_pad_px=P)
    a = _speed(big, base)
    torch.testing.assert_close(a, _speed(big, dataclasses.replace(base, proj3d_terrain_sigma_px=0.0)), rtol=0, atol=0)
    b = _speed(big, dataclasses.replace(base, proj3d_terrain_sigma_px=1.5))
    assert float(b.max()) < float(a.max())
