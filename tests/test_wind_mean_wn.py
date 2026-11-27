"""prior.wind_mean=wn: WindNinja as the wind prior (configs/phys_mean_an_4vars_covhead_reg_halo_wn.yaml)."""

import pytest
import torch

from vernier.phys_head import _wind_mean
from vernier.train import build_prior_spec, load_cfg, prior_extra_dataset_keys, windninja_wind

REG = "region={train:checkerboard_ca_or_train,val:checkerboard_ca_or_val,test:checkerboard_ca_or_test}"


def test_windninja_wind_falls_back_to_the_background_outside_coverage():
    u_bg = torch.full((1, 1, 2, 2), 3.0)
    v_bg = torch.full((1, 1, 2, 2), -1.0)
    wn = torch.zeros(1, 2, 1, 2, 2)
    wn[:, 0, :, 0, 0], wn[:, 1, :, 0, 0] = 5.0, 2.0  # covered cell
    wn[:, 0, :, 0, 1] = float("nan")  # NaN cell -> background
    u, v, cov = windninja_wind(wn, u_bg, v_bg)  # (1, 1) and (1, 0) are zero-filled -> background
    assert cov.tolist() == [[[[True, False], [False, False]]]]
    assert u[0, 0, 0, 0] == 5.0 and v[0, 0, 0, 0] == 2.0
    assert torch.equal(u[0, 0].flatten()[1:], torch.full((3,), 3.0))
    assert torch.equal(v[0, 0].flatten()[1:], torch.full((3,), -1.0))


def test_wind_mean_wn_returns_the_windninja_field_without_a_solve():
    class NoSolve:
        def construct(self, *a, **k):
            raise AssertionError("wind_mean=wn must not run the solve")

    u = torch.randn(2, 1, 4, 4)
    v = torch.randn(2, 1, 4, 4)
    cov = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    cov[0] = False
    diag: dict = {}
    out = _wind_mean(NoSolve(), {"wind_mean": "wn"}, None, None, u * 0, v * 0, None, diag, wn_uv=(u, v, cov))
    assert out[0] is u and out[1] is v
    assert diag["wn_cover"] == pytest.approx(0.5)


def test_hybrid_wind_keeps_the_main_coarse_and_the_fine_structure():
    """hybrid = main solve + the FINE part of (fine solve - main solve): a large-scale difference is
    dropped (the main solve's speed level is kept), a small-scale difference is kept (the fine solve's
    structure)."""
    import math

    from vernier.train import hybrid_wind

    g = torch.Generator().manual_seed(0)
    u_c = torch.randn(2, 1, 128, 128, generator=g)
    xx = torch.arange(128.0).view(1, 1, 1, 128).expand(2, 1, 128, 128)
    smooth = 2.0 * torch.sin(2 * math.pi * xx / 128.0)  # 12.8 km: beyond the 2**4 px cutoff
    sharp = 2.0 * torch.sin(2 * math.pi * xx / 4.0)  # 0.4 km: inside it
    u_s, _ = hybrid_wind(u_c, u_c, u_c + smooth, u_c + smooth, 4)
    u_h, _ = hybrid_wind(u_c, u_c, u_c + sharp, u_c + sharp, 4)
    inner = (slice(None), slice(None), slice(32, 96), slice(32, 96))  # away from the reflect padding
    assert float((u_s - u_c)[inner].abs().mean()) < 0.1 * float(smooth[inner].abs().mean())
    assert float((u_h - u_c - sharp)[inner].abs().mean()) < 0.1 * float(sharp[inner].abs().mean())
    small = torch.randn(1, 1, 16, 16, generator=g)
    assert hybrid_wind(small, small, small * 2, small * 2, 4)[0] is small  # tile below the cutoff -> main solve
    big = small * 2
    assert hybrid_wind(small, small, big, big, 0)[0] is big  # octaves 0 -> the fine solve alone

