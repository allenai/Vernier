"""Unit consistency of the sims residual target (`rescale_factors`): the sims child is
z-scored with its own stats table, the model stream with the station-residual table —
the loss-side conversion must make one physical field out of both."""

from __future__ import annotations

import torch

from vernier.data.transforms import denormalize, rescale_factors

STA = "stations/residual/hrrr_an/bicubic"
SIM = "sims/residual/hrrr_an/bicubic"
VARS = ["u10", "v10"]


def test_rescale_factors_wind_pure_scale():
    scale, offset = rescale_factors(SIM, STA, VARS)
    # station σ ≈ 1.964, sims σ ≈ 0.980 -> ≈ 0.5; wind means are zeroed by the funnel
    for s, o in zip(scale, offset):
        assert 0.4 < s < 0.6, scale
        assert abs(o) < 1e-9, offset
    assert abs(scale[0] - scale[1]) < 1e-9  # isotropic shared std -> identical factors


def test_rescale_roundtrip_physical_identity():
    # a value in sims-z, converted to station-z, must denormalize (with the station
    # table) to the SAME physical m/s as the original does with the sims table
    torch.manual_seed(0)
    v_sim = torch.randn(2, 2, 1, 4, 4)
    scale, offset = rescale_factors(SIM, STA, VARS)
    zs = torch.tensor(scale).view(1, -1, 1, 1, 1)
    zo = torch.tensor(offset).view(1, -1, 1, 1, 1)
    v_sta = v_sim * zs + zo
    phys_a = denormalize(v_sim, SIM, VARS, dim=1)
    phys_b = denormalize(v_sta, STA, VARS, dim=1)
    assert torch.allclose(phys_a, phys_b, atol=1e-5)


def test_identity_when_tables_match():
    scale, offset = rescale_factors(STA, STA, VARS)
    assert all(abs(s - 1.0) < 1e-9 for s in scale) and all(abs(o) < 1e-9 for o in offset)
