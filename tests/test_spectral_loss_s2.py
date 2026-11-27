"""S2 recipe integration for the wind spectral ceiling; common loss tests live in test_spectral_loss."""

from __future__ import annotations

import math

import pytest
import torch

from vernier.phys_head import phys_head_losses, wind_spectral_excess
from vernier.train import load_cfg


def test_fgn_members_score_the_ensemble_mean():
    """Under FGN (members K x B) the ceiling scores the ensemble mean, never a member (the spread stays free)."""

    g = torch.Generator().manual_seed(4)
    base = torch.randn(2, 4, 1, 32, 32, generator=g) * 0.3
    members = base.unsqueeze(0) + torch.randn(3, 2, 4, 1, 32, 32, generator=g)
    bands = [(500.0, 1600.0), (200.0, 500.0)]
    l_k, _ = wind_spectral_excess(members, base, (2, 3), res_m=100.0, bands_m=bands, tau=2.0, floor_frac=0.01)
    l_m, _ = wind_spectral_excess(members.mean(0), base, (2, 3), res_m=100.0, bands_m=bands, tau=2.0, floor_frac=0.01)
    assert torch.allclose(l_k, l_m)


def test_weighted_spec_term_is_logged():
    from vernier.phys_head import phys_head_log

    spec = {"spec_w": 0.01}
    out = {"delta": torch.zeros(1), "u_final": (torch.zeros(1), torch.zeros(1)), "diag": {}}
    log = phys_head_log(out, {"spec": torch.tensor(2.0)}, spec)
    assert log["phys_head/wloss_spec"] == pytest.approx(0.02)
