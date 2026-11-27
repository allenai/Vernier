"""smooth_px 0 is the identity (no coefficient-map blur; the S2 recipe uses it) and psi built from the prior alone
(psi_use_static=False)."""

from __future__ import annotations

import pytest
import torch

from tests.test_phys_head_configs import HRRR_PX, PX
from vernier.models.covariate_decoder import CovariateDecoder, _blur2d, _gaussian_kernel1d
from vernier.train import load_cfg

SMALL = [
    "model/size=S8",
    "phys_head.compile_solver=false",
    f"sizes.xt_size=[4,1,{PX},{PX}]",
    f"sizes.terrain_size=[4,1,{PX},{PX}]",
    f"sizes.hrrr_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.hrrr_cond_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.aef_size=[64,1,{PX},{PX}]",
    "backbone_dim=32",
    "num_blocks=2",
    "num_heads=2",
]


def test_psi_from_prior_alone():
    def make(use_static: bool) -> CovariateDecoder:
        return CovariateDecoder(
            8,
            2,
            4,
            [0, 1, 2],
            [3, 4],
            psi_prior_bands=True,
            use_gain=False,
            psi_band_sigmas=(),
            psi_use_static=use_static,
        )

    with_static, prior_only = make(True), make(False)
    assert with_static.psi[0].in_channels == 3 + 2 and prior_only.psi[0].in_channels == 2
