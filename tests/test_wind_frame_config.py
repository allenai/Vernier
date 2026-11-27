"""``hrrr_wind_frame`` config plumbing (wiki/data/wind_frame.md): new runs compose ``earth``, an old
run's cfg.yaml without the key resolves to ``grid``, recipe D ships the per-sample ``lon`` the
physics rotation needs, and the frame-sensitive kinematic losses are refused in the earth frame."""

from __future__ import annotations

from typing import Any, cast

import pytest
from omegaconf import OmegaConf

from vernier.data.wind_frame import cfg_wind_frame
from vernier.train import check_wind_frame_losses, load_cfg, prior_extra_meta_keys

D = "phys_mean_fc_4vars_covhead_d"


def _d():
    return load_cfg(["region=checkerboard_conus_train"], config_name=D)


def test_earth_frame_refuses_frame_sensitive_losses():
    base = {"hrrr_wind_frame": "earth"}
    # rotation-invariant CurlDiv settings pass
    check_wind_frame_losses(OmegaConf.create({**base, "phys": {"weight": 1.0}}))
    check_wind_frame_losses(OmegaConf.create({**base, "phys": {"weight": 1.0, "reduction": "fair_energy"}}))
    check_wind_frame_losses(
        OmegaConf.create({**base, "phys_head": {"variant": "physics_mean", "struct_fc_weight": 1.0}})
    )
    bad: list[dict[str, Any]] = [
        {"phys": {"weight": 1.0, "reduction": "l1"}},
        {"phys": {"weight": 1.0, "reduction": "fair_crps"}},
        {"phys": {"weight": 1.0, "lam_div": 2.0, "lam_curl": 1.0}},
        {"phys_head": {"variant": "physics_mean", "struct_fc_weight": 1.0, "struct_fc_reduction": "l1"}},
        {"div": {"weight": 0.1}},
    ]
    for over in bad:
        with pytest.raises(ValueError, match="hrrr_wind_frame=earth"):
            check_wind_frame_losses(OmegaConf.create({**base, **over}))
        check_wind_frame_losses(OmegaConf.create({"hrrr_wind_frame": "grid", **over}))  # grid: no guard
        check_wind_frame_losses(OmegaConf.create(over))  # absent key = grid
