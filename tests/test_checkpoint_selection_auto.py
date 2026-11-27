"""best.pt criteria: `metrics: auto` gives one term per PREDICTED station variable (prob = ensemble
CRPS, det = MAE), and `baselines: auto` scores each relative to the HRRR MAE at the same stations."""

from __future__ import annotations

import math

import pytest
from omegaconf import OmegaConf

from vernier.checkpoint_selection import checkpoint_criterion
from vernier.fgn_mode import apply_deterministic_fgn
from vernier.train import load_cfg

VARS4 = ("u10", "v10", "t2m", "td")


def _criterion(master: str):
    cfg = load_cfg([], config_name=master)
    apply_deterministic_fgn(cfg)
    return checkpoint_criterion(cfg)


def test_auto_baselines_need_auto_metrics():
    cfg = OmegaConf.create(
        {
            "objective": "regression",
            "checkpoint_selection": {
                "det": {"direction": "min", "reduction": "mean", "metrics": ["val/u10/phys/mae"], "baselines": "auto"}
            },
        }
    )
    with pytest.raises(ValueError, match="baselines=auto"):
        checkpoint_criterion(cfg)
