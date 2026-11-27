"""The `resolution` config group: masters are target-resolution-agnostic and pick the
grid (target_res_px + hrrr_res_px + half_width_m) via `resolution=240px|144px`."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("hydra")
from hydra import compose, initialize  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

OmegaConf.register_new_resolver("len", len, replace=True)

_REPO = Path(__file__).resolve().parents[1]
_STATION_MASTERS = [
    "sims",
    "sims_terrain",
    "sims_terrain_aux",
    "sims_aef",
    "sims_aef_aux",
    "terrain_cond",
    "terrain_cond_aux",
]


def _compose(name, ov):
    with initialize(version_base=None, config_path="../configs"):
        return compose(config_name=name, overrides=ov)


def _preset_half_width(name):
    return float(OmegaConf.load(_REPO / f"configs/resolution/{name}.yaml").half_width_m)


def test_resolution_set_is_restricted():
    """Only the defined presets are selectable — an undefined one is rejected."""
    with pytest.raises(Exception):
        _compose("sims", ["region=conus", "resolution=999px"])

