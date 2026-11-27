"""prior.elev_nan_sea_level (2026-10-20): loader-zero-filled NaN terrain (open ocean) reads 0 m, not the stats mean."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf

from vernier.train import _elev_m, _elev_nan_spec

TV = ["elevation", "normal_e_earth", "normal_n_earth", "normal_up"]
MEAN, STD = 734.7, 693.0


def _terrain():
    t = torch.zeros(1, 4, 1, 4, 4)
    t[:, 0] = (
        torch.tensor([[0.0, 100.0, 200.0, 734.7]]).repeat(4, 1) - MEAN
    ) / STD  # last column: real land at the mean
    t[:, 3] = 1.0
    t[:, 1, :, :, 3] = 0.01  # real land has a non-zero normal
    t[:, 0, :, 0, 0] = 0.0  # a loader NaN cell: z exactly 0, normals (0, 0, 1)
    return t.half()


def _spec(on: bool):
    cfg = OmegaConf.create({"prior": {"elev_nan_sea_level": on}})
    return {"elev_idx": 0, "elev_mean": MEAN, "elev_std": STD, **_elev_nan_spec(cfg, TV)}


def test_nan_cells_become_sea_level_only_when_on():
    t = _terrain()
    off, on = _elev_m(t, _spec(False)), _elev_m(t, _spec(True))
    assert abs(float(off[0, 0, 0, 0]) - MEAN) < 1.0  # legacy: the stats mean
    assert float(on[0, 0, 0, 0]) == 0.0
    # every other cell is unchanged (incl. real land that sits at the mean elevation)
    mask = torch.ones_like(on, dtype=torch.bool)
    mask[0, 0, 0, 0] = False
    torch.testing.assert_close(on[mask], off[mask])
