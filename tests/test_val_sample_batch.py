"""``_val_sample_batch``: a regressor without an FGN ensemble validates at the FULL val.batch_size
(2026-10-19 training-path audit, M4: deterministic runs divided by val.crps_members=4 and ran
inline val at batch 40 instead of 160). The split mirrors the in-loop ``do_crps`` gate."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from vernier.train import _val_ensemble_size, _val_sample_batch, load_cfg


def _cfg(objective: str, crps: int = 4, batch: int = 160, **extra):
    return OmegaConf.create(
        {
            "objective": objective,
            "val": {"batch_size": batch, "crps_members": crps},
            "trainer": {"batch_size": 280},
            **extra,
        }
    )


def test_regression_has_no_ensemble():
    cfg = _cfg("regression")
    assert _val_ensemble_size(cfg) == 1
    assert _val_sample_batch(cfg) == 160


def test_fm_packs_the_crps_members():
    cfg = _cfg("fm")
    assert _val_ensemble_size(cfg) == 4
    assert _val_sample_batch(cfg) == 40


def test_fgn_regression_is_the_exception():
    assert _val_sample_batch(_cfg("regression", fgn={"enabled": True})) == 40
    assert _val_sample_batch(_cfg("regression", fgn={"enabled": True, "deterministic": True})) == 160


def test_fm_rejects_a_non_divisible_batch():
    with pytest.raises(ValueError, match="divisible"):
        _val_sample_batch(_cfg("fm", batch=150))
    # the same batch is fine for a regressor (ensemble 1)
    assert _val_sample_batch(_cfg("regression", batch=150)) == 150

