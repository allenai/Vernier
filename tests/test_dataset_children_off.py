"""``dataset_children_off``: drop a dataset child (e.g. the WindNinja ``sims`` supervise child)."""

import pytest
from omegaconf import OmegaConf

from vernier.train import _apply_dataset_children_off


def _cfg(off):
    return OmegaConf.create(
        {
            "dataset_children_off": off,
            "model": {"inputs": {"xt": {}, "hrrr": {}, "terrain": {}}},
            "dataset": {
                "datasets": {
                    "hrrr": {"name": "hrrr"},
                    "stations": {"name": "stations", "target": True},
                    "sims": {"name": "sims", "supervise": True},
                    "terrain": {"name": "terrain"},
                }
            },
        }
    )


def test_drops_child_and_is_idempotent():
    cfg = _cfg(["sims"])
    _apply_dataset_children_off(cfg)
    assert list(cfg.dataset.datasets) == ["hrrr", "stations", "terrain"]
    _apply_dataset_children_off(cfg)
    assert list(cfg.dataset.datasets) == ["hrrr", "stations", "terrain"]


def test_absent_name_is_noop_and_empty_list_is_noop():
    cfg = _cfg(["nope"])
    _apply_dataset_children_off(cfg)
    assert len(cfg.dataset.datasets) == 4
    cfg = _cfg([])
    _apply_dataset_children_off(cfg)
    assert len(cfg.dataset.datasets) == 4


def test_refuses_model_stream_child_and_target_child():
    with pytest.raises(ValueError, match="feeds a model stream"):
        _apply_dataset_children_off(_cfg(["hrrr"]))
    with pytest.raises(ValueError, match="target child"):
        _apply_dataset_children_off(_cfg(["stations"]))

