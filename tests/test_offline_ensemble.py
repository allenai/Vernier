"""Multi-checkpoint offline ensembles (val.rescore_ensemble, vernier.models.checkpoint_ensemble): member block c of a
K-member ensemble comes from checkpoint c; a member checkpoint of another noise architecture is built from the
``fgn`` settings of its own run."""

import copy

import pytest
from omegaconf import OmegaConf

from vernier.validate import ensemble_member_cfg


def test_member_cfg_takes_the_checkpoint_runs_own_fgn(tmp_path):
    base = OmegaConf.create(
        {
            "run_name": "a",
            "prior": {"h_b": 1.0},
            "fgn": {"mode": "spatial", "surface_source": "hrrr", "rank": 32},
            "model": {"fgn": {"mode": "${fgn.mode}", "surface_source": "${oc.select:fgn.surface_source,null}"}},
        }
    )
    run, other = tmp_path / "run", tmp_path / "other"
    run.mkdir(), other.mkdir()
    OmegaConf.save(base, run / "cfg.yaml")
    ckpt = other / "final.pt"
    assert ensemble_member_cfg(run, base, ckpt) is None  # no cfg.yaml beside the checkpoint: build from cfg
    spoke = copy.deepcopy(base)
    spoke.run_name, spoke.fgn.mode, spoke.fgn.surface_source, spoke.seed = "b", "fgn", None, 43
    OmegaConf.save(spoke, other / "cfg.yaml")
    out = ensemble_member_cfg(run, base, ckpt)
    assert out is not None and out.model.fgn.mode == "fgn" and out.model.fgn.surface_source is None
    assert base.fgn.mode == "spatial" and out.prior.h_b == 1.0 and out.run_name == "a"  # cfg itself untouched
    same = copy.deepcopy(base)
    same.run_name, same.seed = "c", 43
    OmegaConf.save(same, other / "cfg.yaml")
    assert ensemble_member_cfg(run, base, ckpt) is None  # a second seed: same architecture
    bad = copy.deepcopy(spoke)
    bad.prior.h_b = 2.0
    OmegaConf.save(bad, other / "cfg.yaml")
    with pytest.raises(ValueError, match="prior.h_b"):
        ensemble_member_cfg(run, base, ckpt)
