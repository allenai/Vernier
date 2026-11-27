"""The validator's one-shot TEST pass: the `test` config block (every knob
defaults to its `val.*` twin via interpolation, overridable per-key), the
effective-cfg construction (`val` block swapped for the test knobs +
eval_split=test), the val/->test/ metric-key rewrite, and the resumable-state
`test_done` flag. No data / no GPU — compose + OmegaConf only."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("hydra")
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from vernier.train import load_cfg  # noqa: E402
from vernier.validate import _as_test_key, _effective_test_cfg, _read_state  # noqa: E402


def test_effective_test_cfg_legacy_cfg_without_test_node():
    """Old run dirs (cfg.yaml predating the test block) fall back to val wholesale."""
    legacy = OmegaConf.create({"val": {"n_samples": 42, "nfe": 7}, "eval_split": "val"})
    eff = _effective_test_cfg(legacy)
    assert eff.eval_split == "test"
    assert eff.val.n_samples == 42 and eff.val.nfe == 7


def test_as_test_key():
    assert _as_test_key("val/mse") == "test/mse"
    assert _as_test_key("val/u10/crps") == "test/u10/crps"
    assert _as_test_key("val_sims/u10/crps") == "test_sims/u10/crps"
    assert _as_test_key("val/samples/003") == "test/samples/003"


def test_read_state_test_done_flag(tmp_path):
    assert _read_state(tmp_path / "missing.json")["test_done"] is False
    # legacy state file (pre-test-pass) gets the default injected
    p = tmp_path / "val_state.json"
    p.write_text(json.dumps({"validated_steps": [200], "best_mse": 0.5, "best_step": 200, "wandb_id": "abc"}))
    st = _read_state(p)
    assert st["test_done"] is False and st["best_step"] == 200
