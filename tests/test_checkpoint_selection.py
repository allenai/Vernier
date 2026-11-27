"""Component-mean selection, resume provenance and checkpoint retention."""

import json
import math
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from vernier.checkpoint_selection import checkpoint_criterion
from vernier.ddp import (
    WIND_SPEED_CRPS,
    checkpoint_best_score,
    find_resume_ckpt,
    improved_checkpoint_score,
    load_ckpt,
    resume_best_score,
    save_ckpt,
)
from vernier.validate import _copy_atomic, _retain


FOUR = ("u10", "v10", "t2m", "td")


def test_baselines_must_match_metrics():
    base = {
        "objective": "regression",
        "checkpoint_selection": {"det": {"direction": "min", "reduction": "mean", "metrics": ["val/a", "val/b"]}},
    }
    for bad in (["val/x"], "val/x", ["val/x", ""]):
        cfg = OmegaConf.create(base)
        cfg.checkpoint_selection.det.baselines = bad
        with pytest.raises(ValueError, match="Checkpoint selection baselines"):
            checkpoint_criterion(cfg)


@pytest.mark.parametrize(
    "override", [{"direction": "max"}, {"reduction": "sum"}, {"metrics": []}, {"metrics": "val/mae"}]
)
def test_invalid_criterion_is_rejected(override):
    cfg = OmegaConf.create(
        {
            "objective": "regression",
            "checkpoint_selection": {
                "det": {"direction": "min", "reduction": "mean", "metrics": ["val/mae"], **override}
            },
        }
    )
    with pytest.raises(ValueError, match="Checkpoint selection"):
        checkpoint_criterion(cfg)


def test_crps_selection_never_uses_mse_or_nonfinite_scores():
    assert improved_checkpoint_score({"val/mse": 0.01, WIND_SPEED_CRPS: 0.5}, 0.4) is None
    assert improved_checkpoint_score({"val/mse": 0.99, WIND_SPEED_CRPS: 0.3}, 0.4) == 0.3
    for payload in ({"val/mse": 0.01}, {WIND_SPEED_CRPS: float("nan")}, {WIND_SPEED_CRPS: float("inf")}):
        assert improved_checkpoint_score(payload, 0.4) is None
    assert math.isinf(checkpoint_best_score({"best_mse": 0.01}, WIND_SPEED_CRPS))


def test_best_checkpoint_preserves_last_and_selection_across_resume(tmp_path):
    model = torch.nn.Linear(2, 2)
    optim = torch.optim.AdamW(model.parameters())
    common: dict[str, Any] = dict(best_metric=WIND_SPEED_CRPS, best_score=0.5)
    save_ckpt(tmp_path / "ckpt_0001000.pt", model, None, optim, 1000, **common)
    save_ckpt(tmp_path / "ephemeral.pt", model, None, optim, 1100, **common)
    # Inline validation follows the periodic save at the same step.
    save_ckpt(
        tmp_path / "best.pt",
        model,
        None,
        optim,
        1100,
        best_metric=WIND_SPEED_CRPS,
        best_score=0.3,
        update_latest=False,
    )
    assert (tmp_path / "last.pt").resolve().name == "ephemeral.pt"
    assert (tmp_path / "latest.pt").resolve().name == "ephemeral.pt"
    path = find_resume_ckpt(tmp_path)
    assert path is not None
    step, score, _ = load_ckpt(path, model, None, optim, torch.device("cpu"), best_metric=WIND_SPEED_CRPS)
    assert (step, score) == (1100, 0.5)
    assert resume_best_score(tmp_path, step, WIND_SPEED_CRPS, score) == 0.3
    assert resume_best_score(tmp_path, 1000, WIND_SPEED_CRPS, 0.5) == 0.5
    assert resume_best_score(tmp_path, step, "val/mse", 0.5) == 0.5
    save_ckpt(tmp_path / "final.pt", model, None, optim, 1125, **common)
    assert (tmp_path / "last.pt").resolve().name == "final.pt"
    assert torch.load(tmp_path / "last.pt", weights_only=False)["step"] == 1125


def test_validator_retains_thousand_step_checkpoints_and_resume_target(tmp_path):
    for step in (200, 1000, 1200, 2000, 2100):
        (tmp_path / f"ckpt_{step:07d}.pt").touch()
    (tmp_path / "latest.pt").symlink_to("ckpt_0001200.pt")
    _retain(tmp_path, 2100, 1000)
    assert sorted(p.name for p in tmp_path.glob("ckpt_*.pt")) == [
        "ckpt_0001000.pt",
        "ckpt_0001200.pt",
        "ckpt_0002000.pt",
        "ckpt_0002100.pt",
    ]


def test_standalone_best_preserves_payload_and_updates_selection(tmp_path):
    source = tmp_path / "ckpt_0001000.pt"
    payload: dict[str, Any] = dict(
        model={"weight": torch.tensor([1.0, 2.0])}, optim={"state": {1: "moment"}}, step=1000
    )
    torch.save(payload, source)
    _copy_atomic(source, tmp_path / "best.pt", best_metric=WIND_SPEED_CRPS, best_score=0.25)
    saved = torch.load(tmp_path / "best.pt", weights_only=False)
    assert saved["optim"] == payload["optim"] and saved["step"] == 1000
    assert torch.equal(saved["model"]["weight"], payload["model"]["weight"])
    assert checkpoint_best_score(saved, WIND_SPEED_CRPS) == 0.25
    assert "best_score" not in torch.load(source, weights_only=False)


def test_best_score_from_another_val_set_version_is_ignored(tmp_path):
    """A best score recorded on a different fixed val set (val_set_version) must not gate best.pt."""
    from vernier.ddp import VAL_SET_VERSION, record_best_score, resume_best_score

    cur = {"best_metric": WIND_SPEED_CRPS, "best_score": 0.2, "val_set_version": VAL_SET_VERSION}
    assert checkpoint_best_score(cur, WIND_SPEED_CRPS) == 0.2
    assert math.isinf(checkpoint_best_score({**cur, "val_set_version": VAL_SET_VERSION - 1}, WIND_SPEED_CRPS))
    assert math.isinf(checkpoint_best_score({k: v for k, v in cur.items() if k != "val_set_version"}, WIND_SPEED_CRPS))
    record_best_score(tmp_path, 10, WIND_SPEED_CRPS, 0.3)
    assert resume_best_score(tmp_path, 20, WIND_SPEED_CRPS, float("inf")) == 0.3
    legacy = {"step": 10, "best_metric": WIND_SPEED_CRPS, "best_score": 0.1}  # no val_set_version (= 0)
    (tmp_path / "best-score.json").write_text(json.dumps(legacy))
    assert math.isinf(resume_best_score(tmp_path, 20, WIND_SPEED_CRPS, float("inf")))
