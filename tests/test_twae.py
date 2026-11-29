"""Deterministic all-case weighted scores, physical reconstruction and pooling."""

import math
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

import vernier.eval_metrics as eval_metrics
from tests.test_ensemble_score_metrics import _forecast_fixture
from vernier.data.transforms import residual_to_absolute
from vernier.twae import RESCORE_TWAE, twae_from_cfg, twae_sums, validate_twae


def _scalar(values):
    return torch.tensor(values, dtype=torch.float64).reshape(1, 1, 1, 1, -1)


def _finish(raw):
    return eval_metrics._combine_val_metrics(
        {}, 0, {"sums": {k: n for k, (n, _) in raw.items()}, "counts": {k: c for k, (_, c) in raw.items()}}, 0, False
    )


def test_tail_scores_include_false_alarms_and_misses():
    # First case is a false alarm, second a miss, third below the threshold.
    y, p = _scalar([1, 5, 1]), _scalar([5, 1, 1])
    raw = twae_sums(p, y, torch.ones_like(y), ["wind_speed"], validate_twae({"wind_speed": {"ge": [3]}}), background=y)
    out = _finish(raw)
    assert out["val/wind_speed/phys/twae_ge3"] == pytest.approx(4 / 3)
    assert out["val/wind_speed/phys/twae_count_ge3"] == 3
    assert out["val/wind_speed/phys/obs_count_ge3"] == 1
    assert out["val_hrrr/wind_speed/phys/twae_ge3"] == 0
    assert out["val/wind_speed/phys/brier_gt3"] == pytest.approx(2 / 3)
    assert out["val_hrrr/wind_speed/phys/brier_gt3"] == 0
    assert out["val/wind_speed/phys/brier_count_gt3"] == 3
    assert out["val/wind_speed/phys/event_count_gt3"] == 1


def test_brier_uses_strict_event_threshold_and_all_cases():
    y, p = _scalar([3, 3, 4, 1]), _scalar([3, 4, 3, 1])
    out = _finish(
        twae_sums(p, y, torch.ones_like(y), ["wind_speed"], validate_twae({"wind_speed": {"ge": [3], "le": [3]}}))
    )
    assert out["val/wind_speed/phys/brier_gt3"] == 0.5
    assert out["val/wind_speed/phys/event_count_gt3"] == 1
    assert out["val/wind_speed/phys/brier_lt3"] == 0
    assert out["val/wind_speed/phys/event_count_lt3"] == 1


def test_intervals_partition_mae_and_counts():
    y, p = _scalar([-30, -10, 0, 2.2, 50]), _scalar([50, -12, 7, -11, -30])
    spec = validate_twae({"t2m": {"bins": [-20, -10, 0, 2.2, 40], "le": [0]}})
    raw = twae_sums(p + 273.15, y + 273.15, torch.ones_like(y), ["t2m"], spec)
    out = _finish(raw)
    assert sum(v for k, v in out.items() if "/twae_bin" in k) == pytest.approx(float((p - y).abs().mean()))
    assert sum(v for k, v in out.items() if "/obs_count_bin" in k) == y.numel()
    assert out["val/t2m/phys/twae_le0"] == pytest.approx(float((p.clamp_max(0) - y.clamp_max(0)).abs().mean()))
    assert out["val/t2m/phys/obs_count_le0"] == 3  # inclusive upper boundary


def test_uv_masks_nonfinite_fields_and_empty_pools():
    y = torch.cat((_scalar([3, 3, 3, math.nan, 3]), _scalar([4, 4, 4, 4, 4])), dim=1)
    p = torch.nan_to_num(y) * 2
    p[:, 0, ..., 2] = math.inf
    h = torch.nan_to_num(y)
    h[:, 1, ..., 4] = math.nan
    mask = torch.ones_like(y)
    mask[:, 1, ..., 1] = 0
    spec = validate_twae({"wind_speed": {"ge": [6]}})
    raw = twae_sums(p, y, mask, ["u10", "v10"], spec, background=h)
    out = _finish(raw)
    assert out["val/wind_speed/phys/twae_ge6"] == 4
    assert out["val/wind_speed/phys/twae_count_ge6"] == 2
    assert out["val_hrrr/wind_speed/phys/twae_count_ge6"] == 1
    assert all(math.isfinite(value) for value in out.values())
    assert _finish(twae_sums(p, y, mask * 0, ["u10", "v10"], spec)) == {}


@pytest.mark.parametrize(
    "bad",
    [
        {"u10": {"ge": [1]}},
        {"td": {}},
        {"td": {"gt": [1]}},
        {"td": {"ge": []}},
        {"td": {"ge": [math.inf]}},
        {"td": {"ge": [1, 1]}},
        {"td": {"bins": [2, 1]}},
    ],
)
def test_invalid_thresholds_fail_early(bad):
    with pytest.raises(ValueError):
        validate_twae(bad)


def test_defaults_only_for_deterministic_rescores_and_explicit_disable():
    cfg = OmegaConf.create({"val": {"rescore": "final.pt"}})
    assert twae_from_cfg(cfg, regression=True) == validate_twae(RESCORE_TWAE)
    assert twae_from_cfg(cfg, regression=False) == {}
    cfg.val.rescore = None
    assert twae_from_cfg(cfg, regression=True) == {}
    cfg.val.rescore = "final.pt"
    cfg.val.twae = {}
    assert twae_from_cfg(cfg, regression=True) == {}


def test_real_metric_funnel_uses_absolute_wind_and_preserves_old_metrics(monkeypatch):
    model, batch, _ = _forecast_fixture(monkeypatch, 1, kind="det")
    kwargs: dict[str, Any] = dict(nfe=1, var_names=["u10", "v10"], regression=True, target_mode="residual")
    spec = validate_twae({"wind_speed": {"ge": [1.6, 8], "bins": [1.6, 8]}})
    baseline = eval_metrics.eval_sample_metrics(model, [batch], "cpu", **kwargs)
    actual = eval_metrics.eval_sample_metrics(model, [batch], "cpu", twae_thresholds=spec, **kwargs)
    for field in ("sums", "counts"):
        for key, value in baseline[field].items():
            assert actual[field][key] == value

    def physical(x):
        return residual_to_absolute(
            x,
            batch["bg"],
            variables=["u10", "v10"],
            dim=1,
            mode="nearest",
            resid_name="stations_residual",
            hrrr_name="hrrr_an",
        )

    expected = twae_sums(physical(batch["members"][0]), physical(batch["target"]), batch["mask"], ["u10", "v10"], spec)
    for key, (num, count) in expected.items():
        assert actual["sums"][key] == pytest.approx(num)
        assert actual["counts"][key] == count
    # Unequal shards and empty batches pool by case, not by rank or batch.
    batches = [
        {key: (value[:, sl] if key == "members" else value[sl]) for key, value in batch.items()}
        for sl in (slice(0, 1), slice(1, None))
    ]
    split = eval_metrics.eval_sample_metrics(model, batches, "cpu", twae_thresholds=spec, **kwargs)
    full = eval_metrics._combine_val_metrics({}, 0, actual, 0, False)
    result = eval_metrics._combine_val_metrics({}, 0, split, 0, False)
    for key in full:
        if "twae_" in key or "frac_obs_" in key or "obs_count_" in key:
            assert result[key] == pytest.approx(full[key])
