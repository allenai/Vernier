"""Forecast skill scores the mean field, with count pooling and matched masks."""

from typing import Any

import pytest
import torch

import vernier.train as train
from tests.test_derived_metrics import VARS, fields
from tests.test_ensemble_score_metrics import _forecast_fixture
from vernier.derived_metrics import derived_metric_sums


def _finish(raw, cond_tag="fc"):
    return train._combine_val_metrics({}, 0, raw, 0, False, cond_tag=cond_tag)


@pytest.mark.parametrize("kind", ["fgn", "fm"])
@pytest.mark.parametrize("temperatures", [False, True])
def test_forecast_mean_skill_matches_masked_reference_and_unequal_batch_pooling(monkeypatch, kind, temperatures):
    model, batch, calls = _forecast_fixture(monkeypatch, 4, kind)
    variables = list(VARS)
    if temperatures:
        variables += ["t2m", "td"]
        for key, value in batch.items():
            dim = 2 if key == "members" else 1
            batch[key] = torch.cat((value, value), dim=dim)
        batch["members"][:, :, 2:] *= 3
        batch["mask"][:, 2, ..., ::2] = False
    kwargs = dict(
        nfe=1,
        var_names=variables,
        image_metrics=False,
        regression=kind == "fgn",
        crps_members=4,
        target_abs_stats_name="hrrr_an",
        bg_stats_name="hrrr_an",
    )
    raw = train.eval_sample_metrics(model, [batch], "cpu", **kwargs)
    assert len(calls) == 1
    out = _finish(raw)
    mean, obs, ref, valid = batch["members"].mean(0), batch["target"], batch["bg"], batch["mask"]
    num, den = (mean - obs).square(), (ref - obs).square()
    assert out["val_ens_mean/skill/fc"] == pytest.approx(float(1 - num[valid].sum() / den[valid].sum()), abs=1e-6)
    for i, vn in enumerate(variables):
        m = valid[:, i]
        expected = float(1 - num[:, i][m].sum() / den[:, i][m].sum())
        assert out[f"val_ens_mean/{vn}/skill/fc"] == pytest.approx(expected, abs=1e-6)
    assert out["val_ens_mean/skill/fc"] != pytest.approx(out["val/skill/fc"])
    assert "val_ens_mean/skill/an" not in out  # no analysis baseline in this forecast pass
    assert not any("_mse_cond" in key or key.startswith("val/hrrr/") for key in out)

    batches = [
        {key: value[:, sl] if key == "members" else value[sl] for key, value in batch.items()}
        for sl in (slice(0, 1), slice(1, None))
    ]
    split = _finish(train.eval_sample_metrics(model, batches, "cpu", **kwargs))
    for key in out:
        if key.startswith("val_ens_mean/") and key.endswith("/skill/fc"):
            assert split[key] == pytest.approx(out[key], abs=1e-6)

    # The exact same background is labeled analysis only for an analysis conditioner.
    analysis = _finish(raw, cond_tag="an")
    assert analysis["val_ens_mean/skill/an"] == out["val_ens_mean/skill/fc"]
    assert "val_ens_mean/skill/fc" not in analysis


def _derived_finish(members, target, mask, **kwargs):
    sums, hist = derived_metric_sums(members, target, mask, VARS, **kwargs)
    return _finish(
        {
            "sums": {k: n for k, (n, _) in sums.items()},
            "counts": {k: c for k, (_, c) in sums.items()},
            "rank_hist": hist,
        }
    )


def test_forecast_speed_skill_derives_after_mean_and_excludes_missing_background():
    _, obs, mask = fields(2)
    members = [3 * obs, -obs]  # mean vector is perfect; mean member speed is twice too large
    background = 3 * obs
    members[0][..., 0] = 100  # must be excluded from BOTH sides of forecast skill
    background[..., 0] = float("nan")
    out = _derived_finish(members, obs, mask, background=background)
    assert out["val_ens_mean/wind_speed/skill/fc"] == pytest.approx(1)
    assert out["val_ens_mean/wind_speed_mean_members/skill/fc"] == pytest.approx(0.75)
    assert out["val/wind_speed/skill/fc"] == pytest.approx(0)
    assert out["val_ens_mean/wind_speed/mae"] > 0  # ordinary MAE retains the other cases
    assert out["val_ens_mean/wind_speed_mean_members/mae"] > 1
    assert "val_ens_mean/wind_speed/skill/an" not in out
    assert not any("_derived_" in key for key in out)


@pytest.mark.parametrize("case", ["no_background", "perfect_background", "no_valid_cases", "one_member"])
def test_undefined_or_nonensemble_forecast_speed_skill_is_omitted(case):
    _, obs, mask = fields(2)
    members, background = [3 * obs, -obs], 3 * obs
    if case == "no_background":
        background = None
    elif case == "perfect_background":
        background = obs
    elif case == "no_valid_cases":
        mask.zero_()
    else:
        members = members[:1]
    out = _derived_finish(members, obs, mask, background=background)
    assert "val_ens_mean/wind_speed/skill/fc" not in out
    assert "val_ens_mean/wind_speed_mean_members/skill/fc" not in out


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_ensemble_mean_bias_is_signed_and_count_pooled(monkeypatch, sign):
    """val_ens_mean/<var>/bias is the ensemble mean's signed error: with every member on one side of the
    observation it equals +/- the ensemble-mean MAE, for the temperatures too, and it pools by count."""
    model, batch, _ = _forecast_fixture(monkeypatch, 4, "fgn")
    variables = list(VARS) + ["t2m", "td"]
    for key, value in batch.items():
        dim = 2 if key == "members" else 1
        batch[key] = torch.cat((value, value), dim=dim)
    offset = torch.rand_like(batch["members"]) + 0.5  # strictly one side of the observation
    batch["members"] = batch["target"].unsqueeze(0) + sign * offset
    batch["mask"][:, 2, ..., ::2] = False
    kwargs: dict[str, Any] = dict(
        nfe=1,
        var_names=variables,
        image_metrics=False,
        regression=True,
        crps_members=4,
        target_abs_stats_name="hrrr_an",
        bg_stats_name="hrrr_an",
    )
    out = _finish(train.eval_sample_metrics(model, [batch], "cpu", **kwargs))
    for vn in variables:
        assert out[f"val_ens_mean/{vn}/bias"] == pytest.approx(sign * out[f"val_ens_mean/{vn}/mae"], rel=1e-5)
        assert sign * out[f"val_ens_mean/{vn}/bias"] > 0
    batches = [
        {key: value[:, sl] if key == "members" else value[sl] for key, value in batch.items()}
        for sl in (slice(0, 1), slice(1, None))
    ]
    split = _finish(train.eval_sample_metrics(model, batches, "cpu", **kwargs))
    for vn in variables:
        assert split[f"val_ens_mean/{vn}/bias"] == pytest.approx(out[f"val_ens_mean/{vn}/bias"], rel=1e-6)
