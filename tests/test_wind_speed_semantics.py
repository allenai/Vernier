"""Two delivered speed products; distribution scores and legacy u/v stay intact."""

import pytest
import torch
from omegaconf import OmegaConf

from tests.test_derived_metrics import VARS, fields, finalize
from vernier.derived_metrics import derived_metric_sums
from vernier.metric_semantics import compatible_wind_speed_metrics, metric_semantics_config, stamp_metric_semantics
from vernier.metrics import crps_fair_map, fineband_energy, masked_fair_energy_score_sums, station_structure_sums


def test_expected_speed_and_mean_vector_speed_have_distinct_skill_and_errors():
    _, y, m = fields()
    members = [y * 3, -y]  # mean vector = y, expected speed = 2*|y|
    out = finalize(derived_metric_sums(iter(members), y, m, VARS, analysis=y * 3, prior=y, wf_reference=True))
    assert out["val_ens_mean/wind_speed/mae"] == pytest.approx(0, abs=1e-6)
    assert out["val_ens_mean/wind_speed/rmse"] == pytest.approx(0, abs=1e-6)
    assert out["val_ens_mean/wind_speed/skill/an"] == pytest.approx(1)
    assert out["val_ens_mean/wind_speed/fineband_ratio"] == pytest.approx(1)
    assert out["val_ens/wind_speed/skill/an"] == pytest.approx(0.75)
    assert out["val_ens/wind_speed/ens_rmse"] == pytest.approx(float(y[:, 0].square().mean().sqrt()))
    expected_spread = float((2 * y[:, 0].square().mean()).sqrt())
    assert out["val_ens/wind_speed/spread"] == pytest.approx(expected_spread)
    assert out["val_ens/wind_speed/spread_skill"] == pytest.approx(3**0.5)
    assert out["val_ens/wind_speed/crps"] == pytest.approx(0, abs=1e-6)  # fair K=2 for speeds [3y,y]
    assert out["val_ens_mean/wind_speed/semantics_version"] == 2
    prefix = "val_ens_mean/wind_speed_mean_members"
    assert out[f"{prefix}/mean"] == pytest.approx(float(2 * y[:, 0].mean()))
    assert out[f"{prefix}/bias"] == pytest.approx(float(y[:, 0].mean()))
    assert out[f"{prefix}/mae"] == pytest.approx(out["val_ens/wind_speed/mae"])
    assert out[f"{prefix}/rmse"] == pytest.approx(out["val_ens/wind_speed/ens_rmse"])
    assert out[f"{prefix}/skill/an"] == pytest.approx(0.75)
    assert out[f"{prefix}/fineband_ratio"] == pytest.approx(4)
    assert f"{prefix}/crps" not in out  # the member distribution keeps its existing namespace


def test_random_members_match_independent_physical_product_references():
    gen = torch.Generator().manual_seed(492)
    x = torch.randn(4, 2, 2, 2, 16, 16, generator=gen) + 2
    y = torch.randn(2, 2, 2, 16, 16, generator=gen) + 2
    an = y + 1
    mask = torch.rand(y.shape, generator=gen) > 0.4
    an_mask = mask.clone()
    an_mask[..., 0] = False
    out = finalize(
        derived_metric_sums(
            iter(x),
            y,
            mask,
            VARS,
            analysis=an,
            analysis_mask=an_mask,
            prior=an,
            wf_reference=True,
            struct_bands=[(0, 3000)],
        )
    )
    speed = x.norm(dim=2, keepdim=True)
    target = y.norm(dim=1, keepdim=True)
    vector_speed = x.mean(0).norm(dim=1, keepdim=True)
    expected_speed = speed.mean(0)
    valid = mask.all(1, keepdim=True)
    skill_mask = valid & an_mask.all(1, keepdim=True)
    baseline_mse = (an.norm(dim=1, keepdim=True) - target)[skill_mask].square().mean()
    for prefix, pred in (("val_ens_mean", vector_speed), ("val_ens", expected_speed)):
        assert out[f"{prefix}/wind_speed/skill/an"] == pytest.approx(
            float(1 - (pred - target)[skill_mask].square().mean() / baseline_mse), abs=1e-6
        )
    p, t = vector_speed[valid].double(), target[valid].double()
    assert out["val_ens_mean/wind_speed/rmse"] == pytest.approx(float((p - t).square().mean().sqrt()), rel=1e-6)
    assert out["val_ens_mean/wind_speed/mae"] == pytest.approx(float((p - t).abs().mean()), rel=1e-6)
    assert out["val_ens_mean/wind_speed/phys/corr"] == pytest.approx(
        float(torch.corrcoef(torch.stack((p, t)))[0, 1]), abs=1e-6
    )
    assert out["val_ens_mean/wind_speed/phys/std_ratio"] == pytest.approx(float(p.std() / t.std()), rel=1e-6)
    fe = float(fineband_energy(vector_speed).mean())
    assert out["val_ens_mean/wind_speed/fineband"] == pytest.approx(fe, rel=1e-6)
    assert out["val_ens_mean/wind_speed/fineband_ratio"] == pytest.approx(
        fe / float(fineband_energy(an.norm(dim=1, keepdim=True)).mean()), rel=1e-6
    )
    struct = station_structure_sums(
        target, valid, [[0]], ["wind_speed"], gen=vector_speed, bands=[(0, 3000)], res_m=100
    )
    reference = finalize(({k.replace("val/struct/", "val_ens_mean/struct/"): v for k, v in struct.items()}, {}))
    assert out["val_ens_mean/struct/wind_speed/corr"] == pytest.approx(
        reference["val_ens_mean/struct/wind_speed/corr"], abs=1e-6
    )
    assert out["val_ens/wind_speed/crps"] == pytest.approx(
        float(crps_fair_map(speed[:, valid], target[valid]).mean()), rel=1e-6
    )
    for norm in ("none", "sqrt_count"):
        num, count = masked_fair_energy_score_sums(speed, target, valid, normalization=norm)
        assert out[f"val_ens/wind_speed/energy_{norm}"] == pytest.approx(float(num / count), rel=1e-6)

    prefix = "val_ens_mean/wind_speed_mean_members"
    p = expected_speed[valid].double()
    assert out[f"{prefix}/mean"] == pytest.approx(float(p.mean()), rel=1e-6)
    assert out[f"{prefix}/bias"] == pytest.approx(float((p - t).mean()), abs=1e-6)
    assert out[f"{prefix}/mae"] == pytest.approx(float((p - t).abs().mean()), rel=1e-6)
    assert out[f"{prefix}/rmse"] == pytest.approx(float((p - t).square().mean().sqrt()), rel=1e-6)
    assert out[f"{prefix}/phys/corr"] == pytest.approx(float(torch.corrcoef(torch.stack((p, t)))[0, 1]), abs=1e-6)
    assert out[f"{prefix}/phys/std_ratio"] == pytest.approx(float(p.std() / t.std()), rel=1e-6)
    assert out[f"{prefix}/skill/an"] == pytest.approx(out["val_ens/wind_speed/skill/an"])
    fe = float(fineband_energy(expected_speed).mean())
    assert out[f"{prefix}/fineband"] == pytest.approx(fe, rel=1e-6)
    assert out[f"{prefix}/fineband_ratio"] == pytest.approx(
        fe / float(fineband_energy(an.norm(dim=1, keepdim=True)).mean()), rel=1e-6
    )
    struct = station_structure_sums(
        target, valid, [[0]], ["wind_speed_mean_members"], gen=expected_speed, bands=[(0, 3000)], res_m=100
    )
    reference = finalize(({k.replace("val/struct/", "val_ens_mean/struct/"): v for k, v in struct.items()}, {}))
    key = "val_ens_mean/struct/wind_speed_mean_members/corr"
    assert out[key] == pytest.approx(reference[key], abs=1e-6)


def test_member_mean_speed_excludes_missing_components_and_nonfinite_members():
    _, y, mask = fields(2)
    members = [3 * y, -y]
    mask[:, 1, ..., 0, 0] = False
    y[:, 0, ..., 0, 1] = float("nan")
    members[1][:, 1, ..., 1, 0] = float("nan")
    sums, hist = derived_metric_sums(iter(members), y, mask, VARS)
    prefix = "val_ens_mean/wind_speed_mean_members"
    assert sums[f"{prefix}/mean"][1] == 1
    out = finalize((sums, hist))
    assert out[f"{prefix}/mean"] == pytest.approx(6)
    assert out[f"{prefix}/bias"] == pytest.approx(3)
    assert out[f"{prefix}/mae"] == pytest.approx(3)
    assert out[f"{prefix}/rmse"] == pytest.approx(3)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())


@pytest.mark.parametrize("prefix", ["val", "test"])
def test_compatibility_requires_exact_row_version_preserves_uv_and_distribution(prefix):
    mean = f"{prefix}_ens_mean/"
    row = {
        f"{mean}wind_speed/rmse": 1.0,
        f"{mean}struct/wind_speed/corr": 0.6,
        f"{mean}u10/rmse": 2.0,
        f"{mean}skill/an": 0.4,
        f"{prefix}_ens/wind_speed/crps": 0.5,
        f"{prefix}_ens/wind_speed/skill/an": 0.7,
        f"{mean}wind_speed_mean_members/rmse": 1.5,
        f"{mean}struct/wind_speed_mean_members/corr": 0.8,
    }
    filtered = compatible_wind_speed_metrics(row)
    assert f"{mean}wind_speed/rmse" not in filtered
    assert f"{mean}struct/wind_speed/corr" not in filtered
    assert len(filtered) == 6  # the explicit member-mean product has no legacy vector-mean ambiguity
    for version in (0, 1, 3):
        assert f"{mean}wind_speed/rmse" not in compatible_wind_speed_metrics(
            {**row, f"{mean}wind_speed/semantics_version": version}
        )
    current = {**row, f"{mean}wind_speed/semantics_version": 2}
    assert compatible_wind_speed_metrics(current) == current
    assert len(row) == 8  # consumers don't mutate source history


def test_evaluator_stamps_config_without_relabeling_old_history():
    cfg = OmegaConf.create({"metric_semantics": {"wind_speed_ens_mean": "old"}, "val": {"crps_members": 4}})
    OmegaConf.set_struct(cfg, True)
    stamp_metric_semantics(cfg)
    assert cfg.metric_semantics == metric_semantics_config()
    assert cfg.val.crps_members == 4
    old = {"_step": 100, "val_ens_mean/wind_speed/rmse": 1}
    new = {**old, "_step": 200, "val_ens_mean/wind_speed/semantics_version": 2}
    assert compatible_wind_speed_metrics(old) == {"_step": 100}
    assert compatible_wind_speed_metrics(new) == new


@pytest.mark.parametrize("kind", ["fgn", "fm"])
def test_speed_diagnostics_do_not_change_uv_metrics_or_extra_model_calls(monkeypatch, kind):
    import vernier.derived_metrics as derived
    import vernier.eval_metrics as eval_metrics
    from tests.test_ensemble_score_metrics import _forecast_fixture

    model, batch, calls = _forecast_fixture(monkeypatch, 4, kind)
    kwargs = dict(nfe=1, var_names=VARS, regression=kind == "fgn", crps_members=4)
    actual = eval_metrics.eval_sample_metrics(model, [batch], "cpu", **kwargs)
    assert "val_ens_mean/wind_speed_mean_members/mae" in actual["sums"]
    monkeypatch.setattr(derived, "derived_metric_sums", lambda *a, **kw: ({}, {}))
    baseline = eval_metrics.eval_sample_metrics(model, [batch], "cpu", **kwargs)
    assert len(calls) == 2
    for field in ("sums", "counts"):
        assert {
            k: v
            for k, v in actual[field].items()
            if "/wind_speed/" not in k
            and "/wind_speed_mean_members/" not in k
            and not k.startswith(("non_calm/", "val_ens/dir/"))
        } == {
            k: v
            for k, v in baseline[field].items()
            if "/wind_speed/" not in k and "/wind_speed_mean_members/" not in k and not k.startswith("non_calm/")
        }
    assert {k: v for k, v in actual["rank_hist"].items() if k != "wind_speed" and not k.startswith("non_calm/")} == {
        k: v for k, v in baseline["rank_hist"].items() if k != "wind_speed" and not k.startswith("non_calm/")
    }


@pytest.mark.parametrize("test_split", [False, True])
def test_both_products_and_provenance_follow_shared_eval_namespace(test_split):
    from vernier.validate import _as_test_key

    _, y, mask = fields()
    values = finalize(derived_metric_sums([3 * y, -y], y, mask, VARS, analysis=3 * y))
    prefix = "test" if test_split else "val"
    if test_split:
        values = {_as_test_key(k): v for k, v in values.items()}
    assert values[f"{prefix}_ens/wind_speed/skill/an"] == pytest.approx(0.75)
    assert values[f"{prefix}_ens_mean/wind_speed/skill/an"] == pytest.approx(1)
    assert values[f"{prefix}_ens_mean/wind_speed/semantics_version"] == 2
    mean = f"{prefix}_ens_mean/wind_speed_mean_members"
    assert values[f"{mean}/mean"] == pytest.approx(float(2 * y[:, 0].mean()))
    assert values[f"{mean}/rmse"] == pytest.approx(values[f"{prefix}_ens/wind_speed/ens_rmse"])
    assert values[f"{mean}/skill/an"] == pytest.approx(0.75)
    assert compatible_wind_speed_metrics(values) == values
