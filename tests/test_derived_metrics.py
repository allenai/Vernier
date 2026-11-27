"""Derived variables behave like scalar outputs without altering original channels."""

import numpy as np
import pytest
import torch

from vernier.data.derived import append_derived_fields, prediction_derived_variables
from vernier.derived_metrics import derived_dense_metric_sums, derived_metric_sums
from vernier.metrics import crps_fair_map, fineband_energy
from vernier.phys_viz import derived_sample_fields, phys_sample_color_scales
from vernier.train import _combine_val_metrics

VARS = ["u10", "v10"]


def finalize(raw):
    sums, hist = raw
    return _combine_val_metrics(
        {},
        0,
        {
            "sums": {k: v[0] for k, v in sums.items()},
            "counts": {k: v[1] for k, v in sums.items()},
            "img": {},
            "rank_hist": hist,
        },
        1,
        False,
        cond_tag="an",
    )


def fields(hw=16):
    ramp = torch.linspace(1, 3, hw * hw).reshape(1, 1, 1, hw, hw)
    y = torch.cat((ramp, torch.zeros_like(ramp)), 1)
    return [y * 2, y * -2], y, torch.ones_like(y, dtype=torch.bool)


@pytest.mark.parametrize("numpy", [False, True])
def test_derived_registry_masks_and_no_duplicates(numpy):
    _, y, m = fields(2)
    m[:, 1, :, :, 0] = False
    source, mask = (y.numpy(), m.numpy()) if numpy else (y, m)
    out, valid, names = append_derived_fields(source, VARS, mask, dim=1)
    assert names == ["u10", "v10", "wind_speed"]
    np.testing.assert_array_equal(valid[:, 2], mask.all(1))
    np.testing.assert_allclose(out[:, 2], source[:, 0])
    again, _, again_names = append_derived_fields(out, names, valid, dim=1)
    assert again is out and again_names == names
    assert prediction_derived_variables(["u10"]) == []
    assert "wind_direction" not in names


def test_complete_scalar_ensemble_metrics_and_non_linear_mean():
    members, y, m = fields()
    raw = derived_metric_sums(
        members,
        y,
        m,
        VARS,
        background=y * 3,
        analysis=y * 3,
        prior=y,
        wf_reference=True,
        struct_bands=[(0, 3000)],
        res_m=100,
    )
    out = finalize(raw)
    # Opposite u/v cancel, but both speeds equal twice the observed speed.
    speed = y[:, 0] * 2
    mae = float(y[:, 0].mean())
    assert out["val_ens_mean/wind_speed/mae"] == pytest.approx(mae)
    assert out["val_ens/wind_speed/crps"] == pytest.approx(mae)
    assert out["val_ens/wind_speed/spread"] == 0
    assert out["val_ens/wind_speed/spread_skill"] == 0
    assert out["val_ens_mean/wind_speed/skill/an"] == pytest.approx(0.75)
    assert out["val/wind_speed/skill/an"] == pytest.approx(0.75)
    assert out["val/wind_speed/phys/corr"] == pytest.approx(1, abs=1e-6)
    # Correlation of a constant zero field is undefined, so it is not logged.
    assert "val_ens_mean/struct/wind_speed/corr" not in out
    assert "val_ens_mean/wind_speed/phys/std_ratio" not in out  # degenerate Taylor pair is omitted
    assert out["val_ens/wind_speed/skill/an"] == pytest.approx(0.75)
    member_energy = float(fineband_energy(speed.unsqueeze(1)).mean())
    assert out["val_ens_mean/wind_speed/fineband_ratio"] == 0
    assert out["val_ens/wind_speed/fineband"] == pytest.approx(member_energy)
    assert all(k.startswith("val_ens_mean/") for k in out if "fineband_ratio" in k)
    assert "val_ens/wind_speed/energy_sqrt_count" in out
    assert len(raw[1]["wind_speed"]) == 3
    assert sum(raw[1]["wind_speed"]) == y[:, 0].numel()
    assert "val/mse" not in out and "val_ens_mean/mae" not in out


def test_missing_dependency_finite_counts_empty_and_single_member():
    members, y, m = fields(2)
    y[:, 1, ..., 0] = float("nan")
    raw = derived_metric_sums(members, y, m, VARS)
    assert raw[0]["val_ens/wind_speed/crps"][1] == 2
    assert all(np.isfinite(v).all() for v in raw[0].values())
    empty = derived_metric_sums(members, y, torch.zeros_like(m), VARS)
    assert finalize(empty) == {"val_non_calm/count": 0, "val_non_calm/observed_speed_lower_mps": 1.6}
    single = finalize(derived_metric_sums(members[:1], y, m, VARS))
    assert "val/wind_speed/phys/mae" in single
    assert not any(k.startswith("val_ens") for k in single)


@pytest.mark.parametrize("reference", ["wf", "zero", "absent", "other_solver"])
def test_deterministic_fineband_ratio_is_dense_physical_energy(reference):
    # A nonzero constant background and spatial texture make this distinguish
    # energy of the physical speed field from station-masked or residual energy.
    _, prior, mask = fields()
    prediction = prior * 2
    mask.zero_()
    mask[..., 0, 0] = True
    out = finalize(
        derived_metric_sums(
            [prediction],
            prior,
            mask,
            VARS,
            prior=None if reference == "absent" else torch.zeros_like(prior) if reference == "zero" else prior,
            wf_reference=reference != "other_solver",
            deterministic=True,
        )
    )
    key = "val/wind_speed/fineband_ratio"
    if reference == "wf":
        assert out[key] == pytest.approx(4.0)
        assert out["val/wind_speed/fineband"] == out["val/wind_speed/phys/fineband"]
    else:
        assert key not in out
    assert not any(k.startswith("val_ens") or "_fineband_wf" in k for k in out)


def test_masked_analysis_skill_uses_matched_cases():
    members, y, m = fields(2)
    p = members[0].clone()
    p[..., 0] = 100  # excluded by analysis mask, but still valid for plain MAE
    am = m.clone()
    am[..., 0] = False
    out = finalize(derived_metric_sums([p, p], y, m, VARS, analysis=y * 3, analysis_mask=am))
    assert out["val/wind_speed/skill/an"] == pytest.approx(0.75)
    assert out["val_ens_mean/wind_speed/skill/an"] == pytest.approx(0.75)
    assert out["val_ens/wind_speed/skill/an"] == pytest.approx(0.75)


def test_count_pooling_lead_time_and_test_namespace():
    from vernier.validate import _as_test_key

    members, y, m = fields(2)
    raw = derived_metric_sums(
        members, y, m, VARS, analysis=y * 3, lead_buckets=torch.tensor([0]), lead_labels=["L01-06"]
    )
    out = finalize(raw)
    assert out["val_ens_lead_time/wind_speed/crps/L01-06"] == pytest.approx(out["val_ens/wind_speed/crps"])
    test = {_as_test_key(k): v for k, v in out.items()}
    assert "test_ens/wind_speed/crps" in test
    assert "test_ens_mean/wind_speed/mae" in test
    assert test["test_ens/wind_speed/skill/an"] == out["val_ens/wind_speed/skill/an"]
    assert test["test_ens_mean/wind_speed/semantics_version"] == 2


def test_dense_reference_crps_and_bands():
    members, y, m = fields(40)
    out = derived_dense_metric_sums(members, y, m, VARS)
    cp = crps_fair_map(torch.stack([p.norm(dim=1) for p in members]), y.norm(dim=1))
    assert out["val_sims/wind_speed/crps"] == pytest.approx((float(cp.sum()), cp.numel()))
    assert "val_sims/wind_speed/band5/_pr" in out
    m[..., 0] = False
    out = derived_dense_metric_sums(members, y, m, VARS)
    assert not any("/band" in key for key in out)


def test_unequal_batch_pooling_matches_concatenated_cases():
    members, y, m = fields(2)
    y = y.repeat(3, 1, 1, 1, 1)
    members = [p.repeat(3, 1, 1, 1, 1) for p in members]
    m = m.repeat(3, 1, 1, 1, 1)
    m[0, ..., 0] = False
    members[0][2] *= 3
    whole = finalize(derived_metric_sums(members, y, m, VARS, analysis=y * 3))
    merged: dict[str, tuple[float, float]] = {}
    for sl in (slice(0, 1), slice(1, 3)):
        sums, _ = derived_metric_sums([p[sl] for p in members], y[sl], m[sl], VARS, analysis=y[sl] * 3)
        for key, (num, count) in sums.items():
            old = merged.get(key, (0.0, 0.0))
            merged[key] = old[0] + num, old[1] + count
    pooled = finalize((merged, {}))
    assert pooled == pytest.approx(whole, rel=1e-6, abs=1e-6)


def test_generic_viz_appends_speed_without_rederiving_mean(monkeypatch):
    import matplotlib.pyplot as plt

    import vernier.data.utils as utils

    members, y, m = fields()
    member_fields, names = derived_sample_fields(
        [{"Generated": (p[0], 1, 0)} for p in [torch.stack(members).mean(0), *members]], VARS
    )
    generated = member_fields[0]["Generated"][0]
    sample = {"lr": y[0], "stations_x": y[0], "stations_mask": m[0]}
    monkeypatch.setattr(utils, "add_boundaries", lambda ax: None)
    figs = utils._render_sample(
        sample,
        (slice(0, 1600), slice(0, 1600), slice(None)),
        0,
        hrrr_vars=VARS,
        station_vars=VARS,
        aef_rgb_bands=[0],
        frames=[0],
        generated=generated,
        gen_vars=names,
        generated_scale_reference=generated,
        station_hillshade=False,
        return_figs=True,
    )
    assert figs is not None
    try:
        ax = next(a for a in figs[0].axes if a.get_title() == "Generated wind_speed")
        np.testing.assert_allclose(ax.images[0].get_array(), generated[2, 0].numpy())
        assert any(a.get_title() == "HRRR wind_speed" for a in figs[0].axes)
    finally:
        for fig in figs:
            plt.close(fig)


def test_viz_mean_derived_mask_and_shared_color_limits(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    import vernier.phys_viz as viz

    members, y, m = fields()
    obs = y[0, :, 0]
    mask = m[0, :, 0]
    mask[1, 0, 0] = False
    ms = [torch.stack(members).mean(0), *members]
    original = [
        {"Stations": ((obs, mask), 1, 1), "Generated": (member[0, :, 0], 1, 2), "HRRR_an": (obs, 0, 0)} for member in ms
    ]
    expanded, names = derived_sample_fields(original, VARS)
    assert len(expanded) == 3 and names[-1] == "wind_speed"
    assert expanded[0]["Generated"][0][:2].count_nonzero() == 0
    assert expanded[0]["Generated"][0][2].count_nonzero() == 0
    for member in expanded[1:]:
        torch.testing.assert_close(member["Generated"][0][2], obs[0] * 2)
    assert not expanded[0]["Stations"][0][1][2, 0, 0]
    assert original[0]["Generated"][0].shape[0] == 2
    scales = phys_sample_color_scales(fields=expanded[0], terrain=None, var_names=names)
    monkeypatch.setattr(viz, "add_boundaries", lambda ax: None)
    figures = []
    try:
        for member in expanded:
            fig = viz.render_phys_sample(
                fields=member,
                stations=member["Stations"][0],
                var_names=names,
                terrain=None,
                aef=None,
                color_scales=scales,
                view_extent=(-1.05e6, -1.02e6, 5e5, 5.3e5),
            )
            figures.append(fig)
            ax = next(a for a in fig.axes if a.get_title() == "Generated wind_speed")
            assert ax.images[0].get_clim() == scales.variable_ranges["wind_speed"]
            assert any(a.get_title() == "RAPSD wind_speed" for a in fig.axes)
        figures[0].savefig(tmp_path / "derived-sample.png", dpi=30)
    finally:
        for fig in figures:
            plt.close(fig)


def test_color_scales_ignore_off_station_fill():
    """An absolute-temperature station field is 0 off-station; that fill must not set the t2m/td scale."""
    gen = np.stack([np.full((8, 8), 1.0), np.full((8, 8), -1.0), np.full((8, 8), 285.0), np.full((8, 8), 280.0)])
    obs, mask = np.zeros_like(gen), np.zeros((1, 8, 8), bool)
    obs[:, 3, 3], mask[0, 3, 3] = [0.5, -0.5, 287.0, 281.0], True
    fields = {"Generated": (gen, 1, 2), "Stations": ((obs, mask), 1, 1)}
    r = phys_sample_color_scales(fields=fields, terrain=None, var_names=["u10", "v10", "t2m", "td"]).variable_ranges
    assert 284.0 < r["t2m"][0] < 285.0 and 287.0 < r["t2m"][1] < 288.0
    assert 279.0 < r["td"][0] < 280.0 and r["u10"][0] > 0.3
