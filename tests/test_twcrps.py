"""Threshold-weighted CRPS: validation metric (ensemble + single forecast) and optional wind loss term."""

import math

import pytest
import torch
from omegaconf import OmegaConf

from vernier.derived_metrics import (
    RESCORE_TWCRPS,
    TWCRPS_OFFSETS,
    derived_metric_sums,
    threshold_weighted_sums,
    twcrps_bins,
    twcrps_sides,
    twcrps_tag,
    twcrps_thresholds_from_cfg,
    validate_twcrps_thresholds,
)
from vernier.metrics import crps_fair_map
from vernier.wind_crps import JointWindSpec, twcrps_loss_config, validate_wind_crps_config, wind_crps_sums

VARS = ["u10", "v10"]


def _winds(k=3, hw=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(1, 2, 1, hw, hw, generator=g) * 2.0
    members = [y + torch.randn(1, 2, 1, hw, hw, generator=g) for _ in range(k)]
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[..., 0, :] = False  # unobserved row
    return members, y, mask


def test_threshold_tags_and_validation():
    assert (twcrps_tag(1.6), twcrps_tag(5.5), twcrps_tag(2), twcrps_tag(10.8)) == ("1p6", "5p5", "2", "10p8")
    assert twcrps_tag(-10) == "m10" and twcrps_tag(0) == "0"
    assert validate_twcrps_thresholds({"wind_speed": 1.6}) == {"wind_speed": (1.6,)}
    assert validate_twcrps_thresholds({"wind_speed": [1.6, 5.5]}) == {"wind_speed": (1.6, 5.5)}
    # Base temperatures, either tail or both (°C); a list stays the upper tail.
    assert validate_twcrps_thresholds({"t2m": {"le": [0, -10], "ge": [30]}}) == {
        "t2m": {"ge": (30.0,), "le": (0.0, -10.0)}
    }
    assert validate_twcrps_thresholds({"td": [20]}) == {"td": (20.0,)}
    assert twcrps_sides({"le": (0.0,), "ge": (30.0,)}) == (("ge", (30.0,)), ("le", (0.0,)))
    assert twcrps_sides((1.6,)) == (("ge", (1.6,)),) and twcrps_sides(None) == ()
    validate_twcrps_thresholds(RESCORE_TWCRPS)  # the rescore ladder itself is valid
    for bad, message in (
        ({"u10": [1.0]}, "support only"),
        ({"wind_speed": []}, "nonempty"),
        ({"wind_speed": [float("nan")]}, "finite"),
        ({"wind_speed": [1.6, 1.6]}, "duplicate"),
        ({"t2m": {"lt": [0]}}, "sides"),
        ({"t2m": {}}, "sides"),
        ({"t2m": {"le": []}}, "nonempty"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_twcrps_thresholds(bad)


def test_thresholds_from_cfg_default_explicit_and_disabled():
    assert twcrps_thresholds_from_cfg(OmegaConf.create({})) == {"wind_speed": (1.6,)}  # older saved configs
    assert twcrps_thresholds_from_cfg(OmegaConf.create({"val": {"twcrps": {}}})) == {}
    cfg = OmegaConf.create({"val": {"twcrps": {"wind_speed": [1.6, 5.5]}}})
    assert twcrps_thresholds_from_cfg(cfg) == {"wind_speed": (1.6, 5.5)}


def test_ensemble_twcrps_and_member0_twae_match_the_clamped_definitions():
    members, y, mask = _winds()
    sums, _ = derived_metric_sums(members, y, mask, VARS, twcrps_thresholds={"wind_speed": [1.6, 3.0]})
    valid = mask.all(1)
    speed = torch.stack([m.norm(dim=1) for m in members])[:, valid]
    obs = y.norm(dim=1)[valid]
    for t in (1.6, 3.0):
        tag = twcrps_tag(t)
        num, count = sums[f"val_ens/wind_speed/twcrps_ge{tag}"]
        expected = crps_fair_map(speed.clamp_min(t), obs.clamp_min(t))
        assert count == obs.numel()
        assert math.isclose(num, float(expected.sum()), rel_tol=1e-5)
        num, count = sums[f"val/wind_speed/phys/twae_ge{tag}"]
        assert count == obs.numel()
        assert math.isclose(num, float((speed[0].clamp_min(t) - obs.clamp_min(t)).abs().sum()), rel_tol=1e-5)
    # The obs >= 1.6 CRPS in val_ens/ is exactly the val_non_calm cohort's speed CRPS.
    num, count = sums["val_ens/wind_speed/crps_obs_ge1p6"]
    ref_num, ref_count = sums["non_calm/val_ens/wind_speed/crps"]
    assert count == ref_count and math.isclose(num, ref_num, rel_tol=1e-6)
    windy = obs >= 3.0
    num, count = sums["val_ens/wind_speed/crps_obs_ge3"]
    assert count == int(windy.sum()) and math.isclose(
        num, float(crps_fair_map(speed[:, windy], obs[windy]).sum()), rel_tol=1e-5
    )
    # All cases, never an observation-selected subset: the non-calm family has no twCRPS keys.
    assert not any("twcrps" in k or "twae" in k for k in sums if k.startswith("non_calm/"))
    # Off by default at this level (the validator passes val.twcrps).
    plain, _ = derived_metric_sums(members, y, mask, VARS)
    assert not any("twcrps" in k or "twae" in k for k in plain)


def test_single_forecast_gets_twae_only_and_calm_agreement_scores_zero():
    members, y, mask = _winds(k=1)
    sums, _ = derived_metric_sums(members, y, mask, VARS, deterministic=True, twcrps_thresholds={"wind_speed": [1.6]})
    assert "val/wind_speed/phys/twae_ge1p6" in sums
    assert not any(k.startswith("val_ens/") for k in sums)
    calm = [y * 0.0 + 0.1, y * 0.0 - 0.2, y * 0.0 + 0.3]
    sums, _ = derived_metric_sums(calm, y * 0.0, mask, VARS, twcrps_thresholds={"wind_speed": [1.6]})
    assert sums["val_ens/wind_speed/twcrps_ge1p6"][0] == 0.0
    assert sums["val/wind_speed/phys/twae_ge1p6"][0] == 0.0


def test_lower_tail_hrrr_twae_and_observed_share_for_wind():
    members, y, mask = _winds(k=4, seed=5)
    hrrr = y + 0.7
    sums, _ = derived_metric_sums(
        members, y, mask, VARS, background=hrrr, twcrps_thresholds={"wind_speed": {"ge": [1.6], "le": [2.0]}}
    )
    valid = mask.all(1)
    speed = torch.stack([m.norm(dim=1) for m in members])[:, valid]
    obs, h = y.norm(dim=1)[valid], hrrr.norm(dim=1)[valid]
    for side, t, clamp, beyond in (("ge", 1.6, torch.clamp_min, obs >= 1.6), ("le", 2.0, torch.clamp_max, obs <= 2.0)):
        tag = f"{side}{twcrps_tag(t)}"
        num, count = sums[f"val_ens/wind_speed/twcrps_{tag}"]
        assert count == obs.numel() and math.isclose(
            num, float(crps_fair_map(clamp(speed, t), clamp(obs, t)).sum()), rel_tol=1e-5
        )
        num, count = sums[f"val_hrrr/wind_speed/phys/twae_{tag}"]
        assert count == obs.numel() and math.isclose(
            num, float((clamp(h, t) - clamp(obs, t)).abs().sum()), rel_tol=1e-5
        )
        num, count = sums[f"val/wind_speed/phys/frac_obs_{tag}"]
        assert count == obs.numel() and num == float(beyond.sum())
    # Only the upper tail carries the observation-selected diagnostic.
    assert "val_ens/wind_speed/crps_obs_ge1p6" in sums and not any("crps_obs_le" in k for k in sums)


def test_temperature_tails_in_celsius_on_kelvin_tensors():
    g = torch.Generator().manual_seed(7)
    off = TWCRPS_OFFSETS["t2m"]
    y = off + torch.randn(500, generator=g) * 12.0
    members = y + torch.randn(8, 500, generator=g) * 2.0
    point, hrrr = members[0], y + 1.5
    hrrr[3] = float("nan")  # HRRR scored on its finite cases only
    sums = {}

    def add(key, num, count):
        sums[key] = (float(num), float(count))

    threshold_weighted_sums(
        add, "t2m", y, {"le": (0.0, -10.0), "ge": (25.0,)}, members=members, point=point, hrrr=hrrr, offset=off
    )
    for side, t, clamp in (("le", 0.0, torch.clamp_max), ("le", -10.0, torch.clamp_max), ("ge", 25.0, torch.clamp_min)):
        tag, tk = f"{side}{twcrps_tag(t)}", t + off
        assert math.isclose(
            sums[f"val_ens/t2m/twcrps_{tag}"][0],
            float(crps_fair_map(clamp(members, tk), clamp(y, tk)).sum()),
            rel_tol=1e-6,
        )
        assert math.isclose(
            sums[f"val/t2m/phys/twae_{tag}"][0], float((clamp(point, tk) - clamp(y, tk)).abs().sum()), rel_tol=1e-6
        )
        ok = torch.isfinite(hrrr)
        num, count = sums[f"val_hrrr/t2m/phys/twae_{tag}"]
        assert count == int(ok.sum()) and math.isclose(
            num, float((clamp(hrrr[ok], tk) - clamp(y[ok], tk)).abs().sum()), rel_tol=1e-6
        )
    assert sums["val/t2m/phys/frac_obs_lem10"][0] == float((y <= off - 10.0).sum())
    # A lower threshold far below every value scores nothing; far above, it is the plain CRPS.
    sums.clear()
    threshold_weighted_sums(add, "t2m", y, {"le": (-200.0, 200.0)}, members=members, offset=off)
    assert sums["val_ens/t2m/twcrps_lem200"][0] == 0.0
    assert math.isclose(sums["val_ens/t2m/twcrps_le200"][0], float(crps_fair_map(members, y).sum()), rel_tol=1e-6)
    # One member: no ensemble score (a point forecast is scored through `point`).
    sums.clear()
    threshold_weighted_sums(add, "t2m", y, (25.0,), members=members[:1], point=point, offset=off)
    assert not any(k.startswith("val_ens/") for k in sums) and "val/t2m/phys/twae_ge25" in sums


def test_interval_bins_partition_the_crps_and_the_mae():
    assert twcrps_bins({"bins": (0.5, 1.6)}) == (
        ("binlo_0p5", -math.inf, 0.5),
        ("bin0p5_1p6", 0.5, 1.6),
        ("bin1p6_hi", 1.6, math.inf),
    )
    assert twcrps_bins((1.6,)) == () and twcrps_bins({"ge": (1.6,)}) == ()
    for bad, message in (({"t2m": {"bins": [0.0, -10.0]}}, "increase"), ({"t2m": {"bins": [1.0, 1.0]}}, "duplicate")):
        with pytest.raises(ValueError, match=message):
            validate_twcrps_thresholds(bad)
    spec = validate_twcrps_thresholds(RESCORE_TWCRPS)
    assert [t for t, _, _ in twcrps_bins(spec["td"])][0] == "binlo_m10" and twcrps_bins(spec["td"])[-1][
        0
    ] == "bin23p9_hi"
    assert len(twcrps_bins(spec["t2m"])) == 11 and len(twcrps_bins(spec["wind_speed"])) == 9  # the det strata ladders
    from vernier.train import _T2M_EDGES_C, _TD_EDGES_C, _WS_EDGES

    for name, edges in (("wind_speed", _WS_EDGES), ("t2m", _T2M_EDGES_C), ("td", _TD_EDGES_C)):
        assert spec[name]["bins"] == tuple(edges[1:-1])  # same buckets as the det's val_wind / val_thermo strata
    g = torch.Generator().manual_seed(3)
    off = TWCRPS_OFFSETS["t2m"]
    y = off + torch.randn(400, generator=g) * 15.0
    members = y + torch.randn(6, 400, generator=g) * 3.0
    point, hrrr = members[0], y - 2.0
    sums = {}

    def add(key, num, count):
        sums[key] = (float(num), float(count))

    threshold_weighted_sums(add, "t2m", y, spec["t2m"], members=members, point=point, hrrr=hrrr, offset=off)
    bins = twcrps_bins(spec["t2m"])
    # The bins partition the value axis: their twCRPS sum to the CRPS, the twAE to the MAE, the observed shares to 1.
    total = lambda prefix: sum(sums[f"{prefix}_{t}"][0] for t, _, _ in bins)  # noqa: E731
    assert math.isclose(total("val_ens/t2m/twcrps"), float(crps_fair_map(members, y).sum()), rel_tol=1e-5)
    assert math.isclose(total("val/t2m/phys/twae"), float((point - y).abs().sum()), rel_tol=1e-5)
    assert math.isclose(total("val_hrrr/t2m/phys/twae"), float((hrrr - y).abs().sum()), rel_tol=1e-5)
    assert total("val/t2m/phys/frac_obs") == float(y.numel())
    tag, lo, hi = bins[3]  # [0, 2.2) °C, clamped in K
    expected = crps_fair_map(members.clamp(lo + off, hi + off), y.clamp(lo + off, hi + off)).sum()
    assert tag == "bin0_2p2" and math.isclose(sums[f"val_ens/t2m/twcrps_{tag}"][0], float(expected), rel_tol=1e-6)


def test_twcrps_ranks_the_true_forecast_first_while_the_non_calm_subset_does_not():
    """The forecaster's dilemma in miniature: a forecaster trained without calm hours wins on obs >= t only."""
    g = torch.Generator().manual_seed(11)
    n, k, t = 20000, 32, 1.6
    mu = torch.randn(n, generator=g) * 0.75 + 0.25
    y = torch.exp(mu + 0.5 * torch.randn(n, generator=g))
    truth = torch.exp(mu + 0.5 * torch.randn(k, n, generator=g))
    no_calm = truth.clone()
    for _ in range(50):  # rejection-resample members below t: the truncated distribution
        low = no_calm < t
        if not bool(low.any()):
            break
        no_calm[low] = torch.exp(mu.expand(k, n)[low] + 0.5 * torch.randn(int(low.sum()), generator=g))
    no_calm = no_calm.clamp_min(t)
    windy = y >= t
    assert crps_fair_map(no_calm[:, windy], y[windy]).mean() < crps_fair_map(truth[:, windy], y[windy]).mean()
    tw = lambda x: crps_fair_map(x.clamp_min(t), y.clamp_min(t)).mean()  # noqa: E731
    assert tw(truth) < tw(no_calm)


def _spec():
    return JointWindSpec(("u10", "v10"), 2.5, 1.0, 4 / math.pi, 1e-4)


def _loss_inputs(seed=3):
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(2, 2, 1, 4, 4, generator=g) * 2.0
    members = target.unsqueeze(0) + torch.randn(2, 2, 2, 1, 4, 4, generator=g)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[0, :, 0, 0, 0] = False
    return members, target, mask


def test_loss_term_adds_exactly_the_weighted_clamped_speed_crps_and_no_count():
    members, target, mask = _loss_inputs()
    base_num, base_count = wind_crps_sums(members, target, members, target, mask, _spec())
    num, count = wind_crps_sums(members, target, members, target, mask, _spec(), twcrps=(0.5, 1.6))
    assert torch.equal(count, base_count)
    joint = mask.all(1)
    speed = members.norm(dim=2)
    obs = target.norm(dim=1)
    extra = crps_fair_map(speed.clamp_min(1.6) / 2.5, obs.clamp_min(1.6) / 2.5)
    torch.testing.assert_close(num - base_num, 0.5 * (extra * joint).sum(), atol=1e-6, rtol=1e-5)
    members.requires_grad_(True)
    num, _ = wind_crps_sums(members, target, members, target, mask, _spec(), twcrps=(0.5, 1.6))
    num.backward()
    assert members.grad is not None and torch.isfinite(members.grad).all()


def _cfg(mode="joint_wind", **tw):
    return OmegaConf.create(
        {
            "objective": "regression",
            "fgn": {
                "enabled": True,
                "deterministic": False,
                "noise_enabled": True,
                "crps_mode": mode,
                "station_loss": "fair_crps",
                "num_train_ensemble_members": 2,
                "twcrps": tw,
            },
        }
    )


def test_loss_config_off_on_and_invalid():
    assert twcrps_loss_config(_cfg()) is None
    assert twcrps_loss_config(_cfg(weight=0.0, thresholds={"wind_speed": 1.6})) is None
    assert twcrps_loss_config(_cfg(weight=0.5, thresholds={"wind_speed": 1.6})) == (0.5, 1.6)
    assert twcrps_loss_config(_cfg(weight=1.0)) == (1.0, 1.6)
    for tw, message in (
        ({"weight": -1.0}, "nonnegative"),
        ({"weight": 1.0, "thresholds": {"t2m": 1.0}}, "exactly one entry"),
        ({"weight": 1.0, "thresholds": {"wind_speed": float("inf")}}, "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            twcrps_loss_config(_cfg(**tw))
    with pytest.raises(ValueError, match="wind replacement score"):
        validate_wind_crps_config(_cfg(mode="components", weight=0.5))


def test_a_twcrps_override_replaces_the_saved_list(tmp_path):
    from vernier.validate import _load_cfg

    OmegaConf.save(OmegaConf.create({"val": {"twcrps": {"wind_speed": [1.6]}, "n_samples": 10}}), tmp_path / "cfg.yaml")
    ladder = '{"wind_speed":{"ge":[1.6],"bins":[0.5,1.6]},"t2m":{"bins":[0.0]}}'
    cfg = _load_cfg(tmp_path, [f"val.twcrps={ladder}", "val.n_samples=5"])
    assert twcrps_thresholds_from_cfg(cfg) == {
        "wind_speed": {"ge": (1.6,), "bins": (0.5, 1.6)},
        "t2m": {"bins": (0.0,)},
    }
    assert cfg.val.n_samples == 5
    # Without a val.twcrps override the saved value stays (and nested dotted keys still merge).
    assert twcrps_thresholds_from_cfg(_load_cfg(tmp_path, ["val.n_samples=5"])) == {"wind_speed": (1.6,)}


def test_strata_crps_and_hrrr_error_per_bucket():
    from vernier.train import accum_strata_crps

    g = torch.Generator().manual_seed(9)
    y = torch.rand(300, generator=g) * 12.0
    members = (y + torch.randn(5, 300, generator=g)).clamp_min(0.0)
    hrrr = y + 1.0 + torch.randn(300, generator=g) * 0.5
    ids = torch.bucketize(hrrr, torch.tensor([3.0, 6.0]), right=True)  # 3 strata by the HRRR value
    ids[0] = -1  # excluded
    sums: dict[str, tuple[float, float]] = {}

    def add(key, num, count):
        n0, c0 = sums.get(key, (0.0, 0.0))
        sums[key] = (n0 + float(num), c0 + float(count))

    accum_strata_crps(add, "val_wind/bg/wind_speed", ("A", "B", "C"), ids, members, y, hrrr=hrrr)
    for j, lab in enumerate(("A", "B", "C")):
        m = ids == j
        num, count = sums[f"val_wind/bg/wind_speed/crps/{lab}"]
        assert count == int(m.sum()) and math.isclose(
            num, float(crps_fair_map(members[:, m], y[m]).sum()), rel_tol=1e-5
        )
        assert math.isclose(
            sums[f"val_wind/bg/wind_speed/hrrr/phys/mae/{lab}"][0], float((hrrr[m] - y[m]).abs().sum()), rel_tol=1e-6
        )
        assert math.isclose(
            sums[f"val_wind/bg/wind_speed/hrrr/phys/bias/{lab}"][0],
            float((hrrr[m] - y[m]).sum()),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
    assert not any("/ens_mean/" in k for k in sums)  # off unless asked
    sums.clear()
    accum_strata_crps(add, "x", ("A", "B", "C"), ids, members[:1], y)  # one member: nothing
    assert sums == {}


def test_strata_ens_mean_is_the_det_twin():
    """ens_mean=True scores the member mean as a point forecast under <base>/ens_mean/phys/{bias,mae}/<label> (the
    det's <base>/phys/* keys); crps=False writes only those (the lead ladder)."""
    from vernier.train import accum_strata_crps

    g = torch.Generator().manual_seed(11)
    y = torch.rand(400, generator=g) * 30.0 - 10.0
    members = y + 0.5 + torch.randn(8, 400, generator=g)
    ids = torch.bucketize(y, torch.tensor([0.0, 10.0]), right=True)  # 3 strata by the observed value
    sums: dict[str, tuple[float, float]] = {}

    def add(key, num, count):
        n0, c0 = sums.get(key, (0.0, 0.0))
        sums[key] = (n0 + float(num), c0 + float(count))

    accum_strata_crps(add, "val_thermo/obs/t2m", ("A", "B", "C"), ids, members, y, ens_mean=True)
    mu = members.mean(0)
    for j, lab in enumerate(("A", "B", "C")):
        m = ids == j
        n_b, c_b = sums[f"val_thermo/obs/t2m/ens_mean/phys/bias/{lab}"]
        n_a, c_a = sums[f"val_thermo/obs/t2m/ens_mean/phys/mae/{lab}"]
        assert c_b == c_a == int(m.sum())
        assert math.isclose(n_b / c_b, float((mu[m] - y[m]).mean()), rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(n_a / c_a, float((mu[m] - y[m]).abs().mean()), rel_tol=1e-5)
        assert f"val_thermo/obs/t2m/crps/{lab}" in sums
    sums.clear()
    accum_strata_crps(add, "val_lead_time/t2m", ("A", "B", "C"), ids, members, y, crps=False, ens_mean=True)
    assert sums and all("/ens_mean/phys/" in k for k in sums)


def test_strata_ssr_pools_spread_skill_sums():
    """ssr=True pools the member variance (ddof 1), the ensemble-mean squared error and K per stratum, the sums
    _combine_val_metrics turns into <base>/{spread,ens_rmse,spread_skill}/<label> (owner 2026-11-14)."""
    from vernier.train import accum_strata_crps

    g = torch.Generator().manual_seed(5)
    y = torch.rand(300, generator=g) * 30.0 - 10.0
    members = y + torch.randn(16, 300, generator=g) * 1.5
    ids = torch.bucketize(y, torch.tensor([0.0, 10.0]), right=True)
    sums: dict[str, tuple[float, float]] = {}

    def add(key, num, count):
        n0, c0 = sums.get(key, (0.0, 0.0))
        sums[key] = (n0 + float(num), c0 + float(count))

    accum_strata_crps(add, "val_thermo/bg/t2m", ("A", "B", "C"), ids, members, y, ssr=True)
    for j, lab in enumerate(("A", "B", "C")):
        m = ids == j
        n_v, c_v = sums[f"val_thermo/bg/t2m/_ens_var/{lab}"]
        n_s, _ = sums[f"val_thermo/bg/t2m/_ensmean_se/{lab}"]
        n_k, _ = sums[f"val_thermo/bg/t2m/_ens_m/{lab}"]
        assert c_v == int(m.sum()) and n_k / c_v == 16.0
        assert math.isclose(n_v / c_v, float(members[:, m].double().var(0).mean()), rel_tol=1e-6)
        assert math.isclose(
            n_s / c_v, float((members[:, m].double().mean(0) - y[m].double()).square().mean()), rel_tol=1e-6
        )
    sums.clear()
    accum_strata_crps(add, "val_thermo/bg/t2m", ("A", "B", "C"), ids, members, y)
    assert not any("/_ens_var/" in k for k in sums)
