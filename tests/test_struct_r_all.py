"""R_all (vernier.metrics.finalize_structure_metrics): the EQUAL-weight mean of the per-band station-pair difference
correlations over the six R_ALL_BUCKETS, for the model and each reference field, plus the u/v mean; absent unless every
bucket was scored."""

from __future__ import annotations

import pytest
import torch

from vernier.metrics import (
    R_ALL_BANDS_M,
    R_ALL_BUCKETS,
    R_SUB_BUCKETS,
    finalize_structure_metrics,
    is_r_all_protocol,
    station_structure_sums,
)


def _band(out: dict, pre: str, tag: str, corr: float, n: float, fn: str = "gen") -> None:
    # pooled moments with zero means and unit variances: the pair-difference correlation is E[xy] = corr
    out.update(
        {
            f"{pre}/{fn}_ex@{tag}": 0.0,
            f"{pre}/{fn}_ey@{tag}": 0.0,
            f"{pre}/{fn}_ex2@{tag}": 1.0,
            f"{pre}/{fn}_ey2@{tag}": 1.0,
            f"{pre}/{fn}_exy@{tag}": corr,
        }
    )
    out.setdefault(f"{pre}/s_obs@{tag}", 1.0)
    out.setdefault(f"{pre}/s_gen@{tag}", 1.0)
    out.setdefault(f"{pre}/n_pairs@{tag}", n)


def test_r_all_is_the_equal_weight_band_mean_with_references_and_uv():
    out: dict = {}
    corr = {"u10": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "v10": [0.3] * 6}
    for v, cs in corr.items():
        for i, (tag, c) in enumerate(zip(R_ALL_BUCKETS, cs)):
            _band(out, f"val/struct/{v}", tag, c, n=10.0 ** (i + 1))  # very unequal pair counts
            _band(out, f"val/struct/{v}", tag, c / 2, n=10.0 ** (i + 1), fn="hrrr")
    finalize_structure_metrics(out)
    assert out["val/struct/u10/r_all"] == pytest.approx(0.35)  # equal weight, not pair weight
    assert out["val/struct/u10/r_all_hrrr"] == pytest.approx(0.175)
    assert out["val/struct/v10/r_all"] == pytest.approx(0.3)
    assert out["val/struct/uv/r_all"] == pytest.approx(0.325)
    assert out["val/struct/uv/r_all_hrrr"] == pytest.approx(0.1625)
    assert out["val/struct/u10/corr"] != pytest.approx(0.35)  # the legacy pair-weighted headline is unchanged
    # R_sub (the paper's R_pair): the same equal-weight mean over the three bands below 3 km
    assert R_SUB_BUCKETS == ("100_1000", "1000_2000", "2000_3000")
    assert out["val/struct/u10/r_sub"] == pytest.approx(0.2)
    assert out["val/struct/u10/r_sub_hrrr"] == pytest.approx(0.1)
    assert out["val/struct/uv/r_sub"] == pytest.approx(0.25)


def test_r_all_needs_every_bucket():
    out: dict = {}
    for tag in R_ALL_BUCKETS[:-1]:
        _band(out, "val/struct/t2m", tag, 0.5, n=100.0)
    finalize_structure_metrics(out)
    assert "val/struct/t2m/r_all" not in out and "val/struct/t2m/corr" in out
    assert out["val/struct/t2m/r_sub"] == pytest.approx(0.5)  # R_sub needs only the three bands below 3 km


def test_r_all_survives_ensemble_mean_accumulation_and_keeps_references_separate():
    """Exercise the station-pair accumulator through the validation reducer, including the branch's ensemble namespace."""
    from vernier.eval_metrics import _combine_val_metrics

    g = torch.Generator().manual_seed(17)
    obs = torch.randn(2, 5, 1, 1, 205, generator=g)
    variables = ["u10", "v10", "t2m", "td", "wind_speed"]
    sums = station_structure_sums(
        obs,
        torch.ones_like(obs, dtype=torch.bool),
        [[i] for i in range(5)],
        variables,
        res_m=100.0,
        bands=[(float(lo), float(hi)) for lo, hi in R_ALL_BANDS_M],
        gen=2 * obs + 3,
        hrrr=-obs,
    )
    renamed = {k.replace("val/struct/", "val_ens_mean/struct/"): v for k, v in sums.items()}
    out = _combine_val_metrics(
        {},
        0,
        {"sums": {k: n for k, (n, _) in renamed.items()}, "counts": {k: c for k, (_, c) in renamed.items()}, "img": {}},
        1,
        False,
    )
    for variable in [*variables, "uv"]:
        pre = f"val_ens_mean/struct/{variable}"
        assert out[f"{pre}/r_all"] == pytest.approx(1, abs=1e-5)
        assert out[f"{pre}/r_all_hrrr"] == pytest.approx(-1, abs=1e-5)
    assert out["val_ens_mean/struct/u10/amp_ratio"] == pytest.approx(2, abs=1e-5)
    assert not any(k.startswith("val/struct/") for k in out)


def test_is_r_all_protocol_is_the_rall_tag_rule():
    """offline_eval.sh's `_rall` rule: exactly the six buckets AND the imprint, in any spelling of the override."""
    rall = "[[100,1000],[1000,2000],[2000,3000],[3000,5000],[5000,10000],[10000,20400]]"
    assert is_r_all_protocol(R_ALL_BANDS_M, True) and is_r_all_protocol(rall, "true")
    assert is_r_all_protocol([[float(lo), float(hi)] for lo, hi in R_ALL_BANDS_M], "True")
    assert not is_r_all_protocol(rall, "false") and not is_r_all_protocol(R_ALL_BANDS_M, None)
    assert not is_r_all_protocol(R_ALL_BANDS_M[:-1], True)
    assert not is_r_all_protocol([[500, 1000], [1000, 2000], [2000, 3000], [3000, 5000]], True)
    assert not is_r_all_protocol(None, True) and not is_r_all_protocol("null", True)
    assert not is_r_all_protocol("[[100]]", True)
