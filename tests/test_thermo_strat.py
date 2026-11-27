"""t2m / td stratified station metrics (val_thermo/*; vernier/train.py, 2026-09-23) — the
thermo analogue of tests/test_wind_strat.py. Edges anchor to published operational
criteria (NWS Freeze Warning / Frost Advisory band, NWS dew-point comfort scale, ETCCDI
TR / SU / TX35); see wiki/stratification.md."""

from __future__ import annotations

import math

import torch

from vernier.train import (
    _T2M_EDGES_C,
    _T2M_LABELS,
    _T2M_TICKS,
    _TD_EDGES_C,
    _TD_LABELS,
    _TD_TICKS,
    _THERMO_NS,
    _THERMO_STRATA,
    _combine_val_metrics,
    _scalar_bucket_ids,
    accum_scalar_strata,
)

# ---------------------------------------------------------------------------
# Ladders


def test_t2m_edges_are_the_published_anchors():
    """0 °C = NWS Freeze Warning (<=32 °F); 2.2 °C = Frost Advisory upper bound (36 °F);
    20 / 25 °C = ETCCDI tropical night / summer day; 35 °C = TX35 (~95 °F); 40 °C ~ 104 °F.
    A -60 °C sentinel closes the bottom so every stratum has two edges."""
    assert _T2M_EDGES_C[0] == -60.0 and math.isinf(_T2M_EDGES_C[-1])
    assert _T2M_EDGES_C[1:-1] == (-20.0, -10.0, 0.0, 2.2, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0)
    assert abs(2.2 - (36 - 32) * 5 / 9) < 0.05  # 36 °F, the Frost Advisory upper bound


def test_td_edges_are_the_nws_comfort_scale():
    """55 / 60 / 65 / 70 / 75 °F -> 12.8 / 15.6 / 18.3 / 21.1 / 23.9 °C, plus 0 °C
    (frost / freezing-fog moisture) and -10 °C (very dry air)."""
    assert _TD_EDGES_C[1:-1] == (-10.0, 0.0, 12.8, 15.6, 18.3, 21.1, 23.9)
    for f, c in ((55, 12.8), (60, 15.6), (65, 18.3), (70, 21.1), (75, 23.9)):
        assert abs((f - 32) * 5 / 9 - c) < 0.06


def test_labels_and_ticks_match_edges():
    """One label + one tick per stratum; labels hold no '.' or '-' sign ('m' = minus) and
    end open-ended with '+'."""
    assert len(_T2M_LABELS) == len(_T2M_EDGES_C) - 1 == len(_T2M_TICKS) == 11
    assert len(_TD_LABELS) == len(_TD_EDGES_C) - 1 == len(_TD_TICKS) == 8
    assert _T2M_LABELS[0] == "Tm600-m200" and _T2M_LABELS[3] == "T000-022" and _T2M_LABELS[-1] == "T400+"
    assert _TD_LABELS[2] == "D000-128" and _TD_LABELS[-1] == "D239+"
    for lab in _T2M_LABELS + _TD_LABELS:
        assert "." not in lab and "/" not in lab and not lab.startswith("-")
    assert set(_THERMO_STRATA) == {"t2m", "td"}


def test_scalar_bucket_ids_half_open_and_excludes_nan():
    """Half-open [lo, hi): a value ON an edge lands in the UPPER stratum; below the sentinel
    and NaN -> -1."""
    x = torch.tensor([-70.0, -60.0, -20.01, -20.0, -0.01, 0.0, 2.19, 2.2, 39.9, 40.0, 60.0, float("nan")])
    assert _scalar_bucket_ids(x, _T2M_EDGES_C).tolist() == [-1, 0, 0, 1, 2, 3, 3, 4, 9, 10, 10, -1]
    d = torch.tensor([-10.0, 12.79, 12.8, 23.9, float("nan")])
    assert _scalar_bucket_ids(d, _TD_EDGES_C).tolist() == [1, 2, 3, 7, -1]


def test_scalar_bucket_ids_shape_is_per_cell():
    x = torch.rand(2, 1, 3, 4, 5) * 60.0 - 20.0
    ids = _scalar_bucket_ids(x, _T2M_EDGES_C)
    assert ids.shape == x.shape and ids.dtype == torch.long
    assert int(ids.min()) >= 0 and int(ids.max()) <= len(_T2M_LABELS) - 1


# ---------------------------------------------------------------------------
# Accumulation


def _collect():
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(k, num, cnt):
        sums[k] = sums.get(k, 0.0) + num
        counts[k] = counts.get(k, 0.0) + cnt

    return sums, counts, add


def test_accum_scalar_strata_groups_signed_error():
    """Four cells, two per stratum, hand-computed bias / mae / mse numerators; the masked
    cell contributes to nothing."""
    # obs in K; bg in °C picks strata 3 (frost band) and 8 (very hot)
    bg_c = torch.tensor([[[[[1.0, 2.0, 31.0, 33.0]]]]])
    obs = torch.tensor([[[[[273.0, 274.0, 304.0, 306.0]]]]])
    pred = torch.tensor([[[[[274.0, 273.5, 303.0, 300.0]]]]])  # errors +1.0, -0.5, -1.0, (-6.0 masked)
    m = torch.tensor([[[[[True, True, True, False]]]]])
    sums, counts, add = _collect()
    ids = _scalar_bucket_ids(bg_c, _T2M_EDGES_C)
    assert ids[0, 0, 0, 0].tolist() == [3, 3, 8, 8]
    accum_scalar_strata(add, f"{_THERMO_NS}/bg/t2m", _T2M_LABELS, ids, pred, obs, m)
    b = f"{_THERMO_NS}/bg/t2m"
    assert sums[f"{b}/phys/bias/T000-022"] == 0.5 and counts[f"{b}/phys/bias/T000-022"] == 2
    assert sums[f"{b}/phys/mae/T000-022"] == 1.5 and sums[f"{b}/mse/T000-022"] == 1.25
    assert sums[f"{b}/phys/bias/T300-350"] == -1.0 and counts[f"{b}/phys/bias/T300-350"] == 1
    assert not any(k.endswith("/T350-400") for k in sums)  # the masked cell's stratum stays empty


def test_accum_scalar_strata_baseline_tag_emits_fuel_bias_and_mae():  # was fuel-only; HRRR's own bias + mae added for paper Figure 3d/e
    bg_c = torch.tensor([[[[[15.0, 15.0]]]]])
    obs = torch.tensor([[[[[288.0, 288.0]]]]])
    bg_k = torch.tensor([[[[[289.0, 290.0]]]]])
    sums, counts, add = _collect()
    accum_scalar_strata(
        add, f"{_THERMO_NS}/bg/t2m", _T2M_LABELS, _scalar_bucket_ids(bg_c, _T2M_EDGES_C), bg_k, obs, None, tag="hrrr/"
    )
    assert sorted(sums) == [
        f"{_THERMO_NS}/bg/t2m/hrrr/mse/T100-200",
        f"{_THERMO_NS}/bg/t2m/hrrr/phys/bias/T100-200",
        f"{_THERMO_NS}/bg/t2m/hrrr/phys/mae/T100-200",
    ]
    assert (
        sums[f"{_THERMO_NS}/bg/t2m/hrrr/mse/T100-200"] == 5.0
        and sums[f"{_THERMO_NS}/bg/t2m/hrrr/phys/bias/T100-200"] == 3.0
        and sums[f"{_THERMO_NS}/bg/t2m/hrrr/phys/mae/T100-200"] == 3.0
    )


def test_accum_scalar_strata_all_masked_is_a_noop():
    sums, counts, add = _collect()
    x = torch.zeros(1, 1, 1, 1, 3)
    accum_scalar_strata(add, "val_thermo/obs/td", _TD_LABELS, torch.full((1, 1, 1, 1, 3), -1), x, x, None)
    assert not sums


# ---------------------------------------------------------------------------
# Combine


def _combine(sums, counts, ts_min=0.0):
    return _combine_val_metrics(
        {},
        0.0,
        {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {"ts_min_count": ts_min}},
        1,
        False,
    )


def test_combine_derives_skill_count_and_drops_fuel_on_bg():
    b = f"{_THERMO_NS}/bg/t2m"
    lab = "T100-200"
    sums = {f"{b}/phys/bias/{lab}": 2.0, f"{b}/phys/mae/{lab}": 6.0, f"{b}/mse/{lab}": 8.0, f"{b}/hrrr/mse/{lab}": 16.0}
    counts = {k: 4.0 for k in sums}
    out = _combine(sums, counts)
    assert out[f"{b}/phys/bias/{lab}"] == 0.5 and out[f"{b}/phys/mae/{lab}"] == 1.5
    assert out[f"{b}/count/{lab}"] == 4.0
    assert out[f"{b}/skill_fc/{lab}"] == 0.5  # 1 - 8/16
    assert out[f"{b}/skill_fc_min"] == 0.5 and out[f"{b}/skill_fc_min_at"] == float(_T2M_LABELS.index(lab))
    assert not any("/mse/" in k for k in out)
    assert "bias_ramp" not in " ".join(out)  # ramp is a wind-only scalar


def test_combine_obs_axis_publishes_no_skill_and_min_count_floor():
    b = f"{_THERMO_NS}/obs/td"
    lab_ok, lab_thin = "D128-156", "D239+"
    sums = {
        f"{b}/phys/bias/{lab_ok}": 1.0,
        f"{b}/phys/mae/{lab_ok}": 1.0,
        f"{b}/phys/bias/{lab_thin}": 1.0,
        f"{b}/phys/mae/{lab_thin}": 1.0,
    }
    counts = {
        f"{b}/phys/bias/{lab_ok}": 600.0,
        f"{b}/phys/mae/{lab_ok}": 600.0,
        f"{b}/phys/bias/{lab_thin}": 40.0,
        f"{b}/phys/mae/{lab_thin}": 40.0,
    }
    out = _combine(sums, counts, ts_min=500.0)
    assert f"{b}/count/{lab_ok}" in out and not any(k.endswith(f"/{lab_thin}") for k in out)
    assert not any("skill" in k for k in out)


def test_combine_no_thermo_keys_is_a_noop():
    out = _combine({"val/t2m/mse": 1.0}, {"val/t2m/mse": 1.0})
    assert not any(k.startswith(_THERMO_NS) for k in out)


def test_test_pass_key_remap():
    from vernier.validate import _as_test_key

    assert _as_test_key(f"{_THERMO_NS}/bg/t2m/skill_fc/T000-022") == "test_thermo/bg/t2m/skill_fc/T000-022"
