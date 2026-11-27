"""Lead-stratified val/test metrics (val_lead_time/* / test_lead_time/*): bucketing,
per-bucket dual skill (fc|an) derivation in _combine_val_metrics, the compressed
by-lead / vs-lead panels built from jsonl-style history rows (no surfaces), the
wandb scalar filter, and the test-pass key remap."""

from __future__ import annotations

import torch

from vernier.train import (
    _LEAD_LABELS,
    _LEAD_MIDS,
    _combine_val_metrics,
    _lead_bucket_ids,
    is_lead_bucket_key,
    lead_profile_lines,
    lead_step_lines,
)
from vernier.validate import _as_test_key


def test_lead_bucket_ids():
    """Lead buckets follow _LEAD_BUCKETS (lead 0 / >48 -> -1)."""
    lead = torch.tensor([0.0, 1.0, 6.0, 7.0, 12.4, 18.0, 24.0, 36.0, 37.0, 48.0, 49.0])
    assert _lead_bucket_ids(lead).tolist() == [-1, 0, 0, 1, 1, 2, 3, 4, 5, 5, -1]


def test_lead_mid_bucket():
    """Viz sample selection accepts leads at ~mid-bucket only (±width/4, min ±1h)."""
    from vernier.train import _lead_mid_bucket

    assert _lead_mid_bucket(3.5) == 0 and _lead_mid_bucket(2) == 0 and _lead_mid_bucket(5) == 0
    assert _lead_mid_bucket(1) is None and _lead_mid_bucket(6) is None  # bucket edges rejected
    assert _lead_mid_bucket(10) == 1 and _lead_mid_bucket(42) == 5 and _lead_mid_bucket(30) == 4
    assert _lead_mid_bucket(37) is None and _lead_mid_bucket(0) is None and _lead_mid_bucket(-1) is None


def test_combine_derives_skill_and_drops_mse():
    """Per-bucket DUAL skill: skill_fc = 1 - mse/mse_hrrr, skill_an = 1 - mse/mse_an_ref
    (when the analysis baseline rode the batch); mse + both baselines then POP from the
    payload (lead namespaces expose only mae/crps/skill_fc/skill_an)."""
    lab = _LEAD_LABELS[0]
    sums = {
        f"val_lead_time/t2m/mse/{lab}": 10.0,
        f"val_lead_time/hrrr/t2m/mse/{lab}": 40.0,
        f"val_lead_time/an_ref/t2m/mse/{lab}": 20.0,
        f"val_lead_time/t2m/phys/mae/{lab}": 6.0,
    }
    counts = {k: 10.0 for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 0, False)
    assert abs(out[f"val_lead_time/t2m/skill_fc/{lab}"] - 0.75) < 1e-9  # 1 - 1.0/4.0
    assert abs(out[f"val_lead_time/t2m/skill_an/{lab}"] - 0.5) < 1e-9  # 1 - 1.0/2.0
    assert abs(out[f"val_lead_time/t2m/phys/mae/{lab}"] - 0.6) < 1e-9
    assert out[f"val_lead_time/t2m/count/{lab}"] == 10.0  # station-hours per bucket (paper Figure 3a histogram)
    assert not any("/mse/" in k or "/hrrr/" in k or "/an_ref/" in k for k in out if k.startswith("val_lead"))


def _rows():
    """Two val passes: PHYSICAL mae for buckets 0+5, skill for bucket 0 (bucket 5 missing);
    a legacy z-space mae key rides along and must be IGNORED (non-phys values dropped)."""
    lab0, lab5 = _LEAD_LABELS[0], _LEAD_LABELS[5]
    return [
        {
            "step": 200,
            f"val_lead_time_t2m_phys_mae_{lab0}": 1.0,
            f"val_lead_time_t2m_phys_mae_{lab5}": 2.0,
            f"val_lead_time_t2m_skill_{lab0}": 0.1,
            f"val_lead_time_t2m_mae_{lab0}": 77.0,
            f"val_lead_time_hrrr_t2m_mae_{lab0}": 9.9,
        },
        {
            "step": 400,
            f"val_lead_time_t2m_phys_mae_{lab0}": 0.5,
            f"val_lead_time_t2m_phys_mae_{lab5}": 1.5,
            f"val_lead_time_t2m_skill_{lab0}": 0.3,
        },
        {
            "step": 400,
            f"val_lead_time_t2m_phys_mae_{lab0}": 0.4,
            f"val_lead_time_t2m_phys_mae_{lab5}": 1.4,
            f"val_lead_time_t2m_skill_{lab0}": 0.35,
        },  # duplicate step: last wins
    ]


def test_lead_step_lines_compressed():
    """One chart per (var, metric) with a line per lead bucket; the two skills share ONE
    skill_by_lead chart under val_lead_time/ — fc DASHED, an SOLID (plain `skill` -> fc)."""
    lab0 = _LEAD_LABELS[0]
    rows = _rows()
    rows[2][f"val_lead_time_t2m_skill_an_{lab0}"] = 0.2  # an skill at step 400 (surviving row)
    figs = dict(lead_step_lines(rows))
    assert set(figs) == {"val_lead_time/t2m/phys/mae_by_lead", "val_lead_time/t2m/skill_by_lead"}
    mae = figs["val_lead_time/t2m/phys/mae_by_lead"]
    assert len(mae.data) == 2  # buckets 0 and 5 present
    assert list(mae.data[0].x) == [200, 400] and list(mae.data[0].y) == [1.0, 0.4]
    assert mae.data[0].name == f"{_LEAD_LABELS[0]}" and mae.data[1].name == f"{_LEAD_LABELS[5]}"
    sk = figs["val_lead_time/t2m/skill_by_lead"]
    names = {tr.name: tr for tr in sk.data}
    assert set(names) == {f"{lab0} fc", f"{lab0} an"}  # combined panel, both baselines
    assert names[f"{lab0} fc"].line.dash == "dash" and names[f"{lab0} an"].line.dash == "solid"
    assert list(names[f"{lab0} fc"].y) == [0.1, 0.35]  # plain `skill` rows canonicalized to fc
    assert list(names[f"{lab0} an"].y) == [0.2]


def test_lead_series_crps_moved_to_ens_lead_time():
    """crps moved from `{split}_lead_time/<var>/phys/crps/<label>` to `{split}_ens_lead_time/
    <var>/crps/<label>` 2026-09-02 (the val_ens/ rename) — both the NEW flattened shape and
    the OLD (pre-rename) one fold into the SAME `phys/crps_by_lead` panel, so a run's
    history stays one continuous line across the rename boundary."""
    lab0, lab5 = _LEAD_LABELS[0], _LEAD_LABELS[5]
    rows = [
        {"step": 200, f"val_lead_time_t2m_phys_crps_{lab0}": 1.0},  # pre-rename row
        {"step": 400, f"val_ens_lead_time_t2m_crps_{lab0}": 2.0, f"val_ens_lead_time_t2m_crps_{lab5}": 3.0},
    ]
    figs = dict(lead_step_lines(rows))
    assert set(figs) == {"val_lead_time/t2m/phys/crps_by_lead"}
    crps = figs["val_lead_time/t2m/phys/crps_by_lead"]
    by_name = {tr.name: tr for tr in crps.data}
    assert list(by_name[lab0].x) == [200, 400] and list(by_name[lab0].y) == [1.0, 2.0]
    assert list(by_name[lab5].x) == [400] and list(by_name[lab5].y) == [3.0]


def test_is_lead_bucket_key_covers_ens_lead_time():
    """The wandb-scalar-log filter must also catch the ens_lead_time crps keys (else the
    2026-09-02 rename would leak per-bucket clutter into the live scalar log)."""
    assert is_lead_bucket_key("val_ens_lead_time/u10/crps/L01-06")
    assert is_lead_bucket_key("test_ens_lead_time/t2m/crps/L37-48")
    assert not is_lead_bucket_key("val_ens_lead_time/u10/crps_by_lead")  # figures pass through


def test_lead_profile_lines_test_pass():
    """Single-pass profile (test): metric vs lead, one trace, x = bucket midpoints."""
    lab0, lab5 = _LEAD_LABELS[0], _LEAD_LABELS[5]
    rows = [{"step": 6000, f"test_lead_time_t2m_phys_mae_{lab0}": 1.0, f"test_lead_time_t2m_phys_mae_{lab5}": 2.0}]
    figs = dict(lead_profile_lines(rows, split="test"))
    assert set(figs) == {"test_lead_time/t2m/phys/mae_vs_lead"}
    tr = figs["test_lead_time/t2m/phys/mae_vs_lead"].data[0]
    assert list(tr.x) == [_LEAD_MIDS[0], _LEAD_MIDS[5]] and list(tr.y) == [1.0, 2.0]


def test_is_lead_bucket_key():
    assert is_lead_bucket_key("val_lead_time/t2m/mae/L01-06")
    assert is_lead_bucket_key("test_lead_time/td/skill/L37-48")
    assert is_lead_bucket_key("val_lead_time/v10/skill_an/L07-12")
    assert is_lead_bucket_key("val_lead_time/t2m/phys/mae/L01-06")
    assert not is_lead_bucket_key("val_lead_time/t2m/mae_by_lead")  # figures pass through
    assert not is_lead_bucket_key("val/t2m/mae")


def test_combine_dual_skill_an_fc():
    """With the analysis baseline present (an_ref sums), per-var skill splits into
    skill/fc (vs the lead-L forecast) + skill/an (vs the analysis at valid time); the
    plain per-var skill is replaced and the raw an_ref keys are consumed."""
    sums = {
        "val/t2m/mse": 10.0,
        "val/hrrr/t2m/mse": 40.0,  # forecast baseline: skill/fc = 1 - 10/40 = 0.75
        "val/an_ref/t2m/mse": 20.0,  # analysis baseline: skill/an = 1 - 10/20 = 0.5
    }
    counts = {k: 10.0 for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 0, False)
    assert abs(out["val/t2m/skill/fc"] - 0.75) < 1e-9
    assert abs(out["val/t2m/skill/an"] - 0.5) < 1e-9
    assert "val/t2m/skill" not in out  # skill is always baseline-explicit: /fc and /an
    assert not any(k.startswith("val/an_ref/") for k in out)  # baseline keys consumed


def test_as_test_key_remaps_lead_time():
    assert _as_test_key("val_lead_time/t2m/mae/L01-06") == "test_lead_time/t2m/mae/L01-06"
    assert _as_test_key("val_lead_time/t2m/skill_by_lead") == "test_lead_time/t2m/skill_by_lead"
    assert _as_test_key("val/mse") == "test/mse"
    assert _as_test_key("val_sims/ws/crps") == "test_sims/ws/crps"
