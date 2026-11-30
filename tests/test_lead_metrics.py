"""Lead-stratified val/test metrics (val_lead_time/* / test_lead_time/*): bucketing,
per-bucket skill_fc derivation in _combine_val_metrics, the compressed
by-lead / vs-lead panels built from jsonl-style history rows (no surfaces), the
wandb scalar filter, and the test-pass key remap."""

from __future__ import annotations

import torch

from vernier.eval_metrics import (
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


def test_combine_derives_skill_and_drops_mse():
    """Per-bucket skill: skill_fc = 1 - mse/mse_hrrr; mse + the baseline then POP from the
    payload (lead namespaces expose only mae/crps/skill_fc)."""
    lab = _LEAD_LABELS[0]
    sums = {
        f"val_lead_time/t2m/mse/{lab}": 10.0,
        f"val_lead_time/hrrr/t2m/mse/{lab}": 40.0,
        f"val_lead_time/t2m/phys/mae/{lab}": 6.0,
    }
    counts = {k: 10.0 for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 0, False)
    assert abs(out[f"val_lead_time/t2m/skill_fc/{lab}"] - 0.75) < 1e-9  # 1 - 1.0/4.0
    assert abs(out[f"val_lead_time/t2m/phys/mae/{lab}"] - 0.6) < 1e-9
    assert out[f"val_lead_time/t2m/count/{lab}"] == 10.0  # station-hours per bucket (paper Figure 3a histogram)
    assert not any("/mse/" in k or "/hrrr/" in k for k in out if k.startswith("val_lead"))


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
    """One chart per (var, metric) with a line per lead bucket; the skill vs the forecast
    baseline is the DASHED skill_by_lead chart under val_lead_time/ (plain `skill` -> fc)."""
    lab0 = _LEAD_LABELS[0]
    rows = _rows()
    figs = dict(lead_step_lines(rows))
    assert set(figs) == {"val_lead_time/t2m/phys/mae_by_lead", "val_lead_time/t2m/skill_by_lead"}
    mae = figs["val_lead_time/t2m/phys/mae_by_lead"]
    assert len(mae.data) == 2  # buckets 0 and 5 present
    assert list(mae.data[0].x) == [200, 400] and list(mae.data[0].y) == [1.0, 0.4]
    assert mae.data[0].name == f"{_LEAD_LABELS[0]}" and mae.data[1].name == f"{_LEAD_LABELS[5]}"
    sk = figs["val_lead_time/t2m/skill_by_lead"]
    names = {tr.name: tr for tr in sk.data}
    assert set(names) == {f"{lab0} fc"}
    assert names[f"{lab0} fc"].line.dash == "dash"
    assert list(names[f"{lab0} fc"].y) == [0.1, 0.35]  # plain `skill` rows canonicalized to fc


def test_lead_series_crps_moved_to_ens_lead_time():
    """crps moved from `{split}_lead_time/<var>/phys/crps/<label>` to `{split}_ens_lead_time/
    <var>/crps/<label>` (the val_ens/ rename) — both the NEW flattened shape and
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
    val_ens/ rename would leak per-bucket clutter into the live scalar log)."""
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
    assert is_lead_bucket_key("val_lead_time/v10/skill_fc/L07-12")
    assert is_lead_bucket_key("val_lead_time/t2m/phys/mae/L01-06")
    assert not is_lead_bucket_key("val_lead_time/t2m/mae_by_lead")  # figures pass through
    assert not is_lead_bucket_key("val/t2m/mae")


def test_combine_per_var_skill_fc():
    """Per-var skill is skill/fc (vs the lead-L forecast); there is no plain per-var skill
    and the raw baseline keys are consumed."""
    sums = {
        "val/t2m/mse": 10.0,
        "val/hrrr/t2m/mse": 40.0,  # forecast baseline: skill/fc = 1 - 10/40 = 0.75
    }
    counts = {k: 10.0 for k in sums}
    out = _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0}, 0, False)
    assert abs(out["val/t2m/skill/fc"] - 0.75) < 1e-9
    assert "val/t2m/skill" not in out  # skill is always baseline-explicit
    assert not any(k.startswith("val/hrrr/") for k in out)  # baseline keys consumed


def test_as_test_key_remaps_lead_time():
    assert _as_test_key("val_lead_time/t2m/mae/L01-06") == "test_lead_time/t2m/mae/L01-06"
    assert _as_test_key("val_lead_time/t2m/skill_by_lead") == "test_lead_time/t2m/skill_by_lead"
    assert _as_test_key("val/mse") == "test/mse"
