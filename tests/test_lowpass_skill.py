"""val_lowpass/*: skill of the low-passed delivered field and fineband_gain = full - low-passed."""

from vernier.train import _combine_val_metrics


def _combine(sums, counts):
    return _combine_val_metrics({}, 0.0, {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {}}, 1, False)


def test_lowpass_skill_and_fineband_gain():
    # per-station-cell pooled MSE fuels: model 0.5, low-passed model 0.6, HRRR baseline 1.0
    sums = {"val/t2m/mse": 50.0, "val_lowpass/t2m/mse": 60.0, "val/hrrr/t2m/mse": 100.0}
    counts = {k: 100.0 for k in sums}
    out = _combine(sums, counts)
    full = [k for k in out if k.startswith("val/t2m/skill/")]
    lp = [k for k in out if k.startswith("val_lowpass/t2m/skill/")]
    assert len(full) == 1 and len(lp) == 1
    assert abs(out[full[0]] - 0.5) < 1e-9 and abs(out[lp[0]] - 0.4) < 1e-9
    assert abs(out["val/t2m/fineband_gain"] - 0.1) < 1e-9  # the fine band buys 0.1 skill here


def test_no_gain_key_without_lowpass_fuel():
    sums = {"val/t2m/mse": 50.0, "val/hrrr/t2m/mse": 100.0}
    out = _combine(sums, {k: 100.0 for k in sums})
    assert "val/t2m/fineband_gain" not in out and not any(k.startswith("val_lowpass/") for k in out)
