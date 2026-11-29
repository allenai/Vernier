"""Wind DIRECTION report (``val_wind/dir/*``, ``val_wind/vwd/*``): the wrapped angular
error, the vector wind difference, the observed-speed gate, u10 / v10 / speed on the gated
cells (``val_wind/gated/*``), the pooled skill / count
derivation in ``_combine_val_metrics``, the per-bg-stratum direction table riding the
wind ladder, and the test-pass key remap."""

from __future__ import annotations

import math

import torch

from vernier.eval_metrics import (
    _WS_LABELS,
    _combine_val_metrics,
    accum_gated_wind,
    accum_scalar_strata,
    vector_wind_difference,
    wind_dir_error_deg,
)
from vernier.validate import _as_test_key


def _vec(*uv: tuple[float, float]) -> torch.Tensor:
    """(1, 2, 1, 1, N) physical u10/v10 field from a list of (u, v) pairs."""
    t = torch.tensor(uv, dtype=torch.float32).T  # (2, N)
    return t.reshape(1, 2, 1, 1, -1)


def _combine(sums, counts, min_count=0.0):
    return _combine_val_metrics(
        {},
        0.0,
        {"sums": sums, "counts": counts, "img": {}, "img_n": 0, "meta": {"ws_min_count": min_count}},
        0,
        False,
    )


# ---------------------------------------------------------------------------
# The two helpers


def test_dir_error_is_wrapped_and_signed():
    """θ_pred − θ_obs in degrees, wrapped to [−180, 180): 350° vs 10° is a −20° error, not
    +340°; counter-clockwise rotation of the prediction is POSITIVE."""
    obs = _vec((1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
    c, s = math.cos(math.radians(10)), math.sin(math.radians(10))
    pred = _vec((c, s), (c, -s), (-c, s), (-1.0, 0.0), (c, -s))  # +10, −10, +170, +90, +170 (wrapped from −190)
    d = wind_dir_error_deg(pred, obs, 0, 1)
    assert d.shape == (1, 1, 1, 1, 5)
    assert torch.allclose(d.flatten(), torch.tensor([10.0, -10.0, 170.0, 90.0, 170.0]), atol=1e-3)
    # exactly opposite vectors: ±180 is the same angle and float rounding picks the side
    assert abs(float(wind_dir_error_deg(_vec((-1.0, 0.0)), _vec((1.0, 0.0)), 0, 1).flatten()[0])) > 179.99
    # a pure rescale (same direction) is a zero error — direction is magnitude-free
    assert torch.allclose(
        wind_dir_error_deg(_vec((3.0, 4.0)), _vec((0.3, 0.4)), 0, 1).flatten(), torch.tensor([0.0]), atol=1e-4
    )


def test_dir_error_uses_the_named_channels():
    """iu / iv pick the components out of a wider channel stack (t2m, td alongside)."""
    obs = torch.zeros(1, 4, 1, 1, 1)
    pred = torch.zeros(1, 4, 1, 1, 1)
    obs[:, 2, ..., 0], obs[:, 3, ..., 0] = 1.0, 0.0  # u10 at channel 2, v10 at 3
    pred[:, 2, ..., 0], pred[:, 3, ..., 0] = 0.0, 1.0  # rotated +90
    assert float(wind_dir_error_deg(pred, obs, 2, 3).flatten()[0]) == 90.0


def test_vector_wind_difference():
    """|V_pred − V_obs|: charges speed AND direction; a 90° rotation of a 1 m/s wind is √2."""
    obs = _vec((1.0, 0.0), (3.0, 4.0), (1.0, 0.0))
    pred = _vec((0.0, 1.0), (3.0, 4.0), (2.0, 0.0))
    v = vector_wind_difference(pred, obs, 0, 1).flatten()
    assert torch.allclose(v, torch.tensor([math.sqrt(2.0), 0.0, 1.0]), atol=1e-5)


# ---------------------------------------------------------------------------
# Gate + per-stratum pooling (the accumulation path uses accum_scalar_strata with obs=0)


def test_gate_excludes_calm_cells_from_stratum_pools():
    """Cells below the observed-speed gate contribute to neither numerators nor counts."""
    d = torch.tensor([10.0, -30.0, 50.0, 20.0]).reshape(1, 1, 1, 1, 4)
    ids = torch.tensor([3, 3, 3, 3]).reshape(1, 1, 1, 1, 4)  # all in F3
    gate = torch.tensor([True, True, False, True]).reshape(1, 1, 1, 1, 4)
    acc: dict[str, tuple[float, float]] = {}

    def add(k, num, cnt):
        n, c = acc.get(k, (0.0, 0.0))
        acc[k] = (n + num, c + cnt)

    accum_scalar_strata(add, "val_wind/bg/dir", _WS_LABELS, ids, d, torch.zeros_like(d), gate)
    lab = _WS_LABELS[3]
    assert acc[f"val_wind/bg/dir/phys/bias/{lab}"] == (0.0, 3.0)  # 10 − 30 + 20
    assert acc[f"val_wind/bg/dir/phys/mae/{lab}"] == (60.0, 3.0)
    assert acc[f"val_wind/bg/dir/mse/{lab}"] == (1400.0, 3.0)


# ---------------------------------------------------------------------------
# _combine_val_metrics: pooled skill / count, fuels dropped, stratum table finished


def test_combine_pooled_direction_and_vwd():
    """Pooled bias / mae / mean are num/cnt; skill_fc = 1 − mse/mse_hrrr on the same cells;
    the count is published; the mse fuels are dropped; HRRR's own mae / mean stay."""
    n = 100.0
    sums = {
        "val_wind/dir/bias": 500.0,  # mean +5°
        "val_wind/dir/mae": 2000.0,  # 20°
        "val_wind/dir/mse": 40000.0,  # 400 deg²
        "val_wind/dir/hrrr/mae": 3000.0,
        "val_wind/dir/hrrr/mse": 100000.0,  # 1000 deg² -> skill 0.6
        "val_wind/vwd/mean": 150.0,
        "val_wind/vwd/mse": 300.0,
        "val_wind/vwd/hrrr/mean": 200.0,
        "val_wind/vwd/hrrr/mse": 600.0,  # -> skill 0.5
    }
    counts = {k: n for k in sums}
    out = _combine(sums, counts)
    assert abs(out["val_wind/dir/bias"] - 5.0) < 1e-9 and abs(out["val_wind/dir/mae"] - 20.0) < 1e-9
    assert abs(out["val_wind/dir/skill_fc"] - 0.6) < 1e-9
    assert out["val_wind/dir/count"] == n and abs(out["val_wind/dir/hrrr/mae"] - 30.0) < 1e-9
    assert abs(out["val_wind/vwd/mean"] - 1.5) < 1e-9 and abs(out["val_wind/vwd/skill_fc"] - 0.5) < 1e-9
    assert abs(out["val_wind/vwd/hrrr/mean"] - 2.0) < 1e-9
    for k in ("val_wind/dir/mse", "val_wind/dir/hrrr/mse", "val_wind/vwd/mse", "val_wind/vwd/hrrr/mse"):
        assert k not in out
    # no direction keys -> nothing derived, nothing crashes
    assert "val_wind/dir/count" not in _combine({"val/u10/mse": 1.0}, {"val/u10/mse": 1.0})


def test_combine_finishes_per_stratum_direction_table():
    """val_wind/bg/dir rides the wind ladder: populated strata publish bias / mae / count
    and a per-stratum skill_fc (bg axis), thin strata are dropped, the mse fuels vanish and
    the speed ladder's own finishing is untouched."""
    f3, f5 = _WS_LABELS[3], _WS_LABELS[5]
    sums = {
        f"val_wind/bg/dir/phys/bias/{f3}": 1000.0,
        f"val_wind/bg/dir/phys/mae/{f3}": 3000.0,
        f"val_wind/bg/dir/mse/{f3}": 50000.0,
        f"val_wind/bg/dir/hrrr/mse/{f3}": 100000.0,  # skill 0.5
        f"val_wind/bg/dir/phys/bias/{f5}": 10.0,  # thin
        f"val_wind/bg/dir/phys/mae/{f5}": 30.0,
        f"val_wind/bg/dir/mse/{f5}": 500.0,
        f"val_wind/bg/dir/hrrr/mse/{f5}": 1000.0,
        f"val_wind/bg/wind_speed/phys/bias/{f3}": -100.0,  # the speed ladder, same stratum
        f"val_wind/bg/wind_speed/phys/mae/{f3}": 150.0,
        f"val_wind/bg/wind_speed/mse/{f3}": 400.0,
        f"val_wind/bg/wind_speed/hrrr/mse/{f3}": 800.0,
    }
    counts = {k: (200.0 if f3 in k else 5.0) for k in sums}
    out = _combine(sums, counts, min_count=100.0)
    assert abs(out[f"val_wind/bg/dir/phys/bias/{f3}"] - 5.0) < 1e-9
    assert abs(out[f"val_wind/bg/dir/phys/mae/{f3}"] - 15.0) < 1e-9
    assert abs(out[f"val_wind/bg/dir/skill_fc/{f3}"] - 0.5) < 1e-9
    assert out[f"val_wind/bg/dir/count/{f3}"] == 200.0
    assert not any(k.endswith(f"/{f5}") and "/dir/" in k for k in out)  # thin stratum dropped
    assert not any("/mse/" in k for k in out)  # fuels consumed
    assert abs(out[f"val_wind/bg/wind_speed/skill_fc/{f3}"] - 0.5) < 1e-9  # speed ladder intact
    assert "val_wind/bg/dir/bias_ramp" not in out  # no ramp on the direction table


def test_test_pass_promotes_direction_keys():
    assert _as_test_key("val_wind/dir/bias") == "test_wind/dir/bias"
    assert _as_test_key("val_wind/vwd/skill_fc") == "test_wind/vwd/skill_fc"
    assert _as_test_key(f"val_wind/bg/dir/skill_fc/{_WS_LABELS[3]}") == f"test_wind/bg/dir/skill_fc/{_WS_LABELS[3]}"


def test_accum_gated_wind_scores_only_gated_cells():
    """u10 / v10 / speed errors of the model and the background are summed over the gate's cells
    only (a calm cell with a huge error must not leak in); the count is the gated cell count."""
    obs = _vec((3.0, 4.0), (0.0, 2.0), (0.3, 0.4))  # speeds 5, 2, 0.5
    pred = _vec((3.0, 3.0), (1.0, 2.0), (9.0, 9.0))  # errors u (0, 1, 8.7), v (-1, 0, 8.6)
    bg = _vec((5.0, 4.0), (0.0, 4.0), (0.3, 0.4))
    gate = torch.tensor([True, True, False]).reshape(1, 1, 1, 1, 3)  # obs speed >= 1.6
    sums: dict[str, float] = {}
    cnts: dict[str, float] = {}

    def add(k, s, n):
        sums[k] = sums.get(k, 0.0) + s
        cnts[k] = cnts.get(k, 0.0) + n

    accum_gated_wind(add, pred, obs, bg, gate, ["u10", "v10"])
    assert cnts["val_wind/gated/u10/phys/mae"] == 2.0
    assert (
        abs(sums["val_wind/gated/u10/phys/mae"] - 1.0) < 1e-6 and abs(sums["val_wind/gated/u10/phys/bias"] - 1.0) < 1e-6
    )
    assert (
        abs(sums["val_wind/gated/v10/phys/mae"] - 1.0) < 1e-6 and abs(sums["val_wind/gated/v10/phys/bias"] + 1.0) < 1e-6
    )
    s_err = (math.hypot(3, 3) - 5.0) + (math.hypot(1, 2) - 2.0)
    assert abs(sums["val_wind/gated/wind_speed/phys/bias"] - s_err) < 1e-5
    assert abs(sums["val_wind/gated/u10/hrrr/mse"] - 4.0) < 1e-6  # bg u errors (2, 0)
    assert abs(sums["val_wind/gated/v10/hrrr/mse"] - 4.0) < 1e-6  # bg v errors (0, 2)
    # no background -> model sums only; an empty gate adds nothing
    sums.clear()
    accum_gated_wind(add, pred, obs, None, gate, ["u10", "v10"])
    assert "val_wind/gated/u10/hrrr/mse" not in sums and "val_wind/gated/u10/phys/mae" in sums
    sums.clear()
    accum_gated_wind(add, pred, obs, bg, torch.zeros_like(gate), ["u10", "v10"])
    assert sums == {}


def test_combine_gated_components():
    """val_wind/gated/<var>: mae / bias are num/cnt, skill_fc = 1 − mse/mse_hrrr, the count is
    published, the mse fuels are dropped, and `gated` is not mistaken for a wind-strata axis."""
    n = 50.0
    sums = {}
    for v, (mae, bias, mse, hmse) in {
        "u10": (40.0, -10.0, 60.0, 120.0),
        "v10": (45.0, 5.0, 80.0, 100.0),
        "wind_speed": (55.0, -30.0, 90.0, 360.0),
    }.items():
        sums.update(
            {
                f"val_wind/gated/{v}/phys/mae": mae,
                f"val_wind/gated/{v}/phys/bias": bias,
                f"val_wind/gated/{v}/mse": mse,
                f"val_wind/gated/{v}/hrrr/mse": hmse,
                f"val_wind/gated/{v}/hrrr/mae": 70.0,
            }
        )
    out = _combine(sums, {k: n for k in sums})
    assert (
        abs(out["val_wind/gated/u10/phys/mae"] - 0.8) < 1e-9 and abs(out["val_wind/gated/u10/phys/bias"] + 0.2) < 1e-9
    )
    assert abs(out["val_wind/gated/u10/skill_fc"] - 0.5) < 1e-9 and abs(out["val_wind/gated/v10/skill_fc"] - 0.2) < 1e-9
    assert abs(out["val_wind/gated/wind_speed/skill_fc"] - 0.75) < 1e-9 and out["val_wind/gated/wind_speed/count"] == n
    assert abs(out["val_wind/gated/u10/hrrr/mae"] - 1.4) < 1e-9
    assert not any(k.endswith("/mse") for k in out if k.startswith("val_wind/gated/"))
    assert not any("skill_fc_min" in k or "/W0" in k for k in out if k.startswith("val_wind/gated/"))


def test_test_pass_promotes_gated_keys():
    assert _as_test_key("val_wind/gated/u10/phys/mae") == "test_wind/gated/u10/phys/mae"
