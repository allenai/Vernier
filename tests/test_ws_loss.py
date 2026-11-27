"""Derived wind-SPEED coherence loss (cfg.ws): derived_ws_loss + build_ws_spec.

Uses the repo's shipped stats tables (stations/sims residual + hrrr_an absolute),
so the de-residualization runs the real transform path — no /weka, CPU-fast.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("hydra")
from omegaconf import OmegaConf  # noqa: E402

from vernier.data.transforms import _mean_std, _upsample_hw, denormalize, residual_to_absolute  # noqa: E402
from vernier.train import build_ws_spec, derived_ws_loss  # noqa: E402

STA = "stations/residual/hrrr_an/nearest"
SIM = "sims/residual/hrrr_an/nearest"
SPEC = {
    "uv": (0, 1),
    "weight": 1.0,
    "t_power": 2.0,
    "warmup": 1,
    "residual_mode": "nearest",
    "resid_name": STA,
    # r_sim arrives pre-converted to the model's z-units (build_sims_spec's to_model_z),
    # so the station table de-residualizes every xt_source — no sims table in the spec.
    "sims_uv_ok": True,
    "bg_stream": "hrrr",
    "bg_stats_name": "hrrr_an",
}


def _mk(b=2, hw=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(b, 2, 1, hw, hw, generator=g)
    tgt = torch.randn(b, 2, 1, hw, hw, generator=g)
    hrrr = torch.randn(b, 2, 1, 4, 4, generator=g)  # coarse z-scored background
    mask = torch.rand(b, 1, 1, hw, hw, generator=g) > 0.5
    t = torch.rand(b, generator=g)
    return pred, tgt, hrrr, mask, t


def _speed(resid_uv, hrrr_uv, name):
    a = residual_to_absolute(
        resid_uv, hrrr_uv, mode="nearest", variables=["u10", "v10"], resid_name=name, hrrr_name="hrrr_an", dim=1
    )
    return a.pow(2).sum(1, keepdim=True).clamp_min(1e-12).sqrt()


def test_zero_when_prediction_matches_target():
    pred, _, hrrr, mask, t = _mk()
    assert float(derived_ws_loss(pred, pred.clone(), hrrr, mask, t, SPEC)) == 0.0


def test_rotation_of_physical_vector_is_free():
    """The term supervises MAGNITUDE only: a pred whose physical wind vector is a pure
    rotation of the target's has (near-)zero loss, while a scaled one does not."""
    _, tgt, hrrr, mask, t = _mk()
    bg = _upsample_hw(denormalize(hrrr, "hrrr_an", ["u10", "v10"], dim=1), (8, 8), "nearest")
    abs_tgt = residual_to_absolute(
        tgt, hrrr, mode="nearest", variables=["u10", "v10"], resid_name=STA, hrrr_name="hrrr_an", dim=1
    )
    cos, sin = 0.6, 0.8  # rotate the physical vector by atan2(0.8, 0.6)
    rot = torch.stack([cos * abs_tgt[:, 0] - sin * abs_tgt[:, 1], sin * abs_tgt[:, 0] + cos * abs_tgt[:, 1]], dim=1)
    # invert to residual-z: (phys - background) / sigma (isotropic wind stats: mean 0, shared sigma)
    _, sigma = _mean_std(STA, ["u10", "v10"])
    sig = torch.tensor(sigma).view(1, 2, 1, 1, 1)
    pred_rot = (rot - bg) / sig
    pred_scaled = (1.5 * abs_tgt - bg) / sig
    assert float(derived_ws_loss(pred_rot, tgt, hrrr, mask, t, SPEC)) < 1e-8
    assert float(derived_ws_loss(pred_scaled, tgt, hrrr, mask, t, SPEC)) > 0.01


def test_manual_value_masked_and_gated():
    pred, tgt, hrrr, mask, t = _mk(seed=3)
    sp_p, sp_t = _speed(pred, hrrr, STA), _speed(tgt, hrrr, STA)
    m = mask.float()
    per = ((sp_p - sp_t) ** 2 * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1.0)
    gate = t.pow(2.0) * (m.flatten(1).sum(1) > 0).float()
    want = float((per * gate).sum() / gate.sum())
    got = float(derived_ws_loss(pred, tgt, hrrr, mask, t, SPEC))
    assert got == pytest.approx(want, rel=1e-6)


def test_dense_sims_mode_matches_manual():
    """xt_source=sims call shape: dense target (mask=None) — the caller passes the sims
    residual (already in model-z per the to_model_z contract) as tgt_uv; one stats table
    de-residualizes everything. Verified against the manual dense per-sample means."""
    pred, _, hrrr, _, t = _mk(b=2, seed=4)
    tgt_sim = torch.randn_like(pred)
    got = float(derived_ws_loss(pred, tgt_sim, hrrr, None, t, SPEC))
    per = [
        ((_speed(pred[i : i + 1], hrrr[i : i + 1], STA) - _speed(tgt_sim[i : i + 1], hrrr[i : i + 1], STA)) ** 2).mean()
        for i in (0, 1)
    ]
    g = t.pow(2.0)
    want = float((per[0] * g[0] + per[1] * g[1]) / g.sum())
    assert got == pytest.approx(want, rel=1e-5)


def test_gradient_flows_to_prediction():
    pred, tgt, hrrr, mask, t = _mk()
    pred.requires_grad_(True)
    derived_ws_loss(pred, tgt, hrrr, mask, t, SPEC).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and float(pred.grad.abs().sum()) > 0


# --------------------------------------------------------------------------- spec


def _model(vars_c=4, hrrr_c=4):
    return SimpleNamespace(
        input_configs={"xt": SimpleNamespace(size=[vars_c, 1, 32, 32]), "hrrr": SimpleNamespace(size=[hrrr_c, 1, 8, 8])}
    )


def _cfg(**kw):
    base = {"target_mode": "residual", "residual_mode": "nearest", "residual_stats_name": STA, "ws": {"weight": 0.3}}
    base.update(kw)
    return OmegaConf.create(base)


VARS4 = {"xt": ["t2m", "td", "u10", "v10"]}


def test_build_ws_spec_off_and_on():
    assert build_ws_spec(_cfg(ws={"weight": 0.0}), _model(), VARS4, ["xt"]) is None
    spec = build_ws_spec(_cfg(), _model(), VARS4, ["xt"])
    assert spec is not None and spec["uv"] == (2, 3) and not spec["sims_uv_ok"]
    spec = build_ws_spec(_cfg(), _model(), VARS4, ["xt"], sims_spec={"vars": ["u10", "v10"], "resid_name": SIM})
    assert spec is not None and spec["sims_uv_ok"]


def test_build_ws_spec_validation():
    with pytest.raises(ValueError, match="u10\\+v10"):
        build_ws_spec(_cfg(), _model(2), {"xt": ["t2m", "td"]}, ["xt"])
    with pytest.raises(ValueError, match="wind_speed"):
        build_ws_spec(_cfg(), _model(3), {"xt": ["u10", "v10", "wind_speed"]}, ["xt"])
    with pytest.raises(ValueError, match="residual target_mode"):
        build_ws_spec(_cfg(target_mode="absolute"), _model(), VARS4, ["xt"])
    with pytest.raises(ValueError, match="channels"):
        build_ws_spec(_cfg(), _model(4, hrrr_c=2), VARS4, ["xt"])  # bg lacks the uv channels
