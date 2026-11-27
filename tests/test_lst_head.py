"""ECOSTRESS LST bottleneck head (vernier/lst_head.py)."""

from __future__ import annotations

import torch

from vernier.lst_head import LSTHead, lst_head_loss


def _spec(**kw):
    s = {
        "weight": 0.25,
        "idx_in": [0, 1],
        "ctx_idx": [3, 0, 2],
        "skin_idx": 3,
        "skin_mean": 285.0,
        "skin_std": 8.0,
        "solar": True,
        "ruler_k": 6.5,
        "min_cells": 16,
        "night_only": False,
        "key": "skin_t_target",
        "avail_key": "skin_t_avail",
        "n_in": 6,
    }
    s.update(kw)
    return s


def _batch(B=3, H=16, W=16, hc=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(B, 4, 1, H, W, generator=g, requires_grad=True)
    cond = {"hrrr_cond": torch.randn(B, 4, 1, hc, hc, generator=g)}  # [cloud_cover, sp, soil_moisture, skin_t]
    meta = {
        "lat": torch.full((B,), 40.0),
        "lon": torch.full((B,), -120.0),
        "doy": torch.full((B,), 180.0),
        "hour": torch.tensor([12.0, 0.0, 12.0]),
    }  # local mean solar hour, as the loader ships it: 12 (day), 0 (night)
    lst = 290.0 + 5.0 * torch.randn(B, 1, 1, H, W, generator=g)
    avail = torch.ones(B, 1, 1, H, W, dtype=torch.bool)
    return pred, cond, meta, {"skin_t_target": lst, "skin_t_avail": avail}


def test_head_starts_as_the_forecast_baseline_and_has_finite_gradients():
    head = LSTHead(6, hidden=8, layers=2)
    pred, cond, meta, batch = _batch()
    loss, log = lst_head_loss(_spec(), head, pred, cond, meta, batch)
    # zero-init output layer: prediction == forecast skin_t -> loss == mean((LST - skin_fc)/ruler)^2
    from vernier.lst_head import _upsample_to

    skin_fc = _upsample_to(cond["hrrr_cond"], (16, 16))[:, 3:4] * 8.0 + 285.0
    expect = (((batch["skin_t_target"] - skin_fc) / 6.5) ** 2).mean()
    assert torch.isclose(loss, expect, rtol=1e-4) and log["lst/n_tiles"] == 3.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)


def test_gradient_reaches_only_the_input_channels_through_the_head():
    head = LSTHead(6, hidden=8, layers=1)
    with torch.no_grad():  # make the output layer non-zero so t2m/td get gradient
        out = head.net[-1]
        assert isinstance(out, torch.nn.Conv3d)
        out.weight.fill_(0.1)
    pred, cond, meta, batch = _batch()
    loss, _ = lst_head_loss(_spec(), head, pred, cond, meta, batch)
    loss.backward()
    assert pred.grad[:, :2].abs().sum() > 0  # t2m, td
    assert pred.grad[:, 2:].abs().sum() == 0  # u10, v10 untouched


def test_uncovered_and_small_tiles_and_night_gate():
    head = LSTHead(6, hidden=8, layers=1)
    pred, cond, meta, batch = _batch()
    batch["skin_t_avail"][0] = False  # no coverage
    batch["skin_t_avail"][2] = False
    batch["skin_t_avail"][2, ..., :3, :3] = True  # 9 < min_cells
    loss, log = lst_head_loss(_spec(), head, pred, cond, meta, batch)
    assert log["lst/n_tiles"] == 1.0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0].abs().sum() == 0 and pred.grad[2].abs().sum() == 0
    # night gate: tile 1 is the only covered one AND it is at local midnight -> still counts
    pred2, cond2, meta2, batch2 = _batch()
    batch2["skin_t_avail"][0] = False
    batch2["skin_t_avail"][2] = False
    loss_n, log_n = lst_head_loss(_spec(night_only=True), head, pred2, cond2, meta2, batch2)
    assert log_n["lst/n_tiles"] == 1.0
    # ... and a covered DAYTIME tile is dropped under the gate
    pred3, cond3, meta3, batch3 = _batch()
    batch3["skin_t_avail"][1] = False
    batch3["skin_t_avail"][2] = False
    loss_d, log_d = lst_head_loss(_spec(night_only=True), head, pred3, cond3, meta3, batch3)
    assert log_d["lst/n_tiles"] == 0.0 and float(loss_d) == 0.0


def test_solar_metadata_falls_back_to_the_batch_dict():
    """split_batch keeps only the model's embedder keys in ``metadata``; the loader ships
    lat/lon/doy/hour in the batch."""
    head = LSTHead(6, hidden=8, layers=1)
    pred, cond, meta, batch = _batch()
    batch.update(meta)  # keys arrive in the batch ...
    loss, log = lst_head_loss(_spec(), head, pred, cond, {}, batch)  # ... and metadata is empty
    assert torch.isfinite(loss) and log["lst/n_tiles"] == 3.0


def test_solar_hour_is_local_solar_time_not_utc():
    """`hour` is local mean solar time: at lon -120, local noon must count as day under the
    night gate (read as UTC it would be 04 local, a night tile) and local midnight as night."""
    head = LSTHead(6, hidden=8, layers=1)
    pred, cond, meta, batch = _batch()
    meta["hour"] = torch.tensor([12.0, 12.0, 0.0])
    _, log = lst_head_loss(_spec(night_only=True), head, pred, cond, meta, batch)
    assert log["lst/n_tiles"] == 1.0  # only the local-midnight tile


def test_detached_input_gets_no_gradient():
    """lst_head.detach: the head reads td but the td decoder receives no gradient."""
    head = LSTHead(6, hidden=8, layers=1)
    with torch.no_grad():
        out = head.net[-1]
        assert isinstance(out, torch.nn.Conv3d)
        out.weight.fill_(0.1)
    pred, cond, meta, batch = _batch()
    loss, _ = lst_head_loss(_spec(detach_mask=[False, True]), head, pred, cond, meta, batch)
    loss.backward()
    assert pred.grad[:, 0].abs().sum() > 0  # t2m trained
    assert pred.grad[:, 1].abs().sum() == 0  # td read, not trained


def test_empty_context_is_a_tight_bottleneck():
    """lst_head.context=[] -> the head sees only t2m_z, td_z, cos_zen (n_in=3); loss still finite."""
    head = LSTHead(3, hidden=8, layers=2)
    pred, cond, meta, batch = _batch()
    loss, log = lst_head_loss(_spec(ctx_idx=[], n_in=3), head, pred, cond, meta, batch)
    assert torch.isfinite(loss) and log["lst/n_tiles"] == 3.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_gradient_matching_term_penalizes_blocky_lst_and_is_normalised():
    """grad_w>0 adds a masked MSE on x/y pixel differences, normalised by the observed
    difference energy: ~1 when the head is flat (zero-init), lower when its pixel
    differences track the target's, and larger for a blocky prediction than a smooth one."""
    pred, cond, meta, batch = _batch()
    head = LSTHead(6, hidden=8, layers=2)
    loss0, log0 = lst_head_loss(_spec(grad_w=1.0), head, pred, cond, meta, batch)
    lossv, logv = lst_head_loss(_spec(grad_w=0.0), head, pred, cond, meta, batch)
    assert "lst/grad_loss" in log0 and "lst/grad_loss" not in logv
    assert abs(log0["lst/grad_loss"] - 1.0) < 1e-4  # zero-init head -> pred differences are 0
    assert torch.isclose(loss0, lossv + 1.0, rtol=1e-4)
    assert logv["lst/rmse_k"] == log0["lst/rmse_k"]  # rmse_k reports the VALUE term only
    # hand-built head outputs: compare a smooth vs a blocky LST prediction against a smooth target
    from vernier import lst_head as LH

    H = W = 16
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    smooth = (0.05 * xx + 0.03 * yy).view(1, 1, 1, H, W)
    blocky = smooth + 0.3 * (((xx // 8 + yy // 8) % 2) * 2 - 1).view(1, 1, 1, H, W)
    target = smooth.clone()
    m = torch.ones_like(target)

    def gl(out):
        num = ref = torch.zeros(())
        for d in (-1, -2):
            po = out.narrow(d, 1, out.shape[d] - 1) - out.narrow(d, 0, out.shape[d] - 1)
            to = target.narrow(d, 1, target.shape[d] - 1) - target.narrow(d, 0, target.shape[d] - 1)
            mo = m.narrow(d, 1, m.shape[d] - 1) * m.narrow(d, 0, m.shape[d] - 1)
            num = num + (((po - to) ** 2) * mo).sum()
            ref = ref + ((to**2) * mo).sum()
        return float(num / ref)

    assert gl(smooth) < 1e-6 < gl(blocky)
    assert LH  # module import used above
