"""The differentiable station-pair losses (pair corr / log-S amplitude ratio).

Applied by ``phys_head_losses`` to the DELIVERED physical wind, pooled over the full batch and
DDP ranks before any nonlinear reduction. Pinned: exact-prediction zeros, the pattern/amplitude
separation of the two losses, grad-connected empty cases, strict within-(sample, time) pairing,
shard-sum == concatenation, two-rank DDP parity, and the zero-weight fast path.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from vernier.metrics import (
    dist_pool_pair_stats,
    pair_struct_losses,
    pair_struct_losses_from_stats,
    pair_struct_stats,
    station_pair_increments,
)

BANDS = [(500.0, 1000.0), (1000.0, 2000.0)]
RES = 500.0  # m/px -> horizontally adjacent stations pair in band 0, 2-3 px apart in band 1


def _scene(b=2, hw=16, n_stn=6, seed=0):
    """Random obs + a station mask with in-band pairs in every sample (t=0 only)."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(b, 2, 1, hw, hw, generator=g) * 2.0
    mask = torch.zeros(b, 2, 1, hw, hw, dtype=torch.bool)
    for bi in range(b):
        for si in range(n_stn):
            mask[bi, :, 0, 2 + 2 * (si // 3), 2 + si % 3] = True  # 1-2 px spacings
    return obs, mask


def _losses(pred, obs, mask, **kw):
    kw = {"res_m": RES, "bands": BANDS, **kw}
    return pair_struct_losses(pred, obs, mask, [0, 1], **kw)


def test_exact_prediction_all_losses_zero():
    obs, mask = _scene()
    corr, logs, diag = _losses(obs.clone().requires_grad_(True), obs, mask)
    assert float(logs) == pytest.approx(0.0, abs=1e-10)
    assert float(corr) == pytest.approx(0.0, abs=1e-5)
    assert any(k.startswith("pairs@") and v > 0 for k, v in diag.items())


def test_scaled_prediction_corr_zero_but_logs_fires():
    obs, mask = _scene()
    corr, logs, _ = _losses((0.1 * obs).requires_grad_(True), obs, mask)
    assert float(corr) == pytest.approx(0.0, abs=1e-4)  # perfectly correlated
    assert float(logs) == pytest.approx((torch.log(torch.tensor(0.01)) ** 2).item(), rel=1e-3)


def test_wrong_sign_logs_zero_but_corr_fires():
    obs, mask = _scene()
    corr, logs, _ = _losses((-obs).requires_grad_(True), obs, mask)
    assert float(logs) == pytest.approx(0.0, abs=1e-10)  # identical energy
    assert float(corr) == pytest.approx(2.0, abs=1e-4)  # r = -1 per channel/band


def test_no_pairs_is_a_finite_grad_connected_zero():
    obs, mask = _scene()
    pred = obs.clone().requires_grad_(True)
    corr, logs, diag = _losses(pred, obs, torch.zeros_like(mask))
    total = corr + logs
    assert float(total) == 0.0 and torch.isfinite(total)
    total.backward()  # grad-connected: backward must not raise
    assert pred.grad is not None and float(pred.grad.abs().sum()) == 0.0
    assert all(v == 0.0 for k, v in diag.items() if k.startswith("pairs@"))


def test_pairs_never_cross_samples_or_times():
    hw = 16
    obs = torch.randn(2, 2, 2, hw, hw)
    # one station per (sample, time) at the SAME pixel -> cross-sample/time would pair
    mask = torch.zeros(2, 2, 2, hw, hw, dtype=torch.bool)
    mask[:, :, :, 4, 4] = True
    incs = station_pair_increments(obs, obs, mask, [0, 1], res_m=RES, bands=BANDS)
    assert all(dp.shape[0] == 0 for dp, _do in incs)
    # positive control: a second station in ONE (sample, time) block pairs exactly once
    mask[0, :, 0, 4, 5] = True
    incs = station_pair_increments(obs, obs, mask, [0, 1], res_m=RES, bands=BANDS)
    assert incs[0][0].shape[0] == 1 and incs[1][0].shape[0] == 0


def test_shard_stats_sum_matches_concatenation_values_and_grads():
    obs, mask = _scene(b=4, seed=3)
    noise = torch.randn(obs.shape, generator=torch.Generator().manual_seed(7))
    pred_full = (obs * 0.7 + 0.1 * noise).requires_grad_(True)

    def total_from(stats):
        corr, logs, _ = pair_struct_losses_from_stats(stats)
        return corr + logs

    kw: dict = dict(res_m=RES, bands=BANDS)
    l_full = total_from(pair_struct_stats(pred_full, obs, mask, [0, 1], **kw))
    (g_full,) = torch.autograd.grad(l_full, pred_full, retain_graph=False)

    pred2 = pred_full.detach().clone().requires_grad_(True)
    stats = pair_struct_stats(pred2[:2], obs[:2], mask[:2], [0, 1], **kw) + pair_struct_stats(
        pred2[2:], obs[2:], mask[2:], [0, 1], **kw
    )
    l_sharded = total_from(stats)
    (g_sharded,) = torch.autograd.grad(l_sharded, pred2)
    assert float(l_sharded) == pytest.approx(float(l_full), rel=1e-5)
    # shard sums accumulate in a different order -> fp32 differences up to ~1e-6
    assert torch.allclose(g_sharded, g_full, atol=1e-6, rtol=1e-5)


def _ddp_worker(rank: int, world: int, init: str, tmpdir: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    try:
        obs, mask = _scene(b=4, seed=3)
        base = obs * 0.7 + 0.1 * torch.randn(obs.shape, generator=torch.Generator().manual_seed(9))
        sl = slice(rank * 2, rank * 2 + 2)
        pred = base[sl].clone().requires_grad_(True)
        corr, logs, _ = pair_struct_losses(pred, obs[sl], mask[sl], [0, 1], res_m=RES, bands=BANDS)
        total = corr + logs
        (g,) = torch.autograd.grad(total, pred)
        torch.save({"loss": float(total), "grad": g}, os.path.join(tmpdir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_two_rank_ddp_matches_single_process_reference():
    """The autograd-aware all_reduce: two-rank pooled scalar AND per-shard gradients must
    equal the single-process concatenated batch."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    obs, mask = _scene(b=4, seed=3)
    base = obs * 0.7 + 0.1 * torch.randn(obs.shape, generator=torch.Generator().manual_seed(9))
    pred = base.clone().requires_grad_(True)
    corr, logs, _ = pair_struct_losses(pred, obs, mask, [0, 1], res_m=RES, bands=BANDS)
    (g_ref,) = torch.autograd.grad(corr + logs, pred)
    ref_loss = float(corr + logs)

    with tempfile.TemporaryDirectory() as td:
        init = f"file://{td}/store"
        mp.spawn(_ddp_worker, args=(2, init, td), nprocs=2, join=True)
        for rank in range(2):
            got = torch.load(os.path.join(td, f"rank{rank}.pt"), weights_only=False)
            assert got["loss"] == pytest.approx(ref_loss, rel=1e-5)
            assert torch.allclose(got["grad"], g_ref[rank * 2 : rank * 2 + 2], atol=1e-6, rtol=1e-5)


def test_zero_weights_reproduce_current_loss_with_no_pair_computation(monkeypatch):
    """pair_corr_weight / log_s_weight 0: phys_head_losses returns the exact station loss and
    never touches the pair machinery (monkeypatched to explode)."""
    import vernier.metrics as metrics
    from vernier.phys_head import phys_head_losses

    def _boom(*a, **k):  # pragma: no cover — must never run
        raise AssertionError("pair machinery invoked at zero weight")

    monkeypatch.setattr(metrics, "pair_struct_stats", _boom)
    monkeypatch.setattr(metrics, "pair_struct_losses", _boom)
    spec = {"base_w": 0.0, "struct_fc_w": 0.0, "pair_corr_w": 0.0, "log_s_w": 0.0}
    final = torch.tensor(0.37, requires_grad=True)
    loss, parts = phys_head_losses({}, final, None, None, spec, None, var_diag=False)
    assert loss is final and set(parts) == {"final"}


def _head_scene(seed=0, n_pred=4, uv=(2, 3)):
    """A delivered field = mean + network correction (grad), a 4-channel residual target with
    the wind at ``uv``, and a station mask with in-band pairs."""
    from tests.physics.test_wind_head import _head

    head = _head("mass")
    g = torch.Generator().manual_seed(seed)
    b, t, hw = 3, 1, 16
    u_bg, v_bg = (torch.randn(b, t, hw, hw, generator=g) for _ in range(2))
    u_obs, v_obs = (torch.randn(b, t, hw, hw, generator=g) * 2.0 for _ in range(2))
    u_mean, v_mean = (torch.randn(b, t, hw, hw, generator=g) for _ in range(2))
    delta = torch.zeros(b, 2, t, hw, hw, requires_grad=True)
    u_f, v_f = u_mean + delta[:, 0], v_mean + delta[:, 1]
    target = torch.zeros(b, n_pred, t, hw, hw)
    target[:, list(uv)] = head.encode(u_obs, v_obs, u_bg, v_bg)
    mask = torch.zeros(b, n_pred, t, hw, hw, dtype=torch.bool)
    for bi in range(b):
        for si in range(9):
            mask[bi, :, 0, 2 + 2 * (si // 3), 2 + 2 * (si % 3)] = True
    final_z = torch.zeros(b, n_pred, t, hw, hw)
    final_z = final_z.index_put(
        (torch.arange(b)[:, None], torch.tensor(list(uv))[None]), head.encode(u_f, v_f, u_bg, v_bg)
    )
    out = {"u_final": (u_f, v_f), "u_bg": (u_bg, v_bg), "delta": delta, "final_z": final_z}
    spec = {
        "head": head,
        "uv_idx": uv,
        "n_pred": n_pred,
        "res_m": RES,
        "struct_bands": BANDS,
        "base_w": 0.0,
        "struct_fc_w": 0.0,
        "pair_corr_w": 0.5,
        "pair_min_pairs": 2,
        "pred_vars": ["t2m", "td", "u10", "v10"],
    }
    return out, target, mask, spec, (u_obs, v_obs)


def test_pair_corr_term_adds_to_the_loss_and_reaches_the_correction():
    from vernier.metrics import masked_mae
    from vernier.phys_head import phys_head_losses

    out, target, mask, spec, _ = _head_scene()
    final = masked_mae(out["final_z"], target, mask)
    loss, parts = phys_head_losses(out, final, target, mask, spec, masked_mae, var_diag=True)
    assert float(loss) == pytest.approx(float(final) + 0.5 * float(parts["pair_corr"]), rel=1e-6)
    assert 0.0 < float(parts["pair_corr"]) < 2.0
    (g,) = torch.autograd.grad(parts["pair_corr"], out["delta"], retain_graph=True)
    assert float(g.abs().sum()) > 0  # the network's correction is pushed by the pair term
    bd = parts["band_diag"]
    assert any(k.startswith("pair/corr/u10@") for k in bd)


def test_pair_corr_is_zero_when_the_delivered_wind_matches_observations():
    """Observed wind reconstructed from the 4-channel target at uv_idx (not channels 0/1)."""
    from vernier.phys_head import _pair_losses

    out, target, mask, spec, (u_obs, v_obs) = _head_scene(uv=(2, 3))
    out["u_final"] = (u_obs.clone(), v_obs.clone())
    corr, logs, _ = _pair_losses(out, target, mask, spec)
    assert float(corr) == pytest.approx(0.0, abs=1e-5)
    assert float(logs) == pytest.approx(0.0, abs=1e-6)


def test_log_s_term_adds_to_the_loss_and_pushes_amplitude_up_when_smooth():
    """A delivered field at half the observed station-pair amplitude: log-S fires, is added with its
    weight, and its gradient on the correction points toward larger increments (descent raises S)."""
    from vernier.metrics import masked_mae
    from vernier.phys_head import phys_head_losses

    out, target, mask, spec, (u_obs, v_obs) = _head_scene()
    delta = torch.zeros_like(out["delta"]).requires_grad_(True)
    u_f, v_f = 0.5 * u_obs + delta[:, 0], 0.5 * v_obs + delta[:, 1]
    u_b, v_b = out["u_bg"]
    final_z = out["final_z"].clone()
    final_z[:, 2:4] = spec["head"].encode(u_f, v_f, u_b, v_b)  # the station loss sees the same correction
    out.update({"u_final": (u_f, v_f), "delta": delta, "final_z": final_z})
    spec.update({"pair_corr_w": 0.0, "log_s_w": 0.2})
    final = masked_mae(out["final_z"], target, mask)
    loss, parts = phys_head_losses(out, final, target, mask, spec, masked_mae, var_diag=True)
    expect = float(torch.log(torch.tensor(0.25)) ** 2)  # S ratio 0.25 -> [log 0.25]^2
    assert float(parts["log_s"]) == pytest.approx(expect, rel=1e-3)
    assert float(loss) == pytest.approx(float(final) + 0.2 * float(parts["log_s"]), rel=1e-5)
    (g,) = torch.autograd.grad(parts["log_s"], delta)
    # one small descent step on the correction raises the station-pair variance
    stats_before = parts["band_diag"]
    assert any(k.startswith("pair/sratio/u10@") and v == pytest.approx(0.25, rel=1e-3) for k, v in stats_before.items())
    _, logs2, _ = pair_struct_losses(
        torch.stack([u_f - 0.05 * g[:, 0], v_f - 0.05 * g[:, 1]], 1).detach(),
        torch.stack([u_obs, v_obs], 1),
        mask[:, 2:4],
        [0, 1],
        res_m=RES,
        bands=BANDS,
        min_pairs=2,
    )
    assert float(logs2) < float(parts["log_s"])


def test_min_pairs_drops_thin_bands():
    obs, mask = _scene()
    pred = (obs + 0.5 * torch.randn_like(obs)).requires_grad_(True)
    stats = pair_struct_stats(pred, obs, mask, [0, 1], res_m=RES, bands=BANDS)
    c_all, _, d_all = pair_struct_losses_from_stats(stats, min_pairs=2)
    c_none, _, d_none = pair_struct_losses_from_stats(stats, min_pairs=10_000)
    assert any(k.startswith("corr/") for k in d_all) and not any(k.startswith("corr/") for k in d_none)
    assert float(c_none) == 0.0 and c_none.requires_grad  # grad-connected zero, never detached


def test_obs_reconstruction_is_encode_inverse():
    """The loss's observed-wind reconstruction (decode(target) + background) must invert
    the head's OWN encode — i.e. match the residual-target representation every consumer
    (validator de-residualization included) is built on."""
    from tests.physics.test_wind_head import _head

    head = _head("mass")
    g = torch.Generator().manual_seed(1)
    u = torch.randn(2, 1, 12, 12, generator=g)
    v = torch.randn(2, 1, 12, 12, generator=g)
    u_bg = torch.randn(2, 1, 12, 12, generator=g)
    v_bg = torch.randn(2, 1, 12, 12, generator=g)
    target = head.encode(u, v, u_bg, v_bg)  # the station-residual z target
    recon = head.decode(target) + torch.stack([u_bg, v_bg], dim=1)
    assert torch.allclose(recon[:, 0], u, atol=1e-6) and torch.allclose(recon[:, 1], v, atol=1e-6)


def test_dist_pool_is_identity_outside_ddp():
    x = torch.randn(2, 12, requires_grad=True)
    assert dist_pool_pair_stats(x) is x
