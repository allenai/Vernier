"""Robust (Huber) option on the STATION flow-matching loss (``phys.station_huber_delta``;
:func:`vernier.train.station_fm_loss`).

The station term is a MASKED MSE on the per-station FM VELOCITY error ``e = v̂ − u``. On the
straight path the ENDPOINT (prediction) error is ``ê = (1−t)·e``. The robust option applies a
VELOCITY-space Huber with a per-sample, t-scaled threshold ``δ_v(t) = δ / max(1−t, 1e-3)`` so
the cap triggers EXACTLY when ``|ê| = (1−t)|e|`` exceeds ``δ`` (z-units). Below the cap the term
is the plain velocity MSE ``e²`` (byte-identical); above it the gradient saturates.

Pure-tensor tests (no data store, CPU-fast):
  (a) δ=0.0 → BYTE-IDENTICAL to the pre-change masked MSE (the hard guarantee);
  (b) δ>0 → small error keeps the MSE gradient (quadratic regime unchanged); large error has a
      BOUNDED gradient (the capped tail);
  (c) t-scaling → the cap triggers at |ê|=(1−t)|e|≈δ (threshold scales as δ/(1−t)); t→1 is
      finite (eps clamp, no ÷0);
  (d) the station mask is respected (non-station cells contribute exactly 0);
  (e) the per-station R hook is a no-op when uniform/absent.
"""

from __future__ import annotations

import torch

from vernier.train import station_fm_loss


def _mse_ref(v_hat, u, mask, chan_w=None):
    """The EXACT pre-change station loss (frozen golden path): masked, count-pooled ``(v̂−u)²``."""
    se = (v_hat - u) ** 2
    if chan_w is not None:
        se = se * chan_w.view(1, -1, 1, 1, 1)
    m = mask.float()
    return (se * m).sum() / m.sum().clamp(min=1.0)


def _rand(shape=(2, 2, 1, 4, 4)):
    g = torch.Generator().manual_seed(0)
    v_hat = torch.randn(shape, generator=g, dtype=torch.float64)
    u = torch.randn(shape, generator=g, dtype=torch.float64)
    mask = (torch.rand(shape[:1] + (1,) + shape[2:], generator=g) > 0.5).to(torch.float64)
    t = torch.rand(shape[0], generator=g, dtype=torch.float64)
    return v_hat, u, mask, t


# --------------------------------------------------------------------------------------------
# (a) δ=0.0 — BYTE-IDENTICAL to the pre-change masked MSE (the hard guarantee).
# --------------------------------------------------------------------------------------------
def test_delta0_is_byte_identical_to_mse():
    v_hat, u, mask, t = _rand()
    ref = _mse_ref(v_hat, u, mask)
    # OFF path, with and without a t supplied — the Huber must be skipped entirely.
    assert torch.equal(station_fm_loss(v_hat, u, mask, huber_delta=0.0), ref)
    assert torch.equal(station_fm_loss(v_hat, u, mask, t=t, huber_delta=0.0), ref)
    # default (no huber_delta kwarg at all) is also OFF.
    assert torch.equal(station_fm_loss(v_hat, u, mask), ref)


def test_delta0_byte_identical_with_chan_w():
    v_hat, u, mask, t = _rand()
    chan_w = torch.tensor([0.7, 1.3], dtype=torch.float64)
    ref = _mse_ref(v_hat, u, mask, chan_w=chan_w)
    got = station_fm_loss(v_hat, u, mask, chan_w, t=t, huber_delta=0.0)
    assert torch.equal(got, ref)


# --------------------------------------------------------------------------------------------
# (b) δ>0 — gradient bounded for large errors; unchanged (== MSE) for small errors.
# --------------------------------------------------------------------------------------------
def _single_cell(err, t_val, dtype=torch.float64):
    """One station cell (mask=1) with velocity error ``err`` at flow time ``t_val``; returns the
    leaf ``v_hat`` (u=0, so v̂ == e) and a mask so the masked-mean has exactly one valid cell."""
    v_hat = torch.zeros(1, 1, 1, 1, 1, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        v_hat[:] = err
    u = torch.zeros(1, 1, 1, 1, 1, dtype=dtype)
    mask = torch.ones(1, 1, 1, 1, 1, dtype=dtype)
    t = torch.tensor([t_val], dtype=dtype)
    return v_hat, u, mask, t


def test_small_error_matches_mse_gradient():
    # |e| well below δ_v ⇒ the quadratic (MSE) regime is UNCHANGED: value e² and gradient 2e.
    delta, t_val, err = 1.0, 0.0, 0.1  # δ_v = δ/(1−t) = 1.0, err=0.1 ≪ δ_v
    v_hat, u, mask, t = _single_cell(err, t_val)
    loss = station_fm_loss(v_hat, u, mask, t=t, huber_delta=delta)
    loss.backward()
    assert torch.allclose(loss.detach(), torch.tensor(err**2, dtype=torch.float64))
    assert torch.allclose(v_hat.grad, torch.tensor(2.0 * err, dtype=torch.float64).view(1, 1, 1, 1, 1))

    # Same cell through the OFF/MSE path ⇒ identical gradient (quadratic regime is bit-unchanged).
    v2, u2, m2, t2 = _single_cell(err, t_val)
    station_fm_loss(v2, u2, m2, t=t2, huber_delta=0.0).backward()
    assert torch.equal(v_hat.grad, v2.grad)


def test_large_error_gradient_is_bounded():
    delta, t_val = 1.0, 0.0  # δ_v = 1.0 ⇒ tail gradient saturates at 2·δ_v = 2.0
    delta_v = delta / (1.0 - t_val)
    grads = []
    for err in (5.0, 50.0, 500.0):  # all ≫ δ_v ⇒ deep in the capped tail
        v_hat, u, mask, t = _single_cell(err, t_val)
        station_fm_loss(v_hat, u, mask, t=t, huber_delta=delta).backward()
        grads.append(float(v_hat.grad.reshape(()).item()))
    # Gradient is CONSTANT across error magnitudes (does not grow with |e|) and equals 2·δ_v.
    for gval in grads:
        assert abs(gval - 2.0 * delta_v) < 1e-9
    # ... and far below the un-capped MSE gradient 2·|e| it would otherwise be.
    assert all(abs(gval) < 2.0 * 5.0 for gval in grads)


def test_huber_value_continuous_at_knee():
    # At |e| = δ_v the quadratic and linear branches agree in value (δ_v²) — no discontinuity.
    delta, t_val = 2.0, 0.5
    delta_v = delta / (1.0 - t_val)
    vb, ub, mb, tb = _single_cell(delta_v - 1e-4, t_val)
    below = station_fm_loss(vb, ub, mb, t=tb, huber_delta=delta)
    va, ua, ma, ta = _single_cell(delta_v, t_val)
    at = station_fm_loss(va, ua, ma, t=ta, huber_delta=delta)
    assert torch.allclose(at.detach(), torch.tensor(delta_v**2, dtype=torch.float64))
    assert abs(float(below.detach()) - float(at.detach())) < 1e-3


# --------------------------------------------------------------------------------------------
# (c) t-scaling — cap triggers at |ê|=(1−t)|e|≈δ; threshold scales as δ/(1−t); t→1 finite.
# --------------------------------------------------------------------------------------------
def test_cap_triggers_at_endpoint_delta():
    delta = 1.0
    for t_val in (0.0, 0.5, 0.8):
        delta_v = delta / (1.0 - t_val)
        # endpoint error ê = (1−t)·e. Just INSIDE the cap (|ê| < δ) ⇒ pure quadratic (grad 2e).
        err_in = 0.99 * delta_v  # (1−t)·err_in = 0.99·δ < δ
        v_hat, u, mask, t = _single_cell(err_in, t_val)
        station_fm_loss(v_hat, u, mask, t=t, huber_delta=delta).backward()
        assert torch.allclose(v_hat.grad.reshape(()), torch.tensor(2.0 * err_in, dtype=torch.float64))

        # Just OUTSIDE the cap (|ê| > δ) ⇒ saturated tail gradient 2·δ_v (< the MSE grad 2·err).
        err_out = 1.5 * delta_v  # (1−t)·err_out = 1.5·δ > δ
        v2, u2, m2, t2 = _single_cell(err_out, t_val)
        station_fm_loss(v2, u2, m2, t=t2, huber_delta=delta).backward()
        assert torch.allclose(v2.grad.reshape(()), torch.tensor(2.0 * delta_v, dtype=torch.float64))
        assert float(v2.grad.reshape(())) < 2.0 * err_out  # strictly capped below the MSE gradient


def test_threshold_scales_with_one_minus_t():
    # The SAME velocity error is quadratic at low t (large δ_v) but capped at high t (small δ_v):
    # a fixed |e| crosses the endpoint cap as t grows because ê=(1−t)e... no — δ_v=δ/(1−t) GROWS
    # with t, so a fixed endpoint error |ê| stays at the SAME regime. Verify δ_v scaling directly:
    delta, err = 1.0, 3.0
    # t=0 ⇒ δ_v=1.0 ⇒ err=3 is capped (grad 2·1=2). t so that δ_v=4 (>err) ⇒ quadratic (grad 2·3=6).
    v_lo, u_lo, m_lo, t_lo = _single_cell(err, 0.0)
    station_fm_loss(v_lo, u_lo, m_lo, t=t_lo, huber_delta=delta).backward()
    assert torch.allclose(v_lo.grad.reshape(()), torch.tensor(2.0, dtype=torch.float64))  # capped at 2·δ_v=2

    t_hi = 0.75  # δ_v = 1/(1−0.75) = 4.0 > err=3 ⇒ quadratic
    v_hi, u_hi, m_hi, t_hi_t = _single_cell(err, t_hi)
    station_fm_loss(v_hi, u_hi, m_hi, t=t_hi_t, huber_delta=delta).backward()
    assert torch.allclose(v_hi.grad.reshape(()), torch.tensor(2.0 * err, dtype=torch.float64))  # 2e=6


def test_t_to_one_no_divide_by_zero():
    delta = 1.0
    v_hat, u, mask, t = _single_cell(2.0, 1.0)  # t == 1 ⇒ 1−t == 0 ⇒ eps clamp (δ_v = δ/1e-3)
    loss = station_fm_loss(v_hat, u, mask, t=t, huber_delta=delta)
    loss.backward()
    assert torch.isfinite(loss).all()
    assert torch.isfinite(v_hat.grad).all()
    # δ_v = 1000 ≫ err=2 ⇒ quadratic: loss e²=4, grad 2e=4.
    assert torch.allclose(loss.detach(), torch.tensor(4.0, dtype=torch.float64))
    assert torch.allclose(v_hat.grad.reshape(()), torch.tensor(4.0, dtype=torch.float64))


# --------------------------------------------------------------------------------------------
# (d) mask — non-station cells contribute exactly 0 (value and gradient).
# --------------------------------------------------------------------------------------------
def test_mask_respected():
    delta = 0.5
    v_hat = torch.zeros(1, 1, 1, 1, 2, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        v_hat[0, 0, 0, 0, 0] = 0.3  # station cell (kept)
        v_hat[0, 0, 0, 0, 1] = 1e6  # masked-out cell with a huge error
    u = torch.zeros(1, 1, 1, 1, 2, dtype=torch.float64)
    mask = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 1, 1, 1, 2)
    t = torch.tensor([0.0], dtype=torch.float64)
    loss = station_fm_loss(v_hat, u, mask, t=t, huber_delta=delta)
    loss.backward()
    # The huge masked cell must not leak into the value (grad 2e in the kept quadratic regime).
    assert torch.allclose(loss.detach(), torch.tensor(0.3**2, dtype=torch.float64))
    assert v_hat.grad is not None
    assert float(v_hat.grad[0, 0, 0, 0, 1].item()) == 0.0
    assert torch.allclose(v_hat.grad[0, 0, 0, 0, 0], torch.tensor(2.0 * 0.3, dtype=torch.float64))


# --------------------------------------------------------------------------------------------
# (e) per-station R hook — uniform / absent is a no-op.
# --------------------------------------------------------------------------------------------
def test_r_weight_uniform_is_noop():
    v_hat, u, mask, t = _rand()
    base = station_fm_loss(v_hat, u, mask, t=t, huber_delta=0.7)
    ones = station_fm_loss(v_hat, u, mask, t=t, huber_delta=0.7, r_weight=torch.ones(1, dtype=torch.float64))
    assert torch.equal(base, ones)
