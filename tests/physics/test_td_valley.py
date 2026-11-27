"""Valley moisture (td_valley_k) and the detached td cap (td_cap_grad) in the thermo prior (2026-10-20)."""

from __future__ import annotations

import math

import torch

from vernier.physics.thermo import ThermoPriorConfig, compute_thermo_prior


def _run(cfg, dh):
    t = torch.full_like(dh, 290.0)
    td = torch.full_like(dh, 280.0)
    return compute_thermo_prior(t, td, torch.zeros_like(dh), tuple(dh.shape[-2:]), 100.0, cfg, dh=dh)


def test_valley_moisture_saturates_and_is_valley_only():
    dh = torch.tensor([[[[-1000.0, -150.0, -30.0, 0.0, 200.0]]]])
    base = ThermoPriorConfig(gamma_t=0.0, gamma_td=0.0, gamma_td_up=0.0)
    _, td0 = _run(ThermoPriorConfig(gamma_t=0.0, gamma_td=1e-6, gamma_td_up=0.0), dh)
    _, td1 = _run(ThermoPriorConfig(gamma_t=0.0, gamma_td=1e-6, gamma_td_up=0.0, td_valley_k=1.5), dh)
    d = (td1 - td0)[0, 0, 0]
    assert abs(float(d[0]) - 1.5) < 1e-3  # deep valley: saturated at k
    assert abs(float(d[1]) - 1.5 * math.tanh(1.0)) < 1e-3
    assert float(d[3]) == 0.0 and float(d[4]) == 0.0  # flat and ridges untouched
    assert base.td_valley_k == 0.0 and base.td_cap_grad is True  # off by default


def test_detached_cap_keeps_the_forward_and_blocks_t2m_gradients():
    dh = torch.tensor([[[[-300.0, -100.0, 50.0]]]])
    g = torch.tensor(0.006, requires_grad=True)
    t = torch.full_like(dh, 285.0)
    td = torch.full_like(dh, 285.0)  # saturated: the cap binds on the ridge pixel
    outs = []
    for grad in (True, False):
        cfg = ThermoPriorConfig(gamma_t=g, gamma_td=0.004, td_cap_grad=grad)
        tt, tdd = compute_thermo_prior(t, td, torch.zeros_like(dh), (1, 3), 100.0, cfg, dh=dh)
        assert tdd is not None
        outs.append(tdd.detach())
        g.grad = None
        if grad:
            tdd.sum().backward()
            assert g.grad is not None and float(g.grad.abs()) > 0  # the cap ties td to the t2m constant
        else:
            assert not tdd.requires_grad  # td carries no path back to gamma_t
    torch.testing.assert_close(outs[0], outs[1])
