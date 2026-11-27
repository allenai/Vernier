"""The upper-air child and its two consumers: the VEERING column (u80/v80) and the
PBLH-DRIVEN LID (blh).

Both are off by default and must stay byte-identical when off — the whole campaign's
A/B discipline depends on a new knob at 0 reproducing the old field exactly. Both also
fail LOUDLY when switched on without their data, because the alternative (silently
solving with a uniform column, or with the constant lid) would score as a null result
and be reported as "the physics does not help".
"""

from typing import Any

import pytest
import torch

from vernier.physics.prior import WindPriorConfig, compute_wind_prior

N, S = 3, 48
_BASE: dict[str, Any] = dict(projection="mesh", proj3d_alpha=0.5, proj3d_iters=80, proj3d_layers=8)


def _fields():
    u = torch.full((N, S, S), 6.0)
    v = torch.full((N, S, S), 2.0)
    ele = torch.linspace(0, 600, S).view(1, 1, S) * torch.ones(N, S, 1)
    z0 = torch.full((N, S, S), 0.1)
    d = torch.zeros(S, S)
    z0c = torch.full((N, S, S), 0.15)
    return u, v, ele, z0, d, z0c


def _run(cfg, **extra):
    u, v, ele, z0, d, z0c = _fields()
    return compute_wind_prior(u, v, ele, z0, d, z0c, hw=(S, S), dx=100.0, cfg=cfg, **extra)


# --------------------------------------------------------------- PBLH-driven lid


def test_blh_is_ignored_when_the_lid_is_off():
    """h0_blh_c=0 must not read blh at all — byte-identical to the constant lid."""
    a0, b0 = _run(WindPriorConfig(**_BASE, H0=1500.0))
    a1, b1 = _run(WindPriorConfig(**_BASE, H0=1500.0), blh=torch.full((N, S, S), 1000.0))
    assert torch.equal(a0, a1) and torch.equal(b0, b1)


def test_lid_reproduces_the_equivalent_constant():
    """c * blh landing on the same number as a fitted H0 must give the same field —
    the calibration only means something if the two parameterizations agree there."""
    a0, _ = _run(WindPriorConfig(**_BASE, H0=1500.0))
    a1, _ = _run(WindPriorConfig(**_BASE, h0_blh_c=1.5), blh=torch.full((N, S, S), 1000.0))
    assert torch.allclose(a0, a1, atol=1e-5)


def test_lid_varies_per_sample_and_clamps():
    """Different boundary layers in one batch give different lids; the clamps pin the
    tails to exactly the constant-lid solutions at the floor and ceiling."""
    blh = torch.stack([torch.full((S, S), 400.0), torch.full((S, S), 800.0), torch.full((S, S), 4000.0)])
    cfg = WindPriorConfig(**_BASE, h0_blh_c=1.5, h0_blh_min=1500.0, h0_blh_max=2000.0)
    a, _ = _run(cfg, blh=blh)
    assert torch.allclose(a[0], a[1], atol=1e-6)  # both raw lids (600, 1200) hit the floor
    u, v, ele, z0, d, z0c = _fields()
    for i, h0 in ((0, 1500.0), (2, 2000.0)):
        ref, _ = compute_wind_prior(
            u[:1],
            v[:1],
            ele[:1],
            z0[:1],
            d,
            z0c[:1],
            hw=(S, S),
            dx=100.0,
            cfg=WindPriorConfig(**_BASE, H0=h0),
        )
        assert torch.allclose(a[i], ref[0], atol=1e-5), i


def test_lid_without_blh_is_a_hard_error():
    with pytest.raises(ValueError, match="hrrr_upper"):
        _run(WindPriorConfig(**_BASE, h0_blh_c=1.5))


def test_lid_coefficient_takes_gradient():
    """It is a calibrated scalar (--fit-h0-blh), so the box must be differentiable."""
    c = torch.tensor(1.5, requires_grad=True)
    a, b = _run(
        WindPriorConfig(**_BASE, h0_blh_c=c, h0_blh_min=100.0, h0_blh_max=9000.0),
        blh=torch.full((N, S, S), 1000.0),
    )
    (a.square() + b.square()).mean().backward()
    assert c.grad is not None and torch.isfinite(c.grad).all() and float(c.grad.abs()) > 0


# ------------------------------------------------------------------ veering column


def test_upper_wind_ignored_without_veer():
    """u80/v80 present but veer=False must not change anything."""
    cfg = WindPriorConfig(**_BASE, H0=1500.0, mo_init=True)
    a0, b0 = _run(cfg)
    a1, b1 = _run(cfg, u_up=torch.full((N, S, S), 3.0), v_up=torch.full((N, S, S), 7.0))
    assert torch.equal(a0, a1) and torch.equal(b0, b1)


def test_veer_changes_the_field():
    """A strongly veered upper level must move the surface answer — otherwise the
    column is not actually being built from two levels."""
    up = dict(u_up=torch.full((N, S, S), 3.0), v_up=torch.full((N, S, S), 7.0))
    a0, _ = _run(WindPriorConfig(**_BASE, H0=1500.0, mo_init=True), **up)
    a1, _ = _run(WindPriorConfig(**_BASE, H0=1500.0, mo_init=True, veer=True), **up)
    assert not torch.allclose(a0, a1, atol=1e-4)


def test_veer_without_upper_wind_is_a_hard_error():
    with pytest.raises(ValueError, match="hrrr_upper"):
        _run(WindPriorConfig(**_BASE, H0=1500.0, mo_init=True, veer=True))


def test_veer_requires_mo_init():
    """The veer path lives inside the log-profile column; on a uniform column it would
    be a silent no-op, which is the failure mode that reads as 'shear does not help'."""
    with pytest.raises(ValueError, match="mo_init"):
        WindPriorConfig(**_BASE, H0=1500.0, veer=True)


def test_veer_dose_is_mo_blend():
    """mo_blend=0 collapses the whole profile deviation, veer included, back to uniform."""
    up = dict(u_up=torch.full((N, S, S), 3.0), v_up=torch.full((N, S, S), 7.0))
    a0, _ = _run(WindPriorConfig(**_BASE, H0=1500.0))  # no mo_init at all
    a1, _ = _run(WindPriorConfig(**_BASE, H0=1500.0, mo_init=True, veer=True, mo_blend=0.0), **up)
    assert torch.allclose(a0, a1, atol=1e-5)

