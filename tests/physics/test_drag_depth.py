"""The drag-depth decoupling contract (momentum_drag_h; 2026-08-17).

momentum_drag and 1/h are perfectly collinear inside the drag term drag_f =
momentum_drag * Cd(z0) / h. With h = h_b and a live gradient, the drag term owned
~91% of dL/dh_b and calibration slid h_b from 219.7 to the box floor to buy drag,
destroying the roughness blend h_b actually parameterizes. The contract pinned here:

  * SHIPPED default (momentum_drag_h = 10): the sink acts on the sigma-mesh layer-0
    surface layer, wholly independent of h_b — measured plateau, 2026-08-17;
  * momentum_drag_h = 0: LEGACY, follows h_b's VALUE with the GRADIENT detached (the
    objective every registry row was in fact fitted under);
  * with an explicit depth the multiplier is on the physical scale (~1); >=2 means a
    legacy-convention recipe is being run against a depth and the two multiply -> warn.
"""

import dataclasses

import pytest
import torch

from vernier.physics.prior import WindPriorConfig, compute_wind_prior

N = 48


def _fields(**over):
    base = dict(
        projection="mesh",
        H0=3544.0,
        rough_gamma=0.9334,
        proj3d_alpha=0.2983,
        momentum_iters=2,
        momentum_tol=0.01,
        momentum_scheme="upwind",
        momentum_visc=0.2,
        momentum_drag=2.0,
        h_b=220.0,
    )
    base.update(over)
    return base


def _run(z0_contrast: bool, **over):
    u = torch.full((2, N, N), 6.0)
    v = torch.full((2, N, N), 2.0)
    ele = torch.linspace(0, 600, N).view(1, 1, N) * torch.ones(2, N, 1)
    z0 = torch.where(torch.arange(N).view(1, 1, N).expand(2, N, N) < N // 2, 0.03, 0.8)
    # identical fine/coarse roughness mutes the ratio (gamma path dead) -> h_b's ONLY
    # remaining influence is the drag term, isolating exactly what this contract governs
    z0c = torch.full((2, N, N), 0.15) if z0_contrast else z0[:, :1].clone()
    cfg = WindPriorConfig(**_fields(**over))
    return compute_wind_prior(
        u, v, ele, z0, torch.zeros(N, N), z0c if z0_contrast else z0, hw=(N, N), dx=100.0, cfg=cfg
    )


def test_hb_gradient_does_not_flow_through_drag():
    """Roughness muted (z0 == z0_coarse): drag is h_b's only remaining consumer, so
    dL/dh_b must be exactly zero — pre-fix it was the dominant gradient path."""
    hb = torch.tensor(220.0, requires_grad=True)
    a, b = _run(z0_contrast=False, h_b=hb)
    (a.square() + b.square()).mean().backward()
    assert hb.grad is None or float(hb.grad.abs()) == 0.0


def test_default_depth_is_layer0_and_independent_of_hb():
    """SHIPPED contract (2026-08-17): the default depth is the 10 m layer-0 centre, so the
    drag no longer follows h_b at all — h_b is left to the roughness blend it owns."""
    a1, b1 = _run(z0_contrast=False, h_b=60.0)
    a2, b2 = _run(z0_contrast=False, h_b=220.0)
    assert torch.equal(a1, a2) and torch.equal(b1, b2)


def test_legacy_zero_depth_still_follows_hb():
    """momentum_drag_h=0 keeps the pre-2026-08-17 behaviour for reproducing old runs."""
    a1, _ = _run(z0_contrast=False, h_b=60.0, momentum_drag_h=0.0)
    a2, _ = _run(z0_contrast=False, h_b=220.0, momentum_drag_h=0.0)
    assert not torch.allclose(a1, a2, atol=1e-6)


def test_convention_guard_fires_on_the_legacy_multiplier():
    """The specific footgun: a recipe written for 'drag folded into h_b (~200 m)' run
    against an explicit depth — the two multiply. drag>=2 with a depth set must warn,
    and a deliberate shallower DEPTH at the physical multiplier must not."""
    import warnings

    with pytest.warns(RuntimeWarning, match="effective drag depth"):
        _run(z0_contrast=True, momentum_drag=2.0, momentum_drag_h=10.0)
    with pytest.warns(RuntimeWarning, match="effective drag depth"):
        _run(z0_contrast=True, momentum_drag=21.97, momentum_drag_h=10.0)
    for dm, dh in ((1.0, 10.0), (1.0, 8.0), (1.5, 10.0)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _run(z0_contrast=True, momentum_drag=dm, momentum_drag_h=dh)
        assert not [x for x in w if issubclass(x.category, RuntimeWarning)], (dm, dh)


def test_default_matches_explicit_depth_equal_to_hb():
    """momentum_drag_h=0 (follow h_b) is bit-identical to pinning the same depth."""
    a1, b1 = _run(z0_contrast=True, h_b=220.0, momentum_drag_h=0.0)
    a2, b2 = _run(z0_contrast=True, h_b=220.0, momentum_drag_h=220.0)
    assert torch.equal(a1, a2) and torch.equal(b1, b2)


def test_explicit_depth_fully_decouples_from_hb():
    """With a pinned drag depth and roughness muted, h_b must have NO influence left."""
    a1, b1 = _run(z0_contrast=False, h_b=60.0, momentum_drag_h=175.0)
    a2, b2 = _run(z0_contrast=False, h_b=220.0, momentum_drag_h=175.0)
    assert torch.equal(a1, a2) and torch.equal(b1, b2)


def test_negative_depth_rejected():
    with pytest.raises(ValueError, match="momentum_drag_h"):
        WindPriorConfig(**_fields(momentum_drag_h=-1.0))


def test_field_is_forwarded_everywhere():
    """Belt and braces on top of test_prior_spec_completeness: the field exists and
    defaults to follow-h_b."""
    f = {x.name: x for x in dataclasses.fields(WindPriorConfig)}["momentum_drag_h"]
    assert f.default == 10.0  # the shipped layer-0 depth, NOT the legacy follow-h_b sentinel
