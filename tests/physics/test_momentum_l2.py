"""L2 per-layer momentum: the u_col/v_col external-column hook and the layered loop."""

from typing import Any

import torch

from vernier.physics.projection3d import advect_step, mass_project_mesh


def _terrain(h=24, w=24):
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return 120.0 * torch.exp(-(((xx - w / 2) / 5.0) ** 2 + ((yy - h / 2) / 5.0) ** 2))


def test_ucol_uniform_matches_default():
    """Passing the uniform column explicitly must reproduce the default solve."""
    torch.manual_seed(0)
    ele = _terrain()
    u = torch.full((1, 24, 24), 4.0)
    v = torch.full((1, 24, 24), 1.0)
    L = 6
    kw: dict[str, Any] = dict(n_layers=L, H0=800.0, alpha=0.7, vgrowth=1.3, iters=300, tol=1e-8)
    u_a, v_a = mass_project_mesh(u, v, ele, 100.0, **kw)
    u_col = u.unsqueeze(1).expand(-1, L, -1, -1)
    v_col = v.unsqueeze(1).expand(-1, L, -1, -1)
    u_b, v_b = mass_project_mesh(u, v, ele, 100.0, u_col=u_col, v_col=v_col, **kw)
    assert torch.allclose(u_a, u_b, atol=1e-5) and torch.allclose(v_a, v_b, atol=1e-5)


def test_layers_lam_combined_returns():
    ele = _terrain()
    u = torch.full((1, 24, 24), 3.0)
    v = torch.zeros(1, 24, 24)
    out = mass_project_mesh(u, v, ele, 100.0, n_layers=4, H0=800.0, iters=150, return_layers=True, return_lam=True)
    assert len(out) == 6
    u_out, v_out, u3, v3, z_l, lam = out
    assert u3.shape[1] == 4 and lam.shape[1] == 4
    assert not lam.requires_grad  # detached for warm-starting
    assert torch.allclose(u3[:, 0], u_out.reshape(u3[:, 0].shape), atol=1e-5)


def test_l2_loop_smoke_and_differs_from_surface_loop():
    """One L2 round (advect layers -> re-project column) runs, stays finite, and
    produces a different surface field than the surface-only loop (the layers see
    different winds aloft, so their advection differs)."""
    torch.manual_seed(1)
    ele = _terrain()
    u = torch.full((1, 24, 24), 5.0) + 0.5 * torch.randn(1, 24, 24)
    v = torch.ones(1, 24, 24) + 0.5 * torch.randn(1, 24, 24)
    L = 6
    kw: dict[str, Any] = dict(n_layers=L, H0=800.0, alpha=0.7, vgrowth=1.3, iters=300, tol=1e-8)

    # surface loop (L0)
    us, vs, lam = mass_project_mesh(u, v, ele, 100.0, return_lam=True, **kw)
    ua, va = advect_step(us, vs, 100.0)
    us2, vs2 = mass_project_mesh(ua, va, ele, 100.0, lam_init=lam, **kw)

    # L2 loop
    out = mass_project_mesh(u, v, ele, 100.0, return_layers=True, return_lam=True, **kw)
    _, _, u3, v3, _zl, lam2 = out
    u3a, v3a = advect_step(u3, v3, 100.0)
    out2 = mass_project_mesh(
        u, v, ele, 100.0, u_col=u3a, v_col=v3a, lam_init=lam2, return_layers=True, return_lam=True, **kw
    )
    ul2, vl2 = out2[0], out2[1]

    assert torch.isfinite(ul2).all() and torch.isfinite(vl2).all()
    # bottom-layer anchor: surface output equals the adjusted bottom layer
    assert torch.allclose(out2[2][:, 0], ul2.reshape(out2[2][:, 0].shape), atol=1e-5)
    # per-layer advection differs from surface-broadcast advection
    assert not torch.allclose(ul2, us2, atol=1e-4)


def test_l2_gradients_flow():
    ele = _terrain(16, 16)
    u = torch.full((1, 16, 16), 4.0, requires_grad=True)
    v = torch.zeros(1, 16, 16, requires_grad=True)
    L = 4
    kw: dict[str, Any] = dict(n_layers=L, H0=600.0, alpha=0.7, iters=120)
    out = mass_project_mesh(u, v, ele, 100.0, return_layers=True, return_lam=True, **kw)
    u3, v3, lam = out[2], out[3], out[5]
    u3a, v3a = advect_step(u3, v3, 100.0)
    out2 = mass_project_mesh(u, v, ele, 100.0, u_col=u3a, v_col=v3a, lam_init=lam, **kw)
    (out2[0].square().sum() + out2[1].square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
    assert float(u.grad.abs().sum()) > 0
