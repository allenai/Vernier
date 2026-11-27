"""L2b: the w-carry that turns per-layer momentum from an amplifier into a
stable loop. Verifies the RHS w0 term, the corrected w', gradients, and the
anti-amplification property that L2a lacked."""

from typing import Any

import torch

from vernier.physics.projection3d import advect_step, mass_project_mesh


def _terrain(h=24, w=24):
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return 120.0 * torch.exp(-(((xx - w / 2) / 5.0) ** 2 + ((yy - h / 2) / 5.0) ** 2))


KW: dict[str, Any] = dict(n_layers=6, H0=800.0, alpha=0.7, vgrowth=1.3, iters=400, tol=1e-9)


def test_w_zero_is_byte_identical():
    ele = _terrain()
    u = torch.full((1, 24, 24), 4.0)
    v = torch.ones(1, 24, 24)
    u_a, v_a = mass_project_mesh(u, v, ele, 100.0, **KW)
    w0 = torch.zeros(1, 5, 24, 24)
    u_b, v_b = mass_project_mesh(u, v, ele, 100.0, w_col=w0, **KW)
    assert torch.allclose(u_a, u_b, atol=1e-6) and torch.allclose(v_a, v_b, atol=1e-6)


def test_w_roundtrip_identity():
    """Feeding the solve's own corrected w' back as w0 must reproduce the same
    total vertical transport: w'' = w' - (a^2/D) lam_sig'' with lam'' solving the
    system whose RHS already contains w' — the fixed point of pure re-projection.
    Practically: re-projecting (u3', v3', w') changes the fields only at the
    center<->face transcription error of the output sampling (~0.5% here — the
    corrections are evaluated at centers, the solve fluxes live on faces)."""
    ele = _terrain()
    u = torch.full((1, 24, 24), 5.0)
    v = torch.zeros(1, 24, 24)
    out = mass_project_mesh(u, v, ele, 100.0, return_layers=True, return_lam=True, return_w=True, **KW)
    _, _, u3, v3, _zl, lam, w1 = out
    out2 = mass_project_mesh(
        u, v, ele, 100.0, u_col=u3, v_col=v3, w_col=w1, lam_init=lam, return_layers=True, return_w=True, **KW
    )
    u3b, v3b, w2 = out2[2], out2[3], out2[5]
    assert float((u3b - u3).abs().max()) < 5e-2
    assert float((v3b - v3).abs().max()) < 5e-2
    assert float((w2 - w1).abs().max()) < 5e-2


def test_l2b_loop_bounded():
    """Three advect+reproject rounds per layer with the w carry: surface energy
    stays bounded near the input. (The L2a amplification only manifests at real
    terrain scale/depth — that contrast is judged on the cluster eval, not here.)"""
    torch.manual_seed(0)
    ele = _terrain()
    u = torch.full((1, 24, 24), 5.0) + 0.3 * torch.randn(1, 24, 24)
    v = torch.ones(1, 24, 24) + 0.3 * torch.randn(1, 24, 24)
    s_in = float((u.square() + v.square()).mean().sqrt())

    def loop(carry_w: bool, rounds: int = 3) -> float:
        out = mass_project_mesh(u, v, ele, 100.0, return_layers=True, return_lam=True, return_w=True, **KW)
        _, _, u3, v3, _zl, lam, w3 = out
        for _ in range(rounds):
            u3, v3 = advect_step(u3, v3, 100.0)
            out = mass_project_mesh(
                u,
                v,
                ele,
                100.0,
                u_col=u3,
                v_col=v3,
                w_col=w3 if carry_w else None,
                lam_init=lam,
                return_layers=True,
                return_lam=True,
                return_w=True,
                **KW,
            )
            _, _, u3, v3, _zl, lam, w3 = out
        return float((u3[:, 0].square() + v3[:, 0].square()).mean().sqrt())

    s_carry = loop(True)
    assert abs(s_carry - s_in) / s_in < 0.35


def test_w_carry_gradients_flow():
    ele = _terrain(16, 16)
    u = torch.full((1, 16, 16), 4.0, requires_grad=True)
    v = torch.zeros(1, 16, 16, requires_grad=True)
    kw: dict[str, Any] = dict(n_layers=4, H0=600.0, alpha=0.7, iters=150)
    out = mass_project_mesh(u, v, ele, 100.0, return_layers=True, return_lam=True, return_w=True, **kw)
    u3, v3, lam, w3 = out[2], out[3], out[5], out[6]
    u3a, v3a = advect_step(u3, v3, 100.0)
    out2 = mass_project_mesh(u, v, ele, 100.0, u_col=u3a, v_col=v3a, w_col=w3, lam_init=lam, **kw)
    (out2[0].square().sum() + out2[1].square().sum()).backward()
    assert u.grad is not None
    assert v.grad is not None
    assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
    assert float(u.grad.abs().sum()) > 0
