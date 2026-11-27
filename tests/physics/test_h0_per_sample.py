"""Per-sample H0 in the mesh solve (the PBLH-driven lid contract).

``H0`` was scalarized with ``reshape(())``, pinning one lid for a whole batch. A lid
driven by HRRR ``blh`` varies sample to sample, so the solver must accept one value per
sample — and, critically, must not let those samples leak into each other: every
consumer adds H0 to a PER-SAMPLE terrain maximum, so a batched solve has to reproduce
solving each sample alone.
"""

from typing import Any

import pytest
import torch

from vernier.physics.projection3d import mass_project_mesh

N, S = 4, 32
_KW: dict[str, Any] = dict(n_layers=8, alpha=0.5, iters=120, tol=1e-4)


def _inputs():
    u = torch.full((N, S, S), 6.0)
    v = torch.full((N, S, S), 2.0)
    ele = torch.linspace(0, 600, S).view(1, 1, S) * torch.ones(N, S, 1)
    return u, v, ele


def test_scalar_paths_agree():
    """float and 0-dim tensor stay bit-identical — the pre-existing contract."""
    u, v, ele = _inputs()
    a1, b1 = mass_project_mesh(u, v, ele, 100.0, H0=1500.0, **_KW)
    a2, b2 = mass_project_mesh(u, v, ele, 100.0, H0=torch.tensor(1500.0), **_KW)
    assert torch.equal(a1, a2) and torch.equal(b1, b2)


def test_uniform_per_sample_reduces_to_the_scalar():
    """A per-sample vector of equal lids must not change the answer."""
    u, v, ele = _inputs()
    a1, b1 = mass_project_mesh(u, v, ele, 100.0, H0=1500.0, **_KW)
    a2, b2 = mass_project_mesh(u, v, ele, 100.0, H0=torch.full((N,), 1500.0), **_KW)
    assert torch.allclose(a1, a2, atol=1e-6) and torch.allclose(b1, b2, atol=1e-6)


def test_no_cross_sample_leakage():
    """THE load-bearing one: differing lids in one batch must equal separate solves.

    Asserted AT CONVERGENCE (tol 1e-10), where the two agree bit-for-bit. At the
    operating tolerance they agree only to ~1e-4, and that residual is the CG stopping
    criterion, not leakage: it is batch-level, so a sample's iteration count depends on
    its batchmates — the same wart already documented for ``momentum_tol``. The
    convergence sweep below pins that reading, so a future regression that DOES couple
    samples cannot hide inside the tolerance.
    """
    u, v, ele = _inputs()
    h = torch.tensor([800.0, 1500.0, 2500.0, 4000.0])
    kw: dict[str, Any] = dict(n_layers=8, alpha=0.5, iters=1500, tol=1e-10)
    a_batch, _ = mass_project_mesh(u, v, ele, 100.0, H0=h, **kw)
    assert not torch.allclose(a_batch[0], a_batch[3], atol=1e-4)  # the lid actually bites
    for i in range(N):
        a_i, _ = mass_project_mesh(u[i : i + 1], v[i : i + 1], ele[i : i + 1], 100.0, H0=float(h[i]), **kw)
        assert torch.equal(a_batch[i], a_i[0]), i


def test_batched_equals_solo_at_any_tolerance():
    """Each element freezes at its OWN convergence (projection3d._cg), so a batched solve equals
    the solo solves at every tolerance — not only at full convergence (before 2026-10-13 the
    batch ran until its slowest element met tol, and the gap shrank only with the tolerance)."""
    u, v, ele = _inputs()
    h = torch.tensor([800.0, 1500.0, 2500.0, 4000.0])
    for iters, tol in ((120, 1e-4), (400, 1e-6), (1500, 1e-10)):
        kw: dict[str, Any] = dict(n_layers=8, alpha=0.5, iters=iters, tol=tol)
        a_batch, _ = mass_project_mesh(u, v, ele, 100.0, H0=h, **kw)
        for i in range(N):
            a_i, _ = mass_project_mesh(u[i : i + 1], v[i : i + 1], ele[i : i + 1], 100.0, H0=float(h[i]), **kw)
            assert float((a_batch[i] - a_i[0]).abs().max()) <= 1e-6, (iters, tol, i)


def test_gradient_flows_per_sample():
    """A fitted blh coefficient needs dL/dH0 per sample, not one pooled scalar."""
    u, v, ele = _inputs()
    h = torch.tensor([800.0, 1500.0, 2500.0, 4000.0], requires_grad=True)
    a, b = mass_project_mesh(u, v, ele, 100.0, H0=h, **_KW)
    (a.square() + b.square()).mean().backward()
    assert h.grad is not None and h.grad.shape == (N,)
    assert torch.isfinite(h.grad).all() and float(h.grad.abs().sum()) > 0


def test_wrong_length_is_a_hard_error():
    """Silently broadcasting a mis-sized lid would mis-solve every sample."""
    u, v, ele = _inputs()
    with pytest.raises(ValueError, match="per sample"):
        mass_project_mesh(u, v, ele, 100.0, H0=torch.zeros(N - 1), **_KW)
