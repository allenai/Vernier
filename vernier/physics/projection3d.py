"""3-D terrain-following mass-consistent wind solve.

Formulation. Minimize ``∫ |Δu_H|² + Δw²/α²`` subject to 3-D continuity, i.e. find
the potential ``λ`` with ``u' = u0 − ∇_H λ``, ``w' = w0 − α² ∂_z λ``. Weak form
(test functions ``φ`` vanishing on the open lateral boundaries; the no-flux ground
and rigid-lid conditions are natural):

    ∫ ∇_H φ·∇_H λ + α² φ_z λ_z dV  =  ∫ u0·∇_H φ + w0 φ_z dV .

Terrain-following coordinates ``σ = (z − h)/D`` with column depth
``D(x,y) = z_top − h`` and a FLAT ABSOLUTE LID ``z_top = max(h) + H0``, evaluated
per sample (``max(h)`` is the solve domain's own terrain maximum). H0 = clearance above the
highest terrain: one scalar for the batch or one value PER SAMPLE; both broadcast identically here.
Cartesian derivatives transform as ``φ_x|z = φ_x|σ + a φ_σ``,
``φ_y|z = φ_y|σ + b φ_σ``, ``φ_z = φ_σ / D`` with the metric slopes

    a = −(1 − σ) h_x / D ,   b = −(1 − σ) h_y / D ,   dV = D dσ dx dy .

The energy density then splits into THREE EXACT SQUARES

    D [ (λ_x + a λ_σ)² + (λ_y + b λ_σ)² + (α/D)² λ_σ² ]

so the discrete operator is assembled as ``A = Fxᵀ Wx Fx + Fyᵀ Wy Fy + Fσᵀ Wσ Fσ``
with staggered flux functionals (x-faces / y-faces / σ-interfaces) and diagonal
positive weights — SYMMETRIC POSITIVE (SEMI-)DEFINITE BY CONSTRUCTION, pinned to
definite by the lateral Dirichlet condition. The RHS rides the same functionals:
``b = Fxᵀ Wx u0_f + Fyᵀ Wy v0_f`` (+ ``Fσᵀ (h·w0)`` when the momentum rounds carry a
vertical velocity ``w0``) — the terrain forcing needs no separate bottom term, it
lives in the metric coefficients.

Discretization (pixel units — lengths pre-divided by ``dx``):

* cell-centered ``λ`` on ``(L, H, W)``; geometric σ-thickness ``dσ_k ∝ vgrowth^k``
  (thin near the ground), ``Σ dσ_k = 1``.
* x/y-faces: two-point normal difference with ZERO-DIRICHLET ghosts (open lateral
  boundary); ``λ_σ`` at centers (central interior, one-sided ends) averaged to the
  face; the metric term is dropped on the two boundary faces (a_f = 0 there) so the
  frame stays clean.
* σ-interfaces (interior only): two-point difference over the center spacing; the
  missing top/bottom interface fluxes ARE the natural rigid-lid / no-flux BCs.
* weights: ``Wx = D_f dσ_k``, ``Wσ = α² h_k / D`` (h_k the center spacing).

Solver: batched conjugate gradients with the flat-terrain fast-Poisson preconditioner
(:class:`_FastPoisson`), matrix-free (the apply is ~10 shift/pad ops), fp32, fixed
iteration cap with a per-element relative-residual stop. Differentiability by IMPLICIT
DIFF (:class:`_MassSolve3D`): the backward pass solves the SAME SPD system once more with
the incoming gradient as RHS (adjoint of an SPD solve is itself), then routes coefficient
gradients through a re-linearized ``b(θ) − A(θ)λ*`` vjp — O(1) memory in the iteration
count, exact at the solve tolerance. Gradients flow to ``u/v``, ``elevation``, ``alpha``,
``H0``, ``vgrowth``.

``alpha`` → 0 deflects blocked flow around terrain, → ∞ lets it escape over it. It may be a
float, a per-sample tensor or a FULL SPATIAL FIELD ``(…, H, W)``: nothing here is
diagonalized in Fourier space.

Output: the BOTTOM-LAYER adjusted ``(u', v')`` at cell centers, the average of the
operator's own face corrections — the metric cross-term (the flow-around deflection,
hence curl) is part of the solution.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Iterator

import torch
import torch.nn.functional as F

__all__ = ["advect_step", "compile_solver_kernels", "mass_project_mesh"]


def _fold(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """(..., H, W) -> (N, 1, H, W) with the leading shape remembered."""
    *lead, h, w = t.shape
    return t.float().reshape(-1, 1, h, w), tuple(lead)


def _sigma_geometry(
    L: int, vgrowth: float | torch.Tensor, dev: torch.device, dt: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized σ-column geometry: thicknesses ``dσ_k`` (Σ=1, thin near ground for
    vgrowth>1), interface positions ``σ_e`` (L+1,), centers ``σ_c`` (L,). All
    differentiable in ``vgrowth`` (a tensor input flows gradient)."""
    kk = torch.arange(L, device=dev, dtype=dt)
    if isinstance(vgrowth, torch.Tensor):
        g = vgrowth.to(dt)
    else:
        g = torch.as_tensor(float(vgrowth), device=dev, dtype=dt)
    if not g.requires_grad and float(g.detach()) == 1.0:
        dsig = torch.full((L,), 1.0 / L, device=dev, dtype=dt)
    else:
        dsig = g.pow(kk)
        dsig = dsig / dsig.sum()
    sig_e = torch.cat([dsig.new_zeros(1), torch.cumsum(dsig, 0)])
    sig_c = 0.5 * (sig_e[:-1] + sig_e[1:])
    return dsig, sig_e, sig_c


def _dsigma_centers(lam: torch.Tensor, sig_c: torch.Tensor) -> torch.Tensor:
    """∂λ/∂σ at cell centers: central differences over the (possibly stretched)
    center positions, one-sided at the column ends. lam (N, L, H, W)."""
    L = lam.shape[1]
    if L == 1:
        return torch.zeros_like(lam)
    h = sig_c[1:] - sig_c[:-1]  # (L-1,) center spacings
    fwd = (lam[:, 1:] - lam[:, :-1]) / h.view(1, -1, 1, 1)  # (N, L-1, H, W) at interfaces
    out = torch.empty_like(lam)
    out[:, 0] = fwd[:, 0]
    out[:, -1] = fwd[:, -1]
    if L > 2:
        # central = spacing-weighted mean of the two adjacent one-sided differences
        w0 = h[1:].view(1, -1, 1, 1)
        w1 = h[:-1].view(1, -1, 1, 1)
        out[:, 1:-1] = (fwd[:, :-1] * w0 + fwd[:, 1:] * w1) / (w0 + w1)
    return out


def _dsigma_centers_T(g: torch.Tensor, sig_c: torch.Tensor) -> torch.Tensor:
    """Exact adjoint of :func:`_dsigma_centers` (verified by the adjointness test)."""
    N, L, H, W = g.shape
    if L == 1:
        return torch.zeros_like(g)
    h = sig_c[1:] - sig_c[:-1]
    # scatter g back onto the interface (fwd) slots with the same linear weights
    fwd_g = torch.zeros((N, L - 1, H, W), device=g.device, dtype=g.dtype)
    fwd_g[:, 0] += g[:, 0]
    fwd_g[:, -1] += g[:, -1]
    if L > 2:
        w0 = h[1:].view(1, -1, 1, 1)
        w1 = h[:-1].view(1, -1, 1, 1)
        s = w0 + w1
        fwd_g[:, :-1] += g[:, 1:-1] * (w0 / s)
        fwd_g[:, 1:] += g[:, 1:-1] * (w1 / s)
    fwd_g = fwd_g / h.view(1, -1, 1, 1)
    out = torch.zeros_like(g)
    out[:, 1:] += fwd_g
    out[:, :-1] -= fwd_g
    return out


def _face_avg_x(c: torch.Tensor) -> torch.Tensor:
    """Cell-center field -> INTERIOR x-face two-point average. (…, W) -> (…, W-1)."""
    return 0.5 * (c[..., 1:] + c[..., :-1])


def _face_avg_y(c: torch.Tensor) -> torch.Tensor:
    return 0.5 * (c[..., 1:, :] + c[..., :-1, :])


class _Flux:
    """The three staggered flux functionals F = (Fx, Fy, Fσ), their exact adjoints,
    and the diagonal weights — everything the SPD apply ``A = Σ FᵀWF`` needs.
    Coefficient tensors are held detached inside the solver; the differentiable
    versions live outside (implicit-diff re-linearization)."""

    def __init__(
        self,
        a_fx: torch.Tensor,  # metric slope a at INTERIOR x-faces (N, L, H, W-1)
        b_fy: torch.Tensor,  # metric slope b at INTERIOR y-faces (N, L, H-1, W)
        w_fx: torch.Tensor,  # weight D_f·dσ_k at ALL x-faces (N, L, H, W+1)
        w_fy: torch.Tensor,  # weight at ALL y-faces (N, L, H+1, W)
        w_sig: torch.Tensor,  # weight α²·h_k/D at interior σ-interfaces (N, L-1, H, W)
        sig_c: torch.Tensor,  # σ centers (L,)
        pc: dict[str, torch.Tensor] | None = None,  # flat-column summary for the fast-Poisson preconditioner
    ) -> None:
        self.a_fx, self.b_fy = a_fx, b_fy
        self.w_fx, self.w_fy, self.w_sig = w_fx, w_fy, w_sig
        self.sig_c = sig_c
        self.pc = pc

    # --- forward functionals ---
    def fx(self, lam: torch.Tensor) -> torch.Tensor:
        """p at ALL x-faces (N, L, H, W+1): two-point ∂x with zero-Dirichlet ghosts,
        + a·(λσ averaged to the face) on INTERIOR faces only."""
        lp = F.pad(lam, (1, 1))  # zero ghosts left/right
        p = lp[..., 1:] - lp[..., :-1]
        ls = _dsigma_centers(lam, self.sig_c)
        p = p.clone()
        p[..., 1:-1] += self.a_fx * _face_avg_x(ls)
        return p

    def fy(self, lam: torch.Tensor) -> torch.Tensor:
        lp = F.pad(lam, (0, 0, 1, 1))
        q = lp[..., 1:, :] - lp[..., :-1, :]
        ls = _dsigma_centers(lam, self.sig_c)
        q = q.clone()
        q[..., 1:-1, :] += self.b_fy * _face_avg_y(ls)
        return q

    def fs(self, lam: torch.Tensor) -> torch.Tensor:
        """r = ∂σλ at INTERIOR σ-interfaces (N, L-1, H, W). No top/bottom faces —
        the missing fluxes are the natural rigid-lid / ground no-flux conditions."""
        h = (self.sig_c[1:] - self.sig_c[:-1]).view(1, -1, 1, 1)
        return (lam[:, 1:] - lam[:, :-1]) / h

    # --- exact adjoints ---
    def fx_T(self, p: torch.Tensor) -> torch.Tensor:
        out = p[..., :-1] - p[..., 1:]  # adjoint of padded forward difference
        g = self.a_fx * p[..., 1:-1]
        gs = torch.zeros_like(out)
        gs[..., 1:] += 0.5 * g
        gs[..., :-1] += 0.5 * g
        return out + _dsigma_centers_T(gs, self.sig_c)

    def fy_T(self, q: torch.Tensor) -> torch.Tensor:
        out = q[..., :-1, :] - q[..., 1:, :]
        g = self.b_fy * q[..., 1:-1, :]
        gs = torch.zeros_like(out)
        gs[..., 1:, :] += 0.5 * g
        gs[..., :-1, :] += 0.5 * g
        return out + _dsigma_centers_T(gs, self.sig_c)

    def fs_T(self, r: torch.Tensor) -> torch.Tensor:
        h = (self.sig_c[1:] - self.sig_c[:-1]).view(1, -1, 1, 1)
        rr = r / h
        out = torch.zeros((r.shape[0], r.shape[1] + 1, r.shape[2], r.shape[3]), device=r.device, dtype=r.dtype)
        out[:, 1:] += rr
        out[:, :-1] -= rr
        return out

    # --- the SPD apply + RHS ---
    def apply(self, lam: torch.Tensor) -> torch.Tensor:
        return (
            self.fx_T(self.w_fx * self.fx(lam))
            + self.fy_T(self.w_fy * self.fy(lam))
            + self.fs_T(self.w_sig * self.fs(lam))
        )

    def rhs(self, u0: torch.Tensor, v0: torch.Tensor, w0: torch.Tensor | None = None) -> torch.Tensor:
        """b = Fxᵀ Wx u0_f + Fyᵀ Wy v0_f (+ Fσᵀ (h·w0) when a vertical source is given).
        u0/v0 (N, L, H, W) [m/s, uniform column OK]; face values by replication-edge
        two-point averages (boundary faces get the edge value — the physical
        open-boundary inflow). w0 (N, L-1, H, W): σ-velocity source at INTERIOR
        σ-interfaces (the vertical velocity the momentum rounds carry — ∫ w0 φ_z dV
        discretizes to the raw interface difference of φ, i.e. the Fσ adjoint with weight h)."""
        uf = F.pad(u0, (1, 1, 0, 0), mode="replicate")
        uf = 0.5 * (uf[..., 1:] + uf[..., :-1])  # (N, L, H, W+1)
        vf = F.pad(v0, (0, 0, 1, 1), mode="replicate")
        vf = 0.5 * (vf[..., 1:, :] + vf[..., :-1, :])
        b = self.fx_T(self.w_fx * uf) + self.fy_T(self.w_fy * vf)
        if w0 is not None:
            h = (self.sig_c[1:] - self.sig_c[:-1]).view(1, -1, 1, 1)
            b = b + self.fs_T(h * w0)
        return b


def _build_flux(
    ele_px: torch.Tensor,  # (N, 1, H, W) elevation in PIXEL units
    alpha: torch.Tensor,  # broadcastable to (N, 1|L, H, W)
    H0_px: torch.Tensor,  # 0-dim OR (N,1,1,1) per sample; lid clearance above the highest terrain [px]
    L: int,
    vgrowth: float | torch.Tensor,
) -> tuple[_Flux, torch.Tensor, torch.Tensor]:
    """Assemble the flux coefficients (differentiably in ele/alpha/H0/vgrowth).
    Returns (flux, D, sig_c); D (N, 1, H, W) is the column depth [px]."""
    dt, dev = ele_px.dtype, ele_px.device
    dsig, _sig_e, sig_c = _sigma_geometry(L, vgrowth, dev, dt)
    # flat absolute lid per sample: z_top = max(h) + H0
    z_top = ele_px.amax(dim=(-2, -1), keepdim=True) + H0_px
    D = (z_top - ele_px).clamp_min(1e-3)  # (N, 1, H, W)

    # terrain slopes at INTERIOR faces (two-point differences of h — exactly the
    # face-normal derivative the flux functional uses for λ, unit pixel spacing)
    hx_f = ele_px[..., 1:] - ele_px[..., :-1]  # (N, 1, H, W-1)
    hy_f = ele_px[..., 1:, :] - ele_px[..., :-1, :]
    D_fx = _face_avg_x(D)
    D_fy = _face_avg_y(D)
    one_m_sig = (1.0 - sig_c).view(1, -1, 1, 1)  # (1, L, 1, 1)
    a_fx = -one_m_sig * (hx_f / D_fx)  # (N, L, H, W-1)
    b_fy = -one_m_sig * (hy_f / D_fy)

    dsig_l = dsig.view(1, -1, 1, 1)
    # x/y face weights D_f·dσ: interior faces use the 2-pt average depth, the two
    # boundary faces the edge-cell depth (replicate)
    w_fx = torch.cat([D[..., :1] * dsig_l, D_fx * dsig_l, D[..., -1:] * dsig_l], dim=-1)
    w_fy = torch.cat([D[..., :1, :] * dsig_l, D_fy * dsig_l, D[..., -1:, :] * dsig_l], dim=-2)

    # σ-interface weight α²·h_k/D at interior interfaces
    h_k = (sig_c[1:] - sig_c[:-1]).view(1, -1, 1, 1)  # (1, L-1, 1, 1)
    al2 = alpha.square() if isinstance(alpha, torch.Tensor) else float(alpha) ** 2
    if isinstance(al2, torch.Tensor):
        # broadcast to (N, L-1, H, W): average adjacent layers if alpha is per-layer
        al2b = torch.broadcast_to(al2, (D.shape[0], L, D.shape[2], D.shape[3]))
        al2_i = 0.5 * (al2b[:, 1:] + al2b[:, :-1]) if L > 1 else al2b[:, :0]
    else:
        al2_i = al2
    w_sig = (al2_i * h_k) / D if L > 1 else D.new_zeros((D.shape[0], 0, D.shape[2], D.shape[3]))

    # per-sample flat-column summary (mean depth, mean α²) for the fast-Poisson
    # preconditioner; the operator itself keeps the full spatial fields
    al2_bar = (
        (al2 * torch.ones_like(D)).mean(dim=(1, 2, 3), keepdim=True)  # per-layer / spatial alpha -> one value
        if isinstance(al2, torch.Tensor)
        else D.new_full((D.shape[0], 1, 1, 1), float(al2))
    )
    pc = {"D_bar": D.mean(dim=(1, 2, 3), keepdim=True), "al2_bar": al2_bar, "dsig": dsig}
    flux = _Flux(a_fx, b_fy, w_fx, w_fy, w_sig, sig_c, pc)
    return flux, D, sig_c


_DST_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _dst1(n: int, dev: torch.device, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal DST-I matrix (n, n) — symmetric, its own inverse — and the
    eigenvalues 4·sin²(πk/(2(n+1))) of the 1-D zero-Dirichlet two-point Laplacian it
    diagonalizes (exactly the lateral stencil of :meth:`_Flux.fx`)."""
    key = (n, str(dev), dt)
    if key not in _DST_CACHE:
        k = torch.arange(1, n + 1, device=dev, dtype=torch.float64)
        S = math.sqrt(2.0 / (n + 1)) * torch.sin(math.pi * k.view(-1, 1) * k.view(1, -1) / (n + 1))
        ev = 4.0 * torch.sin(math.pi * k / (2 * (n + 1))).square()
        _DST_CACHE[key] = (S.to(dt), ev.to(dt))
    return _DST_CACHE[key]


class _FastPoisson:
    """FLAT-TERRAIN fast-Poisson preconditioner of the solve: per sample, the
    operator with the column depth replaced by its tile mean ``D̄``, α² by its mean, and
    the metric cross-terms dropped. That operator is separable — DST-I in x and y
    (zero-Dirichlet lateral ghosts, exactly the operator's lateral BC) and, per
    horizontal wavenumber, a symmetric tridiagonal system in σ (rigid lid / no-flux
    ground) — so M⁻¹r = S (T_μ)⁻¹ S r costs two (H,H)/(W,W) matmuls per layer plus one
    batched Thomas sweep over the layers. SPD (a variable-free version of A), so CG stays CG
    and the implicit-diff adjoint uses it unchanged. It removes the long-wave horizontal
    modes, so the iteration count depends only on how far the terrain is from flat
    (synthetic 3 km relief, α 0.35: ~90 iterations to 1e-4)."""

    def __init__(self, flux: _Flux) -> None:
        if flux.pc is None:
            raise ValueError("fast-Poisson preconditioner needs the flat-column summary from _build_flux")
        D_bar, al2_bar, dsig = flux.pc["D_bar"], flux.pc["al2_bar"], flux.pc["dsig"]
        N = D_bar.shape[0]
        L = int(dsig.shape[0])
        H = flux.w_fx.shape[-2]
        W = flux.w_fy.shape[-1]
        dt, dev = flux.w_fx.dtype, flux.w_fx.device
        self.SH, evH = _dst1(H, dev, dt)
        self.SW, evW = _dst1(W, dev, dt)
        mu = (evH.view(-1, 1) + evW.view(1, -1)).view(1, 1, H, W)
        diag = mu * (D_bar * dsig.to(dt).view(1, -1, 1, 1))  # (N, L, H, W) horizontal part
        diag = diag.expand(N, L, H, W).clone()
        if L > 1:
            h = (flux.sig_c[1:] - flux.sig_c[:-1]).to(dt).view(1, -1, 1, 1)
            t = (al2_bar * h / D_bar) / h.square()  # (N, L-1, 1, 1) σ-interface coupling
            diag[:, 1:] += t
            diag[:, :-1] += t
            off = (-t).expand(N, L - 1, H, W)
        else:
            off = diag[:, :0]
        # Thomas factorization once per solve (the system is fixed across iterations)
        self.L = L
        self.off = off
        inv_den = torch.empty_like(diag)
        cp = torch.empty_like(off)
        inv_den[:, 0] = 1.0 / diag[:, 0]
        for k in range(1, L):
            cp[:, k - 1] = off[:, k - 1] * inv_den[:, k - 1]
            inv_den[:, k] = 1.0 / (diag[:, k] - off[:, k - 1] * cp[:, k - 1])
        self.inv_den, self.cp = inv_den, cp

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        rh = self.SH @ r @ self.SW
        L, off, cp, inv_den = self.L, self.off, self.cp, self.inv_den
        y = torch.empty_like(rh)
        y[:, 0] = rh[:, 0] * inv_den[:, 0]
        for k in range(1, L):
            y[:, k] = (rh[:, k] - off[:, k - 1] * y[:, k - 1]) * inv_den[:, k]
        for k in range(L - 2, -1, -1):
            y[:, k] = y[:, k] - cp[:, k] * y[:, k + 1]
        return self.SH @ y @ self.SW


_CG_CAP_WARNED = False  # module-level: the cap warning is emitted once per process


@contextlib.contextmanager
def _solver_fp32(device_type: str) -> Iterator[None]:
    """Run the solve in true fp32 whatever the caller set: autocast off (a bf16 region would
    downcast the fast-Poisson DST matmuls) and matmul precision "highest" (train.py/validate.py set
    "high", i.e. TF32, which moves the prior by up to ~1e-2 m/s). Every entrypoint then computes
    the same prior."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(prev)


def _cg_impl(
    flux: _Flux,
    b: torch.Tensor,
    iters: int,
    tol: float,
    x0: torch.Tensor | None = None,
    diag: dict | None = None,
) -> torch.Tensor:
    """Batched CG on the SPD apply, preconditioned by :class:`_FastPoisson`. Fixed cap; each batch
    element FREEZES (step size 0, search direction kept) at the iteration its own relative
    residual first drops below tol, and the loop ends when every element is frozen — so an
    element's result is the one it gets solved alone, independent of its batch-mates (and so of
    the per-GPU batch size). Every element runs at least one iteration. ``x0`` warm-starts the
    iteration (momentum rounds: the previous projection's multiplier — successive
    solves differ only by the advection perturbation, so CG restarts near the
    answer and the tol stop fires in a fraction of the cold-start count).

    ``diag`` (optional dict) records this solve's convergence for logging:
    ``cg_iters`` (iterations actually run — below ``iters`` iff the tol stop fired)
    and ``cg_rel_res`` (the worst batch element's final relative residual)."""
    if x0 is None:
        x = torch.zeros_like(b)
        r = b.clone()
    else:
        x = x0.clone()
        r = b - flux.apply(x)
    M = _FastPoisson(flux)
    z = M(r)
    p = z.clone()
    rz = (r * z).flatten(1).sum(1)  # (N,)
    b_norm = b.flatten(1).norm(dim=1).clamp_min(1e-30)
    active = torch.ones(b.shape[0], dtype=torch.bool, device=b.device)  # per-element freeze mask
    ran, rel_b = 0, None
    for _ in range(int(iters)):
        Ap = flux.apply(p)
        pAp = (p * Ap).flatten(1).sum(1).clamp_min(1e-30)
        alpha = torch.where(active, rz / pAp, torch.zeros_like(rz)).view(-1, 1, 1, 1)
        x = x + alpha * p
        r = r - alpha * Ap
        ran += 1
        # ONE `.any()` sync per iteration — the telemetry reuses rel_b and only syncs `.max()`
        # once, after the loop (never per-iteration). A frozen element's r (hence rel_b) stays put.
        rel_b = r.flatten(1).norm(dim=1) / b_norm
        active = active & ~(rel_b < tol)  # a NaN residual stays ACTIVE (never silently 'converged')
        if not bool(active.any()):
            break
        z = M(r)
        rz_new = (r * z).flatten(1).sum(1)
        beta = (rz_new / rz.clamp_min(1e-30)).view(-1, 1, 1, 1)
        keep = active.view(-1, 1, 1, 1)
        p = torch.where(keep, z + beta * p, p)
        rz = torch.where(active, rz_new, rz)
    else:
        # Cap reached without meeting tol: the implicit-diff backward assumes an EXACT
        # solve, so both the field and its gradient are off with no other signal.
        # Flag check FIRST and rel_b reused from the loop: the .max() float() is a
        # device->host sync; the warning itself is once per process.
        global _CG_CAP_WARNED
        if not _CG_CAP_WARNED and rel_b is not None:
            rel = float(rel_b.max())
            if rel > tol:
                _CG_CAP_WARNED = True
                warnings.warn(
                    f"[proj3d] CG hit its {int(iters)}-iteration cap with relative residual "
                    f"{rel:.2e} > tol {tol:.1e} — the solve is UNCONVERGED and the implicit-diff "
                    "gradient assumes it is not. Raise proj3d_iters or relax proj3d_tol.",
                    RuntimeWarning,
                    stacklevel=3,  # past the _cg wrapper, at the solve's caller
                )
    if diag is not None:
        diag["cg_iters"] = ran
        diag["cg_rel_res"] = float("nan") if rel_b is None else float(rel_b.max())
    return x


def _cg(
    flux: _Flux,
    b: torch.Tensor,
    iters: int,
    tol: float,
    x0: torch.Tensor | None = None,
    diag: dict | None = None,
) -> torch.Tensor:
    """:func:`_cg_impl` under :func:`_solver_fp32` (identical numerics on every entrypoint)."""
    with _solver_fp32(b.device.type):
        return _cg_impl(flux, b, iters, tol, x0=x0, diag=diag)


class _MassSolve3D(torch.autograd.Function):
    """Implicit-diff SPD solve: forward runs CG detached; backward solves the SAME
    system with the incoming gradient as RHS (A is symmetric), then routes
    coefficient/RHS gradients through one re-linearized vjp of ``b(θ) − A(θ)λ*``.
    O(1) memory in the iteration count."""

    @staticmethod
    def forward(ctx, u3, v3, w0, ele_px, alpha_t, H0_px, vg_t, L, iters, tol, lam_init=None, diag=None):
        # u3/v3 are FULL per-layer columns (N, L, H, W): the uniform-column caller
        # passes an expanded view.
        # w0 (N, L-1, H, W) or None: σ-interface vertical source (the momentum rounds' carry).
        # `diag` (a plain dict, no grad) collects FORWARD CG telemetry only — the
        # backward solve's iteration count is an implementation detail, not a metric.
        with torch.no_grad():
            flux, _D, _sig = _build_flux(ele_px, alpha_t, H0_px, L, vg_t)
            b = flux.rhs(u3, v3, w0)
            lam = _cg(flux, b, iters, tol, x0=lam_init, diag=diag)
        saved = (
            (u3, v3, ele_px, alpha_t, H0_px, vg_t, lam)
            if w0 is None
            else (u3, v3, ele_px, alpha_t, H0_px, vg_t, lam, w0)
        )
        ctx.save_for_backward(*saved)
        ctx.meta = (L, iters, tol, w0 is not None)
        return lam

    @staticmethod
    def backward(ctx, grad_lam):  # type: ignore[override]
        L, iters, tol, has_w = ctx.meta
        if has_w:
            u3, v3, ele_px, alpha_t, H0_px, vg_t, lam, w0 = ctx.saved_tensors
        else:
            u3, v3, ele_px, alpha_t, H0_px, vg_t, lam = ctx.saved_tensors
            w0 = None
        with torch.no_grad():
            flux, _D, _sig = _build_flux(ele_px, alpha_t, H0_px, L, vg_t)
            mu = _cg(flux, grad_lam, iters, tol)  # Aᵀ = A
        # residual re-linearization: grads of ⟨mu, b(θ) − A(θ)λ*⟩ w.r.t. θ
        need = ctx.needs_input_grad
        theta = (u3, v3, w0, ele_px, alpha_t, H0_px, vg_t)
        inputs, idx = [], []
        for i, t in enumerate(theta):
            if need[i] and t is not None:
                inputs.append(t)
                idx.append(i)
        grads: list[torch.Tensor | None] = [None] * 12  # + L, iters, tol, lam_init, diag (non-differentiable)
        if inputs:
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_(True) for t in inputs]
                full = list(theta)
                for j, i in enumerate(idx):
                    full[i] = leaves[j]
                fu3, fv3, fw0, fele, fal, fH0, fvg = full
                flux_g, _Dg, _sg = _build_flux(fele, fal, fH0, L, fvg)
                res = flux_g.rhs(fu3, fv3, fw0) - flux_g.apply(lam)
                gs = torch.autograd.grad(res, leaves, grad_outputs=mu, allow_unused=True)
            for j, i in enumerate(idx):
                grads[i] = gs[j]
        return tuple(grads)


def mass_project_mesh(
    u: torch.Tensor,
    v: torch.Tensor,
    elevation_m: torch.Tensor,
    dx: float,
    *,
    n_layers: int = 16,
    H0: float | torch.Tensor = 1500.0,
    alpha: float | torch.Tensor = 1.0,
    vgrowth: float | torch.Tensor = 1.3,
    iters: int = 200,
    tol: float = 1e-4,
    u_col: torch.Tensor | None = None,
    v_col: torch.Tensor | None = None,
    w_col: torch.Tensor | None = None,
    lam_init: torch.Tensor | None = None,
    return_column: bool = False,
    diag: dict | None = None,
) -> tuple[torch.Tensor, ...]:
    """3-D terrain-following mass-consistent adjustment. Returns the SURFACE-layer adjusted
    ``(u', v')`` (module docstring for the formulation, discretization, and BCs).

    Shapes/units: ``u``/``v`` any ``(..., H, W)`` [m/s], the wind of every layer of the column;
    ``elevation_m`` broadcastable [m]; ``dx`` [m]. ``H0`` = lid clearance ABOVE THE HIGHEST TERRAIN
    in the domain [m] (float, 0-dim tensor, or a PER-SAMPLE tensor with ``numel == folded batch``).
    ``alpha`` a float, 0-dim tensor, per-sample tensor (numel == folded batch), or a FULL SPATIAL
    FIELD broadcastable to ``(N, 1, H, W)``. ``vgrowth``: geometric stretch of the σ layers.
    ``iters``/``tol``: CG cap and relative-residual stop. The cell-centre output wind is the mean of
    the operator's own two face corrections ``½(Fxλ[i−½] + Fxλ[i+½])``: the centre value of the
    exactly divergence-free face field. Differentiable in u, v, elevation, alpha, H0, vgrowth via
    implicit diff (O(1) memory in iters; backward = one more CG solve). Cost: ~iters × 10 shift ops
    on (N, L, H, W) fp32.

    ``u_col``/``v_col``: an EXPLICIT per-layer column ``(..., L, H, W)`` (folded to
    ``(N, L, H, W)``) that replaces the uniform column — the momentum rounds advect the layered
    field outside and re-project it here. The 2-D ``u``/``v`` args are then used only for
    lead-shape/dtype; the surface output is the column's own bottom layer.
    ``w_col`` (N, L-1, H, W): σ-interface vertical-velocity source carried into the RHS (without
    it a per-layer re-projection drops the vertical part of the previous correction).
    ``lam_init`` (N, L, H, W): warm start of the CG iteration.

    ``return_column``: return ``(u', v', u3, v3, z, lam, w)`` — the adjusted column ``u3``/``v3``
    ``(N, L, H, W)``, the layer-centre heights ``z`` [m] ASL (terrain-following: z_k = h + σ_k D),
    the detached multiplier ``lam`` and the corrected interface velocity
    ``w = w0 − (α²/D)·λσ`` [m/s-equivalent σ-flux] ``(N, L-1, H, W)``."""
    if u.shape != v.shape:
        raise ValueError(f"mass_project_mesh: u {tuple(u.shape)} and v {tuple(v.shape)} must match")
    L = int(n_layers)
    if L < 2:
        raise ValueError(f"mass_project_mesh: n_layers must be >= 2 for a 3-D solve, got {n_layers}")
    if float(dx) <= 0.0:
        raise ValueError(f"mass_project_mesh: dx must be > 0, got {dx}")
    h, w = int(u.shape[-2]), int(u.shape[-1])
    if min(h, w) < 8:
        raise ValueError(f"mass_project_mesh: grid {(h, w)} too small")

    uu, lead = _fold(u)
    vv, _ = _fold(v)
    uu, vv = uu.squeeze(1).float(), vv.squeeze(1).float()  # (N, H, W)
    n = uu.shape[0]
    ele = torch.broadcast_to(elevation_m, u.shape).reshape(n, 1, h, w).float() / float(dx)

    H0_t = (H0.float() if isinstance(H0, torch.Tensor) else torch.as_tensor(float(H0), device=uu.device)) / float(dx)
    # H0 is a single scalar or one value PER SAMPLE; every consumer below adds it to an
    # (N,1,1,1) per-sample terrain max, so (n,1,1,1) broadcasts unchanged.
    if H0_t.ndim > 0 and H0_t.numel() == n:
        H0_t = H0_t.reshape(n, 1, 1, 1)
    elif H0_t.numel() == 1:
        H0_t = H0_t.reshape(())
    else:
        raise ValueError(
            f"mass_project_mesh: H0 must be a scalar or one value per sample (numel {n}), got shape {tuple(H0_t.shape)}"
        )
    if isinstance(alpha, torch.Tensor):
        al = alpha.float()
        if al.ndim > 0 and al.numel() == n:
            al = al.reshape(n, 1, 1, 1)
        elif al.ndim > 0:
            al = torch.broadcast_to(al, (n, 1, h, w)).reshape(n, 1, h, w)
        else:
            al = al.reshape(1, 1, 1, 1)
    else:
        al = torch.full((1, 1, 1, 1), float(alpha), device=uu.device)
    vg_t = (
        vgrowth.float().reshape(())
        if isinstance(vgrowth, torch.Tensor)
        else torch.as_tensor(float(vgrowth), device=uu.device)
    )

    if u_col is None:
        u3 = uu.unsqueeze(1).expand(-1, L, -1, -1)
        v3 = vv.unsqueeze(1).expand(-1, L, -1, -1)
    else:
        if v_col is None:
            raise ValueError("mass_project_mesh: u_col and v_col must be given together")
        u3 = u_col.reshape(n, L, h, w).float()
        v3 = v_col.reshape(n, L, h, w).float()
        uu, vv = u3[:, 0], v3[:, 0]  # anchor the surface output at the column's own bottom layer
    w3 = None if w_col is None else w_col.reshape(n, L - 1, h, w).float()

    lam = _MassSolve3D.apply(
        u3,
        v3,
        w3,
        ele,
        al,
        H0_t,
        vg_t,
        L,
        int(iters),
        float(tol),
        None if lam_init is None else lam_init.detach(),
        diag,
    )

    if return_column:
        # the column geometry (differentiable) for the layer heights and the vertical velocity
        _dsig, _sig_e, sig_c = _sigma_geometry(L, vg_t, uu.device, torch.float32)
        z_top = ele.amax(dim=(-2, -1), keepdim=True) + H0_t
        D = (z_top - ele).clamp_min(1e-3)
    # output map: the centre value of the face-staggered correction the solve made divergence-free — the
    # operator's own x/y face fluxes (Fx/Fy, face metric slopes from 2-point h) averaged onto the centre.
    # The flux coefficients are rebuilt differentiably for it.
    flux_o, _D, _sig_c = _build_flux(ele, al, H0_t, L, vg_t)
    p_x, q_y = flux_o.fx(lam), flux_o.fy(lam)  # (N, L, H, W+1), (N, L, H+1, W)
    cx = 0.5 * (p_x[..., 1:] + p_x[..., :-1])
    cy = 0.5 * (q_y[..., 1:, :] + q_y[..., :-1, :])

    u_out = (uu - cx[:, 0]).reshape(*lead, h, w).to(u.dtype)
    v_out = (vv - cy[:, 0]).reshape(*lead, h, w).to(v.dtype)
    if not return_column:
        return u_out, v_out
    # the same correction at EVERY layer center (the k=0 slice reproduces u_out/v_out), FOLDED as (N, L, H, W)
    u3_adj, v3_adj = (u3 - cx).to(u.dtype), (v3 - cy).to(v.dtype)
    z_l = (ele + sig_c.view(1, -1, 1, 1) * D) * float(dx)  # (N, L, H, W) metres ASL
    hspc = (sig_c[1:] - sig_c[:-1]).view(1, -1, 1, 1)
    lam_sig = (lam[:, 1:] - lam[:, :-1]) / hspc
    w_adj = (0.0 if w3 is None else w3) - (al.square() / D) * lam_sig
    return u_out, v_out, u3_adj, v3_adj, z_l, lam.detach(), w_adj


def advect_step(
    u: torch.Tensor,
    v: torch.Tensor,
    dx: float,
    c: float | torch.Tensor = 0.5,
    speed_floor: float = 0.5,
    drag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One pseudo-time advection step ``u <- u - tau (u . grad) u`` — the momentum half
    of a Chorin-style projection iteration (pair with :func:`mass_project_mesh`:
    project, advect, re-project; the fixed point conserves mass AND first-order
    horizontal momentum, i.e. steady inviscid Euler without a turbulence closure).

    ``tau = c * dx / max(|U|, speed_floor)`` is the local CFL-scaled step: the air
    parcel is displaced a fixed FRACTION ``c`` of a pixel along its own streamline,
    so ``c`` is dimensionless and the update is uniformly bounded (no blow-up where
    the wind is strong, no dead zones where it is weak). ``c < 1`` keeps the interleaved
    iteration stable — this is a WEAK correction (a few rounds), not a time integration.
    Differentiable in ``u``, ``v`` and ``c`` (a 0-dim tensor ``c`` takes gradient).

    The advected gradients are first-order sign-selected one-sided (upwind) differences with
    replicate edges — the textbook monotone scheme: no dispersive oscillation, dissipation built
    in (numerical, flow-aligned).

    ``drag`` (optional, (..., H, W) or broadcastable, units 1/m) adds a surface-
    drag sink ``u <- u - tau * drag * |U| u`` inside the same pseudo-step —
    Rayleigh friction with quadratic law, ``drag = Cd / h_eff``.
    """
    uf, vf = u.float(), v.float()
    *lead, h, w = uf.shape
    u4 = uf.reshape(-1, 1, h, w)
    v4 = vf.reshape(-1, 1, h, w)

    def _grad(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
        bx = (fp[..., 1:-1, 1:-1] - fp[..., 1:-1, :-2]) / float(dx)
        fx = (fp[..., 1:-1, 2:] - fp[..., 1:-1, 1:-1]) / float(dx)
        by = (fp[..., 1:-1, 1:-1] - fp[..., :-2, 1:-1]) / float(dx)
        fy = (fp[..., 2:, 1:-1] - fp[..., 1:-1, 1:-1]) / float(dx)
        return torch.where(u4 > 0, bx, fx), torch.where(v4 > 0, by, fy)

    dudx, dudy = _grad(u4)
    dvdx, dvdy = _grad(v4)
    # + eps INSIDE the sqrt: sqrt'(0) is inf, and clamp_min zeroes the gradient where the value is
    # below the floor, so a cell at exactly zero wind evaluates 0 * inf = NaN in the BACKWARD pass
    # while the forward stays a healthy `speed_floor`. Zero cells are reachable (upsampled coarse
    # blocks / zero-filled forecast holes). Clamping after the sqrt still sets the magnitude floor.
    speed = torch.sqrt(u4.square() + v4.square() + 1e-12).clamp_min(float(speed_floor))
    cc = c if torch.is_tensor(c) else torch.as_tensor(float(c), device=uf.device, dtype=torch.float32)
    tau = cc * float(dx) / speed
    u_new = u4 - tau * (u4 * dudx + v4 * dudy)
    v_new = v4 - tau * (u4 * dvdx + v4 * dvdy)
    if drag is not None:
        # broadcast to the full input shape FIRST so extra lead dims (e.g. time) fold correctly
        d4 = torch.broadcast_to(drag, uf.shape).reshape(-1, 1, h, w)
        # STABILITY CLAMP: tau = c*dx/max(|U|,floor) cancels |U|, so the decrement c*dx*drag is
        # wind-speed independent. Past 1 it would REVERSE the wind and past 2 amplify it; capping it
        # below 1 changes nothing in a physical regime (drag 1 over 10 m gives ~0.15).
        _dec = (tau * d4 * speed).clamp_max(0.9)
        u_new = u_new - _dec * u4
        v_new = v_new - _dec * v4
    return u_new.reshape(*lead, h, w).to(u.dtype), v_new.reshape(*lead, h, w).to(v.dtype)


_KERNELS_COMPILED = False


def compile_solver_kernels(log=print) -> None:
    """torch.compile the solver's hot kernel, the SPD apply (~20 pointwise/pad ops, run up to
    ``proj3d_iters`` times per solve, forward AND implicit-diff backward). It is pure given its
    tensor arguments, so fusion changes nothing but memory traffic. Idempotent; called from
    build_phys_head_spec under ``phys_head.compile_solver``. (bf16 in the apply DIVERGES — the
    stretched column's coefficient dynamic range exceeds an 8-bit mantissa.)"""
    global _KERNELS_COMPILED
    if _KERNELS_COMPILED:
        return
    _Flux.apply = torch.compile(_Flux.apply)  # type: ignore[method-assign]
    _KERNELS_COMPILED = True
    log("[compile-phys] solver kernel compiled (_Flux.apply)")
