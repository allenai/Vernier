"""TIER-3b: TRUE 3-D terrain-following mass-consistent solve (``projection='mesh'``).

The meshed upgrade of :func:`vernier.physics.projection.mass_project_layers`. Where the
layers solve treats the sigma layers as FLAT in the PDE (terrain enters only through
the bottom no-flux forcing, curl only through one reinstated output metric term) and
runs on the periodic-mirror FFT, THIS solve keeps the full terrain-following metric
terms in the interior operator and uses real (open, non-periodic) lateral boundaries
— the two structural gaps to WindNinja's finite-element solve, now closed at the
cost of an iterative solve instead of an FFT.

Formulation. Minimize ``∫ |Δu_H|² + Δw²/α²`` subject to 3-D continuity, i.e. find
the potential ``λ`` with ``u' = u0 − ∇_H λ``, ``w' = w0 − α² ∂_z λ``. Weak form
(test functions ``φ`` vanishing on the open lateral boundaries; the no-flux ground
and rigid-lid conditions are natural):

    ∫ ∇_H φ·∇_H λ + α² φ_z λ_z dV  =  ∫ u0·∇_H φ + w0 φ_z dV .

Terrain-following coordinates ``σ = (z − h)/D`` with column depth
``D(x,y) = z_top − h`` and a FLAT ABSOLUTE LID ``z_top = max(h) + H0``, evaluated
per sample (``max(h)`` is the crop's own terrain maximum). H0 = clearance above the
highest terrain — recalibrate when switching modes. H0 may be one scalar for the batch
(the classic fitted lid) OR one value PER SAMPLE, which is what a PBLH-driven lid
(H0 from HRRR ``blh``) needs; both broadcast identically here.
Cartesian derivatives transform as ``φ_x|z = φ_x|σ + a φ_σ``,
``φ_y|z = φ_y|σ + b φ_σ``, ``φ_z = φ_σ / D`` with the metric slopes

    a = −(1 − σ) h_x / D ,   b = −(1 − σ) h_y / D ,   dV = D dσ dx dy .

The energy density then splits into THREE EXACT SQUARES

    D [ (λ_x + a λ_σ)² + (λ_y + b λ_σ)² + (α/D)² λ_σ² ]

so the discrete operator is assembled as ``A = Fxᵀ Wx Fx + Fyᵀ Wy Fy + Fσᵀ Wσ Fσ``
with staggered flux functionals (x-faces / y-faces / σ-interfaces) and diagonal
positive weights — SYMMETRIC POSITIVE (SEMI-)DEFINITE BY CONSTRUCTION, pinned to
definite by the lateral Dirichlet condition. The RHS rides the same functionals:
``b = Fxᵀ Wx u0_f + Fyᵀ Wy v0_f`` (+ ``Fσᵀ (h·w0)`` when the L2b vertical-velocity
carry supplies ``w0``) — the terrain forcing needs no separate bottom term, it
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

Solver: batched preconditioned conjugate gradients (Jacobi, or the flat-terrain
fast-Poisson preconditioner :class:`_FastPoisson`), matrix-free (the apply
is ~10 shift/pad ops), fp32, fixed iteration cap with a per-batch relative-residual
stop. Differentiability by IMPLICIT DIFF (:class:`_MassSolve3D`): the backward pass
solves the SAME SPD system once more with the incoming gradient as RHS (adjoint of
an SPD solve is itself), then routes coefficient gradients through a re-linearized
``b(θ) − A(θ)λ*`` vjp — O(1) memory in the iteration count, exact at the solve
tolerance. Gradients flow to ``u/v``, ``elevation``, ``alpha``, ``H0``, ``vgrowth``.

``alpha`` semantics match the layers mode (→0 flow-around / →∞ flow-over) and it
may be a float, a per-sample tensor — or, because nothing here is diagonalized in
Fourier space, a FULL SPATIAL FIELD ``(…, H, W)``: the spatially-varying stability
the FFT modes structurally cannot support.

Output: the BOTTOM-LAYER adjusted ``(u', v')`` at cell centers,
``u' = u0 − (λ_x + a λ_σ)|_{k=0}`` — the metric cross-term (the flow-around
deflection, hence curl) is part of the solution, not a bolt-on.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Callable, Iterator

import torch
import torch.nn.functional as F

from vernier.physics.projection import _fold

__all__ = ["advect_step", "compile_solver_kernels", "mass_project_mesh"]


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

    # --- the SPD apply + RHS + Jacobi diagonal ---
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
        σ-interfaces (the L2b carry — ∫ w0 φ_z dV discretizes to the raw interface
        difference of φ, i.e. the Fσ adjoint with weight h)."""
        uf = F.pad(u0, (1, 1, 0, 0), mode="replicate")
        uf = 0.5 * (uf[..., 1:] + uf[..., :-1])  # (N, L, H, W+1)
        vf = F.pad(v0, (0, 0, 1, 1), mode="replicate")
        vf = 0.5 * (vf[..., 1:, :] + vf[..., :-1, :])
        b = self.fx_T(self.w_fx * uf) + self.fy_T(self.w_fy * vf)
        if w0 is not None:
            h = (self.sig_c[1:] - self.sig_c[:-1]).view(1, -1, 1, 1)
            b = b + self.fs_T(h * w0)
        return b

    def jacobi_diag(self) -> torch.Tensor:
        """diag(A) from the PRINCIPAL (non-cross) terms — each cell appears in its
        two adjacent faces per direction with coefficient ±1 (x/y) or ±1/h (σ).
        The metric-term diagonal contribution is dropped (Jacobi needn't be exact)."""
        d = self.w_fx[..., 1:] + self.w_fx[..., :-1] + self.w_fy[..., 1:, :] + self.w_fy[..., :-1, :]
        h = (self.sig_c[1:] - self.sig_c[:-1]).view(1, -1, 1, 1)
        ws = self.w_sig / h.square()
        d = d.clone()
        d[:, 1:] += ws
        d[:, :-1] += ws
        return d.clamp_min(1e-8)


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

    # per-sample flat-column summary (mean depth, mean α²) — only the fast-Poisson
    # preconditioner reads it; the operator itself keeps the full spatial fields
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
    """FLAT-TERRAIN fast-Poisson preconditioner for the mesh operator: per sample, the
    operator with the column depth replaced by its tile mean ``D̄``, α² by its mean, and
    the metric cross-terms dropped. That operator is separable — DST-I in x and y
    (zero-Dirichlet lateral ghosts, exactly the operator's lateral BC) and, per
    horizontal wavenumber, a symmetric tridiagonal system in σ (rigid lid / no-flux
    ground) — so M⁻¹r = S (T_μ)⁻¹ S r costs two (H,H)/(W,W) matmuls per layer plus one
    batched 16-row Thomas sweep. SPD (a variable-free version of A), so CG stays CG and
    the implicit-diff adjoint uses it unchanged. Jacobi leaves the long-wave horizontal
    modes to CG (iterations ∝ tile width — the 144 px production solve never met tol
    in 200); this preconditioner removes them, so the count depends only on how far the
    terrain is from flat (synthetic 3 km relief, α 0.35: ~90 iterations to 1e-4 vs
    ~1700 for Jacobi, same solution to 1e-6)."""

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


PRECONDITIONERS = ("jacobi", "fastpoisson")


_CG_CAP_WARNED = False  # module-level: the cap warning is emitted once per process


@contextlib.contextmanager
def _solver_fp32(device_type: str) -> Iterator[None]:
    """Run the solve in true fp32 whatever the caller set: autocast off (a bf16 region would
    downcast the fast-Poisson DST matmuls) and matmul precision "highest" (train.py/validate.py set
    "high", i.e. TF32, which moved the prior by up to ~1e-2 m/s vs calibrate/eval's fp32). Every
    entrypoint — training, validation, calibration, prior evals — then computes the same prior."""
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
    precond: str = "jacobi",
) -> torch.Tensor:
    """Batched preconditioned CG on the SPD apply (``precond``: ``jacobi`` — the
    original diagonal — or ``fastpoisson``, :class:`_FastPoisson`). Fixed cap; each batch
    element FREEZES (step size 0, search direction kept) at the iteration its own relative
    residual first drops below tol, and the loop ends when every element is frozen — so an
    element's result is the one it gets solved alone, independent of its batch-mates (and so of
    the per-GPU batch size). Every element runs at least one iteration. ``x0`` warm-starts the
    iteration (momentum loop: the previous projection's multiplier — successive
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
    M: Callable[[torch.Tensor], torch.Tensor]
    if precond == "jacobi":
        Minv = 1.0 / flux.jacobi_diag()
        M = Minv.mul
    elif precond == "fastpoisson":
        M = _FastPoisson(flux)
    else:
        raise ValueError(f"proj3d precond must be one of {PRECONDITIONERS}, got {precond!r}")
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
        # device->host sync, and at the calibrated 200-iteration operating point this
        # branch runs on EVERY solve (forward AND adjoint) — the warning itself is
        # once per process.
        global _CG_CAP_WARNED
        if not _CG_CAP_WARNED and rel_b is not None:
            rel = float(rel_b.max())
            if rel > tol:
                _CG_CAP_WARNED = True
                warnings.warn(
                    f"[proj3d] CG hit its {int(iters)}-iteration cap with relative residual "
                    f"{rel:.2e} > tol {tol:.1e} — the solve is UNCONVERGED and the implicit-diff "
                    "gradient assumes it is not. Raise proj3d_iters, relax proj3d_tol, or set "
                    "proj3d_precond=fastpoisson.",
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
    precond: str = "jacobi",
) -> torch.Tensor:
    """:func:`_cg_impl` under :func:`_solver_fp32` (identical numerics on every entrypoint)."""
    with _solver_fp32(b.device.type):
        return _cg_impl(flux, b, iters, tol, x0=x0, diag=diag, precond=precond)


class _MassSolve3D(torch.autograd.Function):
    """Implicit-diff SPD solve: forward runs CG detached; backward solves the SAME
    system with the incoming gradient as RHS (A is symmetric), then routes
    coefficient/RHS gradients through one re-linearized vjp of ``b(θ) − A(θ)λ*``.
    O(1) memory in the iteration count."""

    @staticmethod
    def forward(
        ctx, u3, v3, w0, ele_px, alpha_t, H0_px, vg_t, L, iters, tol, lam_init=None, diag=None, precond="jacobi"
    ):
        # u3/v3 are FULL per-layer columns (N, L, H, W): the uniform-column caller
        # passes an expanded view; mo_init passes the log-profile-sheared column.
        # w0 (N, L-1, H, W) or None: σ-interface vertical source (L2b carry).
        # `diag` (a plain dict, no grad) collects FORWARD CG telemetry only — the
        # backward solve's iteration count is an implementation detail, not a metric.
        with torch.no_grad():
            flux, _D, _sig = _build_flux(ele_px, alpha_t, H0_px, L, vg_t)
            b = flux.rhs(u3, v3, w0)
            lam = _cg(flux, b, iters, tol, x0=lam_init, diag=diag, precond=precond)
        saved = (
            (u3, v3, ele_px, alpha_t, H0_px, vg_t, lam)
            if w0 is None
            else (u3, v3, ele_px, alpha_t, H0_px, vg_t, lam, w0)
        )
        ctx.save_for_backward(*saved)
        ctx.meta = (L, iters, tol, w0 is not None, precond)
        return lam

    @staticmethod
    def backward(ctx, grad_lam):  # type: ignore[override]
        L, iters, tol, has_w, precond = ctx.meta
        if has_w:
            u3, v3, ele_px, alpha_t, H0_px, vg_t, lam, w0 = ctx.saved_tensors
        else:
            u3, v3, ele_px, alpha_t, H0_px, vg_t, lam = ctx.saved_tensors
            w0 = None
        with torch.no_grad():
            flux, _D, _sig = _build_flux(ele_px, alpha_t, H0_px, L, vg_t)
            mu = _cg(flux, grad_lam, iters, tol, precond=precond)  # Aᵀ = A
        # residual re-linearization: grads of ⟨mu, b(θ) − A(θ)λ*⟩ w.r.t. θ
        need = ctx.needs_input_grad
        theta = (u3, v3, w0, ele_px, alpha_t, H0_px, vg_t)
        inputs, idx = [], []
        for i, t in enumerate(theta):
            if need[i] and t is not None:
                inputs.append(t)
                idx.append(i)
        grads: list[torch.Tensor | None] = [None] * 13  # + lam_init, diag, precond (non-differentiable)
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
    precond: str = "jacobi",
    surface_recon: str = "central",
    mo_init: bool = False,
    z0: torch.Tensor | None = None,
    d: torch.Tensor | None = None,
    mo_z_ref: float = 10.0,
    mo_blend: float | torch.Tensor = 1.0,
    l_mo: torch.Tensor | None = None,
    bl_mo: torch.Tensor | None = None,
    mo_stab_k: float | torch.Tensor = 0.0,
    dtemp: torch.Tensor | None = None,
    stab_dT0: float = 3.0,
    u_up: torch.Tensor | None = None,
    v_up: torch.Tensor | None = None,
    z_up: float = 80.0,
    u_col: torch.Tensor | None = None,
    v_col: torch.Tensor | None = None,
    w_col: torch.Tensor | None = None,
    lam_init: torch.Tensor | None = None,
    return_lam: bool = False,
    return_layers: bool = False,
    return_w: bool = False,
    diag: dict | None = None,
) -> tuple[torch.Tensor, ...]:
    """TRUE 3-D terrain-following mass-consistent adjustment — the ``projection='mesh'``
    mode. Returns the SURFACE-layer adjusted ``(u', v')`` (module docstring for the
    formulation, discretization, and BCs).

    Shapes/units: ``u``/``v`` any ``(..., H, W)`` [m/s]; ``elevation_m``
    broadcastable [m]; ``dx`` [m]. ``H0`` = lid clearance ABOVE THE HIGHEST TERRAIN
    in the crop [m] (float, 0-dim tensor, or a PER-SAMPLE tensor with
    ``numel == folded batch`` — the latter is what a PBLH-driven lid needs). ``alpha`` a float, 0-dim tensor,
    per-sample tensor (numel == folded batch), or a FULL SPATIAL FIELD broadcastable
    to ``(N, 1, H, W)`` — spatially-varying stability is supported (nothing is
    diagonalized in Fourier space). ``vgrowth`` as in the layers mode. ``iters``/
    ``tol``: CG cap and relative-residual stop. ``precond``: ``jacobi`` (original) or
    ``fastpoisson`` (:class:`_FastPoisson` — converges in ~tens of iterations where
    Jacobi needs ~1000+ at 144 px; same solution). ``surface_recon``: how the cell-centre
    output wind is rebuilt from λ. ``central`` (default, legacy) = centred λ differences +
    the metric slope from CENTRED h differences — zero at a 1-px crest/thalweg, so the
    crest pixel misses its metric compensation while its neighbours over-compensate (a
    2Δx spike with reversed neighbours on 100 m DEM crests). ``face`` = the mean of the
    operator's own two face corrections ``½(Fxλ[i−½] + Fxλ[i+½])`` (same λ, same cost):
    the centre value of the exactly divergence-free face field, no 1-px artefact. Differentiable in u, v, elevation,
    alpha, H0, vgrowth via implicit diff (O(1) memory in iters; backward = one more
    CG solve). Cost: ~iters × 10 shift ops on (N, L, H, W) fp32.

    ``mo_init``: Monin-Obukhov LOG-PROFILE vertical initialization (the WindNinja
    ``initialize.cpp`` column, neutral). False (default) fills every layer with the
    input wind (byte-identical to the original uniform column). True scales the wind
    at each layer-center AGL height ``z_k(x,y) = σ_c[k]·D(x,y)·dx`` by the neutral
    log law ``ln((z_k − d)₊ + z0)/z0) / ln((z_ref + z0)/z0)`` — the SAME height
    convention as ``projection._mo_profile_factors`` (``z_ref`` is already above the
    local zero-plane, so ``d`` is NOT re-subtracted in the reference denominator) but
    with PER-PIXEL layer heights (the mesh's column depth varies with terrain, unlike
    the flat layers mode). The divergence source becomes height-varying — a
    realistically sheared column, and with directional input shear a curl source the
    uniform column cannot express. Output stays anchored at the ``z_ref`` input wind.
    Needs ``z0`` [m] (``d`` optional, defaults 0), broadcastable to the wind.

    ``mo_blend``: shear DOSE — ``U_eff = U10 + mo_blend·(U_col − U10)``. 1.0 = the
    full profile; 0.0 = the uniform column exactly (mo_init inert). The full profile
    multiplies upper-layer winds 2-3x over rough terrain, which measured as S-ratio
    ~1.6 / skill −0.35 uncalibrated — and NO other scalar controls that amplitude
    (h_b/rough_gamma shape the surface ratio, not the column), so the dose needs its
    own dial. Differentiable (a tensor mo_blend takes gradient).

    ``mo_stab_k`` (+ ``dtemp``, ``stab_dT0``): the MO-Psi analogue — bends the dose
    by stability, ``blend_eff = mo_blend·exp(mo_stab_k·tanh(−dtemp/dT0))``: stable
    air (dtemp = skin_t − t2m < 0) shears MORE, unstable mixes the column flat.
    ``dtemp`` may be a FULL FIELD (per-pixel dose — supported because nothing here is
    Fourier-diagonalized). 0 / no dtemp = neutral dose (byte-identical).

    ``u_up``/``v_up`` (+ ``z_up``): a SECOND wind level (e.g. HRRR 80 m) makes the
    column VEER — magnitude and DIRECTION linearly interpolated in log-height between
    the ``z_ref`` and ``z_up`` anchors, log-law growth with the upper direction above.
    Directional shear with height is a surface-curl source a unidirectional column
    structurally cannot express (the WindNinja wxModel-initialization gap). The dose
    applies to the full vector deviation, veer included.

    ``u_col``/``v_col``: an EXPLICIT per-layer column ``(..., L, H, W)`` (folded to
    ``(N, L, H, W)``) that OVERRIDES the mo_init/uniform column entirely — the L2
    momentum hook: advect the layered field outside, re-project it here. The 2-D
    ``u``/``v`` args are then used only for lead-shape/dtype; the surface output and
    the ``return_layers`` field are both anchored at the column's own bottom layer.
    ``return_layers`` + ``return_lam`` together append ``lam`` as a sixth output.
    ``w_col`` (N, L-1, H, W): σ-interface vertical-velocity source carried into the
    RHS (the L2b momentum bookkeeping — without it, per-layer re-projection drops the
    vertical part of the previous correction and the loop amplifies). ``return_w``
    appends the corrected interface w' = w0 − (α²/D)·λσ [m/s-equivalent σ-flux] as
    the LAST output (after lam if both are requested)."""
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
    # H0 may be a single scalar (the classic fitted lid) OR one value PER SAMPLE — the
    # PBLH-driven lid (H0 from HRRR blh) needs the latter, and every consumer below adds
    # H0 to an (N,1,1,1) per-sample terrain max, so (n,1,1,1) broadcasts unchanged.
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

    if mo_init and u_col is None:
        if z0 is None:
            raise ValueError("mass_project_mesh: mo_init=True needs the roughness z0 field")
        # per-pixel layer-center AGL heights from the σ geometry (metres)
        _dsig_i, _sig_e_i, sig_c_i = _sigma_geometry(L, vg_t, uu.device, torch.float32)
        z_top_i = ele.amax(dim=(-2, -1), keepdim=True) + H0_t
        D_i = (z_top_i - ele).clamp_min(1e-3)  # (N, 1, H, W) [px]
        zc_m = sig_c_i.view(1, -1, 1, 1) * D_i * float(dx)  # (N, L, H, W) [m]
        z0b = torch.broadcast_to(z0, u.shape).reshape(n, 1, h, w).float().clamp_min(1e-6)
        db = (
            torch.broadcast_to(d, u.shape).reshape(n, 1, h, w).float().clamp_min(0.0)
            if d is not None
            else torch.zeros_like(z0b)
        )
        if l_mo is not None:
            # Path A component 2: WindNinja's Monin-Obukhov SIMILARITY profile —
            # the non-neutral column (stable nights shear hard, convective days mix
            # flat), per-pixel L from the WN energy budget (vernier/physics/wn_profile).
            from vernier.physics.wn_profile import mo_psi_factor

            lb = torch.broadcast_to(l_mo, (n, 1, h, w)).reshape(n, 1, h, w).float()
            blb = torch.broadcast_to(bl_mo, (n, 1, h, w)).reshape(n, 1, h, w).float() if bl_mo is not None else None
            p = mo_psi_factor(zc_m, z0b, db, lb, z_ref=float(mo_z_ref), bl_height=blb)  # (N, L, H, W)
        else:
            z_eff = (zc_m - db).clamp_min(0.0) + z0b
            zr_eff = float(mo_z_ref) + z0b  # z_ref already above the zero-plane (do NOT subtract d)
            p = torch.log(z_eff / z0b) / torch.log(zr_eff / z0b).clamp_min(1e-3)  # (N, L, H, W)
        u_ref = uu.unsqueeze(1)  # (N, 1, H, W)
        v_ref = vv.unsqueeze(1)
        if u_up is not None and v_up is not None:
            # VEERING column from a second wind level (z_up, e.g. HRRR 80 m): the
            # WindNinja-wxModel-style directional shear a single level cannot give.
            # Piecewise in height (continuous at both anchors):
            #   z <= z_ref          : U10 · p(z)                (log-law reduction)
            #   z_ref < z <= z_up   : linear-in-log VECTOR interpolation U10 -> U_up
            #                         (magnitude AND direction from the data)
            #   z > z_up            : U_up · p(z)/p(z_up)       (log-law growth, upper direction)
            uub = torch.broadcast_to(u_up, u.shape).reshape(n, 1, h, w).float()
            vub = torch.broadcast_to(v_up, u.shape).reshape(n, 1, h, w).float()
            z_up_eff = (float(z_up) - db).clamp_min(0.0) + z0b
            p_zup = (torch.log(z_up_eff / z0b) / torch.log(zr_eff / z0b).clamp_min(1e-3)).clamp_min(1e-3)
            wlin = (torch.log(zc_m.clamp_min(1e-3) / float(mo_z_ref)) / math.log(float(z_up) / float(mo_z_ref))).clamp(
                0.0, 1.0
            )
            u_mid = (1.0 - wlin) * u_ref + wlin * uub
            v_mid = (1.0 - wlin) * v_ref + wlin * vub
            above = zc_m > float(z_up)
            below = zc_m <= float(mo_z_ref)
            u_prof = torch.where(above, uub * (p / p_zup), torch.where(below, u_ref * p, u_mid))
            v_prof = torch.where(above, vub * (p / p_zup), torch.where(below, v_ref * p, v_mid))
        else:
            u_prof = u_ref * p
            v_prof = v_ref * p
        # shear DOSE (0 = uniform column, 1 = full profile), optionally bent by
        # stability (the MO-Psi analogue): stable air (dtemp < 0) shears MORE.
        blend: float | torch.Tensor = mo_blend.float() if isinstance(mo_blend, torch.Tensor) else float(mo_blend)
        k_stab = mo_stab_k.float() if isinstance(mo_stab_k, torch.Tensor) else float(mo_stab_k)
        if dtemp is not None and (isinstance(k_stab, torch.Tensor) or k_stab != 0.0):
            dt_f = torch.broadcast_to(dtemp, u.shape).reshape(n, 1, h, w).float()
            blend = blend * torch.exp(k_stab * torch.tanh(-dt_f / float(stab_dT0)))
        if isinstance(blend, torch.Tensor) or blend != 1.0:
            u3 = u_ref + blend * (u_prof - u_ref)
            v3 = v_ref + blend * (v_prof - v_ref)
        else:
            u3, v3 = u_prof, v_prof
    else:
        u3 = uu.unsqueeze(1).expand(-1, L, -1, -1)
        v3 = vv.unsqueeze(1).expand(-1, L, -1, -1)

    if u_col is not None:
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
        str(precond),
    )

    # output map at the BOTTOM-layer centers: u' = u0 − (λ_x + a λ_σ)|k=0, evaluated
    # at cell centers (central differences with the same zero-Dirichlet ghosts).
    # Rebuild the (differentiable) geometry for the output metric coefficient.
    _dsig, _sig_e, sig_c = _sigma_geometry(L, vg_t, uu.device, torch.float32)
    z_top = ele.amax(dim=(-2, -1), keepdim=True) + H0_t
    D = (z_top - ele).clamp_min(1e-3)
    if surface_recon not in ("central", "face"):
        raise ValueError(f"mass_project_mesh: surface_recon must be central|face, got {surface_recon!r}")
    if surface_recon == "face":
        # centre value of the face-staggered correction the solve made divergence-free: average the
        # operator's own x/y face fluxes (Fx/Fy, face metric slopes from 2-point h) onto the centre
        flux_o, _Do, _so = _build_flux(ele, al, H0_t, L, vg_t)
        p_x, q_y = flux_o.fx(lam), flux_o.fy(lam)  # (N, L, H, W+1), (N, L, H+1, W)
        cx = 0.5 * (p_x[..., 1:] + p_x[..., :-1])
        cy = 0.5 * (q_y[..., 1:, :] + q_y[..., :-1, :])
    lam0 = lam[:, 0:1]  # (N, 1, H, W)
    lp = F.pad(lam0, (1, 1))
    lam_x = 0.5 * (lp[..., 2:] - lp[..., :-2])
    lp = F.pad(lam0, (0, 0, 1, 1))
    lam_y = 0.5 * (lp[..., 2:, :] - lp[..., :-2, :])
    ls0 = _dsigma_centers(lam, sig_c)[:, 0:1]
    ele_px_pad = F.pad(ele, (1, 1, 0, 0), mode="replicate")
    hx_c = 0.5 * (ele_px_pad[..., 2:] - ele_px_pad[..., :-2])
    hy_c = 0.5 * (
        F.pad(ele, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(ele, (0, 0, 1, 1), mode="replicate")[..., :-2, :]
    )
    one_m_s0 = 1.0 - sig_c[0]  # tensor-safe (vgrowth may carry grad)
    a_c = -one_m_s0 * hx_c / D
    b_c = -one_m_s0 * hy_c / D
    du = (lam_x + a_c * ls0).squeeze(1)
    dv = (lam_y + b_c * ls0).squeeze(1)
    if surface_recon == "face":
        du, dv = cx[:, 0], cy[:, 0]

    u_out = (uu - du).reshape(*lead, h, w).to(u.dtype)
    v_out = (vv - dv).reshape(*lead, h, w).to(v.dtype)
    if return_layers:
        # FULL 3-D adjusted field: the same correction evaluated at EVERY layer center
        # (the k=0 slice reproduces u_out/v_out). Returned FOLDED as (N, L, H, W) plus
        # the physical layer-center heights z[m] ASL (terrain-following: z_k = h + sig_k D).
        lp_l = F.pad(lam, (1, 1))
        lam_x_l = 0.5 * (lp_l[..., 2:] - lp_l[..., :-2])
        lp_l = F.pad(lam, (0, 0, 1, 1))
        lam_y_l = 0.5 * (lp_l[..., 2:, :] - lp_l[..., :-2, :])
        ls_l = _dsigma_centers(lam, sig_c)
        coef = -(1.0 - sig_c.view(1, -1, 1, 1))
        a_l = coef * hx_c / D
        b_l = coef * hy_c / D
        if surface_recon == "face":
            u3_adj, v3_adj = (u3 - cx).to(u.dtype), (v3 - cy).to(v.dtype)
        else:
            u3_adj = (u3 - (lam_x_l + a_l * ls_l)).to(u.dtype)
            v3_adj = (v3 - (lam_y_l + b_l * ls_l)).to(v.dtype)
        z_l = (ele + sig_c.view(1, -1, 1, 1) * D) * float(dx)  # (N, L, H, W) metres ASL
        outs = [u_out, v_out, u3_adj, v3_adj, z_l]
        if return_lam:
            outs.append(lam.detach())
        if return_w:
            hspc = (sig_c[1:] - sig_c[:-1]).view(1, -1, 1, 1)
            lam_sig = (lam[:, 1:] - lam[:, :-1]) / hspc
            w_adj = (0.0 if w3 is None else w3) - (al.square() / D) * lam_sig
            outs.append(w_adj)
        return tuple(outs)
    if return_w:
        # sig_c / D already rebuilt (differentiably) for the output map above — reuse them
        hspc = (sig_c[1:] - sig_c[:-1]).view(1, -1, 1, 1)
        lam_sig = (lam[:, 1:] - lam[:, :-1]) / hspc
        w_adj = (0.0 if w3 is None else w3) - (al.square() / D) * lam_sig
        if return_lam:
            return u_out, v_out, lam.detach(), w_adj
        return u_out, v_out, w_adj
    if return_lam:
        return u_out, v_out, lam.detach()
    return u_out, v_out


def advect_step(
    u: torch.Tensor,
    v: torch.Tensor,
    dx: float,
    c: float | torch.Tensor = 0.5,
    speed_floor: float = 0.5,
    visc: float = 0.0,
    scheme: str = "central",
    drag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One pseudo-time advection step ``u <- u - tau (u . grad) u`` — the momentum half
    of a Chorin-style projection iteration (pair with :func:`mass_project_mesh`:
    project, advect, re-project; the fixed point conserves mass AND first-order
    horizontal momentum, i.e. steady inviscid Euler without a turbulence closure).

    ``tau = c * dx / max(|U|, speed_floor)`` is the local CFL-scaled step: the air
    parcel is displaced a fixed FRACTION ``c`` of a pixel along its own streamline,
    so ``c`` is dimensionless and the update is uniformly bounded (no blow-up where
    the wind is strong, no dead zones where it is weak). Central differences with
    replicate edges; ``c < 1`` keeps the interleaved iteration stable — this is a
    WEAK correction (1-3 iterations), not a time integration. Differentiable in
    ``u``, ``v`` and ``c`` (a 0-dim tensor ``c`` takes gradient for calibration).

    WindNinja's momentum option outsources this physics to an OpenFOAM simpleFoam
    RANS case (kEpsilon + SIMPLE + re-meshing retries); this is the differentiable,
    mesh-free counterpart for the first-order inertial effects (lee asymmetry,
    windward pile-up) — deliberately NOT a separation/turbulence model.

    ``scheme="upwind"`` replaces the central differences of the ADVECTED gradients
    with first-order sign-selected one-sided differences — the textbook monotone
    scheme: no dispersive oscillation, dissipation built in (numerical, flow-
    aligned). ``scheme="mc"`` is the second-order alternative: a monotonized-central
    (van Leer) limited slope — 2nd-order where smooth, limited at extrema, less
    dissipative than upwind (recovers amplitude, trades some of upwind's placement
    protection). Central differences remain the default (byte-identical legacy).

    ``drag`` (optional, (..., H, W) or broadcastable, units 1/m) adds a surface-
    drag sink ``u <- u - tau * drag * |U| u`` inside the same pseudo-step —
    Rayleigh friction with quadratic law, ``drag = Cd / h_eff``. Transported air
    then decelerates dynamically over rough patches (the fetch/IBL mechanism)
    instead of only feeling roughness through the static log-profile factor.

    ``scheme="dragonly"`` skips the advection term entirely and applies ONLY the drag sink (and
    ``visc`` if set): with ``tau = c dx / |U|`` the decrement is the fixed, speed-independent fraction
    ``c dx drag`` per round, so the iteration becomes "mass-consistent solve + roughness-scaled
    friction, re-projected" with no inertial transport (no fetch / lee asymmetry, but also none of
    the advection step's erosion of the potential-flow crest speed-up). Solver key ``mdrag<N>``.

    ``visc > 0`` adds an algebraic (zero-equation) eddy-viscosity closure — the L3
    rung. NB RECIPES SHIP ``visc = 0`` (retired 2026-08-17, re-verified 2026-08-18):
    it measured null at every momentum depth once the wall-drag depth was corrected,
    because monotone upwind's own numerical diffusion already dominates it by one to
    two orders of magnitude. Kept for reproducing archived runs. Mechanically: Smagorinsky horizontal diffusion ``nu_t = (visc * dx)^2 |S|`` with ``|S|``
    the resolved strain-rate magnitude, applied as one explicit diffusion sub-step
    with the same local ``tau``. ``visc`` is the dimensionless Smagorinsky constant
    (physical range ~0.1-0.2); the diffusion number is clamped at 0.25 for
    unconditional explicit stability. Turns truncated inviscid Euler into steady
    RANS with a zero-equation closure: it damps the dispersive over-transport of
    pure advection where the strain is large and does nothing in uniform flow.
    """
    uf, vf = u.float(), v.float()
    *lead, h, w = uf.shape
    u4 = uf.reshape(-1, 1, h, w)
    v4 = vf.reshape(-1, 1, h, w)

    def _minmod3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # minmod of three: 0 where signs disagree, else the smallest magnitude with the common sign
        sgn = torch.sign(a)
        agree = (torch.sign(b) == sgn) & (torch.sign(c) == sgn)
        m = torch.minimum(a.abs(), torch.minimum(b.abs(), c.abs()))
        return torch.where(agree, sgn * m, torch.zeros_like(a))

    def _grad(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _grad_s(f, scheme)

    def _grad_s(f: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
        fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
        if scheme == "central":
            # fused expression, NOT 0.5*(bx+fx): keeps legacy central runs bit-identical
            gx = 0.5 * (fp[..., 1:-1, 2:] - fp[..., 1:-1, :-2]) / float(dx)
            gy = 0.5 * (fp[..., 2:, 1:-1] - fp[..., :-2, 1:-1]) / float(dx)
            return gx, gy
        bx = (fp[..., 1:-1, 1:-1] - fp[..., 1:-1, :-2]) / float(dx)
        fx = (fp[..., 1:-1, 2:] - fp[..., 1:-1, 1:-1]) / float(dx)
        by = (fp[..., 1:-1, 1:-1] - fp[..., :-2, 1:-1]) / float(dx)
        fy = (fp[..., 2:, 1:-1] - fp[..., 1:-1, 1:-1]) / float(dx)
        if scheme == "upwind":
            return torch.where(u4 > 0, bx, fx), torch.where(v4 > 0, by, fy)
        # mc: monotonized-central (van Leer) limited slope — 2nd-order in smooth regions,
        # slope-limited at extrema; less numerical dissipation than 1st-order upwind.
        gx = _minmod3(2.0 * bx, 0.5 * (bx + fx), 2.0 * fx)
        gy = _minmod3(2.0 * by, 0.5 * (by + fy), 2.0 * fy)
        return gx, gy

    if scheme not in ("central", "upwind", "mc", "dragonly"):
        raise ValueError(f"advect_step scheme must be 'central', 'upwind', 'mc' or 'dragonly', got {scheme!r}")
    # dragonly: no transport term, so gradients are only needed for the (optional) Smagorinsky
    # strain below, taken with the upwind stencil so a dragonly + visc combination is well defined.
    if scheme != "dragonly":
        dudx, dudy = _grad(u4)
        dvdx, dvdy = _grad(v4)
    elif float(visc) > 0.0:
        dudx, dudy = _grad_s(u4, "upwind")
        dvdx, dvdy = _grad_s(v4, "upwind")
    # + eps INSIDE the sqrt, for the same reason the Smagorinsky strain below does it:
    # sqrt'(0) is inf, and clamp_min zeroes the gradient where the value is below the
    # floor, so a cell at exactly zero wind evaluates 0 * inf = NaN in the BACKWARD pass
    # while the forward stays a healthy `speed_floor`. Zero cells are reachable
    # (upsampled HRRR blocks / zero-filled forecast holes). Observed in the wild: one
    # poisoned step out of ~1800 killed a run, with grad_total_norm going NaN one step
    # before the loss did. Clamping after the sqrt still sets the magnitude floor.
    speed = torch.sqrt(u4.square() + v4.square() + 1e-12).clamp_min(float(speed_floor))
    cc = c if torch.is_tensor(c) else torch.as_tensor(float(c), device=uf.device, dtype=torch.float32)
    tau = cc * float(dx) / speed
    if scheme == "dragonly":
        u_new, v_new = u4, v4
    else:
        u_new = u4 - tau * (u4 * dudx + v4 * dudy)
        v_new = v4 - tau * (u4 * dvdx + v4 * dvdy)
    if drag is not None:
        # broadcast to the full input shape FIRST so extra lead dims (e.g. time) fold correctly
        d4 = torch.broadcast_to(drag, uf.shape).reshape(-1, 1, h, w)
        # STABILITY CLAMP (2026-08-18): the viscosity sub-step below clamps its diffusion
        # number, this one had no limit — so an over-strength drag could drive the decrement
        # past 1, REVERSING the wind, and past 2, amplifying it (a mis-scaled drag once blew
        # a run to -1.9e6 skill). tau = c*dx/max(|U|,floor) cancels |U|, so the decrement is
        # c*dx*drag*Cd/h and is wind-speed independent; capping it below 1 is bit-identical
        # in every physical regime (drag=1 over 10 m gives ~0.15) and only bites on misuse.
        _dec = (tau * d4 * speed).clamp_max(0.9)
        u_new = u_new - _dec * u4
        v_new = v_new - _dec * v4
    if float(visc) > 0.0:
        # L3 Smagorinsky closure: nu_t = (Cs dx)^2 |S|, |S| = sqrt(2 Sij Sij) of the
        # pre-advection field (gradients reused). Explicit 5-point diffusion with the
        # diffusion number tau*nu/dx^2 clamped for stability regardless of local strain.
        s12 = 0.5 * (dudy + dvdx)
        # + eps inside the sqrt: at exactly-zero strain sqrt'(0) is inf and the backward
        # pass would produce NaN gradients (uniform-flow patches are common in calm scenes)
        smag = torch.sqrt(2.0 * (dudx.square() + dvdy.square()) + 4.0 * s12.square() + 1e-12)
        nu = (float(visc) * float(dx)) ** 2 * smag
        dnum = (tau * nu / float(dx) ** 2).clamp_max(0.25)

        def _lap(f: torch.Tensor) -> torch.Tensor:
            fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
            return fp[..., 1:-1, 2:] + fp[..., 1:-1, :-2] + fp[..., 2:, 1:-1] + fp[..., :-2, 1:-1] - 4.0 * f

        u_new = u_new + dnum * _lap(u4)
        v_new = v_new + dnum * _lap(v4)
    return u_new.reshape(*lead, h, w).to(u.dtype), v_new.reshape(*lead, h, w).to(v.dtype)


_KERNELS_COMPILED = False


def compile_solver_kernels(log=print) -> None:
    """torch.compile the solver's two hot kernels: the SPD apply (~20 pointwise/pad ops,
    run ``proj3d_iters`` times per solve, forward AND implicit-diff backward) and
    :func:`advect_step` (the momentum half-step). Both are pure given their tensor
    arguments, so fusion changes nothing but memory traffic — measured on the 240px
    fsmom2 production shape: bit-identical output, finite gradients, step time -55%
    (A100) / -65% (B200); ~1-2 min inductor warmup on the first step per shape.
    Idempotent; called from build_phys_head_spec under ``phys_head.compile_solver``.
    (bf16 in the apply was probed and DIVERGES — the stretched column's coefficient
    dynamic range exceeds an 8-bit mantissa; do not retry casually.)"""
    global _KERNELS_COMPILED, advect_step
    if _KERNELS_COMPILED:
        return
    _Flux.apply = torch.compile(_Flux.apply)  # type: ignore[method-assign]
    advect_step = torch.compile(advect_step)
    _KERNELS_COMPILED = True
    log("[compile-phys] solver kernels compiled (_Flux.apply + advect_step)")
