"""Mass-consistent projection — the differentiable replacement for WindNinja's
conservation-of-mass solve (wiki/prior.md).

* Divergence symbol MATCHES ``vernier.metrics.CurlDivLoss`` (central diff, kernel
  [-1/2, 0, 1/2], pixel units), so the spectral solve zeroes the interior central-
  difference divergence to fp — except the null modes (k=0 and Nyquist checkerboards,
  invisible to the stencil, left untouched).
* Tiles are NOT periodic: the fluctuation (per-slice mean flow removed first) is mirror-
  extended to (2H, 2W) with free-slip parities (u odd across x / even across y; v the
  reverse). That parity class is closed under the projection, so the operator is idempotent
  to fp precision — unlike pad-and-crop, which leaks seam flow on every apply.
* ``weight`` picks the constraint: ``None`` -> plain div-free Helmholtz-Leray; a positive
  map W -> project (Wu, Wv) onto div-free, return u'=q'/W. The depth mode W=H0-h_rel keeps
  terrain-forced divergence (the true 10 m div is -dw/dz, not 0) while killing the spurious
  divergence the roughness ratio injects at transitions.
* ``div_source`` sets a nonzero target divergence S (default 0) — the alternative to the
  depth trick: keep weight=None and add back only S=c(u.∇h)/H (linear when built from the
  smooth pre-adjustment wind).
* ``mass_project_layers`` (tier-2, MATHEW/NUATMOS-family): L terrain-following layers under
  a lid; ``alpha`` sets vertical (flow-over) vs horizontal (flow-around) escape of blocked
  mass — the terrain-channeled curl the single-layer projections structurally cannot make.

fp32, linear, differentiable (FFTs backprop). The wind z-score is isotropic (shared sigma,
zero mean), so projecting in z- or physical space differs only by a shared scalar — pass
either, but both components in the same one.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _central_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=dtype, device=device)
    return kx.view(1, 1, 1, 3), kx.view(1, 1, 3, 1)


def _fold(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """(..., H, W) -> (N, 1, H, W) with the leading shape remembered."""
    *lead, h, w = t.shape
    return t.float().reshape(-1, 1, h, w), tuple(lead)


def central_divergence(u: torch.Tensor, v: torch.Tensor, pad: bool = True) -> torch.Tensor:
    """Central-difference divergence in PIXEL units (multiply by 1/dx for
    physical), stencil-identical to ``CurlDivLoss._grad_ops``. ``pad=True``
    (default) reflect-pads by 1 so the output keeps H x W; ``pad=False``
    returns the crop-valid ``(H-2, W-2)`` interior exactly like the loss."""
    uu, lead = _fold(u)
    vv, _ = _fold(v)
    kx, ky = _central_kernels(uu.device, uu.dtype)
    if pad:
        uu = F.pad(uu, (1, 1, 1, 1), mode="reflect")
        vv = F.pad(vv, (1, 1, 1, 1), mode="reflect")
    div = F.conv2d(uu, kx)[..., 1:-1, :] + F.conv2d(vv, ky)[..., :, 1:-1]
    return div.reshape(*lead, *div.shape[-2:])


def _central_dx(f: torch.Tensor) -> torch.Tensor:
    """Reflect-boundary central x-derivative, shape-preserving (pixel units)."""
    ff, lead = _fold(f)
    kx, _ = _central_kernels(ff.device, ff.dtype)
    out = F.conv2d(F.pad(ff, (1, 1, 0, 0), mode="reflect"), kx)
    return out.reshape(*lead, *out.shape[-2:])


def _central_dy(f: torch.Tensor) -> torch.Tensor:
    """Reflect-boundary central y-derivative, shape-preserving (pixel units)."""
    ff, lead = _fold(f)
    _, ky = _central_kernels(ff.device, ff.dtype)
    out = F.conv2d(F.pad(ff, (0, 0, 1, 1), mode="reflect"), ky)
    return out.reshape(*lead, *out.shape[-2:])


def _mirror_extend(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Free-slip parity extension to (2H, 2W): u odd in x / even in y,
    v even in x / odd in y (half-sample symmetry via flip-and-concat)."""
    u_e = torch.cat([u, -u.flip(-1)], dim=-1)
    u_e = torch.cat([u_e, u_e.flip(-2)], dim=-2)
    v_e = torch.cat([v, v.flip(-1)], dim=-1)
    v_e = torch.cat([v_e, -v_e.flip(-2)], dim=-2)
    return u_e, v_e


def _even_extend(s: torch.Tensor) -> torch.Tensor:
    """EVEN-in-both-axes reflection to (2H, 2W). A divergence field carries the
    parity of ``div`` of the free-slip velocity extension — ∂ₓ(u_e) is even in x
    (derivative of the odd-x u_e) and even in y, ∂_y(v_e) likewise even/even — so
    a prescribed target divergence must be mirrored with NO sign flip on either
    seam to live in the same spectral basis as ``rhs`` below."""
    s_e = torch.cat([s, s.flip(-1)], dim=-1)
    s_e = torch.cat([s_e, s_e.flip(-2)], dim=-2)
    return s_e


def mass_project(
    u: torch.Tensor,
    v: torch.Tensor,
    weight: torch.Tensor | None = None,
    div_source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a wind pair onto ``{div(W u') = S}`` (central-difference
    divergence; see the module docstring for boundary semantics and null modes).
    With the default ``div_source=None`` the target is ``S = 0`` (the plain
    div-free projection); pass a field to project onto a PRESCRIBED divergence
    instead — the same one-pass linear solve, ``phi = (div q - S) / lam``.

    ``div_source`` is the target divergence OF THE PROJECTED FIELD, in the
    projection's own metric and PIXEL units (i.e. ``central_divergence`` units,
    = dx x physical divergence): ``div(u') = S`` in unit mode (``weight=None``),
    ``div(W u') = S`` in the depth-weighted mode. Its DC/null-mode content is
    dropped (``inv`` zeroes ``k=0`` and the Nyquist checkerboards) — you cannot
    prescribe a net through-tile divergence, only its spatial structure, which is
    exactly right for an orographic source (up- and down-slope flux ~cancel over
    a tile). Physically S encodes the terrain-forced 2-D divergence the tight
    div-free filter would otherwise remove with the roughness junk: near-surface
    horizontal divergence over a slope is ``-dw/dz`` with ``w ~ u.∇h``, so
    ``S = c.(u.∇h)/H`` puts back ONLY the orographic component (see
    ``vernier.physics.prior``) — resolving the depth-mode H0 dilemma (loosening H0
    released everything, junk included) by keeping the filter tight and
    reinstating the physically-known part explicitly.

    Shapes: ``u``/``v`` any ``(..., H, W)`` (leading dims folded); ``weight`` and
    ``div_source`` broadcastable to them (``weight`` strictly positive where
    used, or ``None`` for the unit Helmholtz-Leray mode). Cost: one rfft2/irfft2
    round on the doubled domain — microseconds on GPU, ~1 ms on CPU at 256-320
    px."""
    if u.shape != v.shape:
        raise ValueError(f"mass_project: u {tuple(u.shape)} and v {tuple(v.shape)} must match")
    h, w = int(u.shape[-2]), int(u.shape[-1])
    if min(h, w) < 8:
        raise ValueError(f"mass_project: grid {(h, w)} too small")
    uu, lead = _fold(u)
    vv, _ = _fold(v)
    ww = None
    if weight is not None:
        ww = torch.broadcast_to(weight.float(), u.shape).reshape(-1, 1, h, w).clamp_min(1e-3)
        uu, vv = uu * ww, vv * ww
    # remove the per-slice mean flow (constant = divergence-free; keeps the
    # through-tile wind out of the boundary condition)
    um = uu.mean(dim=(-2, -1), keepdim=True)
    vm = vv.mean(dim=(-2, -1), keepdim=True)
    u_e, v_e = _mirror_extend(uu - um, vv - vm)

    he, we = 2 * h, 2 * w
    dt, dev = u_e.dtype, u_e.device
    ty = 2.0 * math.pi * torch.fft.fftfreq(he, device=dev).to(dt).view(-1, 1)
    tx = 2.0 * math.pi * torch.fft.rfftfreq(we, device=dev).to(dt).view(1, -1)
    sx, sy = torch.sin(tx), torch.sin(ty)  # central-difference symbols (pixel units)
    U = torch.fft.rfft2(u_e.squeeze(1))
    V = torch.fft.rfft2(v_e.squeeze(1))
    rhs = 1j * (sx * U + sy * V)  # spectral central-difference divergence
    if div_source is not None:
        # target divergence, even-even extended so its spectrum lands in the same
        # basis as rhs; subtracting it makes the projected field's central-diff
        # divergence equal S at interior pixels (phi = (div q - S)/lam).
        s = torch.broadcast_to(div_source.float(), u.shape).reshape(-1, 1, h, w)
        rhs = rhs - torch.fft.rfft2(_even_extend(s).squeeze(1))
    lam = -(sx.square() + sy.square())
    inv = torch.where(lam < -1e-12, 1.0 / lam.clamp(max=-1e-12), torch.zeros_like(lam))
    phi = rhs * inv
    u_e = torch.fft.irfft2(U - 1j * sx * phi, s=(he, we)).unsqueeze(1)
    v_e = torch.fft.irfft2(V - 1j * sy * phi, s=(he, we)).unsqueeze(1)

    uu = u_e[..., :h, :w] + um
    vv = v_e[..., :h, :w] + vm
    if ww is not None:
        uu, vv = uu / ww, vv / ww
    return uu.reshape(*lead, h, w).to(u.dtype), vv.reshape(*lead, h, w).to(v.dtype)


def _geometric_dz_px(
    L: int, H0_px: torch.Tensor, vgrowth: float | torch.Tensor, dev: torch.device, dt: torch.dtype
) -> torch.Tensor:
    """Geometrically-stretched layer thicknesses in PIXEL units: ``dz_k = dz_0 *
    vgrowth^k`` for ``k = 0..L-1``, normalized so ``sum_k dz_k == H0_px``. Layers
    THIN near the ground (``vgrowth > 1``) where the 10 m wind lives. ``vgrowth ==
    1`` returns the uniform ``H0_px / L`` column exactly. Differentiable in both
    ``H0_px`` and ``vgrowth`` (calibration fits them)."""
    kk = torch.arange(L, device=dev, dtype=dt)
    if not isinstance(vgrowth, torch.Tensor) and float(vgrowth) == 1.0:
        return (H0_px / L).expand(L)
    g = vgrowth.to(dt) if isinstance(vgrowth, torch.Tensor) else torch.as_tensor(float(vgrowth), device=dev, dtype=dt)
    # dz_0 = H0 (g-1)/(g^L-1); sum_k dz_0 g^k telescopes to H0 exactly.
    dz0 = H0_px * (g - 1.0) / (g.pow(L) - 1.0)
    return dz0 * g.pow(kk)


def _mo_profile_factors(
    z_center_m: torch.Tensor, z0: torch.Tensor, d: torch.Tensor, z_ref: float, eps: float = 1e-3
) -> torch.Tensor:
    """Neutral Monin-Obukhov / log-law speed factors ``p_l = u(z_l)/u(z_ref)`` at
    each layer-center AGL height ``z_l`` [m], from the local roughness ``z0`` [m]
    and displacement ``d`` [m]:

        p(z) = ln((z_eff)/z0) / ln((z_ref + z0)/z0),  z_eff = (z - d)_+ + z0

    the neutral log profile ``u(z) ∝ ln((z + z0 - d)/z0)`` normalized to 1 at the
    reference height (so the input wind is unchanged at ``z_ref`` and INCREASES
    with height). HEIGHT CONVENTION (matching ``roughness.log_profile_ratio``):
    ``z_ref`` (= the ``z_out`` output height) is ALREADY measured above the local
    ZERO-PLANE displacement — so it is NOT re-subtracted by ``d`` in the reference
    denominator. Subtracting ``d`` there (the naive above-GROUND ``z_ref - d``
    form) collapses the reference wind to ~0 wherever ``d >= z_ref`` — EVERY forest
    pixel at 10 m — making the denominator tiny and spiking every above-canopy
    layer factor to ~10x (a spurious over-amplification of the divergence source).
    The layer centers ``z_l`` ARE genuine AGL heights, so they keep the
    ``(z - d)_+`` zero-plane subtraction (near-ground layers below the canopy top
    ``d`` get ~0 wind; above-canopy layers follow the log law). As ``z0 -> 0`` the
    ratio -> 1 (a FLAT column — the neutral
    reduction). The stability-dependent MO ``Psi`` correction is a documented v2
    refinement (kept neutral here). Shapes: ``z_center_m`` ``(L,)`` broadcast
    against the roughness fields' leading dims.

    Returns ``(L, *z0.shape)``."""
    z0c = z0.float().clamp_min(1e-6)
    dd = d.float().clamp_min(0.0)
    zc = z_center_m.reshape((-1,) + (1,) * z0c.ndim)  # (L, 1, 1, ...)
    z_eff = (zc - dd).clamp_min(0.0) + z0c  # >= z0c -> log >= 0, monotone in z
    zr_eff = float(z_ref) + z0c  # z_ref already above the zero-plane (do NOT subtract d)
    return torch.log(z_eff / z0c) / torch.log(zr_eff / z0c).clamp_min(eps)


def mass_project_layers(
    u: torch.Tensor,
    v: torch.Tensor,
    elevation_m: torch.Tensor,
    dx: float,
    *,
    n_layers: int = 3,
    H0: float | torch.Tensor = 1500.0,
    alpha: float | torch.Tensor = 1.0,
    vgrowth: float | torch.Tensor = 1.0,
    mo_init: bool = False,
    z0: torch.Tensor | None = None,
    d: torch.Tensor | None = None,
    mo_z_ref: float = 10.0,
    _force_eig: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TIER-2 multi-layer mass-consistent adjustment (MATHEW/NUATMOS family):
    returns the SURFACE-layer adjusted ``(u', v')``.

    Formulation — the standard simplified diagnostic. Minimize
    ``∫ |Δu_H|² + Δw²/alpha²`` subject to 3-D continuity on ``n_layers`` sigma
    layers between terrain and a rigid lid at ``H0`` above mean terrain. The
    Euler-Lagrange potential solves the ANISOTROPIC Poisson equation

        ∇_H² φ + alpha² ∂_zz φ = div_H(u0)   (pixel units; u' = u0 - ∇_H φ,
                                              Δw = -alpha² ∂_z φ)

    with a rigid lid (``∂_z φ = 0``) on top and no-flux through terrain on the
    bottom: ``w'(0) = u·∇h`` (an inhomogeneous Neumann condition,
    ``-alpha² ∂_z φ|_0 = u·∇h``). Horizontally the solve reuses the module's
    FFT machinery (free-slip mirror extension, central-difference symbols, mean
    flow removed/restored, null modes dropped); vertically the Neumann
    second-difference operator is diagonalized in an eigenbasis, so each
    horizontal Fourier mode reduces to L independent scalar divisions
    ``phi_j = b_j / (lam - mu_j)`` — the LxL tridiagonal solve with perfect
    per-mode conditioning (no ``linalg.solve``). For UNIFORM layers the eigenbasis
    is the analytic DCT-II (``mu_j = alpha^2 * 4 sin^2(pi j / 2L) / dz_px^2``); the
    STRETCHED path (``vgrowth != 1``) uses the generalized eigenbasis of the
    variable-``dz`` operator (TIER-2 EXTENSIONS below).

    TIER-2 EXTENSIONS toward WindNinja near-surface fidelity (both FFT-preserving,
    both opt-in and byte-identical to the base solve at their neutral defaults):

    * STRETCHED LAYERS (``vgrowth``): geometrically-graded thicknesses ``dz_k =
      dz_0 * vgrowth^k`` (``sum_k dz_k = H0``) so layers THIN near the ground where
      the 10 m wind lives (WindNinja stacks ~20 stretched layers vs our few
      uniform). ``vgrowth == 1`` is the exact uniform column (analytic DCT path,
      byte-identical). For ``vgrowth != 1`` the analytic DCT no longer diagonalizes
      the vertical operator: the per-Fourier-mode vertical operator is the
      symmetric tridiagonal ``M(lam) = lam*D - C`` with ``D = diag(dz_k)`` (the
      finite-VOLUME cell-thickness metric) and ``C`` the variable-``dz`` Neumann
      conductance Laplacian (interface conductance ``alpha^2 / h_{k+1/2}``, ``h``
      the center spacing). It is diagonalized ONCE per call by the generalized
      symmetric eigenproblem ``C q_j = mu_j D q_j`` (computed in fp64 on the tiny
      LxL operator, then cast down — keeps the uniform path matching the DCT to
      ~1e-6), giving the SAME per-mode scalar-division structure ``a_j =
      (q_j^T b) / (lam - mu_j)`` — one rfft2 round + two (L,L) einsums over modes,
      fully differentiable (grad through ``alpha`` analytically via ``mu_j =
      alpha^2 * mu_base_j``, through ``vgrowth`` via the eigendecomposition).
      Larger L (10-20) stays cheap. Per-sample ``alpha`` is supported as before
      (it scales ``mu``); the constant-vertical null mode is dropped exactly as
      the DCT drops ``j = 0``, so flat-terrain and null-mode behavior is preserved.
    * MO LOG-PROFILE INITIALIZATION (``mo_init``): instead of a uniform column
      (same 2-D wind at every layer, ``div_H(u0)`` layer-independent), scale the
      input wind at each layer-center height ``z_k`` by the neutral log-law factor
      ``ln(z_k/z0)/ln(z_ref/z0)`` (``_mo_profile_factors``, using the roughness
      ``z0``/``d`` already in the pipeline, ``z_ref = mo_z_ref``). The initial
      field then INCREASES with height (as in WindNinja's ``initialize.cpp``),
      making the divergence source ``b_l = div_H(u0_l)`` HEIGHT-VARYING — the
      layered mass solve now redistributes a realistically sheared column. The
      bottom no-flux forcing and the OUTPUT reconstruction stay anchored to the
      reference (``z_ref``) wind, so the returned 10 m field is unchanged in the
      neutral limit. ``mo_init=False`` (default) or a flat profile (``z0 -> 0``)
      reduces bit-close to the uniform column. Needs ``z0`` (``d`` optional); the
      stability-dependent MO ``Psi`` correction is a documented v2 refinement.

    ``alpha`` semantics (the stability dial): ``alpha -> inf`` makes vertical
    adjustment free — terrain-forced mass escapes upward (flow-over) and the
    solve degenerates to the unit 2-D projection plus the TIER-1 orographic
    source with ``c = 1/H0`` (weak-projection behavior). ``alpha -> 0``
    suppresses vertical escape — the bottom forcing must be absorbed
    HORIZONTALLY, deflecting blocked flow around terrain (flow-around).

    ``alpha`` may be a python float / 0-dim tensor (one dial for the whole
    batch) OR a PER-SAMPLE tensor broadcastable to the folded batch (any shape
    with ``numel == N`` folded samples, e.g. ``(B, 1, 1, 1)`` or ``(B,)``) — the
    TIER-3a Froude-blocking mechanism, where stability (``dtemp = skin_t - t2m``)
    sets each sample's alpha: stable/nocturnal -> small alpha (flow-around, the
    terrain-channeled curl), unstable/daytime -> large alpha (flow-over). The
    DCT-II vertical diagonalization stays exactly valid because alpha is constant
    WITHIN each sample — each sample carries its own vertical operator and the
    variation lives only on the (untouched) batch axis. A SPATIALLY-varying alpha
    would break the per-sample Fourier diagonalization and is deliberately NOT
    supported; the blocking regime is ~uniform over a ~14 km crop, so the
    per-sample spatial mean is the right simplification (see
    ``vernier.physics.prior.compute_wind_prior``). Gradients flow through a tensor
    alpha (calibration differentiates ``stab_alpha_k``).

    Documented simplifications (each is what CALMET/NUATMOS-family codes do, or
    a further linearization in the same gentle-slope spirit):

    * GENTLE-SLOPE operator: the sigma layers are treated as FLAT in the PDE —
      all metric cross-terms are dropped from the interior operator; terrain
      enters ONLY through the bottom boundary condition. Layer thickness ``dz =
      H0 / n_layers`` by default (``vgrowth == 1``; terrain height variation
      neglected in the layer geometry), OR the geometrically-stretched column
      when ``vgrowth != 1`` (STRETCHED LAYERS above).
    * UNIFORM COLUMN initial guess (``mo_init=False``, default): the input wind
      fills every layer and ``w0 = 0`` (no log profile with height — near-surface
      shear is the roughness step's job, and a shear-free column keeps
      ``div_H(u0)`` layer-independent so the solve stays a single rfft2 round).
      ``mo_init=True`` opts into the height-varying log-profile source (MO LOG-
      PROFILE INITIALIZATION above), a batched rfft2 over the L layers.
    * LINEAR ONE-PASS bottom forcing: ``w_b = u·∇h`` is built from the INPUT
      wind (same central-difference gradients as everywhere else), not the
      adjusted wind — the same linearity argument as ``div_source``.
    * The exact no-flux condition ``w' = u'·∇h`` also carries a ``-∇φ·∇h``
      term; it is O(slope²) in the operator and is dropped with the other
      metric terms, so the pure-horizontal (``alpha -> 0``) limit is approached
      through the Neumann form rather than reached exactly.
    * TERRAIN-FOLLOWING output metric term: a flat-layer solve returns the
      curl-free correction ``-∇_H φ_0`` — it cannot deflect. The leading term
      the full terrain-following transform adds to the horizontal adjustment on
      the surface-following level is the cross-derivative
      ``-(1 - σ_c)(∂_z φ)∇h`` (``σ_c`` the surface-layer center as a fraction of
      the column, ``= 1/(2L)`` uniform, ``= dz_0/(2 H0)`` stretched); it
      is reinstated in the OUTPUT map only. This is the flow-around curl
      source. ``∂_z φ`` uses the resolved first interface difference
      ``(φ_1 - φ_0)/h_{1/2}`` (``h_{1/2} = dz`` uniform) — never the Neumann ghost
      value, whose ``w_b/alpha²`` scaling blows up as ``alpha -> 0``.
      (``n_layers = 1`` has no interface:
      the metric term is zero and the solve IS the TIER-1 unit+source
      projection with ``c = 1/H0``.)
    * Over FLAT terrain the forcing is layer-independent, the exact solution is
      vertically constant, and the operator reduces (in exact arithmetic) to
      the plain unit projection for EVERY alpha — vertical escape needs
      vertical structure to escape into.

    Shapes/units: ``u``/``v`` any ``(..., H, W)`` [m/s]; ``elevation_m``
    broadcastable to them [m]; ``dx`` grid spacing [m]. ``H0`` accepts a python
    float or 0-dim tensor; ``alpha`` a float / 0-dim tensor OR a per-sample
    tensor (``numel == N`` folded samples — see the alpha semantics above);
    ``vgrowth`` a float / 0-dim tensor (calibration differentiates through all
    three). ``mo_init`` needs ``z0`` (``d`` defaults to 0), both broadcastable to
    the wind [m]; ``mo_z_ref`` the reference height [m] (the input wind's height,
    ``z_out``). ``_force_eig`` (internal/testing) routes the generalized-eigenbasis
    path even for uniform layers, to check it against the analytic DCT.
    Everything is fp32 internally and differentiable (the tiny LxL eigendecomp is
    fp64); output matches the input dtype (fp16 in -> upcast -> fp16 out). Cost:
    one rfft2/irfft2 round (batched over L layers when ``mo_init``) plus two
    (L, L) einsums over modes — small L keeps this within ~2x of
    ``mass_project``."""
    if u.shape != v.shape:
        raise ValueError(f"mass_project_layers: u {tuple(u.shape)} and v {tuple(v.shape)} must match")
    L = int(n_layers)
    if L < 1:
        raise ValueError(f"mass_project_layers: n_layers must be >= 1, got {n_layers}")
    if float(dx) <= 0.0:
        raise ValueError(f"mass_project_layers: dx must be > 0, got {dx}")
    h, w = int(u.shape[-2]), int(u.shape[-1])
    if min(h, w) < 8:
        raise ValueError(f"mass_project_layers: grid {(h, w)} too small")
    uu, lead = _fold(u)
    vv, _ = _fold(v)
    ele = torch.broadcast_to(elevation_m.float(), u.shape).reshape(-1, 1, h, w)
    # dimensionless terrain slope + bottom no-flux forcing w_b = u.grad h [m/s]
    hx = _central_dx(ele) / float(dx)
    hy = _central_dy(ele) / float(dx)
    w_b = uu * hx + vv * hy

    um = uu.mean(dim=(-2, -1), keepdim=True)
    vm = vv.mean(dim=(-2, -1), keepdim=True)
    u_e, v_e = _mirror_extend(uu - um, vv - vm)

    he, we = 2 * h, 2 * w
    dt, dev = u_e.dtype, u_e.device
    ty = 2.0 * math.pi * torch.fft.fftfreq(he, device=dev).to(dt).view(-1, 1)
    tx = 2.0 * math.pi * torch.fft.rfftfreq(we, device=dev).to(dt).view(1, -1)
    sx, sy = torch.sin(tx), torch.sin(ty)
    U = torch.fft.rfft2(u_e.squeeze(1))
    V = torch.fft.rfft2(v_e.squeeze(1))
    Wb = torch.fft.rfft2(_even_extend(w_b).squeeze(1))  # even-even: divergence-source parity
    lam = -(sx.square() + sy.square())

    # vertical geometry (pixel units) and the per-sample alpha handling
    H0_t = H0.float() if isinstance(H0, torch.Tensor) else torch.as_tensor(float(H0), device=dev)
    H0_px = H0_t / float(dx)
    n = uu.shape[0]  # folded batch size
    if isinstance(alpha, torch.Tensor) and alpha.ndim > 0:
        # PER-SAMPLE alpha (TIER-3a stability/Froude modulation): one scalar per folded
        # sample, reshaped to (N, 1, 1, 1) so it broadcasts over the batch axis of the
        # spectral operator (den, inv, b all gain the leading N below). The vertical
        # diagonalization is untouched — alpha is constant within each sample.
        if alpha.numel() != n:
            raise ValueError(
                f"mass_project_layers: per-sample alpha has {alpha.numel()} elements, expected {n} "
                f"(one per folded sample); alpha shape {tuple(alpha.shape)} vs wind lead {lead}"
            )
        al = alpha.float().reshape(n, 1, 1, 1)
    else:
        al = alpha.float() if isinstance(alpha, torch.Tensor) else torch.as_tensor(float(alpha), device=dev)

    uniform = (not torch.is_tensor(vgrowth)) and float(vgrowth) == 1.0
    use_eig = _force_eig or not uniform
    dz_vec = _geometric_dz_px(L, H0_px, vgrowth, dev, dt) if (use_eig or mo_init) else None

    # ---- divergence source per layer, src (N, he, wr, L or 1) ----
    # UNIFORM COLUMN (mo_init=False): layer-independent -> one spectral divergence,
    # broadcast over L (single rfft2, byte-identical base solve). MO LOG-PROFILE
    # (mo_init=True): scale the input wind at each layer-center height by the neutral
    # log law -> a HEIGHT-VARYING source (one batched rfft2 over the L layers).
    if not mo_init:
        rhs = 1j * (sx * U + sy * V)  # (N, he, wr)
        src = rhs.unsqueeze(-1)  # (N, he, wr, 1) -> broadcasts over L
    else:
        if z0 is None:
            raise ValueError("mass_project_layers: mo_init=True requires z0 (roughness length [m])")
        assert dz_vec is not None  # computed above whenever mo_init
        dz_phys = dz_vec * float(dx)  # (L,) [m]
        edges = torch.cat([torch.zeros(1, device=dev, dtype=dt), dz_phys.cumsum(0)[:-1]])
        z_center = edges + 0.5 * dz_phys  # (L,) layer-center AGL heights [m]
        z0f = torch.broadcast_to(z0.float(), u.shape).reshape(-1, 1, h, w)  # (N, 1, h, w)
        df = torch.broadcast_to(d.float(), u.shape).reshape(-1, 1, h, w) if d is not None else torch.zeros_like(z0f)
        p = _mo_profile_factors(z_center, z0f, df, mo_z_ref)  # (L, N, 1, h, w)
        p = p.squeeze(2).permute(1, 0, 2, 3)  # (N, L, h, w)
        ul, vl = uu * p, vv * p  # (N, L, h, w), reference wind sheared by the log profile
        ulm = ul.mean(dim=(-2, -1), keepdim=True)
        vlm = vl.mean(dim=(-2, -1), keepdim=True)
        ule, vle = _mirror_extend(ul - ulm, vl - vlm)  # (N, L, he, we)
        Ul, Vl = torch.fft.rfft2(ule), torch.fft.rfft2(vle)  # (N, L, he, wr)
        src = (1j * (sx * Ul + sy * Vl)).permute(0, 2, 3, 1)  # (N, he, wr, L)

    e0 = torch.zeros(L, device=dev, dtype=dt)
    e0[0] = 1.0
    sigma_c: float | torch.Tensor  # 0.5/L (uniform) or a per-layer tensor (stretched)
    if not use_eig:
        # UNIFORM layers: Neumann second-difference K = tridiag(-1, [1,2,..,2,1], -1)
        # diagonalized ANALYTICALLY in its DCT-II basis (eigenvalues mu_j = 4 sin^2(pi
        # j/2L)); per mode M = lam I - a2 K = Q diag(lam - a2 mu) Q^T. a2 = (alpha/dz)^2.
        dz_px = H0_t / (float(dx) * L)
        a2 = al.square() / dz_px.square()  # 0-dim (shared) OR (N,1,1,1) (per-sample)
        lgrid = torch.arange(L, device=dev, dtype=dt)
        jgrid = lgrid.view(1, -1)
        Q = torch.cos(math.pi * jgrid * (2.0 * lgrid.view(-1, 1) + 1.0) / (2.0 * L))
        Q = Q * torch.where(jgrid > 0, math.sqrt(2.0 / L), math.sqrt(1.0 / L))
        mu = 4.0 * torch.sin(math.pi * lgrid / (2.0 * L)).square()
        # b_l = div(u0)_l - delta_{l0} Wb/dz (top lid homogeneous); j=0 hits the null modes.
        b = src - (Wb / dz_px).unsqueeze(-1) * e0  # (N, he, wr, L)
        den = lam.unsqueeze(-1) - a2 * mu
        h_half0, sigma_c = dz_px, 0.5 / L
    else:
        # STRETCHED (or forced) layers: the variable-dz vertical operator M(lam) = lam*D
        # - C is diagonalized by the GENERALIZED symmetric eigenproblem C q = mu D q,
        # D = diag(dz_k) the finite-volume metric, C the conductance Laplacian (interface
        # conductance alpha^2 / h_{k+1/2}). Solved in fp64 on the tiny (L,L) operator (keeps
        # the uniform path matching the DCT to ~1e-6); alpha^2 factored out so mu =
        # alpha^2 * mu_base gives an analytic alpha gradient and Q is alpha-independent.
        assert dz_vec is not None  # computed above whenever use_eig
        dz64 = dz_vec.double()
        c_int = 1.0 / (0.5 * (dz64[:-1] + dz64[1:])) if L > 1 else dz64.new_zeros(0)  # (L-1,)
        Cmat = torch.zeros(L, L, dtype=torch.float64, device=dev)
        idx = torch.arange(L - 1, device=dev)
        Cmat[idx, idx] += c_int
        Cmat[idx + 1, idx + 1] += c_int
        Cmat[idx, idx + 1] -= c_int
        Cmat[idx + 1, idx] -= c_int
        Dm = dz64.rsqrt()
        Ct = Dm.view(-1, 1) * Cmat * Dm.view(1, -1)  # symmetric
        mu_base, Wv = torch.linalg.eigh(Ct)  # ascending; mu_base[0] ~ 0 (constant null vector)
        # Force the null eigenvalue to EXACTLY 0 (kill fp64 eigh roundoff, ~1e-15). The
        # shared `den < -1e-12` guard below is an ABSOLUTE threshold that does NOT scale
        # with alpha^2, so at large alpha (clamp max 50 -> x2500) that roundoff, if it lands
        # positive, drifts den[k=0, j=0] = lam(0) - alpha^2*mu_base[0] = -alpha^2*roundoff
        # past -1e-12 and the null mode leaks/blows up to ~1e11. The analytic DCT path has
        # mu[0] == 0 exactly, so its null mode is dropped only at the k=0 horizontal
        # wavenumber (lam == 0) and kept for k != 0; this makes the eig path mirror that
        # exact j=0 handling. Sub-noise for normal alpha (only removes ~1e-15 from mu[0]).
        mu_base = mu_base.clone()
        mu_base[0] = 0.0
        mu = al.square() * mu_base.to(dt)  # (L,) shared OR (N,1,1,L) per-sample
        Q = (Dm.view(-1, 1) * Wv).to(dt)  # generalized eigenvectors, D-orthonormal
        # FV rhs integrated over the cell: b_l = dz_l * div(u0)_l - delta_{l0} Wb.
        b = src * dz_vec - Wb.unsqueeze(-1) * e0
        den = lam.unsqueeze(-1) - mu
        h_half0 = 0.5 * (dz_vec[0] + dz_vec[1]) if L > 1 else dz_vec[0]
        sigma_c = 0.5 * dz_vec[0] / H0_px

    inv = torch.where(den < -1e-12, 1.0 / den.clamp(max=-1e-12), torch.zeros_like(den))
    Qc = Q.to(b.dtype)
    phi = torch.einsum("lj,...j->...l", Qc, torch.einsum("lj,...l->...j", Qc, b) * inv)

    phi0 = phi[..., 0]
    u_s = torch.fft.irfft2(U - 1j * sx * phi0, s=(he, we)).unsqueeze(1)
    v_s = torch.fft.irfft2(V - 1j * sy * phi0, s=(he, we)).unsqueeze(1)
    uu = u_s[..., :h, :w] + um
    vv = v_s[..., :h, :w] + vm
    if L > 1:
        # terrain-following metric cross-term -(1 - sigma_c)(d_z phi) grad h, reinstated
        # on the OUTPUT only (the flow-around curl source). d_z phi at the first interface.
        dphi = torch.fft.irfft2((phi[..., 1] - phi0) / h_half0, s=(he, we)).unsqueeze(1)[..., :h, :w]
        coef = 1.0 - sigma_c
        uu = uu - coef * dphi * hx
        vv = vv - coef * dphi * hy
    return uu.reshape(*lead, h, w).to(u.dtype), vv.reshape(*lead, h, w).to(v.dtype)
