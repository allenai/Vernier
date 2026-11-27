"""The composed differentiable wind prior (wiki/prior.md).

``compute_wind_prior`` — PHYSICAL m/s in, PHYSICAL m/s out. Residualization / z-scoring
are the caller's job (train.py ``build_prior_spec`` / scripts/calibrate_prior.py); this
function never touches a stats table.

Pipeline:
  1. interp    — HRRR wind on the fine grid (uses the run's ``residual_mode`` so prior and
                 residual target share one baseline operator).
  2. JH        — Jackson-Hunt speed-up on the SMOOTH interp field (before the roughness
                 ratio, so roughness isn't double-counted).
  3. roughness — per-pixel log-profile speed factor (z0/d vs the coarse aggregate).
  4. diurnal   — additive slope flow (off unless ``diurnal_c > 0``).
  5. project   — mass-consistent projection: ``depth`` (default) keeps terrain-forced
                 divergence (W=H0-h_rel), ``unit`` = plain Helmholtz, ``layers`` = tier-2
                 multi-layer (flow-around vs -over by ``proj3d_alpha``), ``none`` skips.

INVARIANT: ``div_source_c`` (explicit orographic divergence source) may be >0 ONLY with
``unit`` — ``depth``/``layers`` already carry that forcing, so pairing them double-counts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.nn.functional as F

from vernier.physics.diurnal import diurnal_slope_wind
from vernier.physics.projection import _central_dx, _central_dy, mass_project, mass_project_layers
from vernier.physics.projection3d import advect_step, mass_project_mesh
from vernier.physics.roughness import log_profile_ratio, stability_factor
from vernier.physics.terrain_flow import jackson_hunt_perturbation

if TYPE_CHECKING:
    from vernier.data.wind_frame import WindRotation


def gauss_blur_hw(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on the trailing (H, W) dims, replicate-padded,
    differentiable. sigma in pixels of t's own grid; sigma <= 0 returns t."""
    if sigma <= 0:
        return t
    k = int(max(3, 2 * round(3 * sigma) + 1))
    xs = torch.arange(k, device=t.device, dtype=torch.float32) - (k - 1) / 2
    g1 = torch.exp(-0.5 * (xs / float(sigma)) ** 2)
    g1 = (g1 / g1.sum()).view(1, 1, 1, k)
    *lead, h, w = t.shape
    f = t.reshape(-1, 1, h, w).float()
    f = F.pad(f, (k // 2, k // 2, 0, 0), mode="replicate")
    f = F.conv2d(f, g1)
    f = F.pad(f, (0, 0, k // 2, k // 2), mode="replicate")
    f = F.conv2d(f, g1.transpose(-1, -2))
    return f.reshape(*lead, h, w).to(t.dtype)


def solve_terrain_anomaly(elevation_m: torch.Tensor, dx: float, l_coarse: float) -> torch.Tensor:
    """``h - box(h, l_coarse)`` [m] for the wind solve's ``proj3d_forcing=anomaly`` — the thermo dh box
    (:func:`vernier.physics.thermo.smooth_elevation`) but with ODD-REFLECTION padding (``2 h_edge - h_mirror``)
    instead of replicate: a plane is exactly its own box mean, so a uniform regional slope gives a zero
    anomaly all the way to the field's edge (replicate padding leaves a ±39 m dip/bump within the box
    half-width of the edge of a 10 % plane, which the solve turns into a tile-wide speed gradient)."""
    from vernier.physics.thermo import _box_size

    k = _box_size(dx, l_coarse)
    if k <= 1:
        return torch.zeros_like(elevation_m, dtype=torch.float32)
    *lead, h, w = elevation_m.shape
    x = elevation_m.float().reshape(-1, 1, h, w)
    p = k // 2
    if p >= min(h, w):
        raise ValueError(f"solve_terrain_anomaly: box half-width {p} px >= field size {h}x{w}")
    xp = 2.0 * F.pad(x, (p, p, p, p), mode="replicate") - F.pad(x, (p, p, p, p), mode="reflect")
    sm = F.avg_pool2d(F.avg_pool2d(xp, kernel_size=(k, 1), stride=1), kernel_size=(1, k), stride=1)
    return (x - sm).reshape(*lead, h, w)


def upsample_hw(t: torch.Tensor, hw: tuple[int, int], mode: str = "nearest") -> torch.Tensor:
    """Spatially upsample the last two dims to ``hw`` — semantics IDENTICAL to
    ``vernier.data.transforms._upsample_hw`` (nearest = block replication;
    bilinear/bicubic with ``align_corners=False``). Reimplemented here (same
    F.interpolate call) so ``vernier.physics`` stays importable without torchvision;
    tests pin the two against each other when torchvision is available."""
    if mode not in ("nearest", "bilinear", "bicubic"):
        raise ValueError(f"upsample mode must be 'nearest', 'bilinear', or 'bicubic', got {mode!r}")
    *lead, h, w = t.shape
    kw = {} if mode == "nearest" else {"align_corners": False}
    up = F.interpolate(t.float().reshape(-1, 1, h, w), size=tuple(hw), mode=mode, **kw)
    return up.reshape(*lead, *tuple(hw))


class ConstructAux(TypedDict):
    """The construction intermediates :func:`project_wind` needs: the smooth interpolated
    background (always present — the alpha-path speed feature and the ``div_source_c``
    forcing) and the skin-air temperature contrast (None unless both temperatures ship)."""

    u_i: torch.Tensor
    v_i: torch.Tensor
    u_up_i: torch.Tensor | None
    v_up_i: torch.Tensor | None
    blh_i: torch.Tensor | None
    dtemp: torch.Tensor | None


def interp_background(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    hw: tuple[int, int],
    cfg: WindPriorConfig,
    upsample_mode: str = "nearest",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 1 of the pipeline: optional coarse-side ``bg_prefilter`` + interpolation
    to the fine grid ``hw``. Already-fine input passes through (``.float()`` only).
    Factored out of :func:`construct_wind_preprojection` — which calls it — so the
    physics head can form the target-grid AMBIENT wind (the interpolated raw
    background) before adding a neural correction to it."""
    tgt_hw = (int(hw[0]), int(hw[1]))
    if float(cfg.bg_prefilter) > 0.0 and tuple(u_lr.shape[-2:]) != tgt_hw:
        # de-lattice: low-pass the coarse wind before interpolation so the upsample's
        # grid-periodic curvature (visible in curl/div at land-cover transitions) is removed
        u_lr = gauss_blur_hw(u_lr, float(cfg.bg_prefilter))
        v_lr = gauss_blur_hw(v_lr, float(cfg.bg_prefilter))
    u_i = u_lr.float() if tuple(u_lr.shape[-2:]) == tgt_hw else upsample_hw(u_lr, tgt_hw, upsample_mode)
    v_i = v_lr.float() if tuple(v_lr.shape[-2:]) == tgt_hw else upsample_hw(v_lr, tgt_hw, upsample_mode)
    return u_i, v_i


@dataclass
class WindPriorConfig:
    """Free parameters of the prior. The four CALIBRATED scalars — ``h_b``,
    ``a_jh``, ``H0``, ``diurnal_c`` — are fit once by scripts/calibrate_prior.py
    (station-anchored, WindNinja-regularized) and pinned in the master configs;
    never fit during training. Mirrored 1:1 by the Hydra ``prior:`` block.

    The calibrated fields accept a python float (training/configs) OR a 0-dim
    torch tensor with requires_grad (the calibration script differentiates the
    whole pipeline w.r.t. them); every consumer is tensor-safe."""

    z_out: float = 10.0  # output height AGL [m] (u10/v10)
    h_b: float = 100.0  # log-profile blending height [m]           — CALIBRATED
    a_jh: float = 1.0  # JH inner-layer amplification multiplier    — CALIBRATED
    jh_enabled: bool = True
    rough_coarse_d: bool = False  # OPT-IN (default OFF = current behavior byte-identical). When True the
    # roughness log-profile ALSO subtracts the local displacement d from the COARSE blending-height
    # term, so a HOMOGENEOUS-canopy tile (z0 == z0_coarse, d > 0) returns exactly 1.0 instead of the
    # current ~1.023 (the coarse aggregate carries z0 but not d, leaving a spurious speed-up). Enabling
    # it CHANGES the prior baseline on homogeneous forest/developed tiles and therefore REQUIRES
    # recalibration of a_jh / rough_gamma — never flip it on a pinned config without re-running
    # scripts/calibrate_prior.py.
    jh_L_c: float = 1000.0  # characteristic hill half-length [m] (fixed; a_jh absorbs it)
    jh_z0_rep: float = 0.03  # representative z0 for the amplification log-ratio [m]
    k_cutoff_slope: float = 0.3  # linearization validity taper
    projection: str = "depth"  # none | unit | depth | layers | mesh
    H0: float = 1500.0  # depth-mode scale [m]; layers-mode lid height; mesh-mode lid CLEARANCE — CALIBRATED
    # mesh mode (TIER-3b, vernier.physics.projection3d): H0 is the flat-absolute-lid clearance ABOVE THE
    # HIGHEST TERRAIN in the crop (z_top = max(h) + H0), not the above-terrain lid height — the two
    # modes' H0 values are NOT interchangeable; recalibrate when switching.
    proj3d_layers: int = 3  # layers mode: sigma layers between terrain and the H0 lid (10-20 OK with vgrowth)
    proj3d_alpha: float = 1.0  # layers mode: vertical/horizontal adjustment ratio (mass_project_layers)
    proj3d_vgrowth: float = 1.0  # TIER-2 ext: geometric vertical stretch dz_k = dz_0 * vgrowth^k; 1.0 = uniform
    # (byte-identical to the base solve). > 1 THINS the layers near the ground (where the 10 m wind
    # lives) toward WindNinja's ~20 stretched layers — the variable-dz vertical operator is diagonalized
    # by a per-mode generalized eigenbasis (mass_project_layers), still one rfft2 + batched modal solve.
    # INERT unless projection='layers'|'mesh' (both consume it: layers via the modal solve,
    # mesh via the sigma-layer schedule). Calibratable (grad flows through vgrowth).
    proj3d_iters: int = 200  # mesh mode (TIER-3b): CG iteration cap for the 3-D terrain-following solve
    proj3d_tol: float = 1e-4  # mesh mode: CG relative-residual stop (per-batch). Both INERT unless
    # projection='mesh'. The mesh solve keeps the full terrain-following metric terms in the interior
    # operator with OPEN (non-periodic) lateral boundaries — the structural curl + tile-independence
    # upgrade over 'layers' (vernier/physics/projection3d.py) — at the cost of an iterative solve
    # (~iters x 10 shift ops) instead of one FFT round.
    proj3d_precond: str = "jacobi"  # mesh mode: CG preconditioner. jacobi = the original diagonal (at 144 px it
    # needs ~1000+ iterations, so the 200 cap leaves rel residual ~0.5: every pin through 2026-10-13 was fitted on
    # that truncated solve). fastpoisson = flat-terrain DST + σ-tridiagonal (projection3d._FastPoisson): the
    # same converged solution in ~tens of iterations. Changes the delivered field unless the jacobi solve converged.
    proj3d_recon: str = "central"  # mesh mode: surface-wind reconstruction from the solved potential
    # (projection3d.mass_project_mesh surface_recon). central = legacy (every pin through 2026-10-19 was fitted on
    # it; 2Δx spikes with reversed neighbours at 1-px crests/thalwegs); face = average of the operator's own face
    # corrections (same λ, no 1-px artefact). Largest at crests/kinks, but not crest-only on rugged terrain
    # (p99 slope 31°: 0.30 m/s rms, 8.8 % of pixels > 0.5 m/s, 2026-10-20 review) -> pins fitted on central differ.
    proj3d_forcing: str = "full"  # mesh mode: terrain the solve is forced with. full = legacy (every pin through
    # 2026-10-20): the tile elevation as is, so a regional slope HRRR already resolves turns into a crop-edge-anchored
    # speed gradient (λ = 0 on the crop sides cannot carry a uniform slope; 5 % plane, mass-only: 4.9 -> 7.0 m/s across
    # a uniform 6 m/s tile) and the same pixel gets a different prior in different crops. anomaly = the sub-HRRR-grid
    # anomaly h - box(h, proj3d_anom_l) (the thermo dh operator) plus the tile mean: only terrain the 3 km background
    # cannot see forces the solve. Changes the field everywhere on sloping tiles -> needs its own pins.
    proj3d_anom_l: float = 3000.0  # anomaly cutoff [m] (box width) under proj3d_forcing=anomaly
    proj3d_remove: str = (
        "full"  # mesh mode, mass-only: WHICH divergence the projection removes. full = legacy: the whole
    )
    # 3-D divergence of the constructed wind, including the 3 km background's own (fronts, sea breezes, a cyclone's
    # inflow). Removing that relative to the solve domain gives a correction that grows with distance from the domain
    # centre: neighbouring crops disagree (Searchlight tile seams) and a whole-domain solve distorts the large-scale
    # flow (2026-11-05). terrain = only the terrain-induced part: the same solve run twice, on the real terrain and on
    # flat terrain at the tile-mean elevation with the same mean column depth, and the difference of the two
    # corrections added to the construction, so the background's own divergence is kept. Twice the solve cost;
    # changes the field -> needs its own pins (calibration) before training on it.
    proj3d_terrain_sigma_px: float = 0.0  # mesh mode: Gaussian sigma [fine px] on the terrain the SOLVE sees (after the
    # anomaly / padding). The 100 m DEM has knife-edge crests 1-2 px wide; the potential-flow solve puts the whole crest
    # speed-up on them (thin bright ridge lines, 1-px crest detail ~2-3x the tile average on real terrain even with the
    # face map). Real 10 m flow separates/mixes at that scale, so ~1-1.5 px (100-150 m) keeps ridges and valleys but
    # spreads the speed-up over the crest. 0 = off (byte-identical). Changes the field near sharp terrain -> refit.
    proj3d_pad_px: int = 0  # mesh mode: grow the solve domain by this many px a side and crop the result back, so the
    # λ = 0 lateral boundary sits off the tile. Terrain from the loader's halo (prior.terrain_halo) when it is passed
    # (margin must be >= pad), else replicate; the per-pixel winds / roughness are replicate-padded. 0 = off.
    bg_prefilter: float = 0.0  # Gaussian sigma [COARSE HRRR cells] applied to the coarse wind
    # BEFORE upsampling. Kills the interpolant's grid-periodic curvature (the 3 km lattice that
    # prints into curl/div at land-cover transitions) at the cost of slightly softening real
    # 3 km gradients. 0 = off (byte-identical).
    z0c_smooth_px: float = 0.0  # Gaussian sigma [fine px] on the COARSE-REFERENCE roughness z0c
    # before the log-profile ratio — removes the blocky 3 km edges the ratio otherwise prints
    # into the wind exactly at land-cover transitions. 0 = off (byte-identical).
    momentum_iters: int = 0  # WEAKLY-NONLINEAR MOMENTUM (mesh only): Chorin-style projection
    # iterations — project (mass), advect (u <- u - tau (u.grad)u, projection3d.advect_step),
    # re-project. 0 = off (byte-identical). The fixed point conserves mass AND first-order
    # horizontal momentum (steady inviscid Euler; NO turbulence closure — deliberately not a
    # separation model). Cost: (1 + momentum_iters) mesh solves. WindNinja's momentum option
    # outsources this to an OpenFOAM simpleFoam RANS case (kEpsilon + SIMPLE + re-meshing
    # retries — the large-tile fragility); this is the differentiable, mesh-free counterpart.
    momentum_c: float | torch.Tensor = 0.5  # advection pseudo-step as a FRACTION of a pixel along
    # the local streamline (tau = c dx / max(|U|, momentum_floor)); dimensionless, c < 1 keeps the
    # interleaved iteration stable. Calibratable (0-dim tensor takes gradient). INERT unless
    # momentum_iters > 0.
    momentum_floor: float = 0.5  # tau denominator floor [m/s] — caps the pseudo-step in calm air
    # (nocturnal stable regions). Sensitivity knob; INERT unless momentum_iters > 0.
    momentum_layers: bool = False  # L2b: advect EVERY sigma-layer with its own wind and re-project
    # the full column, CARRYING the vertical velocity w between rounds (the earlier w-dropping
    # variant amplified — re-projection kept re-forcing the divergence w had absorbed back into
    # the horizontal field). Surface output = the column's own bottom layer. Vertical advection
    # (w du/dz) still excluded. INERT unless momentum_iters > 0.
    momentum_scheme: str = "central"  # advection differencing: "central" (legacy, dispersive),
    # "upwind" (first-order sign-selected, monotone — the textbook CFD scheme), or "mc"
    # (monotonized-central limited slope: 2nd-order where smooth, limited at extrema — less
    # numerical dissipation than upwind). INERT unless momentum_iters > 0.
    momentum_drag: float = 0.0  # surface-drag multiplier inside the momentum loop: sink term
    # -tau * drag * Cd/momentum_drag_h * |U| u, Cd = (kappa/ln(10/z0))^2 per pixel. 0 = off;
    # 1 = physical scale once the DEPTH is right (see momentum_drag_h). Lets transported air decelerate dynamically over rough patches (fetch/IBL).
    momentum_drag_layers: str = "all"  # which sigma layers the momentum_drag sink acts on in the LAYERED loop:
    # "all" (legacy: every layer of the column decelerates at the surface rate, so the loop acts as a per-pixel z0
    # gain on the whole column) | "surface" (only layers whose centre is within momentum_drag_h above ground, layer 0
    # always; 2026-10-21 audit fix). INERT unless momentum_layers and momentum_drag > 0.
    momentum_drag_h: float = 10.0  # DRAG LAYER DEPTH [m]: the h in drag_f = momentum_drag*Cd(z0)/h.
    # 10 m (default) = the sigma-mesh LAYER-0 centre, the surface layer this sink acts on
    # (measured plateau 2026-08-17). 0 = LEGACY: follow h_b's VALUE with a DETACHED gradient
    # (~216 m, i.e. ~20x too weak) — kept only to reproduce pre-2026-08-17 runs. Rationale (2026-08-17, measured):
    # momentum_drag and 1/h are perfectly collinear inside the drag term, and with h = h_b that
    # term contributes ~91% of dL/dh_b — a coupled fit slides h_b down the degenerate direction
    # (219.7 -> ~49, box floor 30) to buy drag, wrecking the roughness blend h_b actually owns.
    # Detaching keeps the forward pass bit-identical while the fit sees h_b only through the
    # roughness path — which is also the objective every registry row was in fact fitted under
    # (the pre-2026-08-17 float() accidentally detached). Set > 0 for an explicit fixed depth.
    momentum_visc: float = 0.0  # L3 zero-equation closure: Smagorinsky constant for the horizontal
    # eddy-viscosity sub-step inside advect_step (nu_t = (visc dx)^2 |S|). 0 = pure inviscid
    # advection (L0/L1). Physical range ~0.1-0.2. INERT unless momentum_iters > 0.
    # RETIRED 2026-08-17, keep 0: measured null at BOTH momentum depths once the drag depth was
    # corrected (x2 +0.384 vs +0.383, x8 +0.506 vs +0.506, every stratum within 0.002), and
    # re-verified null at the refitted x8 optimum 2026-08-18. Monotone upwind already supplies the
    # subgrid dissipation (nu_num ~ U*dx/4 ~ 150 m^2/s vs nu_t ~ 0.4-4), so the stack is implicit
    # LES by construction. The earlier "pays at convergence" result was Smagorinsky standing in for
    # a 20x-too-weak wall drag. The code stays for reproducing archived runs.
    momentum_tol: float = 0.0  # L1 convergence stop: break the momentum loop early when the
    # relative field change ||u_k - u_{k-1}|| / ||u_{k-1}|| drops below this (0 = fixed
    # momentum_iters, the L0 behavior). With warm-started re-projections the marginal cost of
    # deep iteration collapses, so momentum_iters becomes a CAP and momentum_tol the stop.
    mo_init: bool = False  # TIER-2 ext: Monin-Obukhov log-profile vertical INITIALIZATION; False = uniform
    # column (byte-identical). True scales the input wind at each layer-center height by the neutral
    # log law ln(z/z0)/ln(z_ref/z0) (roughness z0/d already in the pipeline, z_ref = z_out), making the
    # layered solve's divergence source HEIGHT-VARYING (as in WindNinja initialize.cpp). Output stays
    # anchored at z_out. Applies under projection='layers' AND 'mesh' (per-pixel layer
    # heights there). Stability-dependent MO Psi is a v2 refinement.
    mo_blend: float | torch.Tensor = 1.0  # mesh-mode SHEAR DOSE: p_eff = 1 + mo_blend*(p-1).
    # 1.0 = full neutral log law (multiplies upper-layer winds 2-3x over rough terrain — measured
    # S-ratio ~1.6 / skill -0.35 uncalibrated); 0.0 = uniform column (mo_init inert). No other
    # scalar controls the column amplitude (h_b/rough_gamma shape the SURFACE ratio, H0 only
    # squeezes layer heights), so the dose has its own dial — tune against the observed S-ratio
    # like gain/struct_gain, or calibrate (a tensor takes gradient). INERT unless mo_init.
    veer: bool = False  # MESH + mo_init: build the column from TWO wind levels (10 m and `veer_z`,
    # HRRR u80/v80) instead of one, so magnitude AND DIRECTION are interpolated in log-height.
    # Directional shear with height is a surface-curl source a unidirectional column structurally
    # cannot express (the WindNinja wxModel-initialization gap). False = single-level column,
    # byte-identical. Needs the `hrrr_upper` dataset child; INERT unless mo_init (the column is
    # uniform without it) and dosed by mo_blend like the rest of the profile deviation.
    # WITH momentum_layers (L2b) the veer applies to the FIRST projection only: later rounds
    # re-project an explicit u_col, which overrides the column build by design. The veer is
    # therefore a seed that L2b then advects, not a per-round input — intended, but worth
    # knowing before reading an L2b+veer result.
    veer_z: float = 80.0  # [m] height of the second wind level. 80 m = HRRR's u80/v80 diagnostic;
    # changing it without changing the child's variables is a silent mismatch, not a knob.
    h0_blh_c: float | torch.Tensor = 0.0  # PBLH-DRIVEN LID. 0 = off (H0 stays the fitted constant, byte-identical).
    # > 0 sets H0 = clamp(h0_blh_c * mean(blh over the crop), h0_blh_min, h0_blh_max) PER SAMPLE, so
    # the working depth follows the real boundary layer instead of one number for every hour and
    # season. Motivated by the 2026-08-18 refit: fitted H0 spans 4012 m (mom x2) to 1607 m (x8),
    # so the "right" lid is clearly not a constant. Needs the `hrrr_upper` dataset child (blh).
    # NB H0 is clearance above the crop's HIGHEST terrain while blh is depth above the LOCAL
    # surface — the two are not the same quantity, which is exactly why the coefficient is fitted
    # rather than set to 1. A TENSOR takes gradient (calibrate it with --fit-h0-blh).
    h0_blh_min: float = 300.0  # [m] lid floor — the solve needs headroom over the terrain relief
    # regardless of how shallow the PBL is (a collapsed nocturnal blh would otherwise crush the mesh).
    h0_blh_max: float = 6000.0  # [m] lid ceiling — keeps a deep convective blh from inflating the
    # column past the point where the sigma layers resolve anything.
    wn_solar_slope: bool = False  # Path A fidelity: slope/aspect-projected + terrain-SHADED shortwave
    # (wn_solar.py — WindNinja's Solar/solpos + Shade ray-march) instead of the flat-surface
    # sinPsi in the cloud-alpha table and the mo_psi energy budget. Off = byte-identical.
    wn_surface_props: bool = False  # Path A fidelity: per-pixel (albedo, bowen, cg) from the z0-tiered
    # WindNinja surface-property classes (ninja.cpp:4095ff) in the mo_psi energy budget, replacing
    # the scalar forest defaults. Off = byte-identical.
    mo_psi: bool = False  # Path A component 2 (mesh + mo_init): replace the NEUTRAL log-law column
    # with WindNinja's Monin-Obukhov SIMILARITY profile — per-pixel Obukhov length from the WN
    # surface-energy budget (vernier/physics/wn_profile.py: Holtslag-vanUlden net radiation + CALMET /
    # VU&H iterations), psi-corrected shear: stable nights shear FAR harder than the neutral law,
    # convective days mix the column flat. Needs the hrrr_cloud child + hrrr_thermo (t2m) + solar
    # meta. The faithful version of the heuristic mo_stab_k dose bend — prefer ONE of the two.
    mo_stab_k: float | torch.Tensor = 0.0  # mesh-mode MO-Psi analogue: bend the shear dose by
    # stability, blend_eff = mo_blend * exp(mo_stab_k * tanh(-dtemp/stab_dT0)) with the FULL dtemp
    # FIELD (per-pixel dose — the mesh supports it; nothing is Fourier-diagonalized): stable air
    # (dtemp<0) shears MORE, unstable mixes the column flat. Needs mo_init AND the hrrr_thermo
    # child (inert without dtemp, like stab_k/stab_alpha_k). 0 = neutral dose (byte-identical).
    # alpha -> 0: blocked flow deflects HORIZONTALLY around terrain (flow-around — the
    # terrain-channeled curl the 2-D projections cannot produce); alpha -> inf: mass escapes
    # VERTICALLY (flow-over; degenerates to unit projection + the c = 1/H0 orographic source).
    # This is the BASE alpha; TIER-3a stab_alpha_k (below) bends it per-sample by stability.
    # Both knobs apply under projection='layers'|'mesh' (the 2-D modes never read them).
    alpha_source: str = "fixed"  # fixed | cloud | learned. 'fixed': proj3d_alpha (+ stab_alpha_k bend)
    # — the calibrated path. 'cloud': WindNinja's EXACT stability model (Path A component 1,
    # wn_alpha.py): per-pixel Pasquill-Gifford alpha from Holtslag-vanUlden shortwave (solar zenith +
    # cloud cover) and the 10 m interp wind speed — the alpha field the WN archive itself ran with
    # (range 0.2..5.0, neutral 1.0). mesh only (spatial alpha); needs the hrrr_cloud child +
    # lat/lon/doy/hour meta. Piecewise-constant (a table): a PARITY feature, not calibratable.
    # 'learned': a trainable AlphaNet (vernier/physics/alpha_net.py) maps per-pixel atmospheric state
    # (dtemp, slope, cos_zen, cloud, speed) to alpha — the smooth, differentiable analogue of the
    # Pasquill table; set the module on `alpha_net` below. mesh only; needs lat/lon/doy/hour meta;
    # dtemp/cloud channels zero-fill when absent. NOT in any pinned recipe (see alpha_net.py).
    # Both 'cloud' and 'learned' bypass proj3d_alpha AND stab_alpha_k — they encode stability
    # themselves; stacking would double-count.
    alpha_net: object | None = None  # AlphaNet module for alpha_source='learned' — programmatic only
    # (a torch nn.Module cannot come from YAML); construct it in the calibrate/train script, add its
    # .parameters() to the optimizer there, and pass it here.
    stab_alpha_k: float | torch.Tensor = (
        0.0  # TIER-3a Froude-blocking: stability sensitivity of the layered alpha; 0 = off — CALIBRATED
    )
    # alpha_eff = proj3d_alpha * exp(stab_alpha_k * tanh(dtemp_mean / stab_dT0)), dtemp_mean the
    # PER-SAMPLE spatial mean of dtemp = skin_t - t2m [K] (a (B,1,1,1) tensor). STABLE/nocturnal
    # (dtemp<0) -> tanh<0 -> exp<1 -> SMALLER alpha -> more flow-AROUND -> more terrain-channeled
    # curl (the Froude-blocking regime); UNSTABLE/daytime (dtemp>0) -> larger alpha -> flow-over.
    # exp keeps alpha strictly positive; alpha_eff is clamped to [0.02, 50] to protect the FFT
    # solver at extreme dtemp (the sweep showed alpha~0.05 over-deflects, alpha~100 -> unit). A
    # PER-SAMPLE (spatial-mean) scalar, NOT spatially varying — a spatially-varying alpha would
    # break the FFT vertical diagonalization; the blocking regime is ~uniform over a ~14 km crop.
    # 0 = byte-identical to the fixed-alpha tier-2 path (the neutral reference is not recomputed as
    # exp(0)). INERT unless projection='layers'|'mesh' AND dtemp is available (no thermo child ->
    # off, same as stab_k/c_temp) — it is LIVE in the pinned mesh recipe. Calibrated as a night
    # signal (needs hrrr_thermo); validated inert at CONUS-240 (2026-08-16) — see calibrate_prior.py.
    div_source_c: float | torch.Tensor = 0.0  # orographic divergence-source amplitude [1/m]; 0 = off — CALIBRATED
    # When > 0 the projection targets div(u') = div_source_c * (u_i . grad h) instead of 0:
    # the terrain-forced 2-D divergence w ~ u.grad h is put back EXPLICITLY (from the smooth
    # interpolated background u_i, so the solve stays exactly linear/one-pass) rather than
    # implicitly via the depth weighting. This is the principled fix for the H0 dilemma —
    # loosening H0 released the roughness junk too; the source releases ONLY the orographic
    # component while the div-free filter stays tight. Pair with projection='unit' (depth would
    # double-count the terrain div). Amplitude ~= c/H, O(1e-3); calibrate_prior.py fits it.
    diurnal_c: float = 0.0  # solar-zenith slope-flow amplitude [m/s]; 0 = off — CALIBRATED
    diurnal_c_night: float = 0.15
    c_temp: float = 0.0  # temperature-driven slope-flow amplitude [m/s/sqrt(K)]; 0 = off — CALIBRATED
    # Buoyancy diurnal driver: slope flow forced by dtemp = skin_t - t2m (surface-air contrast)
    # instead of the solar-zenith proxy — the physically correct forcing (carries cloud/snow/season,
    # and unlike zenith it gives the NOCTURNAL katabatic sign). Needs t2m + skin_t; if either is
    # absent the term is inert. Prefer this over diurnal_c once the thermo child is wired.
    stab_k: float = 0.0  # near-surface stability strength (bounded 1 +/- stab_k on roughness) ; 0 = off — CALIBRATED
    # NB stab_k and c_temp are both dtemp-driven and become near-collinear on night-heavy station
    # residuals — they SEPARATE by terrain (stability = flat/roughness-transition, diurnal = slope);
    # calibrate sequentially or check their covariance (scripts/calibrate_prior.py).
    speed_k0: float | torch.Tensor = 0.0  # BULK SPEED FACTOR (2026-10-20): the delivered wind is scaled by
    speed_k1: float | torch.Tensor = 0.0  # exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0)) after the solve — the
    # station speed bias of the 3 km background (HRRR 10 m winds run fast, most at night) gets its own two scalars, so
    # the structure knobs (proj3d_alpha, H0) are no longer bent to slow the wind (mass-only refit: alpha fell to 0.29,
    # strong blocking, 9 % near-calm pixels on rugged terrain). Uniform per pixel up to the 3 km dtemp field: it changes
    # no fine-scale structure. Both 0 = off (byte-identical). dtemp absent -> exp(speed_k0) only. CALIBRATED.
    stab_dT0: float = 3.0  # [K] fixed sensitivity scale for the stability tanh (shape constant, NOT calibrated)
    rough_gamma: float = 1.0  # roughness softening exponent (r -> r**gamma); 1 = full — CALIBRATED
    # NB gamma < 1 mutes the per-pixel log-profile speed factor toward 1 (no change) so the
    # data can dial roughness strength down — the station-anchored fit is structurally biased
    # against per-pixel roughness because MADIS anemometers sit in open exposure even when
    # their 100 m pixel is classed forest/developed (wiki/prior.md, calibrate_prior.py).
    veg_shear_c: float | torch.Tensor = 0.0  # VEGETATION / ROUGHNESS-EDGE (IBL) SHEAR amplitude; 0 = off — CALIBRATED
    # The internal-boundary-layer advective response WindNinja's native-resolution land-cover
    # drag produces and our smoothed log-profile damps. When near-surface flow crosses a
    # roughness step (z0 change at a land-cover edge) an internal boundary layer develops and
    # the surface wind ADJUSTS along the fetch — decelerating where it enters rougher terrain
    # (d ln z0 / ds > 0 along the wind), accelerating where it enters smoother terrain. This is
    # a DIRECTIONAL DERIVATIVE of roughness along the flow (an ADVECTIVE/gradient response),
    # ORTHOGONAL to the LOCAL log_profile_ratio (which sets the SPEED LEVEL at a point, not its
    # along-fetch adjustment). Added to the wind BEFORE the projection (like the JH perturbation)
    # so the mass solve keeps it consistent:
    #     δU_veg = −veg_shear_c · |U_i| · (û · ∇)(ln z0 − ln z0_coarse) · û ,  û = U_i / |U_i|
    # built on the SUB-GRID log-roughness s = ln z0 − ln z0_coarse (z0_coarse the 3 km log-mean,
    # already shipped), so it is FINE-SCALE by construction: ~0 in uniform-roughness terrain
    # (z0 ≈ z0_coarse → s flat → ∇s ≈ 0), which keeps open/airport stations — where our skill
    # lives — untouched, and its energy concentrates AT land-cover edges (∇s peaks there).
    # Gradients use the crop-valid central-difference operators in PIXEL units (like div_source),
    # so veg_shear_c is a dimensionless amplitude absorbing the pixel-to-fetch length scale (as
    # a_jh absorbs jh_L_c). Flip-safe by construction: derived from the scalar ln z0 field and the
    # wind vector, so δU_veg transforms exactly like the wind (the scalar (û·∇)s is flip-invariant,
    # û carries the flip). A python float 0.0 takes the OFF path (byte-identical — the term is not
    # computed, not multiplied by 0); a 0-dim tensor keeps gradient flow for calibration.

    def uses_roughness(self) -> bool:
        """Whether z0 / d / z0_coarse can change this prior. False when the log-profile roughness ratio is raised to a
        python-float ``rough_gamma == 0`` (``r ** 0 == 1`` exactly) and no other roughness consumer is on (vegetation
        shear, the Monin-Obukhov initialization / psi column, momentum drag; Jackson-Hunt uses the constant
        ``jh_z0_rep``): then any finite roughness field gives the same prior bit for bit (owner 2026-11-24: the release
        ships no roughness; the released models' priors have rough_gamma 0)."""

        def on(x: float | torch.Tensor) -> bool:
            return torch.is_tensor(x) or float(x) != 0.0

        return (
            on(self.rough_gamma)
            or on(self.veg_shear_c)
            or bool(self.mo_init)
            or bool(self.mo_psi)
            or on(self.momentum_drag)
        )

    def __post_init__(self) -> None:
        if self.projection not in ("none", "unit", "depth", "layers", "mesh"):
            raise ValueError(f"prior.projection must be none|unit|depth|layers|mesh, got {self.projection!r}")
        if int(self.proj3d_layers) < 1:
            raise ValueError(f"prior.proj3d_layers must be >= 1, got {self.proj3d_layers}")
        if self.projection == "mesh" and int(self.proj3d_layers) < 2:
            raise ValueError(f"prior.projection='mesh' needs proj3d_layers >= 2, got {self.proj3d_layers}")
        if self.projection == "mesh" and int(self.proj3d_iters) < 1:
            # a 0-iteration CG returns zeros, so lam == 0 and the mesh projection becomes a
            # SILENT no-op — the run would deliver an unprojected construction with no error.
            raise ValueError(f"prior.proj3d_iters must be >= 1 under projection='mesh', got {self.proj3d_iters}")
        if self.proj3d_precond not in ("jacobi", "fastpoisson"):
            raise ValueError(f"prior.proj3d_precond must be jacobi|fastpoisson, got {self.proj3d_precond!r}")
        if self.proj3d_recon not in ("central", "face"):
            raise ValueError(f"prior.proj3d_recon must be central|face, got {self.proj3d_recon!r}")
        if self.proj3d_forcing not in ("full", "anomaly"):
            raise ValueError(f"prior.proj3d_forcing must be full|anomaly, got {self.proj3d_forcing!r}")
        if self.proj3d_remove not in ("full", "terrain"):
            raise ValueError(f"prior.proj3d_remove must be full|terrain, got {self.proj3d_remove!r}")
        if self.proj3d_remove == "terrain" and self.projection == "mesh" and int(self.momentum_iters) != 0:
            raise ValueError(
                "prior.proj3d_remove=terrain is implemented for the mass-only mesh solve (momentum_iters=0)"
            )
        if float(self.proj3d_anom_l) <= 0.0:
            raise ValueError(f"prior.proj3d_anom_l must be > 0 m, got {self.proj3d_anom_l}")
        if float(self.proj3d_terrain_sigma_px) < 0:
            raise ValueError(f"prior.proj3d_terrain_sigma_px must be >= 0, got {self.proj3d_terrain_sigma_px}")
        if int(self.proj3d_pad_px) < 0:
            raise ValueError(f"prior.proj3d_pad_px must be >= 0, got {self.proj3d_pad_px}")
        # proj3d_forcing / proj3d_pad_px are INERT outside projection='mesh' (like the other mesh-only knobs):
        # ablation configs (calibrate_prior's "no projection" row, its cheap thermo-only wind) are built by
        # replacing `projection` on a mesh config and must not raise.
        if self.alpha_source not in ("fixed", "cloud", "learned"):
            raise ValueError(f"prior.alpha_source must be fixed|cloud|learned, got {self.alpha_source!r}")
        if self.alpha_source in ("cloud", "learned") and self.projection != "mesh":
            raise ValueError(f"prior.alpha_source={self.alpha_source!r} needs projection='mesh' (spatial alpha field)")
        if self.alpha_source == "learned" and self.alpha_net is None:
            raise ValueError("prior.alpha_source='learned' needs an AlphaNet on prior.alpha_net")
        if int(self.momentum_iters) < 0:
            raise ValueError(f"prior.momentum_iters must be >= 0, got {self.momentum_iters}")
        if int(self.momentum_iters) > 0 and self.projection != "mesh":
            raise ValueError("prior.momentum_iters > 0 needs projection='mesh' (the projection half)")
        if float(self.momentum_visc) < 0.0:
            raise ValueError(f"prior.momentum_visc must be >= 0, got {self.momentum_visc}")
        if str(self.momentum_scheme) not in ("central", "upwind", "mc", "dragonly"):
            raise ValueError(
                f"prior.momentum_scheme must be 'central', 'upwind', 'mc' or 'dragonly', got {self.momentum_scheme}"
            )
        if float(self.momentum_drag) < 0.0:
            raise ValueError(f"prior.momentum_drag must be >= 0, got {self.momentum_drag}")
        if bool(self.veer):
            if self.projection != "mesh":
                raise ValueError("prior.veer needs projection='mesh' (the veering column lives in the sigma mesh)")
            if not bool(self.mo_init):
                raise ValueError(
                    "prior.veer needs mo_init=True — without it the column is UNIFORM and a second "
                    "wind level has nothing to shear, so veer would be a silent no-op"
                )
            if float(self.veer_z) <= float(self.z_out):
                raise ValueError(
                    f"prior.veer_z ({self.veer_z}) must be above z_out ({self.z_out}) — the two "
                    "anchors define a log-height interpolation and would collapse"
                )
        # h0_blh_c may be a TENSOR under calibration — detach before the gate so validation
        # never grabs a scalar off a graph node (torch warns, and the value is all we need).
        _h0c = float(self.h0_blh_c.detach()) if isinstance(self.h0_blh_c, torch.Tensor) else float(self.h0_blh_c)
        if _h0c < 0.0:
            raise ValueError(f"prior.h0_blh_c must be >= 0 (0 = fitted-constant H0), got {self.h0_blh_c}")
        if _h0c > 0.0:
            if self.projection != "mesh":
                raise ValueError("prior.h0_blh_c > 0 needs projection='mesh' (H0 is the mesh lid clearance)")
            if not (0.0 < float(self.h0_blh_min) < float(self.h0_blh_max)):
                raise ValueError(
                    f"prior.h0_blh_min/max must satisfy 0 < min < max, got {self.h0_blh_min}/{self.h0_blh_max}"
                )
        if str(self.momentum_drag_layers) not in ("all", "surface"):
            raise ValueError(
                f"prior.momentum_drag_layers must be 'all' or 'surface', got {self.momentum_drag_layers!r}"
            )
        if float(self.momentum_drag_h) < 0:
            raise ValueError(f"prior.momentum_drag_h must be >= 0 (0 = follow h_b), got {self.momentum_drag_h}")
        if float(self.bg_prefilter) < 0.0 or float(self.z0c_smooth_px) < 0.0:
            raise ValueError("prior.bg_prefilter and prior.z0c_smooth_px must be >= 0")
        if self.mo_psi and not (self.projection == "mesh" and self.mo_init):
            raise ValueError("prior.mo_psi=true needs projection='mesh' AND mo_init=true (it shapes the column)")
        # A negative float div_source_c would slip past the depth/layers guard below (which
        # only fires for those projections) AND past the projection='unit' consumer (gated on
        # `> 0.0`), and be silently dropped. Reject it loudly and consistently for every
        # projection — the orographic source amplitude (~c/H) is physically >= 0. A TENSOR
        # value is the calibration script differentiating and may transiently go negative, so
        # it is exempt (same exemption as the double-count guard).
        if not torch.is_tensor(self.div_source_c) and float(self.div_source_c) < 0.0:
            raise ValueError(f"prior.div_source_c must be >= 0, got {self.div_source_c}")
        # depth + explicit source double-counts the orographic divergence (module
        # docstring) — reject floats; a TENSOR div_source_c is the calibration
        # script differentiating through the pipeline and must not be blocked.
        # Same for layers/mesh: their terrain bottom BC (w = u.grad h; mesh via the
        # metric terms) IS the orographic source — adding div_source on top would
        # count the terrain forcing twice.
        if (
            self.projection in ("depth", "layers", "mesh")
            and not torch.is_tensor(self.div_source_c)
            and float(self.div_source_c) != 0.0
        ):
            raise ValueError(
                f"prior.div_source_c != 0 with projection={self.projection!r} double-counts the "
                "orographic divergence — pair the source with projection='unit'"
            )


def construct_wind_preprojection(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    elevation_m: torch.Tensor,
    z0: torch.Tensor,
    d: torch.Tensor,
    z0_coarse: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: WindPriorConfig,
    upsample_mode: str = "nearest",
    meta: dict[str, torch.Tensor] | None = None,
    t2m: torch.Tensor | None = None,
    skin_t: torch.Tensor | None = None,
    u_up: torch.Tensor | None = None,
    v_up: torch.Tensor | None = None,
    blh: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ConstructAux]:
    """Stages 1-4 of the prior — interp (+ ``bg_prefilter`` de-lattice), Jackson-Hunt,
    roughness (+ stability, ``z0c_smooth_px`` de-block), diurnal, vegetation shear —
    stopped immediately BEFORE the mass projection. This is the yawenz terrain/roughness
    CONSTRUCTION: no mass or momentum solve.

    Returns ``(u, v, aux)``, where ``aux`` carries the intermediates
    :func:`project_wind` needs: ``dtemp`` (skin-air contrast on the fine grid, or None —
    drives ``stab_alpha_k``), the smooth interpolated background ``u_i``/``v_i`` (the
    ``div_source_c`` forcing under ``projection='unit'``; the speed feature of the alpha
    paths), and the fine-grid upper-air inputs ``u_up_i``/``v_up_i``/``blh_i`` (the veer
    anchors and the PBLH lid — upsampled HERE with the same ``upsample_mode`` as the
    surface level, consumed by the projection). ``compute_wind_prior`` == this +
    :func:`project_wind`, byte-identical; the physics head
    (``vernier/physics/wind_head.py``) inserts its neural residual between them.

    (``cloud`` is a PROJECTION-stage input — the ``alpha_source`` stability paths — so it
    lives on :func:`project_wind`, not here.)

    Args (units in brackets; z-space is the CALLER's problem):
      u_lr, v_lr     (..., h, w)   HRRR wind [m/s], coarse OR already-fine grid
                                   (upsampled to ``hw`` iff spatial dims differ,
                                   with ``upsample_mode`` == the run's
                                   ``residual_mode`` — non-negotiable, see above).
      elevation_m    (..., H, W)   terrain elevation [m], broadcastable to the
                                   fine wind shape.
      z0, d, z0_coarse (..., H, W) roughness length / displacement / coarse
                                   log-mean over the true HRRR cells [m] (roughness_100m_v1016.zarr).
      hw, dx                       fine grid shape and spacing [m].
      meta                         {'lat','lon','doy','hour'} per-sample scalars,
                                   broadcastable to the leading dims — required
                                   iff ``cfg.diurnal_c > 0``.
      u_up, v_up     (..., h, w)   HRRR wind at ``cfg.veer_z`` [m/s], coarse or
                                   fine (upsampled like u_lr/v_lr). Required iff
                                   ``cfg.veer``; builds the VEERING column.
      blh            (..., h, w)   HRRR boundary-layer height [m], coarse or fine.
                                   Required iff ``cfg.h0_blh_c > 0``; reduced to
                                   ONE lid per sample (crop mean) and clamped.
      t2m, skin_t    (..., h, w)   HRRR 2 m air / surface skin temperature [K],
                                   coarse OR fine (upsampled like u_lr). Their
                                   contrast ``dtemp = skin_t - t2m`` drives the
                                   stability factor (``cfg.stab_k``) and the
                                   buoyancy diurnal term (``cfg.c_temp``); both
                                   are inert unless BOTH temperatures are passed.
    """
    tgt_hw = (int(hw[0]), int(hw[1]))
    u_i, v_i = interp_background(u_lr, v_lr, tgt_hw, cfg, upsample_mode)

    # UPPER-LEVEL wind (HRRR u80/v80) on the fine grid, or None. Upsampled with the SAME
    # mode as the surface level — the two anchors of the veering column must be interpolated
    # identically or the fitted direction shear is a resampling artifact.
    u_up_i = v_up_i = None
    if bool(cfg.veer):
        if u_up is None or v_up is None:
            raise ValueError(
                "compute_wind_prior: prior.veer=True needs u_up/v_up (HRRR u80/v80) — "
                "compose the `hrrr_upper` dataset child"
            )
        u_up_i = u_up.float() if tuple(u_up.shape[-2:]) == tgt_hw else upsample_hw(u_up, tgt_hw, upsample_mode)
        v_up_i = v_up.float() if tuple(v_up.shape[-2:]) == tgt_hw else upsample_hw(v_up, tgt_hw, upsample_mode)

    # PBLH [m] on the fine grid, or None — the projection reduces it to one lid per
    # sample; upsampled here so every coarse input crosses grids in ONE place.
    blh_i = None
    if blh is not None:
        blh_i = blh.float() if tuple(blh.shape[-2:]) == tgt_hw else upsample_hw(blh, tgt_hw, upsample_mode)

    # Surface-air temperature contrast (skin_t - t2m) [K] on the fine grid, or None.
    # Drives the stability factor and the buoyancy diurnal term; both stay inert
    # (bit-exact neutral reference) unless BOTH temperatures are supplied.
    dtemp = None
    if t2m is not None and skin_t is not None:
        st = skin_t.float() if tuple(skin_t.shape[-2:]) == tgt_hw else upsample_hw(skin_t, tgt_hw, upsample_mode)
        at = t2m.float() if tuple(t2m.shape[-2:]) == tgt_hw else upsample_hw(t2m, tgt_hw, upsample_mode)
        dtemp = st - at

    du = dv = None
    if cfg.jh_enabled:
        du, dv = jackson_hunt_perturbation(
            u_i,
            v_i,
            elevation_m,
            dx=dx,
            z_out=cfg.z_out,
            z0_rep=cfg.jh_z0_rep,
            a_jh=cfg.a_jh,
            L_c=cfg.jh_L_c,
            k_cutoff_slope=cfg.k_cutoff_slope,
        )

    z0c_ratio = z0_coarse
    if float(cfg.z0c_smooth_px) > 0.0:
        # de-block the coarse roughness reference (log-space: z0c is a log-mean aggregate).
        # Scoped to the log-profile RATIO only — veg-shear's sub-grid term keeps the raw
        # blocky reference so a fitted veg_shear_c is unaffected by this default.
        z0c_ratio = torch.exp(gauss_blur_hw(torch.log(z0_coarse.clamp_min(1e-6)), float(cfg.z0c_smooth_px)))
    r = log_profile_ratio(z0, d, z0c_ratio, z_out=cfg.z_out, h_b=cfg.h_b, coarse_d=bool(cfg.rough_coarse_d))
    # Stability modulation of the roughness deviation (skip entirely when off to keep the
    # neutral reference bit-exact — do NOT compute 1+(r-1)*1, which is not fp-identity).
    if (torch.is_tensor(cfg.stab_k) or cfg.stab_k != 0.0) and dtemp is not None:
        stab = stability_factor(dtemp, cfg.stab_k, cfg.stab_dT0)
        r = 1.0 + (r - 1.0) * stab  # broadcasting lifts r to dtemp's leading dims
        # A rough pixel (r < 1) amplified by a large stab (up to 1 + stab_k) can drive r
        # negative and FLIP the wind sign. Clamp to >= 0 UNCONDITIONALLY — the g != 1 branch
        # below already floors via clamp_min(1e-6), but the rough_gamma == 1 path skips it.
        # No-op on the pinned rough_gamma=0.7392 path (clamp_min(1e-6) subsumes clamp_min(0)).
        r = r.clamp_min(0.0)
    g = cfg.rough_gamma
    if torch.is_tensor(g) or g != 1.0:  # r ** gamma, tensor-safe (r > 0); gamma -> 0 disables roughness
        r = r.clamp_min(1e-6) ** g
    r = torch.broadcast_to(r, u_i.shape)
    u = u_i * r + (du if du is not None else 0.0)
    v = v_i * r + (dv if dv is not None else 0.0)

    # Type-based gates (mirror stab_k/div_source_c and diurnal.py's cd_off/ct_off):
    # a TENSOR amplitude stays on even at value 0 so calibration keeps gradient flow;
    # a float 0.0 takes the off path — the neutral reference stays bit-exact.
    zenith_on = torch.is_tensor(cfg.diurnal_c) or cfg.diurnal_c != 0.0
    temp_on = (torch.is_tensor(cfg.c_temp) or cfg.c_temp != 0.0) and dtemp is not None
    if zenith_on or temp_on:
        if zenith_on and (meta is None or any(k not in meta for k in ("lat", "lon", "doy", "hour"))):
            raise ValueError("compute_wind_prior: diurnal_c > 0 needs meta = {lat, lon, doy, hour}")
        ele_b = torch.broadcast_to(elevation_m.float(), u.shape)
        dt_b = torch.broadcast_to(dtemp, u.shape) if (temp_on and dtemp is not None) else None
        z = torch.zeros(())
        m = meta if zenith_on and meta is not None else None
        u_d, v_d = diurnal_slope_wind(
            ele_b,
            dx,
            m["lat"] if m is not None else z,
            m["lon"] if m is not None else z,
            m["doy"] if m is not None else z,
            m["hour"] if m is not None else z,
            c_d=cfg.diurnal_c if zenith_on else 0.0,
            c_night=cfg.diurnal_c_night,
            dtemp=dt_b,
            c_temp=cfg.c_temp if temp_on else 0.0,
        )
        u, v = u + u_d, v + v_d

    # VEGETATION / ROUGHNESS-EDGE (IBL) SHEAR — the along-flow advective adjustment of the
    # surface wind across a roughness step (WindPriorConfig.veg_shear_c). A TENSOR amplitude
    # stays on at value 0 for calibration gradient flow; a float 0.0 takes the OFF path so the
    # neutral reference is byte-exact (the term is NOT computed — no multiply-by-0).
    if torch.is_tensor(cfg.veg_shear_c) or cfg.veg_shear_c != 0.0:
        # SUB-GRID log-roughness s = ln z0 − ln z0_coarse (fine deviation from the 3 km log-mean):
        # the edges live here, so ∇s is ~0 in uniform terrain and peaks at land-cover boundaries.
        s = torch.log(z0.float().clamp_min(1e-6)) - torch.log(z0_coarse.float().clamp_min(1e-6))
        s = torch.broadcast_to(s, u_i.shape)
        # (U_i · ∇s) in PIXEL units (crop-valid central differences, reused from the projection);
        # this is |U_i| · (û · ∇)s. Deceleration ENTERING rougher terrain (∇s along the wind > 0).
        adv = u_i * _central_dx(s) + v_i * _central_dy(s)
        # + eps inside the sqrt: sqrt'(0) is inf and clamp_min zeroes the gradient below
        # the floor, so exactly-zero wind gives 0 * inf = NaN in the backward pass (see
        # projection3d.advect_step, where this cost a run).
        speed = torch.sqrt(u_i.square() + v_i.square() + 1e-12).clamp_min(1e-3)
        # δU_veg = −c · (U_i · ∇s) · û = −c · adv · U_i / |U_i| — a vector along the wind, so it
        # transforms exactly like U_i under x-flip (the scalar adv is flip-invariant; û carries it).
        gveg = -cfg.veg_shear_c * adv / speed
        u = u + gveg * u_i
        v = v + gveg * v_i

    return u, v, ConstructAux(u_i=u_i, v_i=v_i, dtemp=dtemp, u_up_i=u_up_i, v_up_i=v_up_i, blh_i=blh_i)


def compute_wind_prior(
    u_lr: torch.Tensor,
    v_lr: torch.Tensor,
    elevation_m: torch.Tensor,
    z0: torch.Tensor,
    d: torch.Tensor,
    z0_coarse: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: WindPriorConfig,
    upsample_mode: str = "nearest",
    meta: dict[str, torch.Tensor] | None = None,
    t2m: torch.Tensor | None = None,
    skin_t: torch.Tensor | None = None,
    cloud: torch.Tensor | None = None,
    u_up: torch.Tensor | None = None,
    v_up: torch.Tensor | None = None,
    blh: torch.Tensor | None = None,
    diag: dict | None = None,
    rotation: WindRotation | None = None,
    elevation_halo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PHYSICAL m/s wind prior at ``hw`` on the fine grid — the pre-projection
    construction (:func:`construct_wind_preprojection`, which documents every arg)
    followed by the configured mass-consistent projection (+ the optional Chorin
    momentum loop under ``projection='mesh'``, :func:`project_wind`).

    ``cloud`` (total cloud cover [%], coarse or fine) feeds only the
    ``alpha_source='cloud'|'learned'`` stability paths of the projection stage;
    ``diag`` (optional dict) receives solver telemetry — see :func:`project_wind`.

    ``rotation`` (a :class:`vernier.data.wind_frame.WindRotation`, ``hrrr_wind_frame: earth``):
    the wind inputs (``u_lr``/``v_lr`` and the veer level ``u_up``/``v_up``) are
    EARTH-relative; they are rotated to the GRID frame the construction and the mesh solve
    differentiate in, and the solved wind is rotated back to earth. ``None`` = grid frame
    throughout (byte-identical to the legacy prior). wiki/data/wind_frame.md."""
    if rotation is not None:
        u_lr, v_lr = rotation.to_grid(u_lr, v_lr)
        if u_up is not None and v_up is not None:
            u_up, v_up = rotation.to_grid(u_up, v_up)
    u, v, aux = construct_wind_preprojection(
        u_lr,
        v_lr,
        elevation_m,
        z0,
        d,
        z0_coarse,
        hw,
        dx,
        cfg,
        upsample_mode=upsample_mode,
        meta=meta,
        t2m=t2m,
        skin_t=skin_t,
        u_up=u_up,
        v_up=v_up,
        blh=blh,
    )
    u, v = project_wind(
        u,
        v,
        elevation_m,
        z0,
        d,
        hw,
        dx,
        cfg,
        u_i=aux["u_i"],
        v_i=aux["v_i"],
        dtemp=aux["dtemp"],
        u_up_i=aux["u_up_i"],
        v_up_i=aux["v_up_i"],
        blh_i=aux["blh_i"],
        meta=meta,
        t2m=t2m,
        cloud=cloud,
        diag=diag,
        elevation_halo=elevation_halo,
    )
    if rotation is not None:
        u, v = rotation.to_earth(u, v)
    return u, v


def _apply_speed_factor(
    u: torch.Tensor, v: torch.Tensor, cfg: WindPriorConfig, dtemp: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bulk speed factor ``exp(speed_k0 + speed_k1 * tanh(dtemp / stab_dT0))`` (WindPriorConfig.speed_k0/k1) on the
    delivered wind: a positive scalar field, so it commutes with the earth/grid rotation and leaves directions and the
    fine structure's shape untouched. Both 0 = no-op (byte-identical). Applied at the END of :func:`project_wind`, the
    ONE function both the prior (compute_wind_prior) and the physics head (WindPhysicsHead.solve, the training mean)
    call — it first lived in compute_wind_prior only, so the training mean silently ran without it (2026-10-20)."""
    k0, k1 = cfg.speed_k0, cfg.speed_k1
    if not (torch.is_tensor(k0) or torch.is_tensor(k1) or float(k0) != 0.0 or float(k1) != 0.0):
        return u, v
    lg = torch.as_tensor(k0, dtype=u.dtype, device=u.device)
    if dtemp is not None:
        lg = lg + torch.as_tensor(k1, dtype=u.dtype, device=u.device) * torch.tanh(
            torch.broadcast_to(dtemp.float(), u.shape) / float(cfg.stab_dT0)
        )
    f = torch.exp(lg)
    return u * f, v * f


def project_wind(
    u: torch.Tensor,
    v: torch.Tensor,
    elevation_m: torch.Tensor,
    z0: torch.Tensor,
    d: torch.Tensor,
    hw: tuple[int, int],
    dx: float,
    cfg: WindPriorConfig,
    *,
    u_i: torch.Tensor,
    v_i: torch.Tensor,
    dtemp: torch.Tensor | None = None,
    u_up_i: torch.Tensor | None = None,
    v_up_i: torch.Tensor | None = None,
    blh_i: torch.Tensor | None = None,
    meta: dict[str, torch.Tensor] | None = None,
    t2m: torch.Tensor | None = None,
    cloud: torch.Tensor | None = None,
    diag: dict | None = None,
    elevation_halo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 5 of the prior — the configured mass-consistent projection (+ the optional
    Chorin momentum loop under ``projection='mesh'``) — factored out of
    :func:`compute_wind_prior` so the neural physics head and the prior share ONE
    implementation. It is the FINAL dense operation on every delivered field.

    ``u``/``v`` are the constructed pre-projection wind [m/s] on the fine grid ``hw``;
    ``u_i``/``v_i``/``dtemp`` are :func:`construct_wind_preprojection`'s ``aux``
    intermediates (the smooth interpolated background feeding the alpha-path speed
    feature and the ``projection='unit'`` div source; the skin-air contrast driving the
    ``stab_alpha_k`` bend).

    ``diag`` (optional dict) receives convergence telemetry from the FINAL mesh solve —
    ``cg_iters`` / ``cg_rel_res`` (:func:`vernier.physics.projection3d.mass_project_mesh`) —
    plus ``mom_rounds`` / ``mom_rel_change`` describing the momentum loop.

    ``elevation_halo`` (optional, physical m, ``(..., H+2m, W+2m)``): the same terrain grown by a
    margin ``m`` (the loader's ``terrain_halo``). Read only under ``proj3d_forcing=anomaly`` /
    ``proj3d_pad_px > 0`` (mesh): the anomaly box and the padded solve domain then see real
    terrain instead of replicate padding. Its core is overwritten with ``elevation_m``."""
    tgt_hw = (int(hw[0]), int(hw[1]))
    dtemp_tile = dtemp  # the tile-shaped dtemp for the speed factor (the padded solve pads its own copy)

    if cfg.projection in ("layers", "mesh"):
        # TIER-2 multi-layer solve / TIER-3b 3-D mesh solve: the orographic forcing
        # enters via the terrain bottom BC (layers: w = u.grad h; mesh: the
        # terrain-following metric terms), so no div_source is passed —
        # __post_init__ rejects a float div_source_c != 0 here; a tensor one
        # (calibration exemption) is IGNORED by this branch, exactly like
        # weight-mode knobs under projection='unit'.
        ele = torch.broadcast_to(elevation_m.float(), u.shape)
        # TIER-3a Froude-blocking: bend alpha per-sample by stability when stab_alpha_k is
        # on AND dtemp is available. Off (float 0 / no thermo child) keeps the FIXED scalar
        # proj3d_alpha — the byte-identical tier-2 path (do NOT compute exp(0)).
        alpha: float | torch.Tensor = cfg.proj3d_alpha
        if cfg.alpha_source == "cloud":
            # WindNinja's exact per-pixel stability alpha (wn_alpha.py): Pasquill class
            # from Holtslag-vanUlden Qsw (flat-surface solar zenith x cloud attenuation)
            # + the 10 m INTERP wind speed — the same inputs WN's wxModel runs used.
            # Replaces proj3d_alpha AND stab_alpha_k (the table encodes stability).
            if cloud is None:
                raise ValueError("compute_wind_prior: alpha_source='cloud' needs the hrrr_cloud child (cloud=None)")
            if meta is None or any(k not in meta for k in ("lat", "lon", "doy", "hour")):
                raise ValueError("compute_wind_prior: alpha_source='cloud' needs meta = {lat, lon, doy, hour}")
            from vernier.physics.solar import cos_solar_zenith
            from vernier.physics.wn_alpha import wn_cloud_alpha

            cl = cloud.float()
            cl = cl if tuple(cl.shape[-2:]) == tgt_hw else upsample_hw(cl, tgt_hw, "bilinear")
            speed10 = torch.sqrt(u_i.square() + v_i.square())
            cz = cos_solar_zenith(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
            while cz.ndim < speed10.ndim:
                cz = cz.unsqueeze(-1)
            if cfg.wn_solar_slope:
                # WN's Solar+Shade: beam incidence on the slope, terrain-shaded
                from vernier.physics.wn_alpha import pasquill_alpha
                from vernier.physics.wn_solar import slope_corrected_sinpsi, solar_azimuth

                az = solar_azimuth(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
                ele4 = torch.broadcast_to(elevation_m.float(), u_i.shape).reshape(-1, u_i.shape[-3], *tgt_hw)[:, :1]
                sp = slope_corrected_sinpsi(ele4, dx, cz.reshape(-1, 1, 1, 1), az.reshape(-1, 1, 1, 1))
                sp_b = sp.reshape(-1, 1, *tgt_hw)
                cc_f = (torch.broadcast_to(cl, speed10.shape) / 100.0).clamp(0.0, 1.0)
                from vernier.physics.wn_alpha import holtslag_qsw as _hq

                qsw_a = _hq(
                    torch.broadcast_to(sp_b, speed10.reshape(-1, 1, *tgt_hw).shape).reshape(speed10.shape), cc_f
                )
                alpha = pasquill_alpha(qsw_a, speed10, cc_f).reshape(-1, 1, *tgt_hw)
            else:
                alpha = wn_cloud_alpha(torch.broadcast_to(cl, speed10.shape), speed10, cz).reshape(-1, 1, *tgt_hw)
        elif cfg.alpha_source == "learned":
            # Trainable per-pixel alpha (alpha_net.py): same physical inputs as the WN
            # Pasquill table, smooth and differentiable. Replaces proj3d_alpha AND
            # stab_alpha_k (the net encodes stability itself). Gradients reach the net
            # through the solve's implicit-diff dL/dalpha.
            if meta is None or any(k not in meta for k in ("lat", "lon", "doy", "hour")):
                raise ValueError("compute_wind_prior: alpha_source='learned' needs meta = {lat, lon, doy, hour}")
            from vernier.physics.alpha_net import build_alpha_features
            from vernier.physics.solar import cos_solar_zenith

            speed10 = torch.sqrt(u_i.square() + v_i.square())
            cz_l = cos_solar_zenith(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
            sp_flat = speed10.reshape(-1, 1, *tgt_hw)
            cl_l = None
            if cloud is not None:
                cl_f = cloud.float()
                cl_f = cl_f if tuple(cl_f.shape[-2:]) == tgt_hw else upsample_hw(cl_f, tgt_hw, "bilinear")
                cl_l = (torch.broadcast_to(cl_f, speed10.shape) / 100.0).reshape(-1, 1, *tgt_hw)
            dt_l = torch.broadcast_to(dtemp, speed10.shape).reshape(-1, 1, *tgt_hw) if dtemp is not None else None
            feats = build_alpha_features(
                sp_flat,
                elevation_m,
                dx,
                cz_l.reshape(-1, 1, 1, 1),
                dtemp=dt_l,
                cloud_frac=cl_l,
            )
            alpha = cfg.alpha_net(feats)  # type: ignore[operator]  # validated non-None in __post_init__
        elif (torch.is_tensor(cfg.stab_alpha_k) or cfg.stab_alpha_k != 0.0) and dtemp is not None:
            # Per-sample spatial-mean dtemp (over H, W) -> (B, 1, 1, 1) broadcast; stable
            # (dtemp<0) shrinks alpha (flow-around/curl), unstable grows it (flow-over). exp
            # keeps alpha > 0; clamp to [0.02, 50] guards the solver at extreme dtemp. See
            # WindPriorConfig.stab_alpha_k for the physics and the per-sample rationale.
            dtemp_mean = torch.broadcast_to(dtemp, u.shape).mean(dim=(-2, -1), keepdim=True)
            k = cfg.stab_alpha_k if torch.is_tensor(cfg.stab_alpha_k) else torch.as_tensor(float(cfg.stab_alpha_k))
            alpha = (cfg.proj3d_alpha * torch.exp(k * torch.tanh(dtemp_mean / float(cfg.stab_dT0)))).clamp(0.02, 50.0)
        if cfg.projection == "mesh":
            # TIER-3b: true 3-D terrain-following solve — metric terms in the interior
            # operator, open lateral boundaries, curl in the solution (projection3d).
            # mo_init (shared knob with layers) shears the initial column by the
            # neutral log law at per-pixel layer heights — the WindNinja-style
            # height-varying divergence source. mo_psi upgrades it to the full
            # Monin-Obukhov similarity column (Path A component 2).
            l_mo = None
            bl_mo = None
            if cfg.mo_psi and cfg.mo_init:
                if cloud is None or t2m is None:
                    raise ValueError(
                        "compute_wind_prior: mo_psi=true needs the hrrr_cloud child AND t2m "
                        "(hrrr_thermo child or the hrrr conditioner)"
                    )
                if meta is None or any(k not in meta for k in ("lat", "lon", "doy", "hour")):
                    raise ValueError("compute_wind_prior: mo_psi=true needs meta = {lat, lon, doy, hour}")
                from vernier.physics.solar import cos_solar_zenith
                from vernier.physics.wn_alpha import holtslag_qsw
                from vernier.physics.wn_profile import obukhov_length, wn_bl_height

                cl_f = cloud.float()
                cl_f = cl_f if tuple(cl_f.shape[-2:]) == tgt_hw else upsample_hw(cl_f, tgt_hw, "bilinear")
                cc_frac = (cl_f / 100.0).clamp(0.0, 1.0)
                t2m_f = t2m.float()
                t2m_f = t2m_f if tuple(t2m_f.shape[-2:]) == tgt_hw else upsample_hw(t2m_f, tgt_hw, "bilinear")
                cz2 = cos_solar_zenith(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
                spd10 = torch.sqrt(u_i.square() + v_i.square())
                while cz2.ndim < spd10.ndim:
                    cz2 = cz2.unsqueeze(-1)
                if cfg.wn_solar_slope:
                    from vernier.physics.wn_solar import slope_corrected_sinpsi, solar_azimuth

                    az2 = solar_azimuth(meta["lat"], meta["lon"], meta["doy"], meta["hour"])
                    ele4b = torch.broadcast_to(elevation_m.float(), spd10.shape).reshape(-1, spd10.shape[-3], *tgt_hw)[
                        :, :1
                    ]
                    sp2 = slope_corrected_sinpsi(ele4b, dx, cz2.reshape(-1, 1, 1, 1), az2.reshape(-1, 1, 1, 1))
                    sinpsi2 = torch.broadcast_to(sp2.reshape(-1, 1, *tgt_hw), spd10.reshape(-1, 1, *tgt_hw).shape)
                    sinpsi2 = sinpsi2.reshape(spd10.shape)
                else:
                    sinpsi2 = torch.broadcast_to(cz2, spd10.shape)
                qsw = holtslag_qsw(sinpsi2, torch.broadcast_to(cc_frac, spd10.shape))
                if cfg.wn_surface_props:
                    from vernier.physics.wn_solar import wn_surface_props

                    alb_p, bow_p, cg_p = wn_surface_props(torch.broadcast_to(z0.float(), spd10.shape))
                else:
                    alb_p = torch.tensor(0.1, device=spd10.device)
                    bow_p = torch.tensor(1.0, device=spd10.device)
                    cg_p = torch.tensor(0.15, device=spd10.device)
                l_field, u_star = obukhov_length(
                    qsw,
                    torch.broadcast_to(cc_frac, spd10.shape),
                    torch.broadcast_to(t2m_f, spd10.shape),
                    spd10,
                    torch.broadcast_to(z0.float(), spd10.shape),
                    z_ref=float(cfg.z_out),
                    albedo=alb_p,
                    bowen=bow_p,
                    cg=cg_p,
                )
                lat_b = torch.broadcast_to(meta["lat"].float(), spd10.shape)
                bl_mo = wn_bl_height(u_star, l_field, lat_b).reshape(-1, 1, *tgt_hw)
                l_mo = l_field.reshape(-1, 1, *tgt_hw)

            # PBLH-DRIVEN LID: one H0 per sample from the crop-mean boundary-layer height,
            # clamped to a physical window. Off (h0_blh_c == 0) leaves cfg.H0 untouched, so
            # the constant-lid path stays byte-identical. NB blh is depth above the LOCAL
            # surface while H0 is clearance above the crop's HIGHEST terrain — different
            # quantities, which is why the coefficient is fitted rather than assumed 1.
            H0_eff: float | torch.Tensor = cfg.H0
            if (float(cfg.h0_blh_c.detach()) if isinstance(cfg.h0_blh_c, torch.Tensor) else float(cfg.h0_blh_c)) > 0.0:
                if blh_i is None:
                    raise ValueError(
                        "compute_wind_prior: prior.h0_blh_c > 0 needs blh (HRRR boundary-layer "
                        "height) — compose the `hrrr_upper` dataset child"
                    )
                blh_b = torch.broadcast_to(blh_i, u.shape)
                # crop mean -> one lid per sample; reshape(-1) matches the solver's fold
                blh_s = blh_b.mean(dim=(-2, -1)).reshape(-1)
                _c = cfg.h0_blh_c if isinstance(cfg.h0_blh_c, torch.Tensor) else float(cfg.h0_blh_c)
                H0_eff = (_c * blh_s).clamp(float(cfg.h0_blh_min), float(cfg.h0_blh_max))

            # SOLVE DOMAIN (proj3d_forcing / proj3d_pad_px): the forcing terrain and a padded domain
            # with the crop's λ = 0 sides moved off the tile. Off (full, 0) = the legacy bare-tile
            # solve, byte-identical (no tensor is touched).
            pad = int(cfg.proj3d_pad_px)
            if cfg.proj3d_forcing != "full" or pad > 0:
                hh0, ww0 = tgt_hw

                def _pad_hw(x):
                    if not torch.is_tensor(x) or pad == 0 or x.ndim < 2 or tuple(x.shape[-2:]) != tgt_hw:
                        return x
                    lead = tuple(x.shape[:-2])
                    y = F.pad(x.reshape(-1, 1, hh0, ww0), (pad, pad, pad, pad), mode="replicate")
                    return y.reshape(*lead, hh0 + 2 * pad, ww0 + 2 * pad)

                if elevation_halo is not None:
                    hp = elevation_halo.float()
                    m = (int(hp.shape[-1]) - ww0) // 2
                    if int(hp.shape[-2]) != hh0 + 2 * m or int(hp.shape[-1]) != ww0 + 2 * m or m < pad:
                        raise ValueError(
                            f"project_wind: terrain halo {tuple(hp.shape[-2:])} does not wrap the {hh0}x{ww0} tile "
                            f"with a >= proj3d_pad_px={pad} px margin"
                        )
                    lead = torch.broadcast_shapes(tuple(ele.shape[:-2]), tuple(hp.shape[:-2]))
                    full_e = hp.expand(*lead, hh0 + 2 * m, ww0 + 2 * m).clone()
                    full_e[..., m : m + hh0, m : m + ww0] = ele.expand(*lead, hh0, ww0)
                else:
                    m, full_e = pad, _pad_hw(ele)
                if cfg.proj3d_forcing == "anomaly":
                    # sub-HRRR-grid terrain + the tile mean (the lid is max(h) + H0, so a physical
                    # offset keeps H0 meaningful; the operator only sees relative heights)
                    base = ele.mean(dim=(-2, -1), keepdim=True)
                    full_e = solve_terrain_anomaly(full_e, dx, float(cfg.proj3d_anom_l)) + base
                o = m - pad
                ele = full_e[..., o : o + hh0 + 2 * pad, o : o + ww0 + 2 * pad]
                ele = torch.broadcast_to(ele, (*u.shape[:-2], hh0 + 2 * pad, ww0 + 2 * pad))
                u, v, z0, d = _pad_hw(u), _pad_hw(v), _pad_hw(z0), _pad_hw(d)
                alpha, dtemp = _pad_hw(alpha), _pad_hw(dtemp)
                u_up_i, v_up_i, l_mo, bl_mo = _pad_hw(u_up_i), _pad_hw(v_up_i), _pad_hw(l_mo), _pad_hw(bl_mo)
            if float(cfg.proj3d_terrain_sigma_px) > 0:
                # smooth the solve terrain (on the padded domain when padded, so the tile edge sees real terrain)
                ele = gauss_blur_hw(ele.contiguous(), float(cfg.proj3d_terrain_sigma_px))

            def _mesh_project(
                uu: torch.Tensor,
                vv: torch.Tensor,
                lam_init: torch.Tensor | None = None,
                return_lam: bool = False,
                u_col: torch.Tensor | None = None,
                v_col: torch.Tensor | None = None,
                w_col: torch.Tensor | None = None,
                return_layers: bool = False,
                return_w: bool = False,
                ele_solve: torch.Tensor | None = None,
                H0_solve: float | torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, ...]:
                return mass_project_mesh(
                    uu,
                    vv,
                    ele if ele_solve is None else ele_solve,
                    dx,
                    n_layers=int(cfg.proj3d_layers),
                    H0=H0_eff if H0_solve is None else H0_solve,
                    alpha=alpha,
                    vgrowth=cfg.proj3d_vgrowth,
                    iters=int(cfg.proj3d_iters),
                    tol=float(cfg.proj3d_tol),
                    precond=str(cfg.proj3d_precond),
                    surface_recon=str(cfg.proj3d_recon),
                    mo_init=bool(cfg.mo_init),
                    z0=z0 if cfg.mo_init else None,
                    d=d if cfg.mo_init else None,
                    mo_z_ref=cfg.z_out,
                    mo_blend=cfg.mo_blend,
                    l_mo=l_mo,
                    bl_mo=bl_mo,
                    mo_stab_k=cfg.mo_stab_k,
                    dtemp=dtemp if cfg.mo_init else None,
                    u_up=u_up_i if cfg.mo_init else None,
                    v_up=v_up_i if cfg.mo_init else None,
                    z_up=float(cfg.veer_z),
                    stab_dT0=float(cfg.stab_dT0),
                    u_col=u_col,
                    v_col=v_col,
                    w_col=w_col,
                    lam_init=lam_init,
                    return_lam=return_lam,
                    return_layers=return_layers,
                    return_w=return_w,
                    diag=diag,  # each solve overwrites: the telemetry describes the LAST (delivered) one
                )

            if int(cfg.momentum_iters) == 0:
                if cfg.proj3d_remove == "terrain":
                    # Terrain-only removal: the flat-terrain solve of the same construction removes just the
                    # background's own divergence; subtracting its correction keeps that divergence, so the delivered
                    # correction is the terrain-induced part only. The flat tile sits at the tile-mean elevation with
                    # the lid raised by max(h) - mean(h), i.e. the same mean column depth as the real solve.
                    u_c, v_c = u, v
                    lead = tuple(ele.shape[:-2])
                    e_mean = ele.mean(dim=(-2, -1), keepdim=True)
                    rise = (ele.amax(dim=(-2, -1)) - ele.mean(dim=(-2, -1))).reshape(-1)
                    H0_flat = (H0_eff.reshape(-1) if isinstance(H0_eff, torch.Tensor) else float(H0_eff)) + rise
                    u_t, v_t = _mesh_project(u_c, v_c)
                    u_f, v_f = _mesh_project(
                        u_c, v_c, ele_solve=e_mean.expand(*lead, *ele.shape[-2:]), H0_solve=H0_flat
                    )
                    u, v = u_c + (u_t - u_f), v_c + (v_t - v_f)
                else:
                    u, v = _mesh_project(u, v)
                if diag is not None:
                    diag["mom_rounds"] = 0
            else:
                # Weakly-nonlinear momentum: alternate advection (momentum half) with the
                # mass projection — Chorin-style iteration toward steady inviscid Euler.
                # Each re-projection is WARM-STARTED with the previous multiplier (successive
                # solves differ only by the advection perturbation), so deep iteration is
                # cheap; momentum_tol > 0 stops each element (sample x frame) once ITS field change stalls.
                drag_f = None
                drag_depth = float(cfg.momentum_drag_h)
                if float(cfg.momentum_drag) > 0.0:
                    # surface drag per pixel: Cd / momentum_drag_h [1/m], Cd from the local z0
                    cd = (0.4 / torch.log((10.0 / z0.clamp(1e-4, 5.0)).clamp_min(1.5))) ** 2
                    # DRAG DEPTH is deliberately DECOUPLED from the h_b fit: momentum_drag and
                    # 1/h are perfectly collinear here, and a live h_b gradient through this
                    # term (~91% of dL/dh_b when drag=2) drags h_b to the box floor, destroying
                    # the roughness blend it parameterizes. momentum_drag_h > 0 = explicit fixed
                    # depth; 0 = follow h_b's value with the gradient detached (the objective the
                    # registry rows were fitted under). See the momentum_drag_h field docs.
                    _dh = float(cfg.momentum_drag_h)
                    _eff = _dh / max(float(cfg.momentum_drag), 1e-12)
                    if _dh > 0.0 and float(cfg.momentum_drag) >= 2.0:
                        # CONVENTION GUARD: with an explicit depth, momentum_drag is a
                        # dimensionless multiplier on the physical scale and should be O(1).
                        # A large value here means a recipe written for the legacy
                        # "drag over h_b (~200 m)" convention is being run against an
                        # explicit depth — the two multiply, over-damping by ~h_b/_dh.
                        warnings.warn(
                            f"momentum_drag={float(cfg.momentum_drag)} with "
                            f"momentum_drag_h={_dh} m implies an effective drag depth of "
                            f"{_eff:.2f} m. With an explicit depth the multiplier is on the "
                            "PHYSICAL scale and should be ~1; >=2 means a recipe written for the "
                            "legacy convention (drag folded into h_b, ~200 m) is being run "
                            "against an explicit depth — the two multiply.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    if _dh <= 0.0:
                        _dh = float(cfg.h_b.detach() if isinstance(cfg.h_b, torch.Tensor) else cfg.h_b)
                    drag_f = float(cfg.momentum_drag) * cd / _dh
                    drag_depth = _dh
                if bool(cfg.momentum_layers):
                    # L2b: per-layer momentum with the vertical velocity CARRIED. Each round:
                    # advect every layer with its own wind (horizontal), keep w as the column's
                    # divergence reservoir, re-project (u3, v3, w) jointly. Without the w carry
                    # this loop is an amplifier (S -> 2.6x, judged 2026-08-14).
                    out = _mesh_project(u, v, lam_init=None, return_lam=True, return_layers=True, return_w=True)
                    u_srf, v_srf, u3, v3, _zl, lam_prev, w3 = out
                    drag3 = None
                    if drag_f is not None:
                        hh, ww = u3.shape[-2], u3.shape[-1]
                        drag3 = torch.broadcast_to(drag_f, u.shape).reshape(-1, 1, hh, ww)
                        if str(cfg.momentum_drag_layers) == "surface":
                            # the sink belongs to the surface layer: keep it only on layers whose centre is within
                            # the drag depth above ground (layer 0 always). Terrain-following layers: z_k = g + s_k D,
                            # so the per-pixel column depth is (z_1 - z_0) / (s_1 - s_0) and the AGL height s_k D.
                            from .projection3d import _sigma_geometry

                            n_lay = int(u3.shape[1])
                            _ds, _se, s_c = _sigma_geometry(n_lay, cfg.proj3d_vgrowth, u3.device, torch.float32)
                            zl = _zl.float().reshape(-1, n_lay, hh, ww)
                            depth = (zl[:, 1:2] - zl[:, 0:1]) / (s_c[1] - s_c[0])
                            agl = s_c.view(1, -1, 1, 1) * depth
                            keep = agl <= float(drag_depth)
                            keep[:, 0] = True
                            drag3 = drag3 * keep.to(drag3.dtype)
                    rounds, rel_change = 0, None
                    tol_m = float(cfg.momentum_tol)
                    active = torch.ones(u3.shape[0], dtype=torch.bool, device=u3.device)  # per-element stop
                    for _ in range(int(cfg.momentum_iters)):
                        u3_prev, v3_prev, w3_prev, lam_old = u3, v3, w3, lam_prev
                        us_prev, vs_prev = u_srf, v_srf
                        u3n, v3n = advect_step(
                            u3,
                            v3,
                            dx,
                            c=cfg.momentum_c,
                            speed_floor=float(cfg.momentum_floor),
                            visc=float(cfg.momentum_visc),
                            scheme=str(cfg.momentum_scheme),
                            drag=None if drag3 is None else drag3.expand(-1, u3.shape[1], -1, -1),
                        )
                        out = _mesh_project(
                            u,
                            v,
                            u_col=u3n,
                            v_col=v3n,
                            w_col=w3,
                            lam_init=lam_prev,
                            return_lam=True,
                            return_layers=True,
                            return_w=True,
                        )
                        u_srf, v_srf, u3, v3, _zl, lam_prev, w3 = out
                        if not bool(active.all()):
                            # stopped elements keep their state (per-sample result, batch-mate independent)
                            a4 = active.view(-1, 1, 1, 1)
                            a_s = active.view(*u_srf.shape[:-2], 1, 1)
                            u3, v3 = torch.where(a4, u3, u3_prev), torch.where(a4, v3, v3_prev)
                            w3, lam_prev = torch.where(a4, w3, w3_prev), torch.where(a4, lam_prev, lam_old)
                            u_srf, v_srf = torch.where(a_s, u_srf, us_prev), torch.where(a_s, v_srf, vs_prev)
                        rounds += 1
                        if tol_m > 0.0 or diag is not None:
                            with torch.no_grad():
                                num = (u3 - u3_prev).square().sum((1, 2, 3)) + (v3 - v3_prev).square().sum((1, 2, 3))
                                den = (u3_prev.square().sum((1, 2, 3)) + v3_prev.square().sum((1, 2, 3))).clamp_min(
                                    1e-30
                                )
                                rel_el = (num / den).sqrt()
                                rel_change = float(rel_el[active].max()) if bool(active.any()) else 0.0
                                if tol_m > 0.0:
                                    active = active & (rel_el >= tol_m)
                                    if not bool(active.any()):
                                        break
                    if diag is not None:
                        diag["mom_rounds"], diag["mom_rel_change"] = rounds, rel_change
                    u, v = u_srf, v_srf
                else:
                    u, v, lam_prev = _mesh_project(u, v, lam_init=None, return_lam=True)
                    rounds, rel_change = 0, None
                    tol_m = float(cfg.momentum_tol)
                    # Per-element stop: an element (sample x frame) freezes after the round its OWN
                    # relative change drops below momentum_tol, so its prior does not depend on which
                    # other samples share the batch (the old pooled-over-batch test made a calm tile
                    # batched with rough ones run extra rounds: up to 0.24 m/s at fsmom8).
                    active = torch.ones(u.shape[:-2], dtype=torch.bool, device=u.device)
                    for _ in range(int(cfg.momentum_iters)):
                        u_prev, v_prev, lam_old = u, v, lam_prev
                        u, v = advect_step(
                            u,
                            v,
                            dx,
                            c=cfg.momentum_c,
                            speed_floor=float(cfg.momentum_floor),
                            visc=float(cfg.momentum_visc),
                            scheme=str(cfg.momentum_scheme),
                            drag=drag_f,
                        )
                        u, v, lam_prev = _mesh_project(u, v, lam_init=lam_prev, return_lam=True)
                        if not bool(active.all()):
                            a2 = active[..., None, None]
                            u, v = torch.where(a2, u, u_prev), torch.where(a2, v, v_prev)
                            lam_prev = torch.where(active.reshape(-1, 1, 1, 1), lam_prev, lam_old)
                        rounds += 1
                        if tol_m > 0.0 or diag is not None:
                            with torch.no_grad():
                                num = (u - u_prev).square().sum((-2, -1)) + (v - v_prev).square().sum((-2, -1))
                                den = (u_prev.square().sum((-2, -1)) + v_prev.square().sum((-2, -1))).clamp_min(1e-30)
                                rel_el = (num / den).sqrt()
                                rel_change = float(rel_el[active].max()) if bool(active.any()) else 0.0
                                if tol_m > 0.0:
                                    active = active & (rel_el >= tol_m)
                                    if not bool(active.any()):
                                        break
                    if diag is not None:
                        diag["mom_rounds"], diag["mom_rel_change"] = rounds, rel_change
            if pad > 0:  # crop the padded solve back to the tile
                u = u[..., pad : pad + tgt_hw[0], pad : pad + tgt_hw[1]]
                v = v[..., pad : pad + tgt_hw[0], pad : pad + tgt_hw[1]]
        else:
            # TIER-2 extensions: geometric layer stretching (proj3d_vgrowth; 1.0 = uniform) and the
            # MO log-profile vertical initialization (mo_init; False = uniform column). Both default to
            # the byte-identical base solve; mo_init reuses the roughness z0/d already computed above.
            u, v = mass_project_layers(
                u,
                v,
                ele,
                dx,
                n_layers=int(cfg.proj3d_layers),
                H0=cfg.H0,
                alpha=alpha,
                vgrowth=cfg.proj3d_vgrowth,
                mo_init=bool(cfg.mo_init),
                z0=z0 if cfg.mo_init else None,
                d=d if cfg.mo_init else None,
                mo_z_ref=cfg.z_out,
            )
    elif cfg.projection != "none":
        weight = None
        if cfg.projection == "depth":
            ele = torch.broadcast_to(elevation_m.float(), u.shape)
            h_rel = ele - ele.amin(dim=(-2, -1), keepdim=True)
            H0 = cfg.H0 if torch.is_tensor(cfg.H0) else torch.as_tensor(float(cfg.H0))
            weight = torch.maximum(H0 - h_rel, 0.1 * H0)  # tensor-friendly (calibration fits H0)
        div_source = None
        if torch.is_tensor(cfg.div_source_c) or cfg.div_source_c > 0.0:
            # Orographic divergence source S = c * (u_i . grad h), pixel units so it lands in
            # the projection's central-difference metric (dx cancels: physical S = c*(u.grad h)/H
            # -> pixel S = dx*S_phys = c*(u_i*dh/dx_px + v_i*dh/dy_px)/H, and c/H is div_source_c).
            # Built from the SMOOTH interpolated wind (u_i, v_i) — NOT the post-adjustment field —
            # so the constraint is linear and one-pass (Fable's determinant #1).
            ele = torch.broadcast_to(elevation_m.float(), u_i.shape)
            div_source = cfg.div_source_c * (u_i * _central_dx(ele) + v_i * _central_dy(ele))
        u, v = mass_project(u, v, weight=weight, div_source=div_source)
    return _apply_speed_factor(u, v, cfg, dtemp_tile)
