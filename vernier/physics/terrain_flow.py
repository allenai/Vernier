"""Jackson-Hunt / WAsP-class linearized terrain speed-up (wiki/prior.md).

The genuine momentum upgrade over WindNinja's mass-only solve: linearized
potential-flow perturbation over topography, evaluated spectrally, with a scalar
inner-layer amplification. Produces ridge-crest speed-up and valley slow-down
that mass conservation alone provably cannot (its horizontal adjustment is a
gradient field). Known validity limits — linearization breaks on steep slopes
(no separation, no lee rotors) — are handled by a smooth spectral taper; the
learned residual owns what the taper removes.

Numerics: per (B*T) 2-D slice — plane-detrend the elevation, Tukey-window
(non-periodic tiles), rfft2; for each wavevector k with slice-mean background
wind U = (Ubar, Vbar):

    s(k)  = kx*Ubar + ky*Vbar              (along-wind wavenumber component)
    d_u(k) = A * hhat(k) * s(k) * kx/|k| * exp(-|k| z_out) * taper(k)
    d_v(k) = A * hhat(k) * s(k) * ky/|k| * exp(-|k| z_out) * taper(k)

with the scalar Jackson-Hunt inner-layer amplification
``A = a_jh * ln(L_c / z0) / ln(z_out / z0)`` (the WAsP-class simplification of
the matched asymptotics — NOT the full JH solution; ``a_jh`` is CALIBRATED
against stations by scripts/calibrate_prior.py and absorbs the crudeness).
Analytic anchor for the a_jh=1, A=1 outer solution: fractional crest speed-up
over a low 2-D ridge ~ h/L; the classic JH engineering rule ~ 2h/L corresponds
to inner-layer amplification ~ 2 (tests/physics/test_jackson_hunt.py checks the
outer solution against direct quadrature of the same integral).

Everything is fp32, differentiable, and FLIP-SAFE: elevation is a scalar field
(plain spatial flips), and the background wind enters as data — no dependence on
the terrain-normal channels (whose sign convention does not survive
StreamRandomFlip; see wiki/prior.md "augmentation").
"""

from __future__ import annotations

import math

import torch


def _tukey_2d(h: int, w: int, alpha: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    def _tukey(n: int) -> torch.Tensor:
        x = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
        win = torch.ones(n, device=device, dtype=dtype)
        a = max(alpha, 1e-6)
        lo = x < a / 2
        hi = x > 1 - a / 2
        win[lo] = 0.5 * (1 + torch.cos(2 * math.pi / a * (x[lo] - a / 2)))
        win[hi] = 0.5 * (1 + torch.cos(2 * math.pi / a * (x[hi] - 1 + a / 2)))
        return win

    return _tukey(h).view(-1, 1) * _tukey(w).view(1, -1)


def _plane_detrend(h2d: torch.Tensor) -> torch.Tensor:
    """Remove the least-squares plane a + b*x + c*y per (N, H, W) slice —
    closed-form on the centered coordinate grid (x, y zero-mean and orthogonal,
    so the normal equations diagonalize)."""
    n, hh, ww = h2d.shape
    dev, dt = h2d.device, h2d.dtype
    y = torch.arange(hh, device=dev, dtype=dt) - (hh - 1) / 2.0
    x = torch.arange(ww, device=dev, dtype=dt) - (ww - 1) / 2.0
    yy, xx = y.view(1, -1, 1), x.view(1, 1, -1)
    mean = h2d.mean(dim=(-2, -1), keepdim=True)
    hc = h2d - mean
    bx = (hc * xx).sum(dim=(-2, -1), keepdim=True) / (xx.square().sum() * hh)
    by = (hc * yy).sum(dim=(-2, -1), keepdim=True) / (yy.square().sum() * ww)
    return hc - bx * xx - by * yy


def jackson_hunt_perturbation(
    u_ref: torch.Tensor,
    v_ref: torch.Tensor,
    elevation_m: torch.Tensor,
    dx: float,
    z_out: float = 10.0,
    z0_rep: float = 0.03,
    a_jh: float = 1.0,
    L_c: float = 1000.0,
    k_cutoff_slope: float = 0.3,
    window_alpha: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearized terrain wind perturbation ``(du, dv)`` in the units of
    ``u_ref``/``v_ref`` (physical m/s expected).

    Shapes: ``u_ref``/``v_ref`` ``(..., H, W)`` (leading dims folded to slices);
    ``elevation_m`` broadcastable to them, PHYSICAL metres (denormalize the
    z-scored terrain channel before calling). ``dx`` grid spacing [m].

    The background wind for the linear operator is the SLICE MEAN of
    (u_ref, v_ref) — HRRR variation across a 25-50 km tile is small, and a
    constant-U operator stays FFT-diagonal (exact, cheap). Validity taper:
    ``1 / (1 + (|k| h_rms / k_cutoff_slope)^4)`` attenuates wavelengths whose
    slope proxy exceeds the linearization limit (~0.3). Zero-mean by
    construction (k=0 mode is zero)."""
    if u_ref.shape != v_ref.shape:
        raise ValueError("jackson_hunt_perturbation: u_ref/v_ref shapes must match")
    *lead, hh, ww = u_ref.shape
    u2 = u_ref.float().reshape(-1, hh, ww)
    v2 = v_ref.float().reshape(-1, hh, ww)
    hel = torch.broadcast_to(elevation_m.float(), u_ref.shape).reshape(-1, hh, ww)
    dev, dt = u2.device, u2.dtype

    hdet = _plane_detrend(hel)
    hwin = hdet * _tukey_2d(hh, ww, window_alpha, dev, dt)
    h_hat = torch.fft.rfft2(hwin)

    ky = 2.0 * math.pi * torch.fft.fftfreq(hh, d=dx, device=dev).to(dt).view(-1, 1)
    kx = 2.0 * math.pi * torch.fft.rfftfreq(ww, d=dx, device=dev).to(dt).view(1, -1)
    kmag = torch.sqrt(kx.square() + ky.square()).clamp_min(1e-12)

    ubar = u2.mean(dim=(-2, -1), keepdim=True)
    vbar = v2.mean(dim=(-2, -1), keepdim=True)
    s = kx * ubar + ky * vbar  # (N, H, W_r) along-wind wavenumber component

    h_rms = hwin.reshape(hwin.shape[0], -1).std(dim=-1).clamp_min(1e-6).view(-1, 1, 1)
    taper = 1.0 / (1.0 + (kmag * h_rms / max(k_cutoff_slope, 1e-6)).pow(4))
    decay = torch.exp(-kmag * z_out)
    amp = a_jh * math.log(max(L_c, 10.0 * z0_rep) / z0_rep) / math.log(max(z_out, 2.0 * z0_rep) / z0_rep)

    base = h_hat * s * (decay * taper / kmag) * amp
    du = torch.fft.irfft2(base * kx, s=(hh, ww))
    dv = torch.fft.irfft2(base * ky, s=(hh, ww))
    return du.reshape(*lead, hh, ww), dv.reshape(*lead, hh, ww)
