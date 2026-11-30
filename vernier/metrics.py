"""Validation metrics and the losses that share their sums.

Inputs are clean tensors, ``(B, C, T, H, W)`` unless a function says otherwise. Each ``*_sums`` function returns
``(numerator, count)`` pairs, so shards and ranks can be pooled before the final division.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pointwise


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE over valid cells only. ``mask`` broadcasts over ``pred`` (e.g. a
    per-frame ``[B,1,T,H,W]`` mask applies to all channels). Returns a scalar
    tensor (differentiable) — used as the FM training loss when station targets
    carry an observation-operator mask. With ``mask=None`` it's a plain MSE.

    ``weights`` is an optional per-CHANNEL multiplier (length ``pred.shape[1]``):
    it scales each channel's per-measurement contribution in the NUMERATOR only —
    the divisor stays the raw valid-cell count, so the pooled count-weighting
    (samples/channels with more observations matter proportionally more) is
    preserved, and all-ones weights reproduce the unweighted loss exactly."""
    if mask is None and weights is None:
        return F.mse_loss(pred, target)
    se = (pred - target) ** 2
    if weights is not None:
        se = se * weights.to(se.dtype).to(se.device).view(1, -1, *([1] * (pred.ndim - 2)))
    if mask is None:
        return se.mean()
    m = mask.to(pred.dtype)
    if m.shape != pred.shape:
        m = m.expand_as(pred)
    return (se * m).sum() / m.sum().clamp_min(1.0)


def masked_mse_channel_sums(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel ``(Σ weighted squared-error, Σ valid-count)`` for pooling.

    The count is deliberately unweighted: ``weights`` scale each variable's
    numerator only, matching :func:`masked_mse`. Summing these outputs across
    batches/ranks and then dividing produces the same value as running
    :func:`masked_mse` once over the concatenated validation set, without giving
    partial batches or sparse masks equal weight.
    """
    se = (pred - target) ** 2
    if weights is not None:
        se = se * weights.to(se.dtype).to(se.device).view(1, -1, *([1] * (pred.ndim - 2)))
    if mask is None:
        m = torch.ones_like(pred)
    else:
        m = mask.to(pred.dtype)
        if m.shape != pred.shape:
            m = m.expand_as(pred)
    reduce_dims = (0, *range(2, pred.ndim))
    return (se * m).sum(dim=reduce_dims), m.sum(dim=reduce_dims)


def atrous_bands(x: torch.Tensor, J: int) -> list[torch.Tensor]:
    """Undecimated à-trous (Burt–Adelson) split of the H,W axes of an ``(N, C, H, W)``
    tensor into ``J`` dyadic detail octaves + a coarse residual
    (binomial kernel, reflect padding; the bands telescope: they sum back to the input exactly). Returned FINE→coarse: element j (0-indexed,
    j < J) covers wavelengths ~[2^(j+1), 2^(j+2)] px and the last element is the coarse
    residual — callers that expose band NAMES reverse to the public coarse→fine order.
    Channels are split independently. Used by the phase/amplitude val metrics."""
    n, c, h, w = x.shape
    k5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype) / 16.0
    k5r, k5c = k5.view(1, 1, 1, 5), k5.view(1, 1, 5, 1)
    bands, cur = [], x.reshape(n * c, 1, h, w)
    for j in range(J):
        d = 2**j
        p = 2 * d
        s = F.conv2d(F.pad(cur, (p, p, 0, 0), mode="reflect"), k5r, dilation=d)
        s = F.conv2d(F.pad(s, (0, 0, p, p), mode="reflect"), k5c, dilation=d)
        bands.append(cur - s)
        cur = s
    bands.append(cur)
    return [b.reshape(n, c, h, w) for b in bands]


@torch.no_grad()
def atrous_band_gain_sums(
    pred: torch.Tensor,
    target: torch.Tensor,
    background: torch.Tensor,
    mask: torch.Tensor | None,
    variables: Sequence[str],
    *,
    pooled: bool = True,
    prefix: str = "val",
) -> dict[str, tuple[float, float]]:
    """Station skill gained by retaining each fixed detail band or coarse residual.

    Six detail octaves yield b0..b5, coarse to fine; the remaining low-pass is
    coarseband. The ladder is independent of the configured CurlDiv loss.
    On a 100 m grid, b0 is approximately 6.4-12.8 km and coarseband >12.8 km.

    Fields are (B,C,T,H,W), in the SAME space as the caller's pointwise skill.
    Filter the dense prediction, then score at matching valid station cells.
    Return private sum/count fuels for (SE(pred - band) - SE(pred)) / SE(HRRR),
    finalized only after pooling batches/ranks. This is leave-one-band-out,
    not a score against band-filtered sparse observations. The coarse residual
    includes the field level; these overlapping-band gains are not additive.
    """
    if pred.ndim != 5 or pred.shape != target.shape or pred.shape != background.shape:
        raise ValueError("Band gains require matching (B,C,T,H,W) fields")
    if pred.shape[1] != len(variables):
        raise ValueError("Band gains require one variable name per channel")
    octaves = 6
    # Omit the entire fixed ladder on crops smaller than its coarsest nominal
    # wavelength; never substitute a different band under the same metric name.
    if min(pred.shape[-2:]) <= 2 ** (octaves + 1):
        return {}
    pred, target, background = pred.float(), target.float(), background.float()
    valid = torch.ones_like(pred, dtype=torch.bool) if mask is None else mask.bool().expand_as(pred)
    # A nonfinite dense prediction contaminates filtered neighbors. Exclude its
    # entire channel/frame plane rather than replacing it with synthetic texture.
    valid = valid & torch.isfinite(pred).all((-2, -1), keepdim=True)
    valid = valid & torch.isfinite(target) & torch.isfinite(background)
    pred = torch.where(torch.isfinite(pred), pred, 0.0)
    err = torch.where(valid, pred - target, 0.0)
    ref_err = torch.where(valid, background - target, 0.0)
    dims = (0, 2, 3, 4)
    counts = valid.sum(dims).double()
    ref_se = ref_err.square().sum(dims, dtype=torch.float64)
    out: dict[str, tuple[float, float]] = {}

    def add(suffix: str, numerators: torch.Tensor) -> None:
        for i, name in enumerate(variables):
            out[f"{prefix}/{name}/{suffix}"] = (float(numerators[i]), float(counts[i]))
        if pooled:
            out[f"{prefix}/{suffix}"] = (float(numerators.sum()), float(counts.sum()))

    add("_band_gain_ref", ref_se)
    b, c, t, h, w = pred.shape
    bands = atrous_bands(pred.reshape(b * c * t, 1, h, w), octaves)
    for name, band in zip([*(f"b{j}" for j in range(5, -1, -1)), "coarseband"], bands, strict=True):
        band = torch.where(valid, band.reshape_as(pred), 0.0)
        # (err-band)^2 - err^2, avoiding cancellation of two large error sums.
        delta_se = (band.square() - 2 * err * band).sum(dims, dtype=torch.float64)
        add(f"_{name}_gain_delta", delta_se)
    return out


def fineband_energy(x: torch.Tensor, n_oct: int = 2) -> torch.Tensor:
    """Per-pixel FINE-scale energy of a field: the summed squares of its ``n_oct``
    finest à-trous octaves (on the 100 m grid, n_oct=2 -> 200-800 m wavelengths —
    where per-pixel speckle and station bullseyes live). Input ``(B, C, T, H, W)``;
    output the same shape (each channel/frame independently). Constant and
    smooth-ramp fields score ~0; pixel noise scores high. Used by the
    ``val/<var>/bullseye_ratio`` station-burn-in monitor (vernier/eval_metrics.py)."""
    b, c, t, h, w = x.shape
    f = x.float().reshape(b * c * t, 1, h, w)
    bands = atrous_bands(f, n_oct)  # fine -> coarse, n_oct details + coarse residual
    e = torch.zeros_like(f)
    for d in bands[:n_oct]:
        e = e + d.square()
    return e.reshape(b, c, t, h, w)


def static_edge(static: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` static covariates -> ``(B, H, W)`` edge strength: the gradient magnitude (forward differences)
    averaged over channels — large where land cover / embedding / terrain change between neighbouring pixels."""
    st = static.float()
    gy = F.pad(st[..., 1:, :] - st[..., :-1, :], (0, 0, 0, 1))
    gx = F.pad(st[..., :, 1:] - st[..., :, :-1], (0, 1, 0, 0))
    return (gx.square() + gy.square()).sqrt().mean(1)


def edge_share_sums(
    x: torch.Tensor, static: torch.Tensor, q: float = 0.9, n_oct: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Imprint monitor: how much of a field's FINE-band energy sits where the static input has edges.
    ``x`` ``(B, C, T, H, W)``, ``static`` ``(B, S, T', H, W)`` (first frame used). Per sample the top ``1-q`` share of
    pixels by :func:`static_edge` is the edge set; returns per channel ``(C,)`` the fine-band energy
    (:func:`fineband_energy`, ``n_oct`` finest octaves) summed over edge pixels, and summed over all pixels — their
    ratio is the edge share, ``1-q`` (0.10) for a field with no preference for edges, 1 for one living only on them."""
    on, tot = edge_share_sums_by_octave(x, static, q, n_oct)
    return on[:n_oct].sum(0), tot[:n_oct].sum(0)


def edge_share_sums_by_octave(
    x: torch.Tensor, static: torch.Tensor, q: float = 0.9, n_oct: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-octave form of :func:`edge_share_sums`: ``(n_oct, C)`` energy on the edge set and ``(n_oct, C)`` total,
    octave j = à-trous detail j (fine -> coarse: 200-400, 400-800 m, 0.8-1.6, 1.6-3.2 km on the 100 m grid). The edge
    set is the same for every octave, so the per-octave shares say at which scale a field follows the static edges."""
    b, c, t, h, w = x.shape
    bands = atrous_bands(x.float().reshape(b * c * t, 1, h, w), n_oct)[:n_oct]
    e = static_edge(static[:, :, 0])  # (B, H, W)
    thr = torch.quantile(e.flatten(1), q, dim=1)[:, None, None]
    on = (e > thr)[:, None, None].float()  # strict: a flat static (thr 0) selects only its real edges
    on = on.expand(b, c, t, h, w).reshape(b * c * t, 1, h, w)
    en = torch.stack([d.square() for d in bands])  # (n_oct, BCT, 1, H, W)
    e_on = (en * on).sum((2, 3, 4)).reshape(n_oct, b, c, t).sum((1, 3))
    e_all = en.sum((2, 3, 4)).reshape(n_oct, b, c, t).sum((1, 3))
    return e_on, e_all


def _tile_quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    """Per-tile quantile of ``(B, H, W)`` -> ``(B, 1, 1)``."""
    return torch.quantile(x.flatten(1), q, dim=1)[:, None, None]


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of ``(B, H, W)`` with reflect padding."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    g = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (g / sigma) ** 2)
    k = k / k.sum()
    y = x[:, None].float()
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y[:, 0]


def _tile_corr(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tile Pearson correlation of ``(B, H, W)`` fields over ``mask`` -> (corr (B,), valid (B,))."""
    m = torch.ones_like(x, dtype=torch.bool) if mask is None else mask
    n = m.flatten(1).sum(1).float().clamp_min(1)
    mx = (x * m).flatten(1).sum(1) / n
    my = (y * m).flatten(1).sum(1) / n
    xc, yc = (x - mx[:, None, None]) * m, (y - my[:, None, None]) * m
    sxx, syy = xc.square().flatten(1).sum(1), yc.square().flatten(1).sum(1)
    sxy = (xc * yc).flatten(1).sum(1)
    ok = (sxx > 1e-12) & (syy > 1e-12) & (n >= 64)
    return sxy / torch.sqrt(sxx * syy).clamp_min(1e-12), ok


def _ridge_lstsq(a: torch.Tensor, y: torch.Tensor, lam: float = 1e-6) -> torch.Tensor:
    """Batched ridge least squares ``argmin |a x - y|^2 + lam |x|^2`` for ``a (B, N, k)``, ``y (B, N, m)`` -> ``(B, k, m)``.
    Well defined on rank-deficient designs (a flat tile has an all-zero |grad terrain| column), unlike the CUDA
    lstsq driver, which assumes full rank and returns non-finite residuals there."""
    k = a.shape[-1]
    g = a.mT @ a + lam * torch.eye(k, device=a.device, dtype=a.dtype)
    return torch.linalg.solve(g, a.mT @ y)


def _tile_partial_corr(y: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tile partial correlation of y with x given the controls z: ``y, x`` ``(B, N)``, ``z`` ``(B, N, k)``.
    Both y and x are residualised on [1, z] by least squares, then correlated."""
    b, n = y.shape
    a = torch.cat([torch.ones(b, n, 1, device=y.device), z], 2)
    sol = _ridge_lstsq(a, torch.stack([y, x], 2))  # (B, k+1, 2)
    res = torch.stack([y, x], 2) - a @ sol
    ry, rx = res[..., 0], res[..., 1]
    sxy = (ry * rx).sum(1)
    sxx, syy = (rx * rx).sum(1), (ry * ry).sum(1)
    ok = (sxx > 1e-12) & (syy > 1e-12)
    return sxy / torch.sqrt(sxx * syy).clamp_min(1e-12), ok


def _hsic_norm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Normalised HSIC per tile: ``x`` ``(B, n, dx)``, ``y`` ``(B, n, dy)``, Gaussian kernels at the median pairwise
    distance (per tile), centred; tr(KxH KyH) / sqrt(tr(KxH KxH) tr(KyH KyH)) in [0, 1]."""

    def kern(v: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(v, v).square()
        med = torch.quantile(d2.flatten(1), 0.5, dim=1).clamp_min(1e-8)[:, None, None]
        k = torch.exp(-d2 / med)
        k = k - k.mean(1, keepdim=True) - k.mean(2, keepdim=True) + k.mean((1, 2), keepdim=True)
        return k

    kx, ky = kern(x), kern(y)
    num = (kx * ky).sum((1, 2))
    den = torch.sqrt((kx * kx).sum((1, 2)) * (ky * ky).sum((1, 2))).clamp_min(1e-12)
    return num / den


def imprint2_sums(
    delta: torch.Tensor,
    emb: torch.Tensor,
    terrain: torch.Tensor,
    z0: torch.Tensor | None,
    uv_prior: torch.Tensor | None,
    resid_std: torch.Tensor | None,
    uv_idx: tuple[int, ...] = (2, 3),
    flat_std_z: float = 20.0 / 693.0,
    calm_ms: float = 1.0,
    margin: int = 4,
    prior_resid: torch.Tensor | None = None,
    hsic_n: int = 1024,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The imprint monitor: per-tile statistics of a correction field
    ``delta`` ``(B, C, H, W)`` (z-space) against EMBEDDING-ONLY edges — pixels where the surface embedding changes most
    (top 10 % of its gradient per tile) but the terrain does not (bottom 50 %) and the NLCD roughness ``z0`` is constant —
    compared with NON-EDGE pixels (bottom 50 % of both gradients, z0 constant). Returns ``{name: (sum over tiles, n tiles)}``
    per channel index so a validator can accumulate means; every value is a per-tile number averaged over tiles, never an
    energy-pooled ratio. Names (``c`` = channel, ``j`` = à-trous octave 200_400 / 400_800):
      ``c/lift_embonly@j``       mean band energy on embedding-only edges / on non-edges (1 = no preference, >1 = imprint)
      ``c/lift_embonly_flat@j``  the same on FLAT tiles only (elevation std below ``flat_std_z``, z units: 20 m by default)
      ``c/lift_emb@j``           lift on all top-10 % embedding edges (terrain and z0 not excluded), for reference
      ``c/lift_shuffled@j``      the null: the next tile's edge and non-edge masks applied to this tile (geometry alone)
      ``c/excess_phys@j``        (edge − non-edge) mean band energy in PHYSICAL units² (resid_std² applied; m²/s² for wind)
      ``c/jump_ratio_embonly``   mean squared 1-px jump of ``delta`` across embedding-only edge pairs / across non-edge pairs
      ``c/jump_ratio_embonly_flat``  the same on flat tiles
    and, when ``uv_prior`` ``(B, 2, H, W)`` (physical m/s) is given, for the wind pair ``uv_idx``:
      ``wind/along_frac@j``      share of the fine wind correction's energy along the prior wind (non-calm pixels)
      ``wind/lift_embonly_along@j`` / ``wind/lift_embonly_cross@j``   lifts of the along- and cross-wind components
      ``wind/asym_embonly@j``    upwind/downwind asymmetry of |fine wind| one pixel either side of an embedding-only edge,
                                 (down − up)/(down + up): 0 for a symmetric stencil copy, > 0 for a response that lags downwind.
    Correlation family: per tile, signed and sign-free dependence of the fine correction on the covariates:
      ``c/corr_prior@j``        signed Pearson corr(Δ_fine, prior_fine) (``prior_resid`` = the prior's z residual): > 0 amplifies
                                the prior's own texture, < 0 cancels it, ~0 adds independent texture
      ``c/corr_tpi300@j`` / ``c/corr_tpi1000@j``   signed corr of the fine correction with terrain position (elevation minus its
                                3 / 10 px blur); for the wind pair the along-wind component is used (``wind/corr_tpi*``)
      ``c/pcorr_edge_emb@j``    partial corr(|∇Δ_fine|, |∇emb| | |∇terrain|, |∇ln z0|): edge co-location beyond terrain and
                                roughness, continuous version of the lift (``_flat`` stratum too)
      ``c/hsic_emb@j``          normalised HSIC (Gaussian kernels, median bandwidth, ``hsic_n`` subsampled pixels) between Δ_fine
                                residualised on terrain features and the embedding VECTOR: any functional dependence, sign-free;
                                ``c/hsic_emb_null@j`` pairs the tile with the next tile's embedding (the null)
      ``c/pcorr_edge_emb_prior@j`` / ``c/hsic_emb_prior@j``   the same two statistics on the prior's own fine band (calibration:
                                the physics prior's dependence on the embedding through NLCD and terrain).
    ``static_edge`` gradients; ``margin`` pixels are dropped at the tile border."""
    b, c, h, w = delta.shape
    m = margin
    inner = (slice(None), slice(m, h - m), slice(m, w - m))
    g_emb = static_edge(emb.float())[inner]
    g_ter = static_edge(terrain.float())[inner]
    e_emb = g_emb > _tile_quantile(g_emb, 0.9)
    ter_lo = g_ter <= _tile_quantile(g_ter, 0.5)
    if z0 is not None:
        lz = torch.log(z0.float().clamp_min(1e-4))
        gz = static_edge(lz[:, None])[inner]
        z0_const = gz <= 1e-6
    else:
        z0_const = torch.ones_like(e_emb)
    e_only = e_emb & ter_lo & z0_const
    non = (g_emb <= _tile_quantile(g_emb, 0.5)) & ter_lo & z0_const
    flat = terrain[:, 0].float()[inner].flatten(1).std(1) < flat_std_z  # (B,)
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def tile_mean(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-tile mean of x (B,H,W) over mask (B,H,W): (values (B,), valid (B,))."""
        n = mask.flatten(1).sum(1).float()
        v = (x * mask).flatten(1).sum(1) / n.clamp_min(1)
        return v, n >= 16

    def put(name: str, vals: torch.Tensor, ok: torch.Tensor) -> None:
        ok = ok & torch.isfinite(vals)  # a non-finite tile statistic is an invalid tile, never a NaN in the pooled sum
        out[name] = (torch.where(ok, vals, torch.zeros_like(vals)).sum(), ok.float().sum())

    bands = atrous_bands(delta.float().reshape(b * c, 1, h, w), 2)[:2]  # fine -> coarse: 200-400, 400-800 m
    e_only_r, non_r = e_only.roll(1, 0), non.roll(1, 0)
    for j, lab in enumerate(("200_400", "400_800")):
        en = bands[j].reshape(b, c, h, w)[:, :, m : h - m, m : w - m].square()
        for ci in range(c):
            x = en[:, ci]
            on, ok_on = tile_mean(x, e_only)
            off, ok_off = tile_mean(x, non)
            ok = ok_on & ok_off
            lift = on / off.clamp_min(1e-12)
            put(f"{ci}/lift_embonly@{lab}", lift, ok)
            put(f"{ci}/lift_embonly_flat@{lab}", lift, ok & flat)
            on_all, ok_all = tile_mean(x, e_emb)
            put(f"{ci}/lift_emb@{lab}", on_all / off.clamp_min(1e-12), ok_all & ok_off)
            on_s, ok_s = tile_mean(x, e_only_r)
            off_s, ok_s2 = tile_mean(x, non_r)
            put(f"{ci}/lift_shuffled@{lab}", on_s / off_s.clamp_min(1e-12), ok_s & ok_s2)
            # resid_std is the WIND pair's (σu, σv) unless it carries every channel: physical scale for the wind
            # channels (by their position in uv_idx), none for t2m / td (the 4-var recipes crashed here at step 100)
            rs = (
                None if resid_std is None else torch.as_tensor(resid_std).flatten()
            )  # (1, 2) / (2,) / (C,) all accepted
            if rs is not None and len(rs) == c:
                scale = float(rs[ci]) ** 2
            elif rs is not None and ci in uv_idx and len(rs) > list(uv_idx).index(ci):
                scale = float(rs[list(uv_idx).index(ci)]) ** 2
            else:
                scale = 1.0
            put(f"{ci}/excess_phys@{lab}", (on - off) * scale, ok)
        if uv_prior is not None:
            u = uv_prior[:, 0, m : h - m, m : w - m].float()
            v = uv_prior[:, 1, m : h - m, m : w - m].float()
            spd = torch.sqrt(u * u + v * v)
            ex, ey = u / spd.clamp_min(1e-6), v / spd.clamp_min(1e-6)
            wind = ~(spd < calm_ms)
            du = bands[j].reshape(b, c, h, w)[:, uv_idx[0], m : h - m, m : w - m]
            dv = bands[j].reshape(b, c, h, w)[:, uv_idx[1], m : h - m, m : w - m]
            along, cross = du * ex + dv * ey, -du * ey + dv * ex
            a2, c2 = along.square(), cross.square()
            tot, ok_t = tile_mean(a2 + c2, wind)
            al, _ = tile_mean(a2, wind)
            put(f"wind/along_frac@{lab}", al / tot.clamp_min(1e-12), ok_t)
            for nm, x in (("along", a2), ("cross", c2)):
                on, ok_on = tile_mean(x, e_only & wind)
                off, ok_off = tile_mean(x, non & wind)
                put(f"wind/lift_embonly_{nm}@{lab}", on / off.clamp_min(1e-12), ok_on & ok_off)
            # upwind/downwind asymmetry: |fine wind|^2 one pixel downwind vs upwind of each embedding-only edge pixel
            mag = a2 + c2
            ang = torch.atan2(ey, ex)
            dbin = torch.round(ang / (math.pi / 4)).long() % 8
            steps = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # (dy, dx) toward +col, +row
            down = torch.zeros_like(mag)
            up = torch.zeros_like(mag)
            for k, (dy, dx) in enumerate(steps):
                sel = dbin == k
                down = torch.where(sel, mag.roll((-dy, -dx), (1, 2)), down)  # value at p + d
                up = torch.where(sel, mag.roll((dy, dx), (1, 2)), up)  # value at p - d
            asym = (down - up) / (down + up + 1e-12)
            # forward differences put the edge pixel on one side of the jump: add the pixel after it so the set is
            # symmetric about the jump and a stencil copy scores 0
            e_sym = e_only | e_only.roll(1, 1) | e_only.roll(1, 2)
            av, ok_a = tile_mean(asym, e_sym & wind)
            put(f"wind/asym_embonly@{lab}", av, ok_a)
    # ---- correlation family: signed corr with the prior's fine band and terrain position, partial edge correlation with the
    # embedding given terrain and z0, and normalised HSIC of the correction on the embedding vector (with a null and the
    # prior itself as calibration)
    elev = terrain[:, 0].float()
    tpi = {300: (elev - _blur(elev, 3.0))[inner], 1000: (elev - _blur(elev, 10.0))[inner]}
    g_z0 = (
        static_edge(torch.log(z0.float().clamp_min(1e-4))[:, None])[inner]
        if z0 is not None
        else torch.zeros_like(g_emb)
    )
    ctrl = torch.stack([g_ter.flatten(1), g_z0.flatten(1)], 2)  # (B, N, 2)
    ctrl = (ctrl - ctrl.mean(1, keepdim=True)) / ctrl.std(1, keepdim=True).clamp_min(1e-8)
    ge = g_emb.flatten(1)
    gen_sub = torch.Generator(device="cpu").manual_seed(int(b * 7919 + h))
    n_in = (h - 2 * m) * (w - 2 * m)
    sub = torch.randperm(n_in, generator=gen_sub)[: min(hsic_n, n_in)].to(delta.device)
    emb_in = emb.float()[:, :, m : h - m, m : w - m].flatten(2).transpose(1, 2)  # (B, N, 64)
    emb_sub = emb_in[:, sub]
    emb_sub = (emb_sub - emb_sub.mean(1, keepdim=True)) / emb_sub.std(1, keepdim=True).clamp_min(1e-6)
    emb_null = emb_sub.roll(1, 0)
    tfeat = torch.stack(
        [elev[inner].flatten(1), tpi[300].flatten(1), tpi[1000].flatten(1), g_ter.flatten(1)], 2
    )  # (B, N, 4)
    tfeat = (tfeat - tfeat.mean(1, keepdim=True)) / tfeat.std(1, keepdim=True).clamp_min(1e-8)
    a_t = torch.cat([torch.ones(b, n_in, 1, device=delta.device), tfeat], 2)
    prior_bands = atrous_bands(prior_resid.float().reshape(b * c, 1, h, w), 2)[:2] if prior_resid is not None else None
    for j, lab in enumerate(("200_400", "400_800")):
        fine = bands[j].reshape(b, c, h, w)[:, :, m : h - m, m : w - m]  # (B, C, H', W')
        pf = prior_bands[j].reshape(b, c, h, w)[:, :, m : h - m, m : w - m] if prior_bands is not None else None
        if uv_prior is not None:
            u = uv_prior[:, 0, m : h - m, m : w - m].float()
            v = uv_prior[:, 1, m : h - m, m : w - m].float()
            spd = torch.sqrt(u * u + v * v)
            ex, ey = u / spd.clamp_min(1e-6), v / spd.clamp_min(1e-6)
            wind = ~(spd < calm_ms)
            along = fine[:, uv_idx[0]] * ex + fine[:, uv_idx[1]] * ey
            for r_px, t in tpi.items():
                cv, ok = _tile_corr(along, t, wind)
                put(f"wind/corr_tpi{r_px}@{lab}", cv, ok)
        for ci in range(c):
            x = fine[:, ci]
            if pf is not None:
                cv, ok = _tile_corr(x, pf[:, ci])
                put(f"{ci}/corr_prior@{lab}", cv, ok)
            if ci not in uv_idx:
                for r_px, t in tpi.items():
                    cv, ok = _tile_corr(x, t)
                    put(f"{ci}/corr_tpi{r_px}@{lab}", cv, ok)
            gx = static_edge(x[:, None]).flatten(1)
            pc, ok = _tile_partial_corr(gx, ge, ctrl)
            put(f"{ci}/pcorr_edge_emb@{lab}", pc, ok)
            put(f"{ci}/pcorr_edge_emb_flat@{lab}", pc, ok & flat)
            # HSIC: residualise the fine correction on terrain features, then test dependence on the embedding vector
            y = x.flatten(1)
            y_res = y - (a_t @ _ridge_lstsq(a_t, y[:, :, None]))[..., 0]
            ys = y_res[:, sub]
            ys = (ys - ys.mean(1, keepdim=True)) / ys.std(1, keepdim=True).clamp_min(1e-8)
            okh = y_res[:, sub].std(1) > 1e-8
            put(f"{ci}/hsic_emb@{lab}", _hsic_norm(emb_sub, ys[:, :, None]), okh)
            put(f"{ci}/hsic_emb_flat@{lab}", _hsic_norm(emb_sub, ys[:, :, None]), okh & flat)
            put(f"{ci}/hsic_emb_null@{lab}", _hsic_norm(emb_null, ys[:, :, None]), okh)
            if pf is not None:  # the prior's own fine band: calibration for both embedding statistics
                gp = static_edge(pf[:, ci][:, None]).flatten(1)
                pcp, okp = _tile_partial_corr(gp, ge, ctrl)
                put(f"{ci}/pcorr_edge_emb_prior@{lab}", pcp, okp)
                yp = pf[:, ci].flatten(1)
                yp_res = yp - (a_t @ _ridge_lstsq(a_t, yp[:, :, None]))[..., 0]
                yps = yp_res[:, sub]
                okhp = yps.std(1) > 1e-8
                yps = (yps - yps.mean(1, keepdim=True)) / yps.std(1, keepdim=True).clamp_min(1e-8)
                put(f"{ci}/hsic_emb_prior@{lab}", _hsic_norm(emb_sub, yps[:, :, None]), okhp)
    # across-edge jump ratio on the raw correction (1-px pairs), per channel and flat stratum
    d_in = delta.float()[:, :, m : h - m, m : w - m]
    emb_in = emb.float()[:, :, m : h - m, m : w - m]
    ter_in = terrain.float()[:, :, m : h - m, m : w - m]
    lz_in = torch.log(z0.float().clamp_min(1e-4))[:, m : h - m, m : w - m] if z0 is not None else None
    for axis in (2, 3):
        sl_a = (
            (slice(None), slice(None), slice(None, -1), slice(None))
            if axis == 2
            else (slice(None), slice(None), slice(None), slice(None, -1))
        )
        sl_b = (
            (slice(None), slice(None), slice(1, None), slice(None))
            if axis == 2
            else (slice(None), slice(None), slice(None), slice(1, None))
        )
        pe = (emb_in[sl_a] - emb_in[sl_b]).abs().mean(1)  # (B, H', W')
        pt = (ter_in[sl_a] - ter_in[sl_b]).abs().mean(1)
        pz = (
            (lz_in[sl_a[0], sl_a[2], sl_a[3]] - lz_in[sl_b[0], sl_b[2], sl_b[3]]).abs()
            if lz_in is not None
            else torch.zeros_like(pe)
        )
        edge_pair = (pe > _tile_quantile(pe, 0.9)) & (pt <= _tile_quantile(pt, 0.5)) & (pz <= 1e-6)
        non_pair = (pe <= _tile_quantile(pe, 0.5)) & (pt <= _tile_quantile(pt, 0.5)) & (pz <= 1e-6)
        jumps = (d_in[sl_a] - d_in[sl_b]).square()  # (B, C, H', W')
        for ci in range(c):
            on, ok_on = tile_mean(jumps[:, ci], edge_pair)
            off, ok_off = tile_mean(jumps[:, ci], non_pair)
            ratio, ok = on / off.clamp_min(1e-12), ok_on & ok_off
            key = f"{ci}/jump_ratio_embonly"
            for nm, msk in ((key, ok), (key + "_flat", ok & flat)):
                prev = out.get(nm, (torch.zeros((), device=delta.device), torch.zeros((), device=delta.device)))
                out[nm] = (prev[0] + (ratio * msk).sum(), prev[1] + msk.float().sum())
    return out


def station_band_pairs(
    idx: torch.Tensor, res_m: float, bands: Sequence[Sequence[float]]
) -> Iterator[tuple[slice, int, torch.Tensor, torch.Tensor]]:
    """The station pairs of the structure metrics (R_all, the variogram score), per distance band.

    ``idx`` = the valid station cells ``(N, 3)`` as ``(sample-time, y, x)`` rows, sorted by sample-time (the
    ``nonzero`` order of a ``(B*T, H, W)`` mask). Pairs never cross a sample-time. Yields, block by block and band by
    band, ``(sl, band_index, ii, jj)``: the block's rows ``idx[sl]`` and the upper-triangle pairs ``(ii[p], jj[p])``
    (indices into the block) whose separation ``d`` (cell offsets x ``res_m``) satisfies ``lo <= d < hi``; bands with
    no pair are skipped. Shared by :func:`station_structure_sums` and :func:`station_structure_member_sums` so both
    score exactly the same pairs. Blocks go through :func:`_station_pair_chunks`, so a large (Searchlight) block never
    builds an N-by-N matrix; its band may then arrive in several pieces."""
    coords = idx[:, 1:].to(torch.float32) * float(res_m)  # (N, 2)
    _, counts = torch.unique_consecutive(idx[:, 0], return_counts=True)
    start = 0
    for c in counts.tolist():
        sl = slice(start, start + c)
        start += c
        if c < 2:
            continue
        for bi, ii, jj in _station_pair_chunks(coords[sl], bands):
            if ii.numel():
                yield sl, bi, ii, jj


@torch.no_grad()
def _station_pair_chunks(coords: torch.Tensor, bands, *, dense_limit: int = 2048):
    """Exact unordered station pairs per band; large (Searchlight) domains avoid an N-by-N matrix.

    Radius queries bound each batch to 64 source stations. Pair work still scales with
    neighbour density; no subsampling or pair truncation changes the score.
    """
    if len(coords) <= dense_limit:
        d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
        for bi, (lo, hi) in enumerate(bands):
            ii, jj = ((d2 >= lo**2) & (d2 < hi**2)).triu(1).nonzero(as_tuple=True)
            yield bi, ii, jj
        return
    import numpy as np
    from scipy.spatial import cKDTree

    xy = coords.detach().cpu().numpy().astype(np.float64)
    tree = cKDTree(xy)
    # Include float32 rounding neighbours at the radius, then apply the exact
    # existing float32 [lo, hi) test below.
    radius = max(hi for _, hi in bands) * (1 + 4 * np.finfo(np.float32).eps)
    for start in range(0, len(xy), 64):
        neighbours = tree.query_ball_point(xy[start : start + 64], radius)
        for offset, found in enumerate(neighbours):
            i = start + offset
            js = np.asarray([j for j in found if j > i], dtype=np.int64)
            # Keep the same float32 distance comparisons as the small-domain path.
            jj = torch.as_tensor(js, device=coords.device)
            distance = (coords[jj] - coords[i]).square().sum(-1)
            for bi, (lo, hi) in enumerate(bands):
                selected = jj[(distance >= lo**2) & (distance < hi**2)]
                if selected.numel():
                    yield bi, torch.full_like(selected, i), selected


@torch.no_grad()
def station_structure_sums(
    obs: torch.Tensor,
    mask: torch.Tensor,
    groups: Sequence[Sequence[int]],
    group_names: Sequence[str],
    *,
    res_m: float,
    bands: Sequence[tuple[float, float]],
    gen: torch.Tensor,
    hrrr: torch.Tensor | None = None,
    sim: torch.Tensor | None = None,
    sim_channels: Sequence[int] | None = None,
    prior: torch.Tensor | None = None,
    prior_channels: Sequence[int] | None = None,
    strata: Sequence[tuple[str, Sequence[str], torch.Tensor]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Per-distance-band **second-order structure function** over station pairs — the
    scattered-data analog of a power spectrum, usable on sparse observations.

    For every station pair ``(i, j)`` in the same ``(sample, time)`` whose separation
    falls in a band, we accumulate, per variable ``group`` (wind = one vector group
    ``[u,v]``; scalars their own), for each field ``f`` ∈ {gen, obs, hrrr, sim}:

    * ``S_f(d) = ⟨ |Δf|² ⟩`` — the structure function (Σ over the group's channels of
      the squared pair difference), numerator ``Σ|Δf|²`` / count ``= #pairs``; and
    * the raw moments ``Σ(ΔfΔobs), ΣΔf, ΣΔobs, ΣΔf², ΣΔobs²`` (count ``= #pairs ×
      #chans``) so a pooled Pearson ``corr(Δf, Δobs)`` per band can be formed after
      cross-rank pooling (see :func:`finalize_structure_metrics`).

    All fields are sampled at the SAME valid station cells (obs mask), so every
    comparison uses identical pairs. ``sim`` is only scored on groups whose channels
    ⊆ ``sim_channels`` (WindNinja is wind-only). Everything is detached floats — this
    is a diagnostic, never in the autograd graph.

    ``strata`` (optional): ``(family, labels, ids)`` with per-cell stratum ids ``(B, 1, T, H, W)``
    (``-1`` = unassigned), as registered by the val strata ladders. Every moment is ALSO pooled
    per stratum under ``val_struct_strata/<family>/<label>/struct/<group>/<stat>@<tag>``; a pair
    counts toward the stratum of EITHER endpoint (once if both share it), so thin strata such as
    peaks still collect pairs and the pair's own contrast (e.g. peak vs valley) is scored with it.

    Returns a flat ``{key: (num, count)}`` dict to merge into the pooled val
    accumulators; keys are ``val/struct/<group>/<stat>@<lo>_<hi>``.
    """
    b, _, t, h, w = obs.shape
    out: dict[str, tuple[float, float]] = {}
    tags = [f"{int(lo)}_{int(hi)}" for lo, hi in bands]
    sim_ch = set(sim_channels) if sim_channels is not None else None
    prior_ch = set(prior_channels) if prior_channels is not None else None

    fields: dict[str, torch.Tensor] = {"gen": gen, "obs": obs}
    if hrrr is not None:
        fields["hrrr"] = hrrr
    if sim is not None:
        fields["sim"] = sim
    if prior is not None:
        fields["prior"] = prior

    def acc(key: str, num: float, cnt: float) -> None:
        o = out.get(key, (0.0, 0.0))
        out[key] = (o[0] + num, o[1] + cnt)

    for chans, gn in zip(groups, group_names):
        chans = list(chans)
        use_sim = sim is not None and (sim_ch is None or set(chans) <= sim_ch)
        use_prior = prior is not None and (prior_ch is None or set(chans) <= prior_ch)
        gmask = mask[:, chans[0]]
        for ci in chans[1:]:
            gmask = gmask & mask[:, ci]
        gmask = gmask.reshape(b * t, h, w)  # (B*T, H, W)
        idx = gmask.nonzero(as_tuple=False)
        if idx.shape[0] < 2:
            continue
        bt, ys, xs = idx[:, 0], idx[:, 1], idx[:, 2]
        # Per-station stratum ids per family: (N,) int64, -1 = unassigned.
        sids = [(fam, list(labels), ids.reshape(b * t, h, w)[bt, ys, xs].long()) for fam, labels, ids in (strata or ())]
        # Per-field residual points at the stations: field -> (N, G).
        fpts: dict[str, torch.Tensor] = {}
        for fn, fv in fields.items():
            if fn == "sim" and not use_sim:
                continue
            if fn == "prior" and not use_prior:
                continue
            fpts[fn] = torch.stack([fv[:, ci].reshape(b * t, h, w)[bt, ys, xs].float() for ci in chans], dim=1)
        for sl, bi, ii, jj in station_band_pairs(idx, res_m, bands):
            npairs = int(ii.shape[0])
            tag = tags[bi]
            obs_blk = fpts["obs"][sl]
            d_obs = obs_blk[ii] - obs_blk[jj]  # (P, G)
            y = d_obs.reshape(-1)
            # Pair -> stratum membership per family, (P, n_labels): endpoint i OR endpoint j.
            memb = []
            for fam, labels, sid in sids:
                s_blk = sid[sl]
                oh = torch.zeros(npairs, len(labels), device=s_blk.device)
                for end in (ii, jj):
                    e = s_blk[end]
                    ok = (e >= 0) & (e < len(labels))
                    oh[ok.nonzero(as_tuple=True)[0], e[ok]] = 1.0
                memb.append((fam, labels, oh))
            g = float(d_obs.shape[1])
            for fn, pts in fpts.items():
                blk = pts[sl]
                df = blk[ii] - blk[jj]  # (P, G)
                acc(f"val/struct/{gn}/s_{fn}@{tag}", float((df * df).sum()), float(npairs))
                # per-pair sums over the group's channels, pooled per stratum below
                sq = (df * df).sum(1)
                q = [sq]
                if fn != "obs":
                    q += [(df * d_obs).sum(1), df.sum(1), d_obs.sum(1), sq, (d_obs * d_obs).sum(1)]
                qm = torch.stack(q, dim=1).float()  # (P, 1 or 6)
                for fam, labels, oh in memb:
                    sums = (oh.T @ qm).tolist()  # (n_labels, k), one host sync per family
                    npl = oh.sum(0).tolist()
                    for li, lab in enumerate(labels):
                        n_l = float(npl[li])
                        if n_l <= 0:
                            continue
                        pre = f"val_struct_strata/{fam}/{lab}/struct/{gn}"
                        row = sums[li]
                        acc(f"{pre}/s_{fn}@{tag}", row[0], n_l)
                        if fn != "obs":
                            for st, v in zip(("exy", "ex", "ey", "ex2", "ey2"), row[1:]):
                                acc(f"{pre}/{fn}_{st}@{tag}", v, n_l * g)
                if fn == "obs":
                    continue
                x = df.reshape(-1)
                nxy = float(x.numel())
                acc(f"val/struct/{gn}/{fn}_exy@{tag}", float((x * y).sum()), nxy)
                acc(f"val/struct/{gn}/{fn}_ex@{tag}", float(x.sum()), nxy)
                acc(f"val/struct/{gn}/{fn}_ey@{tag}", float(y.sum()), nxy)
                acc(f"val/struct/{gn}/{fn}_ex2@{tag}", float((x * x).sum()), nxy)
                acc(f"val/struct/{gn}/{fn}_ey2@{tag}", float((y * y).sum()), nxy)
    return out


# val.struct_members: the station-pair structure of the INDIVIDUAL ensemble members. The ensemble mean's
# R_all (val_ens_mean/struct) averages member noise away, so a model whose members are independent per pixel still scores
# well there; these keys score each member as a field.
ENS_MEMBER_STRUCT_PREFIX = "val_ens_member/struct"
VARIOGRAM_P = 0.5  # Scheuerer & Hamill (2015)'s recommended order


@torch.no_grad()
def station_structure_member_sums(
    obs: torch.Tensor,
    mask: torch.Tensor,
    groups: Sequence[Sequence[int]],
    group_names: Sequence[str],
    *,
    res_m: float,
    bands: Sequence[tuple[float, float]],
    members: Iterable[torch.Tensor],
    p: float = VARIOGRAM_P,
    prefix: str = ENS_MEMBER_STRUCT_PREFIX,
) -> dict[str, tuple[float, float]]:
    """Member-level station-pair structure over the SAME pairs and distance bands as :func:`station_structure_sums`
    (:func:`station_band_pairs`), for ``val.struct_members``. Per group and band it accumulates:

    * for EVERY member ``k``: the moments of its pair differences against the observed ones,
      ``<prefix>/<group>/m<k>_{exy,ex,ex2}@<tag>`` (+ the shared ``mem_{ey,ey2}@<tag>``), from which
      :func:`finalize_member_structure_metrics` forms member ``k``'s own band correlations and R_all, then their mean
      over members ``r_all_mean`` (and ``r_all_std``, ``corr_mean@<tag>``). Member 0's equal the ``val/struct`` ones.
    * the **variogram score** (Scheuerer & Hamill 2015) of the ensemble, ``vs@<tag>`` = the mean over the band's pairs
      of ``Σ_g (|Δobs_g|^p − mean_k |Δx_kg|^p)²`` (``g`` = the group's channels, one for the scalar groups), in
      (physical unit)^(2p); :func:`finalize_member_structure_metrics` adds ``vs`` = its EQUAL-weight mean over
      :data:`R_ALL_BUCKETS`, the same weighting as R_all.

    ``members`` (physical fields shaped like ``obs``) is iterated once and only the station values are kept. All sums
    stay on the device until one host sync per group. Returns a flat ``{key: (num, count)}`` dict for the pooled val
    accumulators (each key's num / count is a per-pair or per-coordinate mean after pooling).
    """
    b, _, t, h, w = obs.shape
    out: dict[str, tuple[float, float]] = {}
    tags = [f"{int(lo)}_{int(hi)}" for lo, hi in bands]

    def acc(key: str, num: float, cnt: float) -> None:
        o = out.get(key, (0.0, 0.0))
        out[key] = (o[0] + num, o[1] + cnt)

    def at_stations(field: torch.Tensor, chans: list[int], idx: torch.Tensor) -> torch.Tensor:  # (N, G)
        return torch.stack(
            [field[:, ci].reshape(b * t, h, w)[idx[:, 0], idx[:, 1], idx[:, 2]].float() for ci in chans], dim=1
        )

    sel: list[tuple[list[int], str, torch.Tensor]] = []
    for chans, gn in zip(groups, group_names):
        chans = list(chans)
        gmask = mask[:, chans[0]]
        for ci in chans[1:]:
            gmask = gmask & mask[:, ci]
        idx = gmask.reshape(b * t, h, w).nonzero(as_tuple=False)  # the station cells of station_structure_sums
        if idx.shape[0] >= 2:
            sel.append((chans, gn, idx))
    if not sel:
        return out
    pts: list[list[torch.Tensor]] = [[] for _ in sel]
    for fv in members:
        for gi, (chans, _gn, idx) in enumerate(sel):
            pts[gi].append(at_stations(fv, chans, idx))
    f64 = torch.float64
    for (chans, gn, idx), plist in zip(sel, pts):
        if not plist:
            continue
        mem = torch.stack(plist, dim=0)  # (M, N, G)
        m = int(mem.shape[0])
        obs_pts = at_stations(obs, chans, idx)
        mom = torch.zeros(len(bands), 3, m, dtype=f64, device=mem.device)  # per member: exy, ex, ex2
        shr = torch.zeros(len(bands), 5, dtype=f64, device=mem.device)  # ey, ey2, n_xy, vs sum, n_pairs
        for sl, bi, ii, jj in station_band_pairs(idx, res_m, bands):
            o_blk, m_blk = obs_pts[sl], mem[:, sl]
            d_obs = o_blk[ii] - o_blk[jj]  # (P, G)
            df = m_blk[:, ii] - m_blk[:, jj]  # (M, P, G)
            mom[bi, 0] += (df * d_obs).sum((1, 2), dtype=f64)
            mom[bi, 1] += df.sum((1, 2), dtype=f64)
            mom[bi, 2] += (df * df).sum((1, 2), dtype=f64)
            vs = (d_obs.abs().pow(p) - df.abs().pow(p).mean(0)).square().sum(-1)  # (P,)
            shr[bi, 0] += d_obs.sum(dtype=f64)
            shr[bi, 1] += (d_obs * d_obs).sum(dtype=f64)
            shr[bi, 2] += float(d_obs.numel())
            shr[bi, 3] += vs.sum(dtype=f64)
            shr[bi, 4] += float(ii.shape[0])
        mom_l, shr_l = mom.tolist(), shr.tolist()  # one host sync per group
        pre = f"{prefix}/{gn}"
        for bi, tag in enumerate(tags):
            ey, ey2, nxy, vs_sum, npairs = shr_l[bi]
            if npairs <= 0:
                continue
            acc(f"{pre}/mem_ey@{tag}", ey, nxy)
            acc(f"{pre}/mem_ey2@{tag}", ey2, nxy)
            acc(f"{pre}/vs@{tag}", vs_sum, npairs)
            for k in range(m):
                for si, st in enumerate(("exy", "ex", "ex2")):
                    acc(f"{pre}/m{k}_{st}@{tag}", mom_l[bi][si][k], nxy)
    return out


def finalize_member_structure_metrics(out: dict[str, float]) -> None:
    """In-place, after cross-rank pooling (each key = Σnum / Σcount): turn the :func:`station_structure_member_sums`
    moments into, per ``<namespace>/<group>``,

    * ``corr_mean@<tag>`` — the mean over members of each member's own pair-difference correlation in the band;
    * ``r_all_mean`` / ``r_all_std`` — the mean / std (over members) of each member's R_all, the EQUAL-weight mean
      of its band correlations over :data:`R_ALL_BUCKETS` (when every bucket was scored);
    * ``r_sub_mean`` — the mean over members of each member's R_sub, the same over :data:`R_SUB_BUCKETS` (the bands
      below 3 km): the paper's Member R_pair;
    * ``vs`` — the variogram score's EQUAL-weight mean over :data:`R_ALL_BUCKETS` (``vs@<tag>`` stays per band);
    * ``<namespace>/uv/{r_all_mean,vs}`` — the mean of the u10 and v10 values, as ``struct/uv/r_all``.

    The per-member moment keys are dropped."""
    pres = sorted({k.split("/mem_ey@", 1)[0] for k in out if "/mem_ey@" in k})
    for pre in pres:
        tags = sorted({k.split("@", 1)[1] for k in out if k.startswith(f"{pre}/mem_ey@")})
        r_by_member: dict[int, dict[str, float]] = {}
        for tag in tags:
            ey = out.pop(f"{pre}/mem_ey@{tag}")
            ey2 = out.pop(f"{pre}/mem_ey2@{tag}", 0.0)
            var_y = ey2 - ey * ey
            ks = sorted(
                int(k[len(pre) + 2 :].split("_", 1)[0])
                for k in out
                if k.startswith(f"{pre}/m")
                and k.endswith(f"_exy@{tag}")
                and k[len(pre) + 2 :].split("_", 1)[0].isdigit()
            )
            cs = []
            for k in ks:
                exy = out.pop(f"{pre}/m{k}_exy@{tag}")
                ex = out.pop(f"{pre}/m{k}_ex@{tag}", 0.0)
                ex2 = out.pop(f"{pre}/m{k}_ex2@{tag}", 0.0)
                var_x = ex2 - ex * ex
                if var_x > 1e-12 and var_y > 1e-12:
                    c = (exy - ex * ey) / math.sqrt(var_x * var_y)
                    r_by_member.setdefault(k, {})[tag] = c
                    cs.append(c)
            if cs:
                out[f"{pre}/corr_mean@{tag}"] = sum(cs) / len(cs)
        r_all = [
            sum(d[t] for t in R_ALL_BUCKETS) / len(R_ALL_BUCKETS)
            for d in r_by_member.values()
            if all(t in d for t in R_ALL_BUCKETS)
        ]
        if r_all:
            mu = sum(r_all) / len(r_all)
            out[f"{pre}/r_all_mean"] = mu
            out[f"{pre}/r_all_std"] = math.sqrt(sum((r - mu) ** 2 for r in r_all) / max(1, len(r_all) - 1))
        r_sub = [
            sum(d[t] for t in R_SUB_BUCKETS) / len(R_SUB_BUCKETS)
            for d in r_by_member.values()
            if all(t in d for t in R_SUB_BUCKETS)
        ]
        if r_sub:
            out[f"{pre}/r_sub_mean"] = sum(r_sub) / len(r_sub)
        vkeys = [f"{pre}/vs@{t}" for t in R_ALL_BUCKETS]
        if all(k in out for k in vkeys):
            out[f"{pre}/vs"] = sum(out[k] for k in vkeys) / len(vkeys)
    for ns in sorted({p.rsplit("/", 1)[0] for p in pres}):
        for leaf in ("r_all_mean", "vs"):
            u, v = out.get(f"{ns}/u10/{leaf}"), out.get(f"{ns}/v10/{leaf}")
            if u is not None and v is not None:
                out[f"{ns}/uv/{leaf}"] = (u + v) / 2.0


# ---------------------------------------------------------------------------
# Differentiable station-pair increments (physical m/s)
# ---------------------------------------------------------------------------
# The differentiable counterpart of the @no_grad station_structure_sums diagnostic
# and the production home of scripts/calibrate_prior.py's pair machinery (its
# --lambda-struct pin-fitting term): pairs form ONLY within the same (sample, time)
# block, distances are res_m * pixel offsets, and the bands use the same [lo, hi)
# squared-distance convention as station_structure_sums.


# stats-row layout per band: [n_pairs] + per-channel [Σx, Σy, Σxy, Σx², Σy²]
_PAIR_STAT_BASE = 1
_PAIR_STAT_PER_CH = 5


# R_all (the paper's structure metric): the EQUAL-weight mean of the per-band station-pair difference
# correlations over 0.1-1 / 1-2 / 2-3 / 3-5 / 5-10 / 10-20.4 km (20.4 km = the 144 px tile diagonal), so the far more
# numerous long-range pairs do not dominate. Logged only when every bucket was scored (val.struct_bands).
R_ALL_BUCKETS: tuple[str, ...] = ("100_1000", "1000_2000", "2000_3000", "3000_5000", "5000_10000", "10000_20400")
R_ALL_BANDS_M: list[list[int]] = [[int(t.split("_")[0]), int(t.split("_")[1])] for t in R_ALL_BUCKETS]
# R_sub (the paper's R_pair): the same equal-weight mean over the three bands below 3 km (0.1-1 / 1-2 / 2-3 km),
# the scales a 3 km forecast cannot resolve. Logged next to R_all when those three buckets were scored.
R_SUB_BUCKETS: tuple[str, ...] = R_ALL_BUCKETS[:3]


def is_r_all_protocol(struct_bands: Any, spec_diag: Any) -> bool:
    """``scripts/offline_eval.sh``'s ``_rall`` tag rule, shared by the offline entry points that do not go through it
    (``vernier.external_eval local``, ``vernier.convcnp.eval offline=true``): an eval is on the paper protocol only while it
    scores exactly the six R_all buckets AND the imprint (``val.spec_diag``). Either value may be the Hydra override
    string (``"[[100,1000],...]"``, ``"true"``)."""
    import yaml

    bands, on = (yaml.safe_load(v) if isinstance(v, str) else v for v in (struct_bands, spec_diag))
    try:
        same = [[float(lo), float(hi)] for lo, hi in bands] == [[float(lo), float(hi)] for lo, hi in R_ALL_BANDS_M]
    except (TypeError, ValueError):  # null / malformed bands
        return False
    return same and on is True


def finalize_structure_metrics(out: dict[str, float]) -> None:
    """In-place: turn pooled structure-function moments into final metrics.

    After cross-rank pooling each ``val/struct/.../{stat}@{tag}`` holds a MEAN (Σnum/
    Σcount). This produces, per band, the curve inputs:

    * ``s_ratio = S_gen / S_obs`` (>1 too noisy / speckle, <1 oversmoothed), and
    * ``corr`` / ``corr_hrrr`` / ``corr_sim`` — pooled Pearson of the pair differences
      vs observations, ``(E[xy] − E[x]E[y]) / √(Var x · Var y)``,

    then two families of scale-aggregated HEADLINE scalars (no ``@band`` suffix, so they
    survive as logged metrics — the figures own the per-band detail):

    * ``val/struct/<var>/corr`` — n-pairs-weighted mean pair-difference correlation
      across bands: how well the MODEL matches the observed spatial PATTERN, plus
      ``corr_<ref>`` for the reference fields (hrrr / prior / sim) when present;
    * ``val/struct/<var>/amp_ratio`` — ``√(ΣS_gen / ΣS_obs)`` pooled over bands, per
      component (u10, v10): AMPLITUDE match of spatial variability, 1 = right, <1 =
      oversmoothed — plus ``amp_ratio_<ref>`` for the reference fields;
    * ``val/struct/<var>/r_all`` — the EQUAL-weight mean of the band correlations over :data:`R_ALL_BUCKETS`
      (+ ``r_all_<ref>``), when every bucket was scored; and ``val/struct/uv/r_all[_<ref>]`` = the mean of the u10
      and v10 values;
    * ``val/struct/<var>/r_sub`` (+ ``r_sub_<ref>``, ``uv``) — the same mean over :data:`R_SUB_BUCKETS` (the bands
      below 3 km), the paper's R_pair.

    The intermediate ``_exy/_ex/_ey/_ex2/_ey2`` moment keys are dropped.
    """
    for k in list(out):
        if "/s_gen@" in k:
            base = k.replace("/s_gen@", "/s_obs@")
            if base in out and out[base] > 1e-12:
                out[k.replace("/s_gen@", "/s_ratio@")] = out[k] / out[base]
                out[k.replace("/s_gen@", "/amp_ratio@")] = math.sqrt(max(0.0, out[k] / out[base]))
    for fn in ("gen", "hrrr", "sim", "prior"):
        token = f"/{fn}_exy@"
        for k in list(out):
            if token not in k:
                continue
            prefix, tag = k.split(token)
            exy = out.pop(k)
            ex = out.pop(f"{prefix}/{fn}_ex@{tag}", 0.0)
            ey = out.pop(f"{prefix}/{fn}_ey@{tag}", 0.0)
            ex2 = out.pop(f"{prefix}/{fn}_ex2@{tag}", 0.0)
            ey2 = out.pop(f"{prefix}/{fn}_ey2@{tag}", 0.0)
            var_x = ex2 - ex * ex
            var_y = ey2 - ey * ey
            if var_x > 1e-12 and var_y > 1e-12:
                cname = "corr" if fn == "gen" else f"corr_{fn}"
                out[f"{prefix}/{cname}@{tag}"] = (exy - ex * ey) / math.sqrt(var_x * var_y)
            # pair-difference RMSE vs the observed pair difference, sqrt(E[(dx - dy)^2]): pattern AND amplitude in one
            # number (added noise raises it, unlike the correlation)
            rname = "pair_rmse" if fn == "gen" else f"pair_rmse_{fn}"
            out[f"{prefix}/{rname}@{tag}"] = math.sqrt(max(0.0, ex2 + ey2 - 2.0 * exy))

    # --- scale-aggregated headline scalars (n-pairs-weighted across bands) ---
    # Accept any validation-family prefix (val/, val_ens_mean/, or test).
    # The raw station-pair accumulator always uses /struct/ as its anchor.
    groups = sorted(
        {
            (k.split("/struct/", 1)[0], k.split("/struct/", 1)[1].split("/", 1)[0])
            for k in out
            if "/struct/" in k and "/s_obs@" in k
        }
    )
    for namespace, gn in groups:
        pre = f"{namespace}/struct/{gn}"
        tags = [k.split("@", 1)[1] for k in out if k.startswith(f"{pre}/s_obs@")]
        w = {t: out.get(f"{pre}/n_pairs@{t}", 0.0) for t in tags}

        def _wsum(pat: str, _pre: str = pre, _w: dict[str, float] = w, _tags: list[str] = tags) -> float:
            return sum(out[f"{_pre}/{pat}@{t}"] * _w[t] for t in _tags if f"{_pre}/{pat}@{t}" in out)

        def _wcov(pat: str, _w: dict[str, float] = w, _tags: list[str] = tags, _pre: str = pre) -> float:
            return sum(_w[t] for t in _tags if f"{_pre}/{pat}@{t}" in out)

        s_obs_tot = _wsum("s_obs")
        if s_obs_tot > 1e-12:
            out[f"{pre}/amp_ratio"] = math.sqrt(_wsum("s_gen") / s_obs_tot)
        cov = _wcov("corr")
        if cov > 0:
            out[f"{pre}/corr"] = _wsum("corr") / cov
        # Reference fields (bicubic HRRR, the physics prior, the WindNinja sim) get the same
        # two headline scalars, corr_<ref> and amp_ratio_<ref>, to read the model against.
        for fn in ("hrrr", "prior", "sim"):
            cov_f = _wcov(f"corr_{fn}")
            if cov_f > 0:
                out[f"{pre}/corr_{fn}"] = _wsum(f"corr_{fn}") / cov_f
            # Pool S_obs over the same bands the reference covers (a sim may miss a band).
            s_obs_f = sum(out[f"{pre}/s_obs@{t}"] * w[t] for t in tags if f"{pre}/s_{fn}@{t}" in out)
            if s_obs_f > 1e-12:
                out[f"{pre}/amp_ratio_{fn}"] = math.sqrt(_wsum(f"s_{fn}") / s_obs_f)
        for cname in ("corr", "corr_hrrr", "corr_prior", "corr_sim"):
            suffix = cname[len("corr") :]
            for agg, buckets in (("r_all", R_ALL_BUCKETS), ("r_sub", R_SUB_BUCKETS)):
                keys = [f"{pre}/{cname}@{b}" for b in buckets]
                if all(k in out for k in keys):
                    out[f"{pre}/{agg}{suffix}"] = sum(out[k] for k in keys) / len(keys)
    for namespace in sorted({ns for ns, _ in groups}):
        u_pre, v_pre = f"{namespace}/struct/u10", f"{namespace}/struct/v10"
        for k in [k for k in out if k.startswith((f"{u_pre}/r_all", f"{u_pre}/r_sub"))]:
            leaf = k[len(u_pre) + 1 :]
            if f"{v_pre}/{leaf}" in out:
                out[f"{namespace}/struct/uv/{leaf}"] = (out[k] + out[f"{v_pre}/{leaf}"]) / 2.0


def masked_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """L1 analogue of :func:`masked_mse` — mean ``|pred-target|`` over valid cells.
    ``mask`` broadcasts over ``pred``. With ``mask=None`` it's a plain MAE.

    ``weights`` behaves identically to :func:`masked_mse`: per-channel multiplier
    scaling the numerator only (divisor stays raw valid-cell count)."""
    if mask is None and weights is None:
        return F.l1_loss(pred, target)
    ae = (pred - target).abs()
    if weights is not None:
        ae = ae * weights.to(ae.dtype).to(ae.device).view(1, -1, *([1] * (pred.ndim - 2)))
    if mask is None:
        return ae.mean()
    m = mask.to(pred.dtype)
    if m.shape != pred.shape:
        m = m.expand_as(pred)
    return (ae * m).sum() / m.sum().clamp_min(1.0)


def masked_loss_sums(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    kind: str = "l1",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Σ weighted error, Σ valid count)`` for the L1 (``kind="l1"``) or L2 (``"l2"``) station loss —
    :func:`masked_mae` / :func:`masked_mse` are exactly ``sum / count.clamp_min(1)``. The numerator/count
    form lets DDP training divide by the GLOBAL valid count (train.py ``_global_count_mean``), so a
    station's weight does not depend on how many valid stations its GPU happens to hold."""
    diff = pred - target
    err = diff.abs() if kind == "l1" else diff.square()
    if weights is not None:
        err = err * weights.to(err.dtype).to(err.device).view(1, -1, *([1] * (pred.ndim - 2)))
    if mask is None:
        return err.sum(), err.new_tensor(float(err.numel()))
    m = mask.to(pred.dtype)
    if m.shape != pred.shape:
        m = m.expand_as(pred)
    return (err * m).sum(), m.sum()


def masked_error_sums(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[float, float, float, float]:
    """``(Σ squared-err, Σ abs-err, Σ signed-err, Σ valid-count)`` over the masked
    cells (``mask`` broadcasts; ``None`` → all cells).

    These raw sums let a caller POOL MSE/MAE/bias as ``ΣSE/Σcount`` etc. across
    batches (and ranks) — a true per-cell mean, not a mean-of-per-batch-means that
    over-weights batches with few valid cells. ``Σsigned-err / Σcount`` is the
    mean error (bias)."""
    diff = pred - target
    if mask is None:
        m: torch.Tensor = torch.ones_like(pred)
    else:
        m = mask.to(pred.dtype)
        if m.shape != pred.shape:
            m = m.expand_as(pred)
    se = float(((diff * diff) * m).sum())
    ae = float((diff.abs() * m).sum())
    e = float((diff * m).sum())
    cnt = float(m.sum())
    return se, ae, e, cnt


# Standard MS-SSIM per-scale weights (Wang et al. 2003); torchmetrics' `betas` default.
# The NUMBER OF SCALES is `len(betas)` — truncating it is how you control the level count.
# There is no standard 6th weight — 5 is the ceiling; `betas[:more_than_5]` silently
# reuses all 5 (a no-op, not an error).
_MS_SSIM_BETAS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


# ---------------------------------------------------------------------------
# LPIPS — see module docstring for the DDP-deadlock rationale.


# ---------------------------------------------------------------------------
# Ensemble CRPS


def crps_fair_map(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-element fair CRPS with the ensemble on the **leading** axis.

    ``X`` is ``(M, *S)`` (M members), ``y`` is ``(*S)``. Returns CRPS per element
    (shape ``*S``): ``E|X-y| - ½·Σ_{i≠j}|Xi-Xj|/(M(M-1))``. Use on the (sparse)
    masked station values so a caller can sum + count for a pooled ``val/<var>/crps``
    (lower is better; for a 1-member 'ensemble' CRPS reduces to MAE — hence M>=2)."""
    M = X.shape[0]
    if M < 2:
        raise ValueError(f"crps_fair_map needs M>=2 members, got {M}.")
    term1 = (X - y.unsqueeze(0)).abs().mean(dim=0)
    term2 = (X.unsqueeze(0) - X.unsqueeze(1)).abs().sum(dim=(0, 1)) / (M * (M - 1))
    return term1 - 0.5 * term2


@torch.no_grad()
def wind_speed_crps_sums(
    members: torch.Tensor, target: torch.Tensor, *, shuffle_seed: int = 1236
) -> dict[str, tuple[float, float]]:
    """Speed fCRPS and permutation-pairing benefit on paired physical station winds.

    Inputs are (K,N,2)/(N,2), with u10/v10 in m/s and N jointly valid station
    cases. Pool returned sums/counts across batches and DDP, not batch means.
    Use one v-member permutation across ALL stations (hence across each patch's
    whole field); never shuffle locations, times, or observations. For K<=4,
    average every permutation, including identity. For larger K, use 32 fixed
    private-RNG permutations, independent of batching and model RNG. This is a
    finite-ensemble pairing diagnostic, NOT an iid independence baseline: fixed
    points can retain original pairs and shuffled members need not be iid.
    """
    import itertools

    if members.ndim != 3 or target.ndim != 2 or members.shape[1:] != target.shape or target.shape[-1] != 2:
        raise ValueError("wind_speed_crps_sums expects (K,N,2) members and (N,2) target")
    k = members.shape[0]
    if k < 2:
        raise ValueError("wind_speed_crps_sums needs K>=2")
    # Filter before norms/arithmetic: missing or invalid components cannot be
    # paired into a valid wind vector. Both scores use exactly the same cases.
    finite = torch.isfinite(target).all(-1) & torch.isfinite(members).all(0).all(-1)
    x, y = members[:, finite].float(), target[finite].float()
    count = float(y.shape[0])
    if not count:
        return {}
    speed = torch.linalg.vector_norm(x, dim=-1)
    obs_speed = torch.linalg.vector_norm(y, dim=-1)
    original = crps_fair_map(speed, obs_speed)
    if k <= 4:
        permutations = list(itertools.permutations(range(k)))
    else:
        rng = torch.Generator(device="cpu").manual_seed(shuffle_seed)
        permutations = [tuple(torch.randperm(k, generator=rng).tolist()) for _ in range(32)]
    shuffled = torch.zeros_like(original)
    for permutation in permutations:
        reordered_v = x[list(permutation), :, 1]
        shuffled_speed = torch.hypot(x[:, :, 0], reordered_v)
        shuffled += crps_fair_map(shuffled_speed, obs_speed) / len(permutations)
    out = {
        "val_ens/wind_speed/crps": (float(original.sum()), count),
        "val_ens/wind_speed/shuffle_crps_delta": (float((shuffled - original).sum()), count),
    }
    non_calm = obs_speed >= 1.6
    if bool(non_calm.any()):
        out["non_calm/val_ens/wind_speed/crps"] = float(original[non_calm].sum()), float(non_calm.sum())
        out["non_calm/val_ens/wind_speed/shuffle_crps_delta"] = (
            float((shuffled - original)[non_calm].sum()),
            float(non_calm.sum()),
        )
    return out


def rank_histogram_counts(members: torch.Tensor, target: torch.Tensor) -> list[float]:
    """Return pooled observation-rank contributions for one ensemble variable.

    ``members`` is ``(K, N)`` and ``target`` is ``(N,)`` after station masking.
    The output has ``K + 1`` entries and sums to the number of finite forecast
    cases.  We keep counts (rather than per-batch relative frequencies) so the
    validation caller can pool exactly across unequal batches and DDP ranks.

    Rank calculation is delegated to :func:`scores.probability.rank_histogram`.
    In particular, an observation tied with one or more members contributes
    fractionally to every admissible rank instead of choosing one arbitrarily.
    """
    if members.ndim != 2 or target.ndim != 1 or members.shape[1] != target.shape[0]:
        raise ValueError(
            f"members/target must have shapes (K, N)/(N,); got {tuple(members.shape)}/{tuple(target.shape)}"
        )
    n_members = int(members.shape[0])
    if n_members < 2:
        raise ValueError(f"rank_histogram_counts needs K>=2 members, got {n_members}.")

    finite = torch.isfinite(target) & torch.isfinite(members).all(dim=0)
    n_cases = int(finite.sum())
    if n_cases == 0:
        return [0.0] * (n_members + 1)

    import xarray as xr
    from scores.probability import rank_histogram

    fcst = xr.DataArray(
        members[:, finite].detach().float().cpu().numpy(),
        dims=("ensemble_member", "case"),
    )
    obs = xr.DataArray(target[finite].detach().float().cpu().numpy(), dims=("case",))
    relative_frequency = rank_histogram(fcst, obs, "ensemble_member", reduce_dims="all")
    return [float(v) * n_cases for v in np.asarray(relative_frequency.values)]


def merge_rank_histogram_counts(shards: Iterable[Mapping[str, Sequence[float]]]) -> dict[str, list[float]]:
    """Sum per-variable rank contributions from validation batches or ranks."""
    merged: dict[str, np.ndarray] = {}
    for shard in shards:
        for var_name, values in shard.items():
            arr = np.asarray(values, dtype=np.float64)
            if arr.ndim != 1:
                raise ValueError(f"rank histogram for {var_name!r} must be 1-D, got shape {arr.shape}")
            if var_name in merged and merged[var_name].shape != arr.shape:
                raise ValueError(
                    f"rank histogram for {var_name!r} changed shape: {merged[var_name].shape} vs {arr.shape}"
                )
            merged[var_name] = merged.get(var_name, np.zeros_like(arr)) + arr
    return {name: values.tolist() for name, values in merged.items()}


def render_rank_histogram(rank_counts: Mapping[str, Sequence[float]], *, tick_step: int = 1):
    """Render one figure containing pooled and per-variable rank histograms.

    Every panel uses the same y scale.  The dashed reference is the uniform
    relative frequency ``1 / (K + 1)`` expected for a reliable ensemble.
    ``tick_step`` thins x-axis labels only; all K+1 bins remain visible.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in rank_counts.items()
        if np.asarray(values).ndim == 1 and np.asarray(values, dtype=np.float64).sum() > 0
    }
    if not clean:
        raise ValueError("rank_counts contains no forecast cases")
    widths = {arr.size for arr in clean.values()}
    if len(widths) != 1:
        raise ValueError(f"rank histograms must use one ensemble size, got widths {sorted(widths)}")

    panels: list[tuple[str, np.ndarray]] = list(clean.items())
    if len(panels) > 1:
        pooled = np.stack([values for _, values in panels]).sum(axis=0)
        panels.insert(0, ("all variables", pooled))

    n_panels = len(panels)
    n_cols = min(3, n_panels)
    n_rows = math.ceil(n_panels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.35 * n_rows), dpi=180, squeeze=False, sharey=True)
    flat_axes = axes.ravel()
    max_frequency = max(float((values / values.sum()).max()) for _, values in panels)
    ideal = 1.0 / next(iter(widths))
    ymax = max(max_frequency, ideal) * 1.15

    for ax, (label, counts) in zip(flat_axes, panels, strict=False):
        ranks = np.arange(1, counts.size + 1)
        frequencies = counts / counts.sum()
        ax.bar(ranks, frequencies, width=0.86, color="#4C9BE8", edgecolor="#183B5B", linewidth=0.6)
        ax.axhline(ideal, color="#D95F45", linestyle="--", linewidth=1.4, label=f"ideal = {ideal:.3f}")
        ax.set_title(f"{label}  ·  n={counts.sum():,.0f}")
        ticks = np.arange(tick_step, counts.size + 1, tick_step)
        ax.set_xticks(ticks if ticks.size else ranks)
        ax.set_xlabel("observation rank")
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylim(0, ymax)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)
    for row in axes:
        row[0].set_ylabel("relative frequency")
    fig.suptitle(f"Ensemble rank histogram  ·  K={next(iter(widths)) - 1}", fontsize=13)
    fig.tight_layout()
    return fig


def rank_histogram_mcb(rank_counts: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """L1 distance of pooled rank frequencies from uniform (no factor of 1/2).

    Pass GLOBAL counts, never per-batch/rank MCBs: absolute value is nonlinear.
    The aggregate matches the figure's case-weighted "all variables" panel,
    including derived variables. Empty histograms emit no metric, not a false 0.
    Zero means a flat empirical histogram, not proof of conditional calibration.
    """
    # Non-calm histograms are a separate cohort, not extra observations in the
    # historical all-variable pooled histogram.
    non_calm = {k.removeprefix("non_calm/"): v for k, v in rank_counts.items() if k.startswith("non_calm/")}
    if non_calm:
        from vernier.derived_metrics import non_calm_metric_key

        normal = {k: v for k, v in rank_counts.items() if not k.startswith("non_calm/")}
        return {
            **rank_histogram_mcb(normal),
            **{non_calm_metric_key(k): v for k, v in rank_histogram_mcb(non_calm).items()},
        }
    out: dict[str, float] = {}
    pooled: np.ndarray | None = None
    for name, counts in rank_counts.items():
        values = np.asarray(counts, dtype=np.float64)
        if values.ndim != 1 or values.size < 3 or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("MCB requires finite nonnegative K+1 rank counts with K>=2")
        if pooled is not None and pooled.shape != values.shape:
            raise ValueError("MCB rank histograms must use one ensemble size")
        pooled = values.copy() if pooled is None else pooled + values
        if values.sum() > 0:
            out[f"val_ens/{name}/mcb"] = float(np.abs(values / values.sum() - 1 / values.size).sum())
    if pooled is not None and pooled.sum() > 0:
        out["val_ens/mcb"] = float(np.abs(pooled / pooled.sum() - 1 / pooled.size).sum())
    return out


def masked_fair_crps(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable fair CRPS for ``members`` shaped ``(K,B,C,...)``.

    Sparse masks and channel weights follow :func:`masked_mae`: weights affect
    the numerator only and the divisor remains the raw valid-observation count.
    """
    score_sum, valid_count = masked_fair_crps_sums(members, target, mask, weights)
    return score_sum / valid_count.clamp_min(1.0)


_SPARSE_CRPS_MIN_NUMEL = 1 << 24  # above this (Searchlight domains) select the station cells first


def masked_fair_crps_sums(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerator/count form of :func:`masked_fair_crps` for exact val pooling."""
    if members.ndim != target.ndim + 1 or members.shape[1:] != target.shape:
        raise ValueError(
            f"members must have shape (K, *target.shape); got {tuple(members.shape)} and target {tuple(target.shape)}"
        )
    if mask is None:
        score = crps_fair_map(members, target)
        if weights is not None:
            score = score * weights.to(score).view(1, -1, *([1] * (target.ndim - 2)))
        return score.sum(), score.new_tensor(score.numel())
    if target.numel() <= _SPARSE_CRPS_MIN_NUMEL:  # training / crop-eval sizes: main's dense path, no host sync
        score = crps_fair_map(members, target)
        if weights is not None:
            score = score * weights.to(score).view(1, -1, *([1] * (target.ndim - 2)))
        m = mask.to(score.dtype)
        if m.shape != score.shape:
            m = m.expand_as(score)
        return (score * m).sum(), m.sum()
    # Station validation is sparse even when the forecast covers millions of pixels
    # (Searchlight). Select valid cells before the K-by-K member difference; otherwise that
    # temporary scales with the entire domain and can exceed GPU memory.
    m = mask.expand_as(target)
    valid = m != 0
    if not valid.any():
        return members.flatten()[0] * 0, target.new_zeros(())
    score = crps_fair_map(members[:, valid], target[valid])
    if weights is not None:
        channel_weights = weights.to(score).view(1, -1, *([1] * (target.ndim - 2)))
        score = score * channel_weights.expand_as(target)[valid]
    valid_weights = m[valid].to(score.dtype)
    return (score * valid_weights).sum(), valid_weights.sum()


def _masked_fair_energy_score_groups(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    normalization: str = "sqrt_count",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint fair ES and valid-coordinate counts, each shaped (B,T).

    ``members`` is (K,B,C,T,H,W), target/mask are (B,C,T,H,W). Each
    (B,T) group contains ALL valid channel/cell coordinates, not separate station
    scores. ``normalization="sqrt_count"`` divides distances by sqrt(valid
    coordinate count), removing direct dimension scaling. ``"none"`` keeps raw
    Euclidean distances. Both weight nonempty groups equally when pooled by
    :func:`masked_fair_energy_score_sums`; raw distances grow with station count,
    unlike the normalized mode's RMS scale. ``"count"`` scores each group at the
    same RMS scale as ``sqrt_count`` but is pooled by coordinate count (the fair-CRPS
    pooling rule): the loss is then a per-coordinate number, invariant to station
    density and variable count, so CurlDiv weights / grad clipping / LR keep their
    fCRPS meaning (added after the 4-var raw-ES arm ran at ~6x the fCRPS
    scale). Callers pool these group scores for station DDP or per-patch DivCurl losses.

    Channel weights scale coordinates INSIDE both norms (w * error, not sqrt(w)
    * error), preserving the scalar weighted-CRPS limit. Missing coordinates are
    zeroed before subtraction so masked NaNs cannot contaminate values/gradients.
    The existing raster/holdout mask is authoritative; this does not re-sample or
    independently shuffle stations. Member pairs must be iid for a fair estimate.
    """
    if target.ndim != 5 or members.ndim != 6 or members.shape[1:] != target.shape or members.shape[0] < 2:
        raise ValueError("fair energy score needs (K,B,C,T,H,W), K >= 2, and matching (B,C,T,H,W) target")
    if normalization not in ("sqrt_count", "none", "count"):
        raise ValueError("fair energy score normalization must be 'sqrt_count', 'none' or 'count'")
    # Norms in at least FP32; retain FP64 for numerical checks and callers using it.
    dtype = torch.float64 if members.dtype == torch.float64 else torch.float32
    x, y = members.to(dtype), target.to(dtype)
    valid = torch.ones_like(y, dtype=torch.bool) if mask is None else torch.broadcast_to(mask.bool(), y.shape)
    x = torch.where(valid.unsqueeze(0), x, 0.0)
    y = torch.where(valid, y, 0.0)
    if weights is not None:
        if weights.shape != (target.shape[1],) or not bool((torch.isfinite(weights) & (weights >= 0)).all()):
            raise ValueError("fair energy score channel weights must be finite, nonnegative, and shaped (C,)")
        w = weights.to(x).view(1, -1, 1, 1, 1)
        x, y = x * w.unsqueeze(0), y * w
    # Leave B and T separate. C,H,W jointly comprise the observation vector.
    x = x.permute(0, 1, 3, 2, 4, 5).flatten(3)
    y = y.permute(0, 2, 1, 3, 4).flatten(2)
    count = valid.sum(dim=(1, 3, 4)).to(dtype)
    score = torch.linalg.vector_norm(x - y.unsqueeze(0), dim=-1).mean(0)
    k = members.shape[0]
    # No dense K x K x field allocation, and no sqrt(sum(square)) zero-gradient NaNs.
    for i in range(k):
        for j in range(i + 1, k):
            score = score - torch.linalg.vector_norm(x[i] - x[j], dim=-1) / (k * (k - 1))
    if normalization in ("sqrt_count", "count"):
        # per-coordinate (RMS) scale: ||e|| ~ sqrt(d) * e_rms for d weakly dependent coordinates.
        # "count" pools these tile scores by d in masked_fair_energy_score_sums (CRPS pooling).
        score = score / count.clamp_min(1).sqrt()
    return score, count


def masked_fair_energy_score_sums(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    normalization: str = "sqrt_count",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint station fair ES as a DDP-poolable (numerator, denominator) pair.

    ``sqrt_count`` / ``none``: (sum of group scores, nonempty patch-time count) — equal
    weight per nonempty group. ``count``: (sum of d_g * score_g / sqrt(d_g), sum of d_g) —
    every valid coordinate weighs once, as in fair CRPS, at per-coordinate scale.
    See _masked_fair_energy_score_groups for coordinate weighting and masks.
    """
    score, count = _masked_fair_energy_score_groups(members, target, mask, weights, normalization=normalization)
    if normalization == "count":
        return (score * count).sum(), count.sum().to(score.dtype)
    return score.sum(), (count > 0).sum().to(score.dtype)


def masked_fair_energy_score(
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    normalization: str = "sqrt_count",
) -> torch.Tensor:
    """Equal mean of patch-time fair ES; sqrt-count normalization is on by default."""
    score_sum, count = masked_fair_energy_score_sums(members, target, mask, weights, normalization=normalization)
    return score_sum / count.clamp_min(1)


# ---------------------------------------------------------------------------
# Radially-averaged power spectral density (RAPSD) — ported from flow-playground
# (pyramid.py). The spectral fidelity diagnostic: does the generated field carry the
# right energy at each spatial scale, vs the dense sim? Rendered by the viz (log-log).


def _radial_freq(H: int, W: int, device, dtype=torch.float32) -> torch.Tensor:
    """(H, W) normalized radial frequency in ``[0, ~0.707]`` (fftfreq: DC at index 0,
    Nyquist at 0.5, grid corner at 0.5·√2)."""
    fy = torch.fft.fftfreq(H, d=1.0, device=device, dtype=dtype)[:, None]
    fx = torch.fft.fftfreq(W, d=1.0, device=device, dtype=dtype)[None, :]
    return torch.sqrt(fy * fy + fx * fx)


def _radial_bin_index(H: int, W: int, n_bins: int, device, dtype=torch.float32) -> torch.Tensor:
    """Per-pixel radial bin index in ``[0, n_bins-1]`` on the FFT grid, uniform in
    normalized frequency (max radial freq 0.5·√2 at the corners)."""
    r = _radial_freq(H, W, device=device, dtype=dtype)
    r_max = 0.5 * math.sqrt(2.0)
    return (r / r_max * n_bins).long().clamp(0, n_bins - 1)


def rapsd(x: torch.Tensor, n_bins: int | None = None, eps: float = 1e-12) -> torch.Tensor:
    """Radially-averaged power spectrum, batched over leading dims.

    Input ``(..., H, W)`` → output ``(..., n_bins)`` (power averaged over each radial
    bin). ``n_bins`` defaults to ``min(H, W) // 2``."""
    H, W = x.shape[-2], x.shape[-1]
    if n_bins is None:
        n_bins = min(H, W) // 2
    X = torch.fft.fft2(x.to(torch.float32), norm="backward")
    P = X.real**2 + X.imag**2  # (..., H, W)
    idx = _radial_bin_index(H, W, n_bins, device=x.device)
    flat_idx = idx.reshape(-1)
    P_flat = P.reshape(*P.shape[:-2], -1)
    P_sum = torch.zeros(P.shape[:-2] + (n_bins,), device=x.device, dtype=torch.float32)
    P_cnt = torch.zeros((n_bins,), device=x.device, dtype=torch.float32)
    P_sum.index_add_(-1, flat_idx, P_flat)
    P_cnt.index_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
    return (P_sum / P_cnt.clamp(min=1.0)) + eps


def rapsd_freqs(n_bins: int) -> np.ndarray:
    """Bin-centre normalized radial frequencies (``0 .. 0.5·√2``) matching a
    :func:`rapsd` of ``n_bins`` — the x-axis for the log-log RAPSD plot."""
    r_max = 0.5 * math.sqrt(2.0)
    return (np.arange(n_bins) + 0.5) / n_bins * r_max


# ---------------------------------------------------------------------------
# Convenience: sample-quality metric bundle
