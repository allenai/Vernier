"""Validation metrics, ported from the flow-playground trainer.

These are **rank-0-only** helpers: in DDP, run validation on rank 0 while the
other ranks wait at a ``dist.barrier()``. That is why LPIPS calls the underlying
``net`` directly instead of the torchmetrics ``Metric.update/compute`` API — the
Metric base class issues a ``dist.all_reduce`` inside ``compute()`` when DDP is
initialised, which would block forever waiting for ranks that never call it.

Metric inputs are clean tensors. The flow loss / MSE / MAE / CRPS metrics are
shape-agnostic and work on 5D ``(B, C, T, H, W)`` directly. The image metrics
(PSNR/SSIM/LPIPS/FWD) operate on 2D frames, so we fold any temporal axis into
the batch via :func:`as_frames` before calling them.

Nothing here is invoked until validation is wired up (``cfg.val``); the module
is the staging ground so the metrics exist and are unit-testable in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F


def as_frames(x: torch.Tensor) -> torch.Tensor:
    """Fold a temporal axis into batch: ``(B, C, T, H, W) -> (B*T, C, H, W)``.
    A 4D tensor is returned unchanged."""
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    return x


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


class CurlDivLoss(torch.nn.Module):
    """Divergence + curl (vorticity) penalty on a wind pair, optionally split into dyadic
    octaves — the kinematic term for ``target_mode=residual``. Derivatives are crop-valid
    central differences (1x3/3x1 convs, no padding — no wrap/edge artifacts) in pixel
    units. Scale control is ``band_weights`` (default ``None`` = single-scale full-res):

    * ``band_weights`` — derivatives at FULL resolution, then an undecimated à-trous
      (SWT / Burt–Adelson) decomposition of the div and curl fields AFTER the operator;
      stride-1 everywhere, so the loss is shift-invariant (the property avg_pool lacks).
      COARSE→FINE, left to right (same ordering as the RAPSD plots and the logged band
      names): ``[w_band1 .. w_bandX]`` with band1 = the coarse residual and each later
      entry one octave finer. For 5 entries on a 100 m grid: band1 > 3.2 km (coarse),
      band2 1.6–3.2 km, band3 0.8–1.6 km, band4 400–800 m, band5 200–400 m.
      With 6 entries the old coarse residual splits into band0 > 6.4 km and
      band1 3.2–6.4 km; band2..band5 are unchanged. Weights then name band0..band5.
      Bands telescope (they sum to the input exactly), so each scale is counted once.
      NB runs before 2026-07-04 used the REVERSED (fine-first) order.

    (Two other scale mechanisms were removed after the June-July '26 campaign —
    ``pool``, a legacy pre-differencing block-average (pool=8 ≈ band_weights=[1,1,1,0,0],
    pool=30 ≈ [1,0,0,0,0], both dominated by the ladder), and ``spectral``, a continuous
    per-frequency Wiener/SNR schedule in ``t``. History + why: wiki/spectral.md.)

    ``reduction`` selects the pointwise penalty on each signed div/curl coefficient:
    ``"l2"`` (default, square) preserves the historical behavior; ``"l1"`` takes
    the absolute value. With banding, this happens independently inside every band
    before its spatial mean and configured ``band_weights`` multiplier.
    ``"fair_crps"`` scores an ensemble of signed coefficients against zero, also
    independently per band. Use the prediction-minus-reference wind as input, so
    the same operator matches the ensemble's derivatives to the reference's.
    ``"fair_energy"`` jointly scores signed div AND curl at all valid spatial
    cells within each band/patch/time, always divided by sqrt(valid div+curl
    coordinate count) per band/time. ``energy_normalization="sqrt_count"`` is
    the only supported ES setting; inert for other reductions. lam_div/lam_curl
    multiply coordinates INSIDE both norms.

    Both uses (zero-target prior / sims-matching via the FM velocity error ``v̂ − u_t``)
    work unchanged: everything here is a fixed linear operator, so penalizing the
    error's (banded) derivatives IS matching the prediction's (banded) div/curl to the
    target's.

    ``mask`` (bool or float, broadcastable to ``(B, T, H, W)``) marks valid cells — e.g.
    the sims random observation-operator keep mask. It is eroded by the derivative
    stencil, then re-eroded per level by the (dilated) smoothing support, so no
    derivative or band coefficient ever mixes valid and invalid cells. NB a Bernoulli(q)
    keep mask survives the stencil erosion with probability ~q^9 (less per band) —
    sparse random masks can empty the penalty.

    Input ``(B, 2, T, H, W)`` with channels ``(u, v)`` — the caller selects the wind
    pair. Returns per-sample ``(B,)`` so the caller can gate on the FM time ``t``.
    For either fair score the input is ``(K, B, 2, T, H, W)`` with ``K >= 2`` and
    the returned shape is still ``(B,)``; ``mask`` is shared by all members.
    ``bands_out``: pass a dict to receive the UNWEIGHTED per-band ``(B,)`` terms
    (keys ``band1..bandX``, coarse→fine) for logging."""

    kx: torch.Tensor
    ky: torch.Tensor
    k5r: torch.Tensor
    k5c: torch.Tensor

    def __init__(
        self,
        lam_div: float = 1.0,
        lam_curl: float = 1.0,
        band_weights: Sequence[float] | None = None,
        reduction: str = "l2",
        energy_normalization: str = "sqrt_count",
    ):
        super().__init__()
        reduction = str(reduction).lower()
        if reduction not in {"l1", "l2", "fair_crps", "fair_energy"}:
            raise ValueError(
                f"CurlDivLoss reduction must be 'l1', 'l2', 'fair_crps' or 'fair_energy', got {reduction!r}"
            )
        if reduction == "fair_energy" and any(not math.isfinite(v) or v < 0 for v in (lam_div, lam_curl)):
            raise ValueError("fair_energy div/curl coordinate weights must be finite and nonnegative")
        if energy_normalization not in {"none", "sqrt_count"}:
            raise ValueError(
                "CurlDivLoss energy_normalization must be 'sqrt_count' (legacy 'none' is inert outside ES)"
            )
        # Old L1/L2/fCRPS configs carried an unused 'none'; keep those loadable,
        # but never silently reinterpret an explicitly raw ES objective.
        if reduction == "fair_energy" and energy_normalization != "sqrt_count":
            raise ValueError("CurlDivLoss fair_energy requires energy_normalization='sqrt_count'; raw ES was removed")
        kx = torch.tensor([[-0.5, 0.0, 0.5]])  # 1x3 central difference, dx=1
        self.register_buffer("kx", kx.view(1, 1, 1, 3))
        self.register_buffer("ky", kx.view(1, 1, 3, 1))
        k5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0  # binomial low-pass
        self.register_buffer("k5r", k5.view(1, 1, 1, 5))
        self.register_buffer("k5c", k5.view(1, 1, 5, 1))
        self.lam_div, self.lam_curl = lam_div, lam_curl
        self.reduction = reduction
        self.energy_normalization = energy_normalization
        self.band_weights = None if band_weights is None else [float(x) for x in band_weights]
        self.J = 0 if self.band_weights is None else len(self.band_weights) - 1
        if self.band_weights is not None and self.J < 1:
            raise ValueError("band_weights needs >= 2 entries (>=1 detail band + coarse)")

    # -- operators ------------------------------------------------------------
    def _dx(self, f: torch.Tensor) -> torch.Tensor:  # (N,1,H,W) -> (N,1,H-2,W-2)
        return F.conv2d(f, self.kx)[..., 1:-1, :]  # crop-valid; crop y to match _dy

    def _dy(self, f: torch.Tensor) -> torch.Tensor:
        return F.conv2d(f, self.ky)[..., :, 1:-1]

    def _smooth(self, f: torch.Tensor, d: int) -> torch.Tensor:  # à-trous, stride 1
        p = 2 * d
        f = F.conv2d(F.pad(f, (p, p, 0, 0), mode="reflect"), self.k5r, dilation=d)
        return F.conv2d(F.pad(f, (0, 0, p, p), mode="reflect"), self.k5c, dilation=d)

    def _swt(self, f: torch.Tensor) -> list[torch.Tensor]:
        bands, cur = [], f
        for j in range(self.J):
            s = self._smooth(cur, 2**j)
            bands.append(cur - s)  # detail octave j+1
            cur = s
        bands.append(cur)  # coarse residual
        return bands  # sum(bands) == f exactly

    @staticmethod
    def _erode(m: torch.Tensor, d: int) -> torch.Tensor:
        # valid iff ALL cells under the (dilated 5-tap) smoothing support are valid; the
        # image border pads with 1.0 (reflect-smoothing only reuses in-image cells there,
        # and their reflections fall inside the erosion window already)
        p = 2 * d
        mp = F.pad(m, (p, p, p, p), value=1.0)
        return -F.max_pool2d(-mp, kernel_size=5, stride=1, dilation=d)

    def _grad_ops(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 2, T, h, w) wind pair -> (div, curl), each (B*T, 1, h-2, w-2)."""
        b, _, nt, h, wd = w.shape
        u, v = w.unbind(1)
        u = u.reshape(b * nt, 1, h, wd)
        v = v.reshape(b * nt, 1, h, wd)
        return self._dx(u) + self._dy(v), self._dx(v) - self._dy(u)

    # -- forward ---------------------------------------------------------------
    def forward(
        self,
        w: torch.Tensor,
        mask: torch.Tensor | None = None,
        bands_out: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        members = 1
        if self.reduction in {"fair_crps", "fair_energy"}:
            if w.ndim != 6 or w.shape[0] < 2:
                raise ValueError(f"CurlDivLoss {self.reduction} needs (K,B,2,T,H,W) with K >= 2")
            members = w.shape[0]
            # Compute derivatives and bands once per member. Reassemble K only at
            # the coefficient score, before spatial reduction; never average winds.
            w = w.flatten(0, 1)
        b, two, nt, h0, w0 = w.shape
        b //= members
        assert two == 2, f"CurlDivLoss wants a (u, v) pair, got {two} channels"
        w = w.float()
        h, wd = h0, w0
        if min(h, wd) < 3:
            raise ValueError(f"CurlDivLoss: grid {(h, wd)} < 3px — central differences need ≥3")
        if self.J and min(h - 2, wd - 2) <= 2 ** (self.J + 1):
            raise ValueError(
                f"crop {h}x{wd} too small for J={self.J} octaves — need min(H-2, W-2) > {2 ** (self.J + 1)}"
            )
        div, curl = self._grad_ops(w)  # (B*T, 1, h-2, w-2) each

        m = None
        if mask is not None:
            m = torch.broadcast_to(mask.float(), (b, nt, h0, w0)).reshape(b * nt, 1, h0, w0)
            m = -F.max_pool2d(-m, 3, 1)  # stencil erosion; already (h-2, w-2) — no extra crop

        def _mean(se: torch.Tensor, mm: torch.Tensor | None) -> torch.Tensor:
            if mm is None:
                return se.reshape(b, -1).mean(dim=1)
            return (se * mm).reshape(b, -1).sum(dim=1) / mm.reshape(b, -1).sum(dim=1).clamp_min(1.0)

        def penalty(coefficients: torch.Tensor) -> torch.Tensor:
            if self.reduction != "fair_crps":
                return coefficients.abs() if self.reduction == "l1" else coefficients.square()
            # Preserve the sign until scoring. Sum unordered pairs without a dense
            # K x K x B x T x H x W allocation; 1/[K(K-1)] includes the usual 1/2.
            x = coefficients.reshape(members, b * nt, *coefficients.shape[1:])
            score = x.abs().mean(dim=0)
            for i in range(members):
                for j in range(i + 1, members):
                    score = score - (x[i] - x[j]).abs() / (members * (members - 1))
            return score

        def band_score(db: torch.Tensor, zb: torch.Tensor, mm: torch.Tensor | None) -> torch.Tensor:
            if self.reduction != "fair_energy":
                return _mean(self.lam_div * penalty(db) + self.lam_curl * penalty(zb), mm)
            # Reuse station ES's streamed pair distances. K stays intact; bands,
            # patches and times stay independent, while div/curl and space couple.
            shape = (members, b, nt, *db.shape[-2:])
            x = torch.stack((db.reshape(shape) * self.lam_div, zb.reshape(shape) * self.lam_curl), dim=2)
            valid = None if mm is None else mm.reshape(b, 1, nt, *db.shape[-2:])
            scores, counts = _masked_fair_energy_score_groups(
                x, torch.zeros_like(x[0]), valid, normalization="sqrt_count"
            )
            # Equal valid times within each patch; all-empty patches contribute 0,
            # as for existing CurlDiv losses. Normalization is per band/time,
            # using BOTH div/curl coordinates after this band's mask erosion.
            return scores.sum(1) / (counts > 0).sum(1).clamp_min(1)

        if self.band_weights is None:  # single-scale: the original loss
            return band_score(div, curl, m)

        # _swt emits detail octaves FINE→coarse + the coarse residual last; reverse so the
        # public ordering (band_weights, names, logging) reads COARSE→FINE like the RAPSD axis.
        d_bands, z_bands = self._swt(div)[::-1], self._swt(curl)[::-1]
        first_band = 0 if self.J == 5 else 1
        names = [f"band{j + first_band}" for j in range(self.J + 1)]
        det_masks: list = []
        if m is not None:
            m_cur = m
            for j in range(self.J):  # cumulative erosion, level 0 (fine) → J-1 (coarse)
                m_cur = self._erode(m_cur, 2**j)
                det_masks.append(m_cur)
        # coarse-first masks: the coarse residual shares the deepest erosion, then details coarse→fine
        band_masks = ([det_masks[-1]] + det_masks[::-1]) if m is not None else [None] * (self.J + 1)
        loss = div.new_zeros(b)
        for name, wt, db, zb, mm in zip(names, self.band_weights, d_bands, z_bands, band_masks):
            term = band_score(db, zb, mm)
            if bands_out is not None:
                bands_out[name] = term  # unweighted — the monitor for zero-weight bands too
            loss = loss + wt * term
        return loss


class GradBandLoss(torch.nn.Module):
    """Band-weighted |∇|² penalty on SCALAR channels — :class:`CurlDivLoss`'s analogue
    for t2m/td (the dense texture regularizer sparse station supervision needs;
    wiki/prior.md §THERMO). Div and curl are the two first-derivative invariants of a
    2-D vector field; for a scalar the complete first-derivative content is simply the
    gradient, so the term is ``sum_bands w_b · |∇e|²_band`` of the error against a dense
    reference — blind to constant offsets (levels stay station-anchored) while fine-band
    gradient energy (= per-pixel speckle) is matched to the reference's.

    Implementation: DELEGATES to CurlDivLoss with the channel DUPLICATED. For
    ``w = (f, f)``: ``div = f_x + f_y`` and ``curl = f_x − f_y``, so
    ``0.5·div² + 0.5·curl² = f_x² + f_y²`` exactly (cross terms cancel) — and the SWT
    banding commutes (linear operators), so every band term inherits the identity.
    Zero new numerics: same stencils, same shift-invariant à-trous ladder, same mask
    erosion, verified analytically in tests/test_physics_loss.py.

    Input ``(B, C, T, H, W)`` with C ≥ 1 scalar channels (each channel's gradient is
    counted once — channels fold into the frame axis, sharing the mask). Returns
    per-sample ``(B,)``; ``mask``/``bands_out`` as in CurlDivLoss."""

    def __init__(self, band_weights: Sequence[float] | None = None):
        super().__init__()
        self.op = CurlDivLoss(lam_div=0.5, lam_curl=0.5, band_weights=band_weights)
        self.band_weights = self.op.band_weights
        self.J = self.op.J

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        bands_out: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, c, nt, h, w = x.shape
        f = x.reshape(b, 1, c * nt, h, w)
        m = None
        if mask is not None:
            mb = torch.broadcast_to(mask.float(), (b, nt, h, w))
            m = mb.unsqueeze(1).expand(b, c, nt, h, w).reshape(b, c * nt, h, w)
        return self.op(torch.cat([f, f], dim=1), mask=m, bands_out=bands_out)


def physics_loss(x1_hat: torch.Tensor, uv_idx: tuple[int, int]) -> torch.Tensor:
    """Zero-target :class:`CurlDivLoss` on the wind channels of a reconstructed FM target
    ``x1_hat = xt + (1-t)·pred`` ("station corrections should not add rotational/divergent
    structure at the HRRR scale"). Kept as the stable functional entry point; see
    :class:`CurlDivLoss` for the per-sample return."""
    op = CurlDivLoss().to(x1_hat.device)
    return op(x1_hat[:, list(uv_idx)])


def atrous_bands(x: torch.Tensor, J: int) -> list[torch.Tensor]:
    """Undecimated à-trous (Burt–Adelson) split of the H,W axes of an ``(N, C, H, W)``
    tensor into ``J`` dyadic detail octaves + a coarse residual — the metric-side twin of
    :meth:`CurlDivLoss._swt` (same binomial kernel, reflect padding; the bands telescope:
    they sum back to the input exactly). Returned FINE→coarse: element j (0-indexed,
    j < J) covers wavelengths ~[2^(j+1), 2^(j+2)] px and the last element is the coarse
    residual — callers that expose band NAMES reverse to the public coarse→fine order.
    Channels are split independently. Used by the phase/amplitude val metrics
    (see wiki/evals.md)."""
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
    ``val/<var>/bullseye_ratio`` station-burn-in monitor (vernier/train.py)."""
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
    uv_idx: tuple[int, int] = (2, 3),
    flat_std_z: float = 20.0 / 693.0,
    calm_ms: float = 1.0,
    margin: int = 4,
    prior_resid: torch.Tensor | None = None,
    hsic_n: int = 1024,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The corrected imprint monitor (2026-10-22 reviews, wiki/imprint.md): per-tile statistics of a correction field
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
    Correlation family (2026-10-22, Ando): per tile, signed and sign-free dependence of the fine correction on the covariates:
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


def _divergence_2d(w: torch.Tensor) -> torch.Tensor:
    """Central-difference 2-D divergence of a ``(B, 2, T, H, W)`` wind tensor.

    Returns ``(B, T, H-2, W-2)`` — the interior divergence field."""
    u, v = w[:, 0], w[:, 1]
    du_dx = (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / 2
    dv_dy = (v[..., 2:, 1:-1] - v[..., :-2, 1:-1]) / 2
    return du_dx + dv_dy


def divergence_loss(
    field: torch.Tensor,
    uv_idx: tuple[int, int],
    pool: int = 1,
    reference: torch.Tensor | None = None,
    ref_uv_idx: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Divergence regularizer on the predicted wind field.

    LEGACY (July '26 merge): overlaps with ``CurlDivLoss`` (per-sample, div+curl,
    multiscale, masked, ``phys.target=sims`` matching). Slated to be folded into
    CurlDivLoss as a ``reference=`` mode and removed — prefer ``phys`` for new
    work, and never enable ``div.wn_ref`` together with ``phys.target=sims``
    (they match the same kinematic structure twice).

    **Without** ``reference`` (default): penalizes ``(∂u/∂x + ∂v/∂y)²`` — the
    original zero-divergence prior (mass-conservation in 2-D).

    **With** ``reference`` (e.g. WindNinja): penalizes
    ``(div(pred) - div(ref))²`` — divergence *matching*. This is physically
    more correct for surface winds because the true 2-D surface divergence is
    NOT zero (it equals ``-∂w/∂z``, the vertical velocity gradient induced by
    terrain). WindNinja's divergence field captures this terrain-induced
    convergence/divergence pattern, so matching it shapes the predicted flow
    topology (converge in valleys, diverge over ridges) without forcing
    everything to be smooth/uniform.

    ``reference`` must be on the same spatial grid as ``field`` (same H, W)
    and in the same normalized space (both residualized + z-scored).

    Returns a scalar (mean over batch, time, and space)."""
    w = field[:, list(uv_idx)].float()
    b, _, nt, h, wd = w.shape
    if pool > 1:
        w = F.avg_pool2d(w.reshape(b, 2 * nt, h, wd), pool)
        w = w.reshape(b, 2, nt, *w.shape[-2:])
    if min(w.shape[-2], w.shape[-1]) < 3:
        raise ValueError(f"divergence_loss: grid {(w.shape[-2], w.shape[-1])} < 3px — central differences need ≥3")
    div_pred = _divergence_2d(w)
    if reference is not None:
        ridx = ref_uv_idx if ref_uv_idx is not None else uv_idx
        wr = reference[:, list(ridx)].float()
        if pool > 1:
            wr = F.avg_pool2d(wr.reshape(b, 2 * nt, h, wd), pool)
            wr = wr.reshape(b, 2, nt, *wr.shape[-2:])
        div_ref = _divergence_2d(wr)
        return (div_pred - div_ref).square().mean()
    return div_pred.square().mean()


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


# val.struct_members (2026-11-15): the station-pair structure of the INDIVIDUAL ensemble members. The ensemble mean's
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


def station_pair_increments(
    pred: torch.Tensor,
    obs: torch.Tensor,
    mask: torch.Tensor,
    channels: Sequence[int],
    *,
    res_m: float,
    bands: Sequence[tuple[float, float]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-band station-pair increments, differentiable through ``pred``.

    ``pred``/``obs`` are ``(B, C, T, H, W)``; ``mask`` is boolean-castable with the same
    shape. A station is valid only where EVERY ``channels`` entry is valid (the masks are
    AND-ed). For each ``(sample, time)`` block, every unordered pair of valid stations
    whose separation falls in ``bands[i]`` contributes one row to band ``i``.

    Returns one ``(dp, do)`` pair per band — ``(P_i, K)`` tensors of predicted and
    observed increments ``value_i - value_j`` per channel (``P_i`` may be 0). Gradient
    flows through ``dp`` only; coords and masks are index tensors.
    """
    ch = list(channels)
    b, _c, t, h, w = obs.shape
    band2 = [(float(lo) ** 2, float(hi) ** 2) for lo, hi in bands]
    empty = [(pred.new_zeros(0, len(ch)), obs.new_zeros(0, len(ch))) for _ in band2]
    m = mask.bool()
    gmask = m[:, ch[0]]
    for ci in ch[1:]:
        gmask = gmask & m[:, ci]
    gmask = gmask.reshape(b * t, h, w)
    idx = gmask.nonzero(as_tuple=False)
    if idx.shape[0] < 2:
        return empty
    bt, ys, xs = idx[:, 0], idx[:, 1], idx[:, 2]
    coords = idx[:, 1:].to(torch.float32) * float(res_m)
    pred_pts = torch.stack([pred[:, ci].reshape(b * t, h, w)[bt, ys, xs] for ci in ch], dim=1)
    obs_pts = torch.stack([obs[:, ci].reshape(b * t, h, w)[bt, ys, xs] for ci in ch], dim=1)
    dps: list[list[torch.Tensor]] = [[] for _ in band2]
    dos: list[list[torch.Tensor]] = [[] for _ in band2]
    _, counts = torch.unique_consecutive(bt, return_counts=True)
    start = 0
    for c in counts.tolist():
        sl = slice(start, start + c)
        start += c
        if c < 2:
            continue
        cc = coords[sl]
        d2 = ((cc[:, None, :] - cc[None, :, :]) ** 2).sum(-1)
        p_blk, o_blk = pred_pts[sl], obs_pts[sl]
        for bi, (d_min2, d_max2) in enumerate(band2):
            bidx = ((d2 >= d_min2) & (d2 < d_max2)).triu(1).nonzero(as_tuple=False)
            if bidx.shape[0] == 0:
                continue
            ii, jj = bidx[:, 0], bidx[:, 1]
            dps[bi].append(p_blk[ii] - p_blk[jj])
            dos[bi].append(o_blk[ii] - o_blk[jj])
    return [
        (torch.cat(dp) if dp else empty[bi][0], torch.cat(do) if do else empty[bi][1])
        for bi, (dp, do) in enumerate(zip(dps, dos))
    ]


# stats-row layout per band: [n_pairs] + per-channel [Σx, Σy, Σxy, Σx², Σy²]
_PAIR_STAT_BASE = 1
_PAIR_STAT_PER_CH = 5


def pair_struct_stats(
    pred: torch.Tensor,
    obs: torch.Tensor,
    mask: torch.Tensor,
    channels: Sequence[int],
    *,
    res_m: float,
    bands: Sequence[tuple[float, float]],
) -> torch.Tensor:
    """Additive sufficient statistics for the pair losses: a fixed-shape ``(n_bands, 1 + 5K)``
    float32 tensor whose rows are ``[n_pairs, (Σx, Σy, Σxy, Σx², Σy²) per channel]`` with ``x`` =
    predicted increments (grad), ``y`` = observed. Fixed shape regardless of local pair counts, so
    shards sum exactly and one all_reduce pools ranks. Computed in float32 (call outside autocast)."""
    ch = list(channels)
    k = len(ch)
    incs = station_pair_increments(pred.float(), obs.float(), mask, ch, res_m=res_m, bands=bands)
    rows = []
    for dp, do in incs:
        row = [torch.full((), float(dp.shape[0]), device=dp.device)]
        for ki in range(k):
            x, y = dp[:, ki], do[:, ki]
            row += [x.sum(), y.sum(), (x * y).sum(), (x * x).sum(), (y * y).sum()]
        rows.append(torch.stack(row))
    # keeps the stats graph-connected when no band captured a pair: the losses are then
    # differentiable zeros rather than detached constants
    anchor = pred.float().sum() * 0.0
    if not rows:  # no bands configured
        return pred.new_zeros(0, _PAIR_STAT_BASE + _PAIR_STAT_PER_CH * k) + anchor
    return torch.stack(rows) + anchor


class _AllReduceSumAutograd(torch.autograd.Function):
    """all_reduce(SUM) with an identity backward. Correct only when every rank computes the SAME
    scalar from the pooled result (true here), so each rank's local contribution has ∂ = 1."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        import torch.distributed as dist

        x = x.contiguous().clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        return g


def dist_pool_pair_stats(stats: torch.Tensor) -> torch.Tensor:
    """Autograd-aware cross-rank SUM of :func:`pair_struct_stats` rows (no-op outside DDP). Every
    rank must call it once per step with the same-shaped tensor — guaranteed by the fixed shape."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return _AllReduceSumAutograd.apply(stats)
    return stats


def pair_struct_losses_from_stats(
    stats: torch.Tensor,
    *,
    eps: float = 1.0e-8,
    min_pairs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """``(pair_corr, log_s, diag)`` from pooled stats; a (channel, band) term enters only with
    ``n >= min_pairs`` pairs, and terms are averaged with equal weight.

    * pair_corr — ``1 − r``, ``r`` the pooled centered Pearson corr(Δpred, Δobs); variances
      clamped at ``eps`` (never per-sample corr).
    * log_s — ``[log((Σx² + eps) / (Σy² + eps))]²``: the station-pair amplitude mismatch.

    Both scalars stay grad-connected when no pairs exist. ``diag``: per-band pair counts and
    per-(channel, band) corr / S-ratio floats.
    """
    zero = stats.sum() * 0.0
    diag: dict[str, float] = {}
    if stats.numel() == 0:
        return zero, zero.clone(), diag
    k = (stats.shape[1] - _PAIR_STAT_BASE) // _PAIR_STAT_PER_CH
    corr_terms, logs_terms = [], []
    for bi in range(stats.shape[0]):
        row = stats[bi]
        n = row[0]
        n_f = float(n.detach())
        diag[f"pairs@{bi}"] = n_f
        if n_f < max(2.0, float(min_pairs)):
            continue
        for ki in range(k):
            o = _PAIR_STAT_BASE + _PAIR_STAT_PER_CH * ki
            sx, sy, sxy, sx2, sy2 = row[o], row[o + 1], row[o + 2], row[o + 3], row[o + 4]
            ratio = (sx2 + eps) / (sy2 + eps)
            logs_terms.append(torch.log(ratio) ** 2)
            diag[f"sratio/{ki}@{bi}"] = float(ratio.detach())
            var_x = (sx2 - sx * sx / n).clamp_min(eps)
            var_y = (sy2 - sy * sy / n).clamp_min(eps)
            r = (sxy - sx * sy / n) / torch.sqrt(var_x * var_y)
            corr_terms.append(1.0 - r)
            diag[f"corr/{ki}@{bi}"] = float(r.detach())
    corr = torch.stack(corr_terms).mean() if corr_terms else zero
    logs = torch.stack(logs_terms).mean() if logs_terms else zero.clone()
    return corr, logs, diag


def pair_struct_losses(
    pred: torch.Tensor,
    obs: torch.Tensor,
    mask: torch.Tensor,
    channels: Sequence[int],
    *,
    res_m: float,
    bands: Sequence[tuple[float, float]],
    eps: float = 1.0e-8,
    min_pairs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Local stats -> cross-rank pool -> ``(pair_corr, log_s, diag)``.

    Under DDP the scalars are the GLOBAL losses, replicated on every rank, and each rank's backward
    yields its local share of the global gradient. DDP then AVERAGES gradients over ranks, so a
    caller adding ``w * loss`` to a per-rank objective must scale by the world size."""
    stats = pair_struct_stats(pred, obs, mask, channels, res_m=res_m, bands=bands)
    return pair_struct_losses_from_stats(dist_pool_pair_stats(stats), eps=eps, min_pairs=min_pairs)


# R_all (2026-11-02/03, the paper's structure metric): the EQUAL-weight mean of the per-band station-pair difference
# correlations over 0.1-1 / 1-2 / 2-3 / 3-5 / 5-10 / 10-20.4 km (20.4 km = the 144 px tile diagonal), so the far more
# numerous long-range pairs do not dominate. Logged only when every bucket was scored (val.struct_bands).
R_ALL_BUCKETS: tuple[str, ...] = ("100_1000", "1000_2000", "2000_3000", "3000_5000", "5000_10000", "10000_20400")
R_ALL_BANDS_M: list[list[int]] = [[int(t.split("_")[0]), int(t.split("_")[1])] for t in R_ALL_BUCKETS]
# R_sub (2026-11-16, the paper's R_pair): the same equal-weight mean over the three bands below 3 km (0.1-1 / 1-2 / 2-3 km),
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


def mse(gen: torch.Tensor, real: torch.Tensor) -> float:
    return float(F.mse_loss(gen, real))


def mae(gen: torch.Tensor, real: torch.Tensor) -> float:
    return float(F.l1_loss(gen, real))


def psnr(gen: torch.Tensor, real: torch.Tensor, data_range: float = 2.0) -> float:
    """PSNR in dB. ``data_range`` defaults to 2.0 for tensors in ``[-1, 1]``."""
    from torchmetrics.functional.image import peak_signal_noise_ratio

    return float(peak_signal_noise_ratio(as_frames(gen), as_frames(real), data_range=data_range))


def ssim(gen: torch.Tensor, real: torch.Tensor, data_range: float = 1.0) -> float:
    """SSIM, conventionally evaluated in ``[0, 1]`` (pass already-rescaled inputs)."""
    from torchmetrics.functional.image import structural_similarity_index_measure

    result = structural_similarity_index_measure(as_frames(gen), as_frames(real), data_range=data_range)
    return float(result)  # type: ignore[arg-type]


# Standard MS-SSIM per-scale weights (Wang et al. 2003); torchmetrics' `betas` default.
# The NUMBER OF SCALES is `len(betas)` — truncating it is how you control the level count.
# There is no standard 6th weight — 5 is the ceiling; `betas[:more_than_5]` silently
# reuses all 5 (a no-op, not an error).
_MS_SSIM_BETAS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def ms_ssim_max_levels(size_px: int, kernel_size: int = 11, cap: int | None = None) -> int:
    """Largest number of MS-SSIM scales (``<= cap``, default the full 5-weight
    ladder) a ``size_px`` square field can run at — torchmetrics' EXACT feasibility
    rule for ``kernel_size=11`` (its default) is ``size_px >= kernel_size *
    (levels-1)**2`` (verified against the library at every boundary: 144px -> 4,
    176px -> 5, etc. — each extra level roughly DOUBLES the minimum size). Returns
    ``0`` below the level-3 threshold (44px) — 1-2 levels are numerically degenerate
    as a standalone score (a single ``beta`` exponent, e.g. SSIM**0.0448, compresses
    everything toward 1 regardless of similarity; the betas are calibrated assuming
    all 3-5 scales multiply together) and level 2's own boundary has a torchmetrics
    padding quirk this formula doesn't capture — callers should treat ``0`` as
    "skip MS-SSIM here", not attempt a degenerate composite."""
    cap = len(_MS_SSIM_BETAS) if cap is None else cap
    best = 0
    for lv in range(3, cap + 1):
        if size_px >= kernel_size * (lv - 1) ** 2:
            best = lv
        else:
            break
    return best


def ms_ssim(gen: torch.Tensor, real: torch.Tensor, data_range: float = 1.0, levels: int | None = None) -> float:
    """Multi-scale SSIM, evaluated in ``[0, 1]`` (pass already-rescaled inputs).

    ``levels`` (``None`` = auto, the default) is the number of scales. Auto picks
    the max feasible level (``<=5``) for the ACTUAL field size via
    :func:`ms_ssim_max_levels` — e.g. 144px -> 4, 240px -> 5 — so this always uses
    the right level for the output without needing to hand-tune it per resolution;
    on a field too small for even level 3 it raises (the caller, ``sample_metrics``,
    catches this and simply omits the metric — matches the pre-auto behavior of
    skipping MS-SSIM on tiny fields). Pass an explicit int to pin one value (e.g.
    for exact comparability across runs at different resolutions)."""
    from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

    size_px = min(int(gen.shape[-2]), int(gen.shape[-1]))
    lv = levels if levels is not None else ms_ssim_max_levels(size_px)
    if lv < 1:
        raise ValueError(f"ms_ssim: {size_px}px field too small for any standard level (need >=44px for levels=3)")
    result = multiscale_structural_similarity_index_measure(
        as_frames(gen), as_frames(real), data_range=data_range, betas=_MS_SSIM_BETAS[:lv]
    )
    return float(result)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# LPIPS — see module docstring for the DDP-deadlock rationale.


def build_lpips(device, net_type: Literal["vgg", "alex", "squeeze"] = "alex"):
    """Construct an LPIPS metric (inputs expected in ``[-1, 1]``). Returns ``None``
    if torchmetrics' image extras are unavailable."""
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        fn = LearnedPerceptualImagePatchSimilarity(net_type=net_type, normalize=False).to(device)  # type: ignore[arg-type]
        fn.eval()
        return fn
    except Exception:
        return None


def lpips(gen: torch.Tensor, real: torch.Tensor, lpips_fn, device, batch_size: int = 64) -> float:
    """Mean LPIPS over frames. Calls ``lpips_fn.net`` directly (NOT update/compute)
    to avoid the rank-0-only DDP deadlock.

    The LPIPS backbone hardcodes a 3-channel (RGB) input normalization, but our
    fields have ``C`` variables (e.g. t2m/td/u10/v10). Each channel is scored as a
    grayscale image — folded into the batch and replicated to RGB — and the
    per-channel distances are averaged."""
    g = as_frames(gen).clamp(-1, 1)  # (N, C, H, W)
    r = as_frames(real).clamp(-1, 1)
    n, c, h, w = g.shape
    g = g.reshape(n * c, 1, h, w).repeat(1, 3, 1, 1)  # (N*C, 3, H, W) grayscale→RGB
    r = r.reshape(n * c, 1, h, w).repeat(1, 3, 1, 1)
    scores = []
    for i in range(0, len(g), batch_size):
        d = lpips_fn.net(g[i : i + batch_size].to(device), r[i : i + batch_size].to(device)).view(-1)
        scores.append(d)
    return float(torch.cat(scores).mean())


# ---------------------------------------------------------------------------
# Ensemble CRPS


def crps_fair(X: torch.Tensor, y: torch.Tensor) -> float:
    """Fair/unbiased ensemble CRPS, averaged over channels and pixels.

    ``X`` is ``(..., M, C, H, W)`` (M ensemble members), ``y`` is ``(..., C, H, W)``.
    Estimator (Gneiting & Raftery 2007):
        CRPS = E|X - y| - (1/2) E|X - X'|,  X ⟂ X' ~ F
    with the pair term computed unbiasedly as ``Σ_{i≠j}|X_i-X_j| / (M(M-1))``.
    """
    M = X.shape[-4]
    if M < 2:
        raise ValueError(f"crps_fair needs M>=2 ensemble members, got {M}.")
    term1 = (X - y.unsqueeze(-4)).abs().mean(dim=-4)
    diff = (X.unsqueeze(-4) - X.unsqueeze(-5)).abs()
    term2 = diff.sum(dim=(-4, -5)) / (M * (M - 1))
    return float((term1 - 0.5 * term2).mean())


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
    fCRPS meaning (added 2026-09-29 after the 4-var raw-ES arm ran at ~6x the fCRPS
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
# Fréchet Wavelet Distance (optional; needs the `pytorchfwd` package)


def fwd(gen01: torch.Tensor, real01: torch.Tensor, final_res: int) -> float | None:
    """Fréchet Wavelet Distance on inputs in ``[0, 1]``. Returns ``None`` if
    ``pytorchfwd`` is unavailable. ``max_level`` follows the package guidance
    ``log2(res) - 4``."""
    try:
        from pytorchfwd.fwd import _compute_avg_frechet_distance, compute_packet_statistics
    except Exception:
        return None

    g = as_frames(gen01)
    r = as_frames(real01)
    max_level = max(1, int(math.log2(final_res)) - 4)

    class _TDS(torch.utils.data.Dataset):
        def __init__(self, x):
            self.x = x

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i]

    prev_dtype = torch.get_default_dtype()
    try:
        mu_g, sg_g = compute_packet_statistics(
            torch.utils.data.DataLoader(_TDS(g), batch_size=64), wavelet="haar", max_level=max_level, log_scale=False
        )
        mu_r, sg_r = compute_packet_statistics(
            torch.utils.data.DataLoader(_TDS(r), batch_size=64), wavelet="haar", max_level=max_level, log_scale=False
        )
        return float(_compute_avg_frechet_distance(mu_r, mu_g, sg_r, sg_g))
    finally:
        torch.set_default_dtype(prev_dtype)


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


def sample_metrics(
    gen: torch.Tensor,
    real: torch.Tensor,
    *,
    lpips_fn=None,
    device=None,
    with_fwd: bool = False,
    ms_ssim_levels: int | None = None,
) -> dict[str, float]:
    """Compute the standard sample-quality bundle on clean ``gen``/``real`` tensors.

    PSNR uses ``[-1, 1]`` (data_range=2); SSIM/FWD use ``[0, 1]``. ``ms_ssim_levels``
    (see :func:`ms_ssim`) is ``None`` (auto, picks the right level for the ACTUAL
    field size) by default; pass an explicit int to pin one value instead.
    """
    out: dict[str, float] = {"val/mse": mse(gen, real), "val/mae": mae(gen, real)}
    gen_c, real_c = gen.clamp(-1, 1), real.clamp(-1, 1)
    try:
        out["val/psnr"] = psnr(gen_c, real_c, data_range=2.0)
        out["val/ssim"] = ssim((gen_c + 1) / 2, (real_c + 1) / 2, data_range=1.0)
    except Exception:
        pass
    try:  # MS-SSIM needs a larger field than SSIM (more scales) — skip if still too small.
        out["val/ms_ssim"] = ms_ssim((gen_c + 1) / 2, (real_c + 1) / 2, data_range=1.0, levels=ms_ssim_levels)
    except Exception:
        pass
    if lpips_fn is not None and device is not None:
        out["val/lpips"] = lpips(gen_c, real_c, lpips_fn, device)
    if with_fwd:
        res = gen.shape[-1]
        v = fwd((gen_c + 1) / 2, (real_c + 1) / 2, res)
        if v is not None:
            out["val/fwd"] = v
    return out


def masked_sample_metrics(
    gen: torch.Tensor,
    real: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    var_names: list[str] | None = None,
    lpips_fn=None,
    device=None,
    image_metrics: bool = True,
    with_fwd: bool = False,
    ms_ssim_levels: int | None = None,
) -> dict[str, float]:
    """Validation bundle for (sparse, observation-masked) station targets.

    Reports every metric BOTH overall and per-variable:
      * overall    — ``val/mse``, ``val/mae`` (+ ``val/psnr``, ``val/ssim``,
        ``val/lpips`` when ``image_metrics``), over all channels.
      * per-variable — ``val/{name}/mse``, ``val/{name}/mae`` (+ the image
        metrics), one set per channel.

    ``gen``/``real`` are ``(B, C, T, H, W)``; ``mask`` broadcasts — a per-variable
    ``(B, C, T, H, W)`` station mask is sliced per channel, a ``(B, 1, T, H, W)``
    mask is shared across channels. ``var_names`` (length ``C``) names the
    per-variable groups. MSE/MAE are masked (valid cells only); the image metrics
    (PSNR/SSIM/LPIPS) are dense and mask-blind.
    """
    c = gen.shape[1]
    names = var_names if var_names is not None else [f"ch{i}" for i in range(c)]
    per_var_mask = mask is not None and mask.shape[1] == c

    def _bundle(g: torch.Tensor, r: torch.Tensor, m: torch.Tensor | None) -> dict[str, float]:
        """Metric name → value for one field set (all channels, or a single one)."""
        b = {"mse": float(masked_mse(g, r, m)), "mae": float(masked_mae(g, r, m))}
        if image_metrics:
            img = sample_metrics(
                g, r, lpips_fn=lpips_fn, device=device, with_fwd=with_fwd, ms_ssim_levels=ms_ssim_levels
            )
            b.update({k.removeprefix("val/"): v for k, v in img.items() if k not in ("val/mse", "val/mae")})
        return b

    out: dict[str, float] = {f"val/{k}": v for k, v in _bundle(gen, real, mask).items()}
    for i, nm in enumerate(names):
        m_i = mask[:, i : i + 1] if (per_var_mask and mask is not None) else mask
        for k, v in _bundle(gen[:, i : i + 1], real[:, i : i + 1], m_i).items():
            out[f"val/{nm}/{k}"] = v
    return out
