"""Inference for the conditional flow-matching model: plain Euler integration of
the learned velocity field from noise (t=0) to data (t=1).

torchcfm ships no sampler, so we integrate ourselves. This is the minimal
rectified-flow loop from flow-playground, stripped of the cascade/bandpass
machinery — adapted to EarthDiT's ``model(noise, t, metadata=..., **streams)``
signature, including multi-target models (several noise streams integrated
jointly, e.g. weather + static terrain).
"""

from __future__ import annotations

from typing import overload

import torch
import torch.nn.functional as F
from tqdm import tqdm


@overload
def euler_sample(
    model,
    x0: torch.Tensor,
    *,
    metadata: dict | None = ...,
    cond_streams: dict | None = ...,
    nfe: int = ...,
    t_start: float = ...,
    t_end: float = ...,
    progress: bool = ...,
    clamp: dict[str, torch.Tensor] | None = ...,
    clean_out: list | None = ...,
) -> torch.Tensor: ...


@overload
def euler_sample(  # type: ignore[overload-cannot-match]  # only "unmatchable" when torch is absent (e.g. the pre-commit mypy env, where torch.Tensor degrades to Any and overload 1 swallows this one); correct under real torch types.
    model,
    x0: dict[str, torch.Tensor],
    *,
    metadata: dict | None = ...,
    cond_streams: dict | None = ...,
    nfe: int = ...,
    t_start: float = ...,
    t_end: float = ...,
    progress: bool = ...,
    clamp: dict[str, torch.Tensor] | None = ...,
    clean_out: list | None = ...,
) -> dict[str, torch.Tensor]: ...


@torch.no_grad()
def euler_sample(
    model,
    x0: torch.Tensor | dict[str, torch.Tensor],
    *,
    metadata: dict | None = None,
    cond_streams: dict | None = None,
    nfe: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
    progress: bool = True,
    clamp: dict[str, torch.Tensor] | None = None,
    clean_out: list | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Integrate the velocity field ``model`` from ``t_start`` to ``t_end``.

    ``x0`` is the Gaussian seed: a single ``(B, C, T, H, W)`` tensor for
    single-output models, or a dict keyed like ``model.noise_stream_names``
    (primary first) for multi-target models — every stream is integrated
    jointly with the model's per-output velocities. Returns the same type.

    ``clamp`` optionally maps noise-stream names to KNOWN x1 fields: at every
    step that stream's state is pinned to the exact training interpolant
    ``(1-t)·x0 + t·x1`` instead of its Euler update (and to ``x1`` at ``t_end``).
    Because that interpolant IS the training-time path state, a clamped
    trajectory is in-distribution by construction — e.g. provide the true
    terrain while still sampling the weather jointly.

    ``clean_out``: pass an empty list to harvest a joint-mean model's CLEAN
    outputs (the deterministic Δ̂ mean head) from the FIRST integration forward —
    exact, not approximate: clean heads are xt/t-invariant by construction
    (noise_isolation), so step 0's value equals every step's. No extra forward.
    """
    single = isinstance(x0, torch.Tensor)
    states: dict[str, torch.Tensor] = {"x": x0} if isinstance(x0, torch.Tensor) else dict(x0)
    keys = list(states)
    primary = keys[0]
    clamp = clamp or {}
    seeds = {k: states[k] for k in clamp}  # Gaussian seeds of the clamped streams
    cond_streams = cond_streams or {}
    dt = (t_end - t_start) / nfe
    bar = tqdm(range(nfe), desc="sample", colour="yellow", leave=False, disable=not progress)
    for i in bar:
        ti = t_start + i * dt
        for k, x1 in clamp.items():
            states[k] = (1.0 - ti) * seeds[k] + ti * x1
        ref = states[primary]
        t = torch.full((ref.shape[0],), ti, device=ref.device, dtype=ref.dtype)
        v = model(states[primary], t, metadata=metadata, **{k: states[k] for k in keys[1:]}, **cond_streams)
        vs = v if isinstance(v, list) else [v]
        if i == 0 and clean_out is not None:
            clean_out.extend(vk.clone() for vk in vs[len(keys) :])
        # Clean (deterministic) outputs trail the noise velocities (asserted by
        # the model) — only the leading len(keys) entries are integrated.
        for k, vk in zip(keys, vs[: len(keys)]):
            states[k] = states[k] + vk * dt
    for k, x1 in clamp.items():
        states[k] = (1.0 - t_end) * seeds[k] + t_end * x1
    return states["x"] if single else states


@torch.no_grad()
def mean_predict(
    model,
    x0: torch.Tensor | dict[str, torch.Tensor],
    *,
    metadata: dict | None = None,
    cond_streams: dict | None = None,
) -> torch.Tensor:
    """Deterministic product of a JOINT mean-corrector model: one forward at t=0
    with the Gaussian seed as xt (content irrelevant — the clean mean head is
    provably xt/t-invariant under noise_isolation). Returns the mean head's Δ̂
    (analysis − forecast, in its own z-space); compose the physical product via
    ``transforms.mean_correct`` + upsampling. Seed-independent by construction."""
    states: dict[str, torch.Tensor] = {"x": x0} if isinstance(x0, torch.Tensor) else dict(x0)
    keys = list(states)
    ref = states[keys[0]]
    t = torch.zeros(ref.shape[0], device=ref.device, dtype=ref.dtype)
    v = model(states[keys[0]], t, metadata=metadata, **{k: states[k] for k in keys[1:]}, **(cond_streams or {}))
    vs = v if isinstance(v, list) else [v]
    n = int(getattr(model, "n_noise_outputs", len(vs)))
    if len(vs) <= n:
        raise ValueError("mean_predict needs a model with a clean output head (joint_mean)")
    return vs[n]


def forward_noised(model, xts: dict, t, metadata, cond_streams: dict, **model_kwargs) -> list:
    """Run the model on the noised states: primary positionally, every other
    noise stream as a keyword data input. Always returns a list aligned with
    the noise-stream order (single-output models are wrapped; a joint-mean model
    appends its clean mean-head prediction AFTER the noise outputs).

    Lives here rather than in ``train.py`` so grad-carrying forward helpers
    (``vernier/phys_head.py``) can import it without a cycle — ``train.py`` imports
    from ``vernier.sample``, never the reverse. ``train.py`` re-exports it."""
    keys = list(xts)
    pred = model(
        xts[keys[0]],
        t,
        metadata=metadata,
        **{k: xts[k] for k in keys[1:]},
        **cond_streams,
        **model_kwargs,
    )
    return pred if isinstance(pred, list) else [pred]


_BG_FALLBACK_WARNED = False


def regression_inputs(
    cond_streams: dict | None, like: dict[str, torch.Tensor], ref_frame=None
) -> dict[str, torch.Tensor]:
    """xt inputs for ``objective=regression``: the PRIMARY noise stream carries
    the spatially upsampled ``hrrr`` conditioner (bicubic; the background field,
    still in the conditioner's OWN z-space — an input feature, not the
    de-residualization baseline), every other noise stream stays zeros. A multi-hour
    hrrr window (``forecast_corrector.window_hours`` > the product's T) is cut to the
    product's frames at ``ref_frame`` first (``select_frames`` — the rule every
    single-frame consumer of the window follows); ``ref_frame=None`` = the default
    reference (``last``, the longest lead).

    All-zero xt deadlocks EarthDiT: with adaLN-Zero gates AND a zero-init head,
    the head sees identical PE-only tokens for every sample (it can only fit the
    batch-mean residual ≈ 0, where it already is) while every upstream gradient
    carries the zero head — so nothing ever moves. The background input makes
    the head's step-1 gradient sample-dependent, which is exactly what lets the
    standard DiT bootstrap fire (and is the UNet's channel-concat analogue).
    Falls back to all-zeros (loudly, once) when there is no ``hrrr`` cond stream
    with matching channels/frames."""
    global _BG_FALLBACK_WARNED
    keys = list(like)
    out = {k: torch.zeros_like(v) for k, v in like.items()}
    xt = like[keys[0]]
    bg = (cond_streams or {}).get("hrrr")
    if bg is not None and bg.shape[2] > xt.shape[2]:
        from vernier.data.fm_loader import select_frames

        bg = select_frames(bg, int(xt.shape[2]), ref_frame or "last")
    if bg is not None and tuple(bg.shape[1:3]) == tuple(xt.shape[1:3]):
        if bg.shape[-2:] == xt.shape[-2:]:
            out[keys[0]] = bg.to(xt.dtype)
        else:
            b, c, tt, h, w = bg.shape
            up = F.interpolate(
                bg.reshape(b, c * tt, h, w).float(), size=xt.shape[-2:], mode="bicubic", align_corners=False
            )
            out[keys[0]] = up.reshape(b, c, tt, *xt.shape[-2:]).to(xt.dtype)
    elif not _BG_FALLBACK_WARNED:
        _BG_FALLBACK_WARNED = True
        print("[regression] no matching 'hrrr' cond stream — regression xt falls back to zeros")
    return out


@torch.no_grad()
def regress_predict(
    model,
    x0: torch.Tensor | dict[str, torch.Tensor],
    *,
    metadata: dict | None = None,
    cond_streams: dict | None = None,
    t_value: float = 0.0,
    ref_frame=None,
    **_ignored,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Deterministic single-forward prediction for a REGRESSOR (``objective=regression``).

    Mirrors :func:`euler_sample`'s call signature so it is a drop-in at the eval/viz
    call sites, but it is NOT a sampler: the model is trained to output ``x1``
    DIRECTLY from conditioning, so this feeds the :func:`regression_inputs` recipe
    — upsampled ``hrrr`` background for the primary stream, zeros for the rest;
    the ``x0`` seed is used only for its shapes/keys/dtype — and a constant flow
    time ``t_value``, then returns the model output as the prediction. Extra
    sampler kwargs (``nfe``, ``t_start``, ``t_end``, ``progress``, ``clamp``) are
    accepted and ignored. Returns the same type as ``x0`` (tensor or per-stream dict)."""
    single = isinstance(x0, torch.Tensor)
    states: dict[str, torch.Tensor] = {"x": x0} if isinstance(x0, torch.Tensor) else dict(x0)
    keys = list(states)
    primary = keys[0]
    cond_streams = cond_streams or {}
    xts = regression_inputs(cond_streams, states, ref_frame)
    ref = xts[primary]
    t = torch.full((ref.shape[0],), t_value, device=ref.device, dtype=ref.dtype)
    v = model(xts[primary], t, metadata=metadata, **{k: xts[k] for k in keys[1:]}, **cond_streams)
    out = {k: vk for k, vk in zip(keys, v if isinstance(v, list) else [v])}
    return out[primary] if single else out
