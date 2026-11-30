"""Validation figures: sample panels and structure curves rendered during validation."""

from __future__ import annotations

from typing import Any, cast

import torch

from vernier.data.dummy import split_batch
from vernier.eval_metrics import (
    _indexed_fgn_latents,
    _indexed_noise,
)
from vernier.fgn_mode import (
    evaluation_dropout_context,
    model_ensemble_enabled,
    model_noise_enabled,
)
from vernier.phys_head import (
    phys_mean_cond,
    predict_phys_head,
)
from vernier.prior_spec import (
    PRIOR_DIURNAL_META_KEYS,
    compute_prior_residual,
    compute_prior_shift,
    prior_physics_inputs,
    thermo_prior_fields,
)
from vernier.sample import (
    euler_sample,
    regress_predict,
)


def _prepend_viz_mean(members: list[torch.Tensor]) -> list[torch.Tensor]:
    """Average actual fields before rendering diagnostics, never average rendered images."""
    mean = torch.zeros_like(members[0], dtype=torch.float32)
    for member in members:
        mean.add_(member.float(), alpha=1.0 / len(members))
    return [mean, *members]


def _ensemble_viz_label(index: int, num_members: int) -> str:
    return f"ensemble mean ({num_members} members)" if index == 0 else f"ensemble member {index}/{num_members}"


# Rendered members per viz sample/frame: the ensemble mean (index 0) plus at most this many members, so a
# 64-member rescore logs 9 images, not 65. The mean and the mean figure's stdev row always use ALL K members.
VIZ_MAX_MEMBERS = 8


def _viz_draw_count(total: int) -> int:
    """How many images of a ``[mean, member 1..K]`` list to draw (a single deterministic image stays 1)."""
    return total if total <= 1 else min(total, 1 + VIZ_MAX_MEMBERS)


def _viz_color_scales(member_fields: list[dict], *, terrain, var_names: list[str]):
    """Shared limits over the displayed mean, capped members and their reference panels."""
    from vernier.phys_viz import phys_sample_color_scales

    fields = {
        (index, label): entry
        for index, frame in enumerate(member_fields[: _viz_draw_count(len(member_fields))])
        for label, entry in frame.items()
    }
    return phys_sample_color_scales(fields=fields, terrain=terrain, var_names=var_names)


def _viz_member_stdev(members: list) -> torch.Tensor | None:
    """Per-pixel sample std (ddof=1) across ALL K physical member fields; None below two members."""
    if len(members) < 2:
        return None
    return torch.stack([torch.as_tensor(m).float() for m in members]).std(dim=0)


def _phys_head_member_views(out: dict) -> list[dict]:
    """Expose deterministic-shaped views of a physics-head ensemble output.

    The established physics visualization consumes ``(B,...)`` tensors. FGN
    adds a leading member axis: prepend its mean, then slice member-dependent fields while
    retaining the shared mean/background/diagnostics by reference.
    """
    final_z = out["final_z"]
    if final_z.ndim != 6:
        return [out]
    mean_view = dict(out)
    for key in ("final_z", "delta_z", "delta"):
        value = out.get(key)
        if isinstance(value, torch.Tensor) and value.ndim == 6:
            mean_view[key] = value.float().mean(dim=0)
    mean_view["u_final"] = tuple(value.float().mean(dim=0) for value in out["u_final"])
    views: list[dict] = [mean_view]
    for member in range(int(final_z.shape[0])):
        view = dict(out)
        for key in ("final_z", "delta_z", "delta"):
            value = out.get(key)
            if isinstance(value, torch.Tensor) and value.ndim == 6:
                view[key] = value[member]
        view["u_final"] = tuple(value[member] for value in out["u_final"])
        views.append(view)
    return views


def _fixed_eval_viz_sample(eval_dataset, index: int) -> tuple[dict, dict, dict] | None:
    """Read a global evaluation draw once, keeping both raw panels and model inputs (``None`` for a dropped draw).
    The loader's rank shard is deliberately irrelevant: rank 0 renders the first accepted GLOBAL indices."""
    return eval_dataset.viz_sample(index)


@torch.no_grad()
def render_val_samples(
    raw_model,
    eval_loader,
    device,
    *,
    n: int,
    nfe: int,
    var_names: list[str],
    viz_frames: list[int],
    seed: int = 4321,
    viz_from_eval_set: bool = False,
    target_mode: str = "absolute",
    residual_mode: str = "nearest",
    residual_stats_name: str = "stations_residual",
    target_abs_stats_name: str = "stations",
    bg_stream: str = "hrrr",
    bg_stats_name: str = "hrrr_an",
    de_residualize: bool = True,
    station_px: int = 3,
    rapsd: bool = False,
    regression: bool = False,
    prior_spec: dict | None = None,
    ph_spec: dict | None = None,
    struct_bands: list | None = None,
    struct_res_m: float = 100.0,
    ensemble_members: int = 1,
    wind_frame: str = "grid",
    embed_label: str = "AEF",
) -> list[tuple[str, Any]]:
    """Draw ``n`` raw eval samples, Euler-generate the field for each, and render
    comparison figures (HRRR / station GT / AEF / **generated** row) by reusing
    ``vernier.data.utils._render_sample``. Returns ``[(wandb_key, Figure), ...]``
    (caller logs + closes). Rank-0 only; skips gracefully if cartopy is missing.

    For FM, ``ensemble_members`` independent x0 seeds are integrated in one batched
    sampler call. FGN regression generates the same number of low-rank members in
    one model call. Both return each frame under one repeated W&B key, which the
    validator logs as a media list: index 0 is the ensemble mean, then indices
    1..min(K, 8) select representative individual members. The mean and stdev use
    all K members. Deterministic regressors retain one image.

    By default these are fresh illustrative draws. ``viz_from_eval_set`` instead
    renders the first ``n`` accepted global fixed-val indices, using the same
    transformed inputs and index/member noise as the sampled metrics.
    ``struct_bands`` / ``struct_res_m`` remain accepted for older callers; sample
    figures no longer compute or draw per-sample structure curves.

    The figure is always rendered in **physical** units (K, m/s) — de-normalization
    is viz-only (metrics stay normalized). HRRR / generated / station-GT are
    de-normalized, and — for ``target_mode='residual'`` with ``de_residualize`` —
    the generated and station fields have the HRRR baseline added back, so all three
    rows are the same absolute field and directly comparable (the "Station" row is
    the real obs, not the residual). HRRR / station / generated share a per-variable
    color range = [min(stn,hrrr) − 10%, max(stn,hrrr) + 10%].

    Stream handling is registry-driven (the FMSampleStream's cond/target keys), so
    extra sources compose in: a TERRAIN child renders as an elevation panel in the
    static bottom row (next to AEF, or in its position when AEF is absent), and a
    second noise stream (multi-target, e.g. ``xt_terrain``) is sampled jointly and
    rendered as an extra generated-row column with the truth underneath."""
    try:
        import cartopy  # noqa: F401
    except Exception as e:  # pragma: no cover — viz is optional
        import warnings

        warnings.warn(f"render_val_samples: cartopy unavailable ({e}); skipping sample viz")
        return []
    import numpy as np

    from vernier.data.fm_loader import _meta_scalar, fit_shape
    from vernier.data.transforms import (
        _mean_std,
        _upsample_hw,
        denormalize,
        denormalize_subset,
        elevation_to_normals,
        normalize_like,
        residual_to_absolute,
    )
    from vernier.data.utils import _descent_to_geoslice, _render_sample, centered_extent, viz_footprint_m

    resid_like = target_mode in ("residual", "mean_residual")
    # Frozen-μ flavor (mu_spec): the per-sample μ field (physical, cpu) — the display
    # de-residualization background; rebound per sample in the loop below.
    _mu1: dict[str, torch.Tensor | None] = {"abs": None}

    def _to_phys(t: torch.Tensor, hrrr_n: torch.Tensor) -> torch.Tensor:
        """A (C,T,H,W) model tensor → physical absolute field for display."""
        if resid_like and de_residualize:
            return residual_to_absolute(
                t,
                hrrr_n,
                mode=residual_mode,
                variables=var_names,
                dim=0,
                resid_name=residual_stats_name,
                hrrr_name=bg_stats_name,
            )
        name = residual_stats_name if resid_like else target_abs_stats_name
        return denormalize(t, name, var_names, dim=0)

    # Keep the full fixed dataset, independently of the loader's rank partition.
    eval_dataset = eval_loader.dataset
    # Figures show the evaluation set's own first accepted draws (there is no sampler for fresh ones).
    viz_from_eval_set = hasattr(eval_dataset, "viz_sample")
    if viz_from_eval_set:
        seed = int(eval_dataset.seed)
    stream = eval_dataset
    stream = getattr(stream, "builder", stream)  # MaterializedSampleDataset -> FMSampleStream
    if not viz_from_eval_set or not all(
        hasattr(stream, a) for a in ("dataset", "half_width_m", "stream_thw", "target_keys")
    ):
        import warnings

        warnings.warn("render_val_samples: eval_loader is not an FMSampleStream loader; skipping sample viz")
        return []
    raw_model.eval()
    ds = stream.dataset
    # This comparison figure is station-shaped (HRRR / station-GT / AEF / generated rows
    # via _render_sample, with a `stations_x` target). Gridded-only tasks (e.g.
    # forecast→analysis) have no `stations_x` — render those with the dedicated gridded
    # path (forecast | analysis-truth | generated | Δ) instead.
    if not any(hasattr(c, "dense_keys") for c in ds.datasets.values()):
        raise ValueError("sample figures need a station target")
    noise = [st for _, st in stream.target_keys]
    primary = noise[0]
    xt_size = list(raw_model.input_configs[primary].size)  # [C, T, H, W]
    # The terrain-style extra panel: the second noise stream's child (multi-target,
    # truth + generated) or a "terrain" conditioning child (truth only).
    extra_pair = next(((k, st) for k, st in stream.target_keys[1:]), None)
    if extra_pair is None:
        extra_pair = next(((k, st) for k, st in stream.cond_keys if k == "terrain"), None)

    def _denorm_extra(t: torch.Tensor, key: str) -> torch.Tensor:
        """Physical units for the extra child's tensor (normalize_vars-aware)."""
        child = next(c for c in ds.datasets.values() if key in getattr(c, "data_vars", {}))
        return denormalize_subset(t, child.name, list(child.data_vars[key]), child.normalize_vars)

    # Frames to render per sample: explicit indices, negatives count from the end
    # (e.g. [0, 1, -1] = first, second, last). Resolved to absolute frame ids here so
    # both the figures and their W&B keys reference the real frame number.
    frames = [int(f) % xt_size[1] for f in viz_frames]
    rng = np.random.default_rng(seed)
    # Dedicated generator for the viz x0 noise so it never consumes the global
    # (training) torch RNG — otherwise rank-0's noise sequence would drift after
    # each viz pass, breaking resume parity with a never-preempted run.
    g_viz = torch.Generator(device=device).manual_seed(seed)
    out: list[tuple[str, Any]] = []
    # one row per drawn panel (station, lat/lon, times): returned once as the val/samples_meta table so the
    # coordinates of val/samples/<i> can be read back (vernier.valcmp prints them under each block)
    meta_rows: list[list[Any]] = []
    requested_viz_members = max(1, int(ensemble_members))
    is_fgn = model_ensemble_enabled(raw_model)
    # Ordinary FM gets one independent x0 per member, packed on the batch axis.
    # FGN regression instead receives K fixed low-rank latents per sample.
    fm_viz_members = requested_viz_members if not regression else 1
    fgn_viz_members = requested_viz_members if is_fgn else 1
    # FORECAST viz coverage: with a lead-carrying sampler, spread the n
    # samples across the lead buckets — accept draws whose lead sits at ~mid-bucket, one
    # bucket slot at a time, keyed val/samples/<i>/<Lxx-yy> (else the legacy <i>_tNN keys).
    bucket_quota: dict[int, int] = {}
    drawn, attempts = 0, 0
    max_attempts = len(eval_dataset) if viz_from_eval_set else n * (50)
    while drawn < n and attempts < max_attempts:
        attempts += 1
        sample_index = attempts - 1
        fixed_batch: dict[str, torch.Tensor] | None = None
        fixed_targets: dict[str, torch.Tensor] | None = None
        if viz_from_eval_set:
            fixed = _fixed_eval_viz_sample(eval_dataset, sample_index)
            if fixed is None:
                continue  # same rejected draw as the fixed evaluation loader
            trace, s, mapped = fixed
            fixed_batch = {k: v.unsqueeze(0).to(device) for k, v in mapped.items()}
        q = _descent_to_geoslice(trace, stream.half_width_m)
        from vernier.data.fm_loader import read_with_retry

        if not viz_from_eval_set:
            try:
                s = read_with_retry(ds, q)
            except IndexError:
                continue
            if stream.need_time and s["meta"]["hour"].numel() == 0:  # temporal gap → skip
                continue
        # THE cut: every raw window-length tensor that is not a conditioning input (stations, aux,
        # an_ref, …) becomes the product's frames (forecast_corrector.target_hours at ref_frame) here,
        # once — nothing below re-cuts, so a figure cannot meet a window-length tensor.
        s = stream.cut_to_product(s)
        # Skip station-less patches: the forecast sampler's (station, valid-time) draws are
        # INDEPENDENT (no station-hour feasibility), so a patch can carry zero reporting
        # stations at the drawn hour — nothing to compare against in the figure.
        _msk = s.get("stations_mask")
        if not viz_from_eval_set and _msk is not None and not bool(_msk.any()):
            continue
        cond: dict[str, torch.Tensor] = {}
        for k, st in stream.cond_keys:
            channels = getattr(stream, "stream_channels", {}).get(st)
            raw = s[k][channels] if channels is not None else s[k][: stream.stream_c[st]]
            if st in getattr(stream, "upsample_streams", frozenset()):
                # upsample_hrrr: lift the coarse cropped field to the fine model grid via the
                # run's interpolation — MUST mirror FMSampleStream._map_sample, else the viz (and
                # the generation it feeds) sees a zero-padded coarse block, not the upsampled field.
                from vernier.data.transforms import _upsample_hw

                _t, th, tw = stream.stream_thw[st]
                raw = _upsample_hw(raw, (int(th), int(tw)), stream.upsample_mode)
            c = fit_shape(raw, stream.stream_thw[st], stream.ref_frame)
            c = torch.nan_to_num(c, nan=0.0)
            cond[st] = c.unsqueeze(0).to(device)
        # per-frame keys (hour_frames/doy_frames) are (T,) → (1, T); scalars → (1,)
        metadata = {
            mk: (lambda v: v.view(1, -1) if v.ndim else v.view(1))(
                _meta_scalar(s["meta"], mk, stream.ref_frame, getattr(stream, "lead_frame", "start"))
            ).to(device)
            for mk in stream.meta_keys
        }
        if fixed_batch is not None:
            # Use the loader's exact mapping, including fp16 conditioning and all
            # metadata keys; raw tensors above remain available for panel rendering.
            fixed_targets, _, metadata, cond = split_batch(fixed_batch, raw_model)
        # mean_residual: per-sample frozen-μ forward → display background + the
        # injected `mu` conditioning stream (the loader never ships it).
        _mu1["abs"] = None
        member_noise = (
            [_indexed_noise(fixed_targets, [sample_index], seed, device, member=m) for m in range(fm_viz_members)]
            if fixed_targets is not None
            else [
                {st: torch.randn(1, *raw_model.input_configs[st].size, device=device, generator=g_viz) for st in noise}
                for _ in range(fm_viz_members)
            ]
        )
        x0s = {st: torch.cat([member[st] for member in member_noise], dim=0) for st in noise}
        # The physics prior's OWN batch, built from the RAW trace's children (rough/thermo/
        # coastal/landcover + diurnal meta) — fine children fit to the model grid, coarse
        # ship native (the physics lifts them). Shared by the as-mean add-back, the
        # phys-prior viz panel below AND the physics head's prediction (hence built BEFORE
        # the forward); None (and everything gated off) when no prior.
        prior_batch: dict[str, torch.Tensor] | None = None
        if prior_spec is not None:
            prior_batch = {}
            # every child key build_prior_spec may register — a missing one reaches
            # compute_wind_prior as None and raises there (cloud_key under
            # alpha_source=cloud / mo_psi), outside this block's best-effort guard.
            # terrain_key is "terrain" exactly when terrain is a prior-only child
            # (phys_head.terrain_stream=false); prior_physics_inputs then reads batch["terrain"].
            for _pk in (
                "terrain_key",
                "rough_key",
                "thermo_key",
                "cloud_key",
                "coastal_key",
                "landcover_key",
                "upper_key",
                "wn_key",
            ):
                _k = prior_spec.get(_pk)
                if _k and _k in s:
                    _rw = torch.nan_to_num(s[_k].float(), nan=0.0)
                    if _rw.shape[-2] >= xt_size[2] and _rw.shape[-1] >= xt_size[3]:
                        _rw = fit_shape(_rw, (xt_size[1], xt_size[2], xt_size[3]), stream.ref_frame)
                    prior_batch[_k] = _rw.unsqueeze(0).to(device)
            if "an_ref" in s:
                # analysis reference for the "Analysis physics" panel (+ any an-referenced
                # loss telemetry): coarse child (product frames — cut_to_product), mask from the
                # raw read's own finiteness when the dataset ships no explicit mask
                _anr = s["an_ref"].float()
                _anm = s.get("an_ref_mask")
                prior_batch["an_ref"] = torch.nan_to_num(_anr, nan=0.0).unsqueeze(0).to(device)
                prior_batch["an_ref_mask"] = (
                    _anm.unsqueeze(0).to(device) if _anm is not None else torch.isfinite(_anr).unsqueeze(0).to(device)
                )
            for _hk in (k for k in s if isinstance(k, str) and k.endswith(("_halo", "_fine"))):
                # registered halo patches (prior.halo_inputs lifts the dtemp conditioners from them) and, under
                # hrrr_lift: single_step, the `_fine` fields it reads instead; NaN cells at the plane mean like
                # FMSampleStream._map_sample ships them
                _hp = s[_hk].float()
                if _hk == prior_spec.get("terrain_halo_key"):  # NaN -> 0 like the core terrain stream
                    prior_batch[_hk] = torch.nan_to_num(_hp, nan=0.0).unsqueeze(0).to(device)
                    continue
                _fin = torch.isfinite(_hp)
                _pm = torch.where(_fin, _hp, 0.0).sum((-2, -1), keepdim=True) / _fin.sum((-2, -1), keepdim=True).clamp(
                    min=1
                )
                prior_batch[_hk] = torch.where(_fin, _hp, _pm.expand_as(_hp)).unsqueeze(0).to(device)
            if isinstance(s.get("bg_lift"), torch.Tensor) and getattr(stream, "primary_thw", None) is not None:
                # hrrr_registered: the prior's backgrounds read the exact residual baseline
                # (prior_physics_inputs raises without it) — shipped like FMSampleStream._map_sample.
                prior_batch["bg_lift"] = (
                    fit_shape(s["bg_lift"].float(), stream.primary_thw, stream.ref_frame).unsqueeze(0).to(device)
                )
            # Diurnal term reads lat/lon/doy/hour off the batch — in raw geoslice
            # samples they live under s["meta"] (hour/doy may be per-frame (T,)
            # arrays), so go through _meta_scalar like the metadata dict above
            # (shape (1,) — the core views to (B,1,1,1)).
            for _mk in PRIOR_DIURNAL_META_KEYS:
                if _mk in s["meta"]:
                    prior_batch[_mk] = torch.tensor(
                        [_meta_scalar(s["meta"], _mk, stream.ref_frame, getattr(stream, "lead_frame", "start"))],
                        dtype=torch.float32,
                        device=device,
                    )
            if fixed_batch is not None:
                # Physics receives exactly the same extras, halo/fine fields and
                # metadata as eval_sample_metrics, including their loader dtypes.
                prior_batch = fixed_batch
        _harvest: list[torch.Tensor] = []
        ph_out = None
        pm_render = None
        if ph_spec is not None and ph_spec.get("objective") == "fm":
            # FM physics_mean: inject the mean stream, then take the GENERIC euler path
            # below. ph_out stays None so the figure uses the collapsed no-head
            # phys-style layout (the Analysis-physics cell comes from the prior panel).
            assert prior_batch is not None, "physics_mean rendering needs the prior conditioning children"
            with torch.no_grad():
                pm_render = phys_mean_cond(ph_spec, prior_batch, cond)
        if ph_spec is not None and ph_spec.get("objective") != "fm":
            # PHYSICS MEAN (regression): the SAME predictor training and validation use —
            # called directly (not via phys_head_sampler) because the figure also wants
            # the construction proposal and the solver diagnostics out of its full output.
            assert prior_batch is not None, "phys_head rendering needs the prior conditioning children"
            with torch.no_grad():
                ph_out = predict_phys_head(
                    raw_model,
                    x0s,
                    metadata,
                    cond,
                    prior_batch,
                    ph_spec,
                    num_members=fgn_viz_members,
                    z=_indexed_fgn_latents([sample_index], seed, raw_model.fgn_rank, fgn_viz_members, device)
                    if model_noise_enabled(raw_model)
                    else None,
                    dropout_context=evaluation_dropout_context(
                        raw_model, [sample_index], seed, fgn_viz_members, device
                    ),
                )
            # Base head: (B,C,T,H,W); FGN: (K,B,C,T,H,W). Common
            # pre-render plumbing only needs member 0; the figure block below
            # expands every member without recomputing the shared physics mean.
            final_z = ph_out["final_z"]
            gen = (final_z[0, 0] if final_z.ndim == 6 else final_z[0]).to(x0s[primary].dtype)
            gens = {k: v[0] if v.ndim == 6 else v for k, v in ph_out.get("finals", {primary: final_z}).items()}
        else:
            _sample = regress_predict if regression else euler_sample
            if fm_viz_members > 1:
                cond_b = {k: v.repeat(fm_viz_members, *([1] * (v.ndim - 1))) for k, v in cond.items()}
                metadata_b = {
                    k: v.repeat(fm_viz_members, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
                    for k, v in metadata.items()
                }
            else:
                cond_b, metadata_b = cond, metadata
            gens = cast(
                "dict[str, torch.Tensor]",
                _sample(
                    raw_model,
                    x0s,
                    metadata=metadata_b,
                    cond_streams=cond_b,
                    nfe=nfe,
                    progress=False,
                    clean_out=_harvest,
                ),
            )
            gen_z_members = list(gens[primary])
            gen = gen_z_members[0]
        if ph_out is not None:
            gen_z_members = (
                [final_z[member, 0] for member in range(int(final_z.shape[0]))] if final_z.ndim == 6 else [final_z[0]]
            )
        if prior_spec is not None and prior_spec.get("as_mean") and prior_batch is not None:
            # prior-as-mean: the model's output is obs − PRIOR; add the prior back so the
            # figure (and its RAPSD row) shows the TRUE field instead of the
            # correction-on-interp alone. FM physics_mean adds back the SAME mean it
            # injected/trained around (no second solve).
            _rp1 = (
                pm_render["mean_z"] * prior_spec["as_mean_chan"]
                if pm_render is not None
                else compute_prior_shift(prior_spec, prior_batch, cond)
            )
            gen_z_members = [member + _rp1[0].to(member.dtype) for member in gen_z_members]
            gen = gen_z_members[0]
        primary_channels = getattr(stream, "stream_channels", {}).get(primary)
        if primary_channels is not None:
            s = dict(s)
            for key in ("stations_x", "stations_mask"):
                if key in s and s[key].shape[0] > 1:
                    s[key] = s[key][primary_channels]
        # De-residualize / de-normalize to physical absolute for display. Use the
        # fit_shaped (model-T) HRRR so frame counts match the generated field, then
        # show everything (HRRR / station obs / generated) in the same absolute space.
        # (C, T, h, w) normalized background, ALL mean vars. A multi-hour coarse window is cut to the
        # product's frames at the reference frame: every field derived from it below (de-residualized
        # members, the HRRR row, the physics panels) is single-frame like the product.
        from vernier.data.fm_loader import select_frames as _sel_frames

        hrrr_n_full = _sel_frames(cond[bg_stream][0].float().cpu(), int(xt_size[1]), stream.ref_frame)
        hrrr_n = hrrr_n_full  # FM channels (uv: winds)
        hrrr_n_raw = hrrr_n  # raw forecast — the HRRR input row + sims-panel de-resid
        # Exact residual baseline (hrrr_registered, or a legacy run rescored with val.exact_bg): the
        # residual target was formed against `bg_lift`, so the figure adds back that field (normalized
        # on the target grid; the upsample inside residual_to_absolute is then the identity), not a
        # re-lift of the cropped stream — the validator's own choice (eval_sample_metrics _exact_cell).
        bg_n_exact = None
        if (
            target_mode == "residual"
            and de_residualize
            and isinstance(s.get("bg_lift"), torch.Tensor)
            and getattr(stream, "primary_thw", None) is not None
        ):
            bg_n_exact = normalize_like(
                fit_shape(s["bg_lift"].float(), stream.primary_thw, stream.ref_frame)[: len(var_names)],
                bg_stats_name,
                list(var_names),
                dim=0,
            )
        hrrr_n_resid = hrrr_n if bg_n_exact is None else bg_n_exact
        if _mu1["abs"] is not None:
            # Frozen-μ flavor: display the real obs at station cells and μ elsewhere —
            # the exact analogue of the residual display (obs at stations / HRRR
            # elsewhere). Obs ship z-scored by the const scales (scale-only) — denorm.
            _mu_thw = tuple(int(x) for x in _mu1["abs"].shape[-3:])
            obs_p = fit_shape(
                denormalize(s["stations_x"].float(), residual_stats_name, var_names, dim=0), _mu_thw, stream.ref_frame
            )
            _mv = s.get("stations_mask")
            if _mv is not None:
                station_phys = torch.where(fit_shape(_mv, _mu_thw, stream.ref_frame).bool(), obs_p, _mu1["abs"])
            else:
                station_phys = obs_p
        else:
            station_phys = _to_phys(s["stations_x"].float(), hrrr_n_resid)
        gen_phys_members = [
            _to_phys(member.float().cpu(), hrrr_n_resid) for member in gen_z_members
        ]  # composed products: de-resid vs μ̃
        gen_phys = gen_phys_members[0]
        hrrr_phys = denormalize(hrrr_n_raw, bg_stats_name, var_names, dim=0)  # RAW forecast (row 1)
        background_phys = _upsample_hw(
            hrrr_phys, (int(station_phys.shape[-2]), int(station_phys.shape[-1])), residual_mode
        )
        # Joint runs: the deterministic product U(μ) on the station grid — its own
        # figure row (+ quiver + green RAPSD curve) between stations and generated.
        mean_viz = None
        if _mu1["abs"] is not None:
            # Frozen-μ flavor: the mu_ckpt regressor's μ fills the
            # SAME Mean μ figure row (+ quiver + green RAPSD curve) as the joint head.
            mean_viz = _mu1["abs"].float()
        s_viz = {**s, "lr": hrrr_phys, "stations_x": station_phys}  # every raw tensor is product-length
        # The figure describes the product's frame(s): a multi-hour window's timestamps are cut to the
        # reference frame like the fields above (legacy single-frame runs pass through unchanged).
        _viz_tsw = trace["ts_window"]
        if stream.ref_frame is not None and len(_viz_tsw) > int(xt_size[1]):
            from vernier.data.forecast_window import reference_frame as _ref_frame

            _ri = _ref_frame(stream.ref_frame, len(_viz_tsw))
            _viz_tsw = _viz_tsw[max(_ri - int(xt_size[1]) + 1, 0) : _ri + 1]
        terrain = None
        gen_terrain_members: list[torch.Tensor | None] = [None] * len(gen_phys_members)
        if extra_pair is not None:
            k, st = extra_pair
            terrain = _denorm_extra(
                torch.nan_to_num(fit_shape(s[k], stream.stream_thw[st], stream.ref_frame), nan=0.0), k
            )
            if st in gens:  # multi-target: the jointly-sampled terrain
                child = next(c for c in ds.datasets.values() if k in getattr(c, "data_vars", {}))
                tvars = list(child.data_vars[k])
                for member_idx, member in enumerate(gens[st]):
                    g = member.float().cpu()
                    if g.shape[0] == 1 and len(tvars) >= 4 and any(v.endswith("_earth") for v in tvars[1:4]):
                        # Earth-frame normals: elevation_to_normals decodes GRID-axis normals, so show the
                        # generated elevation only (normal channels NaN) rather than mislabelled normals.
                        nan3 = torch.full((3, *g.shape[1:]), float("nan"))
                        gen_terrain_members[member_idx] = torch.cat(
                            [denormalize(g, child.name, [tvars[0]], dim=0), nan3], dim=0
                        )
                    elif g.shape[0] == 1 and len(tvars) >= 4:
                        # Single-noise-channel terrain: the model generates elevation
                        # only — decode the normals from it (same operator as the
                        # consistency loss) and denormalize elevation for display.
                        std = float(_mean_std(child.name, [tvars[0]], getattr(child, "stats_path", None))[1][0])
                        nm = elevation_to_normals(g, std=std, grid_res_m=float(child.grid_res_m))
                        gen_terrain_members[member_idx] = torch.cat(
                            [denormalize(g, child.name, [tvars[0]], dim=0), nm], dim=0
                        )
                    else:
                        gen_terrain_members[member_idx] = _denorm_extra(g, k)
        # Display index 0 is the physical ensemble mean, then the K untouched
        # samples. This is visualization-only: sampling and scalar metrics keep K.
        if is_fgn or not regression:
            gen_phys_members = _prepend_viz_mean(gen_phys_members)
            generated_terrain = [member for member in gen_terrain_members if member is not None]
            mean_terrain = _prepend_viz_mean(generated_terrain)[0] if generated_terrain else None
            gen_terrain_members = [mean_terrain, *gen_terrain_members]
        # Reference dense wind field shown next to the generated output: the
        # `supervise` sims child (dense target) OR, failing that, a `wn` child
        # (WindNinja used as a conditioner or a divergence reference — NOT a
        # supervision target). Both are residualized-vs-HRRR + normalized the same
        # way, so de-residualization is identical; the `wn` fallback makes this
        # panel appear in the wn_terrain runs too. De-residualize to PHYSICAL m/s
        # so the panel shares the HRRR/generated wind scale.
        sims_phys = sims_viz_vars = None
        # (skip the joint-mean analysis supervise child — it is the mean head's 3 km
        # target, not a dense sims reference)
        ref_child = next(
            (
                c
                for c in ds.datasets.values()
                if getattr(c, "supervise", False) and "analysis_sup" not in getattr(c, "data_vars", {})
            ),
            None,
        )
        if ref_child is None:
            ref_child = ds.datasets.get("wn")

        def _child_phys(child):
            """De-residualize one dense reference child (the supervise sims / ECOSTRESS child,
            or the viz-only wn child) to physical units on the model grid -> (field, vars);
            field is None when this sample cannot render it."""
            sk = next(iter(child.data_vars))
            ref_vars = list(child.data_vars[sk])
            # A `missing_ok` (temporally sparse) supervise child can ship fewer frames than the
            # background, and the residual branch would then raise in residual_to_absolute —
            # on rank 0 only, which deadlocks the other ranks at the next val collective. So
            # render only when frame-compatible; normalize: false children skip the add.
            _ref_t = s[sk].float() if sk in s else None
            _resid_branch = bool(resid_like and de_residualize and getattr(child, "normalize", True))
            _frames_ok = _ref_t is not None and (
                not _resid_branch or int(_ref_t.shape[-3]) == int(hrrr_n_raw.shape[-3])
            )
            if getattr(child, "physical_target", False):
                # Physical-units supervision child (ECOSTRESS LST guiding t2m): its var is
                # not a prediction variable, and it ships unnormalized — render as-is.
                return (s[sk].float() if sk in s else None), ref_vars
            if not (sk in s and all(v in var_names for v in ref_vars) and _frames_ok):
                return None, None
            widx = [var_names.index(v) for v in ref_vars]
            sims_t = s[sk].float()
            if not getattr(child, "normalize", True):
                # Physical-shipping sims children (normalize: false — the frozen-μ
                # windninja_phys child): NaN off-coverage cells render as gaps.
                return sims_t, ref_vars
            if resid_like and de_residualize:
                return residual_to_absolute(
                    sims_t,
                    hrrr_n_raw[widx],  # sims ship residualized vs the RAW forecast (not μ̃)
                    mode=residual_mode,
                    variables=ref_vars,
                    dim=0,
                    resid_name=str(child.name),  # the child's OWN stats path (not the station residual)
                    hrrr_name=bg_stats_name,
                ), ref_vars
            sims_sn = str(child.name) if resid_like else target_abs_stats_name
            return denormalize(sims_t, sims_sn, ref_vars, dim=0), ref_vars

        if ref_child is not None:
            sims_phys, sims_viz_vars = _child_phys(ref_child)
        # WindNinja beside a different reference child (e.g. the ECOSTRESS supervise child in
        # the ref slot): de-residualize the viz-only wn child on its own so both render.
        wn_phys = wn_vars = None
        _wn_child = ds.datasets.get("wn")
        if _wn_child is not None and _wn_child is not ref_child:
            wn_phys, wn_vars = _child_phys(_wn_child)
        # Physics-prior dense field, rendered like the WN/sims panel for direct side-by-side
        # comparison: the CALIBRATED prior residual (apply_gain=False — the interp+physics
        # PHYSICAL prediction, exactly the val/<var>/prior/skill baseline, NOT the
        # matching-loss over-drive) de-residualized to PHYSICAL m/s on the model grid, so it
        # shares the HRRR/WN/generated wind scale. Wind channels (u10/v10) only — the space
        # WindNinja lives in. Gated on the prior being active AND a residual recipe (the only
        # mode build_prior_spec permits); recipes without a prior are unaffected (prior_batch
        # is None → no panel). Best-effort: a failure warns and drops the panel, never the figure.
        prior_phys = prior_viz_vars = None
        if pm_render is not None and pm_render["mean_z"].shape[1] == len(var_names) and resid_like and de_residualize:
            # Show the exact mean used for conditioning and final-field add-back,
            # including the registered thermo baseline. Re-solving wind / adding
            # thermo shifts to a coarse re-lift can display a different mean.
            prior_phys = _to_phys(pm_render["mean_z"][0].float().cpu(), hrrr_n_resid)
            prior_viz_vars = list(var_names)
        elif (
            prior_spec is not None
            and prior_batch is not None
            and resid_like
            and de_residualize
            and {"u10", "v10"} <= set(var_names)
        ):
            try:
                # the prior's residual is against bg_lift only when the prior itself read it (exact_bg)
                _bg_prior = bg_n_exact if (bg_n_exact is not None and prior_spec.get("exact_bg")) else hrrr_n_raw
                _pres = compute_prior_residual(prior_spec, prior_batch, cond, apply_gain=False)[0].float().cpu()
                _iu, _iv = prior_spec["uv_idx"]  # wind channels in the prior's pred-var order
                _vu, _vv = var_names.index("u10"), var_names.index("v10")
                _pres_uv = torch.stack([_pres[_iu], _pres[_iv]], dim=0)  # (2, T, h, w) model-z residual
                prior_phys = residual_to_absolute(
                    _pres_uv,
                    _bg_prior[[_vu, _vv]],  # the background the prior was built on (bg_lift under exact_bg)
                    mode=residual_mode,
                    variables=["u10", "v10"],
                    dim=0,
                    resid_name=residual_stats_name,  # prior wind resid uses the station-residual z-stats
                    hrrr_name=bg_stats_name,
                )
                prior_viz_vars = ["u10", "v10"]
                if len(var_names) > 2:
                    # EVERY predicted channel in var_names order, so the inline 4-var figure's
                    # physics cell covers t2m/td too. A channel's physics mean is the lifted
                    # background unless a thermo prior acts on it (the lapse prior), in
                    # which case it is background + (prior − lifted background), the same
                    # shift the head adds to its mean.
                    _full = background_phys.clone()
                    _full[[_vu, _vv]] = prior_phys
                    if prior_spec.get("thermo_prior_vars"):
                        _pin = prior_physics_inputs(prior_spec, prior_batch, cond, prior_spec["cfg"])
                        for _tv, (_tp, _tb) in thermo_prior_fields(prior_spec, prior_batch, _pin).items():
                            if _tv in var_names:
                                _full[var_names.index(_tv)] += (_tp - _tb)[0].float().cpu()
                    prior_phys = _full
                    prior_viz_vars = list(var_names)
            except Exception as _pe:  # pragma: no cover — viz is best-effort
                import warnings

                warnings.warn(f"render_val_samples: phys-prior panel failed ({_pe}); skipping")
                prior_phys = prior_viz_vars = None
        elif (
            prior_spec is not None
            and prior_batch is not None
            and resid_like
            and de_residualize
            and prior_spec.get("uv_idx") is None
            and prior_spec.get("thermo_prior_vars")
        ):
            # NO-WIND layout ([t2m, td]): the physics cell is the lifted background + the thermo prior's shift,
            # exactly the mean the head delivers (no wind solve to draw)
            try:
                _full = background_phys.clone()
                _pin = prior_physics_inputs(prior_spec, prior_batch, cond, prior_spec["cfg"])
                for _tv, (_tp, _tb) in thermo_prior_fields(prior_spec, prior_batch, _pin).items():
                    if _tv in var_names:
                        _full[var_names.index(_tv)] += (_tp - _tb)[0].float().cpu()
                prior_phys, prior_viz_vars = _full, list(var_names)
            except Exception as _pe:  # pragma: no cover — viz is best-effort
                import warnings

                warnings.warn(f"render_val_samples: phys-prior panel failed ({_pe}); skipping")
                prior_phys = prior_viz_vars = None
        if prior_phys is None and callable(getattr(raw_model, "viz_prior_phys", None)):
            # a model that reads a dense prior itself (the ConvCNP's convcnp.prior descriptor columns) hands back the
            # field of this forward, already physical (any target_mode): the same panel, the background wherever it
            # has no channel
            _mp = raw_model.viz_prior_phys()
            if _mp:
                prior_phys = background_phys.clone()
                for _tv, _f in _mp.items():
                    if _tv in var_names:
                        prior_phys[var_names.index(_tv)] = _f.to(prior_phys.dtype)
                prior_viz_vars = list(var_names)
        # One identical extent for every panel + the coastline: the post-crop
        # footprint (StreamRandomCrop) centred on the query centroid. Using the raw
        # query window magnifies the cropped data and misregisters the overlays.
        # ``fetch_centre`` is the projected centroid `_descent_to_geoslice` built `q`
        # around — snapped onto the lattice under grid_registration=lattice (center
        # crop_mode keeps the crop centred on it).
        _fc = getattr(stream, "fetch_centre", None)
        cx_m, cy_m = _fc(trace) if _fc is not None else (float(trace["coord_proj"][0]), float(trace["coord_proj"][1]))
        foot_m = viz_footprint_m(ds, target_px=int(station_phys.shape[-1]))
        view_extent = centered_extent(cx_m, cy_m, foot_m) if foot_m is not None else None
        try:
            # Collect mode holds every figure open until the validator has logged them all
            # to W&B and closed them (validate.py) — bounded by val.viz_samples × viz_frames.
            # Scoped-silence pyplot's blanket >20-open-figures warning for this deliberate
            # pattern (rc_context restores the rcParam on exit).
            import matplotlib as mpl

            header = None
            # where: the drawn station and its coordinates (lat, lon) at 2 dp — the panel header and the
            # samples_meta table both carry it
            _lat, _lon = trace.get("latitude"), trace.get("longitude")
            where = (
                f"station {trace.get('station_id', '?')}  ·  ({float(_lat):.2f}, {float(_lon):.2f})"
                if _lat is not None and _lon is not None
                else None
            )
            _meta: dict[str, Any] = {"init": None, "lead_h": None, "valid": None, "window_h": None}
            if trace.get("lead_hour") is not None and trace.get("init_time") is not None:
                # sampler traces carry pandas Timestamps — format directly (no pd import here)
                # the header names the PRODUCT's frame: for a multi-hour window that is the reference frame
                _tsw = trace["ts_window"]
                _ri = 0
                if stream.ref_frame is not None and len(_tsw) > int(xt_size[1]):
                    from vernier.data.forecast_window import reference_frame as _rf

                    _ri = _rf(stream.ref_frame, len(_tsw))
                _init, _valid = trace["init_time"], _tsw[_ri]
                header = (
                    f"init {_init:%Y-%m-%d %H:%M}Z  ·  lead +{int(trace['lead_hour']) + _ri}h  ·  valid {_valid:%Y-%m-%d %H:%M}Z"
                    + (f"  ·  window {len(_tsw)} h" if len(_tsw) > 1 else "")
                )
                _meta = {
                    "init": f"{_init:%Y-%m-%d %H:%M}Z",
                    "lead_h": int(trace["lead_hour"]) + _ri,
                    "valid": f"{_valid:%Y-%m-%d %H:%M}Z",
                    "window_h": len(_tsw),
                }
            header = "  ·  ".join(b for b in (where, header) if b) or None
            if viz_from_eval_set:
                header = f"fixed eval index {sample_index}" + (f"  ·  {header}" if header else "")
            meta_rows.append(
                [
                    drawn,
                    "",
                    str(trace.get("station_id", "")),
                    None if _lat is None else round(float(_lat), 4),
                    None if _lon is None else round(float(_lon), 4),
                    _meta["init"],
                    _meta["lead_h"],
                    _meta["valid"],
                    _meta["window_h"],
                ]
            )
            fig_frames = frames  # one figure per requested frame (the head branch overrides)
            with mpl.rc_context({"figure.max_open_warning": 0}):
                if ph_out is not None:
                    assert ph_spec is not None  # ph_out is only built when the head is on
                    # PHYSICS HEAD: the dedicated three-conceptual-row figure
                    # (vernier/phys_viz.py), logged under the SAME val/samples key. It
                    # replaces rather than supplements the generic grammar, which has no
                    # place for the construction proposal or the physics comparison.
                    from vernier.phys_viz import (
                        derived_sample_fields,
                        phys_sample_fields,
                        render_phys_sample,
                    )

                    _an = s_viz.get("an_ref")  # validator-only child; absent in-train (product frames)
                    # WindNinja cell + its RAPSD line: the PHYSICAL m/s field the generic
                    # sims panel path already built above (de-residualized with the wn
                    # child's own stats). Raw s_viz["wn"] is residual-z — never drawn.
                    _wn = (
                        sims_phys
                        if (
                            ref_child is not None
                            and ref_child is ds.datasets.get("wn")
                            and sims_viz_vars == ["u10", "v10"]
                        )
                        else (wn_phys if (wn_phys is not None and wn_vars == ["u10", "v10"]) else None)
                    )
                    # FGN carries (K,B,...) while the established physics figure
                    # consumes one (B,...) prediction. Slice lightweight views of
                    # the already-generated output; u_bg/diagnostics stay shared.
                    ph_views = _phys_head_member_views(ph_out)
                    _station_mask = s_viz.get("stations_mask")
                    # ECOSTRESS observation cell (SIMULATION / OBSERVATION column), drawn on the
                    # one scalar it exists for: skin_t when the recipe predicts it, else t2m (the
                    # LST-guidance recipe, labelled as the surface temperature it is). The
                    # supervise child is the figure's ref child, de-residualized above to physical
                    # K as sims_phys (sims_viz_vars == ["skin_t"]); no overpass in this sample ->
                    # an all-NaN "empty box"; no ecostress child -> no cell.
                    _obs = _obs_col = None
                    if ds.datasets.get("ecostress") is not None:
                        _obs_col = "skin_t" if "skin_t" in var_names else ("t2m" if "t2m" in var_names else None)
                    if _obs_col is not None:
                        _obs = torch.full((len(var_names), *station_phys.shape[-2:]), float("nan"))
                        if sims_phys is not None and list(sims_viz_vars or []) == ["skin_t"]:
                            _obs[var_names.index(_obs_col)] = sims_phys[0, 0].float()
                    _station_mask_frame = _station_mask[:, 0] if _station_mask is not None else None
                    _terrain_frame = terrain[:, 0] if terrain is not None else None
                    _aef = s_viz.get("surf")
                    _aef_frame = _aef[:, 0] if _aef is not None else None
                    _hrrr_an = (
                        denormalize(_an[:, 0].float(), bg_stats_name, var_names, dim=0) if _an is not None else None
                    )
                    member_fields = [
                        phys_sample_fields(
                            ph_view,
                            station_phys=station_phys[:, 0],
                            station_mask=_station_mask_frame,
                            hrrr_fc=hrrr_phys[:, 0],
                            generated_phys=gen_phys_members[member_idx][:, 0],
                            hrrr_an=_hrrr_an,
                            wn=_wn[:, 0].float() if _wn is not None else None,
                            # The solved zero-residual forecast physics — the SAME
                            # tensor as the prior panel (no extra solve).
                            forecast_physics=(prior_phys[:, 0].float() if prior_phys is not None else None),
                            analysis_physics=None,  # an-mode: the background IS the analysis
                            observation=_obs,
                            observation_label="ECOSTRESS" if _obs_col == "skin_t" else "ECOSTRESS LST",
                            observation_channels=[var_names.index(_obs_col)] if _obs_col is not None else None,
                            cond_tag=str(ph_spec.get("cond_tag", "fc")),
                        )
                        for member_idx, ph_view in enumerate(ph_views)
                    ]
                    # Share scalar/vector limits over the images actually displayed,
                    # including member extremes without letting hidden members widen the scale.
                    member_fields, viz_vars = derived_sample_fields(member_fields, var_names)
                    ensemble_color_scales = _viz_color_scales(member_fields, terrain=_terrain_frame, var_names=viz_vars)
                    # The mean figure's stdev row spans ALL K members; only VIZ_MAX_MEMBERS members are drawn.
                    _spread = (
                        _viz_member_stdev([f["Generated"][0] for f in member_fields[1:]]) if len(ph_views) > 1 else None
                    )
                    _n_draw = _viz_draw_count(len(ph_views))
                    figs: list = []
                    for member_idx, fields in enumerate(member_fields[:_n_draw]):
                        member_header = header
                        if len(ph_views) > 1:
                            member_label = _ensemble_viz_label(member_idx, len(ph_views) - 1)
                            member_header = f"{header}  ·  {member_label}" if header else member_label
                        figs.append(
                            render_phys_sample(
                                fields=fields,
                                wind_frame=wind_frame,
                                embed_label=embed_label,
                                stations=fields["Stations"][0],
                                terrain=_terrain_frame,
                                # every field the figure takes is (C, H, W): drop the frame axis
                                aef=_aef_frame,
                                var_names=viz_vars,
                                view_extent=view_extent,
                                station_px=station_px,
                                header=member_header,
                                variant=str(ph_spec["variant"]),
                                solver=str(ph_spec["head"].solver_mode),
                                color_scales=ensemble_color_scales,
                                ensemble_spread=_spread if member_idx == 0 else None,
                            )
                        )
                    # Repeating the key is deliberate: validate.py groups these
                    # figures into one list-valued W&B media field at this step.
                    fig_frames = [0] * len(figs)
                elif (
                    # wind [+ t2m/td] in either channel order (the figure indexes by name);
                    # the 5-var ECOSTRESS skin recipes keep the generic grammar's panel
                    {"u10", "v10"} <= set(var_names) <= {"u10", "v10", "t2m", "td"}
                    and gen_phys is not None
                    and gen_phys.shape[1] == 1
                ):
                    # NO-HEAD wind runs (solver-off control, plain wind regressors/FM):
                    # the SAME phys-style figure, built from the fields this run actually
                    # has — the collapsed layout drops the head-only cells (proposal,
                    # pre-solve) rather than drawing placeholders. Multi-frame or
                    # mean/mu recipes keep the generic grammar (their rows have no place
                    # here).
                    from vernier.phys_viz import (
                        INPUT,
                        OUTPUT,
                        SIM,
                        derived_sample_fields,
                        render_phys_sample,
                    )

                    _an = s_viz.get("an_ref")  # validator-only child; absent in-train (product frames)
                    _wn = (
                        sims_phys
                        if (
                            ref_child is not None
                            and ref_child is ds.datasets.get("wn")
                            and sims_viz_vars == ["u10", "v10"]
                        )
                        else (wn_phys if (wn_phys is not None and wn_vars == ["u10", "v10"]) else None)
                    )
                    # conditioner mode from the composed hrrr child (no ph_spec here)
                    _is_fc = type(ds.datasets.get("hrrr")).__name__.endswith("ForecastZarrDataset")
                    _bg_lab = "HRRR_fc" if _is_fc else "HRRR_an"
                    _phys_lab = "Forecast physics" if _is_fc else "Analysis physics"
                    _sm0 = s_viz.get("stations_mask")
                    _terrain_frame = terrain[:, 0] if terrain is not None else None
                    _aef = s_viz.get("surf")
                    _aef_frame = _aef[:, 0] if _aef is not None else None
                    common_fields: dict = {
                        _bg_lab: (hrrr_phys[:, 0], INPUT, 0),
                        "Stations": ((station_phys[:, 0], _sm0[:, 0] if _sm0 is not None else None), OUTPUT, 1),
                    }
                    if prior_phys is not None:
                        # Reuse the solved physics for the reference panel.
                        common_fields[_phys_lab] = (prior_phys[:, 0].float(), INPUT, 1)
                    if _an is not None and _is_fc:
                        common_fields["HRRR_an"] = (
                            denormalize(_an[:, 0].float(), bg_stats_name, var_names, dim=0),
                            OUTPUT,
                            0,
                        )
                    if _wn is not None:
                        common_fields["WindNinja"] = (_wn[:, 0].float(), SIM, 1)
                    member_fields = [
                        {**common_fields, "Generated": (member[:, 0], OUTPUT, 2)} for member in gen_phys_members
                    ]
                    member_fields, viz_vars = derived_sample_fields(member_fields, var_names)
                    ensemble_color_scales = _viz_color_scales(member_fields, terrain=_terrain_frame, var_names=viz_vars)
                    _spread = (
                        _viz_member_stdev([f["Generated"][0] for f in member_fields[1:]])
                        if len(member_fields) > 1
                        else None
                    )
                    _n_draw = _viz_draw_count(len(member_fields))
                    figs = []
                    for member_idx, fields in enumerate(member_fields[:_n_draw]):
                        member_header = header
                        if len(member_fields) > 1:
                            member_label = _ensemble_viz_label(member_idx, len(member_fields) - 1)
                            member_header = f"{header}  ·  {member_label}" if header else member_label
                        figs.append(
                            render_phys_sample(
                                fields=fields,
                                wind_frame=wind_frame,
                                embed_label=embed_label,
                                stations=fields["Stations"][0],
                                terrain=_terrain_frame,
                                aef=_aef_frame,
                                var_names=viz_vars,
                                view_extent=view_extent,
                                station_px=station_px,
                                header=member_header,
                                variant="no head",
                                color_scales=ensemble_color_scales,
                                ensemble_spread=_spread if member_idx == 0 else None,
                            )
                        )
                    fig_frames = [0] * len(figs)
                else:
                    figs = []
                    fig_frames = []
                    from vernier.phys_viz import derived_sample_fields

                    generic_fields, generic_vars = derived_sample_fields(
                        [{"Generated": (m, 1, 0)} for m in gen_phys_members], var_names
                    )
                    generic_members = [f["Generated"][0] for f in generic_fields]
                    _n_draw = _viz_draw_count(len(generic_members))
                    for member_idx, (member, member_terrain) in enumerate(
                        zip(generic_members[:_n_draw], gen_terrain_members[:_n_draw])
                    ):
                        member_header = header
                        if len(gen_phys_members) > 1:
                            member_label = _ensemble_viz_label(member_idx, len(gen_phys_members) - 1)
                            member_header = f"{header}  ·  {member_label}" if header else member_label
                        member_figs = _render_sample(
                            s_viz,
                            q,
                            drawn,
                            hrrr_vars=var_names,
                            station_vars=var_names,
                            aef_rgb_bands=[1, 4, 16],
                            wind_frame=wind_frame,
                            embed_label=embed_label,
                            station_hillshade=False,
                            view_extent=view_extent,
                            frames=frames,
                            generated=member,
                            generated_scale_reference=generic_members[0],
                            gen_vars=generic_vars,
                            mean=mean_viz,
                            color_pad=0.1,  # HRRR/station/generated share a per-var range = [min−10%, max+10%]
                            station_px=station_px,
                            timestamps=_viz_tsw,
                            header=member_header,
                            return_figs=True,
                            terrain=terrain,
                            gen_terrain=member_terrain,
                            sims=sims_phys,
                            sims_vars=sims_viz_vars,
                            prior=prior_phys,
                            prior_vars=prior_viz_vars,
                            rapsd=rapsd,
                        )
                        figs.extend(member_figs or [])
                        fig_frames.extend(frames)
        except Exception as e:  # pragma: no cover — render is best-effort
            import traceback
            import warnings

            # the first failure of a pass carries its traceback + the sample's tensor shapes, so a
            # shape mismatch names its site instead of hiding behind a one-line warning
            detail = ""
            if drawn == 0:
                shapes = (
                    {k: tuple(v.shape) for k, v in s_viz.items() if torch.is_tensor(v)} if "s_viz" in locals() else {}
                )
                detail = "\n" + traceback.format_exc() + f"\ns_viz shapes: {shapes}"
            warnings.warn(f"render_val_samples: render failed for sample {drawn} ({e}){detail}")
            drawn += 1
            continue
        frame_indices: dict[int, int] = {}
        for fno, fig in zip(fig_frames, figs or []):
            if is_fgn or not regression:
                index = frame_indices.get(fno, 0)
                fig._ensemble_caption = _ensemble_viz_label(index, len(gen_phys_members) - 1)
                frame_indices[fno] = index + 1
            out.append((f"val/samples/{drawn}_t{fno:02d}", fig))
        drawn += 1
    if viz_from_eval_set and drawn < n:
        print(f"[viz] fixed eval set has only {drawn} accepted samples among {attempts} global indices")
    if meta_rows:
        # the draw is identical at every val pass (fixed viz seed), so the validator logs this table ONCE per run
        import wandb

        out.append(
            (
                "val/samples_meta",
                wandb.Table(
                    columns=[
                        "sample",
                        "lead_bucket",
                        "station_id",
                        "lat",
                        "lon",
                        "init_utc",
                        "lead_h",
                        "valid_utc",
                        "window_h",
                    ],
                    data=meta_rows,
                ),
            )
        )
    raw_model.train()
    return out


def render_structure_curves(
    payload: dict[str, float],
    bands: list[tuple[float, float]],
) -> list[tuple[str, Any]]:
    """Per-variable-group structure-function figure from a finalized val ``payload``.

    Left panel: ``S(d) = ⟨|Δ|²⟩`` (physical units²) vs pair separation for gen / obs /
    HRRR / sim — the sparse-station variogram. Right panel: ``corr(Δ·, Δobs)`` vs
    separation for gen / HRRR / sim. Reads the ``val/struct/<group>/<stat>@<lo>_<hi>``
    scalars produced by :func:`finalize_structure_metrics`. Rank-0 only; returns
    ``[(wandb_key, Figure), ...]`` for the caller to log + close."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vernier.data.utils import draw_struct_curve_panels

    # Real structure groups only (keys carrying per-band S(d)); excludes aggregate-only
    # names like ``val/struct/wind/amp_ratio`` that would otherwise render empty figures.
    groups = sorted({k.split("/")[2] for k in payload if k.startswith("val/struct/") and "/s_obs@" in k})
    out: list[tuple[str, Any]] = []
    for gn in groups:
        fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(11, 4), dpi=200)
        draw_struct_curve_panels(ax_s, ax_c, payload, gn, bands)
        fig.tight_layout()
        out.append((f"val/struct/{gn}_curve", fig))
    return out
