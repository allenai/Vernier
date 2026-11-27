"""Physical scalar-derived diagnostics, without changing base-variable aggregates."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from vernier.data.derived import DERIVED_VARS, prediction_derived_variables
from vernier.metrics import (
    atrous_band_gain_sums,
    crps_fair_map,
    fineband_energy,
    masked_error_sums,
    masked_fair_energy_score_sums,
    rank_histogram_counts,
    station_structure_member_sums,
    station_structure_sums,
)

# Threshold-weighted CRPS (val.twcrps). wind_speed is a derived variable scored in m/s by derived_metric_sums;
# t2m / td are base variables scored in eval_sample_metrics, with thresholds in °C (the tensors are K: TWCRPS_OFFSETS).
TWCRPS_VARIABLES = ("wind_speed", "t2m", "td")
TWCRPS_OFFSETS = {"t2m": 273.15, "td": 273.15}
TWCRPS_SIDES = ("ge", "le")  # upper tail: weight 1{z >= t} (clamp_min); lower tail: 1{z <= t} (clamp_max)
# bins: interval weights 1{a <= z < b} between consecutive inner edges, open at both ends (clamp to [a, b]); the
# bins partition the value axis, so their twCRPS sum to the plain CRPS (a point forecast's twAE to its MAE).
TWCRPS_KEYS = (*TWCRPS_SIDES, "bins")
DEFAULT_TWCRPS_THRESHOLDS: dict[str, tuple[float, ...]] = {"wind_speed": (1.6,)}
# The K = 64 rescores' tail ladder (train_job rescore_overrides; owner 2026-11-13): wind speed at the Beaufort F2..F7
# lower edges, F7+ (>= 13.9 m/s) the last (too few stations-hours above); t2m cold / hot tails at the published edges
# of val.thermo_strat (0 °C Freeze Warning, -10, -20; 25 °C ETCCDI SU, 30, 35 °C TX35, 40). Bins (owner 2026-11-13,
# "twCRPS for the buckets", then "switch our wind speed buckets to the det buckets"): the det's strata ladders, i.e.
# wind = val_wind's _WS_EDGES (Beaufort to 10.8 m/s, then 13.4 / 17.9 m/s = 30 / 40 mph) and t2m / td = the
# val_thermo_strat edges (offline stratified eval, PR #51), each with its open-ended extreme bins.
RESCORE_TWCRPS: dict[str, Any] = {
    "wind_speed": {"ge": [1.6, 3.4, 5.5, 8.0, 10.8, 13.9], "bins": [0.5, 1.6, 3.4, 5.5, 8.0, 10.8, 13.4, 17.9]},
    "t2m": {
        "le": [0.0, -10.0, -20.0],
        "ge": [25.0, 30.0, 35.0, 40.0],
        "bins": [-20.0, -10.0, 0.0, 2.2, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0],
    },
    "td": {"bins": [-10.0, 0.0, 12.8, 15.6, 18.3, 21.1, 23.9]},
}


def twcrps_tag(threshold: float) -> str:
    """Metric-key form of a threshold, without dots: 1.6 -> '1p6', 5.5 -> '5p5', 2 -> '2', -10 -> 'm10'."""
    return f"{float(threshold):g}".replace("-", "m").replace(".", "p")


def _threshold_tuple(name: str, raw: Any) -> tuple[float, ...]:
    values = tuple(float(t) for t in ([raw] if isinstance(raw, (int, float)) else raw))
    if not values or any(not math.isfinite(t) for t in values):
        raise ValueError(f"twCRPS thresholds for {name} must be a nonempty list of finite numbers")
    if len({twcrps_tag(t) for t in values}) != len(values):
        raise ValueError(f"duplicate twCRPS thresholds for {name}: {values}")
    return values


def validate_twcrps_thresholds(value: Mapping[str, Any]) -> dict[str, Any]:
    """{name: [t, ...]} (upper tail, as before; a scalar is one threshold) or {name: {ge: [...], le: [...], bins: [...]}}
    (either tail and / or interval bins between increasing inner edges), with finite values, only for TWCRPS_VARIABLES.
    Lists come back as tuples, mappings as {key: tuple}."""
    out: dict[str, Any] = {}
    for name, raw in dict(value).items():
        if name not in TWCRPS_VARIABLES:
            raise ValueError(f"twCRPS thresholds support only {TWCRPS_VARIABLES}, got {name!r}")
        if isinstance(raw, Mapping):
            unknown = set(raw) - set(TWCRPS_KEYS)
            if unknown or not raw:
                raise ValueError(f"twCRPS thresholds for {name} take the sides {TWCRPS_KEYS}, got {sorted(raw)}")
            spec = {key: _threshold_tuple(f"{name}.{key}", raw[key]) for key in TWCRPS_KEYS if key in raw}
            if "bins" in spec and any(b <= a for a, b in zip(spec["bins"], spec["bins"][1:], strict=False)):
                raise ValueError(f"twCRPS bin edges for {name} must increase: {spec['bins']}")
            out[str(name)] = spec
        else:
            out[str(name)] = _threshold_tuple(name, raw)
    return out


def twcrps_bins(spec: Any) -> tuple[tuple[str, float, float], ...]:
    """((tag, lo, hi), ...) of the interval bins of one variable's spec, open at both ends: inner edges (e0, .., en) give
    (-inf, e0), [e0, e1), .., [en, inf), tagged bin<lo>_<hi> with 'lo' / 'hi' for the open ends (binlo_0p5, bin13p9_hi)."""
    edges = tuple(spec.get("bins", ())) if isinstance(spec, Mapping) else ()
    if not edges:
        return ()
    bounds = (-math.inf, *edges, math.inf)
    tag = lambda v, open_: open_ if math.isinf(v) else twcrps_tag(v)  # noqa: E731
    return tuple((f"bin{tag(a, 'lo')}_{tag(b, 'hi')}", a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True))


def twcrps_sides(spec: Any) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """((side, thresholds), ...) of one variable's validated spec; a plain tuple is the upper tail only."""
    if not spec:
        return ()
    if isinstance(spec, Mapping):
        return tuple((side, tuple(spec[side])) for side in TWCRPS_SIDES if spec.get(side))
    return (("ge", tuple(spec)),)


def _tw_clamp(x: torch.Tensor, side: str, threshold: float) -> torch.Tensor:
    return x.clamp_min(threshold) if side == "ge" else x.clamp_max(threshold)


@torch.no_grad()
def threshold_weighted_sums(
    add,
    name: str,
    y: torch.Tensor,
    spec: Any,
    *,
    members: torch.Tensor | None = None,
    point: torch.Tensor | None = None,
    hrrr: torch.Tensor | None = None,
    offset: float = 0.0,
) -> None:
    """Threshold-weighted scores of one variable on N station cases (``y``, ``point``, ``hrrr``: (N,); ``members``: (K, N)),
    all in the tensors' units; thresholds are in the reporting units (``offset`` converts them: °C -> K is 273.15).

    ``val_ens/<name>/twcrps_<side><t>``: fair twCRPS of the ensemble (K > 1); ``val/<name>/phys/twae_<side><t>``: the
    single forecast's (member 0 / the det) threshold-weighted absolute error, i.e. the twCRPS of a point mass;
    ``val_hrrr/<name>/phys/twae_<side><t>``: the same for HRRR on its finite cases; ``val/<name>/phys/frac_obs_<side><t>``:
    the share of cases OBSERVED beyond t (pooled count = share x cases). All cases are scored (proper weighting).
    ``bins`` adds the same keys per interval (tag ``bin<lo>_<hi>``); summed over the bins they give the plain CRPS / MAE."""
    for side, thresholds in twcrps_sides(spec):
        for threshold in thresholds:
            tag, t = f"{side}{twcrps_tag(threshold)}", float(threshold) + offset
            yc = _tw_clamp(y, side, t)
            if members is not None and members.shape[0] > 1 and y.numel():
                cp = crps_fair_map(_tw_clamp(members, side, t), yc)
                add(f"val_ens/{name}/twcrps_{tag}", cp.sum(), cp.numel())
            if point is not None:
                add(f"val/{name}/phys/twae_{tag}", (_tw_clamp(point, side, t) - yc).abs().sum(), y.numel())
                beyond = (y >= t) if side == "ge" else (y <= t)
                add(f"val/{name}/phys/frac_obs_{tag}", beyond.sum(), y.numel())
            if hrrr is not None:
                ok = torch.isfinite(hrrr)
                add(f"val_hrrr/{name}/phys/twae_{tag}", (_tw_clamp(hrrr[ok], side, t) - yc[ok]).abs().sum(), ok.sum())
    # Interval bins: clamp to [lo, hi]; the same keys with tag bin<lo>_<hi>, and frac_obs = the share observed in the bin.
    for tag, lo, hi in twcrps_bins(spec):
        a, b = lo + offset, hi + offset
        clamp = lambda z: z.clamp(min=None if math.isinf(a) else a, max=None if math.isinf(b) else b)  # noqa: E731
        yc = clamp(y)
        if members is not None and members.shape[0] > 1 and y.numel():
            cp = crps_fair_map(clamp(members), yc)
            add(f"val_ens/{name}/twcrps_{tag}", cp.sum(), cp.numel())
        if point is not None:
            add(f"val/{name}/phys/twae_{tag}", (clamp(point) - yc).abs().sum(), y.numel())
            add(f"val/{name}/phys/frac_obs_{tag}", ((y >= a) & (y < b)).sum(), y.numel())
        if hrrr is not None:
            ok = torch.isfinite(hrrr)
            add(f"val_hrrr/{name}/phys/twae_{tag}", (clamp(hrrr[ok]) - yc[ok]).abs().sum(), ok.sum())


def twcrps_thresholds_from_cfg(cfg) -> dict[str, Any]:
    """``val.twcrps``; absent (older saved configs) scores wind_speed at 1.6 m/s, ``{}`` disables."""
    from omegaconf import OmegaConf

    value = OmegaConf.select(cfg, "val.twcrps", default=None)
    if value is None:
        return dict(DEFAULT_TWCRPS_THRESHOLDS)
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return validate_twcrps_thresholds(value)


@torch.no_grad()
def derived_metric_sums(
    members: Iterable[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor | None,
    variables: list[str],
    *,
    background: torch.Tensor | None = None,
    analysis: torch.Tensor | None = None,
    analysis_mask: torch.Tensor | None = None,
    prior: torch.Tensor | None = None,
    wf_reference: bool = False,
    deterministic: bool = False,
    struct_bands=None,
    res_m: float = 100.0,
    struct_members: bool = False,
    lead_buckets: torch.Tensor | None = None,
    lead_labels: list[str] | tuple[str, ...] = (),
    twcrps_thresholds: Mapping[str, Sequence[float] | Mapping[str, Sequence[float]]] | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[str, list[float]]]:
    """Reuse validation's sum/count contract for all supported derived variables.

    Input fields are (B,C,T,H,W), absolute physical units. Member 0 follows
    val/* semantics; val_ens_mean/<name> derives from the mean source vector,
    while val_ens_mean/wind_speed_mean_members averages the member speeds.
    val_ens retains the distribution (and expectation) of member-wise scalars.
    No derived quantity is mixed into the historical pooled base-channel metrics.
    ``twcrps_thresholds`` ({name: [t, ...]} or {name: {ge: [...], le: [...]}}, physical units) adds the
    threshold-weighted CRPS ``val_ens/<name>/twcrps_<side><t>``, the member-0 / deterministic
    ``val/<name>/phys/twae_<side><t>``, HRRR's ``val_hrrr/<name>/phys/twae_<side><t>`` and the observed share
    ``val/<name>/phys/frac_obs_<side><t>`` (base variables in the spec, e.g. t2m, are scored by the caller).
    ``struct_members`` (val.struct_members, K >= 2): each member's derived field (e.g. its own speed) also gets its own
    R_all and the ensemble its variogram score, ``val_ens_member/struct/<name>/*``
    (:func:`vernier.metrics.station_structure_member_sums`).
    """
    thresholds = validate_twcrps_thresholds(twcrps_thresholds or {})
    all_out: dict[str, tuple[float, float]] = {}
    out: dict[str, tuple[float, float]] = {}
    hist: dict[str, list[float]] = {}
    valid = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool().expand_as(target)
    # Consume one reconstructed member at a time; retain only derived channels,
    # not K additional full physical u/v/temperature fields on the GPU.
    names = prediction_derived_variables(variables)
    derived_members: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    if not names:
        return out, hist
    # Keep just one sum per dependency, not K extra full physical source fields.
    # Do not station-mask these: the mean product also supplies dense spectra.
    deps = {dep for name in names for dep in DERIVED_VARS[name].deps}
    source_sums = {dep: torch.zeros_like(target[:, variables.index(dep)], dtype=torch.float32) for dep in deps}
    # The component/direction cohort (and main's ported direction fCRPS) needs only sparse non-calm stations.
    wind_indices = [variables.index(v) for v in ("u10", "v10")] if "wind_speed" in names else []
    wind_mask = None
    wind_members = []
    if wind_indices:
        from vernier.dir_crps import DIR_MIN_OBS_SPEED

        wind_target = target[:, wind_indices].float()
        wind_mask = valid[:, wind_indices].all(1) & torch.isfinite(wind_target).all(1)
        wind_mask &= torch.linalg.vector_norm(wind_target, dim=1) >= DIR_MIN_OBS_SPEED
    for member in members:
        if wind_mask is not None:
            wind_members.append(member[:, wind_indices].float().movedim(1, -1)[wind_mask])
        for dep, total in source_sums.items():
            total.add_(member[:, variables.index(dep)].float())
        for name in names:
            entry = DERIVED_VARS[name]
            assert entry.torch_fn is not None
            derived_members[name].append(
                entry.torch_fn(*[member[:, variables.index(d)].float() for d in entry.deps]).unsqueeze(1)
            )

    def add(key, num, count):
        out[key] = (float(num), float(count))

    def errors(prefix, p, y, m):
        se, ae, bias, count = masked_error_sums(p, y, m)
        for name, value in (("mse", se), ("mae", ae), ("bias", bias)):
            add(f"{prefix}/{name}", value, count)
        return se, ae, count

    def moments(prefix, p, y, m):
        p, y = p[m].double(), y[m].double()
        for name, value in (
            ("_pm1", p.sum()),
            ("_pm2", p.square().sum()),
            ("_rm1", y.sum()),
            ("_rm2", y.square().sum()),
            ("_pr", (p * y).sum()),
        ):
            add(f"{prefix}/{name}", value, y.numel())

    for name in names:
        entry = DERIVED_VARS[name]
        indices = [variables.index(d) for d in entry.deps]

        def derive(field):
            assert entry.torch_fn is not None
            return entry.torch_fn(*[field[:, i].float() for i in indices]).unsqueeze(1)

        y = derive(target)
        x = torch.stack(derived_members.pop(name))
        k_members = x.shape[0]
        m = valid[:, indices].all(1, keepdim=True) & torch.isfinite(y) & torch.isfinite(x).all(0)
        base_mask = m
        assert entry.torch_fn is not None
        mean_field = entry.torch_fn(*[source_sums[dep] / k_members for dep in entry.deps]).unsqueeze(1)
        for non_calm in (False, True) if name == "wind_speed" else (False,):
            out = {}
            # Select by OBSERVED absolute speed only, before pooling; preserve
            # dense prediction fields for station-based band/structure scores.
            m = base_mask & (y >= 1.6) if non_calm else base_mask
            # Sanitize before masked arithmetic (0 * NaN is still NaN).
            ys = torch.where(m, y, 0.0)
            xs = torch.where(m.unsqueeze(0), x, 0.0)
            p, expected = xs[0], xs.mean(0)
            mean = torch.where(m, mean_field, 0.0)
            mean_products = [(name, mean_field, mean)] if k_members > 1 else []
            if name == "wind_speed" and k_members > 1:
                # Keep the dense average for spatial diagnostics; never filter a
                # station-masked speed field. Reuse the existing member predictions.
                mean_products.append(("wind_speed_mean_members", x.mean(0), expected))
            errors(f"val/{name}", p, ys, m)
            se, ae, count = errors(f"val/{name}/phys", p, ys, m)
            if deterministic:
                # CRPS of a point prediction is exactly its absolute error.
                add(f"val/{name}/phys/crps", ae, count)
            if not non_calm:
                # Threshold-weighted forms over ALL cases (proper; selecting by the observation is not):
                # the ensemble twCRPS, the single forecast's twAE (twCRPS of a point mass) and the observed share.
                threshold_weighted_sums(add, name, y[m], thresholds.get(name), members=x[:, m], point=p[m])
                for threshold in dict(twcrps_sides(thresholds.get(name))).get("ge", ()):
                    tag = twcrps_tag(threshold)
                    if k_members > 1 and bool(m.any()):
                        # Plain CRPS on the cases OBSERVED at >= t (val_non_calm's cohort at 1.6),
                        # mirrored into val_ens/ for the main tables. A diagnostic: selecting by the
                        # outcome is improper (it rewards forecasts that never go calm).
                        windy = m & (y >= threshold)
                        if bool(windy.any()):
                            cp_obs = crps_fair_map(x[:, windy], y[windy])
                            add(f"val_ens/{name}/crps_obs_ge{tag}", cp_obs.sum(), cp_obs.numel())
            add(f"val/{name}/phys/_rmse_se", se, count)
            moments(f"val/{name}/phys", p, ys, m)
            for tag, ref, ref_mask in (
                ("hrrr", background, None),
                ("an_ref", analysis, analysis_mask),
                ("prior", prior, None),
            ):
                if ref is None:
                    continue
                r = derive(ref)
                rm = m & torch.isfinite(r)
                if ref_mask is not None:
                    rm = rm & ref_mask.bool().expand_as(target)[:, indices].all(1, keepdim=True)
                errors(f"val/{tag}/{name}", torch.where(rm, r, 0.0), torch.where(rm, y, 0.0), rm)
                if tag == "hrrr":  # public physical-unit baseline (val_hrrr/<name>/phys/*), like the base vars
                    errors(f"val_hrrr/{name}/phys", torch.where(rm, r, 0.0), torch.where(rm, y, 0.0), rm)
                    moments(f"val_hrrr/{name}/phys", r, y, rm)
                    if not non_calm:  # HRRR's twAE on its finite cases of the same all-case cohort
                        threshold_weighted_sums(add, name, y[rm], thresholds.get(name), hrrr=r[rm])
                # Baseline and prediction must use identical cases, including missing
                # analysis frames; don't divide differently masked MSEs for skill.
                sp, _, _, np_ = masked_error_sums(p, ys, rm)
                sr, _, _, nr = masked_error_sums(torch.where(rm, r, 0.0), ys, rm)
                add(f"val/{name}/_derived_pred_{tag}", sp, np_)
                add(f"val/{name}/_derived_ref_{tag}", sr, nr)
                if tag == "hrrr":
                    # Filter the dense derived scalar (e.g. speed), never a station-
                    # masked field or the u/v components before taking their norm.
                    out.update(atrous_band_gain_sums(x[0], y, r, rm, [name], pooled=False))
                if tag == "hrrr" and k_members > 1:
                    for product, field, masked in mean_products:
                        out.update(
                            atrous_band_gain_sums(field, y, r, rm, [product], pooled=False, prefix="val_ens_mean")
                        )
                        # Both delivered products use the baseline-valid mask on
                        # each side, just as for the member-0 conditioner skill.
                        se_m, _, _, n_m = masked_error_sums(masked, ys, rm)
                        add(f"val_ens_mean/{product}/_derived_pred_{tag}", se_m, n_m)
                        add(f"val_ens_mean/{product}/_derived_ref_{tag}", sr, nr)
                if tag == "an_ref" and k_members > 1:
                    se_r, _, _, n_r = masked_error_sums(torch.where(rm, r, 0.0), ys, rm)
                    for product, _, masked in mean_products:
                        se_m, _, _, n_m = masked_error_sums(masked, ys, rm)
                        add(f"val_ens_mean/{product}/_mse_ao", se_m, n_m)
                        add(f"val_ens_mean/{product}/_mse_an", se_r, n_r)
                    # Skill of the delivered expected scalar (mean member speed).
                    # Its analysis-valid cases may differ from plain ens_rmse's.
                    se_e, _, _, n_e = masked_error_sums(expected, ys, rm)
                    add(f"val_ens/{name}/_mse_ao", se_e, n_e)
                    add(f"val_ens/{name}/_mse_an", se_r, n_r)

            if struct_bands:
                for prefix, product, field in [
                    ("val", name, x[0]),
                    *(("val_ens_mean", product, field) for product, field, _ in mean_products),
                ]:
                    ss = station_structure_sums(
                        ys,
                        m,
                        [[0]],
                        [product],
                        res_m=res_m,
                        bands=struct_bands,
                        gen=field,
                        hrrr=derive(background) if background is not None else None,
                        prior=derive(prior) if prior is not None else None,
                        prior_channels=[0] if prior is not None else None,
                    )
                    out.update({k.replace("val/struct/", f"{prefix}/struct/", 1): v for k, v in ss.items()})
                if struct_members and k_members > 1 and not non_calm:
                    out.update(
                        station_structure_member_sums(
                            ys, m, [[0]], [name], res_m=res_m, bands=struct_bands, members=iter(x)
                        )
                    )

            if k_members > 1 and bool(m.any()):
                mp, yp = x[:, m], y[m]
                cp = crps_fair_map(mp, yp)
                add(f"val_ens/{name}/crps", cp.sum(), yp.numel())
                # Error of expected scalar speed, distinct from speed of mean u/v.
                add(f"val_ens/{name}/mae", (mp.mean(0) - yp).abs().sum(), yp.numel())
                hist["non_calm/" + name if non_calm else name] = rank_histogram_counts(mp, yp)
                add(f"val_ens/{name}/_ens_var", mp.var(0).sum(), yp.numel())
                add(f"val_ens/{name}/_ensmean_se", (mp.mean(0) - yp).square().sum(), yp.numel())
                add(f"val_ens/{name}/_ens_m", k_members * yp.numel(), yp.numel())
                for norm in ("sqrt_count", "none"):
                    num, n_es = masked_fair_energy_score_sums(xs, ys, m, normalization=norm)
                    add(f"val_ens/{name}/energy_{norm}", num, n_es)
                for product, _, masked in mean_products:
                    se, ae, bias, n = masked_error_sums(masked, ys, m)
                    add(f"val_ens_mean/{product}/_se", se, n)
                    add(f"val_ens_mean/{product}/mae", ae, n)
                    moments(f"val_ens_mean/{product}/phys", masked, ys, m)
                    if product == "wind_speed_mean_members":
                        add(f"val_ens_mean/{product}/bias", bias, n)
                        add(f"val_ens_mean/{product}/mean", masked[m].sum(), n)

            if lead_buckets is not None:
                for bucket in set(lead_buckets.tolist()):
                    if bucket < 0:
                        continue
                    lm = m & (lead_buckets == bucket).view(-1, 1, 1, 1, 1)
                    label = lead_labels[bucket]
                    _, ae, _, n = masked_error_sums(p, ys, lm)
                    add(f"val_lead_time/{name}/phys/mae/{label}", ae, n)
                    if k_members > 1:
                        cp = crps_fair_map(x[:, lm], y[lm])
                        add(f"val_ens_lead_time/{name}/crps/{label}", cp.sum(), cp.numel())

            if not non_calm and min(target.shape[-2:]) >= 16:
                # Unlike legacy residual burn-in metrics, these are full physical fields.
                fe0 = fineband_energy(x[0])
                add(f"val/{name}/phys/fineband", fe0.sum(), fe0.numel())
                if deterministic and prior is not None and wf_reference:
                    wf = fineband_energy(derive(prior))
                    add(f"val/{name}/fineband", fe0.sum(), fe0.numel())
                    add(f"val/{name}/_fineband_wf", wf.sum(), wf.numel())
                if k_members > 1 and prior is not None and wf_reference:
                    wf = fineband_energy(derive(prior))
                    for product, field, _ in mean_products:
                        fe = fineband_energy(field)
                        add(f"val_ens_mean/{product}/fineband", fe.sum(), fe.numel())
                        add(f"val_ens_mean/{product}/_fineband_wf", wf.sum(), wf.numel())
                    for k, field in enumerate(x):
                        fe = fineband_energy(field)
                        add(f"val_ens/{name}/_fineband_member@{k}", fe.sum(), fe.numel())
            if non_calm:
                add("val/wind_speed/_non_calm_count", m.sum(), 1)
                # Only the requested delivered-mean and probabilistic families.
                subset = {key: value for key, value in out.items() if key.startswith(("val_ens_mean/", "val_ens/"))}
                if k_members == 1:
                    subset.update(
                        {
                            key.replace("val/", "val_ens_mean/", 1): value
                            for key, value in out.items()
                            if key.startswith("val/wind_speed/") and not key.endswith("/_non_calm_count")
                        }
                    )
                subset["val/wind_speed/_non_calm_count"] = out["val/wind_speed/_non_calm_count"]
                all_out.update({"non_calm/" + key: value for key, value in subset.items()})
            else:
                all_out.update(out)
    out = all_out
    if wind_mask is not None:
        from vernier.non_calm_metrics import non_calm_vector_sums

        wind_obs = target[:, wind_indices].float().movedim(1, -1)[wind_mask]
        vsums, vhist = non_calm_vector_sums(torch.stack(wind_members), wind_obs)
        out.update(vsums)
        hist.update(vhist)
        if len(wind_members) > 1:
            # main's port of the same direction fCRPS (vernier/dir_crps.py, val_ens/dir/*), kept for the ConvCNP eval path.
            from vernier.dir_crps import dir_crps_sums

            out.update(dir_crps_sums(torch.stack(wind_members), wind_obs))
    # Per-history-row provenance is essential: a resumed run may contain BOTH
    # definitions, so updating its run config must not relabel older checkpoints.
    if any(key.startswith("val_ens_mean/wind_speed/") and count > 0 for key, (_, count) in out.items()):
        from vernier.metric_semantics import WIND_SPEED_MEAN_VERSION, WIND_SPEED_MEAN_VERSION_KEY

        add(WIND_SPEED_MEAN_VERSION_KEY, WIND_SPEED_MEAN_VERSION, 1)
        if any(key.startswith("non_calm/val_ens_mean/wind_speed/") and count > 0 for key, (_, count) in out.items()):
            add("non_calm/" + WIND_SPEED_MEAN_VERSION_KEY, WIND_SPEED_MEAN_VERSION, 1)
    return out, hist


@torch.no_grad()
def derived_dense_metric_sums(members, target, mask, variables):
    """Dense physical-reference diagnostics; no vector CurlDiv on scalar speed."""
    from vernier.data.derived import append_derived_fields
    from vernier.metrics import atrous_bands

    n = len(variables)
    y, valid, names = append_derived_fields(target, variables, mask, dim=1)
    if len(names) == n:
        return {}
    xs = [append_derived_fields(p, variables, dim=1)[0][:, n:] for p in members]
    x = torch.stack(xs)
    y = y[:, n:]
    valid = torch.ones_like(y, dtype=torch.bool) if valid is None else valid[:, n:]
    valid = valid & torch.isfinite(y) & torch.isfinite(x).all(0)
    out = {}
    for i, name in enumerate(names[n:]):
        p, r = x[0, :, i], y[:, i]
        m = valid[:, i]
        p1, r1 = p[m], r[m]
        count = float(r1.numel())
        pre = f"val_sims/{name}"
        se, ae, bias, _ = masked_error_sums(p1, r1)
        out.update(
            {
                f"{pre}/{key}": (float(value), count)
                for key, value in (
                    ("mse", se),
                    ("mae", ae),
                    ("bias", bias),
                    ("_m1", r1.sum()),
                    ("_m2", r1.square().sum()),
                )
            }
        )
        if x.shape[0] > 1:
            cp = crps_fair_map(x[:, :, i][:, m], r1)
            out[f"{pre}/crps"] = float(cp.sum()), count
        full = m.flatten(1).all(1)
        if bool(full.any()) and min(p.shape[-2:]) > 32:
            # B,T,H,W is already a valid 2D atrous input (T as channels).
            for j, (pb, rb) in enumerate(zip(atrous_bands(p[full], 4)[::-1], atrous_bands(r[full], 4)[::-1])):
                for key, value in (
                    ("_pm1", pb.sum()),
                    ("_pm2", pb.square().sum()),
                    ("_rm1", rb.sum()),
                    ("_rm2", rb.square().sum()),
                    ("_pr", (pb * rb).sum()),
                ):
                    out[f"{pre}/band{j + 1}/{key}"] = float(value), float(pb.numel())
    return out


def non_calm_metric_key(key: str) -> str:
    """Map a finalized validation family into the observed non-calm wind W&B group."""
    root, rest = key.split("/", 1)
    family = "det" if root == "val" else root.removeprefix("val_")
    return f"val_non_calm/{family}/{rest}"
