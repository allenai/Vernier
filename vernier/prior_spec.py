"""The physics prior as the trainer and the validator use it.

Reads the ``prior`` and ``phys_head`` config sections into a spec (:func:`build_prior_spec`), names the extra
dataset and meta keys the prior needs, and computes the prior fields of a batch (:func:`prior_physics_inputs`,
:func:`compute_prior_residual`, :func:`thermo_prior_fields`). The solvers themselves are in :mod:`vernier.physics`.
The terrain elevation helpers are here because the prior and the terrain strata both read them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from vernier.data.wind_frame import cfg_wind_frame
from vernier.metrics import (
    atrous_bands,
)


def terrain_elevation_anomaly(
    ele: torch.Tensor, dx: float, l_coarse: float, ele_halo: torch.Tensor | None = None
) -> torch.Tensor:
    """THE dh [m] of the tile elevation ``ele`` ``(..., H, W)`` — shared by the thermo prior
    (:func:`thermo_prior_fields`) and the val_terrain strata (:func:`terrain_strat_ids`), so the
    strata are the prior's own geometry.

    ``ele_halo`` None: ``elevation_anomaly`` of the bare tile (replicate padding inside the box
    half-width of the edge — the pre-``prior.terrain_halo`` behaviour). Otherwise the SAME terrain
    grown by a margin ``p >= box_halo_px(dx, l_coarse)`` on every side ``(..., H+2p, W+2p)``
    (physical m, the loader's ``terrain_halo``): its core is overwritten with ``ele`` (so the tile
    pixels are exactly what every other consumer reads) and dh is computed on the whole field and
    cropped back — every tile pixel's box holds real terrain only."""
    from vernier.physics.thermo import box_halo_px, elevation_anomaly

    if ele_halo is None:
        return elevation_anomaly(ele, dx, l_coarse)
    h, w = int(ele.shape[-2]), int(ele.shape[-1])
    p = (int(ele_halo.shape[-1]) - w) // 2
    need = box_halo_px(dx, l_coarse)
    if int(ele_halo.shape[-2]) != h + 2 * p or int(ele_halo.shape[-1]) != w + 2 * p or p < need:
        raise ValueError(
            f"terrain halo {tuple(ele_halo.shape[-2:])} does not wrap the {h}x{w} tile with a >= {need} px margin "
            f"(box half-width at dx={dx} m, l_coarse={l_coarse} m)"
        )
    lead = torch.broadcast_shapes(tuple(ele.shape[:-2]), tuple(ele_halo.shape[:-2]))
    full = ele_halo.float().expand(*lead, h + 2 * p, w + 2 * p).clone()
    full[..., p : p + h, p : p + w] = ele.float().expand(*lead, h, w)
    return elevation_anomaly(full, dx, l_coarse, halo=p)


def _nan_elev_cells(t: torch.Tensor, spec: dict) -> torch.Tensor | None:
    """Bool mask of terrain cells the loader zero-filled from NaN (missing GLO-30 tiles = open ocean): the
    z-scored elevation is EXACTLY 0 (de-normalizes to the stats mean, 734.7 m) and both horizontal normal
    components are exactly 0 (nodata normals are (0, 0, 1)). ``t`` is the terrain tensor ``(B, C, ...)``.
    None when ``spec['elev_nan_fill']`` is off or the stream carries no horizontal normals."""
    nidx = spec.get("elev_nan_normal_idx")
    if not spec.get("elev_nan_fill") or not nidx:
        return None
    z = t[:, int(spec["elev_idx"])]
    m = z == 0
    for i in nidx:
        m = m & (t[:, int(i)] == 0)
    return m


def _elev_m(t: torch.Tensor, spec: dict) -> torch.Tensor:
    """De-normalized elevation [m] of the terrain tensor ``t`` ``(B, C, ...)``; under
    ``prior.elev_nan_sea_level`` the loader's NaN cells (open ocean, see :func:`_nan_elev_cells`) are 0 m
    instead of the stats mean (734.7 m) — otherwise every crop that reaches a missing ocean tile carries a
    ~735 m wall into the wind solve and a fake deep valley into the thermo dh."""
    tf = t.float()
    ele = tf[:, int(spec["elev_idx"])] * float(spec["elev_std"]) + float(spec["elev_mean"])
    m = _nan_elev_cells(tf, spec)
    return ele if m is None else torch.where(m, torch.zeros_like(ele), ele)


def terrain_halo_elevation(batch: dict, key: str | None, spec: dict) -> torch.Tensor | None:
    """De-normalized elevation [m] ``(B, T_t, H+2p, W+2p)`` of the terrain halo patch ``batch[key]``
    (``prior.terrain_halo``: z-scored like the core, ``spec['elev_idx'/'elev_mean'/'elev_std']``);
    None when ``key`` is None (flag off). Raises when the flag is on but the batch lacks the patch —
    a silent fallback would change dh near the tile edge."""
    if key is None:
        return None
    hp = batch.get(key)
    if not isinstance(hp, torch.Tensor):
        raise KeyError(f"prior.terrain_halo needs `{key}` in the batch (build_loader ships it under the flag)")
    return _elev_m(hp, spec)


def _elev_nan_spec(cfg: DictConfig, tvars: list) -> dict:
    """``prior.elev_nan_sea_level`` (absent = False: every saved cfg before 2026-10-20) + the horizontal
    normal channels :func:`_nan_elev_cells` reads. Shared by the prior spec and the val_terrain strata spec,
    so the strata keep being the prior's own geometry."""
    on = bool(OmegaConf.select(cfg, "prior.elev_nan_sea_level", default=False))
    nidx = [tvars.index(v) for v in tvars if v.startswith("normal_e") or v.startswith("normal_n")]
    if on and len(nidx) != 2:
        raise ValueError(
            f"prior.elev_nan_sea_level needs the terrain stream's horizontal normals to spot NaN cells; got {tvars}"
        )
    return {"elev_nan_fill": on, "elev_nan_normal_idx": nidx}


def terrain_halo_key(cfg: DictConfig) -> str | None:
    """Batch key of the terrain halo patch (``<terrain data key>_halo``) when ``prior.terrain_halo``
    is on, else None. ABSENT -> off: an old run's saved cfg.yaml keeps the bare-tile dh it trained
    and was scored with (fm_loader._resolve_terrain_halo resolves the same flag for the loader)."""
    if not bool(OmegaConf.select(cfg, "prior.terrain_halo", default=False)):
        return None
    child = (OmegaConf.select(cfg, "dataset.datasets") or {}).get("terrain")
    if child is None:
        return None
    return f"{next(iter(child.data_vars))}_halo"


PRIOR_DIURNAL_META_KEYS: tuple[str, ...] = ("lat", "lon", "doy", "hour")


def prior_spec_active(cfg: DictConfig) -> bool:
    """Is the differentiable prior needed at runtime? True when it is the phys matching
    TARGET, when it is the residual baseline (``prior.as_mean``), or when a physics HEAD
    is on — the head IS the prior plus a neural correction, and it needs the same
    conditioning children and the same resolved WindPriorConfig.

    One predicate for all three gates (``build_prior_spec``, ``prior_extra_dataset_keys``,
    ``prior_extra_meta_keys``) so a head run cannot end up with the spec built but its
    children unshipped, or vice versa. Without the head clause a head run would depend on
    inheriting ``phys.target=prior`` from ``prior_terrain`` while running ``phys.weight=0``
    — true today, but an unrelated key away from a confusing failure."""
    return (
        str((cfg.get("phys", {}) or {}).get("target", "zero")) == "prior"
        or bool((cfg.get("prior", {}) or {}).get("as_mean", False))
        or (cfg.get("phys_head", {}) or {}).get("variant") is not None
    )


def load_alpha_net(path: str, pcfg: Any, device: torch.device | str = "cpu") -> torch.nn.Module:
    """Frozen AlphaNet from a calibrate_prior.py --fit-alpha-net state_dict; the hidden width
    is read from the weights and the init alpha (unused once loaded) from ``pcfg.proj3d_alpha``."""
    from vernier.physics.alpha_net import AlphaNet

    file = Path(path)
    if not file.is_absolute() and not file.exists():
        # the configs name it relative to the repository root; training may be started from anywhere
        file = Path(__file__).resolve().parent.parent / file
    sd = torch.load(file, map_location="cpu", weights_only=True)
    a0 = float(pcfg.proj3d_alpha)
    anet = AlphaNet(hidden=int(sd["net.0.weight"].shape[0]), init_alpha=a0 if 0.2 < a0 < 5.0 else 1.0)
    anet.load_state_dict(sd)
    anet.eval().requires_grad_(False)
    return anet.to(device)


def prior_extra_meta_keys(cfg: DictConfig) -> tuple[str, ...]:
    """Per-sample metadata keys the diurnal prior term needs shipped in the batch
    BEYOND the model's own embedder keys (``lon`` is the usual gap — solar time
    needs it, but we don't want to condition the model on absolute longitude).
    Empty unless the prior is active (``phys.target=prior`` OR ``prior.as_mean``)
    and ``prior.diurnal_c > 0``. Callers pass
    the result to ``build_loader(..., extra_meta_keys=...)``; the loader emits them
    from the raw meta dict without feeding them to the model."""
    if not prior_spec_active(cfg):
        return ()
    # hrrr_wind_frame=earth: the wind physics rotates earth<->grid by each sample's centre
    # longitude, so `lon` ships whenever the prior is active.
    frame_keys: tuple[str, ...] = ("lon",) if cfg_wind_frame(cfg) == "earth" else ()
    pc = cfg.get("prior", {}) or {}
    if float(pc.get("diurnal_c", 0.0)) > 0:
        return PRIOR_DIURNAL_META_KEYS
    # a learned per-pixel alpha (prior.alpha_net_weights) reads the solar zenith too
    if pc.get("alpha_net_weights"):
        return PRIOR_DIURNAL_META_KEYS
    # WN cloud-alpha (Path A component 1) needs the same solar meta (zenith angle)
    if str(pc.get("alpha_source", "fixed")) == "cloud" or bool(pc.get("mo_psi", False)):
        return PRIOR_DIURNAL_META_KEYS
    return frame_keys


def conditioner_dtemp_source(cfg: DictConfig) -> dict[str, tuple[str, int, str]] | None:
    """Where the thermo prior's ``dtemp = skin_t − t2m`` can be read off the model's own
    conditioner streams instead of the prior-only ``hrrr_thermo`` child: ``{var: (stream,
    channel, stats_name)}`` for ``t2m`` and ``skin_t``, or ``None`` when either is missing.

    The ``hrrr`` child (batch key ``lr`` → stream ``hrrr``) and the ``hrrr_cond`` aux child
    (stream ``hrrr_cond``) are normalized model inputs; under ``conditioner=hrrr_fc`` both read
    the forecast store, so a dtemp built from them is the forecast's own surface-air contrast
    at the valid time — no analysis field, no leak — which keeps the stability lapse bend and
    cold pooling legal in the forecast regime. An analysis-store ``hrrr_thermo`` child, when
    composed, still takes precedence in build_prior_spec."""
    ds = OmegaConf.select(cfg, "dataset.datasets") or {}
    found: dict[str, tuple[str, int, str]] = {}
    for child_key, stream in (("hrrr", "hrrr"), ("hrrr_cond", "hrrr_cond")):
        child = ds.get(child_key)
        if child is None:
            continue
        dv = child.get("data_vars") or {}
        vars_ = [str(v) for v in next(iter(dv.values()))] if len(dv) else []
        name = str(child.get("name") or "hrrr_an")
        for v in ("t2m", "skin_t"):
            if v in vars_ and v not in found:
                found[v] = (stream, vars_.index(v), name)
    return found if {"t2m", "skin_t"} <= set(found) else None


def conditioner_dtemp_halo_keys(cfg: DictConfig) -> dict[str, tuple[str, int]] | None:
    """For ``prior.halo_inputs``: the batch SAMPLE key and channel of each dtemp variable's
    conditioner child (``hrrr`` -> ``lr``, ``hrrr_cond`` -> ``hrrr_cond``), whose registered halo
    patch ships as ``<sample key>_halo`` (raw physical units) under ``hrrr_registered``. Mirrors
    :func:`conditioner_dtemp_source`'s child order, so both resolve the same channels."""
    ds = OmegaConf.select(cfg, "dataset.datasets") or {}
    found: dict[str, tuple[str, int]] = {}
    for child_key in ("hrrr", "hrrr_cond"):
        child = ds.get(child_key)
        if child is None:
            continue
        dv = child.get("data_vars") or {}
        if not len(dv):
            continue
        sample_key = str(next(iter(dv)))
        vars_ = [str(v) for v in next(iter(dv.values()))]
        for v in ("t2m", "skin_t"):
            if v in vars_ and v not in found:
                found[v] = (sample_key, vars_.index(v))
    return found if {"t2m", "skin_t"} <= set(found) else None


def prior_extra_dataset_keys(cfg: DictConfig) -> tuple[str, ...]:
    """Prior-only dataset CHILDREN the physics prior reads off the batch (never fed to
    the model): the roughness reference, plus the thermo/coastal/landcover extras each
    dtemp- or distance-driven knob needs. Empty unless the prior is active
    (``phys.target=prior`` OR ``prior.as_mean``). The validator passes the result to
    ``build_eval_loader(..., extra_keys=...)``.

    The ``hrrr_thermo`` gate MUST mirror ``build_prior_spec``'s ``need_dtemp_wind`` /
    ``need_dtemp_thermo`` (below): every dtemp-driven knob — including TIER-3a
    ``stab_alpha_k`` under ``projection=layers`` — ships the thermo child, else the
    configured prior would validate against a DIFFERENT (dtemp-inert) prior."""
    pc = cfg.get("prior", {}) or {}
    if not prior_spec_active(cfg):
        return ()
    tc = pc.get("thermo", {}) or {}
    # the roughness child when the config has one (a roughness-free prior runs without it: build_prior_spec)
    keys: tuple[str, ...] = ("roughness",) if OmegaConf.select(cfg, "dataset.datasets.roughness") is not None else ()
    if str(pc.get("wind_mean", "solve")) == "wn" or str(pc.get("hybrid_fine")) == "wn":
        keys = keys + (str(pc.get("wn_key", "wn")),)  # the WindNinja wind prior child
    wind_dtemp = (
        float(pc.get("c_temp", 0.0)) > 0
        or float(pc.get("stab_k", 0.0)) > 0
        # TIER-3a Froude-blocking alpha is dtemp-driven too (build_prior_spec need_dtemp_wind)
        # — inert unless projection=layers|mesh, so gate it the same way.
        or (str(pc.get("projection", "depth")) in ("layers", "mesh") and float(pc.get("stab_alpha_k", 0.0)) > 0.0)
        or (bool(pc.get("mo_init", False)) and float(pc.get("mo_stab_k", 0.0)) != 0.0)
        or bool(pc.get("mo_psi", False))
    )
    # the bulk speed factor's stability term reads dtemp like the thermo knobs (build_prior_spec need_dtemp_speed)
    speed_dtemp = float(pc.get("speed_k1", 0.0)) != 0.0
    thermo_dtemp = (
        float(tc.get("gamma_t_stab", 0.0)) > 0
        or float(tc.get("cold_pool_c", 0.0)) > 0
        or float(tc.get("lc_t", 0.0)) != 0.0
        or float(tc.get("lc_td", 0.0)) != 0.0
    )
    # The thermo knobs' dtemp can come off the model's own conditioner streams
    # (conditioner_dtemp_source) — then the analysis child is not shipped.
    if wind_dtemp or ((thermo_dtemp or speed_dtemp) and conditioner_dtemp_source(cfg) is None):
        keys = keys + ("hrrr_thermo",)
    if str(pc.get("alpha_source", "fixed")) == "cloud" or bool(pc.get("mo_psi", False)):
        keys = keys + ("hrrr_cloud",)
    # UPPER-AIR child: the veering column (u80/v80) and/or the PBLH lid (blh). Mirrors
    # build_prior_spec's _need_veer / _need_blh gate — if these drift apart the validator
    # scores a DIFFERENT prior than the one configured (the hrrr_thermo lesson).
    if bool(pc.get("veer", False)) or float(pc.get("h0_blh_c", 0.0)) > 0.0:
        keys = keys + ("hrrr_upper",)
    if float(tc.get("coast_t", 0.0)) != 0.0 or float(tc.get("coast_td", 0.0)) != 0.0:
        keys = keys + ("coastal",)
    if float(tc.get("lc_t", 0.0)) != 0.0 or float(tc.get("lc_td", 0.0)) != 0.0:
        keys = keys + ("landcover",)
    if (cfg.get("phys_head") or {}).get("terrain_stream", True) is False:
        keys = keys + ("terrain",)
    return keys


def _hrrr_views(raw_model, n_vars: int) -> list[str] | None:
    """Names of the model streams that together carry the hrrr child's channels, in channel
    order, when the ``hrrr`` input is only a channel view of it (``InputConfig.source_channels``);
    None when ``hrrr`` carries them all."""
    views = []
    for name, ic in raw_model.input_configs.items():
        if name == "hrrr" or getattr(ic, "source_stream", None) == "hrrr":
            chans = getattr(ic, "source_channels", None)
            if chans is None:
                return None
            views.append((int(min(chans)), name, list(chans)))
    views.sort()
    covered = [c for _lo, _n, chans in views for c in chans]
    if covered != list(range(n_vars)):
        raise ValueError(f"hrrr channel views {[(n, c) for _lo, n, c in views]} do not tile the {n_vars} hrrr channels")
    return [n for _lo, n, _c in views]


# Keys read from ``cfg.prior`` beyond the WindPriorConfig fields: the glue build_prior_spec /
# apply_phys_head / the loader consume (as_mean, wind_mean, hybrid_*, halo_*, the struct gains, ...).
# Every ``prior_cfg.get("<key>")`` / ``prior.<key>`` read in this module or phys_head.py is listed here;
# add a key when you add a read. ``alpha_net`` is the one WindPriorConfig field that is NOT a yaml
# key (an nn.Module injected by calibrate_prior; ``alpha_net_weights`` is the yaml-side pointer).
_PRIOR_GLUE_KEYS: frozenset[str] = frozenset(
    {
        "elev_nan_sea_level",
        "as_mean",
        "as_mean_vars",
        "gain",
        "thermo",
        "wind_mean",
        "hybrid_fine",
        "hybrid_octaves",
        "halo_inputs",
        "terrain_halo",
        "wn_key",
        "allow_analysis_leak",
        "alpha_net_weights",
        "hipass_bands",
        "struct_gain",
        "struct_gain_bands",
    }
)
_THERMO_GLUE_KEYS: frozenset[str] = frozenset({"gain"})
# Everything apply_phys_head / build_phys_head_spec read from ``cfg.phys_head``.
_PHYS_HEAD_KEYS: frozenset[str] = frozenset(
    {
        "variant",
        "solver",
        "pins_solver",
        "solver_iters",
        "compile_solver",
        "terrain_stream",
        "aux_stream",
        "rough_stream",
        "aef_stream",
        "fm_ref_gain",
        "bg_input",  # UNet: the exact 100 m HRRR lift as the runtime `bg` input stream
        "prior_input_only",  # the prior is an input only; the delivered mean is the background
        "spec_weight",
        "spec_tau",
        "spec_bands_m",
        "spec_floor_frac",
        "spec_vars",
        "spec_ref_extrap",  # anchor the finest band(s) to the prior's own extrapolated spectral slope
        "spec_ref_fit_m",
        "spec_ref_extrap_below_m",
        "spec_t_max",  # objective=fm: the ceiling's t-gate (default: phys.t_max / t_power / warmup_steps)
        "spec_t_power",
        "spec_warmup_steps",
        "spec_ref_fit_bands_m",  # the anchor's fit bands, measured separately (a narrower ceiling keeps the 3.2 km reference)
    }
)


def prior_cfg_allowed_keys() -> dict[str, frozenset[str]]:
    """The keys a config may carry under ``prior``, ``prior.thermo`` and ``phys_head``:
    the dataclass fields of :class:`WindPriorConfig` / :class:`ThermoPriorConfig` (minus the
    injected ``alpha_net``) plus the glue keys above."""
    from vernier.physics import ThermoPriorConfig, WindPriorConfig

    wind = {f.name for f in dataclasses.fields(WindPriorConfig)} - {"alpha_net"}
    thermo = {f.name for f in dataclasses.fields(ThermoPriorConfig)}
    return {
        "prior": frozenset(wind | _PRIOR_GLUE_KEYS),
        "prior.thermo": frozenset(thermo | _THERMO_GLUE_KEYS),
        "phys_head": _PHYS_HEAD_KEYS,
    }


# Keys that existed on a master config once and were retired: a saved cfg.yaml from that era still carries them. They
# are accepted ONLY while unset (null) — a run that actually set one used a mechanism this code no longer has.
_RETIRED_KEYS: dict[str, str] = {
    "phys_head.power_reg": "two-sided log band-power regulariser, retired; use phys_head.spec_weight",
    "phys_head.power_reg_gain": "gain of the retired phys_head.power_reg",
}


# Retired phys_head keys: an earlier thermo spectral ceiling and EO-term penalty
# were not ported. Saved run configs still carry them at their OFF values (e.g. spec_thermo_weight: 0.0 via the wspec
# recipes), so they are accepted while the term is off (weight 0 / null) and refused otherwise.
_RETIRED_PHYS_HEAD_KEYS: dict[str, str] = {
    "spec_thermo_weight": "spec_thermo_weight",
    "spec_thermo_tau": "spec_thermo_weight",
    "spec_thermo_floor_frac": "spec_thermo_weight",
    "eo_term_weight": "eo_term_weight",
    "eo_term_group": "eo_term_weight",
    "eo_term_wind_only": "eo_term_weight",
}


def check_prior_cfg_keys(cfg: DictConfig) -> None:
    """Refuse unknown keys under ``prior`` / ``prior.thermo`` / ``phys_head``. build_prior_spec
    reads every constant with ``.get(key, default)``, so a misspelled key in a prior_catalog
    entry (``rough_gama: 0.74``) used to be ignored and the run trained at the OLD constant
    with nothing in the log. Raises ``ValueError`` naming
    each offending key; called from :func:`build_prior_spec` whenever the prior is active."""
    allowed = prior_cfg_allowed_keys()
    unknown: list[str] = []
    for path, ok in allowed.items():
        node = OmegaConf.select(cfg, path)
        if node is None or not isinstance(node, DictConfig):
            continue
        for k in sorted({str(k) for k in node.keys()} - ok):
            key = f"{path}.{k}"
            if key in _RETIRED_KEYS:
                if node.get(k) is not None:
                    raise ValueError(
                        f"[prior] {key}={node.get(k)!r}: {_RETIRED_KEYS[key]} — this code cannot reproduce that run"
                    )
                continue  # a saved cfg.yaml from before the retirement, with the key unset: harmless
            if path == "phys_head" and k in _RETIRED_PHYS_HEAD_KEYS:
                gate = node.get(_RETIRED_PHYS_HEAD_KEYS[k])
                if gate is not None and float(gate) != 0.0:
                    raise ValueError(
                        f"phys_head.{_RETIRED_PHYS_HEAD_KEYS[k]}={gate}: this legacy thermo spectral / EO penalty "
                        "was not ported; only the wind spectral ceiling is supported"
                    )
                continue
            unknown.append(key)
    if unknown:
        raise ValueError(
            f"[prior] unknown config key(s) {unknown} — build_prior_spec would silently ignore them and the "
            "run would train at the default/old constant. Fix the spelling (check the prior_catalog entry / "
            "CLI override), or add a legitimately new key to WindPriorConfig / ThermoPriorConfig or to "
            "_PRIOR_GLUE_KEYS / _THERMO_GLUE_KEYS / _PHYS_HEAD_KEYS in vernier/prior_spec.py."
        )


def build_prior_spec(cfg: DictConfig, raw_model, stream_vars, noise, device: torch.device, *, verbose=False):
    """Differentiable physics-prior spec (``cfg.prior``): everything
    the per-batch GPU-side prior computation needs, resolved ONCE at startup —
    variable indices, de/re-normalization stats tensors, grid geometry, and the
    :class:`vernier.physics.WindPriorConfig`. Active iff ``phys.target=prior``;
    returns ``None`` otherwise. The prior is computed ON THE BATCH from streams
    the model already receives (``hrrr`` + ``terrain`` conditioning) plus the
    ``roughness`` extra-key child — so it sees the SAME crops/flips as the
    target and no second data path exists to drift out of sync."""
    from vernier.data.transforms import _mean_std
    from vernier.physics import ThermoPriorConfig, WindPriorConfig

    prior_cfg = cfg.get("prior", {}) or {}
    as_mean = bool(prior_cfg.get("as_mean", False))
    if not prior_spec_active(cfg):
        return None
    check_prior_cfg_keys(cfg)
    if cfg.get("target_mode", "absolute") != "residual":
        raise ValueError("phys.target=prior / prior.as_mean needs target_mode=residual")
    if len(noise) != 1:
        raise ValueError(f"phys.target=prior requires a single noise stream; model has {noise}")
    primary = noise[0]
    pred_vars = (stream_vars.get(primary) or [])[: raw_model.input_configs[primary].size[0]]
    if not {"u10", "v10"} <= set(pred_vars):
        # the NO-WIND phys_head layout (apply_phys_head checked it: no wind channel at all, wind prior off): only
        # the thermo prior acts; every wind field of the spec is None
        _no_wind_ok = (
            not ({"u10", "v10"} & set(pred_vars))
            and str(prior_cfg.get("wind_mean", "solve")) == "background"
            and OmegaConf.select(cfg, "phys_head.variant") is not None
        )
        if not _no_wind_ok:
            raise ValueError(f"phys.target=prior needs u10+v10 in the prediction variables (have {pred_vars})")
    t_primary = int(raw_model.input_configs[primary].size[1])
    if t_primary != 1:
        raise ValueError(
            f"phys.target=prior currently requires a T=1 primary stream (got T={t_primary}): the STATIC "
            "roughness child ships T=1 and the extras path center-ZERO-pads it to the primary T, which "
            "would fabricate z0=0 frames (a spurious ~1.2x speed factor after the clamp) on the padded "
            "steps — teach the extras path to broadcast static children before raising T"
        )
    children = OmegaConf.select(cfg, "dataset.datasets") or {}
    if "hrrr" not in raw_model.input_configs:
        raise ValueError("phys.target=prior computes the prior from the model's conditioning — missing 'hrrr' stream")
    if "terrain" not in raw_model.input_configs and "terrain" not in children:
        raise ValueError("phys.target=prior needs a terrain model stream or a terrain dataset child")
    hrrr_child = children.get("hrrr")
    hrrr_vars = list(next(iter(hrrr_child.data_vars.values()))) if hrrr_child else []
    if {"u10", "v10"} <= set(pred_vars) and not {"u10", "v10"} <= set(hrrr_vars):
        raise ValueError(
            f"phys.target=prior needs u10+v10 in the hrrr child (have {hrrr_vars}) — wind-component recipe"
        )
    terr_child = children.get("terrain")
    terr_vars = list(next(iter(terr_child.data_vars.values()))) if terr_child else []
    if "elevation" not in terr_vars:
        raise ValueError(f"phys.target=prior needs elevation in the terrain child (have {terr_vars})")
    assert hrrr_child is not None and terr_child is not None  # the var checks above raise if either is missing
    rough_child = children.get("roughness")
    # The prior reads no roughness: the child is optional.
    rough_key: str | None = None
    rough_vars: list[str] = []
    if rough_child is not None:
        if bool(rough_child.get("normalize", False)):
            raise ValueError("the roughness child must be normalize: false (the prior wants physical metres)")
        rough_key = next(iter(rough_child.data_vars))
        rough_vars = list(next(iter(rough_child.data_vars.values())))
        missing_rv = [v for v in ("z0", "d", "z0_coarse") if v not in rough_vars]
        if missing_rv:
            raise ValueError(f"roughness child is missing {missing_rv} (have {rough_vars})")
    # --- optional THERMO prior (t2m / td prediction channels; vernier.physics.thermo) ---
    # Active iff the recipe predicts t2m and/or td AND at least one lapse knob is on
    # (prior.thermo block; defaults are the canonical lapse rates, so a 4-channel recipe
    # gets the thermo prior by default — set gamma_t: 0 and gamma_td: 0 to opt out).
    # Wind-only recipes (no t2m/td channels) are byte-identical to before.
    tp_cfg = prior_cfg.get("thermo", {}) or {}
    tcfg = ThermoPriorConfig(
        gamma_t=float(tp_cfg.get("gamma_t", 0.0065)),
        gamma_t_stab=float(tp_cfg.get("gamma_t_stab", 0.0)),
        gamma_eff_max=None if (_gmax := tp_cfg.get("gamma_eff_max")) is None else float(_gmax),
        gamma_td=float(tp_cfg.get("gamma_td", 0.0018)),
        # optional split dew-point lapse: gamma_td below coarse terrain, gamma_td_up above (null = one lapse)
        gamma_td_up=None if (_gtu := tp_cfg.get("gamma_td_up")) is None else float(_gtu),
        td_valley_k=float(tp_cfg.get("td_valley_k", 0.0)),
        td_valley_d=float(tp_cfg.get("td_valley_d", 150.0)),
        td_cap_grad=bool(tp_cfg.get("td_cap_grad", True)),
        stab_dT0=float(tp_cfg.get("stab_dT0", 3.0)),
        l_coarse=float(tp_cfg.get("l_coarse", 3000.0)),
        td_cap=bool(tp_cfg.get("td_cap", True)),
    )
    thermo_gain = float(tp_cfg.get("gain", 1.0))
    thermo_pred = {v: pred_vars.index(v) for v in ("t2m", "td") if v in pred_vars}
    # The variables the thermo prior COMPUTES: the primary's t2m/td channels.
    thermo_prior_vars = sorted(thermo_pred)
    # ANY thermo term activates the thermo channels — not just the lapse gammas. Gating on
    # the gammas alone silently killed the coastal/land-cover terms in lapse-ablation configs
    # (gamma_t=0 + coast_t!=0 shipped the coastal child but never computed the term).
    thermo_active = bool(thermo_prior_vars) and (
        tcfg.gamma_t > 0
        or tcfg.gamma_td > 0
        or (tcfg.gamma_td_up is not None and tcfg.gamma_td_up > 0)
        or tcfg.gamma_t_stab > 0
        or tcfg.td_valley_k > 0
    )
    thermo_bg: dict[str, int] = {}
    if thermo_active:
        missing_bg = [v for v in thermo_prior_vars if v not in hrrr_vars]
        if missing_bg:
            raise ValueError(
                f"thermo prior: predicted {thermo_prior_vars} but the hrrr child lacks {missing_bg} "
                f"(have {hrrr_vars}) — the residual background must carry the target vars"
            )
        thermo_bg = {v: hrrr_vars.index(v) for v in thermo_prior_vars}
        # the td <= t2m saturation cap needs a temperature field even when only td is predicted
        if "td" in thermo_prior_vars and "t2m" not in thermo_bg and "t2m" in hrrr_vars:
            thermo_bg["t2m"] = hrrr_vars.index("t2m")

    # Optional PRIOR-ONLY thermo child (skin_t [+ t2m] @ HRRR 3km, physical Kelvin): drives the
    # wind prior's stability factor (stab_k) and buoyancy-diurnal term (c_temp), and the thermo
    # prior's stability lapse bend (gamma_t_stab) and cold pooling (cold_pool_c). Not a model
    # input — shipped like the roughness reference and read only by the prior. Required iff any
    # of those knobs is on; otherwise ignored even if present (keeps baselines byte-identical).
    # The dtemp contrast's t2m side comes from the thermo child when it carries t2m, else from
    # the hrrr conditioner (de-normalized) — the loader's disjoint-source-vars check forbids the
    # same store feeding t2m twice, so a 4-channel recipe (hrrr carries t2m) MUST use a
    # skin_t-only thermo child (configs/prior_thermo_terrain.yaml).
    thermo_key = None
    thermo_idx = None
    dtemp_t2m_hrrr: tuple[int, float, float] | None = None  # (hrrr idx, mean, std) when sourced from hrrr
    need_dtemp_wind = (
        float(prior_cfg.get("c_temp", 0.0)) > 0
        or float(prior_cfg.get("stab_k", 0.0)) > 0
        # TIER-3a: the stability-dependent layered alpha is dtemp-driven too — ship the
        # thermo child when it is on (projection=layers|mesh) so dtemp is available (else inert).
        or (
            str(prior_cfg.get("projection", "depth")) in ("layers", "mesh")
            and float(prior_cfg.get("stab_alpha_k", 0.0)) > 0
        )
        # mesh mo_stab_k (MO-Psi dose bend) is dtemp-driven too
        or (bool(prior_cfg.get("mo_init", False)) and float(prior_cfg.get("mo_stab_k", 0.0)) != 0.0)
        # mo_psi needs t2m for the energy budget
        or bool(prior_cfg.get("mo_psi", False))
    )
    # the bulk speed factor's stability term (prior.speed_k1) reads dtemp like the thermo knobs: off the model's
    # own conditioner streams when they carry t2m + skin_t (the forecast at valid time, no analysis leak), else
    # the hrrr_thermo child
    need_dtemp_speed = float(prior_cfg.get("speed_k1", 0.0)) != 0.0
    need_dtemp_thermo = thermo_active and (tcfg.gamma_t_stab > 0)
    dtemp_cond: dict[str, tuple[str, int, float, float]] | None = None
    if need_dtemp_wind or need_dtemp_thermo or need_dtemp_speed:
        thermo_child = children.get("hrrr_thermo")
        # Thermo-only dtemp comes off the conditioner whenever it carries t2m + skin_t, even if an
        # hrrr_thermo child is composed: prior_extra_dataset_keys ships the child only when the
        # conditioner cannot supply dtemp, so preferring the child would read a missing batch key.
        if not need_dtemp_wind and (_cond_src := conditioner_dtemp_source(cfg)) is not None:
            # Thermo-only dtemp read off the model's own conditioner streams — under hrrr_fc the
            # forecast store at the valid time (no analysis field, no leak):
            # {var: (stream, channel, mean, std)}; de-normalized in prior_physics_inputs.
            dtemp_cond = {}
            for _v, (_stream, _idx, _name) in _cond_src.items():
                _m, _s = _mean_std(_name, [_v])
                dtemp_cond[_v] = (_stream, int(_idx), float(_m[0]), float(_s[0]))
        elif thermo_child is None:
            knobs = (
                "prior.c_temp/stab_k/stab_alpha_k"
                if need_dtemp_wind
                else ("prior.thermo.gamma_t_stab/cold_pool_c" if need_dtemp_thermo else "prior.speed_k1")
            )
            raise ValueError(
                f"{knobs} > 0 needs the `hrrr_thermo` dataset child (skin_t [+ t2m]) — "
                "compose dataset=meta_prior_terrain (the thermo child is prior-only, not a model input)"
            )
        if thermo_child is not None and dtemp_cond is None:
            if bool(thermo_child.get("normalize", False)):
                raise ValueError("the hrrr_thermo child must be normalize: false (the prior wants physical Kelvin)")
            thermo_key = next(iter(thermo_child.data_vars))
            thermo_vars = list(next(iter(thermo_child.data_vars.values())))
            if "skin_t" not in thermo_vars:
                raise ValueError(f"hrrr_thermo child is missing skin_t (have {thermo_vars})")
            if "t2m" in thermo_vars:
                thermo_idx = [thermo_vars.index("t2m"), thermo_vars.index("skin_t")]
            elif "t2m" in hrrr_vars:
                thermo_idx = [-1, thermo_vars.index("skin_t")]  # t2m side from the hrrr conditioner
                tm, ts = _mean_std(str(hrrr_child.name), ["t2m"])
                dtemp_t2m_hrrr = (hrrr_vars.index("t2m"), float(tm[0]), float(ts[0]))
            else:
                raise ValueError(
                    f"dtemp needs t2m from the hrrr_thermo child (have {thermo_vars}) or the hrrr child "
                    f"(have {hrrr_vars}) — add t2m to one of them (only one: same-store vars must be disjoint)"
                )

    # Optional PRIOR-ONLY UPPER-AIR child (u80/v80/blh @ HRRR 3 km): the veering column
    # (prior.veer) and the PBLH-driven lid (prior.h0_blh_c). Same shipping contract as
    # hrrr_thermo — extra key, physical units, never a model input. Each consumer asks only
    # for the variables it needs, so a blh-only or wind-only child is legal.
    upper_key = None
    upper_idx: dict[str, int] = {}
    _need_veer = bool(prior_cfg.get("veer", False))
    _need_blh = float(prior_cfg.get("h0_blh_c", 0.0)) > 0.0
    if _need_veer or _need_blh:
        upper_child = children.get("hrrr_upper")
        if upper_child is None:
            knobs = "prior.veer" if _need_veer else "prior.h0_blh_c > 0"
            raise ValueError(
                f"{knobs} needs the `hrrr_upper` dataset child (u80/v80/blh) — compose "
                "dataset=meta_prior_terrain (the upper-air child is prior-only, not a model input)"
            )
        if bool(upper_child.get("normalize", False)):
            raise ValueError("the hrrr_upper child must be normalize: false (the prior wants physical m/s and m)")
        upper_key = next(iter(upper_child.data_vars))
        upper_vars = list(next(iter(upper_child.data_vars.values())))
        _want = (["u80", "v80"] if _need_veer else []) + (["blh"] if _need_blh else [])
        missing = [v for v in _want if v not in upper_vars]
        if missing:
            raise ValueError(f"hrrr_upper child is missing {missing} (have {upper_vars})")
        upper_idx = {v: upper_vars.index(v) for v in _want}
        # The child's variable NAMES encode the level (u80/v80 = 80 m). veer_z is a separate
        # number, so the two can disagree silently and the fitted shear would be anchored at
        # the wrong height. Nothing downstream can detect that, so check it here.
        if _need_veer and abs(float(prior_cfg.get("veer_z", 80.0)) - 80.0) > 1e-6:
            raise ValueError(
                f"prior.veer_z={prior_cfg.get('veer_z')} but the hrrr_upper child carries u80/v80 "
                "(80 m). Change the child's variables together with veer_z, or leave veer_z at 80."
            )

    coastal_key = None
    coastal_idx: int | None = None
    landcover_key = None
    landcover_idx: list[int] | None = None
    # NOTE: alpha_net is the ONLY WindPriorConfig field intentionally absent here — it is an
    # nn.Module injected by calibrate_prior, not a yaml scalar. Every other field MUST be
    # forwarded; tests/test_prior_spec_completeness.py enforces this (the dropped-field family).
    pcfg = WindPriorConfig(
        H0=float(prior_cfg.get("H0", 1500.0)),
        proj3d_layers=int(prior_cfg.get("proj3d_layers", 3)),
        proj3d_iters=int(prior_cfg.get("proj3d_iters", 200)),
        proj3d_tol=float(prior_cfg.get("proj3d_tol", 1e-4)),
        proj3d_remove=str(prior_cfg.get("proj3d_remove", "full")),
        proj3d_anom_l=float(prior_cfg.get("proj3d_anom_l", 3000.0)),
        proj3d_pad_px=int(prior_cfg.get("proj3d_pad_px", 0)),
        proj3d_terrain_sigma_px=float(prior_cfg.get("proj3d_terrain_sigma_px", 0.0)),
        proj3d_alpha=float(prior_cfg.get("proj3d_alpha", 1.0)),
        proj3d_vgrowth=float(prior_cfg.get("proj3d_vgrowth", 1.0)),
        alpha_source=str(prior_cfg.get("alpha_source", "fixed")),
        momentum_iters=int(prior_cfg.get("momentum_iters", 0)),
        momentum_c=float(prior_cfg.get("momentum_c", 0.5)),
        momentum_floor=float(prior_cfg.get("momentum_floor", 0.5)),
        momentum_drag=float(prior_cfg.get("momentum_drag", 0.0)),
        momentum_drag_h=float(prior_cfg.get("momentum_drag_h", 0.0)),
        speed_k0=float(prior_cfg.get("speed_k0", 0.0)),
        speed_k1=float(prior_cfg.get("speed_k1", 0.0)),
        stab_dT0=float(prior_cfg.get("stab_dT0", 3.0)),
    )
    # prior.alpha_net_weights: a fitted per-pixel AlphaNet (calibrate_prior.py --fit-alpha-net
    # output) replaces the scalar proj3d_alpha (alpha_source='learned'); frozen, eval only.
    _anw = prior_cfg.get("alpha_net_weights")
    if _anw:
        pcfg = dataclasses.replace(pcfg, alpha_source="learned", alpha_net=load_alpha_net(str(_anw), pcfg, device))
        if verbose:
            print(f"[prior] alpha_source=learned: AlphaNet weights {_anw}")
    # WN cloud-alpha child (Path A component 1): total cloud cover, native/coarse,
    # read by the prior only (mirrors the hrrr_thermo pattern).
    cloud_key = None
    cloud_idx = 0
    if str(prior_cfg.get("alpha_source", "fixed")) == "cloud" or bool(prior_cfg.get("mo_psi", False)):
        cloud_child = children.get("hrrr_cloud")
        if cloud_child is None:
            raise ValueError(
                "prior.alpha_source='cloud' needs the `hrrr_cloud` dataset child (cloud_cover) — "
                "add it to the dataset config (see meta_prior_terrain.yaml)"
            )
        if bool(cloud_child.get("normalize", False)):
            raise ValueError("the hrrr_cloud child must be normalize: false (the prior wants raw percent)")
        cloud_key = next(iter(cloud_child.data_vars))
        cloud_vars = list(next(iter(cloud_child.data_vars.values())))
        if "cloud_cover" not in cloud_vars:
            raise ValueError(f"hrrr_cloud child is missing cloud_cover (have {cloud_vars})")
        cloud_idx = cloud_vars.index("cloud_cover")
    extra_meta = prior_extra_meta_keys(cfg)

    def _t(vals):
        return torch.tensor(vals, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)

    # PER-VARIABLE as-mean (hybrid recipes): prior.as_mean_vars restricts the target
    # shift to a channel subset — e.g. ["t2m", "td"] shifts only the thermo channels
    # while the wind channels stay in obs − interp convention and keep the proven
    # phys.target=prior texture matching. Default (null) = every prediction channel.
    raw_amv = prior_cfg.get("as_mean_vars")
    if as_mean and raw_amv is not None and len(raw_amv) == 0:
        # An explicit [] silently resolving to ALL vars would invert the intent.
        raise ValueError("prior.as_mean_vars=[] would shift nothing — set prior.as_mean=false instead")
    as_mean_vars = list(raw_amv or pred_vars) if as_mean else []
    bad_amv = [v for v in as_mean_vars if v not in pred_vars]
    if bad_amv:
        raise ValueError(f"prior.as_mean_vars {bad_amv} not in prediction variables {pred_vars}")
    # Every listed var must be a channel the prior actually FILLS (u10/v10 always;
    # thermo channels only when the thermo prior is active) — shifting an unfilled
    # channel is identically zero: the physics would end up nowhere with no warning.
    _filled = {"u10", "v10"} | (set(thermo_pred) if thermo_active else set())
    inert_amv = [v for v in as_mean_vars if v not in _filled]
    if inert_amv:
        raise ValueError(
            f"prior.as_mean_vars {inert_amv} are not filled by the prior (filled: {sorted(_filled)}) — "
            "the shift would be identically zero for them"
        )
    as_mean_idx = [pred_vars.index(v) for v in as_mean_vars]
    as_mean_chan = torch.zeros(1, len(pred_vars), 1, 1, 1, device=device, dtype=torch.float32)
    if as_mean_idx:
        as_mean_chan[:, as_mean_idx] = 1.0

    # NO-WIND layout (phys_head without u10/v10 outputs, e.g. the [t2m, td] thermo-only arm): no wind channel to
    # de-normalize or encode, so the wind stats are neutral placeholders and uv_idx / hrrr_uv are None below.
    has_wind = {"u10", "v10"} <= set(pred_vars)
    if has_wind:
        hm, hs = _mean_std(str(hrrr_child.name), ["u10", "v10"])
        rm, rs = _mean_std(str(cfg.get("residual_stats_name", "stations_residual")), ["u10", "v10"])
    else:
        hm, hs, rm, rs = [0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]
    # Every hrrr channel's z-stats, in the stream's (== bg_lift's) channel order: phys_head.bg_input
    # z-scores the exact lift with the SAME stats the loader applied to the coarse `hrrr` stream.
    bgm, bgs = _mean_std(str(hrrr_child.name), hrrr_vars)
    em, es = _mean_std(str(terr_child.name), ["elevation"])
    # Thermo channel stats (per-var, NOT the isotropic wind funnel): hrrr de-norm for the
    # background + residual z-score for the target, keyed by variable name.
    thermo_bg_stats: dict[str, tuple[float, float]] = {}
    thermo_resid_stats: dict[str, tuple[float, float]] = {}
    if thermo_active:
        bg_vars = sorted(thermo_bg)
        bm, bs = _mean_std(str(hrrr_child.name), bg_vars)
        thermo_bg_stats = {v: (float(m), float(s)) for v, m, s in zip(bg_vars, bm, bs)}
        pv = sorted(thermo_prior_vars)
        tm, ts = _mean_std(str(cfg.get("residual_stats_name", "stations_residual")), pv)
        thermo_resid_stats = {v: (float(m), float(s)) for v, m, s in zip(pv, tm, ts)}
    # `prior.wind_mean`: "solve" (default) = the mesh wind prior; "background" = the wind mean
    # is the bicubic HRRR itself (zero wind residual), so only the thermo prior acts. Read by
    # prior_residual_core and by the physics-mean head (phys_head._wind_mean), which then
    # skip the solve.
    wind_mean = str(prior_cfg.get("wind_mean", "solve"))
    if wind_mean not in ("solve", "background", "wn"):
        raise ValueError(f"prior.wind_mean must be 'solve', 'background' or 'wn', got {wind_mean!r}")
    # prior.hybrid_fine: {WindPriorConfig field: value} overrides for a SECOND, structure-carrying wind
    # solve (e.g. mass-only, alpha 1, no per-pixel roughness); the delivered wind prior is that solve's
    # fine bands plus the main solve's coarse residual beyond prior.hybrid_octaves octaves (hybrid_wind).
    _hf = prior_cfg.get("hybrid_fine")
    hybrid_wn = isinstance(_hf, str) and _hf == "wn"  # fine bands from the WindNinja archive, not a solve
    if hybrid_wn:
        _hf = None
    elif isinstance(_hf, str):
        if _hf not in HYBRID_PRESETS:
            raise ValueError(f"prior.hybrid_fine={_hf!r}: unknown preset (have {sorted(HYBRID_PRESETS)})")
        _hf = dict(HYBRID_PRESETS[_hf])
    elif _hf:
        _hf = {str(k): v for k, v in cast(dict, OmegaConf.to_container(_hf, resolve=True)).items()}
    hybrid_fine: dict | None = _hf or None
    hybrid_octaves = int(prior_cfg.get("hybrid_octaves", 5))
    if hybrid_fine:
        _fields = {f.name for f in dataclasses.fields(WindPriorConfig)}
        _bad = sorted(set(hybrid_fine) - _fields)
        if _bad:
            raise ValueError(f"prior.hybrid_fine: unknown WindPriorConfig fields {_bad}")
        if wind_mean != "solve":
            raise ValueError("prior.hybrid_fine needs prior.wind_mean=solve (it splits the solved wind)")
        if str(prior_cfg.get("projection", "depth")) != "mesh" or str(hybrid_fine.get("projection", "mesh")) != "mesh":
            raise ValueError("prior.hybrid_fine: both solves must use projection=mesh")
    if hybrid_wn and wind_mean != "solve":
        raise ValueError("prior.hybrid_fine=wn needs prior.wind_mean=solve (it splits the solved wind)")
    # "wn" = the WindNinja archive's wind (a PHYSICAL u10/v10 dataset child, never a model stream)
    # replaces the wind prior (wind_mean=wn) or its fine bands (hybrid_fine=wn); thermo unchanged.
    wn_key = None
    if wind_mean == "wn" or hybrid_wn:
        wn_key = str(prior_cfg.get("wn_key", "wn"))
        wn_child = (cfg.dataset.get("datasets") or {}).get(wn_key)
        if wn_child is None:
            raise ValueError(f"prior.wind_mean=wn needs a `{wn_key}` dataset child (the WindNinja u10/v10 store)")
        wn_vars = [str(v) for v in next(iter(wn_child.data_vars.values()))]
        if (
            wn_vars != ["u10", "v10"]
            or bool(wn_child.get("normalize", False))
            or bool(wn_child.get("residualize", False))
        ):
            raise ValueError(
                f"prior.wind_mean=wn: the `{wn_key}` child must ship PHYSICAL [u10, v10] (normalize: false, "
                f"residualize: false), got vars={wn_vars} normalize={wn_child.get('normalize')!r} "
                f"residualize={wn_child.get('residualize')!r}"
            )
    # prior.halo_inputs (hrrr_registered only): every HRRR input the prior lifts starts from the
    # registered patch WITH its halo — the wind construction from bg_lift, the stability dtemp from
    # halo lifts of its conditioner streams — instead of re-lifting the bare core inside the prior,
    # whose edge band (~1.5 coarse cells) repeats the edge cells. Changes the prior (retrain).
    halo_inputs = bool(prior_cfg.get("halo_inputs", False))
    dtemp_halo = None
    if halo_inputs:
        if not bool(cfg.get("hrrr_registered", False)):
            raise ValueError("prior.halo_inputs needs hrrr_registered=true (the halo patches ship only then)")
        if float(prior_cfg.get("bg_prefilter", 0.0)) > 0.0:
            raise ValueError("prior.halo_inputs skips the coarse-side bg_prefilter (the wind starts already lifted)")
        if thermo_key is not None:
            raise ValueError("prior.halo_inputs supports the conditioner-sourced dtemp only, not the hrrr_thermo child")
        if dtemp_cond is not None:
            dtemp_halo = conditioner_dtemp_halo_keys(cfg)
            if dtemp_halo is None:
                raise ValueError("prior.halo_inputs: cannot resolve the conditioner children of t2m / skin_t")
    spec = {
        "halo_inputs": halo_inputs,
        "dtemp_halo": dtemp_halo,  # {t2m/skin_t: (batch sample key, channel)} for the halo lifts
        # prior.terrain_halo: the batch key of the terrain grown by the dh box half-width (None = off,
        # the bare-tile dh); prior_physics_inputs de-normalizes it into pin["ele_halo"]
        "terrain_halo_key": terrain_halo_key(cfg),
        "uv_idx": (pred_vars.index("u10"), pred_vars.index("v10")) if has_wind else None,
        "n_pred": len(pred_vars),
        "wind_mean": wind_mean,
        "wn_key": wn_key,
        "hybrid_fine": hybrid_fine,
        "hybrid_wn": hybrid_wn,
        "hybrid_octaves": hybrid_octaves,
        "hrrr_uv": (hrrr_vars.index("u10"), hrrr_vars.index("v10")) if has_wind else None,
        # model streams that are channel VIEWS of the hrrr child, concatenated back into the child's channel order for the
        # physics; None when the hrrr stream carries every child channel itself
        "hrrr_views": _hrrr_views(raw_model, len(hrrr_vars)),
        "hrrr_mean": _t(hm),
        "hrrr_std": _t(hs),
        "terrain_key": "terrain" if "terrain" not in raw_model.input_configs else None,
        "elev_idx": terr_vars.index("elevation"),
        "elev_mean": float(em[0]),
        "elev_std": float(es[0]),
        **_elev_nan_spec(cfg, terr_vars),
        "rough_key": rough_key,
        "rough_idx": [rough_vars.index(v) for v in ("z0", "d", "z0_coarse")] if rough_key else None,
        # Prior-only thermo child (None unless a dtemp-driven knob > 0). Physical Kelvin, no de-norm.
        "thermo_key": thermo_key,
        "cloud_key": cloud_key,
        "cloud_idx": cloud_idx,
        "thermo_idx": thermo_idx,
        "dtemp_t2m_hrrr": dtemp_t2m_hrrr,
        "dtemp_cond": dtemp_cond,  # {t2m/skin_t: (stream, idx, mean, std)} when read off the conditioners
        "coastal_key": coastal_key,
        "coastal_idx": coastal_idx,
        "upper_key": upper_key,
        "upper_idx": upper_idx,
        "landcover_key": landcover_key,
        "landcover_idx": landcover_idx,
        # THERMO prior channels (empty dicts when inactive): prediction/background indices,
        # per-var (mean, std) stats, and the ThermoPriorConfig (always present for callers
        # like calibrate_prior.py; consulted only when thermo_pred is non-empty).
        "thermo_pred": thermo_pred if thermo_active else {},
        # every variable the thermo prior computes ([] when inactive) — thermo_pred's keys
        "thermo_prior_vars": list(thermo_prior_vars) if thermo_active else [],
        # Names of the predicted (primary-stream) channels, in channel order — the per-variable
        # loss telemetry (phys_head.per_var_loss_diag) labels its keys with these.
        "pred_vars": list(pred_vars),
        "bg_norm": (_t([float(x) for x in bgm]), _t([float(x) for x in bgs])),
        "thermo_bg": thermo_bg,
        "thermo_bg_stats": thermo_bg_stats,
        "thermo_resid_stats": thermo_resid_stats,
        "tcfg": tcfg,
        # TRAINING-ONLY thermo over-drive (the `gain` analogue for the scalar channels):
        # scales the thermo residual's STRUCTURE around its z-score constant −mean/std, so
        # the bias baseline the target convention carries is not inflated. Calibration
        # (prior_residual_core) never sees it.
        "thermo_gain": thermo_gain,
        # PRIOR-AS-MEAN (Stage 3): the residual target is re-centered on the prior at
        # station cells (train step + eval paths); consumers add the prior back before
        # de-residualizing. Uses the interp-based z-stats table unchanged (a sigma'
        # recompute is a later refinement — train and val stay self-consistent).
        "as_mean": as_mean,
        # Channel subset the shift applies to: names, indices, and a (1,C,1,1,1) 0/1
        # mask — every shift consumer multiplies the prior residual by this mask
        # (compute_prior_shift), so non-listed channels stay interp-convention.
        "as_mean_vars": as_mean_vars,
        "as_mean_idx": as_mean_idx,
        "as_mean_chan": as_mean_chan,
        # Multi-hour coarse window (forecast_corrector.window_hours > 1): the physics and every
        # single-frame consumer take this frame of the hrrr / aux streams (None = legacy: no cut).
        "ref_frame": OmegaConf.select(cfg, "forecast_corrector.ref_frame", default=None),
        "resid_mean": _t(rm),
        "resid_std": _t(rs),
        "dx": float(terr_child.grid_res_m),
        "upsample_mode": str(cfg.get("residual_mode", "nearest")),
        # hrrr_registered: the wind / thermo background is the batch's exact residual baseline
        # (`bg_lift`, physical, target grid) — the SAME field the residual target subtracted —
        # instead of a second upsample of the cropped coarse stream.
        "exact_bg": bool(cfg.get("hrrr_registered", False)),
        # hrrr_wind_frame: "earth" = the batch winds are earth-relative
        # and the wind physics rotates them to the grid frame for the solve and back, using each
        # sample's centre longitude (batch["lon"], shipped by prior_extra_meta_keys).
        "wind_frame": cfg_wind_frame(cfg),
        # TRAINING-ONLY reference over-drive (texture_gain analogue): scales the prior
        # RESIDUAL amplitude the phys loss matches, WITHOUT touching calibration (which
        # fits the physics to station truth at gain 1). The winning target=sims recipe
        # over-drove WindNinja by texture_gain=2.5 because the raw reference was
        # under-textured vs station residuals; the deterministic prior is smoother still.
        "gain": float(prior_cfg.get("gain", 1.0)),
        # PRIOR HIGH-PASS: number of COARSEST a-trous octaves removed from the residual
        # (compute_prior_residual; knob doc in configs/prior_terrain.yaml). 0 = off,
        # byte-identical. Calibration (prior_residual_core) always sees the raw physics.
        "hipass_bands": int(prior_cfg.get("hipass_bands", 0)),
        # PRIOR FINE-BAND STRUCTURE GAIN: amplify ONLY the struct_gain_bands FINEST a-trous
        # octaves of the WIND residual (compute_prior_residual; knob doc in
        # configs/prior_terrain.yaml). 1.0 (default) = off/identity, byte-identical. Raises
        # sub-grid gradient amplitude (structure-function S-ratio) without touching the
        # coarse/mean band that carries station skill. Calibration (prior_residual_core)
        # always sees the raw physics.
        "struct_gain": float(prior_cfg.get("struct_gain", 1.0)),
        "struct_gain_bands": int(prior_cfg.get("struct_gain_bands", 2)),
        # Metadata keys the loader must ship for the diurnal term (empty unless diurnal_c>0).
        # run() forwards these to build_loader(extra_meta_keys=...).
        "extra_meta_keys": extra_meta,
        "cfg": pcfg,
    }
    if verbose:
        print(
            f"[prior] GPU-side physics target: uv_idx={spec['uv_idx']} dx={spec['dx']}m "
            f"upsample={spec['upsample_mode']} H0={pcfg.H0} dT0={pcfg.stab_dT0} "
            f"thermo_child={'on' if thermo_key else 'off'} gain={spec['gain']} "
            f"— calibrate the scalars before trusting them"
        )
        if thermo_active:
            print(
                f"[prior] THERMO prior on {sorted(thermo_pred)}: gamma_t={tcfg.gamma_t} "
                f"gamma_t_stab={tcfg.gamma_t_stab} gamma_td={tcfg.gamma_td} gamma_td_up={tcfg.gamma_td_up} "
                f"l_coarse={tcfg.l_coarse}m td_cap={tcfg.td_cap} "
                f"— calibrate with scripts/calibrate_prior.py --fit-thermo [--fit-thermo-stab --night | --fit-coastal]"
            )
    return spec


def compute_prior_residual(spec: dict, batch: dict, cond_streams: dict, *, apply_gain: bool = True) -> torch.Tensor:
    """The physics prior as a MODEL-z residual target ``(B, C_pred, T, H, W)``:
    wind channels carry the z-scored ``(prior − upsampled HRRR)``; t2m/td
    channels carry the THERMO prior residual when the recipe predicts them
    (``spec['thermo_pred']``); any remaining channels are 0 (mirroring the
    station target's unsupervised fill, so they drop out of the phys error).
    Detached — it is a reference, not a trainable path. Inputs are the batch's
    OWN streams, so crops/flips are consistent by construction; the
    elevation-based ∇h inside the physics keeps the diurnal/JH/lapse terms
    flip-safe (the terrain-normal channels are NOT sign-flipped by
    StreamRandomFlip — never derive slopes from them)."""
    with torch.no_grad():
        r = prior_residual_core(spec, batch, cond_streams, spec["cfg"])
        gain = float(spec.get("gain", 1.0)) if apply_gain else 1.0
        if gain != 1.0:
            # the gain is the WIND-texture over-drive —
            # it must not inflate the thermo channels' calibrated amplitudes.
            r[:, list(spec["uv_idx"] or ())] *= gain
        tgain = float(spec.get("thermo_gain", 1.0)) if apply_gain else 1.0
        if tgain != 1.0:
            # thermo over-drive. The thermo residual is
            # (prior - interp)/sigma — zero-centered under the no-mean-subtraction
            # convention — so scaling the raw channel scales exactly the structure.
            for _var, ci in (spec.get("thermo_pred") or {}).items():
                r[:, ci] *= tgain
        j_hp = int(spec.get("hipass_bands", 0))
        if j_hp > 0 and spec.get("uv_idx") is not None:
            # PRIOR HIGH-PASS (prior.hipass_bands, configs/prior_terrain.yaml): subtract the
            # coarse a-trous residual beyond the j_hp finest octaves — HRRR already owns its
            # own scales, and the bicubic background the prior modulates leaks blocky coarse
            # energy the prior must not re-assert, so the target keeps ONLY sub-grid structure
            # (the j_hp detail bands; they telescope, so subtracting the coarse residual IS
            # keeping their sum). Applied AFTER the gains — the over-drives scale exactly the
            # structure that survives — and inherited by compute_prior_shift by design: the
            # as-mean baseline and the matching reference both become sub-grid-only. Tiny
            # crops skip silently (fineband_energy-style guard; the coarsest octave's reflect
            # pad needs 2^j_hp px of room). Restricted to spec["uv_idx"] (WIND) channels — mirror
            # struct_gain below: a hybrid as_mean_vars=[t2m,td] + hipass_bands>0 run must NOT gut
            # the thermo channels' coarse-lapse baseline (HRRR owns the coarse scales only for the
            # wind residual the prior modulates). Wind-only recipes see identical behavior.
            uv = list(spec["uv_idx"] or ())
            b_, c_, t_, h_, w_ = r.shape
            if min(h_, w_) >= max(16, 2 ** (j_hp + 1)):
                w_res = r[:, uv]  # (B, n_uv, T, H, W)
                nb = w_res.shape[1]
                coarse = atrous_bands(w_res.reshape(b_ * nb * t_, 1, h_, w_), j_hp)[-1]
                r[:, uv] = w_res - coarse.reshape(w_res.shape)
        sg = float(spec.get("struct_gain", 1.0)) if apply_gain else 1.0
        sg_j = int(spec.get("struct_gain_bands", 2))
        if sg != 1.0 and sg_j > 0 and spec.get("uv_idx") is not None:
            # PRIOR FINE-BAND STRUCTURE GAIN (prior.struct_gain / prior.struct_gain_bands,
            # configs/prior_terrain.yaml): amplify ONLY the sub-grid a-trous octaves of the
            # WIND residual. The station-pair structure-function arbiter shows the prior's
            # gradients are correctly PLACED but too SMOOTH (S-ratio ~1/5-2/3 of WindNinja's)
            # — the physics knobs add coarse-coupled structure, not fine-band amplitude, and
            # station skill is ~decoupled from fine amplitude, so we scale up the finest sg_j
            # octaves alone. Decompose the wind residual FINE->coarse (bands telescope to the
            # input), multiply the sg_j finest octaves by sg, and reconstruct (sum all bands):
            #   r_out = r + (sg - 1) * (sum of the sg_j finest octaves)
            # so the coarse/mean band that carries station skill is left byte-untouched.
            # Applied to spec["uv_idx"] channels only (never the thermo channels), AFTER the
            # gains/hipass — the exact structure that survives is what gets amplified. Tiny
            # crops skip silently (same fineband_energy-style guard as hipass; the coarsest
            # octave's reflect pad needs 2^sg_j px of room).
            uv = list(spec["uv_idx"] or ())
            b_, c_, t_, h_, w_ = r.shape
            if min(h_, w_) >= max(16, 2 ** (sg_j + 1)):
                w_res = r[:, uv]  # (B, n_uv, T, H, W)
                nb = w_res.shape[1]
                bands = atrous_bands(w_res.reshape(b_ * nb * t_, 1, h_, w_), sg_j)
                recon = torch.zeros_like(bands[-1])
                for _j, _d in enumerate(bands):
                    recon = recon + (sg * _d if _j < sg_j else _d)
                r[:, uv] = recon.reshape(w_res.shape)
        return r


def compute_prior_shift(spec: dict, batch: dict, cond_streams: dict) -> torch.Tensor:
    """The AS-MEAN target shift field: the CALIBRATED prior residual (gains are
    matching-loss reference over-drives — never part of the baseline the target is
    re-centered on) masked to the ``prior.as_mean_vars`` channels. Every shift
    consumer (train step, eval paths, figure add-back) goes through this, so a
    per-variable hybrid (thermo shifted, wind matched) stays consistent everywhere."""
    return compute_prior_residual(spec, batch, cond_streams, apply_gain=False) * spec["as_mean_chan"]


def _exact_bg_field(batch: dict, hw: tuple[int, int]) -> torch.Tensor:
    """The batch's exact residual baseline ``bg_lift`` ``(B, C, T, H, W)`` (physical units, the
    target grid; channels in the residual background's variable order). Raises when absent —
    under hrrr_registered a silent fallback would reintroduce the two-lift mismatch."""
    bg = batch.get("bg_lift")
    if not isinstance(bg, torch.Tensor):
        raise KeyError("hrrr_registered needs `bg_lift` in the batch (build_loader(hrrr_registered=True) ships it)")
    if tuple(bg.shape[-2:]) != tuple(hw):
        raise ValueError(f"bg_lift is {tuple(bg.shape[-2:])}, expected the target grid {tuple(hw)}")
    return bg.float()


def _derived_background(
    cfg: DictConfig,
    target: torch.Tensor,
    source_variables: tuple[str, ...],
    batch: dict,
    cond_streams: dict,
    *,
    ph_out: dict | None = None,
) -> tuple[torch.Tensor | None, bool]:
    """Select the endpoint loss's residual baseline and whether it is normalized.

    Registered residual targets subtract the loader's physical ``bg_lift``. Re-lifting
    the coarse conditioner changes absolute wind direction and therefore speed error,
    even though the same incorrect offset would be added to prediction and target.
    The wind-only physics-head codec keeps its own baseline.
    """
    fallback = cond_streams.get(cfg.get("residual_bg_stream", "hrrr"))
    if (
        cfg.get("target_mode") != "residual"
        or not bool(cfg.get("hrrr_registered", False))
        or (ph_out is not None and source_variables == ("u10", "v10"))
    ):
        return fallback, True
    bg = _exact_bg_field(batch, (int(target.shape[-2]), int(target.shape[-1])))
    bg_key = str(cfg.get("residual_hrrr_key", "lr"))
    bg_variables = next(
        (
            list(child.data_vars[bg_key])
            for child in (OmegaConf.select(cfg, "dataset.datasets") or {}).values()
            if bg_key in (child.get("data_vars") or {})
        ),
        [],
    )
    if not set(source_variables) <= set(bg_variables) or len(bg_variables) != bg.shape[1]:
        raise ValueError("derived registered background variables must describe bg_lift and contain every target")
    indices = [bg_variables.index(variable) for variable in source_variables]
    if indices != list(range(bg.shape[1])):
        bg = bg[:, indices]
    from vernier.data.fm_loader import select_frames

    bg = select_frames(bg, int(target.shape[-3]), OmegaConf.select(cfg, "forecast_corrector.ref_frame"))
    if bg.shape != target.shape:
        raise ValueError(f"derived bg_lift shape {tuple(bg.shape)} does not match target {tuple(target.shape)}")
    return bg, False


# prior.hybrid_fine presets (a plain name survives every launcher's shell quoting; a {...} dict does not)
HYBRID_PRESETS: dict[str, dict[str, Any]] = {
    "mass": {"momentum_iters": 0, "momentum_drag": 0.0},
    "mass_norough": {"momentum_iters": 0, "momentum_drag": 0.0, "rough_gamma": 0.0},
}


def hybrid_wind(
    u_c: torch.Tensor, v_c: torch.Tensor, u_f: torch.Tensor, v_f: torch.Tensor, octaves: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``prior.hybrid_fine``: the fine solve ``(u_f, v_f)`` with its coarse a-trous residual (beyond
    ``octaves`` octaves, i.e. > 2**octaves px) replaced by the main solve's ``(u_c, v_c)`` — the main
    solve keeps the speed level (the momentum drag's bias fix), the fine solve supplies the structure.
    ``(B, T, H, W)`` physical m/s in and out; tiles smaller than the cutoff pass the main solve through.
    ``octaves <= 0`` delivers the fine solve alone (e.g. the mass-only prior on a recipe whose run
    config pins the fsmom2 solver)."""

    if int(octaves) <= 0:
        return u_f, v_f
    b, t, h, w = u_c.shape
    if min(h, w) < 2 ** (int(octaves) + 1):
        return u_c, v_c

    def _lp(x: torch.Tensor) -> torch.Tensor:
        return atrous_bands(x.reshape(b * t, 1, h, w).float(), int(octaves))[-1].reshape(b, t, h, w)

    return u_f + _lp(u_c - u_f), v_f + _lp(v_c - v_f)


def windninja_wind(
    wn: torch.Tensor, u_bg: torch.Tensor, v_bg: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``prior.wind_mean=wn``: the WindNinja pair ``wn`` ``(B, 2, T, H, W)`` [m/s] where the archive
    covers a cell, the interpolated background ``u_bg``/``v_bg`` ``(B, T, H, W)`` elsewhere. The
    extras path zero-fills cells outside coverage, so a cell is covered only where the pair is
    finite and not exactly (0, 0). Returns ``(u, v, covered)``."""
    cov = torch.isfinite(wn).all(1) & (wn.abs().sum(1) > 0)
    w0 = torch.nan_to_num(wn[:, 0])
    w1 = torch.nan_to_num(wn[:, 1])
    return torch.where(cov, w0, u_bg), torch.where(cov, w1, v_bg), cov


def prior_physics_inputs(spec: dict, batch: dict, cond_streams: dict, pcfg) -> dict:
    """De-normalize the batch into the PHYSICAL-unit inputs the wind physics reads —
    terrain elevation [m], the HRRR wind pair [m/s] both raw and interpolated to the fine
    grid, the optional thermo/cloud children,
    and the solar meta — as one dict.

    Shared by :func:`prior_residual_core` (the loss-target / as-mean prior) and the
    physics head's :func:`vernier.phys_head.phys_inputs`, so the two can never disagree about
    what the physics is fed. Purely a de-normalization + alignment step: no physics runs
    here, and every gradient path stays intact for calibration.

    Returns ``hrrr``/``uv`` alongside the derived fields because the thermo branch needs
    the raw normalized conditioner (the 4-channel recipe reads its t2m from there).
    ``uv`` is the wind AS SHIPPED (coarse under the native-grid recipes, already-fine
    under ``upsample_hrrr``); ``u_bg``/``v_bg`` are always on the fine grid ``(h, w)``."""
    from vernier.data.fm_loader import select_frames
    from vernier.physics import upsample_hw

    terr = (cond_streams["terrain"] if "terrain" in cond_streams else batch["terrain"]).float()
    h, w = int(terr.shape[-2]), int(terr.shape[-1])
    ele = _elev_m(terr, spec)  # (B, T_t, H, W) physical m (NaN ocean -> 0 m under prior.elev_nan_sea_level)
    # prior.terrain_halo: the same terrain grown by the dh box half-width (None when off)
    ele_halo = terrain_halo_elevation(batch, spec.get("terrain_halo_key"), spec)
    # The physics runs on the fine grid's frames: a multi-hour coarse window is cut to the terrain
    # stream's T at the reference frame (forecast_corrector.ref_frame), like every single-frame consumer.
    _ref, _t_fine = spec.get("ref_frame"), int(terr.shape[2])  # terrain is (B, C, T, H, W): T is dim 2
    _views = spec.get("hrrr_views")
    hrrr_src = torch.cat([cond_streams[n] for n in _views], dim=1) if _views else cond_streams["hrrr"]
    hrrr = select_frames(hrrr_src.float(), _t_fine, _ref)
    mode = spec["upsample_mode"]
    t_cond = int(hrrr.shape[2])  # the conditioner's frame count (= the wind pair's T); the thermo children align to it
    if spec.get("hrrr_uv") is None:  # NO-WIND layout: no wind to de-normalize, construct or lift
        uv = u_bg = v_bg = None
    else:
        uv = hrrr[:, list(spec["hrrr_uv"])] * spec["hrrr_std"] + spec["hrrr_mean"]  # (B, 2, T, h, w) physical m/s
    if uv is None:
        pass
    elif spec.get("exact_bg"):
        bg = _exact_bg_field(batch, (h, w))
        u_bg, v_bg = bg[:, spec["hrrr_uv"][0]], bg[:, spec["hrrr_uv"][1]]
    else:
        u_bg = uv[:, 0] if uv.shape[-2:] == (h, w) else upsample_hw(uv[:, 0], (h, w), mode)
        v_bg = uv[:, 1] if uv.shape[-2:] == (h, w) else upsample_hw(uv[:, 1], (h, w), mode)
    # prior.halo_inputs: the wind construction starts from the halo-lifted bg_lift itself (fine
    # input folds the construction's interpolation to identity) instead of the bare coarse core.
    uv_construct = (
        torch.stack([u_bg, v_bg], dim=1) if spec.get("halo_inputs") and u_bg is not None and v_bg is not None else None
    )

    # Prior-only thermo (physical Kelvin; coarse children ship native — the physics lifts
    # them). Present only when a dtemp knob > 0; the priors ignore both when off. The t2m
    # side of dtemp comes from the thermo child when it carries t2m (ti >= 0, the 2-channel
    # wind recipe) or from the DE-NORMALIZED hrrr conditioner (the 4-channel recipe, where
    # the disjoint-source-vars rule forbids a second t2m from the same store).
    def _align_t(x: torch.Tensor, t_ref: int, who: str) -> torch.Tensor:
        """Center-crop a NATIVE-shipped coarse child's T to the conditioner's — the ±1 HRRR
        temporal-edge slack is absorbed by fit_shape for model streams but by nobody for
        native extras, and an unaligned T would crash the broadcast on rare edge-window
        batches. T=1 passes through (broadcasts). Shared by every coarse HRRR child; adding
        one without calling this is a latent edge-window crash."""
        t_x = int(x.shape[1])
        if t_x in (t_ref, 1):
            return x
        if t_x > t_ref:
            if _ref is not None:  # multi-hour window: the reference frame, like the conditioner
                return select_frames(x, t_ref, _ref, dim=1)
            o = (t_x - t_ref) // 2
            return x[:, o : o + t_ref]
        raise ValueError(f"{who} child has T={t_x} < conditioner T={t_ref} (and != 1)")

    t2m = skin_t = None
    tk = spec.get("thermo_key")
    if tk is not None and tk in batch:
        t_ref = t_cond
        thermo = batch[tk].float()
        ti, si = spec["thermo_idx"]
        skin_t = _align_t(thermo[:, si], t_ref, "hrrr_thermo")
        if ti >= 0:
            t2m = _align_t(thermo[:, ti], t_ref, "hrrr_thermo")
        else:
            hi, tm_m, tm_s = spec["dtemp_t2m_hrrr"]
            t2m = hrrr[:, hi] * tm_s + tm_m
        # NaN-hole guard: coarse extras ship zero-filled with a companion finite mask
        # when the store has holes. skin_t=0 K there would give dtemp ~ +290 K and
        # saturate every dtemp-driven term — pin skin_t to the t2m used for dtemp at
        # invalid cells instead, so dtemp is exactly 0 and the stability/cold-pool/lc
        # terms are inert at holes.
        if (_thm := batch.get(f"{tk}_mask")) is not None:
            valid = _thm[:, si] if ti < 0 else _thm[:, si] & _thm[:, ti]
            skin_t = torch.where(_align_t(valid.bool(), t_ref, "hrrr_thermo"), skin_t, t2m)
    elif (_dc := spec.get("dtemp_cond")) is not None:
        # Conditioner-sourced dtemp (the forecast store under hrrr_fc): de-normalize t2m and
        # skin_t off the model streams. The loader zero-fills store holes and T padding after
        # normalization (z == 0, i.e. the variable's mean), and a raw 0 K fill de-normalizes
        # to ~0 K — pin skin_t to t2m at either so dtemp is exactly 0 and every stability
        # term is inert there.
        def _z(var: str) -> torch.Tensor:
            _stream, _idx, _m, _s = _dc[var]
            src = hrrr if _stream == "hrrr" else select_frames(cond_streams[_stream].float(), _t_fine, _ref)
            return src[:, _idx]

        def _from_stream(var: str) -> torch.Tensor:
            _stream, _idx, _m, _s = _dc[var]
            # hrrr: already frame-cut, in child channel order; any other conditioner (hrrr_cond)
            # is cut to the fine grid's frames at the reference frame the same way — a
            # multi-hour window would otherwise carry T frames into dtemp and the thermo prior
            return _z(var) * _s + _m

        _filled = (_z("t2m") == 0) | (_z("skin_t") == 0)
        if (_dh := spec.get("dtemp_halo")) is None:
            t2m = _from_stream("t2m")
            skin_t = _from_stream("skin_t")
            skin_t = torch.where((skin_t > 100.0) & ~_filled, skin_t, t2m)
        else:
            # prior.halo_inputs: the same two fields lifted WITH their registered halo (raw physical
            # patches shipped as `<key>_halo`), so near the crop edges the stability term reads the
            # real neighbouring cells; already-fine fields pass through the stages' own lift.
            from vernier.data.transforms import lift_halo

            def _halo_fine(var: str) -> torch.Tensor:
                key, idx = _dh[var]
                fp = batch.get(f"{key}_fine")  # hrrr_lift: single_step: already on the (h, w) grid
                if isinstance(fp, torch.Tensor):
                    if tuple(fp.shape[-2:]) != (h, w):
                        raise ValueError(f"{key}_fine is {tuple(fp.shape[-2:])}, the prior grid is {(h, w)}")
                    return _align_t(fp.float()[:, idx], t_cond, f"{key}_fine")
                hp = batch.get(f"{key}_halo")
                if not isinstance(hp, torch.Tensor):
                    raise KeyError(f"prior.halo_inputs needs `{key}_halo` in the batch (hrrr_registered ships it)")
                halo = (int(hp.shape[-1]) - int(cond_streams[_dc[var][0]].shape[-1])) // 2
                return _align_t(lift_halo(hp.float()[:, idx], halo, (h, w), mode), t_cond, f"{key}_halo")

            t2m = _halo_fine("t2m")
            skin_t = _halo_fine("skin_t")
            # the halo patches hold the plane mean at holes: pin skin_t to t2m there, as above
            _fill_f = F.interpolate(_filled.float(), size=(h, w), mode="nearest") > 0
            _fill_f = _align_t(_fill_f, int(t2m.shape[1]), "dtemp holes")
            skin_t = torch.where((skin_t > 100.0) & ~_fill_f, skin_t, t2m)
    # WN cloud-alpha child (Path A component 1): raw HRRR cloud cover (percent),
    # native/coarse — compute_wind_prior upsamples. Zero-filled holes read as
    # clear sky (cc=0), the conservative neutral-to-unstable day assumption.
    cloud = None
    ck = spec.get("cloud_key")
    if ck is not None and ck in batch:
        # Native coarse child: align its T to the conditioner's like the thermo / upper children —
        # a multi-hour window (or a store-edge window one frame short) would otherwise broadcast
        # T frames into the prior and hand every downstream consumer a multi-frame field.
        cloud = _align_t(batch[ck].float()[:, spec.get("cloud_idx", 0)], t_cond, "hrrr_cloud")
    # UPPER-AIR child (u80/v80/blh): the veering column and the PBLH-driven lid. Native/coarse
    # — compute_wind_prior upsamples with the run's residual_mode, the same as the surface level.
    # hrrr_wind_frame=earth: every wind above is earth-relative; the physics rotates it to the grid
    # frame for the construction / solve and back, by the sample's centre-longitude angle
    # a_c = n·(lon_c − LoV). Across a tile the exact per-pixel angle differs from a_c by
    # n·Δλ (≈ 0.06° at 144 px x 100 m, 50° N; ≤ 0.25° for any tile up to ~55 km wide).
    rotation = None
    if spec.get("wind_frame", "grid") == "earth":
        from vernier.data.wind_frame import WindRotation

        if "lon" not in batch:
            raise KeyError(
                "hrrr_wind_frame=earth: the wind physics needs the per-sample centre `lon` in the batch "
                "(callers pass extra_meta_keys=prior_extra_meta_keys(cfg) to build_loader)"
            )
        rotation = WindRotation.from_lon(batch["lon"].reshape(-1).to(terr.device))
    u_up = v_up = blh = None
    uk = spec.get("upper_key")
    if uk is not None and uk in batch:
        _up = batch[uk].float()
        _ui = spec.get("upper_idx") or {}
        _um = batch.get(f"{uk}_mask")
        _tu = t_cond
        if "u80" in _ui:
            u_up = _align_t(_up[:, _ui["u80"]], _tu, "hrrr_upper")
            v_up = _align_t(_up[:, _ui["v80"]], _tu, "hrrr_upper")
            # NaN-hole guard (mirrors the thermo child): coarse extras ship zero-filled with a
            # companion finite mask. A 0 m/s upper level is NOT neutral here — it would read as
            # total wind reversal aloft and invent veer. Fall back to the surface wind at holes,
            # which makes the column merely unsheared rather than wrong. NB the fill must be the
            # COARSE background (uv), not the upsampled u_bg — this child ships NATIVE 3 km and
            # mixing the two grids is a broadcast error, not a silent bias.
            if _um is not None and uv is not None:
                ok = _align_t((_um[:, _ui["u80"]] & _um[:, _ui["v80"]]).bool(), _tu, "hrrr_upper")
                u_up = torch.where(ok, u_up, uv[:, 0])
                v_up = torch.where(ok, v_up, uv[:, 1])
        if "blh" in _ui:
            blh = _align_t(_up[:, _ui["blh"]], _tu, "hrrr_upper")
            # blh = 0 at a hole would clamp the lid to h0_blh_min for that sample. Use the
            # batch's finite median instead, so a hole gets a typical lid, not the floor.
            if _um is not None:
                ok = _align_t(_um[:, _ui["blh"]].bool(), _tu, "hrrr_upper")
                if not bool(ok.all()):
                    fill = blh[ok].median() if bool(ok.any()) else torch.zeros((), device=blh.device)
                    blh = torch.where(ok, blh, fill)
    meta = None
    # Type-based gate mirroring compute_wind_prior's zenith_on: a TENSOR diurnal_c
    # (calibration) ships meta even at value 0 so gradient flow survives. The WN
    # cloud-alpha needs the same solar meta (zenith).
    if str(getattr(pcfg, "alpha_source", "fixed")) in ("cloud", "learned") or bool(getattr(pcfg, "mo_psi", False)):
        meta = {k: batch[k].float().view(-1, 1, 1, 1) for k in ("lat", "lon", "doy", "hour")}
        # The loader ships hour/doy as LOCAL MEAN SOLAR time (dataset.convert_to_local_solar_time
        # = UTC + lon/15 h), but cos_solar_zenith RE-APPLIES lon/15 to get solar time — so hand it
        # back the UTC hour to avoid double-counting longitude (up to ~8 h of phase error). doy feeds
        # only the slowly varying declination, so the sub-day UTC shift is negligible; leave it.
        meta["hour"] = (meta["hour"] - meta["lon"] / 15.0) % 24.0
    # prior.wind_mean=wn: the WindNinja wind (physical m/s, the `wn` child) replaces the wind
    # prior. The extras path zero-fills cells outside the archive's coverage, so a cell counts
    # as covered only where the pair is finite and not exactly (0, 0); uncovered cells fall back
    # to the interpolated background (zero wind residual there). `wn_uv` = (u, v, covered).
    wn_uv = None
    if spec.get("wind_mean", "solve") == "wn" or spec.get("hybrid_wn"):
        wk = spec["wn_key"]
        if u_bg is None or v_bg is None:
            raise ValueError("prior.wind_mean=wn / hybrid_fine=wn need the wind channels (this layout has none)")
        if wk not in batch:
            raise KeyError(
                f"prior.wind_mean=wn needs the `{wk}` child in the batch (prior_extra_dataset_keys ships it)"
            )
        wn = batch[wk].float()  # (B, 2, T_w, H, W) physical u10/v10
        if tuple(wn.shape[-2:]) != (h, w):
            raise ValueError(f"`{wk}` child is {tuple(wn.shape[-2:])}, expected the target grid {(h, w)}")
        t_ref = int(u_bg.shape[1])
        wn = torch.stack([_align_t(wn[:, 0], t_ref, wk), _align_t(wn[:, 1], t_ref, wk)], 1)
        wn_uv = windninja_wind(wn, u_bg, v_bg)
    return {
        "wn_uv": wn_uv,
        "t_cond": t_cond,
        "hw": (h, w),
        "ele": ele,
        "ele_halo": ele_halo,
        "hrrr": hrrr,
        "uv": uv,
        # what the wind construction starts from: the coarse HRRR pair, or bg_lift under prior.halo_inputs
        "uv_lr": uv if uv_construct is None else uv_construct,
        "u_bg": u_bg,
        "v_bg": v_bg,
        "t2m": t2m,
        "skin_t": skin_t,
        "cloud": cloud,
        "u_up": u_up,
        "v_up": v_up,
        "blh": blh,
        "meta": meta,
        "mode": mode,
        "rotation": rotation,  # earth<->grid WindRotation under hrrr_wind_frame=earth, else None
    }


def thermo_prior_fields(spec: dict, batch: dict, pin: dict, tcfg=None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{var: (prior_K, background_K)}`` on the fine grid for the recipe's thermo prediction
    channels (t2m / td; vernier.physics.thermo) — empty when the thermo prior is inactive.

    ``pin`` is :func:`prior_physics_inputs`' dict. The background is the de-normalized hrrr
    conditioner lifted with the run's ``residual_mode`` (the residual target's own baseline),
    so ``prior - background`` is the prior's physical shift. Shared by
    :func:`prior_residual_core` (the loss-target / as-mean prior) and the physics head's
    thermo MEAN (:func:`vernier.phys_head.predict_phys_head`), so the two can never disagree
    about what the thermo physics is fed — the same contract as :func:`prior_physics_inputs`.
    ``tcfg`` overrides ``spec["tcfg"]`` (scripts/calibrate_prior.py passes grad tensors)."""
    from vernier.physics import compute_thermo_prior, upsample_hw

    tp = spec.get("thermo_prior_vars", list(spec.get("thermo_pred") or {}))
    if not tp:
        return {}
    tcfg = tcfg if tcfg is not None else spec["tcfg"]
    (h, w), mode, hrrr, ele = pin["hw"], pin["mode"], pin["hrrr"], pin["ele"]
    bg_map, bg_stats = spec["thermo_bg"], spec["thermo_bg_stats"]

    exact = _exact_bg_field(batch, (h, w)) if spec.get("exact_bg") else None

    def _bg(var: str):
        """De-normalized physical-K background lifted to the fine grid, or None."""
        if var not in bg_map:
            return None
        if exact is not None:  # hrrr_registered: the residual target's own baseline
            return exact[:, bg_map[var]]
        m, s = bg_stats[var]
        x = hrrr[:, bg_map[var]] * s + m
        return x if x.shape[-2:] == (h, w) else upsample_hw(x, (h, w), mode)

    t_bg, td_bg = _bg("t2m"), _bg("td")
    # prior.terrain_halo: dh from the haloed terrain (the strata's dh); else compute_thermo_prior's own
    dh = None
    if pin.get("ele_halo") is not None:
        dh = terrain_elevation_anomaly(ele, float(spec["dx"]), float(tcfg.l_coarse), pin["ele_halo"])
    t_p, td_p = compute_thermo_prior(
        t_bg,
        td_bg,
        ele,
        hw=(h, w),
        dx=spec["dx"],
        cfg=tcfg,
        upsample_mode=mode,
        t2m=pin["t2m"],
        skin_t=pin["skin_t"],
        dh=dh,
    )
    return {
        var: (p, b)
        for var, p, b in (("t2m", t_p, t_bg), ("td", td_p, td_bg))
        if var in tp and p is not None and b is not None
    }


def prior_residual_core(spec: dict, batch: dict, cond_streams: dict, pcfg, tcfg=None) -> torch.Tensor:
    """Differentiable core of :func:`compute_prior_residual` with an explicit
    :class:`WindPriorConfig` (and optionally a :class:`ThermoPriorConfig` —
    defaults to ``spec['tcfg']``) — scripts/calibrate_prior.py calls this WITH
    grad and tensor-valued calibrated scalars; training wraps it in no_grad
    above."""
    from vernier.physics import compute_wind_prior

    pin = prior_physics_inputs(spec, batch, cond_streams, pcfg)
    (h, w), mode = pin["hw"], pin["mode"]
    ele, u_bg, v_bg = pin["ele"], pin["u_bg"], pin["v_bg"]  # hrrr is read by thermo_prior_fields
    t2m, skin_t, meta = pin["t2m"], pin["skin_t"], pin["meta"]

    if spec.get("uv_idx") is None:  # NO-WIND layout: only the thermo channels below
        u_p = v_p = None
    elif spec.get("wind_mean", "solve") == "background":
        # thermo-only prior: the wind mean is the interpolated background (zero residual)
        u_p, v_p = u_bg, v_bg
    elif spec.get("wind_mean", "solve") == "wn":
        # WindNinja as the wind prior (background where the archive has no data)
        u_p, v_p = pin["wn_uv"][0], pin["wn_uv"][1]
    else:
        kw = dict(
            hw=(h, w), dx=spec["dx"], upsample_mode=mode, meta=meta, t2m=t2m, skin_t=skin_t,
            rotation=pin["rotation"], elevation_halo=pin.get("ele_halo"),
        )  # fmt: skip
        u_p, v_p = compute_wind_prior(u_bg, v_bg, ele, cfg=pcfg, **kw)
        if spec.get("hybrid_wn"):
            # fine bands from the WindNinja archive (background where it has no data)
            u_p, v_p = hybrid_wind(u_p, v_p, pin["wn_uv"][0], pin["wn_uv"][1], spec["hybrid_octaves"])
        elif spec.get("hybrid_fine"):
            cfg_f = dataclasses.replace(pcfg, **spec["hybrid_fine"])
            u_f, v_f = compute_wind_prior(u_bg, v_bg, ele, cfg=cfg_f, **kw)
            u_p, v_p = hybrid_wind(u_p, v_p, u_f, v_f, spec["hybrid_octaves"])
    if u_p is None:
        b, t_dim = int(ele.shape[0]), int(pin["t_cond"])
        out = ele.new_zeros(b, spec["n_pred"], t_dim, h, w, dtype=torch.float32)
    else:
        r_u = (u_p - u_bg - spec["resid_mean"][0, 0]) / spec["resid_std"][0, 0]
        r_v = (v_p - v_bg - spec["resid_mean"][0, 1]) / spec["resid_std"][0, 1]
        b, t_dim = r_u.shape[0], r_u.shape[1]
        out = r_u.new_zeros(b, spec["n_pred"], t_dim, h, w)
        out[:, spec["uv_idx"][0]] = r_u
        out[:, spec["uv_idx"][1]] = r_v

    # --- THERMO prior channels (t2m/td; vernier.physics.thermo) ---
    tp = spec.get("thermo_pred") or {}
    if tp:
        rstats = spec["thermo_resid_stats"]
        for var, (prior_f, bg_f) in thermo_prior_fields(spec, batch, pin, tcfg=tcfg).items():
            if var not in tp:
                continue  # no primary channel for this variable
            _rm_v, rs_v = rstats[var]
            # NO mean subtraction: the target convention (obs - interp - mu)/sigma builds the
            # climatological bias mu INTO the label, so the prior's physical prediction is
            # credited with it — prediction = prior + mu <=> r = (prior - interp)/sigma.
            # Subtracting mu here (the original convention) made even a DO-NOTHING prior
            # score (mu/sigma)^2 worse than the r=0 baseline (+8% on td, mu=+0.7 K) — the
            # bulk of the first CA gate "failure". Wind is unaffected (mu = 0 by convention).
            out[:, tp[var]] = (prior_f - bg_f) / rs_v
    return out
