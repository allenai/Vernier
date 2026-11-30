"""The sample stream: one stored record of a materialized release -> one model-ready sample.

:func:`build_sample_stream` assembles the MetaZarrDataset (children, transforms, crop) from the run config and wraps
it in a :class:`FMSampleStream`, which maps a raw read to the flat dict a batch is collated from. The release reader
(vernier/data/release/reader.py) supplies each record's sampling trace and the per-sample children's stored reads,
re-seeds the random stages per sample and owns the DataLoader.

Stream routing is generic: each dataset child's ``stream:`` field names the model input it feeds
(:func:`stream_registry`), and roles derive from the model — streams named by ``model.outputs`` are noise / target
streams (their x1 ships fp32; the primary under batch keys ``target`` + ``mask``), everything else is conditioning
(fp16).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from vernier.data.utils import _descent_to_geoslice

logger = logging.getLogger(__name__)


def select_frames(x: torch.Tensor, t_target: int, ref_frame, dim: int = -3) -> torch.Tensor:
    """Cut a window of ``n`` frames along ``dim`` down to ``t_target`` frames around the reference
    frame (``forecast_corrector.ref_frame``: last | first | centre | int): ``t_target == 1`` is exactly
    the reference frame, a longer crop keeps the reference at its relative position (so ``last``
    ends the crop on it). No-op when ``ref_frame`` is None or the window is not longer than
    ``t_target``. The one rule for every consumer that pairs a multi-frame coarse stream with a
    single-frame one — the loader (:func:`fit_shape`), the physics inputs, the metrics background."""
    n = int(x.shape[dim])
    k = int(t_target)
    if ref_frame is None or n <= k:
        return x
    from vernier.data.forecast_window import reference_frame

    r = reference_frame(ref_frame, n)
    return x.narrow(dim % x.ndim, min(max(r - (k - 1) // 2, 0), n - k), k)


def fit_shape(t: torch.Tensor, target: tuple[int, ...], ref_frame=None) -> torch.Tensor:
    """Center-crop / zero-pad the last ``len(target)`` dims of ``t`` to ``target``.

    Absorbs the ±1 px slack from native cell-grid alignment so batches collate
    cleanly. With a 3-long target the leading
    dim is T: a fetched window LONGER than the stream's T is cut down around ``ref_frame``
    (``forecast_corrector.ref_frame``: last | first | centre | int) — a single-frame stream
    takes exactly that frame, a shorter multi-frame stream the T frames that keep the
    reference at its relative position (so ``last`` ends the crop on the reference).
    ``None`` is the centre crop."""
    if ref_frame is not None and len(target) == 3:
        t = select_frames(t, int(target[0]), ref_frame)
    for d, tgt in enumerate(target, start=t.ndim - len(target)):
        cur = t.shape[d]
        if cur > tgt:
            t = t.narrow(d, (cur - tgt) // 2, tgt)
        elif cur < tgt:
            before = (tgt - cur) // 2
            after = tgt - cur - before
            pad = [0, 0] * (t.ndim - d - 1) + [before, after]
            t = torch.nn.functional.pad(t, pad)
    return t


# Dataset output key -> model input stream for children without a `stream:` field
# whose value key is not the stream's name (see _child_stream).
KEY_TO_STREAM = {"stations_x": "xt", "lr": "hrrr", "surf": "aef"}


def _child_stream(child_key: str, child) -> str:
    """The model input a child feeds: its explicit ``stream:`` field (set it only
    when the child feeds a noise/denoising slot, e.g. stations -> xt), else the
    :data:`KEY_TO_STREAM` rename of its value key, else the child's own
    key — the common conditioning case (hrrr_cond -> hrrr_cond, terrain -> terrain)."""
    vkey = child.dense_keys[0] if hasattr(child, "dense_keys") else next(iter(child.data_vars))
    return getattr(child, "stream", None) or KEY_TO_STREAM.get(vkey) or child_key


def stream_registry(dataset) -> tuple[dict[str, str], dict[str, str]]:
    """Derive ``(key_to_stream, mask_of)`` from the assembled MetaZarrDataset.

    ``key_to_stream`` maps every data output key to the model input it feeds
    (one stream per child — see :func:`_child_stream`). ``mask_of`` maps a
    StationDataset's value key to its mask key (the mask has no model stream:
    it's the loss mask, cropped on its value key's grid)."""
    key_to_stream: dict[str, str] = {}
    mask_of: dict[str, str] = {}
    for child_key, child in dataset.datasets.items():
        stream = _child_stream(child_key, child)
        if hasattr(child, "dense_keys"):  # StationDataset: value + mask keys
            vkey, mkey = child.dense_keys
            keys = [vkey]
            mask_of[vkey] = mkey
        else:
            keys = list(child.data_vars.keys())
        for k in keys:
            key_to_stream[k] = stream
    return key_to_stream, mask_of


def resolve_matroshka(children: dict, matroshka: dict[str, float]) -> dict[str, float]:
    """Re-key matroshka factors onto the CHILD keys MetaZarrDataset validates
    against. :func:`auto_matroshka` keys factors by MODEL stream names — which
    coincide with child keys for plain conditioning children but not for noise
    slots or :data:`KEY_TO_STREAM` renames. Child-keyed entries (explicit config overrides)
    pass through; unknown keys are left for MetaZarrDataset to reject."""
    stream_to_child: dict[str, str] = {}
    for child_key, child in children.items():
        stream_to_child.setdefault(_child_stream(child_key, child), child_key)
    return {(k if k in children else stream_to_child.get(k, k)): v for k, v in matroshka.items()}


def build_stream_crop(
    model,
    dataset,
    *,
    target_res_px: int,
    crop_mode: str = "random",
    center_offset_px: tuple[int, int] = (0, 0),
    register_keys: dict[str, int] | None = None,
    extra_target_grid_keys: tuple[str, ...] = (),
    halo_keys: dict[str, int] | None = None,
    fine_lift: bool = False,
    register_cells: int | None = None,
):
    """Build a `StreamRandomCrop` from the assembled MetaZarrDataset + model.

    Derives per-output-key grid_res (from each child) and patch (from the model's
    patchify nodes, via the stream registry), uses the `target=True` child's value
    key as the crop reference, and treats its mask key as on-the-target-grid. The
    target child may be a StationDataset (dense_keys) or a gridded child with a
    single data_vars key.
    """
    from vernier.data.transforms import StreamRandomCrop, model_patches

    patches = model_patches(model)
    key_to_stream, _ = stream_registry(dataset)
    key_grid_res: dict[str, float] = {}
    key_patch: dict[str, tuple[int, int]] = {}
    mask_keys: list[str] = []
    target_key: str | None = None
    for name, child in dataset.datasets.items():
        res = getattr(child, "grid_res_m", None)
        if res is None:
            raise ValueError(f"StreamRandomCrop: dataset child {name!r} has no grid_res_m set (required for cropping)")
        if hasattr(child, "dense_keys"):  # StationDataset
            vkey, mkey = child.dense_keys
            out_keys = [vkey, mkey]
        else:
            out_keys = list(child.data_vars.keys())
            vkey, mkey = out_keys[0], None
        if getattr(child, "target", False):
            if mkey is None and len(out_keys) > 1:
                raise ValueError(f"StreamRandomCrop: target child {name!r} must contribute a single value key")
            target_key = vkey
            if mkey is not None:
                mask_keys.append(mkey)
        for k in out_keys:
            key_grid_res[k] = float(res)
            stream = key_to_stream.get(k)
            if stream and stream in patches:
                key_patch[k] = patches[stream]
            else:
                # A child that feeds no model stream (shipped as an extra key): slice 1:1 so it is
                # cropped concentric to the target footprint.
                key_patch[k] = (1, 1)
    if target_key is None:
        raise ValueError("StreamRandomCrop: no dataset child has `target: true`")
    # Loader-made keys that live on the target's fetch grid (the residual baseline `bg_lift` of an
    # unregistered pipeline): cropped with the target's own box, like the station mask.
    for k in extra_target_grid_keys:
        key_grid_res[k] = key_grid_res[target_key]
        mask_keys.append(k)
    return StreamRandomCrop(
        target_key=target_key,
        key_grid_res=key_grid_res,
        key_patch=key_patch,
        mask_keys=tuple(mask_keys),
        target_res_px=int(target_res_px),
        crop_mode=crop_mode,
        center_offset_px=center_offset_px,
        register_keys=register_keys,
        halo_keys=halo_keys,
        fine_lift=fine_lift,
        register_cells=register_cells,
    )


def auto_matroshka(model, eps: float = 1e-6) -> dict[str, float]:
    """Matroshka factors derived from the model's input geometry.

    A source whose physical footprint is larger than the primary ``xt`` grid
    (streams[0], the target geometry) must fetch a proportionally larger region
    (centroid-preserving) so it still covers the output extent at its native
    resolution. The factor is the extent ratio
    ``(size · resolution) / (xt size · xt resolution)`` taken over the spatial
    dims; sources no larger than ``xt`` are omitted (factor ≤ 1).

    e.g. HRRR (5 px × 30) / xt (144 px × 1) = 1.0417; the embeddings (144 × 1) → 1.0, skipped.
    """
    cfgs = model.input_configs
    xt = cfgs["xt"]
    n_y = xt.size[2] * xt.resolution[1]
    n_x = xt.size[3] * xt.resolution[2]
    out: dict[str, float] = {}
    for name, c in cfgs.items():
        if name == "xt" or getattr(c, "source_stream", None):
            continue
        factor = max((c.size[2] * c.resolution[1]) / n_y, (c.size[3] * c.resolution[2]) / n_x)
        if factor > 1.0 + eps:
            out[name] = float(factor)
    return out


def _check_disjoint_source_vars(datasets_cfg) -> None:
    """Reject two gridded children reading the SAME store with overlapping variable
    names — the model would silently see the channel twice (e.g. u10 in the primary
    conditioner's ``lr`` list AND in ``hrrr_cond_vars``). Name-level only: derived
    overlaps (``wind_speed`` vs its ``u10``/``v10`` deps) stay allowed."""
    by_path: dict[str, dict[str, str]] = {}
    for name, c in datasets_cfg.items():
        path, dv = c.get("path"), c.get("data_vars")
        if not path or not dv:
            continue  # station child (no store) / var-less children
        seen = by_path.setdefault(str(path), {})
        for key, vs in dv.items():
            for v in list(vs or []):
                if v in seen:
                    raise ValueError(
                        f"dataset child {name!r} (key {key!r}) repeats variable {v!r} already provided "
                        f"by child {seen[v]!r} from the same store ({path}). Drop it from one of them — "
                        f"e.g. keep primary-conditioner channels out of `hrrr_cond_vars`."
                    )
                seen[v] = name


def _resolve_hrrr_wind_frame(cfg_data, frame: str | None) -> str:
    """The run's HRRR wind frame: the explicit argument, else the run config's top-level
    ``hrrr_wind_frame`` (reached through ``cfg_data``'s root, like ``hrrr_registered``). Absent
    -> ``"grid"``."""
    from vernier.data.wind_frame import check_frame

    if frame is not None:
        return check_frame(frame)
    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    return check_frame(root.get("hrrr_wind_frame", "grid")) if isinstance(root, DictConfig) else "grid"


def _resolve_terrain_frame(cfg_data) -> str | None:
    """The run config's top-level ``terrain_frame`` (reached through ``cfg_data``'s root). ABSENT ->
    None (unchecked)."""
    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    v = root.get("terrain_frame", None) if isinstance(root, DictConfig) else None
    return None if v is None else str(v)


def configure_wind_frame(children: dict, frame: str) -> dict[str, list[str]]:
    """Apply the run's HRRR wind frame to the instantiated dataset children.

    ``earth``: every gridded child whose store declares grid-relative winds
    (``grib_grid_attrs.GRIB_uvRelativeToGrid == 1``) rotates them at the read; a gridded child that
    serves a frame-sensitive wind variable (u/v components, ``wind_direction``) WITHOUT that
    metadata raises unless its config declares ``wind_frame: earth`` (an earth-relative source).
    Station children are earth-relative already. ``grid``: nothing rotates.
    A store that carries certified ``u10_earth``/``v10_earth`` copies is served from those
    instead of rotated at the read (``stored_earth``); it is never rotated twice.
    (A record-backed child of a materialized release returns its stored read, which was rotated
    when the release was built.)
    Returns ``{"rotated": [...], "stored_earth": [...], "earth": [...]}`` child names for the startup log."""
    from vernier.data.derived import DERIVED_VARS
    from vernier.data.wind_frame import (
        HRRR_ANGLE_PARAMS,
        angle_params_from_attrs,
        check_frame,
        serves_frame_sensitive_wind,
    )

    frame = check_frame(frame)
    out: dict[str, list[str]] = {"rotated": [], "stored_earth": [], "earth": []}
    deps = {k: dv.deps for k, dv in DERIVED_VARS.items()}
    for name, child in children.items():
        if not hasattr(child, "_dataset") or not hasattr(child, "_all_vars"):
            continue  # station / var-less children: nothing to rotate
        if hasattr(child, "rotate_wind"):
            child.rotate_wind = False
        if frame != "earth" or not serves_frame_sensitive_wind(child._all_vars, deps):
            continue  # wind_speed alone is frame-invariant; no wind at all -> nothing to rotate
        params = angle_params_from_attrs(child._dataset.attrs)
        if params is not None:
            if not params.matches(HRRR_ANGLE_PARAMS):
                raise ValueError(
                    f"dataset child {name!r}: grid-relative winds on a Lambert grid {params} that is not the HRRR "
                    f"grid {HRRR_ANGLE_PARAMS} the physics prior assumes (vernier.data.wind_frame.HRRR_ANGLE_PARAMS)"
                )
            child.rotate_wind = True
            stored = child._stored_earth_pairs() if hasattr(child, "_stored_earth_pairs") else []
            out["stored_earth" if stored else "rotated"].append(name)
        elif getattr(child, "wind_frame", None) == "earth":
            out["earth"].append(name)
        else:
            raise ValueError(
                f"hrrr_wind_frame=earth but dataset child {name!r} serves wind variables "
                f"{sorted(set(child._all_vars))} from a store without grid-relative `grib_grid_attrs` "
                "(GRIB_uvRelativeToGrid == 1), so its frame is unknown. Declare `wind_frame: earth` on the "
                "child if its winds are earth-relative, or run hrrr_wind_frame=grid."
            )
    return out


def _resolve_grid_registration(cfg_data, mode: str | None) -> str:
    """The run's grid registration: the explicit argument, else the run config's top-level
    ``grid_registration`` (reached through ``cfg_data``'s root, like ``hrrr_wind_frame``). Absent
    -> ``"legacy"``."""
    from vernier.data.grid_lattice import cfg_grid_registration, check_mode

    if mode is not None:
        return check_mode(mode)
    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    return cfg_grid_registration(root) if isinstance(root, DictConfig) else "legacy"


def configure_grid_registration(dataset, mode: str) -> dict[str, Any]:
    """Apply the run's grid registration to an assembled MetaZarrDataset.

    ``lattice``: the target child's resolution must be the fine lattice's
    (:meth:`Lattice.fine`); the dataset snaps every query onto it, a station target builds its
    raster on it (:meth:`GridSpec.on_lattice`), and every FINE gridded child (resolution equal to
    the target's) checks each cut against it, after its ``coord_offset_m`` (raising
    :class:`GridRegistrationError` beyond its ``lattice_tol_m``). Coarse children are untouched
    (``hrrr_registered`` places them from their true centres). A fine child that cannot be
    checked raises. ``legacy``: nothing is snapped or checked.
    Returns ``{"mode", "res", "fine", "coarse"}`` for the startup log."""
    from vernier.data.grid_lattice import Lattice, check_mode

    mode = check_mode(mode)
    children = dataset.datasets
    dataset.lattice = None
    for child in children.values():
        if hasattr(child, "lattice"):
            child.lattice = None
    out: dict[str, Any] = {"mode": mode, "res": None, "fine": [], "coarse": []}
    if mode == "legacy":
        return out
    tgt = next((c for c in children.values() if getattr(c, "target", False)), None)
    if tgt is None or getattr(tgt, "grid_res_m", None) is None:
        raise ValueError("grid_registration=lattice needs a dataset child with `target: true` and a `grid_res_m`")
    res = float(tgt.grid_res_m)
    lattice = Lattice.fine(res)
    dataset.lattice = lattice
    out["res"] = res
    for name, child in children.items():
        r = getattr(child, "grid_res_m", None)
        if r is None and hasattr(child, "_res"):
            r = child._res[0]  # a child without grid_res_m: its coordinate spacing
        if hasattr(child, "dense_keys"):  # station raster
            if r is None or abs(float(r) - res) > 1e-6:
                raise ValueError(f"grid_registration=lattice: station child {name!r} at {r} m != the target's {res} m")
            child.lattice = lattice
            out["fine"].append(name)
            continue
        if r is None or abs(float(r) - res) > 1e-6:
            out["coarse"].append(name)
            continue
        if not hasattr(child, "_dataset") or not hasattr(child, "lattice"):
            raise ValueError(
                f"grid_registration=lattice cannot check fine child {name!r} ({type(child).__name__}): "
                "it has no store coordinates to compare with the lattice"
            )
        child.lattice = lattice
        out["fine"].append(name)
    return out


def build_dataset(
    cfg_data: DictConfig,
    matroshka: dict[str, float],
    hrrr_wind_frame: str | None = None,
    grid_registration: str | None = None,
    child_overrides: dict | None = None,
):
    """Instantiate the matroshka-aware MetaZarrDataset, generically over the
    configured children (a plain ``instantiate`` each — adding a static source is config-only).

    ``hrrr_wind_frame`` (None = the run config's top-level ``hrrr_wind_frame``, absent = grid):
    see :func:`configure_wind_frame`. ``grid_registration`` (None = the run config's top-level
    ``grid_registration``, absent = legacy): see :func:`configure_grid_registration`.

    ``child_overrides`` (``{name: factory(child_cfg) -> child}``): build those children with the factory instead
    of ``instantiate``. The release reader passes one for every per-sample child (HRRR, stations), whose reads come
    from the stored records (vernier/data/release/reader.py); a station child has no other source."""
    frame = _resolve_hrrr_wind_frame(cfg_data, hrrr_wind_frame)
    registration = _resolve_grid_registration(cfg_data, grid_registration)
    ds = cfg_data.dataset
    _check_disjoint_source_vars(ds.datasets)  # fail fast: no var may be fed twice from one store
    children: dict = {}
    for name, child in ds.datasets.items():
        tgt = str(child.get("_target_", ""))
        if child_overrides and name in child_overrides:
            children[name] = child_overrides[name](child)
        elif tgt.endswith("StationDataset"):
            raise ValueError(
                f"dataset child {name!r}: station observations are read from a materialized release only "
                "(vernier.data.release.reader builds the child from the stored records)"
            )
        else:
            children[name] = instantiate(child, _convert_="all")
    wf = configure_wind_frame(children, frame)
    if int(os.environ.get("RANK", "0")) == 0:
        from vernier.data.utils import embedding_label

        for _name, _child in ds.datasets.items():
            if str(_child.get("_target_", "")).endswith("AEFZarrDataset"):
                # The slot is called `aef` whatever it serves; say which store it is.
                print(
                    f"[embedding] stream '{_name}' = {embedding_label(cfg_data)} "
                    f"(name={_child.get('name')}, path={_child.get('path')})",
                    flush=True,
                )
    from vernier.data.wind_frame import check_terrain_frame

    tfr = check_terrain_frame(children, _resolve_terrain_frame(cfg_data), frame)
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[wind-frame] hrrr_wind_frame={frame}"
            + (
                f": rotating grid->earth at read in {wf['rotated']}; stored *_earth winds in {wf['stored_earth']}; "
                f"earth-declared {wf['earth']}"
                if frame == "earth"
                else ""
            )
            + (
                f"; terrain_frame={tfr['frame']} checked {tfr['checked']}"
                if tfr["frame"]
                else "; terrain_frame unchecked"
            ),
            flush=True,
        )
    # Matroshka expansion is purely spatial and preserves the time-slice step
    # (MetaZarrDataset._expand_query), so a ForecastZarrDataset child keeps its
    # packed (lead_hour, init_time) payload under expansion.
    meta = instantiate(ds, datasets=children, matroshka=resolve_matroshka(children, matroshka), _convert_="all")
    gr = configure_grid_registration(meta, registration)
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[grid-registration] grid_registration={registration}"
            + (
                f": {gr['res']:g} m fine lattice; checked fine children {gr['fine']}; coarse {gr['coarse']}"
                if registration == "lattice"
                else ""
            ),
            flush=True,
        )
    return meta


_META_DEFAULTS = {"lead_hour": 0.0}  # a primary child that stamps no lead is at lead 0
# Batch key of the scored (ref_frame) frame's lead — metrics only, never a model input.
SCORED_LEAD_KEY = "lead_hour_scored"


def _meta_scalar(meta: dict, key: str, ref_frame=None, lead_frame: str = "start") -> torch.Tensor:
    """One tensor for embedder key ``key``: per-frame arrays (hour/doy) contribute the
    ``ref_frame`` frame (``forecast_corrector.ref_frame``; ``None`` = the first); a ``<key>_frames`` key returns the WHOLE per-frame array of ``<key>`` (the frame
    embedder's per-frame hour/doy over a multi-hour window); scalars (lat/lon) pass through.
    Keys absent from ``meta`` fall back to ``_META_DEFAULTS`` (only ForecastZarrDataset
    stamps ``lead_hour``; every other conditioner means lead 0)."""
    if key.endswith("_frames") and key not in meta:
        v = meta.get(key[: -len("_frames")])
        if v is None or not torch.is_tensor(v):
            raise KeyError(
                f"metadata key {key!r} needs a per-frame {key[: -len('_frames')]!r} (available: {sorted(meta)})"
            )
        return v.reshape(-1).float()
    v = meta.get(key, _META_DEFAULTS.get(key))
    if v is None:
        raise KeyError(f"metadata key {key!r} missing and has no default (available: {sorted(meta)})")
    if not torch.is_tensor(v):
        return torch.tensor(float(v))
    if v.ndim == 0:
        return v.float()
    v = v.reshape(-1)
    if key == "lead_hour" and v.numel() >= 2:
        # the lead is the one scalar whose reference is a KNOB (forecast_corrector.lead_hour): `start` =
        # the window's first lead, `ref` = the reference frame's lead (a single-frame product's own lead)
        if lead_frame == "start":
            return v[0].float()
        if lead_frame != "ref":
            raise ValueError(f"lead_frame must be start|ref, got {lead_frame!r}")
        from vernier.data.forecast_window import reference_frame

        return v[reference_frame(ref_frame if ref_frame is not None else "last", v.numel())].float()
    if ref_frame is None or v.numel() < 2:
        return v[0].float()
    from vernier.data.forecast_window import reference_frame

    return v[reference_frame(ref_frame, v.numel())].float()


def ship_meta(meta: dict, meta_keys, ref_frame=None, lead_frame: str = "start") -> dict[str, torch.Tensor]:
    """The per-sample metadata scalars a batch carries: one :func:`_meta_scalar` per key in
    ``meta_keys``, plus — when ``lead_hour`` is among them — :data:`SCORED_LEAD_KEY`, the
    SCORED frame's lead (the ``ref_frame`` frame of the window, ``last`` when unset — the same
    index ``val.min_scored_lead`` keeps on). The lead-time buckets / strata pool on that one;
    the model's AdaLN ``lead_hour`` input follows ``lead_frame``
    (``forecast_corrector.lead_hour``: ``start`` = the window's FIRST lead). Single-frame windows:
    both are the same."""
    out = {mk: _meta_scalar(meta, mk, ref_frame, lead_frame) for mk in meta_keys}
    if "lead_hour" in meta_keys:
        out[SCORED_LEAD_KEY] = _meta_scalar(meta, "lead_hour", ref_frame, "ref")
    return out


class FMSampleStream:
    """Maps a sampling trace to a model-ready sample through the MetaZarrDataset (children,
    transforms, crop). Out-of-coverage queries and temporal gaps yield ``None``. Stream routing,
    shapes, and metadata all derive from the model + the dataset's stream registry, so the
    batch tracks the YAMLs. Each sample is a flat dict:

        target          (fp32) primary noise stream's x1 (e.g. dense stations_x)
        mask            (bool) its loss mask, when the child provides one
        <stream>        (fp32) x1 per ADDITIONAL noise stream (multi-target)
        <stream>_mask   (bool) its mask, when provided
        <stream>        (fp16) per conditioning stream (NaN->0; fp16 halves the
                               shared-memory footprint — upcast in split_batch)
        + one () float per metadata key the model's embedders require

    The stream draws nothing itself: its caller picks the trace of sample ``i`` and re-seeds every
    random stage (any transform with a ``generator``) from ``(seed, i[, attempt], stage key)``
    (:meth:`seed_augmentations`) before the read, so a sample is a pure function of its index.
    Ranks, workers and batch size only decide which process builds which index.
    """

    def __init__(
        self,
        dataset,
        model,
        *,
        half_width_m,
        seed=0,
        extra_keys=(),
        extra_meta_keys=(),
        emit_centroid=False,
        runtime_streams=frozenset(),
        ship_bg_lift=False,
        ref_frame=None,
        lead_frame: str = "start",
        halo_keys=(),
    ):
        from vernier.data.dummy import noise_stream_names, required_metadata_keys

        # The exact residual baseline (`bg_lift`, physical, target grid) rides the batch when set.
        self.ship_bg_lift = bool(ship_bg_lift)
        # keys whose `<key>_halo` margin patch (prior.terrain_halo) rides the batch, NaN -> 0 like
        # the core conditioning stream (post-normalize 0 = the variable's mean)
        self.halo_keys = tuple(halo_keys)

        self.dataset = dataset
        # Which frame of a multi-hour fetched window the single-frame streams / global hour+doy
        # take (forecast_corrector.ref_frame via the data recipe); None = centre / first.
        self.ref_frame = ref_frame
        self.lead_frame = str(lead_frame)  # which window lead the scalar lead_hour is (start | ref)
        # Runtime-injected model streams: declared in the model's input_configs but never shipped
        # by the loader — the training / eval loops compute and inject them per batch. Excluded
        # from the fed-stream check and from cond_keys; anything undeclared still errors below.
        self.runtime_streams = frozenset(runtime_streams)
        self.half_width_m = float(half_width_m)
        self.seed = int(seed)
        # When set (train loader), ship the projected crop centroid for the geo-coverage
        # logger. A tiny (2,) tensor; popped before split_batch. Val reads centroids from
        # its traces instead, so it stays off there.
        self.emit_centroid = bool(emit_centroid)
        self._n_short = 0  # count of skipped incomplete-frame windows (per worker)
        # Consecutive boundary-clipped crops skipped (StreamRandomCrop ValueError when a
        # stream's fetch clips the store edge). Reset on every successful sample; the fuse below
        # distinguishes a thin rim of bad TILES (sparse skips) from a mis-config (EVERY crop short,
        # e.g. half_width_m too small) that must still crash loudly instead of spinning.
        self._n_clip = 0

        key_to_stream, mask_of = stream_registry(dataset)
        if len(set(key_to_stream.values())) != len(key_to_stream):
            raise ValueError(f"FMSampleStream: multiple dataset keys feed one model stream: {key_to_stream}")
        stream_to_key = {v: k for k, v in key_to_stream.items()}
        for st, config in model.input_configs.items():
            source = getattr(config, "source_stream", None)
            if source:
                if source not in stream_to_key:
                    raise ValueError(f"Stream {st} aliases missing data stream {source}")
                if list(config.size[1:]) != list(model.input_configs[source].size[1:]):
                    raise ValueError(f"Channel view {st} must share the {source} grid")
                stream_to_key[st] = stream_to_key[source]
        missing = [s for s in model.input_configs if s not in stream_to_key and s not in self.runtime_streams]
        if missing:
            raise ValueError(
                f"FMSampleStream: model streams {missing} are not fed by any dataset child "
                f"(have {sorted(stream_to_key)}) — set `stream:` on the matching child."
            )
        self.stream_thw = {s: tuple(c.size[1:]) for s, c in model.input_configs.items()}  # (T, H, W)
        # Model channel count per stream. A child may supply MORE channels than
        # the model consumes — the loader slices the LEADING model-C channels.
        # Fewer channels than the model expects still error at the model's conv, loudly.
        self.stream_c = {s: int(c.size[0]) for s, c in model.input_configs.items()}
        self.stream_channels = {s: getattr(c, "source_channels", None) for s, c in model.input_configs.items()}
        for st, channels in self.stream_channels.items():
            if channels is not None and (len(channels) != self.stream_c[st] or min(channels) < 0):
                raise ValueError(f"Invalid source_channels for {st}: {channels}")
        noise = noise_stream_names(model)
        self.target_keys = [(stream_to_key[s], s) for s in noise]  # (dataset key, stream), primary first
        self.cond_keys = [
            (stream_to_key[s], s) for s in model.input_configs if s not in noise and s not in self.runtime_streams
        ]
        self.mask_of = mask_of
        # Station-identity pass-through (the `stations/{unique,hours}` exposure counters of
        # vernier.train): rides the batch whole, never treated as a model input stream.
        # Discovered generically (any child with a `sid_key`) rather than hardcoded to one child name.
        self.station_id_keys = [(c.sid_key, c.yx_key) for c in dataset.datasets.values() if hasattr(c, "sid_key")]
        # Extra pass-through keys: dataset children NOT in the model's input_configs
        # but needed in the batch by a loss or a metric. Shipped fp16 on the
        # primary grid like conditioning. Keys already feeding a model stream are
        # dropped (they're in the batch anyway).
        model_keys = {k for k, _ in self.target_keys + self.cond_keys}
        self.extra_keys: list[str] = [k for k in extra_keys if k in key_to_stream and k not in model_keys]
        # Per-extra-key shipping mode: SAME-grid children are fit_shape'd to the primary grid (±px
        # slack guard); COARSE children ship at their NATIVE crop size — fit_shape zero-PADS (it
        # never interpolates), which would fabricate values around a tiny real centre block.
        # Consumers upsample coarse extras themselves.
        tgt_child = next((c for c in dataset.datasets.values() if getattr(c, "target", False)), None)
        tgt_res = float(getattr(tgt_child, "grid_res_m", 0.0) or 0.0)
        key_res = {
            k: float(getattr(child, "grid_res_m", 0.0) or 0.0)
            for child in dataset.datasets.values()
            for k in (child.dense_keys[:1] if hasattr(child, "dense_keys") else getattr(child, "data_vars", {}) or {})
        }
        self._extra_fit = {k: key_res.get(k, tgt_res) == tgt_res for k in self.extra_keys}
        self.primary_thw = self.stream_thw[noise[0]] if noise else None
        # Metadata keys shipped in the batch = the model's embedder keys PLUS any
        # `extra_meta_keys` a loss-side consumer needs that the model doesn't (e.g.
        # the physics prior needs `lon` for the wind-frame rotation and solar time, but the
        # model is not conditioned on absolute lon). Emitted from the raw meta
        # dict (which always carries lat/lon/year/doy/hour), NOT fed to the model.
        self.meta_keys = sorted(set(required_metadata_keys(model)) | set(extra_meta_keys))
        # The empty-hour check detects temporal gaps (e.g. HRRR). Needed when any
        # stream is temporal (incomplete frames) OR the embedders require time
        # metadata (an unskipped gap sample would crash the metadata extraction instead).
        self.need_time = bool({"hour", "doy", "year"} & set(self.meta_keys)) or any(
            self.stream_thw[s][0] > 1 for _, s in self.target_keys + self.cond_keys
        )
        self.aug = random_stages(dataset)  # each re-seeded per sample (seed_augmentations)

    _READ_RETRIES = 5  # transient storage failures retried per query (backoff 1, 2, 4, 8, 16 s)

    def _read_with_retry(self, q):
        """``self.dataset[q]`` through :func:`read_with_retry` (counts retries on the stream)."""

        def _count() -> None:
            self.n_read_retries = getattr(self, "n_read_retries", 0) + 1

        return read_with_retry(self.dataset, q, retries=self._READ_RETRIES, on_retry=_count)

    def fetch_centre(self, trace) -> tuple[float, float]:
        """Projected centre of the fetch window the sample is built around: the trace centroid,
        snapped onto the lattice under ``grid_registration: lattice`` (MetaZarrDataset.snap_query;
        moves it by at most half a target pixel per axis)."""
        snap = getattr(self.dataset, "snap_query", None)
        q: Any = _descent_to_geoslice(trace, self.half_width_m)
        if snap is not None:
            q = snap(q)
        x, y = q[0], q[1]
        return (float(x.start) + float(x.stop)) / 2.0, (float(y.start) + float(y.stop)) / 2.0

    def _build_sample(self, trace) -> dict | None:
        """Assemble one model-ready sample dict from a sampling ``trace``, or
        ``None`` if the query is out of coverage / hits a temporal gap / yields a
        short window."""
        q = _descent_to_geoslice(trace, self.half_width_m)
        try:
            s = self._read_with_retry(q)
        except IndexError:
            return None  # query outside coverage
        except ValueError as e:
            # StreamRandomCrop boundary clip: the crop's fetch reached past the store
            # edge, so a stream came back short. Same skip rule as out-of-coverage —
            # but with a consecutive-failure fuse so a geometry mis-config (every
            # crop short) still crashes instead of skipping forever.
            if "StreamRandomCrop" not in str(e):
                raise
            self._n_clip += 1
            if self._n_clip >= 64:
                raise ValueError(
                    f"{self._n_clip} consecutive boundary-clipped crops — this is a "
                    f"geometry mis-config, not a domain-rim tile: {e}"
                ) from e
            return None
        self._n_clip = 0
        return self._map_sample(s, trace)

    def _map_sample(self, s: dict, trace) -> dict | None:
        """Map a transformed MetaZarrDataset sample ``s`` (crop / residual / normalize
        already applied) into the model-ready dict — or ``None`` on a temporal gap
        / short window. Split out of :meth:`_build_sample` so the SAME mapping can run
        on a pre-fetched raw sample (the validator's sample figures)."""
        if self.need_time and s["meta"]["hour"].numel() == 0:
            return None  # temporal gap (e.g. HRRR) → 0 frames
        # Safety net for sporadic frame gaps: a window can include an hour a store lacks →
        # fewer frames than the model expects on any T>1 stream. Don't train on a
        # fit_shape-padded (corrupted) frame — log it occasionally and skip.
        short = [
            f"{st}={s[k].shape[-3]}/{self.stream_thw[st][0]}"
            for k, st in (self.target_keys + self.cond_keys)
            if self.stream_thw[st][0] > 1 and s[k].shape[-3] < self.stream_thw[st][0]
        ]
        if short:
            self._n_short += 1
            if self._n_short <= 5 or self._n_short % 50 == 0:
                print(
                    f"[FMSampleStream] skip incomplete window @ {trace['ts_window'][0]}: "
                    f"{' '.join(short)} ({self._n_short} skipped)",
                    flush=True,
                )
            return None
        out: dict = {}
        # Noise-stream x1s stay fp32 (they drive the loss); the primary ships
        # under "target"/"mask", extras under their stream name (the split_batch
        # convention). NaN cells are zeroed — post-normalize 0 = the variable's mean.
        for i, (k, st) in enumerate(self.target_keys):
            channels = self.stream_channels[st]
            x1 = s[k][channels] if channels is not None else s[k][: self.stream_c[st]]
            out["target" if i == 0 else st] = torch.nan_to_num(
                fit_shape(x1, self.stream_thw[st], self.ref_frame), nan=0.0
            )
            mk = self.mask_of.get(k)
            if mk is not None:
                mask = s[mk]
                if mask.shape[0] != 1:
                    mask = mask[channels] if channels is not None else mask[: self.stream_c[st]]
                out["mask" if i == 0 else f"{st}_mask"] = fit_shape(mask, self.stream_thw[st], self.ref_frame)
        # Conditioning has no per-cell mask, so a single NaN (e.g. terrain over water) would turn
        # the whole prediction + loss NaN → 0-fill.
        for k, st in self.cond_keys:
            channels = self.stream_channels[st]
            raw = s[k][channels] if channels is not None else s[k][: self.stream_c[st]]
            c = fit_shape(raw, self.stream_thw[st], self.ref_frame)
            if st == "hrrr":
                # fc_missing_frac: non-finite fraction of the FORECAST conditioner
                # BEFORE the zero-fill below. Zero-filled forecast frames are trained on
                # invisibly (they read as calm planes) — counted per sample so the trainer can
                # trend them.
                out["fc_missing_frac"] = (~torch.isfinite(c)).float().mean()
            c = torch.nan_to_num(c, nan=0.0)
            out[st] = c.half()
        # Extra pass-through keys: shipped fp16 (loss/metric-only, not a model input).
        # Same-grid children fit to the primary grid; coarse children ship native —
        # see the `_extra_fit` note in __init__. Coarse extras also ship a finite
        # mask (`<k>_mask`) so consumers can exclude missing frames.
        if self.primary_thw is not None:
            for k in self.extra_keys:
                if k in s:
                    if self._extra_fit.get(k, True):
                        v = fit_shape(torch.nan_to_num(s[k], nan=0.0), self.primary_thw, self.ref_frame)
                    else:
                        out[f"{k}_mask"] = s[k].isfinite()
                        v = torch.nan_to_num(s[k], nan=0.0)
                    out[k] = v.half()
        if self.ship_bg_lift and self.primary_thw is not None and isinstance(s.get("bg_lift"), torch.Tensor):
            out["bg_lift"] = fit_shape(s["bg_lift"].float(), self.primary_thw, self.ref_frame)
        for k in self.halo_keys:
            if isinstance(s.get(f"{k}_halo"), torch.Tensor):
                out[f"{k}_halo"] = torch.nan_to_num(s[f"{k}_halo"].float(), nan=0.0)
        if self.ship_bg_lift:
            # `<key>_halo` patches exist only under hrrr_registered: every registered coarse child
            # ships its halo patch (raw physical) for the prior's halo inputs (`lr`, `hrrr_cond`).
            # Small (core + 2 cells a side). Missing cells hold the plane mean (the plane mask still
            # excludes them). hrrr_lift: single_step adds `<key>_fine` (the same field already on
            # the target grid, read instead of lifting the halo patch); same NaN rule.
            _own = {f"{k}_halo" for k in self.halo_keys}  # shipped above with the core's NaN rule
            _ext = ("_halo", "_fine")
            for hk in sorted(k for k in s if isinstance(k, str) and k.endswith(_ext) and k not in _own):
                if isinstance(s.get(hk), torch.Tensor):
                    h = s[hk].float()
                    fin = torch.isfinite(h)
                    mean = torch.where(fin, h, torch.zeros_like(h)).sum((-2, -1), keepdim=True) / fin.sum(
                        (-2, -1), keepdim=True
                    ).clamp(min=1)
                    out[hk] = torch.where(fin, h, mean.expand_as(h))
        # Station identity, raw (int64, fixed-width, -1 padded — see StationDataset):
        # never fit_shape'd or dtype-cast, just carried through for the exposure counters.
        for sid_k, yx_k in self.station_id_keys:
            if sid_k in s:
                out[sid_k] = s[sid_k]
                out[yx_k] = s[yx_k]
        out.update(ship_meta(s["meta"], self.meta_keys, self.ref_frame, self.lead_frame))
        if self.emit_centroid:  # projected crop centroid (+ exact crop offset) for the geo logger
            out["sample_centroid"] = torch.as_tensor(self.fetch_centre(trace), dtype=torch.float64)
            crop = (s.get("meta") or {}).get("crop")  # set by StreamRandomCrop
            tk = self.target_keys[0][0]
            if crop and tk in crop:  # (oi, oj, th, tw): the target's post-crop pixel offset + size
                out["crop_px"] = torch.as_tensor(crop[tk], dtype=torch.int64)
        return out

    def cut_to_product(self, s: dict) -> dict:
        """Cut a RAW fetched sample to the PRODUCT frames, once.

        The xt column generates, scores and trains on ``forecast_corrector.target_hours`` frames (the
        primary noise stream's T) ending at ``ref_frame`` (``select_frames``). The loader applies that
        per stream in :meth:`_map_sample`; the offline consumers of a raw sample (the sample renderer,
        the prior validator) call THIS right after the fetch instead of re-cutting at every use, so no
        window-length station / aux tensor survives into a figure. Conditioning-stream inputs
        are left whole (``fit_shape`` gives each its own T — the coarse hrrr window stays T); ``meta``
        stays whole (the per-frame hour/doy feed the frame embedder). No-op on single-frame runs."""
        if self.primary_thw is None or self.ref_frame is None:
            return s
        t_prod, skip = int(self.primary_thw[0]), {k for k, _ in self.cond_keys}
        return {
            k: (
                select_frames(v, t_prod, self.ref_frame)
                if k not in skip and torch.is_tensor(v) and v.ndim == 4 and v.shape[1] > t_prod
                else v
            )
            for k, v in s.items()
        }

    def seed_augmentations(self, *key: int) -> None:
        """Re-seed every random stage from ``(*key, stage key)``."""
        for k, t in self.aug:
            t.generator.manual_seed(key_seed(*key, k))


_AUG_KEYS = {"StreamRandomCrop": 1}  # the stage key that seeds each random stage's generator
_SEED_MASK = (1 << 63) - 1


def random_stages(dataset) -> list:
    """``[(stage key, stage)]`` for every transform stage of ``dataset`` with a ``generator``
    (the random crop), each given its OWN generator so per-sample re-seeding
    never touches the global RNG. Unknown random stages key by position (100 + j)."""
    stages = getattr(getattr(dataset, "transforms", None), "transforms", None) or []
    out = [(_AUG_KEYS.get(type(t).__name__, 100 + j), t) for j, t in enumerate(stages) if hasattr(t, "generator")]
    for _, t in out:
        t.generator = torch.Generator()
    return out


def read_with_retry(dataset, q, *, retries: int = 5, on_retry=None):
    """``dataset[q]``, retrying the SAME query on a :class:`~vernier.data.dataset.TransientReadError` (a storage
    hiccup — backoff 1, 2, 4, ... s) so a sample never changes because of I/O; a persistent failure raises.
    Out-of-coverage (``IndexError``) propagates unchanged for the caller's skip logic."""
    from vernier.data.dataset import TransientReadError

    for attempt in range(retries + 1):
        try:
            return dataset[q]
        except TransientReadError as e:
            if attempt == retries:
                raise
            if on_retry is not None:
                on_retry()
            logger.warning("transient read failure (attempt %d/%d), retrying: %s", attempt + 1, retries, e)
            time.sleep(2.0**attempt)
    raise AssertionError("unreachable")


def key_seed(*key: int) -> int:
    """A 63-bit torch seed from an integer key tuple (``SeedSequence`` hashing: every key
    component mixes into every bit, unlike additive seed bands)."""
    return int(np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0]) & _SEED_MASK


class GlobalBatchSampler(torch.utils.data.Sampler):
    """Infinite batch sampler over GLOBAL sample indices: global batch ``b`` is
    ``[start + b·G, start + (b+1)·G)`` with ``G = batch_size · world_size``, and rank ``r`` takes
    its contiguous ``batch_size`` slice. The sample sequence is therefore the same for any
    (world_size, batch_size, num_workers) split; resuming at global index ``start`` continues it."""

    def __init__(self, batch_size: int, *, rank: int = 0, world_size: int = 1, start: int = 0):
        self.batch_size, self.rank, self.world_size, self.start = (
            int(batch_size),
            int(rank),
            int(world_size),
            int(start),
        )

    @property
    def global_batch(self) -> int:
        return self.batch_size * self.world_size

    def __iter__(self):
        base = self.start + self.rank * self.batch_size
        while True:
            yield list(range(base, base + self.batch_size))
            base += self.global_batch


def _filter_none_collate(batch):
    """``default_collate`` dropping the dropped draws a fixed evaluation set returns as
    ``None``; an all-dropped batch collates to ``None`` (the eval loop skips it). Pooled
    metrics (Σnum/Σcount) are unaffected by the resulting variable batch size."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.utils.data.default_collate(batch)


def _worker_init_fs(worker_id: int) -> None:
    """Per-DataLoader-worker init: file_system tensor sharing + ignore SIGTERM.

    Sharing strategy: the default (``file_descriptor``) backs shared tensors with
    ``/dev/shm``, which a container caps small — large batches (esp. the 64-channel embedding
    stream) then fail to collate. Setting it in the main process is NOT enough: under a
    ``forkserver`` start workers don't inherit it, so set it per-worker.

    SIGTERM: ignored for the same forkserver reason. A scheduler that preempts a job signals the
    whole process group; a worker that dies mid-step trips PyTorch's worker-death watchdog
    BEFORE the trainer's graceful checkpoint-and-exit handler can run. Ignoring it keeps workers
    alive so the parent drives a clean shutdown. Module-level so it's picklable to forkserver."""
    import signal

    import torch.multiprocessing as _mp

    _mp.set_sharing_strategy("file_system")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


HRRR_LIFTS = ("two_step", "single_step")


def _resolve_hrrr_lift(cfg_data, lift: str | None) -> str:
    """How registered HRRR reaches the 100 m target grid: the explicit argument, else the run
    config's top-level ``hrrr_lift``. Absent -> ``"two_step"`` (register onto the 2.88 km cells,
    then lift_halo); ``single_step`` samples the native cells once at the pixel centres
    (transforms.sample_native)."""
    if lift is None:
        root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
        lift = str(root.get("hrrr_lift", "two_step")) if isinstance(root, DictConfig) else "two_step"
    if lift not in HRRR_LIFTS:
        raise ValueError(f"hrrr_lift must be one of {HRRR_LIFTS}, got {lift!r}")
    return lift


def _resolve_hrrr_registered(cfg_data, flag: bool | None) -> bool:
    """The registration flag: the explicit argument, else the run config's top-level
    ``hrrr_registered`` (reached through ``cfg_data``'s root), so a script that loads a saved
    cfg.yaml and omits the flag rebuilds the pipeline the run trained on."""
    if flag is not None:
        return bool(flag)
    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    return bool(root.get("hrrr_registered", False)) if isinstance(root, DictConfig) else False


def _resolve_register_cells(cfg_data) -> int | None:
    """The run config's top-level ``hrrr_register_cells`` (absent / null = None): registered HRRR cells
    per crop side (StreamRandomCrop ``register_cells``). Only a domain larger than the training tile sets
    it; training and the validator keep the default rule."""
    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    value = root.get("hrrr_register_cells", None) if isinstance(root, DictConfig) else None
    return None if value is None else int(value)


def _resolve_terrain_halo(cfg_data, flag: bool | None, dataset) -> dict[str, int]:
    """``prior.terrain_halo`` (explicit argument, else the run config's ``prior.terrain_halo``; ABSENT
    -> False): ``{terrain data key: margin px}`` for StreamRandomCrop ``halo_keys`` — the terrain
    ships ``<key>_halo`` with a margin of ``box_halo_px(terrain grid_res_m, prior.thermo.l_coarse)``
    (15 px at 3000 m / 100 m), the thermo prior's dh box half-width, so dh = h - smooth(h) is
    computed on real terrain everywhere in the tile (vernier.physics.thermo.elevation_anomaly(halo=)).
    ``{}`` when off or when the recipe has no ``terrain`` child. Plus the run config's
    ``crop_halo: {data key: px}`` (absent = none): the same margin patches for any child whose edge
    pixels need their real neighbours."""
    from vernier.physics.thermo import box_halo_px

    root = cfg_data._get_root() if isinstance(cfg_data, DictConfig) else None
    extra = OmegaConf.select(root, "crop_halo", default=None) if isinstance(root, DictConfig) else None
    out = {str(k): int(v) for k, v in (extra or {}).items() if int(v) > 0}
    if flag is None:
        flag = (
            bool(OmegaConf.select(root, "prior.terrain_halo", default=False)) if isinstance(root, DictConfig) else False
        )
    child = dataset.datasets.get("terrain") if flag else None
    if child is None:
        return out
    l_coarse = OmegaConf.select(root, "prior.thermo.l_coarse", default=None) if isinstance(root, DictConfig) else None
    px = box_halo_px(float(child.grid_res_m), float(l_coarse) if l_coarse is not None else 3000.0)
    for k in child.data_vars if px > 0 else ():
        out[str(k)] = max(out.get(str(k), 0), int(px))
    return out


# Options of the run config that have ONE supported value. The trainer forwards them from the config
# (vernier.train.train_stream_kwargs / eval_stream_kwargs); any other value is refused.
_FIXED_OPTIONS: dict[str, tuple] = {
    "residual_enforce_stations": (True,),
    "dense_residual_bg_key": (None,),
    "flip_h_p": (0.0,),
    "flip_v_p": (0.0,),
    "guarantee_station": (False,),
    "station_dropout_p": (0.0,),
    "upsample_hrrr": (False,),
    "zero_streams": (None, [], ()),
}
# Parameters of options that can only be off: accepted and unused.
_UNUSED_PARAMETERS = frozenset(
    {
        "residual_bg_stats_name",
        "residual_kernel_bw",
        "residual_kernel_coarse",
        "residual_rbf_terrain_bw",
        "residual_rbf_jitter",
        "station_dropout_min_keep",
    }
)


def _check_fixed_options(options: dict) -> None:
    """Refuse a value other than the supported one for every option in :data:`_FIXED_OPTIONS`."""
    for name, value in options.items():
        if name in _UNUSED_PARAMETERS:
            continue
        if name not in _FIXED_OPTIONS:
            raise TypeError(f"build_sample_stream() got an unexpected keyword argument {name!r}")
        supported = _FIXED_OPTIONS[name]
        if not any(value == v for v in supported):
            raise ValueError(f"{name}={value!r} is not supported: the loader only implements {name}={supported[0]!r}")


def build_sample_stream(
    cfg_data: DictConfig,
    model,
    *,
    seed: int = 0,
    target_res_px: int | None = None,
    crop_mode: str = "random",
    center_offset_px: tuple[int, int] = (0, 0),
    half_width_m: float | None = None,
    target_mode: str = "residual",
    residual_mode: str = "nearest",
    residual_stats_name: str = "stations_residual",
    residual_hrrr_key: str = "lr",
    residual_unsup_fill: str = "zero",
    score_center_px: int | None = None,
    extra_keys: tuple[str, ...] = (),
    extra_meta_keys: tuple[str, ...] = (),
    emit_centroid: bool = False,
    hrrr_registered: bool | None = None,
    hrrr_lift: str | None = None,
    ship_bg_lift: bool = False,
    register_halo: int = 2,
    register_fetch_factor: float = 2.0,
    hrrr_wind_frame: str | None = None,
    grid_registration: str | None = None,
    terrain_halo: bool | None = None,
    child_overrides: dict | None = None,
    **fixed_options,
):
    """Build the :class:`FMSampleStream` that maps one stored record to a model-ready sample.

    The stream holds the MetaZarrDataset (children, transforms, crop) and the per-sample mapping; it draws nothing
    itself. The release reader (vernier/data/release/reader.py) supplies each record's trace and the per-sample
    children's stored reads (``child_overrides``, see :func:`build_dataset`) and wraps the stream in a DataLoader.

    The target is the station residual: ``target_mode`` must be ``residual`` and ``residual_unsup_fill`` ``zero``
    (:class:`~vernier.data.transforms.ResidualTransform`); ``residual_mode`` is the interpolation of its baseline
    and ``residual_stats_name`` the scales the residual is divided by (the target child's ``name`` is pointed at
    them, so ``MetaNormalize`` picks them up). ``fixed_options``: the options of :data:`_FIXED_OPTIONS`, which the
    trainer forwards from the run config and which must hold their one supported value.

    ``terrain_halo`` (None = the run config's ``prior.terrain_halo``, absent = False): the terrain
    child also ships ``<key>_halo``, the crop grown by the thermo prior's dh box half-width on every
    side (z-scored like the core, NaN -> 0 like the core), so the prior's and the val_terrain strata's
    dh never read replicate padding inside the tile (:func:`_resolve_terrain_halo`).

    ``hrrr_wind_frame`` (None = the run config's top-level ``hrrr_wind_frame``, absent = ``grid``):
    see :func:`configure_wind_frame`.

    ``grid_registration`` (None = the run config's top-level ``grid_registration``, absent =
    ``legacy``): ``lattice`` snaps every query onto the fine lattice and checks every
    fine child's cut against the target raster (see :func:`configure_grid_registration`).

    ``hrrr_registered`` (None = read the run config's top-level ``hrrr_registered``): every coarse
    child (grid coarser than the target) is fetched wider (``register_fetch_factor``) and resampled
    onto a grid aligned with the target crop plus a ``register_halo``-cell margin (StreamRandomCrop
    ``register_keys``); the residual is formed AFTER the crop from that patch (``hrrr_lift``:
    ``two_step`` lifts it, ``single_step`` samples the native cells once at the pixel centres), and
    the exact baseline ships as ``bg_lift`` — so the residual target, the physics prior's background
    and the validator all use ONE correctly placed field. Off: the residual is formed on the whole
    fetch before the crop; ``ship_bg_lift`` then ships the baseline it subtracted, cropped with the
    target, for exact de-residualization at evaluation.

    Crop targets are read from the instantiated model so the stream tracks the model YAML.

    ``half_width_m`` (the query half-window in metres) is the run config's top-level key. When passed it is
    injected into ``cfg_data`` so ``FMSampleStream`` reads the same value; else ``cfg_data.half_width_m`` is
    used; an error if neither is set.

    When ``target_res_px`` is set, a `StreamRandomCrop` is attached to the
    MetaZarrDataset (``crop_mode`` = ``random`` for train, ``center`` for val) and
    its derived per-stream sizes are validated against the model (early quit on
    mismatch). When ``None``, only the centre ``fit_shape`` applies. For a
    genuine random crop, ``2*half_width_m/target_grid_res_m`` must exceed
    ``target_res_px`` (else the target fetch == crop and only the center fits).
    """
    _check_fixed_options(fixed_options)
    if target_mode != "residual":
        raise ValueError(
            f"target_mode={target_mode!r} is not supported: the loader only implements target_mode='residual'"
        )
    hw = half_width_m if half_width_m is not None else cfg_data.get("half_width_m")
    if hw is None:
        raise ValueError(
            "build_sample_stream: half_width_m is unset — set the top-level `half_width_m` of the run config"
        )
    OmegaConf.set_struct(cfg_data, False)
    cfg_data.half_width_m = float(hw)
    hrrr_wind_frame = _resolve_hrrr_wind_frame(cfg_data, hrrr_wind_frame)
    # Matroshka factors: explicit override in the config wins, else auto-derive
    # from the model's input extents (any source larger than the xt grid).
    override = cfg_data.get("matroshka")
    matroshka = dict(override) if override else auto_matroshka(model)
    dataset = build_dataset(
        cfg_data,
        matroshka,
        hrrr_wind_frame=hrrr_wind_frame,
        grid_registration=grid_registration,
        child_overrides=child_overrides,
    )
    hrrr_registered = _resolve_hrrr_registered(cfg_data, hrrr_registered)
    # single_step: the registered keys also ship `<key>_fine` (native cells sampled once at the
    # 100 m pixel centres), which replaces every lift of `<key>_halo` downstream.
    fine_lift = hrrr_registered and _resolve_hrrr_lift(cfg_data, hrrr_lift) == "single_step"
    target_child = next((ds for ds in dataset.datasets.values() if getattr(ds, "target", False)), None)
    if target_child is None:
        raise ValueError("the dataset needs a child with `target: true`")
    register_keys: dict[str, int] = {}
    if hrrr_registered:
        target_child.emit_geo = True
        _t_res = float(target_child.grid_res_m)
        for _name, _child in dataset.datasets.items():
            if _child is target_child or hasattr(_child, "dense_keys"):
                continue
            if float(getattr(_child, "grid_res_m", 0.0) or 0.0) <= _t_res:
                continue  # fine streams already share the target grid
            _child.emit_geo = True
            dataset.matroshka[_name] = max(float(dataset.matroshka.get(_name, 1.0)), float(register_fetch_factor))
            for _k in _child.data_vars:
                register_keys[_k] = int(register_halo)
        if not register_keys:
            raise ValueError("hrrr_registered: no coarse dataset child to register")

    # Meta-level transform pipeline. Registered: crop (raw, registering the coarse streams) ->
    # residual (obs - HRRR in physical units, from the registered patch) -> normalize.
    # Unregistered: residual -> normalize -> crop.
    from vernier.data.transforms import Compose, MetaNormalize, ResidualTransform

    # z-score the target with the residual scales: point the target child's stats name at
    # `residual_stats_name` so MetaNormalize picks it up.
    target_child.name = residual_stats_name
    # Target value key: a StationDataset exposes a dense value key; a gridded target contributes
    # its data_var key and has no mask (residual everywhere).
    has_mask = hasattr(target_child, "dense_keys")
    target_key = target_child.dense_keys[0] if has_mask else next(iter(target_child.data_vars))
    mask_key = target_child.dense_keys[1] if has_mask else None
    stages: list = [
        ResidualTransform(
            target_key=target_key,
            hrrr_key=residual_hrrr_key,
            mode=residual_mode,
            mask_key=mask_key,
            masked_fill=residual_unsup_fill,
            halo_key=(f"{residual_hrrr_key}_halo" if hrrr_registered else None),
            halo=int(register_halo) if hrrr_registered else 0,
            store_bg_key=("bg_lift" if (hrrr_registered or ship_bg_lift) else None),
            fine_key=(f"{residual_hrrr_key}_fine" if fine_lift else None),
        )
    ]
    terrain_halo_keys = _resolve_terrain_halo(cfg_data, terrain_halo, dataset)
    if terrain_halo_keys and target_res_px is None:
        raise ValueError(
            "prior.terrain_halo / crop_halo need the stream crop (target_res_px): the halo is cut from the fetch"
        )
    stages.append(MetaNormalize(dataset.datasets, halo_keys=tuple(terrain_halo_keys)))
    if target_res_px is not None:
        from vernier.data.transforms import validate_crop_geometry

        crop = build_stream_crop(
            model,
            dataset,
            target_res_px=int(target_res_px),
            crop_mode=crop_mode,
            center_offset_px=center_offset_px,
            register_keys=register_keys or None,
            # unregistered: the pre-crop residual baseline lives on the fetch grid -> crop it with the target
            extra_target_grid_keys=(("bg_lift",) if (ship_bg_lift and not hrrr_registered) else ()),
            halo_keys=terrain_halo_keys or None,
            fine_lift=fine_lift,
            register_cells=_resolve_register_cells(cfg_data) if hrrr_registered else None,
        )
        validate_crop_geometry(model, crop, stream_registry(dataset)[0])
        if hrrr_registered:
            stages.insert(0, crop)
        else:
            stages.append(crop)
        # Eval-only centre scoring (`val.score_center_px`): score only the stations in the central
        # N x N of the crop; the model still reads the whole crop.
        if score_center_px:
            from vernier.data.transforms import CenterScoreMask

            if mask_key is None:
                raise ValueError("score_center_px needs a station target (its mask key)")
            stages.append(CenterScoreMask(mask_key=mask_key, px=int(score_center_px)))
    dataset.transforms = Compose(stages)

    return FMSampleStream(
        dataset,
        model,
        half_width_m=cfg_data.half_width_m,
        seed=seed,
        extra_keys=extra_keys,
        extra_meta_keys=extra_meta_keys,
        emit_centroid=emit_centroid,
        ship_bg_lift=bool(hrrr_registered or ship_bg_lift),
        halo_keys=tuple(terrain_halo_keys),
        ref_frame=cfg_data.get("ref_frame"),
        lead_frame=str(cfg_data.get("lead_hour_frame", "start")),
        # Runtime-injected conditioning streams — computed and injected in-step, never shipped by
        # the loader: `pmean` (the flow-matching objective's physics mean,
        # vernier.phys_head.phys_mean_cond) and `bg` (phys_head.bg_input: bg_lift, z-scored).
        runtime_streams=frozenset(
            ({"pmean"} if "pmean" in model.input_configs else set())
            | ({"bg"} if "bg" in model.input_configs else set())
        ),
    )


def est_sample_shm_bytes(model, extra_fp32_numel: int = 0) -> int:
    """Bytes one collated sample occupies in ``/dev/shm`` when a DataLoader worker
    hands a batch to the main process — i.e. the dtypes ``FMSampleStream`` yields:
    fp32 per noise-stream x1 (+ a bool mask on the primary), fp16 conditioning.
    ``extra_fp32_numel`` counts any further fp32 elements a sample ships. The
    aggregate peak is ``world_size × num_workers × prefetch_factor ×
    batch_size × this``."""
    from vernier.data.dummy import noise_stream_names

    noise = set(noise_stream_names(model))
    primary = next(iter(model.input_configs))
    total = 0
    for name, c in model.input_configs.items():
        n = int(np.prod(c.size))  # C·T·H·W
        if name in noise:
            total += n * 4 + (n if name == primary else 0)  # fp32 x1 (+ bool mask)
        else:
            total += n * 2  # fp16 conditioning
    return total + int(extra_fp32_numel) * 4
