"""Validation metrics: the per-rank pass over the validation set and the pooling across ranks.

:func:`eval_sample_metrics` runs the model on the validation draws and returns sums and counts;
:func:`_combine_val_metrics` pools them across ranks and turns them into the logged values. The strata (wind speed,
temperature, terrain, land cover, lead time) and the index-addressed noise of the validation set are defined here too.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from vernier.data.dummy import split_batch
from vernier.derived_losses import (
    build_derived_loss_spec,
    joint_derived_prediction_inputs,
)
from vernier.fgn_mode import (
    evaluation_dropout_context,
    model_ensemble_enabled,
    model_noise_enabled,
)
from vernier.metrics import (
    atrous_band_gain_sums,
    crps_fair_map,
    edge_share_sums_by_octave,
    finalize_member_structure_metrics,
    finalize_structure_metrics,
    fineband_energy,
    imprint2_sums,
    masked_error_sums,
    masked_fair_crps_sums,
    masked_fair_energy_score_sums,
    rank_histogram_counts,
    station_structure_member_sums,
    station_structure_sums,
    wind_speed_crps_sums,
)
from vernier.phys_head import (
    phys_head_sampler,
    phys_mean_cond,
    primary_scales,
)
from vernier.prior_spec import (
    _elev_m,
    _elev_nan_spec,
    compute_prior_residual,
    terrain_elevation_anomaly,
    terrain_halo_elevation,
    terrain_halo_key,
)
from vernier.sample import (
    euler_sample,
    regress_predict,
)


def station_export_points(
    sid: torch.Tensor, yx: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor
) -> dict[str, torch.Tensor] | None:
    """``val.station_export``: the scored station cells of one batch, as flat index tensors ``b, t, y, x`` (into the
    ``(B, C, T, H, W)`` fields) plus each cell's raw station index ``sid`` and draw index ``idx``. ``sid`` / ``yx`` are
    the batch's post-crop station lists ``(B, N)`` / ``(B, N, 2)`` (``-1`` pads); a cell is kept when it lies inside
    the tile and has >= 1 valid observation in that frame (the cells the structure function pairs). Two stations on
    one pixel share its values; the offline analysis keeps one row per (draw, frame, pixel)."""
    b_, n_ = int(sid.shape[0]), int(sid.shape[1])
    t_, h_, w_ = int(mask.shape[2]), int(mask.shape[3]), int(mask.shape[4])
    if n_ == 0:
        return None
    bb = torch.arange(b_, device=sid.device)[:, None].expand(b_, n_).reshape(-1)
    ss = sid.reshape(-1).long()
    yy, xx = yx[..., 0].reshape(-1).long(), yx[..., 1].reshape(-1).long()
    ok = (ss >= 0) & (yy >= 0) & (yy < h_) & (xx >= 0) & (xx < w_)
    bb, ss, yy, xx = bb[ok], ss[ok], yy[ok], xx[ok]
    rows: dict[str, list[torch.Tensor]] = {"b": [], "t": [], "y": [], "x": [], "sid": []}
    any_valid = mask.bool().any(dim=1)  # (B, T, H, W)
    for t in range(t_):
        keep = any_valid[bb, t, yy, xx]
        for k, v in (("b", bb), ("y", yy), ("x", xx), ("sid", ss)):
            rows[k].append(v[keep])
        rows["t"].append(torch.full_like(bb[keep], t))
    out = {k: torch.cat(v) for k, v in rows.items()}
    if out["b"].numel() == 0:
        return None
    out["idx"] = idx.reshape(-1).to(out["b"].device)[out["b"]]
    return out


def station_export_gather(field: torch.Tensor, pts: dict[str, torch.Tensor]) -> torch.Tensor:
    """``(B, C, T, H, W)`` field -> ``(P, C)`` values at the :func:`station_export_points` cells."""
    return field.permute(0, 2, 3, 4, 1)[pts["b"], pts["t"], pts["y"], pts["x"]]


# --- Index-addressed val noise -------------------------------------------------
# A FIXED val set (and the index-addressed training samples) seed x0/t/CRPS per GLOBAL sample
# index, never per-batch — so sample i gets identical noise no matter how it's batched or which
# rank handles it. Seeds HASH the (seed, index, stream, member) key (fm_loader.key_seed): the old
# additive bands (seed + idx + stream*100003 + member*100003*32) collided once a TRAINING index
# passed 100003 — stream 1 of sample i reused stream 0 of sample i+100003.
_SEED_MASK = (1 << 62) - 1
_X0_TAG, _TIME_TAG = 0x7830, 0x7431  # key namespaces for the x0 and flow-time draws


def _indexed_noise(targets: dict, idx, val_seed: int, device, *, member: int = 0) -> dict[str, torch.Tensor]:
    """Per-sample x0 dict seeded by each sample's GLOBAL ``idx`` (batch/rank-
    invariant). ``member`` selects a CRPS ensemble draw (0 = the primary draw).
    Reuses one generator, re-seeded per (sample, stream, member) with a hashed key."""
    from vernier.data.fm_loader import key_seed

    g = torch.Generator(device=device)
    out: dict[str, torch.Tensor] = {}
    for so, (st, x1) in enumerate(targets.items()):
        per = []
        for j in range(int(x1.shape[0])):
            g.manual_seed(key_seed(_X0_TAG, int(val_seed), int(idx[j]), so, int(member)))
            per.append(torch.randn(tuple(x1.shape[1:]), generator=g, device=device, dtype=x1.dtype))
        out[st] = torch.stack(per, 0)
    return out


def _indexed_fgn_latents(idx, val_seed: int, rank: int, members: int, device) -> torch.Tensor:
    """Fixed IID (K,B,r) draws, independent of batching, DDP rank and global RNG.

    Generate in CPU float32, then let the model cast to its activation dtype.
    Increasing K preserves the existing member prefix. A hashed FGN seed namespace
    avoids reusing the FM x0 or flow-time draws.
    """
    indices = torch.as_tensor(idx).cpu().tolist()
    g = torch.Generator(device="cpu")
    z = torch.empty(members, len(indices), rank, dtype=torch.float32)
    for m in range(members):
        for b, sample_idx in enumerate(indices):
            # Mix every key into the low bits too: CPU RNG seeds that differ
            # only above bit 32 can produce identical draws.
            key = f"fgn-eval:{int(val_seed)}:{int(sample_idx)}:{m}".encode()
            g.manual_seed(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & _SEED_MASK)
            z[m, b] = torch.randn(rank, generator=g)
    return z.to(device)


def _indexed_time(idx, val_seed: int, device, dtype) -> torch.Tensor:
    """Per-sample flow time t~U(0,1) seeded by a hash of (seed, global index) in its own namespace."""
    from vernier.data.fm_loader import key_seed

    g = torch.Generator(device=device)
    per = []
    for j in range(len(idx)):
        g.manual_seed(key_seed(_TIME_TAG, int(val_seed), int(idx[j])))
        per.append(torch.rand((), generator=g, device=device, dtype=dtype))
    return torch.stack(per, 0)


def _flow_loss_from_stats(stats: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """``(sum_stream_losses, total_valid_count)`` from stream ``(num, count)`` stats."""
    loss, count = 0.0, 0.0
    for weighted_num, valid_count in stats.values():
        if valid_count > 0:
            loss += weighted_num / valid_count
            count += valid_count
    return loss, count


def drain_loader_iter(it) -> None:
    """Receive (unpickle) every in-flight batch of a multiprocessing DataLoader
    iterator before teardown, WITHOUT dispatching new tasks.

    Plain ``del it`` abandons the ~``num_workers × prefetch_factor`` batches
    sitting pickled in the worker→main queues. Under the ``file_system`` sharing
    strategy a batch that is never unpickled never releases its /dev/shm segment
    (the consumer-side free is what tells ``torch_shm_manager`` to unlink), so
    every val pass strands one queue's worth of collated samples until process
    exit — the monotonic ``val/shm_used_gib`` staircase. Draining via ``next()``
    cannot fix this: each received batch re-dispatches a task on the infinite
    eval stream, so the in-flight count never shrinks. ``_get_data()`` is the
    receive-only half of ``next()`` — pull exactly the ``_tasks_outstanding``
    already-dispatched batches (blocks ≲ one batch-collate per worker) and stop.

    No-op for ``None`` / ``num_workers=0`` iterators (no ``_tasks_outstanding``);
    best-effort — a dead worker raises inside ``_get_data``, and teardown then
    proceeds as before (leaking only that pass's queue).
    """
    with contextlib.suppress(Exception):
        for _ in range(getattr(it, "_tasks_outstanding", 0)):
            it._get_data()


# Physical units per variable for the val/<var>/phys/* metrics. Wind speed is a
# SPEED → m/s (not m/s², which is acceleration). Logged to wandb.config["phys_units"]
# so panels/reports can label axes; wandb has no per-scalar axis-unit API, so this is
# the discoverable place for them. mse is in unit², mae/bias in unit, skill unitless.
_PHYS_UNITS: dict[str, str] = {
    "t2m": "K",
    "td": "K",
    "dewpoint": "K",
    "wind_speed": "m/s",
    "u10": "m/s",
    "v10": "m/s",
    "gust": "m/s",
    "wind_direction": "deg",
}

# Min field size (px) for the perceptual/image metrics. LPIPS (AlexNet) and SSIM
# downsample, collapsing to 0×0 on tiny fields (e.g. the 9px forecast→analysis target)
# → a hard crash. Below this, eval skips PSNR/SSIM/LPIPS; pooled MSE/MAE/skill + the
# phys metrics still run. Fields ≥ this (e.g. 256px super-res) compute them as usual.
_IMG_METRIC_MIN_PX = 64
# ---------------------------------------------------------------------------
# Wind-speed-stratified metrics: physical SPEED error pooled per wind-regime
# STRATUM (scalars, `val_wind/<axis>/wind_speed/<metric>/<Wlll-hhh>`).
#
# Strata: WMO Beaufort force boundaries
# in m/s through F6 — F0/F1 merged at 0.5, isolating calm plus the whole-knot
# (~0.514 m/s) obs quantization regime where the residual target is degenerate and
# direction undefined — then the two NWS operational bands from NWSI 10-515 (16 May
# 2025, Table 1): 13.4–17.9 m/s = Wind Advisory (sustained 30–39 mph) and >=17.9 m/s =
# High Wind Warning (sustained >=40 mph). The Beaufort F7 edge (13.9) sits inside the
# advisory band and F8 (17.2) below the warning floor, so the two upper edges follow the
# NWS numbers: those are what "captured the high-wind event" means operationally, and a
# sustained 10 m station wind is the quantity both criteria are written for (the gust
# criteria, 46-57 / >=58 mph, need gusts we do not carry). Labels carry the edges x10,
# zero-padded, so a key holds no '.' and sorts lexicographically; the physical range /
# force name is tick text, not key.
#
# TWO axes, both published — they answer different questions and their AGREEMENT is
# the signal (divergence localizes bad placement WITHIN a regime vs HRRR missing the
# regime entirely):
#   `bg`  strata from the RAW HRRR background speed at the station cell. The PRIMARY
#         axis: the strata are identical for the model and the HRRR baseline and are
#         defined by NEITHER's error, so per-stratum `skill_fc` is an honest "where
#         do we add value over HRRR", and the stratum is a condition that exists at
#         INFERENCE (usable for weighting/routing later). Blind spot: a high-wind
#         event HRRR missed entirely lands in a LOW stratum.
#   `obs` strata from the OBSERVED speed. The operational question ("how are we when
#         it is actually windy") and the axis that catches HRRR's misses. But the
#         bucket edge is drawn with the same number the error is measured against:
#         obs = truth + noise (instrument, siting/representativeness, knot
#         quantization, 2-min mean vs HRRR's instantaneous), so selecting on obs also
#         selects the SIGN of that noise and E[obs] > E[truth] inside a high stratum.
#         A PERFECT model therefore reads negatively biased in the top stratum and
#         positively biased in the bottom (regression dilution), and comparing two
#         forecasts on a truth-selected subset favours the over-predictor. Read the
#         model-minus-baseline difference within a stratum, never the level — so this axis's
#         skill_fc and HRRR keys are read only within a stratum (no skill_fc_min summary).
#
# The stratified error is the SIGNED difference of SPEEDS |V_pred| - |V_obs| (so
# `phys/bias` is meaningful), NOT the speed of the difference (that is VWD — not
# computed here). Both sides are de-residualized PHYSICAL absolute m/s.
#
# NB the `bg` stratum labels say what HRRR SAID, not what happened: HRRR runs ~1.6
# m/s hot in speed at station cells, so obs inside a `bg` stratum average well below
# its nominal range. Do not read a `bg` label as an observed wind regime.

_WS_EDGES: tuple[float, ...] = (0.0, 0.5, 1.6, 3.4, 5.5, 8.0, 10.8, 13.4, 17.9, float("inf"))
_WS_LABELS = tuple(
    f"W{round(lo * 10):03d}+" if hi == float("inf") else f"W{round(lo * 10):03d}-{round(hi * 10):03d}"
    for lo, hi in zip(_WS_EDGES[:-1], _WS_EDGES[1:])
)
# Force / NWS band per stratum — console/panel tick text only, never part of a key.
_WS_FORCE = ("calm", "F1", "F2", "F3", "F4", "F5", "F6", "ADVISORY", "WARNING")
# Summary scalars (bias_ramp / skill_fc_min) reduce over strata at/above this index:
# below 1.6 m/s the knot quantization and the calm-report mass dominate and would
# hijack a single-number trend.
_WS_SUMMARY_FROM = 2
# `bias_ramp` endpoints are PINNED to these two strata (F2 and the NWS Wind Advisory band) rather than "lowest
# and highest populated": a floating endpoint silently changes the metric's definition
# mid-series when a marginal stratum crosses `min_count`, which reads as a model change
# on the W&B curve. Emitted only when BOTH are populated.
_WS_RAMP: tuple[int, int] = (2, 7)

# The derived pseudo-variable's name in the metric namespace. Deliberately the SAME
# spelling as the sims `channel_vars: [wind_speed]`, so if the training objective
# moves from u10/v10 components to speed/direction the keys are byte-identical and
# the jsonl history / dashboards carry across unchanged.
_WS_VAR = "wind_speed"


# ---------------------------------------------------------------------------
# THERMO STRATIFICATION — the t2m / td analogue of
# val_wind: the SIGNED physical error ``pred − obs`` (K) at station cells pooled per
# regime, keys ``val_thermo/<axis>/<var>/<metric>/<label>``. Same two axes and the same
# reading rules as wind (`bg` = strata from the raw HRRR background at the cell, honest
# per-stratum skill; `obs` = strata from the observation, operational but truth-selected,
# so its skill / HRRR keys are a within-stratum comparison only, with no summary scalar). Edges in °C, anchored to published operational
# criteria rather than climatological quantiles:
#   t2m  -20 (≈ −4 °F, the NWS Extreme Cold Warning air-temperature guidance across the
#        northern tier; NWSI 10-515 App. B leaves the exact number to each WFO), -10, 0
#        (Freeze Warning, ≤32 °F), 2.2 (Frost Advisory upper bound, 33–36 °F), 10, 20
#        (ETCCDI tropical-night TN>20 °C), 25 (ETCCDI summer-day TX>25 °C), 30, 35 (WMO /
#        ETCCDI TX35 heat threshold; ~95 °F, where a Heat Advisory heat index ≥100 °F is
#        reachable at ordinary humidity), 40 (≈104 °F, Extreme Heat Warning HI ≥105 °F
#        territory for dry heat).
#   td   -10 (very dry air; red-flag RH regimes), 0 (frost / freezing-fog moisture), then
#        the NWS dew-point comfort scale in °F converted: 55 → 12.8 (dry & comfortable
#        below), 60 → 15.6, 65 → 18.3 (oppressive above), 70 → 21.1, 75 → 23.9 (miserable).
# The bottom edge is a −60 °C sentinel so every label has two edges; anything colder (or
# NaN) is excluded (id −1), which no real station reaches. Labels: edges ×10, zero-padded,
# 'm' for a minus sign, so a key holds no '.' or '-' sign and stays a single token.
_T2M_EDGES_C: tuple[float, ...] = (-60.0, -20.0, -10.0, 0.0, 2.2, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, float("inf"))
_TD_EDGES_C: tuple[float, ...] = (-60.0, -10.0, 0.0, 12.8, 15.6, 18.3, 21.1, 23.9, float("inf"))
_T2M_TICKS = (
    "extreme cold",
    "-20..-10",
    "hard freeze",
    "frost band",
    "cool",
    "mild",
    "warm",
    "hot",
    "very hot",
    "heat 35-40",
    "extreme heat",
)
_TD_TICKS = ("very dry", "dry", "comfortable", "sticky", "humid", "oppressive", "very oppressive", "miserable")


def _c_tok(x: float) -> str:
    """°C edge -> key token: x10, zero-padded to 3, 'm' for negative (−20 -> 'm200', 2.2 -> '022')."""
    v = round(abs(x) * 10)
    return f"{'m' if x < 0 else ''}{v:03d}"


def _c_labels(prefix: str, edges: tuple[float, ...]) -> tuple[str, ...]:
    return tuple(
        f"{prefix}{_c_tok(lo)}+" if hi == float("inf") else f"{prefix}{_c_tok(lo)}-{_c_tok(hi)}"
        for lo, hi in zip(edges[:-1], edges[1:])
    )


_T2M_LABELS = _c_labels("T", _T2M_EDGES_C)
_TD_LABELS = _c_labels("D", _TD_EDGES_C)
# var -> (edges °C, labels, tick text). Only these two are stratified; the wind pair has
# its own speed-based ladder above.
_THERMO_STRATA: dict[str, tuple[tuple[float, ...], tuple[str, ...], tuple[str, ...]]] = {
    "t2m": (_T2M_EDGES_C, _T2M_LABELS, _T2M_TICKS),
    "td": (_TD_EDGES_C, _TD_LABELS, _TD_TICKS),
}
_THERMO_NS = "val_thermo"


# ---------------------------------------------------------------------------
# TERRAIN STRATIFICATION — the "does the physics
# prior pay off where the terrain is complex?" ladder. Station cells are bucketed by
# their ELEVATION ANOMALY dh = h_fine − smooth(h_fine) [m] (vernier.physics.thermo
# .elevation_anomaly, the single geometric driver of the thermo prior: how far the
# 100 m cell sits above (+) / below (−) the terrain the coarse model resolves), and the
# SIGNED physical error of every predicted variable (+ derived wind speed) is pooled per
# stratum, keys ``val_terrain/dh/<var>/<metric>/<H…>``. ONE axis: dh comes from the
# static terrain field, which is neither side's error, so per-stratum skill_fc (vs the
# raw background at the same cells) is honest, exactly like the `bg` axis of the wind /
# thermo ladders. Edges in metres, symmetric about flat: ±15 m (the pixel is on the
# resolved terrain — ~2/3 of CA+OR station cells), ±50 m (a lapse-rate correction of
# ~0.2–0.4 K, the size of the pooled prior gain), ±150 m (valley floors / ridges where the
# lapse term reaches ~1 K and cold pools form). A −5000 m sentinel closes the bottom.
# Labels: integer metres, zero-padded to 3, 'm' for a minus sign, '+' open top.
_DH_EDGES_M: tuple[float, ...] = (-5000.0, -150.0, -50.0, -15.0, 15.0, 50.0, 150.0, float("inf"))
_DH_TICKS = ("deep valley", "valley", "below", "flat", "above", "ridge", "peak")


def _m_tok(x: float) -> str:
    """metre edge -> key token: integer, zero-padded to 3, 'm' for negative (−150 -> 'm150', 15 -> '015')."""
    v = round(abs(x))
    return f"{'m' if x < 0 else ''}{v:03d}"


_DH_LABELS: tuple[str, ...] = tuple(
    f"H{_m_tok(lo)}+" if hi == float("inf") else f"H{_m_tok(lo)}-{_m_tok(hi)}"
    for lo, hi in zip(_DH_EDGES_M[:-1], _DH_EDGES_M[1:])
)
_TERRAIN_NS = "val_terrain"


def terrain_strat_ids(
    terr: torch.Tensor, spec: dict, hw: tuple[int, int], t: int, batch: dict | None = None
) -> torch.Tensor:
    """``(B, 1, T, H, W)`` int64 dh-stratum ids for a batch from the terrain stream
    ``terr`` ``(B, C, T_t, h, w)`` (the model's normalized cond stream or the dataset
    child): the elevation channel is de-normalized to metres with ``spec['elev_mean'/'elev_std']``,
    ``dh = terrain_elevation_anomaly(., spec['dx'], spec['l_coarse'], halo)`` (with the batch's
    terrain halo under ``prior.terrain_halo``, ``spec['halo_key']``) is resized to ``hw`` (bilinear)
    and a static (``T_t == 1``) field is broadcast to the ``t`` output frames."""
    ele = _elev_m(terr, spec)  # (B, T_t, h, w)
    halo = terrain_halo_elevation(batch or {}, spec.get("halo_key"), spec)
    dh = terrain_elevation_anomaly(ele, float(spec["dx"]), float(spec["l_coarse"]), halo)
    if tuple(dh.shape[-2:]) != tuple(hw):
        dh = F.interpolate(dh, size=tuple(hw), mode="bilinear", align_corners=False)
    if dh.shape[1] != t:
        dh = dh[:, :1].expand(dh.shape[0], t, *dh.shape[2:]).contiguous()  # static field -> every output frame
    return _scalar_bucket_ids(dh, tuple(spec["edges"])).unsqueeze(1)


def build_terrain_strat(cfg: DictConfig, min_count: float) -> dict | None:
    """The ``terrain_strat`` spec :func:`eval_sample_metrics` consumes, from the composed
    cfg's ``terrain`` dataset child (elevation channel + its z-score stats + grid spacing)
    and the prior's coarse-terrain smoothing scale (``prior.thermo.l_coarse``, 3000 m by
    default — the SAME dh the thermo prior uses, so the strata are the prior's own
    geometry; under ``prior.terrain_halo`` both read the loader's terrain halo, ``halo_key``).
    ``None`` (auto-noop) when the recipe carries no terrain child or no elevation channel."""
    children = OmegaConf.select(cfg, "dataset.datasets") or {}
    child = children.get("terrain") if children else None
    if child is None:
        return None
    tvars = list(next(iter(child.data_vars.values())))
    if "elevation" not in tvars:
        return None
    if bool(child.get("normalize", False)):
        from vernier.data.transforms import _mean_std

        em, es = _mean_std(str(child.name), ["elevation"], getattr(child, "stats_path", None))
        elev_mean, elev_std = float(em[0]), float(es[0])
    else:
        elev_mean, elev_std = 0.0, 1.0
    l_coarse = OmegaConf.select(cfg, "prior.thermo.l_coarse", default=None)
    return {
        "enabled": True,
        "min_count": float(min_count),
        "edges": _DH_EDGES_M,
        "elev_idx": tvars.index("elevation"),
        "elev_mean": elev_mean,
        "elev_std": elev_std,
        **_elev_nan_spec(cfg, tvars),
        "dx": float(child.grid_res_m),
        "l_coarse": float(l_coarse) if l_coarse is not None else 3000.0,
        "halo_key": terrain_halo_key(cfg),
    }


# ---------------------------------------------------------------------------
# LAND-COVER STRATIFICATION — station cells grouped by NLCD land cover, from the
# eval-only ``nlcd`` dataset child (``lc_class``: raw NLCD code per 100 m cell, mode-resampled,
# 0 outside NLCD; scripts/make_nlcd_class_zarr.py). Two axes, keys
# ``val_landcover/<axis>/<var>/<metric>/<group>``:
#   cell — the group of the station's own 100 m cell;
#   nbhd — the dominant group within ±radius_px cells (default 5 -> an 11 x 11 = 1.1 km window).
# The strata cover exactly NLCD's extent: a station whose own cell is outside NLCD is excluded
# from both axes. Land cover is static (neither side's error), so per-group skill_fc vs the raw
# background is honest, exactly like the terrain ladder.
_LC_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("water", (11, 12)),
    ("dev_open", (21,)),
    ("dev_lowmed", (22, 23)),
    ("dev_high", (24,)),
    ("barren", (31,)),
    ("forest", (41, 42, 43)),
    ("shrub", (51, 52)),
    ("grass", (71, 72, 73, 74)),
    ("pasture", (81,)),
    ("crops", (82,)),
    ("wetland", (90, 95)),
)
_LC_LABELS: tuple[str, ...] = tuple(g for g, _ in _LC_GROUPS)
_LANDCOVER_NS = "val_landcover"


def build_landcover_strat(cfg: DictConfig, min_count: float, radius_px: int = 5) -> dict | None:
    """The ``landcover_strat`` spec :func:`eval_sample_metrics` consumes, from the composed cfg's
    ``nlcd`` dataset child. ``None`` (auto-noop) when the recipe has no such child or it carries
    no ``lc_class`` variable."""
    children = OmegaConf.select(cfg, "dataset.datasets") or {}
    child = children.get("nlcd") if children else None
    if child is None:
        return None
    lvars = list(next(iter(child.data_vars.values())))
    if "lc_class" not in lvars:
        return None
    return {
        "enabled": True,
        "min_count": float(min_count),
        "idx": lvars.index("lc_class"),
        "radius_px": int(radius_px),
        "axes": ("cell", "nbhd"),
    }


def ensure_landcover_child(cfg: DictConfig) -> tuple[str, ...]:
    """When ``val.landcover_strat.enabled``, make sure the eval-only ``nlcd`` dataset child exists
    (added in place from ``val.landcover_strat.path`` when the recipe lacks it) and return
    ``("nlcd",)`` for the eval loader's ``extra_keys``; otherwise ``()``. The child is never a
    model input. The data release ships no land-cover raster, so the path has no default."""
    lc_cfg = OmegaConf.select(cfg, "val.landcover_strat")
    if lc_cfg is None or not bool(lc_cfg.get("enabled", False)):
        return ()
    if OmegaConf.select(cfg, "dataset.datasets.nlcd") is None:
        if not lc_cfg.get("path"):
            raise ValueError(
                "val.landcover_strat.enabled=true needs val.landcover_strat.path: a zarr store of "
                "land-cover classes on the 100 m grid (variable 'lc_class', raw NLCD codes). "
                "The data release does not include one."
            )
        with open_dict(cfg):
            cfg.dataset.datasets.nlcd = {
                "_target_": "vernier.data.dataset.ZarrDataset",
                "path": str(lc_cfg.path),
                "crs": "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs",
                "chunks": None,
                "x_dim": "x",
                "y_dim": "y",
                "grid_res_m": 100.0,
                # on the fine lattice, centre labels
                "coord_offset_m": [0.0, 0.0],
                "normalize": False,
                "data_vars": {"nlcd": ["lc_class"]},
            }
    return ("nlcd",)


def landcover_strat_ids(lc: torch.Tensor, spec: dict, hw: tuple[int, int], t: int) -> dict[str, torch.Tensor]:
    """``{axis: (B, 1, T, H, W) int64 group ids}`` from the ``nlcd`` stream ``lc`` ``(B, C, T_t, h, w)``
    (raw NLCD codes; 0 = outside NLCD). Codes are resized to ``hw`` by nearest neighbour; a static
    field is broadcast to the ``t`` output frames. Unknown codes and cells outside NLCD -> −1."""
    lut = torch.full((256,), -1, dtype=torch.long, device=lc.device)
    for gi, (_name, group_codes) in enumerate(_LC_GROUPS):
        lut[list(group_codes)] = gi
    codes = lc[:, int(spec["idx"])].float()  # (B, T_t, h, w)
    if tuple(codes.shape[-2:]) != tuple(hw):
        codes = F.interpolate(codes, size=tuple(hw), mode="nearest")
    g = lut[codes.round().long().clamp(0, 255)]  # (B, T_t, H, W)
    out: dict[str, torch.Tensor] = {}
    axes = tuple(spec.get("axes", ("cell", "nbhd")))
    if "cell" in axes:
        out["cell"] = g
    if "nbhd" in axes:
        b, tt, h, w = g.shape
        ng = len(_LC_GROUPS)
        oh = F.one_hot(g.clamp_min(0), ng).to(torch.float32) * (g >= 0).unsqueeze(-1).float()
        oh = oh.permute(0, 1, 4, 2, 3).reshape(b * tt, ng, h, w)
        r = int(spec.get("radius_px", 5))
        cnt = F.avg_pool2d(oh, 2 * r + 1, stride=1, padding=r, count_include_pad=False)
        dom = cnt.argmax(dim=1).reshape(b, tt, h, w)
        ok = (cnt.sum(dim=1).reshape(b, tt, h, w) > 0) & (g >= 0)
        out["nbhd"] = torch.where(ok, dom, torch.full_like(dom, -1))
    for k, v in out.items():
        if v.shape[1] != t:
            v = v[:, :1].expand(v.shape[0], t, *v.shape[2:]).contiguous()
        out[k] = v.unsqueeze(1)
    return out


# Distance-to-train stratification (val_trainprox/{dist,reach}/<var>/...): spatial splits only.
# Every scored val/test station is tagged by its distance to the nearest TRAIN station — no
# val/test observation is ever supervised (the target raster only places the split's own
# stations), but a station near a tile edge sits a few km from supervised train stations, so
# this measures how much border proximity flatters the held-out score. `dist`: Euclidean bands;
# `reach`: whether a training crop could cover the station (Chebyshev distance vs the snapped
# random-crop reach from its anchor: 13.2 km at 144 px, 24 km at 240 px).
_TRAINPROX_NS = "val_trainprox"
_PROX_DIST_EDGES_KM: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 15.0, 25.0)
_PROX_DIST_LABELS: tuple[str, ...] = ("lt2km", "2-5km", "5-10km", "10-15km", "15-25km", "gt25km")
_PROX_REACH_KM: tuple[float, ...] = (13.2, 24.0)
_PROX_REACH_LABELS: tuple[str, ...] = ("in144reach", "in240reach_only", "beyond240reach")
_PROX_LABELS: dict[str, tuple[str, ...]] = {"dist": _PROX_DIST_LABELS, "reach": _PROX_REACH_LABELS}
# Station-NETWORK axis (opt-in val.trainprox_strat.network): the scored station's network category from its
# station-ID provider (non-mesonet ASOS / AWOS / ISD and NonFedAWOS = airport), on the same identity path as dist / reach.
_PROX_NET_LABELS: tuple[str, ...] = ("airport", "raws", "cwop", "mesowest", "dot", "other")
_PROX_LABELS["net"] = _PROX_NET_LABELS


def _scalar_bucket_ids(x: torch.Tensor, edges: tuple[float, ...]) -> torch.Tensor:
    """int64 stratum ids into half-open ``[lo, hi)`` ``edges`` (open-ended top), SAME SHAPE
    as ``x``; values below ``edges[0]`` and NaN -> −1 (excluded from every pooling)."""
    bounds = torch.tensor(edges[:-1], dtype=x.dtype, device=x.device)
    out = torch.bucketize(x, bounds, right=True) - 1
    return out.masked_fill(x.isnan(), -1)


def accum_scalar_strata(
    add,
    base: str,
    labels: tuple[str, ...],
    ids: torch.Tensor,
    pred: torch.Tensor,
    obs: torch.Tensor,
    m: torch.Tensor | None = None,
    *,
    tag: str = "",
    fuel: bool = True,
) -> None:
    """Pool the SIGNED error ``pred − obs`` per stratum into ``add(key, numerator, count)``
    under ``<base>/{phys/bias,phys/mae,mse}/<label>`` (``tag='hrrr/'`` emits the baseline's
    ``mse`` fuel and its own per-stratum ``hrrr/phys/bias`` and ``hrrr/phys/mae``, so a regime's model bias
    and mae can be read against HRRR's; ``fuel=False`` skips the mse). Grouped with ``torch.bincount`` over
    the per-CELL ``ids``; ``ids < 0`` and cells outside ``m`` are excluded from numerators
    AND counts. One device sync per accumulator. Shared by the wind (speed) and thermo
    (t2m / td) ladders — see :func:`accum_wind_strata`."""
    sel = ids >= 0
    if m is not None:
        sel = sel & m
    if not bool(sel.any()):
        return
    k = ids[sel]
    e = (pred - obs)[sel].double()
    nb = len(labels)
    cnt = torch.bincount(k, minlength=nb).tolist()
    if tag or fuel:
        sq = torch.bincount(k, weights=e * e, minlength=nb).tolist()
    sm = torch.bincount(k, weights=e, minlength=nb).tolist()
    sa = torch.bincount(k, weights=e.abs(), minlength=nb).tolist()
    if tag:  # baseline: skill fuel + its own per-stratum bias and mae (paper Figure 3d/e: model vs HRRR per bin)
        for b, c in enumerate(cnt):
            if c:
                add(f"{base}/{tag}mse/{labels[b]}", sq[b], float(c))
                add(f"{base}/{tag}phys/bias/{labels[b]}", sm[b], float(c))
                add(f"{base}/{tag}phys/mae/{labels[b]}", sa[b], float(c))
        return
    for b, c in enumerate(cnt):
        if not c:
            continue
        lab = labels[b]
        add(f"{base}/phys/bias/{lab}", sm[b], float(c))
        add(f"{base}/phys/mae/{lab}", sa[b], float(c))
        if fuel:
            add(f"{base}/mse/{lab}", sq[b], float(c))


def wind_speed_of(t: torch.Tensor, variables: list[str]) -> torch.Tensor | None:
    """Physical wind SPEED as ``(B,1,T,H,W)`` from a PHYSICAL absolute tensor ``t``
    ``(B,C,T,H,W)`` whose channels are ``variables``.

    The single objective-agnostic funnel: a native ``wind_speed`` channel reads
    straight through; a ``u10``/``v10`` pair reduces with ``|(u,v)|``; anything else returns ``None`` so the
    caller auto-noops. NOTHING downstream of this function knows which objective is
    in play — that is the point.
    """
    if _WS_VAR in variables:
        i = variables.index(_WS_VAR)
        return t[:, i : i + 1]
    if "u10" in variables and "v10" in variables:
        iu, iv = variables.index("u10"), variables.index("v10")
        return t[:, [iu, iv]].pow(2).sum(1, keepdim=True).clamp_min(1e-12).sqrt()
    return None


def wind_speed_mask(mask: torch.Tensor | None, variables: list[str]) -> torch.Tensor | None:
    """``(B,1,T,H,W)`` bool mask of cells where the SPEED is defined: the
    ``wind_speed`` channel's own mask, or — for a component pair — the INTERSECTION of
    the u10 and v10 masks. Speed is cross-channel, so the per-variable masks the
    surrounding metric code slices independently are NOT sufficient here.
    ``None`` in -> ``None`` out (dense)."""
    if mask is None:
        return None
    if mask.shape[1] == 1:
        return mask.bool()
    if mask.shape[1] == len(variables):
        if _WS_VAR in variables:
            i = variables.index(_WS_VAR)
            return mask[:, i : i + 1].bool()
        if "u10" in variables and "v10" in variables:
            iu, iv = variables.index("u10"), variables.index("v10")
            return mask[:, iu : iu + 1].bool() & mask[:, iv : iv + 1].bool()
    return mask[:, :1].bool()


def _ws_bucket_ids(speed: torch.Tensor, edges: tuple[float, ...] = _WS_EDGES) -> torch.Tensor:
    """int64 stratum ids into ``_WS_EDGES``, SAME SHAPE as ``speed`` — per-CELL, unlike
    the per-sample :func:`_lead_bucket_ids`. Edges are half-open ``[lo, hi)`` with an
    open-ended top, so every finite non-negative speed lands in exactly one stratum;
    NaN / negative -> −1 (excluded from every pooling)."""
    # `right=True` puts a value exactly ON an edge in the UPPER stratum, matching the
    # half-open [lo, hi) intent; the −1 shifts from "boundaries crossed" to stratum index,
    # which also lands negatives on −1 for free. NaN must be masked EXPLICITLY: bucketize
    # sends it past the last boundary, i.e. it would silently count as hurricane-force.
    bounds = torch.tensor(edges[:-1], dtype=speed.dtype, device=speed.device)
    out = torch.bucketize(speed, bounds, right=True) - 1
    return out.masked_fill(speed.isnan(), -1)


def wind_dir_error_deg(pred: torch.Tensor, obs: torch.Tensor, iu: int, iv: int) -> torch.Tensor:
    """Signed angular error ``θ_pred − θ_obs`` of two physical ``(B,C,T,H,W)`` vector
    fields, in degrees, wrapped to ``[−180, 180]`` (exactly opposite vectors land on either
    sign by float rounding), as ``(B,1,T,H,W)``. ``θ = atan2(v, u)`` (math convention), so a
    positive error means the predicted vector is rotated counter-clockwise of the observed
    one; the wrap makes 350° vs 10° a 20° error, not 340°. Direction is undefined at zero
    speed — the caller gates on the observed speed (``wind_dir.min_speed``); this does not."""
    a = torch.atan2(pred[:, iv : iv + 1].float(), pred[:, iu : iu + 1].float())
    b = torch.atan2(obs[:, iv : iv + 1].float(), obs[:, iu : iu + 1].float())
    d = torch.remainder(a - b + math.pi, 2.0 * math.pi) - math.pi
    return d * (180.0 / math.pi)


def vector_wind_difference(pred: torch.Tensor, obs: torch.Tensor, iu: int, iv: int) -> torch.Tensor:
    """Vector wind difference ``|V_pred − V_obs|`` (m/s) of two physical ``(B,C,T,H,W)``
    fields, as ``(B,1,T,H,W)`` — charges both a speed and a direction error (the component
    MSE is its square, split across u10 / v10)."""
    du = pred[:, iu : iu + 1].float() - obs[:, iu : iu + 1].float()
    dv = pred[:, iv : iv + 1].float() - obs[:, iv : iv + 1].float()
    return (du * du + dv * dv).clamp_min(1e-12).sqrt()


def accum_gated_wind(
    add,
    pred: torch.Tensor,
    obs: torch.Tensor,
    bg: torch.Tensor | None,
    gate: torch.Tensor,
    variables: list[str],
) -> None:
    """u10 / v10 / wind speed at the direction gate's cells (``val_wind/gated/<var>/*``): the
    component and speed errors where the observed wind clears ``wind_dir.min_speed`` (station
    direction is unreliable below ~1.6 m/s), beside the all-station ``val/<var>/*``. ``pred`` /
    ``obs`` / ``bg`` are physical ``(B,C,T,H,W)`` fields over ``variables``, ``gate`` the
    ``(B,1,T,H,W)`` boolean the direction report uses. Adds the model's mae / bias / mse and,
    with a background, its mae / mse on the same cells (skill_fc in ``_combine_val_metrics``)."""
    n = float(gate.sum())
    if n == 0:
        return
    iu, iv = variables.index("u10"), variables.index("v10")
    s_bg = wind_speed_of(bg, variables) if bg is not None else None
    fields = (
        ("u10", pred[:, iu : iu + 1], obs[:, iu : iu + 1], bg[:, iu : iu + 1] if bg is not None else None),
        ("v10", pred[:, iv : iv + 1], obs[:, iv : iv + 1], bg[:, iv : iv + 1] if bg is not None else None),
        (_WS_VAR, wind_speed_of(pred, variables), wind_speed_of(obs, variables), s_bg),
    )
    for name, p, o, b in fields:
        if p is None or o is None:
            continue
        e = (p.float() - o.float())[gate].double()
        add(f"val_wind/gated/{name}/phys/mae", float(e.abs().sum()), n)
        add(f"val_wind/gated/{name}/phys/bias", float(e.sum()), n)
        add(f"val_wind/gated/{name}/mse", float((e * e).sum()), n)
        if b is not None:
            eb = (b.float() - o.float())[gate].double()
            add(f"val_wind/gated/{name}/hrrr/mae", float(eb.abs().sum()), n)
            add(f"val_wind/gated/{name}/hrrr/mse", float((eb * eb).sum()), n)


def accum_wind_strata(
    add,
    axis: str,
    ids: torch.Tensor,
    s_pred: torch.Tensor,
    s_obs: torch.Tensor,
    m: torch.Tensor | None = None,
    *,
    tag: str = "",
    fuel: bool = True,
) -> None:
    """Pool the SIGNED speed error ``s_pred − s_obs`` (physical m/s) per wind stratum
    into ``add(key, numerator, count)``, grouped with ``torch.bincount`` over the
    per-CELL stratum ``ids``. Cells with ``ids < 0`` (NaN/negative speed) and cells
    outside ``m`` are excluded from BOTH the numerators and the counts.

    ``tag=""`` (the model) emits the published ``phys/bias`` + ``phys/mae``, plus the
    internal ``mse`` skill fuel when ``fuel``; ``tag='hrrr/'`` emits the baseline's
    ``mse`` fuel ONLY — :func:`_combine_val_metrics` turns the pair into ``skill_fc``
    and drops both. ``fuel=False`` skips the mse entirely (for an axis that publishes no
    skill, where accumulating it would be a bincount and 18 device syncs per batch thrown
    straight away).

    The per-stratum COUNT is deliberately NOT accumulated as a metric (num/cnt would
    combine to 1.0); _combine surfaces it from the pooled ``counts`` of ``phys/bias``,
    the same way the structure-function ``n_pairs@`` are surfaced.
    """
    accum_scalar_strata(add, f"val_wind/{axis}/{_WS_VAR}", _WS_LABELS, ids, s_pred, s_obs, m, tag=tag, fuel=fuel)


_WS_ENS_MEAN_NS = "val_ens_mean/wind_speed_mean_members"  # + /<axis>/{bias,mae}/<W>: ensemble-mean speed strata


def accum_wind_spread_strata(
    add, axis: str, ids: torch.Tensor, member_speed: torch.Tensor, obs_speed: torch.Tensor
) -> None:
    """Spread-skill of the MEMBER speeds per wind stratum: does the ensemble spread follow the
    wind regime? ``member_speed`` is ``(K,N)`` and ``obs_speed`` / ``ids`` ``(N,)`` at the paired station
    cells. Pools the member-speed variance (ddof 1) and the squared error of the mean member speed, the
    ``val_ens/wind_speed`` spread-skill definitions, under ``val_wind/<axis>/wind_speed/{_ens_var,
    _ensmean_se,_ens_m}/<W>``; _combine_val_metrics turns them into ``spread``, ``ens_rmse`` and
    ``spread_skill``. ``bg`` strata (the raw HRRR speed) are the forecast-side reading; ``obs`` strata are
    truth-selected, where even a perfect ensemble reads over-dispersed when calm and under-dispersed when windy."""
    k = member_speed.shape[0]
    if k < 2:
        return
    sel = (ids >= 0) & torch.isfinite(obs_speed) & torch.isfinite(member_speed).all(0)
    if not bool(sel.any()):
        return
    x, y, b = member_speed[:, sel].double(), obs_speed[sel].double(), ids[sel]
    nb = len(_WS_LABELS)
    cnt = torch.bincount(b, minlength=nb).tolist()
    var = torch.bincount(b, weights=x.var(0), minlength=nb).tolist()
    se = torch.bincount(b, weights=(x.mean(0) - y).square(), minlength=nb).tolist()
    base = f"val_wind/{axis}/{_WS_VAR}"
    for i, c in enumerate(cnt):
        if c:
            lab = _WS_LABELS[i]
            add(f"{base}/_ens_var/{lab}", var[i], float(c))
            add(f"{base}/_ensmean_se/{lab}", se[i], float(c))
            add(f"{base}/_ens_m/{lab}", float(k * c), float(c))


def accum_strata_crps(
    add,
    base: str,
    labels: tuple[str, ...],
    ids: torch.Tensor,
    members: torch.Tensor,
    obs: torch.Tensor,
    hrrr: torch.Tensor | None = None,
    *,
    crps: bool = True,
    ens_mean: bool = False,
    ssr: bool = False,
) -> None:
    """Ensemble fair CRPS per stratum, ``<base>/crps/<label>``, and with ``hrrr`` the background's MAE and bias on the
    same cases, ``<base>/hrrr/phys/{mae,bias}/<label>`` (skill by HRRR bucket). With ``ens_mean``
    the ensemble MEAN scored as a point forecast, ``<base>/ens_mean/phys/{bias,mae}/<label>``: the det's
    ``<base>/phys/{bias,mae}/<label>`` on the member mean ("treat the ens mean to get the same
    buckets as we did for the det"; a probabilistic rescore's own ``<base>/phys/*`` keys score member 0). For wind
    speed ``members`` are member SPEEDS, so the mean is the mean member speed (as val_ens_mean/wind_speed_mean_members).
    ``crps=False`` writes only the ensemble-mean keys (the lead ladder, whose CRPS lives in val_ens_lead_time).
    ``members`` (K, N), ``obs`` / ``hrrr`` / ``ids`` (N,) in physical units; ids -1 are excluded. On the ``obs`` axis
    the outcome selects the cases (improper: it favours over-forecasting the extremes), logged anyway so the ensemble
    sits beside the det's obs-binned MAE; prefer the ``bg`` axis for skill. _combine_val_metrics
    keeps these for the populated strata (the member-0 bias count floor) like the other keys.
    ``ssr`` also pools the spread-skill sums per stratum, ``<base>/{_ens_var,_ensmean_se,_ens_m}/<label>``
    (member variance ddof 1, ensemble-mean squared error, K; as accum_wind_spread_strata), which _combine_val_metrics turns
    into ``<base>/{spread,ens_rmse,spread_skill}/<label>`` (finite-K corrected) for the val_thermo ladders."""
    if members.shape[0] < 2 or not (crps or ens_mean or hrrr is not None):
        return
    sel = (ids >= 0) & torch.isfinite(obs) & torch.isfinite(members).all(0)
    if hrrr is not None:
        sel &= torch.isfinite(hrrr)
    if not bool(sel.any()):
        return
    b, nb, y = ids[sel], len(labels), obs[sel].double()
    cnt = torch.bincount(b, minlength=nb).tolist()
    sums: dict[str, list[float]] = {}
    if crps:
        cm = crps_fair_map(members[:, sel].float(), obs[sel].float()).double()
        sums["crps"] = torch.bincount(b, weights=cm, minlength=nb).tolist()
    if ens_mean:
        em = members[:, sel].double().mean(0) - y
        sums["ens_mean/phys/mae"] = torch.bincount(b, weights=em.abs(), minlength=nb).tolist()
        sums["ens_mean/phys/bias"] = torch.bincount(b, weights=em, minlength=nb).tolist()
    if ssr:
        xs = members[:, sel].double()
        sums["_ens_var"] = torch.bincount(b, weights=xs.var(0), minlength=nb).tolist()
        sums["_ensmean_se"] = torch.bincount(b, weights=(xs.mean(0) - y).square(), minlength=nb).tolist()
        sums["_ens_m"] = [float(members.shape[0]) * c for c in cnt]
    if hrrr is not None:
        err = hrrr[sel].double() - y
        sums["hrrr/phys/mae"] = torch.bincount(b, weights=err.abs(), minlength=nb).tolist()
        sums["hrrr/phys/bias"] = torch.bincount(b, weights=err, minlength=nb).tolist()
    for i, c in enumerate(cnt):
        if c:
            for metric, v in sums.items():
                add(f"{base}/{metric}/{labels[i]}", v[i], float(c))


def accum_wind_ensmean_strata(
    add, axis: str, strat_speed: torch.Tensor, member_speed: torch.Tensor, obs_speed: torch.Tensor
) -> None:
    """ENSEMBLE-MEAN speed error per wind stratum: the bias and MAE of the mean member speed,
    ``val_ens_mean/wind_speed_mean_members/<axis>/{bias,mae}/<W>``, on the det's val_wind ladder ``_WS_LABELS``
    (the same buckets as the bucket twCRPS; Beaufort F0..F10+ with a pooled F8+ before). The
    ensemble-mean counterpart of the member-0 ``val_wind/<axis>/wind_speed/phys/{bias,mae}``.
    ``member_speed`` is ``(K,N)``; ``obs_speed`` and ``strat_speed`` (the observed speed on ``obs``, the raw HRRR
    speed on ``bg``) are ``(N,)`` at the paired station cells. _combine_val_metrics adds the station-hour count
    per stratum (``.../<axis>/count/<W>``) and applies no count floor. Enabled by val.wind_strat.ens_mean_beaufort
    (the train_job rescore). K = 1 is a deterministic forecast, its own ensemble mean: a det rescore reports the same
    keys from its single forecast ("the buckets should work for deterministic and prob model
    rescores"), so det and prob rescores fill one table."""
    ids = _ws_bucket_ids(strat_speed, _WS_EDGES)
    sel = (ids >= 0) & torch.isfinite(obs_speed) & torch.isfinite(member_speed).all(0)
    if not bool(sel.any()):
        return
    err = member_speed[:, sel].double().mean(0) - obs_speed[sel].double()
    b, nb = ids[sel], len(_WS_LABELS)
    cnt = torch.bincount(b, minlength=nb).tolist()
    bias = torch.bincount(b, weights=err, minlength=nb).tolist()
    ae = torch.bincount(b, weights=err.abs(), minlength=nb).tolist()
    for lab, c, bias_sum, ae_sum in zip(_WS_LABELS, cnt, bias, ae, strict=True):
        if c:
            add(f"{_WS_ENS_MEAN_NS}/{axis}/bias/{lab}", bias_sum, float(c))
            add(f"{_WS_ENS_MEAN_NS}/{axis}/mae/{lab}", ae_sum, float(c))


# ---------------------------------------------------------------------------
# Lead-stratified metrics (forecast conditioner): per-var mse/mae/crps (+ derived
# skill) pooled per lead BUCKET (scalars, `val_lead_time/<var>/<metric>/<Lxx-yy>`).
# The validator rebuilds compressed by-lead line panels per (var, metric) from the
# accumulated per-pass history in val_stats.jsonl (:func:`lead_step_lines`) —
# resume-proof, since the jsonl is append-only. No 3-D surfaces.

_LEAD_BUCKETS: tuple[tuple[int, int], ...] = ((1, 6), (7, 12), (13, 18), (19, 24), (25, 36), (37, 48))
_LEAD_LABELS = tuple(f"L{a:02d}-{b:02d}" for a, b in _LEAD_BUCKETS)
_LEAD_MIDS = tuple((a + b) / 2.0 for a, b in _LEAD_BUCKETS)


def _scored_lead(batch: dict, metadata: dict) -> torch.Tensor | None:
    """(B,) lead [h] of the SCORED frame — what every val_lead_time/* / val_ens_lead_time/*
    bucket and the lead strata pool on. The loader ships it as ``lead_hour_scored`` (the
    ref_frame frame's lead); batches without it (older loaders, dummy data) fall back to the
    model's ``lead_hour`` input, which on a T>1 window with ``lead_hour_frame: start`` is the
    window's FIRST lead (pre-2026-10-14 bucketing). The model's AdaLN lead input is NOT
    changed by this — it still follows ``forecast_corrector.lead_hour``."""
    from vernier.data.fm_loader import SCORED_LEAD_KEY

    v = batch.get(SCORED_LEAD_KEY)
    return v if torch.is_tensor(v) else metadata.get("lead_hour")


def _lead_bucket_ids(lead: torch.Tensor) -> torch.Tensor:
    """(B,) int64 bucket ids into ``_LEAD_BUCKETS``; −1 = outside every bucket (e.g. lead 0)."""
    lv = lead.detach().reshape(-1).round().long()
    out = torch.full_like(lv, -1)
    for i, (a, b) in enumerate(_LEAD_BUCKETS):
        out = torch.where((lv >= a) & (lv <= b), torch.full_like(out, i), out)
    return out


def _lead_series(
    rows: list[dict], split: str = "val"
) -> tuple[list[int], dict[tuple[str, str], dict[tuple[int, int], float]]]:
    """Parse per-pass jsonl-style rows into ``(steps, {(var, metric): {(step_i, bucket_i): v}})``
    for the ``<split>_lead_time`` namespace. Metrics: mae, crps, skill_fc, skill_an (legacy
    plain ``skill`` rows map to skill_fc — they were vs the forecast baseline). Duplicate
    steps keep the LAST row (re-validation)."""
    import re

    # phys_mae is the public error metric (PHYSICAL units); plain mae (pre-phys, z-space
    # rows) is deliberately NOT parsed — mixing units in one panel lies.
    key_re = re.compile(rf"^{split}_lead_time_(.+?)_(phys_mae|skill_an|skill_fc|skill)_(L\d{{2}}-\d{{2}})$")
    # crps moved OUT of {split}_lead_time/<var>/phys/ into {split}_ens_lead_time/<var>/
    # (the val_ens/ rename) — matched separately (both the NEW
    # shape and the OLD pre-rename phys_crps shape) and folded into the SAME "phys/crps"
    # panel below, so a run's history stays one continuous line across the rename.
    crps_re = re.compile(rf"^{split}_ens_lead_time_(.+?)_crps_(L\d{{2}}-\d{{2}})$")
    legacy_crps_re = re.compile(rf"^{split}_lead_time_(.+?)_phys_crps_(L\d{{2}}-\d{{2}})$")
    by_step: dict[int, dict] = {}
    for r in rows:
        if "step" in r:
            by_step[int(r["step"])] = r
    steps = sorted(by_step)
    series: dict[tuple[str, str], dict[tuple[int, int], float]] = {}
    for si, st in enumerate(steps):
        for k, v in by_step[st].items():
            m = key_re.match(k)
            if m and not k.startswith(
                (f"{split}_lead_time_hrrr_", f"{split}_lead_time_an_ref_", f"{split}_lead_time_mu_")
            ):
                vn, metric, lab = m.groups()
                if metric == "skill":  # pre-split rows: plain skill was vs the forecast baseline
                    metric = "skill_fc"
                metric = metric.replace("phys_", "phys/")  # panel path: <var>/phys/mae_by_lead
                series.setdefault((vn, metric), {})[(si, _LEAD_LABELS.index(lab))] = float(v)
                continue
            m2 = crps_re.match(k) or legacy_crps_re.match(k)
            if m2:
                vn, lab = m2.groups()
                series.setdefault((vn, "phys/crps"), {})[(si, _LEAD_LABELS.index(lab))] = float(v)
    return steps, series


def _lead_panels(series: dict) -> dict[tuple[str, str], list[tuple[str, str, dict]]]:
    """Group (var, metric) series into panels: mae/crps stand alone; the two skills share
    ONE ``skill`` panel per var — **fc dashed, an solid** — so the baselines compare in
    place. Returns ``{(var, panel): [(legend_suffix, dash, grid), ...]}``."""
    panels: dict[tuple[str, str], list[tuple[str, str, dict]]] = {}
    for (vn, metric), grid in sorted(series.items()):
        if metric == "skill_fc":
            panels.setdefault((vn, "skill"), []).append(("fc", "dash", grid))
        elif metric == "skill_an":
            panels.setdefault((vn, "skill"), []).append(("an", "solid", grid))
        else:
            panels.setdefault((vn, metric), []).append(("", "solid", grid))
    return panels


def lead_profile_lines(rows: list[dict], split: str = "test") -> list[tuple[str, Any]]:
    """Single-pass compressed view (the TEST pass): one plotly 2-D chart per (var, metric)
    with the metric PROFILE vs lead (x = bucket midpoints) — one line per step in ``rows``
    (the test pass has exactly one). The two skills share ONE ``skill_vs_lead`` chart
    (fc dashed / an solid). Keyed ``<split>_lead_time/<var>/<metric>_vs_lead``."""
    steps, series = _lead_series(rows, split=split)
    if not series:
        return []
    try:
        import plotly.graph_objects as go
    except ImportError:
        return []
    figs: list[tuple[str, Any]] = []
    for (vn, panel), traces in sorted(_lead_panels(series).items()):
        fig = go.Figure()
        for suffix, dash, grid in traces:
            for si, st in enumerate(steps):
                pts = sorted((lb, v) for (s_i, lb), v in grid.items() if s_i == si)
                if pts:
                    name = " ".join(x for x in (f"step {st}" if len(steps) > 1 else "", suffix) if x) or panel
                    fig.add_trace(
                        go.Scatter(
                            x=[_LEAD_MIDS[lb] for lb, _ in pts],
                            y=[v for _, v in pts],
                            mode="lines+markers",
                            name=name,
                            line=dict(dash=dash),
                            showlegend=len(steps) > 1 or bool(suffix),
                        )
                    )
        fig.update_layout(
            title=f"{vn} · {panel} vs lead" + (" (fc dashed / an solid)" if panel == "skill" else ""),
            xaxis=dict(title="lead (h)", tickvals=list(_LEAD_MIDS), ticktext=list(_LEAD_LABELS)),
            yaxis_title=panel,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        figs.append((f"{split}_lead_time/{vn}/{panel}_vs_lead", fig))
    return figs


def lead_step_lines(rows: list[dict], split: str = "val") -> list[tuple[str, Any]]:
    """The COMPRESSED 2-D view of the per-pass history: one plotly line chart per (var,
    metric) with a line per lead bucket (x = training step), keyed
    ``<split>_lead_time/<var>/<metric>_by_lead``. Buckets are color-graded short→long lead.
    The two skills share ONE ``skill_by_lead`` chart — **fc dashed, an solid**, same bucket
    color — so the fc−an gap at a bucket reads as the forecast's own degradation there."""
    steps, series = _lead_series(rows, split=split)
    if not series:
        return []
    try:
        import plotly.graph_objects as go
        from plotly.colors import sample_colorscale
    except ImportError:
        return []
    colors = sample_colorscale("Viridis", [i / max(len(_LEAD_BUCKETS) - 1, 1) for i in range(len(_LEAD_BUCKETS))])
    figs: list[tuple[str, Any]] = []
    for (vn, panel), traces in sorted(_lead_panels(series).items()):
        fig = go.Figure()
        for suffix, dash, grid in traces:
            for lb, lab in enumerate(_LEAD_LABELS):
                pts = sorted((steps[si], v) for (si, b), v in grid.items() if b == lb)
                if not pts:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=[p[0] for p in pts],
                        y=[p[1] for p in pts],
                        mode="lines+markers",
                        name=f"{lab} {suffix}".strip(),
                        line=dict(color=colors[lb], dash=dash),
                    )
                )
        fig.update_layout(
            title=f"{vn} · {panel} by lead" + (" (fc dashed / an solid)" if panel == "skill" else ""),
            xaxis_title="training step",
            yaxis_title=panel,
            legend_title="lead",
            margin=dict(l=0, r=0, t=40, b=0),
        )
        figs.append((f"{split}_lead_time/{vn}/{panel}_by_lead", fig))
    return figs


def is_lead_bucket_key(k: str) -> bool:
    """True for the per-bucket lead scalars (``{val,test}_lead_time/<var>/mae/<Lxx-yy>``,
    ``{val,test}_ens_lead_time/<var>/crps/<Lxx-yy>`` — crps moved here with the
    val_ens/ rename — and ``{val,test}_leadtime_{an,fc}/<var>/skill/<Lxx-yy>``) — kept in
    the payload (console + val_stats.jsonl history, which feeds the by-lead panels) but
    EXCLUDED from the wandb scalar log to avoid 6-panels-per-var×metric clutter."""
    return k.startswith(("val_lead", "test_lead", "val_ens_lead", "test_ens_lead")) and k.rsplit("/", 1)[-1].startswith(
        "L"
    )


def _accum_station_exposure(
    compact: torch.Tensor, seen: torch.Tensor, hours: torch.Tensor, batch: dict, mask: torch.Tensor | None
) -> None:
    """One step's contribution to the ``{train,val,test}/stations/{unique,hours}``
    exposure counters, IN PLACE — shared by the main train loop and
    :func:`eval_sample_metrics` so both accumulate identically.

    ``compact`` is the split's ``StationSubset.compact_rank`` (raw station-array
    position -> compact ``[0, n_kept)`` rank, -1 if not kept), ``seen`` the running
    ``(n_kept,)`` bool bitmap ("has this station EVER appeared"), ``hours`` a 0-d int64
    running total (station-cell, hour) pairs with >=1 valid observation — mutated via
    in-place ops (``seen[...] = True`` / ``hours.add_(...)``) so the caller's tensors
    update without reassignment. No-op (aside from ``hours``) when the batch carries no
    ``stations_sid`` (e.g. sparse mode); no-op entirely on ``hours`` when ``mask`` is
    ``None``. This DOUBLE-COUNTS revisits/epochs by design — it is exposure, not
    coverage."""
    if (sid := batch.get("stations_sid")) is not None:
        sid_flat = sid.reshape(-1)
        ranks = compact[sid_flat.clamp(min=0)]
        sel = (sid_flat >= 0) & (ranks >= 0)
        if bool(sel.any()):
            seen[ranks[sel]] = True
    if mask is not None:
        hours.add_(mask.any(dim=1).sum())


def _crop_offset(v) -> tuple[int, int]:
    """val.crop_offset_px ([dy, dx], default no shift) as an int pair."""
    dy, dx = (int(a) for a in (v or (0, 0)))
    return dy, dx


@torch.no_grad()
def eval_sample_metrics(
    raw_model,
    eval_loader,
    device,
    *,
    nfe: int,
    max_batches: int | None = None,
    var_names: list[str] | None = None,
    val_seed: int = 1234,
    target_mode: str = "absolute",
    residual_mode: str = "nearest",
    residual_stats_name: str = "stations_residual",
    target_abs_stats_name: str = "stations",
    bg_stream: str = "hrrr",
    bg_stats_name: str = "hrrr_an",
    de_residualize: bool = True,
    denormalize: bool = False,
    crps_members: int = 0,
    member_batch: int = 0,
    regression: bool = False,
    lead_time: bool = False,
    struct_bands: list[tuple[float, float]] | None = None,
    struct_res_m: float = 100.0,
    prior_spec: dict | None = None,
    ph_spec: dict | None = None,
    station_subset: Any = None,
    loss_mult: dict | None = None,
    chan_w: dict | None = None,
    energy_cfg: DictConfig | None = None,
    wind_strat: dict | None = None,
    terrain_strat: dict | None = None,
    landcover_strat: dict | None = None,
    wind_dir: dict | None = None,
    score_prior: str | None = None,
    exact_bg: bool = False,
    prior_exact_bg: bool = False,
    smooth_res_m: float = 100.0,
    coarsen_m: float = 0.0,
    struct_members: bool = False,
    energy_phys: bool = False,
    spec_diag: bool = False,
    mean_psd: dict | None = None,
    prediction_provider=None,
    score_members: tuple[int, ...] | None = None,
    ref_frame: Any = None,
    imprint: bool = True,
    progress: dict | None = None,
    twcrps_thresholds: dict[str, tuple[float, ...]] | None = None,
    station_export: dict | None = None,
    twae_thresholds: dict | None = None,
) -> dict[str, Any]:
    """Euler-sample on the next ``n_batches`` from ``eval_it`` (the val pass's
    shared eval iterator — see :func:`eval_flow_loss`; with flow-loss running
    first these are batches ``n_val..n_val+n_batches`` of the deterministic eval
    stream) and accumulate validation metrics vs the ground truth.
    Returns the **raw pooling accumulators**
    ``{"sums", "counts", "img", "img_n", "rank_hist"}`` (not final values): ``_combine_val_metrics``
    sums ``sums``/``counts`` across ranks then forms ``MSE=ΣSE/Σcount`` etc. — a true
    per-cell pooled mean (not a mean-of-per-batch-means). A fixed-seed generator
    keeps the noise (hence the metric) comparable across passes; the SAME transform
    is applied to prediction and target, so it's a fair compare.

    Pooled pointwise (``sums``/``counts``): ``val/{mse,mae}`` + ``val/<var>/{mse,mae}``
    for the prediction, the same under ``val/hrrr/`` for the just-use-HRRR baseline,
    per-variable ``val/<var>/bias`` (mean error, prediction only), and — when
    ``crps_members>=2`` — per-variable ensemble CRPS ``val/<var>/crps`` (M members
    incl. the deterministic draw, all generated in ONE batched forward, masked to
    station cells) plus ``val_ens/<var>/crps`` (the SAME members/obs mapped to
    physical absolute units via ``_to_phys`` — K, m/s — regardless of the eval-space
    flags); ``val/skill`` is derived later from the
    pooled MSEs. Image metrics (PSNR/SSIM/LPIPS) are a mask-blind
    mean-of-batch-means in ``img``.

    * ``de_residualize`` (default **True**): for ``target_mode='residual'``, add
      the HRRR baseline back so metrics are on the **absolute** field, not the
      residual (no-op for ``absolute``).
    * ``denormalize`` (default **False** — i.e. NOT used by default): keep metrics
      in **normalized** (z-score) units (de-residualized output re-normalized with
      the station stats) so PSNR/SSIM stay valid and runs are comparable.
      ``True`` → **physical** units (K, m/s); image metrics are skipped there
      ([-1,1] assumption). Physical units are otherwise a viz-only concern
      (``render_val_samples`` always renders physical)."""
    from vernier.data.transforms import _upsample_hw, normalize_like, residual_to_absolute
    from vernier.data.transforms import denormalize as _denorm

    # Offline crop evaluation can score prefixes of one generated ensemble (val.score_members /
    # vernier.offline_eval). Capture the scorer's arguments before local names are rebound in the loop.
    nested_kwargs: dict[str, Any] | None = None
    nested_acc: dict[int, dict[str, Any]] = {}
    if score_members:
        import inspect

        call_args = locals().copy()
        nested_kwargs = {
            name: call_args[name]
            for name in inspect.signature(eval_sample_metrics).parameters
            if name not in {"raw_model", "eval_loader", "device"}
        }
        nested_kwargs.update(max_batches=1, score_members=None, station_subset=None, mean_psd=None)
    raw_model.eval()
    g = torch.Generator(device=device).manual_seed(val_seed)  # fallback (dummy path, no idx)
    recon_vars = var_names or ["t2m", "td", "u10", "v10"]
    resid_like = target_mode == "residual"
    # exact_bg (val.exact_bg / hrrr_registered): the batch's `bg_lift` — the baseline the loader
    # ACTUALLY subtracted to form the residual target (physical, target grid) — replaces a second
    # upsample of the cropped coarse stream for de-residualizing obs / predictions and as the
    # HRRR baseline, so the round trip is exact (see vernier.data.transforms.lift_halo).
    _exact_cell: dict[str, torch.Tensor | None] = {"abs": None}
    offline_prior = False  # a prediction_provider batch that ships its own `offline_prior_residual` (Searchlight)

    def _bg(hrrr: torch.Tensor | None) -> tuple[torch.Tensor | None, bool]:
        """(background, background-is-z-scored) for the de-residualization: the exact loader
        baseline when exact_bg, else the z-scored conditioner."""
        if _exact_cell["abs"] is not None:
            return _exact_cell["abs"], False
        return hrrr, True

    def _to_eval_space(t: torch.Tensor, hrrr: torch.Tensor | None) -> torch.Tensor:
        """Map a normalized model tensor into the eval space (normalized by default)."""
        bg, bg_z = _bg(hrrr)
        if resid_like and de_residualize and bg is not None:
            absolute = residual_to_absolute(
                t,
                bg,
                mode=residual_mode,
                variables=recon_vars,
                dim=1,
                resid_name=residual_stats_name,
                hrrr_name=bg_stats_name,
                hrrr_normalized=bg_z,
            )  # physical
            return absolute if denormalize else normalize_like(absolute, target_abs_stats_name, recon_vars, dim=1)
        if denormalize:
            name = residual_stats_name if resid_like else target_abs_stats_name
            return _denorm(t, name, recon_vars, dim=1)
        return t  # already normalized in the model's space

    def _prior_view(fn, t: torch.Tensor, hrrr: torch.Tensor | None) -> torch.Tensor:
        """De-residualize a PRIOR-only residual. The prior is measured against the background it
        was built with: ``bg_lift`` under hrrr_registered (``prior_exact_bg``), else the re-lift of
        the cropped conditioner — so under legacy + val.exact_bg it must NOT be added to the exact
        loader baseline (that would score prior + (lift A − lift B))."""
        if _exact_cell["abs"] is None or prior_exact_bg or offline_prior:
            return fn(t, hrrr)
        saved = _exact_cell["abs"]
        _exact_cell["abs"] = None
        try:
            return fn(t, hrrr)
        finally:
            _exact_cell["abs"] = saved

    def _to_phys(t: torch.Tensor, hrrr: torch.Tensor | None) -> torch.Tensor:
        """PHYSICAL absolute units (K, m/s), independent of the `denormalize` eval-space
        flag — for the val/<var>/phys/* metrics. Works for residual (+background),
        mean_residual (+μ̃ or the frozen μ), or absolute targets, station or analysis."""
        bg, bg_z = _bg(hrrr)
        if resid_like and de_residualize and bg is not None:
            return residual_to_absolute(
                t,
                bg,
                mode=residual_mode,
                variables=recon_vars,
                dim=1,
                resid_name=residual_stats_name,
                hrrr_name=bg_stats_name,
                hrrr_normalized=bg_z,
            )
        name = residual_stats_name if resid_like else target_abs_stats_name
        return _denorm(t, name, recon_vars, dim=1)

    def _bg_phys(hrrr: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """Background field (HRRR / forecast) as a PHYSICAL absolute prediction on the
        target grid — the 'just use the background' baseline for skill."""
        phys = _denorm(hrrr, bg_stats_name, recon_vars, dim=1)
        return _upsample_hw(phys, hw, residual_mode)

    def _phys_to_eval(up: torch.Tensor) -> torch.Tensor:
        """A physical background on the target grid (``_bg_phys``) as the absolute prediction
        in the eval space — the 'just use the background, no model' baseline the skill score
        is measured against."""
        return up if denormalize else normalize_like(up, target_abs_stats_name, recon_vars, dim=1)

    # Pooled accumulators: per-key Σ(numerator) and Σ(count). Combined as ΣSE/Σcnt
    # (mse), ΣAE/Σcnt (mae), ΣE/Σcnt (bias), Σcrps/Σcnt (crps) — a true per-cell mean
    # across batches+ranks, not a mean-of-per-batch-means. Image metrics (PSNR/SSIM/
    # LPIPS) stay a mask-blind mean-of-batch-means in `img`.
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    img_acc: dict[str, float] = {}
    rank_hist_acc: dict[str, list[float]] = {}
    # FGN and FM score the same sampled ensembles, regardless of training loss.
    # FGN additionally reuses its integrated derived-coordinate builder. FM's
    # base target variables use the same z-space kernel; no extra model forwards.
    energy_normalization = (
        str(
            OmegaConf.select(energy_cfg, "val.energy_normalization")
            or OmegaConf.select(energy_cfg, "fgn.energy_normalization", default="sqrt_count")
        )
        if energy_cfg is not None
        else "sqrt_count"
    )
    if energy_normalization not in {"none", "sqrt_count", "count"}:
        raise ValueError("val.energy_normalization must be 'none', 'sqrt_count', 'count' or null (inherit)")
    energy_derived_spec = (
        build_derived_loss_spec(
            energy_cfg,
            recon_vars,
            source_scales=primary_scales(ph_spec, energy_cfg) if ph_spec is not None else None,
        )
        if energy_cfg is not None and regression and model_ensemble_enabled(raw_model)
        else None
    )
    n = 0
    g_crps = torch.Generator(device=device).manual_seed(val_seed + 1)  # fallback ensemble noise (dummy path)
    # val.mean_psd: {"cond_tag": fc|an, "bg_res_m": the coarse stream's native spacing} -> the set-mean radial
    # PSD of model / prior / native-res hrrr per variable (vernier/mean_psd.py), returned under "psd".
    _psd_acc = None
    if mean_psd:
        from vernier.mean_psd import MeanPSD

        _psd_acc = MeanPSD()

    def _add(key: str, num: float, cnt: float) -> None:
        sums[key] = sums.get(key, 0.0) + num
        counts[key] = counts.get(key, 0.0) + cnt

    def _accum_pointwise(
        prefix: str,
        pred: torch.Tensor,
        obs: torch.Tensor,
        mask,
        with_bias: bool,
        var_names: list[str] | None = None,
        pooled: bool = True,
    ) -> None:
        """Pool MSE/MAE (per-var always; cross-var overall only when ``pooled``) — and per-var
        bias when ``with_bias``. ``var_names`` defaults to the primary ``recon_vars`` (override
        for a different-variable target, e.g. the sims subset). ``pooled=False`` drops the overall
        ``{prefix}mse``/``{prefix}mae`` — used for a single-var target where overall == per-var."""
        vns = var_names or recon_vars
        c = pred.shape[1]
        per_var_mask = mask is not None and mask.shape[1] == c
        if pooled:
            se, ae, _e, cnt = masked_error_sums(pred, obs, mask)
            _add(f"{prefix}mse", se, cnt)
            _add(f"{prefix}mae", ae, cnt)
        for i, vn in enumerate(vns):
            mi = mask[:, i : i + 1] if (per_var_mask and mask is not None) else mask
            se, ae, e, cnt = masked_error_sums(pred[:, i : i + 1], obs[:, i : i + 1], mi)
            _add(f"{prefix}{vn}/mse", se, cnt)
            _add(f"{prefix}{vn}/mae", ae, cnt)
            if with_bias:
                _add(f"{prefix}{vn}/bias", e, cnt)

    # Lead stratification (forecast conditioner; see _LEAD_BUCKETS above).
    # `lt_lb` is rebound per batch from metadata (lead_hour); None disables.
    lt_on = bool(lead_time)
    lt_lb: torch.Tensor | None = None

    def _accum_lead(tag: str, pred: torch.Tensor, obs: torch.Tensor, mask, *, phys: bool = False) -> None:
        """Per-var sums pooled per lead BUCKET (`/<Lxx-yy>`). Default (eval-space) call
        accumulates MSE only — internal skill fuel under `val_lead_time/{tag}<var>/mse/`
        (tag '' = model, 'hrrr/'/'an_ref/' = baselines; popped in _combine). ``phys=True``
        (PHYSICAL tensors, K / m/s) emits the public `val_lead_time/<var>/phys/mae/` keys."""
        if lt_lb is None:
            return
        per_var_mask = mask is not None and mask.shape[1] == pred.shape[1]
        for i, vn in enumerate(recon_vars):
            mi = mask[:, i : i + 1] if (per_var_mask and mask is not None) else mask
            d = pred[:, i : i + 1].float() - obs[:, i : i + 1].float()
            m = mi.to(d.dtype).expand_as(d) if mi is not None else torch.ones_like(d)
            dims = tuple(range(1, d.ndim))
            num_b = (d.abs() * m).sum(dims) if phys else (d * d * m).sum(dims)  # per-sample masked sums
            n_b = m.sum(dims)
            key = f"val_lead_time/{vn}/phys/mae" if phys else f"val_lead_time/{tag}{vn}/mse"
            for lb in {int(v) for v in lt_lb.tolist()}:
                if lb < 0:
                    continue
                sel_l = lt_lb == lb
                _add(f"{key}/{_LEAD_LABELS[lb]}", float(num_b[sel_l].sum()), float(n_b[sel_l].sum()))

    # Wind-speed stratification (see the _WS_EDGES block above). `ws_on` gates the whole
    # family; auto-noops when the target carries neither a `wind_speed` channel nor a
    # u10/v10 pair, or when there is no raw HRRR background to define the `bg` axis.
    # A residual target only reaches PHYSICAL ABSOLUTE units when `de_residualize` is on
    # AND a background rode the batch — otherwise `_to_phys` hands back the physical
    # RESIDUAL, whose |(u,v)| is the magnitude of a residual vector, not a wind speed.
    # Bucketing that into Beaufort strata would produce plausible-looking nonsense, so
    # gate the whole family here and re-check the per-batch background below.
    # NB the chain must start with the bare `wind_strat` (not `bool(wind_strat)`) for the
    # narrowing to reach `.get` — semantics are unchanged: a falsy spec still disables.
    ws_on = bool(wind_strat and wind_strat.get("enabled", True) and ((not resid_like) or de_residualize))
    ws_axes = tuple(wind_strat.get("axes", ("bg", "obs"))) if wind_strat else ()
    # The ensemble-mean speed bias / MAE / station-hour count per Beaufort stratum F0..F10+ (rescore only:
    # train_job sets val.wind_strat.ens_mean_beaufort).
    ws_ens_bf = ws_on and bool(wind_strat and wind_strat.get("ens_mean_beaufort", False))
    # Wind direction report (val_wind/dir/*, val_wind/vwd/*): independent of the stratified
    # ladder, same physical-units gate. Scored only where the observed speed clears
    # `min_speed` (m/s, default 1.6 = the paper's direction cohort) — direction is undefined in calm, knot-quantised
    # below that.
    from vernier.dir_crps import DIR_MIN_OBS_SPEED

    wd_on = bool(wind_dir and wind_dir.get("enabled", True) and ((not resid_like) or de_residualize))
    wd_min = float(wind_dir.get("min_speed", DIR_MIN_OBS_SPEED)) if wind_dir else DIR_MIN_OBS_SPEED
    # Terrain (elevation-anomaly) stratification — same physical-units gate; single `dh` axis.
    tr_on = bool(terrain_strat and terrain_strat.get("enabled", True) and ((not resid_like) or de_residualize))
    lc_on = bool(landcover_strat and landcover_strat.get("enabled", True) and ((not resid_like) or de_residualize))

    def _accum_wind(
        axis: str,
        ids: torch.Tensor,
        s_pred: torch.Tensor,
        s_obs: torch.Tensor,
        m: torch.Tensor | None,
        *,
        tag: str = "",
        fuel: bool = True,
    ) -> None:
        accum_wind_strata(_add, axis, ids, s_pred, s_obs, m, tag=tag, fuel=fuel)

    def _accum_phys(pred: torch.Tensor, obs: torch.Tensor, mask, prefix: str = "val") -> None:
        """Per-variable MSE/MAE in PHYSICAL native units under a `phys` subfield —
        ``val/<var>/phys/mse`` (e.g. K²), ``val/<var>/phys/mae`` (e.g. K). These are
        the interpretable numbers. Deliberately NO per-var phys *skill* (it equals the
        eval-space ``val/<var>/skill`` — z-score cancels in the ratio) and NO overall
        (cross-variable pooling mixes units).

        Also accumulates the Taylor/Murphy moments at the SAME valid cells (pooled
        means, second moments, cross moment of prediction p and obs r) — _combine
        derives the phase/amplitude split ``val/<var>/phys/std_ratio`` (σ_pred/σ_obs,
        the amplitude arbiter against real observations) and ``val/<var>/phys/corr``
        (placement). MSE = bias² + (σ_p−σ_r)² + 2σ_pσ_r(1−ρ)."""
        per_var_mask = mask is not None and mask.shape[1] == pred.shape[1]
        for i, vn in enumerate(recon_vars):
            mi = mask[:, i : i + 1] if (per_var_mask and mask is not None) else mask
            p, r = pred[:, i : i + 1].float(), obs[:, i : i + 1].float()
            se, ae, _e, cnt = masked_error_sums(p, r, mi)
            _add(f"{prefix}/{vn}/phys/mse", se, cnt)
            _add(f"{prefix}/{vn}/phys/mae", ae, cnt)
            m = mi.to(p.dtype).expand_as(p) if mi is not None else torch.ones_like(p)
            n = float(m.sum())
            # raw moments in fp64: corr/std_ratio are formed as E[p^2]-E[p]^2 on Kelvin-scale values, which
            # loses precision (and picks up a batch-size dependence) when summed in fp32
            p, r, m = p.double(), r.double(), m.double()
            _add(f"{prefix}/{vn}/phys/_pm1", float((p * m).sum()), n)
            _add(f"{prefix}/{vn}/phys/_pm2", float((p * p * m).sum()), n)
            _add(f"{prefix}/{vn}/phys/_rm1", float((r * m).sum()), n)
            _add(f"{prefix}/{vn}/phys/_rm2", float((r * r * m).sum()), n)
            _add(f"{prefix}/{vn}/phys/_pr", float((p * r * m).sum()), n)

    # Structure-function diagnostic: every recon var is its own scalar group, so each
    # (u10, v10, …) renders as a SEPARATE figure. Empty → feature off (struct_bands None).
    struct_groups: list[list[int]] = []
    struct_gnames: list[str] = []
    if struct_bands:
        for vn in recon_vars:
            struct_groups.append([recon_vars.index(vn)])
            struct_gnames.append(vn)

    # val/test `stations/{unique,hours}` exposure over THIS pass (one full loader
    # iteration) — mirrors the train-loop counters (vernier/train.py's main loop) but
    # local to this call; the caller (_sample_validation) merges across ranks + owns
    # the once-per-process latch.
    _stn_compact = torch.from_numpy(station_subset.compact_rank).to(device) if station_subset is not None else None
    _stn_seen = torch.zeros(station_subset.n_kept if station_subset is not None else 0, dtype=torch.bool, device=device)
    _stn_hours = torch.zeros((), dtype=torch.int64, device=device)
    _val_hrrr_warned = False  # val_hrrr/* skipped on a background/recon_vars channel mismatch: warn once

    fallback_sample_offset = 0

    # Resumable pass (``progress`` = {"dir", "every", "rank", "key"}, from val.progress_dir): every `every`
    # batches this rank saves its raw accumulators and the sample indices (`idx`) it has scored. A rerun of the
    # same pass (same key: tag, n, members, world size) restores them and drops those samples from each batch,
    # so a preempted job continues where it stopped. Samples, not batch numbers, mark progress, so a rerun whose
    # batches are laid out differently (another batch size, a variant pass) still skips exactly the scored ones.
    # The skipped samples are still read by the loader (dropped after collate): resuming late in a pass costs I/O.
    prog_path: Path | None = None
    prog_done: set[int] = set()
    prog_every, prog_key, since_save = 0, "", 0
    if progress is not None and progress.get("dir"):
        prog_path = Path(str(progress["dir"])) / f"rank{int(progress.get('rank', 0))}.pt"
        prog_path.parent.mkdir(parents=True, exist_ok=True)
        prog_every = max(1, int(progress.get("every", 20)))
        prog_key = str(progress.get("key", ""))
        if prog_path.exists():
            st = torch.load(prog_path, map_location="cpu", weights_only=True)
            if st["key"] != prog_key:
                raise RuntimeError(
                    f"{prog_path} holds another pass ({st['key']!r}; this one is {prog_key!r}): remove it to start over"
                )
            sums.update(st["sums"])
            counts.update(st["counts"])
            img_acc.update(st["img"])
            rank_hist_acc.update(st["rank_hist"])
            n = int(st["n"])
            prog_done = set(st["done"])
            if st["stn_seen"] is not None:
                _stn_seen |= st["stn_seen"].to(device)
                _stn_hours += int(st["stn_hours"])
            print(f"[val] resumed {len(prog_done)} scored samples ({n} batches) from {prog_path}", flush=True)

    def _prog_save() -> None:
        assert prog_path is not None
        tmp = prog_path.with_suffix(".tmp")
        torch.save(
            {
                "key": prog_key,
                "sums": sums,
                "counts": counts,
                "img": img_acc,
                "rank_hist": rank_hist_acc,
                "n": n,
                "done": sorted(prog_done),
                "stn_seen": _stn_seen.cpu() if station_subset is not None else None,
                "stn_hours": int(_stn_hours) if station_subset is not None else None,
            },
            tmp,
        )
        os.replace(tmp, prog_path)  # atomic: a kill mid-write leaves the previous save

    # val.station_export (rescore only): one row per scored station cell of every draw (observation, the model or
    # member 0, the ensemble mean and members, HRRR and the prior, physical units) for offline pair analyses
    # (pair / station anomaly correlation, amplitude, sampling support, bootstrap CIs). Rows are buffered and written
    # as <dir>/rank<r>_<ms>.npz on every progress save (before it) and at the end, so a resumed pass loses nothing;
    # a row written twice (a kill between the two saves) is dropped offline by (idx, t, y, x).
    import numpy as np  # local, as elsewhere in this module (np is not a module-level name here)

    _exp_dir = Path(str(station_export["dir"])) if station_export else None
    _exp_rank = int(station_export.get("rank", 0)) if station_export else 0
    _exp_buf: list[dict[str, np.ndarray]] = []
    if _exp_dir is not None:
        _exp_dir.mkdir(parents=True, exist_ok=True)

    def _exp_flush() -> None:
        if _exp_dir is None or not _exp_buf:
            return
        keys = set().union(*(r.keys() for r in _exp_buf))
        data = {k: np.concatenate([r[k] for r in _exp_buf if k in r]) for k in keys if all(k in r for r in _exp_buf)}
        data["vars"] = np.asarray(recon_vars)  # the channel order of obs / gen / hrrr / prior / ens_mean / members
        tmp = _exp_dir / f"rank{_exp_rank}_{time.time_ns() // 1_000_000}.tmp.npz"
        np.savez(tmp, **data)  # type: ignore[arg-type]  # (numpy stubs type **kwds via allow_pickle)
        os.replace(tmp, str(tmp).replace(".tmp.npz", ".npz"))
        _exp_buf.clear()

    it = iter(eval_loader)
    for bi, batch in enumerate(tqdm(it, desc="val-sample", colour="magenta", position=1, leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        if prog_path is not None and since_save >= prog_every:
            _exp_flush()  # before the progress save: a kill between the two only duplicates rows
            _prog_save()  # the accumulators hold exactly the samples in prog_done here (top of the loop)
            since_save = 0
        if batch is None:
            continue
        if prog_path is not None and batch.get("idx") is not None:
            _pids = [int(s) for s in batch["idx"].reshape(-1).tolist()]
            _todo = [j for j, s in enumerate(_pids) if s not in prog_done]
            if not _todo:
                continue
            if len(_todo) < len(_pids):  # collate stacks every key on dim 0
                _tt, _b0 = torch.tensor(_todo), len(_pids)
                # in place: an external stand-in holds this same dict (vernier.external_eval) and must see the subset
                for k, v in list(batch.items()):
                    if v.ndim > 0 and v.shape[0] == _b0:
                        batch[k] = v[_tt]
            prog_done.update(_pids[j] for j in _todo)
            since_save += 1
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        idx = batch.get("idx")  # present for the FIXED val set → per-index noise
        if idx is not None:
            # kept-sample count + an order-free fingerprint of the kept indices (pooled across ranks):
            # two evaluations of the same set must report identical val/n_kept and val/kept_idx_hash.
            _ii = idx.detach().reshape(-1).to("cpu", torch.int64)
            _add("val/_kept", 0.0, float(_ii.numel()))
            _add("val/_kept_hash", float(((_ii * 2654435761) % 2147483647).sum()), 0.0)
        targets, masks, metadata, cond_streams = split_batch(batch, raw_model)
        # Real validation datasets carry global idx. Dummy loaders use stable
        # encounter order, with no global RNG consumption.
        fgn_idx = (
            idx
            if idx is not None
            else torch.arange(fallback_sample_offset, fallback_sample_offset + next(iter(targets.values())).shape[0])
        )
        fallback_sample_offset += next(iter(targets.values())).shape[0]
        primary = next(iter(targets))
        if _stn_compact is not None:  # non-None iff station_subset is
            _accum_station_exposure(_stn_compact, _stn_seen, _stn_hours, batch, masks.get(primary))
        pm_val = None
        if ph_spec is not None and ph_spec.get("objective") == "fm":
            # FM physics_mean: ONE fsmom2 mean solve per batch, injected BEFORE the
            # member tiling below — every CRPS/ensemble member and every sampler step
            # conditions on the SAME `pmean` stream. It also serves the prior baseline
            # and the as-mean member add-back (_rp below) — no second solve.
            pm_val = phys_mean_cond(ph_spec, batch, cond_streams)
        x1 = targets[primary]
        # Pack the deterministic sample (member 0 — noise/metrics bit-identical to the
        # old single pass) AND every CRPS member into ONE batched euler_sample: stack
        # per-member noise on the batch dim, tile the conditioning/metadata to match.
        # The forward batch is B_sub*E (= val.batch_size); members are sliced back out.
        # member 0 doubles as a CRPS member (the dedicated pass is gone), so val/crps
        # uses members {0..E-1} (was {1..M}) — an unbiased reshuffle; pointwise unchanged.
        # Ordinary regressors have no ensemble. FGNMSEncoder is the exception: its
        # learned low-rank draw produces all K members in one vectorized forward.
        fgn_regression = regression and model_ensemble_enabled(raw_model)
        # ConvCNP (objective=convcnp_nll): a regressor with predictive distributions — its
        # members are independent draws (emit="sample") over the E-tiled batch.
        convcnp_model = hasattr(raw_model, "emitting")
        # An external ensemble (val.external=wn3_members, vernier.external_eval): the stand-in returns stored members,
        # one per slot of the E-tiled batch, so it takes the ensemble path like ConvCNP.
        external_ens = regression and int(getattr(raw_model, "external_members", 0) or 0) >= 2
        do_crps = (
            crps_members >= 2
            and masks[primary] is not None
            and (not regression or fgn_regression or convcnp_model or external_ens)
        )
        E = crps_members if do_crps else 1
        B_sub = int(x1.shape[0])
        # FGN members share one x0 (latents carry the spread); a prediction_provider brings its own fields.
        noise_members = 1 if fgn_regression or prediction_provider is not None else E
        if idx is not None:
            noises = [_indexed_noise(targets, idx, val_seed, device, member=m) for m in range(noise_members)]
        else:
            noises = [
                {
                    k: torch.randn(v.shape, generator=(g if m == 0 else g_crps), device=device, dtype=v.dtype)
                    for k, v in targets.items()
                }
                for m in range(noise_members)
            ]
        fgn_ensemble = fgn_regression and E > 1
        x0s = noises[0] if fgn_ensemble else {k: torch.cat([nm[k] for nm in noises], 0) for k in targets}
        if E > 1 and not fgn_ensemble:
            cond_b = {k: v.repeat(E, *([1] * (v.ndim - 1))) for k, v in cond_streams.items()}
            meta_b = {k: (v.repeat(E, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v) for k, v in metadata.items()}
        else:
            cond_b, meta_b = cond_streams, metadata
        # ONE predictor across training, validation, rendering and inference: with a
        # physics head active every path routes through predict_phys_head (adapted to
        # regress_predict's signature), so they cannot diverge.
        # phys-head runs also report the network's own correction (delta_z) per stream
        # here — the input of the bullseye / fineband_bg burn-in metric below.
        ph_corr: dict[str, torch.Tensor] = {}
        _sample = (
            phys_head_sampler(
                ph_spec,
                batch,
                num_members=E if fgn_ensemble else 1,
                z=_indexed_fgn_latents(fgn_idx, val_seed, raw_model.fgn_rank, E, device)
                if model_noise_enabled(raw_model)
                else None,
                dropout_context=evaluation_dropout_context(raw_model, fgn_idx, val_seed, E, device),
                corrections_out=ph_corr,
            )
            if ph_spec is not None and ph_spec.get("objective") != "fm"
            else (regress_predict if regression else euler_sample)
        )
        clean_harvest: list[torch.Tensor] = []  # joint-mean Δ̂, harvested from the first euler forward
        _cds_d = getattr(raw_model, "conv_decoders", None)
        # val.diag.internals: capture the decoder inputs on every dumped batch (the last forward
        # wins = the delivered prediction) and dump the covariate decoder's terms (see below).
        _want_int = False
        if prediction_provider is not None:
            # Searchlight / nested prefix scoring: the fields come from outside (already sampled); a
            # provider may also hand back the network's own corrections as a (fields, corrections) pair.
            offline_prior = "offline_prior_residual" in batch
            provided = prediction_provider(batch)
            if isinstance(provided, tuple):
                gens_all, provided_corr = provided
                ph_corr.clear()
                ph_corr.update(provided_corr)
            else:
                gens_all = provided
        elif fgn_ensemble and ph_spec is not None and 0 < member_batch < E:
            from dataclasses import replace

            from vernier.phys_head import correct_physics_mean, solve_physics_mean

            # val.member_batch: solve the physics once, run the members in chunks; each member keeps
            # its global latent / dropout seed regardless of the chunk size.
            solved = solve_physics_mean(ph_spec, batch, cond_streams)
            latents = (
                _indexed_fgn_latents(fgn_idx, val_seed, raw_model.fgn_rank, E, device)
                if model_noise_enabled(raw_model)
                else None
            )
            context = evaluation_dropout_context(raw_model, fgn_idx, val_seed, E, device)
            chunks: dict[str, list[torch.Tensor]] = {}
            corr_chunks: dict[str, list[torch.Tensor]] = {}
            for first in range(0, E, member_batch):
                last = min(E, first + member_batch)
                chunk_context = (
                    None
                    if context is None
                    else replace(
                        context,
                        members=last - first,
                        seeds=None if context.seeds is None else context.seeds[first:last],
                    )
                )
                result = correct_physics_mean(
                    raw_model,
                    targets,
                    metadata,
                    cond_streams,
                    ph_spec,
                    solved,
                    num_members=last - first,
                    z=None if latents is None else latents[first:last],
                    dropout_context=chunk_context,
                    batch=batch,
                )
                for key, prediction in result["finals"].items():
                    chunks.setdefault(key, []).append(prediction.to(targets[key].dtype))
                    if key in result.get("corrections", {}):  # the network's own correction (bullseye input)
                        corr_chunks.setdefault(key, []).append(result["corrections"][key].to(targets[key].dtype))
            gens_all = {key: torch.cat(parts, dim=0) for key, parts in chunks.items()}
            ph_corr.clear()
            ph_corr.update({key: torch.cat(parts, dim=0) for key, parts in corr_chunks.items()})
        else:
            with raw_model.emitting("sample") if (convcnp_model and do_crps) else contextlib.nullcontext():
                gens_all = cast(
                    "dict[str, torch.Tensor]",
                    _sample(
                        raw_model,
                        x0s,
                        metadata=meta_b,
                        cond_streams=cond_b,
                        nfe=nfe,
                        progress=False,
                        clean_out=clean_harvest,
                    ),
                )
        # Keep the raw predictions before the prior / as-mean / multi-temperature transforms below:
        # the nested prefix scorer (score_members) applies those exactly once itself.
        cached_predictions = (gens_all, dict(ph_corr)) if nested_kwargs is not None and do_crps else None
        if fgn_ensemble:
            member_gens = [{k: gens_all[k][m] for k in gens_all} for m in range(E)]
        else:
            member_gens = [{k: gens_all[k][m * B_sub : (m + 1) * B_sub] for k in gens_all} for m in range(E)]
        # The bullseye metric scores the model's OWN correction map: the burn-in detector
        # wants it alone — adding the prior first would inflate both pools with the
        # prior's terrain-locked fine energy and dilute the ratio toward 1 (weaker
        # detection, incomparable to non-prior runs). gen_fe = the correction: the raw
        # output (pre any as-mean shift) for non-phys-head runs, delta_z for phys-head runs
        # (whose sampler returns final_z = base_z + delta_z). gen_fe_total = the delivered
        # member-0 prediction pre any as-mean shift — the pre-2026-10-14 bullseye input,
        # kept as val/<var>/bullseye_ratio_total / fineband_bg_total.
        gen_fe_total = member_gens[0][primary]
        gen_fe = gen_fe_total
        corr_m0: dict[str, torch.Tensor] = {}
        if ph_corr:
            corr_m0 = (
                {k: v[0] for k, v in ph_corr.items()} if fgn_ensemble else {k: v[:B_sub] for k, v in ph_corr.items()}
            )
            gen_fe = corr_m0.get(primary, gen_fe_total)
        # The same correction averaged over the E members: feeds val_ens_mean/<var>/imprint2/*, the
        # imprint of the delivered ensemble mean (member 0 alone carries the per-member noise's edges too).
        # gen_fe_mem: the E members' corrections, member-major (E, B, C, T, H, W), for val_ens/<var>/spread_local_frac.
        gen_fe_ens: torch.Tensor | None = None
        gen_fe_mem: torch.Tensor | None = None
        if E > 1:

            def _members(k: str) -> torch.Tensor:
                t = ph_corr[k] if k in ph_corr else gens_all[k]
                return t if fgn_ensemble else t.reshape(E, B_sub, *t.shape[1:])

            gen_fe_mem = _members(primary)
            gen_fe_ens = gen_fe_mem.mean(0)
        _rp = None
        if prior_spec is not None:
            # Computed for EVERY prior run (as-mean or phys-loss): feeds the as-mean member
            # shift below and the standing val/<var>/prior/skill baseline (prior-only
            # prediction = interp + prior, no model — the "just use physics" reference).
            # CALIBRATED amplitudes (no gains): both consumers want the physics, not the
            # matching-loss over-drive. FM physics_mean reuses the injected mean — the
            # SAME tensor training subtracted, and no second solve.
            _rp = batch.get("offline_prior_residual")  # Searchlight: the stitched domain prior, pre-solved
            if _rp is None:
                _rp = pm_val["mean_z"] if pm_val is not None else None
            if _rp is None:
                _rp = compute_prior_residual(prior_spec, batch, cond_streams, apply_gain=False)
            _rp = _rp.float()
        if _rp is not None and prior_spec is not None and prior_spec.get("as_mean"):
            # prior-as-mean: the model predicts obs − PRIOR on the shifted channels; add
            # the prior's z-residual back there so every downstream consumer (de-resid,
            # phys metrics, CRPS, baselines) sees the usual obs − interp convention.
            # Targets stay loader-convention. Channel-masked: hybrid recipes shift a subset.
            _rp_sh = _rp * prior_spec["as_mean_chan"]
            for _mg in member_gens:
                _mg[primary] = _mg[primary] + _rp_sh
        if score_prior is not None:
            # Score the PHYSICS PRIOR (interp + prior, no model) as if it were the prediction,
            # so it gets every metric family the model gets (pointwise, struct, strata, dir).
            if _rp is None:
                raise ValueError("val.score_prior needs a physics prior in the config")
            if exact_bg and not prior_exact_bg and not offline_prior:
                # the prior was built on the re-lifted background but would be de-residualized on bg_lift
                raise ValueError("val.score_prior with val.exact_bg needs hrrr_registered (the prior's own baseline)")
            _sp = _rp
            for _mg in member_gens:
                _mg[primary] = _sp
            gen_fe = gen_fe_total = _sp
            if gen_fe_ens is not None:
                gen_fe_ens, gen_fe_mem = _sp, None
        if gen_fe_mem is not None:
            # val_ens/<var>/spread_local_frac: the share of the member-deviation energy (member − ensemble
            # mean of the correction, full grid, model z-space) that a per-member, per-sample, per-frame TILE-WIDE fit
            # a·(ens mean − its tile mean) + b does not explain: 1 = members differ only in local features, 0 = only in
            # a global rescaling / offset of the ensemble mean. Pooled as Σ residual² / Σ deviation².
            with torch.no_grad():
                _mm = gen_fe_mem.float().flatten(-2)  # (E, B, C, T, HW)
                _mu = _mm.mean(0, keepdim=True)
                _dv = _mm - _mu
                _xc = _mu - _mu.mean(-1, keepdim=True)
                _dc = _dv - _dv.mean(-1, keepdim=True)
                _a = (_dc * _xc).sum(-1, keepdim=True) / _xc.pow(2).sum(-1, keepdim=True).clamp_min(1e-12)
                _loc = (_dc - _a * _xc).pow(2).sum((0, 1, 3, 4))  # (C,)
                _tot = _dv.pow(2).sum((0, 1, 3, 4))
                for _ci in range(min(int(_tot.shape[0]), len(recon_vars))):
                    if float(_tot[_ci]) > 0:
                        _add(f"val_ens/{recon_vars[_ci]}/spread_local_frac", float(_loc[_ci]), float(_tot[_ci]))
        gens = member_gens[0]  # member 0 == the old single-sample draw (pointwise/image metrics unchanged)
        gen = gens[primary]
        hrrr = cond_streams.get(bg_stream)  # residual background (stations: "hrrr"; forecast: "forecast")
        hrrr = hrrr.float() if hrrr is not None else None
        if hrrr is not None and prior_spec is not None:
            # multi-hour coarse window: the background of the single-frame prediction is its reference frame
            from vernier.data.fm_loader import select_frames

            hrrr = select_frames(hrrr, int(gen.shape[-3]), prior_spec.get("ref_frame"))
        elif hrrr is not None and ref_frame is not None:
            # no physics prior (e.g. val.external): the window's reference frame from the run config
            from vernier.data.fm_loader import select_frames

            hrrr = select_frames(hrrr, int(gen.shape[-3]), ref_frame)
        mask = masks[primary]
        _exact_cell["abs"] = None
        if exact_bg and resid_like:
            _eb = batch.get("bg_lift")
            if not isinstance(_eb, torch.Tensor):
                raise KeyError(
                    "exact_bg needs `bg_lift` in the eval batch (build_eval_loader ships it with val.exact_bg)"
                )
            _eb_abs = _eb.float()[:, : len(recon_vars)]
            if prior_spec is None and ref_frame is not None:
                from vernier.data.fm_loader import select_frames

                _eb_abs = select_frames(_eb_abs, int(gen.shape[-3]), ref_frame)
            _exact_cell["abs"] = _eb_abs
        # JOINT mean-corrector: swap the funnel background to μ̃ = z(fc + s·Δ̂) and the
        # target to the in-step residual — downstream, residual_to_absolute reproduces
        # the obs EXACTLY at station cells and every metric scores the COMPOSED
        # product U(μ) + s·r̂. val/hrrr/* stays on the raw forecast (cross-run
        # comparable); the deterministic product's own metrics are the val_mean/*
        # per-head breakout (both μ flavors).
        hrrr_raw = hrrr
        hrrr_full = hrrr  # full mean-variable channel set (uv master: 4ch); funnels below use FM slices
        # The raw background in physical units on the target grid, computed once per batch:
        # the hrrr skill baseline, val_hrrr/*, the derived-speed background, the wind / thermo /
        # terrain strata and the per-head fc baseline all read this same field.
        hw_g = (int(gen.shape[-2]), int(gen.shape[-1]))
        bg_raw_p = _bg_phys(hrrr_raw, hw_g) if hrrr_raw is not None else None
        if _exact_cell["abs"] is not None:
            bg_raw_p = _exact_cell["abs"]
        # Lead-bucket ids for this batch (forecast conditioner only: lead_hour > 0 somewhere).
        lt_lb = None
        if lt_on and (lh := _scored_lead(batch, metadata)) is not None and float(lh.max()) > 0:
            lt_lb = _lead_bucket_ids(lh)
        obs_e = _to_eval_space(x1.float(), hrrr)
        pred_e = _to_eval_space(gen.float(), hrrr)
        # Extra noise streams (e.g. the static terrain target): pooled overall
        # MSE/MAE in the model's own (normalized, absolute) space — the residual/
        # eval-space machinery applies to the primary weather target only.
        for k in list(targets)[1:]:
            se, ae, _e, cnt = masked_error_sums(gens[k].float(), targets[k].float(), masks[k])
            _add(f"val/{k}/mse", se, cnt)
            _add(f"val/{k}/mae", ae, cnt)
        # Pooled pointwise: prediction (+ per-var bias) and the just-use-background baseline.
        _accum_pointwise("val/", pred_e, obs_e, mask, with_bias=True)
        _accum_lead("", pred_e, obs_e, mask)
        base_e = None
        if bg_raw_p is not None:
            base_e = _phys_to_eval(bg_raw_p)
            _accum_pointwise("val/hrrr/", base_e, obs_e, mask, with_bias=False)
            _accum_lead("hrrr/", base_e, obs_e, mask)
            if base_e.shape == pred_e.shape:
                for key, (num, cnt) in atrous_band_gain_sums(pred_e, obs_e, base_e, mask, recon_vars).items():
                    _add(key, num, cnt)
        if _rp is not None:
            # Prior-only baseline: the physics prediction (interp + prior) scored exactly
            # like the model — _combine derives val/<var>/prior/skill vs the same HRRR
            # baseline, so the model's skill curve reads directly against physics-alone.
            _accum_pointwise("val/prior/", _prior_view(_to_eval_space, _rp.float(), hrrr), obs_e, mask, with_bias=False)
        # Analysis baseline — UNIFIED source across joint_mean.target modes, so
        # skill/an is CONSTRUCTED IDENTICALLY: target=stations runs carry the
        # validator-injected read-only `an_ref` child; target=analysis runs carry no
        # an_ref (duplicate-reader guard) and reconstruct the same field from the
        # shipped TRUE Δ (an = fc + s_an·Δ_true via mean_correct). Either way the
        # baseline is the analysis in the hrrr z-space + a plane-validity mask —
        # missing frames are EXCLUDED from every an-relative pooling and counted
        # under diag/an_missing_frac.
        an_src = an_ok = None
        base_an = mask_an = None
        if an_ok is not None:
            _add("diag/an_missing_frac", float((~an_ok).sum()), float(an_ok.numel()))
        # the analysis reference in physical units, likewise once per batch
        an_raw_p = _bg_phys(an_src, hw_g) if an_src is not None else None
        if an_raw_p is not None:
            base_an = _phys_to_eval(an_raw_p)
            mask_an = mask if an_ok is None else (an_ok if mask is None else mask.bool() & an_ok)
            _accum_pointwise("val/an_ref/", base_an, obs_e, mask_an, with_bias=False)
            _accum_lead("an_ref/", base_an, obs_e, mask_an)
        # Per-variable PHYSICAL-unit MSE/MAE (K, m/s) — interpretable, mode/target-agnostic.
        obs_phys = _to_phys(x1.float(), hrrr)  # station obs, absolute units (reused by the sims baseline)
        gen_phys = _to_phys(gen.float(), hrrr)  # reused by the structure-function diagnostic
        _accum_phys(gen_phys, obs_phys, mask)
        _exp_pts = None  # val.station_export: this batch's scored station cells
        _exp_mem: list[torch.Tensor] | None = None  # ... and each member's values there (ensembles)
        if _exp_dir is not None and mask is not None and idx is not None:
            _sid_b, _yx_b = batch.get("stations_sid"), batch.get("stations_yx")
            if _sid_b is not None and _yx_b is not None and int(_sid_b.shape[0]) == int(gen.shape[0]):
                _exp_pts = station_export_points(_sid_b.to(gen.device), _yx_b.to(gen.device), idx, mask)
        # Threshold-weighted scores of the base temperatures (val.twcrps t2m / td, thresholds in °C), on the station
        # cells of _accum_phys: the single forecast's twAE (member 0 / the det), HRRR's twAE and the observed share.
        # The ensemble twCRPS comes with the member CRPS below; wind_speed is scored in derived_metric_sums.
        if twcrps_thresholds and mask is not None:
            from vernier.derived_metrics import TWCRPS_OFFSETS, threshold_weighted_sums

            for _vn in TWCRPS_OFFSETS:
                if _vn not in recon_vars or not twcrps_thresholds.get(_vn):
                    continue
                _i = recon_vars.index(_vn)
                _mi = (mask[:, _i] if mask.shape[1] == obs_phys.shape[1] else mask[:, 0]).bool()
                _hp = (
                    bg_raw_p[:, _i][_mi].float()
                    if bg_raw_p is not None and bg_raw_p[:, _i].shape == obs_phys[:, _i].shape
                    else None
                )
                threshold_weighted_sums(
                    lambda k, n, c: _add(k, float(n), float(c)),
                    _vn,
                    obs_phys[:, _i][_mi].float(),
                    twcrps_thresholds[_vn],
                    point=gen_phys[:, _i][_mi].float(),
                    hrrr=_hp,
                    offset=TWCRPS_OFFSETS[_vn],
                )
        if twae_thresholds and mask is not None:
            from vernier.twae import twae_sums

            for key, (num, count) in twae_sums(
                gen_phys, obs_phys, mask, list(recon_vars), twae_thresholds, background=bg_raw_p
            ).items():
                _add(key, num, count)
        # (family, labels, per-cell stratum ids) registered by each strata ladder below, for the ensemble ladders.
        _ladders: list[tuple[str, tuple[str, ...], torch.Tensor]] = []
        _accum_lead("", gen_phys, obs_phys, mask, phys=True)  # public per-lead mae: PHYSICAL units
        # Public bicubic-HRRR baseline in physical units at the same station cells:
        # val_hrrr/<var>/phys/{mae,mse,corr,std_ratio} — the raw forecast scored exactly like the
        # model. Model-independent (constant across training); the val/hrrr/* skill fuels stay
        # private.
        if bg_raw_p is not None and int(bg_raw_p.shape[1]) == len(recon_vars):
            _accum_phys(bg_raw_p.float(), obs_phys, mask, prefix="val_hrrr")
        elif bg_raw_p is not None and not _val_hrrr_warned:
            warnings.warn(
                f"val_hrrr/* skipped: the background has {int(bg_raw_p.shape[1])} channels but "
                f"recon_vars={recon_vars} — no per-variable channel map",
                stacklevel=2,
            )
            _val_hrrr_warned = True

        # Derive only after absolute reconstruction; never extend the network or
        # normalization channel lists. Preserve all historical pooled u/v metrics.
        if not resid_like or (de_residualize and _bg(hrrr)[0] is not None):
            from vernier.derived_metrics import derived_metric_sums

            bg_d = bg_raw_p
            an_d = an_raw_p
            if an_d is None and ph_spec is not None and ph_spec.get("cond_tag") == "an":
                an_d = bg_d
            dsums, dhist = derived_metric_sums(
                (_to_phys(mg[primary].float(), hrrr) for mg in member_gens) if do_crps else [gen_phys],
                obs_phys,
                mask,
                recon_vars,
                background=bg_d,
                analysis=an_d,
                analysis_mask=mask_an,
                prior=_prior_view(_to_phys, _rp.float(), hrrr) if _rp is not None else None,
                wf_reference=ph_spec is not None and getattr(ph_spec["head"], "solver_mode", None) == "fsmom2",
                deterministic=regression and not (fgn_regression or external_ens),
                struct_bands=struct_bands,
                res_m=struct_res_m,
                struct_members=struct_members and do_crps,
                lead_buckets=lt_lb,
                lead_labels=_LEAD_LABELS,
                twcrps_thresholds=twcrps_thresholds,
            )
            for key, (num, count) in dsums.items():
                _add(key, num, count)
            for vn, rh in dhist.items():
                rank_hist_acc[vn] = [a + b for a, b in zip(rank_hist_acc.get(vn, [0.0] * len(rh)), rh, strict=True)]

        # Ensemble-mean metrics use the SAME sampled members as CRPS. Keep the
        # ordinary val/* path on member 0 for backward compatibility; this separate
        # family makes the deterministic ensemble-mean product explicit.
        ens_mean_eval = ens_mean_phys = None
        if do_crps:
            # Accumulate rather than stack K full fields: validation already holds
            # K model outputs, so this bounds additional peak memory to two fields.
            ens_mean_eval = torch.zeros_like(obs_e)
            ens_mean_phys = torch.zeros_like(obs_phys)
            _exp_mem = [] if (_exp_pts is not None and bool(station_export and station_export.get("members"))) else None
            for mg in member_gens:
                ens_mean_eval.add_(_to_eval_space(mg[primary].float(), hrrr), alpha=1.0 / E)
                _mphys = _to_phys(mg[primary].float(), hrrr)
                ens_mean_phys.add_(_mphys, alpha=1.0 / E)
                if _exp_mem is not None:
                    assert _exp_pts is not None
                    _exp_mem.append(station_export_gather(_mphys, _exp_pts))
                del _mphys
            se, ae, _e, cnt = masked_error_sums(ens_mean_phys, obs_phys, mask)
            _add("val_ens_mean/_se", se, cnt)
            _add("val_ens_mean/mae", ae, cnt)
            per_var_mask = mask.shape[1] == ens_mean_phys.shape[1]
            for i, vn in enumerate(recon_vars):
                mi = mask[:, i : i + 1] if per_var_mask else mask
                se, ae, err, cnt = masked_error_sums(ens_mean_phys[:, i : i + 1], obs_phys[:, i : i + 1], mi)
                _add(f"val_ens_mean/{vn}/_se", se, cnt)
                _add(f"val_ens_mean/{vn}/mae", ae, cnt)
                # signed mean error of the ensemble mean (t2m / td had none; member 0's val_*/phys/bias strata are not it)
                _add(f"val_ens_mean/{vn}/bias", err, cnt)
            if energy_phys:
                # val.energy_phys: the joint fair ES of each variable in PHYSICAL units over every valid station of a
                # patch-time (val_ens/<var>/energy_{sqrt_count,none}; uv = the (u10, v10) vector jointly), scored the
                # same way for every model, unlike val/energy_score (the model's own training-space diagnostic).
                mem_phys = torch.stack([_to_phys(mg[primary].float(), hrrr) for mg in member_gens], 0)
                es_sets = [(vn, [i]) for i, vn in enumerate(recon_vars)]
                if {"u10", "v10"} <= set(recon_vars):
                    es_sets.append(("uv", [recon_vars.index("u10"), recon_vars.index("v10")]))
                for es_name, chs in es_sets:
                    m_es = mask[:, chs] if per_var_mask else mask
                    for norm in ("sqrt_count", "none"):
                        es_num, n_es = masked_fair_energy_score_sums(
                            mem_phys[:, :, chs], obs_phys[:, chs], m_es, normalization=norm
                        )
                        _add(f"val_ens/{es_name}/energy_{norm}", float(es_num), float(n_es))
                del mem_phys

            # Score the mean against the raw conditioner, using the same eval
            # space and station mask as val/skill/{fc,an}. Reuse its existing
            # baseline sums; physical RMSE cannot replace this pooled z-space MSE.
            if base_e is not None:
                if base_e.shape == ens_mean_eval.shape:
                    for key, (num, cnt) in atrous_band_gain_sums(
                        ens_mean_eval, obs_e, base_e, mask, recon_vars, prefix="val_ens_mean"
                    ).items():
                        _add(key, num, cnt)
                se, _ae, _e, cnt = masked_error_sums(ens_mean_eval, obs_e, mask)
                _add("val_ens_mean/_mse_cond", se, cnt)
                for i, vn in enumerate(recon_vars):
                    mi = mask[:, i : i + 1] if per_var_mask else mask
                    se, _ae, _e, cnt = masked_error_sums(ens_mean_eval[:, i : i + 1], obs_e[:, i : i + 1], mi)
                    _add(f"val_ens_mean/{vn}/_mse_cond", se, cnt)

            # Analysis-conditioned physics-mean runs use the conditioner itself as
            # the analysis baseline; forecast-conditioned runs carry a separate
            # an_ref child. Match the established val/* skill/an provenance.
            ens_an = base_an
            ens_an_mask = mask_an
            if ens_an is None and ph_spec is not None and ph_spec.get("cond_tag") == "an":
                ens_an, ens_an_mask = base_e, mask
            if ens_an is not None and ens_an_mask is not None:
                se, _ae, _e, cnt = masked_error_sums(ens_mean_eval, obs_e, ens_an_mask)
                se_an, _ae, _e, cnt_an = masked_error_sums(ens_an, obs_e, ens_an_mask)
                _add("val_ens_mean/_mse_ao", se, cnt)
                _add("val_ens_mean/_mse_an", se_an, cnt_an)
                pvm_an = ens_an_mask.shape[1] == ens_mean_eval.shape[1]
                for i, vn in enumerate(recon_vars):
                    mi = ens_an_mask[:, i : i + 1] if pvm_an else ens_an_mask
                    se, _ae, _e, cnt = masked_error_sums(ens_mean_eval[:, i : i + 1], obs_e[:, i : i + 1], mi)
                    se_an, _ae, _e, cnt_an = masked_error_sums(ens_an[:, i : i + 1], obs_e[:, i : i + 1], mi)
                    _add(f"val_ens_mean/{vn}/_mse_ao", se, cnt)
                    _add(f"val_ens_mean/{vn}/_mse_an", se_an, cnt_an)

        # Full-field physical fine-band energy, including station pixels. The
        # deterministic product uses val/*; ensemble means retain val_ens_mean/*.
        # Pool energy sums/counts globally before taking the ratio to WF.
        solver = getattr(ph_spec.get("head"), "solver_mode", None) if ph_spec is not None else None
        if (
            (do_crps or (regression and not fgn_regression))
            and _rp is not None
            and solver == "fsmom2"
            and min(int(gen.shape[-2]), int(gen.shape[-1])) >= 16
        ):
            wf_phys = _prior_view(_to_phys, _rp.float(), hrrr)
            wf_fe = fineband_energy(wf_phys.float())
            field_phys = ens_mean_phys if do_crps else gen_phys
            assert field_phys is not None
            field_fe = fineband_energy(field_phys.float())
            prefix = "val_ens_mean" if do_crps else "val"
            n_all = float(wf_fe.numel())
            _add(f"{prefix}/fineband", float(field_fe.sum()), n_all)
            _add(f"{prefix}/_fineband_wf", float(wf_fe.sum()), n_all)
            for i, vn in enumerate(recon_vars):
                n_full = float(wf_fe[:, i].numel())
                _add(f"{prefix}/{vn}/fineband", float(field_fe[:, i].sum()), n_full)
                _add(f"{prefix}/{vn}/_fineband_wf", float(wf_fe[:, i].sum()), n_full)
            if do_crps:
                # Retain the member-energy diagnostic; ratios belong only to
                # the ensemble-mean product for probabilistic runs.
                for member_idx, mg in enumerate(member_gens):
                    fe = fineband_energy(_to_phys(mg[primary].float(), hrrr))
                    _add(f"val_ens/_fineband_member@{member_idx}", float(fe.sum()), float(fe.numel()))
                    for i, vn in enumerate(recon_vars):
                        n_full = float(fe[:, i].numel())
                        _add(f"val_ens/{vn}/_fineband_member@{member_idx}", float(fe[:, i].sum()), n_full)

        # WIND-SPEED STRATIFICATION (val_wind/*; see the _WS_EDGES block). The error is
        # the SIGNED difference of physical SPEEDS |V_gen| − |V_obs| at cells where BOTH
        # components are observed; the STRATUM comes from a third field per axis:
        #   bg  -> the RAW HRRR background speed (`hrrr_raw` via `_bg_phys`, NOT `hrrr`,
        #          which the joint-mean / frozen-μ flavors may have swapped to μ̃) — the
        #          same field the skill baseline uses, so strata and baseline agree.
        #   obs -> the observed speed (read the caveat in the _WS_EDGES block).
        # A station mask is REQUIRED, not optional: off-station the eval-space target IS
        # the background, so scoring there would compare the model against the background
        # rather than against observations — the exact failure that retired the
        # primary-target image metrics. Likewise the
        # per-batch background check mirrors `_to_phys`'s own condition (see ws_on).
        _ws_ok = ws_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        if _ws_ok and (s_obs := wind_speed_of(obs_phys, recon_vars)) is not None:
            s_gen = wind_speed_of(gen_phys, recon_vars)
            assert s_gen is not None  # same recon_vars as s_obs, which the walrus proved
            m_ws = wind_speed_mask(mask, recon_vars)
            # Pooled (un-stratified) physical SPEED bias/mae — does not exist elsewhere:
            # the per-component val/<u10|v10>/bias is ~0 by symmetry even when the speed
            # is badly low, since the regression-to-the-mean deficit is direction-symmetric.
            if m_ws is not None and bool(m_ws.any()):
                e_p = (s_gen - s_obs)[m_ws].double()
                _add(f"val_wind/pooled/{_WS_VAR}/phys/bias", float(e_p.sum()), float(e_p.numel()))
                _add(f"val_wind/pooled/{_WS_VAR}/phys/mae", float(e_p.abs().sum()), float(e_p.numel()))
            s_bg = wind_speed_of(bg_raw_p, recon_vars) if bg_raw_p is not None else None
            if "bg" in ws_axes and bg_raw_p is not None:
                if s_bg is not None:
                    ids_bg = _ws_bucket_ids(s_bg)
                    _ladders.append(("wind_bg", _WS_LABELS, ids_bg))
                    _accum_wind("bg", ids_bg, s_gen, s_obs, m_ws)
                    _accum_wind("bg", ids_bg, s_bg, s_obs, m_ws, tag="hrrr/")  # skill_fc fuel
            if "obs" in ws_axes:
                # The obs axis pools model AND raw-HRRR errors in bins of the OBSERVED speed: per-bin skill_fc and
                # HRRR's own bias (paper Figure 3d/e). Read the
                # truth-selected caveat at _finish_strata.
                ids_ws_obs = _ws_bucket_ids(s_obs)
                _accum_wind("obs", ids_ws_obs, s_gen, s_obs, m_ws)
                if s_bg is not None:
                    _accum_wind("obs", ids_ws_obs, s_bg, s_obs, m_ws, tag="hrrr/")
            # The Beaufort ladder of a DETERMINISTIC forecast (no CRPS ensemble): K = 1, the forecast is its own
            # ensemble mean, under the same val_ens_mean/wind_speed_mean_members/<axis>/{bias,mae,count}/<W> keys a
            # probabilistic rescore writes from its members in the CRPS block (never both: that one needs do_crps).
            if ws_ens_bf and not do_crps and m_ws is not None and bool(m_ws.any()):
                _sp, _so = s_gen[m_ws].float(), s_obs[m_ws].float()
                if "obs" in ws_axes:
                    accum_wind_ensmean_strata(_add, "obs", _so, _sp[None], _so)
                if "bg" in ws_axes and s_bg is not None:
                    accum_wind_ensmean_strata(_add, "bg", s_bg[m_ws].float(), _sp[None], _so)
        # Wind direction + VWD (val_wind/dir/*, val_wind/vwd/*). The
        # component skill mixes magnitude and direction and rewards hedging (under direction
        # uncertainty the MSE-optimal vector is shorter), so direction error (degrees) and
        # |V_pred − V_obs| are scored separately at station cells whose observed speed clears
        # `wd_min`, with the raw background on the same cells for skill_fc. Per-bg-stratum
        # direction rides the wind ladder (val_wind/bg/dir/*) when that ladder is on.
        _wd_ok = wd_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        if _wd_ok and "u10" in recon_vars and "v10" in recon_vars:
            _iu, _iv = recon_vars.index("u10"), recon_vars.index("v10")
            s_obs_d = wind_speed_of(obs_phys, recon_vars)
            assert s_obs_d is not None
            gate = (s_obs_d >= wd_min) & ~s_obs_d.isnan()
            m_wd = wind_speed_mask(mask, recon_vars)
            if m_wd is not None:
                gate = gate & m_wd
            if bool(gate.any()):
                d_pred = wind_dir_error_deg(gen_phys, obs_phys, _iu, _iv)
                n_g = float(gate.sum())
                e_d = d_pred[gate].double()
                _add("val_wind/dir/bias", float(e_d.sum()), n_g)
                _add("val_wind/dir/mae", float(e_d.abs().sum()), n_g)
                _add("val_wind/dir/mse", float((e_d * e_d).sum()), n_g)
                vw = vector_wind_difference(gen_phys, obs_phys, _iu, _iv)[gate].double()
                _add("val_wind/vwd/mean", float(vw.sum()), n_g)
                _add("val_wind/vwd/mse", float((vw * vw).sum()), n_g)
                # u10 / v10 / wind speed on the SAME gated cells (val_wind/gated/<var>/*)
                accum_gated_wind(_add, gen_phys, obs_phys, bg_raw_p, gate, recon_vars)
                if bg_raw_p is not None:
                    _bg_wd = bg_raw_p
                    d_bg = wind_dir_error_deg(_bg_wd, obs_phys, _iu, _iv)
                    e_b = d_bg[gate].double()
                    _add("val_wind/dir/hrrr/mae", float(e_b.abs().sum()), n_g)
                    _add("val_wind/dir/hrrr/mse", float((e_b * e_b).sum()), n_g)
                    vb = vector_wind_difference(_bg_wd, obs_phys, _iu, _iv)[gate].double()
                    _add("val_wind/vwd/hrrr/mean", float(vb.sum()), n_g)
                    _add("val_wind/vwd/hrrr/mse", float((vb * vb).sum()), n_g)
                    if ws_on and "bg" in ws_axes:
                        s_bg_d = wind_speed_of(_bg_wd, recon_vars)
                        assert s_bg_d is not None
                        ids_bg_d = _ws_bucket_ids(s_bg_d)
                        _zero = torch.zeros_like(d_pred)
                        accum_scalar_strata(_add, "val_wind/bg/dir", _WS_LABELS, ids_bg_d, d_pred, _zero, gate)
                        accum_scalar_strata(
                            _add, "val_wind/bg/dir", _WS_LABELS, ids_bg_d, d_bg, _zero, gate, tag="hrrr/"
                        )
        # THERMO STRATIFICATION (val_thermo/*; see the _T2M_EDGES_C block). Signed error
        # pred − obs in K per variable at station cells; strata from the raw HRRR background
        # (`bg`) or the observation (`obs`), bucketed in °C. Same station-mask and background
        # requirements as the wind family above.
        # TERRAIN STRATIFICATION (val_terrain/dh/*; see the _DH_EDGES_M block). Signed physical
        # error of EVERY predicted variable (+ the derived wind speed) at station cells, pooled
        # by the cell's elevation anomaly from the static terrain field; the raw background
        # is pooled alongside (tag='hrrr/') so _combine can derive per-stratum skill_fc.
        _tr_ok = tr_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        _terr_src = (cond_streams.get("terrain") if cond_streams else None) if _tr_ok else None
        if _tr_ok and _terr_src is None:
            _terr_src = batch.get("terrain")
        if _tr_ok and _terr_src is not None:
            assert terrain_strat is not None  # tr_on implies a spec
            _hw_r = (int(gen.shape[-2]), int(gen.shape[-1]))
            ids_dh = terrain_strat_ids(_terr_src, terrain_strat, _hw_r, int(gen.shape[2]), batch)
            _ladders.append(("terrain_dh", _DH_LABELS, ids_dh))
            _pvm_r = mask.shape[1] == gen_phys.shape[1]
            _bg_r = bg_raw_p
            for _i, _vn in enumerate(recon_vars):
                p_v, o_v = gen_phys[:, _i : _i + 1].float(), obs_phys[:, _i : _i + 1].float()
                m_v = (mask[:, _i : _i + 1] if _pvm_r else mask[:, :1]).bool()
                _base = f"{_TERRAIN_NS}/dh/{_vn}"
                accum_scalar_strata(_add, _base, _DH_LABELS, ids_dh, p_v, o_v, m_v)
                if _bg_r is not None:
                    accum_scalar_strata(
                        _add, _base, _DH_LABELS, ids_dh, _bg_r[:, _i : _i + 1].float(), o_v, m_v, tag="hrrr/"
                    )
            if (s_obs_r := wind_speed_of(obs_phys, recon_vars)) is not None:
                s_gen_r = wind_speed_of(gen_phys, recon_vars)
                assert s_gen_r is not None
                m_ws_r = wind_speed_mask(mask, recon_vars)
                _base = f"{_TERRAIN_NS}/dh/{_WS_VAR}"
                accum_scalar_strata(_add, _base, _DH_LABELS, ids_dh, s_gen_r, s_obs_r, m_ws_r)
                if _bg_r is not None and (s_bg_r := wind_speed_of(_bg_r, recon_vars)) is not None:
                    accum_scalar_strata(_add, _base, _DH_LABELS, ids_dh, s_bg_r, s_obs_r, m_ws_r, tag="hrrr/")
        # LAND-COVER STRATIFICATION (val_landcover/<cell|nbhd>/*; see the _LC_GROUPS block). Same
        # pooling as the terrain ladder, by the station cell's own NLCD group and by the dominant
        # group of its ~1 km neighbourhood; the raw background is pooled alongside (skill_fc).
        _lc_ok = lc_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        _lc_src = batch.get("nlcd") if _lc_ok else None
        if _lc_ok and _lc_src is not None:
            assert landcover_strat is not None  # lc_on implies a spec
            _hw_l = (int(gen.shape[-2]), int(gen.shape[-1]))
            ids_lc = landcover_strat_ids(_lc_src.to(gen.device), landcover_strat, _hw_l, int(gen.shape[2]))
            _pvm_l = mask.shape[1] == gen_phys.shape[1]
            _bg_l = bg_raw_p
            s_obs_l = wind_speed_of(obs_phys, recon_vars)
            s_gen_l = wind_speed_of(gen_phys, recon_vars) if s_obs_l is not None else None
            s_bg_l = wind_speed_of(_bg_l, recon_vars) if (s_obs_l is not None and _bg_l is not None) else None
            m_ws_l = wind_speed_mask(mask, recon_vars) if s_obs_l is not None else None
            for _ax, _ids in ids_lc.items():
                _ladders.append((f"landcover_{_ax}", _LC_LABELS, _ids))
                for _i, _vn in enumerate(recon_vars):
                    p_v, o_v = gen_phys[:, _i : _i + 1].float(), obs_phys[:, _i : _i + 1].float()
                    m_v = (mask[:, _i : _i + 1] if _pvm_l else mask[:, :1]).bool()
                    _base = f"{_LANDCOVER_NS}/{_ax}/{_vn}"
                    accum_scalar_strata(_add, _base, _LC_LABELS, _ids, p_v, o_v, m_v)
                    if _bg_l is not None:
                        accum_scalar_strata(
                            _add, _base, _LC_LABELS, _ids, _bg_l[:, _i : _i + 1].float(), o_v, m_v, tag="hrrr/"
                        )
                if s_obs_l is not None and s_gen_l is not None:
                    _base = f"{_LANDCOVER_NS}/{_ax}/{_WS_VAR}"
                    accum_scalar_strata(_add, _base, _LC_LABELS, _ids, s_gen_l, s_obs_l, m_ws_l)
                    if s_bg_l is not None:
                        accum_scalar_strata(_add, _base, _LC_LABELS, _ids, s_bg_l, s_obs_l, m_ws_l, tag="hrrr/")
        # Station BURN-IN monitor: per-pixel fine-band energy (2 finest octaves) of the
        # model's OWN CORRECTION map (gen_fe: delta_z on phys-head runs, the raw output
        # otherwise), pooled separately over station vs non-station cells — _combine
        # derives val/<var>/bullseye_ratio = mean(stn)/mean(bg). ~1 = station increments
        # spread smoothly into the field; >>1 = fine-scale energy pinned AT station pixels
        # (bullseyes / station memorization). Computed in model space — the
        # de-residualized absolute field would drown the signal in the background's own
        # fine content. NB stations are not sited uniformly over terrain, so judge the
        # TREND across checkpoints (and across spatially disjoint splits), not the
        # absolute level. The *_total twins score the delivered prediction (gen_fe_total:
        # final_z = prior + correction on phys-head runs) — the pre-2026-10-14 definition.
        if mask is not None and min(int(gen.shape[-2]), int(gen.shape[-1])) >= 16:
            fe = fineband_energy(gen_fe.float())
            fe_tot = fe if gen_fe_total is gen_fe else fineband_energy(gen_fe_total.float())
            pvm_f = mask.shape[1] == fe.shape[1]
            for i, vn in enumerate(recon_vars):
                mi = (mask[:, i] if pvm_f else mask[:, 0]).bool()
                n_stn = float(mi.sum())
                for _sfx, _fe in (("", fe), ("_total", fe_tot)):
                    s_stn = float(_fe[:, i][mi].sum())
                    _add(f"val/{vn}/_fineband_stn{_sfx}", s_stn, n_stn)
                    _add(f"val/{vn}/_fineband_bg{_sfx}", float(_fe[:, i].sum()) - s_stn, float(mi.numel()) - n_stn)
        # IMPRINT monitor: share of the correction's fine-band energy (2 finest
        # octaves, 200-800 m) on the 10 % of pixels (per sample) where a static input changes most — the surface
        # embedding (`aef`) and the terrain. 0.10 = no co-location; field / road / tile edges copied from the
        # embedding into the wind push it up. _combine derives val/<var>/imprint/<src>_edge_share.
        # 4 à-trous octaves reflect-pad by up to 16 px, which needs a side of at least 17 px
        if min(int(gen.shape[-2]), int(gen.shape[-1])) > 16:
            for _src in ("aef", "terrain"):
                _st = cond_streams.get(_src) if cond_streams else None
                if _st is None or _st.ndim != 5 or tuple(_st.shape[-2:]) != tuple(gen_fe.shape[-2:]):
                    continue
                _on_o, _all_o = edge_share_sums_by_octave(gen_fe.float(), _st)  # (4, C): fine -> coarse
                for i, vn in enumerate(recon_vars[: int(_on_o.shape[1])]):
                    _add(f"val/{vn}/_imprint_edge_{_src}", float(_on_o[:2, i].sum()), 1.0)  # pooled 200-800 m
                    _add(f"val/{vn}/_imprint_all_{_src}", float(_all_o[:2, i].sum()), 1.0)
                    for j, _lab in enumerate(("200_400", "400_800", "800_1600", "1600_3200")):
                        _add(f"val/{vn}/_imprint_edge_{_src}@{_lab}", float(_on_o[j, i]), 1.0)
                        _add(f"val/{vn}/_imprint_all_{_src}@{_lab}", float(_all_o[j, i]), 1.0)
        # IMPRINT v2: per-tile lifts on EMBEDDING-ONLY edges (not terrain, not NLCD z0), flat-tile
        # stratum, shuffled-edge null, physical excess, across-edge jump ratio, and the along/cross-wind split and
        # upwind/downwind asymmetry against the prior wind -> val/<var>/imprint2/* and val/wind/imprint2/* (tile means).
        _emb = cond_streams.get("aef") if cond_streams else None
        _ter = cond_streams.get("terrain") if cond_streams else None
        if (
            imprint and _emb is not None and _ter is not None and _emb.ndim == 5 and _ter.ndim == 5
            and tuple(_emb.shape[-2:]) == tuple(gen_fe.shape[-2:]) == tuple(_ter.shape[-2:]) and min(int(gen.shape[-2]), int(gen.shape[-1])) >= 32
        ):  # fmt: skip
            _z0 = None
            if prior_spec is not None and prior_spec.get("rough_key") in batch:
                _rz = batch[prior_spec["rough_key"]]
                _z0 = _rz[:, 0, 0] if _rz.ndim == 5 else _rz[:, 0]
                if tuple(_z0.shape[-2:]) != tuple(gen_fe.shape[-2:]):
                    _z0 = F.interpolate(_z0[:, None].float(), size=gen_fe.shape[-2:], mode="nearest")[:, 0]
            _uvp = None
            if pm_val is not None and pm_val.get("u_mean") is not None:
                _um, _vm = pm_val["u_mean"]
                _um, _vm = (
                    _um.float().reshape(_um.shape[0], -1, *_um.shape[-2:])[:, 0],
                    _vm.float().reshape(_vm.shape[0], -1, *_vm.shape[-2:])[:, 0],
                )
                if tuple(_um.shape[-2:]) == tuple(gen_fe.shape[-2:]):
                    _uvp = torch.stack([_um, _vm], 1)
            _rs = prior_spec["resid_std"].flatten() if prior_spec is not None and "resid_std" in prior_spec else None
            # the wind channels; none for a model without wind outputs (its spec carries uv_idx None)
            _uv_spec = prior_spec.get("uv_idx", (2, 3)) if prior_spec is not None else (2, 3)
            _uvi: tuple[int, ...] = () if _uv_spec is None else (int(_uv_spec[0]), int(_uv_spec[1]))
            # member 0 -> val/<var>/imprint2/*; the member mean (E > 1) -> val_ens_mean/<var>/imprint2/*
            for _pfx, _gfe in (("val", gen_fe), ("val_ens_mean", gen_fe_ens)):
                if _gfe is None:
                    continue
                _i2 = imprint2_sums(
                    _gfe.float()[:, :, 0],
                    _emb[:, :, 0].to(_gfe.device),
                    _ter[:, :, 0].to(_gfe.device),
                    _z0.to(_gfe.device) if _z0 is not None else None,
                    _uvp,
                    _rs,
                    prior_resid=(_rp[:, :, 0] if _rp is not None and _rp.ndim == 5 else None),
                    uv_idx=_uvi,
                )
                for _k, (_sm, _n) in _i2.items():
                    if float(_n) <= 0:
                        continue
                    _head, _rest = _k.split("/", 1)
                    _vn2 = (
                        "wind" if _head == "wind" else recon_vars[int(_head)] if int(_head) < len(recon_vars) else None
                    )
                    if _vn2 is not None:
                        _add(f"{_pfx}/{_vn2}/imprint2/{_rest}", float(_sm), float(_n))
        # Per-head breakout — UNIFIED across the two μ flavors: the
        # deterministic mean product (joint: U(μ̃) from the co-trained head; frozen:
        # the mu_ckpt regressor's μ — the former val/*/skill_mu family) and the
        # composed sample are BOTH scored against STATION OBS in PHYSICAL units as
        # val_mean/* and val_fm/* — mae per var plus skill vs the raw-forecast AND
        # analysis baselines (`_mse*` fuels; _combine derives skill/{fc,an} + the
        # cross-variable mean and pops them). The an ratios pool ONLY analysis-valid
        # cells (numerator and denominator share the mask).
        hw_e = (int(gen.shape[-2]), int(gen.shape[-1]))
        # Physics-prior dense PHYSICAL wind field for the structure-function diagnostic,
        # mapped into recon-var channels via the SAME de-residualization as gen_phys (gen's
        # stats table + background, NOT the sims ones) so its S(d)/corr(d) curves are directly
        # comparable. Wind-only (like the WindNinja sim); scored only on wind groups via
        # struct_prior_ch. Built ONLY when a physics prior is active — non-prior runs keep None.
        struct_prior_full: torch.Tensor | None = None
        struct_prior_ch: list[int] | None = None
        if _rp is not None and struct_bands and {"u10", "v10"} <= set(recon_vars):
            struct_prior_full = _prior_view(_to_phys, _rp.float(), hrrr)
            struct_prior_ch = [recon_vars.index("u10"), recon_vars.index("v10")]
        # Structure function (variogram) + pair-difference correlation vs obs, per
        # distance band — the sparse-station analog of a power spectrum. Physical units.
        if struct_bands and struct_groups and mask is not None:
            hw2 = (int(gen.shape[-2]), int(gen.shape[-1]))
            ss = station_structure_sums(
                obs_phys,
                mask,
                struct_groups,
                struct_gnames,
                res_m=struct_res_m,
                bands=struct_bands,
                gen=gen_phys,
                hrrr=(
                    _exact_cell["abs"]
                    if _exact_cell["abs"] is not None
                    else (_bg_phys(hrrr, hw2) if hrrr is not None else None)
                ),
                prior=struct_prior_full,
                prior_channels=struct_prior_ch,
            )
            for k, (num, cnt) in ss.items():
                _add(k, num, cnt)
            if ens_mean_phys is not None:
                ss_mean = station_structure_sums(
                    obs_phys,
                    mask,
                    struct_groups,
                    struct_gnames,
                    res_m=struct_res_m,
                    bands=struct_bands,
                    gen=ens_mean_phys,
                )
                for k, (num, cnt) in ss_mean.items():
                    _add(k.replace("val/struct/", "val_ens_mean/struct/", 1), num, cnt)
            if struct_members and do_crps:
                # val.struct_members: every member's own R_all (-> mean / std over members) and the ensemble's
                # variogram score, over the same station pairs and bands (val_ens_member/struct/<group>/*).
                for k, (num, cnt) in station_structure_member_sums(
                    obs_phys,
                    mask,
                    struct_groups,
                    struct_gnames,
                    res_m=struct_res_m,
                    bands=struct_bands,
                    members=(_to_phys(mg[primary].float(), hrrr) for mg in member_gens),
                ).items():
                    _add(k, num, cnt)
        # The physics prior as a PHYSICAL field on the scored (last) frame, shared by the spectral diagnostics below
        # (None when the prior covers a different channel set than the prediction).
        _p_sd = None
        if (spec_diag or _psd_acc is not None) and _rp is not None:
            _pf_sd = _prior_view(_to_phys, _rp.float(), hrrr)
            if _pf_sd.shape[1] == gen_phys.shape[1]:
                _p_sd = _pf_sd[:, :, -1].float()

        def _last_frame(t: torch.Tensor) -> torch.Tensor:
            while t.dim() > 4:
                t = t[:, :, -1]
            return t

        # val.mean_psd: the set-mean radial PSD of the model, the prior (target grid) and the coarse hrrr
        # conditioner / analysis reference (NATIVE spacing, so their curves stop at the coarse Nyquist). The model
        # curve is the generated field on a deterministic run and the K-member ENSEMBLE MEAN field under
        # val.crps_members=K (the mean, not member 0, for probabilistic checkpoints).
        if _psd_acc is not None:
            if ens_mean_phys is not None:
                _psd_acc.add(
                    "model",
                    _last_frame(ens_mean_phys).float(),
                    list(recon_vars),
                    struct_res_m,
                    field=f"ens_mean(K={len(member_gens)})",
                )
            else:
                _psd_acc.add("model", gen_phys[:, :, -1].float(), list(recon_vars), struct_res_m, field="generated")
            if _p_sd is not None:
                _psd_acc.add("prior", _p_sd, list(recon_vars), struct_res_m)
            _bg_res = float(mean_psd["bg_res_m"])  # type: ignore[index]
            _ctag = str(mean_psd["cond_tag"])  # type: ignore[index]
            if hrrr_raw is not None:
                _psd_acc.add(
                    f"hrrr_{_ctag}",
                    _last_frame(_denorm(hrrr_raw.float(), bg_stats_name, recon_vars, dim=1)),
                    list(recon_vars),
                    _bg_res,
                )
            if an_src is not None and _ctag != "an":  # under conditioner=hrrr_an the conditioner IS the analysis
                _an_p = _last_frame(_denorm(an_src.float(), bg_stats_name, recon_vars, dim=1))
                if an_ok is not None:  # drop tiles with a missing analysis plane (diag/an_missing_frac)
                    _an_p = _an_p[_last_frame(an_ok).flatten(1).all(1)]
                if _an_p.shape[0] > 0:
                    _psd_acc.add("hrrr_an", _an_p, list(recon_vars), _bg_res)
        if _exp_pts is not None:
            # val.station_export rows: the SAME fields the structure function pairs (obs, gen = member 0 / the det,
            # HRRR at the cell as val/struct's hrrr, the prior as val/struct's prior), plus the ensemble mean and the
            # members, at every scored station cell; obs is NaN where that variable has no valid observation.
            _hw_e = (int(gen.shape[-2]), int(gen.shape[-1]))
            _hr_e = (
                _exact_cell["abs"]
                if _exact_cell["abs"] is not None
                else (_bg_phys(hrrr, _hw_e) if hrrr is not None else None)
            )
            _m_e = station_export_gather(mask.bool().expand(-1, len(recon_vars), -1, -1, -1), _exp_pts)
            _o_e = station_export_gather(obs_phys.float(), _exp_pts)
            _row: dict[str, np.ndarray] = {
                k: _exp_pts[k].detach().cpu().numpy().astype(np.int32) for k in ("idx", "sid", "t", "y", "x")
            }
            _row["obs"] = torch.where(_m_e, _o_e, torch.nan).cpu().numpy().astype(np.float32)
            _row["gen"] = station_export_gather(gen_phys.float(), _exp_pts).cpu().numpy().astype(np.float32)
            if _hr_e is not None and tuple(_hr_e.shape) == tuple(gen_phys.shape):
                _row["hrrr"] = station_export_gather(_hr_e.float(), _exp_pts).cpu().numpy().astype(np.float32)
            if struct_prior_full is not None and tuple(struct_prior_full.shape) == tuple(gen_phys.shape):
                _row["prior"] = (
                    station_export_gather(struct_prior_full.float(), _exp_pts).cpu().numpy().astype(np.float32)
                )
            if ens_mean_phys is not None:
                _em_e = station_export_gather(ens_mean_phys.float(), _exp_pts)
                _row["ens_mean"] = _em_e.cpu().numpy().astype(np.float32)
                if _exp_mem:
                    # (P, K, C) member minus ensemble mean, float16: offsets keep ~1e-3 precision where absolute
                    # temperatures in K would round to 0.25 K
                    _row["members_minus_mean"] = (torch.stack(_exp_mem, 1) - _em_e[:, None, :]).half().cpu().numpy()
            if station_subset is not None:
                _s_e = _row["sid"].astype(np.int64)
                _row["station_id"] = np.asarray(station_subset.station_ids)[_s_e].astype(str)
                _row["lat"] = np.asarray(station_subset.lats)[_s_e].astype(np.float32)
                _row["lon"] = np.asarray(station_subset.lons)[_s_e].astype(np.float32)
            _exp_buf.append(_row)
        # val.spec_diag: per-tile spectra and EO imprint of the generated field, the prior and gen - prior on the
        # scored (last) frame, grouped by relief and NLCD land cover (vernier/spec_diag.py; val_specdiag/*).
        # Only probabilistic ensembles additionally score r2eo_gen on the mean physical field.
        if spec_diag:
            from vernier.spec_diag import spectral_sums

            _hw_sd = (int(gen_phys.shape[-2]), int(gen_phys.shape[-1]))

            def _sd_static(t: torch.Tensor | None, mode: str = "bilinear") -> torch.Tensor | None:
                if t is None:
                    return None
                t = _last_frame(t.float().to(gen_phys.device))
                if tuple(t.shape[-2:]) != _hw_sd:
                    t = (
                        F.interpolate(t, size=_hw_sd, mode=mode)
                        if mode == "nearest"
                        else F.interpolate(t, size=_hw_sd, mode=mode, align_corners=False)
                    )
                return t

            _eo_src = cond_streams.get("aef") if cond_streams else None
            if _eo_src is None:
                _eo_src = batch.get("aef")
            _ter_sd = cond_streams.get("terrain") if cond_streams else None
            if _ter_sd is None:
                _ter_sd = batch.get("terrain")
            _nl_sd = _sd_static(batch.get("nlcd"), mode="nearest")
            if _ter_sd is not None and terrain_strat is not None:
                _elev_sd = _sd_static(_elev_m(_ter_sd, terrain_strat)[:, -1:])
                assert _elev_sd is not None
                for k, (num, cnt) in spectral_sums(
                    gen_phys[:, :, -1].float(),
                    _p_sd,
                    _sd_static(_eo_src),
                    _elev_sd[:, 0],
                    _nl_sd[:, 0] if _nl_sd is not None else None,
                    list(recon_vars),
                    ensemble_mean=ens_mean_phys[:, :, -1].float() if ens_mean_phys is not None else None,
                ).items():
                    _add(k, num, cnt)
        # Per-variable ensemble CRPS (samples only): M extra draws, masked to the
        # station cells (sparse, so memory stays small even at 256²).
        if do_crps:
            # No extra sampling — reuse the already-generated batched members
            # (member 0 = the deterministic draw, 1.. the ensemble).
            members: dict[str, list[torch.Tensor]] = {vn: [] for vn in recon_vars}
            members_phys: dict[str, list[torch.Tensor]] = {vn: [] for vn in recon_vars}
            # Derived speed uses jointly valid, co-located u/v in physical units,
            # not separately flattened masks or the ensemble-mean wind vector.
            wind_members: list[torch.Tensor] = []
            wind_indices = [recon_vars.index(vn) for vn in ("u10", "v10") if vn in recon_vars]
            wind_mask = None
            if len(wind_indices) == 2 and (not resid_like or (de_residualize and _bg(hrrr)[0] is not None)):
                wind_mask = mask.bool().expand_as(obs_phys)[:, wind_indices].all(dim=1)
            for mg in member_gens:
                pm = _to_eval_space(mg[primary].float(), hrrr)
                pp = _to_phys(mg[primary].float(), hrrr)  # PHYSICAL units (K, m/s)
                if wind_mask is not None:
                    wind_members.append(pp[:, wind_indices].movedim(1, -1)[wind_mask])
                pvm = mask.shape[1] == pm.shape[1]
                for i, vn in enumerate(recon_vars):
                    mi = (mask[:, i] if pvm else mask[:, 0]).bool()
                    members[vn].append(pm[:, i][mi])  # sparse (N_i,) — station cells only
                    members_phys[vn].append(pp[:, i][mi])

            def _ens_ladders(
                vn: str, cells: torch.Tensor, mem: torch.Tensor, ob: torch.Tensor, bg: torch.Tensor | None
            ) -> None:
                """Rescore-only ensemble keys on the det's relief / land-cover / lead ladders: CRPS,
                ensemble-mean bias / MAE and HRRR's on the same cases. ``cells`` (B, T, H, W) are the station cells
                ``mem`` (K, N) / ``ob`` / ``bg`` (N,) were gathered from, in the same order."""
                for fam, labels_, ids_ in _ladders:
                    if fam == "terrain_dh":
                        base_ = f"{_TERRAIN_NS}/dh/{vn}"
                    elif fam.startswith("landcover_"):
                        base_ = f"{_LANDCOVER_NS}/{fam.removeprefix('landcover_')}/{vn}"
                    else:
                        continue
                    accum_strata_crps(_add, base_, labels_, ids_[:, 0][cells], mem, ob, hrrr=bg, ens_mean=True)
                if lt_lb is not None:  # the lead CRPS is val_ens_lead_time/<var>/crps; HRRR has its own lead keys
                    ci_ = lt_lb.view(-1, *([1] * (cells.ndim - 1))).expand_as(cells)[cells]
                    accum_strata_crps(
                        _add, f"val_lead_time/{vn}", _LEAD_LABELS, ci_, mem, ob, crps=False, ens_mean=True
                    )

            if wind_mask is not None:
                wind_obs = obs_phys[:, wind_indices].movedim(1, -1)[wind_mask]
                for key, (num, count) in wind_speed_crps_sums(
                    torch.stack(wind_members), wind_obs, shuffle_seed=val_seed + 2
                ).items():
                    if key.endswith("/shuffle_crps_delta"):
                        _add(key, num, count)  # speed CRPS is now in the generic derived path
                if ws_on and len(wind_members) > 1:
                    # Spread-skill per wind stratum (val_wind/<axis>/wind_speed/spread_skill/<W>), same cells.
                    member_speed = torch.linalg.vector_norm(torch.stack(wind_members).float(), dim=-1)
                    obs_speed = torch.linalg.vector_norm(wind_obs.float(), dim=-1)
                    if "obs" in ws_axes:
                        accum_wind_spread_strata(_add, "obs", _ws_bucket_ids(obs_speed), member_speed, obs_speed)
                        if ws_ens_bf:
                            accum_wind_ensmean_strata(_add, "obs", obs_speed, member_speed, obs_speed)
                    s_bg_ws = wind_speed_of(bg_raw_p, recon_vars) if "bg" in ws_axes and bg_raw_p is not None else None
                    if s_bg_ws is not None:
                        ids_bg_ws = _ws_bucket_ids(s_bg_ws[:, 0][wind_mask].float())
                        accum_wind_spread_strata(_add, "bg", ids_bg_ws, member_speed, obs_speed)
                        # Ensemble CRPS + HRRR's MAE / bias per HRRR-speed stratum (the det's _WS ladder).
                        accum_strata_crps(
                            _add,
                            f"val_wind/bg/{_WS_VAR}",
                            _WS_LABELS,
                            ids_bg_ws,
                            member_speed,
                            obs_speed,
                            hrrr=s_bg_ws[:, 0][wind_mask].float(),
                            ens_mean=ws_ens_bf,
                        )
                        if ws_ens_bf:
                            bg_speed = s_bg_ws[:, 0][wind_mask].float()
                            accum_wind_ensmean_strata(_add, "bg", bg_speed, member_speed, obs_speed)
                    if ws_ens_bf:
                        # The det's other speed ladders on the ensemble: observed speed, relief,
                        # land cover, lead; HRRR's speed on the same cells for its MAE / bias.
                        _sbg = wind_speed_of(bg_raw_p, recon_vars) if bg_raw_p is not None else None
                        _hw = _sbg[:, 0][wind_mask].float() if _sbg is not None else None
                        if "obs" in ws_axes:
                            accum_strata_crps(
                                _add,
                                f"val_wind/obs/{_WS_VAR}",
                                _WS_LABELS,
                                _ws_bucket_ids(obs_speed),
                                member_speed,
                                obs_speed,
                                hrrr=_hw,
                                ens_mean=True,
                            )
                        _ens_ladders(_WS_VAR, wind_mask, member_speed, obs_speed, _hw)
            if fgn_regression or energy_cfg is not None:
                raw_members = torch.stack([mg[primary].float() for mg in member_gens], 0)
            if fgn_regression:
                # The FGN validation comparison metric: fair CRPS in the model/training
                # z-space with exactly the training station mask + channel/stream
                # weights. Keep it separate from optional CurlDiv so loss curves
                # remain comparable across regularization AND station-loss ablations
                # (including fair-energy training; val/loss remains CRPS).
                loss_num, loss_count = masked_fair_crps_sums(
                    raw_members,
                    x1.float(),
                    mask,
                    weights=(chan_w or {}).get(primary),
                )
                _add(
                    "val/loss",
                    float((loss_mult or {}).get(primary, 1.0)) * float(loss_num),
                    float(loss_count),
                )
            if energy_cfg is not None:
                # Keep the primary-stream loss diagnostic on its training channels;
                # temperature per-variable metrics below cover the joined product.
                energy_inputs = (
                    raw_members,
                    x1.float(),
                    mask,
                    (chan_w or {}).get(primary),
                )
                if energy_derived_spec is not None and energy_derived_spec.joint:
                    # Always reconstruct ABSOLUTE physical derived quantities,
                    # independently of val.denormalize/de_residualize settings.
                    bg, bg_normalized = _bg(hrrr)
                    energy_inputs = joint_derived_prediction_inputs(
                        energy_cfg,
                        energy_derived_spec,
                        *energy_inputs,
                        background=bg,
                        background_normalized=bg_normalized,
                    )
                energy_num, energy_count = masked_fair_energy_score_sums(
                    *energy_inputs, normalization=energy_normalization
                )
                # Pooled across batches and DDP ranks as (numerator, count): equal weight
                # per nonempty patch-time (sqrt_count / none) or per valid coordinate
                # (count); never average per-batch scalar ES values.
                _add(
                    "val/energy_score",
                    float((loss_mult or {}).get(primary, 1.0)) * float(energy_num),
                    float(energy_count),
                )
            pvm = mask.shape[1] == obs_e.shape[1]
            for i, vn in enumerate(recon_vars):
                mi = (mask[:, i] if pvm else mask[:, 0]).bool()
                yv = obs_e[:, i][mi]
                if yv.numel():
                    cm = crps_fair_map(torch.stack(members[vn], 0), yv)
                    _add(f"val/{vn}/crps", float(cm.sum()), float(cm.numel()))
                    # Same members/obs mapped to PHYSICAL absolute units (K, m/s) via _to_phys,
                    # independent of the eval-space flags.
                    mp = torch.stack(members_phys[vn], 0)  # (E, N) — station cells only
                    yp = obs_phys[:, i][mi]
                    cp = crps_fair_map(mp, yp)
                    _add(f"val_ens/{vn}/crps", float(cp.sum()), float(cp.numel()))
                    if ws_ens_bf:
                        # The det's other ladders on the ensemble: observed temperature, relief, land
                        # cover, lead — CRPS, ensemble-mean bias / MAE and HRRR's on the same cases.
                        _bv = (
                            bg_raw_p[:, i][mi].float()
                            if bg_raw_p is not None and bg_raw_p[:, i].shape == obs_phys[:, i].shape
                            else None
                        )
                        _ens_ladders(vn, mi, mp, yp, _bv)
                    if twcrps_thresholds and twcrps_thresholds.get(vn) and vn in ("t2m", "td"):
                        # Ensemble twCRPS of the base temperatures on these same cases (val_ens/<vn>/twcrps_<side><t>).
                        from vernier.derived_metrics import TWCRPS_OFFSETS, threshold_weighted_sums

                        threshold_weighted_sums(
                            lambda k, n, c: _add(k, float(n), float(c)),
                            vn,
                            yp.float(),
                            twcrps_thresholds[vn],
                            members=mp.float(),
                            offset=TWCRPS_OFFSETS[vn],
                        )
                    # One K+1-bin reliability histogram per variable, using the
                    # exact physical-unit station cases scored by CRPS. Keep raw
                    # (possibly fractional, for ties) contributions so unequal
                    # batches and DDP shards pool without mean-of-means bias.
                    rh = rank_histogram_counts(mp, yp)
                    if vn not in rank_hist_acc:
                        rank_hist_acc[vn] = [0.0] * len(rh)
                    rank_hist_acc[vn] = [old + new for old, new in zip(rank_hist_acc[vn], rh, strict=True)]
                    # SPREAD-SKILL (ensemble reliability), same members/cells as val_ens/<var>/crps:
                    # pooled unbiased member variance + squared error of the ensemble MEAN —
                    # _combine derives val_ens/<var>/{spread,ens_rmse,spread_skill} (the ratio
                    # gets the finite-E sqrt(1+1/E) correction; ≈1 reliable, <1 under-dispersive
                    # /collapsed ensemble, >1 over-dispersive).
                    mu = mp.mean(0)
                    _add(f"val_ens/{vn}/_ens_var", float(mp.var(0).sum()), float(mu.numel()))
                    _add(f"val_ens/{vn}/_ensmean_se", float((mu - yp).square().sum()), float(mu.numel()))
                    _add(f"val_ens/{vn}/_ens_m", float(E) * float(mu.numel()), float(mu.numel()))
                    if lt_lb is not None:
                        # Per-lead-bucket CRPS in PHYSICAL units (cp — same members/obs as
                        # val_ens/<var>/crps): expand per-SAMPLE bucket ids to the masked
                        # station cells (same boolean-flatten order as the crps map), group-sum.
                        ci = lt_lb.view(-1, *([1] * (mi.ndim - 1))).expand_as(mi)[mi]
                        ok = ci >= 0
                        if bool(ok.any()):
                            nb = len(_LEAD_BUCKETS)
                            bsum = torch.bincount(ci[ok], weights=cp[ok].double(), minlength=nb)
                            bcnt = torch.bincount(ci[ok], minlength=nb)
                            for lb_ in bcnt.nonzero().flatten().tolist():
                                _add(
                                    f"val_ens_lead_time/{vn}/crps/{_LEAD_LABELS[lb_]}",
                                    float(bsum[lb_]),
                                    float(bcnt[lb_]),
                                )
        if cached_predictions is not None and score_members is not None:
            # Nested crop ensembles (offline eval): score the first k members of the SAME draw.
            for k_members in score_members:
                if k_members == E:
                    continue  # the ordinary accumulator is the exact full-K score
                limit = k_members if fgn_ensemble else k_members * B_sub
                cached_fields, cached_corr = cached_predictions
                cached_prefix = (
                    {key: value[:limit] for key, value in cached_fields.items()},
                    {key: value[:limit] for key, value in cached_corr.items()},
                )
                assert nested_kwargs is not None
                child_kwargs = dict(nested_kwargs, crps_members=k_members)
                child_kwargs["prediction_provider"] = lambda _batch, p=cached_prefix: p
                try:
                    child = eval_sample_metrics(raw_model, [batch], device, **child_kwargs)
                finally:
                    raw_model.eval()
                acc = nested_acc.setdefault(
                    k_members,
                    {"sums": {}, "counts": {}, "img": {}, "img_n": 0, "rank_hist": {}, "meta": child["meta"]},
                )
                for field in ("sums", "counts"):
                    for key, value in child[field].items():
                        acc[field][key] = acc[field].get(key, 0.0) + value
                for key, value in child["img"].items():
                    acc["img"][key] = acc["img"].get(key, 0.0) + value * child["img_n"]
                acc["img_n"] += child["img_n"]
                for key, values in child["rank_hist"].items():
                    old = acc["rank_hist"].get(key, [0.0] * len(values))
                    acc["rank_hist"][key] = [a + b for a, b in zip(old, values, strict=True)]
        n += 1
    drain_loader_iter(it)
    _exp_flush()
    if prog_path is not None and since_save:
        _prog_save()  # the finished pass: a crash while pooling / logging reruns as a no-op loop
    raw_model.train()
    result = {
        "sums": sums,
        "counts": counts,
        "img": {k: v / max(1, n) for k, v in img_acc.items()},
        "img_n": n,
        "rank_hist": rank_hist_acc,
        "stn_seen": _stn_seen.cpu() if station_subset is not None else None,
        "stn_hours": int(_stn_hours) if station_subset is not None else None,
        "psd": _psd_acc.state() if _psd_acc is not None else None,  # val.mean_psd (vernier/mean_psd.py)
        # Config echoed to _combine_val_metrics (identical on every rank, so it is read
        # locally and never needs to ride the all_gather).
        "meta": {
            "ws_min_count": float((wind_strat or {}).get("min_count", 0.0)),
            "ts_min_count": float(({}).get("min_count", 0.0)),
            "tr_min_count": float((terrain_strat or {}).get("min_count", 0.0)),
            "lc_min_count": float((landcover_strat or {}).get("min_count", 0.0)),
            "tp_min_count": float(({}).get("min_count", 0.0)),
        },
    }
    if nested_acc:
        for acc in nested_acc.values():
            acc["img"] = {key: value / max(1, acc["img_n"]) for key, value in acc["img"].items()}
        result["member_prefixes"] = nested_acc
    return result


def _split_batches(total: int, rank: int, world_size: int) -> int:
    """Even split of ``total`` batches across ``world_size`` ranks (fixed total
    coverage): each gets ``total // world_size``; the first ``total % world_size``
    ranks get one extra. Ranks beyond ``total`` get 0."""
    return total // world_size + (1 if rank < total % world_size else 0)


def _combine_val_metrics(
    flow: dict[str, float],
    flow_n: float,
    sample: dict[str, Any],
    sample_n: int,
    distribute: bool,
    flow_stats: dict[str, tuple[float, float]] | None = None,
    cond_tag: str = "fc",
    emit_stations: bool = False,
) -> dict[str, float]:
    """Build the final validation-metric dict from the FM-loss dict ``flow`` and the
    sample-metric accumulators ``sample`` (``eval_sample_metrics``'s output:
    ``{"sums","counts","img","img_n","stn_seen","stn_hours"}``).

    Pooled pointwise metrics are formed as ``Σnum/Σcount`` (mse/mae/bias/crps) — when
    ``distribute``, the per-rank ``sums``/``counts`` are SUMMED across ranks first, so
    it's a true per-cell pooled mean rather than a mean-of-per-batch(-or-rank)-means.
    ``flow`` is already pooled by valid-cell count locally; ``flow_stats`` carries
    the raw stream ``(num, count)`` pairs so distributed validation can form the
    exact same global loss. Image metrics (``img``) remain batch-count-weighted means.
    Skill (overall + per-var) is derived from the pooled MSEs and is ALWAYS
    baseline-explicit — ``skill/fc`` and ``skill/an``, never a bare ``skill``. Must be
    called by ALL ranks when ``distribute`` (it runs collectives).

    ``emit_stations`` (caller-owned latch — see ``_sample_validation``): when true and
    ``sample`` carries station exposure (``stn_seen``: per-rank bool bitmap, ``stn_hours``:
    per-rank int), write ``val/stations/{unique,hours}`` — union (OR) of ranks' bitmaps /
    sum of ranks' hours, merged in the SAME collective as everything else above."""
    sums: dict[str, float] = dict(sample.get("sums", {}))
    counts: dict[str, float] = dict(sample.get("counts", {}))
    img: dict[str, float] = dict(sample.get("img", {}))
    img_n = int(sample.get("img_n", 0))
    stn_seen = sample.get("stn_seen")
    stn_hours = sample.get("stn_hours")

    def _wmean(pairs: list[tuple[dict[str, float], float]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in {key for d, nn in pairs if nn > 0 for key in d}:
            vals = [(d[k], nn) for d, nn in pairs if nn > 0 and k in d]
            out[k] = sum(v * nn for v, nn in vals) / max(sum(nn for _, nn in vals), 1)
        return out

    if distribute:
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(
            gathered,
            {
                "flow": flow,
                "flow_n": flow_n,
                "flow_stats": flow_stats,
                "sums": sums,
                "counts": counts,
                "img": img,
                "img_n": img_n,
                "stn_seen": stn_seen,
                "stn_hours": stn_hours,
            },
        )
        _seen_shards = [g["stn_seen"] for g in gathered if g.get("stn_seen") is not None]
        stn_seen = None
        if _seen_shards:
            stn_seen = _seen_shards[0].clone()
            for _s in _seen_shards[1:]:
                stn_seen |= _s
        _hour_shards = [g["stn_hours"] for g in gathered if g.get("stn_hours") is not None]
        stn_hours = sum(_hour_shards) if _hour_shards else None
        sums, counts = {}, {}
        for g in gathered:
            for k, v in g["sums"].items():
                sums[k] = sums.get(k, 0.0) + v
            for k, v in g["counts"].items():
                counts[k] = counts.get(k, 0.0) + v
        if any(g.get("flow_stats") is not None for g in gathered):
            merged_flow_stats: dict[str, tuple[float, float]] = {}
            for g in gathered:
                for k, (num, count) in (g.get("flow_stats") or {}).items():
                    old_num, old_count = merged_flow_stats.get(k, (0.0, 0.0))
                    merged_flow_stats[k] = (old_num + num, old_count + count)
            fl, _ = _flow_loss_from_stats(merged_flow_stats)
            flow = {"train/flow_loss": fl} if merged_flow_stats else {}
        else:
            flow = _wmean([(g["flow"], g["flow_n"]) for g in gathered])
        img = _wmean([(g["img"], g["img_n"]) for g in gathered])

    # Finalize non-calm observations with the SAME pooled formulas as all cases.
    # This runs after the sole distributed reduction: no duplicate collectives,
    # and no averaging per-rank RMSE/correlation/skill ratios.
    from vernier.derived_metrics import non_calm_metric_key
    from vernier.non_calm_metrics import finalize_non_calm_direction

    non_calm_sums = {k.removeprefix("non_calm/"): sums.pop(k) for k in list(sums) if k.startswith("non_calm/")}
    non_calm_counts = {k.removeprefix("non_calm/"): counts.pop(k) for k in list(counts) if k.startswith("non_calm/")}
    non_calm_out = {}
    if non_calm_sums:
        n_non_calm = non_calm_sums.pop(
            "val/wind_speed/_non_calm_count", non_calm_counts.get("val_ens/wind_speed/crps", 0.0)
        )
        non_calm_counts.pop("val/wind_speed/_non_calm_count", None)
        finalized = _combine_val_metrics(
            {}, 0, {"sums": non_calm_sums, "counts": non_calm_counts}, sample_n, False, cond_tag=cond_tag
        )
        finalize_non_calm_direction(finalized)
        for key, value in non_calm_sums.items():
            if key.endswith("/count"):
                finalized[key] = value
        non_calm_out = {non_calm_metric_key(k): v for k, v in finalized.items()}
        non_calm_out["val_non_calm/count"] = n_non_calm
        non_calm_out["val_non_calm/observed_speed_lower_mps"] = 1.6

    out: dict[str, float] = {**flow, **img}
    for k, num in sums.items():  # pooled mse/mae/bias/crps
        if counts.get(k, 0.0) > 0:
            out[k] = num / counts[k]
            if "/phys/twae_" in k:
                out[k.replace("/phys/twae_", "/phys/twae_count_")] = counts[k]
            elif "/phys/frac_obs_" in k:
                out[k.replace("/phys/frac_obs_", "/phys/obs_count_")] = num
            elif "/phys/brier_" in k:
                out[k.replace("/phys/brier_", "/phys/brier_count_")] = counts[k]
            elif "/phys/event_frequency_" in k:
                out[k.replace("/phys/event_frequency_", "/phys/event_count_")] = num
    if counts.get("val_ens/dir/crps", 0.0) > 0:  # scored non-calm station-hours of the direction fCRPS
        out["val_ens/dir/count"] = float(counts["val_ens/dir/crps"])
    # kept-sample count + order-free index fingerprint (eval loop): must match across evaluations of one set
    out.pop("val/_kept", None)
    if counts.get("val/_kept", 0.0) > 0:
        out["val/n_kept"] = float(counts["val/_kept"])
        out["val/kept_idx_hash"] = float(sums.get("val/_kept_hash", 0.0))

    # Skill vs the HRRR-only baseline, from the POOLED MSEs: 1 - mse(pred)/mse(hrrr).
    def _skill(pred_key: str, base_key: str, out_key: str) -> None:
        if pred_key in out and base_key in out and out[base_key] > 1e-12:
            out[out_key] = 1.0 - out[pred_key] / out[base_key]

    var_names = sorted(
        {k.split("/")[1] for k in out if k.count("/") == 2 and k.startswith("val/") and k.endswith("/mse")}
        - {"hrrr", "sims", "mu", "prior", "skin_t"}  # skin_t is aux-only (ECOSTRESS-supervised, no station skill)
    )
    # SKILL IS ALWAYS BASELINE-EXPLICIT. There is no bare `val/skill`: a skill score is
    # meaningless without naming what it is measured against, and this task has two very
    # different baselines —
    #   /<cond_tag>  vs the hrrr CONDITIONER background: 'fc' (the lead-L forecast) or
    #        'an' (an analysis-conditioned run — hrrr_cond_tag names it), so a
    #        conditioner=hrrr_an run logs its background skill under skill/an and stays
    #        comparable with forecast runs' skill/an. Old bare `skill` == `skill/fc`.
    #   /an  vs the HRRR ANALYSIS at the same valid time via the `an_ref` child —
    #        forecast-mode only (an analysis run's background IS the analysis).
    _skill("val/mse", "val/hrrr/mse", f"val/skill/{cond_tag}")
    for vn in var_names:
        _skill(f"val/{vn}/mse", f"val/hrrr/{vn}/mse", f"val/{vn}/skill/{cond_tag}")
    # Consume mean-prediction sums before removing the conditioner baseline.
    # This is skill of the mean field, not a mean of member-wise skill scores.
    for key in [k for k in out if k.startswith("val_ens_mean/") and k.endswith("/_mse_cond")]:
        base = key.removesuffix("/_mse_cond")
        ref = base.replace("val_ens_mean", "val/hrrr", 1)
        _skill(key, f"{ref}/mse", f"{base}/skill/{cond_tag}")
        out.pop(key)
    # Leave-one-band-out station gains. Numerator and denominator share the same
    # valid cells and are pooled globally before division, including derived speed.
    from vernier.metric_semantics import BAND_GAIN_VERSION

    for key in [k for k in out if k.startswith(("val/", "val_ens_mean/")) and k.endswith("/_band_gain_ref")]:
        base = key.removesuffix("/_band_gain_ref")
        ref_mse = out.pop(key)
        for band in [*(f"b{j}" for j in range(6)), "coarseband"]:
            delta_mse = out.pop(f"{base}/_{band}_gain_delta", None)
            if delta_mse is not None and ref_mse > 1e-12:
                out[f"{base}/{band}_gain"] = delta_mse / ref_mse
                out[f"{base.split('/')[0]}/band_gain_semantics_version"] = BAND_GAIN_VERSION
    # PRIOR-ONLY baseline skill (constant across checkpoints — the physics reference line
    # the model must clear): same ratios, prediction = interp + prior, no model.
    # AGGREGATED ONLY: the per-variable prior skills were noise against the one number
    # anybody reads off them.
    _skill("val/prior/mse", "val/hrrr/mse", f"val/prior/skill/{cond_tag}")
    _skill("val/prior/mse", "val/an_ref/mse", "val/prior/skill/an")
    # MODEL skill vs the SOLVED CONDITIONER PHYSICS baseline (the zero-residual calibrated
    # field — exactly the CurlDiv reference and the physics panel): positive means the
    # network beats "just run the physics" at the stations.
    _skill("val/mse", "val/prior/mse", f"val/skill/{cond_tag}-physics")
    for vn in var_names:
        _skill(f"val/{vn}/mse", f"val/prior/{vn}/mse", f"val/{vn}/skill/{cond_tag}-physics")
    for k in [k for k in out if k.startswith("val/prior/") and not k.startswith("val/prior/skill/")]:
        out.pop(k)
    # ANALYSIS-baseline skill, per-var + overall — emitted only when the analysis
    # baseline child is present (the standalone validator injects it).
    an_vars = sorted(
        {k.split("/")[2] for k in out if k.startswith("val/an_ref/") and k.count("/") == 3 and k.endswith("/mse")}
    )
    for vn in an_vars:
        _skill(f"val/{vn}/mse", f"val/an_ref/{vn}/mse", f"val/{vn}/skill/an")
    _skill("val/mse", "val/an_ref/mse", "val/skill/an")
    for k in [k for k in out if k.startswith("val/an_ref/")]:
        out.pop(k)
    # Metric hygiene: the per-var EVAL-SPACE pointwise set duplicates the
    # physical val/<var>/phys/* family in units that change with the residual z-space,
    # and the val/hrrr/* baseline is constant across training — both are FUELS for the
    # skill ratios above, consumed here (pooled val/{mse,mae} stay: overall-skill fuel
    # + the generic objective-space pair).
    for vn in set(var_names) | set(an_vars):
        for suf in ("mse", "mae", "bias", "crps"):
            out.pop(f"val/{vn}/{suf}", None)
    # Derived metrics are physical-unit scalars with matched baseline masks.
    # Consume their private fuels after the legacy skill calculation so missing
    # analysis frames cannot introduce unequal numerator/denominator coverage.
    for key in [k for k in out if "/_derived_pred_" in k]:
        base, tag = key.split("/_derived_pred_")
        label = {"hrrr": cond_tag, "an_ref": "an", "prior": f"{cond_tag}-physics"}[tag]
        _skill(key, f"{base}/_derived_ref_{tag}", f"{base}/skill/{label}")
        out.pop(key)
        out.pop(f"{base}/_derived_ref_{tag}", None)
    for key in [k for k in out if k.endswith("/_rmse_se")]:
        out[key.replace("/_rmse_se", "/rmse")] = max(0.0, out.pop(key)) ** 0.5
    for k in [k for k in out if k.startswith("val/hrrr/")]:
        out.pop(k)
    # Per-head breakout (joint mean-corrector runs): each head's PRODUCT vs the
    # station obs (physical), skill vs the raw-forecast and analysis baselines —
    # val_{mean,fm}/<var>/skill/{fc,an} — plus a single cross-variable summary
    # val_{mean,fm}/skill/{fc,an} (the MEAN across variables, not a pooled ratio).
    # The `_mse*` fuels are consumed (only phys/mae stays public per var).
    for grp in ("val_mean", "val_fm"):
        vns = sorted({k.split("/")[1] for k in out if k.startswith(f"{grp}/") and k.endswith("/_mse")})
        for vn in vns:
            _skill(f"{grp}/{vn}/_mse", f"{grp}/{vn}/_mse_fc", f"{grp}/{vn}/skill/fc")
            _skill(f"{grp}/{vn}/_mse_ao", f"{grp}/{vn}/_mse_an", f"{grp}/{vn}/skill/an")
            for suf in ("_mse", "_mse_fc", "_mse_ao", "_mse_an"):
                out.pop(f"{grp}/{vn}/{suf}", None)
        for ref in ("fc", "an"):
            vals = [out[f"{grp}/{vn}/skill/{ref}"] for vn in vns if f"{grp}/{vn}/skill/{ref}" in out]
            if vals:
                out[f"{grp}/skill/{ref}"] = sum(vals) / len(vals)
    # Lead-bucket skill (val_lead_time/<var>/{skill_fc,skill_an}/<Lxx-yy>) from the per-bucket
    # pooled MSEs — fc vs the lead-L forecast baseline, an vs the analysis-at-valid-time
    # baseline (present when the validator's an_ref child rode the batch). The mse + baseline
    # keys then DROP from the payload: the lead namespaces expose mae/crps/skill_fc/skill_an
    # only (mse rides the sums solely to derive skill — panel-count hygiene).
    for k in [
        k
        for k in out
        if k.startswith("val_lead_time/")
        and "/hrrr/" not in k
        and "/an_ref/" not in k
        and "/mu/" not in k
        and "/mse/" in k
    ]:
        vn, lab = k.split("/")[1], k.rsplit("/", 1)[1]
        out[f"val_lead_time/{vn}/count/{lab}"] = float(
            counts.get(k, 0.0)
        )  # station-hours per bucket (paper Figure 3a histogram)
        _skill(k, f"val_lead_time/hrrr/{vn}/mse/{lab}", f"val_lead_time/{vn}/skill_fc/{lab}")
        _skill(k, f"val_lead_time/an_ref/{vn}/mse/{lab}", f"val_lead_time/{vn}/skill_an/{lab}")
    for k in [k for k in out if k.startswith("val_lead_time/") and ("/hrrr/" in k or "/an_ref/" in k or "/mse/" in k)]:
        out.pop(k)

    # STRATIFIED FAMILIES (val_wind/<axis>/wind_speed/..., val_thermo/<axis>/<t2m|td>/...).
    # Order matters: suppress under-populated strata FIRST (so a 300-cell top stratum can
    # neither be published nor hijack a summary scalar), then publish the counts, then
    # derive skill_fc on the survivors (bg and obs axes; the summary scalar from bg only), then consume the mse fuels.
    def _finish_strata(base: str, labels: tuple[str, ...], floor: float, *, summary_from: int, ramp) -> None:
        # A stratum is POPULATED when its pooled valid-cell count clears the floor. The count
        # rides `counts` (the bias denominator) rather than a metric of its own — a `count`
        # accumulated through _add would combine to num/cnt == 1.0.
        pop_idx = [
            i
            for i, lab in enumerate(labels)
            if f"{base}/phys/bias/{lab}" in out and counts.get(f"{base}/phys/bias/{lab}", 0.0) >= max(floor, 1.0)
        ]
        for i, lab in enumerate(labels):
            if i in pop_idx:
                out[f"{base}/count/{lab}"] = float(counts.get(f"{base}/phys/bias/{lab}", 0.0))
                continue
            for k in [k for k in out if k.startswith(f"{base}/") and k.rsplit("/", 1)[-1] == lab]:
                out.pop(k)
        # skill_fc = 1 − mse(model)/mse(background) WITHIN the stratum. On the `bg` axis the strata are
        # defined by neither side's error. On `obs` (paper Figure 3d) the bins are
        # truth-selected: a forecast's error there is its conditional error given the observation, which
        # favours the over-predictor in the high bins (and the under-predictor in the low ones) — read it as
        # such; it publishes no skill_fc_min summary scalar.
        _obs_ax = "/obs/" in base
        if (
            _obs_ax
            or "/bg/" in base
            or base.startswith(f"{_TERRAIN_NS}/")
            or base.startswith(f"{_LANDCOVER_NS}/")
            or base.startswith(f"{_TRAINPROX_NS}/")
        ):
            for i in pop_idx:
                _skill(f"{base}/mse/{labels[i]}", f"{base}/hrrr/mse/{labels[i]}", f"{base}/skill_fc/{labels[i]}")
            sk = [
                (out[f"{base}/skill_fc/{labels[i]}"], i)
                for i in pop_idx
                if i >= summary_from and f"{base}/skill_fc/{labels[i]}" in out and not _obs_ax
            ]
            if sk:
                # Weakest regime, one scalar; `_at` records WHICH stratum won because the
                # reduction is over whatever survived the floor.
                worst, at = min(sk)
                out[f"{base}/skill_fc_min"] = worst
                out[f"{base}/skill_fc_min_at"] = float(at)
        if ramp is not None:
            # bias_ramp = bias(hi) − bias(lo) with PINNED endpoints (a floating endpoint would
            # silently redefine the metric mid-series); absent, not approximated, if thin.
            i_lo, i_hi = ramp
            k_lo, k_hi = f"{base}/phys/bias/{labels[i_lo]}", f"{base}/phys/bias/{labels[i_hi]}"
            if i_lo in pop_idx and i_hi in pop_idx:
                out[f"{base}/bias_ramp"] = out[k_hi] - out[k_lo]

    ws_min = float((sample.get("meta") or {}).get("ws_min_count", 0.0))
    for ax in sorted({k.split("/")[1] for k in out if k.startswith("val_wind/")} - {"pooled", "dir", "vwd", "gated"}):
        _wsb = f"val_wind/{ax}/{_WS_VAR}"
        for lab in _WS_LABELS:  # member-speed spread-skill per stratum (accum_wind_spread_strata)
            ev, se = out.pop(f"{_wsb}/_ens_var/{lab}", None), out.pop(f"{_wsb}/_ensmean_se/{lab}", None)
            km = out.pop(f"{_wsb}/_ens_m/{lab}", None)
            if ev is None or se is None or ev < 0 or se < 0:
                continue
            out[f"{_wsb}/spread/{lab}"], out[f"{_wsb}/ens_rmse/{lab}"] = ev**0.5, se**0.5
            if se > 1e-24:
                fin_e = (1.0 + 1.0 / km) ** 0.5 if km is not None and km > 1 else 1.0
                out[f"{_wsb}/spread_skill/{lab}"] = ev**0.5 * fin_e / se**0.5
        _finish_strata(_wsb, _WS_LABELS, ws_min, summary_from=_WS_SUMMARY_FROM, ramp=_WS_RAMP)
    for key in [k for k in out if k.startswith(f"{_WS_ENS_MEAN_NS}/") and k.rsplit("/", 1)[-1] in _WS_LABELS]:
        if "/bias/" in key:  # station-hours per ensemble-mean stratum; no count floor, read the counts instead
            out[key.replace("/bias/", "/count/")] = float(counts.get(key, 0.0))
    # Wind direction + VWD (val_wind/dir/*, val_wind/vwd/*): the pooled bias / mae / mean are
    # already num/cnt; derive skill_fc = 1 − mse/mse_hrrr on the same gated cells, publish
    # the gated cell count, drop the mse fuels (the HRRR mae / mean stay as the baseline read).
    if "val_wind/dir/bias" in out:
        out["val_wind/dir/count"] = float(counts.get("val_wind/dir/bias", 0.0))
        _skill("val_wind/dir/mse", "val_wind/dir/hrrr/mse", "val_wind/dir/skill_fc")
        _skill("val_wind/vwd/mse", "val_wind/vwd/hrrr/mse", "val_wind/vwd/skill_fc")
        for k in ("val_wind/dir/mse", "val_wind/dir/hrrr/mse", "val_wind/vwd/mse", "val_wind/vwd/hrrr/mse"):
            out.pop(k, None)
    # u10 / v10 / wind speed on the direction gate's cells (val_wind/gated/<var>/*): same treatment.
    for gv in ("u10", "v10", _WS_VAR):
        g = f"val_wind/gated/{gv}"
        if f"{g}/phys/mae" in out:
            out[f"{g}/count"] = float(counts.get(f"{g}/phys/mae", 0.0))
            _skill(f"{g}/mse", f"{g}/hrrr/mse", f"{g}/skill_fc")
            out.pop(f"{g}/mse", None)
            out.pop(f"{g}/hrrr/mse", None)
    if any(k.startswith("val_wind/bg/dir/") for k in out):
        _finish_strata("val_wind/bg/dir", _WS_LABELS, ws_min, summary_from=_WS_SUMMARY_FROM, ramp=None)
    # Spread-skill per thermo stratum ("how SSR changes over obs and forecast buckets" for t2m / td):
    # accum_strata_crps(ssr=True) pools the member variance, the ensemble-mean squared error and K per label, as
    # accum_wind_spread_strata does for wind; spread * sqrt(1 + 1/K) / ens_rmse like val_ens/<v>/spread_skill.
    for key in [k for k in out if k.startswith(f"{_THERMO_NS}/") and "/_ens_var/" in k]:
        base_, lab_ = key.split("/_ens_var/")
        ev, se = out.pop(key), out.pop(f"{base_}/_ensmean_se/{lab_}", None)
        km = out.pop(f"{base_}/_ens_m/{lab_}", None)
        if se is None or ev < 0 or se < 0:
            continue
        out[f"{base_}/spread/{lab_}"], out[f"{base_}/ens_rmse/{lab_}"] = ev**0.5, se**0.5
        if se > 1e-24:
            fin_e = (1.0 + 1.0 / km) ** 0.5 if km is not None and km > 1 else 1.0
            out[f"{base_}/spread_skill/{lab_}"] = ev**0.5 * fin_e / se**0.5
    ts_min = float((sample.get("meta") or {}).get("ts_min_count", 0.0))
    for ax in sorted({k.split("/")[1] for k in out if k.startswith(f"{_THERMO_NS}/")}):
        for vn, (_e, labels, _t) in _THERMO_STRATA.items():
            if any(k.startswith(f"{_THERMO_NS}/{ax}/{vn}/") for k in out):
                _finish_strata(f"{_THERMO_NS}/{ax}/{vn}", labels, ts_min, summary_from=0, ramp=None)
    # Terrain ladder (single `dh` axis; every predicted var + wind_speed); skill published.
    tr_min = float((sample.get("meta") or {}).get("tr_min_count", 0.0))
    for vn in sorted({k.split("/")[2] for k in out if k.startswith(f"{_TERRAIN_NS}/dh/")}):
        _finish_strata(f"{_TERRAIN_NS}/dh/{vn}", _DH_LABELS, tr_min, summary_from=0, ramp=None)
    # Land-cover ladders (cell / nbhd axes; every predicted var + wind_speed); skill published.
    lc_min = float((sample.get("meta") or {}).get("lc_min_count", 0.0))
    for ax in sorted({k.split("/")[1] for k in out if k.startswith(f"{_LANDCOVER_NS}/")}):
        for vn in sorted({k.split("/")[2] for k in out if k.startswith(f"{_LANDCOVER_NS}/{ax}/")}):
            _finish_strata(f"{_LANDCOVER_NS}/{ax}/{vn}", _LC_LABELS, lc_min, summary_from=0, ramp=None)
    # Distance-to-train ladders (dist / reach axes; every predicted var + wind_speed).
    tp_min = float((sample.get("meta") or {}).get("tp_min_count", 0.0))
    for ax in sorted({k.split("/")[1] for k in out if k.startswith(f"{_TRAINPROX_NS}/") and k.count("/") >= 3}):
        for vn in sorted({k.split("/")[2] for k in out if k.startswith(f"{_TRAINPROX_NS}/{ax}/")}):
            _finish_strata(f"{_TRAINPROX_NS}/{ax}/{vn}", _PROX_LABELS[ax], tp_min, summary_from=0, ramp=None)
    for k in [
        k
        for k in out
        if (
            k.startswith("val_wind/")
            or k.startswith(f"{_THERMO_NS}/")
            or k.startswith(f"{_TERRAIN_NS}/")
            or k.startswith(f"{_LANDCOVER_NS}/")
            or k.startswith(f"{_TRAINPROX_NS}/")
        )
        and "/mse/" in k
    ]:
        out.pop(k)  # fuels consumed (all axes, all families)
    # PHASE/AMPLITUDE (Taylor) split from pooled moments — every key group carrying the
    # `_pm1/_pm2/_rm1/_rm2/_pr` suffixes (p = prediction, r = reference) yields
    #   <base>/std_ratio = σ_p/σ_r   (AMPLITUDE: energy vs the reference)
    #   <base>/corr      = ρ(p, r)   (PHASE: is the structure where the reference puts it)
    # via the exact decomposition MSE = bias² + (σ_p−σ_r)² + 2σ_pσ_r(1−ρ). Covers the
    # station-side `val/<var>/phys/*` (reference = obs at station cells — the amplitude
    # arbiter against real observations). Pooled Σ/Σcount moments, so the
    # values equal one pass over the concatenated val set.
    for base in sorted({k[: -len("/_pm1")] for k in out if k.endswith("/_pm1")}):
        mom = [out.pop(f"{base}/{suf}", None) for suf in ("_pm1", "_pm2", "_rm1", "_rm2", "_pr")]
        pm1, pm2, rm1, rm2, pr = mom
        if pm1 is None or pm2 is None or rm1 is None or rm2 is None or pr is None:
            continue
        var_p, var_r = pm2 - pm1 * pm1, rm2 - rm1 * rm1
        if base.endswith("/phys"):
            # pooled BIAS = mean(prediction) - mean(observation) over the same station cells as the MAE (val/<var>/phys
            # and val_hrrr/<var>/phys); never overwrites a bias logged elsewhere (the pooled wind-speed one)
            out.setdefault(f"{base}/bias", pm1 - rm1)
        if var_p > 1e-12 and var_r > 1e-12:
            out[f"{base}/std_ratio"] = (var_p / var_r) ** 0.5
            out[f"{base}/corr"] = (pr - pm1 * rm1) / (var_p * var_r) ** 0.5
    # Surface the per-band station-pair COUNT (the denominator of s_obs, total across
    # batches+ranks) so the figures can annotate reliability — the fine bands are sparse.
    for _k, _c in counts.items():
        if "/struct/" in _k and "/s_obs@" in _k:
            out[_k.replace("/s_obs@", "/n_pairs@")] = float(_c)
    # Structure-function moments -> S_gen/S_obs ratio + pooled pair-difference corr.
    finalize_structure_metrics(out)
    # val.struct_members: each member's R_all -> mean / std over members; the variogram score's R_all-bucket mean.
    finalize_member_structure_metrics(out)
    # val.struct_strata: keep the headline corr / amp_ratio (model and references) per stratum, plus
    # the stratum's total station-pair count across distance bands.
    for k in [k for k in out if k.startswith("val_struct_strata/") and "/n_pairs@" in k]:
        _nk = k.split("/n_pairs@", 1)[0] + "/n_pairs"
        out[_nk] = out.get(_nk, 0.0) + out.pop(k)
    for k in [k for k in out if k.startswith("val_struct_strata/") and "@" in k]:
        del out[k]
    # ENSEMBLE-MEAN station metrics. MAE was accumulated directly in physical
    # units; convert pooled physical squared error to RMSE. Analysis skill uses
    # the same normalized-space definition and validity mask as val/*.
    ens_mean_bases = sorted({k[: -len("/_se")] for k in out if k.startswith("val_ens_mean/") and k.endswith("/_se")})
    for base in ens_mean_bases:
        se = out.pop(f"{base}/_se", None)
        if se is not None and se >= 0:
            out[f"{base}/rmse"] = se**0.5
    ens_skill_bases = sorted(
        {k[: -len("/_mse_ao")] for k in out if k.startswith(("val_ens_mean/", "val_ens/")) and k.endswith("/_mse_ao")}
    )
    for base in ens_skill_bases:
        _skill(f"{base}/_mse_ao", f"{base}/_mse_an", f"{base}/skill/an")
        out.pop(f"{base}/_mse_ao", None)
        out.pop(f"{base}/_mse_an", None)

    # FULL-FIELD fine-band ratios against the fsmom2 (WF) physics mean. No station
    # mask is applied. Ratios live only under val/ for deterministic predictions
    # and val_ens_mean/ for probabilistic runs. val_ens retains raw member energy.
    member_energy: dict[str, list[tuple[int, float]]] = {}
    for k in list(out):
        if k.startswith("val_ens/") and "/_fineband_member@" in k:
            base, member = k.rsplit("/_fineband_member@", 1)
            member_energy.setdefault(base, []).append((int(member), out.pop(k)))
    for base, indexed in member_energy.items():
        vals = [v for _i, v in sorted(indexed)]
        out.pop(f"{base}/_fineband_wf", None)  # consume legacy member-ratio fuel
        if vals:
            out[f"{base}/fineband"] = sum(vals) / len(vals)
    for k in [k for k in out if k.startswith(("val/", "val_ens_mean/")) and k.endswith("/_fineband_wf")]:
        base = k[: -len("/_fineband_wf")]
        wf_energy = out.pop(k)
        if f"{base}/fineband" in out and wf_energy > 1e-12:
            out[f"{base}/fineband_ratio"] = out[f"{base}/fineband"] / wf_energy

    # ENSEMBLE RELIABILITY from the pooled per-cell moments (accumulated with the CRPS
    # members at station cells, physical units, under val_ens/<var>/): spread = sqrt(mean
    # unbiased member variance), ens_rmse = RMSE of the ensemble MEAN, spread_skill = the
    # finite-E-corrected ratio spread·sqrt(1+1/E)/ens_rmse — ≈1 for a reliable ensemble, «1 =
    # under-dispersive/collapsed (the prior-as-mean failure mode to watch), »1 = over-
    # dispersive. E recovered from the pooled _ens_m accumulator. Keyed on the suffix, so
    # this follows val_ens/ automatically (renamed from val/<var>/phys/).
    for base in sorted({k[: -len("/_ens_var")] for k in out if k.endswith("/_ens_var")}):
        ev = out.pop(f"{base}/_ens_var", None)
        se = out.pop(f"{base}/_ensmean_se", None)
        m = out.pop(f"{base}/_ens_m", None)
        if ev is None or se is None or ev < 0 or se < 0:
            continue
        spread, ens_rmse = ev**0.5, se**0.5
        out[f"{base}/spread"] = spread
        out[f"{base}/ens_rmse"] = ens_rmse
        if ens_rmse > 1e-12:
            fin_e = (1.0 + 1.0 / m) ** 0.5 if m is not None and m > 1 else 1.0
            out[f"{base}/spread_skill"] = spread * fin_e / ens_rmse
    # STATION BURN-IN: mean fine-band energy of the model's output at station cells over
    # the same at non-station cells (accumulated in eval_sample_metrics). ~1 = station
    # increments spread smoothly; a value drifting » 1 across checkpoints = fine-scale
    # energy pinned at station pixels (bullseyes / memorization) — cross-check against
    # a spatially disjoint (checkerboard) val split before acting.
    # The pools hold the model's own correction (delta_z on phys-head
    # runs); the *_total twins keep the old definition (the delivered prediction,
    # prior + correction on phys-head runs; identical to the headline otherwise).
    for sfx in ("", "_total"):
        for base in sorted({k[: -len(f"/_fineband_stn{sfx}")] for k in out if k.endswith(f"/_fineband_stn{sfx}")}):
            stn = out.pop(f"{base}/_fineband_stn{sfx}", None)
            bg = out.pop(f"{base}/_fineband_bg{sfx}", None)
            if stn is not None and bg is not None and bg > 1e-12:
                out[f"{base}/bullseye_ratio{sfx}"] = stn / bg
                # Absolute background fine-band level (model-space, per-pixel mean): the
                # noise-floor trend the ratio alone can't show — falling = speckle being
                # damped out; rising across checkpoints = a real noisiness regression.
                out[f"{base}/fineband_bg{sfx}"] = bg
    # IMPRINT: fine-band energy of the correction on the strongest static edges over its total
    # (accumulated in eval_sample_metrics); 0.10 = no edge preference.
    for src in ("aef", "terrain"):
        for sfx in ("", "@200_400", "@400_800", "@800_1600", "@1600_3200"):
            tag = f"/_imprint_edge_{src}{sfx}"
            for base in sorted({k[: -len(tag)] for k in out if k.endswith(tag)}):
                on_edge = out.pop(f"{base}{tag}", None)
                total = out.pop(f"{base}/_imprint_all_{src}{sfx}", None)
                if on_edge is not None and total is not None and total > 1e-12:
                    out[f"{base}/imprint/{src}_edge_share{sfx}"] = on_edge / total
    out.update(non_calm_out)
    if emit_stations and stn_seen is not None:
        out["val/stations/unique"] = int(stn_seen.count_nonzero())
        out["val/stations/hours"] = int(stn_hours or 0)
    return out
