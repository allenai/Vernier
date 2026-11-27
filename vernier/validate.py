"""Standalone validation job for the flow-matching trainer.

The trainer (:mod:`vernier.train`) keeps only the cheap, live-weights FM **flow-loss**
in its loop; the expensive sampled metrics (NFE-step Euler sampling + image
metrics + CRPS), the sample-image viz, and ``best.pt`` selection all live HERE,
in a separate process so they never block training.

This is a long-running **poller**: point it at a training run directory and it

  * loads ``cfg.yaml`` from that dir (the exact resolved training config),
  * builds the SAME fixed, index-addressed validation set as the trainer,
  * watches the dir for permanent checkpoints (``ckpt_*.pt``) and validates EVERY
    one of them in step order (then ``final.pt``), with no skipping,
  * logs each pass to its OWN W&B run (``group=<run name>``,
    ``job_type=validation``) at ``step=ckpt_step``,
  * keeps ``best.pt`` = the checkpoint with the lowest ``val/mse`` so far,
  * deletes superseded ``ckpt_*.pt`` (never ``best.pt`` or the ``latest.pt``
    target, so the trainer's resume path is always intact),
  * after ``final.pt`` is validated (all val passes concluded), runs ONE pass
    over the TEST split on ``best.pt`` — ONLY when ``test.enabled=true`` (DEFAULT
    OFF since 2026-08-27: the test split is a finite resource; enable once the
    model is stable — see wiki/evals.md) AND ``region.test`` is set — logged
    under ``test/*`` in the same W&B run with knobs from ``cfg.test`` (each key
    defaults to its ``val.*`` twin), and
  * exits once ``final.pt`` (and the test pass, when applicable) is done.

It is fully resumable: progress (validated steps + best so far + its own W&B id)
is persisted to ``val_state.json`` in the run dir, so an interrupted validator
picks up where it left off. Re-validating a checkpoint is idempotent — the fixed,
index-seeded val set yields identical numbers.

Usage (under torchrun, mirroring the trainer):

    torchrun --standalone --nproc_per_node=8 -m vernier.validate <run_dir> [overrides...]

``<run_dir>`` is a training run directory containing ``cfg.yaml`` and checkpoints.
Overrides are forwarded as Hydra-style ``key=value`` to tweak the loaded config
(e.g. ``val.nfe=50``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from vernier.checkpoint_selection import checkpoint_criterion
from vernier.data.utils import embedding_label
from vernier.data.wind_frame import cfg_wind_frame
from vernier.ddp import (
    EMA,
    VAL_SET_VERSION,
    checkpoint_best_score,
    ddp_cleanup,
    ddp_setup,
    is_main,
    load_ckpt,
    record_best_score,
)
from vernier.derived_metrics import twcrps_thresholds_from_cfg
from vernier.fgn_mode import (
    apply_deterministic_fgn,
    distributional,
    model_ensemble_enabled,
    single_forward,
    validation_log_payload,
)
from vernier.metrics import merge_rank_histogram_counts, rank_histogram_mcb, render_rank_histogram
from vernier.models.checkpoint_ensemble import CheckpointEnsemble, ensemble_shadow, member_block_size
from vernier.train import (
    _PHYS_UNITS,
    _combine_val_metrics,
    _split_batches,
    _wandb_run_name,
    build_eval_loader,
    build_landcover_strat,
    build_loss_weighting,
    build_mean_spec,
    build_normals_spec,
    build_phys_head_spec,
    build_prior_spec,
    build_sims_spec,
    build_terrain_strat,
    build_trainprox_strat,
    ema_weights,
    ensure_landcover_child,
    eval_sample_metrics,
    is_lead_bucket_key,
    lead_profile_lines,
    lead_step_lines,
    prior_extra_dataset_keys,
    prior_extra_meta_keys,
    render_structure_curves,
    render_val_samples,
    resolve_regions,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Config + resumable state


def _load_cfg(run_dir: Path, overrides: list[str]) -> DictConfig:
    """Load the run's resolved ``cfg.yaml`` and apply CLI-style overrides. The
    ``len`` resolver (used by some stream-size interpolations) must be registered
    before any value is accessed."""
    OmegaConf.register_new_resolver("len", len, replace=True)
    cfg_path = run_dir / "cfg.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path} not found — point vernier.validate at a training run directory.")
    cfg = OmegaConf.load(cfg_path)
    if overrides:
        # A whole-value override of these keys REPLACES the saved value instead of merging into it: saved configs hold
        # val.twcrps.wind_speed as a list, which a {ge, le, bins} mapping cannot merge into.
        for key in _REPLACED_ON_OVERRIDE:
            if any(o.split("=", 1)[0] == key for o in overrides) and OmegaConf.select(cfg, key) is not None:
                parent, leaf = key.rsplit(".", 1)
                OmegaConf.select(cfg, parent).pop(leaf)
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg  # type: ignore[return-value]


_REPLACED_ON_OVERRIDE = ("val.twcrps",)


def _fresh_state() -> dict:
    return {
        "validated_steps": [],
        "best_metric": None,
        "best_score": float("inf"),
        "best_step": None,
        "wandb_id": None,
        "test_done": False,
    }


def _read_state(path: Path) -> dict:
    if not path.is_file():
        return _fresh_state()
    with contextlib.suppress(Exception):
        with open(path) as f:
            st = json.load(f)
        for k, v in _fresh_state().items():
            st.setdefault(k, v)
        return st
    return _fresh_state()


def _write_state(path: Path, state: dict) -> None:
    """Persist validator progress atomically (tmp + rename)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Checkpoint discovery / retention


def _ckpt_step(path: Path, max_steps: int) -> int | None:
    """Step number a checkpoint corresponds to: parsed from ``ckpt_<step>.pt``;
    ``final.pt`` maps to ``max_steps`` (it is only written on natural completion)."""
    if path.name == "final.pt":
        return max_steps
    stem = path.stem  # ckpt_0001234
    if stem.startswith("ckpt_"):
        with contextlib.suppress(ValueError):
            return int(stem.removeprefix("ckpt_"))
    return None


def _discover(run_dir: Path, validated: set[int], max_steps: int, cfg: DictConfig | None = None) -> dict[int, Path]:
    """``{step: path}`` for every permanent checkpoint not yet validated. Includes
    ``final.pt`` when present. ``ephemeral.pt``/``latest.pt`` are intentionally
    ignored (ephemeral rotates; latest is just a symlink to a ckpt).

    ``cfg`` (when given) restricts the result to steps the run's own
    ``val_schedule``/``val_every`` calls for, via the SAME :func:`vernier.train.val_due`
    predicate the inline path uses — so a standalone validator reproduces the inline
    cadence (dense early, sparse late) instead of validating every checkpoint the
    trainer happens to write. ``max_steps`` is always kept: the final model is scored
    regardless of where the schedule's last rung lands (2026-09-01)."""
    cands: dict[int, Path] = {}
    for p in run_dir.glob("ckpt_*.pt"):
        s = _ckpt_step(p, max_steps)
        if s is not None and s not in validated:
            cands[s] = p
    final = run_dir / "final.pt"
    if final.exists() and max_steps not in validated and max_steps not in cands:
        cands[max_steps] = final
    if cfg is not None:
        from vernier.train import val_due

        kept = {s: p for s, p in cands.items() if s == max_steps or val_due(s, cfg)}
        if skipped := sorted(set(cands) - set(kept)):
            print(f"[val] off-schedule checkpoints skipped (val_schedule cadence): {skipped}", flush=True)
        cands = kept
    return cands


def _retain(run_dir: Path, current_step: int, save_every: int = 1000) -> None:
    """Prune temporary validation snapshots; retain every permanent save and resume anchor."""
    latest = run_dir / "latest.pt"
    latest_target = None
    if latest.exists() or latest.is_symlink():
        with contextlib.suppress(OSError):
            latest_target = latest.resolve()
    for p in run_dir.glob("ckpt_*.pt"):
        stem = p.stem
        if not stem.startswith("ckpt_"):
            continue
        try:
            s = int(stem.removeprefix("ckpt_"))
        except ValueError:
            continue
        if s < current_step and s % save_every != 0 and (latest_target is None or p.resolve() != latest_target):
            with contextlib.suppress(OSError):
                p.unlink()


def _copy_atomic(src: Path, dst: Path, *, best_metric: str, best_score: float) -> None:
    # Preserve the full optimizer/raw/EMA payload, updating selection provenance.
    # mmap keeps a large source checkpoint out of eagerly allocated host RAM.
    payload = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    payload.update(best_metric=best_metric, best_score=best_score, val_set_version=VAL_SET_VERSION)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)


# ---------------------------------------------------------------------------
# One validation pass (sampled metrics + viz)

# val/test `stations/{unique,hours}` exposure counters (wiki/metrics.md) are cheap to
# compute but describe a FIXED val/test set — re-emitting them at every checkpoint's
# val pass would just repeat the same numbers. Latched once per process (this module
# is shared by the inline trainer path and the standalone validator, so either way
# there's exactly one emission per split per process).
_stn_exposure_done: set[str] = set()


def _stations_emit_gate(station_subset: Any, exposure_key: str) -> bool:
    """Whether THIS pass should compute+emit `val/stations/{unique,hours}`: never
    without a station task, and never a second time for the same split this process
    (the `_stn_exposure_done` latch — set by the caller only once the keys actually
    land in the payload, so a `sample: false` / `smp_cap==0` pass never burns it)."""
    return station_subset is not None and exposure_key not in _stn_exposure_done


def _pool_rank_histograms(local: dict[str, list[float]], distribute: bool) -> dict[str, list[float]]:
    """Pool raw rank contributions across validation ranks (all ranks call)."""
    shards: list[dict[str, list[float]]] = [local]
    if distribute:
        shards = [{} for _ in range(dist.get_world_size())]
        dist.all_gather_object(shards, local)
    return merge_rank_histogram_counts(shards)


def _rank_histogram_figures(rank_hist: dict[str, list[float]], *, rescore: bool = False) -> list[tuple[str, Any]]:
    """Render separate all-case and non-calm wind rank histograms when nonempty."""
    if not rank_hist or not any(sum(values) > 0 for values in rank_hist.values()):
        return []
    figures = []
    for non_calm in (False, True):
        selected = {
            k.removeprefix("non_calm/"): v for k, v in rank_hist.items() if k.startswith("non_calm/") == non_calm
        }
        if selected and any(sum(v) > 0 for v in selected.values()):
            prefix = "val_non_calm/ens" if non_calm else "val_ens"
            figures.append((f"{prefix}/rank_histogram", render_rank_histogram(selected, tick_step=8 if rescore else 1)))
    return figures


def write_station_export_draws(fixed: Any, out_dir: Path, cfg: DictConfig) -> None:
    """``val.station_export_dir``: the fixed eval set's draws (index, anchor station, init, lead and scored valid time
    of the reference frame, keep flag) as ``<out_dir>/draws.npz``, so the per-station export rows (keyed by ``idx``)
    can be grouped by time / weather event offline. No-op for a loader without index-addressed traces."""
    traces = getattr(fixed, "traces", None)
    if not traces:
        return
    import numpy as np

    from vernier.data.forecast_window import reference_frame

    ref = OmegaConf.select(cfg, "forecast_corrector.ref_frame")
    n = len(traces)
    keep = list(fixed.keep) if getattr(fixed, "keep", None) is not None else [True] * n
    valid = np.empty(n, "datetime64[ns]")
    init = np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    lead = np.full(n, -1, np.int32)
    for i, tr in enumerate(traces):
        r = reference_frame(ref if ref is not None else "last", len(tr["ts_window"]))
        valid[i] = np.datetime64(tr["ts_window"][r], "ns")
        if tr.get("init_time") is not None:
            init[i] = np.datetime64(tr["init_time"], "ns")
            lead[i] = int(tr.get("lead_hour", -1)) + int(r)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "draws.npz",
        idx=np.arange(n, dtype=np.int32),
        keep=np.asarray(keep, bool),
        anchor=np.asarray([str(tr.get("station_id", "")) for tr in traces]),
        valid_ns=valid.astype(np.int64),
        init_ns=init.astype(np.int64),
        lead_h=lead,
    )
    print(f"[station_export] wrote {n} draws -> {out_dir / 'draws.npz'}", flush=True)


def _sample_validation(
    raw_model,
    eval_loader,
    ema: EMA | None,  # None = raw weights (ema_weights accepts it; the ConvCNP adapter has no EMA)
    cfg: DictConfig,
    device: torch.device,
    *,
    rank: int,
    world_size: int,
    distribute_val: bool,
    lpips_fn,
    val_var_names,
    normals_spec,
    sims_spec,
    wandb_run,
    an_baseline_key: str | None = None,
    mean_spec: dict | None = None,
    mu_spec: dict | None = None,
    prior_spec: dict | None = None,
    ph_spec: dict | None = None,
    loss_mult: dict | None = None,
    chan_w: dict | None = None,
    before_pool: Callable[[], None] | None = None,
    psd_out: Path | None = None,  # val.mean_psd: where rank 0 writes the set-mean PSD (.npz); None = not saved
    prediction_provider=None,  # offline eval / Searchlight: fields come from outside (see eval_sample_metrics)
    accumulator_sink=None,  # offline eval: a list that receives the raw per-rank accumulators
    score_members: tuple[int, ...] | None = None,  # offline eval: nested k-member prefixes -> k<K>/<metric>
) -> tuple[dict[str, float], list[tuple[str, Any]]]:
    """Euler-sample + metrics (+ rank-0 sample-image viz) on the EMA weights for
    the fixed val set, then pool across ranks. Returns ``(payload, figs)``. Mirrors
    the (now-removed) in-loop sampled-metrics block exactly. ``before_pool`` runs
    right before the first cross-rank collective (vernier.external_eval.run_variants
    orders concurrent passes' collectives with it)."""
    from vernier.phys_head import hrrr_cond_tag

    val_cfg = cfg.get("val", {})
    val_seed = int(val_cfg.get("seed", 1234))
    regression = single_forward(cfg)  # regress_predict (one forward per member) vs euler_sample
    from vernier.twae import twae_from_cfg

    twae_thresholds = twae_from_cfg(cfg, regression=not distributional(cfg))
    # val/test `stations/{unique,hours}` exposure (wiki/metrics.md): compute once per
    # SPLIT per PROCESS (a fixed val/test set repeats the same numbers every pass —
    # see the module-level `_stn_exposure_done` latch above). `station_subset` mirrors the train loop's own lookup (vernier.train's main loop, same getattr chain).
    _exposure_key = "test" if str(cfg.get("eval_split", "val")) == "test" else "val"
    _builder = getattr(getattr(eval_loader, "dataset", None), "builder", None)
    # the release eval set's identity station map: counts the distinct raw station ids a pass scores
    station_subset = getattr(getattr(eval_loader, "dataset", None), "station_exposure", None)
    emit_stations = _stations_emit_gate(station_subset, _exposure_key)
    # Lead-stratified metrics (forecast conditioner): enabled by val.lead_time (auto-noop
    # when batches carry no lead_hour>0).
    lt_cfg = val_cfg.get("lead_time", None)
    lead_time = lt_cfg is None or bool(lt_cfg.get("enabled", True))
    # Wind-speed-stratified metrics (val_wind/*): auto-noop when the target carries
    # neither a wind_speed channel nor a u10/v10 pair.
    # OFF when the key is absent (a cfg.yaml saved before it existed), matching val.yaml's
    # default — re-validating an older run must not switch the per-stratum pooling on.
    wind_strat = wind_strat_spec(val_cfg)
    # Wind DIRECTION report (val_wind/dir/*, val_wind/vwd/*): on by default (cheap), gated on
    # the observed speed (`val.wind_dir.min_speed`; absent -> 1.6 m/s, the paper's direction cohort).
    from vernier.dir_crps import DIR_MIN_OBS_SPEED

    wd_cfg = val_cfg.get("wind_dir", None)
    wind_dir = None
    if wd_cfg is None or bool(wd_cfg.get("enabled", True)):
        _wdd = OmegaConf.to_container(wd_cfg, resolve=True) if wd_cfg is not None else {}
        wdd: dict = _wdd if isinstance(_wdd, dict) else {}
        wind_dir = {"enabled": True, "min_speed": float(wdd.get("min_speed", DIR_MIN_OBS_SPEED))}
    # Thermo (t2m / td) stratified metrics (val_thermo/*): same switches as wind_strat.
    ts_cfg = val_cfg.get("thermo_strat", None)
    thermo_strat = None
    if ts_cfg is not None and bool(ts_cfg.get("enabled", False)):
        _tsd = OmegaConf.to_container(ts_cfg, resolve=True) if ts_cfg is not None else {}
        tsd: dict = _tsd if isinstance(_tsd, dict) else {}
        thermo_strat = {
            "enabled": True,
            "axes": tuple(tsd["axes"] if "axes" in tsd else ("bg", "obs")),
            "min_count": float(tsd.get("min_count", 0.0)),
        }
    # Terrain (elevation-anomaly) stratified metrics (val_terrain/dh/*): OFF unless
    # `val.terrain_strat.enabled=true`; auto-noop without a terrain child (build_terrain_strat).
    tr_cfg = val_cfg.get("terrain_strat", None)
    terrain_strat = None
    if tr_cfg is not None and bool(tr_cfg.get("enabled", False)):
        terrain_strat = build_terrain_strat(cfg, float(tr_cfg.get("min_count", 0.0)))
    # Land-cover (NLCD) stratified metrics (val_landcover/{cell,nbhd}/*): OFF unless
    # `val.landcover_strat.enabled=true` (the eval-only `nlcd` child is added by ensure_landcover_child).
    lc_cfg = val_cfg.get("landcover_strat", None)
    landcover_strat = None
    if lc_cfg is not None and bool(lc_cfg.get("enabled", False)):
        landcover_strat = build_landcover_strat(
            cfg, float(lc_cfg.get("min_count", 0.0)), radius_px=int(lc_cfg.get("radius_px", 5))
        )
    # Distance-to-train stratified metrics (val_trainprox/{dist,reach}/*): OFF unless
    # `val.trainprox_strat.enabled=true`. Spatial splits only; None on synthetic paths.
    tp_cfg = val_cfg.get("trainprox_strat", None)
    trainprox_strat = None
    if tp_cfg is not None and bool(tp_cfg.get("enabled", False)):
        trainprox_strat = build_trainprox_strat(cfg, float(tp_cfg.get("min_count", 0.0)))
        if trainprox_strat is not None and is_main(rank):
            print(
                f"[validate] trainprox strata over {trainprox_strat['n_eval']} {cfg.get('eval_split', 'val')} stations"
            )
    # Prior-only scoring (`val.score_prior=full|lowpass`): the physics prior replaces the model's
    # prediction everywhere (see eval_sample_metrics). A rescore-only diagnostic.
    score_prior = val_cfg.get("score_prior") or None
    if score_prior not in (None, "full", "lowpass"):
        raise ValueError(f"val.score_prior={score_prior!r}: expected full or lowpass")
    # Blob diagnostics (`val.diag={out: <path.pt>, batches: N, impulse: true, internals: false}`):
    # dump the raw correction + prior for the first N val batches (and the decoder's one-token
    # impulse response) to `out`; pair with val.crop_offset_px for translation tests.
    # `internals: true` also dumps the covariate decoder's terms (C, A·φ, G, φ, ...) per batch.
    # A rescore-only diagnostic.
    diag_cfg = val_cfg.get("diag", None)
    if diag_cfg and not diag_cfg.get("out"):
        raise ValueError("val.diag needs val.diag.out (the dump path)")
    diag = (
        {
            "batches": int(diag_cfg.get("batches", 8)),
            "impulse": bool(diag_cfg.get("impulse", True)),
            "internals": bool(diag_cfg.get("internals", False)),
        }
        if diag_cfg
        else None
    )
    fixed = resolve_regions(cfg)["train"] is not None
    smp_cap = None
    if not fixed:
        sb = int(val_cfg.get("sample_batches", 4))
        smp_cap = _split_batches(sb, rank, world_size) if distribute_val else sb
    # Structure-function bands (variogram diagnostic); None -> feature off.
    struct_bands_cfg = val_cfg.get("struct_bands", None)
    struct_bands: list[tuple[float, float]] | None = None
    if struct_bands_cfg:
        struct_bands = [(float(b[0]), float(b[1])) for b in struct_bands_cfg]
    struct_res_m = float(val_cfg.get("struct_res_m", 0.0))
    if struct_res_m <= 0:
        struct_res_m = 100.0
        for _ds_name, ds_cfg in cfg.dataset.datasets.items():
            if bool(ds_cfg.get("target", False)):
                struct_res_m = float(ds_cfg.get("grid_res_m", 100.0))
                break
    if val_cfg.get("station_export_dir") and rank == 0:
        write_station_export_draws(eval_loader.dataset, Path(str(val_cfg.station_export_dir)), cfg)
    sample_acc: dict[str, Any] = {}
    figs: list[tuple[str, Any]] = []
    if val_cfg.get("sample", True) and (smp_cap is None or smp_cap > 0):
        with ema_weights(raw_model, ema if val_cfg.get("use_ema", True) else None):
            sample_acc = eval_sample_metrics(
                raw_model,
                eval_loader,
                device,
                ref_frame=OmegaConf.select(cfg, "forecast_corrector.ref_frame"),
                twcrps_thresholds=twcrps_thresholds_from_cfg(cfg),
                station_export=(
                    {
                        "dir": str(val_cfg.station_export_dir),
                        "rank": rank,
                        "members": bool(val_cfg.get("station_export_members", True)),
                    }
                    if val_cfg.get("station_export_dir")
                    else None
                ),
                nfe=val_cfg.get("nfe", 100),
                max_batches=smp_cap,
                var_names=val_var_names,
                lpips_fn=lpips_fn,
                image_metrics=val_cfg.get("image_metrics", True),
                target_mode=cfg.get("target_mode", "absolute"),
                residual_mode=cfg.get("residual_mode", "nearest"),
                residual_stats_name=cfg.get("residual_stats_name", "stations_residual"),
                target_abs_stats_name=cfg.get("target_abs_stats_name", "stations"),
                bg_stream=cfg.get("residual_bg_stream", "hrrr"),
                bg_stats_name=cfg.get("bg_stats_name", "hrrr_an"),
                de_residualize=val_cfg.get("de_residualize", True),
                denormalize=val_cfg.get("denormalize", False),
                val_seed=val_seed,
                crps_members=int(val_cfg.get("crps_members", 0)),
                member_batch=int(val_cfg.get("member_batch", 0)),
                score_members=score_members,
                prediction_provider=prediction_provider,
                normals_spec=normals_spec,
                sims_spec=sims_spec,
                prior_spec=prior_spec,
                ph_spec=ph_spec,
                ms_ssim_levels=(int(val_cfg["ms_ssim_levels"]) if val_cfg.get("ms_ssim_levels") is not None else None),
                regression=regression,
                twae_thresholds=twae_thresholds,
                lead_time=lead_time,
                an_baseline_key=an_baseline_key,
                struct_bands=struct_bands,
                struct_res_m=struct_res_m,
                mean_spec=mean_spec,
                mu_spec=mu_spec,
                station_subset=(station_subset if emit_stations else None),
                loss_mult=loss_mult,
                chan_w=chan_w,
                # FM is distributional even though its flow-matching objective is
                # L2. Only deterministic L1/L2 regressors are excluded; K>=2 and
                # valid station cases are required inside eval_sample_metrics.
                energy_cfg=cfg if (distributional(cfg) or int(val_cfg.get("external_members", 0) or 0) >= 2) else None,
                wind_strat=wind_strat,
                thermo_strat=thermo_strat,
                terrain_strat=terrain_strat,
                landcover_strat=landcover_strat,
                trainprox_strat=trainprox_strat,
                exact_bg=bool(val_cfg.get("exact_bg", False)) or bool(cfg.get("hrrr_registered", False)),
                prior_exact_bg=bool(cfg.get("hrrr_registered", False)),
                band_skill=bool(val_cfg.get("band_skill", False)),
                coarsen_m=float(val_cfg.get("coarsen_m", 0.0) or 0.0),
                struct_strata=bool(val_cfg.get("struct_strata", False)),
                struct_members=bool(val_cfg.get("struct_members", False)),
                energy_phys=bool(val_cfg.get("energy_phys", False)),
                imprint=bool(val_cfg.get("imprint2", True)),
                progress=(
                    {
                        "dir": str(val_cfg.progress_dir),
                        "every": int(val_cfg.get("progress_every", 20) or 20),
                        "rank": rank,
                        "key": f"{val_cfg.get('rescore_tag')}|n{val_cfg.get('n_samples')}"
                        f"|k{val_cfg.get('crps_members', 0)}|world{world_size if distribute_val else 1}",
                    }
                    if val_cfg.get("progress_dir")
                    else None
                ),
                spec_diag=bool(val_cfg.get("spec_diag", False)),
                mean_psd=(
                    {
                        "cond_tag": hrrr_cond_tag(cfg),
                        "bg_res_m": float(
                            OmegaConf.select(
                                cfg,
                                f"dataset.datasets.{cfg.get('residual_bg_stream', 'hrrr')}.grid_res_m",
                                default=3000.0,
                            )
                        ),
                    }
                    if val_cfg.get("mean_psd", False)
                    else None
                ),
                wind_dir=wind_dir,
                score_prior=score_prior,
                diag=diag,
            )
            if diag is not None and is_main(rank):
                dpath = Path(str(diag_cfg.get("out")))
                dpath.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "out": diag.get("out", []),
                        "impulse": diag.get("impulse_out"),
                        "crop_offset_px": list(val_cfg.get("crop_offset_px") or (0, 0)),
                        "vars": list(val_var_names or []),
                        "run_dir": str(cfg.get("run_dir", "")),
                    },
                    dpath,
                )
                n_dump = len(cast("list", diag.get("out", [])))
                print(f"[validate] diag dump -> {dpath} ({n_dump} batches)", flush=True)
            viz_n = int(val_cfg.get("viz_samples", 0))
            from vernier.data.release.reader import release_cfg

            # A materialized-release eval set (vernier/data/release) has no sampler for fresh illustrative draws: its
            # figures are the set's own first viz_n accepted draws (as val.viz_from_eval_set).
            viz_eval = bool(val_cfg.get("viz_from_eval_set", False)) or release_cfg(cfg) is not None
            if is_main(rank) and viz_n > 0 and wandb_run is not None:
                figs = render_val_samples(
                    raw_model,
                    eval_loader,
                    device,
                    n=viz_n,
                    wind_frame=cfg_wind_frame(cfg),
                    embed_label=embedding_label(cfg),
                    nfe=val_cfg.get("nfe", 100),
                    var_names=val_var_names or ["t2m", "td", "u10", "v10"],
                    viz_frames=[int(f) for f in val_cfg.get("viz_frames", [0])],
                    viz_from_eval_set=viz_eval,
                    seed=val_seed if viz_eval else 4321,
                    target_mode=cfg.get("target_mode", "absolute"),
                    residual_mode=cfg.get("residual_mode", "nearest"),
                    residual_stats_name=cfg.get("residual_stats_name", "stations_residual"),
                    target_abs_stats_name=cfg.get("target_abs_stats_name", "stations"),
                    bg_stream=cfg.get("residual_bg_stream", "hrrr"),
                    bg_stats_name=cfg.get("bg_stats_name", "hrrr_an"),
                    de_residualize=val_cfg.get("de_residualize", True),
                    station_px=int(val_cfg.get("viz_station_px", 3)),
                    rapsd=bool(val_cfg.get("rapsd", True)),
                    regression=regression,
                    mean_spec=mean_spec,
                    mu_spec=mu_spec,
                    prior_spec=prior_spec,
                    ph_spec=ph_spec,
                    ensemble_members=max(1, int(val_cfg.get("crps_members", 0) or 0)),
                )
                figs = _drop_logged_samples_meta(figs, wandb_run, str(cfg.get("eval_split", "val")))
    if accumulator_sink is not None:
        accumulator_sink.append(sample_acc)
    # Rank-histogram contributions are raw case counts, so SUM across ranks before
    # rank 0 renders the single K+1-bin reliability figure. This is a separate tiny
    # collective from scalar metrics because figures are not part of the payload.
    if before_pool is not None:
        before_pool()
    rank_hist = _pool_rank_histograms(sample_acc.get("rank_hist", {}), distribute_val)
    # Pool sums/counts across ranks (collective when distributing → all ranks call it).
    # cond_tag names the hrrr-background skill baseline: skill/fc under the forecast
    # conditioner, skill/an under conditioner=hrrr_an (the background IS the analysis).
    payload = _combine_val_metrics(
        {}, 0.0, sample_acc, 0, distribute_val, cond_tag=hrrr_cond_tag(cfg), emit_stations=emit_stations
    )
    payload.update(rank_histogram_mcb(rank_hist))  # After global pooling; independent of figure logging.
    if score_members:
        # Nested crop ensembles (offline eval): the first k members of the same draw, as k<K>/<metric>.
        for members in score_members:
            child = (
                sample_acc
                if members == int(val_cfg.get("crps_members", 0))
                else sample_acc.get("member_prefixes", {}).get(members)
            )
            if child is None:
                # Every DDP rank must enter the same metric collectives even if
                # this shard had no valid station cases for a prefix.
                child = {
                    "sums": {},
                    "counts": {},
                    "img": {},
                    "img_n": 0,
                    "rank_hist": {},
                    "meta": sample_acc.get("meta", {}),
                }
            child_hist = (
                rank_hist if child is sample_acc else _pool_rank_histograms(child.get("rank_hist", {}), distribute_val)
            )
            child_payload = _combine_val_metrics(
                {}, 0.0, child, 0, distribute_val, cond_tag=hrrr_cond_tag(cfg), emit_stations=False
            )
            child_payload.update(rank_histogram_mcb(child_hist))
            payload.update({f"k{members}/{key}": value for key, value in child_payload.items()})
    if "val/stations/unique" in payload:  # latch: never re-emit for this split again this process
        _stn_exposure_done.add(_exposure_key)
    # val.mean_psd: sum the per-rank PSD accumulators (collective: every rank calls it) and write the .npz on rank 0,
    # stamped with the sample-set identity (split / n / seed / alpha / kept_idx_hash) the overlay script checks.
    if (psd_state := sample_acc.get("psd")) is not None:
        from vernier import mean_psd as _mpsd

        psd_states: list = [psd_state]
        if distribute_val:
            gathered_psd: list = [None] * world_size
            dist.all_gather_object(gathered_psd, psd_state)
            psd_states = [s for s in gathered_psd if s is not None]
        if is_main(rank):
            if psd_out is None:
                print("[validate] val.mean_psd is on but this pass has no output path: PSD not saved", flush=True)
            else:
                psd_meta = {
                    "split": str(cfg.get("eval_split", "val")),
                    "n_samples": int(val_cfg.get("n_samples", 0) or 0),
                    "seed": val_seed,
                    "sampler_alpha": val_cfg.get("sampler_alpha"),
                    "min_scored_lead": int(val_cfg.get("min_scored_lead", 0) or 0),
                    "n_kept": payload.get("val/n_kept"),
                    "kept_idx_hash": payload.get("val/kept_idx_hash"),
                    "run_name": cfg.get("run_name"),
                    "rescore": val_cfg.get("rescore"),
                    "rescore_tag": val_cfg.get("rescore_tag"),
                    "cond_tag": hrrr_cond_tag(cfg),
                    "wind_frame": cfg_wind_frame(cfg),
                    "vars": list(val_var_names or []),
                }
                _mpsd.save(psd_out, _mpsd.merge(psd_states), psd_meta)
                print(f"[validate] mean PSD -> {psd_out} (curves: {sorted(psd_states[0]['n'])})", flush=True)
    # Structure-function curves (S(d) + corr(d) vs band) from the pooled payload.
    if struct_bands and is_main(rank) and wandb_run is not None:
        figs += render_structure_curves(payload, struct_bands)
    if is_main(rank) and wandb_run is not None:
        figs += _rank_histogram_figures(rank_hist, rescore=bool(val_cfg.get("rescore")))
    return payload, figs


# ---------------------------------------------------------------------------
# Test pass (one-shot, after all val passes)


def _effective_test_cfg(cfg: DictConfig) -> DictConfig:
    """Config for the one-shot TEST pass: a cfg clone whose ``val`` block carries
    the ``cfg.test`` knobs (each defaults to its ``val.*`` twin via interpolation;
    legacy cfg.yamls without a ``test`` node fall back to val wholesale) and whose
    ``eval_split`` is ``test`` — so the untouched val machinery
    (:func:`build_eval_loader`, :func:`_sample_validation`) runs the test split.
    ``cfg.test`` is resolved against the ORIGINAL root first: assigning its raw
    ``${val.*}`` nodes into ``val`` itself would be self-referential."""
    test_node = cfg.get("test")
    test = cast(dict, OmegaConf.to_container(test_node, resolve=True)) if test_node is not None else {}
    test.pop("enabled", None)  # the pass gate, not a val knob — val has no struct slot for it
    return OmegaConf.merge(cfg, {"val": test, "eval_split": "test"})  # type: ignore[return-value]


def _as_test_key(k: str) -> str:
    """Metric/figure key rewrite for the test pass: ``val/mse`` -> ``test/mse``
    (and ``val_sims/…`` -> ``test_sims/…``, ``val_lead_time/…`` -> ``test_lead_time/…``,
    ``val_ens/…`` -> ``test_ens/…``, ``val_ens_mean/…`` -> ``test_ens_mean/…``, ``val_ens_member/…`` -> ``test_ens_member/…``,
    ``val_ens_lead_time/…`` -> ``test_ens_lead_time/…``, ``val_hrrr/…`` -> ``test_hrrr/…``,
    ``val_lowpass/…`` -> ``test_lowpass/…``, ``val_wind/…``/``val_thermo/…``/
    ``val_terrain/…`` -> ``test_wind/…``/``test_thermo/…``/``test_terrain/…``,
    ``val_mean/…``/``val_fm/…`` -> ``test_mean/…``/``test_fm/…``)."""
    if k.startswith("diag/"):  # e.g. diag/an_missing_frac
        return "test_" + k
    return (
        k.replace("val_non_calm/", "test_non_calm/", 1)
        .replace("val_band_strata/", "test_band_strata/", 1)
        .replace("val_struct_strata/", "test_struct_strata/", 1)
        .replace("val_specdiag/", "test_specdiag/", 1)
        .replace("val_band/", "test_band/", 1)
        .replace("val_ens_lead_time/", "test_ens_lead_time/", 1)
        .replace("val_ens_mean/", "test_ens_mean/", 1)
        .replace("val_ens_member/", "test_ens_member/", 1)
        .replace("val_lead_time/", "test_lead_time/", 1)
        .replace("val_ens/", "test_ens/", 1)
        .replace("val_wind/", "test_wind/", 1)
        .replace("val_thermo/", "test_thermo/", 1)
        .replace("val_terrain/", "test_terrain/", 1)
        .replace("val_landcover/", "test_landcover/", 1)
        .replace("val_trainprox/", "test_trainprox/", 1)
        .replace("val_lowpass/", "test_lowpass/", 1)
        .replace("val_hrrr/", "test_hrrr/", 1)
        .replace("val_sims/", "test_sims/", 1)
        .replace("val_mean/", "test_mean/", 1)
        .replace("val_fm/", "test_fm/", 1)
        .replace("val/", "test/", 1)
    )


_samples_meta_done: set[str] = set()  # '<W&B run id>:<split>' whose samples_meta table this process has emitted


def _drop_logged_samples_meta(figs: list[tuple[str, Any]], wandb_run, split: str = "val") -> list[tuple[str, Any]]:
    """Keep the ``val/samples_meta`` table only the FIRST time it is logged to a run (per split: the test pass renames
    it ``test/samples_meta``): the viz draw is fixed, so every val pass — and every resume, whose restored run summary
    already holds the key — would repeat it."""
    key = "val/samples_meta"  # render_val_samples' key; the test pass rewrites it afterwards (_as_test_key)
    if not any(k == key for k, _ in figs):
        return figs
    latch = f"{getattr(wandb_run, 'id', '') or ''}:{split}"
    try:
        seen = latch in _samples_meta_done or f"{split}/samples_meta" in wandb_run.summary.keys()
    except Exception:
        seen = latch in _samples_meta_done
    _samples_meta_done.add(latch)
    return [(k, f) for k, f in figs if k != key] if seen else figs


def _log_validation(wandb_run, cfg: DictConfig, payload: dict[str, Any], step: int) -> None:
    """A resumed rescore may replay finalization after W&B committed its row.

    Keep the checkpoint step explicit while using W&B's next writable step for
    the replay, so a preemption during upload cannot silently drop the media.
    Ordinary validator history retains its existing step convention.
    """
    log_step = step
    if OmegaConf.select(cfg, "val.rescore"):
        log_step = max(step, int(wandb_run.step))
        payload = {**payload, "rescore/checkpoint_step": step}
    wandb_run.log(validation_log_payload(cfg, payload), step=log_step)


def _wandb_media(fig, *, caption: str | None = None):
    """Wrap a figure for wandb.log: plotly figures (the lead×hour surfaces) as
    interactive ``wandb.Plotly``, everything else (matplotlib) as ``wandb.Image``."""
    import wandb

    if fig.__class__.__module__.split(".")[0] == "wandb":
        return fig  # already a W&B object (the val/samples_meta table)
    return (
        wandb.Plotly(fig) if fig.__class__.__module__.split(".")[0] == "plotly" else wandb.Image(fig, caption=caption)
    )


def _wandb_media_payload(figs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Group repeated figure keys into W&B's list-valued media representation.

    FM and FGN emit the mean followed by one figure per member under the same sample/frame
    key. W&B interprets the list position as Example Index while retaining its
    ordinary step slider. Unique-key figures keep their existing scalar-media shape.
    """
    grouped: dict[str, list[Any]] = {}
    for key, fig in figs:
        grouped.setdefault(key, []).append(fig)
    payload: dict[str, Any] = {}
    for key, group in grouped.items():
        if len(group) == 1:
            payload[key] = _wandb_media(group[0])
        else:
            payload[key] = [
                _wandb_media(
                    fig,
                    caption=getattr(fig, "_wwm_ensemble_caption", f"ensemble member {idx + 1}/{len(group)}"),
                )
                for idx, fig in enumerate(group)
            ]
    return payload


def _close_mpl_figs(figs) -> None:
    """Close the matplotlib figures in a ``[(key, fig)]`` list (plotly figs need no close)."""
    import matplotlib.pyplot as plt

    for _, fig in figs:
        if fig.__class__.__module__.split(".")[0] == "matplotlib":
            plt.close(fig)


_WN_ZARR_DEFAULT = "/weka/dfive-default/weather/processed/gridded/windninja_conus.zarr"


def _lead_history_rows(run_dir: Path, payload: dict, step: int) -> list[dict]:
    """Rows for :func:`lead_step_surfaces`: every prior pass from the append-only
    ``val_stats.jsonl`` (resume-proof — earlier validator jobs' passes included) plus the
    CURRENT pass (written to the jsonl only after logging), flattened jsonl-style."""
    rows: list[dict] = []
    fp = run_dir / "val_stats.jsonl"
    if fp.exists():
        for line in fp.read_text().splitlines():
            with contextlib.suppress(Exception):
                rows.append(json.loads(line))
    rows.append({"step": int(step), **{k.replace("/", "_"): v for k, v in payload.items()}})
    return rows


def wind_strat_spec(val_cfg) -> dict | None:
    """The wind-speed strata spec the scorer gets (val_wind/*): OFF when ``val.wind_strat`` is absent (a cfg.yaml saved
    before it existed), matching val.yaml's default, so re-validating an older run never switches the per-stratum
    pooling on. Carries ``ens_mean_beaufort`` (the rescore-only ensemble-mean / deterministic-forecast Beaufort
    buckets that train_job turns on): 26422e51 built this dict without it, so no validator rescore wrote them."""
    ws_cfg = val_cfg.get("wind_strat", None)
    if ws_cfg is None or not bool(ws_cfg.get("enabled", False)):
        return None
    _wsd = OmegaConf.to_container(ws_cfg, resolve=True)
    wsd: dict = _wsd if isinstance(_wsd, dict) else {}
    return {
        "enabled": True,
        # `in`, not `or`: an explicit empty list means NO axes, and `[] or default`
        # would silently hand back both — the opposite of what was asked for.
        "axes": tuple(wsd["axes"] if "axes" in wsd else ("bg", "obs")),
        "min_count": float(wsd.get("min_count", 0.0)),
        "ens_mean_beaufort": bool(wsd.get("ens_mean_beaufort", False)),
    }


def rescore_ensemble_paths(run_dir: Path, cfg: DictConfig, model, *, external: bool = False) -> list[Path]:
    """``val.rescore_ensemble``: the C>1 checkpoints, in member-block order, of a multi-checkpoint FGN ensemble
    rescore (see :class:`vernier.models.checkpoint_ensemble.CheckpointEnsemble`), or ``[]`` for the ordinary
    single-checkpoint path (key unset, or one entry). Entries resolve like ``val.rescore`` (``run_dir / entry``:
    a bare name in this run dir, an absolute path anywhere); a comma-separated string is accepted too.

    ``val.rescore`` is the first checkpoint: filled in when unset (it labels the W&B step and rescore json),
    else it must name the same file. Rejected up front, on every rank: an external forecast, a model with no
    member ensemble to split (deterministic FGN, plain regressors, ConvCNP, FM — FM members are x0 draws on the
    batch axis; rescore those checkpoints one by one), and ``val.crps_members`` K < 2 or K % C != 0."""
    raw = OmegaConf.select(cfg, "val.rescore_ensemble")
    if raw is None:
        return []
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    entries = [str(e).strip() for e in items if str(e).strip()]
    if not entries:
        return []
    if external:
        raise ValueError("val.rescore_ensemble scores checkpoints; it cannot combine with val.external")
    rescore = str(OmegaConf.select(cfg, "val.rescore") or "")
    if not rescore:
        OmegaConf.update(cfg, "val.rescore", entries[0], force_add=True)
    elif (run_dir / rescore).resolve() != (run_dir / entries[0]).resolve():
        raise ValueError(
            f"val.rescore={rescore!r} must name the first val.rescore_ensemble checkpoint ({entries[0]!r}): "
            "it generates member block 0 and labels the rescore (or leave val.rescore unset)"
        )
    if len(entries) == 1:
        return []
    paths = [run_dir / e for e in entries]
    if missing := [str(p) for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"val.rescore_ensemble: no such checkpoint(s): {missing}")
    C = len(paths)
    if str(cfg.get("objective", "fm")) != "regression" or not model_ensemble_enabled(model):
        raise ValueError(
            f"val.rescore_ensemble with {C} checkpoints needs an FGN ensemble (FGNEarthDiT, objective=regression, "
            f"fgn.deterministic=false): the checkpoints split its members. {type(model).__name__} with "
            f"objective={cfg.get('objective', 'fm')} has no member ensemble to split; rescore the checkpoints one "
            "by one (val.rescore) and average offline instead."
        )
    K = int(OmegaConf.select(cfg, "val.crps_members", default=0) or 0)
    if K < 2:
        raise ValueError(
            f"val.rescore_ensemble with {C} checkpoints needs val.crps_members >= 2 (a multiple of {C}), got {K}"
        )
    member_block_size(K, C)
    return paths


# Saved-config keys that may differ between the runs of a val.rescore_ensemble without changing the member
# generator's architecture or inputs: run identity, logging, optimisation, and the eval settings this rescore sets.
_ENSEMBLE_CFG_FREE = (
    "run_name",
    "out_dir",
    "load_dir",
    "logger",
    "wandb",
    "description",
    "trainer",
    "optim",
    "seed",
    "val",
    "test",
    "ema",
    "schedule_start_step",
    "max_steps",
)


def _flat_cfg(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            out.update(_flat_cfg(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: node}


def keep_draws_in_roi(fixed, roi_files: list[str], halo_m: float | None = None, roi_crs: str = "EPSG:4326") -> int:
    """``val.keep_roi``: score only the draws whose whole scored tile, the square ``coord_proj ± halo_m``, lies inside the
    union of ``roi_files`` (geojson / wkt, repo-relative or absolute; ``roi_crs``), e.g. a spatial split's held-out cells,
    so every scored station is inside them. ``halo_m`` defaults to half the dataset's crop footprint (the 14.4 km tile:
    7,200 m). The other draws get keep = False (dropped like a failed fetch, merged with any existing keep, e.g.
    ``val.min_scored_lead``); ``val/n_kept`` + ``val/kept_idx_hash`` then fingerprint the subset, so two models scored
    with the same draws and ``val.keep_roi`` score the same tiles. Returns the number of draws kept."""
    raise NotImplementedError("val.keep_roi is not part of this package yet")


def ensemble_member_cfg(run_dir: Path, cfg: DictConfig, ckpt: Path) -> DictConfig | None:
    """The config to BUILD the model of an extra ``val.rescore_ensemble`` checkpoint from: ``cfg`` with that
    checkpoint run's own ``fgn.*`` settings (e.g. a Global-AdaLN spoke ``fgn.mode=fgn`` next to a SpAdaLN reference
    ``fgn.mode=spatial, fgn.surface_source=hrrr``), or None to build it from ``cfg`` as is (no ``cfg.yaml`` beside
    the checkpoint or beside the rescored run, or no ``fgn`` difference). Each model reads its own ``fgn_mode`` in
    its forward and every member gets the same inputs, so members of different noise architectures can share one
    ensemble; the prior, data and everything else come from ``cfg``. Any other difference between the two runs'
    saved configs (outside run identity / logging / optimisation / eval keys) is an error: those checkpoints do not
    make one ensemble."""
    own, ref = ckpt.parent / "cfg.yaml", run_dir / "cfg.yaml"
    if not own.is_file() or not ref.is_file():
        return None
    a = _flat_cfg(OmegaConf.to_container(OmegaConf.load(ref), resolve=False))
    b = _flat_cfg(OmegaConf.to_container(OmegaConf.load(own), resolve=False))
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    other = [
        k
        for k in diff
        if not k.startswith("fgn.")
        and k.split(".")[0] not in _ENSEMBLE_CFG_FREE
        and not k.startswith(("init_weights", "wandb"))
    ]
    if other:
        raise ValueError(
            f"val.rescore_ensemble: {ckpt} comes from a run whose config differs from {ref} outside fgn.*: {other[:12]}"
        )
    fgn_diff = [k for k in diff if k.startswith("fgn.")]
    if not fgn_diff:
        return None
    out = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)))
    for k in fgn_diff:
        OmegaConf.update(out, k, b.get(k), force_add=True)
    return out


# ---------------------------------------------------------------------------
# Main poller


def run(run_dir: Path, cfg: DictConfig) -> None:
    apply_deterministic_fgn(cfg)
    from vernier.twae import twae_from_cfg

    if not distributional(cfg) and OmegaConf.select(cfg, "val.rescore"):
        # Persist the resolved ladder in the rescore's W&B config, including when
        # its training cfg predates val.twae. Never alter the saved training cfg.
        OmegaConf.update(cfg, "val.twae", twae_from_cfg(cfg, regression=True), merge=False)
    # val.external (e.g. wn3): score an EXTERNAL forecast with this validator instead of the run's checkpoints
    # (vernier.external_eval). Rescore-only; the model is a stand-in whose forward returns the external field.
    external = str(OmegaConf.select(cfg, "val.external") or "")
    if external:
        raise NotImplementedError("val.external: the external-baseline scorer is not part of this package yet")
    from vernier.metric_semantics import metric_semantics_config, stamp_metric_semantics

    stamp_metric_semantics(cfg)
    distributed, rank, world_size, local_rank = ddp_setup()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg.get("seed", 42)) + rank)
    from vernier.ddp import apply_determinism

    apply_determinism(cfg)
    mp.set_sharing_strategy("file_system")
    distribute_val = distributed and bool(cfg.get("val", {}).get("multi_rank", True))
    participate = is_main(rank) or distribute_val  # ranks that actually run the val pass
    max_steps = int(cfg.trainer.max_steps)
    poll_interval = float(cfg.get("val", {}).get("poll_interval_s", 30))
    state_path = run_dir / "val_state.json"

    # --- model + EMA (no compile / no DDP wrapper; metrics use the raw model and
    # combine results via all_gather_object) ---
    # Same extra modules as the trainer (train.py attaches before DDP / EMA), so a checkpoint
    # carrying lst_head.* weights loads strictly and the EMA shadows them.
    from vernier.lst_head import attach_lst_head

    def _new_model(mcfg: DictConfig | None = None) -> torch.nn.Module:
        mcfg = cfg if mcfg is None else mcfg
        built = instantiate(mcfg.model).to(device)
        attach_lst_head(mcfg, built, device)
        _cond_up = str(mcfg.get("cond_upsample_mode", mcfg.get("residual_mode", "nearest")))
        if hasattr(built, "cond_upsample_mode") and built.cond_upsample_mode != _cond_up:
            built.cond_upsample_mode = _cond_up
        return built

    model = _new_model()
    raw_model = model
    ema_decay = cfg.get("val", {}).get("ema_decay", 0.999)
    ema = EMA(raw_model, decay=ema_decay)
    if is_main(rank):
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[validate] {type(model).__name__} {n_params:.2f}M params  run_dir={run_dir}")
    # Multi-checkpoint ensemble (val.rescore_ensemble, C>1): one more model + EMA per extra checkpoint,
    # built from the SAME cfg.model before anything below edits cfg. [] = the single-checkpoint path.
    ens_paths = rescore_ensemble_paths(run_dir, cfg, raw_model, external=bool(external))
    ens_extra: list[tuple[torch.nn.Module, EMA]] = []
    ens_steps: list[int] = []  # each ensemble checkpoint's own step, filled at load
    ens_cfgs: list[DictConfig | None] = []  # each extra checkpoint's build config (None = cfg), for val.searchlight
    for _p in ens_paths[1:]:
        # a checkpoint of another noise architecture (its run's own fgn.*) is built from its own fgn settings
        ens_cfgs.append(ensemble_member_cfg(run_dir, cfg, _p))
        _m = _new_model(ens_cfgs[-1])
        ens_extra.append((_m, EMA(_m, decay=ema_decay)))

    # --- fixed, index-addressed eval loader (same as the trainer's) ---
    an_key = None  # no HRRR-analysis baseline: the analysis is not an input of training or scoring
    an_extra: tuple[str, ...] = ()
    eval_loader = None
    # Prior-only dataset children (roughness + dtemp/coastal/landcover extras). Derived by
    # the shared train.py helper so the hrrr_thermo gate can NEVER drift from build_prior_spec's
    # need_dtemp_wind — in particular it now ships hrrr_thermo for a TIER-3a stab_alpha_k-only
    # (projection=layers) config, so the validator scores the CONFIGURED prior, not a dtemp-inert one.
    _prior_extra: tuple[str, ...] = ()
    _prior_meta: tuple[str, ...] = prior_extra_meta_keys(cfg)
    if participate:
        _prior_extra = prior_extra_dataset_keys(cfg) + ensure_landcover_child(cfg)
        eval_loader = build_eval_loader(
            cfg,
            raw_model,
            device=device,
            rank=rank,
            world_size=world_size,
            distribute_val=distribute_val,
            extra_keys=tuple(an_extra) + _prior_extra,
            extra_meta_keys=_prior_meta,
        )
        if keep_roi := OmegaConf.select(cfg, "val.keep_roi"):
            keep_draws_in_roi(
                eval_loader.dataset,
                [str(keep_roi)] if isinstance(keep_roi, str) else [str(f) for f in keep_roi],
                OmegaConf.select(cfg, "val.keep_roi_halo_m"),
            )
        if external:
            from vernier.external_eval import attach_external

            _ext_pred, eval_loader = attach_external(cfg, raw_model, eval_loader)
        elif tileset_dir := OmegaConf.select(cfg, "val.tileset_dir"):
            # a checkpoint scored on a materialized tile set (e.g. the UW WRF set): its draws must be those tiles
            from vernier.external_eval import check_tileset

            check_tileset(eval_loader.dataset, str(tileset_dir), cfg.forecast_corrector.ref_frame)

    # --- metric helpers + shared specs ---
    val_cfg = cfg.get("val", {})
    val_var_names = list(val_cfg.get("var_names")) if val_cfg.get("var_names") else None
    # LPIPS removed from the eval metric set (2026-07-22 cleanup) — never consulted
    # now that the primary-target image metrics are gone and sims keeps ms_ssim only.
    lpips_fn = None
    lw, noise, stream_vars, _loss_mult, _chan_w = build_loss_weighting(cfg, raw_model, device, verbose=is_main(rank))
    normals_spec = build_normals_spec(cfg, raw_model, lw, stream_vars, noise, device, verbose=is_main(rank))
    sims_spec = build_sims_spec(cfg, raw_model, lw, stream_vars, noise, device, verbose=is_main(rank))
    prior_spec = build_prior_spec(cfg, raw_model, stream_vars, noise, device, verbose=is_main(rank))
    # deterministic wind physics head — the SAME spec (and therefore the same
    # predictor) the trainer built, rebuilt here from the saved cfg.
    ph_spec = build_phys_head_spec(cfg, prior_spec, raw_model, verbose=is_main(rank))
    mean_spec = build_mean_spec(cfg, raw_model, stream_vars, verbose=is_main(rank))
    # mean_residual, frozen-μ flavor: cfg carries mu_ckpt (mutually exclusive with
    # joint_mean — validated in load_cfg); None otherwise.
    from vernier.mean_residual import build_mu_spec

    mu_spec = build_mu_spec(cfg, raw_model, device, verbose=is_main(rank)) if participate else None
    if external:  # the stand-in is the whole prediction: no prior / physics head / mean heads around it
        prior_spec = ph_spec = mean_spec = mu_spec = None
        normals_spec = sims_spec = None
    # val.searchlight (vernier.inference.searchlight_tiles): every kept draw is inferred as the CENTRE of a larger
    # Searchlight domain and its centre crop is scored by the unchanged pass below (a prediction_provider).
    searchlight = None
    if bool(OmegaConf.select(cfg, "val.searchlight.enabled", default=False)):
        raise NotImplementedError("val.searchlight: Searchlight inference is not part of this package yet")
    if False:  # the Searchlight rescore mode, re-enabled with vernier.inference
        if not OmegaConf.select(cfg, "val.rescore") or external:
            raise ValueError(
                "val.searchlight is a checkpoint rescore mode (val.rescore=<ckpt> [+ val.rescore_ensemble], no external)"
            )
        if int(cfg.val.get("viz_samples", 0) or 0) > 0:
            if is_main(rank):
                print("[validate] val.searchlight: viz samples render the native tile prediction; val.viz_samples -> 0")
            OmegaConf.update(cfg, "val.viz_samples", 0)
        if participate:
            from vernier.inference.searchlight_tiles import TileSearchlight

            searchlight = TileSearchlight(
                cfg,
                raw_model,
                ph_spec,
                device,
                extra_keys=tuple(an_extra) + _prior_extra,
                extra_meta_keys=_prior_meta,
                verbose=is_main(rank),
            )
            assert eval_loader is not None
            searchlight.attach(eval_loader.dataset)

    # --- ONE-SHOT RESCORE (2026-09-24): `val.rescore=<ckpt>` (a file name in run_dir, e.g.
    # final.pt / best.pt / ckpt_0003000.pt) scores that ONE checkpoint with the CURRENT
    # metric set + CLI overrides (e.g. the stratified ladders) and exits. It is a READ-ONLY
    # visitor of a finished run: it never reads/writes val_state.json, never touches
    # best.pt, never prunes, appends to val_stats_rescore.jsonl (not val_stats.jsonl) and
    # logs to a FRESH W&B run (job_type=rescore, name <run>/rescore/<val.rescore_tag>) at
    # the checkpoint's step, so the run's own validation history is untouched.
    rescore = str(val_cfg.get("rescore") or "")
    rescore_tag = str(val_cfg.get("rescore_tag") or "rescore")
    if external and not rescore:
        raise ValueError("val.external is rescore-only: pass val.rescore=<label> (e.g. external) and val.rescore_tag")
    if rescore and is_main(rank) and not external and not (run_dir / rescore).exists():
        raise FileNotFoundError(f"val.rescore={rescore!r}: no such checkpoint in {run_dir}")

    # --- resumable state (rank-0 owns it) ---
    state = (_read_state(state_path) if not rescore else {}) if is_main(rank) else {}
    validated: set[int] = set(state.get("validated_steps", [])) if is_main(rank) else set()
    selection = checkpoint_criterion(cfg)
    best_metric = selection.key
    best_score = checkpoint_best_score(state, best_metric) if is_main(rank) else float("inf")
    best_step = state.get("best_step") if is_main(rank) and math.isfinite(best_score) else None
    # Offline metric log (rank-0), the validator's counterpart to the trainer's
    # stats.jsonl. Appended (not truncated) so it survives resume; one record per
    # validated step, same key style as stats.jsonl ("val/mse" -> "val_mse").
    val_stats_fp = (
        open(run_dir / ("val_stats_rescore.jsonl" if rescore else "val_stats.jsonl"), "a") if is_main(rank) else None
    )

    # --- W&B (rank-0): separate run, same group as training, job_type=validation ---
    wandb_run = None
    log_mode = cfg.logger.get("mode", "wandb")
    if is_main(rank) and log_mode == "wandb":
        import wandb

        wid = state.get("wandb_id") if not rescore else val_cfg.get("rescore_wandb_id")
        # Isolate the validator's W&B files in their OWN dir (run_dir/val_wandb/wandb/),
        # NOT run_dir/wandb/. The trainer recovers its run id on resume by globbing
        # run_dir/wandb/run-* and taking the latest; if the validator wrote there too,
        # a resumed trainer would grab the VALIDATOR's id and log into the wrong run.
        val_wandb_dir = run_dir / ("val_wandb_rescore" if rescore else "val_wandb")
        val_wandb_dir.mkdir(parents=True, exist_ok=True)
        wandb_run = wandb.init(
            project=cfg.logger.get("project"),
            entity=cfg.logger.get("entity"),
            mode=cfg.logger.get("wandb_mode", "online"),
            dir=str(val_wandb_dir),
            id=wid,
            resume="allow" if wid else None,
            name=(
                (
                    (
                        val_cfg.get("rescore_wandb_name")
                        or f"{_wandb_run_name(cfg) or cfg.get('run_name')}/rescore/{rescore_tag}"
                    )
                    if rescore
                    else _wandb_run_name(cfg)
                )
                or None
            )
            if not wid or rescore
            else None,
            group=str(cfg.get("run_name") or cfg.get("wandb_name") or "") or None,
            job_type="rescore" if rescore else "validation",
            tags=list(
                dict.fromkeys(
                    [
                        *list(cfg.logger.get("tags") or []),
                        *filter(None, os.environ.get("WANDB_TAGS", "").split(",")),
                        *(["rescore"] if rescore else []),
                    ]
                )
            ),
            config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
        )
        wandb_run.config.update(
            {"phys_units": dict(_PHYS_UNITS), "metric_semantics": metric_semantics_config()}, allow_val_change=True
        )
        if not state.get("wandb_id") and not rescore:
            state["wandb_id"] = wandb_run.id
            _write_state(state_path, state)

    # --- poll loop ---
    # rank-0 decides the next action each cycle and broadcasts it so every rank
    # loads the same checkpoint (or waits / exits) in lockstep.
    rescore_done = False
    while True:
        decision: list[Any] = ["wait", -1, ""]
        if is_main(rank) and rescore:
            if rescore_done:
                decision = ["done", -1, ""]
            else:
                _rp = run_dir / rescore
                # val.rescore_step: the W&B step for a checkpoint whose name carries none (a
                # snapshot of ephemeral.pt); else parsed from ckpt_<step>.pt, final.pt = max_steps.
                _rs = val_cfg.get("rescore_step") or _ckpt_step(_rp, max_steps)
                decision = ["run", int(_rs if _rs is not None else max_steps), str(_rp)]
        elif is_main(rank):
            cands = _discover(run_dir, validated, max_steps, cfg)
            if cands:
                step = min(cands)  # validate EVERY checkpoint, in step order (no skipping)
                decision = ["run", step, str(cands[step])]
            elif (run_dir / "final.pt").exists() and max_steps in validated:
                # All val passes concluded. One-shot TEST pass first (when a test
                # region exists and it hasn't run yet), on best.pt (fallback final.pt
                # if val never produced a finite val/mse), then done.
                _test_on = bool((cfg.get("test") or {}).get("enabled", False))  # DEFAULT OFF — wiki/evals.md
                if not state.get("test_done") and _test_on and resolve_regions(cfg)["test"] is not None:
                    best = run_dir / "best.pt"
                    decision = ["test", max_steps, str(best if best.exists() else run_dir / "final.pt")]
                else:
                    decision = ["done", -1, ""]
            else:
                decision = ["wait", -1, ""]
        if distributed:
            dist.broadcast_object_list(decision, src=0)
        mode, step, path_str = decision[0], int(decision[1]), str(decision[2])

        if mode == "done":
            if is_main(rank):
                print(
                    f"[validate] rescore of {rescore} done; exiting."
                    if rescore
                    else f"[validate] final.pt validated (step {max_steps}); exiting."
                )
            break
        if mode == "wait":
            time.sleep(poll_interval)
            continue

        if mode == "test":
            # One pass over the TEST split with the cfg.test knobs (defaulting to
            # val's), scored on the checkpoint rank-0 picked (best.pt). Logged once
            # under test/* at step=max_steps, then marked done in val_state.json.
            cfg_test = _effective_test_cfg(cfg)
            ckpt_path = Path(path_str)
            if participate:
                # Same prior extras as the val loaders — the test pass is shift-aware under
                # prior.as_mean and compute_prior_residual needs the children in the batch.
                test_loader = build_eval_loader(
                    cfg_test,
                    raw_model,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    distribute_val=distribute_val,
                    extra_keys=tuple(an_extra) + _prior_extra,
                    extra_meta_keys=_prior_meta,
                )
                load_ckpt(ckpt_path, raw_model, ema, None, device)
                t0 = time.time()
                payload, figs = _sample_validation(
                    raw_model,
                    test_loader,
                    ema,
                    cfg_test,
                    device,
                    psd_out=run_dir / "mean_psd_test.npz",
                    rank=rank,
                    world_size=world_size,
                    distribute_val=distribute_val,
                    lpips_fn=lpips_fn,
                    val_var_names=val_var_names,
                    normals_spec=normals_spec,
                    sims_spec=sims_spec,
                    wandb_run=wandb_run,
                    an_baseline_key=an_key,
                    mean_spec=mean_spec,
                    mu_spec=mu_spec,
                    prior_spec=prior_spec,
                    ph_spec=ph_spec,
                    loss_mult=_loss_mult,
                    chan_w=_chan_w,
                )
                payload = {_as_test_key(k): v for k, v in payload.items()}
                figs = [(_as_test_key(k), f) for k, f in figs]
                if is_main(rank):
                    # Which weights were scored: the best-val step (best.pt) or max_steps (final.pt).
                    payload["test/ckpt_step"] = float(
                        best_step if ckpt_path.name == "best.pt" and best_step is not None else max_steps
                    )
                    dt = time.time() - t0
                    print(
                        f"[test pass @ {ckpt_path.name}] ({dt:.0f}s) "
                        + " ".join(f"{k}={v:.4f}" for k, v in payload.items())
                    )
                    if wandb_run is not None:
                        # Compressed lead view for the one-shot test pass: metric-vs-lead
                        # profile per (var, metric); per-bucket scalars filtered like val.
                        figs += lead_profile_lines(
                            [{"step": int(max_steps), **{k.replace("/", "_"): v for k, v in payload.items()}}],
                            split="test",
                        )
                        test_log: dict[str, Any] = {k: v for k, v in payload.items() if not is_lead_bucket_key(k)}
                        if figs:
                            test_log.update(_wandb_media_payload(figs))
                        # step=max_steps+1, NOT max_steps: a RESUMED W&B run restores its
                        # step counter to the last committed step (= max_steps once final.pt
                        # was validated), and W&B silently DROPS logs at step <= that on
                        # resume — the test-only replay (validator re-run on a finished dir)
                        # would log nothing. +1 is strictly increasing in both flows.
                        wandb_run.log(test_log, step=max_steps + 1)
                    if figs:
                        _close_mpl_figs(figs)
                    if val_stats_fp is not None:
                        rec = {"step": max_steps, **{k.replace("/", "_"): v for k, v in payload.items()}}
                        val_stats_fp.write(json.dumps(rec) + "\n")
                        val_stats_fp.flush()
                    state["test_done"] = True
                    _write_state(state_path, state)
            if distributed:
                dist.barrier()
            continue

        # mode == "run": every participating rank loads the SAME checkpoint.
        ckpt_path = Path(path_str)
        if participate:
            _loaded_step = step if external else load_ckpt(ckpt_path, raw_model, ema, None, device)[0]
            if rescore and is_main(rank):
                print(f"[validate] rescore {ckpt_path.name}: checkpoint step {_loaded_step}, logged at step {step}")
            eval_model: torch.nn.Module = raw_model
            eval_ema: EMA | None = ema
            if ens_extra:
                # val.rescore_ensemble: checkpoint c generates members [c*K/C, (c+1)*K/C) of the K-member ensemble.
                # Each loads like the primary (model strictly + its own EMA); one merged shadow lets the usual
                # ema_weights swap swap every member to its EMA weights (val.use_ema).
                ens_steps[:] = [int(_loaded_step)]
                for (_m, _e), _p in zip(ens_extra, ens_paths[1:], strict=True):
                    ens_steps.append(int(load_ckpt(_p, _m, _e, None, device)[0]))
                eval_model = CheckpointEnsemble([raw_model, *(_m for _m, _ in ens_extra)])
                if searchlight is not None:  # one Searchlight domain model per checkpoint, same member blocks
                    searchlight.set_ensemble(list(eval_model.models), [None, *ens_cfgs])
                eval_ema = EMA(torch.nn.Module(), decay=ema_decay)
                eval_ema.load_state_dict(ensemble_shadow([ema.shadow, *(_e.shadow for _, _e in ens_extra)]))
                if is_main(rank):
                    _K = int(val_cfg.get("crps_members", 0))
                    _per = member_block_size(_K, len(ens_paths))
                    for _c, (_p, _s) in enumerate(zip(ens_paths, ens_steps, strict=True)):
                        print(
                            f"[validate] ensemble block {_c}: members {_c * _per}..{(_c + 1) * _per - 1} <- {_p} (step {_s}"
                            f", fgn.mode={getattr(eval_model.models[_c], 'fgn_mode', None)})"
                        )
                    if wandb_run is not None:
                        wandb_run.config.update(
                            {"rescore_ensemble": [str(p) for p in ens_paths], "rescore_ensemble_steps": ens_steps},
                            allow_val_change=True,
                        )
            t0 = time.time()
            payload, figs = _sample_validation(
                eval_model,
                eval_loader,
                eval_ema,
                cfg,
                device,
                psd_out=run_dir / (f"mean_psd_{rescore_tag}.npz" if rescore else f"mean_psd_val_step{step}.npz"),
                rank=rank,
                world_size=world_size,
                distribute_val=distribute_val,
                lpips_fn=lpips_fn,
                val_var_names=val_var_names,
                normals_spec=normals_spec,
                sims_spec=sims_spec,
                wandb_run=wandb_run,
                an_baseline_key=an_key,
                mean_spec=mean_spec,
                mu_spec=mu_spec,
                prior_spec=prior_spec,
                ph_spec=ph_spec,
                loss_mult=_loss_mult,
                chan_w=_chan_w,
                prediction_provider=searchlight,
            )
            sl_summary = None
            if searchlight is not None:
                from vernier.inference.searchlight_tiles import merge_summaries

                sl_parts: list[Any] = [None] * world_size if distribute_val else [None]
                if distribute_val:
                    dist.all_gather_object(sl_parts, searchlight.summary())
                else:
                    sl_parts = [searchlight.summary()]
                sl_summary = merge_summaries(sl_parts)
                if is_main(rank):
                    print(f"[validate] searchlight summary: {json.dumps(sl_summary)}", flush=True)
                    if wandb_run is not None:
                        wandb_run.config.update({"searchlight": sl_summary}, allow_val_change=True)
            if is_main(rank):
                dt = time.time() - t0
                print(f"[validate step {step}] ({dt:.0f}s) " + " ".join(f"{k}={v:.4f}" for k, v in payload.items()))
                score = None if rescore else selection.improved_score(payload, best_score)
                if score is not None:
                    best_score, best_step = score, step
                    _copy_atomic(ckpt_path, run_dir / "best.pt", best_metric=best_metric, best_score=best_score)
                    record_best_score(run_dir, step, best_metric, best_score)
                    print(f"[validate step {step}] new best {best_metric}={score:.4f} -> best.pt")
                if wandb_run is not None:
                    # Lead-stratified panels, rebuilt each pass from the FULL val_stats.jsonl
                    # history + this pass (so the latest panel shows the whole evolution): the
                    # compressed 2-D by-lead lines (one panel per var×metric; skill combines
                    # fc solid / an dashed). The raw per-bucket scalars stay in the payload
                    # (console + jsonl) but are FILTERED from the wandb scalar log.
                    rows = _lead_history_rows(run_dir, payload, step)
                    figs += lead_step_lines(rows)
                    keep_lead = bool(OmegaConf.select(cfg, "val.lead_time.log_scalars", default=False))
                    log_payload: dict[str, Any] = {
                        k: v for k, v in payload.items() if keep_lead or not is_lead_bucket_key(k)
                    }
                    if figs:
                        log_payload.update(_wandb_media_payload(figs))
                    _log_validation(wandb_run, cfg, log_payload, step)
                    if figs:
                        _close_mpl_figs(figs)
                if val_stats_fp is not None:
                    rec = {"step": step, **{k.replace("/", "_"): v for k, v in payload.items()}}
                    val_stats_fp.write(json.dumps(rec) + "\n")
                    val_stats_fp.flush()
                # Record progress + prune superseded checkpoints AFTER logging, so an
                # interrupt before this point just re-validates (idempotent on the
                # fixed val set) and never strands an unvalidated checkpoint.
                if rescore and is_main(rank):
                    # the rescore's payload with its real metric keys (the jsonl above flattens "/" to "_")
                    _rj = {
                        "step": step,
                        "rescore": rescore,
                        "rescore_tag": rescore_tag,
                        "external": external or None,
                        "eval_split": str(cfg.get("eval_split", "val")),
                    }
                    if ens_extra:  # member block c <- checkpoint c (absent for the single-checkpoint rescore)
                        _rj["rescore_ensemble"] = [str(p) for p in ens_paths]
                        _rj["rescore_ensemble_steps"] = ens_steps
                        _rj["crps_members"] = int(val_cfg.get("crps_members", 0))
                    if sl_summary is not None:  # val.searchlight: the domain geometry + checks (payload keys unchanged)
                        _rj["searchlight"] = sl_summary
                    _rj["payload"] = {k: float(v) for k, v in payload.items() if isinstance(v, int | float)}
                    (run_dir / f"rescore_{rescore_tag}.json").write_text(json.dumps(_rj, indent=1))
                    if sl_summary and sl_summary.get("draws"):  # a systematic read bug must not pass as Searchlight
                        _fb = sl_summary.get("fallback_native", 0) / sl_summary["draws"]
                        _fb_max = float(OmegaConf.select(cfg, "val.searchlight.max_fallback_frac", default=0.01))
                        if _fb > _fb_max:
                            raise RuntimeError(
                                f"val.searchlight: {_fb:.1%} of draws fell back to the native prediction (> {_fb_max:.1%}); "
                                f"the json is written but it is NOT a Searchlight score (fallback_idx lists them)"
                            )
                if rescore:
                    rescore_done = True  # read-only visitor: no state, no best.pt, no pruning
                else:
                    validated.add(step)
                    state.update(
                        {
                            "validated_steps": sorted(validated),
                            "best_metric": best_metric,
                            "best_score": best_score,
                            "best_step": best_step,
                            "val_set_version": VAL_SET_VERSION,
                        }
                    )
                    _write_state(state_path, state)
                    _retain(run_dir, step, int(cfg.trainer.save_every))
        if distributed:
            dist.barrier()

    if is_main(rank):
        if val_stats_fp is not None:
            val_stats_fp.close()
        if wandb_run is not None:
            wandb_run.finish()
    ddp_cleanup(distributed)


_USAGE = (
    "vernier.validate: missing run directory.\n"
    "Usage: torchrun --standalone --nproc_per_node=N -m vernier.validate <run_dir> [overrides...]\n"
    "  <run_dir>  a training run directory containing cfg.yaml + checkpoints."
)


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-") or "=" in argv[0]:
        raise SystemExit(_USAGE)
    run_dir = Path(argv[0]).resolve()
    cfg = _load_cfg(run_dir, list(argv[1:]))
    run(run_dir, cfg)


if __name__ == "__main__":
    main()
