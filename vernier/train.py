"""DDP conditional flow-matching trainer for EarthDiT.

Plain PyTorch + DDP (no Lightning). Hydra composes the run from independent
config groups (model / data / fm / optim / trainer / logger). Flow-matching
scheduling and the velocity target come from ``torchcfm``; the loss is a plain
MSE against that target. One process per GPU under ``torchrun``.

    # Smoke (CPU/1-GPU, dummy data, no wandb; each run gets a fresh timestamped
    # dir so there's nothing to resume):
    uv run wwm-train train trainer.max_steps=20 trainer.compile=false logger.mode=disabled

    # Real California run:
    uv run wwm-train california trainer.max_steps=20000

    # Multi-GPU, single node:
    torchrun --standalone --nproc_per_node=2 -m vernier.train \
        california trainer.max_steps=20000 logger.mode=online

The first positional argument is the experiment / master-config name
(matches a YAML at ``configs/<name>.yaml``). Everything after is forwarded
as a Hydra override (``key=value``).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from vernier.checkpoint_selection import checkpoint_criterion
from vernier.data.dummy import noise_stream_names, split_batch
from vernier.data.grid_lattice import cfg_grid_registration
from vernier.data.observation_operator import random_mask_active, random_observation_mask
from vernier.data.wind_frame import cfg_wind_frame
from vernier.ddp import (
    EMA,
    LR_SCHEDULES,
    VAL_SET_VERSION,
    apply_determinism,
    ddp_cleanup,
    ddp_setup,
    find_resume_ckpt,
    is_main,
    load_ckpt,
    read_ckpt_train_state,
    read_rng_state,
    resolve_run_dir,
    restore_torch_rng,
    resume_best_score,
    save_ckpt,
    save_rng_state,
)
from vernier.derived_losses import (
    DerivedLossSpec,
    build_derived_loss_spec,
    derived_prediction_loss,
    joint_derived_prediction_inputs,
)
from vernier.fgn_mode import (
    apply_deterministic_fgn,
    ensemble_enabled,
    evaluation_dropout_context,
    model_ensemble_enabled,
    model_noise_enabled,
    noise_enabled,
    training_dropout_context,
    validation_log_payload,
)
from vernier.forecast_window import apply_frame_embedder, apply_rope_anchor
from vernier.metrics import (
    CurlDivLoss,
    GradBandLoss,
    atrous_band_gain_sums,
    atrous_bands,
    crps_fair_map,
    divergence_loss,
    edge_share_sums_by_octave,
    finalize_member_structure_metrics,
    finalize_structure_metrics,
    fineband_energy,
    imprint2_sums,
    masked_error_sums,
    masked_fair_crps_sums,
    masked_fair_energy_score_sums,
    masked_loss_sums,
    masked_mae,
    masked_mse,
    masked_mse_channel_sums,
    masked_sample_metrics,
    rank_histogram_counts,
    station_structure_member_sums,
    station_structure_sums,
    wind_speed_crps_sums,
)
from vernier.models.noise_pyramid import PyramidConfig, model_pyramid_context
from vernier.phys_head import (
    apply_phys_head,
    build_phys_head_spec,
    ensure_clean_hrrr_output,
    fine_head_params,
    hrrr_cond_tag,
    phys_head_fm_losses,
    phys_head_log,
    phys_head_losses,
    phys_head_sampler,
    phys_mean_cond,
    predict_phys_head,
)
from vernier.sample import (  # forward_noised: re-exported (defined there so vernier.phys_head can import it cycle-free)
    euler_sample,
    forward_noised,
    regress_predict,
    regression_inputs,
)
from vernier.temperature_targets import primary_scales
from vernier.wind_crps import (
    WindScoreSpec,
    build_wind_crps_spec,
    twcrps_loss_config,
    validate_wind_crps_config,
    wind_crps_prediction_sums,
)

try:
    from dotenv import load_dotenv

    load_dotenv()  # picks up .env in CWD for wandb creds, if present
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Beaker metadata helpers — update the workload description shown on the
# Beaker experiment page with a W&B link and training progress.
# Only works inside a Beaker *batch job* (not a session).
# ---------------------------------------------------------------------------
_BEAKER_UPDATE_INTERVAL = 30  # seconds between metadata refreshes
_last_beaker_update: float = 0.0
_beaker_update_disabled: bool = False


def _update_beaker_metadata(step: int, max_steps: int, wandb_url: str | None = None) -> None:
    """Best-effort update of the Beaker workload description."""
    global _last_beaker_update, _beaker_update_disabled
    if _beaker_update_disabled:
        return

    now = time.time()
    if now - _last_beaker_update < _BEAKER_UPDATE_INTERVAL:
        return
    _last_beaker_update = now

    if os.environ.get("BEAKER_WORKLOAD_ID") is None:
        _beaker_update_disabled = True
        return

    pct = step / max_steps * 100
    parts = [f"[{step}/{max_steps} steps \u2014 {pct:.1f}%]"]
    if wandb_url:
        parts.append(wandb_url)
    desc = "  ".join(parts)

    try:
        from gantry.api import update_workload_description

        update_workload_description(desc, strategy="replace")
    except Exception as e:
        err_msg = str(e)
        if "session" in err_msg:
            print("[beaker] running in a session, description updates disabled")
            _beaker_update_disabled = True
        else:
            print(f"[beaker] description update failed: {err_msg}")


# ---------------------------------------------------------------------------
# Graceful preemption — Beaker sends SIGTERM (then SIGKILL after a short grace
# period) before reclaiming a preemptible node. We flip a flag and let the loop
# checkpoint + exit cleanly at the next step boundary. This is a BEST-EFFORT
# bonus on top of the frequent ephemeral checkpoints (which are the real safety
# net, since a multi-GB save may not finish inside the grace window).
# ---------------------------------------------------------------------------
_should_stop = False


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        global _should_stop
        if not _should_stop:
            print(f"\n[signal] received {signal.Signals(signum).name}; will checkpoint and exit at next step")
        _should_stop = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(Exception):  # some envs disallow handler install
            signal.signal(sig, _handler)


def _recover_wandb_id(out_dir: Path) -> str | None:
    """Recover the W&B run id from a previous launch's ``wandb/run-*`` dir (it
    persists in the run dir across retries), so a resumed job CONTINUES the
    same W&B run instead of starting a new one."""
    run_dirs = sorted((out_dir / "wandb").glob("run-*"))
    if not run_dirs:
        return None
    m = re.match(r"run-\d{8}_\d{6}-(\w+)", run_dirs[-1].name)
    return m.group(1) if m else None


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = str(REPO_ROOT / "configs")


def _maybe_launch_val_job(cfg: DictConfig, out_dir: Path, rank: int) -> None:
    """Rank-0, best-effort: submit the standalone validation Beaker job ONCE for
    this run (``scripts/launch_validate.sh``). Idempotent via a marker file in
    ``out_dir`` (persists on the shared FS across Beaker retries/preemptions, so a
    relaunched trainer never spawns a second validator). No-op when validation is
    disabled, ``cfg.val.spawn_job`` is false, or we're not inside a Beaker batch
    job. Never raises — a failed submit must not take the trainer down."""
    if not is_main(rank) or not val_enabled(cfg):
        return
    if not bool(cfg.get("val", {}).get("spawn_job", True)):
        return
    if os.environ.get("BEAKER_WORKLOAD_ID") is None:
        return  # only auto-launch from inside a Beaker batch job
    marker = out_dir / ".val_job_launched"
    if marker.exists():
        return
    script = REPO_ROOT / "scripts" / "launch_validate.sh"
    if not script.exists():
        print(f"[val-job] {script} not found; skipping auto-launch (run it manually to validate)")
        return
    name = str(cfg.get("run_name") or cfg.get("wandb_name") or "")
    env = dict(os.environ)
    env["RUN_DIR"] = str(out_dir)
    env["VAL_GPUS"] = str(int(cfg.get("val", {}).get("job_gpus", 8)))
    if name:
        env["NAME"] = f"{name}-val"
    # gantry's --timeout defaults to 0 (submit + return immediately), so this runs
    # synchronously and yields a real exit code. Capture ALL output to a log so a
    # failed submit is diagnosable (the first failure mode was an unresolved
    # ACCOUNT -> bad secret names, which the old fire-and-forget Popen hid). Write
    # the idempotency marker ONLY on success, so a Beaker retry re-attempts a
    # failed submit. Bounded by spawn_timeout_s so a hung gantry can't stall the
    # trainer's startup indefinitely.
    log_path = out_dir / "val_job_launch.log"
    timeout_s = float(cfg.get("val", {}).get("spawn_timeout_s", 300))
    try:
        with open(log_path, "w") as logf:
            proc = subprocess.run(
                ["bash", str(script)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )
        if proc.returncode == 0:
            with contextlib.suppress(OSError):
                marker.write_text(f"submitted from workload {os.environ.get('BEAKER_WORKLOAD_ID')}\n")
            print(f"[val-job] submitted standalone validation Beaker job for {out_dir} (log: {log_path})")
        else:
            print(
                f"[val-job] submit FAILED (exit {proc.returncode}); see {log_path}. "
                f"Run scripts/launch_validate.sh manually with RUN_DIR={out_dir}"
            )
    except subprocess.TimeoutExpired:
        print(
            f"[val-job] submit timed out after {timeout_s:.0f}s; see {log_path}. "
            f"Check Beaker or run scripts/launch_validate.sh manually with RUN_DIR={out_dir}"
        )
    except Exception as e:  # pragma: no cover — best-effort
        print(f"[val-job] failed to submit validation job ({e}); run scripts/launch_validate.sh manually")


def _apply_unet_size(cfg: DictConfig) -> None:
    """``model/size=unet``: swap the composed EarthDiT model node to the SongUNetFM
    adapter, REUSING the composed ``inputs`` (streams/sizes/resolutions) and
    ``adaln_embedder`` — the master config keeps driving sources and targets. The
    preset's ``unet:`` block (configs/model/size/unet.yaml) supplies the UNet
    hyperparameters; EarthDiT-only keys (nodes, streams, outputs, PE/attention knobs)
    are dropped. Idempotent: no-op without a ``unet:`` block or when the model is
    already a SongUNetFM (e.g. the validator reloading a saved cfg.yaml)."""
    spec = cfg.get("unet")
    if not spec or str(OmegaConf.select(cfg, "model._target_", default="")).endswith("SongUNetFM"):
        return
    # keep ${...} strings unresolved — they re-resolve at instantiate against the same root
    m = cast(dict, OmegaConf.to_container(cfg.model, resolve=False))
    new = {
        "_target_": "vernier.models.unet.SongUNetFM",
        "inputs": m["inputs"],
        "output_channels": "${output_channels}",
        "adaln_embedder": m["adaln_embedder"],
        **cast(dict, OmegaConf.to_container(spec, resolve=False)),
    }
    with open_dict(cfg):
        cfg.model = new


def _apply_convcnp_size(cfg: DictConfig) -> None:
    """``model/size=convcnp``: swap the composed EarthDiT node to the ConvCNPPatch interface
    (vernier/models/convcnp.py) that the ConvCNP validation drives, REUSING the composed ``inputs``
    (hrrr = context grid, terrain + aef = descriptor) and ``adaln_embedder`` (only read for the
    metadata keys). The preset's ``convcnp:`` block supplies the hyperparameters and pins
    ``objective: convcnp_nll``. Idempotent (validator cfg.yaml reload)."""
    spec = cfg.get("convcnp")
    is_convcnp = str(OmegaConf.select(cfg, "model._target_", default="")).endswith("ConvCNPPatch")
    if str(cfg.get("objective", "fm")) == "convcnp_nll" and not (spec or is_convcnp):
        raise ValueError("objective=convcnp_nll needs model/size=convcnp")
    if not spec or is_convcnp:
        return
    spec = cast(dict, OmegaConf.to_container(spec, resolve=True))
    with open_dict(cfg):
        cfg.objective = "convcnp_nll"
        cfg.target_mode = spec.pop("target_mode", "absolute")
    for k in ("phys_head", "joint_mean", "mu_ckpt"):
        v = cfg.get(k)
        if v and (not hasattr(v, "get") or v.get("enabled", True)):
            raise ValueError(f"model/size=convcnp is incompatible with {k}")
    if OmegaConf.select(cfg, "fgn.enabled", default=False):
        raise ValueError("model/size=convcnp is incompatible with fgn")
    variables = OmegaConf.select(cfg, "dataset.datasets.stations.variables") or OmegaConf.select(
        cfg, "data.dataset.stations.variables"
    )
    if not variables:
        raise ValueError("model/size=convcnp needs the stations child's `variables` list")
    m = cast(dict, OmegaConf.to_container(cfg.model, resolve=False))
    new = {
        "_target_": "vernier.models.convcnp.ConvCNPPatch",
        "inputs": m["inputs"],
        "output_channels": "${output_channels}",
        "adaln_embedder": m["adaln_embedder"],
        "variables": list(variables),
        **spec,
    }
    with open_dict(cfg):
        cfg.model = new


def _apply_joint_mean(cfg: DictConfig) -> None:
    """``joint_mean.enabled``: post-compose surgery for the JOINT mean-corrector +
    residual-FM mode (the ``joint`` master; wiki/joint.md). On the composed cfg it
    (a) sets ``target_mode: mean_residual`` (obs ship physical/const-z; the residual
    forms in-step against the predicted mean), (b) under ``target=analysis`` clones
    the hrrr forecast child onto the ANALYSIS zarr as a ``supervise: true`` dense
    target (plain time-indexed → valid times; the build_loader supervise loop
    residualizes it against the forecast, z-scored by ``an_residual_stats_name``) —
    under ``target=stations`` NO analysis child is added (analysis stays eval-only:
    the validator's ``an_ref`` injection provides the skill baseline), (c) appends
    the ``clean: true`` mean-head output def on the hrrr stream, (d) turns on
    ``model.noise_isolation``, and (e) under ``mean_grid=fine`` sets
    ``upsample_hrrr`` so the existing geometry-clone machinery lifts the hrrr
    stream (and the mean head with it) to the target grid. Idempotent (validator
    cfg.yaml reload).

    ``joint_mean.target`` is MUTUALLY EXCLUSIVE by construction: ``analysis``
    trains the mean head densely (λ_an) and forbids λ_stn_mean; ``stations``
    trains it through the station pull only (λ_stn_mean) and forbids λ_an — the
    two supervisions are never mixed."""
    jm = cfg.get("joint_mean")
    if not jm or not jm.get("enabled", False):
        return
    if cfg.get("mu_ckpt"):
        raise ValueError(
            "joint_mean is mutually exclusive with mu_ckpt — the mean_residual target has ONE μ source: "
            "the co-trained mean head (joint_mean.enabled) OR the frozen stage-1 regressor (mu_ckpt)"
        )
    if not str(OmegaConf.select(cfg, "model._target_", default="")).endswith("EarthDiT"):
        raise ValueError("joint_mean requires an EarthDiT body (model/size=unet is incompatible)")
    if str(cfg.get("objective", "fm")) != "fm":
        raise ValueError("joint_mean requires objective=fm (the mean head IS the deterministic branch)")
    if str(OmegaConf.select(cfg, "model.conditionals_attention", default="joint")) != "joint":
        raise ValueError("joint_mean requires conditionals_attention='joint'")
    if str(OmegaConf.select(cfg, "model.attention_type", default="joint_space_time")) != "joint_space_time":
        raise ValueError("joint_mean requires attention_type='joint_space_time' (directed mask)")
    if not bool(OmegaConf.select(cfg, "model.zero_init_output", default=True)):
        raise ValueError("joint_mean requires zero_init_output=true (μ ≡ fc at init is the target ramp)")
    if str(cfg.get("xt_source", "stations")) != "stations":
        raise ValueError(
            "joint_mean supports xt_source=stations only (sims enter via phys.target=sims — the joint_sims master)"
        )
    if not str(cfg.get("residual_stats_name", "")).startswith("const:"):
        warnings.warn("joint_mean: residual_stats_name is a table, not const: — it will go stale as μ trains")
    # -- target: analysis | stations (mutually exclusive supervisions) --
    target = str(jm.get("target", "analysis"))
    lam_an = float(jm.get("lambda_an", 1.0))
    lam_stn = float(jm.get("lambda_stn_mean", 0.0))
    if target == "analysis":
        if lam_stn > 0:
            raise ValueError(
                "joint_mean.target=analysis is exclusive with lambda_stn_mean>0 — the mean head is "
                "trained on the analysis OR on stations, never mixed (set joint_mean.target=stations)"
            )
        if lam_an <= 0:
            raise ValueError("joint_mean.target=analysis needs lambda_an > 0")
    elif target == "stations":
        # lambda_an is FORCED to 0 below (never mixed by construction) — the
        # train.yaml default of 1.0 would otherwise demand a redundant override.
        if lam_stn <= 0:
            raise ValueError("joint_mean.target=stations needs lambda_stn_mean > 0 (the mean head's only loss)")
        if str(jm.get("baseline", "ema")) == "analysis":
            raise ValueError(
                "joint_mean.baseline=analysis needs the analysis child — unavailable under target=stations"
            )
    else:
        raise ValueError(f"joint_mean.target must be analysis|stations, got {target!r}")
    # -- mean_grid: coarse (head at native 3 km, U at composition) | fine (head on
    #    the upsample_hrrr-lifted target-grid stream, U ≡ identity) --
    mean_grid = str(jm.get("mean_grid", "coarse"))
    if mean_grid not in ("coarse", "fine"):
        raise ValueError(f"joint_mean.mean_grid must be coarse|fine, got {mean_grid!r}")
    if mean_grid == "coarse" and bool(cfg.get("upsample_hrrr", False)):
        raise ValueError("upsample_hrrr with joint_mean requires joint_mean.mean_grid=fine (one knob, one geometry)")
    with open_dict(cfg):
        cfg.target_mode = "mean_residual"
        if target == "stations":
            cfg.joint_mean.lambda_an = 0.0
        if mean_grid == "fine":
            cfg.upsample_hrrr = True  # _apply_upsample_hrrr (load_cfg) clones xt geometry onto hrrr*
        # (b) analysis supervise child — analysis target mode only (the
        # validate.inject_an_baseline cloning trick). Under target=stations the
        # validator injects the read-only an_ref child instead (skill/an only).
        if target == "analysis" and "analysis_sup" not in cfg.dataset.datasets:
            hrrr = cfg.dataset.datasets.hrrr
            child = cast(dict, OmegaConf.to_container(hrrr, resolve=True))
            child.update(
                {
                    "_target_": "vernier.data.dataset.ZarrDataset",
                    "path": str(jm.analysis_path),
                    "data_vars": {"analysis_sup": list(child["data_vars"]["lr"])},
                    "supervise": True,
                    "normalize": True,
                    "name": str(jm.an_residual_stats_name),
                }
            )
            cfg.dataset.datasets.analysis_sup = child
    # (c) mean-head output def on the hrrr stream (+ (d) directed isolation) — via the
    # shared ensure_clean_hrrr_output helper (one two-pass attention mechanism).
    ensure_clean_hrrr_output(cfg, requested_by="joint_mean")


def _apply_token_streams_off(cfg: DictConfig) -> None:
    """``token_streams_off: [hrrr, ...]``: remove a conditioning stream from the transformer
    (its patchify node(s) and stream entry) while keeping the InputConfig, so the loader still
    ships the field, ``split_batch`` still exposes it in ``cond_streams`` and every non-token
    consumer (``regression_inputs``' bicubic background, the residual de-baseline, the render
    panels, the prior) keeps working; the backbone just never sees those tokens.
    Idempotent; a name with no node is a no-op."""
    names = [str(n) for n in (cfg.get("token_streams_off") or [])]
    if not names:
        return
    with open_dict(cfg):
        inputs = cfg.model.get("inputs") or {}
        nodes = cfg.model.get("nodes")
        for name in names:
            if name not in inputs:
                raise ValueError(f"token_streams_off: {name!r} is not a model input ({list(inputs)})")
            if nodes is None:
                raise ValueError("token_streams_off needs the EarthDiT node graph (not the UNet adapter)")
            drop = [n for n, spec in nodes.items() if name in list(spec.get("inputs", []) or [])]
            for n in drop:
                nodes.pop(n, None)
            if cfg.model.get("streams") is not None:
                cfg.model.streams = [s_ for s_ in cfg.model.streams if s_ not in drop]


def _apply_dataset_children_off(cfg: DictConfig) -> None:
    """``dataset_children_off: [sims, ...]``: drop a dataset child from the composed recipe so
    the loader never opens / samples it — e.g. an inherited ``sims`` supervise child nothing
    reads, which the loader would otherwise still fetch every step (and ``build_sims_spec``
    would still arm on an inherited ``lambda_sims``). Refuses to drop a child a model stream
    reads or the ``target`` child. Idempotent; an absent name is a no-op."""
    names = [str(n) for n in (cfg.get("dataset_children_off") or [])]
    if not names:
        return
    with open_dict(cfg):
        children = cfg.dataset.datasets
        inputs = set((cfg.model.get("inputs") or {}).keys())
        for name in names:
            child = children.get(name)
            if child is None:
                continue
            if name in inputs:
                raise ValueError(f"dataset_children_off: {name!r} feeds a model stream — use token_streams_off")
            if bool(child.get("target", False)):
                raise ValueError(f"dataset_children_off: {name!r} is the target child")
            children.pop(name)


def _apply_mu_stream(cfg: DictConfig) -> None:
    """``target_mode=mean_residual``: inject the runtime μ conditioning stream into
    the composed EarthDiT model — a `mu` InputConfig cloned from `xt` (same size/
    resolution interpolations: μ lives on the TARGET grid, the first hires DYNAMIC
    conditioning stream) plus its own patchify node (xt's spatial patch, conv 3d —
    NOT static, so phys PE treats it temporally) appended to the stream DAG. The
    stream is never shipped by the loader; vernier.mean_residual computes + injects it
    per batch. Runs BEFORE ``_apply_unet_size`` so a `model/size=unet` swap inherits
    the stream (SongUNetFM channel-concats every input, upsample = cond_upsample_mode).
    Idempotent (no-op when `mu` already exists — e.g. the validator reloading a
    saved cfg.yaml) and a no-op for every other target_mode. `mu_dim` (top-level,
    default 512 — the terrain-stream width) sizes the EarthDiT μ tokens."""
    if str(cfg.get("target_mode", "")) != "mean_residual" or not cfg.get("mu_ckpt"):
        return  # frozen-μ flavor only — the joint flavor (joint_mean.enabled) has no mu stream
    inputs = OmegaConf.select(cfg, "model.inputs")
    if inputs is None or "mu" in inputs or "xt" not in inputs:
        return
    xt = cast(dict, OmegaConf.to_container(inputs["xt"], resolve=False))  # keep ${...} unresolved
    nodes = OmegaConf.select(cfg, "model.nodes")
    xt_patch = [1, 1, 1]
    if nodes is not None:
        for node in nodes.values():
            if node.get("type") == "patchify" and "xt" in list(node.get("inputs", []) or []):
                xt_patch = cast(list, OmegaConf.to_container(node.patch, resolve=False))
                break
    with open_dict(cfg):
        cfg.model.inputs.mu = dict(xt)  # same _target_/size/resolution as the noise stream
        if nodes is not None and OmegaConf.select(cfg, "model.streams") is not None:
            cfg.model.nodes.patchify_mu = {
                "type": "patchify",
                "inputs": ["mu"],
                "dim": int(cfg.get("mu_dim", 512)),
                "patch": xt_patch,
                "conv_type": "3d",
            }
            cfg.model.streams = list(cfg.model.streams) + ["patchify_mu"]


_SPLIT_SHORTHAND = re.compile(r"^(train|val|test)=([A-Za-z_][\w\-]*)$")


def _expand_split_shorthand(overrides: list[str]) -> list[str]:
    """CLI sugar for per-split region selection: ``train=california`` /
    ``val=oregon`` / ``test=conus`` expand to ``region.<split>=<name>``."""
    out = []
    for o in overrides:
        m = _SPLIT_SHORTHAND.match(o)
        out.append(f"region.{m[1]}={m[2]}" if m else o)
    return out


def load_cfg(overrides: list[str] | None = None, config_name: str = "train") -> DictConfig:
    """Compose ``config_name`` with CLI-style ``key=value`` overrides
    (``train=<region>``/``val=<region>``/``test=<region>`` shorthand expands to
    ``region.<split>=<region>`` first).

    Uses the Hydra Compose API rather than ``@hydra.main`` so it (a) works under
    ``torchrun`` without per-rank cwd changes and (b) sidesteps Hydra's argparse
    path, which is broken on Python 3.14.
    """
    overrides = _expand_split_shorthand(list(overrides or []))
    GlobalHydra.instance().clear()
    # `${len:${...}}` resolver: size a stream from a var list so the channel count
    # has a single source of truth — e.g. hrrr_cond_size reads the length of the
    # dataset's hrrr_cond var list. Idempotent across repeated load_cfg calls.
    OmegaConf.register_new_resolver("len", len, replace=True)
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    # mean_residual: inject the runtime μ conditioning stream BEFORE the unet swap
    # (so the SongUNetFM adapter inherits it); then model/size=unet swaps the arch
    # AFTER composition (a size preset cannot override model._target_ — the model
    # body composes after /model/size). Done here so every entry point (train,
    # validate-from-cfg, viz/stats tools) sees the same model.
    from vernier.temperature_targets import apply_temperature_targets

    apply_temperature_targets(cfg)
    _apply_mu_stream(cfg)
    _apply_token_streams_off(cfg)
    _apply_dataset_children_off(cfg)
    _apply_unet_size(cfg)
    _apply_convcnp_size(cfg)
    _apply_joint_mean(cfg)
    apply_frame_embedder(cfg)
    apply_rope_anchor(cfg)  # forecast_corrector.rope_anchor=ref → model.rope_temporal_anchor = ref_frame
    # phys_head: validate the composed recipe and expand phys_head.solver into the
    # prior.momentum_* knobs. AFTER the unet swap, so the 2pass EarthDiT-only check sees
    # the real body. `overrides` is forwarded so a deliberate CLI prior.momentum_* is
    # rejected rather than silently replaced. Idempotent (the validator reloads cfg.yaml).
    apply_deterministic_fgn(cfg)
    apply_phys_head(cfg, overrides)
    if OmegaConf.select(cfg, "flex_joint.enabled", default=False):
        raise ValueError("FlexJoint is not supported; use ordinary FGNEarthDiT (FGN, WN3 or UCast)")
    if (
        OmegaConf.select(cfg, "phys_head.mean_source", default="physics") != "physics"
        or OmegaConf.select(cfg, "phys_head.mean_trainable", default=False)
        or float(OmegaConf.select(cfg, "fgn.resid_corr_weight", default=0) or 0) != 0
    ):
        raise ValueError("Checkpoint means and residual-correlation regularization are not supported")
    _validate_fgn(cfg)
    # Geometry rewrite here (not only in run()) so every entry point — trainer,
    # validator cfg reload, bench — sees the same fine-grid model when
    # upsample_hrrr is on (incl. joint_mean.mean_grid=fine). Idempotent.
    _apply_upsample_hrrr(cfg)
    return cfg


def _validate_fgn(cfg: DictConfig) -> None:
    """Validate the deliberately narrow, DiT-only FGN training recipe."""
    from vernier.fgn_mode import validate_family
    from vernier.models.fgn import resolve_branch_depth
    from vernier.models.member_dropout import DropoutConfig

    validate_family(cfg)
    validate_wind_crps_config(cfg)

    fgn = cfg.get("fgn")
    if not fgn or not bool(fgn.get("enabled", False)):
        return
    target = str(OmegaConf.select(cfg, "model._target_", default=""))
    if not target.endswith("FGNEarthDiT"):
        raise ValueError("fgn.enabled requires model._target_=vernier.models.fgn.FGNEarthDiT; UNet is not supported")
    if str(cfg.get("objective", "")) != "regression" or not cfg.get("phys_head"):
        raise ValueError("FGN currently requires objective=regression with the physics_mean head")
    deterministic = bool(fgn.get("deterministic", False))
    inject_noise = noise_enabled(fgn)
    PyramidConfig.parse(fgn.get("pyramid")).validate_mode(fgn, inject_noise)
    dropout = DropoutConfig.parse(fgn.get("dropout"))
    if not deterministic and not inject_noise and (dropout.p == 0 or dropout.train == "off"):
        raise ValueError("Probabilistic FGN needs noise_enabled=true or active training dropout")
    if dropout.p > 0 and float(OmegaConf.select(cfg, "model.attn_drop", default=0)) > 0:
        raise ValueError("Member dropout requires model.attn_drop=0 so all masks follow its policy")
    if inject_noise and int(fgn.get("rank", 0)) < 1:
        raise ValueError("fgn.rank must be positive")
    if not deterministic and int(fgn.get("num_train_ensemble_members", 0)) < 2:
        raise ValueError("fgn.num_train_ensemble_members must be >= 2 for fair ensemble scores")
    if not deterministic and str(fgn.get("station_loss", "fair_crps")) not in ("fair_crps", "fair_energy"):
        raise ValueError("fgn.station_loss must be either 'fair_crps' or 'fair_energy'")
    if str(fgn.get("energy_normalization", "sqrt_count")) not in ("sqrt_count", "none", "count"):
        raise ValueError("fgn.energy_normalization must be 'sqrt_count', 'none' or 'count'")
    divcurl = str(fgn.get("divcurl", "member"))
    if divcurl not in ("member", "mean"):
        raise ValueError("fgn.divcurl must be either 'member' or 'mean'")
    struct_reduction = str(OmegaConf.select(cfg, "phys_head.struct_fc_reduction", default="l2")).lower()
    if divcurl == "mean" and struct_reduction in {"fair_crps", "fair_energy"}:
        raise ValueError(f"fgn.divcurl=mean is incompatible with phys_head.struct_fc_reduction={struct_reduction}")
    if not inject_noise:
        return  # No noise-specific modules or requirements in this architecture.
    mode = str(fgn.get("mode", "spatial"))
    if mode not in ("spatial", "fgn"):
        raise ValueError("fgn.mode must be either 'spatial' or 'fgn'")
    injection = str(fgn.get("injection", "addition"))
    if injection not in ("addition", "spatial_adaln"):
        raise ValueError("fgn.injection must be either 'addition' or 'spatial_adaln'")
    perturbation = str(fgn.get("pert", "backbone"))
    if perturbation not in ("backbone", "pix", "both"):
        raise ValueError("fgn.pert must be 'backbone', 'pix', or 'both'")
    branch_depth = fgn.get("branch_depth")
    resolve_branch_depth(branch_depth, int(cfg.model.num_blocks), perturbation)
    if perturbation in ("pix", "both"):
        if not OmegaConf.select(cfg, "model.pixel_decoder"):
            raise ValueError(f"pert={perturbation} requires model.pixel_decoder")
        if injection != "spatial_adaln":
            raise ValueError(f"pert={perturbation} requires fgn.injection=spatial_adaln")
        if perturbation == "pix" and fgn.get("global_adaln_inputs"):
            raise ValueError("pert=pix requires empty fgn.global_adaln_inputs; the backbone must be unperturbed")
    if injection == "spatial_adaln" and str(OmegaConf.select(cfg, "model.conditionals_attention")) != "joint":
        raise ValueError("fgn.injection=spatial_adaln currently requires model.conditionals_attention=joint")
    global_inputs = list(fgn.get("global_adaln_inputs") or [])
    if global_inputs:
        if injection != "spatial_adaln" or bool(OmegaConf.select(cfg, "model.noise_isolation", default=False)):
            raise ValueError("fgn.global_adaln_inputs requires joint spatial_adaln without noise_isolation")
        enabled = set((OmegaConf.select(cfg, "model.inputs") or {}).keys())
        if len(global_inputs) != len(set(global_inputs)) or any(
            name not in ("hrrr", "hrrr_cond") or name not in enabled for name in global_inputs
        ):
            raise ValueError("fgn.global_adaln_inputs must select distinct enabled hrrr/hrrr_cond inputs")
    if mode == "spatial":
        selected = list(fgn.get("surface_inputs") or [])
        enabled = set((OmegaConf.select(cfg, "model.inputs") or {}).keys())
        missing = [name for name in selected if name not in enabled]
        if not selected or missing:
            raise ValueError(
                f"fgn.surface_inputs must be non-empty and model-visible in spatial mode; "
                f"missing={missing}, enabled={sorted(enabled)}"
            )


def resolve_regression_loss(cfg) -> str:
    """``regression_loss`` as ``l1`` or ``l2`` (aliases ``mae``/``mse``). Anything else raises: a typo
    used to fall through to L2 silently."""
    raw = cfg.get("regression_loss", "l1")
    kind = {"mse": "l2", "mae": "l1"}.get(str(raw).lower(), str(raw).lower())
    if kind not in ("l1", "l2"):
        raise ValueError(f"regression_loss must be l1 or l2 (aliases mae / mse), got {raw!r}")
    return kind


def _fingerprint(t: torch.Tensor, batch_dim: int) -> list[tuple[float, float]]:
    """Per-sample (sum, sum of squares) in float64 along ``batch_dim`` (NaNs zeroed)."""
    x = torch.nan_to_num(t.detach().double().movedim(batch_dim, 0), nan=0.0)
    flat = x.reshape(x.shape[0], -1)
    return [(float(a), float(b)) for a, b in zip(flat.sum(1).tolist(), flat.square().sum(1).tolist(), strict=True)]


def _repro_record(
    step: int,
    idx,
    tensors: dict,
    loss: torch.Tensor,
    grad_norm: float,
    model: torch.nn.Module,
    distributed: bool,
) -> dict | None:
    """One ``trainer.repro_dump_steps`` record: every sample's global index with fingerprints of its
    input / target / output tensors (gathered over ranks, sorted by index), the GLOBAL loss (mean of
    rank losses = what DDP optimizes), the post-allreduce grad norm and a post-step weight checksum.
    Returns the record on rank 0 (None elsewhere)."""
    if idx is None:
        return None
    ids = [int(i) for i in torch.as_tensor(idx).reshape(-1).tolist()]
    n = len(ids)
    fps: dict[str, list] = {}
    for name, item in tensors.items():
        # an item is a tensor (batch axis inferred) or (tensor, batch axis) — ensemble outputs are (K, B, ...)
        t, bd = item if isinstance(item, tuple) else (item, None)
        if not torch.is_tensor(t) or t.ndim == 0:
            continue
        if bd is None:
            bd = 0 if t.shape[0] == n else (1 if t.ndim > 1 and t.shape[1] == n else None)
        if bd is not None:
            fps[name] = _fingerprint(t, bd)
    local = [(ids[j], {k: v[j] for k, v in fps.items()}) for j in range(n)]
    gl = loss.detach().float().reshape(1).clone()
    if distributed:
        dist.all_reduce(gl, op=dist.ReduceOp.SUM)
        gl = gl / dist.get_world_size()
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)
        local = [item for part in gathered for item in part]
        if dist.get_rank() != 0:
            return None
    with torch.no_grad():
        w_sum = w_sq = 0.0
        for p in model.parameters():  # one parameter at a time (no full fp64 copy of the model)
            pd = p.detach().double()
            w_sum += float(pd.sum())
            w_sq += float(pd.square().sum())
    local.sort(key=lambda kv: kv[0])
    return {
        "step": int(step),
        "loss": float(gl.item()),
        "grad_norm": float(grad_norm),
        "w_sum": w_sum,
        "w_sq": w_sq,
        "samples": [{"idx": i, **f} for i, f in local],
    }


def _global_count_mean(numerator: torch.Tensor, count: torch.Tensor, distributed: bool) -> torch.Tensor:
    """``numerator / count`` with the count summed over ranks. DDP averages gradients over ranks, so
    scaling the local numerator by the world size makes the objective Σ_global err / Σ_global count —
    every valid station weighs the same whatever the world size / per-GPU batch (a per-rank mean would
    weigh a station by 1 / its rank's own count)."""
    if distributed:
        count = count.detach().clone()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        numerator = numerator * dist.get_world_size()
    return numerator / count.clamp_min(1)


def _global_loss_value(loss: torch.Tensor, distributed: bool) -> float:
    """Log the global value of a DDP-scaled local loss without altering its gradients."""
    value = loss.detach().float().clone()
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value.div_(dist.get_world_size())
    return float(value)


def _fgn_station_loss(
    cfg: DictConfig,
    members: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    weights: torch.Tensor | None = None,
    *,
    distributed: bool = False,
    derived_spec: DerivedLossSpec | None = None,
    wind_crps_spec: WindScoreSpec | None = None,
    ph_out: dict | None = None,
    ph_spec: dict | None = None,
    background: torch.Tensor | None = None,
    background_normalized: bool = True,
) -> torch.Tensor:
    """Training-only choice; validation CRPS and CurlDiv keep their existing semantics."""
    score = str(OmegaConf.select(cfg, "fgn.station_loss", default="fair_crps"))
    if wind_crps_spec is not None:
        if score != "fair_crps" or derived_spec is not None:
            raise ValueError("Wind replacement scores cannot augment another station objective")
        return _global_count_mean(
            *wind_crps_prediction_sums(
                cfg,
                wind_crps_spec,
                members,
                target,
                mask,
                weights,
                ph_out=ph_out,
                ph_spec=ph_spec,
                background=background,
                background_normalized=background_normalized,
            ),
            distributed,
        )
    integrated = derived_spec is not None and derived_spec.joint
    if score == "fair_crps" and not integrated:
        # The historical no-derived path, normalized by the GLOBAL valid count under DDP (it used the
        # rank's own count, so the per-station weight changed with the world size).
        return _global_count_mean(*masked_fair_crps_sums(members, target, mask, weights), distributed)
    if score not in ("fair_crps", "fair_energy"):
        raise ValueError("fgn.station_loss must be either 'fair_crps' or 'fair_energy'")
    if integrated:
        assert derived_spec is not None
        if derived_spec.loss != score:
            raise ValueError("Integrated derived loss must match fgn.station_loss")
        # ONE scaled source+derived station vector. ES couples its coordinates;
        # CRPS scores marginals but shares one valid-count divisor. A separate
        # physical-unit speed mean would overweight it relative to u/v.
        members, target, mask, weights = joint_derived_prediction_inputs(
            cfg,
            derived_spec,
            members,
            target,
            mask,
            weights,
            ph_out=ph_out,
            ph_spec=ph_spec,
            background=background,
            background_normalized=background_normalized,
        )
    if score == "fair_crps":
        assert mask is not None  # The augmented inputs always carry dependency masks.
        # Unlike the ES kernel, CRPS assumes finite masked inputs. Zero invalid
        # coordinates before pairwise subtraction, so 0 * NaN cannot poison loss.
        members = torch.where(mask.unsqueeze(0), members, 0.0)
        target = torch.where(mask, target, 0.0)
        numerator, count = masked_fair_crps_sums(members, target, mask, weights)
    else:
        normalization = str(OmegaConf.select(cfg, "fgn.energy_normalization", default="sqrt_count"))
        numerator, count = masked_fair_energy_score_sums(members, target, mask, weights, normalization=normalization)
    if distributed:
        # DDP averages gradients. Normalize by GLOBAL nonempty-group count so
        # a rank with fewer valid groups does not overweight its surviving patches.
        # Integrated CRPS instead uses the global valid-coordinate count.
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        numerator = numerator * dist.get_world_size()
    return numerator / count.clamp_min(1)


def _structure_member_batch(
    u_final: torch.Tensor,
    v_final: torch.Tensor,
    obs: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten an optional FGN member axis into B for structure diagnostics."""
    if u_final.ndim == obs.ndim:
        num_members = int(u_final.shape[0])
        generated = torch.stack([u_final, v_final], dim=2).flatten(0, 1)
        obs = obs.unsqueeze(0).expand(num_members, *obs.shape).flatten(0, 1)
        mask = mask.unsqueeze(0).expand(num_members, *mask.shape).flatten(0, 1)
    else:
        generated = torch.stack([u_final, v_final], dim=1)
    return generated, obs, mask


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


_USAGE = (
    "vernier.train: missing experiment argument.\n"
    "Usage: uv run python -m vernier.train <experiment> [overrides...]\n"
    "  <experiment>  master config name under configs/ (e.g. `california`,\n"
    "                `conus`, `california_dummy`, `train`).\n"
    "Examples:\n"
    "  uv run python -m vernier.train california\n"
    "  uv run python -m vernier.train california trainer.batch_size=8 logger.mode=text\n"
    "  uv run python -m vernier.train california model/size=B16   # capacity preset (configs/model/size/)\n"
    "  uv run python -m vernier.train sims_terrain train=california val=oregon   # per-split regions\n"
    "                (configs/subset/region/*; window dates from configs/subset/window/,\n"
    "                 override e.g. 'split.val.toi=[[2024-01-01T00:00:00,2024-07-01T00:00:00]]')"
)


def _parse_argv(argv: list[str]) -> tuple[str, list[str]]:
    """Split argv into ``(config_name, overrides)``. The first positional
    argument is the experiment / master-config name (required); every
    subsequent token is forwarded verbatim as a Hydra override."""
    if not argv:
        raise SystemExit(_USAGE)
    config_name = argv[0]
    if config_name.startswith("-") or "=" in config_name:
        raise SystemExit(f"vernier.train: first argument must be an experiment name, got {config_name!r}.\n{_USAGE}")
    return config_name, list(argv[1:])


_SPLITS = ("train", "val", "test")


def val_enabled(cfg: DictConfig) -> bool:
    """Is inline/spawned validation on at all? True when the piecewise ``val_schedule``
    has any active rung, else when the flat ``val_every`` is positive."""
    sched = cfg.get("val_schedule")
    if sched:
        return any(int(e) > 0 for _u, e in sched)
    return int(cfg.val_every) > 0


def val_due(step: int, cfg: DictConfig) -> bool:
    """Validation-boundary predicate for ``step``.

    ``val_schedule`` (list of ``[until_step, every]`` rungs, first match wins, a null
    ``until`` = "to the end") makes the cadence PIECEWISE: dense early, where the model
    is changing fastest and a divergence/NaN is caught while its checkpoint history is
    still short, then sparse once curves flatten and each pass costs the same but
    informs less. Falls back to the flat ``val_every`` when the schedule is null."""
    sched = cfg.get("val_schedule")
    if sched:
        for until, every in sched:
            if until is None or step <= int(until):
                return int(every) > 0 and step % int(every) == 0
        return False
    ve = int(cfg.val_every)
    return ve > 0 and step % ve == 0


def resolve_regions(cfg: DictConfig) -> dict[str, str | None]:
    """Per-split region names from ``cfg.region``. A bare string (legacy
    ``region=california``) applies to every split; in the dict form
    ``region.val``/``region.test`` fall back to ``region.train``."""
    r = cfg.get("region", None)
    if r is None:
        return dict.fromkeys(_SPLITS)
    if isinstance(r, str):
        return dict.fromkeys(_SPLITS, r)
    node = cast(DictConfig, r)
    train = node.get("train")
    return {"train": train, "val": node.get("val") or train, "test": node.get("test") or train}


def refuse_split_mixed_temporal_region(regions: dict[str, str | None]) -> None:
    """A region that ``spans_all_splits`` (the temporal variants: every split uses the same
    tiles, separated only in time) must serve train, val AND test. ``train=wc_temporal`` on a
    recipe whose ``region`` block names other val/test regions would train on every tile and
    score on tiles inside that footprint, a silent leak; pass ``region=wc_temporal`` instead.
    Called where a run TRAINS (``run``), not in ``resolve_regions``, so an older run saved that
    way can still be rescored; splits that are unset (eval-only configs) are ignored."""
    for split, name in regions.items():
        if name is None or not _region_spans_all_splits(name):
            continue
        if any(other is not None and other != name for other in regions.values()):
            raise ValueError(
                f"region {name!r} ({split}) spans all splits (separated in time only) but the splits are "
                f"{regions}: val/test would be tiles inside its training footprint. Use region={name} "
                f"(or region={{train:{name},val:{name},test:{name}}})."
            )


def _region_path(region: str) -> Path:
    path = Path(CONFIG_DIR) / "subset" / "region" / f"{region}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in path.parent.glob("*.yaml"))
        raise FileNotFoundError(f"Unknown region {region!r} (no {path}). Available: {available}")
    return path


def _region_spans_all_splits(region: str) -> bool:
    try:
        path = _region_path(region)
    except FileNotFoundError:
        return False  # unknown names fail later, where the overlay is actually loaded
    return bool(cast(DictConfig, OmegaConf.load(path)).get("spans_all_splits", False))


def _region_overlay(region: str) -> DictConfig:
    """Load one ROI overlay (``roi``/``roi_file``/``roi_crs``) from
    configs/subset/region/<region>.yaml (minus the ``spans_all_splits`` marker, which is not a
    SubsetSpec field)."""
    overlay = cast(DictConfig, OmegaConf.load(_region_path(region)))
    overlay.pop("spans_all_splits", None)
    return overlay


def build_split_spec(cfg: DictConfig, split: str, region: str | None = None):
    """Instantiate the ``SubsetSpec`` for one split: ``cfg.split.<split>``
    (subset/base + window, after any CLI ``split.*`` overrides) + the
    ``region.<split>`` ROI overlay, auto-named ``<region>_<split>``.

    ``region`` overrides the cfg's region for that split (the prior scripts' fit /
    holdout regions): the split's window + overrides still come from ``cfg.split.<split>``,
    so a ``+station_product=v2`` switch (its ``quality_filters`` K; 6 since 2026-10-19, see
    ``configs/station_product/v2.yaml``) reaches those tools too —
    :func:`compose_subset` rebuilds the split from the repo YAMLs and never sees them
    (the 2026-10-18 v2 prior refit ran on the base YAML's v1 K because of that)."""
    region = region or resolve_regions(cfg)[split]
    if region is None:
        raise ValueError(f"build_split_spec: no region for split {split!r} (pass train=<region> or region=<region>).")
    split_node = OmegaConf.select(cfg, f"split.{split}")
    if split_node is None:
        # Saved cfg.yaml from a run predating the in-tree split skeletons
        # (validator reload path): rebuild from the repo's subset files.
        return compose_subset(region, split)
    overlay = _region_overlay(region)
    if "toi" in overlay:  # recipe-pinned TOI (checkerboard: conjoined full period) wins over window/CLI
        old = OmegaConf.to_container(split_node.toi) if split_node.get("toi") is not None else None
        new = OmegaConf.to_container(overlay.toi)
        if old is not None and old != new:
            print(f"[split] region {region!r} pins toi={new} (replacing split.{split}.toi={old})")
    node = cast(DictConfig, OmegaConf.merge(split_node, overlay))
    if node.get("name") is None:
        node.name = f"{region}_{split}"
    return instantiate(node)


def compose_subset(region: str, split: str):
    """Compose+instantiate one split's ``SubsetSpec`` (subset/base + window/<split>
    + region/<region>) WITHOUT a trainer cfg — the standalone-tool path (stats /
    eval scripts). The trainer uses :func:`build_split_spec` instead, so CLI
    ``split.*`` overrides (e.g. a TOI) apply there."""
    sub = Path(CONFIG_DIR) / "subset"
    node = cast(
        DictConfig,
        OmegaConf.merge(
            OmegaConf.load(sub / "base.yaml"),
            OmegaConf.load(sub / "window" / f"{split}.yaml"),
            _region_overlay(region),
        ),
    )
    node.name = f"{region}_{split}"
    return instantiate(node)


def joint_flow(matcher, x0s: dict, x1s: dict, t=None):
    """One matcher call over ALL noise streams: flatten+concat the per-stream
    tensors so every stream shares a single flow time ``t`` per sample (and, for
    the OT matcher, one coherent coupling over the joint state), then split the
    interpolant/velocity back into per-stream dicts. A single-stream dict
    degenerates to the plain per-tensor call. Returns ``(t, xts, uts)``."""
    keys = list(x1s)
    flat0 = torch.cat([x0s[k].reshape(x0s[k].shape[0], -1) for k in keys], dim=1)
    flat1 = torch.cat([x1s[k].reshape(x1s[k].shape[0], -1) for k in keys], dim=1)
    t, xt, ut = matcher.sample_location_and_conditional_flow(flat0, flat1, t=t)
    xts: dict = {}
    uts: dict = {}
    i = 0
    for k in keys:
        n = x1s[k][0].numel()
        xts[k] = xt[:, i : i + n].reshape(x1s[k].shape)
        uts[k] = ut[:, i : i + n].reshape(x1s[k].shape)
        i += n
    return t, xts, uts


def station_fm_loss(v_hat, u, mask, chan_w=None, *, t=None, huber_delta=0.0, r_weight=None):
    """Sparse-station FM velocity term: ``(v̂ − u)²`` (× per-channel ``chan_w``) pooled
    over the station ``mask``, normalized by the valid-cell count (count-pooling — the
    xt_source=stations objective).

    ROBUST (Huber) OPTION — ``huber_delta`` (``phys.station_huber_delta``) caps the
    per-cell penalty in ENDPOINT (prediction) space, to blunt representativeness-error
    "bullseyes" (a gauge whose value the smooth field physically cannot match). On the
    straight FM path the endpoint error is ``ê = (1−t)·e`` where ``e = v̂ − u`` is the
    per-station VELOCITY error, so a per-sample, t-scaled velocity threshold

        δ_v(t) = δ / max(1 − t, eps)          # eps = 1e-3 (keeps t→1 finite)

    makes the cap trigger EXACTLY when the endpoint error ``|ê| = (1−t)|e|`` exceeds ``δ``.
    ``δ`` is a scalar knob in residual-normalized (z) units — the wind residual std is
    ~2.5 m/s, so ``δ=1.0`` ≈ 2.5 m/s of endpoint slack. Below the threshold the per-cell
    term is the plain velocity MSE ``e²`` (BYTE-IDENTICAL, gradient ``2e``); above it it
    switches to the continuous linear tail ``2·δ_v·(|e| − ½·δ_v)``, whose value AND
    gradient match the quadratic at ``|e|=δ_v`` and whose gradient magnitude then
    SATURATES at ``2·δ_v`` (= ``2δ / (1−t)``) — the capped-gradient tail.

    ``huber_delta == 0.0`` (the default / OFF) SKIPS the Huber entirely: the code path and
    the returned value are bit-for-bit the pre-change MSE (no threshold, no ``torch.where``).

    ``r_weight`` is a MINIMAL per-station observation-precision hook: a broadcastable
    per-cell weight tensor (a future per-station R⁻¹ / representativeness map) multiplied
    into the per-cell penalty before the masked mean. ``None`` = uniform (no-op, the only
    mode wired today). A GLOBAL scalar R is deliberately NOT offered — it is degenerate
    (a pure rescale of the whole term, absorbed by ``lambda_station``)."""
    e = v_hat - u
    if huber_delta and huber_delta > 0.0:
        # VELOCITY-space Huber with a per-sample, t-scaled threshold (see docstring). t is
        # (B,) → broadcast over (B,C,T,H,W); the eps clamp keeps t→1 finite (no ÷0). The
        # quadratic branch is exactly e² (== the OFF-path MSE) so nothing changes where the
        # cap is inactive; the linear branch is continuous in value and gradient at |e|=δ_v.
        if t is None:
            raise ValueError("station_fm_loss: huber_delta>0 requires the per-sample flow time t")
        eps = 1e-3
        one_minus_t = (1.0 - t.to(e.dtype)).clamp_min(eps).view(-1, *([1] * (e.dim() - 1)))
        delta_v = huber_delta / one_minus_t
        abs_e = e.abs()
        se = torch.where(abs_e <= delta_v, e * e, 2.0 * delta_v * abs_e - delta_v * delta_v)
    else:
        se = e**2
    if chan_w is not None:
        se = se * chan_w.view(1, -1, 1, 1, 1)
    if r_weight is not None:
        se = se * r_weight
    m = mask.float()
    return (se * m).sum() / m.sum().clamp(min=1.0)


def sims_fm_loss(v_hat, u, sim_chan_mask, chan_w=None, sim_keep=None):
    """Dense sims FM velocity term (the xt_source=sims objective): pooled over the sim
    channels (``sim_chan_mask`` ``[1,C,1,1,1]``), optionally restricted to the random
    observation-operator ``sim_keep`` (``[B,1,T,H,W]`` 0/1), normalized by its own
    valid-cell count."""
    se = (v_hat - u) ** 2
    if chan_w is not None:
        se = se * chan_w.view(1, -1, 1, 1, 1)
    m = sim_chan_mask if sim_keep is None else sim_chan_mask * sim_keep
    return (se * m).sum() / m.expand_as(se).sum().clamp(min=1.0)


def gaussian_lowpass(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable, reflect-padded Gaussian blur over the H,W axes of a ``(B,C,T,H,W)``
    tensor (no FFT wraparound on non-periodic crops). Differentiable; ``sigma`` is in
    pixels. The matching high-pass is ``x − gaussian_lowpass(x)``. The kernel truncates
    at 3σ, clamped to the crop size − 1 (reflect padding requires pad < dim; the clipped
    tail carries ~1% of the center weight, so large σ — e.g. 48 on a 144 px crop — stays
    a faithful blur rather than an error)."""
    b, c, t, h, w = x.shape
    radius = max(1, min(int(round(3.0 * sigma)), h - 1, w - 1))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    k = k / k.sum()
    xf = x.reshape(b * c * t, 1, h, w)
    xf = F.pad(xf, (radius, radius, 0, 0), mode="reflect")
    xf = F.conv2d(xf, k.view(1, 1, 1, -1))
    xf = F.pad(xf, (0, 0, radius, radius), mode="reflect")
    xf = F.conv2d(xf, k.view(1, 1, -1, 1))
    return xf.reshape(b, c, t, h, w)


def band_split_loss(v_hat, u, mask, wind_mask, sigma, chan_w=None, sim_keep=None):
    """Single-stream band loss for the composite interpolant ``x1 = r_sta + HF(r_sim)`` →
    ``(L_sta, L_sim)``.

    Both terms regress toward the SAME velocity target ``u`` (consistent with the interpolant
    — no t=1 ill-conditioning, no fabricated dense LF, no kernel fill):
      • STATION term — masked to the sparse station cells, FULL field (all bands): pins the obs
        LEVEL (+ sim texture) at the stations. ``r_sta`` is RAW (never low-passed), so the obs
        is exact — no blur, no dilution.
      • SIM term — dense (optional ``sim_keep`` observation mask): the HIGH-pass of ``(v̂,u)``
        on the WIND channels (``wind_mask`` ``[1,C,1,1,1]``) — sims supply texture only; the LF
        between stations is left free (generated).
    Each term is normalized by its OWN valid-cell count."""
    se = (v_hat - u) ** 2
    vG, uG = gaussian_lowpass(v_hat, sigma), gaussian_lowpass(u, sigma)
    se_sim = ((v_hat - vG) - (u - uG)) ** 2  # high-pass error (field − lowpass)
    if chan_w is not None:
        cw = chan_w.view(1, -1, 1, 1, 1)
        se, se_sim = se * cw, se_sim * cw
    sta_m = mask.float()
    l_sta = (se * sta_m).sum() / sta_m.sum().clamp(min=1.0)  # full field, masked to stations
    sim_m = wind_mask if sim_keep is None else wind_mask * sim_keep
    l_sim = (se_sim * sim_m).sum() / sim_m.expand_as(se_sim).sum().clamp(min=1.0)  # high-pass, dense, wind
    return l_sta, l_sim


def derived_ws_loss(pred_uv, tgt_uv, hrrr_uv, mask_uv, t, spec):
    """Derived wind-SPEED coherence term (``cfg.ws``; spec from :func:`build_ws_spec`)
    → scalar tensor.

    Both sides are mapped to the PHYSICAL absolute wind vector — de-residualized onto
    the HRRR background with the path's residual stats — and reduced to the speed
    ``|(u,v)|``; the loss is a masked, per-sample ``t^p``-gated MSE of the two speeds
    (m/s)². It supervises the MAGNITUDE of the generated vector without a wind_speed
    channel: a pure rotation of the predicted vector has zero loss, so direction is
    left entirely to the component-wise FM term.

    ``pred_uv`` / ``tgt_uv`` / ``hrrr_uv`` are the (u10, v10) channel slices
    ``(B,2,T,H,W)`` of the reconstruction ``x1_hat = xt + (1−t)·v̂``, the residual
    TARGET, and the (z-scored) HRRR conditioner. ``mask_uv`` (``(B,1,T,H,W)`` bool;
    ``None`` = dense) marks cells where BOTH components are observed. The caller
    picks (target, mask) per ``xt_source``: station residual + station mask
    (stations/bandsplit) or the dense sims residual + None (sims mode; r_sim
    arrives already converted to the MODEL's residual z-units — build_sims_spec's
    to_model_z — so one stats table de-residualizes every path)."""
    from vernier.data.transforms import residual_to_absolute

    def _speed(resid_uv: torch.Tensor, resid_name: str) -> torch.Tensor:
        a = residual_to_absolute(
            resid_uv,
            hrrr_uv,
            mode=spec["residual_mode"],
            variables=["u10", "v10"],
            resid_name=resid_name,
            hrrr_name=spec["bg_stats_name"],
            dim=1,
        )
        return a.pow(2).sum(1, keepdim=True).clamp_min(1e-12).sqrt()

    sp_pred = _speed(pred_uv, spec["resid_name"])
    sp_tgt = _speed(tgt_uv, spec["resid_name"])
    m = mask_uv.float() if mask_uv is not None else torch.ones_like(sp_tgt)
    gate = t.float().pow(spec["t_power"])
    se = (sp_pred - sp_tgt) ** 2 * m
    cnt = m.flatten(1).sum(1)
    per = se.flatten(1).sum(1) / cnt.clamp(min=1.0)  # per-sample masked mean, (m/s)²
    gate = gate * (cnt > 0).float()  # drop samples with no valid (u,v) pair
    return (per * gate).sum() / gate.sum().clamp(min=1e-8)


def mean_delta_baseline(mean_spec, baseline_net, raw_model, x0s, batch, metadata, cond_streams, amp):
    """Detached Δ̄ (analysis − forecast, in the an-residual z-space) for the
    ``target_mode: mean_residual`` FM target. ``forecast`` → ``None`` (Δ̄ ≡ 0: μ =
    raw forecast, today's residual semantics). ``analysis`` → the shipped dense
    an−fc supervise target (oracle ceiling). ``ema``/``model`` → one ``no_grad``
    forward of the baseline copy / live weights, fed the SAME x0 noise as the
    training xt (in-distribution; Δ̂ is provably xt/t-invariant under
    noise_isolation) at t=0, reading the clean mean head."""
    b = mean_spec["baseline"]
    if b == "forecast":
        return None
    if b == "analysis":
        return batch[f"{mean_spec['an_key']}_target"].float()
    net = baseline_net if b == "ema" else raw_model
    keys = list(x0s)
    t0 = torch.zeros(x0s[keys[0]].shape[0], device=x0s[keys[0]].device)
    with torch.no_grad():
        if amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                preds = forward_noised(net, x0s, t0, metadata, cond_streams)
        else:
            preds = forward_noised(net, x0s, t0, metadata, cond_streams)
    return preds[mean_spec["n_noise"]].float()


def sims_mu_rebase(r_sim, delta0, idx, mean_spec, gain: float = 1.0):
    """Rebase a background(fc)-based sims residual (MODEL z-space) onto the joint
    mean: δ_sim = g·(y_sim − U(μ̄)) = g·(y_sim − U(fc)) − g·U(s_an·Δ̄). Subtracts the
    upsampled physical mean correction — scaled by the model residual std AND the
    texture_gain ``g`` already baked into the shipped r_sim (to_model_z) — on the
    sim channels only. Exact for shared-(mean, std) tables since the means cancel
    in the difference (and the joint recipe uses const: scales, mean 0)."""
    from vernier.data.transforms import _mean_std, _upsample_hw
    from vernier.data.transforms import denormalize as _denorm

    # idx are FM-channel positions; delta0 spans the MEAN channels — map through fm_slice.
    sl = mean_spec.get("fm_slice")
    didx = [sl[i] for i in idx] if sl is not None else list(idx)
    corr = _denorm(delta0[:, didx], mean_spec["an_resid_name"], [mean_spec["variables"][i] for i in idx], dim=1)
    corr = _upsample_hw(corr, (int(r_sim.shape[-2]), int(r_sim.shape[-1])), mean_spec["residual_mode"])
    _m, s = _mean_std(mean_spec["resid_name"], [mean_spec["variables"][i] for i in idx])
    out = r_sim.clone()
    out[:, list(idx)] = r_sim[:, list(idx)] - gain * corr / torch.tensor(s, device=r_sim.device).view(1, -1, 1, 1, 1)
    return out


def _stream_variables(cfg: DictConfig, model) -> dict[str, list[str]]:
    """``{noise stream: ordered FULL variable list of the dataset child feeding
    it}`` from the composed dataset config — best-effort (empty for streams the
    dataset doesn't describe, e.g. dummy mismatches). The model may consume
    fewer LEADING channels than listed (single-noise-channel streams)."""
    out: dict[str, list[str]] = {}
    noise = set(noise_stream_names(model))
    source_vars = {}
    for cname, child in (OmegaConf.select(cfg, "dataset.datasets") or {}).items():
        stream = child.get("stream") or cname
        if child.get("variables") is not None:  # StationDataset
            source_vars[stream] = list(child.variables)
        elif child.get("data_vars"):
            source_vars[stream] = list(next(iter(child.data_vars.values())))
    for stream in noise:
        ic = model.input_configs[stream]
        variables = source_vars.get(getattr(ic, "source_stream", None) or stream, [])
        channels = getattr(ic, "source_channels", None)
        out[stream] = [variables[i] for i in channels] if channels is not None else variables
    return out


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


@torch.no_grad()
def eval_flow_loss(
    raw_model,
    eval_loader,
    matcher,
    device,
    *,
    val_seed: int = 1234,
    max_batches: int | None = None,
    loss_mult: dict | None = None,
    chan_w: dict | None = None,
    regression: bool = False,
    mean_spec: dict | None = None,
    mu_spec: dict | None = None,
    prior_spec: dict | None = None,
    ph_spec: dict | None = None,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    """Weighted per-noise-stream FM loss over the val set — the training objective
    evaluated on val data. Iterates ``eval_loader`` (a FIXED, index-addressed val
    loader) to exhaustion; per-sample x0 and flow-time t are seeded by each
    sample's GLOBAL ``idx``, so ``train/flow_loss`` is invariant to
    batch_size/world_size/num_workers and stable across runs. Loaders without
    ``idx`` (the dummy smoke path) fall back to one fixed-seed generator and an
    optional ``max_batches`` cap. Uses the unwrapped model (no DDP collectives).
    Returns ``(mean_loss, valid_cell_count, stream_stats)``. The loss is pooled
    from per-variable valid-cell sums, so partial batches and dropped/empty
    station samples do not get equal weight. ``stream_stats`` carries
    ``{stream: (weighted_squared_error_sum, valid_cell_count)}`` for exact
    cross-rank reduction while preserving the training objective's sum of
    per-stream losses.

    NB the metric is emitted as ``train/flow_loss``, NOT ``val/*`` (renamed
    2026-09-02): it is the TRAINING objective — the masked velocity MSE against the
    FM interpolant, on the LIVE weights — merely evaluated on held-out data. The
    ``val/*`` namespace belongs to the sampled metrics the standalone validator
    produces from a checkpoint's EMA weights (val/mse, skill, struct, CRPS). Under
    val.inline=false the two live in SEPARATE W&B runs sharing one group, and the
    old name made the trainer look like it was reporting validation quality.
    """
    raw_model.eval()
    lm, cw = loss_mult or {}, chan_w or {}
    g_fb = torch.Generator(device=device).manual_seed(int(val_seed))
    totals: dict[str, list[float]] = {}
    fallback_sample_offset = 0
    it = iter(eval_loader)
    for bi, batch in enumerate(tqdm(it, desc="val", colour="green", position=1, leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        if batch is None:
            continue
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        idx = batch.get("idx")
        targets, masks, metadata, cond_streams = split_batch(batch, raw_model)
        # Real validation datasets carry global idx. Dummy loaders use stable
        # encounter order, with no global RNG consumption.
        fgn_idx = (
            idx
            if idx is not None
            else torch.arange(fallback_sample_offset, fallback_sample_offset + next(iter(targets.values())).shape[0])
        )
        fallback_sample_offset += next(iter(targets.values())).shape[0]
        if mu_spec is not None:  # mean_residual: physical obs -> z-scored μ-residual + `mu` stream
            from vernier.mean_residual import mean_residual_batch

            mean_residual_batch(mu_spec, targets, masks, metadata, cond_streams, val=True)
        pm_fm = None
        if ph_spec is not None and ph_spec.get("objective") == "fm":
            # FM physics_mean: ONE mean solve per batch — injects the `pmean` cond stream
            # and serves the as-mean shift below (never a second compute_prior_shift solve).
            pm_fm = phys_mean_cond(ph_spec, batch, cond_streams)
        if prior_spec is not None and prior_spec.get("as_mean"):
            # prior-as-mean: same station-cell target re-centering as the train step,
            # so train/flow_loss tracks the actual training objective.
            _pm = next(iter(targets))
            _mk = masks.get(_pm)
            if _mk is not None:
                _sh = (
                    pm_fm["mean_z"] * prior_spec["as_mean_chan"]
                    if pm_fm is not None
                    else compute_prior_shift(prior_spec, batch, cond_streams)
                )
                targets[_pm] = targets[_pm] - _sh * _mk.float()
        x1 = next(iter(targets.values()))
        if regression:
            # Deterministic baseline: background input (regression_inputs) + constant t,
            # supervise x1 directly (so train/flow_loss is the regressor's masked MSE,
            # comparable across runs).
            t = torch.zeros(x1.shape[0], device=device, dtype=x1.dtype)
            xts = regression_inputs(cond_streams, targets, prior_spec.get("ref_frame") if prior_spec else None)
            sup = targets
        else:
            if idx is not None:
                x0s = _indexed_noise(targets, idx, val_seed, device)
                t = _indexed_time(idx, val_seed, device, x1.dtype)
            else:
                x0s = {
                    k: torch.randn(v.shape, generator=g_fb, device=device, dtype=v.dtype) for k, v in targets.items()
                }
                t = torch.rand(x1.shape[0], generator=g_fb, device=device, dtype=x1.dtype)
            if mean_spec is not None:
                # JOINT mean-residual: rebuild the in-step target with LIVE weights
                # (train/flow_loss tracks the training objective). See the train step.
                from vernier.data.transforms import mean_correct, mean_residualize

                primary = next(iter(targets))
                spec_ev = (
                    mean_spec
                    if mean_spec["baseline"] in ("forecast", "analysis")
                    else {**mean_spec, "baseline": "model"}
                )
                delta0 = mean_delta_baseline(spec_ev, None, raw_model, x0s, batch, metadata, cond_streams, amp=False)
                mu_phys, _ = mean_correct(
                    delta0 if delta0 is not None else 0.0,
                    cond_streams[mean_spec["bg_stream"]].float(),
                    variables=mean_spec["mean_variables"],
                    an_resid_name=mean_spec["an_resid_name"],
                    hrrr_name=mean_spec["bg_stats_name"],
                )
                if (sl_f := mean_spec["fm_slice"]) is not None:
                    mu_phys = mu_phys[:, sl_f]
                targets[primary] = mean_residualize(
                    targets[primary].float(),
                    masks[primary],
                    mu_phys,
                    variables=mean_spec["variables"],
                    resid_name=mean_spec["resid_name"],
                    mode=mean_spec["residual_mode"],
                )
            t, xts, uts = joint_flow(matcher, x0s, targets, t=t)
            sup = uts
        if ph_spec is not None and ph_spec.get("objective") != "fm":
            # PHYSICS MEAN (regression): the same predictor the train step uses, so
            # train/flow_loss keeps tracking the actual training objective (the masked
            # station loss on the DELIVERED field) rather than a bare backbone forward.
            # (FM physics_mean takes the generic velocity path below — the mean is
            # already in cond_streams via pm_fm.)
            ph_prediction = predict_phys_head(
                raw_model,
                targets,
                metadata,
                cond_streams,
                batch,
                ph_spec,
                z=_indexed_fgn_latents(fgn_idx, val_seed, raw_model.fgn_rank, 1, device)
                if model_noise_enabled(raw_model)
                else None,
                dropout_context=evaluation_dropout_context(raw_model, fgn_idx, val_seed, 1, device),
                pyramid_context=model_pyramid_context(raw_model, fgn_idx, val_seed, 1, device),
            )
            preds = list(ph_prediction.get("finals", {next(iter(targets)): ph_prediction["final_z"]}).values())
        else:
            preds = forward_noised(raw_model, xts, t, metadata, cond_streams)
        for k, p in zip(targets, preds):
            target, mask = sup[k], masks[k]
            if p.ndim == target.ndim + 1:
                # FGN retains K even for the single-member flow-loss diagnostic.
                # The MSE helper expects B,C,...: merge K/B, never treat B as C.
                # Pool memberwise errors, NOT error of the ensemble mean.
                members = p.shape[0]
                if mask is not None:
                    mask = mask.expand_as(target).unsqueeze(0).expand(members, *target.shape).flatten(0, 1)
                target = target.unsqueeze(0).expand(members, *target.shape).flatten(0, 1)
                p = p.flatten(0, 1)
            se_sum, valid_count = masked_mse_channel_sums(p.float(), target, mask, weights=cw.get(k))
            acc = totals.setdefault(k, [0.0, 0.0])
            acc[0] += lm.get(k, 1.0) * float(se_sum.sum())
            acc[1] += float(valid_count.sum())
        if mean_spec is not None:
            an_target = batch.get(f"{mean_spec['an_key']}_target")
            if an_target is not None:
                se_sum, valid_count = masked_mse_channel_sums(
                    preds[mean_spec["n_noise"]].float(),
                    an_target.float(),
                    batch.get(f"{mean_spec['an_key']}_target_mask"),
                )
                acc = totals.setdefault("an", [0.0, 0.0])
                acc[0] += mean_spec["lambda_an"] * float(se_sum.sum())
                acc[1] += float(valid_count.sum())
    drain_loader_iter(it)
    raw_model.train()
    stats = {k: (v[0], v[1]) for k, v in totals.items()}
    loss, count = _flow_loss_from_stats(stats)
    return loss, count, stats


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


@contextlib.contextmanager
def ema_weights(raw_model, ema):
    """Temporarily swap the EMA shadow weights into ``raw_model`` (for sampling),
    restoring the live weights afterward. ``EMA.shadow`` holds the floating-point
    subset of the state_dict (see :class:`vernier.ddp.EMA`), so ``strict=False`` is
    correct. ``ema=None`` is a no-op."""
    if ema is None:
        yield
        return
    backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items() if k in ema.shadow}
    raw_model.load_state_dict(ema.shadow, strict=False)
    try:
        yield
    finally:
        raw_model.load_state_dict(backup, strict=False)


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
# Suffixes of the image/perceptual metrics emitted by `masked_sample_metrics` (mask-blind,
# mean-of-batch-means) — used to sieve them from the pooled mse/mae in the same bundle.
_IMG_SUFFIXES = ("psnr", "ssim", "ms_ssim", "lpips", "fwd")


def _sims_img_keys(simg: dict[str, float], pooled: bool) -> dict[str, float]:
    """Remap image metrics from a `masked_sample_metrics` bundle into the `val_sims/`
    group (full-field compare vs the DENSE sim). Only ms_ssim survives the sieve
    (2026-07-22 metric cleanup: psnr duplicates mse, ssim duplicates ms_ssim's role,
    lpips-on-wind never informed a decision — and its net is no longer built). For a
    single-variable sims target the redundant overall is dropped (`pooled` convention)."""
    out: dict[str, float] = {}
    for k, v in simg.items():
        if k.rsplit("/", 1)[-1] != "ms_ssim":
            continue
        if k.count("/") == 1 and not pooled:  # "val/ms_ssim" (overall) vs "val/<var>/ms_ssim"
            continue
        out["val_sims/" + k.removeprefix("val/")] = v
    return out


# ---------------------------------------------------------------------------
# Wind-speed-stratified metrics: physical SPEED error pooled per wind-regime
# STRATUM (scalars, `val_wind/<axis>/wind_speed/<metric>/<Wlll-hhh>`).
#
# Strata (revisited 2026-09-23, wiki/stratification.md): WMO Beaufort force boundaries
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
# THERMO STRATIFICATION (2026-09-23; wiki/stratification.md) — the t2m / td analogue of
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
# TERRAIN STRATIFICATION (2026-09-24; wiki/stratification.md) — the "does the physics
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


NLCD_CLASS_ZARR = "/weka/dfive-default/weather/processed/gridded/nlcd_class_100m_v1016.zarr"


def ensure_landcover_child(cfg: DictConfig) -> tuple[str, ...]:
    """When ``val.landcover_strat.enabled``, make sure the eval-only ``nlcd`` dataset child exists
    (added in place with the default store when the recipe lacks it — old run configs never carry
    it) and return ``("nlcd",)`` for the eval loader's ``extra_keys``; otherwise ``()``. The child
    is never a model input."""
    lc_cfg = OmegaConf.select(cfg, "val.landcover_strat")
    if lc_cfg is None or not bool(lc_cfg.get("enabled", False)):
        return ()
    if OmegaConf.select(cfg, "dataset.datasets.nlcd") is None:
        with open_dict(cfg):
            cfg.dataset.datasets.nlcd = {
                "_target_": "vernier.data.dataset.ZarrDataset",
                "path": str(lc_cfg.get("path", NLCD_CLASS_ZARR)),
                "crs": "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs",
                "chunks": None,
                "x_dim": "x",
                "y_dim": "y",
                "grid_res_m": 100.0,
                # nlcd_class_100m_v1016: rebuilt on the fine lattice, centre labels
                # (make_nlcd_class_zarr.py; wiki/data/grid_registration.md)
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
# Station-NETWORK axis (opt-in val.trainprox_strat.network, owner 2026-11-18): the scored station's network category from its
# station-ID provider (non-mesonet ASOS / AWOS / ISD and NonFedAWOS = airport), on the same identity path as dist / reach.
_PROX_NET_LABELS: tuple[str, ...] = ("airport", "raws", "cwop", "mesowest", "dot", "other")
_PROX_LABELS["net"] = _PROX_NET_LABELS


def station_network(station_id: Any) -> int:
    """Index into :data:`_PROX_NET_LABELS` of a station ID (``Provider:native@cell`` for mesonets, native ID otherwise)."""
    s = str(station_id)
    if ":" not in s:
        return 0
    p = s.split(":", 1)[0]
    if p == "NonFedAWOS":
        return 0
    if p == "RAWS":
        return 1
    if p == "APRSWXNET":
        return 2
    if p == "MesoWest":
        return 3
    if p.endswith("DOT") or p in {"ITD", "KYTC-RWIS", "NEDOR", "CO_E-470"}:
        return 4
    return 5


def trainprox_bands(train_xy: Any, eval_xy: Any) -> tuple[Any, Any, Any, Any]:
    """``(dist_band, reach_band, d_euc_km, d_cheb_km)`` per eval station from its distance to the
    nearest train station (projected metres in, int64 band ids out)."""
    import numpy as np
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(train_xy, dtype=np.float64))
    xy = np.asarray(eval_xy, dtype=np.float64)
    d_e = tree.query(xy, p=2)[0] / 1000.0
    d_c = tree.query(xy, p=np.inf)[0] / 1000.0
    dist = np.digitize(d_e, np.asarray(_PROX_DIST_EDGES_KM[1:]), right=False).astype(np.int64)
    reach = np.digitize(d_c, np.asarray(_PROX_REACH_KM), right=True).astype(np.int64)  # <= edge stays inside
    return dist, reach, d_e, d_c


def build_trainprox_strat(cfg: DictConfig, min_count: float) -> dict | None:
    """The ``trainprox_strat`` spec :func:`eval_sample_metrics` consumes: per raw station position
    (the ``stations_sid`` identity space), the eval split station's ``dist`` / ``reach`` band
    (−1 for stations outside the eval split)."""
    raise NotImplementedError(
        "val.trainprox_strat needs the train and evaluation station coordinates (the station catalogue), "
        "which a materialized release does not hold"
    )


def trainprox_strat_ids(
    sid: torch.Tensor, yx: torch.Tensor, spec: dict, shape: tuple[int, int, int, int]
) -> dict[str, torch.Tensor]:
    """``{axis: (B, 1, T, H, W) int64 band ids}`` placed at each station's cell from the batch's
    post-crop identity pair ``sid`` ``(B, N)`` / ``yx`` ``(B, N, 2)``; every other cell −1."""
    b, t, h, w = shape
    sid = sid.long()
    yx = yx.long()
    ok = (sid >= 0) & (yx[..., 0] >= 0) & (yx[..., 0] < h) & (yx[..., 1] >= 0) & (yx[..., 1] < w)
    flat = (yx[..., 0] * w + yx[..., 1]).clamp(0, h * w - 1)
    bi = torch.arange(b, device=sid.device).unsqueeze(1).expand_as(sid)
    out: dict[str, torch.Tensor] = {}
    for ax, lut in spec["lut"].items():
        band = lut.to(sid.device)[sid.clamp_min(0)]
        sel = ok & (band >= 0)
        g = torch.full((b, h * w), -1, dtype=torch.long, device=sid.device)
        g[bi[sel], flat[sel]] = band[sel]
        out[ax] = g.view(b, 1, 1, h, w).expand(b, 1, t, h, w)
    return out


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
    straight through; a ``u10``/``v10`` pair reduces with ``|(u,v)|`` (the same recipe
    as :func:`derived_ws_loss`'s ``_speed``); anything else returns ``None`` so the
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


# Scale bands of a correction field (val.band_skill), atrous_bands order fine -> coarse with J=6 on
# the 100 m grid: b5 0.2-0.4 km, b4 0.4-0.8, b3 0.8-1.6, b2 1.6-3.2, b1 3.2-6.4, b0 6.4-12.8 km,
# coarse > 12.8 km (the residual). Names follow the coarse-to-fine public order of the band table.
BAND_NAMES = ("b5", "b4", "b3", "b2", "b1", "b0", "coarse")


def band_variant_fields(pred: torch.Tensor, base: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """The fields :func:`band_skill_sums` scores: ``base``, ``full``, and per band of the correction
    ``pred - base`` (:data:`BAND_NAMES`) ``upto/<band>`` (cumulative coarse -> band), ``only/<band>``
    and ``drop/<band>``. PHYSICAL ``(B, C, T, H, W)`` in, same shape out."""
    b, c, t, h, w = pred.shape
    d = (pred - base).float()
    flat = d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    bands = [x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4) for x in atrous_bands(flat, len(BAND_NAMES) - 1)]
    base = base.float()
    fields: list[tuple[str, torch.Tensor]] = [("base", base), ("full", pred.float())]
    cum = base
    for name, bd in reversed(list(zip(BAND_NAMES, bands))):  # coarse -> fine
        cum = cum + bd
        fields.append((f"upto/{name}", cum))
    for name, bd in zip(BAND_NAMES, bands):
        fields.append((f"only/{name}", base + bd))
        fields.append((f"drop/{name}", pred.float() - bd))
    return fields


def _band_strata_vars(variables) -> tuple[str, ...]:
    """Variables the band x strata pools score: every channel but the u10 / v10 components,
    plus the derived wind speed when the pair is present."""
    vs = [v for v in variables if v not in ("u10", "v10")]
    if "u10" in variables and "v10" in variables and _WS_VAR not in vs:
        vs.append(_WS_VAR)
    return tuple(vs)


def band_skill_sums(
    pred: torch.Tensor,
    obs: torch.Tensor,
    base: torch.Tensor,
    mask: torch.Tensor | None,
    variables: list[str],
    fields: list[tuple[str, torch.Tensor]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Per-scale-band attribution of a prediction's skill over a baseline (PHYSICAL tensors
    ``(B, C, T, H, W)``, ``variables`` naming the channels). The correction ``d = pred - base``
    is split into the 7 :data:`BAND_NAMES` bands (they sum back to ``d`` exactly) and scored at the
    station cells ``mask`` for, per band: ``only`` = base + that band, ``drop`` = pred - that band,
    ``upto`` = base + every band from coarse down to it (so ``upto/b5`` == pred); plus ``base``
    and ``full``. Returns ``{"<kind>[/<band>]/<var>": (sum squared error, sum abs error, count)}``,
    including ``wind_speed`` when u10/v10 are present. Skill = 1 - mse(kind) / mse(base).
    ``fields`` reuses a :func:`band_variant_fields` result for the same ``pred`` / ``base``."""
    c = pred.shape[1]
    if fields is None:
        fields = band_variant_fields(pred, base)
    per_var = mask is not None and mask.shape[1] == c
    m_ws = wind_speed_mask(mask, variables)
    s_obs = wind_speed_of(obs.float(), variables)
    out: dict[str, tuple[float, float, float]] = {}
    for kind, f in fields:
        for i, vn in enumerate(variables):
            mi = mask[:, i : i + 1] if (per_var and mask is not None) else mask
            se, ae, _e, cnt = masked_error_sums(f[:, i : i + 1], obs[:, i : i + 1].float(), mi)
            out[f"{kind}/{vn}"] = (float(se), float(ae), float(cnt))
        if s_obs is not None and _WS_VAR not in variables:
            s_f = wind_speed_of(f, variables)
            assert s_f is not None
            se, ae, _e, cnt = masked_error_sums(s_f, s_obs, m_ws)
            out[f"{kind}/{_WS_VAR}"] = (float(se), float(ae), float(cnt))
    return out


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
    """Spread-skill of the MEMBER speeds per wind stratum (2026-11-10): does the ensemble spread follow the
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
    same cases, ``<base>/hrrr/phys/{mae,bias}/<label>`` (owner 2026-11-13: skill by HRRR bucket). With ``ens_mean``
    the ensemble MEAN scored as a point forecast, ``<base>/ens_mean/phys/{bias,mae}/<label>``: the det's
    ``<base>/phys/{bias,mae}/<label>`` on the member mean (owner 2026-11-13: "treat the ens mean to get the same
    buckets as we did for the det"; a probabilistic rescore's own ``<base>/phys/*`` keys score member 0). For wind
    speed ``members`` are member SPEEDS, so the mean is the mean member speed (as val_ens_mean/wind_speed_mean_members).
    ``crps=False`` writes only the ensemble-mean keys (the lead ladder, whose CRPS lives in val_ens_lead_time).
    ``members`` (K, N), ``obs`` / ``hrrr`` / ``ids`` (N,) in physical units; ids -1 are excluded. On the ``obs`` axis
    the outcome selects the cases (improper: it favours over-forecasting the extremes), logged anyway so the ensemble
    sits beside the det's obs-binned MAE (owner 2026-11-13); prefer the ``bg`` axis for skill. _combine_val_metrics
    keeps these for the populated strata (the member-0 bias count floor) like the other keys.
    ``ssr`` (owner 2026-11-14) also pools the spread-skill sums per stratum, ``<base>/{_ens_var,_ensmean_se,_ens_m}/<label>``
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
    """ENSEMBLE-MEAN speed error per wind stratum (2026-11-11, owner): the bias and MAE of the mean member speed,
    ``val_ens_mean/wind_speed_mean_members/<axis>/{bias,mae}/<W>``, on the det's val_wind ladder ``_WS_LABELS``
    (owner 2026-11-13: the same buckets as the bucket twCRPS; Beaufort F0..F10+ with a pooled F8+ before). The
    ensemble-mean counterpart of the member-0 ``val_wind/<axis>/wind_speed/phys/{bias,mae}``.
    ``member_speed`` is ``(K,N)``; ``obs_speed`` and ``strat_speed`` (the observed speed on ``obs``, the raw HRRR
    speed on ``bg``) are ``(N,)`` at the paired station cells. _combine_val_metrics adds the station-hour count
    per stratum (``.../<axis>/count/<W>``) and applies no count floor. Enabled by val.wind_strat.ens_mean_beaufort
    (the train_job rescore). K = 1 is a deterministic forecast, its own ensemble mean: a det rescore reports the same
    keys from its single forecast (2026-11-12, owner: "the buckets should work for deterministic and prob model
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
# resume-proof, since the jsonl is append-only. No 3-D surfaces (removed 2026-07-11).

_LEAD_BUCKETS: tuple[tuple[int, int], ...] = ((1, 6), (7, 12), (13, 18), (19, 24), (25, 36), (37, 48))
_LEAD_LABELS = tuple(f"L{a:02d}-{b:02d}" for a, b in _LEAD_BUCKETS)
_LEAD_MIDS = tuple((a + b) / 2.0 for a, b in _LEAD_BUCKETS)


def _lead_mid_bucket(lead: float) -> int | None:
    """Bucket index when ``lead`` sits in the MIDDLE of one of ``_LEAD_BUCKETS`` (within
    ±width/4 of the bucket midpoint), else None — the viz picks one representative sample
    per bucket at ~mid-lead (e.g. L07-12 accepts leads 8..11)."""
    for i, (a, b) in enumerate(_LEAD_BUCKETS):
        mid, tol = (a + b) / 2.0, max((b - a + 1) / 4.0, 1.0)
        if abs(float(lead) - mid) <= tol:
            return i
    return None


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
    # 2026-09-02 (the val_ens/ rename, wiki/evals.md) — matched separately (both the NEW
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
    ``{val,test}_ens_lead_time/<var>/crps/<Lxx-yy>`` — crps moved here 2026-09-02, the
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
    exposure counters (wiki/metrics.md), IN PLACE — shared by the main train loop and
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
def decoder_impulse_response(
    decoder: torch.nn.Module,
    tokens: torch.Tensor,
    skip: torch.Tensor | None,
    rel: float = 0.5,
    n_dir: int = 4,
    seed: int = 0,
) -> dict:
    """How far one token reaches in the decoded field: perturb the token at a few grid positions
    along random directions (``rel`` x that token's norm) and record the change in the output.
    Returns per position the batch/direction-mean |Δout| map (C, H, W) and one signed example."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = decoder(tokens, skip)
    _b, d, _t, nh, nw = tokens.shape
    pos = [
        (nh // 2, nw // 2),
        (nh // 4, nw // 4),
        (3 * nh // 4, 3 * nw // 4),
        (nh // 4, 3 * nw // 4),
        (3 * nh // 4, nw // 4),
    ]
    out: dict = {"positions": pos, "patch": int(getattr(decoder, "patch", 0)), "abs": [], "signed": []}
    for pi, pj in pos:
        acc = torch.zeros_like(base[0, :, 0], dtype=torch.float32)
        signed = None
        for k in range(n_dir):
            u = torch.randn(d, generator=g).to(tokens.device, tokens.dtype)
            u = u / u.norm()
            tok = tokens.clone()
            nrm = tokens[:, :, :, pi, pj].norm(dim=1, keepdim=True)  # (B, 1, T)
            tok[:, :, :, pi, pj] += rel * nrm * u.view(1, d, 1)
            dlt = (decoder(tok, skip) - base).float()  # (B, C, T, H, W)
            acc += dlt.abs().mean(dim=(0, 2))
            if k == 0:
                signed = dlt[0, :, 0].cpu()
        out["abs"].append((acc / n_dir).cpu())
        out["signed"].append(signed)
    return out


@torch.no_grad()
def _diag_weather(cond_streams: dict, metadata: dict, bg_stream: str, bg_stats_name: str, var_names: list[str]) -> dict:
    """Weather covariates for the internals dump, per sample: the residual background (the HRRR
    forecast/analysis) in PHYSICAL units at its own grid (``bg``, ``(B, C, H_bg, W_bg)``, first frame,
    ``bg_vars``), the tile mean of every ``hrrr_cond`` channel (z-space, ``(B, C)``), and the
    ``hour`` / ``doy`` / ``lead_hour`` metadata when present."""
    from vernier.data.transforms import denormalize

    out: dict = {"bg_vars": list(var_names)}
    bg = cond_streams.get(bg_stream)
    if bg is not None and bg.ndim == 5 and bg.shape[1] == len(var_names):
        out["bg"] = denormalize(bg[:, :, 0].float(), bg_stats_name, list(var_names), dim=1).cpu().half()
    hc = cond_streams.get("hrrr_cond")
    if hc is not None and hc.ndim == 5:
        out["hrrr_cond_mean"] = hc.float().mean(dim=(2, 3, 4)).cpu()
    for k in ("hour", "doy", "lead_hour"):
        v = metadata.get(k)
        if isinstance(v, torch.Tensor) and v.numel():
            out[k] = v.detach().cpu()
    return out


@torch.no_grad()
def decoder_internals(decoder, tokens: torch.Tensor, skip: torch.Tensor | None) -> dict | None:
    """The CovariateDecoder's terms for one batch (fp16, CPU, ``(B*T, ·, H, W)``): ``c``, ``aphi``,
    ``gpf``, ``g``, ``a_rms``, ``phi``, ``prior_fine``, plus two static summaries — ``terrain`` (the
    first static skip channel) and ``static_edge`` (mean gradient magnitude over all static channels,
    where land cover / embedding / terrain change). None for decoders without ``components``."""
    if skip is None or not hasattr(decoder, "components"):
        return None
    comp = decoder.components(tokens, skip)
    t = tokens.shape[2]
    from vernier.models.earthdit import align_frames

    sk = align_frames(skip, t).permute(0, 2, 1, 3, 4).reshape(-1, skip.shape[1], *skip.shape[-2:])
    st = sk.index_select(1, decoder.static_idx.to(sk.device)).float()
    gy = F.pad(st[..., 1:, :] - st[..., :-1, :], (0, 0, 0, 1))
    gx = F.pad(st[..., :, 1:] - st[..., :, :-1], (0, 1, 0, 0))
    out = {k: v.detach().float().cpu().half() for k, v in comp.items()}
    out["terrain"] = st[:, :1].cpu().half()
    out["static_edge"] = (gx.square() + gy.square()).sqrt().mean(1, keepdim=True).cpu().half()
    return out


def coarsen_bicubic_hw(x: torch.Tensor, block_px: int) -> torch.Tensor:
    """Average ``x`` over the last two axes onto a grid of ``block_px`` x ``block_px`` cells, then bicubic-interpolate back to the
    original grid (the coarse-model analogue: the same treatment the 3 km HRRR background gets). The field is mirror-padded to a
    multiple of the block (split evenly on both sides), so every coarse cell is a full block; the output is cropped back. NaN
    cells are zero-filled for the averaging and stay NaN. ``block_px <= 1`` returns ``x`` unchanged."""
    if block_px <= 1:
        return x
    import torch.nn.functional as _F

    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph, pw = (-h) % block_px, (-w) % block_px
    t, lft = ph // 2, pw // 2
    y = torch.nan_to_num(x.float()).reshape(-1, 1, h, w)
    if ph or pw:
        y = _F.pad(y, (lft, pw - lft, t, ph - t), mode="reflect")
    hp, wp = h + ph, w + pw
    c = _F.avg_pool2d(y, kernel_size=block_px, stride=block_px)
    y = _F.interpolate(c, size=(hp, wp), mode="bicubic", align_corners=False)[..., t : t + h, lft : lft + w]
    y = y.reshape(x.shape)
    return torch.where(torch.isnan(x), x, y.to(x.dtype))


@torch.no_grad()
def eval_sample_metrics(
    raw_model,
    eval_loader,
    device,
    *,
    nfe: int,
    max_batches: int | None = None,
    var_names: list[str] | None = None,
    lpips_fn=None,
    image_metrics: bool = True,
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
    normals_spec: dict | None = None,
    sims_spec: dict | None = None,
    ms_ssim_levels: int | None = None,
    regression: bool = False,
    lead_time: bool = False,
    an_baseline_key: str | None = None,
    struct_bands: list[tuple[float, float]] | None = None,
    struct_res_m: float = 100.0,
    mean_spec: dict | None = None,
    mu_spec: dict | None = None,
    prior_spec: dict | None = None,
    ph_spec: dict | None = None,
    station_subset: Any = None,
    loss_mult: dict | None = None,
    chan_w: dict | None = None,
    energy_cfg: DictConfig | None = None,
    wind_strat: dict | None = None,
    thermo_strat: dict | None = None,
    terrain_strat: dict | None = None,
    landcover_strat: dict | None = None,
    trainprox_strat: dict | None = None,
    wind_dir: dict | None = None,
    score_prior: str | None = None,
    diag: dict | None = None,
    exact_bg: bool = False,
    prior_exact_bg: bool = False,
    band_skill: bool = False,
    smooth_res_m: float = 100.0,
    coarsen_m: float = 0.0,
    struct_strata: bool = False,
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
    physical absolute units via ``_to_phys`` — K, m/s — comparable to the sims CRPS
    regardless of the eval-space flags); with a sims target the same members also
    score a full-field ``val_sims/<v>/crps`` vs the dense sim (physical when
    de-residualized) — no extra sampling; ``val/skill`` is derived later from the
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
    from vernier.data.transforms import _upsample_hw, mean_correct, mean_residualize, normalize_like, residual_to_absolute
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
    multi_temp = ph_spec is not None and (ph_spec.get("temperature") or {}).get("mode") == "multi_xt"
    recon_vars = ["u10", "v10", "t2m", "td"] if multi_temp else (var_names or ["t2m", "td", "u10", "v10"])
    # Physical units break PSNR/SSIM/LPIPS ([-1,1] assumption); skip them there.
    img_metrics = image_metrics and not denormalize
    # mean_residual is residual-like everywhere below. TWO μ flavors share the mode
    # (mutually exclusive): the JOINT mean head — the per-batch block swaps the funnel
    # background to μ̃ (z-scored) and the target to the in-step residual — and the
    # FROZEN regressor (mu_spec) — the per-batch μ field (physical) rides `_mu_cell`
    # and replaces the background below with hrrr_normalized=False.
    resid_like = target_mode in ("residual", "mean_residual")
    _mu_cell: dict[str, torch.Tensor | None] = {"abs": None}
    # exact_bg (val.exact_bg / hrrr_registered): the batch's `bg_lift` — the baseline the loader
    # ACTUALLY subtracted to form the residual target (physical, target grid) — replaces a second
    # upsample of the cropped coarse stream for de-residualizing obs / predictions and as the
    # HRRR baseline, so the round trip is exact (see vernier.data.transforms.lift_halo).
    _exact_cell: dict[str, torch.Tensor | None] = {"abs": None}
    offline_prior = False  # a prediction_provider batch that ships its own `offline_prior_residual` (Searchlight)

    def _bg(hrrr: torch.Tensor | None) -> tuple[torch.Tensor | None, bool]:
        """(background, background-is-z-scored) for the de-residualization: the exact loader
        baseline when exact_bg, else the frozen-μ field (already physical) when it rode this
        batch, else the z-scored conditioner (which the joint flavor has already swapped to μ̃)."""
        if _exact_cell["abs"] is not None:
            return _exact_cell["abs"], False
        if _mu_cell["abs"] is not None:
            return _mu_cell["abs"], False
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
            recon_vars[:2] if multi_temp else recon_vars,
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
    # train_job sets val.wind_strat.ens_mean_beaufort; 2026-11-11 owner).
    ws_ens_bf = ws_on and bool(wind_strat and wind_strat.get("ens_mean_beaufort", False))
    # Wind direction report (val_wind/dir/*, val_wind/vwd/*): independent of the stratified
    # ladder, same physical-units gate. Scored only where the observed speed clears
    # `min_speed` (m/s, default 1.6 = the paper's direction cohort) — direction is undefined in calm, knot-quantised
    # below that.
    from vernier.dir_crps import DIR_MIN_OBS_SPEED

    wd_on = bool(wind_dir and wind_dir.get("enabled", True) and ((not resid_like) or de_residualize))
    wd_min = float(wind_dir.get("min_speed", DIR_MIN_OBS_SPEED)) if wind_dir else DIR_MIN_OBS_SPEED
    # Thermo (t2m / td) stratification — same gate logic as wind: physical ABSOLUTE units
    # are required, so a residual target needs de_residualize + a background.
    ts_on = bool(thermo_strat and thermo_strat.get("enabled", True) and ((not resid_like) or de_residualize))
    ts_axes = tuple(thermo_strat.get("axes", ("bg", "obs"))) if thermo_strat else ()
    # Terrain (elevation-anomaly) stratification — same physical-units gate; single `dh` axis.
    tr_on = bool(terrain_strat and terrain_strat.get("enabled", True) and ((not resid_like) or de_residualize))
    lc_on = bool(landcover_strat and landcover_strat.get("enabled", True) and ((not resid_like) or de_residualize))
    tp_on = bool(trainprox_strat and trainprox_strat.get("enabled", True) and ((not resid_like) or de_residualize))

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
        (placement). MSE = bias² + (σ_p−σ_r)² + 2σ_pσ_r(1−ρ). See wiki/evals.md."""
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

    # Physical-space sims matching monitor (mean_residual phys-only): the val twin
    # of the train div/curl matching term, availability-masked.
    _cd_op = CurlDivLoss().to(device) if (sims_spec is not None and sims_spec.get("space") == "physical") else None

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
        if diag is not None and bi >= int(diag.get("batches", 8)):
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
        # mean_residual: frozen-μ forward on the UNTILED batch (reused for every CRPS
        # member below), target rewritten physical→z-residual with the station mask
        # (the target must match training).
        mu_abs: torch.Tensor | None = None
        if mu_spec is not None:
            from vernier.mean_residual import mean_residual_batch

            mu_abs = mean_residual_batch(mu_spec, targets, masks, metadata, cond_streams, val=True)
        _mu_cell["abs"] = mu_abs
        x1 = targets[primary]
        # Pack the deterministic sample (member 0 — noise/metrics bit-identical to the
        # old single pass) AND every CRPS member into ONE batched euler_sample: stack
        # per-member noise on the batch dim, tile the conditioning/metadata to match.
        # The forward batch is B_sub*E (= val.batch_size); members are sliced back out.
        # member 0 doubles as a CRPS member (the dedicated pass is gone), so val/crps
        # uses members {0..E-1} (was {1..M}) — an unbiased reshuffle; pointwise unchanged.
        # Ordinary regressors have no ensemble. FGNEarthDiT is the exception: its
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
                pyramid_context=model_pyramid_context(raw_model, fgn_idx, val_seed, E, device),
                corrections_out=ph_corr,
            )
            if ph_spec is not None and ph_spec.get("objective") != "fm"
            else (regress_predict if regression else euler_sample)
        )
        clean_harvest: list[torch.Tensor] = []  # joint-mean Δ̂, harvested from the first euler forward
        _diag_hook = None
        _cds_d = getattr(raw_model, "conv_decoders", None)
        # val.diag.internals: capture the decoder inputs on every dumped batch (the last forward
        # wins = the delivered prediction) and dump the covariate decoder's terms (see below).
        _want_int = (
            diag is not None
            and bool(diag.get("internals"))
            and bi < int(diag.get("batches", 8))
            and _cds_d is not None
            and len(_cds_d) > 0
            and hasattr(_cds_d[0], "components")
        )
        if (
            diag is not None
            and (_want_int or (diag.get("impulse") and bi == 0))
            and _cds_d is not None
            and len(_cds_d) > 0
        ):

            def _cap(_m, args, _o):  # the decoder's inputs: tokens (B, dim, T, nH, nW) and the 100 m skip
                diag["_dec_in"] = (
                    args[0].detach(),
                    args[1].detach() if len(args) > 1 and args[1] is not None else None,
                )

            _diag_hook = _cds_d[0].register_forward_hook(_cap)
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
        if _diag_hook is not None and diag is not None and _cds_d is not None:
            _diag_hook.remove()
            if "_dec_in" in diag and _want_int:
                diag["_internals"] = decoder_internals(_cds_d[0], *diag["_dec_in"])
            if "_dec_in" in diag and diag.get("impulse") and bi == 0:
                diag["impulse_out"] = decoder_impulse_response(_cds_d[0], *diag["_dec_in"])
            diag.pop("_dec_in", None)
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
        # The same correction averaged over the E members (2026-10-29): feeds val_ens_mean/<var>/imprint2/*, the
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
        if multi_temp:
            # Join only AFTER inference and wind-mean add-back. Both architectures
            # then share physical reconstruction, masks, CRPS, spread/skill and
            # structural diagnostics, including the ensemble-mean product.
            from vernier.temperature_targets import temperature_base, temperature_shift

            for key in (primary, "xt_temp"):
                if masks[key] is not None:
                    masks[key] = masks[key].expand_as(targets[key])
            temp_target = targets.pop("xt_temp")
            temp_mask = masks.pop("xt_temp")
            if masks[primary] is None and temp_mask is None:
                joined_mask = None
            else:
                wind_mask = masks[primary]
                joined_mask = torch.cat(
                    [
                        wind_mask if wind_mask is not None else torch.ones_like(x1, dtype=torch.bool),
                        temp_mask if temp_mask is not None else torch.ones_like(temp_target, dtype=torch.bool),
                    ],
                    dim=1,
                )
            masks[primary] = joined_mask
            targets[primary] = x1 = torch.cat([x1, temp_target], dim=1)
            gen_fe = torch.cat([gen_fe, corr_m0.get("xt_temp", member_gens[0]["xt_temp"])], dim=1)
            if gen_fe_mem is not None:
                gen_fe_mem = torch.cat([gen_fe_mem, _members("xt_temp")], dim=2)
                gen_fe_ens = gen_fe_mem.mean(0)
            gen_fe_total = torch.cat([gen_fe_total, member_gens[0]["xt_temp"]], dim=1)
            for mg in member_gens:
                mg[primary] = torch.cat([mg[primary], mg.pop("xt_temp")], dim=1)
            if _rp is not None:
                # the temperature mean's own prior-only baseline: bicubic, or the thermo prior
                _t_shift = temperature_shift(ph_spec, batch, cond_streams)
                _rp = torch.cat([_rp, temperature_base(ph_spec, temp_target, _t_shift)], dim=1)
        if score_prior is not None:
            # Score the PHYSICS PRIOR (interp + prior, no model) as if it were the prediction,
            # so it gets every metric family the model gets (pointwise, struct, strata, dir).
            # 'lowpass' drops the prior's two finest à-trous octaves (200-800 m, the
            # val_lowpass band) first: full vs lowpass = what the prior's fine band is worth.
            if _rp is None:
                raise ValueError("val.score_prior needs a physics prior in the config")
            if exact_bg and not prior_exact_bg and not offline_prior:
                # the prior was built on the re-lifted background but would be de-residualized on bg_lift
                raise ValueError("val.score_prior with val.exact_bg needs hrrr_registered (the prior's own baseline)")
            _sp = _rp
            if score_prior == "lowpass":
                _b, _c, _t, _h, _w = _rp.shape
                _sp = atrous_bands(_rp.reshape(_b * _c * _t, 1, _h, _w), 2)[-1].reshape(_b, _c, _t, _h, _w)
            for _mg in member_gens:
                _mg[primary] = _sp
            gen_fe = gen_fe_total = _sp
            if gen_fe_ens is not None:
                gen_fe_ens, gen_fe_mem = _sp, None
        if gen_fe_mem is not None:
            # val_ens/<var>/spread_local_frac (2026-10-29): the share of the member-deviation energy (member − ensemble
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
        if diag is not None:
            # Raw correction Δ (model z-space; under as-mean = obs − prior) + the prior residual, per
            # fixed val index, so shifted-crop passes can be matched sample by sample.
            diag.setdefault("out", []).append(
                {
                    "bi": bi,
                    "idx": idx.detach().cpu() if torch.is_tensor(idx) else None,
                    "delta": gen_fe_total.detach().float().cpu().half(),
                    "prior": _rp.detach().float().cpu().half() if _rp is not None else None,
                    "mask": masks[primary].detach().cpu().bool(),
                    "internals": diag.pop("_internals", None),
                    "weather": _diag_weather(cond_streams, metadata, bg_stream, bg_stats_name, recon_vars)
                    if diag.get("internals")
                    else None,
                }
            )
        gens = member_gens[0]  # member 0 == the old single-sample draw (pointwise/image metrics unchanged)
        # FiLM decoder diagnostic: the ConvTokenDecoder's film branch records, on its last
        # forward, the RMS of the multiplicative term tanh(gamma) * x and of the additive term
        # beta (a pattern from the static skip alone). Averaged over val batches as
        # val/decoder/film/{x_rms,gamma_x_rms,beta_rms,beta_frac}; beta_frac is beta's share.
        _cds = getattr(raw_model, "conv_decoders", None)
        if _cds is not None and len(_cds) > 0 and getattr(_cds[0], "film_stats", None):
            for _fk, _fv in _cds[0].film_stats.items():
                _add(f"val/decoder/film/{_fk}", float(_fv), 1.0)
        gen = gens[primary]
        hrrr = cond_streams.get(bg_stream)  # residual background (stations: "hrrr"; forecast: "forecast")
        if multi_temp and hrrr is not None:
            hrrr = torch.cat([hrrr, cond_streams["hrrr_temp"]], dim=1)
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
        if exact_bg and (mean_spec is not None or mu_spec is not None):
            raise ValueError("exact_bg is not supported with the joint-mean / frozen-mu (mean_residual) recipes")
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
        # per-head breakout (both μ flavors, unified 2026-07-23).
        mu_z_ev: torch.Tensor | None = None
        hrrr_raw = hrrr
        hrrr_full = hrrr  # full mean-variable channel set (uv master: 4ch); funnels below use FM slices
        sl_m = mean_spec["fm_slice"] if mean_spec is not None else None
        if mean_spec is not None and clean_harvest and hrrr is not None:
            delta_ev = clean_harvest[0][:B_sub].float()  # xt/t-invariant ⇒ identical across members
            mu_phys_ev, mu_z_ev = mean_correct(
                delta_ev,
                hrrr,  # still the full/raw background here (reassigned to μ̃ just below)
                variables=mean_spec["mean_variables"],
                an_resid_name=mean_spec["an_resid_name"],
                hrrr_name=bg_stats_name,
            )
            if sl_m is not None:
                mu_phys_ev, mu_z_ev = mu_phys_ev[:, sl_m], mu_z_ev[:, sl_m]
            hrrr = mu_z_ev
            targets[primary] = mean_residualize(
                targets[primary].float(),
                mask,
                mu_phys_ev,
                variables=recon_vars,
                resid_name=residual_stats_name,
                mode=residual_mode,
            )
            x1 = targets[primary]
        if sl_m is not None:  # FM ⊂ mean vars: every funnel/baseline below sees FM channels only
            if hrrr_raw is not None:
                hrrr_raw = hrrr_raw[:, sl_m]
            if hrrr is not None and mu_z_ev is None:
                hrrr = hrrr[:, sl_m]
        if coarsen_m > 0:
            # Spatial smoothing sensitivity (owner 2026-11-18; rescore-only): every metric below scores the prediction after
            # val.coarsen_m (average onto coarse cells of that size, bicubic back to the grid), in PHYSICAL units (u10 / v10 as components, so speed and direction follow). _to_phys is
            # affine in the model tensor, so the smoothed field maps back exactly: t' = t + (S(p) - p) / a.
            # Placed AFTER this batch's exact background (_exact_cell) and frame selection are set: _to_phys reads them, and
            # before 2026-11-19 it read the PREVIOUS batch's background (wrong field; crashed on a smaller last batch).
            _p0 = _to_phys(gen.float(), hrrr)
            _a = _to_phys(gen.float() + 1.0, hrrr) - _p0
            _blk = int(round(float(coarsen_m) / float(smooth_res_m)))
            if abs(_blk * float(smooth_res_m) - float(coarsen_m)) > 1e-6:
                raise ValueError(f"val.coarsen_m={coarsen_m} must be a multiple of the {smooth_res_m} m grid")
            _ps = coarsen_bicubic_hw(_p0, _blk)
            gen = (gen.float() + (_ps - _p0) / torch.where(_a.abs() > 1e-12, _a, torch.ones_like(_a))).to(gen.dtype)
            gens[primary] = gen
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
            if normals_spec is not None and normals_spec["stream"] == k:
                # Derived-normals fidelity: decode generated + true elevation with
                # the same operator (operator-consistent, unit-norm bounded).
                dec = normals_spec["decode"]
                se, ae, _e, cnt = masked_error_sums(dec(gens[k].float()), dec(targets[k].float()))
                _add(f"val/{k}/normals/mse", se, cnt)
                _add(f"val/{k}/normals/mae", ae, cnt)
        # Pooled pointwise: prediction (+ per-var bias) and the just-use-background baseline.
        _accum_pointwise("val/", pred_e, obs_e, mask, with_bias=True)
        _accum_lead("", pred_e, obs_e, mask)
        # Low-pass rescoring: score the delivered field without its two finest à-trous octaves
        # (200-800 m on the 100 m grid, the fineband_bg / bullseye_ratio band) at the same
        # station cells. _combine derives val_lowpass/<var>/skill/<fc|an> and
        # val/<var>/fineband_gain = skill(full) - skill(low-passed): > 0 means the fine band
        # carries information the stations confirm. Skipped on tiny (dummy) grids.
        if min(int(pred_e.shape[-2]), int(pred_e.shape[-1])) >= 16:
            _b, _c, _t, _h, _w = pred_e.shape
            _lp = atrous_bands(pred_e.float().reshape(_b * _c * _t, 1, _h, _w), 2)[-1].reshape(_b, _c, _t, _h, _w)
            _accum_pointwise("val_lowpass/", _lp, obs_e, mask, with_bias=False)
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
        if an_baseline_key is not None and (an := batch.get(an_baseline_key)) is not None:
            # A multi-hour coarse window ships the an_ref child at every valid hour; the
            # single-frame prediction is scored against its reference frame (like the hrrr bg).
            from vernier.data.fm_loader import select_frames

            _ref_an = prior_spec.get("ref_frame") if prior_spec is not None else ref_frame
            an_src = select_frames(an.float(), int(gen.shape[-3]), _ref_an)
            if (an_m2 := batch.get(f"{an_baseline_key}_mask")) is not None:
                an_m2 = select_frames(an_m2, int(gen.shape[-3]), _ref_an)
                an_ok = an_m2.flatten(-2).all(-1)[..., None, None]  # (B,C,T,1,1) plane validity
        elif (
            mean_spec is not None
            and hrrr_full is not None
            and (an_t := batch.get(f"{mean_spec['an_key']}_target")) is not None
        ):
            _, an_src = mean_correct(
                an_t.float(),
                hrrr_full,
                variables=mean_spec["mean_variables"],
                an_resid_name=mean_spec["an_resid_name"],
                hrrr_name=bg_stats_name,
                mode=residual_mode,
            )
            if (an_m2 := batch.get(f"{mean_spec['an_key']}_target_mask")) is not None:
                an_ok = an_m2.flatten(-2).all(-1)[..., None, None]
        if sl_m is not None and an_src is not None and mean_spec is not None:
            an_src = an_src[:, sl_m]
            if an_ok is not None and an_ok.shape[1] == len(mean_spec["mean_variables"]):
                an_ok = an_ok[:, sl_m]
        if an_ok is not None:
            _add("diag/an_missing_frac", float((~an_ok).sum()), float(an_ok.numel()))
        # the analysis reference in physical units, likewise once per batch
        an_raw_p = _bg_phys(an_src, hw_g) if an_src is not None else None
        if an_baseline_key is not None and batch.get(f"{an_baseline_key}_lift") is not None:
            an_raw_p = batch[f"{an_baseline_key}_lift"].float()  # Searchlight ships the lifted analysis itself
        if prior_exact_bg and an_src is not None and an_baseline_key is not None:
            # hrrr_registered: lift the analysis with its registered halo, like bg_lift
            # (hrrr_lift: single_step: read its `_fine` field, already on the target grid).
            _anf = batch.get(f"{an_baseline_key}_fine")
            _anh = batch.get(f"{an_baseline_key}_halo")
            if isinstance(_anf, torch.Tensor) or isinstance(_anh, torch.Tensor):
                if isinstance(_anf, torch.Tensor):
                    if tuple(_anf.shape[-2:]) != tuple(hw_g):
                        raise ValueError(f"{an_baseline_key}_fine is {tuple(_anf.shape[-2:])}, scored grid is {hw_g}")
                    an_raw_p = _anf.float()[:, : len(recon_vars)]
                elif isinstance(_anh, torch.Tensor):
                    from vernier.data.transforms import lift_halo

                    _halo = (int(_anh.shape[-1]) - int(an_src.shape[-1])) // 2
                    an_raw_p = lift_halo(_anh.float()[:, : len(recon_vars)], _halo, hw_g, residual_mode)
                # The halo patch ships the whole multi-hour window: score its reference frame, like an_src.
                from vernier.data.fm_loader import select_frames

                _ref = prior_spec.get("ref_frame") if prior_spec is not None else ref_frame
                if an_raw_p is not None:
                    an_raw_p = select_frames(an_raw_p, int(gen.shape[-3]), _ref)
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
        # val.band_skill fields (base / full / upto / only / drop), built once per batch and shared by
        # the pointwise band skill, the per-band struct corr and the band x strata pools below.
        _band_fields: list[tuple[str, torch.Tensor]] | None = None
        # (family, labels, per-cell stratum ids, variables) registered by each strata ladder below.
        _band_strata: list[tuple[str, tuple[str, ...], torch.Tensor, tuple[str, ...]]] = []
        if (
            band_skill
            and mask is not None
            and bg_raw_p is not None
            and min(gen_phys.shape[-2:]) > 2 ** (len(BAND_NAMES))
        ):
            _band_fields = band_variant_fields(gen_phys, bg_raw_p)
            # val.band_skill: which scales of the correction (prediction - HRRR baseline) the stations
            # confirm — per band "only" / "drop" / "upto", physical units, skill vs val_band/base.
            for _k, (_se, _ae, _cnt) in band_skill_sums(
                gen_phys, obs_phys, bg_raw_p, mask, list(recon_vars), fields=_band_fields
            ).items():
                _add(f"val_band/{_k}/mse", _se, _cnt)
                _add(f"val_band/{_k}/mae", _ae, _cnt)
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
        # primary-target image metrics in the 2026-07-22 hygiene pass. Likewise the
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
                    _band_strata.append(("wind_bg", _WS_LABELS, ids_bg, (_WS_VAR,)))
                    _accum_wind("bg", ids_bg, s_gen, s_obs, m_ws)
                    _accum_wind("bg", ids_bg, s_bg, s_obs, m_ws, tag="hrrr/")  # skill_fc fuel
            if "obs" in ws_axes:
                # The obs axis pools model AND raw-HRRR errors in bins of the OBSERVED speed: per-bin skill_fc and
                # HRRR's own bias (paper Figure 3d/e, owner 2026-11-12 "update d to also use observations"). Read the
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
        # Wind direction + VWD (val_wind/dir/*, val_wind/vwd/*; wiki/stratification.md). The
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
        _ts_ok = ts_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        if _ts_ok:
            _pvm = mask.shape[1] == gen_phys.shape[1]
            _bg_all = bg_raw_p if "bg" in ts_axes else None
            for _vn in _THERMO_STRATA:
                if _vn not in recon_vars:
                    continue
                _i = recon_vars.index(_vn)
                _edges, _labels, _ = _THERMO_STRATA[_vn]
                p_v, o_v = gen_phys[:, _i : _i + 1].float(), obs_phys[:, _i : _i + 1].float()
                m_v = (mask[:, _i : _i + 1] if _pvm else mask[:, :1]).bool()
                if _bg_all is not None:
                    b_v = _bg_all[:, _i : _i + 1].float()
                    ids_bg = _scalar_bucket_ids(b_v - 273.15, _edges)
                    _band_strata.append(("thermo_bg", _labels, ids_bg, (_vn,)))
                    accum_scalar_strata(_add, f"{_THERMO_NS}/bg/{_vn}", _labels, ids_bg, p_v, o_v, m_v)
                    accum_scalar_strata(_add, f"{_THERMO_NS}/bg/{_vn}", _labels, ids_bg, b_v, o_v, m_v, tag="hrrr/")
                if "obs" in ts_axes:  # model + raw-HRRR errors in bins of the OBSERVED value (as the wind obs axis)
                    ids_obs = _scalar_bucket_ids(o_v - 273.15, _edges)
                    accum_scalar_strata(_add, f"{_THERMO_NS}/obs/{_vn}", _labels, ids_obs, p_v, o_v, m_v)
                    if bg_raw_p is not None:
                        b_o = bg_raw_p[:, _i : _i + 1].float()
                        accum_scalar_strata(
                            _add, f"{_THERMO_NS}/obs/{_vn}", _labels, ids_obs, b_o, o_v, m_v, tag="hrrr/"
                        )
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
            _band_strata.append(("terrain_dh", _DH_LABELS, ids_dh, _band_strata_vars(recon_vars)))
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
                _band_strata.append((f"landcover_{_ax}", _LC_LABELS, _ids, _band_strata_vars(recon_vars)))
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
        # val.band_skill x strata (val_band_strata/<family>/<kind>/<var>/*/<label>): the base / full /
        # upto / only fields pooled by the SAME per-cell strata ids as the ladders above, so per
        # stratum skill = 1 - mse(kind) / mse(base) (full == the ladder's own skill_fc). The drop
        # variants are left out (they mirror only); u10 / v10 are scored as wind speed only.
        if _band_fields is not None and _band_strata and mask is not None:
            _pvm_b = mask.shape[1] == gen_phys.shape[1]
            s_obs_b = wind_speed_of(obs_phys, recon_vars)
            m_ws_b = wind_speed_mask(mask, recon_vars) if s_obs_b is not None else None
            for _kind, _fld in _band_fields:
                if _kind.startswith("drop/"):
                    continue
                s_fld = wind_speed_of(_fld, recon_vars) if s_obs_b is not None else None
                for _fam, _labels_b, _ids_b, _vns in _band_strata:
                    for _vn in _vns:
                        if _vn == _WS_VAR:
                            if s_fld is None or s_obs_b is None:
                                continue
                            p_v, o_v, m_v = s_fld, s_obs_b, m_ws_b
                        elif _vn in recon_vars:
                            _i = recon_vars.index(_vn)
                            p_v, o_v = _fld[:, _i : _i + 1], obs_phys[:, _i : _i + 1].float()
                            m_v = (mask[:, _i : _i + 1] if _pvm_b else mask[:, :1]).bool()
                        else:
                            continue
                        accum_scalar_strata(
                            _add, f"val_band_strata/{_fam}/{_kind}/{_vn}", _labels_b, _ids_b, p_v, o_v, m_v
                        )
        # DISTANCE-TO-TRAIN STRATIFICATION (val_trainprox/<dist|reach>/*; see _TRAINPROX_NS). Bands
        # ride the batch's post-crop station identities, so the sample list is unchanged; scored
        # station cells that carry no identity are counted in val_trainprox/unassigned_frac.
        _tp_ok = tp_on and mask is not None and ((not resid_like) or _bg(hrrr)[0] is not None)
        _tp_sid, _tp_yx = batch.get("stations_sid"), batch.get("stations_yx")
        if _tp_ok and _tp_sid is not None and _tp_yx is not None and int(_tp_sid.shape[0]) == int(gen.shape[0]):
            assert trainprox_strat is not None  # tp_on implies a spec
            _shape_t = (int(gen.shape[0]), int(gen.shape[2]), int(gen.shape[-2]), int(gen.shape[-1]))
            ids_tp = trainprox_strat_ids(_tp_sid.to(gen.device), _tp_yx.to(gen.device), trainprox_strat, _shape_t)
            _pvm_t = mask.shape[1] == gen_phys.shape[1]
            _bg_t = bg_raw_p
            _scored = mask.bool().any(dim=1, keepdim=True)
            _ids_any = ids_tp["dist"] if "dist" in ids_tp else ids_tp["net"]  # every axis tags the same station cells
            _add(
                f"{_TRAINPROX_NS}/unassigned_frac",
                float((_scored & (_ids_any < 0)).sum()),
                float(_scored.sum()),
            )
            s_obs_t = wind_speed_of(obs_phys, recon_vars)
            s_gen_t = wind_speed_of(gen_phys, recon_vars) if s_obs_t is not None else None
            s_bg_t = wind_speed_of(_bg_t, recon_vars) if (s_obs_t is not None and _bg_t is not None) else None
            m_ws_t = wind_speed_mask(mask, recon_vars) if s_obs_t is not None else None
            for _ax, _ids in ids_tp.items():
                _labs = _PROX_LABELS[_ax]
                for _i, _vn in enumerate(recon_vars):
                    p_v, o_v = gen_phys[:, _i : _i + 1].float(), obs_phys[:, _i : _i + 1].float()
                    m_v = (mask[:, _i : _i + 1] if _pvm_t else mask[:, :1]).bool()
                    _base = f"{_TRAINPROX_NS}/{_ax}/{_vn}"
                    accum_scalar_strata(_add, _base, _labs, _ids, p_v, o_v, m_v)
                    if _bg_t is not None:
                        accum_scalar_strata(
                            _add, _base, _labs, _ids, _bg_t[:, _i : _i + 1].float(), o_v, m_v, tag="hrrr/"
                        )
                if s_obs_t is not None and s_gen_t is not None:
                    _base = f"{_TRAINPROX_NS}/{_ax}/{_WS_VAR}"
                    accum_scalar_strata(_add, _base, _labs, _ids, s_gen_t, s_obs_t, m_ws_t)
                    if s_bg_t is not None:
                        accum_scalar_strata(_add, _base, _labs, _ids, s_bg_t, s_obs_t, m_ws_t, tag="hrrr/")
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
        # IMPRINT monitor (2026-10-22, wiki/imprint.md): share of the correction's fine-band energy (2 finest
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
        # IMPRINT v2 (2026-10-22 reviews): per-tile lifts on EMBEDDING-ONLY edges (not terrain, not NLCD z0), flat-tile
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
            _uvi: tuple[int, int] = (
                (int(prior_spec["uv_idx"][0]), int(prior_spec["uv_idx"][1]))
                if prior_spec is not None and "uv_idx" in prior_spec
                else (2, 3)
            )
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
        # Per-head breakout — UNIFIED across the two μ flavors (2026-07-23): the
        # deterministic mean product (joint: U(μ̃) from the co-trained head; frozen:
        # the mu_ckpt regressor's μ — the former val/*/skill_mu family) and the
        # composed sample are BOTH scored against STATION OBS in PHYSICAL units as
        # val_mean/* and val_fm/* — mae per var plus skill vs the raw-forecast AND
        # analysis baselines (`_mse*` fuels; _combine derives skill/{fc,an} + the
        # cross-variable mean and pops them). The an ratios pool ONLY analysis-valid
        # cells (numerator and denominator share the mask).
        head_mu_p: torch.Tensor | None = None
        hw_e = (int(gen.shape[-2]), int(gen.shape[-1]))
        if mean_spec is not None and mu_z_ev is not None:
            head_mu_p = _bg_phys(mu_z_ev, hw_e)
        elif mu_spec is not None and mu_abs is not None:
            head_mu_p = mu_abs.float()  # already physical, on the target grid (compat-checked)
        if head_mu_p is not None and mask is not None:
            mu_p = head_mu_p
            fc_p = bg_raw_p
            an_p = an_raw_p
            m_an = None
            if an_p is not None:
                m_an = mask.bool() if an_ok is None else mask.bool() & an_ok
            for grp, pred_p in (("val_mean", mu_p), ("val_fm", gen_phys)):
                per_var_g = mask.shape[1] == pred_p.shape[1]
                for i, vn in enumerate(recon_vars):
                    mi = mask[:, i : i + 1] if per_var_g else mask
                    se, ae, _e1, cnt = masked_error_sums(pred_p[:, i : i + 1], obs_phys[:, i : i + 1], mi)
                    _add(f"{grp}/{vn}/phys/mae", ae, cnt)
                    _add(f"{grp}/{vn}/_mse", se, cnt)
                    if fc_p is not None:
                        se_fc, _a2, _e2, cnt_fc = masked_error_sums(fc_p[:, i : i + 1], obs_phys[:, i : i + 1], mi)
                        _add(f"{grp}/{vn}/_mse_fc", se_fc, cnt_fc)
                    if an_p is not None and m_an is not None:
                        mi_an = m_an[:, i : i + 1] if m_an.shape[1] == pred_p.shape[1] else m_an
                        se_ao, _a3, _e3, cnt_ao = masked_error_sums(pred_p[:, i : i + 1], obs_phys[:, i : i + 1], mi_an)
                        se_an, _a4, _e4, cnt_an = masked_error_sums(an_p[:, i : i + 1], obs_phys[:, i : i + 1], mi_an)
                        _add(f"{grp}/{vn}/_mse_ao", se_ao, cnt_ao)
                        _add(f"{grp}/{vn}/_mse_an", se_an, cnt_an)
        # Physical sim on the recon-var channel layout (wind channels only) for the
        # structure-function diagnostic; set inside the sims block when de-residualized.
        struct_sim_full: torch.Tensor | None = None
        struct_sim_ch: list[int] | None = None
        # Dense sims (WindNinja) target — wind-only (single var -> per-var only):
        #   (b) val_sims/<v>/nse : DENSE skill vs the sim's OWN variance, 1 - MSE(model,sims)/Var(sims)
        #       — how much of the dense WindNinja field the model reproduces (sims = truth).
        #   (c) val_sims/[<v>/]ms_ssim : full-field texture compare of the model's dense output
        #       to the DENSE sim (not the sparse stations) — see the block below.
        #   (d) val_sims/<v>/crps : ensemble CRPS vs the dense sim, from the SAME members as
        #       val/<var>/crps (no extra sampling), full-field (no station mask).
        # No HRRR baseline here — Set 1 (val/<v>/skill, all vars) already covers "vs interpolated HRRR".
        if sims_spec is not None and sims_spec.get("space") == "physical" and sims_spec["key"] in batch:
            # mean_residual phys-only sims (stage 3): the child ships PHYSICAL m/s
            # plus a per-sample availability mask (the WindNinja store covers CA+OR
            # tiles only) — score the absolute reconstruction against it where data
            # exists. val/sims_avail_frac is the coverage monitor: it quantifies how
            # much of the val set the matching term actually touches.
            sidx, svars = sims_spec["idx"], sims_spec["vars"]
            ref_p = batch[sims_spec["key"]].float()
            avail = batch.get(sims_spec["avail_key"])
            av = avail.bool() if avail is not None else torch.ones_like(ref_p[:, :1], dtype=torch.bool)
            mdl_p = gen_phys[:, sidx]
            from vernier.derived_metrics import derived_dense_metric_sums

            d_dense = derived_dense_metric_sums(
                (_to_phys(mg[primary].float(), hrrr)[:, sidx] for mg in member_gens) if do_crps else [mdl_p],
                ref_p,
                av,
                svars,
            )
            for key, (num, count) in d_dense.items():
                _add(key, num, count)
            _accum_pointwise("val_sims/", mdl_p, ref_p, av, True, var_names=svars, pooled=len(svars) > 1)
            _add("val/sims_avail_frac", float(av.float().sum()), float(av.numel()))
            if _cd_op is not None:
                # r̃-units (÷s) so this is the direct val twin of the train matching term
                # (μ cancels in the difference; gain-free — it monitors the actual sims match)
                cd = _cd_op((mdl_p - ref_p) / sims_spec["s_uv"], mask=av[:, 0].float())
                _add("val_sims/curl_div", float(cd.sum()), float(cd.numel()))
            # Banded phase/amplitude split vs the dense sim — FULLY-covered samples
            # only (partial coverage would mix valid/invalid cells in the octaves).
            full = av.float().mean(dim=(1, 2, 3, 4)) >= 0.999
            n_oct = 4
            if bool(full.any()) and min(mdl_p.shape[-2:]) > 2 ** (n_oct + 1):
                mdl_f, ref_f = mdl_p[full], ref_p[full]
                b_, c_, t_, h_, w_ = mdl_f.shape
                mb = atrous_bands(mdl_f.float().reshape(b_, c_ * t_, h_, w_), n_oct)[::-1]
                rb = atrous_bands(ref_f.float().reshape(b_, c_ * t_, h_, w_), n_oct)[::-1]
                for j, (pb, sb) in enumerate(zip(mb, rb)):
                    pb = pb.reshape(b_, c_, t_, h_, w_)
                    sb = sb.reshape(b_, c_, t_, h_, w_)
                    for i, vn in enumerate(svars):
                        p2, s2 = pb[:, i].double(), sb[:, i].double()  # fp64 raw moments (see _accum_phys)
                        n2 = float(p2.numel())
                        pre = f"val_sims/{vn}/band{j + 1}"
                        _add(f"{pre}/_pm1", float(p2.sum()), n2)
                        _add(f"{pre}/_pm2", float((p2 * p2).sum()), n2)
                        _add(f"{pre}/_rm1", float(s2.sum()), n2)
                        _add(f"{pre}/_rm2", float((s2 * s2).sum()), n2)
                        _add(f"{pre}/_pr", float((p2 * s2).sum()), n2)
            # Full-field image metrics (PSNR/SSIM/MS-SSIM/LPIPS) vs the DENSE sim —
            # same treatment as the legacy residual-mode sims branch below, restricted
            # to FULLY-covered samples (`full`, from the banded block above): the
            # perceptual metrics are dense and mask-blind (sample_metrics has no
            # masking mechanism), so a partially-NaN-filled reference would corrupt
            # PSNR/SSIM/MS-SSIM with the zero-filled gap rather than just excluding it.
            if img_metrics and bool(full.any()) and min(mdl_p.shape[-2:]) >= _IMG_METRIC_MIN_PX:
                mdl_e = normalize_like(mdl_p[full], target_abs_stats_name, svars, dim=1)
                ref_e = normalize_like(ref_p[full], target_abs_stats_name, svars, dim=1)
                simg = masked_sample_metrics(
                    mdl_e,
                    ref_e,
                    None,
                    var_names=svars,
                    lpips_fn=lpips_fn,
                    device=device,
                    image_metrics=True,
                    ms_ssim_levels=ms_ssim_levels,
                )
                for key, v in _sims_img_keys(simg, len(svars) > 1).items():
                    img_acc[key] = img_acc.get(key, 0.0) + v
        elif sims_spec is not None and (sims_tgt := batch.get(sims_spec["key"])) is not None:
            sidx, svars = sims_spec["idx"], sims_spec["vars"]
            pred_sims, sims_tgt = gen[:, sidx].float(), sims_tgt.float()
            # Coverage: absent WindNinja cells ship NaN→0 with a finite mask — a
            # zero-residual fill reads as "sims ≡ background" (a SMOOTH fake reference
            # that poisons every texture metric), so exclude those cells everywhere.
            # diag/sims_missing_frac is the definitive coverage monitor.
            cov = batch.get(f"{sims_spec['key']}_mask")
            cov_cell = cov.all(1, keepdim=True) if cov is not None else None  # (B,1,T,H,W)
            full_cov = cov_cell.flatten(1).all(1) if cov_cell is not None else None  # (B,) fully-covered
            if cov_cell is not None:
                _add("diag/sims_missing_frac", float((~cov_cell).sum()), float(cov_cell.numel()))
            de_resid = hrrr is not None and resid_like and de_residualize
            if de_resid:  # de-residualize model + sims onto the HRRR wind background -> PHYSICAL m/s
                assert hrrr is not None and hrrr_raw is not None  # narrowed by de_resid
                # TWO stats tables AND (under joint_mean) TWO backgrounds: the MODEL's output
                # lives in the PRIMARY (station) residual z-space against μ̃ (= hrrr here),
                # while sims_target was residualized loader-side against the RAW forecast —
                # invert each with its OWN table and its OWN background. (Inverting the model
                # with the sims stats shrank it by σ_sims/σ_station ≈ 0.53, biasing every
                # val_sims/* amplitude-sensitive metric low on the model side.)
                r2a = dict(mode=residual_mode, variables=svars, hrrr_name=bg_stats_name, dim=1)
                mdl = residual_to_absolute(pred_sims, hrrr[:, sidx], resid_name=residual_stats_name, **r2a)
                ref = residual_to_absolute(sims_tgt, hrrr_raw[:, sidx], resid_name=sims_spec["resid_name"], **r2a)
                from vernier.derived_metrics import derived_dense_metric_sums

                d_dense = derived_dense_metric_sums(
                    (_to_phys(mg[primary].float(), hrrr)[:, sidx] for mg in member_gens) if do_crps else [mdl],
                    ref,
                    cov_cell,
                    svars,
                )
                for key, (num, count) in d_dense.items():
                    _add(key, num, count)
                if struct_bands:  # scatter physical sim into recon-var channels for struct
                    struct_sim_full = torch.zeros_like(gen_phys)
                    struct_sim_full[:, sidx] = ref
                    struct_sim_ch = list(sidx)
            else:  # no background -> stay in the model's residual-z space (NSE ratio is scale-free)
                mdl, ref = pred_sims, sims_tgt
            pooled = len(svars) > 1
            # dense mse/mae/bias, coverage-masked (cov_cell broadcasts over channels)
            _accum_pointwise("val_sims/", mdl, ref, cov_cell, True, var_names=svars, pooled=pooled)
            for i, vn in enumerate(svars):  # (b) sims-variance moments -> Var(sims) for NSE in _combine
                t = ref[:, i : i + 1]
                mcv = cov_cell.to(t.dtype) if cov_cell is not None else torch.ones_like(t)
                _add(f"val_sims/{vn}/_m1", float((t * mcv).sum()), float(mcv.sum()))  # E[sims]
                _add(f"val_sims/{vn}/_m2", float((t * t * mcv).sum()), float(mcv.sum()))  # E[sims^2]
            # (e) Banded PHASE/AMPLITUDE split vs the dense sim: à-trous octaves of model and sim
            # (same eval space), pooled Taylor moments per (var, band) -> _combine derives
            # val_sims/<v>/<band>/std_ratio (σ_model/σ_sims — energy per octave) and /corr
            # (placement: is the texture WHERE the sim puts it). COARSE→FINE: band1 = the
            # coarse residual (> 2^(J+1) px), each later band one octave finer; the
            # corr-vs-scale curve locates the predictability crossover. See wiki/evals.md.
            # Banded moments + image metrics can't be cell-masked (à-trous stencils /
            # SSIM windows spread the fill) — restrict them to FULLY-covered samples.
            mdl_b, ref_b = mdl, ref
            if full_cov is not None and not bool(full_cov.all()):
                mdl_b, ref_b = mdl[full_cov], ref[full_cov]
            n_oct = 4
            if mdl_b.shape[0] > 0 and min(mdl_b.shape[-2:]) > 2 ** (n_oct + 1):
                b_, c_, t_, h_, w_ = mdl_b.shape
                # atrous_bands emits fine->coarse; reverse so band1 = coarse ... bandX = finest
                # (the public coarse->fine ordering shared with phys.band_weights + the RAPSD axis)
                mb = atrous_bands(mdl_b.float().reshape(b_, c_ * t_, h_, w_), n_oct)[::-1]
                rb = atrous_bands(ref_b.float().reshape(b_, c_ * t_, h_, w_), n_oct)[::-1]
                band_names = [f"band{j + 1}" for j in range(n_oct + 1)]
                for bname, pb, sb in zip(band_names, mb, rb):
                    pb = pb.reshape(b_, c_, t_, h_, w_)
                    sb = sb.reshape(b_, c_, t_, h_, w_)
                    for i, vn in enumerate(svars):
                        p2, s2 = pb[:, i].double(), sb[:, i].double()  # fp64 raw moments (see _accum_phys)
                        n2 = float(p2.numel())
                        pre = f"val_sims/{vn}/{bname}"
                        _add(f"{pre}/_pm1", float(p2.sum()), n2)
                        _add(f"{pre}/_pm2", float((p2 * p2).sum()), n2)
                        _add(f"{pre}/_rm1", float(s2.sum()), n2)
                        _add(f"{pre}/_rm2", float((s2 * s2).sum()), n2)
                        _add(f"{pre}/_pr", float((p2 * s2).sum()), n2)
            # (val/sims_at_stn/* + the derived skill_vs_sims removed 2026-07-22 — the sim's
            # station error is model-independent, a constant re-logged every step.)
            # (c) Full-field image metrics (PSNR/SSIM/LPIPS) vs the DENSE sim: same mask-blind,
            # mean-of-batch-means treatment as the primary val image metrics, but the reference is
            # the dense WindNinja field, not the sparse stations — so these measure texture/perceptual
            # fidelity of the whole predicted field. Same normalized eval space (station-abs-normalized
            # absolute field when de-residualizing, else the model's residual-z space) and min-px guard.
            if (
                img_metrics
                and mdl_b.shape[0] > 0
                and min(int(mdl_b.shape[-2]), int(mdl_b.shape[-1])) >= _IMG_METRIC_MIN_PX
            ):
                if de_resid:  # physical -> station-abs-normalized (same space as the primary val/psnr)
                    mdl_e = normalize_like(mdl_b, target_abs_stats_name, svars, dim=1)
                    ref_e = normalize_like(ref_b, target_abs_stats_name, svars, dim=1)
                else:  # no background -> already normalized residual-z
                    mdl_e, ref_e = mdl_b, ref_b
                simg = masked_sample_metrics(
                    mdl_e,
                    ref_e,
                    None,
                    var_names=svars,
                    lpips_fn=lpips_fn,
                    device=device,
                    image_metrics=True,
                    ms_ssim_levels=ms_ssim_levels,
                )
                for key, v in _sims_img_keys(simg, pooled).items():
                    img_acc[key] = img_acc.get(key, 0.0) + v
            # (d) Ensemble CRPS vs the DENSE sim, from the SAME already-generated members as
            # val/<var>/crps (no extra sampling passes): each member's sims channels are mapped
            # into the sims eval space exactly like `mdl` (de-residualized physical m/s, else
            # residual-z), then scored over the FULL field (the sim target is dense — no station
            # mask). Pooled per-variable as Σcrps/Σcount in _combine, like the station CRPS.
            if do_crps:
                mems = [mg[primary][:, sidx].float() for mg in member_gens]  # member 0 == mdl's draw
                if de_resid:
                    assert hrrr is not None  # narrowed by de_resid
                    mems = [residual_to_absolute(m, hrrr[:, sidx], resid_name=residual_stats_name, **r2a) for m in mems]
                mem_stack = torch.stack(mems, 0)  # (E, B, C_sims, T, H, W)
                for i, vn in enumerate(svars):
                    cm = crps_fair_map(mem_stack[:, :, i], ref[:, i])
                    if cov_cell is not None:
                        mcv = cov_cell[:, 0].to(cm.dtype)
                        _add(f"val_sims/{vn}/crps", float((cm * mcv).sum()), float(mcv.sum()))
                    else:
                        _add(f"val_sims/{vn}/crps", float(cm.sum()), float(cm.numel()))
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
                sim=struct_sim_full,
                sim_channels=struct_sim_ch,
                prior=struct_prior_full,
                prior_channels=struct_prior_ch,
                # val.struct_strata: the same pair moments pooled per stratum of every registered
                # strata ladder (val_struct_strata/<family>/<label>/struct/<group>/*)
                strata=[(f, lb, ids) for f, lb, ids, _ in _band_strata] if struct_strata else None,
            )
            for k, (num, cnt) in ss.items():
                _add(k, num, cnt)
            if _band_fields is not None:
                # val.band_skill: struct corr of the base / full / upto / only variants (the drop
                # variants are left out: struct corr of "everything but one band" adds little).
                for _kind, _fld in _band_fields:
                    if _kind.startswith("drop/"):
                        continue
                    _ssb = station_structure_sums(
                        obs_phys, mask, struct_groups, struct_gnames, res_m=struct_res_m, bands=struct_bands, gen=_fld
                    )
                    for k, (num, cnt) in _ssb.items():
                        _add(k.replace("val/struct/", f"val_band/{_kind}/struct/", 1), num, cnt)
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
        # val.crps_members=K (owner decision 2026-11-04: the mean, not member 0, for probabilistic checkpoints).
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
        # (Primary-target image metrics — val/{psnr,ssim,ms_ssim,lpips} + per-var —
        # removed 2026-07-22: off-station the eval-space target IS the background, so
        # these scored similarity to the smooth mean and rewarded blur. Texture is
        # scored against the dense sim (val_sims/*, below); pooled MSE/MAE/skill and
        # every phys/* metric are unaffected.)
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
                """Rescore-only ensemble keys on the det's relief / land-cover / lead ladders (owner 2026-11-13): CRPS,
                ensemble-mean bias / MAE and HRRR's on the same cases. ``cells`` (B, T, H, W) are the station cells
                ``mem`` (K, N) / ``ob`` / ``bg`` (N,) were gathered from, in the same order."""
                for fam, labels_, ids_, _vars in _band_strata:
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
                        # The det's other speed ladders on the ensemble (owner 2026-11-13): observed speed, relief,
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
                    raw_members[:, :, :2] if multi_temp else raw_members,
                    x1[:, :2].float() if multi_temp else x1.float(),
                    mask[:, :2] if multi_temp else mask,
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
                    raw_members[:, :, :2] if multi_temp else raw_members,
                    x1[:, :2].float() if multi_temp else x1.float(),
                    mask[:, :2] if multi_temp else mask,
                    (chan_w or {}).get(primary),
                )
                if energy_derived_spec is not None and energy_derived_spec.joint:
                    # Always reconstruct ABSOLUTE physical derived quantities,
                    # independently of val.denormalize/de_residualize settings.
                    bg, bg_normalized = _bg(hrrr)
                    if multi_temp and bg is not None:
                        bg = bg[:, :2]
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
                    # Same members/obs mapped to PHYSICAL absolute units (K, m/s) via _to_phys —
                    # directly comparable to val_sims/<v>/crps, independent of the eval-space flags.
                    mp = torch.stack(members_phys[vn], 0)  # (E, N) — station cells only
                    yp = obs_phys[:, i][mi]
                    cp = crps_fair_map(mp, yp)
                    _add(f"val_ens/{vn}/crps", float(cp.sum()), float(cp.numel()))
                    if (
                        vn in _THERMO_STRATA
                        and ts_on
                        and "bg" in ts_axes
                        and bg_raw_p is not None
                        and bg_raw_p[:, i].shape == obs_phys[:, i].shape
                    ):
                        # Ensemble CRPS + HRRR's MAE / bias per HRRR-temperature stratum (val_thermo/bg/<vn>/*), the
                        # val_thermo_strat edges; the member-0 / det keys of the same strata come from accum_scalar_strata.
                        _bt = bg_raw_p[:, i][mi].float()
                        accum_strata_crps(
                            _add,
                            f"{_THERMO_NS}/bg/{vn}",
                            _THERMO_STRATA[vn][1],
                            _scalar_bucket_ids(_bt - 273.15, _THERMO_STRATA[vn][0]),
                            mp,
                            yp,
                            hrrr=_bt,
                            ens_mean=ws_ens_bf,
                            ssr=ws_ens_bf,
                        )
                    if ws_ens_bf:
                        # The det's other ladders on the ensemble (owner 2026-11-13): observed temperature, relief, land
                        # cover, lead — CRPS, ensemble-mean bias / MAE and HRRR's on the same cases.
                        _bv = (
                            bg_raw_p[:, i][mi].float()
                            if bg_raw_p is not None and bg_raw_p[:, i].shape == obs_phys[:, i].shape
                            else None
                        )
                        if vn in _THERMO_STRATA and ts_on and "obs" in ts_axes:
                            accum_strata_crps(
                                _add,
                                f"{_THERMO_NS}/obs/{vn}",
                                _THERMO_STRATA[vn][1],
                                _scalar_bucket_ids(yp.float() - 273.15, _THERMO_STRATA[vn][0]),
                                mp,
                                yp,
                                hrrr=_bv,
                                ens_mean=True,
                                ssr=True,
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
            "ts_min_count": float((thermo_strat or {}).get("min_count", 0.0)),
            "tr_min_count": float((terrain_strat or {}).get("min_count", 0.0)),
            "lc_min_count": float((landcover_strat or {}).get("min_count", 0.0)),
            "tp_min_count": float((trainprox_strat or {}).get("min_count", 0.0)),
        },
    }
    if nested_acc:
        for acc in nested_acc.values():
            acc["img"] = {key: value / max(1, acc["img_n"]) for key, value in acc["img"].items()}
        result["member_prefixes"] = nested_acc
    return result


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
    mean_spec: dict | None = None,
    mu_spec: dict | None = None,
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

    multi_temp = ph_spec is not None and (ph_spec.get("temperature") or {}).get("mode") == "multi_xt"
    if multi_temp:
        var_names = ["u10", "v10", "t2m", "td"]
    resid_like = target_mode in ("residual", "mean_residual")
    # Frozen-μ flavor (mu_spec): the per-sample μ field (physical, cpu) — the display
    # de-residualization background; rebound per sample in the loop below.
    _mu1: dict[str, torch.Tensor | None] = {"abs": None}

    def _to_phys(t: torch.Tensor, hrrr_n: torch.Tensor) -> torch.Tensor:
        """A (C,T,H,W) model tensor → physical absolute field for display."""
        if target_mode == "mean_residual" and de_residualize and _mu1["abs"] is not None:
            return residual_to_absolute(
                t,
                _mu1["abs"],
                mode=residual_mode,
                variables=var_names,
                dim=0,
                resid_name=residual_stats_name,
                hrrr_normalized=False,
            )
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
    extra_pair = next(((k, st) for k, st in stream.target_keys[1:] if st != "xt_temp"), None)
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
    lead_mode = False
    bucket_quota: dict[int, int] = {}
    if lead_mode:
        for i in range(n):
            bucket_quota[i % len(_LEAD_BUCKETS)] = bucket_quota.get(i % len(_LEAD_BUCKETS), 0) + 1
    drawn, attempts = 0, 0
    max_attempts = len(eval_dataset) if viz_from_eval_set else n * (400 if lead_mode else 50)
    while drawn < n and attempts < max_attempts:
        attempts += 1
        sample_index = attempts - 1
        fixed_batch: dict[str, torch.Tensor] | None = None
        fixed_targets: dict[str, torch.Tensor] | None = None
        lead_bucket = None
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
            c = torch.zeros_like(c) if st in stream.zero_streams else torch.nan_to_num(c, nan=0.0)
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
        if mu_spec is not None:
            from vernier.data.transforms import normalize_like as _nl
            from vernier.mean_residual import MU_STREAM

            _mu_b = mu_spec["mu"].mu_abs(metadata, cond)  # (1, C, T, h, w) physical
            _mu1["abs"] = _mu_b[0].float().cpu()
            if mu_spec["has_mu_stream"]:
                cond[MU_STREAM] = _nl(_mu_b, mu_spec["abs_name"], mu_spec["variables"], dim=1)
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
                    pyramid_context=model_pyramid_context(raw_model, [attempts - 1], seed, fgn_viz_members, device),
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
        if multi_temp:
            if ph_out is not None:
                temp_final = ph_out["finals"]["xt_temp"]
                temp_members = list(temp_final[:, 0]) if temp_final.ndim == 6 else list(temp_final)
            else:
                temp_members = list(gens["xt_temp"])
            gen_z_members = [torch.cat([w, t], dim=0) for w, t in zip(gen_z_members, temp_members, strict=True)]
            gen = gen_z_members[0]
        elif primary_channels is not None:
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
        if multi_temp:
            hrrr_n_full = torch.cat(
                [hrrr_n_full, _sel_frames(cond["hrrr_temp"][0].float().cpu(), int(xt_size[1]), stream.ref_frame)], dim=0
            )
        sl_v = mean_spec["fm_slice"] if mean_spec is not None else None
        hrrr_n = hrrr_n_full if sl_v is None else hrrr_n_full[sl_v]  # FM channels (uv: winds)
        hrrr_n_raw = hrrr_n  # raw forecast — the HRRR input row + sims-panel de-resid
        # Exact residual baseline (hrrr_registered, or a legacy run rescored with val.exact_bg): the
        # residual target was formed against `bg_lift`, so the figure adds back that field (normalized
        # on the target grid; the upsample inside residual_to_absolute is then the identity), not a
        # re-lift of the cropped stream — the validator's own choice (eval_sample_metrics _exact_cell).
        bg_n_exact = None
        if (
            target_mode == "residual"
            and de_residualize
            and mean_spec is None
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
        if mean_spec is not None and _harvest:
            # JOINT mean-corrector: μ̃ is used ONLY to de-residualize the generated
            # sample and to fill the dedicated Mean μ row — the HRRR input row keeps
            # the RAW forecast (stable across steps; under mean_grid=fine μ̃ lives on
            # the same grid as the mean row and would render as its exact duplicate,
            # dragging the shared cmap limits along as the head trains). Station obs
            # are absolute already (shipped in the residual z-space).
            from vernier.data.transforms import mean_correct

            _, hrrr_n = mean_correct(
                _harvest[0][0].float().cpu(),
                hrrr_n_full,
                variables=mean_spec["mean_variables"],
                an_resid_name=mean_spec["an_resid_name"],
                hrrr_name=bg_stats_name,
                dim=0,
            )
            if sl_v is not None:
                hrrr_n = hrrr_n[sl_v]
            station_phys = denormalize(s["stations_x"].float(), residual_stats_name, var_names, dim=0)
        elif _mu1["abs"] is not None:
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
        if mean_spec is not None and _harvest:
            from vernier.data.transforms import _upsample_hw

            mu_phys_viz = denormalize(hrrr_n, bg_stats_name, var_names, dim=0)  # μ physical (μ̃ de-normed)
            mean_viz = _upsample_hw(
                mu_phys_viz, (int(station_phys.shape[-2]), int(station_phys.shape[-1])), residual_mode
            )
        elif _mu1["abs"] is not None:
            # Frozen-μ flavor (unified 2026-07-23): the mu_ckpt regressor's μ fills the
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
                    # background unless a thermo prior acts on it — the lapse prior in both the
                    # extra-vars recipe (phys_mean_fc_4vars) and temperature_mean=prior — in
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
                    _LEAD_LABELS[lead_bucket] if lead_bucket is not None else "",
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
                    and mean_spec is None
                    and mu_spec is None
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
                fig._wwm_ensemble_caption = _ensemble_viz_label(index, len(gen_phys_members) - 1)
                frame_indices[fno] = index + 1
            if lead_bucket is not None:
                lead_key = f"val/samples/{drawn}/{_LEAD_LABELS[lead_bucket]}"
                if len(set(fig_frames)) > 1:
                    lead_key += f"_t{fno:02d}"
                out.append((lead_key, fig))
            else:
                out.append((f"val/samples/{drawn}_t{fno:02d}", fig))
        if lead_bucket is not None:
            bucket_quota[lead_bucket] -= 1
        drawn += 1
    if lead_mode and drawn < n:
        missing = [_LEAD_LABELS[b] for b, q_ in bucket_quota.items() if q_ > 0]
        print(f"[viz] lead-bucket sample coverage incomplete after {attempts} draws — unfilled: {missing}")
    elif viz_from_eval_set and drawn < n:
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


def main() -> None:
    config_name, overrides = _parse_argv(sys.argv[1:])
    cfg = load_cfg(overrides, config_name=config_name)
    run(cfg)


def _parse_wandb_name(raw: str | None) -> str | None:
    """Map a launch name like ``EDiT_CA_joint_aef-256`` to a W&B run name
    ``EDiT/CA/joint/aef=256`` (``_`` → ``/``, ``-`` → ``=``). Empty/``None`` → ``None``
    so W&B picks its own random name."""
    if not raw:
        return None
    return raw.replace("_", "/").replace("-", "=")


def _wandb_run_tags(cfg: DictConfig) -> list[str]:
    """Add the FGN training stage to explicitly configured W&B tags."""
    tags = list(OmegaConf.select(cfg, "logger.tags", default=[]) or [])
    if OmegaConf.select(cfg, "fgn.enabled", default=False):
        stage = "stage1" if OmegaConf.select(cfg, "fgn.deterministic", default=False) else "stage2"
        tags.append(stage)
    return list(dict.fromkeys(tags))


def _wandb_run_name(cfg: DictConfig) -> str | None:
    """Render the W&B name and identify active physics-mean CurlDiv runs.

    ``run_name`` remains the stable filesystem/checkpoint identity.  This only
    normalizes the user-facing W&B name, appending the configured value instead
    of relying on every launch command to repeat it correctly.
    """
    raw_name = cfg.get("wandb_name")
    # Stage-2 launchers supply a literal, already formatted name. Preserve arm
    # labels such as WN3-UCast and keep the stage before the forecast prefix.
    stage2 = bool(raw_name and raw_name.startswith("stage2/"))
    name = raw_name.removeprefix("stage2/") if stage2 else _parse_wandb_name(raw_name)
    # Keep an explicitly leading ensemble arm ahead of the automatic fc/an label.
    arm_prefix = ""
    if stage2 and name and name.split("/", 1)[0] in {"FGN", "WN3", "UCast"}:
        arm_prefix, _, name = name.partition("/")
    # Eval sweeps have an explicit source/K identity, not a new training-loss arm.
    if name and name.startswith("eval/"):
        return name
    if name and ensemble_enabled(cfg) and not stage2:
        # Campaign display labels only: preserve checkpoint paths and W&B groups.
        # Accept legacy/already-prefixed names, but derive ES from the actual loss.
        station_loss = OmegaConf.select(cfg, "fgn.station_loss")
        if station_loss in ("fair_energy", "fair_crps"):
            for prefix in ("fc/ES/", "an/ES/", "fgn/ES/", "fc/", "an/", "fgn/"):
                if name.startswith(prefix):
                    name = name.removeprefix(prefix)
                    break
            name = hrrr_cond_tag(cfg) + ("/ES/" if station_loss == "fair_energy" else "/") + name
    if stage2 and name:
        name = "stage2/" + (arm_prefix + "/" if arm_prefix else "") + name
    weight = float(OmegaConf.select(cfg, "phys_head.struct_fc_weight", default=0.0) or 0.0)
    if weight <= 0.0:
        return name
    # Replace a manually supplied suffix so the displayed value always matches
    # the actual loss config (and avoid duplicated CurlDiv path components).
    parts = [part for part in (name or "").split("/") if part and not part.startswith("CurlDiv=")]
    return "/".join([*parts, f"CurlDiv={weight:g}"])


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
    # val.band_skill: per-band skill vs the same-unit physical baseline (val_band/base/<var>/mse).
    for _bk in [
        k for k in out if k.startswith("val_band/") and k.endswith("/mse") and not k.startswith("val_band/base/")
    ]:
        _skill(_bk, f"val_band/base/{_bk.split('/')[-2]}/mse", _bk[: -len("mse")] + f"skill_{cond_tag}")
    # val.band_skill x strata: val_band_strata/<fam>/<kind...>/<var>/mse/<label> vs the same
    # stratum's base; publish the base's station count; keep skill + mae only.
    _bs_keys = [k for k in out if k.startswith("val_band_strata/")]
    for _bk in _bs_keys:
        _p = _bk.split("/")
        if _p[-2] != "mse" or _p[2] == "base":
            continue
        _skill(_bk, "/".join([*_p[:2], "base", *_p[-3:]]), "/".join([*_p[:-2], f"skill_{cond_tag}", _p[-1]]))
    for _bk in _bs_keys:
        _p = _bk.split("/")
        if _p[2] == "base" and _p[-3:-1] == ["phys", "bias"]:
            out["/".join([*_p[:-3], "count", _p[-1]])] = float(counts.get(_bk, 0.0))
        if _p[-2] == "mse" or _p[-3:-1] == ["phys", "bias"]:
            out.pop(_bk, None)
    for vn in var_names:
        _skill(f"val/{vn}/mse", f"val/hrrr/{vn}/mse", f"val/{vn}/skill/{cond_tag}")
    # Consume mean-prediction sums before removing the conditioner baseline.
    # This is skill of the mean field, not a mean of member-wise skill scores.
    for key in [k for k in out if k.startswith("val_ens_mean/") and k.endswith("/_mse_cond")]:
        base = key.removesuffix("/_mse_cond")
        ref = base.replace("val_ens_mean", "val/hrrr", 1)
        _skill(key, f"{ref}/mse", f"{base}/skill/{cond_tag}")
        out.pop(key)
    # Low-passed twin (val_lowpass/* fuels from eval_sample_metrics): skill of the delivered
    # field with its 200-800 m band removed, and fineband_gain = full - low-passed. Positive
    # = the fine band is information the stations confirm; <= 0 = texture they cannot see.
    _skill("val_lowpass/mse", "val/hrrr/mse", f"val_lowpass/skill/{cond_tag}")
    for vn in var_names:
        _skill(f"val_lowpass/{vn}/mse", f"val/hrrr/{vn}/mse", f"val_lowpass/{vn}/skill/{cond_tag}")
        _full, _lp = out.get(f"val/{vn}/skill/{cond_tag}"), out.get(f"val_lowpass/{vn}/skill/{cond_tag}")
        if _full is not None and _lp is not None:
            out[f"val/{vn}/fineband_gain"] = _full - _lp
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
    # Metric hygiene (2026-07-22): the per-var EVAL-SPACE pointwise set duplicates the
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
        # defined by neither side's error. On `obs` (paper Figure 3d, owner 2026-11-12) the bins are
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
    # Spread-skill per thermo stratum (owner 2026-11-14: "how SSR changes over obs and forecast buckets" for t2m / td):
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
    # Sims target — two wind-only skill views (Set 2); no HRRR baseline (Set 1 covers that).
    sims_vns = sorted(
        {k.split("/")[1] for k in out if k.startswith("val_sims/") and k.count("/") == 2 and k.endswith("/mse")}
    )
    for vn in sims_vns:
        # DENSE NSE: 1 - MSE(model, sims) / Var(sims) — fraction of the sim's variance explained
        # (1=perfect, 0=no better than the sim's mean, <0=worse). Var from the accumulated moments.
        # The mse is a FUEL (consumed): nse + mae + bias + crps + the band ladder stay public.
        m1 = out.pop(f"val_sims/{vn}/_m1", None)
        m2 = out.pop(f"val_sims/{vn}/_m2", None)
        if m1 is not None and m2 is not None and (var := m2 - m1 * m1) > 1e-12:
            out[f"val_sims/{vn}/nse"] = 1.0 - out[f"val_sims/{vn}/mse"] / var
        out.pop(f"val_sims/{vn}/mse", None)
    out.pop("val_sims/mse", None)
    # (skill_vs_sims removed 2026-07-22 with its val/sims_at_stn/* fuel — a
    # model-independent constant baseline that was re-logged every step.)
    # PHASE/AMPLITUDE (Taylor) split from pooled moments — every key group carrying the
    # `_pm1/_pm2/_rm1/_rm2/_pr` suffixes (p = prediction, r = reference) yields
    #   <base>/std_ratio = σ_p/σ_r   (AMPLITUDE: energy vs the reference)
    #   <base>/corr      = ρ(p, r)   (PHASE: is the structure where the reference puts it)
    # via the exact decomposition MSE = bias² + (σ_p−σ_r)² + 2σ_pσ_r(1−ρ). Covers the
    # station-side `val/<var>/phys/*` (reference = obs at station cells — the amplitude
    # arbiter against real observations) and the banded `val_sims/<var>/<band>/*`
    # (reference = the dense sim per à-trous octave). Pooled Σ/Σcount moments, so the
    # values equal one pass over the concatenated val set. Details: wiki/evals.md.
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
    # val.band_skill struct variants: keep only the headline corr / amp_ratio per variant.
    for k in [
        k for k in out if k.startswith("val_band/") and "/struct/" in k and not k.endswith(("/corr", "/amp_ratio"))
    ]:
        del out[k]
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
    # this follows val_ens/ automatically (renamed from val/<var>/phys/ 2026-09-02).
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
    # Since 2026-10-14 the pools hold the model's own correction (delta_z on phys-head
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
    # (accumulated in eval_sample_metrics); 0.10 = no edge preference. See wiki/imprint.md.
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


def _scale_lr(base_lr: float, global_batch: int, base_batch: int | None, rule: str = "sqrt") -> float:
    """Scale the peak LR for the effective (global) batch ``= batch_size × world_size``.

    ``rule``: ``"sqrt"`` (``lr ∝ √batch``, default), ``"linear"`` (``lr ∝ batch``), or
    ``"none"``. ``base_batch`` is the global batch ``base_lr`` is tuned for; ``None``
    (or ``rule="none"``) disables scaling.
    """
    if base_batch is None or rule == "none":
        return base_lr
    ratio = global_batch / base_batch
    if rule == "linear":
        return base_lr * ratio
    if rule == "sqrt":
        return base_lr * math.sqrt(ratio)
    raise ValueError(f"unknown optim.lr_scaling {rule!r}; use 'sqrt', 'linear', or 'none'")


def _log_shm_budget(
    model,
    *,
    world_size: int,
    batch_size: int,
    train_workers: int,
    eval_workers: int,
    prefetch: int,
    eval_prefetch: int,
    extra_fp32_numel: int = 0,
) -> None:
    """Estimate the DataLoader's peak ``/dev/shm`` use and warn loudly if it can't
    fit — collated batches are passed worker→main through shared memory, so the
    aggregate is ``world_size × (train_workers × prefetch + eval_workers ×
    eval_prefetch) × batch_size × per_sample``. All ranks on a node share one
    ``/dev/shm``; an overcommit fails cryptically ("unable to allocate shared
    memory(shm) ... Success (0)") on the first step, so surface the arithmetic
    up front. Rank-0 only."""
    from vernier.data.fm_loader import est_sample_shm_bytes

    per_sample = est_sample_shm_bytes(model, extra_fp32_numel)
    # batches held per rank (queues full): train + eval queues coexist during val
    inflight = train_workers * prefetch + eval_workers * eval_prefetch
    node = per_sample * batch_size * inflight * world_size
    gib = 1024**3
    msg = (
        f"[shm] est peak /dev/shm ≈ {node / gib:.0f} GiB = {world_size} ranks × "
        f"({train_workers}w×{prefetch}pf + {eval_workers}w×{eval_prefetch}pf) × {batch_size} "
        f"samples × {per_sample / 1024**2:.1f} MiB"
    )
    try:
        total = shutil.disk_usage("/dev/shm").total
        msg += f"; /dev/shm = {total / gib:.0f} GiB"
        if node > 0.9 * total:
            msg += (
                "  ⚠ OVER BUDGET — collate will fail. Lower trainer.prefetch_factor / "
                "num_workers / val.num_workers / val.prefetch_factor, or raise the "
                "gantry --shared-memory (SHM=)."
            )
    except OSError:
        pass
    print(msg)


def _val_ensemble_size(cfg: DictConfig) -> int:
    """The validation ensemble size: ``val.crps_members`` when the pass draws CRPS members,
    else 1. Mirrors the in-loop ``do_crps`` gate (``validate_flow_loss``): ordinary regressors
    (``objective=regression``) have no ensemble — only FGN regression (``fgn.enabled`` and not
    ``fgn.deterministic``) draws members. Before the 2026-10-19 audit (M4) deterministic runs
    divided the forward batch by ``crps_members`` anyway and validated at batch 40, not 160."""
    crps = int(cfg.val.get("crps_members", 0))
    regression = str(cfg.get("objective", "fm")) == "regression"
    # val.external_members: an external ensemble scored with its stored members (vernier.external_eval)
    external = int(cfg.val.get("external_members", 0) or 0) >= 2
    has_ensemble = (not regression) or ensemble_enabled(cfg) or external
    return crps if (crps >= 2 and has_ensemble) else 1


def _val_sample_batch(cfg: DictConfig) -> int:
    """Distinct samples per eval batch = val forward batch // CRPS ensemble (all
    ensemble members are packed into ONE batched euler_sample, so the forward
    batch encompasses every member). Mirrors the in-loop derivation; a regressor
    without an FGN ensemble validates at the full ``val.batch_size``."""
    crps = int(cfg.val.get("crps_members", 0))
    ensemble = _val_ensemble_size(cfg)
    fwd = int(cfg.val.get("batch_size", None) or cfg.trainer.batch_size)
    if fwd % ensemble != 0:
        raise ValueError(
            f"val.batch_size ({fwd}) must be divisible by the val ensemble size "
            f"(crps_members={crps} -> {ensemble}) so each forward packs whole members; "
            f"set val.batch_size to a multiple of {ensemble}."
        )
    return fwd // ensemble


def train_stream_kwargs(cfg: DictConfig) -> dict:
    """The run config's stages of the TRAIN sample stream (:func:`vernier.data.fm_loader.build_sample_stream`):
    random crop, the residual target and its fill, train-only augmentation."""
    aug = cfg.get("aug", {}) or {}
    return dict(
        target_res_px=cfg.get("target_res_px"),
        crop_mode=cfg.get("crop_mode", "random"),
        half_width_m=cfg.get("half_width_m"),
        target_mode=cfg.get("target_mode", "absolute"),
        residual_mode=cfg.get("residual_mode", "nearest"),
        residual_stats_name=cfg.get("residual_stats_name", "stations_residual"),
        residual_hrrr_key=cfg.get("residual_hrrr_key", "lr"),
        residual_unsup_fill=cfg.get("residual_unsup_fill", "zero"),
        residual_bg_stats_name=cfg.get("bg_stats_name", "hrrr_an"),
        residual_kernel_bw=float(cfg.get("kernel_bw", cfg.get("residual_kernel_bw", 0.005))),
        residual_kernel_coarse=int(cfg.get("kernel_coarse", cfg.get("residual_kernel_coarse", 4))),
        residual_rbf_terrain_bw=float(cfg.get("residual_rbf_terrain_bw", 1.0)),
        residual_rbf_jitter=float(cfg.get("residual_rbf_jitter", 1e-6)),
        residual_enforce_stations=bool(cfg.get("enforce_stations", True)),
        dense_residual_bg_key=cfg.get("dense_residual_bg_key"),
        flip_h_p=float(aug.get("flip_h_p", 0.0) or 0.0),
        flip_v_p=float(aug.get("flip_v_p", 0.0) or 0.0),
        guarantee_station=bool(aug.get("guarantee_station", False)),
        station_dropout_p=float(aug.get("station_dropout_p", 0.0) or 0.0),
        station_dropout_min_keep=int(aug.get("station_dropout_min_keep", 1)),
        emit_centroid=True,  # the crop centroid rides the batch
        upsample_hrrr=bool(cfg.get("upsample_hrrr")),
        hrrr_registered=bool(cfg.get("hrrr_registered", False)),
        hrrr_wind_frame=cfg_wind_frame(cfg),
        grid_registration=cfg_grid_registration(cfg),
    )


def eval_stream_kwargs(cfg: DictConfig) -> dict:
    """The run config's stages of the fixed val / test sample stream: the train recipe with a deterministic centre
    crop and no augmentation. The ground truth is always the true observation residual (``zero`` fill, stations
    enforced), whatever fill the training target uses, so the scores of different recipes stay comparable."""
    return dict(
        target_res_px=cfg.get("target_res_px"),
        crop_mode=cfg.val.get("crop_mode", "center"),
        center_offset_px=_crop_offset(cfg.val.get("crop_offset_px")),
        half_width_m=cfg.get("half_width_m"),
        target_mode=cfg.get("target_mode", "absolute"),
        residual_mode=cfg.get("residual_mode", "nearest"),
        residual_stats_name=cfg.get("residual_stats_name", "stations_residual"),
        residual_hrrr_key=cfg.get("residual_hrrr_key", "lr"),
        residual_unsup_fill="zero",
        residual_bg_stats_name=cfg.get("bg_stats_name", "hrrr_an"),
        residual_enforce_stations=True,
        dense_residual_bg_key=cfg.get("dense_residual_bg_key"),
        score_center_px=(int(cfg.val.score_center_px) if cfg.val.get("score_center_px") else None),
        upsample_hrrr=bool(cfg.get("upsample_hrrr")),
        hrrr_registered=bool(cfg.get("hrrr_registered", False)),
        hrrr_wind_frame=cfg_wind_frame(cfg),
        grid_registration=cfg_grid_registration(cfg),
        ship_bg_lift=bool(cfg.val.get("exact_bg", False)),
        # val.zero_streams: conditioning ablation applied ONLY at validation; null = inherit cfg.data's,
        # [] = explicitly none (cancels a data.zero_streams ablation at val).
        zero_streams=(list(cfg.val.zero_streams) if cfg.val.get("zero_streams") is not None else None),
    )


def build_eval_loader(
    cfg: DictConfig,
    raw_model,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    distribute_val: bool,
    extra_keys: tuple[str, ...] = (),
    extra_meta_keys: tuple[str, ...] = (),
):
    """The FIXED, index-addressed validation loader — shared by the trainer's
    in-loop flow-loss and the standalone validator (:mod:`vernier.validate`). Same
    recipe as the train loader but deterministic center crop, no augmentation,
    non-persistent workers, and (when ``distribute_val``) the fixed val set is
    sharded by global index across ranks. The dummy/synthetic path returns a
    plain shuffled DataLoader instead.

    The real-data set is read from the materialized release (``release`` node of the run config,
    :func:`vernier.data.release.reader.release_eval_loader`)."""
    val_sample_batch = _val_sample_batch(cfg)
    pin = device.type == "cuda"
    if resolve_regions(cfg)[str(cfg.get("eval_split", "val"))] is not None:
        from vernier.data.release.reader import release_eval_loader

        return release_eval_loader(
            cfg,
            raw_model,
            device=device,
            rank=rank,
            world_size=world_size,
            distribute_val=distribute_val,
            extra_keys=extra_keys,
            extra_meta_keys=extra_meta_keys,
        )
    from vernier.data.fm_loader import _worker_init_fs

    eval_nw = int(cfg.val.get("num_workers", 0))
    return DataLoader(
        instantiate(cfg.data)(raw_model),
        batch_size=val_sample_batch,
        shuffle=True,
        num_workers=eval_nw,
        pin_memory=pin,
        drop_last=True,
        worker_init_fn=_worker_init_fs if eval_nw > 0 else None,
    )


def build_loss_weighting(cfg: DictConfig, raw_model, device: torch.device, *, verbose: bool = False):
    """Resolve ``cfg.loss_weights`` into ``(lw, noise, stream_vars, loss_mult,
    chan_w)``. Stream keys scale a whole FM term; variable keys become per-channel
    multipliers for L1/L2/fCRPS (raw valid-cell divisor), or coordinate
    multipliers inside BOTH fES norms. Shared by trainer and validator to apply the
    SAME weighting to the metrics."""
    lw = {k: float(v) for k, v in (cfg.get("loss_weights") or {}).items()}
    if any(not math.isfinite(v) or v < 0 for v in lw.values()):
        raise ValueError("loss_weights must be finite and nonnegative")
    noise = noise_stream_names(raw_model)
    stream_vars = _stream_variables(cfg, raw_model)
    loss_mult = {s: lw.get(s, 1.0) for s in noise}
    chan_w: dict[str, torch.Tensor | None] = {}
    for s in noise:
        svars = (stream_vars.get(s) or [])[: raw_model.input_configs[s].size[0]]
        chan_w[s] = (
            torch.tensor([lw.get(v, 1.0) for v in svars], device=device) if any(v in lw for v in svars) else None
        )
    if verbose and lw:
        cw_str = {s: (w.tolist() if w is not None else None) for s, w in chan_w.items()}
        print(f"[loss] noise streams {noise}  multipliers {loss_mult}  channel weights {cw_str}")
    return lw, noise, stream_vars, loss_mult, chan_w


def build_normals_spec(cfg: DictConfig, raw_model, lw, stream_vars, noise, device: torch.device, *, verbose=False):
    """Derived surface-normals consistency spec for a single-noise-channel terrain
    stream (active only when ``loss_weights[normal_*] > 0``). Shared so the
    validator's sampled metrics decode normals identically to training."""
    normals_spec: dict | None = None
    for cname, child in (OmegaConf.select(cfg, "dataset.datasets") or {}).items():
        s = child.get("stream") or cname
        full = stream_vars.get(s) or []
        if (
            s in noise[1:]
            and raw_model.input_configs[s].size[0] == 1
            and len(full) >= 4
            and full[0] == "elevation"
            and all(v.startswith("normal") for v in full[1:4])
        ):
            w = torch.tensor([lw.get(v, 0.0) for v in full[1:4]], device=device)
            if float(w.abs().sum()) > 0:
                if any(v.endswith("_earth") for v in full[1:4]):
                    # elevation_to_normals differentiates along the LCC grid axes: it decodes GRID-axis
                    # normals and would be compared against earth-axis targets (wiki/data/wind_frame.md).
                    raise ValueError(
                        f"normals consistency on {s!r}: the decode is grid-frame but the stream carries "
                        f"{full[1:4]} (earth-frame). Use normal_e/normal_n with terrain_frame/hrrr_wind_frame=grid."
                    )
                from vernier.data.transforms import _mean_std, elevation_to_normals

                ncfg = cfg.get("normals", {}) or {}
                std = float(_mean_std(child.name, ["elevation"], child.get("stats_path"))[1][0])
                res = float(child.grid_res_m)
                normals_spec = {
                    "stream": s,
                    "weights": w,
                    "t_power": float(ncfg.get("t_power", 2.0)),
                    "warmup": max(int(ncfg.get("warmup_steps", 1000)), 1),
                    "decode": lambda z, _s=std, _r=res: elevation_to_normals(z, std=_s, grid_res_m=_r),
                }
                if verbose:
                    print(
                        f"[normals] stream={s} std={std:.1f} grid={res:.0f}m weights={w.tolist()} "
                        f"t_power={normals_spec['t_power']} warmup={normals_spec['warmup']}"
                    )
    return normals_spec


def build_sims_spec(cfg: DictConfig, raw_model, lw, stream_vars, noise, device: torch.device, *, verbose=False):
    """Dense supervision (sims) spec — Option B "either xₜ". Shared so the
    validator computes the same ``val_sims/*`` metrics as the old in-loop pass."""
    from vernier.data.transforms import rescale_factors

    sims_spec: dict | None = None
    sims_cfg = cfg.get("sims", {}) or {}
    # Top-level xt_source picks what x1 (hence x_t) is built from; the sims machinery
    # activates when a direct sims term exists (lambda_sims>0) OR the interpolant itself
    # needs the sims field (xt_source sims/bandsplit). In stations mode with lambda_sims>0
    # the direct sims MSE is identically absent — the spec only keeps the child shipping
    # for phys.target=sims / ws / the val_sims metrics.
    xt_source = str(cfg.get("xt_source", "stations"))
    if xt_source not in ("stations", "sims", "bandsplit"):
        raise ValueError(f"xt_source must be stations | sims | bandsplit; got {xt_source!r}")
    removed = [k for k in ("p_sim", "p_sim_final", "anneal_steps", "lambda_sims_final") if k in sims_cfg]
    if removed:
        raise ValueError(
            f"cfg.sims.{removed[0]} was removed (July '26) — the per-sample coin flip is gone; "
            "pick the interpolant with top-level xt_source=stations|sims|bandsplit (wiki/spectral.md)"
        )
    if xt_source != "stations" and not sims_cfg:
        raise ValueError(f"xt_source={xt_source} requires cfg.sims (the sims child supplies the target)")
    if str(cfg.get("target_mode", "absolute")) == "mean_residual" and cfg.get("mu_ckpt"):
        # FROZEN-μ corrector flavor ONLY (mu_ckpt; wiki/corrdiff_fc.md): sims are a
        # PHYS-ONLY regularizer (stage 3) — the div/curl matching term via
        # phys.target=sims, in PHYSICAL space, gated per sample by the loader's
        # availability mask. The JOINT flavor (joint_mean.enabled, also
        # target_mode=mean_residual) falls through to the Option-B path below with
        # its z-shipped sims child + in-step μ̄ rebase (wiki/joint.md).
        # They never build the interpolant or a direct MSE (Option B stays off).
        if xt_source != "stations":
            raise ValueError("mean_residual: xt_source must stay 'stations' (sims never build the interpolant)")
        if not sims_cfg:
            return None
        for bad in ("p_mask", "band_sigma", "lambda_sims", "lambda_station"):
            if bad in sims_cfg:
                raise ValueError(
                    f"mean_residual: cfg.sims.{bad} is an Option-B key — the corrector's sims term is "
                    "phys-only (phys.target=sims); only channel_vars / avail_min_frac / texture_gain apply"
                )
        if len(noise) != 1:
            raise ValueError(f"mean_residual sims need a single noise stream; model has {noise}.")
        pred_vars = (stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]]
        sims_vars = list(sims_cfg.get("channel_vars") or ["u10", "v10"])
        if sims_vars != ["u10", "v10"]:
            raise ValueError(
                f"mean_residual: sims.channel_vars must be [u10, v10] (the CurlDiv (u,v) pair, in order); "
                f"got {sims_vars}"
            )
        missing = [v for v in sims_vars if v not in pred_vars]
        if missing:
            raise ValueError(f"mean_residual: sims.channel_vars {missing} not in prediction variables {pred_vars}.")
        sup_cfg = next((c for c in cfg.dataset.get("datasets", {}).values() if c.get("supervise")), None)
        if sup_cfg is None:
            raise ValueError(
                "mean_residual: cfg.sims set but the dataset has no supervise child (dataset=meta_fc_sims)"
            )
        if bool(sup_cfg.get("normalize", False)):
            raise ValueError(
                "mean_residual: the sims supervise child must set normalize: false — it ships PHYSICAL; "
                "the loss residualizes it against the in-step μ and ÷s (r̃-units)"
            )
        # The shared isotropic const wind scale s: the matching term is computed in
        # r̃-UNITS — (sims − μ)/s vs x̂₁ — so phys.weight (and texture_gain) calibrate
        # 1:1 with the analysis campaign's z-space matching. Matching in physical
        # units is the identical term × s² (div/curl commute with the scalar rescale).
        from vernier.data.transforms import _mean_std

        s_std = _mean_std(str(cfg.get("residual_stats_name", "stations_residual")), sims_vars)[1]
        sims_spec = {
            "key": "sims_target",
            "avail_key": "sims_avail",
            "idx": [pred_vars.index(v) for v in sims_vars],
            "vars": sims_vars,
            "space": "physical",  # what the CHILD ships; the loss converts to r̃-units in-step
            "phys_only": True,
            "avail_min_frac": float(sims_cfg.get("avail_min_frac", 0.5)),
            "s_uv": float(s_std[0]),  # isotropic (u10 == v10, enforced by the stats funnel)
            # texture_gain keeps its analysis-campaign meaning in the μ frame: the
            # matching target is g·(sims − μ)/s — amplified deviation from the learned
            # mean background (WindNinja under-textures; 2-2.5 was the July '26 frontier).
            "texture_gain": float(sims_cfg.get("texture_gain", 1.0)),
        }
        if verbose:
            print(
                f"[sims] PHYS-ONLY (mean_residual) vars={sims_vars} idx={sims_spec['idx']} — physical child, "
                f"matching in r̃-units (÷s={sims_spec['s_uv']}) texture_gain={sims_spec['texture_gain']} "
                f"avail_min_frac={sims_spec['avail_min_frac']}; sims enter via phys.target=sims only"
            )
        return sims_spec
    if float(sims_cfg.get("lambda_sims", 0.0)) > 0 or xt_source != "stations":
        if cfg.get("target_mode", "absolute") not in ("residual", "mean_residual"):
            raise ValueError("cfg.sims requires a residual target_mode (the sims target is a residual).")
        if len(noise) != 1:
            raise ValueError(f"cfg.sims (Option B) requires a single noise stream; model has {noise}.")
        pred_vars = (stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]]
        sims_vars = list(sims_cfg.get("channel_vars") or ["wind_speed"])
        missing = [v for v in sims_vars if v not in pred_vars]
        if missing:
            raise ValueError(f"cfg.sims.channel_vars {missing} not in prediction variables {pred_vars}.")
        sims_idx = [pred_vars.index(v) for v in sims_vars]
        sim_chan_mask = torch.zeros(raw_model.input_configs[noise[0]].size[0], device=device)
        sim_chan_mask[sims_idx] = 1.0
        p_mask = float(sims_cfg.get("p_mask", 1.0))
        if not 0.0 <= p_mask <= 1.0:
            raise ValueError(f"cfg.sims.p_mask must be in [0, 1] (1 = ignore / dense); got {p_mask}")
        # band_sigma is a pure PARAMETER of xt_source=bandsplit (the Gaussian crossover σ,
        # px; λ½ ≈ 5.3σ) — it no longer switches the mode itself.
        band_sigma = float(sims_cfg.get("band_sigma", 0.0))
        if xt_source == "bandsplit" and not band_sigma > 0:
            raise ValueError("xt_source=bandsplit needs sims.band_sigma > 0 (the Gaussian crossover σ, px)")
        if band_sigma > 0 and xt_source != "bandsplit":
            raise ValueError(
                f"sims.band_sigma={band_sigma} only applies under xt_source=bandsplit (got {xt_source!r}) — "
                "band_sigma>0 no longer selects the band interpolant by itself"
            )
        if xt_source == "sims" and not float(sims_cfg.get("lambda_sims", 1.0)) > 0:
            raise ValueError("xt_source=sims trains on the dense sims FM loss — needs sims.lambda_sims > 0")
        # The sims child's configured `name` (e.g. sims/residual/hrrr_an/${residual_mode}) IS the
        # sims stats path — used for forward normalization (MetaNormalize, via the child) AND the
        # inverse de-residualization in eval_sample_metrics, so sims never borrows the station
        # residual stats. Falls back to the station residual stats if the child has no name.
        sup_cfg = next((c for c in cfg.dataset.get("datasets", {}).values() if c.get("supervise")), None)
        sims_resid_name = (
            str(sup_cfg.name)
            if (sup_cfg is not None and sup_cfg.get("name"))
            else cfg.get("residual_stats_name", "stations_residual")
        )
        # UNIT FIX: the sims child is z-scored with its OWN stats table while the model's
        # stream lives in the STATION-residual z-space (σ_station ≈ 2·σ_sims) — inserting
        # sims_target raw into r_sim demands 2× the physical texture from every loss that
        # consumes it (phys target=sims, L_sim, the bandinterp composite). Convert to the
        # model's z-units at the source; eval-side de-residualization (its own two-table
        # handling) is untouched.
        model_resid_name = cfg.get("residual_stats_name", "stations_residual")
        z_scale, z_offset = rescale_factors(sims_resid_name, model_resid_name, sims_vars)
        # texture_gain: explicit amplitude dial on the (unit-correct) sims texture target.
        # 1.0 = sims-faithful; WindNinja is known UNDER-textured vs real obs (station residuals
        # carry ~2x the variance — wiki/evals.md), so >1 asks for more texture than the solver
        # shows. 2.0 reproduces the pre-unit-fix behavior exactly (the accidental gain that
        # taught structure). Applies to every consumer of r_sim.
        texture_gain = float(sims_cfg.get("texture_gain", 1.0))
        z_scale = [s * texture_gain for s in z_scale]
        sims_spec = {
            "key": "sims_target",
            "idx": sims_idx,
            "vars": sims_vars,
            "resid_name": sims_resid_name,
            "to_model_z": (
                torch.tensor(z_scale, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(z_offset, device=device).view(1, -1, 1, 1, 1),
            ),
            "chan_w": (
                torch.tensor([lw.get(v, 1.0) for v in sims_vars], device=device)
                if any(v in lw for v in sims_vars)
                else None
            ),
            "sim_chan_mask": sim_chan_mask.view(1, -1, 1, 1, 1),
            "texture_gain": texture_gain,
            "xt_source": xt_source,
            "p_mask": p_mask,
            "band_sigma": band_sigma,
            "lambda_station": float(sims_cfg.get("lambda_station", 1.0)),
            "lambda_sims": float(sims_cfg.get("lambda_sims", 1.0)),
        }
        if verbose:
            mask_desc = (
                f"p_mask={p_mask} (~{p_mask:.0%} pixels masked)" if random_mask_active(p_mask) else "no mask (dense)"
            )
            xt_desc = {
                "stations": "xt_source=stations (STATION-ONLY x_t — sims enter via aux losses only)",
                "sims": "xt_source=sims (dense sims FM target)",
                "bandsplit": f"xt_source=bandsplit σ={band_sigma:.1f}px (composite target)",
            }[xt_source]
            print(
                f"[sims] OPTION B vars={sims_vars} idx={sims_idx} resid_name={sims_resid_name!r} "
                f"->model-z scale={[round(s, 3) for s in z_scale]} (texture_gain={texture_gain}) "
                f"λ_station={sims_spec['lambda_station']} λ_sims={sims_spec['lambda_sims']} {mask_desc} "
                f"(station off-station fill = residual_unsup_fill={cfg.get('residual_unsup_fill', 'zero')!r}) "
                f"{xt_desc}"
            )
    return sims_spec


def build_skin_spec(cfg: DictConfig, raw_model, stream_vars, noise, device: torch.device, *, verbose=False):
    """``cfg.skin`` → the auxiliary ECOSTRESS skin_t runtime spec (``None`` when
    disabled). The supervised channel is fed only by a ``supervise: true`` ECOSTRESS child
    (mirrors the sims child): the station loss never touches skin_t (stations carry no
    skin_t obs → all-NaN target → all-False mask), and this spec drives a loss on that
    channel gated by the child's per-cell availability mask. See the ``skin_ecostress``
    master + wiki/data/ECOSTRESS.md.

    Returned dict keys:
      ``key``        — batch tensor key of the ECOSTRESS target (``skin_t_target``)
      ``avail_key``  — batch key of the finiteness/coverage mask (``skin_t_avail``)
      ``idx``        — model output-channel indices for the supervised channel
      ``to_model_z`` — (scale, offset) rescaling the child's residual z-space to the
                       model's (station-residual) z-space (identity when they share a table;
                       identity and unused under ``loss: corr``)
      ``resid_name`` — the child's residual stats path (for eval de-residualization)
      ``lambda_skin``— loss weight (``cfg.skin.weight``)
      ``var``        — the supervised channel's var name (``skin_t``, or ``t2m`` under corr)
      ``target_var`` — the supervise child's var the target is read from (``skin_t``)
      ``loss``       — ``"mse"`` (masked MSE in model z; the channel is the observed quantity)
                       or ``"corr"`` (per-tile Pearson correlation over covered cells — the
                       observation is a different quantity, e.g. LST guiding t2m; the child
                       ships physical units via ``physical_target: true``, and the target is
                       never merged into the station target)
      ``min_cells``  — corr only: covered cells a tile needs to count
    """
    skin_cfg = cfg.get("skin")
    if not skin_cfg:
        return None
    weight = float(skin_cfg.get("weight", 0.0))
    if not weight > 0:
        return None
    if len(noise) != 1:
        raise ValueError(f"cfg.skin requires a single noise stream; model has {noise}.")
    pred_vars = (stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]]
    skin_var = str(skin_cfg.get("channel_var", "skin_t"))
    target_var = str(skin_cfg.get("target_var", skin_var))
    loss_mode = str(skin_cfg.get("loss", "mse"))
    if loss_mode not in ("mse", "corr"):
        raise ValueError(f"cfg.skin.loss must be 'mse' or 'corr', got {loss_mode!r}")
    if loss_mode == "mse" and target_var != skin_var:
        raise ValueError(
            f"cfg.skin.loss=mse supervises the channel with the SAME quantity: target_var={target_var!r} "
            f"must equal channel_var={skin_var!r} (use loss: corr for a different observed quantity)"
        )
    if skin_var not in pred_vars:
        raise ValueError(
            f"cfg.skin.channel_var={skin_var!r} not in prediction variables {pred_vars} — add it to the "
            "stations target + hrrr lr (output_channels) via dataset=meta_ecostress_skin."
        )
    skin_idx = [pred_vars.index(skin_var)]
    # Discover the supervise child that ships the target var (its data_vars group key is the
    # batch key prefix, e.g. {skin_t: [skin_t]} -> skin_t_target / skin_t_avail).
    sup_key = sup_name = None
    sup_physical = False
    for c in cfg.dataset.get("datasets", {}).values():
        if not c.get("supervise"):
            continue
        for gk, vs in (c.get("data_vars", {}) or {}).items():
            if target_var in list(vs):
                sup_key, sup_name = gk, (str(c.name) if c.get("name") else None)
                sup_physical = bool(c.get("physical_target", False))
                break
        if sup_key is not None:
            break
    if sup_key is None:
        raise ValueError(
            f"cfg.skin is set but no supervise child provides {target_var!r} (dataset=meta_ecostress_skin adds it)."
        )
    if loss_mode == "corr" and not sup_physical:
        raise ValueError(
            f"cfg.skin.loss=corr needs the supervise child shipping {target_var!r} to set physical_target: true "
            "(+ normalize: false): the observation is a different quantity from the channel, so there is no "
            "background residual to form"
        )
    model_resid_name = cfg.get("residual_stats_name", "stations_residual")
    if loss_mode == "corr":
        resid_name = sup_name or "physical"
        z_scale, z_offset = [1.0], [0.0]  # scale-free loss: the physical target is used as shipped
    else:
        from vernier.data.transforms import rescale_factors

        resid_name = sup_name or model_resid_name
        # Convert the child's residual z-space to the model's; identity when they share a
        # table (the ECOSTRESS child reuses stations/residual/..., where skin_t was added).
        z_scale, z_offset = rescale_factors(resid_name, model_resid_name, [skin_var])
    skin_spec = {
        "key": f"{sup_key}_target",
        "avail_key": f"{sup_key}_avail",
        "idx": skin_idx,
        "to_model_z": (
            torch.tensor(z_scale, device=device).view(1, -1, 1, 1, 1),
            torch.tensor(z_offset, device=device).view(1, -1, 1, 1, 1),
        ),
        "resid_name": resid_name,
        "lambda_skin": weight,
        "var": skin_var,
        "target_var": target_var,
        "loss": loss_mode,
        "min_cells": int(skin_cfg.get("min_cells", 64)),
    }
    if verbose:
        if loss_mode == "corr":
            print(
                f"[skin] AUX ECOSTRESS {target_var} -> channel {skin_var} idx={skin_idx} key={skin_spec['key']!r} "
                f"loss=corr (per-tile Pearson r over covered cells, min_cells={skin_spec['min_cells']}) λ={weight}; "
                "physical target, never merged into the station target"
            )
        else:
            print(
                f"[skin] AUX ECOSTRESS {skin_var} idx={skin_idx} key={skin_spec['key']!r} "
                f"resid_name={resid_name!r} ->model-z scale={[round(s, 3) for s in z_scale]} "
                f"offset={[round(o, 3) for o in z_offset]} λ={weight} (masked FM loss gated by "
                f"{skin_spec['avail_key']}; station loss never touches this channel)"
            )
    return skin_spec


def build_mean_spec(cfg: DictConfig, raw_model, stream_vars, *, verbose=False):
    """``cfg.joint_mean`` → the joint mean-corrector runtime spec (``None`` when
    disabled). The config surgery lives in :func:`_apply_joint_mean` (load_cfg);
    this validates the composed MODEL (clean mean head present) and resolves the
    constants the train step needs. See wiki/joint.md."""
    jm = cfg.get("joint_mean")
    if not jm or not jm.get("enabled", False):
        return None
    flags = list(getattr(raw_model, "_clean_out_flags", []))
    if not any(flags):
        raise ValueError("joint_mean: model has no clean output head — compose via load_cfg (_apply_joint_mean)")
    baseline = str(jm.get("baseline", "ema"))
    if baseline not in ("ema", "model", "forecast", "analysis"):
        raise ValueError(f"joint_mean.baseline must be ema|model|forecast|analysis, got {baseline!r}")
    out_idx = flags.index(True)
    sidx = raw_model._output_stream_indices[out_idx]
    bg_stream = raw_model._node_input_names[raw_model.stream_names[sidx]][0]
    primary = noise_stream_names(raw_model)[0]
    fm_vars = list(stream_vars[primary] or [])
    # The mean head spans the bg child's FULL variable list; the FM head may cover a
    # SUBSET (e.g. joint_sims_uv: winds-only FM over a 4-var mean). fm_slice maps FM
    # channels into mean channels (None when the lists coincide — the common case).
    mean_vars = list(next(iter(cfg.dataset.datasets[bg_stream].data_vars.values())))
    missing = [v for v in fm_vars if v not in mean_vars]
    if missing:
        raise ValueError(f"joint_mean: FM target vars {missing} missing from the {bg_stream!r} child {mean_vars}")
    sl = [mean_vars.index(v) for v in fm_vars]
    fm_slice = None if sl == list(range(len(mean_vars))) else sl
    head_ch = int(raw_model.unpatchify_modules[out_idx].out_channels)
    if head_ch != len(mean_vars):
        raise ValueError(
            f"joint_mean: clean mean head has {head_ch} channels but the {bg_stream!r} child "
            f"carries {len(mean_vars)} vars {mean_vars} — they must match channel-for-channel"
        )
    if fm_slice is not None and str(jm.get("target", "analysis")) == "stations":
        warnings.warn(
            f"joint_mean.target=stations with FM vars {fm_vars} ⊂ mean vars {mean_vars}: the mean head's "
            f"non-FM channels ({sorted(set(mean_vars) - set(fm_vars))}) get NO training signal (stations ship "
            "FM vars only) — their Δ̂ stays ≈0 (zero-init) and the product degenerates to the raw forecast. "
            "Use joint_mean.target=analysis for dense supervision of all mean channels."
        )
    spec = {
        "n_noise": int(raw_model.n_noise_outputs),
        "variables": fm_vars,
        "mean_variables": mean_vars,
        "fm_slice": fm_slice,
        "bg_stream": bg_stream,
        "bg_stats_name": str(cfg.dataset.datasets[bg_stream].name),
        "an_key": "analysis_sup",
        "an_resid_name": str(jm.an_residual_stats_name),
        "resid_name": str(cfg.residual_stats_name),
        "residual_mode": str(cfg.get("residual_mode", "nearest")),
        "baseline": baseline,
        "refresh_every": max(1, int(jm.get("refresh_every", 100))),
        "target": str(jm.get("target", "analysis")),
        "mean_grid": str(jm.get("mean_grid", "coarse")),
        "lambda_an": float(jm.get("lambda_an", 1.0)),
        "lambda_stn_mean": float(jm.get("lambda_stn_mean", 0.0)),
    }
    if verbose:
        print(
            f"[joint_mean] target={spec['target']} mean_grid={spec['mean_grid']} baseline={baseline} "
            f"λ_an={spec['lambda_an']} λ_stn_μ={spec['lambda_stn_mean']} "
            f"bg={bg_stream}({spec['bg_stats_name']}) Δ-z={spec['an_resid_name']!r} r-z={spec['resid_name']!r}"
        )
    return spec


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

    sd = torch.load(path, map_location="cpu", weights_only=True)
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
    from the raw meta dict without feeding them to the model (wiki/prior.md)."""
    if not prior_spec_active(cfg):
        return ()
    # hrrr_wind_frame=earth: the wind physics rotates earth<->grid by each sample's centre
    # longitude, so `lon` ships whenever the prior is active (wiki/data/wind_frame.md).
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


# CurlDiv reductions whose value is invariant under a uniform rotation of the wind pair when
# lam_div == lam_curl: rotating (u, v) by a rotates (div, curl) by a (div' = c·div + s·curl,
# curl' = c·curl − s·div), so div² + curl² (l2) and the joint (div, curl) norm (fair_energy) are
# unchanged; l1 / fair_crps score the coordinates separately and are not.
_FRAME_INVARIANT_CURLDIV = ("l2", "fair_energy")


def check_wind_frame_losses(cfg: DictConfig) -> None:
    """Refuse the frame-sensitive kinematic losses under ``hrrr_wind_frame: earth``.

    CurlDivLoss and the divergence regularizer differentiate along the GRID axes. On earth-relative
    winds a CurlDiv term is still exact when it is rotation-invariant (equal div/curl weights with an
    ``l2`` / ``fair_energy`` reduction — the angle varies by < 0.25° across a tile, so the field is a
    uniform rotation to that accuracy), so only those are allowed; the divergence-only regularizer
    (``div.weight``) is never invariant. Rather than rotating each loss input back to the grid, the
    sensitive configurations raise (recipe D runs none of them). No-op in the grid frame."""
    if cfg_wind_frame(cfg) != "earth":
        return
    why = "differentiates along the grid axes and is not rotation-invariant (wiki/data/wind_frame.md)"
    phys = cfg.get("phys") or {}
    if float(phys.get("weight", 0.0) or 0.0) > 0:
        red = str(phys.get("reduction", "l2")).lower()
        lam_d, lam_c = float(phys.get("lam_div", 1.0)), float(phys.get("lam_curl", 1.0))
        if red not in _FRAME_INVARIANT_CURLDIV or lam_d != lam_c:
            raise ValueError(
                f"hrrr_wind_frame=earth: phys CurlDiv loss (reduction={red}, lam_div={lam_d}, lam_curl={lam_c}) {why}; "
                f"use reduction in {_FRAME_INVARIANT_CURLDIV} with lam_div == lam_curl, or hrrr_wind_frame=grid"
            )
    ph = cfg.get("phys_head") or {}
    if ph.get("variant") is not None and float(ph.get("struct_fc_weight", 0.0) or 0.0) > 0:
        red = str(ph.get("struct_fc_reduction", "l2")).lower()
        if red not in _FRAME_INVARIANT_CURLDIV:
            raise ValueError(
                f"hrrr_wind_frame=earth: phys_head struct CurlDiv loss (struct_fc_reduction={red}) {why}; "
                f"use one of {_FRAME_INVARIANT_CURLDIV}, or hrrr_wind_frame=grid"
            )
    if float((cfg.get("div") or {}).get("weight", 0.0) or 0.0) > 0:
        raise ValueError(
            f"hrrr_wind_frame=earth: the divergence regularizer (div.weight > 0) {why}; use hrrr_wind_frame=grid"
        )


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
    from vernier.physics.prior_pins import gate_float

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
        or gate_float(pc.get("stab_k", 0.0)) > 0
        # TIER-3a Froude-blocking alpha is dtemp-driven too (build_prior_spec need_dtemp_wind)
        # — inert unless projection=layers|mesh, so gate it the same way.
        or (str(pc.get("projection", "depth")) in ("layers", "mesh") and gate_float(pc.get("stab_alpha_k", 0.0)) > 0.0)
        or (bool(pc.get("mo_init", False)) and float(pc.get("mo_stab_k", 0.0)) != 0.0)
        or bool(pc.get("mo_psi", False))
    )
    # the bulk speed factor's stability term reads dtemp like the thermo knobs (build_prior_spec need_dtemp_speed)
    speed_dtemp = gate_float(pc.get("speed_k1", 0.0)) != 0.0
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
    if bool(pc.get("veer", False)) or gate_float(pc.get("h0_blh_c", 0.0)) > 0.0:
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
    order, when the ``hrrr`` input is only a channel view of it (``InputConfig.source_channels``,
    phys_head.temperature_mode=multi_xt); None when ``hrrr`` carries them all."""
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
# Every ``prior_cfg.get("<key>")`` / ``prior.<key>`` read in train.py or phys_head.py is listed here;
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
        "temperature_mode",
        "temperature_mean",
        "terrain_stream",
        "aux_stream",
        "rough_stream",
        "aef_stream",
        "fm_ref_gain",
        "base_loss_weight",
        "struct_fc_weight",
        "struct_fc_reduction",
        "struct_fc_energy_normalization",
        "struct_band_weights",
        "pair_corr_weight",
        "log_s_weight",
        "pair_min_pairs",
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
    "phys_head.power_reg": "two-sided log band-power regulariser, retired 2026-10-22 (wiki/losses.md); use phys_head.spec_weight",
    "phys_head.power_reg_gain": "gain of the retired phys_head.power_reg",
}


# Retired phys_head keys (2026-11-03 final-S2 port): the campaign branches' thermo spectral ceiling and EO-term penalty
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
    with nothing in the log (2026-10-19 training-path audit, M6). Raises ``ValueError`` naming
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
            "_PRIOR_GLUE_KEYS / _THERMO_GLUE_KEYS / _PHYS_HEAD_KEYS in vernier/train.py."
        )


def build_prior_spec(cfg: DictConfig, raw_model, stream_vars, noise, device: torch.device, *, verbose=False):
    """Differentiable physics-prior spec (``cfg.prior``; wiki/prior.md): everything
    the per-batch GPU-side prior computation needs, resolved ONCE at startup —
    variable indices, de/re-normalization stats tensors, grid geometry, and the
    :class:`vernier.physics.WindPriorConfig`. Active iff ``phys.target=prior``;
    returns ``None`` otherwise. The prior is computed ON THE BATCH from streams
    the model already receives (``hrrr`` + ``terrain`` conditioning) plus the
    ``roughness`` extra-key child — so it sees the SAME crops/flips as the
    target and no second data path exists to drift out of sync."""
    from vernier.data.dummy import required_metadata_keys
    from vernier.data.transforms import _mean_std
    from vernier.physics import ThermoPriorConfig, WindPriorConfig

    prior_cfg = cfg.get("prior", {}) or {}
    as_mean = bool(prior_cfg.get("as_mean", False))
    if not prior_spec_active(cfg):
        return None
    check_prior_cfg_keys(cfg)
    if cfg.get("target_mode", "absolute") != "residual":
        raise ValueError("phys.target=prior / prior.as_mean needs target_mode=residual")
    if len(noise) != 1 and OmegaConf.select(cfg, "phys_head.temperature_mode") != "multi_xt":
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
    # No roughness child: allowed only for a prior that does not read it (WindPriorConfig.uses_roughness(), checked
    # once the config is built below; e.g. the materialized release, which ships no roughness).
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
        cold_pool_c=float(tp_cfg.get("cold_pool_c", 0.0)),
        td_valley_k=float(tp_cfg.get("td_valley_k", 0.0)),
        td_valley_d=float(tp_cfg.get("td_valley_d", 150.0)),
        td_cap_grad=bool(tp_cfg.get("td_cap_grad", True)),
        coast_t=float(tp_cfg.get("coast_t", 0.0)),
        coast_td=float(tp_cfg.get("coast_td", 0.0)),
        coast_L=float(tp_cfg.get("coast_L", 25000.0)),
        lc_t=float(tp_cfg.get("lc_t", 0.0)),
        lc_td=float(tp_cfg.get("lc_td", 0.0)),
        stab_dT0=float(tp_cfg.get("stab_dT0", 3.0)),
        l_coarse=float(tp_cfg.get("l_coarse", 3000.0)),
        td_cap=bool(tp_cfg.get("td_cap", True)),
    )
    thermo_gain = float(tp_cfg.get("gain", 1.0))
    thermo_pred = {v: pred_vars.index(v) for v in ("t2m", "td") if v in pred_vars}
    # The variables the thermo prior COMPUTES. Ordinarily the primary's t2m/td channels. Under
    # phys_head.temperature_mode the temperature mean is bicubic HRRR unless
    # phys_head.temperature_mean=prior; multi_xt carries t2m/td on xt_temp, so there the prior
    # computes them with no primary channel (thermo_pred stays empty).
    if OmegaConf.select(cfg, "phys_head.temperature_mode"):
        _tm_prior = str(OmegaConf.select(cfg, "phys_head.temperature_mean", default="bicubic")) == "prior"
        thermo_prior_vars = ["t2m", "td"] if _tm_prior else []
        thermo_pred = {v: i for v, i in thermo_pred.items() if v in thermo_prior_vars}
    else:
        thermo_prior_vars = sorted(thermo_pred)
    # ANY thermo term activates the thermo channels — not just the lapse gammas. Gating on
    # the gammas alone silently killed the coastal/land-cover terms in lapse-ablation configs
    # (gamma_t=0 + coast_t!=0 shipped the coastal child but never computed the term).
    thermo_active = bool(thermo_prior_vars) and (
        tcfg.gamma_t > 0
        or tcfg.gamma_td > 0
        or (tcfg.gamma_td_up is not None and tcfg.gamma_td_up > 0)
        or tcfg.gamma_t_stab > 0
        or tcfg.cold_pool_c > 0
        or tcfg.td_valley_k > 0
        or tcfg.coast_t != 0.0
        or tcfg.coast_td != 0.0
        or tcfg.lc_t != 0.0
        or tcfg.lc_td != 0.0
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
    from vernier.physics.prior_pins import gate_float as _gate_float

    thermo_key = None
    thermo_idx = None
    dtemp_t2m_hrrr: tuple[int, float, float] | None = None  # (hrrr idx, mean, std) when sourced from hrrr
    need_dtemp_wind = (
        float(prior_cfg.get("c_temp", 0.0)) > 0
        or _gate_float(prior_cfg.get("stab_k", 0.0)) > 0
        # TIER-3a: the stability-dependent layered alpha is dtemp-driven too — ship the
        # thermo child when it is on (projection=layers|mesh) so dtemp is available (else inert).
        or (
            str(prior_cfg.get("projection", "depth")) in ("layers", "mesh")
            and _gate_float(prior_cfg.get("stab_alpha_k", 0.0)) > 0
        )
        # mesh mo_stab_k (MO-Psi dose bend) is dtemp-driven too
        or (bool(prior_cfg.get("mo_init", False)) and float(prior_cfg.get("mo_stab_k", 0.0)) != 0.0)
        # mo_psi needs t2m for the energy budget
        or bool(prior_cfg.get("mo_psi", False))
    )
    # the bulk speed factor's stability term (prior.speed_k1) reads dtemp like the thermo knobs: off the model's
    # own conditioner streams when they carry t2m + skin_t (the forecast at valid time, no analysis leak), else
    # the hrrr_thermo child
    need_dtemp_speed = _gate_float(prior_cfg.get("speed_k1", 0.0)) != 0.0
    need_dtemp_thermo = thermo_active and (
        tcfg.gamma_t_stab > 0 or tcfg.cold_pool_c > 0 or tcfg.lc_t != 0.0 or tcfg.lc_td != 0.0
    )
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
    _need_blh = _gate_float(prior_cfg.get("h0_blh_c", 0.0)) > 0.0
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

    # Optional STATIC coastal child (dist_coast_km on the terrain grid): drives the thermo
    # prior's marine-layer bias terms coast_t/coast_td (SIGNED amplitudes; != 0 activates).
    # Same shipping contract as roughness — extra key, physical units, never a model input.
    coastal_key = None
    coastal_idx: int | None = None
    if thermo_active and (tcfg.coast_t != 0.0 or tcfg.coast_td != 0.0):
        coastal_child = children.get("coastal")
        if coastal_child is None:
            raise ValueError(
                "prior.thermo.coast_t/coast_td != 0 needs the `coastal` dataset child (dist_coast_km) — "
                "compose dataset=meta_prior_coastal_terrain (build the zarr with scripts/make_coastal_zarr.py)"
            )
        if bool(coastal_child.get("normalize", False)):
            raise ValueError("the coastal child must be normalize: false (the prior wants physical km)")
        coastal_key = next(iter(coastal_child.data_vars))
        coastal_vars = list(next(iter(coastal_child.data_vars.values())))
        if "dist_coast_km" not in coastal_vars:
            raise ValueError(f"coastal child is missing dist_coast_km (have {coastal_vars})")
        coastal_idx = coastal_vars.index("dist_coast_km")

    # Optional STATIC land-cover thermal child ([lc_thermal, lc_thermal_coarse]): drives the
    # day-gated lc_t/lc_td contrast terms (SIGNED; != 0 activates). Needs dtemp (gated above).
    landcover_key = None
    landcover_idx: list[int] | None = None
    if thermo_active and (tcfg.lc_t != 0.0 or tcfg.lc_td != 0.0):
        lc_child = children.get("landcover")
        if lc_child is None:
            raise ValueError(
                "prior.thermo.lc_t/lc_td != 0 needs the `landcover` dataset child "
                "([lc_thermal, lc_thermal_coarse]) — compose dataset=meta_prior_full_terrain "
                "(build the zarr with scripts/make_landcover_zarr.py)"
            )
        if bool(lc_child.get("normalize", False)):
            raise ValueError("the landcover child must be normalize: false (the prior wants raw susceptibility)")
        landcover_key = next(iter(lc_child.data_vars))
        lc_vars = list(next(iter(lc_child.data_vars.values())))
        missing_lc = [v for v in ("lc_thermal", "lc_thermal_coarse") if v not in lc_vars]
        if missing_lc:
            raise ValueError(f"landcover child is missing {missing_lc} (have {lc_vars})")
        landcover_idx = [lc_vars.index("lc_thermal"), lc_vars.index("lc_thermal_coarse")]
    # NOTE: alpha_net is the ONLY WindPriorConfig field intentionally absent here — it is an
    # nn.Module injected by calibrate_prior, not a yaml scalar. Every other field MUST be
    # forwarded; tests/test_prior_spec_completeness.py enforces this (the dropped-field family).
    # Scalars whose yaml value is the string "auto" resolve from the mode-aware pin
    # registry (configs/prior_pins.yaml) — the calibrated set differs per momentum mode.
    from vernier.physics.prior_pins import PIN_SCALARS, pin_row_solve, region_key, resolve_auto_pins

    if (
        any(str(prior_cfg.get(k)) == "auto" for k in PIN_SCALARS)
        and str(prior_cfg.get("projection", "depth")) != "mesh"
    ):
        raise ValueError(
            "[prior-pins] 'auto' scalars require prior.projection=mesh — every registry row is a "
            f"MESH fit (H0's meaning differs per projection); got projection={prior_cfg.get('projection')!r}. "
            "Set the scalars explicitly for non-mesh projections."
        )
    # The run's CG solve: "auto" resolves the constants fitted on it (a converged registry row keeps its
    # jacobi@200 constants, so rescoring a pre-2026-10-14 run rebuilds the prior it trained with).
    _pc = str(prior_cfg.get("proj3d_precond", "jacobi"))
    _run_solve = "fastpoisson" if _pc == "fastpoisson" else f"{_pc}@{int(prior_cfg.get('proj3d_iters', 200))}"
    _pin_vals = resolve_auto_pins(
        {k: prior_cfg.get(k) for k in PIN_SCALARS},
        solve=_run_solve,
        momentum_iters=int(prior_cfg.get("momentum_iters", 0)),
        momentum_scheme=str(prior_cfg.get("momentum_scheme", "central")),
        momentum_visc=float(prior_cfg.get("momentum_visc", 0.0)),
        momentum_drag=float(prior_cfg.get("momentum_drag", 0.0)),
        momentum_layers=bool(prior_cfg.get("momentum_layers", False)),
        target_res_px=int(cfg.get("target_res_px", 0)),
        region=region_key(cfg.get("region")),
    )

    def _pv(key: str, default: float) -> float:
        return _pin_vals[key] if key in _pin_vals else float(prior_cfg.get(key, default))

    if _pin_vals:
        _row_solve = pin_row_solve(
            momentum_iters=int(prior_cfg.get("momentum_iters", 0)),
            momentum_scheme=str(prior_cfg.get("momentum_scheme", "central")),
            momentum_visc=float(prior_cfg.get("momentum_visc", 0.0)),
            momentum_drag=float(prior_cfg.get("momentum_drag", 0.0)),
            momentum_layers=bool(prior_cfg.get("momentum_layers", False)),
            target_res_px=int(cfg.get("target_res_px", 0)),
            region=region_key(cfg.get("region")),
            solve=_run_solve,
        )
        if _row_solve is not None and _row_solve != _run_solve:
            warnings.warn(
                f"[prior-pins] 'auto' resolved {sorted(_pin_vals)} from configs/prior_pins.yaml, whose row was "
                f"fitted on the {_row_solve} solve, but this run uses {_run_solve}: set explicit constants "
                "fitted on this solve (prior_catalog), or match the row's solve.",
                stacklevel=1,
            )

    pcfg = WindPriorConfig(
        z_out=float(prior_cfg.get("z_out", 10.0)),
        h_b=_pv("h_b", 100.0),
        a_jh=float(prior_cfg.get("a_jh", 1.0)),
        jh_enabled=bool(prior_cfg.get("jh_enabled", True)),
        jh_L_c=float(prior_cfg.get("jh_L_c", 1000.0)),
        jh_z0_rep=float(prior_cfg.get("jh_z0_rep", 0.03)),
        k_cutoff_slope=float(prior_cfg.get("k_cutoff_slope", 0.3)),
        projection=str(prior_cfg.get("projection", "depth")),
        H0=_pv("H0", 1500.0),
        proj3d_layers=int(prior_cfg.get("proj3d_layers", 3)),
        # Absent keys mean the LEGACY solve (pre-2026-10-13 saved cfg.yaml files carry neither key and were
        # trained on jacobi@200); new configs set fastpoisson / 1000 explicitly (configs/prior_terrain*.yaml).
        proj3d_iters=int(prior_cfg.get("proj3d_iters", 200)),
        proj3d_tol=float(prior_cfg.get("proj3d_tol", 1e-4)),
        proj3d_precond=str(prior_cfg.get("proj3d_precond", "jacobi")),
        proj3d_recon=str(prior_cfg.get("proj3d_recon", "central")),
        proj3d_forcing=str(prior_cfg.get("proj3d_forcing", "full")),
        proj3d_remove=str(prior_cfg.get("proj3d_remove", "full")),
        proj3d_anom_l=float(prior_cfg.get("proj3d_anom_l", 3000.0)),
        proj3d_pad_px=int(prior_cfg.get("proj3d_pad_px", 0)),
        proj3d_terrain_sigma_px=float(prior_cfg.get("proj3d_terrain_sigma_px", 0.0)),
        rough_coarse_d=bool(prior_cfg.get("rough_coarse_d", False)),
        proj3d_alpha=_pv("proj3d_alpha", 1.0),
        proj3d_vgrowth=float(prior_cfg.get("proj3d_vgrowth", 1.0)),
        mo_init=bool(prior_cfg.get("mo_init", False)),
        mo_blend=float(prior_cfg.get("mo_blend", 1.0)),
        alpha_source=str(prior_cfg.get("alpha_source", "fixed")),
        mo_psi=bool(prior_cfg.get("mo_psi", False)),
        bg_prefilter=float(prior_cfg.get("bg_prefilter", 0.0)),
        z0c_smooth_px=float(prior_cfg.get("z0c_smooth_px", 0.0)),
        momentum_iters=int(prior_cfg.get("momentum_iters", 0)),
        momentum_c=float(prior_cfg.get("momentum_c", 0.5)),
        momentum_floor=float(prior_cfg.get("momentum_floor", 0.5)),
        momentum_visc=float(prior_cfg.get("momentum_visc", 0.0)),
        momentum_scheme=str(prior_cfg.get("momentum_scheme", "central")),
        momentum_layers=bool(prior_cfg.get("momentum_layers", False)),
        momentum_drag=float(prior_cfg.get("momentum_drag", 0.0)),
        momentum_drag_h=float(prior_cfg.get("momentum_drag_h", 0.0)),
        momentum_drag_layers=str(prior_cfg.get("momentum_drag_layers", "all")),
        momentum_tol=float(prior_cfg.get("momentum_tol", 0.0)),
        veer=bool(prior_cfg.get("veer", False)),
        veer_z=float(prior_cfg.get("veer_z", 80.0)),
        # float(), NOT _gate_float: h0_blh_c is not a registry pin, so "auto" is meaningless
        # for it and must raise rather than silently resolve to the gate's 1.0 sentinel.
        h0_blh_c=float(prior_cfg.get("h0_blh_c", 0.0)),
        h0_blh_min=float(prior_cfg.get("h0_blh_min", 300.0)),
        h0_blh_max=float(prior_cfg.get("h0_blh_max", 6000.0)),
        wn_solar_slope=bool(prior_cfg.get("wn_solar_slope", False)),
        wn_surface_props=bool(prior_cfg.get("wn_surface_props", False)),
        mo_stab_k=float(prior_cfg.get("mo_stab_k", 0.0)),
        stab_alpha_k=_pv("stab_alpha_k", 0.0),
        speed_k0=float(prior_cfg.get("speed_k0", 0.0)),
        speed_k1=float(prior_cfg.get("speed_k1", 0.0)),
        div_source_c=float(prior_cfg.get("div_source_c", 0.0)),
        diurnal_c=float(prior_cfg.get("diurnal_c", 0.0)),
        diurnal_c_night=float(prior_cfg.get("diurnal_c_night", 0.15)),
        c_temp=float(prior_cfg.get("c_temp", 0.0)),
        stab_k=_pv("stab_k", 0.0),
        stab_dT0=float(prior_cfg.get("stab_dT0", 3.0)),
        rough_gamma=_pv("rough_gamma", 1.0),
        veg_shear_c=float(prior_cfg.get("veg_shear_c", 0.0)),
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
    if pcfg.diurnal_c > 0 and verbose:
        added = sorted(set(extra_meta) - set(required_metadata_keys(raw_model)))
        print(
            f"[prior] diurnal_c={float(pcfg.diurnal_c):g} > 0: loader ships extra meta {added} for solar time "
            "(read by the prior, NOT fed to the model) — callers pass extra_meta_keys=prior_extra_meta_keys(cfg)."
        )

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
    if rough_key is None and (
        pcfg.uses_roughness() or (hybrid_fine and dataclasses.replace(pcfg, **hybrid_fine).uses_roughness())
    ):
        raise ValueError(
            "phys.target=prior needs the `roughness` dataset child (z0/d/z0_coarse @100m) — "
            "compose dataset=meta_prior_terrain (build the zarr with scripts/make_roughness_zarr.py); only a prior "
            "that reads no roughness (rough_gamma 0, no vegetation shear / MO / momentum drag) runs without it"
        )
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
        # model streams that are channel VIEWS of the hrrr child (multi_xt: hrrr = u10/v10,
        # hrrr_temp = t2m/td), concatenated back into the child's channel order for the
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
        # every variable the thermo prior computes ([] when inactive) — thermo_pred's keys, plus
        # multi_xt's xt_temp t2m/td, which have no primary channel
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
        # hrrr_wind_frame (wiki/data/wind_frame.md): "earth" = the batch winds are earth-relative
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
    if OmegaConf.select(cfg, "phys_head.temperature_mode") == "single_xt":
        from vernier.temperature_targets import temperature_spec

        temp_spec = temperature_spec(cfg)
        spec["bicubic_temperature_bias"] = [-m / s for m, s in zip(temp_spec["mean"], temp_spec["std"])]
    if verbose:
        print(
            f"[prior] GPU-side physics target: uv_idx={spec['uv_idx']} dx={spec['dx']}m "
            f"upsample={spec['upsample_mode']} jh={'on' if pcfg.jh_enabled else 'off'}(a_jh={pcfg.a_jh}) "
            f"h_b={pcfg.h_b}(gamma={pcfg.rough_gamma}) projection={pcfg.projection}(H0={pcfg.H0}) "
            f"div_source_c={pcfg.div_source_c} diurnal_c={pcfg.diurnal_c} "
            f"c_temp={pcfg.c_temp} stab_k={pcfg.stab_k}(dT0={pcfg.stab_dT0}) veg_shear_c={pcfg.veg_shear_c} "
            f"thermo_child={'on' if thermo_key else 'off'} gain={spec['gain']} "
            f"— calibrate the scalars with scripts/calibrate_prior.py before trusting them (wiki/prior.md)"
        )
        if thermo_active:
            print(
                f"[prior] THERMO prior on {sorted(thermo_pred)}: gamma_t={tcfg.gamma_t} "
                f"gamma_t_stab={tcfg.gamma_t_stab} gamma_td={tcfg.gamma_td} gamma_td_up={tcfg.gamma_td_up} "
                f"cold_pool_c={tcfg.cold_pool_c} coast_t={tcfg.coast_t} coast_td={tcfg.coast_td} "
                f"(L={tcfg.coast_L}m, child={'on' if coastal_key else 'off'}) "
                f"lc_t={tcfg.lc_t} lc_td={tcfg.lc_td} (child={'on' if landcover_key else 'off'}) "
                f"l_coarse={tcfg.l_coarse}m td_cap={tcfg.td_cap} "
                f"— calibrate with scripts/calibrate_prior.py --fit-thermo [--fit-thermo-stab --night | --fit-coastal]"
            )
    return spec


def thermo_prior_phys(
    pres: torch.Tensor,
    hrrr_raw: torch.Tensor,
    var_names: list[str],
    thermo_pred: dict,
    *,
    mode: str,
    resid_name: str,
    hrrr_name: str,
) -> torch.Tensor | None:
    """The thermo prior in physical K for the sample figure: ``pres`` is one sample's prior-only
    residual ``(C_pred, T, h, w)`` in model z (compute_prior_residual), ``hrrr_raw`` the normalized
    background ``(C, T, h', w')`` in ``var_names`` order, ``thermo_pred`` maps a thermo variable to
    its channel in ``pres``. Returns ``(Ct, T, h, w)`` in ``var_names`` order (background +
    sigma * residual, the wind panel's own inversion), or None without a thermo prior."""
    from vernier.data.transforms import residual_to_absolute

    tv = [v for v in var_names if v in thermo_pred]
    if not tv:
        return None
    return residual_to_absolute(
        torch.stack([pres[thermo_pred[v]] for v in tv], dim=0),
        hrrr_raw[[var_names.index(v) for v in tv]],
        mode=mode,
        variables=tv,
        dim=0,
        resid_name=resid_name,
        hrrr_name=hrrr_name,
    )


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
            # the gain is the WIND-texture over-drive (CurlDivLoss reference knob) —
            # it must not inflate the thermo channels' calibrated amplitudes.
            r[:, list(spec["uv_idx"] or ())] *= gain
        tgain = float(spec.get("thermo_gain", 1.0)) if apply_gain else 1.0
        if tgain != 1.0:
            # thermo over-drive (GradBandLoss reference knob). The thermo residual is
            # (prior - interp)/sigma — zero-centered under the no-mean-subtraction
            # convention — so scaling the raw channel scales exactly the structure.
            for _var, ci in (spec.get("thermo_pred") or {}).items():
                r[:, ci] *= tgain
        if "bicubic_temperature_bias" in spec:
            # temperature_mode single_xt: the encoded zero-correction baseline -mu/sigma on
            # t2m/td, on top of the thermo prior's (prior - bicubic)/sigma under
            # temperature_mean=prior (zero otherwise, so the bicubic mean is unchanged).
            r[:, 2:4] += r.new_tensor(spec["bicubic_temperature_bias"]).view(1, 2, 1, 1, 1)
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
    mu_abs: torch.Tensor | None = None,
    mu_z: torch.Tensor | None = None,
    ph_out: dict | None = None,
) -> tuple[torch.Tensor | None, bool]:
    """Select the endpoint loss's residual baseline and whether it is normalized.

    Registered residual targets subtract the loader's physical ``bg_lift``. Re-lifting
    the coarse conditioner changes absolute wind direction and therefore speed error,
    even though the same incorrect offset would be added to prediction and target.
    Mean-residual and the wind-only physics-head codec keep their existing baselines.
    """
    if mu_abs is not None:
        return mu_abs, False
    if mu_z is not None:
        return mu_z, True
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
    grid, roughness ``z0``/``d``/``z0_coarse`` [m], the optional thermo/cloud children,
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
    if spec["rough_key"] is None:
        # no roughness child: build_prior_spec allowed it only for a prior that does not read z0 / d / z0_coarse
        # (WindPriorConfig.uses_roughness() False), so any finite field gives the same prior bit for bit
        z0 = d = z0c = torch.ones_like(ele[:, :1])  # (B, 1, H, W)
    else:
        rough = batch[spec["rough_key"]].float()
        z0, d, z0c = (rough[:, i] for i in spec["rough_idx"])  # (B, T_r, H, W), T_r=1 static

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
    if (
        (torch.is_tensor(pcfg.diurnal_c) or pcfg.diurnal_c != 0.0)
        or str(getattr(pcfg, "alpha_source", "fixed")) in ("cloud", "learned")
        or bool(getattr(pcfg, "mo_psi", False))
    ):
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
        "z0": z0,
        "d": d,
        "z0c": z0c,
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
    dist_ck = None
    ck = spec.get("coastal_key")
    if ck is not None and ck in batch:
        dist_ck = batch[ck].float()[:, spec["coastal_idx"]]  # (B, 1, H, W) static, physical km
    lc_dev = None
    lk = spec.get("landcover_key")
    if lk is not None and lk in batch:
        lcb = batch[lk].float()
        li, lci = spec["landcover_idx"]
        lc_dev = lcb[:, li] - lcb[:, lci]  # sub-coarse thermal-susceptibility deviation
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
        dist_coast_km=dist_ck,
        lc_dev=lc_dev,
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
    z0, d, z0c = pin["z0"], pin["d"], pin["z0c"]
    t2m, skin_t, cloud, meta = pin["t2m"], pin["skin_t"], pin["cloud"], pin["meta"]
    u_up, v_up, blh = pin["u_up"], pin["v_up"], pin["blh"]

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
            hw=(h, w), dx=spec["dx"], upsample_mode=mode, meta=meta, t2m=t2m, skin_t=skin_t, cloud=cloud,
            u_up=u_up, v_up=v_up, blh=blh, rotation=pin["rotation"], elevation_halo=pin.get("ele_halo"),
        )  # fmt: skip
        u_p, v_p = compute_wind_prior(u_bg, v_bg, ele, z0, d, z0c, cfg=pcfg, **kw)
        if spec.get("hybrid_wn"):
            # fine bands from the WindNinja archive (background where it has no data)
            u_p, v_p = hybrid_wind(u_p, v_p, pin["wn_uv"][0], pin["wn_uv"][1], spec["hybrid_octaves"])
        elif spec.get("hybrid_fine"):
            cfg_f = dataclasses.replace(pcfg, **spec["hybrid_fine"])
            u_f, v_f = compute_wind_prior(u_bg, v_bg, ele, z0, d, z0c, cfg=cfg_f, **kw)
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
                continue  # multi_xt: xt_temp's t2m/td have no primary channel
            _rm_v, rs_v = rstats[var]
            # NO mean subtraction: the target convention (obs - interp - mu)/sigma builds the
            # climatological bias mu INTO the label, so the prior's physical prediction is
            # credited with it — prediction = prior + mu <=> r = (prior - interp)/sigma.
            # Subtracting mu here (the original convention) made even a DO-NOTHING prior
            # score (mu/sigma)^2 worse than the r=0 baseline (+8% on td, mu=+0.7 K) — the
            # bulk of the first CA gate "failure". Wind is unaffected (mu = 0 by convention).
            out[:, tp[var]] = (prior_f - bg_f) / rs_v
    return out


def build_ws_spec(cfg: DictConfig, raw_model, stream_vars, noise, sims_spec=None, *, verbose=False):
    """Derived wind-SPEED coherence spec (``cfg.ws``; ``weight=0`` disables): when
    u10/v10 are trained as separate channels (NO wind_speed channel), also supervise
    the speed ``|(u,v)|`` of the reconstructed absolute wind against the target's —
    a magnitude-coherence term that counters the component-wise regression-to-the-
    mean speed low-bias. The exact term lives in :func:`derived_ws_loss`."""
    ws_cfg = cfg.get("ws", {}) or {}
    weight = float(ws_cfg.get("weight", 0.0))
    if weight <= 0:
        return None
    if cfg.get("target_mode", "absolute") not in ("residual", "mean_residual"):
        raise ValueError("cfg.ws needs a residual target_mode (speed is taken on the de-residualized absolute wind).")
    pred_vars = (stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]]
    if not {"u10", "v10"} <= set(pred_vars):
        raise ValueError(f"cfg.ws needs u10+v10 in the target variables (have {pred_vars}).")
    if "wind_speed" in pred_vars:
        raise ValueError(
            "cfg.ws derives wind_speed from the u10/v10 channels — with an explicit wind_speed "
            "channel it is already supervised directly; drop the channel or set ws.weight=0."
        )
    bg_stream = cfg.get("residual_bg_stream", "hrrr")
    uv = (pred_vars.index("u10"), pred_vars.index("v10"))
    if bg_stream not in raw_model.input_configs:
        raise ValueError(f"cfg.ws needs the {bg_stream!r} conditioning stream (the residual background).")
    if raw_model.input_configs[bg_stream].size[0] <= max(uv):
        raise ValueError(
            f"cfg.ws: {bg_stream!r} has {raw_model.input_configs[bg_stream].size[0]} channels but u10/v10 "
            f"sit at {uv} — the background must mirror the target variables channel-for-channel."
        )
    sims_vars = list(sims_spec["vars"]) if sims_spec is not None else []
    spec = {
        "uv": uv,
        "weight": weight,
        "t_power": float(ws_cfg.get("t_power", 2.0)),
        "warmup": max(int(ws_cfg.get("warmup_steps", 1000)), 1),
        "residual_mode": cfg.get("residual_mode", "nearest"),
        "resid_name": cfg.get("residual_stats_name", "stations_residual"),
        # r_sim reaches the loop already converted to the model's z-units (to_model_z),
        # so the station resid_name de-residualizes BOTH paths — no sims table here.
        "sims_uv_ok": {"u10", "v10"} <= set(sims_vars),
        "bg_stream": bg_stream,
        "bg_stats_name": cfg.get("bg_stats_name", "hrrr_an"),
    }
    if verbose:
        sims_desc = (
            "n/a (no sims)"
            if sims_spec is None
            else ("sim path in model-z" if spec["sims_uv_ok"] else "NO u10/v10 in sims -> sim-path excluded")
        )
        print(
            f"[ws] weight={weight} uv_idx={uv} t_power={spec['t_power']} warmup={spec['warmup']} "
            f"resid={spec['resid_name']!r} sims={sims_desc}"
        )
    return spec


def _apply_upsample_hrrr(cfg: DictConfig) -> list[str]:
    """When ``cfg.upsample_hrrr`` is set, rewrite every coarse HRRR-family conditioning
    stream (``hrrr``, ``hrrr_cond``) to be a GEOMETRIC CLONE of the noise stream ``xt`` in
    SPACE: same spatial size, spatial ``resolution``, and spatial patchify ``patch`` (the
    temporal dims are left untouched). EarthDiT derives every positional embedding from
    each stream's ``InputConfig`` size/resolution + patch (computed once at construction),
    so this makes the HRRR PE use the SAME fine token grid as xt. The HRRR DATA is upsampled
    to match in the loader (:func:`vernier.data.fm_loader.build_loader`, via ``residual_mode``).

    Must run BEFORE ``cfg.yaml`` is saved and the model is instantiated, so the saved config
    + the standalone validator rebuild the identical fine-geometry model. Returns the list of
    rewritten stream names (``[]`` when off). Idempotent (rewriting a fine stream is a no-op)."""
    if not cfg.get("upsample_hrrr"):
        return []
    inputs = OmegaConf.select(cfg, "model.inputs")
    nodes = OmegaConf.select(cfg, "model.nodes")
    if inputs is None or nodes is None or "xt" not in inputs:
        return []
    xt = inputs["xt"]
    xt_h, xt_w = int(xt.size[2]), int(xt.size[3])
    xt_res = [float(r) for r in xt.resolution]
    xt_patch = None  # the spatial patch of the noise stream's patchify node
    for node in nodes.values():
        if node.get("type") == "patchify" and "xt" in list(node.get("inputs", []) or []):
            xt_patch = [int(p) for p in node.patch]
            break
    rewritten: list[str] = []
    for st in list(inputs.keys()):
        if not str(st).startswith("hrrr"):
            continue
        ic = inputs[st]
        size = [int(v) for v in ic.size]
        res = [float(v) for v in ic.resolution]
        ic.size = [size[0], size[1], xt_h, xt_w]  # keep C + T; clone xt spatial extent
        ic.resolution = [res[0], xt_res[1], xt_res[2]]  # keep temporal res; clone xt spatial res (100m)
        if xt_patch is not None:
            for node in nodes.values():
                if node.get("type") == "patchify" and st in list(node.get("inputs", []) or []):
                    p = [int(v) for v in node.patch]
                    node.patch = [p[0], xt_patch[1], xt_patch[2]]  # keep temporal patch; clone xt spatial patch
        rewritten.append(str(st))
    return rewritten


def run(cfg: DictConfig) -> None:
    refuse_split_mixed_temporal_region(resolve_regions(cfg))
    from vernier.metric_semantics import metric_semantics_config, stamp_metric_semantics

    apply_deterministic_fgn(cfg)
    stamp_metric_semantics(cfg)
    distributed, rank, world_size, local_rank = ddp_setup()
    # Device: auto (cuda if available, else cpu) unless `device=` is set. Under
    # torchrun each rank is pinned to its own GPU, so the override is honoured
    # only for single-process runs (e.g. `device=cpu` to force a CPU smoke).
    if distributed or not cfg.get("device"):
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed + rank)
    if apply_determinism(cfg) and is_main(rank):
        print("[determinism] trainer.deterministic: deterministic kernels (warn_only), fp32 matmuls")
    # Pass shared tensors via the filesystem instead of /dev/shm (the default
    # "file_descriptor" strategy), so large batches (esp. the 64-ch AEF stream)
    # don't fail to allocate /dev/shm during collate. This sets it for the MAIN
    # process (covers num_workers=0 loaders, e.g. validation); DataLoader workers
    # set it themselves via worker_init_fn, since Python 3.14's forkserver start
    # method does not inherit the main process's strategy.
    mp.set_sharing_strategy("file_system")
    # Spread validation (flow-loss + sampling + metrics) across all ranks and
    # combine the results, vs. running it all on rank-0. Honored only under DDP.
    distribute_val = distributed and bool(cfg.get("val", {}).get("multi_rank", True))

    _install_signal_handlers()

    # upsample_hrrr: clone the HRRR conditioning stream(s) to the xt (noise) spatial
    # geometry so their positional embeddings use the fine grid. Done BEFORE the cfg.yaml
    # save + model instantiate so the saved config (and the standalone validator) rebuild
    # the identical fine-geometry model. The data is upsampled in the loader (residual_mode).
    _upsampled_hrrr = _apply_upsample_hrrr(cfg)
    if _upsampled_hrrr and is_main(rank):
        print(f"[upsample_hrrr] cloned {_upsampled_hrrr} to xt spatial geometry (PE uses the fine grid)")

    # --- run dir (rank 0 resolves + broadcasts the path) ---
    # load_dir → resume into that exact directory (full state).
    # WWM_RUN_TS env var (set by launch script, preserved across Beaker
    # retries) → deterministic timestamped dir.
    # Neither → fresh timestamp → brand-new directory.
    run_prefix = cfg.run_name or cfg.get("wandb_name") or ""
    if is_main(rank):
        if cfg.get("load_dir"):
            out_dir = Path(cfg.load_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = resolve_run_dir(cfg.log_dir, run_prefix)
        cfg_path = out_dir / "cfg.yaml"
        if not cfg_path.exists():  # don't clobber the original config on resume
            OmegaConf.save(cfg, cfg_path)
        out_dir_str = str(out_dir)
    else:
        out_dir_str = ""
    if distributed:
        obj = [out_dir_str]
        dist.broadcast_object_list(obj, src=0)
        out_dir_str = obj[0]
    out_dir = Path(out_dir_str)
    # Per-rank RNG sidecar (torch CPU/CUDA + this rank's worker numpy states).
    # Rank-keyed so each rank resumes its OWN noise/sampling sequence — a single
    # shared rank-0 RNG would make every rank draw identical data + noise on
    # resume, collapsing the effective global batch and bumping the loss.
    rng_state_path = out_dir / ".rng" / f"rank{rank}.pt"

    # --- resume resolution ---
    # Auto-resume: if a checkpoint exists in out_dir, resume from it (full
    # state: model, optimizer, step, RNG). No checkpoint → start fresh.
    # When load_dir is set the user explicitly asked to resume, so a missing
    # checkpoint is an error.
    resume_ckpt = find_resume_ckpt(out_dir)
    if distributed:
        # Rank 0's choice everywhere: find_resume_ckpt can fall back to mtime order, and ranks that
        # resolved different checkpoints would load different weights/steps and desync collectives.
        _rc = [str(resume_ckpt) if resume_ckpt is not None else None]
        dist.broadcast_object_list(_rc, src=0)
        resume_ckpt = Path(_rc[0]) if _rc[0] is not None else None
    if cfg.get("load_dir") and resume_ckpt is None:
        raise FileNotFoundError(f"load_dir={cfg.load_dir} has no checkpoint to resume from")
    # W&B id of the prior run (so resume continues it, not a fresh run).
    resume_wandb_id = _recover_wandb_id(out_dir) if resume_ckpt is not None else None
    # Read THIS rank's RNG sidecar (if any) BEFORE building the data loader: it carries the
    # train loader's next GLOBAL sample index (samples are index-addressed — sample i depends
    # only on (train seed, i) — so that index is the whole data-side resume state). The torch
    # RNG inside is applied later (after model init, alongside load_ckpt). A sidecar without
    # it (pre-index checkpoint) restarts the index at 0 — a fresh draw sequence, since those
    # runs never used index-addressed draws. To take a fresh order on resume (e.g. to step
    # past a tile that hangs a loader worker), set train_stream_seed=<new>.
    resume_rng_payload = read_rng_state(rng_state_path) if resume_ckpt is not None else None
    # The global sample index comes from the CHECKPOINT (identical on every rank, consistent with the
    # weights); the per-rank sidecar's copy is only a fallback for checkpoints written before it.
    resume_train_state = read_ckpt_train_state(resume_ckpt)
    resume_data_index = int(resume_train_state.get("data_index", (resume_rng_payload or {}).get("data_index", 0)))
    if distributed:
        # Rank 0's index everywhere (every rank resolved rank 0's checkpoint above). It matters for legacy
        # checkpoints (index only in the per-rank sidecars): a rank added on a resume with more GPUs has
        # no sidecar.
        _di = torch.tensor([resume_data_index], dtype=torch.long, device=device)
        dist.broadcast(_di, src=0)
        resume_data_index = int(_di.item())
    # The train-sample seed: sample draws, augmentations and the per-sample training noise all
    # key on (train_seed, global index). train_stream_seed: null = seed (0 is a real seed).
    train_seed = int(cfg.seed if cfg.get("train_stream_seed") is None else cfg.train_stream_seed)
    # Per-sample training noise (FM x0 + flow t, FGN latents, member dropout, wn dropout) keys on
    # (train_noise_seed, global index) through the same _indexed_* helpers the validator uses —
    # a hashed namespace of the train seed, disjoint from the data keys and from val_seed.
    from vernier.data.fm_loader import key_seed

    train_noise_seed = key_seed(train_seed, 1)

    # --- logging (rank 0 only) ---
    #   text     : print metric lines to stdout + stats.jsonl, no W&B
    #   wandb    : the above AND stream to Weights & Biases
    #   disabled : tqdm bar + stats.jsonl only (no printed lines, no W&B)
    log_mode = cfg.logger.get("mode", "wandb")
    text_log = is_main(rank) and log_mode in ("text", "wandb")
    log_every = int(cfg.logger.get("log_every", 50))
    wandb_run = None
    if is_main(rank) and log_mode == "wandb":
        import wandb

        run_tags = _wandb_run_tags(cfg)
        wandb_run = wandb.init(
            project=cfg.logger.get("project"),
            entity=cfg.logger.get("entity"),
            mode=cfg.logger.get("wandb_mode", "online"),
            dir=str(out_dir),  # W&B files live in the run dir (under the global log_dir)
            # On resume, continue the SAME run via its recovered id; else parsed
            # name (_→/, -→=) or None → W&B random name.
            id=resume_wandb_id,
            resume="allow" if resume_wandb_id else None,
            name=None if resume_wandb_id else _wandb_run_name(cfg),
            tags=run_tags if not resume_wandb_id else None,
            # group by the raw run name + job_type=train, so the standalone validator's
            # run (same group, job_type=validation) overlays cleanly in the W&B UI.
            group=str(cfg.get("run_name") or cfg.get("wandb_name") or "") or None,
            job_type="train",
            config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
        )
        if resume_wandb_id:
            # Preserve tags added in the UI while ensuring the stage is present.
            wandb_run.tags = tuple(dict.fromkeys([*(wandb_run.tags or ()), *run_tags]))
        # Physical-metric units for the val/<var>/phys/* figures — discoverable in
        # config (wandb has no per-scalar axis-unit API; use in custom panels/reports).
        wandb_run.config.update(
            {"phys_units": dict(_PHYS_UNITS), "metric_semantics": metric_semantics_config()}, allow_val_change=True
        )

    # --- model ---
    model = instantiate(cfg.model).to(device)
    # ECOSTRESS LST bottleneck head (cfg.lst_head): attached to the raw model before DDP /
    # compile / optimizer / EMA so it is synchronized and trained like any other weight.
    from vernier.lst_head import attach_lst_head

    attach_lst_head(cfg, model, device)
    if is_main(rank):
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        cond_attn = getattr(model, "conditionals_attention", None)
        suffix = f"  conditionals_attention={cond_attn}" if cond_attn is not None else ""
        print(f"[model] {type(model).__name__} {n_params:.2f}M params{suffix}")
        # Confirm every configured stream is actually built into the model: list
        # each input stream (C×T×H×W + physical resolution) and whether it's a
        # noise/TARGET stream (has an output head) or CONDITIONING. Quick check
        # that an added conditioning stream (e.g. hrrr_cond) is present and is NOT
        # a target. The full nn.Module repr is printed below too (shows each
        # patchify conv's in-channels, e.g. Conv3d(5, ...) for hrrr_cond).
        noise_set = set(noise_stream_names(model))
        for name, ic in model.input_configs.items():
            role = "TARGET" if name in noise_set else "cond"
            print(f"[model]   stream {name:12s} CxTxHxW={list(ic.size)} res={list(ic.resolution)}  [{role}]")
        print(f"[model]   target/output streams: {noise_stream_names(model)}")
        print(model)
    # BatchNorm stays PER-GPU (standard DDP): with the large per-GPU batch its statistics are near-identical
    # to global ones (2-GPU vs 1-GPU grad norms within ~1e-3). Global-statistics variants were removed
    # (2026-10-14): any eager region (graph break) inside the compiled DDP model — SyncBatchNorm, a
    # compiler.disable'd module — gave NaN gradients in all but the last block's parameters at init.
    raw_model = model
    pixel_finetune = None
    if cfg.get("finetune_pixeldit"):
        from vernier.finetune_pixeldit import FineTunePixelDiT

        pixel_finetune = FineTunePixelDiT(raw_model, cfg, resume=resume_ckpt is not None)
    operational = None
    if bool(cfg.trainer.get("operational_metrics", False)) and is_main(rank):
        from vernier.operational_metrics import OperationalMetrics

        operational = OperationalMetrics(raw_model, int(cfg.trainer.get("operational_metrics_every", 200)))
    _cond_up = str(cfg.get("cond_upsample_mode", cfg.get("residual_mode", "nearest")))
    if hasattr(raw_model, "cond_upsample_mode") and raw_model.cond_upsample_mode != _cond_up:
        if is_main(rank):
            print(f"[model] cond_upsample_mode {raw_model.cond_upsample_mode!r} -> {_cond_up!r}")
        raw_model.cond_upsample_mode = _cond_up
    # Frozen stage-1 μ for the mean_residual corrector (None otherwise). Built on
    # the RAW model before compile/DDP; the μ model itself is never wrapped.
    from vernier.mean_residual import build_mu_spec, mean_residual_batch

    mu_spec = build_mu_spec(cfg, raw_model, device, verbose=is_main(rank))
    if mu_spec is not None and resolve_regions(cfg)["train"] is None:
        raise ValueError("target_mode=mean_residual requires the real data path (train=<region>)")
    if cfg.trainer.compile:
        model = torch.compile(model)
    if distributed:
        # broadcast_buffers=False: EarthDiT's buffers (ALiBi/RoPE bias) are identical
        # config-derived constants on every rank, so DDP's default per-forward buffer
        # broadcast is pure overhead and an avoidable sync point (it was the collective
        # that timed out on the cluster). The only buffers training UPDATES are BatchNorm
        # running stats (covariate decoder band_norm): those are synced from rank 0 after
        # each step instead (_bn_sync below), outside the compiled graph.
        # static_graph: in joint MMDiT with a single output, the FINAL block's
        # attention-out + FFN params of the conditioning streams are dead ends
        # (their K/V feed xt's attention, their own token outputs go nowhere) —
        # consistently-unused params that the find_unused=False reducer would
        # otherwise dead-lock on at iteration 2 in eager mode (compiled runs
        # masked it). static_graph handles a CONSTANT unused set with no
        # per-step graph-traversal overhead.
        model = DDP(
            model,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
            static_graph=True,
        )

    # --- data ---
    # Real data (train=<region>): the materialized release's train split -> model-ready batches
    # (target = stations_x, masked). Otherwise the synthetic `data=dummy` factory (called with the model).
    regions = resolve_regions(cfg)
    real = regions["train"] is not None
    eval_loader = None
    if real:
        if is_main(rank):
            print(
                f"[data] region.train={regions['train']} "
                f"eval_split={cfg.eval_split} region.{cfg.eval_split}={regions[str(cfg.eval_split)]}"
            )
        prefetch_factor = int(cfg.trainer.get("prefetch_factor", 2))
        # Eval queues add to the val-pass /dev/shm peak but never hide latency the
        # GPU-bound sampling doesn't already hide, so they get their own (smaller)
        # prefetch knob; falls back to the train value.
        eval_prefetch = int(cfg.val.get("prefetch_factor", prefetch_factor))
        if is_main(rank):
            # Supervision-only dense targets (supervise=True) add fp32 bytes per
            # sample (channels × primary T·H·W); their mask is on-GPU (0 shm).
            _, _pt, _ph, _pw = (int(x) for x in next(iter(raw_model.input_configs.values())).size)
            sims_numel = sum(
                sum(len(v) for v in (ch.get("data_vars", {}) or {}).values()) * _pt * _ph * _pw
                for ch in (cfg.dataset.get("datasets", {}) or {}).values()
                if ch.get("supervise")
            )
            _log_shm_budget(
                raw_model,
                world_size=world_size,
                batch_size=cfg.trainer.batch_size,
                train_workers=cfg.trainer.num_workers,
                # eval workers co-reside only while val runs (non-persistent), but
                # account for them — the val pass is the true peak.
                eval_workers=cfg.val.get("num_workers", 0) if val_enabled(cfg) else 0,
                prefetch=prefetch_factor,
                eval_prefetch=eval_prefetch,
                extra_fp32_numel=sims_numel,
            )
        check_wind_frame_losses(cfg)  # earth frame: refuse the frame-sensitive kinematic losses
        _extra_keys: tuple[str, ...] = ()
        if bool(cfg.get("div", {}).get("wn_ref", False)) and "wn" not in raw_model.input_configs:
            _extra_keys = ("wn",)
        # The prior/physics-head children (roughness + the thermo/cloud/coastal/landcover
        # extras each dtemp- or distance-driven knob needs). ONE source of truth with the
        # validator: this used to be a hand-inlined copy that had already drifted (it
        # missed the stab_alpha_k / mo_init / mo_psi thermo conditions and used the old
        # activation gate, so a physics-head run depended on inheriting phys.target=prior).
        _extra_keys = _extra_keys + prior_extra_dataset_keys(cfg)
        # Diurnal prior term needs solar-time metadata (lon etc.) shipped in the batch
        # even though the model's embedders don't consume it — Option B in wiki/prior.md.
        _extra_meta_keys = prior_extra_meta_keys(cfg)
        from vernier.lst_head import LST_META_KEYS, lst_head_active

        if lst_head_active(cfg) and bool((cfg.get("lst_head") or {}).get("solar", True)):
            _extra_meta_keys = tuple(dict.fromkeys((*_extra_meta_keys, *LST_META_KEYS)))  # solar geometry for the head
        from vernier.data.release.reader import release_train_loader

        # Index-addressed: global sample i is record i of the release's train split, the SAME on every rank /
        # worker / batch split; ranks take contiguous slices of each global batch and a resume continues at
        # resume_data_index. The stream's stages come from the run config (train_stream_kwargs).
        if int(train_seed) != int(cfg.seed if cfg.get("train_stream_seed") is None else cfg.train_stream_seed):
            raise ValueError(f"train stream seed {train_seed} is not the run's")
        loader = release_train_loader(
            cfg,
            raw_model,
            batch_size=cfg.trainer.batch_size,
            rank=rank,
            world_size=world_size,
            start_index=resume_data_index,
            pin_memory=(device.type == "cuda"),
            num_workers=cfg.trainer.num_workers,
            prefetch_factor=prefetch_factor,
            extra_keys=_extra_keys,
            extra_meta_keys=_extra_meta_keys,
        )
        sampler: Any = None
        # In-loop validation now runs FLOW-LOSS only (the cheap, live-weights
        # training-objective tracker). The expensive sampled metrics + sample-image
        # viz + best.pt live in the standalone validator (vernier.validate), launched as
        # its own Beaker job. The eval loader is still the SAME fixed, index-addressed
        # val set so the two jobs report identical-geometry metrics.
        if val_enabled(cfg) and (is_main(rank) or distribute_val):
            _eval_cfg = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)))
            eval_loader = build_eval_loader(
                _eval_cfg,
                raw_model,
                device=device,
                rank=rank,
                world_size=world_size,
                distribute_val=distribute_val,
                extra_keys=_extra_keys,
                extra_meta_keys=_extra_meta_keys,
            )
    else:
        from vernier.data.fm_loader import _worker_init_fs  # file_system sharing in each worker

        dataset = instantiate(cfg.data)(raw_model)
        sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
        loader = DataLoader(
            dataset,
            batch_size=cfg.trainer.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=cfg.trainer.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            worker_init_fn=_worker_init_fs if cfg.trainer.num_workers > 0 else None,
        )
        if val_enabled(cfg) and (is_main(rank) or distribute_val):
            eval_loader = build_eval_loader(
                cfg, raw_model, device=device, rank=rank, world_size=world_size, distribute_val=distribute_val
            )

    geo_logger = geo_val_logger = geo_test_logger = None
    _stop_log_after = int(cfg.get("stop_logging_after", 0))
    _cov_log_every = int(cfg.get("coverage_log_every") or log_every)

    # --- flow matcher (torchcfm) ---
    matcher = instantiate(cfg.fm)
    # Training objective: `fm` (generative flow matching) or `regression` (deterministic
    # baseline on the SAME model — zeros for the noise stream + constant t, masked point-
    # estimate loss on x1 directly). Default fm so existing runs are byte-identical.
    # `convcnp_nll` (model/size=convcnp) is validation-only here: the ConvCNP trains in its full-domain
    # episode trainer (vernier.convcnp.train), whose validation drives the ConvCNPPatch interface.
    if str(cfg.get("objective", "fm")) == "convcnp_nll":
        raise ValueError("objective=convcnp_nll is validation-only in vernier.train; train with `-m vernier.convcnp.train`")
    regression = str(cfg.get("objective", "fm")) == "regression"
    reg_loss_type = resolve_regression_loss(cfg)
    reg_loss_fn = masked_mae if reg_loss_type == "l1" else masked_mse
    if is_main(rank) and regression:
        if ensemble_enabled(cfg):
            train_members = int(cfg.fgn.num_train_ensemble_members)
            print(f"[objective] regression — FGN fair CRPS (K={train_members}); validation uses ensemble CRPS")
        else:
            print(f"[objective] regression — deterministic baseline (loss={reg_loss_type}); CRPS==MAE at eval")

    # --- optim / EMA / schedule ---
    ema = EMA(raw_model, decay=cfg.val.ema_decay)
    # Scale the peak LR for the effective (global) batch = per-GPU batch × world_size.
    global_batch = cfg.trainer.batch_size * world_size
    base_batch = cfg.optim.get("base_batch_size", 256)
    lr_rule = cfg.optim.get("lr_scaling", "sqrt")
    peak_lr = _scale_lr(cfg.optim.lr, global_batch, base_batch, lr_rule)
    if is_main(rank):
        print(
            f"[lr] base={cfg.optim.lr:.2e}  {lr_rule}-scaled for global_batch={global_batch} "
            f"({cfg.trainer.batch_size}×{world_size}) / base_batch={base_batch}  ->  peak_lr={peak_lr:.3e}"
        )
    if pixel_finetune is not None:
        _param_groups = pixel_finetune.parameter_groups()
    else:
        _param_groups = [{"params": list(raw_model.parameters())}]
    optim = torch.optim.AdamW(
        _param_groups,
        lr=peak_lr,
        betas=tuple(cfg.optim.betas),
        weight_decay=cfg.optim.weight_decay,
    )
    max_steps = cfg.trainer.max_steps
    warmup = cfg.optim.warmup_steps
    schedule_start_step = cfg.optim.get("schedule_start_step", 0)
    lr_schedule = str(cfg.optim.get("schedule", "cosine"))
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"optim.schedule must be one of {sorted(LR_SCHEDULES)}, got {lr_schedule!r}")
    lr_at = LR_SCHEDULES[lr_schedule]
    amp = bool(cfg.trainer.amp) and device.type == "cuda"

    # --- resume (after model+EMA+optim exist) ---
    # Load into raw_model: the compiled/DDP wrappers share its parameter tensors,
    # so the update propagates; every rank loads the same shared-FS checkpoint, so
    # weights stay identical across ranks (no post-load broadcast needed).
    start_step = 0
    selection = checkpoint_criterion(cfg)
    best_metric = selection.key
    best_score_resumed = float("inf")
    samples_resumed = 0  # global TRAINING samples consumed (checkpointed, not recomputed)
    if resume_ckpt is not None:
        start_step, best_score_resumed, samples_resumed = load_ckpt(
            resume_ckpt,
            raw_model,
            ema,
            optim,
            device,
            best_metric=best_metric,
        )
        # A best score recorded on another val_set_version (checkpoint or best-score.json) reads as inf.
        best_score_resumed = resume_best_score(out_dir, start_step, best_metric, best_score_resumed)
        # Restore THIS rank's torch RNG (after model init so weight-init draws
        # don't perturb the restored state). Per-rank, so noise stays diverse.
        if resume_rng_payload is not None:
            restore_torch_rng(resume_rng_payload)

    # Validate before training, including a continuation accidentally launched
    # without its checkpoint. The fixed origin survives preemption unchanged.
    lr_at(start_step, warmup, max_steps, peak_lr, start_step=schedule_start_step)
    if is_main(rank):
        print(
            f"[lr] schedule={lr_schedule} schedule_start_step={schedule_start_step} warmup_steps={warmup} final_step={max_steps}"
        )

    # --- init_weights (pre-trained weights, fresh optimizer/step) ---
    # Unlike resume, this loads ONLY model (+ EMA) weights from a checkpoint
    # file; optimizer state, step counter, and RNG are NOT restored, so
    # training starts from step 0 with a fresh LR schedule. Use for fine-tuning
    # a pre-trained model on a different target (e.g. sims → stations).
    init_weights_path = cfg.get("init_weights")
    if init_weights_path and resume_ckpt is None:
        from vernier.forecast_oneshot import load_oneshot_weights, oneshot_enabled

        _iw = Path(init_weights_path)
        if not _iw.is_file():
            raise FileNotFoundError(f"init_weights={_iw} does not exist")
        _ckpt = torch.load(_iw, map_location=device, weights_only=False)
        _ckpt_sd = _ckpt["model"]
        _cur_sd = raw_model.state_dict()
        _shape_mismatch = [k for k in _ckpt_sd if k in _cur_sd and _ckpt_sd[k].shape != _cur_sd[k].shape]
        _filtered_sd = {k: v for k, v in _ckpt_sd.items() if k not in _shape_mismatch}
        if oneshot_enabled(cfg):
            load_oneshot_weights(raw_model, ema, _ckpt, cfg)
            _missing, _unexpected = [], []
        else:
            _missing, _unexpected = raw_model.load_state_dict(_filtered_sd, strict=False)
        if ema is not None and not oneshot_enabled(cfg):
            _ema_src = _ckpt.get("ema")
            if _ema_src:
                for k in list(_ema_src):
                    if k in ema.shadow and _ema_src[k].shape == ema.shadow[k].shape:
                        ema.shadow[k] = _ema_src[k].to(ema.shadow[k].device)
            else:
                ema.shadow = {
                    k: v.detach().clone() for k, v in raw_model.state_dict().items() if v.dtype.is_floating_point
                }
        if is_main(rank):
            print(f"[init_weights] loaded model weights from {_iw} (step=0, fresh optimizer)")
            if _shape_mismatch:
                print(f"[init_weights]   shape-mismatched keys (randomly initialized): {_shape_mismatch}")
            if _missing:
                print(f"[init_weights]   missing keys (randomly initialized): {_missing}")
            if _unexpected:
                print(f"[init_weights]   unexpected keys (ignored): {_unexpected}")
    if resume_ckpt is not None and is_main(rank):
        torch_restored = "yes" if resume_rng_payload is not None else "no"
        print(
            f"[resume] {resume_ckpt} -> continuing from step {start_step} "
            f"(restored RNG: torch={torch_restored}; next train sample index {resume_data_index})"
        )

    # --- validation (in-loop flow-loss; sampled metrics live in vernier.validate) ---
    val_cfg = cfg.get("val", {})
    val_var_names = list(val_cfg.get("var_names")) if val_cfg.get("var_names") else None
    # Inline FULL sampled validation (metrics + sample viz) logged to the training
    # W&B run — for single-job runs (no separate validator). Default: auto = on
    # exactly when we are NOT spawning a separate validator job.
    _inline_cfg = val_cfg.get("inline", None)
    inline_val = (not bool(val_cfg.get("spawn_job", True))) if _inline_cfg is None else bool(_inline_cfg)
    # LPIPS removed from the eval metric set (2026-07-22 cleanup): the primary-target
    # image metrics are gone and the sims compare keeps ms_ssim only, so the AlexNet
    # is never consulted — don't build it (val.lpips/lpips_net are inert).
    inline_lpips_fn = None
    if inline_val and eval_loader is not None:
        if is_main(rank):
            print(
                f"[val] inline full validation ON (logs sampled metrics + viz to the training run; nfe={val_cfg.get('nfe', 100)})"
            )

    # --- loss weighting / derived-normals / dense-sims specs (shared builders) ---
    # Stream keys (e.g. xt_terrain) scale that stream's whole FM term; variable keys
    # (t2m, wind_speed, elevation, ...) become per-CHANNEL multipliers in the masked
    # MSE numerator. normals/sims specs are built by the SAME helpers the standalone
    # validator uses, so train and val apply identical weighting + metrics.
    lw, noise, stream_vars, loss_mult, chan_w = build_loss_weighting(cfg, raw_model, device, verbose=is_main(rank))
    normals_spec = build_normals_spec(cfg, raw_model, lw, stream_vars, noise, device, verbose=is_main(rank))
    sims_spec = build_sims_spec(cfg, raw_model, lw, stream_vars, noise, device, verbose=is_main(rank))
    skin_spec = build_skin_spec(cfg, raw_model, stream_vars, noise, device, verbose=is_main(rank))
    from vernier.lst_head import build_lst_head_spec, lst_head_loss

    lst_spec = build_lst_head_spec(cfg, raw_model, stream_vars, noise, device, verbose=is_main(rank))
    prior_spec = build_prior_spec(cfg, raw_model, stream_vars, noise, device, verbose=is_main(rank))
    # --- deterministic wind physics head (cfg.phys_head; wiki/physics/head/wind_head.md) ---
    ph_spec = build_phys_head_spec(cfg, prior_spec, raw_model, verbose=is_main(rank))
    ws_spec = build_ws_spec(cfg, raw_model, stream_vars, noise, sims_spec, verbose=is_main(rank))
    derived_spec = build_derived_loss_spec(
        cfg,
        list(stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]],
        source_scales=primary_scales(ph_spec, cfg) if ph_spec is not None else None,
    )
    if derived_spec is not None and is_main(rank):
        print(f"[derived] {derived_spec} (integrated fair score or scalar L1/L2; no extra model outputs)")
    wind_crps_spec = build_wind_crps_spec(
        cfg,
        list(stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]],
        source_scales=primary_scales(ph_spec, cfg) if ph_spec is not None else None,
    )
    if wind_crps_spec is not None and is_main(rank):
        mode = OmegaConf.select(cfg, "fgn.crps_mode")
        print(f"[wind-crps] {mode} mode: {wind_crps_spec} (replaces u/v station CRPS)")
        twcrps_term = twcrps_loss_config(cfg)
        if twcrps_term is not None:
            print(
                f"[wind-crps] + twCRPS speed term: weight {twcrps_term[0]}, threshold {twcrps_term[1]} m/s "
                "(no extra count slot)"
            )
    if ws_spec is not None and sims_spec is not None and sims_spec["xt_source"] == "sims" and not ws_spec["sims_uv_ok"]:
        raise ValueError(
            "ws under xt_source=sims needs u10+v10 in sims.channel_vars (the speed target is the sims field)"
        )
    # --- joint mean-corrector (cfg.joint_mean; wiki/joint.md) ---
    mean_spec = build_mean_spec(cfg, raw_model, stream_vars, verbose=is_main(rank))
    if mean_spec is not None and sims_spec is not None and sims_spec["xt_source"] != "stations":
        raise ValueError(
            "joint_mean + sims supports xt_source=stations only — sims enter via the phys "
            "div/curl matching term (δ_sim rebased onto μ̄), not the FM interpolant"
        )
    baseline_net = None
    if mean_spec is not None and mean_spec["baseline"] == "ema":
        # Persistent EMA baseline copy: refreshed from ema.shadow every
        # refresh_every steps (NOT the per-step ema_weights state_dict swap).
        # Derived state — rebuilt from the (resumed) shadow, nothing to checkpoint.
        baseline_net = copy.deepcopy(raw_model).eval().requires_grad_(False)
        baseline_net.load_state_dict(ema.shadow, strict=False)

    # --- physics regularizer setup (cfg.phys; weight=0 disables) ---
    # Two dense texture terms share the block: `weight` — CurlDivLoss on the WIND channels
    # (curl/div = the vector field's first-derivative invariants); `scalar_weight` —
    # GradBandLoss on the t2m/td channels (a scalar's first-derivative content is its
    # gradient), matched against the THERMO prior (target=prior only — the one dense
    # scalar reference that exists). Same band ladder, t gate, and warmup machinery.
    phys_cfg = cfg.get("phys", {})
    phys_weight = float(phys_cfg.get("weight", 0.0))
    phys_scalar_weight = float(phys_cfg.get("scalar_weight", 0.0))
    # ROBUST station FM loss (independent of the phys reg term above): an endpoint-space
    # Huber cap on the masked station velocity term (see station_fm_loss). 0.0 = OFF =
    # byte-identical plain MSE. δ>0 caps the per-cell gradient once the endpoint error
    # |ê|=(1−t)|e| exceeds δ (z-units; wind residual std ~2.5 m/s → δ=1.0 ≈ 2.5 m/s slack).
    phys_station_huber_delta = float(phys_cfg.get("station_huber_delta", 0.0))
    if phys_station_huber_delta > 0 and is_main(rank):
        print(
            f"[phys] station FM loss: robust Huber ON — station_huber_delta={phys_station_huber_delta} "
            "(endpoint-space cap, z-units; ~2.5 m/s per unit). 0.0 = plain MSE."
        )
    phys_any = phys_weight > 0 or phys_scalar_weight > 0
    prior_as_mean = bool((cfg.get("prior", {}) or {}).get("as_mean", False))
    if prior_as_mean:
        # PRIOR-AS-MEAN (Stage 3): the physics moves from the loss into the target's
        # baseline. On SHIFTED channels the only valid dense regularizer is zero-target
        # damping; matching (target=prior/sims) stays allowed on channels the shift does
        # NOT cover (prior.as_mean_vars) — the per-variable HYBRID: thermo shifted +
        # damped, wind matched at full strength (the proven texture recipe).
        assert prior_spec is not None and prior_spec.get("as_mean")
        _shifted = set(prior_spec.get("as_mean_vars") or [])
        _tgt = str(phys_cfg.get("target", "zero"))
        _stgt = str(phys_cfg.get("scalar_target") or _tgt)
        if phys_weight > 0 and _tgt != "zero" and ({"u10", "v10"} & _shifted):
            raise ValueError(
                "prior.as_mean shifts the wind channels — phys.target="
                f"{_tgt!r} would count the prior twice on u10/v10. Either set phys.target=zero "
                "(damping) or restrict the shift with prior.as_mean_vars=[t2m, td]"
            )
        if phys_scalar_weight > 0 and _stgt != "zero" and (set(prior_spec.get("thermo_pred") or {}) & _shifted):
            raise ValueError(
                "prior.as_mean shifts t2m/td — scalar matching against the thermo prior would "
                "count it twice. Set phys.scalar_target=zero (damping) for the shifted channels"
            )
        if float((cfg.get("ws", {}) or {}).get("weight", 0.0)) > 0:
            raise ValueError(
                "prior.as_mean: cfg.ws reconstructs absolute wind against the interp background "
                "and is not shift-aware yet — set ws.weight=0"
            )
        if cfg.get("target_mode") != "residual" or cfg.get("joint_mean", {}).get("enabled", False):
            raise ValueError("prior.as_mean needs plain target_mode=residual (no joint_mean/mean_residual)")
        if str(cfg.get("residual_unsup_fill", "zero")) != "zero":
            raise ValueError(
                "prior.as_mean requires residual_unsup_fill=zero: the shift re-centers STATION cells on the "
                "prior and relies on the off-station fill decoding to obs = prior; a non-zero fill would mix "
                "conventions (stations prior-centered, off-station interp-centered) and eval's blanket prior "
                "add-back would double-count off-station"
            )
        if sims_spec is not None and ({"u10", "v10"} & _shifted):
            raise ValueError(
                "prior.as_mean on the WIND channels is untested with a sims child — restrict "
                "prior.as_mean_vars to the thermo channels or drop cfg.sims"
            )
        # val.spawn_job is allowed: the standalone validator is shift-aware since
        # 2026-07-24 (builds prior_spec, ships the prior's extra keys, adds the
        # prior back in both the metric and figure paths).
    if phys_any:
        if cfg.get("target_mode", "absolute") not in ("residual", "mean_residual"):
            raise ValueError(
                "phys loss is a zero-target prior on the RESIDUAL's derivatives; "
                "needs target_mode=residual or mean_residual"
            )
        phys_vars = val_var_names or ["t2m", "td", "u10", "v10"]
        if not {"u10", "v10"} <= set(phys_vars):
            raise ValueError(f"phys loss needs u10+v10 in the target variables (have {phys_vars})")
        phys_target = str(phys_cfg.get("target", "zero"))
        if phys_target not in ("zero", "sims", "prior"):
            raise ValueError(f"phys.target must be 'zero', 'sims' or 'prior', got {phys_target!r}")
        if phys_target == "prior":
            assert prior_spec is not None  # built (and config-validated) above whenever target=prior
        if phys_target == "sims" and sims_spec is None:
            raise ValueError("phys.target=sims matches div/curl against the dense sims target — needs cfg.sims")
        if phys_target == "sims" and not {"u10", "v10"} <= set(sims_spec["vars"]):
            raise ValueError(
                f"phys.target=sims needs u10+v10 in sims.channel_vars (have {sims_spec['vars']}) — "
                "the sims velocity target must carry the wind components"
            )
        phys_uv = (phys_vars.index("u10"), phys_vars.index("v10"))
        phys_bands = phys_cfg.get("band_weights")
        if phys_cfg.get("pool"):
            raise ValueError("phys.pool was removed (July '26) — use phys.band_weights; see wiki/spectral.md")
        phys_t_max = float(phys_cfg.get("t_max", 0.9))
        phys_t_power = float(phys_cfg.get("t_power", 0.0))
        phys_warmup = max(int(phys_cfg.get("warmup_steps", 1000)), 1)
    if phys_weight > 0:
        phys_op = CurlDivLoss(
            lam_div=float(phys_cfg.get("lam_div", 1.0)),
            lam_curl=float(phys_cfg.get("lam_curl", 1.0)),
            band_weights=phys_bands,
            reduction=str(phys_cfg.get("reduction", "l2")),
        ).to(device)
        if is_main(rank):
            if phys_bands is not None:
                scale = f"band_weights={phys_op.band_weights} (band1=COARSE -> band{phys_op.J + 1}=FINEST 200-400m)"
            else:
                scale = "single-scale (full-res)"
            print(
                f"[phys] weight={phys_weight} target={phys_target} uv_idx={phys_uv} {scale} "
                f"reduction={phys_op.reduction} lam_div={phys_op.lam_div} "
                f"lam_curl={phys_op.lam_curl} t_max={phys_t_max} "
                f"t_power={phys_t_power} warmup={phys_warmup}"
            )
    phys_scalar_idx: list[int] = []
    phys_scalar_target = "zero"
    if phys_scalar_weight > 0:
        # scalar_target decouples the t2m/td term from the wind term (hybrid recipes):
        # default = phys.target; "zero" = damping (as-mean only), "prior" = matching.
        phys_scalar_target = str(phys_cfg.get("scalar_target") or phys_target)
        if phys_scalar_target not in ("zero", "prior"):
            raise ValueError(f"phys.scalar_target must be 'zero' or 'prior', got {phys_scalar_target!r}")
        if phys_scalar_target == "zero" and not prior_as_mean:
            raise ValueError(
                "phys.scalar_target=zero (t2m/td gradient damping) is only meaningful under prior.as_mean — "
                "with an interp baseline a zero target fights real lapse structure"
            )
        if phys_scalar_target == "prior" and phys_target not in ("prior", "zero"):
            raise ValueError("phys.scalar_target=prior needs the prior spec — pair with phys.target=prior or zero")
        if prior_spec is None:
            raise ValueError("phys.scalar_weight needs the prior spec — set phys.target=prior or prior.as_mean=true")
        if not prior_spec.get("thermo_pred"):
            raise ValueError(
                "phys.scalar_weight > 0 but the thermo prior is inactive — the recipe must predict t2m/td with "
                "prior.thermo.gamma_t/gamma_td > 0 (compose the prior_thermo_terrain master)"
            )
        phys_scalar_idx = sorted(prior_spec["thermo_pred"].values())
        scalar_bands = phys_cfg.get("scalar_band_weights") or phys_bands
        phys_scalar_op = GradBandLoss(band_weights=scalar_bands).to(device)
        if is_main(rank):
            svars = sorted(prior_spec["thermo_pred"], key=prior_spec["thermo_pred"].get)
            scale = (
                f"band_weights={phys_scalar_op.band_weights}" if scalar_bands is not None else "single-scale (full-res)"
            )
            _sdesc = (
                "zero-target |grad|^2 damping (as-mean)"
                if phys_scalar_target == "zero"
                else f"|grad|^2 matching vs the thermo prior (thermo_gain={prior_spec.get('thermo_gain', 1.0)})"
            )
            print(
                f"[phys] scalar_weight={phys_scalar_weight} scalar_target={phys_scalar_target} vars={svars} "
                f"idx={phys_scalar_idx} {scale} t_max={phys_t_max} t_power={phys_t_power} warmup={phys_warmup} "
                f"— {_sdesc}"
            )

    # --- divergence regularizer setup (cfg.div; weight=0 disables) ---
    # wn_ref=false: zero-divergence prior — penalizes (∂u/∂x + ∂v/∂y)². wn_ref=true:
    # divergence MATCHING — penalizes (div(pred) - div(windninja))² against the `wn`
    # child (model input or dataset-only, shipped via extra_keys). Works with ANY
    # target_mode (absolute or residual) and ANY objective (regression or fm).
    # Requires u10+v10 in the target variables (and, for wn_ref, in the wn stream).
    div_cfg = cfg.get("div", {})
    div_weight = float(div_cfg.get("weight", 0.0))
    div_uv: tuple[int, int] = (0, 0)
    div_pool = 1
    div_warmup = 1
    div_wn_ref = False
    div_wn_uv: tuple[int, int] = (0, 0)
    if div_weight > 0:
        div_vars = val_var_names or ["t2m", "td", "u10", "v10"]
        if not {"u10", "v10"} <= set(div_vars):
            raise ValueError(f"div loss needs u10+v10 in the target variables (have {div_vars})")
        div_uv = (div_vars.index("u10"), div_vars.index("v10"))
        div_pool = int(div_cfg.get("pool", 1))
        div_warmup = max(int(div_cfg.get("warmup_steps", 500)), 1)
        div_wn_ref = bool(div_cfg.get("wn_ref", False))
        if div_wn_ref:
            has_wn_data = "wn" in raw_model.input_configs or "wn" in cfg.dataset.get("datasets", {})
            if not has_wn_data:
                raise ValueError(
                    "div.wn_ref=true requires a 'wn' dataset child (model input or dataset-only) with u10+v10"
                )
            wn_vars: list[str] = []
            for ds_name, ds_cfg in cfg.dataset.datasets.items():
                if ds_name == "wn":
                    for _dv_key, dv_list in ds_cfg.get("data_vars", {}).items():
                        wn_vars = list(dv_list)
                        break
                    break
            if not {"u10", "v10"} <= set(wn_vars):
                raise ValueError(f"div.wn_ref=true requires u10+v10 in the wn stream (have {wn_vars})")
            div_wn_uv = (wn_vars.index("u10"), wn_vars.index("v10"))
        if is_main(rank):
            ref_str = f" wn_ref=True wn_uv={div_wn_uv}" if div_wn_ref else ""
            print(f"[div] weight={div_weight} uv_idx={div_uv} pool={div_pool} warmup={div_warmup}{ref_str}")

    # --- reconstruction L1 auxiliary loss (cfg.recon_l1; weight=0 disables) ---
    recon_l1_cfg = cfg.get("recon_l1", {})
    recon_l1_weight = float(recon_l1_cfg.get("weight", 0.0))
    recon_l1_warmup = max(int(recon_l1_cfg.get("warmup_steps", 500)), 1)
    if recon_l1_weight > 0 and regression:
        if is_main(rank):
            print("[recon_l1] WARNING: recon_l1 is FM-only (reconstruction needs velocity); ignoring for regression")
        recon_l1_weight = 0.0
    if recon_l1_weight > 0 and is_main(rank):
        print(f"[recon_l1] weight={recon_l1_weight} warmup={recon_l1_warmup} (t-weighted masked L1 on x1_hat)")

    # --- WindNinja conditioning dropout (cfg.wn_dropout; 0 disables) ---
    wn_dropout_p = float(cfg.get("wn_dropout", 0.0))
    has_wn_stream = "wn" in raw_model.input_configs
    if wn_dropout_p > 0 and not has_wn_stream:
        if is_main(rank):
            print("[wn_dropout] WARNING: wn_dropout > 0 but model has no 'wn' input — ignoring")
        wn_dropout_p = 0.0
    if wn_dropout_p > 0 and is_main(rank):
        print(f"[wn_dropout] p={wn_dropout_p} (train only; val always uses full wn)")
    if has_wn_stream and sims_spec is not None and wn_dropout_p == 0 and is_main(rank):
        # Same WindNinja data conditions the model AND supervises it (cfg.sims): with
        # wn_dropout=0 the model can shortcut by copying its conditioning, and the
        # sims-side val metrics stop being independent of the input.
        print(
            "[wn] WARNING: 'wn' is a conditioning stream AND cfg.sims supervises from the same "
            "sims data with wn_dropout=0 — the model can copy its conditioning. Set wn_dropout>0 "
            "unless this shortcut is deliberate."
        )

    stats_fp = open(out_dir / "stats.jsonl", "a") if is_main(rank) else None
    best_score = best_score_resumed  # carried into checkpoints; best.pt now lives in vernier.validate
    ephemeral_every = int(cfg.trainer.get("ephemeral_save_every", 0))
    # Spawn the standalone validation Beaker job (sampled metrics + viz + best.pt),
    # once per run, best-effort. No-op outside Beaker / when disabled.
    _maybe_launch_val_job(cfg, out_dir, rank)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    # spike-guard baseline (trainer.grad_skip_factor) + counter — restored on resume so the guard's
    # skip decisions continue exactly as in an uninterrupted run
    _gne = resume_train_state.get("grad_norm_ema")
    grad_norm_ema: float | None = None if _gne is None else float(_gne)
    skipped_steps = int(resume_train_state.get("skipped_steps", 0))
    _nonfinite_run = 0  # consecutive non-finite grad norms (trainer.max_nonfinite_steps aborts)
    # warn/ namespace cumulative counters (rank-0 local batches — sampled telemetry)
    warn_totals = {"fc_missing": 0.0, "mom_excursions": 0}
    # train/stations/{unique,hours} exposure counters (station tasks only — see
    # vernier/data/dataset.py's stations_sid emission). Cumulative int64 SINCE PROCESS
    # START: deliberately NOT checkpointed, so a preemption/resume resets them (this
    # is "exposure since this process began", not a persisted run-lifetime total) —
    # do not add them to save_ckpt/load_ckpt. `unique` needs a per-station identity
    # space sized to the split's n_kept (StationSubset.compact_rank, never hardcoded);
    # `hours` is exposure (double-counts revisits/epochs by design), not coverage.
    _train_subset = getattr(getattr(loader, "dataset", None), "station_exposure", None)
    _train_compact = torch.from_numpy(_train_subset.compact_rank).to(device) if _train_subset is not None else None
    _train_stn_seen = torch.zeros(
        _train_subset.n_kept if _train_subset is not None else 0, dtype=torch.bool, device=device
    )
    _train_stn_hours = torch.zeros((), dtype=torch.int64, device=device)
    pbar = tqdm(
        total=max_steps,
        initial=start_step,
        desc="train",
        disable=not is_main(rank),
        dynamic_ncols=True,
        leave=True,
        colour="blue",
        position=0,
    )

    step = start_step
    # Global samples consumed. Accumulated from the ACTUAL batch rather than derived as
    # step x batch x world, so it stays correct across a resume that changes either — and
    # it is what makes runs at different batch sizes comparable on a shared x-axis.
    samples_seen = samples_resumed
    epoch = 0
    skip_batches = 0
    # Map-style (dummy/DistributedSampler) resume: jump to the right epoch so the
    # shuffle matches, and skip the already-seen batches of that epoch below. The
    # real-data path is an infinite IterableDataset (no epochs / no sampler), so
    # this is a no-op there — resume just sets the step and the LR schedule follows.
    if sampler is not None and start_step > 0:
        with contextlib.suppress(TypeError):
            steps_per_epoch = max(1, len(loader))
            epoch = start_step // steps_per_epoch
            skip_batches = start_step % steps_per_epoch

    # --- loader-wait instrumentation. `data_wait_s` = how long this step blocked on
    # next(loader) (s); `step_wall_s` = wall between consecutive fetch completions (the
    # previous step's compute + val + logging, plus this fetch). Logged as time/data_wait_*,
    # time/step_wall_s and time/data_wait_frac. Under DDP the step is gated by the slowest
    # rank's loader (rank 0 sees another rank's stall inside the gradient all-reduce), so the
    # logged wait is the max (and mean) over ranks — one small all-reduce per trained step,
    # never during the skip_batches fast-forward; time/data_wait_s stays rank 0's own.
    # Next GLOBAL train sample index (the data-side resume state, saved in the RNG sidecar):
    # every pulled batch advances it by one global batch, trained on or not.
    data_index = resume_data_index
    global_batch = int(cfg.trainer.batch_size) * world_size

    _repro_n = int(cfg.trainer.get("repro_dump_steps", 0) or 0)
    _nonfinite_reports = 0
    _stop_at = int(cfg.trainer.get("stop_at_step", 0) or 0)

    # BatchNorm running stats are rank-local under per-GPU BN (each rank normalizes its own batch). Copy
    # rank 0's buffers (and their EMA shadow) to every rank after each step, so every rank holds the
    # same eval-mode model: inline multi-rank val scores every shard with one model, and a resume
    # (which loads rank 0's checkpoint everywhere) continues exactly what the uninterrupted run held.
    # A SKIPPED step (spike guard / non-finite grads) also rolls the stats back to the last good step —
    # its forward still updated them — and non-finite stats (a NaN band_norm input) roll back too,
    # instead of silently poisoning eval and blocking every later save.
    _bn_mods = [
        (mod, bname, f"{mname}.{bname}" if mname else bname)
        for mname, mod in raw_model.named_modules()
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)
        for bname, buf in mod.named_buffers(recurse=False)
        if buf is not None
    ]
    _bn_good: list[torch.Tensor] | None = None

    @torch.no_grad()
    def _bn_sync(skipped: bool) -> None:
        nonlocal _bn_good
        if not _bn_mods:
            return
        bufs = [getattr(mod, bname) for mod, bname, _ in _bn_mods]
        bufs += [ema.shadow[key] for _, _, key in _bn_mods if key in ema.shadow]
        if distributed:
            for b in bufs:
                dist.broadcast(b, src=0)
        bad = skipped or not bool(torch.stack([torch.isfinite(b).all() for b in bufs if b.is_floating_point()]).all())
        if not bad:
            _bn_good = [b.clone() for b in bufs]
        elif _bn_good is not None:
            for b, g in zip(bufs, _bn_good, strict=True):
                b.copy_(g)
        elif not skipped:
            raise RuntimeError("[bn] BatchNorm running stats are non-finite before any good step")

    def _train_state() -> dict:
        """Run-wide resume state saved in every checkpoint (ddp.save_ckpt ``train_state``)."""
        return {
            "data_index": int(data_index),
            "grad_norm_ema": grad_norm_ema,
            "skipped_steps": int(skipped_steps),
            "global_batch": int(global_batch),
            "val_set_version": VAL_SET_VERSION,
        }

    _gb_prev = resume_train_state.get("global_batch")
    if _gb_prev is not None and int(_gb_prev) != int(global_batch) and is_main(rank):
        # Same samples (index-addressed), but the peak LR (scaled by the global batch) and the
        # step-based schedule now cover a different number of samples per step: not the same run.
        warnings.warn(
            f"resume with global batch {global_batch} != the checkpoint's {_gb_prev} "
            "(trainer.batch_size x world size): the continuation is not the uninterrupted run.",
            stacklevel=1,
        )

    def _timed_batches(it):
        nonlocal data_index
        while True:
            _t0 = time.perf_counter()
            try:
                _b = next(it)
            except StopIteration:
                return
            data_index += global_batch
            yield time.perf_counter() - _t0, _b

    _prev_fetch_done: float | None = None
    done = step >= max_steps
    while not done:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for data_wait_s, batch in _timed_batches(iter(loader)):
            _fetch_done = time.perf_counter()
            step_wall_s = (_fetch_done - _prev_fetch_done) if _prev_fetch_done is not None else None
            _prev_fetch_done = _fetch_done
            if skip_batches > 0:  # fast-forward through the resumed epoch (map-style only)
                skip_batches -= 1
                continue
            data_wait_max_s = data_wait_mean_s = data_wait_s
            if distributed:
                _dw = torch.tensor([data_wait_s, data_wait_s], dtype=torch.float64, device=device)
                dist.all_reduce(_dw[:1], op=dist.ReduceOp.MAX)
                dist.all_reduce(_dw[1:], op=dist.ReduceOp.SUM)
                data_wait_max_s, data_wait_mean_s = float(_dw[0]), float(_dw[1]) / world_size
            # Geo-coverage logger: pop the centroid + exact crop offset (always — the loader
            # keeps emitting them) and accumulate. Once past stop_logging_after, drop the
            # loggers so the whole count/render path is dead (only the popped no-op remains).
            _cps = batch.pop("sample_centroid", None)  # CPU (B,2) projected
            _crop = batch.pop("crop_px", None)  # CPU (B,4) (oi,oj,th,tw), absent if no crop stage
            if geo_logger is not None:
                if step > _stop_log_after:
                    geo_logger = geo_val_logger = None
                elif _cps is not None:
                    geo_logger.accumulate(_cps.numpy(), step, crop_px=(None if _crop is None else _crop.numpy()))
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            targets, masks, metadata, cond_streams = split_batch(batch, raw_model)
            derived_prior_shift = None
            pm_fm = None
            if ph_spec is not None and ph_spec.get("objective") == "fm":
                # FM PHYSICS_MEAN: ONE mean solve per batch (no_grad, no adjoint) —
                # injects cond_streams["pmean"] = encode(A) and serves the as-mean
                # target shift below (never a second compute_prior_shift solve).
                pm_fm = phys_mean_cond(ph_spec, batch, cond_streams)
            if prior_spec is not None and prior_spec.get("as_mean"):
                # PRIOR-AS-MEAN (Stage 3): re-center the residual target on the physics
                # prior — subtract the prior's z-residual AT STATION CELLS only, so the
                # unsupervised fill stays 0 and now DECODES to "obs = prior". Every x1
                # construction below (plain FM, sims r_sta, bandsplit, regression)
                # derives from targets[primary], so this single shift covers them all.
                _pm_am = next(iter(targets))
                _mk_am = masks.get(_pm_am)
                if _mk_am is not None:
                    _rp_am = (
                        pm_fm["mean_z"] * prior_spec["as_mean_chan"]
                        if pm_fm is not None
                        else compute_prior_shift(prior_spec, batch, cond_streams)
                    )
                    targets[_pm_am] = targets[_pm_am] - _rp_am * _mk_am.float()
                    derived_prior_shift = _rp_am
            primary = next(iter(targets))
            mask = masks[primary]  # present for real station targets; None for dummy
            # train/stations/{unique,hours} local (this-rank) accumulation, every step —
            # cheap GPU-resident ops; the DDP reduction (below, near the payload) is what's
            # collective, not this. `stations_sid` rides the batch unconditionally in dense
            # station mode (vernier/data/dataset.py); absent -> no-op (dummy/gridded paths).
            if _train_compact is not None:  # non-None iff _train_subset is
                _accum_station_exposure(_train_compact, _train_stn_seen, _train_stn_hours, batch, mask)
            # mean_residual: frozen-μ forward (no_grad) → rewrite the physical-obs
            # target to the z-scored μ-residual in place + inject the `mu` cond
            # stream. Everything downstream (interpolant, losses) is unchanged.
            mu_abs = None
            if mu_spec is not None:
                mu_abs = mean_residual_batch(mu_spec, targets, masks, metadata, cond_streams)
            if step == 0 and is_main(rank):
                # One-time confirmation that the DATA side delivers every stream the
                # model expects, with the right shapes (e.g. hrrr_cond -> [B,5,1,9,9]).
                print(f"[data] first batch — target streams: { ({k: list(v.shape) for k, v in targets.items()}) }")
                print(
                    f"[data] first batch — conditioning streams: { ({k: list(v.shape) for k, v in cond_streams.items()}) }"
                )
                print(f"[data] first batch — metadata keys: {sorted(metadata)}")
            extra_log: dict[str, float] = {}
            mu_z = obs_z = delta0 = None  # joint_mean state (mean_residual mode)
            train_idx = batch.get("idx")  # global sample indices (index-addressed loader); None = dummy path
            t_idx = None  # per-index flow time (None: the matcher draws t itself)
            if not regression:
                # Index-addressed batches key the noise per GLOBAL sample (rank/batch-invariant);
                # the dummy/synthetic path (no idx) keeps the global generator.
                if train_idx is not None:
                    x0s = _indexed_noise(targets, train_idx, train_noise_seed, device)
                    t_idx = _indexed_time(train_idx, train_noise_seed, device, targets[primary].dtype)
                else:
                    x0s = {k: torch.randn_like(v) for k, v in targets.items()}
                if mean_spec is not None:
                    # JOINT mean-residual (wiki/joint.md): detached baseline Δ̄ →
                    # μ̄ = fc + s_an·Δ̄ → in-step FM target r̃ = obs − U(μ̄) at
                    # station cells, physical-residual 0 ("trust μ") elsewhere.
                    # Zero-init head ⇒ Δ̄≈0 early ⇒ r̃ starts at today's obs − U(fc).
                    # Runs BEFORE the sims branch so r_sta below is already μ̄-based.
                    from vernier.data.transforms import mean_correct, mean_residualize

                    delta0 = mean_delta_baseline(
                        mean_spec, baseline_net, raw_model, x0s, batch, metadata, cond_streams, amp
                    )
                    obs_z = targets[primary].float()
                    mu_phys, mu_z = mean_correct(
                        delta0 if delta0 is not None else 0.0,
                        cond_streams[mean_spec["bg_stream"]].float(),
                        variables=mean_spec["mean_variables"],
                        an_resid_name=mean_spec["an_resid_name"],
                        hrrr_name=mean_spec["bg_stats_name"],
                    )
                    if (sl_m := mean_spec["fm_slice"]) is not None:  # FM ⊂ mean vars (uv master)
                        mu_phys, mu_z = mu_phys[:, sl_m], mu_z[:, sl_m]
                    targets[primary] = mean_residualize(
                        obs_z,
                        mask,
                        mu_phys,
                        variables=mean_spec["variables"],
                        resid_name=mean_spec["resid_name"],
                        mode=mean_spec["residual_mode"],
                    )
            # Const-scale guardrail (wiki/forecast.md §2): per-var σ of the z-scored
            # μ-residual at station cells should sit in ~[0.3, 3]; drift means the
            # const scales need re-deriving (derive_residual_scale), never a stats run.
            # Logged under the SAME key as the joint flavor (train/mean/sigma_r/*,
            # unified 2026-07-23) — one dashboard panel serves both μ sources.
            if mu_spec is not None and mask is not None and is_main(rank) and step % log_every == 0:
                _x1v = targets[primary]
                _pvm = mask.shape[1] == _x1v.shape[1]
                for _i, _vn in enumerate(mu_spec["variables"]):
                    _mi = (mask[:, _i] if _pvm else mask[:, 0]).bool()
                    _vals = _x1v[:, _i][_mi]
                    if _vals.numel() > 1:
                        extra_log[f"mean/sigma_r/{_vn}"] = float(_vals.float().std())
            if skin_spec is not None:
                # Aux skin_t (ECOSTRESS): the station target's skin_t channel has no obs and
                # carries the residual-0 unsup fill. Overwrite it with the ECOSTRESS residual (in
                # model z) where the satellite covers, so FM's uts velocity / regression's x1
                # carry the right value; off-coverage cells keep the fill and are excluded from
                # the skin loss below.
                _et = batch.get(skin_spec["key"])
                _av = batch.get(skin_spec["avail_key"])
                if skin_spec.get("loss") == "corr":
                    _et = None  # LST is not the channel's quantity: the station target stays untouched
                if _et is not None and _av is not None:
                    _zs, _zo = skin_spec["to_model_z"]
                    _si = skin_spec["idx"]
                    _rk = _et.float() * _zs + _zo  # (B, C_skin, T, H, W) in model z-units
                    _avb = _av.bool().expand(-1, len(_si), -1, -1, -1)
                    targets[primary][:, _si] = torch.where(_avb, _rk, targets[primary][:, _si])
            if sims_spec is None or sims_spec.get("phys_only"):
                if regression:
                    # Deterministic baseline: the PRIMARY xt carries the upsampled hrrr
                    # background (regression_inputs — all-zero xt gradient-deadlocks the
                    # adaLN-zero DiT), t is constant, and x1 is supervised DIRECTLY (uts
                    # reused to hold the target, so the masked loss below is
                    # loss(pred, x1)). No matcher / no noise / no sampling.
                    t = torch.zeros(targets[primary].shape[0], device=device, dtype=targets[primary].dtype)
                    xts = regression_inputs(cond_streams, targets, prior_spec.get("ref_frame") if prior_spec else None)
                    uts = targets
                    x0_primary = None  # regression: preds ARE x1 (phys target=prior compares directly)
                else:
                    _fm_endpoints = targets
                    t, xts, uts = joint_flow(matcher, x0s, targets, t=t_idx)
                    x0_primary = x0s[primary]  # phys.target=prior builds its velocity target from this
            else:
                # x_t SOURCE (top-level xt_source): stations (default) / sims / bandsplit.
                # The station target's OFF-STATION fill is set CANONICALLY upstream by
                # `residual_unsup_fill` (ResidualTransform mask_key): zero ⇒ x1=0 (HRRR
                # background) ⇒ input (1-t)x0; raw ⇒ the legacy −HRRR fill. So
                # r_sta = targets[primary] is already the right endpoint — use it directly.
                assert mask is not None, "cfg.sims (Option B) needs station targets (a stations_mask)"
                r_sta = targets[primary].float()
                r_sim = torch.zeros_like(r_sta)  # wind channels = sims, others residual-0 (unsupervised)
                # sims_target arrives in the SIMS-residual z-space; convert to the model's
                # (station-residual) z-units so every consumer of r_sim — phys target=sims,
                # L_sim, the bandsplit composite, ws — demands physically-correct amplitudes.
                zs, zo = sims_spec["to_model_z"]
                r_sim[:, sims_spec["idx"]] = batch[sims_spec["key"]].float() * zs + zo
                if delta0 is not None:
                    # STAGE 3 under joint_mean: rebase the (fc-based) sims residual onto the
                    # SAME detached mean — δ_sim = g·(y_sim − U(μ̄)) — so phys.target=sims
                    # matches div/curl against a μ̄-consistent (and gain-consistent) target.
                    r_sim = sims_mu_rebase(r_sim, delta0, sims_spec["idx"], mean_spec, gain=sims_spec["texture_gain"])
                if sims_spec["xt_source"] == "bandsplit":
                    # BAND INTERPOLANT: one coherent target per sample. Wind channels keep the
                    # RAW station residual (so the obs LEVEL is exact — no blur/dilution, no
                    # kernel fill needed) and ADD the high-passed sims (texture); other channels
                    # stay all-station. Both loss terms regress toward this u (well-conditioned).
                    sig = sims_spec["band_sigma"]
                    wind = sims_spec["sim_chan_mask"].bool()
                    x1 = torch.where(wind, r_sta + (r_sim - gaussian_lowpass(r_sim, sig)), r_sta)
                elif sims_spec["xt_source"] == "sims":
                    # SIMS-ONLY: the dense sims residual IS the target.
                    x1 = r_sim
                else:  # stations
                    x1 = r_sta
                if regression:
                    # objective=regression under any xt_source: same direct-supervision recipe
                    # as above (background input, t=0, uts holds x1); the xt_source losses
                    # below score pred against x1. phys/ws/recon_l1 are FM-only and guarded off.
                    t = torch.zeros(r_sta.shape[0], device=device, dtype=r_sta.dtype)
                    xts = regression_inputs(
                        cond_streams, {primary: r_sta}, prior_spec.get("ref_frame") if prior_spec else None
                    )
                    uts = {primary: x1}
                    uts_sim = None  # phys target=sims is FM-only; loud error if consumed
                    x0_primary = None
                else:
                    x0 = x0s[primary]  # drawn once above (shared with the joint-mean baseline pass)
                    x0_primary = x0  # phys.target=prior builds its velocity target from this
                    _fm_endpoints = {primary: x1}
                    t, xts, uts = joint_flow(matcher, {primary: x0}, {primary: x1}, t=t_idx)
                    if sims_spec["xt_source"] == "sims":
                        uts_sim = uts
                    else:
                        _, _, uts_sim = joint_flow(matcher, {primary: x0}, {primary: r_sim}, t=t)  # phys target=sims

            lr = lr_at(step, warmup, max_steps, peak_lr, start_step=schedule_start_step)
            for pg in optim.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))
            if pixel_finetune is not None:
                lr = pixel_finetune.set_lr(optim, lr, step)

            optim.zero_grad(set_to_none=True)
            if wn_dropout_p > 0 and "wn" in cond_streams:
                B = next(iter(targets.values())).shape[0]
                u = (
                    _indexed_time(train_idx, key_seed(train_noise_seed, 4), device, torch.float32)
                    if train_idx is not None
                    else torch.rand(B, device=device)
                )
                drop = (u < wn_dropout_p).float().view(B, 1, 1, 1, 1)
                cond_streams["wn"] = cond_streams["wn"] * (1.0 - drop)
            ph_out = None
            if ph_spec is not None and ph_spec.get("objective") != "fm":
                # PHYSICS MEAN (regression): predict_phys_head owns EVERY model forward
                # for this step — the detached mean solve runs first, then one backbone
                # forward. Its output is already in the station-residual z-space, so the
                # generic masked loss below applies unchanged; the default-off
                # base/structural terms are added after it. (FM physics_mean takes the
                # generic velocity forward below — the mean is already in cond_streams
                # via pm_fm, and its loss terms are added after the FM loss.)
                train_members = int(cfg.fgn.num_train_ensemble_members) if ensemble_enabled(cfg) else 1
                ph_out = predict_phys_head(
                    model,
                    targets,
                    metadata,
                    cond_streams,
                    batch,
                    ph_spec,
                    amp=amp,
                    num_members=train_members,
                    z=(
                        _indexed_fgn_latents(train_idx, train_noise_seed, raw_model.fgn_rank, train_members, device)
                        if train_idx is not None and model_noise_enabled(raw_model)
                        else None
                    ),
                    dropout_context=(
                        training_dropout_context(raw_model, train_idx, train_noise_seed, train_members, device)
                        if train_idx is not None
                        else None
                    ),
                    pyramid_context=model_pyramid_context(
                        raw_model, train_idx, train_noise_seed, train_members, device
                    ),
                )
                preds = list(ph_out.get("finals", {primary: ph_out["final_z"]}).values())
            elif amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    preds = forward_noised(model, xts, t, metadata, cond_streams)
            else:
                preds = forward_noised(model, xts, t, metadata, cond_streams)
            sims = None  # (Option B folds the sims term into the loss below)
            if sims_spec is None or sims_spec.get("phys_only"):
                # Default (and mean_residual phys-only) path: the sims child never
                # touches the FM target/loss — it feeds the phys matching term only.
                _loss_fn = reg_loss_fn if regression else masked_mse
                _w = {k: chan_w.get(k) for k in targets}
                if ensemble_enabled(cfg):
                    # FGN predictions carry (K,B,...). The optional joint score
                    # groups valid stations within each patch-time, never across B.
                    losses = {
                        primary: _fgn_station_loss(
                            cfg,
                            preds[0].float(),
                            uts[primary],
                            masks[primary],
                            weights=_w.get(primary),
                            distributed=distributed,
                            derived_spec=derived_spec,
                            wind_crps_spec=wind_crps_spec,
                            ph_out=ph_out,
                            ph_spec=ph_spec,
                            background=(
                                mu_abs
                                if mu_abs is not None
                                else (
                                    mu_z
                                    if mu_z is not None
                                    else cond_streams.get(cfg.get("residual_bg_stream", "hrrr"))
                                )
                            ),
                            background_normalized=mu_abs is None,
                        )
                    }
                else:
                    # Global-count normalization (see _global_count_mean): the station loss no longer
                    # depends on how valid stations are spread across ranks.
                    _kind = "l1" if _loss_fn is masked_mae else "l2"
                    losses = {
                        k: _global_count_mean(
                            *masked_loss_sums(p.float(), uts[k], masks[k], weights=_w.get(k), kind=_kind), distributed
                        )
                        for k, p in zip(targets, preds)
                    }
                if ensemble_enabled(cfg):
                    for k, p in list(zip(targets, preds))[1:]:
                        losses[k] = _fgn_station_loss(
                            cfg, p.float(), uts[k], masks[k], weights=chan_w.get(k), distributed=distributed
                        )
                # torch.stack(...).sum() (not builtin sum()) so the type is unambiguously
                # a Tensor — sum()'s int start makes it `int | Tensor` to mypy.
                loss = torch.stack([loss_mult.get(k, 1.0) * v for k, v in losses.items()]).sum()
                if ph_out is not None:
                    assert ph_spec is not None  # ph_out is only built when the head is on
                    # `losses[primary]` IS the head's final station loss (the default and,
                    # unless the base/struct weights are turned on, the only term).
                    loss, ph_parts = phys_head_losses(
                        ph_out,
                        loss,
                        uts[primary],
                        masks[primary],
                        ph_spec,
                        reg_loss_fn,
                        chan_w.get(primary),
                        # per-var telemetry only where it is logged: rank 0, on the
                        # log_every steps (post-increment `step`, like train/struct/*)
                        var_diag=is_main(rank) and (step + 1) % log_every == 0,
                    )
                elif pm_fm is not None:
                    # FM PHYSICS_MEAN: mean-referenced VELOCITY-form struct term
                    # (e = v̂ + x0 − (g−1)·mean_z — see phys_head_fm_losses for why the
                    # velocity error beats the endpoint reconstruction), gated by the
                    # legacy phys.{t_max,t_power,warmup_steps} machinery — plus the
                    # always-on corr_mag/wind_mag/solver telemetry.
                    _fm_term, _fm_log = phys_head_fm_losses(
                        ph_spec, pm_fm, preds[0], x0s[primary], xts[primary], t, step
                    )
                    if _fm_term is not None:
                        loss = loss + _fm_term
                    extra_log.update(_fm_log)
            else:
                # OPTION B per-term normalized velocity loss: station + sim, each normalized
                # by its OWN valid-cell count so dense sim cells don't swamp the sparse station
                # signal, then weighted.
                assert mask is not None
                # Option B folds its terms into `loss` directly; `losses` carries the
                # primary velocity term so train/loss/<stream> logs in EVERY mode
                # (stations/bandsplit -> the station term, sims -> the dense term).
                losses = {}
                # Random observation operator on the SIM term: keep ~ Bernoulli(1 - p_mask) per
                # pixel (fresh each step). p_mask=1 (default) => no mask, full dense field.
                sim_keep = (
                    random_observation_mask(preds[0], sims_spec["p_mask"])
                    if random_mask_active(sims_spec["p_mask"])
                    else None
                )
                # WindNinja coverage: absent cells ship NaN→0 (a zero-residual fill that
                # would teach "no texture here"). Fold the finite mask into sim_keep so
                # EVERY dense-sims consumer — L_sim, the bandsplit term, and the phys
                # div/curl matching mask — ignores uncovered cells.
                cov = batch.get(f"{sims_spec['key']}_mask")
                if cov is not None:
                    covm = cov.all(1, keepdim=True).to(preds[0].dtype)  # (B,1,T,H,W)
                    sim_keep = covm if sim_keep is None else sim_keep * covm
                if sims_spec["xt_source"] == "bandsplit":
                    # One prediction, two bands — stations supervise the LOW band (local
                    # mean ≈ obs, masked) and sims the HIGH band (texture, dense).
                    L_sta, L_sim = band_split_loss(
                        preds[0].float(),
                        uts[primary],
                        mask,
                        sims_spec["sim_chan_mask"],
                        sims_spec["band_sigma"],
                        chan_w.get(primary),
                        sim_keep=sim_keep,
                    )
                    loss = sims_spec["lambda_station"] * L_sta + sims_spec["lambda_sims"] * L_sim
                    losses = {primary: L_sta}
                    extra_log = {
                        "sims/loss_sta": float(L_sta.detach()),
                        "sims/loss_sims": float(L_sim.detach()),
                        "sims/band_sigma": sims_spec["band_sigma"],
                    }
                elif sims_spec["xt_source"] == "sims":
                    # SIMS-ONLY: dense FM loss on the sim channels; no station term.
                    L_sim = sims_fm_loss(
                        preds[0].float(),
                        uts[primary],
                        sims_spec["sim_chan_mask"],
                        chan_w.get(primary),
                        sim_keep=sim_keep,
                    )
                    loss = sims_spec["lambda_sims"] * L_sim
                    losses = {primary: L_sim}
                    extra_log = {"sims/loss_sims": float(L_sim.detach())}
                else:
                    # STATIONS: sparse masked FM loss; no direct sims term (sims enter only
                    # through phys.target=sims / ws — the campaign-winning recipe).
                    L_sta = station_fm_loss(
                        preds[0].float(),
                        uts[primary],
                        mask,
                        chan_w.get(primary),
                        t=t,
                        huber_delta=phys_station_huber_delta,
                    )
                    loss = sims_spec["lambda_station"] * L_sta
                    losses = {primary: L_sta}
                    extra_log = {"sims/loss_sta": float(L_sta.detach())}
            if skin_spec is not None:
                # Aux skin_t loss: masked MSE of the prediction vs uts on the skin_t channel (FM:
                # velocity; regression: x1) over the satellite-covered cells only, normalized by
                # the covered-cell count so sparse coverage never scales the term (0 cells ->
                # no-op). This is skin_t's only supervision (all-False station mask).
                _av = batch.get(skin_spec["avail_key"])
                if _av is not None and skin_spec.get("loss") == "corr":
                    # Correlation mode: the observation (ECOSTRESS LST, physical K) is a different
                    # quantity from the channel (t2m), so supervise the pattern only — per-tile
                    # Pearson r between the delivered field (preds[0]) and LST over covered cells.
                    # Offset and amplitude drop out; tiles below min_cells are skipped.
                    from vernier.skin_loss import masked_tile_corr_loss

                    _si = skin_spec["idx"]
                    _p = preds[0].float()
                    _lst_obs = torch.as_tensor(batch[skin_spec["key"]]).float()  # (B, 1, T, H, W) physical
                    _avm = _av.bool()
                    if _p.dim() == 6:  # FGN ensemble preds (K, B, C, T, H, W) -> fold K into the tile axis
                        _K = _p.shape[0]
                        _pe = _p[:, :, _si].flatten(0, 1)
                        _lst_obs = _lst_obs.unsqueeze(0).expand(_K, *_lst_obs.shape).flatten(0, 1)
                        _avm = _avm.unsqueeze(0).expand(_K, *_avm.shape).flatten(0, 1)
                    else:
                        _pe = _p[:, _si]
                    L_skin, _r, _nv = masked_tile_corr_loss(_pe, _lst_obs, _avm, min_cells=skin_spec["min_cells"])
                    loss = loss + skin_spec["lambda_skin"] * L_skin
                    extra_log["skin/loss"] = float(L_skin.detach())
                    extra_log["skin/corr"] = float(_r) if _nv else float("nan")
                    extra_log["skin/n_tiles"] = float(_nv)
                    extra_log["skin/avail_frac"] = float(_av.float().mean())
                elif _av is not None:
                    _si = skin_spec["idx"]
                    _p = preds[0].float()
                    _sk_tgt = uts[primary][:, _si].float()
                    _avm = _av.to(_p.dtype)  # (B, 1, T, H, W)
                    if _p.dim() == 6:  # FGN ensemble preds (K, B, C, T, H, W)
                        _pe = _p[:, :, _si]
                        _sk_tgt = _sk_tgt.unsqueeze(0)
                        _avm = _avm.unsqueeze(0)
                    else:
                        _pe = _p[:, _si]
                    _e2 = (_pe - _sk_tgt) ** 2
                    _denom = _avm.expand_as(_e2).sum().clamp(min=1.0)
                    L_skin = (_e2 * _avm).sum() / _denom
                    loss = loss + skin_spec["lambda_skin"] * L_skin
                    extra_log["skin/loss"] = float(L_skin.detach())
                    extra_log["skin/avail_frac"] = float(_av.float().mean())
            if lst_spec is not None:
                # ECOSTRESS LST bottleneck head: dense supervision of the t2m/td decoders
                # through the head (vernier/lst_head.py). preds[0] is the delivered field (mean +
                # correction) under the phys head; FGN members fold into the batch axis.
                _p = preds[0].float()
                if _p.dim() == 6:
                    _p = _p.flatten(0, 1)
                    _K = preds[0].shape[0]
                    _cs = {"hrrr_cond": cond_streams["hrrr_cond"].repeat(_K, 1, 1, 1, 1)}
                    _md = {
                        k: (metadata[k] if k in metadata else batch[k]).repeat(_K)
                        for k in ("lat", "lon", "doy", "hour")
                        if (k in metadata or k in batch)
                    }
                    _bt = {
                        lst_spec["key"]: batch[lst_spec["key"]].repeat(_K, 1, 1, 1, 1),
                        lst_spec["avail_key"]: batch[lst_spec["avail_key"]].repeat(_K, 1, 1, 1, 1),
                    }
                else:
                    _cs, _md, _bt = cond_streams, metadata, batch
                L_lst, _lst_log = lst_head_loss(lst_spec, raw_model.lst_head, _p, _cs, _md, _bt)
                loss = loss + lst_spec["weight"] * L_lst
                extra_log.update(_lst_log)
            if ph_out is not None:
                # AFTER the sims/bandsplit branches above, which REBIND extra_log rather
                # than update it — writing these keys earlier would silently drop them.
                extra_log.update(phys_head_log(ph_out, ph_parts, ph_spec))
            if mean_spec is not None:
                # Mean-head losses (the clean output trails the noise outputs).
                from vernier.data.transforms import mean_correct, mean_residualize

                delta_hat = preds[mean_spec["n_noise"]].float()
                an_t = batch.get(f"{mean_spec['an_key']}_target")
                if mean_spec["target"] == "analysis" and an_t is not None:
                    dh = delta_hat
                    if dh.shape[-2:] != an_t.shape[-2:]:
                        # mean_grid=fine: pool the fine Δ̂ down to the coarse analysis
                        # target (conservative areal mean — the H of the dense loss).
                        b_, c_, t_, h_, w_ = dh.shape
                        dh = F.adaptive_avg_pool2d(dh.reshape(b_, c_ * t_, h_, w_), an_t.shape[-2:]).reshape(
                            b_, c_, t_, *an_t.shape[-2:]
                        )
                    l_an = masked_mse(dh, an_t.float(), batch.get(f"{mean_spec['an_key']}_target_mask"))
                    loss = loss + mean_spec["lambda_an"] * l_an
                    extra_log["mean/loss_an"] = float(l_an.detach())
                if mean_spec["lambda_stn_mean"] > 0 and mask is not None and obs_z is not None:
                    # Station pull on μ: the NON-detached residual at station cells —
                    # the SOLE mean-head loss under target=stations (exclusive with L_an).
                    mu_phys_live, _ = mean_correct(
                        delta_hat,
                        cond_streams[mean_spec["bg_stream"]].float(),
                        variables=mean_spec["mean_variables"],
                        an_resid_name=mean_spec["an_resid_name"],
                        hrrr_name=mean_spec["bg_stats_name"],
                    )
                    if (sl_l := mean_spec["fm_slice"]) is not None:
                        mu_phys_live = mu_phys_live[:, sl_l]
                    r_live = mean_residualize(
                        obs_z,
                        mask,
                        mu_phys_live,
                        variables=mean_spec["variables"],
                        resid_name=mean_spec["resid_name"],
                        mode=mean_spec["residual_mode"],
                    )
                    l_stn_mu = masked_mse(r_live, torch.zeros_like(r_live), mask)
                    loss = loss + mean_spec["lambda_stn_mean"] * l_stn_mu
                    extra_log["mean/loss_stn_mu"] = float(l_stn_mu.detach())
                if delta0 is not None:
                    extra_log["mean/delta_abs"] = float(delta0.abs().mean())
                if mask is not None and step % log_every == 0:
                    # σ(r̃) guardrail [0.3, 3] — monitoring replaces stats tables
                    # for the moving-μ residual (wiki/forecast.md §2).
                    with torch.no_grad():
                        r_t = targets[primary]
                        for ci, vname in enumerate(mean_spec["variables"][: r_t.shape[1]]):
                            mch = mask[:, min(ci, mask.shape[1] - 1)].bool()
                            vals = r_t[:, ci][mch]
                            if vals.numel() > 1:
                                s_r = float(vals.std())
                                extra_log[f"mean/sigma_r/{vname}"] = s_r
                                if not (0.3 <= s_r <= 3.0):
                                    tqdm.write(
                                        f"[joint_mean] σ(r̃)[{vname}]={s_r:.2f} outside [0.3,3] — "
                                        "check const scales / baseline health"
                                    )
            phys = None
            if phys_any and (not regression or phys_target in ("prior", "zero")):
                # Per-sample gate: hard high-t cutoff × t^p weighting (p=0 → uniform; p=1/2
                # down-weights LOW t, where the velocity/x1_hat estimates are noise-dominated).
                # Gate-weighted MEAN below, so the term's scale stays comparable across p.
                # REGRESSION (target=prior only): preds ARE x1 — none of the t machinery
                # applies (and t≡0 would zero a t^p gate), so keep is uniform.
                if regression:
                    keep = torch.ones_like(t.float())
                else:
                    keep = (t <= phys_t_max).float()
                    if phys_t_power:
                        keep = keep * t.float().pow(phys_t_power)
                phys_bands_log: dict[str, torch.Tensor] = {}  # per-band (B,) terms (band_weights mode)
                scalar_bands_log: dict[str, torch.Tensor] = {}
                per_phys = per_phys_s = None
                if phys_target == "sims" and sims_spec is not None and sims_spec.get("phys_only"):
                    # mean_residual STAGE 3 (wiki/corrdiff_fc.md): div/curl MATCHING vs
                    # the WindNinja child in r̃-UNITS — the physical sims are residualized
                    # against the in-step μ and ÷ the shared isotropic const wind scale s,
                    # so phys.weight AND texture_gain calibrate 1:1 with the analysis
                    # campaign's z-space matching (physical-space matching is the same
                    # term × s²: μ + s·x̂₁ − sims = s·(x̂₁ − (sims−μ)/s), div/curl linear).
                    # Full-grid mask × per-sample AVAILABILITY (the store covers CA+OR
                    # tiles only; unavailable samples contribute exactly 0 through the
                    # keep gate — branch-free, finite grads on an all-unavailable batch).
                    # μ is detached by construction (no_grad forward).
                    assert mu_abs is not None and mu_spec is not None, "phys_only sims matching needs the frozen μ"
                    x1_hat = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                    sims_phys = batch[sims_spec["key"]].float()
                    avail = batch.get(sims_spec["avail_key"])
                    av = avail.float() if avail is not None else torch.ones_like(sims_phys[:, :1])
                    r_sim = sims_spec["texture_gain"] * (sims_phys - mu_abs[:, sims_spec["idx"]]) / sims_spec["s_uv"]
                    e = x1_hat[:, sims_spec["idx"]] - r_sim  # channel_vars == [u10, v10]
                    per_phys = phys_op(e, mask=av[:, 0], bands_out=phys_bands_log)
                    avail_b = (av.mean(dim=(1, 2, 3, 4)) >= sims_spec["avail_min_frac"]).float()
                    keep = keep * avail_b
                    extra_log["sims_avail_frac"] = float(avail_b.mean())
                elif phys_target == "prior":
                    # PHYSICS-PRIOR matching (Sobolev): div/curl of the error against the
                    # computed prior — the WindNinja-free analogue of target=sims (same
                    # linear-operator argument: penalizing the error's banded derivatives IS
                    # matching the prediction's div/curl to the prior's). The prior is
                    # computed per batch from the model's OWN conditioning (hrrr + terrain)
                    # plus the roughness extra key, so crops/flips are consistent for free;
                    # the FM MSE stays station-supervised — the prior only shapes kinematics.
                    r_prior = compute_prior_residual(prior_spec, batch, cond_streams)
                    if regression:
                        e_full = preds[0].float() - r_prior
                    else:
                        assert x0_primary is not None
                        e_full = preds[0].float() - (r_prior - x0_primary)
                    if phys_weight > 0:
                        per_phys = phys_op(e_full[:, list(phys_uv)], mask=None, bands_out=phys_bands_log)
                    if phys_scalar_weight > 0:
                        if phys_scalar_target == "zero":
                            # HYBRID: wind channels get prior MATCHING above while the (as-mean-
                            # shifted) thermo channels get zero-target |grad|^2 DAMPING — their
                            # physics texture lives in the baseline, not the loss reference.
                            # REGRESSION: preds[0] IS x1 (no xt/t reconstruction — mirrors the
                            # e_full branch above using preds directly).
                            if regression:
                                x1_hat_s = preds[0].float()
                            else:
                                x1_hat_s = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                            per_phys_s = phys_scalar_op(
                                x1_hat_s[:, phys_scalar_idx], mask=None, bands_out=scalar_bands_log
                            )
                        else:
                            # Scalar analogue on t2m/td: banded |grad|^2 of the error — matching
                            # the prediction's banded GRADIENTS to the thermo prior's (a scalar's
                            # first-derivative content is its gradient; GradBandLoss). Gradient
                            # blindness to constants keeps levels 100% station-anchored, exactly
                            # the curl/div division of labor for wind.
                            per_phys_s = phys_scalar_op(
                                e_full[:, phys_scalar_idx], mask=None, bands_out=scalar_bands_log
                            )
                elif phys_target == "sims":
                    # Sims-matching (Sobolev) term: div/curl of the error against the SIMS velocity
                    # target u_sim = x1_sim − x0 on the wind channels, for EVERY sample — including
                    # (especially) station-path ones. div/curl are linear, so this IS matching the
                    # prediction's div/curl to the WindNinja field's. This is the texture-transfer
                    # mechanism: the FM MSE stays station-supervised (pins the level at the gauges);
                    # sims never enter it — they only shape the kinematic structure here. Under
                    # xt_source=stations the model is entirely station-supervised + this term. t_max/t^p
                    # gate the noise-dominated t range (x0 unrecoverable as t → 1 → the −x0 part of
                    # u_sim is irreducible derivative noise). The random observation-operator mask
                    # (sims.p_mask), when active, marks the valid cells (erosion inside).
                    assert uts_sim is not None  # FM-only path (regression guarded out above)
                    e = (preds[0].float() - uts_sim[primary])[:, list(phys_uv)]
                    phys_mask = sim_keep[:, 0] if sim_keep is not None else None
                    per_phys = phys_op(e, mask=phys_mask, bands_out=phys_bands_log)
                else:
                    # Zero-target prior: damp the div/curl energy of the predicted wind residual
                    # (a texture leash on u10/v10: no div/curl beyond the HRRR background).
                    # Regression: preds[0] is x1. FM: fp32 reconstruction
                    # x1_hat = xt + (1-t)·v̂ on the PRIMARY stream. (NB under xt_source=sims the
                    # reconstruction is the sims field — a zero prior fights its texture; target=sims
                    # is the meaningful pairing.)
                    if regression:
                        x1_hat = preds[0].float()
                    else:
                        x1_hat = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                    if phys_weight > 0:
                        per_phys = phys_op(x1_hat[:, list(phys_uv)], mask=None, bands_out=phys_bands_log)
                    if phys_scalar_weight > 0:
                        # prior-as-mean damping: the physics texture lives in the baseline,
                        # so "no scalar structure unless stations pay" IS the right prior.
                        per_phys_s = phys_scalar_op(x1_hat[:, phys_scalar_idx], mask=None, bands_out=scalar_bands_log)
                denom = keep.sum().clamp(min=1e-8)  # gate-weighted mean (fractional t^p weights)
                ramp = min(1.0, (step + 1) / phys_warmup)
                if per_phys is not None:
                    phys = (per_phys * keep).sum() / denom
                    loss = loss + phys_weight * ramp * phys
                    # Per-band monitors -> train/phys/* (raw, unweighted, same t gating as phys).
                    extra_log.update(
                        {f"phys/{k}": float((v.detach() * keep).sum() / denom) for k, v in phys_bands_log.items()}
                    )
                if per_phys_s is not None:
                    phys_s = (per_phys_s * keep).sum() / denom
                    loss = loss + phys_scalar_weight * ramp * phys_s
                    # -> train/phys_scalar_loss + per-band train/phys_s/* monitors.
                    extra_log["phys_scalar_loss"] = float(phys_s.detach())
                    extra_log.update(
                        {f"phys_s/{k}": float((v.detach() * keep).sum() / denom) for k, v in scalar_bands_log.items()}
                    )
            div = None
            if div_weight > 0:
                if regression:
                    div_field = preds[0].float()
                else:
                    div_field = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                if div_wn_ref:
                    wn_raw = cond_streams.get("wn")
                    if wn_raw is None:
                        wn_raw = batch.get("wn")
                        if wn_raw is not None:
                            wn_raw = wn_raw.float()
                    wn_ref_field = wn_raw
                else:
                    wn_ref_field = None
                div = divergence_loss(
                    div_field, div_uv, div_pool, reference=wn_ref_field, ref_uv_idx=div_wn_uv if div_wn_ref else None
                )
                loss = loss + div_weight * min(1.0, (step + 1) / div_warmup) * div
            recon_l1 = None
            if recon_l1_weight > 0 and not regression:
                x1_hat_r = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                ae = (x1_hat_r - targets[primary].float()).abs()
                if mask is not None:
                    ae = ae * mask.float()
                per_sample = ae.flatten(1).sum(1) / (
                    mask.float().flatten(1).sum(1).clamp(min=1.0) if mask is not None else ae[0].numel()
                )
                gate = t.float()
                recon_l1 = (per_sample * gate).sum() / gate.sum().clamp_min(1e-8)
                loss = loss + recon_l1_weight * min(1.0, (step + 1) / recon_l1_warmup) * recon_l1
            normals = None
            if normals_spec is not None and normals_spec["stream"] in targets and not regression:
                # Derived-normals consistency on the reconstruction x1_hat: decode
                # both sides with the same operator (see normals_spec setup).
                # Per-sample t^p gate: at low t the reconstruction is noise-
                # dominated and its decoded slopes are saturated noise, so each
                # sample is weighted by t^p (gate-weighted MEAN, so the term's
                # scale stays comparable to ungated). Linear warmup like phys.
                st_n = normals_spec["stream"]
                p_n = preds[list(targets).index(st_n)].float()
                x1_hat_n = xts[st_n] + (1.0 - t).view(-1, 1, 1, 1, 1) * p_n
                dec = normals_spec["decode"]
                se = (dec(x1_hat_n) - dec(targets[st_n].float())) ** 2
                se = se * normals_spec["weights"].view(1, -1, 1, 1, 1)
                per = se.flatten(1).sum(1) / se[0].numel()  # weighted numerator / raw count, per sample
                gate = t.float().pow(normals_spec["t_power"])
                normals = (per * gate).sum() / gate.sum().clamp_min(1e-8)
                loss = loss + min(1.0, (step + 1) / normals_spec["warmup"]) * normals
            if derived_spec is not None and not derived_spec.joint:
                # Derived channels are loss-only. FGN already has K physical
                # winds; FM supplies one endpoint, never a fake ensemble over B.
                endpoint = (
                    preds[0].float()
                    if regression
                    else (xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float())
                )
                exact_bg = bool(OmegaConf.select(cfg, "derived.exact_bg_lift", default=False))
                if exact_bg:  # CorrDiff only (configs/corrdiff_fm.yaml): the loader's exact bg_lift baseline
                    derived_bg, derived_bg_normalized = _derived_background(
                        cfg,
                        targets[primary],
                        derived_spec.source_variables,
                        batch,
                        cond_streams,
                        mu_abs=mu_abs,
                        mu_z=mu_z,
                        ph_out=ph_out,
                    )
                else:  # every other recipe: the historical baseline, unchanged
                    derived_bg = (
                        mu_abs
                        if mu_abs is not None
                        else (mu_z if mu_z is not None else cond_streams.get(cfg.get("residual_bg_stream", "hrrr")))
                    )
                    derived_bg_normalized = mu_abs is None
                derived = derived_prediction_loss(
                    cfg,
                    derived_spec,
                    endpoint,
                    targets[primary],
                    masks[primary],
                    background=derived_bg,
                    background_normalized=derived_bg_normalized,
                    residual_shift=derived_prior_shift,
                    ph_out=ph_out,
                    ph_spec=ph_spec,
                    time=None if regression else t,
                    distributed=distributed,
                )
                loss = loss + min(1.0, (step + 1) / derived_spec.warmup_steps) * derived
                extra_log["derived_loss"] = (
                    _global_loss_value(derived, distributed) if exact_bg else float(derived.detach())
                )
            ws = None
            if ws_spec is not None and not regression:
                # Derived wind-SPEED coherence on the reconstruction x1_hat (see
                # derived_ws_loss): |(u,v)| of the de-residualized absolute wind,
                # pred vs target, per-path stats/mask under Option B. t^p gate +
                # linear warmup like normals.
                uv = list(ws_spec["uv"])
                x1_hat_ws = xts[primary] + (1.0 - t).view(-1, 1, 1, 1, 1) * preds[0].float()
                if sims_spec is not None and sims_spec["xt_source"] == "sims":
                    # dense sims target: score the speed against the sims field everywhere
                    # (sims_uv_ok asserted at setup)
                    tgt_uv, m_uv = r_sim[:, uv].float(), None
                else:
                    tgt_uv = targets[primary].float()[:, uv]
                    m_uv = None
                    if mask is not None:  # per-var mask -> BOTH components observed; 1-channel -> shared
                        m_uv = mask if mask.shape[1] == 1 else (mask[:, uv[0] : uv[0] + 1] & mask[:, uv[1] : uv[1] + 1])
                # Under mean_residual the de-residualization background is the
                # mean-corrected μ̃ (hrrr z-space), not the raw conditioner.
                ws_bg = mu_z if mu_z is not None else cond_streams[ws_spec["bg_stream"]].float()
                ws = derived_ws_loss(
                    x1_hat_ws[:, uv],
                    tgt_uv,
                    ws_bg[:, uv],
                    m_uv,
                    t,
                    ws_spec,
                )
                loss = loss + ws_spec["weight"] * min(1.0, (step + 1) / ws_spec["warmup"]) * ws
            loss.backward()
            if not regression and bool(cfg.trainer.get("fm_diagnostics", False)):
                _diag_every = max(1, int(cfg.trainer.get("fm_diagnostics_every", 1)))
                if (step + 1) % _diag_every == 0:
                    from vernier.fm_diagnostics import collect_fm_diagnostics, finish_fm_diagnostics

                    # Observe the tensors used by this forward after backward has
                    # freed activations. Detached sums/counts are pooled over ALL
                    # ranks; reporting never changes the objective or gradients.
                    _fm_diag = collect_fm_diagnostics(
                        _fm_endpoints,
                        uts,
                        dict(zip(_fm_endpoints, preds[: len(_fm_endpoints)], strict=True)),
                        masks,
                        cond_streams,
                        stream_vars,
                    )
                    extra_log.update(finish_fm_diagnostics(_fm_diag, distributed=distributed, report=is_main(rank)))
            if pixel_finetune is not None:
                pixel_finetune.before_clip(step)
            optim_log: dict[str, float] = {}  # Optimizer and optional training-health metrics.
            operational_due = operational is not None and (
                (step + 1) % operational.every == 0 or step == start_step or step + 1 == cfg.trainer.max_steps
            )
            if operational_due:
                from vernier.operational_metrics import sector_norms

                assert operational is not None
                optim_log.update(sector_norms(operational.groups))
            if mean_spec is not None and is_main(rank):
                # Per-head grad norms (post-backward, pre-clip), logged EVERY step —
                # the FM-vs-mean balance monitor. Head params are tiny, cost ~nil.
                for label, oi in (("fm_head", 0), ("mean_head", mean_spec["n_noise"])):
                    ps = list(raw_model.unpatchify_modules[oi].parameters())
                    ps += list(raw_model.final_modulations[oi].parameters())
                    sq = sum(float(p.grad.pow(2).sum()) for p in ps if p.grad is not None)
                    optim_log[f"optim/grad_norm/{label}"] = sq**0.5
            # Total (pre-clip) grad norm — clip_grad_norm_ computes it either way, and with
            # max_norm=inf it clips nothing, so one call serves both the clip and the monitor.
            # DDP has already all-reduced the grads at this point, so the norm is global.
            grad_head_norm = None
            if ph_spec is not None:
                # PRE-CLIP fine-output-head grad norm (post-DDP-allreduce), comparable
                # across runs on the `samples` axis (batch sizes differ substantially).
                _hpn = fine_head_params(raw_model)
                grad_head_norm = sum(float(p.grad.pow(2).sum()) for p in _hpn if p.grad is not None) ** 0.5
            _max_gn = float(cfg.trainer.grad_clip) if cfg.trainer.grad_clip > 0 else float("inf")
            _gparams = [p for p in raw_model.parameters() if p.grad is not None]
            _gnorm = torch.nn.utils.get_total_norm([p.grad for p in _gparams])
            grad_total_norm = float(_gnorm)
            if not math.isfinite(grad_total_norm) and _nonfinite_reports < 3 and is_main(rank):
                # Name the offenders BEFORE clipping (clipping by a NaN norm would NaN every grad): a
                # non-finite norm makes the spike guard skip the step silently.
                _nonfinite_reports += 1
                _bad = [
                    n
                    for n, p in raw_model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ]
                print(
                    f"[grad] step {step}: non-finite grad norm; {len(_bad)} param(s) with non-finite grads: {_bad[:12]}"
                )
            torch.nn.utils.clip_grads_with_norm_(_gparams, _max_gn, _gnorm)  # == clip_grad_norm_, same norm
            # SPIKE GUARD (trainer.grad_skip_factor, 0 = off): SKIP the optimizer step when
            # the global grad norm exceeds k x its running EMA. Clipping alone rescales but
            # still steps in the anomalous direction AND poisons Adam's second moments —
            # the measured 240px runaway (hub240 steps 1358-1580) fit through exactly one
            # accepted ~30x kick. The norm is post-allreduce, so every rank skips together.
            # The EMA warms up for 20 steps (zero-init heads make early norms atypical)
            # and is NOT updated on skipped steps, so a sustained excursion cannot drag
            # the baseline up after itself.
            _gsf = float(cfg.trainer.get("grad_skip_factor", 0.0) or 0.0)
            _skip = False
            # A run whose grads stay non-finite trains nothing while the guard skips every step: abort
            # (the norm is post-allreduce, so every rank raises on the same step).
            _nonfinite_run = 0 if math.isfinite(grad_total_norm) else _nonfinite_run + 1
            _max_nf = int(cfg.trainer.get("max_nonfinite_steps", 50) or 0)
            if _max_nf > 0 and _nonfinite_run >= _max_nf:
                raise RuntimeError(
                    f"[grad] {_nonfinite_run} consecutive steps with a non-finite grad norm (step {step}); "
                    "aborting (trainer.max_nonfinite_steps)"
                )
            if not math.isfinite(grad_total_norm):
                # A non-finite norm is the MOST anomalous kick of all — and by now
                # clip_grad_norm_ (grad_clip > 0) has multiplied EVERY grad by a
                # non-finite coefficient, so stepping would NaN the weights and Adam
                # moments in one accepted step. Always skip (even with the spike guard
                # off); the EMA baseline never sees it.
                _skip, skipped_steps = True, skipped_steps + 1
            elif _gsf > 0.0:
                if grad_norm_ema is not None and step > 20 and grad_total_norm > _gsf * grad_norm_ema:
                    _skip, skipped_steps = True, skipped_steps + 1
                else:
                    grad_norm_ema = (
                        grad_total_norm if grad_norm_ema is None else 0.98 * grad_norm_ema + 0.02 * grad_total_norm
                    )
            if operational is not None:
                operational.observe_update(grad_total_norm, _max_gn, _skip)
                if operational_due:
                    optim_log.update(operational.flush())
            if _skip:
                optim.zero_grad(set_to_none=True)
            else:
                optim.step()
            ema.update(raw_model)
            _bn_sync(_skip)
            if step < _repro_n:
                _rt = {f"in/{k}": v for k, v in cond_streams.items()}
                _rt.update({f"tgt/{k}": v for k, v in uts.items()})
                _rt.update({f"mask/{k}": v for k, v in masks.items()})
                _nt = uts[primary].ndim
                _rt.update({f"out/{i}": (p, 1 if p.ndim == _nt + 1 else 0) for i, p in enumerate(preds)})
                _rec = _repro_record(step, train_idx, _rt, loss, grad_total_norm, raw_model, distributed)
                if _rec is not None:
                    with open(out_dir / "repro_dump.jsonl", "a") as _fh:
                        _fh.write(json.dumps(_rec) + "\n")
            if baseline_net is not None and step % mean_spec["refresh_every"] == 0:
                baseline_net.load_state_dict(ema.shadow, strict=False)

            step += 1
            # DDP requires equal per-rank batches for gradient sync, so the global count
            # is the local batch x world_size — no collective needed.
            samples_seen += int(targets[primary].shape[0]) * world_size
            # Per-rank RNG sidecar at every checkpoint boundary (ALL ranks, since
            # only rank 0 writes the model checkpoint). The step condition is
            # identical on every rank, so the sidecars stay in lockstep with the
            # checkpoint they correspond to.
            # Permanent checkpoint at the trainer's own cadence AND — when validation
            # runs in a SEPARATE job (val.inline=false) — at every scheduled val step,
            # so the external validator can follow the inline val_schedule exactly
            # (it validates permanent checkpoints; a scheduled step with no checkpoint
            # is a val pass that can never happen). No extra writes when the two
            # cadences already coincide.
            save_perm = step % cfg.trainer.save_every == 0 or (not inline_val and val_due(step, cfg))
            save_eph = (not save_perm) and ephemeral_every > 0 and step % ephemeral_every == 0
            if save_perm or save_eph:
                save_rng_state(rng_state_path, data_index)
            # train/stations/{unique,hours} DDP reduction — a COLLECTIVE, so every rank
            # must call it (only rank 0 logs, below); cheap (n_kept bools + one scalar),
            # done every step since this trainer already logs every step ("at emission").
            # unique = union of ranks' cumulative bitmaps (MAX); hours = SUM of ranks'
            # cumulative counters. Single-process (no dist) -> this rank's values as-is.
            _stn_seen_glob, _stn_hours_glob = _train_stn_seen, _train_stn_hours
            # RESIDUAL MOMENTS (FGN physics-mean runs, every log step): unbiased per-pixel m^2 and
            # sigma^2 of the member residuals around the mean, binned by distance to the nearest
            # station — summed on every rank, all-reduced, logged by rank 0 (train/resid/*).
            _resid_mom = None
            if (
                step % log_every == 0
                and ph_out is not None
                and ph_out["delta_z"].ndim == 6
                and ph_out["delta_z"].shape[0] >= 2
                and masks.get(primary) is not None
            ):
                from vernier.phys_head import residual_moment_sums

                _resid_mom = residual_moment_sums(
                    ph_out["delta_z"].detach().float(), masks[primary], float(ph_spec["res_m"])
                )
                if dist.is_initialized():
                    dist.all_reduce(_resid_mom, op=dist.ReduceOp.SUM)
            if _train_subset is not None and dist.is_initialized():
                _stn_seen_glob = _train_stn_seen.to(torch.uint8)  # dtype cast already copies
                dist.all_reduce(_stn_seen_glob, op=dist.ReduceOp.MAX)
                _stn_hours_glob = _train_stn_hours.clone()
                dist.all_reduce(_stn_hours_glob, op=dist.ReduceOp.SUM)
            # Logged loss = the GLOBAL objective (mean of rank losses, what DDP optimizes): with the
            # global-count normalization a single rank's loss is W x its share, not a per-rank mean.
            # Logged losses are the mean over ranks (the step's global loss, and its components), in one
            # all_reduce. Raw, unweighted data losses per fine stream: keep the historical single-stream
            # regression suppression, but expose both wind and temperature terms for multi_xt.
            _log_terms: dict[str, Any] = {"loss": loss}
            if not (regression and len(losses) == 1):
                _log_terms.update({f"stream/{k}": v for k, v in losses.items()})
            _log_terms.update(
                {
                    "stream/normals": normals,  # weighted consistency term
                    "phys": phys,  # raw (unweighted) phys term
                    "ws": ws,  # raw (unweighted) derived-ws term, (m/s)²
                    "div": div,
                    "recon_l1": recon_l1,
                }
            )
            # Fixed key order on every rank; a term absent on a rank (None) contributes 0 with count 0, so the
            # collective never depends on which optional terms each rank produced.
            _log_keys = list(_log_terms)
            _log_vec = torch.zeros(2, len(_log_keys), device=device, dtype=torch.float64)
            for _j, _k in enumerate(_log_keys):
                if _log_terms[_k] is not None:
                    _log_vec[0, _j] = torch.as_tensor(_log_terms[_k], device=device).detach().double().reshape(())
                    _log_vec[1, _j] = 1.0
            if distributed:
                dist.all_reduce(_log_vec)
            if is_main(rank):
                _lv_sum, _lv_cnt = _log_vec.cpu().tolist()
                _logv = {k: s / c for k, s, c in zip(_log_keys, _lv_sum, _lv_cnt, strict=True) if c > 0}
                lv = _logv["loss"]
                per_stream = {k.removeprefix("stream/"): v for k, v in _logv.items() if k.startswith("stream/")}
                pv = _logv.get("phys")
                wsv = _logv.get("ws")
                dv = _logv.get("div")
                rl1v = _logv.get("recon_l1")
                mem = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
                # Per-sample station count: number of distinct grid cells that
                # received any observation (NearestGridCellOperator -> one
                # station per cell, so this is the # of stations in-window with
                # data). Skip silently for the dummy/no-mask path.
                n_mean: float | None = None
                n_std: float | None = None
                if mask is not None:
                    per_sample_n = mask.any(dim=(1, 2)).flatten(1).sum(dim=-1).float()
                    n_mean = float(per_sample_n.mean())
                    n_std = float(per_sample_n.std(unbiased=False))
                pbar.update(1)
                postfix = {"loss": f"{lv:.4f}", "lr": f"{lr:.2e}", "mem": f"{mem:.0f}MB"}
                if n_mean is not None:
                    postfix["n"] = f"{n_mean:.1f}±{n_std:.1f}"
                pbar.set_postfix(postfix)
                if text_log and step % log_every == 0:
                    extra = f" n_stn={n_mean:.2f}±{n_std:.2f}" if n_mean is not None else ""
                    tqdm.write(
                        f"[step {step}/{max_steps}] loss={lv:.4f} lr={lr:.2e} mem={mem:.0f}MB{extra} "
                        f"data_wait={data_wait_s:.2f}s (max over ranks {data_wait_max_s:.2f}s)"
                    )
                if wandb_run is not None:
                    payload: dict[str, Any] = {
                        "train/loss": lv,
                        "train/lr": lr,
                        "train/grad_total_norm": grad_total_norm,
                        "time/data_wait_s": data_wait_s,
                        "time/data_wait_max_s": data_wait_max_s,  # slowest rank's loader = what gates the step
                        "time/data_wait_mean_s": data_wait_mean_s,
                    }
                    if step_wall_s is not None:
                        payload["time/step_wall_s"] = step_wall_s
                        payload["time/data_wait_frac"] = data_wait_max_s / max(step_wall_s, 1e-9)
                    if grad_head_norm is not None:
                        payload["train/grad_head_norm"] = grad_head_norm
                    if float(cfg.trainer.get("grad_skip_factor", 0.0) or 0.0) > 0.0:
                        payload["train/skipped_steps_total"] = skipped_steps
                    # --- warn/ namespace: slow-degradation counters and residual trends
                    # (TOP-LEVEL, not train/-prefixed — definitions in wiki/metrics.md) ---
                    if (fmf := batch.get("fc_missing_frac")) is not None:
                        warn_totals["fc_missing"] += float((fmf > 0).sum())
                        payload["warn/fc_missing_frac"] = float(fmf.float().mean())
                        payload["warn/fc_missing_total"] = warn_totals["fc_missing"]
                    _ph_diag = ph_out["diag"] if ph_out is not None else (pm_fm["diag"] if pm_fm is not None else None)
                    if _ph_diag is not None:
                        _mrc = _ph_diag.get("mom_rel_change")
                        if _mrc is not None and float(_mrc) > 0.6:
                            warn_totals["mom_excursions"] += 1
                        payload["warn/mom_excursions_total"] = warn_totals["mom_excursions"]
                    if _train_subset is not None:
                        payload["train/stations/unique"] = int(_stn_seen_glob.count_nonzero())
                        payload["train/stations/hours"] = int(_stn_hours_glob)
                    payload.update({f"train/loss/{k}": v for k, v in per_stream.items()})
                    payload.update({f"train/{k}": v for k, v in extra_log.items()})
                    payload.update(optim_log)  # Per-head gradients and optional training health.
                    # TOP-LEVEL (unprefixed) so W&B offers it as a custom x-axis for any
                    # panel: comparing runs at different batch sizes on `step` compares
                    # different amounts of data, on `samples` it compares like with like.
                    payload["samples"] = samples_seen
                    if pv is not None:
                        payload["train/phys_loss"] = pv
                    if wsv is not None:
                        payload["train/ws_loss"] = wsv
                    if dv is not None:
                        payload["train/div_loss"] = dv
                    if rl1v is not None:
                        payload["train/recon_l1_loss"] = rl1v
                    if n_mean is not None and n_std is not None:
                        payload["train/n_stations_mean"] = n_mean
                        payload["train/n_stations_std"] = n_std
                    if _resid_mom is not None:
                        from vernier.phys_head import residual_moment_log

                        _rv = list((stream_vars.get(primary) or [])[: int(_resid_mom.shape[0])])
                        payload.update(residual_moment_log(_resid_mom, _rv))
                    if (
                        ph_out is not None
                        and ph_out.get("u_final") is not None  # wind structure telemetry (none in the no-wind layout)
                        and step % log_every == 0
                        and masks.get(primary) is not None
                        and ph_spec.get("struct_bands")
                    ):
                        # train/struct/<var>/{amp_ratio,corr} — the val headline structure
                        # scalars on the CURRENT training batch (sampled each logging step).
                        from vernier.metrics import finalize_structure_metrics, station_structure_sums

                        with torch.no_grad():
                            _uf, _vf = ph_out["u_final"]
                            _ub, _vb = ph_out["u_bg"]
                            # The head decodes the WIND pair only; 4-var recipes (either
                            # channel order) carry extra target/mask channels — take the wind
                            # ones by the spec's uv_idx. Wind-only: no-ops.
                            _uv = list(ph_spec.get("uv_idx", (0, 1)))
                            _ut, _um = uts[primary].float(), masks[primary]
                            if _ut.shape[1] != len(_uv):
                                _ut = _ut[:, _uv]
                                if _um.shape[1] == uts[primary].shape[1]:
                                    _um = _um[:, _uv]
                            _obs_one = ph_spec["head"].decode(_ut) + torch.stack([_ub, _vb], dim=1).float()
                            _sm_one = _um.expand_as(_obs_one)
                            # FGN treats K as extra samples here so diagnostics cover
                            # every member with the shared observations and station mask.
                            _gen, _obs, _sm = _structure_member_batch(_uf, _vf, _obs_one, _sm_one)
                            _gen, _obs, _sm = _gen.float().cpu(), _obs.cpu(), _sm.cpu()
                        _ss = station_structure_sums(
                            _obs,
                            _sm,
                            [[0], [1]],
                            ["u10", "v10"],
                            res_m=float(ph_spec["res_m"]),
                            bands=ph_spec["struct_bands"],
                            gen=_gen,
                        )
                        if _ss:
                            # same means → n_pairs → finalize recipe as phys_sample_struct_payload
                            _sp = {k: (num / cnt if cnt else float("nan")) for k, (num, cnt) in _ss.items()}
                            for k, (_num, cnt) in _ss.items():
                                if "/s_obs@" in k:
                                    _sp[k.replace("/s_obs@", "/n_pairs@")] = float(cnt)
                            finalize_structure_metrics(_sp)
                            for vn in ("u10", "v10"):
                                for st in ("amp_ratio", "corr"):
                                    if (val := _sp.get(f"val/struct/{vn}/{st}")) is not None:
                                        payload[f"train/struct/{vn}/{st}"] = float(val)
                    if geo_logger is not None and step % _cov_log_every == 0:
                        _cov = geo_logger.render(step)
                        if _cov is not None:
                            import matplotlib.pyplot as _plt
                            import wandb as _wb

                            payload["train/coverage"] = _wb.Image(_cov)
                            _plt.close(_cov)
                    wandb_run.log(payload, step=step)
                if stats_fp is not None:
                    rec: dict[str, float | int] = {
                        "step": step,
                        "samples": samples_seen,
                        "loss": lv,
                        "lr": lr,
                        "grad_total_norm": grad_total_norm,
                    }
                    rec.update({f"loss_{k}": v for k, v in per_stream.items()})
                    rec.update({k.replace("/", "_"): v for k, v in extra_log.items()})
                    rec.update({k.replace("/", "_"): v for k, v in optim_log.items()})
                    if pv is not None:
                        rec["phys_loss"] = pv
                    if wsv is not None:
                        rec["ws_loss"] = wsv
                    if dv is not None:
                        rec["div_loss"] = dv
                    if rl1v is not None:
                        rec["recon_l1_loss"] = rl1v
                    if n_mean is not None and n_std is not None:
                        rec["n_stations_mean"] = n_mean
                        rec["n_stations_std"] = n_std
                    stats_fp.write(json.dumps(rec) + "\n")
                    stats_fp.flush()
                _update_beaker_metadata(step, max_steps, wandb_url=wandb_run.url if wandb_run else None)
                if save_perm:
                    save_ckpt(
                        out_dir / f"ckpt_{step:07d}.pt",
                        raw_model,
                        ema,
                        optim,
                        step,
                        OmegaConf.to_container(cfg, resolve=True),
                        best_score=best_score,
                        best_metric=best_metric,
                        samples_seen=samples_seen,
                        train_state=_train_state(),
                    )
                elif save_eph:
                    # Frequent rotating checkpoint (overwrites ephemeral.pt) so a
                    # preemption/OOM restart loses at most ~ephemeral_every steps.
                    # latest.pt then points here until the next permanent save.
                    save_ckpt(
                        out_dir / "ephemeral.pt",
                        raw_model,
                        ema,
                        optim,
                        step,
                        OmegaConf.to_container(cfg, resolve=True),
                        best_score=best_score,
                        best_metric=best_metric,
                        samples_seen=samples_seen,
                        train_state=_train_state(),
                    )

            # In-loop validation: FLOW-LOSS ONLY (the cheap, live-weights training-
            # objective tracker). Sampled metrics + sample-image viz + best.pt run in
            # the standalone validator (vernier.validate) so the heavy NFE sampling no
            # longer blocks training. The step condition is identical on every rank.
            # With ``val.multi_rank`` every rank evaluates its own shard and the
            # results are all-gathered + combined; otherwise rank-0 does it all while
            # the others wait at the barrier so DDP stays in lockstep.
            if val_due(step, cfg):
                if eval_loader is not None:  # rank-0 (single) or all ranks (multi_rank)
                    # FIXED, index-addressed val set (real path): each eval pass
                    # iterates the loader's rank-shard to EXHAUSTION and seeds noise
                    # per global sample index, so val is identical regardless of
                    # batch_size/world_size/num_workers. The dummy/smoke path has no
                    # `idx`, so cap it with the legacy batch counts (split per rank).
                    val_seed = int(val_cfg.get("seed", 1234))
                    fixed = real  # real-data path uses the fixed val set
                    flow_cap = None
                    if not fixed:
                        vb = int(cfg.trainer.get("val_batches", 8))
                        flow_cap = _split_batches(vb, rank, world_size) if distribute_val else vb
                    flow: dict[str, float] = {}
                    flow_n = 0.0
                    flow_stats: dict[str, tuple[float, float]] = {}
                    if flow_cap is None or flow_cap > 0:
                        fl, flow_n, flow_stats = eval_flow_loss(
                            raw_model,
                            eval_loader,
                            matcher,
                            device,
                            val_seed=val_seed,
                            max_batches=flow_cap,
                            loss_mult=loss_mult,
                            chan_w=chan_w,
                            regression=regression,
                            mean_spec=mean_spec,
                            mu_spec=mu_spec,
                            prior_spec=prior_spec,
                            ph_spec=ph_spec,
                        )
                        flow["train/flow_loss"] = fl
                    # Combine shards — pooled Σnum/Σcount (rank-invariant) flow loss. A
                    # collective over ALL ranks when distributing, so it runs here.
                    payload = _combine_val_metrics(
                        flow, flow_n, {}, 0, distribute_val, flow_stats=flow_stats, cond_tag=hrrr_cond_tag(cfg)
                    )
                    # Inline FULL sampled validation (single-job runs): reuse the
                    # standalone validator's pass and merge into the same payload so
                    # val/mse|mae|skill|crps + sample images land on the training run.
                    smp_figs: list[tuple[str, Any]] = []
                    if inline_val:
                        from vernier.validate import _close_mpl_figs, _sample_validation, _wandb_media_payload

                        smp_payload, smp_figs = _sample_validation(
                            raw_model,
                            eval_loader,
                            ema,
                            cfg,
                            device,
                            rank=rank,
                            world_size=world_size,
                            distribute_val=distribute_val,
                            lpips_fn=inline_lpips_fn,
                            val_var_names=val_var_names,
                            normals_spec=normals_spec,
                            sims_spec=sims_spec,
                            wandb_run=wandb_run,
                            mean_spec=mean_spec,
                            mu_spec=mu_spec,
                            prior_spec=prior_spec,
                            ph_spec=ph_spec,
                            loss_mult=loss_mult,
                            chan_w=chan_w,
                        )
                        payload.update(smp_payload)
                        # Use the same component-mean criterion as the standalone validator.
                        _score = selection.improved_score(smp_payload, best_score)
                        if is_main(rank) and _score is not None:
                            best_score = _score
                            save_ckpt(
                                out_dir / "best.pt",
                                raw_model,
                                ema,
                                optim,
                                step,
                                OmegaConf.to_container(cfg, resolve=True),
                                best_score=best_score,
                                best_metric=best_metric,
                                update_latest=False,
                                samples_seen=samples_seen,
                                train_state=_train_state(),
                            )
                        model.train()  # sampling switched to eval / EMA weights
                    if is_main(rank):
                        # /dev/shm gauge (node-wide; single-node runs, so rank-0's view
                        # is the node's): post-val residual should be ~flat across
                        # passes — monotonic growth = leaked collate segments.
                        with contextlib.suppress(OSError):
                            payload["val/shm_used_gib"] = shutil.disk_usage("/dev/shm").used / 1024**3
                        tqdm.write(f"[val step {step}] " + " ".join(f"{k}={v:.4f}" for k, v in payload.items()))
                        if wandb_run is not None:
                            log_payload: dict[str, Any] = dict(payload)
                            log_payload["samples"] = samples_seen  # same x-axis as train/*
                            # Geographic sampling-coverage figure for the FIXED val set
                            # (rank-0). The val set is static, so this is the same figure
                            # every pass. Sample-image viz + sampled metrics now live in
                            # the standalone validator (vernier.validate).
                            for _cov_key, _cov_logger in (
                                ("val/coverage", geo_val_logger),
                                ("test/coverage", geo_test_logger),
                            ):
                                if _cov_logger is None:
                                    continue
                                _vcov = _cov_logger.render(step)
                                if _vcov is not None:
                                    import matplotlib.pyplot as plt
                                    import wandb

                                    log_payload[_cov_key] = wandb.Image(_vcov)
                                    plt.close(_vcov)
                            if smp_figs:
                                # FGN repeats each sample key K times. Preserve those
                                # repeats as a W&B media list instead of letting a dict
                                # comprehension retain only member K/K.
                                log_payload.update(_wandb_media_payload(smp_figs))
                            wandb_run.log(validation_log_payload(cfg, log_payload), step=step)
                            if smp_figs:
                                _close_mpl_figs(smp_figs)  # skips the samples_meta table / plotly figures
                        if stats_fp is not None:
                            rec = {
                                "step": step,
                                "samples": samples_seen,
                                **{k.replace("/", "_"): v for k, v in payload.items()},
                            }
                            stats_fp.write(json.dumps(rec) + "\n")
                            stats_fp.flush()
                if distributed:
                    dist.barrier()

            # Graceful stop on preemption / interrupt (SIGTERM/SIGINT). In DDP every
            # rank MUST make the same decision at the same step or the next collective
            # deadlocks, so we all-reduce the flag (MAX) — steps are already lockstep.
            # Rank 0's ephemeral checkpoint lets the relaunched job resume from here.
            if distributed:
                flag = torch.tensor([1 if _should_stop else 0], device=device, dtype=torch.int)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop = bool(flag.item())
            else:
                stop = _should_stop
            # trainer.stop_at_step: a deterministic stand-in for a preemption at an exact step (the same
            # checkpoint-and-exit path), for resume tests. `step` is identical on every rank.
            stop = stop or (_stop_at > 0 and step == _stop_at)
            if stop:
                save_rng_state(rng_state_path, data_index)  # all ranks save their own
                if is_main(rank):
                    save_ckpt(
                        out_dir / "ephemeral.pt",
                        raw_model,
                        ema,
                        optim,
                        step,
                        OmegaConf.to_container(cfg, resolve=True),
                        best_score=best_score,
                        best_metric=best_metric,
                        samples_seen=samples_seen,
                        train_state=_train_state(),
                    )
                    print(f"[signal] checkpointed at step {step}; exiting for resume")
                if distributed:
                    dist.barrier()
                done = True
                break

            if step >= max_steps:
                done = True
                break
        epoch += 1

    pbar.close()
    completed = step >= max_steps
    if is_main(rank):
        if completed:  # only write final.pt on natural completion, not on preemption
            save_ckpt(
                out_dir / "final.pt",
                raw_model,
                ema,
                optim,
                step,
                OmegaConf.to_container(cfg, resolve=True),
                best_score=best_score,
                best_metric=best_metric,
                samples_seen=samples_seen,
                train_state=_train_state(),
            )
    if is_main(rank):
        if stats_fp is not None:
            stats_fp.close()
        if wandb_run is not None:
            wandb_run.finish()
    ddp_cleanup(distributed)
    # HARD EXIT (2026-08-27). Observed on the completed campaign runs: 7 of 8 ranks
    # exited cleanly after final.pt + wandb finish, ONE rank hung in interpreter-exit
    # teardown — torchrun waits on the straggler, the container's PID 1 waits on
    # torchrun, and Beaker held the finished job's 8 GPUs for 20+ hours. Everything
    # durable is already flushed by this point (checkpoints saved, stats file closed,
    # wandb finished, process group destroyed), so interpreter teardown has nothing
    # left to do that we trust it to finish — flush and exit unconditionally.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
