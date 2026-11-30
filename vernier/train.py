"""Trainer for the Vernier models: plain PyTorch with DDP, one process per GPU under ``torchrun``.

Hydra composes the run from ``configs/<name>.yaml``. The config sets the objective: regression (Vernier-Det), an
ensemble trained with fair CRPS (Vernier-Prob), or flow matching (the CorrDiff baseline). The physics prior is built
in :mod:`vernier.prior_spec`, the validation metrics are in :mod:`vernier.eval_metrics` and the validation figures in
:mod:`vernier.val_viz`.

    # Smoke (CPU or 1 GPU, no wandb; each run gets a fresh timestamped dir so
    # there's nothing to resume):
    python -m vernier.train vernier_det trainer.max_steps=20 trainer.compile=false logger.mode=disabled

    # Multi-GPU, single node:
    torchrun --standalone --nproc_per_node=8 -m vernier.train \
        vernier_det run_name=my_det logger.mode=wandb

The first positional argument is the experiment / master-config name
(matches a YAML at ``configs/<name>.yaml``). Everything after is forwarded
as a Hydra override (``key=value``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import signal
import sys
import time
import warnings
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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
    run_or_exit,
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
from vernier.eval_metrics import (
    _PHYS_UNITS,
    _accum_station_exposure,
    _combine_val_metrics,
    _crop_offset,
    _flow_loss_from_stats,
    _indexed_fgn_latents,
    _indexed_noise,
    _indexed_time,
    _split_batches,
    drain_loader_iter,
)
from vernier.fgn_mode import (
    ensemble_enabled,
    evaluation_dropout_context,
    model_noise_enabled,
    noise_enabled,
    training_dropout_context,
)
from vernier.forecast_window import apply_frame_embedder, apply_rope_anchor
from vernier.metrics import (
    masked_fair_crps_sums,
    masked_fair_energy_score_sums,
    masked_loss_sums,
    masked_mae,
    masked_mse,
    masked_mse_channel_sums,
)
from vernier.phys_head import (
    apply_phys_head,
    build_phys_head_spec,
    fine_head_params,
    hrrr_cond_tag,
    phys_head_fm_losses,
    phys_head_log,
    phys_head_losses,
    phys_mean_cond,
    predict_phys_head,
    primary_scales,
)
from vernier.prior_spec import (
    _derived_background,
    build_prior_spec,
    compute_prior_shift,
    prior_extra_dataset_keys,
    prior_extra_meta_keys,
)
from vernier.sample import (
    forward_noised,
    regression_inputs,
)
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
# Graceful preemption — job schedulers send SIGTERM (then SIGKILL after a short
# grace period) before reclaiming a preemptible node. We flip a flag and let the loop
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


def _apply_unet_size(cfg: DictConfig) -> None:
    """``model/size=unet``: swap the composed MSEncoder model node to the SongUNetFM
    adapter, REUSING the composed ``inputs`` (streams/sizes/resolutions) and
    ``adaln_embedder`` — the master config keeps driving sources and targets. The
    preset's ``unet:`` block (configs/model/size/unet.yaml) supplies the UNet
    hyperparameters; MSEncoder-only keys (nodes, streams, outputs, PE/attention knobs)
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
    """``model/size=convcnp``: swap the composed MSEncoder node to the ConvCNPPatch interface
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
                raise ValueError("token_streams_off needs the MSEncoder node graph (not the UNet adapter)")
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
    _apply_token_streams_off(cfg)
    _apply_dataset_children_off(cfg)
    _apply_unet_size(cfg)
    _apply_convcnp_size(cfg)
    apply_frame_embedder(cfg)
    apply_rope_anchor(cfg)  # forecast_corrector.rope_anchor=ref → model.rope_temporal_anchor = ref_frame
    # phys_head: validate the composed recipe and expand phys_head.solver into the
    # prior.momentum_* knobs. AFTER the unet swap, so the 2pass MSEncoder-only check sees
    # the real body. `overrides` is forwarded so a deliberate CLI prior.momentum_* is
    # rejected rather than silently replaced. Idempotent (the validator reloads cfg.yaml).
    apply_phys_head(cfg, overrides)
    if OmegaConf.select(cfg, "flex_joint.enabled", default=False):
        raise ValueError("FlexJoint is not supported; use ordinary FGNMSEncoder (FGN, WN3 or UCast)")
    if (
        OmegaConf.select(cfg, "phys_head.mean_source", default="physics") != "physics"
        or OmegaConf.select(cfg, "phys_head.mean_trainable", default=False)
        or float(OmegaConf.select(cfg, "fgn.resid_corr_weight", default=0) or 0) != 0
    ):
        raise ValueError("Checkpoint means and residual-correlation regularization are not supported")
    _validate_fgn(cfg)
    return cfg


# Top-level ``fgn`` keys. Anything else raises, so a key this package does not have is not ignored.
_FGN_KEYS = frozenset(
    {
        "enabled", "noise_enabled", "forecast_oneshot", "mode", "surface_source", "rank", "dropout",
        "num_train_ensemble_members", "station_loss", "crps_mode", "derived_wind", "joint_wind",
        "speed_dir_proper", "polar", "twcrps", "energy_normalization", "divcurl", "resid_corr_weight",
    }
)  # fmt: skip


def _validate_fgn(cfg: DictConfig) -> None:
    """Validate the deliberately narrow, DiT-only FGN training recipe."""
    from vernier.models.member_dropout import DropoutConfig

    validate_wind_crps_config(cfg)

    fgn = cfg.get("fgn")
    if not fgn or not bool(fgn.get("enabled", False)):
        return
    if unknown := sorted(set(fgn) - _FGN_KEYS):
        raise ValueError(f"fgn: unknown option(s) {unknown} (known: {sorted(_FGN_KEYS)})")
    target = str(OmegaConf.select(cfg, "model._target_", default=""))
    if not target.endswith("FGNMSEncoder"):
        raise ValueError("fgn.enabled requires model._target_=vernier.models.fgn.FGNMSEncoder; UNet is not supported")
    if str(cfg.get("objective", "")) != "regression" or not cfg.get("phys_head"):
        raise ValueError("FGN currently requires objective=regression with the physics_mean head")
    inject_noise = noise_enabled(fgn)
    dropout = DropoutConfig.parse(fgn.get("dropout"))
    if not inject_noise and (dropout.p == 0 or dropout.train == "off"):
        raise ValueError("Probabilistic FGN needs noise_enabled=true or active training dropout")
    if dropout.p > 0 and float(OmegaConf.select(cfg, "model.attn_drop", default=0)) > 0:
        raise ValueError("Member dropout requires model.attn_drop=0 so all masks follow its policy")
    if inject_noise and int(fgn.get("rank", 0)) < 1:
        raise ValueError("fgn.rank must be positive")
    if int(fgn.get("num_train_ensemble_members", 0)) < 2:
        raise ValueError("fgn.num_train_ensemble_members must be >= 2 for fair ensemble scores")
    if str(fgn.get("station_loss", "fair_crps")) not in ("fair_crps", "fair_energy"):
        raise ValueError("fgn.station_loss must be either 'fair_crps' or 'fair_energy'")
    if str(fgn.get("energy_normalization", "sqrt_count")) not in ("sqrt_count", "none", "count"):
        raise ValueError("fgn.energy_normalization must be 'sqrt_count', 'none' or 'count'")
    divcurl = str(fgn.get("divcurl", "member"))
    if divcurl not in ("member", "mean"):
        raise ValueError("fgn.divcurl must be either 'member' or 'mean'")
    if not inject_noise:
        return  # No noise-specific modules or requirements in this architecture.
    mode, surface_source = str(fgn.get("mode", "spatial")), fgn.get("surface_source")
    if (mode, surface_source) not in (("spatial", "hrrr"), ("fgn", None)):
        raise ValueError(
            "fgn supports mode=spatial with surface_source=hrrr (weather-conditioned noise) or mode=fgn "
            f"with surface_source=null (global noise), got mode={mode!r}, surface_source={surface_source!r}"
        )


def resolve_regression_loss(cfg) -> str:
    """``regression_loss`` as ``l1`` or ``l2`` (aliases ``mae``/``mse``). Anything else raises: a typo
    used to fall through to L2 silently."""
    raw = cfg.get("regression_loss", "l1")
    kind = {"mse": "l2", "mae": "l1"}.get(str(raw).lower(), str(raw).lower())
    if kind not in ("l1", "l2"):
        raise ValueError(f"regression_loss must be l1 or l2 (aliases mae / mse), got {raw!r}")
    return kind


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


_USAGE = (
    "Usage: python -m vernier.train <config> --data DIR --out DIR [--wandb-project NAME] [key=value ...]\n"
    "  <config>           a config name under configs/ (e.g. `vernier_det`, `vernier_prob_weather`)\n"
    "  --data DIR         the training data, vernier-training_v1.1.zarr   (or the VERNIER_RELEASE variable)\n"
    "  --out DIR          where run folders are written                 (or the VERNIER_RUNS variable)\n"
    "  --wandb-project N  also log to Weights & Biases, after `wandb login` or with WANDB_API_KEY set\n"
    "  key=value          any config value, e.g. run_name=my_det batch_size=64\n"
    "The variables can be put in a .env file in the working directory (see .env.example).\n"
    "Example:\n"
    "  torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det \\\n"
    "      --data /data/vernier-training_v1.1.zarr --out /scratch/runs run_name=my_det"
)

# Command-line flags and the config overrides they stand for.
_PATH_FLAGS = {"--data": ("release.path",), "--out": ("log_dir",)}
_WANDB_FLAG = "--wandb-project"


def _quoted(value: str) -> str:
    """A value as a quoted Hydra override string, so a path with spaces, commas or ``=`` is taken whole."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def flag_overrides(argv: list[str], flags: tuple[str, ...], usage: str) -> list[str]:
    """Turn ``--data DIR`` / ``--out DIR`` / ``--wandb-project NAME`` (also ``--flag=value``) into config overrides
    and pass ``key=value`` tokens through. The flag overrides come first, so a later ``key=value`` wins."""
    from_flags: list[str] = []
    rest: list[str] = []
    it = iter(argv)
    for token in it:
        if not token.startswith("--"):
            rest.append(token)
            continue
        if token in ("--help", "-h"):
            raise SystemExit(usage)
        name, eq, value = token.partition("=")
        if name not in flags:
            raise SystemExit(f"unknown option {name}\n{usage}")
        if not eq:
            value = next(it, "")
        if not value or value.startswith("--"):
            raise SystemExit(f"{name} needs a value\n{usage}")
        if name == _WANDB_FLAG:
            from_flags += ["logger.mode=wandb", f"logger.project={_quoted(value)}"]
        else:
            from_flags += [f"{key}={_quoted(value)}" for key in _PATH_FLAGS[name]]
    return from_flags + rest


def _parse_argv(argv: list[str]) -> tuple[str, list[str]]:
    """Split argv into ``(config_name, overrides)``. The first positional argument is the config name (required);
    the flags become overrides (:func:`flag_overrides`) and every ``key=value`` token is a Hydra override."""
    if not argv or argv[0] in ("--help", "-h"):
        raise SystemExit(_USAGE)
    config_name = argv[0]
    if config_name.startswith("-") or "=" in config_name:
        raise SystemExit(f"vernier.train: the first argument must be a config name, got {config_name!r}.\n{_USAGE}")
    return config_name, flag_overrides(list(argv[1:]), (*_PATH_FLAGS, _WANDB_FLAG), _USAGE)


def check_run_paths(cfg: DictConfig) -> None:
    """Stop before anything is built when the data path or the output folder is missing. Neither has a default: a
    run must not write its checkpoints to wherever it happened to be started."""
    missing = []
    data = OmegaConf.select(cfg, "release.path")
    if not data:
        missing.append("the training data:  --data /path/to/vernier-training_v1.1.zarr   (or VERNIER_RELEASE)")
    if not cfg.get("log_dir") and not cfg.get("load_dir"):
        missing.append("the output folder:  --out /path/for/run/folders                (or VERNIER_RUNS)")
    if missing:
        raise SystemExit("vernier.train needs\n  " + "\n  ".join(missing) + f"\n\n{_USAGE}")
    if not Path(str(data)).is_dir():
        raise SystemExit(f"the training data folder does not exist: {data}\nSee docs/data.md for the download command.")


def check_wandb_login(cfg: DictConfig) -> None:
    """With W&B logging on, stop now when no login can be found, so that a job does not wait at a prompt."""
    logger = cfg.get("logger") or {}
    if str(logger.get("mode")) != "wandb" or str(logger.get("wandb_mode", "online")) != "online":
        return
    if os.environ.get("WANDB_API_KEY"):
        return
    import netrc
    from urllib.parse import urlparse

    host = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname or "api.wandb.ai"
    try:
        if netrc.netrc(os.environ.get("NETRC") or None).authenticators(host):
            return
    except (OSError, netrc.NetrcParseError):
        pass
    raise SystemExit(
        "Weights & Biases logging is on (--wandb-project or logger.mode=wandb) but no login was found.\n"
        "Run `wandb login` once on this machine, or set WANDB_API_KEY in the environment or in a .env file.\n"
        "Do not pass the key on the command line. Without --wandb-project, metrics go to the run folder only."
    )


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

    NB the metric is emitted as ``train/flow_loss``, NOT ``val/*``:
    it is the TRAINING objective — the masked velocity MSE against the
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
    drain_loader_iter(it)
    raw_model.train()
    stats = {k: (v[0], v[1]) for k, v in totals.items()}
    loss, count = _flow_loss_from_stats(stats)
    return loss, count, stats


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


def main() -> None:
    config_name, overrides = _parse_argv(sys.argv[1:])
    cfg = load_cfg(overrides, config_name=config_name)
    check_run_paths(cfg)
    check_wandb_login(cfg)
    run_or_exit(run, cfg)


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
        tags.append("stage2")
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
    return name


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
                "num_workers / val.num_workers / val.prefetch_factor, or give the "
                "job more shared memory (e.g. docker run --shm-size)."
            )
    except OSError:
        pass
    print(msg)


def _val_ensemble_size(cfg: DictConfig) -> int:
    """The validation ensemble size: ``val.crps_members`` when the pass draws CRPS members,
    else 1. Mirrors the in-loop ``do_crps`` gate (``validate_flow_loss``): ordinary regressors
    (``objective=regression``) have no ensemble — only FGN regression (``fgn.enabled`` and not
    ``fgn.deterministic``) draws members. Deterministic runs once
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


def run(cfg: DictConfig) -> None:
    refuse_split_mixed_temporal_region(resolve_regions(cfg))
    from vernier.metric_semantics import metric_semantics_config, stamp_metric_semantics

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

    # --- run dir (rank 0 resolves + broadcasts the path) ---
    # load_dir → resume into that exact directory (full state).
    # VERNIER_RUN_TS env var (set once per run, so a restarted job reuses it)
    # → deterministic timestamped dir.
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
    #: any eager region (graph break) inside the compiled DDP model — SyncBatchNorm, a
    # compiler.disable'd module — gave NaN gradients in all but the last block's parameters at init.
    raw_model = model
    _cond_up = str(cfg.get("cond_upsample_mode", cfg.get("residual_mode", "nearest")))
    if hasattr(raw_model, "cond_upsample_mode") and raw_model.cond_upsample_mode != _cond_up:
        if is_main(rank):
            print(f"[model] cond_upsample_mode {raw_model.cond_upsample_mode!r} -> {_cond_up!r}")
        raw_model.cond_upsample_mode = _cond_up
    if cfg.trainer.compile:
        model = torch.compile(model)
    if distributed:
        # broadcast_buffers=False: MSEncoder's buffers (ALiBi/RoPE bias) are identical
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
            )
        # Dataset children and metadata the prior needs beyond the model's own inputs.
        _extra_keys = prior_extra_dataset_keys(cfg)
        _extra_meta_keys = prior_extra_meta_keys(cfg)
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
        # The eval loader is the SAME fixed, index-addressed val set that the standalone
        # validator (vernier.validate) reads, so in-loop validation and a later rescore
        # report metrics on identical samples.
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

    # --- flow matcher (torchcfm) ---
    matcher = instantiate(cfg.fm)
    # Training objective: `fm` (generative flow matching) or `regression` (deterministic
    # baseline on the SAME model — zeros for the noise stream + constant t, masked point-
    # estimate loss on x1 directly). Default fm so existing runs are byte-identical.
    # `convcnp_nll` (model/size=convcnp) is validation-only here: the ConvCNP trains in its full-domain
    # episode trainer (vernier.convcnp.train), whose validation drives the ConvCNPPatch interface.
    if str(cfg.get("objective", "fm")) == "convcnp_nll":
        raise ValueError(
            "objective=convcnp_nll is validation-only in vernier.train; train with `-m vernier.convcnp.train`"
        )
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

    # --- validation ---
    val_cfg = cfg.get("val", {})
    val_var_names = list(val_cfg.get("var_names")) if val_cfg.get("var_names") else None
    # val.inline (default on): each validation pass also samples the model and logs the sampled metrics and
    # figures to this run. Off: the pass logs the training objective on the val set only, and the sampled
    # metrics come from running `python -m vernier.validate <run dir>` on the saved checkpoints.
    _inline_cfg = val_cfg.get("inline", None)
    inline_val = True if _inline_cfg is None else bool(_inline_cfg)
    if inline_val and eval_loader is not None:
        if is_main(rank):
            print(
                f"[val] inline full validation ON (logs sampled metrics + viz to the training run; nfe={val_cfg.get('nfe', 100)})"
            )

    # --- loss weighting (shared with the validator) ---
    # Stream keys scale that stream's whole loss term; variable keys (t2m, wind_speed, ...) become
    # per-channel multipliers in the masked loss numerator.
    lw, noise, stream_vars, loss_mult, chan_w = build_loss_weighting(cfg, raw_model, device, verbose=is_main(rank))
    prior_spec = build_prior_spec(cfg, raw_model, stream_vars, noise, device, verbose=is_main(rank))
    # --- deterministic wind physics head (cfg.phys_head) ---
    ph_spec = build_phys_head_spec(cfg, prior_spec, raw_model, verbose=is_main(rank))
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
    prior_as_mean = bool((cfg.get("prior", {}) or {}).get("as_mean", False))
    if prior_as_mean:
        # The prior is the target's baseline on the shifted channels.
        assert prior_spec is not None and prior_spec.get("as_mean")
        if cfg.get("target_mode") != "residual":
            raise ValueError("prior.as_mean needs target_mode=residual")
        if str(cfg.get("residual_unsup_fill", "zero")) != "zero":
            raise ValueError(
                "prior.as_mean requires residual_unsup_fill=zero: the shift re-centers STATION cells on the "
                "prior and relies on the off-station fill decoding to obs = prior; a non-zero fill would mix "
                "conventions (stations prior-centered, off-station interp-centered) and eval's blanket prior "
                "add-back would double-count off-station"
            )

    stats_fp = open(out_dir / "stats.jsonl", "a") if is_main(rank) else None
    best_score = best_score_resumed  # carried into checkpoints; best.pt now lives in vernier.validate
    ephemeral_every = int(cfg.trainer.get("ephemeral_save_every", 0))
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
            # Per-sample bookkeeping the loader emits; not model inputs.
            batch.pop("sample_centroid", None)
            batch.pop("crop_px", None)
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
            if step == 0 and is_main(rank):
                # One-time confirmation that the DATA side delivers every stream the
                # model expects, with the right shapes (e.g. hrrr_cond -> [B,5,1,9,9]).
                print(f"[data] first batch — target streams: { ({k: list(v.shape) for k, v in targets.items()}) }")
                print(
                    f"[data] first batch — conditioning streams: { ({k: list(v.shape) for k, v in cond_streams.items()}) }"
                )
                print(f"[data] first batch — metadata keys: {sorted(metadata)}")
            extra_log: dict[str, float] = {}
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
            # Const-scale guardrail: per-var σ of the z-scored
            # μ-residual at station cells should sit in ~[0.3, 3]; drift means the
            # const scales need re-deriving (derive_residual_scale), never a stats run.
            # Logged under the SAME key as the joint flavor (train/mean/sigma_r/*)
            # — one dashboard panel serves both μ sources.
            if regression:
                # Deterministic baseline: the PRIMARY xt carries the upsampled hrrr
                # background (regression_inputs — all-zero xt gradient-deadlocks the
                # adaLN-zero DiT), t is constant, and x1 is supervised DIRECTLY (uts
                # reused to hold the target, so the masked loss below is
                # loss(pred, x1)). No matcher / no noise / no sampling.
                t = torch.zeros(targets[primary].shape[0], device=device, dtype=targets[primary].dtype)
                xts = regression_inputs(cond_streams, targets, prior_spec.get("ref_frame") if prior_spec else None)
                uts = targets
            else:
                t, xts, uts = joint_flow(matcher, x0s, targets, t=t_idx)

            lr = lr_at(step, warmup, max_steps, peak_lr, start_step=schedule_start_step)
            for pg in optim.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            optim.zero_grad(set_to_none=True)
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
                )
                preds = list(ph_out.get("finals", {primary: ph_out["final_z"]}).values())
            elif amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    preds = forward_noised(model, xts, t, metadata, cond_streams)
            else:
                preds = forward_noised(model, xts, t, metadata, cond_streams)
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
                        background=(cond_streams.get(cfg.get("residual_bg_stream", "hrrr"))),
                        background_normalized=True,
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
                _fm_term, _fm_log = phys_head_fm_losses(ph_spec, pm_fm, preds[0], x0s[primary], xts[primary], t, step)
                if _fm_term is not None:
                    loss = loss + _fm_term
                extra_log.update(_fm_log)
            if ph_out is not None:
                # AFTER the sims/bandsplit branches above, which REBIND extra_log rather
                # than update it — writing these keys earlier would silently drop them.
                extra_log.update(phys_head_log(ph_out, ph_parts, ph_spec))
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
                        ph_out=ph_out,
                    )
                else:  # every other recipe: the historical baseline, unchanged
                    derived_bg = cond_streams.get(cfg.get("residual_bg_stream", "hrrr"))
                    derived_bg_normalized = True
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
            loss.backward()
            optim_log: dict[str, float] = {}  # Optimizer and optional training-health metrics.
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
            if _skip:
                optim.zero_grad(set_to_none=True)
            else:
                optim.step()
            ema.update(raw_model)
            _bn_sync(_skip)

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
            # regression suppression.
            _log_terms: dict[str, Any] = {"loss": loss}
            if not (regression and len(losses) == 1):
                _log_terms.update({f"stream/{k}": v for k, v in losses.items()})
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
                    # (TOP-LEVEL, not train/-prefixed) ---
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
                            # means, then n_pairs, then finalize
                            _sp = {k: (num / cnt if cnt else float("nan")) for k, (num, cnt) in _ss.items()}
                            for k, (_num, cnt) in _ss.items():
                                if "/s_obs@" in k:
                                    _sp[k.replace("/s_obs@", "/n_pairs@")] = float(cnt)
                            finalize_structure_metrics(_sp)
                            for vn in ("u10", "v10"):
                                for st in ("amp_ratio", "corr"):
                                    if (val := _sp.get(f"val/struct/{vn}/{st}")) is not None:
                                        payload[f"train/struct/{vn}/{st}"] = float(val)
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
                    if n_mean is not None and n_std is not None:
                        rec["n_stations_mean"] = n_mean
                        rec["n_stations_std"] = n_std
                    stats_fp.write(json.dumps(rec) + "\n")
                    stats_fp.flush()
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
                            val_var_names=val_var_names,
                            wandb_run=wandb_run,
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
                            if smp_figs:
                                # FGN repeats each sample key K times. Preserve those
                                # repeats as a W&B media list instead of letting a dict
                                # comprehension retain only member K/K.
                                log_payload.update(_wandb_media_payload(smp_figs))
                            wandb_run.log(log_payload, step=step)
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
    # HARD EXIT. One rank can hang in interpreter-exit teardown after final.pt and
    # wandb finish — torchrun then waits on the straggler, the container's PID 1 waits
    # on torchrun, and the finished job keeps holding its GPUs for hours. Everything
    # durable is already flushed by this point (checkpoints saved, stats file closed,
    # wandb finished, process group destroyed), so interpreter teardown has nothing
    # left to do that we trust it to finish — flush and exit unconditionally.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
