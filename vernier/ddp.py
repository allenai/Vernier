"""DDP / training plumbing for the flow-matching trainer.

Small, self-contained helpers lifted (and trimmed) from the flow-playground
single-file trainer: distributed setup, EMA, a cosine-with-warmup LR schedule,
checkpoint I/O, and run-directory creation. Kept framework-free on purpose so
``train.py`` reads top-to-bottom as the actual loop.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sys
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
import torch.distributed as dist

# ---------------------------------------------------------------------------
# Distributed setup


def ddp_timeout_min() -> int:
    """Collective timeout in MINUTES, from ``VERNIER_DDP_TIMEOUT_MIN`` (default 30).

    Torch's own default is 10 min; anything longer exists so a data-loading stall on
    ONE rank doesn't trip the NCCL watchdog and kill the whole run — the ranks that
    reach the collective first sit in allreduce for as long as the slowest rank's
    batch takes, so this must exceed the WORST step time, not the average. Raise it
    when storage is slow enough that a first step can take longer than 30 min."""
    raw = os.environ.get("VERNIER_DDP_TIMEOUT_MIN", "")
    try:
        val = int(raw)
    except ValueError:
        if raw:
            print(f"[ddp] ignoring un-parseable VERNIER_DDP_TIMEOUT_MIN={raw!r}; using 30 min")
        return 30
    if val <= 0:
        print(f"[ddp] ignoring non-positive VERNIER_DDP_TIMEOUT_MIN={val}; using 30 min")
        return 30
    return val


def ddp_setup() -> tuple[bool, int, int, int]:
    """Return ``(distributed, rank, world_size, local_rank)``; init NCCL if launched
    under ``torchrun`` with ``WORLD_SIZE > 1`` (gloo on a machine without GPUs: CPU-only rescores, e.g. an
    external forecast scored by ``vernier.external_eval local``)."""
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if not torch.cuda.is_available():
            dist.init_process_group(backend="gloo", timeout=datetime.timedelta(minutes=ddp_timeout_min()))
            return True, dist.get_rank(), dist.get_world_size(), local_rank
        torch.cuda.set_device(local_rank)
        mins = ddp_timeout_min()
        if int(os.environ.get("RANK", 0)) == 0:
            print(f"[ddp] NCCL collective timeout = {mins} min (VERNIER_DDP_TIMEOUT_MIN)")
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=datetime.timedelta(minutes=mins),
        )
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    local_rank = 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return False, 0, 1, local_rank


def ddp_cleanup(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


# ---------------------------------------------------------------------------
# EMA


class EMA:
    """Exponential moving average over the model's floating-point state."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, shadow: dict[str, torch.Tensor], device: torch.device | None = None) -> None:
        """Restore the shadow weights (from a checkpoint), moving them onto
        ``device`` if given. Tolerates the float-subset dict ``state_dict`` saves."""
        self.shadow = {k: (v.to(device) if device is not None else v) for k, v in shadow.items()}


# ---------------------------------------------------------------------------
# LR schedule


def cosine_with_warmup(
    step: int, warmup: int, total: int, base_lr: float, min_lr: float = 0.0, *, start_step: int = 0
) -> float:
    """Use global steps with an optional fixed origin for a continuation phase.

    Persist ``start_step`` in the config; never infer it from the resumed step,
    otherwise every requeue would restart warmup. ``total`` remains the final
    global step, while ``warmup`` is a duration within the new phase.
    """
    if isinstance(start_step, bool) or not isinstance(start_step, int) or not 0 <= start_step < total:
        raise ValueError("schedule start_step must be an integer in [0, total)")
    if step < start_step:
        raise ValueError("checkpoint step precedes the configured schedule start_step")
    step -= start_step
    total -= start_step
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def constant_with_warmup(step: int, warmup: int, total: int, base_lr: float, *, start_step: int = 0) -> float:
    """Linear warmup within the phase, then ``base_lr`` held to the end (optim.schedule=constant).

    Same global-step / ``start_step`` contract as :func:`cosine_with_warmup`; ``warmup=0`` holds the LR
    from the phase's first step, e.g. a continuation at a fixed late-training LR.
    """
    cosine_with_warmup(step, warmup, total, base_lr, start_step=start_step)  # validates the phase origin
    step -= start_step
    return base_lr * (step + 1) / max(1, warmup) if step < warmup else base_lr


LR_SCHEDULES: dict[str, Callable[..., float]] = {"cosine": cosine_with_warmup, "constant": constant_with_warmup}


# ---------------------------------------------------------------------------
# Run directory + checkpoints


def resolve_run_dir(log_dir: str, run_name: str) -> Path:
    """``{log_dir}/{prefix}_{YYYYMMDD_HHMMSS}/`` — a timestamped run directory.

    The timestamp comes from the ``VERNIER_RUN_TS`` environment variable when set,
    or is generated fresh.  Set the variable once per run (for example
    ``VERNIER_RUN_TS=$(date -u +%Y%m%d_%H%M%S)``) so that a restarted job lands in
    the same directory and resumes from its last checkpoint.  ``run_name`` empty →
    ``"run"``.
    """
    prefix = run_name if run_name else "run"
    ts = os.environ.get("VERNIER_RUN_TS") or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(log_dir) / f"{prefix}_{ts}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def apply_determinism(cfg) -> bool:
    """Numerics setup shared by train and the standalone validator. ``trainer.deterministic``
    (audit runs): deterministic cuDNN/cuBLAS kernels, ``use_deterministic_algorithms(warn_only)`` and
    fp32 matmuls; otherwise the fast default (TF32 matmuls). Call before the first CUDA matmul —
    ``CUBLAS_WORKSPACE_CONFIG`` is read when cuBLAS initializes. Returns whether it is on."""
    import os

    # NB: use_deterministic_algorithms also fills torch.empty() outputs with NaN — a NaN that appears ONLY
    # in an audit run points at a read of uninitialized memory, not at nondeterminism.
    on = bool((cfg.get("trainer") or {}).get("deterministic", False))
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
    else:
        torch.set_float32_matmul_precision("high")
    return on


def save_ckpt(
    path: Path,
    model: torch.nn.Module,
    ema: EMA | None,
    optim,
    step: int,
    cfg=None,
    *,
    update_latest: bool = True,
    best_mse: float | None = None,
    best_metric: str | None = None,
    best_score: float | None = None,
    samples_seen: int | None = None,
    train_state: dict | None = None,
) -> None:
    """Save model/EMA/optim/step and metric-tagged selection state ATOMICALLY:
    write to a ``.tmp`` sibling then rename, so a kill mid-write (preemption /
    OOM) can never leave a truncated checkpoint that ``latest.pt`` points at.
    When ``update_latest`` (default), atomically point ``last.pt`` and the legacy
    ``latest.pt`` alias at this file; pass ``False`` for ``best.pt``.

    ``samples_seen`` (global training samples consumed) rides along so the counter
    survives preemption: recomputing it as ``step x batch x world`` would be wrong for
    any run that resumed with a different batch size or GPU count.

    ``train_state`` ({data_index, grad_norm_ema, skipped_steps}) is the run-wide resume state,
    read back by :func:`read_ckpt_train_state`. The per-rank torch RNG is NOT stored here — it is
    saved per-rank via :func:`save_rng_state`."""
    # NON-FINITE GUARD. A NaN backward poisons the weights while the loss still looks
    # fine for one more step, and the periodic/signal saves would then clobber latest.pt
    # (and every later ckpt) with NaN weights — observed: a run that went NaN
    # at step 1833 overwrote its clean checkpoints at 1900/2000/2100, turning a resumable
    # incident into a from-scratch restart. Refusing the save keeps the newest FINITE
    # checkpoint as the resume point. One pass over the params costs ~ms per save.
    if any(not torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()):
        print(f"[save] REFUSED {path} at step {step}: model weights contain NaN/inf — keeping the previous checkpoint")
        return
    payload: dict = {
        "model": model.state_dict(),
        "ema": ({k: v.cpu() for k, v in ema.state_dict().items()} if ema is not None else {}),
        "optim": optim.state_dict(),
        "step": step,
        "cfg": cfg,
    }
    if best_mse is not None:
        payload["best_mse"] = best_mse
    if best_metric is not None:
        payload.update(best_metric=best_metric, best_score=best_score, val_set_version=VAL_SET_VERSION)
    if samples_seen is not None:
        payload["samples_seen"] = int(samples_seen)
    if train_state is not None:
        # The run-wide resume state that must travel WITH these weights: the train loader's next
        # GLOBAL sample index and the grad-skip guard's baseline/counter. Stored in the (rank-0)
        # checkpoint, not the per-rank sidecar, so every rank — including ranks added on a resume
        # with more GPUs — resumes the same index, and a refused/failed save cannot leave the index
        # ahead of the weights it belongs to.
        payload["train_state"] = dict(train_state)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic on the same filesystem
    if path.name == "best.pt" and best_metric is not None:
        record_best_score(path.parent, step, best_metric, best_score)
    if update_latest:
        # Atomic aliases: best.pt must never move either resume pointer backwards.
        for name in ("last.pt", "latest.pt"):
            if path.name == name:
                continue
            link = path.parent / name
            tmp_link = link.with_name(link.name + ".tmp-link")
            tmp_link.unlink(missing_ok=True)
            tmp_link.symlink_to(path.name)
            tmp_link.replace(link)
    print(f"[save] {path}")


def save_rng_state(path: Path, data_index: int | None = None) -> None:
    """Save THIS process's RNG state to ``path`` ATOMICALLY: PyTorch CPU+CUDA RNG (the
    in-model stochasticity left on the global generator, e.g. dropout) and, when given, the
    train loader's next GLOBAL sample index (``data_index``; samples are index-addressed, so
    this is the whole data-side resume state).

    Called by EVERY rank with a rank-specific ``path`` (e.g. ``.rng/rank{r}.pt``),
    so on resume each rank restores its own sequence and the ranks stay diverse."""
    payload: dict = {"torch_rng_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        payload["torch_rng_cuda"] = torch.cuda.get_rng_state()
    if data_index is not None:
        payload["data_index"] = int(data_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic on the same filesystem


def read_rng_state(path: Path) -> dict | None:
    """Load a per-rank RNG sidecar written by :func:`save_rng_state` (no side
    effects). ``None`` when the file is absent — a fresh run, or a resume with a
    different world size where this rank has no saved state; the caller then keeps
    its per-rank seed so ranks stay diverse."""
    if not path.is_file():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def restore_torch_rng(payload: dict) -> None:
    """Restore the PyTorch CPU+CUDA RNG in-place from a :func:`read_rng_state`
    payload, so noise ``x0`` and flow time ``t`` continue from the checkpoint."""
    if "torch_rng_cpu" in payload:
        torch.set_rng_state(payload["torch_rng_cpu"].cpu())
    if "torch_rng_cuda" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state(payload["torch_rng_cuda"].cpu())


def read_ckpt_train_state(path: Path | None) -> dict:
    """The checkpoint's run-wide ``train_state`` (``{}`` for none / checkpoints written before it).
    Memory-mapped, so reading it before the full load does not pull the weights into RAM."""
    if path is None:
        return {}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:  # legacy (non-zip) serialization cannot be memory-mapped
        payload = torch.load(path, map_location="cpu", weights_only=False)
    return dict(payload.get("train_state") or {})


def find_resume_ckpt(out_dir: Path) -> Path | None:
    """Newest resumable checkpoint in ``out_dir``: prefer ``last.pt``, then ``latest.pt``
    (kept fresh by both permanent and ephemeral saves); if it's missing or dangling
    (killed during the brief symlink swap) fall back to the newest of
    ``ckpt_*.pt`` / ``ephemeral.pt`` / ``final.pt`` by mtime. ``None`` if empty."""
    for name in ("last.pt", "latest.pt"):
        latest = out_dir / name
        if latest.exists():  # exists() follows the symlink, so a dangling link is skipped
            return latest
    cands = list(out_dir.glob("ckpt_*.pt"))
    for name in ("ephemeral.pt", "final.pt"):
        p = out_dir / name
        if p.exists():
            cands.append(p)
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def load_ckpt(
    path: Path,
    model: torch.nn.Module,
    ema: EMA | None,
    optim,
    device: torch.device,
    *,
    best_metric: str | None = None,
) -> tuple[int, float, int]:
    """Restore model + EMA + optimizer + step from ``path``. Returns
    ``(step, best_score, samples_seen)`` — ``step`` to resume the counter/LR schedule,
    ``best_score`` is reset if ``best_metric`` differs from the saved metric, and ``samples_seen`` to
    continue the sample counter (0 for checkpoints written before it existed).

    RNG is restored separately and per-rank via :func:`restore_torch_rng` (torch)
    and the train loader's ``data_index`` (see :func:`save_rng_state`), so the loaded
    weights stay identical across ranks while each rank keeps its own sequence."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if ema is not None and ckpt.get("ema"):
        ema.load_state_dict(ckpt["ema"], device=device)
    if optim is not None and ckpt.get("optim"):
        optim.load_state_dict(ckpt["optim"])
    step = int(ckpt.get("step", 0))
    best_mse = checkpoint_best_score(ckpt, best_metric)
    samples_seen = int(ckpt.get("samples_seen", 0))
    print(f"[load] {path} (step={step}, samples={samples_seen})")
    return step, best_mse, samples_seen


WIND_SPEED_CRPS = "val_ens/wind_speed/crps"


# Version of the fixed val/test sample definition (FixedValDataset). Bump when the sampled set changes:
# a best score recorded on another version (checkpoint, best-score.json, val_state.json) is ignored, so
# best.pt selection restarts on the current set instead of comparing scores from different samples.
# 0 = records written before the field existed; 1 = per-index traces (rng keyed on [seed, i, _VAL_TRACE_KEY]);
# 2 = reference-frame-first forecast lead draw (StationForecastSampler: T=1 scores every lead,
# T>1 redraws only the lead).
VAL_SET_VERSION = 2


def checkpoint_best_score(payload: dict, metric: str | None) -> float:
    """Never compare an old MSE threshold with a new CRPS value on resume, nor a score measured on a
    different val set (``val_set_version``)."""
    if metric is None:  # compatibility for older callers
        return float(payload.get("best_score", payload.get("best_mse", float("inf"))))
    if int(payload.get("val_set_version", 0)) != VAL_SET_VERSION:
        return float("inf")
    if payload.get("best_metric") == metric:
        value = payload.get("best_score")
        return float(value) if value is not None and math.isfinite(value) else float("inf")
    if metric == "val/mse" and "best_metric" not in payload:
        return float(payload.get("best_mse", float("inf")))
    return float("inf")


def record_best_score(directory: Path, step: int, metric: str, score: float | None) -> None:
    """Small resume record, including when validation follows a periodic save."""
    path = directory / "best-score.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(step=step, best_metric=metric, best_score=score, val_set_version=VAL_SET_VERSION)))
    tmp.replace(path)


def resume_best_score(directory: Path, step: int, metric: str, default: float) -> float:
    path = directory / "best-score.json"
    if path.exists():
        record = json.loads(path.read_text())
        if int(record["step"]) <= step:
            return min(default, checkpoint_best_score(record, metric))
    return default


def improved_checkpoint_score(
    metrics: Mapping[str, float], best: float, metric: str | tuple[str, ...] = WIND_SPEED_CRPS
) -> float | None:
    """Minimize one score or an equal-weight mean; every component must be finite."""
    keys = (metric,) if isinstance(metric, str) else metric
    values = [metrics.get(key) for key in keys]
    if not values or any(value is None or not math.isfinite(value) for value in values):
        return None
    score = math.fsum(float(value) / len(values) for value in values if value is not None)
    return score if score < best else None


def _stop_children(grace: float = 5.0) -> None:
    """Terminate this process's child processes (the data loader workers), then kill the ones still alive."""
    import multiprocessing
    import time

    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    deadline = time.monotonic() + grace
    for child in children:
        child.join(max(0.0, deadline - time.monotonic()))
    for child in children:
        if child.is_alive():
            child.kill()


def run_or_exit(fn, *args) -> None:
    """Call ``fn(*args)``; if it raises, print the error, stop the child processes and end the process with status 1.

    A failed run must not outlive its error. Interpreter teardown can wait forever on the data loader workers: after
    a CUDA out-of-memory error a training process stayed alive, holding its GPU, until it was killed. The workers
    are stopped first because, left alone, they outlive the process and keep its GPU memory allocated.
    ``SystemExit`` passes through unchanged."""
    try:
        fn(*args)
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            _stop_children()
        finally:
            os._exit(1)
