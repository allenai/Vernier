"""Shared checkpoint criteria for inline and standalone validation."""

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from vernier.ddp import improved_checkpoint_score
from vernier.fgn_mode import distributional

_MISSING_WARNED: dict[str, bool] = {}  # one warning per criterion per process


@dataclass(frozen=True)
class CheckpointCriterion:
    metrics: tuple[str, ...]
    # Optional per-metric baselines: each component is scored as metric / baseline (e.g. model MAE /
    # HRRR MAE), so variables in different units weigh equally. Empty = the raw metrics.
    baselines: tuple[str, ...] = ()

    @property
    def terms(self) -> tuple[str, ...]:
        if not self.baselines:
            return self.metrics
        return tuple(f"{m} / {b}" for m, b in zip(self.metrics, self.baselines, strict=True))

    @property
    def key(self) -> str:
        """Persist the exact score identity so resume cannot mix unlike criteria."""
        terms = self.terms
        return terms[0] if len(terms) == 1 and not self.baselines else f"mean({','.join(terms)})"

    def improved_score(self, payload: Mapping[str, float], best: float) -> float | None:
        missing = [k for k in (*self.metrics, *self.baselines) if k not in payload]
        if missing and not _MISSING_WARNED.get(self.key):
            # Without this, best.pt is silently never written and the test pass falls back to final.pt.
            _MISSING_WARNED[self.key] = True
            warnings.warn(
                f"[best.pt] criterion {self.key} cannot be scored: {missing} not in the val payload — "
                "best.pt will not be updated (test falls back to final.pt)",
                stacklevel=2,
            )
        if not self.baselines:
            return improved_checkpoint_score(payload, best, self.metrics)
        ratios: dict[str, float] = {}
        for term, metric, baseline in zip(self.terms, self.metrics, self.baselines, strict=True):
            value, ref = payload.get(metric), payload.get(baseline)
            # A missing or degenerate baseline must not silently reweight the criterion.
            if value is None or ref is None or not math.isfinite(ref) or ref <= 0:
                return None
            ratios[term] = float(value) / float(ref)
        return improved_checkpoint_score(ratios, best, self.terms)


def checkpoint_criterion(cfg: DictConfig) -> CheckpointCriterion:
    """Resolve model mode; explicit/legacy single-metric overrides stay supported."""
    override = OmegaConf.select(cfg, "trainer.best_metric")
    if override is not None:
        if not isinstance(override, str) or not override:
            raise ValueError("trainer.best_metric must be a nonempty metric name or null")
        return CheckpointCriterion((override,))
    mode = "prob" if distributional(cfg) else "det"
    criteria = cfg.get("checkpoint_selection")
    if criteria is None:
        # Older saved configs may lack the new Hydra group.
        criteria = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/checkpoint_selection/default.yaml")
    spec = criteria[mode]
    if spec.get("direction") != "min" or spec.get("reduction") != "mean":
        raise ValueError("Checkpoint selection requires direction=min and reduction=mean")
    raw_metrics = spec.get("metrics")
    raw_baselines = spec.get("baselines")
    if raw_metrics == "auto":
        # One equal-weight term per PREDICTED station variable, so a 4-var run cannot be selected on
        # wind alone (the 2-metric u10/v10 default picked early, wind-peak steps): prob = the
        # ensemble CRPS, det = the MAE, both in physical units. `baselines: auto` divides each by the
        # HRRR MAE at the same stations (a deterministic forecast's CRPS is its MAE, so CRPS / HRRR MAE
        # is the same "relative to HRRR" ratio for both modes).
        names = list(OmegaConf.select(cfg, "dataset.datasets.stations.variables") or [])
        if not names:
            raise ValueError("checkpoint_selection metrics=auto needs dataset.datasets.stations.variables")
        raw_metrics = [f"val_ens/{v}/crps" if mode == "prob" else f"val/{v}/phys/mae" for v in names]
        if raw_baselines == "auto":
            raw_baselines = [f"val_hrrr/{v}/phys/mae" for v in names]
    elif raw_baselines == "auto":
        raise ValueError("checkpoint_selection baselines=auto requires metrics=auto")
    if isinstance(raw_metrics, str) or not raw_metrics:
        raise ValueError("Checkpoint selection metrics must be a nonempty list")
    metrics = tuple(raw_metrics)
    if any(not isinstance(metric, str) or not metric for metric in metrics) or len(set(metrics)) != len(metrics):
        raise ValueError("Checkpoint selection metrics must be distinct nonempty names")
    baselines: tuple[str, ...] = ()
    if raw_baselines is not None:
        if isinstance(raw_baselines, str) or len(raw_baselines) != len(metrics):
            raise ValueError("Checkpoint selection baselines must be a list matching metrics one to one")
        baselines = tuple(raw_baselines)
        if any(not isinstance(b, str) or not b for b in baselines):
            raise ValueError("Checkpoint selection baselines must be nonempty names")
    return CheckpointCriterion(metrics, baselines)
