"""Evaluator provenance for band gains and compatibility for wind-speed products.

Run config describes the active evaluator, not all of a resumed run's history.
Consumers must check the marker on the exact metric row they are comparing.
"""

from collections.abc import Mapping
from typing import Any

WIND_SPEED_MEAN_VERSION = 2
WIND_SPEED_MEAN_VERSION_KEY = "val_ens_mean/wind_speed/semantics_version"
BAND_GAIN_VERSION = 2  # fixed B0..B5 detail bands plus a separate coarse residual
EVAL_PREFIXES = ("val", "test")


def metric_semantics_config() -> dict[str, Any]:
    return {
        "wind_speed_ens_mean": "speed_of_mean_vector_v2",
        "wind_speed_mean_members": "mean_member_speed_v1",
        "wind_speed_ensemble": "member_speed_v1",
        "wind_speed_expected_skill": "mean_member_speed_v1",
        "wind_speed_ens_mean_version": WIND_SPEED_MEAN_VERSION,
        "band_gain": "fixed_detail_b0_b5_plus_coarseband_v2",
        "band_gain_version": BAND_GAIN_VERSION,
        "compatibility": "require_exact_history_row_version",
    }


def stamp_metric_semantics(cfg) -> None:
    """Stamp THIS evaluator's semantics, never inherit them from a checkpoint."""
    from omegaconf import OmegaConf

    OmegaConf.update(cfg, "metric_semantics", metric_semantics_config(), merge=False, force_add=True)


def compatible_wind_speed_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only incompatible mean-vector speed metrics from a comparison row.

    Missing/version-1 provenance is legacy mean-member speed. Preserve all u/v,
    pooled base metrics and member-speed distributions, including CRPS/ES. Never
    infer compatibility from a run-level flag, tag, summary or a different step.
    """
    result = dict(row)
    for prefix in EVAL_PREFIXES:
        base = f"{prefix}_ens_mean/"
        if row.get(f"{base}wind_speed/semantics_version") == WIND_SPEED_MEAN_VERSION:
            continue
        result = {
            key: value
            for key, value in result.items()
            if not key.startswith((f"{base}wind_speed/", f"{base}struct/wind_speed/"))
        }
    return result
