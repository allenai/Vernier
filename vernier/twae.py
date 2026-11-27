"""All-case threshold-weighted absolute error for deterministic station rescores.

twAE is CRPS of a point mass after clamping forecast and observation to the
weighted interval. It is not MAE conditioned on the observed value being there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from omegaconf import OmegaConf

# Match the probabilistic paper rescores, including their metric-key spellings.
RESCORE_TWAE = {
    "wind_speed": {"ge": [1.6, 3.4, 5.5, 8.0, 10.8, 13.9], "bins": [0.5, 1.6, 3.4, 5.5, 8.0, 10.8, 13.4, 17.9]},
    "t2m": {
        "le": [0.0, -10.0, -20.0],
        "ge": [25.0, 30.0, 35.0, 40.0],
        "bins": [-20.0, -10.0, 0.0, 2.2, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0],
    },
    "td": {"bins": [-10.0, 0.0, 12.8, 15.6, 18.3, 21.1, 23.9]},
}


def _tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def validate_twae(value: Mapping[str, Any]) -> dict[str, dict[str, tuple[float, ...]]]:
    """Validate physical thresholds: m/s for speed, Celsius for temperatures."""
    out = {}
    for name, raw in value.items():
        if name not in RESCORE_TWAE:
            raise ValueError(f"val.twae supports wind_speed, t2m and td, got {name!r}")
        if not isinstance(raw, Mapping) or not raw or set(raw) - {"ge", "le", "bins"}:
            raise ValueError(f"val.twae.{name} requires ge, le and/or bins lists")
        spec = {}
        for side, values in raw.items():
            ts = tuple(float(t) for t in values)
            if not ts or not all(math.isfinite(t) for t in ts):
                raise ValueError(f"val.twae.{name}.{side} needs nonempty finite thresholds")
            if len({_tag(t) for t in ts}) != len(ts):
                raise ValueError(f"val.twae.{name}.{side} has duplicate metric keys")
            if side == "bins" and any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
                raise ValueError(f"val.twae.{name}.bins must increase")
            spec[side] = ts
        out[name] = spec
    return out


def twae_from_cfg(cfg, *, regression: bool) -> dict[str, dict[str, tuple[float, ...]]]:
    """Default on for deterministic rescores, including old saved cfgs; {} disables."""
    if not regression or not OmegaConf.select(cfg, "val.rescore"):
        return {}
    value = OmegaConf.select(cfg, "val.twae")
    if value is None:
        value = RESCORE_TWAE
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise ValueError("val.twae must be null or a variable-to-threshold mapping")
    return validate_twae(value)


@torch.no_grad()
def twae_sums(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    variables: list[str],
    thresholds: Mapping[str, Mapping[str, tuple[float, ...]]],
    *,
    background: torch.Tensor | None = None,
) -> dict[str, tuple[float, float]]:
    """Pool raw sum/count pairs from absolute physical (B,C,T,H,W) station fields.

    A speed case needs both u/v masks. Model cases need finite obs and forecast;
    HRRR additionally needs a finite background. Explicit counts expose those
    denominators. No threshold gates cases. Empty pools stay missing downstream.
    """
    out: dict[str, tuple[float, float]] = {}
    valid = mask.bool().expand_as(target)
    for name, spec in thresholds.items():
        deps = ["u10", "v10"] if name == "wind_speed" and name not in variables else [name]
        if any(dep not in variables for dep in deps):
            continue
        indices = [variables.index(dep) for dep in deps]

        def field(x):
            values = x[:, indices].double()
            return torch.linalg.vector_norm(values, dim=1) if len(indices) == 2 else values[:, 0]

        p, y = field(prediction), field(target)
        ok = valid[:, indices].all(1) & torch.isfinite(p) & torch.isfinite(y)
        h = field(background)[ok] if background is not None else None
        p, y = p[ok], y[ok]
        offset = 273.15 if name in ("t2m", "td") else 0.0
        intervals = []
        for side in ("ge", "le"):
            for t in spec.get(side, ()):
                lo, hi = (t, math.inf) if side == "ge" else (-math.inf, t)
                intervals.append((f"{side}{_tag(t)}", lo, hi, side))
        edges = spec.get("bins", ())
        if edges:
            bounds = (-math.inf, *edges, math.inf)
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                tag = f"bin{'lo' if math.isinf(lo) else _tag(lo)}_{'hi' if math.isinf(hi) else _tag(hi)}"
                intervals.append((tag, lo, hi, "bins"))
        for tag, lo, hi, side in intervals:
            lo, hi = lo + offset, hi + offset
            yc = y.clamp(lo, hi)
            count = float(y.numel())
            prefix = f"val/{name}/phys"
            out[f"{prefix}/twae_{tag}"] = (float((p.clamp(lo, hi) - yc).abs().sum()), count)
            observed = (y <= hi) if side == "le" else ((y >= lo) & (y < hi))
            out[f"{prefix}/frac_obs_{tag}"] = (float(observed.sum()), count)
            if side != "bins":
                # Event scores use strict exceedances (>, <), unlike the
                # interval-weighted score which has no boundary mass ambiguity.
                event_tag = ("gt" if side == "ge" else "lt") + tag[2:]
                event = (y > lo) if side == "ge" else (y < hi)
                forecast_event = (p > lo) if side == "ge" else (p < hi)
                out[f"{prefix}/brier_{event_tag}"] = (float((forecast_event != event).sum()), count)
                out[f"{prefix}/event_frequency_{event_tag}"] = (float(event.sum()), count)
            if h is not None:
                finite = torch.isfinite(h)
                hcount = float(finite.sum())
                hp = f"val_hrrr/{name}/phys"
                out[f"{hp}/twae_{tag}"] = (float((h[finite].clamp(lo, hi) - yc[finite]).abs().sum()), hcount)
                if side != "bins":
                    h_event = (h[finite] > lo) if side == "ge" else (h[finite] < hi)
                    out[f"{hp}/brier_{event_tag}"] = (float((h_event != event[finite]).sum()), hcount)
    return out
