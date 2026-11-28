"""Guards of a forecast-corrector FGN run (``fgn.forecast_oneshot``) and its warm start from a
checkpoint (``init_weights``): the deterministic MSEncoder -> FGNMSEncoder transfer.

All streams share ordinary MSEncoder attention and all neural weights train. The physics-mean
predictor supplies the one detached solve. The transfer checks live here, outside that
prediction hot path.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

from vernier.data.transforms import _mean_std
from vernier.models.fgn import is_fgn_noise_key


def oneshot_enabled(cfg: DictConfig) -> bool:
    return bool(OmegaConf.select(cfg, "fgn.forecast_oneshot", default=False))


def validate_oneshot(cfg: DictConfig) -> None:
    """Reject analysis leakage and missing forecast addressing at composition."""
    if not oneshot_enabled(cfg):
        return
    from vernier.train import prior_extra_dataset_keys

    def sel(path, default=None):
        return OmegaConf.select(cfg, path, default=default)

    if (
        not sel("fgn.enabled", False)
        or sel("model._target_") != "vernier.models.fgn.FGNMSEncoder"
        or sel("objective") != "regression"
        or sel("phys_head.variant") != "physics_mean"
    ):
        raise ValueError("fgn.forecast_oneshot requires FGNMSEncoder regression + physics_mean")
    children = cfg.dataset.datasets
    fc = children.hrrr
    if next(iter(children)) != "hrrr":
        raise ValueError("fgn.forecast_oneshot requires hrrr as the primary dataset for lead/valid-time metadata")
    if str(fc._target_) != "vernier.data.dataset.ForecastZarrDataset":
        raise ValueError("fgn.forecast_oneshot requires conditioner=hrrr_fc (ForecastZarrDataset)")
    if bool(sel("phys_head.aux_stream", False)):
        aux = children.get("hrrr_cond")
        if aux is None or str(aux._target_) != str(fc._target_) or str(aux.path) != str(fc.path):
            raise ValueError("forecast hrrr_cond must use the same ForecastZarrDataset and path as hrrr")
    # Those optional prior children are analysis-indexed.
    # Gate by the existing runtime dependency function, not a duplicated knob list.
    unsafe = set(prior_extra_dataset_keys(cfg)) & {"hrrr_thermo", "hrrr_cloud", "hrrr_upper"}
    if unsafe:
        raise ValueError(f"fgn.forecast_oneshot cannot use analysis-only physics inputs: {sorted(unsafe)}")
    embedders = sel("model.adaln_embedder.embedder_list", [])
    if not any(
        str(e.get("_target_", "")).endswith(".LeadHourEmbedder") and e.get("keys") == "lead_hour" for e in embedders
    ):
        raise ValueError("fgn.forecast_oneshot requires the existing lead_hour AdaLN embedding")


def model_config_diffs(source: Any, current: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Leaf-wise differences between the source checkpoint's ``model`` config and the current one.
    A key absent from the SOURCE whose current value is empty (``None``/``[]``/``{}``/``False``)
    changes nothing — not a difference."""
    if isinstance(source, dict) and isinstance(current, dict):
        out: list[tuple[str, Any, Any]] = []
        for k in sorted(set(source) | set(current)):
            kk = f"{path}.{k}" if path else str(k)
            if k not in source and not current[k]:
                continue
            out += model_config_diffs(source.get(k), current.get(k), kk)
        return out
    return [] if source == current else [(path, source, current)]


# Deliberate recipe deltas a transfer may carry onto a multi-hour window: the coarse
# streams' T (hrrr / hrrr_cond sizes), the per-frame embedder, and the temporal-RoPE placement knobs.
# Weights are unaffected by all three (the T-axis conv kernels are 1; the embedder is fresh).
_TRANSFER_TOLERATED_KEYS = ("frame_embedder", "rope_temporal_anchor", "rope_static_temporal")

# Transfer switches of the run configs whose transfers are not supported.
_UNSUPPORTED_TRANSFER_FLAGS = (
    "init_weights_allow_pixel_final_modulation",
    "init_weights_attach_pixel_decoder",
    "init_weights_allow_surface_source_swap",
    "init_weights_allow_drop_pyramid",
)


def _tolerated_transfer_diff(diff: tuple) -> bool:
    key, src, cur = diff
    if key.split(".")[0] in _TRANSFER_TOLERATED_KEYS:
        return True
    if key.startswith("fgn.dropout"):  # member dropout is parameter-free
        return True
    if key.startswith("inputs.") and key.endswith(".size") and isinstance(src, list) and isinstance(cur, list):
        return len(src) == len(cur) == 4 and src[0] == cur[0] and src[2:] == cur[2:]  # only T differs
    return False


def load_oneshot_weights(model, ema, checkpoint: dict, cfg: DictConfig) -> None:
    """Strict warm start of an FGNMSEncoder, including non-parameter semantics.

    The source is a deterministic MSEncoder regression checkpoint
    (``init_weights_allow_plain_ms_encoder``: the noise projections and per-block noise heads start
    fresh, every other tensor transfers) or an FGNMSEncoder of the same configuration.
    Shape equality alone misses reordered aux channels, changed patch geometry,
    RoPE, or a changed residual scale (which changes the physical correction).
    Validate everything before modifying model/EMA. Only their weights transfer;
    the caller retains a fresh optimizer, scheduler, step and RNG.
    """
    saved = checkpoint.get("cfg")
    if saved is None:
        raise ValueError("forecast one-shot init_weights requires the source checkpoint cfg for a safe transfer")
    source = OmegaConf.create(saved)
    unsupported = [flag for flag in _UNSUPPORTED_TRANSFER_FLAGS if cfg.get(flag, False)]
    if unsupported:
        raise ValueError(f"{unsupported} are not supported")

    plain_source = str(source.model.get("_target_")) == "vernier.models.ms_encoder.MSEncoder"
    allow_plain = bool(cfg.get("init_weights_allow_plain_ms_encoder", False))
    if allow_plain != plain_source or (
        plain_source
        and not (
            str(cfg.model.get("_target_")) == "vernier.models.fgn.FGNMSEncoder"
            and source.get("objective") == "regression"
            and source.model.get("fgn") is None
        )
    ):
        raise ValueError(
            "init_weights_allow_plain_ms_encoder must be set for, and only for, a plain MSEncoder regression -> "
            "FGNMSEncoder transfer"
        )
    source_model = cast(dict, OmegaConf.to_container(source.model, resolve=True))
    current_model = cast(dict, OmegaConf.to_container(cfg.model, resolve=True))
    if plain_source:
        # The noise path is new, and the named ensemble policy replaces the source's own
        # (parameter-free) dropout.
        source_model["_target_"] = current_model["_target_"]
        source_model.pop("dropout", None)
        current_model.pop("fgn", None)
    diffs = [d for d in model_config_diffs(source_model, current_model) if not _tolerated_transfer_diff(d)]
    if diffs:
        raise ValueError(
            "forecast one-shot init_weights model configuration differs (architecture, geometry or FGN settings): "
            + "; ".join(f"{k}: source={a!r} current={b!r}" for k, a, b in diffs)
        )
    for key in ("objective", "target_mode", "residual_mode", "xt_source"):
        if OmegaConf.select(source, key) != OmegaConf.select(cfg, key):
            raise ValueError(f"forecast one-shot init_weights has incompatible {key}")
    variables = list(cfg.dataset.datasets.stations.variables)
    if list(source.dataset.datasets.stations.variables) != variables:
        raise ValueError("forecast one-shot init_weights output variable order differs")
    if _mean_std(str(source.residual_stats_name), variables) != _mean_std(str(cfg.residual_stats_name), variables):
        raise ValueError("forecast one-shot init_weights residual scale differs; keep the source residual_stats_name")
    # Inputs may be channel views of another stream, not dataset children of their own.
    # The model-config guard above has already checked each view's channel map.
    streams = {ic.get("source_stream") or name for name, ic in cfg.model.inputs.items()} - {"xt"}
    if cfg.get("phys_head"):
        streams.add("terrain")  # Still part of the mean when hidden from the backbone.
    for stream in streams:
        src = source.dataset.datasets[stream]
        dst = cfg.dataset.datasets[stream]
        for key in ("data_vars", "name", "normalize", "normalize_vars"):
            if src.get(key) != dst.get(key):
                raise ValueError(f"forecast one-shot init_weights {stream}.{key} differs (channel order/normalization)")
    current = model.state_dict()
    source_weights = checkpoint["model"]
    source_ema = checkpoint["ema"] if checkpoint.get("ema") else None
    states = [("model", source_weights, current)]
    if ema is not None and source_ema:
        states.append(("ema", source_ema, ema.shadow))
    for label, state, expected in states:
        # Every source weight must land. New frame embeddings may start fresh;
        # promoting a deterministic checkpoint additionally permits noise heads.
        # Missing backbone tensors are never silently initialized.
        extra = {k for k in expected if k not in state}
        removed = set(state) - set(expected)
        if removed or any(
            not k.startswith("frame_embedder.") and not (plain_source and is_fgn_noise_key(k)) for k in extra
        ):
            raise ValueError(f"forecast one-shot init_weights {label} keys/shapes differ; partial loading is disabled")
        if any(state[k].shape != expected[k].shape for k in state if k in expected):
            raise ValueError(f"forecast one-shot init_weights {label} keys/shapes differ; partial loading is disabled")
        if any(not torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
            raise ValueError(f"forecast one-shot init_weights {label} contains non-finite weights")
    fresh = [k for k in current if k not in source_weights]
    # Key differences were validated above; retain every matching source tensor.
    model.load_state_dict(source_weights, strict=not fresh)
    if fresh:
        print(f"[init_weights] one-shot transfer: {len(fresh)} new frame/noise tensors start fresh")
    if ema is not None:
        state = source_ema or model.state_dict()
        cur = model.state_dict()
        ema.shadow = {
            k: (state[k] if k in state else cur[k]).detach().to(v.device).clone() for k, v in ema.shadow.items()
        }
