"""Opt-in guards for ordinary FGN on raw forecasts; no alternative model/solver.

Unlike FlexJoint, all streams still share ordinary EarthDiT attention and all
neural weights train. The existing physics-mean predictor supplies the one
detached solve. Keep transfer checks here, outside that prediction hot path.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

from vernier.data.transforms import _mean_std
from vernier.models.fgn import is_fgn_noise_key
from vernier.models.noise_pyramid import PyramidConfig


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
        or sel("model._target_") != "vernier.models.fgn.FGNEarthDiT"
        or sel("flex_joint.enabled", False)
        or sel("objective") != "regression"
        or sel("phys_head.variant") != "physics_mean"
    ):
        raise ValueError("fgn.forecast_oneshot requires ordinary FGNEarthDiT regression + physics_mean, not FlexJoint")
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
    # Those optional prior children are still analysis-indexed in this recipe.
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
    A key the SOURCE predates (absent there) whose current value is empty (``None``/``[]``/``{}``/
    ``False``) is a default added since that run and changes nothing — not a difference."""
    if isinstance(source, dict) and isinstance(current, dict):
        out: list[tuple[str, Any, Any]] = []
        for k in sorted(set(source) | set(current)):
            kk = f"{path}.{k}" if path else str(k)
            if k not in source and not current[k]:
                continue
            out += model_config_diffs(source.get(k), current.get(k), kk)
        return out
    return [] if source == current else [(path, source, current)]


# Deliberate recipe deltas an analysis→forecast transfer may carry on a multi-hour window: the coarse
# streams' T (hrrr / hrrr_cond sizes), the per-frame embedder, and the temporal-RoPE placement knobs.
# Weights are unaffected by all three (the T-axis conv kernels are 1; the embedder is fresh).
_TRANSFER_TOLERATED_KEYS = ("frame_embedder", "rope_temporal_anchor", "rope_static_temporal")
# Stage-2 knobs a det checkpoint predates: the independent per-member decoder mask (2026-10-28, parameter-free) and
# the per-member decoder noise field (2026-10-29; its zero-init route tensors start fresh, see _decoder_noise_key).
# input_dropout is NOT here: stage 2 must restate the det arm's value (P3) unless init_weights_allow_input_dropout.
_STAGE2_TOLERATED_KEYS = (
    "decoder_pixel_mask",
    "decoder_pixel_mask_block",
    "decoder_pixel_mask_fill_px",
    "decoder_noise",
)


def _decoder_noise_key(key: str) -> bool:
    """A tensor of the decoder noise route (``decoder_noise``): its gain head(s), its learned upsampler, or a token-
    context block new to that route. Fresh only when the source has no noise route (checked by the caller)."""
    parts = key.split(".")
    return (
        len(parts) > 3
        and parts[0] == "conv_decoders"
        and ((parts[2] in ("head_a", "sub_a", "upsampler") and parts[3] == "noise") or parts[2] == "ctx_blocks")
    )


def _tolerated_transfer_diff(diff: tuple) -> bool:
    key, src, cur = diff
    top = key.split(".")[0]
    if top in _TRANSFER_TOLERATED_KEYS or top in _STAGE2_TOLERATED_KEYS:
        return True
    if key.startswith("inputs.") and key.endswith(".size") and isinstance(src, list) and isinstance(cur, list):
        return len(src) == len(cur) == 4 and src[0] == cur[0] and src[2:] == cur[2:]  # only T differs
    return False


def fgn_transfer_diff(key: str, source, current) -> bool:
    """Parameter-free dropout and explicit noise attachment/removal are safe.

    When both checkpoints have noise modules, their architecture must match:
    changing stages must never silently replace trained injectors.
    """
    from vernier.fgn_mode import noise_enabled

    if key == "fgn.deterministic" or key == "fgn.noise_enabled" or key.startswith("fgn.dropout"):
        return True
    if key == "fgn.pyramid" or key.startswith("fgn.pyramid."):
        # Absent/disabled/[1] all have the historical weights and semantics.
        # Adding the zero-initialized local projection is safe; changing an
        # existing pyramid's levels or physical spacing is deliberately rejected.
        src = PyramidConfig.parse(source.get("pyramid"))
        cur = PyramidConfig.parse(current.get("pyramid"))
        if src == cur or ((not src.enabled or not src.field_count) and cur.global_enabled):
            return True
    if key == "fgn.surface_source":
        # null is the historical static fusion. static -> hrrr replaces the trained W_s and
        # needs init_weights_allow_surface_source_swap (load_oneshot_weights).
        if (source.get("surface_source") or "static") == (current.get("surface_source") or "static"):
            return True
    return key.startswith("fgn.") and (not noise_enabled(source) or not noise_enabled(current))


def _canonical_decoder(model_cfg: dict) -> dict:
    """Compare legacy flat and current nested decoder schemas by their behavior."""
    from vernier.models.earthdit import _legacy_conv_decoder

    out = deepcopy(model_cfg)
    channels = out.get("conv_decode_channels")
    if channels:
        if out.get("conv_decoder") is not None:
            raise ValueError("checkpoint has both legacy and nested decoder settings")
        out["conv_decoder"] = _legacy_conv_decoder(
            channels,
            out.get("conv_decode_hidden", 64),
            out.get("conv_decode_skip"),
            out.get("conv_decode_skip_mode", "concat"),
            out.get("conv_decode_head", "conv"),
            k=out.get("covariate_k", 8),
            coarse=out.get("covariate_coarse", "token"),
            smooth_px=out.get("covariate_smooth_px", 4.0),
            prior_gain=out.get("covariate_prior_gain", True),
            prior_fp32=out.get("covariate_prior_fp32", False),
        )
        for key in list(out):
            if key.startswith(("conv_decode_", "covariate_")):
                del out[key]
    cd = out.get("conv_decoder")
    if cd:
        outputs = out.get("outputs", [])
        if len(outputs) == 1 and cd.get("channels") == list(range(outputs[0]["out_channels"])):
            cd.pop("channels")
        if cd.get("channels") is None:
            cd.pop("channels", None)
        if cd.get("prior_fp32") is False:
            cd.pop("prior_fp32")
        # Simple-head ckpts from before 2026-10-26 predate the upsample knob and ran bicubic, which builds no
        # upsampler, so upsample_hidden is inert there. The learned upsamplers stay compared (they own weights).
        if cd.get("upsample", "bicubic") == "bicubic":
            cd.pop("upsample", None)
            cd.pop("upsample_hidden", None)
    return out


def _qk_norm_key(key: str) -> bool:
    return re.fullmatch(r"blocks\.\d+\.(?:attn|self_attn|cross_attn)\.[qk]_norms?(?:\.\d+)?\.weight", key) is not None


def load_oneshot_weights(model, ema, checkpoint: dict, cfg: DictConfig) -> None:
    """Strict analysis→forecast warm start, including non-parameter semantics.

    Shape equality alone misses reordered aux channels, changed patch geometry,
    RoPE, or a changed residual scale (which changes the physical correction).
    Validate everything before modifying model/EMA. Only their weights transfer;
    the caller retains a fresh optimizer, scheduler, step and RNG.
    """
    saved = checkpoint.get("cfg")
    if saved is None:
        raise ValueError("forecast one-shot init_weights requires the source checkpoint cfg for a safe transfer")
    source = OmegaConf.create(saved)
    from vernier.fgn_mode import noise_enabled

    plain_source = str(source.model.get("_target_")) == "vernier.models.earthdit.EarthDiT"
    allow_plain = bool(cfg.get("init_weights_allow_plain_earthdit", False))
    if allow_plain and not (
        plain_source
        and str(cfg.model.get("_target_")) == "vernier.models.fgn.FGNEarthDiT"
        and source.get("objective") == "regression"
        and source.model.get("fgn") is None
    ):
        raise ValueError("init_weights_allow_plain_earthdit requires plain EarthDiT regression -> FGNEarthDiT")
    source_fgn = (
        {"deterministic": True, "noise_enabled": False}
        if plain_source
        else OmegaConf.select(source, "model.fgn", default={})
    )
    current_fgn = OmegaConf.select(cfg, "model.fgn", default={})
    # explicit opt-in: stage 2 deliberately changes the (parameter-free, training-only) input_dropout of its det init
    allow_input_dropout = bool(cfg.get("init_weights_allow_input_dropout", False))
    add_decoder_noise = int(OmegaConf.select(cfg, "model.decoder_noise.channels", default=0) or 0) > 0 and not int(
        OmegaConf.select(source, "model.decoder_noise.channels", default=0) or 0
    )
    add_noise = not noise_enabled(source_fgn) and noise_enabled(current_fgn)
    remove_noise = noise_enabled(source_fgn) and not noise_enabled(current_fgn)
    promote = bool(OmegaConf.select(source, "model.fgn.deterministic", default=False)) and not bool(
        OmegaConf.select(cfg, "model.fgn.deterministic", default=False)
    )
    attach_pixel_decoder = bool(cfg.get("init_weights_attach_pixel_decoder", False))
    if attach_pixel_decoder and not (
        promote
        and not OmegaConf.select(source, "model.pixel_decoder")
        and OmegaConf.select(cfg, "model.pixel_decoder")
        and not OmegaConf.select(cfg, "model.conv_decoder")
        and OmegaConf.select(cfg, "model.fgn.pert") == "pix"
        and int(OmegaConf.select(cfg, "model.fgn.branch_depth", default=-1)) == 0
    ):
        raise ValueError(
            "init_weights_attach_pixel_decoder requires deterministic non-PixelDiT -> "
            "FGN PixelDiT with pert=pix and branch_depth=0"
        )
    enable_pixel_final_modulation = bool(cfg.get("init_weights_allow_pixel_final_modulation", False))
    if enable_pixel_final_modulation and not (
        promote
        and OmegaConf.select(source, "model.pixel_decoder")
        and not OmegaConf.select(source, "model.pixel_decoder.use_final_modulation", default=False)
        and OmegaConf.select(cfg, "model.pixel_decoder.use_final_modulation", default=False) is True
    ):
        raise ValueError(
            "init_weights_allow_pixel_final_modulation requires deterministic PixelDiT -> FGN, false -> true"
        )
    source_model = _canonical_decoder(cast(dict, OmegaConf.to_container(source.model, resolve=True)))
    current_model = _canonical_decoder(cast(dict, OmegaConf.to_container(cfg.model, resolve=True)))
    source_pyramid = PyramidConfig.parse(OmegaConf.select(source, "model.fgn.pyramid"))
    current_pyramid = PyramidConfig.parse(current_fgn.get("pyramid"))
    add_pyramid = (
        not (source_pyramid.enabled and source_pyramid.field_count)
        and current_pyramid.enabled
        and bool(current_pyramid.field_count)
    )
    # Explicit opt-in: SpAdaLN modulated by the HRRR forecast instead of the static fields. Only W_s
    # (surface_fusion) changes its input, so only it starts fresh; every other tensor transfers.
    swap_surface = bool(cfg.get("init_weights_allow_surface_source_swap", False))
    if swap_surface and not (
        noise_enabled(source_fgn)
        and noise_enabled(current_fgn)
        and str(source_fgn.get("mode", "spatial")) == "spatial"
        and str(current_fgn.get("mode", "spatial")) == "spatial"
        and (source_fgn.get("surface_source") or "static") == "static"
        and current_fgn.get("surface_source") == "hrrr"
    ):
        raise ValueError(
            "init_weights_allow_surface_source_swap requires a probabilistic spatial-mode (SpAdaLN) "
            "fgn.surface_source static -> hrrr transfer"
        )
    if allow_plain:
        source_model["_target_"] = current_model["_target_"]
        source_model["fgn"] = source_fgn
        # Parameter-free source regularization is replaced by the named ensemble policy.
        source_model.pop("dropout", None)
    add_qk = bool(cfg.get("init_weights_allow_qk_norm", False))
    if add_qk:
        if not (
            allow_plain
            and not source.model.get("qk_norm", False)
            and cfg.model.get("qk_norm") is True
            and cfg.model.get("qk_norm_type") == "rms"
        ):
            raise ValueError(
                "init_weights_allow_qk_norm requires explicit plain EarthDiT promotion with new RMS QK norms"
            )
        source_model["qk_norm"] = True
        source_model["qk_norm_type"] = "rms"
    diffs = [
        d
        for d in model_config_diffs(source_model, current_model)
        if not _tolerated_transfer_diff(d)
        and not fgn_transfer_diff(d[0], source_fgn, current_fgn)
        and not (enable_pixel_final_modulation and d[0] == "pixel_decoder.use_final_modulation")
        and not (allow_input_dropout and d[0].split(".")[0] == "input_dropout")
        and not (swap_surface and d[0] == "fgn.surface_source")
        and not (
            attach_pixel_decoder
            and (d[0] in ("conv_decoder", "pixel_decoder") or d[0].startswith(("conv_decoder.", "pixel_decoder.")))
        )
    ]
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
    # Multi-xt inputs are channel views of xt/hrrr, not new dataset children.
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

    def swapped(key: str) -> bool:
        return swap_surface and key.split(".")[0] == "surface_fusion"

    # The swapped static W_s is never loaded (its input width differs) and starts fresh.
    source_weights = {k: v for k, v in checkpoint["model"].items() if not swapped(k)}
    source_ema = {k: v for k, v in checkpoint["ema"].items() if not swapped(k)} if checkpoint.get("ema") else None
    states = [("model", source_weights, current)]
    if ema is not None and source_ema:
        states.append(("ema", source_ema, ema.shadow))
    for label, state, expected in states:
        # Every source weight must land. New frame embeddings may start fresh;
        # promoting a deterministic checkpoint additionally permits noise heads.
        # Missing backbone tensors are never silently initialized.
        extra = {k for k in expected if k not in state}
        removed = set(state) - set(expected)
        if any(
            not (attach_pixel_decoder and k.startswith("conv_decoders.")) and not (remove_noise and is_fgn_noise_key(k))
            for k in removed
        ) or any(
            not k.startswith("frame_embedder.")
            and not (add_noise and is_fgn_noise_key(k))
            and not (add_qk and _qk_norm_key(k))
            and not (attach_pixel_decoder and k.startswith("pixel_decoder."))
            and not (add_decoder_noise and _decoder_noise_key(k))
            and not (add_pyramid and k == "noise_pyramid.weight")
            and not swapped(k)
            for k in extra
        ):
            raise ValueError(f"forecast one-shot init_weights {label} keys/shapes differ; partial loading is disabled")
        if any(state[k].shape != expected[k].shape for k in state if k in expected):
            raise ValueError(f"forecast one-shot init_weights {label} keys/shapes differ; partial loading is disabled")
        if any(not torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
            raise ValueError(f"forecast one-shot init_weights {label} contains non-finite weights")
    fresh = [k for k in current if k not in source_weights]
    if enable_pixel_final_modulation:
        print(
            "[init_weights] enabling previously bypassed PixelDiT final RMSNorm/metadata modulation; predictions change"
        )
    if attach_pixel_decoder:
        print("[init_weights] replacing the deterministic decoder with a fresh PixelDiT decoder")
    # Key differences were validated above; retain every matching source tensor.
    if swap_surface:
        print("[init_weights] fgn.surface_source static -> hrrr: surface_fusion (W_s) starts fresh; all else transfers")
    model.load_state_dict({k: v for k, v in source_weights.items() if k in current}, strict=not fresh)
    if fresh:
        print(f"[init_weights] one-shot transfer: {len(fresh)} new frame/noise/QK/decoder-noise tensors start fresh")
    if add_qk:
        print("[init_weights] adding RMS QK normalization; source predictions are intentionally changed")
    if ema is not None:
        state = source_ema or model.state_dict()
        cur = model.state_dict()
        ema.shadow = {
            k: (state[k] if k in state else cur[k]).detach().to(v.device).clone() for k, v in ema.shadow.items()
        }
