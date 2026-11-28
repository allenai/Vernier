"""Temperature targets around a detached temperature mean, alongside the detached wind mean.

The loader residualizes all four variables together before taking channel views.
Inputs and predictions have different rulers: temperature xt inputs use the HRRR
absolute z-score; output corrections use the station residual scale. In particular
the encoded bicubic baseline is -residual_mean/residual_std, not necessarily zero.

The temperature mean is bicubic HRRR (``phys_head.temperature_mean=bicubic``, default) or
the calibrated thermo lapse prior (``=prior``, the ``prior.thermo`` knobs; vernier/physics/
thermo.py). The prior enters as ONE physical shift d = prior - bicubic [K], added to the
input (d / sigma_hrrr) and to the encoded baseline (d / sigma_residual): the delivered
temperature is prior + sigma_residual * correction. With the prior off d is never formed,
so the bicubic mode is unchanged bit for bit.
"""

from copy import deepcopy

import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict

VARIABLES = ["u10", "v10", "t2m", "td"]
TEMPERATURES = VARIABLES[2:]


def apply_temperature_targets(cfg):
    """Idempotent opt-in surgery, before model adaptation / phys-head validation."""
    mode = OmegaConf.select(cfg, "phys_head.temperature_mode")
    if mode is None:
        return
    if mode not in ("single_xt", "multi_xt"):
        raise ValueError("phys_head.temperature_mode must be null, single_xt, or multi_xt")
    if str(cfg.get("residual_mode")) != "bicubic":
        raise ValueError("Temperature means require residual_mode=bicubic")
    if OmegaConf.select(cfg, "flex_joint.enabled", default=False):
        raise ValueError("Temperature targets are not yet supported by the separate FlexJoint corrector")
    if mode == "multi_xt" and (OmegaConf.select(cfg, "model.pixel_decoder") or cfg.get("unet")):
        raise ValueError("multi_xt requires regular MSEncoder decoding (no PixelDiT)")
    with open_dict(cfg):
        cfg.dataset.datasets.stations.variables = VARIABLES
        cfg.dataset.datasets.hrrr.data_vars.lr = VARIABLES
        cfg.hrrr_cond_vars = [v for v in cfg.get("hrrr_cond_vars", []) if v not in TEMPERATURES]
        cfg.output_channels = 4 if mode == "single_xt" else 2
        cfg.sizes.xt_size[0] = cfg.output_channels
        cfg.sizes.hrrr_size[0] = cfg.output_channels
        if "hrrr_cond_size" in cfg.sizes:
            cfg.sizes.hrrr_cond_size[0] = len(cfg.hrrr_cond_vars)
        cfg.val.var_names = VARIABLES if mode == "single_xt" else VARIABLES[:2]
        if mode == "multi_xt" and "xt_temp" not in cfg.model.inputs:
            if "nodes" not in cfg.model:
                raise ValueError("multi_xt requires regular MSEncoder decoding")
            for src, dst in (("xt", "xt_temp"), ("hrrr", "hrrr_temp")):
                original = cfg.model.inputs[src]
                view = deepcopy(OmegaConf.to_container(original, resolve=False))
                assert isinstance(view, dict)
                # Same grid and patch, independent embedder/backbone stream/head.
                view.update(source_stream=src, source_channels=[2, 3])
                cfg.model.inputs[dst] = view
                original.source_channels = [0, 1]
                node_name, node = next((k, v) for k, v in cfg.model.nodes.items() if src in v.get("inputs", []))
                new_node = deepcopy(OmegaConf.to_container(node, resolve=False))
                assert isinstance(new_node, dict)
                new_node["inputs"] = [dst]
                cfg.model.nodes[f"{node_name}_temp"] = new_node
                cfg.model.streams.append(f"{node_name}_temp")
            temp_node = next(k for k, v in cfg.model.nodes.items() if "xt_temp" in v.get("inputs", []))
            cfg.model.outputs.append({"stream_idx": list(cfg.model.streams).index(temp_node), "out_channels": 2})
        if mode == "multi_xt" and OmegaConf.select(cfg, "fgn.enabled", default=False):
            cfg.fgn.target_inputs = ["xt", "xt_temp"]
            # Also adapt resolved configs/checkpoints lacking the interpolation.
            cfg.model.fgn.target_inputs = ["xt", "xt_temp"]


def temperature_spec(cfg):
    mode = OmegaConf.select(cfg, "phys_head.temperature_mode")
    if mode is None:
        return None
    from vernier.data.transforms import _mean_std

    mean, std = _mean_std(str(cfg.residual_stats_name), TEMPERATURES)
    hrrr_mean, hrrr_std = _mean_std(str(cfg.dataset.datasets.hrrr.name), TEMPERATURES)
    mean_kind = str(OmegaConf.select(cfg, "phys_head.temperature_mean", default="bicubic"))
    return {
        "mode": mode,
        "mean": mean,
        "std": std,
        "hrrr_mean": hrrr_mean,  # the HRRR input z-space of t2m/td (the xt temperature features)
        "hrrr_std": hrrr_std,
        "mean_kind": mean_kind,
    }


def temperature_shift(spec, batch, cond_streams, pin=None):
    """Thermo prior minus bicubic HRRR in physical K, or None for a bicubic mean.

    ``pin`` reuses the physics head's already prepared inputs.
    """
    import torch

    ps = spec["prior_spec"]
    if not ps.get("thermo_prior_vars"):
        return None
    from vernier.train import prior_physics_inputs, thermo_prior_fields

    if pin is None:
        pin = prior_physics_inputs(ps, batch, cond_streams, ps["cfg"])
    with torch.no_grad():
        fields = thermo_prior_fields(ps, batch, pin)
        return torch.stack([fields[v][0] - fields[v][1] for v in TEMPERATURES], dim=1).float()


def temperature_input(spec, cond, hw, shift=None):
    """Absolute HRRR z-features of the temperature mean at the target frame, kept detached:
    bicubic HRRR, plus the thermo prior's ``shift`` [K] in HRRR z-units when given."""
    from vernier.data.fm_loader import select_frames

    temp = spec["temperature"]
    x = cond["hrrr_temp"] if temp["mode"] == "multi_xt" else cond["hrrr"][:, 2:4]
    x = select_frames(x, 1, spec["prior_spec"].get("ref_frame")).float()
    b, c, t, h, w = x.shape
    x = F.interpolate(x.reshape(b, c * t, h, w), size=hw, mode="bicubic", align_corners=False).reshape(b, c, t, *hw)
    if shift is not None:
        x = x + shift / x.new_tensor(temp["hrrr_std"]).view(1, 2, 1, 1, 1)
    return x


def temperature_base(spec, like, shift=None):
    """Encode the temperature mean using the actual target stats: zero physical residual
    (bicubic), or the thermo prior's ``shift`` [K] when given."""
    temp = spec["temperature"]
    mean, std = (like.new_tensor(temp[k]).view(1, 2, 1, 1, 1) for k in ("mean", "std"))
    base = (-mean / std).expand_as(like)
    return base if shift is None else base + shift.to(like.dtype) / std


def primary_scales(spec, cfg):
    """Physical scales in primary output order, including extra-variable S2 heads."""
    from vernier.data.transforms import _mean_std

    variables = list(spec["pred_vars"])
    # The wind codec and temperature codec are authoritative when present; the stats file only fills the rest.
    # S2's extra-vars layout is [t2m, td, u10, v10], not wind-first; generic channel names keep wind first.
    wind = ("u10", "v10") if {"u10", "v10"} <= set(variables) else tuple(variables[:2])
    scales = dict(zip(wind, spec["head"].resid_std))
    temp = spec.get("temperature")
    if temp and temp["mode"] == "single_xt":
        scales.update(zip(TEMPERATURES, temp["std"]))
    rest = [v for v in variables if v not in scales]
    if rest:
        scales.update(zip(rest, _mean_std(str(cfg.residual_stats_name), rest)[1]))
    return tuple(float(scales[v]) for v in variables)


def wind_channels(x):
    """Wind-only boundary for physics/DivCurl, with or without an ensemble axis."""
    return x.narrow(x.ndim - 4, 0, 2)
