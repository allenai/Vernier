"""Convert a checkpoint saved before the release into one this package loads.

    python -m vernier.convert_checkpoint OLD.pt NEW.pt vernier_det [key=value ...]

Checkpoints written by the code the paper was run with store a config with the old package and
model names and with options this package no longer has. The warm start (``init_weights``) reads
that stored config, so such a file is refused as it is.

The weights are copied unchanged. The stored config is replaced by the named release config (plus
the ``key=value`` overrides) after two checks:

1. every tensor loads strictly into the model that config builds;
2. the old config describes the same model and target: its ``model`` section, renamed and without
   the removed options (each must have had its one supported value), equals the new one, and so do
   the objective, the target definition, the station variables and the residual scale.

The optimizer and resume state are dropped unless ``--keep-optimizer``. The command prints the
SHA-256 of the new file and of its weights; the weights digest of the old and the new file must agree.

The config is also written as ``cfg.yaml`` beside the new file (unless one is there already), which
makes that folder a run folder the validator reads::

    python -m vernier.validate <folder of NEW.pt> val.rescore=NEW.pt
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

# The model's names in the code that wrote the old checkpoints. Its package name is read from the checkpoint.
_OLD_MODULE = "earth" + "dit"
_OLD_CLASS = "Earth" + "DiT"

# Options the old configs carry that this package removed, by section of the config. Each had one
# supported value here (``None``: any value, the option had no effect). ``_ANY_IF_DISABLED``: a block
# that is accepted when it is absent or its ``enabled`` is false.
_ANY_IF_DISABLED = object()
_REMOVED_OPTIONS: dict[tuple[str, ...], dict[str, Any]] = {
    ("model",): {
        "conditionals_attention": ("joint",),
        "pos_embed_type": ("rope_phys2d_1d",),
        "attention_type": ("joint_space_time",),
        "qk_norm": (False,),
        "qk_norm_type": (None,),
        "fuse_terrain_aef": (False,),
        "pixel_decoder": (None,),
        "alibi_time_to_space": None,
    },
    ("model", "conv_decoder"): {
        "coarse": ("token",),
        "smooth_px": (0,),
        "prior_gain": (False,),
        "static_bands": (1,),
        "psi_prior_bands": (True,),
        "psi_band_sigmas": ([],),
        "psi_use_static": (False,),
        "token_proj": (False,),
        "token_context": (False,),
        "phi_split": (True,),
    },
    ("model", "fgn"): {
        "deterministic": (False,),
        "pert": ("backbone",),
        "branch_depth": (None,),
        "injection": ("spatial_adaln",),
        "surface_norm": (None,),
        "target_inputs": (["xt"],),
        "global_adaln_inputs": ([], None),
        "surface_inputs": None,
        "pyramid": _ANY_IF_DISABLED,
    },
}
# Top-level keys that must agree between the old config and the release config.
_RECIPE_KEYS = ("objective", "target_mode", "residual_mode", "xt_source")
# Entries of the old file that are copied; the rest is optimizer and resume state.
_KEPT = ("step", "best_mse", "best_metric", "best_score", "val_set_version", "samples_seen")
_RESUME_STATE = ("optim", "train_state")


def stored_package(cfg: Any) -> str:
    """The top-level package a stored config's model target names, or ``""`` when it is this package or absent."""
    model = cfg.get("model") if isinstance(cfg, dict) else None
    target = str(model.get("_target_", "")) if isinstance(model, dict) else ""
    package = target.split(".", 1)[0]
    return "" if package == "vernier" else package


def rename(value: Any, package: str | None = None) -> Any:
    """``value`` with the old package, module and class names replaced, in strings and in dict keys.

    ``package`` is the old package name; by default the one the stored config's model target names."""
    if package is None:
        package = stored_package(value)
    if isinstance(value, str):
        if package and (value == package or value.startswith(package + ".")):
            value = "vernier" + value[len(package) :]
        return value.replace(_OLD_CLASS, "MSEncoder").replace(_OLD_MODULE, "ms_encoder")
    if isinstance(value, dict):
        return {rename(k, package): rename(v, package) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(rename(v, package) for v in value)
    return value


def old_model_config(saved_cfg: Any) -> dict:
    """The ``model`` section of an old stored config in today's terms: renamed, removed options dropped.

    Raises ``ValueError`` when a removed option had a value this package does not implement."""
    cfg = rename(OmegaConf.to_container(OmegaConf.create(saved_cfg), resolve=True))
    for path, options in _REMOVED_OPTIONS.items():
        node: Any = cfg
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            continue
        for key, allowed in options.items():
            if key not in node:
                continue
            value = node.pop(key)
            if allowed is None:
                continue
            if allowed is _ANY_IF_DISABLED:
                ok = not value or not value.get("enabled", False)
            else:
                ok = any(value == a for a in allowed)
            if not ok:
                raise ValueError(f"{'.'.join(path)}.{key}={value!r} was removed from this package: cannot convert")
    return cfg["model"]


def weights_digest(checkpoint: dict) -> str:
    """SHA-256 over the model and EMA tensors (names, shapes, dtypes and bytes), in key order."""
    h = hashlib.sha256()
    for part in ("model", "ema"):
        for name, tensor in sorted((checkpoint.get(part) or {}).items()):
            if not torch.is_tensor(tensor):
                continue
            t = tensor.detach().cpu().contiguous().reshape(-1)
            h.update(f"{part}/{name}/{tuple(tensor.shape)}/{t.dtype}".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def convert(checkpoint: dict, cfg: DictConfig, *, keep_optimizer: bool = False) -> dict:
    """The checkpoint with ``cfg`` as its stored config, after the checks of the module docstring."""
    from hydra.utils import instantiate

    from vernier.forecast_oneshot import _mean_std, model_config_diffs

    saved = checkpoint.get("cfg")
    if saved is None:
        raise ValueError("the checkpoint stores no config: nothing to check the release config against")
    source = OmegaConf.create(rename(OmegaConf.to_container(OmegaConf.create(saved), resolve=True)))
    current_model = OmegaConf.to_container(cfg.model, resolve=True)
    problems = [
        f"model.{key}: old={old!r} new={new!r}"
        for key, old, new in model_config_diffs(old_model_config(saved), current_model)
    ]
    for key in _RECIPE_KEYS:
        if OmegaConf.select(source, key) != OmegaConf.select(cfg, key):
            problems.append(f"{key}: old={OmegaConf.select(source, key)!r} new={OmegaConf.select(cfg, key)!r}")
    variables = list(cfg.dataset.datasets.stations.variables)
    old_variables = list(OmegaConf.select(source, "dataset.datasets.stations.variables") or [])
    if old_variables != variables:
        problems.append(f"station variables: old={old_variables} new={variables}")
    elif _mean_std(str(source.residual_stats_name), variables) != _mean_std(str(cfg.residual_stats_name), variables):
        problems.append(f"residual scale: old={source.residual_stats_name!r} new={cfg.residual_stats_name!r}")
    if problems:
        raise ValueError("the release config does not describe this checkpoint:\n  " + "\n  ".join(problems))

    model = instantiate(cfg.model)
    model.load_state_dict(checkpoint["model"], strict=True)
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    bad = [k for k, v in (checkpoint.get("ema") or {}).items() if shapes.get(k) != tuple(v.shape)]
    if bad:
        raise ValueError(f"EMA tensors do not match the model: {bad[:5]}")

    out = {"model": checkpoint["model"], "ema": checkpoint.get("ema") or {}}
    out["cfg"] = OmegaConf.to_container(cfg, resolve=True)
    for key in (*_KEPT, *(_RESUME_STATE if keep_optimizer else ())):
        if key in checkpoint:
            out[key] = checkpoint[key]
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("source", type=Path, help="checkpoint to convert")
    parser.add_argument("target", type=Path, help="file to write")
    parser.add_argument("config", help="release config the checkpoint corresponds to, e.g. vernier_det")
    parser.add_argument("overrides", nargs="*", help="key=value overrides of that config")
    parser.add_argument("--keep-optimizer", action="store_true", help="keep the optimizer and resume state")
    args = parser.parse_args(argv)
    if args.target.exists() and args.target.samefile(args.source):
        parser.error("the target must be a different file from the source")

    from vernier.train import load_cfg

    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    cfg = load_cfg(list(args.overrides), args.config)
    converted = convert(checkpoint, cfg, keep_optimizer=args.keep_optimizer)
    before = weights_digest(checkpoint)
    tmp = args.target.with_name(args.target.name + ".tmp")
    torch.save(converted, tmp)
    after = weights_digest(torch.load(tmp, map_location="cpu", weights_only=False))
    if after != before:
        tmp.unlink()
        raise RuntimeError(f"weights changed in the written file: {before} -> {after}")
    os.replace(tmp, args.target)
    cfg_path = args.target.with_name("cfg.yaml")
    if not cfg_path.exists():
        OmegaConf.save(cfg, cfg_path)  # unresolved, as the trainer saves a run's config
    print(f"wrote {args.target} (config {args.config}{''.join(' ' + o for o in args.overrides)})")
    print(f"weights sha256 {after} (same as the source)")
    print(f"file    sha256 {_file_sha256(args.target)}")


if __name__ == "__main__":
    main()
