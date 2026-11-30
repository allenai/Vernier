"""Strict checkpoint loading and the training predictor, with explicit member latents."""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from vernier.data.dummy import noise_stream_names, split_batch
from vernier.phys_head import build_phys_head_spec, predict_phys_head


def resize_inputs(cfg, size):
    """Rebuild nonpersistent geometry buffers; learned parameter shapes stay fixed."""
    primary = next(iter(cfg.model.inputs.values()))
    original = int(primary.size[-1])
    if size == original:
        return
    if str(cfg.model.get("rope_calibration", "fixed")) == "banded":
        raise ValueError("Larger tiles with banded RoPE need explicit preservation of its training wavelength ladder")
    resolution = list(primary.resolution)
    for name, inp in cfg.model.inputs.items():
        patches = [
            node.patch
            for node in cfg.model.nodes.values()
            if node.get("type") == "patchify" and name in node.get("inputs", [])
        ]
        for axis in (1, 2):
            patch = math.lcm(*(int(p[axis]) for p in patches)) if patches else 1
            pixels = size * float(resolution[axis]) / float(inp.resolution[axis])
            inp.size[axis + 1] = math.ceil(pixels / patch) * patch
    if int(next(iter(cfg.model.inputs.values())).size[-1]) != size:
        raise ValueError("Tile size must be divisible by the primary patch size")
    # Keep target_res_px: it selects the TRAINING physics calibration row.
    # Runtime geometry comes solely from the resized model inputs.


def ensemble_shaped(result: dict) -> dict:
    """A :func:`predict_phys_head` result with the member axis in front, also for a deterministic
    checkpoint: ``final_z`` / ``delta_z`` / ``delta`` / ``finals[*]`` become ``(1, B, C, T, H, W)`` and
    ``u_final`` ``(1, B, T, H, W)``; an ensemble result (already ``(K, B, ...)``) is returned unchanged."""
    if torch.is_tensor(result.get("final_z")) and result["final_z"].ndim == 6:
        return result
    out = dict(result)
    for key in ("final_z", "delta_z", "delta"):
        if torch.is_tensor(out.get(key)) and out[key].ndim == 5:
            out[key] = out[key].unsqueeze(0)
    out["finals"] = {k: v.unsqueeze(0) if torch.is_tensor(v) and v.ndim == 5 else v for k, v in out["finals"].items()}
    if "corrections" in out:
        out["corrections"] = {
            k: v.unsqueeze(0) if torch.is_tensor(v) and v.ndim == 5 else v for k, v in out["corrections"].items()
        }
    out["u_final"] = tuple(v.unsqueeze(0) if torch.is_tensor(v) and v.ndim == 4 else v for v in out["u_final"])
    return out


def load_checkpoint_snapshot(checkpoint):
    """Pin weights, configuration and digest to one open file, even for a ``last.pt`` that is being replaced."""
    with Path(checkpoint).open("rb") as source:
        saved = torch.load(source, map_location="cpu", weights_only=False)
        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {**{k: saved[k] for k in ("cfg", "model", "ema", "step") if k in saved}, "checkpoint_sha256": digest}


def set_data_paths(cfg, paths):
    """Point dataset children at the caller's stores: ``paths`` is ``{child: path}``. A child whose saved path
    is the saved path of a named child (``hrrr_cond`` reads the HRRR store) follows it unless named itself."""
    children = cfg.dataset.datasets
    unknown = sorted(set(paths) - set(children))
    if unknown:
        raise ValueError(f"Unknown data child(ren) {unknown}; this checkpoint has {sorted(children)}")
    saved = {name: child.get("path") for name, child in children.items()}
    for name, path in paths.items():
        children[name].path = str(path)
        for other, old in saved.items():
            if other not in paths and old is not None and old == saved[name]:
                children[other].path = str(path)


class Predictor:
    """A checkpoint's model, physics spec and config, at the trained tile size or at ``size`` px.

    ``checkpoint`` is a ``.pt`` file written by the trainer: it holds the weights, the EMA weights and the
    resolved run config. ``paths`` (``{child: path}``) names the stores the dataset children read."""

    def __init__(self, checkpoint, size=None, device="cuda", ema=True, paths=None, snapshot=None):
        from vernier.prior_spec import build_prior_spec
        from vernier.train import _stream_variables

        saved = snapshot if snapshot is not None else load_checkpoint_snapshot(checkpoint)
        self.checkpoint_sha256 = saved["checkpoint_sha256"]
        cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(saved["cfg"]), resolve=True))
        assert isinstance(cfg, DictConfig)
        self.cfg = cfg
        # Vernier-Det (one field, K = 1) and Vernier-Prob (K members) share this predictor.
        self.ensemble = bool(OmegaConf.select(cfg, "fgn.enabled", default=False))
        if cfg.get("objective") != "regression" or OmegaConf.select(cfg, "phys_head.variant") != "physics_mean":
            raise ValueError("Expected a regression checkpoint with phys_head.variant=physics_mean")
        if not str(cfg.dataset.datasets.hrrr._target_).endswith("ForecastZarrDataset"):
            raise ValueError("Expected a checkpoint conditioned on HRRR forecasts")
        set_data_paths(cfg, dict(paths or {}))
        self.trained_size = int(next(iter(cfg.model.inputs.values())).size[-1])
        self.size = int(size if size is not None else self.trained_size)
        if self.size <= 0:
            raise ValueError("Tile size must be positive")
        resize_inputs(cfg, self.size)
        self.device = torch.device(device)
        self.model = instantiate(cfg.model).to(self.device).eval()
        self.model.load_state_dict(saved["model"], strict=True)
        if ema:
            if not saved.get("ema"):
                raise ValueError("Checkpoint has no EMA weights; pass ema=False (--no-ema) explicitly")
            result = self.model.load_state_dict(saved["ema"], strict=False)
            allowed_missing = {k for k, v in self.model.state_dict().items() if not v.is_floating_point()}
            if result.unexpected_keys or set(result.missing_keys) - allowed_missing:
                raise ValueError(f"Incomplete EMA weights: {result}")
        self.noise = noise_stream_names(self.model)
        stream_vars = _stream_variables(cfg, self.model)
        self.variables = [v for s in self.noise for v in stream_vars[s][: self.model.input_configs[s].size[0]]]
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("Output streams contain duplicate variables")
        if any(self.model.input_configs[s].size[1] != 1 for s in self.noise):
            raise ValueError("Each requested product must have one output frame")
        self.spec = build_phys_head_spec(
            cfg, build_prior_spec(cfg, self.model, stream_vars, self.noise, self.device), self.model
        )
        self.ref_frame = cfg.data.get("ref_frame")
        self.frames = max(int(c.size[1]) for c in self.model.input_configs.values())
        self.step = int(saved.get("step", 0))
        print(f"[checkpoint] {checkpoint}: step={self.step}, sha256={self.checkpoint_sha256}", flush=True)
        self.rank = int(getattr(self.model, "fgn_rank", 0))  # 0 on a deterministic checkpoint (no latents)
        self.derived = ["wind_speed"] if {"u10", "v10"} <= set(self.variables) else []

    @torch.no_grad()
    def batch(self, samples, latents, dropout_context=None):
        """The ordinary forward on tiles: ``samples`` from :class:`~vernier.inference.data.TileReader`, ``latents``
        ``(K, 1, rank)`` shared by the tiles. Returns the :func:`predict_phys_head` result with the member axis in
        front (``final_z`` ``(K, B, C, T, H, W)`` in residual z-space, ``u_final`` the wind [m/s]) and the batch."""
        batch = {k: torch.stack([s[k] for s in samples]).to(self.device) for k in samples[0]}
        latents = latents.expand(-1, len(samples), -1)
        targets, _, meta, cond = split_batch(batch, self.model)
        noise = self.ensemble and bool(getattr(self.model, "fgn_noise_enabled", True))
        result = predict_phys_head(
            self.model,
            targets,
            meta,
            cond,
            batch,
            self.spec,
            amp=self.device.type == "cuda",
            num_members=len(latents) if self.ensemble else 1,
            z=latents.to(self.device) if noise else None,
            dropout_context=dropout_context if self.ensemble else None,
        )
        return ensemble_shaped(result), batch

    def add_derived(self, fields):
        """Append the nonlinear variables (wind speed), computed per member from u and v. ``fields`` has the
        variable axis third from the end."""
        if not self.derived:
            return fields
        axis = fields.ndim - 3
        speed = np.hypot(
            np.take(fields, self.variables.index("u10"), axis=axis),
            np.take(fields, self.variables.index("v10"), axis=axis),
        )
        return np.concatenate([fields, np.expand_dims(speed, axis)], axis=axis)
