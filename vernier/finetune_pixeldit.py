"""Explicit EMA-to-decoder transfer and two-stage fine-tuning.

Run with ``python -m vernier.finetune_pixeldit --checkpoint SOURCE.pt --run-name NAME``.
Add ``--qk-norm rms`` for the backbone QK ablation. Source hyperparameters are
preserved; only the decoder, fine-tuning schedule and run identity change.
``--decoder conv`` replaces only the unpatchify convolution and keeps the
pretrained final RMSNorm and metadata-conditioned shift/scale in the forward.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from vernier.forecast_oneshot import fgn_transfer_diff, load_oneshot_weights, model_config_diffs, validate_oneshot
from vernier.models.earthdit import RMSNorm
from vernier.models.fgn import is_fgn_noise_key


def build_config(
    source, checkpoint, run_name, *, qk_norm="none", decoder="pixeldit", decoder_steps=500, joint_steps=2500
):
    """Use today's trainer defaults, retaining the source's resolved recipe."""
    from vernier.train import load_cfg

    if qk_norm not in ("none", "rms") or decoder_steps < 0 or joint_steps < 1:
        raise ValueError("Expected qk_norm=none|rms, decoder_steps>=0 and joint_steps>=1")
    if decoder not in ("pixeldit", "conv"):
        raise ValueError("Expected decoder=pixeldit|conv")
    source = OmegaConf.create(source)
    validate_oneshot(source)
    if not source.fgn.get("forecast_oneshot") or source.model.get("pixel_decoder"):
        raise ValueError("Source must be a forecast FGN checkpoint without PixelDiT")
    if decoder == "conv" and source.model.get("conv_decoder") is not None:
        raise ValueError("Conv replacement requires a source with the original unpatchify head")
    if source.model.get("qk_norm", False):
        raise ValueError("Source already has QK norm; use an unnormalized source for this ablation")
    if source.model.fgn.get("pert", "backbone") != "backbone" or len(source.model.outputs) != 1:
        raise ValueError("Source must have backbone perturbation and a single output")
    current = load_cfg([], config_name="fgn_forecast_oneshot")
    OmegaConf.set_struct(current, False)
    cfg = OmegaConf.merge(current, source)
    assert isinstance(cfg, DictConfig)
    OmegaConf.set_struct(cfg, False)
    # This is a new run: select with today's YAML criteria, not the source's score.
    cfg.checkpoint_selection = current.checkpoint_selection
    cfg.trainer.best_metric = None
    # Keep the source model exact: newer nonempty defaults must not change it.
    cfg.model = OmegaConf.to_container(source.model, resolve=True)
    if source.model.fgn.get("deterministic", False):
        # A deterministic pretrain has no latent weights. Introduce the normal
        # small, nonzero FGN heads; all existing backbone weights transfer.
        cfg.fgn.deterministic = cfg.model.fgn.deterministic = False
        cfg.fgn.noise_enabled = cfg.model.fgn.noise_enabled = True
        cfg.fgn.num_train_ensemble_members = 2
        cfg.fgn.station_loss = "fair_crps"
        cfg.fgn.divcurl = "mean"
        cfg.val.crps_members = 4
        cfg.test.crps_members = 4
    if source.model.get("conv_decoder") is not None:
        cfg.model.conv_decoder = None
    if decoder == "conv":
        cfg.model.pixel_decoder = None
        cfg.model.conv_decoder = dict(hidden=64, skip_inputs=[], skip_mode="concat")
    else:
        cfg.model.pixel_decoder = dict(
            embed_dim=128,
            depth=4,
            patch=1,
            num_heads=2,
            attn_kernel=9,
            mlp_ratio=4,
            adaln_mode="bilinear_dw",
            na_backend="natten",
            qk_norm=False,
            activation_checkpointing=True,
            checkpoint_separate_blocks=True,
        )
    if qk_norm == "rms":
        cfg.model.qk_norm = True
        cfg.model.qk_norm_type = "rms"
    cfg.init_weights = None
    cfg.load_dir = None
    cfg.run_name = run_name
    cfg.wandb_name = run_name
    cfg.trainer.max_steps = decoder_steps + joint_steps
    cfg.optim.warmup_steps = min(100, max(1, decoder_steps + joint_steps - 1))
    cfg.finetune_pixeldit = dict(
        checkpoint=str(Path(checkpoint).resolve()),
        source_weights="ema",
        decoder_steps=decoder_steps,
        backbone_lr_scale=0.1,
        joint_warmup_steps=100,
    )
    validate_oneshot(cfg)
    return cfg


def transfer_ema(model, payload, cfg):
    """Transfer old EMA tensors; permit only new decoder, QK and opt-in FGN weights."""
    if not payload.get("cfg") or not payload.get("ema"):
        raise ValueError("A complete source checkpoint with cfg and EMA is required")
    source = OmegaConf.create(payload["cfg"])
    old_model = instantiate(source.model)
    # Strictly check raw weights too: a malformed source is never shape-filtered.
    old_model.load_state_dict(payload["model"], strict=True)
    old_model.load_state_dict(payload["ema"], strict=True)
    source_model = OmegaConf.to_container(source.model, resolve=True)
    target_model = OmegaConf.to_container(cfg.model, resolve=True)
    diffs = model_config_diffs(source_model, target_model)
    from vernier.fgn_mode import noise_enabled

    add_noise = not noise_enabled(source.model.fgn) and noise_enabled(cfg.model.fgn)
    replace_conv = source.model.get("conv_decoder") is not None and cfg.model.get("conv_decoder") is None
    add_conv = source.model.get("conv_decoder") is None and cfg.model.get("conv_decoder") is not None
    pixel = cfg.model.get("pixel_decoder") is not None
    if pixel == (cfg.model.get("conv_decoder") is not None):
        raise ValueError("Fine-tuning requires exactly one new PixelDiT or conv decoder")
    decoder_prefix = "pixel_decoder." if pixel else "conv_decoders."
    allowed = {"pixel_decoder", "qk_norm", "qk_norm_type"}
    if replace_conv or add_conv:
        allowed.add("conv_decoder")
    if any(
        key.split(".")[0] not in allowed and not fgn_transfer_diff(key, source.model.fgn, cfg.model.fgn)
        for key, _, _ in diffs
    ):
        raise ValueError(f"Unrelated model change during PixelDiT transfer: {diffs}")
    if source.model.get("pixel_decoder") or source.model.get("qk_norm", False):
        raise ValueError("Expected an original decoder with QK norm disabled")
    if cfg.model.get("qk_norm", False) and cfg.model.get("qk_norm_type") != "rms":
        raise ValueError("Only QK RMSNorm may be added")
    # Reuse semantic guards for channel order, normalization and residual units.
    semantic_cfg = copy.deepcopy(cfg)
    semantic_cfg.model = source_model
    load_oneshot_weights(old_model, None, {**payload, "model": payload["ema"]}, semantic_cfg)
    old = payload["ema"]
    new = model.state_dict()
    qk_keys = {
        name + ".weight"
        for name, module in model.named_modules()
        if isinstance(module, RMSNorm)
        and any(part in ("q_norms", "k_norms", "q_norm", "k_norm") for part in name.split("."))
    }
    added = set(new) - set(old)
    removed = set(old) - set(new)
    if any(not (replace_conv and k.startswith("conv_decoders.")) for k in removed) or any(
        not k.startswith(decoder_prefix) and k not in qk_keys and not (add_noise and is_fgn_noise_key(k)) for k in added
    ):
        raise ValueError("Unexpected missing/added checkpoint tensors")
    for key, value in old.items():
        if key in removed:
            continue
        if value.shape != new[key].shape or (value.is_floating_point() and not torch.isfinite(value).all()):
            raise ValueError(f"Invalid source EMA tensor: {key}")
    for key in added & qk_keys:
        if not torch.equal(new[key], torch.ones_like(new[key])):
            raise ValueError(f"New QK scale must start at one: {key}")
    model.load_state_dict({k: old[k] if k in old else v for k, v in new.items()}, strict=True)
    return dict(
        source_step=int(payload.get("step", 0)),
        source_weights="ema",
        transferred_tensors=len(set(old) & set(new)),
        new_tensors=sorted(added),
        removed_decoder_tensors=sorted(removed),
        model_differences=diffs,
    )


def build_direct_config(source, checkpoint, run_name, *, batch_size=120, world_size=8, decoder="pixeldit"):
    """Direct replacement with absolute LRs and a 4.2M-example adaptation budget."""
    if batch_size < 1 or world_size < 1:
        raise ValueError("batch_size and world_size must be positive")
    ratio = 1200 / (batch_size * world_size)

    def steps(n):
        return max(1, round(n * ratio))

    decoder_steps, hold, decay = (steps(n) for n in (500, 2000, 1000))
    cfg = build_config(
        source, checkpoint, run_name, decoder=decoder, decoder_steps=decoder_steps, joint_steps=hold + decay
    )
    cfg.batch_size = cfg.trainer.batch_size = batch_size
    cfg.model.qk_norm = False
    cfg.model.qk_norm_type = None
    cfg.trainer.save_every = 1000
    cfg.trainer.ephemeral_save_every = 100
    cfg.optim.lr = 2e-4
    cfg.optim.lr_scaling = "none"
    cfg.optim.warmup_steps = steps(100)
    cfg.finetune_pixeldit.backbone_lr_scale = 0.5
    cfg.finetune_pixeldit.joint_warmup_steps = steps(200)
    cfg.finetune_pixeldit.direct_lr = dict(
        warmup_steps=steps(100), hold_steps=hold, decay_steps=decay, peak_lr=2e-4, min_lr=2e-5
    )
    cfg.val_schedule = [[500, 100], [None, 200]]
    # Packed K=4 validation batch; avoid the historical B150 -> 75 divisibility error.
    members = int(cfg.val.crps_members)
    cfg.val.batch_size = max(members, (batch_size // 2 // members) * members)
    return cfg


class FineTunePixelDiT:
    """Static-DDP-safe update freezing; all policy lives outside the trainer."""

    def __init__(self, model, cfg, *, resume=False):
        self.spec = cfg.finetune_pixeldit
        self.decoder_steps = int(self.spec.decoder_steps)
        self.backbone_scale = float(self.spec.backbone_lr_scale)
        self.joint_warmup = int(self.spec.joint_warmup_steps)
        self.continuation_lr = self.spec.get("continuation_lr")
        self.direct_lr = self.spec.get("direct_lr")
        if self.direct_lr:
            s = self.direct_lr
            if self.continuation_lr or not 0 < int(s.warmup_steps) <= self.decoder_steps:
                raise ValueError("Direct schedule needs a decoder warmup and no continuation schedule")
            if min(int(s.hold_steps), int(s.decay_steps)) < 1 or (
                self.decoder_steps + int(s.hold_steps) + int(s.decay_steps) != cfg.trainer.max_steps
            ):
                raise ValueError("Direct schedule stages must total max_steps")
            if not 0 < float(s.min_lr) <= float(s.peak_lr) < float("inf"):
                raise ValueError("Direct schedule needs finite 0 < min_lr <= peak_lr")
        if self.continuation_lr:
            schedule = self.continuation_lr
            durations = [int(schedule[k]) for k in ("warmup_steps", "hold_steps", "decay_steps")]
            if any(n < 1 for n in durations) or sum(durations) != cfg.trainer.max_steps or self.decoder_steps:
                raise ValueError("Continuation needs positive warmup/hold/decay totaling max_steps and no frozen stage")
            if not 0 < float(schedule.min_lr) <= float(schedule.peak_lr) < float("inf"):
                raise ValueError("Continuation requires finite 0 < min_lr <= peak_lr")
        if self.decoder_steps < 0 or not math.isfinite(self.backbone_scale) or self.backbone_scale <= 0:
            raise ValueError("Invalid fine-tuning schedule")
        if self.joint_warmup < 1 or (model.pixel_decoder is None and not model.conv_decoders):
            raise ValueError("Fine-tuning needs a PixelDiT or conv decoder and a positive joint warmup")
        if cfg.get("init_weights"):
            raise ValueError("Use finetune_pixeldit.checkpoint, not init_weights")
        if not resume:
            payload = torch.load(self.spec.checkpoint, map_location="cpu", weights_only=False)
            report = transfer_ema(model, payload, cfg)
            print("[finetune_pixeldit] " + json.dumps(report), flush=True)
        # Retain the bypassed convolution's state for checkpoint compatibility.
        model.unpatchify_modules.requires_grad_(False)
        if model.pixel_decoder is not None:
            # TODO: Temporary, conditional on the b82e749c final-conditioning
            # experiment. The opt-in keeps pretrained final layers active in
            # the backbone LR group; otherwise PixelDiT still bypasses them.
            if not model.pixel_decoder_use_final_modulation:
                model.final_norms.requires_grad_(False)
                model.final_modulations.requires_grad_(False)
            self.decoder = list(model.pixel_decoder.parameters())
        else:
            # Conv replaces only unpatchify. The pretrained final RMSNorm and
            # metadata shift/scale stay active and join the backbone LR group:
            # frozen updates in stage 1, then the smaller joint-stage LR.
            self.decoder = list(model.conv_decoders.parameters())
        decoder_ids = {id(p) for p in self.decoder}
        self.backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in decoder_ids]

    def parameter_groups(self):
        return [
            {"params": self.decoder, "finetune_role": "decoder"},
            {"params": self.backbone, "finetune_role": "backbone"},
        ]

    def set_lr(self, optimizer, lr, step):
        if self.direct_lr:
            s = self.direct_lr
            peak, floor = float(s.peak_lr), float(s.min_lr)
            if step < int(s.warmup_steps):
                lr = peak * (step + 1) / int(s.warmup_steps)
            elif step < self.decoder_steps + int(s.hold_steps):
                lr = peak
            else:
                progress = min(1.0, (step - self.decoder_steps - int(s.hold_steps) + 1) / int(s.decay_steps))
                lr = floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
        if self.continuation_lr:
            schedule = self.continuation_lr
            warmup, hold, decay = (int(schedule[k]) for k in ("warmup_steps", "hold_steps", "decay_steps"))
            peak, floor = float(schedule.peak_lr), float(schedule.min_lr)
            if step < warmup:
                lr = peak * (step + 1) / warmup
            elif step < warmup + hold:
                lr = peak
            else:
                progress = min(1.0, (step - warmup - hold + 1) / decay)
                lr = floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = lr * (self.backbone_scale if group["finetune_role"] == "backbone" else 1.0)
            return lr  # actual decoder LR, without the trainer's global-batch scaling
        ramp = min(1.0, max(0, step - self.decoder_steps + 1) / self.joint_warmup)
        for group in optimizer.param_groups:
            scale = self.backbone_scale * ramp if group["finetune_role"] == "backbone" else 1.0
            group["lr"] = lr * scale if step >= self.decoder_steps or group["finetune_role"] == "decoder" else 0.0
        return lr

    def before_clip(self, step):
        if step < self.decoder_steps:
            for param in self.backbone:
                # None also suppresses Adam moments and decoupled weight decay.
                param.grad = None


def build_continuation_config(source, checkpoint, run_name, output_dir, *, backbone_lr_scale=0.5):
    """A new 3000-step run retaining the learned PixelDiT and disabling backbone QK norm."""
    cfg = OmegaConf.create(source)
    OmegaConf.set_struct(cfg, False)
    if not cfg.get("finetune_pixeldit") or not cfg.model.get("pixel_decoder"):
        raise ValueError("Continuation requires an existing PixelDiT fine-tune")
    cfg.model.qk_norm = False
    cfg.model.qk_norm_type = None
    cfg.run_name = cfg.wandb_name = run_name
    cfg.init_weights = None
    cfg.load_dir = str(Path(output_dir).resolve())
    cfg.trainer.max_steps = 3000
    cfg.finetune_pixeldit.decoder_steps = 0
    cfg.finetune_pixeldit.backbone_lr_scale = backbone_lr_scale
    cfg.finetune_pixeldit.continuation_lr = dict(
        warmup_steps=200, hold_steps=1800, decay_steps=1000, peak_lr=2e-4, min_lr=2e-5
    )
    cfg.finetune_pixeldit.continuation_checkpoint = str(Path(checkpoint).resolve())
    # Validation and sample counters are relative to this new adaptation stage.
    cfg.val_schedule = [[500, 100], [2000, 200], [None, 500]]
    validate_oneshot(cfg)
    return cfg


def migrate_continuation(payload, cfg):
    """Keep raw weights, EMA and named Adam moments; remove only backbone QK scales.

    Reset the run step/sample/best counters, NOT Adam's per-parameter step counters.
    Latest-only RNG sidecars cannot be paired with an earlier best checkpoint.
    """
    source = OmegaConf.create(payload["cfg"])
    diffs = model_config_diffs(OmegaConf.to_container(source.model), OmegaConf.to_container(cfg.model))
    if any(key not in ("qk_norm", "qk_norm_type") for key, _, _ in diffs) or cfg.model.get("qk_norm"):
        raise ValueError(f"Continuation may only disable backbone QK normalization: {diffs}")
    old_model, new_model = instantiate(source.model), instantiate(cfg.model)
    old_model.load_state_dict(payload["model"], strict=True)
    old_model.load_state_dict(payload["ema"], strict=True)
    old_policy = FineTunePixelDiT(old_model, source, resume=True)
    new_policy = FineTunePixelDiT(new_model, cfg, resume=True)
    old_sd, target_sd = payload["model"], new_model.state_dict()
    allowed = {
        name + ".weight"
        for name, module in old_model.named_modules()
        if not name.startswith("pixel_decoder.")
        and isinstance(module, (RMSNorm, torch.nn.RMSNorm))
        and any(part in name.split(".") for part in ("q_norms", "k_norms", "q_norm", "k_norm"))
    }
    removed = set(old_sd) - set(target_sd)
    if set(target_sd) - set(old_sd) or not removed <= allowed:
        raise ValueError("Checkpoint migration would change parameters other than backbone QK scales")
    migrated = dict(payload)
    for field in ("model", "ema"):
        values = payload[field]
        if set(values) != set(old_sd):
            raise ValueError(f"Incomplete source {field}")
        for name, value in values.items():
            if not torch.isfinite(value).all() or (name in target_sd and value.shape != target_sd[name].shape):
                raise ValueError(f"Invalid {field} tensor: {name}")
        migrated[field] = {name: values[name] for name in target_sd}
        new_model.load_state_dict(migrated[field], strict=True)

    def group_names(model, policy):
        names = {id(p): name for name, p in model.named_parameters()}
        return [
            (group["finetune_role"], [names[id(p)] for p in group["params"]]) for group in policy.parameter_groups()
        ]

    source_optim = payload["optim"]
    old_groups = group_names(old_model, old_policy)
    if len(source_optim["param_groups"]) != len(old_groups):
        raise ValueError("Unexpected fine-tuning optimizer groups")
    old_ids: dict[str, int] = {}
    for saved, (role, names) in zip(source_optim["param_groups"], old_groups, strict=True):
        if saved.get("finetune_role") != role or len(saved["params"]) != len(names):
            raise ValueError("Source optimizer group ordering does not match the model")
        old_ids.update(zip(names, saved["params"], strict=True))
    if len(set(old_ids.values())) != len(old_ids) or not set(source_optim["state"]) <= set(old_ids.values()):
        raise ValueError("Invalid source optimizer parameter ids")
    groups, states, next_id = [], {}, 0
    for saved, (role, names) in zip(source_optim["param_groups"], group_names(new_model, new_policy), strict=True):
        group = copy.deepcopy(saved)
        group["params"] = list(range(next_id, next_id + len(names)))
        for name, new_id in zip(names, group["params"], strict=True):
            state = source_optim["state"].get(old_ids[name])
            if state is not None:
                for key, value in state.items():
                    if torch.is_tensor(value) and not torch.isfinite(value).all():
                        raise ValueError(f"Nonfinite Adam state: {name}/{key}")
                    if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") and value.shape != target_sd[name].shape:
                        raise ValueError(f"Adam parameter ordering mismatch: {name}/{key}")
                states[new_id] = state
        groups.append(group)
        next_id += len(names)
    migrated.update(
        optim={"state": states, "param_groups": groups},
        step=0,
        samples_seen=0,
        best_mse=float("inf"),
        cfg=OmegaConf.to_container(cfg, resolve=True),
    )
    report = dict(
        source_step=int(payload["step"]),
        source_samples=int(payload.get("samples_seen", 0)),
        removed_qk_parameters=sorted(removed),
        preserved_tensors=len(target_sd),
        preserved_optimizer_states=len(states),
        rng="Fresh rank-specific RNG; source sidecars are not checkpoint-indexed",
    )
    return migrated, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--qk-norm", choices=("none", "rms"), default="none")
    parser.add_argument("--decoder", choices=("pixeldit", "conv"), default="pixeldit")
    parser.add_argument("--decoder-steps", type=int, default=500)
    parser.add_argument("--joint-steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--project")
    parser.add_argument("--load-dir", help="Resume a fine-tuning run, never the source training directory")
    parser.add_argument("--prepare-only", type=Path, help="Write the resolved config without training")
    args = parser.parse_args()
    if args.load_dir:
        cfg = OmegaConf.load(Path(args.load_dir) / "cfg.yaml")
        assert isinstance(cfg, DictConfig)
        if not cfg.get("finetune_pixeldit"):
            raise ValueError("load-dir must belong to a PixelDiT fine-tune")
        cfg.load_dir = args.load_dir
    else:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = build_config(
            payload["cfg"],
            args.checkpoint,
            args.run_name,
            qk_norm=args.qk_norm,
            decoder=args.decoder,
            decoder_steps=args.decoder_steps,
            joint_steps=args.joint_steps,
        )
        if args.batch_size is not None:
            if args.batch_size < 1:
                raise ValueError("batch-size must be positive")
            cfg.batch_size = cfg.trainer.batch_size = args.batch_size
        if args.project:
            cfg.logger.project = args.project
        del payload
    if args.prepare_only:
        OmegaConf.save(cfg, args.prepare_only)
        return
    from vernier.train import run

    run(cfg)


if __name__ == "__main__":
    main()
