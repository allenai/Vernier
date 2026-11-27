"""Stage-2 forecast corrector (``target_mode: mean_residual`` — wiki/corrdiff_fc.md).

CorrDiff-style decomposition ``y = μ + s ⊙ r̃``: a FROZEN stage-1 mean regressor
(stage-1 checkpoints from the ``corrdiff*`` masters) supplies the mean μ, composed to
ABSOLUTE physical space in-step regardless of the checkpoint's own training
target_mode (residual: μ = upsampled forecast + s⊙R̂; absolute: μ = denorm(R̂)).
The FM model then learns the z-scored μ-residual ``r̃ = (obs − μ)/s`` with the
CONSTANT scales ``s`` (``residual_stats_name: 'const:...'`` — regressor-version
independent, see wiki/forecast.md §2), and μ is injected as an extra
conditioning stream (``mu``, z-scored with the stations absolute table).

One integration point for every batch consumer (train step, ``eval_flow_loss``,
``eval_sample_metrics``, ``render_val_samples``, ``vernier.validate``):
:func:`mean_residual_batch` — computes μ, rewrites the primary target from
const-z obs to r̃ in place, injects ``cond_streams['mu']``, returns μ.

No imports from ``vernier.train`` at module level (train.py imports this module);
the one helper it needs from there (``_apply_unet_size``) is imported lazily.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import cast

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from vernier.data.dummy import noise_stream_names, required_metadata_keys
from vernier.data.transforms import (
    _kernel_obs_interp,
    _rbf_krige_fill,
    denormalize,
    normalize_like,
    parse_unsup_fill,
    residual_to_absolute,
)
from vernier.sample import regress_predict

MU_STREAM = "mu"


def _target_child(cfg: DictConfig):
    """The `target: true` dataset child node of a composed cfg (the stations child)."""
    for _name, child in (OmegaConf.select(cfg, "dataset.datasets") or {}).items():
        if child.get("target", False):
            return child
    return None


def _target_variables(cfg: DictConfig) -> list[str]:
    child = _target_child(cfg)
    if child is None or child.get("variables") is None:
        raise ValueError("mean_residual: cfg has no `target: true` station child with a `variables` list")
    return list(child.variables)


class FrozenMeanRegressor:
    """A frozen stage-1 regressor that emits ABSOLUTE physical μ on the target grid.

    Holds the rebuilt model (eval mode, no grads, never DDP-wrapped or compiled)
    plus the checkpoint-cfg facts needed to compose μ: the variable list/order,
    the ckpt's own target_mode + stats names, and its residual upsample mode.
    The forward uses the stage-1 inference recipe (:func:`vernier.sample.regress_predict`
    → ``regression_inputs`` background-xt, t=0) in fp32 — call OUTSIDE autocast.
    """

    def __init__(self, model, ckpt_cfg: DictConfig, device: torch.device):
        self.model = model
        self.cfg = ckpt_cfg
        self.device = device
        self.variables = _target_variables(ckpt_cfg)
        self.target_mode = str(ckpt_cfg.get("target_mode", "residual"))
        if self.target_mode not in ("residual", "absolute"):
            raise ValueError(f"mean_residual: μ ckpt has target_mode={self.target_mode!r} (chained μ unsupported)")
        self.resid_name = str(ckpt_cfg.get("residual_stats_name", "stations_residual"))
        self.abs_name = str(ckpt_cfg.get("target_abs_stats_name", "stations"))
        self.bg_stream = str(ckpt_cfg.get("residual_bg_stream", "hrrr"))
        self.bg_stats_name = str(ckpt_cfg.get("bg_stats_name", "hrrr_an"))
        self.residual_mode = str(ckpt_cfg.get("residual_mode", "nearest"))
        self.noise = noise_stream_names(model)
        if len(self.noise) != 1:
            raise ValueError(f"mean_residual: μ model must have a single noise stream, got {self.noise}")
        self.meta_keys = sorted(required_metadata_keys(model))
        self.cond_names = [s for s in model.input_configs if s not in self.noise]
        # bf16 autocast for the μ model forward on CUDA (see mu_abs); build_mu_spec
        # syncs this to the run's trainer.amp so a deliberate amp=false run keeps
        # the μ forward fp32 too.
        self.amp = True

    @torch.no_grad()
    def mu_abs(self, metadata: dict, cond_streams: dict) -> torch.Tensor:
        """μ in ABSOLUTE physical units, ``(B, C, T, H, W)`` fp32, on the target grid.

        The MODEL forward runs under bf16 autocast on CUDA (the same regime the
        regressor trained in; R̂ is O(1) z-space, so bf16 costs ~s·2⁻⁸ ≈ 0.02 K
        after the fp32 composition below — and halves the μ activation memory, the
        single largest transient of the corrector step). The COMPOSITION to
        absolute units is always fp32 (bf16 at ~300 K would cost ~1 K ulp)."""
        cond = {k: v.float() for k, v in cond_streams.items() if k in self.cond_names}
        missing = [s for s in self.cond_names if s not in cond]
        if missing:
            raise ValueError(f"mean_residual: μ conditioning streams {missing} absent from the batch")
        meta = {k: metadata[k] for k in self.meta_keys if k in metadata}
        miss_meta = [k for k in self.meta_keys if k not in meta]
        if miss_meta:
            raise ValueError(f"mean_residual: μ metadata keys {miss_meta} absent from the batch")
        bg = cond[self.bg_stream] if self.bg_stream in cond else next(iter(cond.values()))
        primary = self.noise[0]
        x0 = torch.zeros(bg.shape[0], *self.model.input_configs[primary].size, device=bg.device)
        amp = self.amp and bg.device.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            out = cast(
                "dict[str, torch.Tensor]", regress_predict(self.model, {primary: x0}, metadata=meta, cond_streams=cond)
            )
        r_hat = out[primary].float()
        if self.target_mode == "residual":
            # residual-trained μ: de-residualize onto ITS background (the z-scored
            # forecast conditioner) with the ckpt's own stats + upsample mode.
            return residual_to_absolute(
                r_hat,
                cond[self.bg_stream],
                mode=self.residual_mode,
                variables=self.variables,
                resid_name=self.resid_name,
                hrrr_name=self.bg_stats_name,
                dim=1,
            )
        return denormalize(r_hat, self.abs_name, self.variables, dim=1)  # absolute-trained μ


def load_frozen_regressor(path: str | Path, device: torch.device) -> FrozenMeanRegressor:
    """Rebuild the stage-1 regressor from a checkpoint's SAVED cfg, load its
    weights (EMA overlaid when present — the eval-quality weights), freeze it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"mu_ckpt={p} does not exist")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if not ckpt.get("cfg"):
        raise ValueError(f"mu_ckpt={p} carries no saved cfg — cannot rebuild the regressor")
    mcfg = OmegaConf.create(ckpt["cfg"])
    from vernier.train import _apply_unet_size  # lazy: train.py imports this module

    _apply_unet_size(mcfg)  # idempotent; saved cfgs are already swapped
    model = instantiate(mcfg.model).to(device)
    model.load_state_dict(ckpt["model"])
    if ckpt.get("ema"):
        model.load_state_dict({k: v.to(device) for k, v in ckpt["ema"].items()}, strict=False)
    _cond_up = str(mcfg.get("cond_upsample_mode", mcfg.get("residual_mode", "nearest")))
    if hasattr(model, "cond_upsample_mode") and model.cond_upsample_mode != _cond_up:
        model.cond_upsample_mode = _cond_up
    model.eval()
    model.requires_grad_(False)
    if str(mcfg.get("objective", "fm")) != "regression":
        warnings.warn(f"mu_ckpt={p} was trained with objective={mcfg.get('objective')!r}, not 'regression'")
    return FrozenMeanRegressor(model, mcfg, device)


def form_mean_residual_target(
    obs_phys: torch.Tensor,
    mu_abs: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    resid_name: str,
    variables: list[str],
    unsup_fill: str = "zero",
    enforce_stations: bool = True,
    kernel_bw: float = 0.005,
    kernel_coarse: int = 4,
    rbf_terrain_bw: float = 1.0,
    rbf_jitter: float = 1e-6,
    terrain: torch.Tensor | None = None,
) -> torch.Tensor:
    """The FM target ``x1``: z-scored ``(obs − μ)/s`` at station cells, the
    cfg-picked ``residual_unsup_fill`` elsewhere (``zero`` default = "trust μ",
    inference-consistent: x1=0 ⇒ input (1−t)x0).

    The station-residual fills (``stn_kernel``, ``resid_rbf[_cov|_drift]``) reuse
    the loader-side implementations on the z-residual directly — both are
    affine-equivariant weighted means, so z-space filling equals physical-space
    filling then z-scoring. The HRRR-background fills (``abs_*``/``normed_*``/
    ``residual_kernel``) are meaningless here (the background is μ) and raise.

    ``obs_phys``/``mu_abs`` are ``(B, C, T, H, W)``; ``terrain`` (optional,
    ``(B, Ct, T, H, W)``) feeds the resid_rbf cov/drift modes.
    """
    kind, interp, _sign = parse_unsup_fill(unsup_fill)
    if kind not in ("zero", "stn_kernel", "resid_rbf"):
        raise NotImplementedError(
            f"mean_residual: residual_unsup_fill={unsup_fill!r} needs the HRRR background — "
            "use 'zero' (trust μ), 'stn_kernel', or 'resid_rbf[_cov|_drift]'"
        )
    r = normalize_like(obs_phys.float() - mu_abs.float(), resid_name, variables, dim=1)
    r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is None:
        return r
    m = mask.bool()
    if kind == "zero":
        fill: torch.Tensor = torch.zeros((), dtype=r.dtype, device=r.device)
    else:
        per = []
        for b in range(r.shape[0]):
            if kind == "stn_kernel":
                per.append(_kernel_obs_interp(r[b], m[b], kernel_bw, kernel_coarse))
            else:  # resid_rbf: `interp` carries the terrain mode (none|cov|drift)
                terr = None
                if terrain is not None and (interp or "none") != "none":
                    terr = terrain[b, :, 0].float()  # (Ct, H, W) static frame
                per.append(
                    _rbf_krige_fill(
                        r[b], m[b], terr, kernel_bw, interp or "none", rbf_terrain_bw, rbf_jitter, kernel_coarse
                    )
                )
        fill = torch.stack(per, 0)
    if not enforce_stations:  # ablation: the fill everywhere (drops exact obs at stations)
        return fill + torch.zeros_like(r)
    return torch.where(m, r, fill)


def validate_mu_compat(mu: FrozenMeanRegressor, run_model, cfg: DictConfig) -> None:
    """Fail fast (clear message) on any μ-ckpt / corrector-run incompatibility."""
    run_vars = _target_variables(cfg)
    if run_vars != mu.variables:
        raise ValueError(
            f"mean_residual: run target variables {run_vars} != μ ckpt variables {mu.variables} (order-sensitive)"
        )
    run_noise = noise_stream_names(run_model)
    run_primary, mu_primary = run_noise[0], mu.noise[0]
    run_size = list(run_model.input_configs[run_primary].size)
    mu_size = list(mu.model.input_configs[mu_primary].size)
    if run_size != mu_size:
        raise ValueError(
            f"mean_residual: primary grid mismatch — run {run_primary}={run_size} vs μ {mu_primary}={mu_size}. "
            "The corrector crop must match the μ checkpoint geometry (e.g. resolution=144px)."
        )
    for s in mu.cond_names:
        if s not in run_model.input_configs:
            raise ValueError(
                f"mean_residual: μ needs conditioning stream {s!r} which the run model lacks — "
                "compose the matching conditioner set (e.g. the aux master for an aux-trained μ)"
            )
        rs, ms = list(run_model.input_configs[s].size), list(mu.model.input_configs[s].size)
        if rs != ms:
            raise ValueError(f"mean_residual: conditioning stream {s!r} size mismatch — run {rs} vs μ {ms}")
    run_meta = required_metadata_keys(run_model)
    miss = [k for k in mu.meta_keys if k not in run_meta]
    if miss:
        raise ValueError(
            f"mean_residual: μ needs metadata keys {miss} the run model's embedders don't request "
            "(split_batch ships only the run model's keys)"
        )
    # Forecast conditioning: the FM corrector itself must be lead-conditioned, not just μ.
    hrrr = OmegaConf.select(cfg, "dataset.datasets.hrrr")
    if hrrr is not None and str(hrrr.get("_target_", "")).endswith("ForecastZarrDataset"):
        if "lead_hour" not in run_meta:
            raise ValueError("mean_residual: conditioner=hrrr_fc but the FM model has no LeadHourEmbedder (lead_hour)")
        if "lead_hour" not in mu.meta_keys:
            raise ValueError("mean_residual: conditioner=hrrr_fc but the μ ckpt has no LeadHourEmbedder (lead_hour)")
        mu_hrrr = OmegaConf.select(mu.cfg, "dataset.datasets.hrrr")
        if mu_hrrr is not None and str(mu_hrrr.get("path", "")) != str(hrrr.get("path", "")):
            raise ValueError(
                f"mean_residual: conditioner store mismatch — run reads {hrrr.get('path')} "
                f"but μ was trained on {mu_hrrr.get('path')}"
            )
    # Aug flips would feed μ mirrored conditioning it never saw (and μ is not equivariant).
    aug = cfg.get("aug", {}) or {}
    if float(aug.get("flip_h_p", 0.0) or 0.0) > 0 or float(aug.get("flip_v_p", 0.0) or 0.0) > 0:
        raise ValueError("mean_residual: aug.flip_* is unsupported (flipped conditioning is OOD for the frozen μ)")
    # Fill spec must be valid for this mode (no HRRR-background fills).
    parse_unsup_fill(str(cfg.get("residual_unsup_fill", "zero")))
    kind = parse_unsup_fill(str(cfg.get("residual_unsup_fill", "zero")))[0]
    if kind not in ("zero", "stn_kernel", "resid_rbf"):
        raise ValueError(
            f"mean_residual: residual_unsup_fill={cfg.get('residual_unsup_fill')!r} needs the HRRR background; "
            "use zero | stn_kernel | resid_rbf[_cov|_drift]"
        )


def build_mu_spec(cfg: DictConfig, run_model, device: torch.device, *, verbose: bool = False) -> dict | None:
    """The frozen-μ spec for a ``target_mode=mean_residual`` run — ``None`` for
    every other mode. Loads + freezes the ``cfg.mu_ckpt`` regressor, validates
    compatibility, and packages the in-step formation knobs. The single entry
    point for train.py AND vernier.validate."""
    if str(cfg.get("target_mode", "absolute")) != "mean_residual":
        return None
    mu_ckpt = cfg.get("mu_ckpt")
    if not mu_ckpt:
        if OmegaConf.select(cfg, "joint_mean.enabled", default=False):
            return None  # the JOINT flavor — μ comes from the co-trained mean head (train.build_mean_spec)
        raise ValueError(
            "target_mode=mean_residual requires a μ source: mu_ckpt=<stage-1 regressor .pt> (the frozen "
            "mean, wiki/corrdiff_fc.md) or joint_mean.enabled (the co-trained mean head, wiki/joint.md)"
        )
    mu = load_frozen_regressor(str(mu_ckpt), device)
    mu.amp = bool(OmegaConf.select(cfg, "trainer.amp", default=True))
    validate_mu_compat(mu, run_model, cfg)
    spec = {
        "mu": mu,
        "variables": mu.variables,
        "resid_name": str(cfg.get("residual_stats_name", "stations_residual")),
        "abs_name": str(cfg.get("target_abs_stats_name", "stations")),
        "unsup_fill": str(cfg.get("residual_unsup_fill", "zero")),
        "enforce_stations": bool(cfg.get("enforce_stations", True)),
        "kernel_bw": float(cfg.get("kernel_bw", 0.005)),
        "kernel_coarse": int(cfg.get("kernel_coarse", 4)),
        "rbf_terrain_bw": float(cfg.get("residual_rbf_terrain_bw", 1.0)),
        "rbf_jitter": float(cfg.get("residual_rbf_jitter", 1e-6)),
        "has_mu_stream": MU_STREAM in run_model.input_configs,
    }
    if verbose:
        n_params = sum(p.numel() for p in mu.model.parameters()) / 1e6
        print(
            f"[mu] frozen {type(mu.model).__name__} {n_params:.2f}M params from {mu_ckpt} "
            f"(ckpt target_mode={mu.target_mode}, resid stats {mu.resid_name!r}, {mu.residual_mode} upsample) "
            f"-> absolute μ; corrector r̃ scales {spec['resid_name']!r}, fill={spec['unsup_fill']!r}, "
            f"mu stream={'ON' if spec['has_mu_stream'] else 'off'}"
        )
    return spec


def mean_residual_batch(
    mu_spec: dict,
    targets: dict,
    masks: dict,
    metadata: dict,
    cond_streams: dict,
    *,
    val: bool = False,
) -> torch.Tensor:
    """THE integration point, called right after ``split_batch`` by every batch
    consumer: frozen μ forward → rewrite ``targets[primary]`` in place from
    const-z obs (the mean_residual loader contract: obs/s) to the z-scored μ-residual
    → inject the ``mu`` conditioning stream. Returns ``mu_abs`` (physical fp32,
    detached by construction — the μ forward is no_grad).

    ``val=True`` mirrors the residual-mode VAL-loader convention (build_eval_loader):
    the ground truth is ALWAYS the true obs residual — zero fill + enforced
    stations, independent of the TRAINING fill — so val metrics stay comparable
    across fill recipes (the sampling metrics are station-masked; the gap fill is
    never scored)."""
    primary = next(iter(targets))
    mu_abs = mu_spec["mu"].mu_abs(metadata, cond_streams)
    # 2026-07-22 merge: the mean_residual loader ships obs z-scored by the CONST
    # scales (obs/s — the shared contract with the joint flavor), not physical.
    # Const scales are mean-0/fixed-std, so the denorm here is exact (obs_z · s).
    obs_phys = denormalize(targets[primary].float(), mu_spec["resid_name"], mu_spec["variables"], dim=1)
    targets[primary] = form_mean_residual_target(
        obs_phys,
        mu_abs,
        masks.get(primary),
        resid_name=mu_spec["resid_name"],
        variables=mu_spec["variables"],
        unsup_fill="zero" if val else mu_spec["unsup_fill"],
        enforce_stations=True if val else mu_spec["enforce_stations"],
        kernel_bw=mu_spec["kernel_bw"],
        kernel_coarse=mu_spec["kernel_coarse"],
        rbf_terrain_bw=mu_spec["rbf_terrain_bw"],
        rbf_jitter=mu_spec["rbf_jitter"],
        terrain=cond_streams.get("terrain"),
    )
    if mu_spec["has_mu_stream"]:
        cond_streams[MU_STREAM] = normalize_like(mu_abs, mu_spec["abs_name"], mu_spec["variables"], dim=1)
    return mu_abs
