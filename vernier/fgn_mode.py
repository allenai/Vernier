"""FGN model-family switches shared by training and validation."""

from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict


def noise_enabled(fgn) -> bool:
    """Missing/null preserves legacy defaults: off in stage 1, on in stage 2."""
    value = fgn.get("noise_enabled")
    if value is not None and not isinstance(value, bool):
        raise ValueError("fgn.noise_enabled must be true, false or null (stage default)")
    return not bool(fgn.get("deterministic", False)) if value is None else value


def model_ensemble_enabled(model) -> bool:
    model = getattr(model, "module", model)
    return bool(getattr(model, "fgn_ensemble", hasattr(model, "fgn_rank")))


def model_noise_enabled(model) -> bool:
    model = getattr(model, "module", model)
    return model_ensemble_enabled(model) and bool(getattr(model, "fgn_noise_enabled", hasattr(model, "fgn_rank")))


def evaluation_dropout_context(model, indices, seed: int, members: int, device):
    """Indexed masks for validation; legacy/dropout-off models need no context."""
    from vernier.models.member_dropout import indexed_member_context

    raw = getattr(model, "module", model)
    dropout = getattr(raw, "dropout_config", None)
    if dropout is None or dropout.p == 0 or dropout.eval == "off":
        return None
    return indexed_member_context(indices, seed, members, device)


def training_dropout_context(model, indices, seed: int, members: int, device):
    """Indexed member-dropout masks for TRAINING (keyed by global sample index, so the
    masks don't depend on batch split / rank); dropout-off models need no context."""
    from vernier.models.member_dropout import indexed_member_context

    raw = getattr(model, "module", model)
    dropout = getattr(raw, "dropout_config", None)
    if dropout is None or dropout.p == 0 or dropout.train == "off":
        return None
    return indexed_member_context(indices, seed, members, device)


def ensemble_enabled(cfg: DictConfig) -> bool:
    return bool(OmegaConf.select(cfg, "fgn.enabled", default=False)) and not bool(
        OmegaConf.select(cfg, "fgn.deterministic", default=False)
    )


def single_forward(cfg: DictConfig) -> bool:
    """Objectives whose prediction is ONE forward (``regress_predict``), not an Euler integration:
    plain regressors and the ConvCNP's ``convcnp_nll`` (a distributional regressor)."""
    return str(cfg.get("objective", "fm")) in ("regression", "convcnp_nll")


def distributional(cfg: DictConfig) -> bool:
    """Models with a predictive distribution to draw members from: FM, the ConvCNP heads, or an
    FGN ensemble. Gates CRPS members, the energy score and the ``prob`` checkpoint criterion."""
    return str(cfg.get("objective", "fm")) in ("fm", "convcnp_nll") or ensemble_enabled(cfg)


def validation_log_payload(cfg: DictConfig, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep deterministic validation logs under val/, preserving history schemas.

    Validation already computes a single prediction without ensemble metrics.
    This only relocates the top-level val_* families (lead time, the stratified
    val_wind / val_thermo / val_terrain ladders, the val_lowpass rescoring) and the
    validation diagnostic namespace at the logging boundary; saved histories still
    feed the usual lead plots.
    """
    if not OmegaConf.select(cfg, "fgn.deterministic", default=False):
        return payload

    def relocate(k: str) -> str:
        for family in _VAL_FAMILIES:
            if k.startswith(f"val_{family}/"):
                return f"val/{family}/" + k[len(family) + 5 :]
        return "val/" + k if k.startswith("diag/") else k

    return {relocate(k): v for k, v in payload.items()}


_VAL_FAMILIES = ("lead_time", "lowpass", "wind", "thermo", "terrain", "hrrr")


def apply_deterministic_fgn(cfg: DictConfig) -> None:
    """Resolve one high-level switch into an ordinary L1 regression recipe.

    Keep fgn.enabled as the architecture-family/forecast permission flag.
    The model returns (B,C,T,H,W). Noise modules are absent by default; explicit
    noise_enabled=true retains trainable injectors with a fixed zero latent.
    """
    stage = OmegaConf.select(cfg, "fgn.stage", default=None)
    det = bool(OmegaConf.select(cfg, "fgn.deterministic", default=False))
    if stage is not None and (stage == "probabilistic") == det:
        # A master's body pins (applied after its defaults list) can silently undo the selected stage —
        # e.g. fgn_stage=probabilistic on fgn_dropout_stage1, whose body pins fgn.deterministic=true,
        # trained the deterministic L1 recipe with no error.
        raise ValueError(
            f"fgn_stage={stage} but the composed config resolves fgn.deterministic={det} (a master's body "
            "overrides the stage group). Use a master built for that stage, or override fgn.deterministic "
            "and fgn.noise_enabled explicitly."
        )
    if not det:
        return
    if (
        not OmegaConf.select(cfg, "fgn.enabled", default=False)
        or OmegaConf.select(cfg, "model._target_") != "vernier.models.fgn.FGNEarthDiT"
        or cfg.get("objective") != "regression"
        or OmegaConf.select(cfg, "flex_joint.enabled", default=False)
    ):
        raise ValueError("fgn.deterministic requires ordinary FGNEarthDiT regression")
    with open_dict(cfg):
        cfg.model.fgn.deterministic = True
        cfg.regression_loss = "l1"
        cfg.fgn.num_train_ensemble_members = 1
        cfg.fgn.station_loss = "l1"
        cfg.fgn.divcurl = "member"
        cfg.val.crps_members = 1
        if cfg.get("test") is not None:
            cfg.test.crps_members = 1


def validate_family(cfg: DictConfig) -> None:
    """Named modes share one model; reject contradictory stochasticity switches."""
    family = OmegaConf.select(cfg, "fgn.family")
    if family is None:
        return  # Existing checkpoints resolve directly from their recorded switches.
    if family not in {"FGN", "WN3", "UCast"}:
        raise ValueError("fgn.family must be FGN, WN3 or UCast")
    if not OmegaConf.select(cfg, "fgn.enabled", default=False):
        raise ValueError("Named ensemble modes require fgn.enabled=true")
    if cfg.fgn.get("deterministic", False):
        return  # Stage 1 deliberately turns off ensemble generation.
    noise = noise_enabled(cfg.fgn)
    dropout = cfg.fgn.get("dropout") or {}
    active_dropout = float(dropout.get("p", 0)) > 0 and dropout.get("train", "off") != "off"
    expected = {"FGN": (True, False), "WN3": (True, True), "UCast": (False, True)}
    if (noise, active_dropout) != expected[family]:
        raise ValueError(f"{family} stochasticity does not match its noise/dropout settings")
    if family == "FGN" and float(dropout.get("p", 0)) > 0 and dropout.get("eval", "off") != "off":
        raise ValueError("FGN is noise-only in validation too")
    if family == "UCast" and dropout.get("train") != "independent":
        raise ValueError("UCast requires independent training dropout to create distinct members")
