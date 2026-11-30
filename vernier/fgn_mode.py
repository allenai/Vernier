"""Switches of the probabilistic (FGN ensemble) models shared by training and validation."""

from omegaconf import DictConfig, OmegaConf


def noise_enabled(fgn) -> bool:
    """``fgn.noise_enabled``; missing/null means on unless ``fgn.deterministic``."""
    value = fgn.get("noise_enabled")
    if value is not None and not isinstance(value, bool):
        raise ValueError("fgn.noise_enabled must be true, false or null")
    return not bool(fgn.get("deterministic", False)) if value is None else value


def model_ensemble_enabled(model) -> bool:
    """True for a model whose forward returns member-major ``(K, B, ...)`` ensembles (FGNMSEncoder)."""
    model = getattr(model, "module", model)
    return bool(getattr(model, "fgn_ensemble", hasattr(model, "fgn_rank")))


def model_noise_enabled(model) -> bool:
    """True for an ensemble model that takes member latents ``z`` (``fgn.noise_enabled``); a
    dropout-only ensemble has no latents and no ``fgn_rank``."""
    model = getattr(model, "module", model)
    return model_ensemble_enabled(model) and bool(getattr(model, "fgn_noise_enabled", hasattr(model, "fgn_rank")))


def evaluation_dropout_context(model, indices, seed: int, members: int, device):
    """Indexed masks for validation; dropout-off models need no context."""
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
