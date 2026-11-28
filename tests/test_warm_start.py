"""The release configs' models at a tiny size: both probabilistic noise paths build on the deterministic
architecture, and the deterministic -> probabilistic warm start (init_weights + fgn.forecast_oneshot) transfers
every deterministic weight and starts only the noise modules fresh."""

from __future__ import annotations

import copy
import functools

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from vernier.ddp import EMA
from vernier.forecast_oneshot import load_oneshot_weights, oneshot_enabled
from vernier.models.fgn import FGNMSEncoder, is_fgn_noise_key
from vernier.train import load_cfg

TINY = [
    "release.path=/nonexistent",
    "backbone_dim=32",
    "num_blocks=2",
    "num_heads=2",
    "target_res_px=48",
    "dims.terrain=32",
    "dims.aef=32",
    "dims.hrrr=16",
    "dims.hrrr_cond=16",
]


@functools.cache
def _cfg(name: str, *extra: str):
    return load_cfg([*TINY, *extra], name)


def _checkpoint(cfg, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    model = instantiate(cfg.model)
    with torch.no_grad():  # trained-looking weights: the zero-initialised heads would hide a missed tensor
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ema = {k: v.detach().clone() + 1.0 for k, v in model.state_dict().items() if v.is_floating_point()}
    return {"cfg": OmegaConf.to_container(cfg, resolve=True), "model": model.state_dict(), "ema": ema}


@pytest.mark.parametrize(
    ("det", "prob", "noise"),
    [
        ("vernier_det", "vernier_prob_weather", {"surface_fusion", "latent_projection"}),
        ("vernier_det", "vernier_prob_global", {"latent_mlp"}),
        ("vernier_det_operational", "vernier_prob_weather_operational", {"surface_fusion", "latent_projection"}),
        ("vernier_det_operational", "vernier_prob_global_operational", {"latent_mlp"}),
    ],
)
def test_deterministic_checkpoint_warm_starts_the_probabilistic_model(det, prob, noise):
    cfg = _cfg(prob)
    assert oneshot_enabled(cfg) and not oneshot_enabled(_cfg(det))
    ckpt = _checkpoint(_cfg(det))
    torch.manual_seed(1)
    model = instantiate(cfg.model)
    assert isinstance(model, FGNMSEncoder)
    fresh_init = {k: v.clone() for k, v in model.state_dict().items()}
    ema = EMA(model, decay=0.99)
    load_oneshot_weights(model, ema, ckpt, cfg)
    state = model.state_dict()
    added = [k for k in state if k not in ckpt["model"]]
    assert {k.split(".")[0] for k in added} == noise | {"blocks"} and all(is_fgn_noise_key(k) for k in added)
    for k, v in ckpt["model"].items():
        assert torch.equal(state[k], v), k
    for k in added:  # the noise modules keep their own initialisation, in the model and in the EMA
        assert torch.equal(state[k], fresh_init[k]) and torch.equal(ema.shadow[k], fresh_init[k]), k
    for k, v in ckpt["ema"].items():
        if k in ema.shadow:
            assert torch.equal(ema.shadow[k], v), k


def test_probabilistic_checkpoint_of_the_same_configuration_loads_strictly():
    cfg = _cfg("vernier_prob_weather")
    ckpt = _checkpoint(cfg)
    proceed = copy.deepcopy(cfg)
    proceed.init_weights_allow_plain_ms_encoder = False
    model = instantiate(proceed.model)
    load_oneshot_weights(model, None, ckpt, proceed)
    assert all(torch.equal(v, ckpt["model"][k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="init_weights_allow_plain_ms_encoder"):
        load_oneshot_weights(model, None, ckpt, cfg)  # the flag is for a plain MSEncoder source only
    other = _checkpoint(_cfg("vernier_prob_global"))
    with pytest.raises(ValueError, match="model configuration differs"):
        load_oneshot_weights(model, None, other, proceed)  # the other noise path


def test_transfer_refuses_a_different_architecture_or_recipe_and_leaves_the_model_untouched():
    cfg = _cfg("vernier_prob_weather")
    model = instantiate(cfg.model)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def refused(ckpt, match, cfg=cfg):
        with pytest.raises(ValueError, match=match):
            load_oneshot_weights(model, None, ckpt, cfg)
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())

    det = _cfg("vernier_det")
    refused(_checkpoint(_cfg("vernier_det", "model.conv_decoder.k=4")), "conv_decoder.k")
    refused(_checkpoint(_cfg("vernier_det", "model.rope_calibration=banded")), "rope_calibration")
    refused(_checkpoint(_cfg("vernier_det", "model.input_dropout.aef=0.0")), "input_dropout.aef")
    refused(_checkpoint(_cfg("vernier_det", "residual_stats_name='const:t2m=1,td=1,u10=1,v10=1'")), "residual scale")
    refused({**_checkpoint(det), "cfg": None}, "requires the source checkpoint cfg")
    nan = _checkpoint(det)
    next(iter(nan["model"].values())).fill_(float("nan"))
    refused(nan, "non-finite")
    missing = _checkpoint(det)
    missing["model"].pop(next(k for k in missing["model"] if k.startswith("blocks.0.attn")))
    refused(missing, "keys/shapes differ")
    swap = copy.deepcopy(cfg)
    swap.init_weights_allow_surface_source_swap = True
    refused(_checkpoint(det), "not supported", cfg=swap)


def test_multi_hour_window_starts_from_a_single_frame_checkpoint_with_a_fresh_frame_embedder():
    """The coarse streams' T, the per-frame embedder and the temporal RoPE placement may differ: the T-axis conv
    kernels are 1, so every source weight still lands."""
    ckpt = _checkpoint(_cfg("vernier_det"))
    cfg = _cfg("vernier_prob_global", "forecast_corrector.window_hours=3")
    model = instantiate(cfg.model)
    assert model.frame_embedder is not None
    load_oneshot_weights(model, None, ckpt, cfg)
    state = model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in ckpt["model"].items())
    fresh = {k.split(".")[0] for k in state if k not in ckpt["model"]}
    assert fresh == {"frame_embedder", "latent_mlp", "blocks"}
