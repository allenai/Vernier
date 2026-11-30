"""``vernier.convert_checkpoint``: a checkpoint written with the old package / model names and the removed
options becomes one the warm start accepts, with the same weights."""

from __future__ import annotations

import copy

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.test_warm_start import _cfg, _checkpoint
from vernier.convert_checkpoint import _OLD_CLASS, _OLD_MODULE, convert, main, rename, weights_digest
from vernier.ddp import EMA
from vernier.forecast_oneshot import load_oneshot_weights


_OLD_PACKAGE = "oldpkg"  # any name: the converter reads it from the stored model target


def _old_names(value):
    """The inverse of :func:`rename`, to write a config the way the old code stored it."""
    if isinstance(value, str):
        if value.startswith("vernier."):
            value = _OLD_PACKAGE + value[len("vernier") :]
        return value.replace("MSEncoder", _OLD_CLASS).replace("ms_encoder", _OLD_MODULE)
    if isinstance(value, dict):
        return {_old_names(k): _old_names(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_old_names(v) for v in value]
    return value


def _old_checkpoint(name="vernier_det", **model_options):
    """A checkpoint of the release model as the old code would have written it."""
    ckpt = _checkpoint(_cfg(name))
    cfg = _old_names(ckpt["cfg"])
    cfg["model"].update(
        conditionals_attention="joint",
        pos_embed_type="rope_phys2d_1d",
        attention_type="joint_space_time",
        qk_norm=False,
        qk_norm_type=None,
        fuse_terrain_aef=False,
        pixel_decoder=None,
        alibi_time_to_space=36.0,
    )
    cfg["model"]["conv_decoder"].update(coarse="token", smooth_px=0, psi_band_sigmas=[], phi_split=True)
    cfg["model"].update(model_options)
    cfg["init_weights_allow_plain_" + _OLD_MODULE] = False
    return {**ckpt, "cfg": cfg, "optim": {"state": 1}, "step": 7, "train_state": {"data_index": 3}}


def test_rename_covers_targets_and_option_names():
    old = _old_checkpoint()["cfg"]
    assert old["model"]["_target_"] == f"{_OLD_PACKAGE}.models.{_OLD_MODULE}.{_OLD_CLASS}"
    new = rename(old)
    assert new["model"]["_target_"] == "vernier.models.ms_encoder.MSEncoder"
    assert "init_weights_allow_plain_ms_encoder" in new
    text = str(new)
    assert _OLD_CLASS not in text and _OLD_MODULE not in text and f"{_OLD_PACKAGE}." not in text


def test_the_old_file_is_refused_and_the_converted_one_warm_starts():
    old = _old_checkpoint()
    cfg = _cfg("vernier_prob_weather")
    model = instantiate(cfg.model)
    with pytest.raises(ValueError):
        load_oneshot_weights(model, EMA(model), copy.deepcopy(old), cfg)

    new = convert(old, _cfg("vernier_det"))
    assert weights_digest(new) == weights_digest(old)
    assert new["cfg"] == OmegaConf.to_container(_cfg("vernier_det"), resolve=True)
    assert new["step"] == 7 and "optim" not in new and "train_state" not in new
    assert "optim" in convert(old, _cfg("vernier_det"), keep_optimizer=True)
    load_oneshot_weights(model, EMA(model), new, cfg)
    for key, value in old["model"].items():
        assert torch.equal(model.state_dict()[key], value), key


def test_a_removed_option_with_another_value_is_refused():
    with pytest.raises(ValueError, match="qk_norm"):
        convert(_old_checkpoint(qk_norm=True), _cfg("vernier_det"))


def test_a_config_of_another_model_is_refused():
    with pytest.raises(ValueError, match="does not describe this checkpoint"):
        convert(_old_checkpoint(), _cfg("vernier_det", "model.conv_decoder.k=4"))
    with pytest.raises(ValueError, match="does not describe this checkpoint"):
        convert(_old_checkpoint(), _cfg("vernier_det", "residual_stats_name='const:t2m=1,td=1,u10=1,v10=1'"))


def test_command_line_writes_a_file_with_the_same_weights(tmp_path, capsys):
    from tests.test_warm_start import TINY

    old = _old_checkpoint()
    torch.save(old, tmp_path / "old.pt")
    main([str(tmp_path / "old.pt"), str(tmp_path / "new.pt"), "vernier_det", *TINY])
    new = torch.load(tmp_path / "new.pt", map_location="cpu", weights_only=False)
    assert weights_digest(new) == weights_digest(old)
    assert new["cfg"]["model"]["_target_"] == "vernier.models.ms_encoder.MSEncoder"
    assert "same as the source" in capsys.readouterr().out
    # the folder is a run folder: the validator loads its cfg.yaml
    from vernier.validate import _load_cfg

    cfg = _load_cfg(tmp_path, [])
    assert cfg.model._target_ == "vernier.models.ms_encoder.MSEncoder" and cfg.backbone_dim == 32
