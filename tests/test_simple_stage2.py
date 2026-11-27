"""Simple-head det -> FGNEarthDiT stage 2 from `+fgn.*` keys on the det master (scripts/launch_prob_finals.sh)."""

import copy

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from tests.test_noprior_inputs import HRRR_PX, PX
from vernier.ddp import EMA
from vernier.forecast_oneshot import load_oneshot_weights
from vernier.models.fgn import is_fgn_noise_key
from vernier.train import load_cfg

TINY = [
    "model/size=S8",
    "phys_head.compile_solver=false",
    f"sizes.xt_size=[4,1,{PX},{PX}]",
    f"sizes.terrain_size=[4,1,{PX},{PX}]",
    f"sizes.hrrr_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.hrrr_cond_size=[4,1,{HRRR_PX},{HRRR_PX}]",
    f"sizes.aef_size=[64,1,{PX},{PX}]",
    "backbone_dim=32",
    "num_blocks=2",
    "num_heads=2",
    "+model.conv_decoder.ctx.c=[xt,terrain,aef]",
    "+model.conv_decoder.ctx.terrain=[xt,terrain,aef]",
    "model.conv_decoder.smooth_px=0",
]
# The launcher's stage-2 block (minus paths / sizing / naming).
STAGE2 = [
    "model=earthdit_fgn_terrain_rough_aux_cond",
    "+fgn.dropout.streams=[xt]",
    "+fgn.dropout.blocks=all",
    "+fgn.enabled=true",
    "+fgn.forecast_oneshot=true",
    "+fgn.pert=backbone",
    "+fgn.branch_depth=null",
    "+fgn.mode=spatial",
    "+fgn.injection=spatial_adaln",
    "+fgn.surface_norm=null",
    "+fgn.target_inputs=[xt]",
    "+fgn.global_adaln_inputs=[]",
    "+fgn.surface_inputs=[terrain,aef]",
    "+fgn.rank=64",
    "+fgn.num_train_ensemble_members=2",
    "+fgn.station_loss=fair_crps",
    "+fgn.energy_normalization=sqrt_count",
    "+fgn.divcurl=mean",
    "+init_weights_allow_plain_earthdit=true",
    "model.qk_norm=false",
    "val.ema_decay=0.99",
]


def _pair(family="WN3", det_extra=(), s2_extra=()):
    src = load_cfg([*TINY, *det_extra], config_name="phys_mean_fc_4vars_covhead_d_simple")
    resolved = OmegaConf.create(OmegaConf.to_container(src, resolve=True))
    assert isinstance(resolved, DictConfig)
    src = resolved
    cfg = load_cfg(
        [*TINY, *det_extra, *STAGE2, f"+ensemble={family}", *s2_extra], "phys_mean_fc_4vars_covhead_d_simple"
    )
    return src, cfg


def _predates_upsample(src):
    """A checkpoint written before 2026-10-26 has no upsample keys in its recorded model config."""
    src.model.conv_decoder.pop("upsample")
    src.model.conv_decoder.pop("upsample_hidden")
    return src

