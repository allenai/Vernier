"""No-prior runs (+prior_catalog/wind=none +prior_catalog/thermo=none) on the recipe-D covariate decoder: the
physics mean is the bicubic HRRR background itself, so the model's `xt` input -- which in the physics-mean
recipe is the mean's departure from the background in residual z, (prior - background) / sigma -- and the
prior field the decoder's psi prior-band term reads are exactly zero. Control: with a real wind + thermo prior
they are not."""

from __future__ import annotations

import pytest
import torch
from hydra.utils import instantiate

from tests.test_phys_head_configs import HRRR_PX, PX, _fake_inputs_4vars, _fake_prior_spec_4vars
from vernier.phys_head import build_phys_head_spec, predict_phys_head
from vernier.physics import ThermoPriorConfig
from vernier.train import load_cfg


def _covhead_d_model_and_spec(no_prior: bool):
    cfg = load_cfg(
        [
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
        ]
        + (["+prior_catalog/wind=none", "+prior_catalog/thermo=none"] if no_prior else []),
        config_name="phys_mean_fc_4vars_covhead_d",
    )
    model = instantiate(cfg.model)
    ps = _fake_prior_spec_4vars(solver="mass")
    if no_prior:
        ps["wind_mean"] = "background"  # what +prior_catalog/wind=none sets (prior.wind_mean)
        t = cfg.prior.thermo  # the composed thermo=none block
        ps["tcfg"] = ThermoPriorConfig(
            gamma_t=float(t.gamma_t),
            gamma_td=float(t.gamma_td),
            gamma_t_stab=float(t.gamma_t_stab),
            cold_pool_c=float(t.cold_pool_c),
            td_cap=bool(t.td_cap),
        )
    spec = build_phys_head_spec(cfg, ps, model)
    return cfg, model, spec


def _perturb(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))

