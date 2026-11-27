"""conv_decoder.head_init_std: the covariate decoder's heads start at N(0, std) instead of exactly zero. Default 0
keeps the exact zero start; with xt == 0 (no prior: phys_mean_fc_4vars_s2_noprior) a zero-start S2 passes the backbone
no gradient after a step while the small start does."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from hydra.utils import instantiate

from tests.test_phys_head_configs import HRRR_PX, PX, _fake_inputs_4vars, _fake_prior_spec_4vars
from vernier.models.covariate_decoder import CovariateDecoder
from vernier.phys_head import build_phys_head_spec, predict_phys_head
from vernier.physics import ThermoPriorConfig
from vernier.train import load_cfg


def _dec(std: float) -> CovariateDecoder:
    return CovariateDecoder(
        32, 4, 8, list(range(6)), list(range(6, 10)), hidden=16, k=4, smooth_px=0.0, use_gain=False,
        psi_prior_bands=True, psi_k=4, psi_band_sigmas=(), psi_use_static=False, token_context=False,
        token_proj=False, head_init_std=std,
    )  # fmt: skip


def test_default_is_an_exact_zero_start():
    assert all(float(h.weight.abs().max()) == 0.0 for h in _dec(0.0).output_heads())


def test_small_start_scale_and_zero_bias():
    torch.manual_seed(0)
    for h in _dec(1e-4).output_heads():
        assert 0.5e-4 < float(h.weight.std()) < 2e-4
        assert h.bias is None or float(h.bias.abs().max()) == 0.0
    with pytest.raises(ValueError, match="head_init_std"):
        _dec(-1.0)


def _backbone_grad_after_one_step(config: str, extra: list[str]) -> float:
    torch.manual_seed(0)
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
            "model.input_dropout.aef=0.0",
            *extra,
        ],
        config_name=config,
    )
    model = instantiate(cfg.model)
    ps = _fake_prior_spec_4vars(solver="mass")
    ps["wind_mean"] = "background"
    t = cfg.prior.thermo
    ps["tcfg"] = ThermoPriorConfig(
        gamma_t=float(t.gamma_t),
        gamma_td=float(t.gamma_td),
        gamma_t_stab=float(t.gamma_t_stab),
        cold_pool_c=float(t.cold_pool_c),
        td_cap=bool(t.td_cap),
    )
    spec = build_phys_head_spec(cfg, ps, model)
    cond, batch, meta, targets, _t, _m = _fake_inputs_4vars(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    grad = 0.0
    for _ in range(2):  # step 1 moves the heads off their start; step 2's backbone gradient is what matters
        out = predict_phys_head(model, targets, meta, cond, batch, spec)
        tgt = torch.linspace(-1, 1, out["delta_z"].shape[-1]).expand_as(out["delta_z"])  # a field that varies in x
        loss = F.mse_loss(out["delta_z"].float(), tgt)
        opt.zero_grad()
        loss.backward()
        grads = [p.grad.norm() for n, p in model.named_parameters() if p.grad is not None and "conv_decoders" not in n]
        grad = float(torch.stack(grads).norm()) if grads else 0.0
        opt.step()
    return grad

