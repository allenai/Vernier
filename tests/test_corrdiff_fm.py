"""Prior-centered FM on the current four-variable UNet/data contract, without Weka.

The synthetic cases run the real frozen AlphaNet wind prior and thermo prior. Only
the grid, UNet width and solver iteration limit are reduced for CPU execution.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

from vernier.data.dummy import noise_stream_names
from vernier.data.transforms import _mean_std, normalize_like
from vernier.derived_losses import build_derived_loss_spec, derived_prediction_loss
from vernier.metrics import masked_loss_sums
from vernier.phys_head import build_phys_head_spec, phys_head_fm_losses, phys_mean_cond, predict_phys_head
from vernier.sample import forward_noised
from vernier.train import (
    _derived_background,
    _global_count_mean,
    _global_loss_value,
    _indexed_noise,
    _indexed_time,
    _stream_variables,
    build_prior_spec,
    eval_flow_loss,
    eval_sample_metrics,
    joint_flow,
    load_cfg,
)

VARIABLES = ["t2m", "td", "u10", "v10"]
PX, B = 32, 2
# The CPU-sized case: the real priors on a 32 px grid with a narrow UNet and a capped solver.
_CASE_OVERRIDES = [
    "target_res_px=32",
    "phys_head.compile_solver=false",
    "prior.proj3d_layers=4",
    "prior.proj3d_iters=25",
    "unet.model_channels=8",
    "unet.channel_mult=[1,2]",
    "unet.num_res_blocks=1",
    "unet.num_heads=2",
    f"sizes.xt_size=[4,1,{PX},{PX}]",
    f"sizes.terrain_size=[4,1,{PX},{PX}]",
    f"sizes.aef_size=[64,1,{PX},{PX}]",
]


@pytest.fixture
def case():
    cfg = load_cfg(_CASE_OVERRIDES, config_name="corrdiff_fm")
    model = instantiate(cfg.model)
    ps = build_prior_spec(cfg, model, _stream_variables(cfg, model), noise_stream_names(model), torch.device("cpu"))
    spec = build_phys_head_spec(cfg, ps, model)
    assert spec["uv_idx"] == (2, 3) and set(ps["thermo_pred"]) == {"t2m", "td"}
    assert ps["cfg"].alpha_source == "learned"
    assert not ps["cfg"].alpha_net.training
    assert all(not p.requires_grad for p in ps["cfg"].alpha_net.parameters())
    assert torch.equal(ps["as_mean_chan"], torch.ones(1, 4, 1, 1, 1))

    # Realistic physical conditioners plus the fine fields/halo shipped by the registered loader.
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, PX), torch.linspace(-1, 1, PX), indexing="ij")
    bg = torch.stack([288 + xx, 280 + yy, 5 + xx, 2 + yy])[None, :, None].repeat(B, 1, 1, 1, 1)
    aux = torch.stack([40 + 5 * xx, 290 + xx, 95000 + 50 * yy, 0.2 + 0.01 * xx])[None, :, None]
    aux = aux.repeat(B, 1, 1, 1, 1)
    coarse_hw = tuple(model.input_configs["hrrr"].size[-2:])

    def coarse(x):
        return F.interpolate(x[:, :, 0], size=coarse_hw, mode="bilinear", align_corners=False).unsqueeze(2)

    halo = 15
    hy, hx = torch.meshgrid(
        torch.linspace(-1 - 2 * halo / PX, 1 + 2 * halo / PX, PX + 2 * halo),
        torch.linspace(-1 - 2 * halo / PX, 1 + 2 * halo / PX, PX + 2 * halo),
        indexing="ij",
    )
    elevation = 400 + 100 * torch.sin(2 * hx) * torch.cos(2 * hy)
    terrain = torch.stack([elevation, torch.full_like(hx, 0.1), torch.full_like(hx, 0.1), torch.full_like(hx, 0.99)])
    terrain = terrain[None, :, None].repeat(B, 1, 1, 1, 1)
    terr_child = cfg.dataset.datasets.terrain
    terrain[:, :1] = normalize_like(terrain[:, :1], str(terr_child.name), ["elevation"], dim=1)
    cond = {
        "hrrr": normalize_like(coarse(bg), "hrrr_an", VARIABLES, dim=1),
        "hrrr_cond": normalize_like(coarse(aux), "hrrr_an", list(cfg.hrrr_cond_vars), dim=1),
        "terrain": terrain[..., halo:-halo, halo:-halo],
        "aef": torch.randn(B, 64, 1, PX, PX, generator=torch.Generator().manual_seed(9)),
    }
    metadata = {
        k: torch.full((B,), v)
        for k, v in (("lat", 40.0), ("lon", -105.0), ("doy", 180.0), ("hour", 12.0), ("lead_hour", 6.0))
    }
    batch = {
        **metadata,
        "bg_lift": bg,
        "lr_fine": bg,
        "hrrr_cond_fine": aux,
        ps["terrain_halo_key"]: terrain,
        "roughness": torch.tensor([0.1, 0.0, 0.1]).reshape(1, 3, 1, 1, 1).expand(B, 3, 1, PX, PX),
        "idx": torch.tensor([7, 19]),
    }
    mask = torch.zeros_like(bg, dtype=torch.bool)
    for channel in range(4):
        mask[:, channel, :, channel + 2 :: 9, 3::8] = True
    return cfg, model, ps, spec, cond, batch, metadata, mask


def test_derived_background_keeps_mu_and_legacy_physics_codec_precedence():
    cfg = OmegaConf.create({"target_mode": "residual", "hrrr_registered": True})
    target = torch.zeros(1, 2, 1, 4, 4)
    coarse, mu_abs, mu_z = (torch.full_like(target, value) for value in (1.0, 2.0, 3.0))
    empty_batch: dict[str, torch.Tensor] = {}
    args = (cfg, target, ("u10", "v10"), empty_batch, {"hrrr": coarse})
    bg, normalized = _derived_background(*args, mu_abs=mu_abs, mu_z=mu_z)
    assert bg is mu_abs and normalized is False
    bg, normalized = _derived_background(*args, mu_z=mu_z)
    assert bg is mu_z and normalized is True
    # The wind-only physical head's codec ignores this background; no new bg_lift requirement.
    bg, normalized = _derived_background(*args, ph_out={"u_final": (target[:, 0], target[:, 1])})
    assert bg is coarse and normalized is True
    cfg.hrrr_registered = False
    bg, normalized = _derived_background(*args)
    assert bg is coarse and normalized is True


def test_derived_background_aligns_registered_channels_and_reference_frame():
    cfg = OmegaConf.create(
        {
            "target_mode": "residual",
            "hrrr_registered": True,
            "forecast_corrector": {"ref_frame": "last"},
            "dataset": {"datasets": {"hrrr": {"data_vars": {"lr": VARIABLES}}}},
        }
    )
    exact = torch.arange(4 * 3 * 16, dtype=torch.float32).reshape(1, 4, 3, 4, 4)
    target = torch.zeros(1, 2, 1, 4, 4)
    bg, normalized = _derived_background(cfg, target, ("v10", "u10"), {"bg_lift": exact}, {})
    assert normalized is False
    torch.testing.assert_close(bg, exact[:, [3, 2], -1:])
    with pytest.raises(KeyError, match="bg_lift"):
        _derived_background(cfg, target, ("u10", "v10"), {}, {})


def test_global_derived_loss_log_is_count_pooled_and_preserves_gradients(monkeypatch):
    import vernier.train as train

    # Unequal rank counts: rank0 has one squared error 1; rank1 has three errors 9.
    # Training already scales each local numerator by world_size/global_count.
    numerators = torch.tensor([1.0, 27.0], requires_grad=True)
    local_losses = numerators * 2 / 4

    def reduce_to_sum(value, op):
        assert not value.requires_grad
        assert op == train.dist.ReduceOp.SUM
        value.copy_(local_losses.detach().sum())

    monkeypatch.setattr(train.dist, "all_reduce", reduce_to_sum)
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 2)
    assert _global_loss_value(local_losses[0], True) == _global_loss_value(local_losses[1], True) == 7.0
    assert _global_loss_value(local_losses[0], False) == 0.5
    torch.testing.assert_close(local_losses, torch.tensor([0.5, 13.5]))
    local_losses.mean().backward()
    torch.testing.assert_close(numerators.grad, torch.full((2,), 0.25))


# --- the wind spectral ceiling under FM (corrdiff_fm_spec25; phys_head.fm_wind_spectral_excess) -------------------

_WINNER_SPEC = {  # run 5f5e3108's phys_head.spec_* (the WINNER pick), verbatim
    "spec_weight": 0.01,
    "spec_tau": 2.5,
    "spec_bands_m": [[1600, 3200], [800, 1600], [600, 800], [400, 600], [200, 400]],
    "spec_floor_frac": 0.01,
    "spec_vars": ["wind"],
    "spec_ref_extrap": True,
    "spec_ref_fit_m": [800, 3200],
    "spec_ref_extrap_below_m": 400,
}


@pytest.fixture
def spec25(case):
    cfg, model, ps, spec, cond, batch, meta, mask = case
    s25 = build_phys_head_spec(load_cfg(_CASE_OVERRIDES, config_name="corrdiff_fm_spec25"), ps, model)
    assert s25["spec_w"] == 0.01 and s25["spec_tau"] == 2.5 and s25["spec_floor_frac"] == 0.01
    assert s25["spec_bands_m"] == [(1600.0, 3200.0), (800.0, 1600.0), (600.0, 800.0), (400.0, 600.0), (200.0, 400.0)]
    assert s25["spec_ref_extrap"] == [800.0, 3200.0, 400.0]
    assert (
        (s25["spec_t_max"], s25["spec_t_power"], s25["spec_warmup"])
        == (
            spec["fm_t_max"],
            spec["fm_t_power"],
            spec["fm_warmup"],
        )
        == (1.0, 2.0, 1)
    )
    return s25


def _fm_state(spec, batch, cond, t, noise=0.0, seed=5):
    """(pm, v̂, x0, x_t) of an FM step whose station target is zero: x̂1 = x_t + (1 - t)·v̂ = (1 - t)·noise_field."""
    pm = phys_mean_cond(spec, batch, cond)
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(pm["mean_z"].shape, generator=g)
    xt = (1 - t).view(-1, 1, 1, 1, 1) * x0  # x1 = 0
    v_hat = -x0 + noise * torch.randn(pm["mean_z"].shape, generator=g)
    return pm, v_hat, x0, xt

