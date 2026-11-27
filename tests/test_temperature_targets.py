"""Real CPU forwards, codecs, stream routing and wind-only structural losses."""

from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.test_phys_head_configs import _fake_inputs, _fake_prior_spec
from vernier.data.dummy import noise_stream_names
from vernier.data.fm_loader import FMSampleStream, auto_matroshka
from vernier.data.transforms import _mean_std, residual_to_absolute
from vernier.metrics import masked_fair_crps, masked_mse
from vernier.phys_head import (
    apply_phys_head,
    build_phys_head_spec,
    phys_head_fm_losses,
    phys_head_losses,
    phys_head_sampler,
    phys_mean_cond,
    predict_phys_head,
)
from vernier.temperature_targets import VARIABLES, apply_temperature_targets, temperature_base, temperature_input
from vernier.train import _stream_variables, build_prior_spec, eval_flow_loss, eval_sample_metrics


def setup(mode, kind="fgn", solver="mass", overrides=()):
    from vernier.train import load_cfg

    args = [
        f"phys_head.temperature_mode={mode}",
        f"phys_head.solver={solver}",
        "phys_head.compile_solver=false",
        "sizes.xt_size=[2,1,16,16]",
        "sizes.terrain_size=[4,1,16,16]",
        "sizes.hrrr_size=[2,1,2,2]",
        "sizes.hrrr_cond_size=[6,1,2,2]",
        "backbone_dim=16",
        "num_blocks=2",
        "num_heads=2",
        "dims.terrain=16",
        "dims.hrrr=8",
        "dims.hrrr_cond=8",
        "phys_head.struct_fc_weight=2.5",
        "+phys_head.struct_band_weights=[0,1]",
        "model.zero_init_output=false",
    ]
    if kind == "fgn":
        args += ["fgn.injection=spatial_adaln", "fgn.surface_inputs=[terrain]", "fgn.divcurl=mean"]
    if kind == "fm":
        args += ["objective=fm"]
    if kind == "pixel":
        args += [
            "+model.pixel_decoder={embed_dim:8,depth:2,num_heads:2,attn_kernel:3,na_backend:dense,activation_checkpointing:true}"
        ]
    cfg = load_cfg([*args, *overrides], config_name="fgn" if kind == "fgn" else "phys_mean")
    model = instantiate(cfg.model)
    ps = _fake_prior_spec(px=16, hrrr_px=2, solver=solver)
    ps["n_pred"] = cfg.output_channels
    spec = build_phys_head_spec(cfg, ps, model)
    cond, batch, metadata, _, _, _ = _fake_inputs(model, px=16, hrrr_px=2)
    cond["hrrr_cond"] = cond["hrrr_cond"][:, :4]
    temps = torch.randn(2, 2, 1, 2, 2) + 2
    if mode == "single_xt":
        cond["hrrr"] = torch.cat([cond["hrrr"], temps], 1)
    else:
        cond["hrrr_temp"] = temps
    targets = {s: torch.randn(2, *model.input_configs[s].size) for s in noise_stream_names(model)}
    return cfg, model, spec, cond, batch, metadata, targets


def test_wind_only_simulation_keeps_temperature_absent():
    import matplotlib.pyplot as plt
    import numpy as np

    from vernier.phys_viz import INPUT, OUTPUT, SIM, derived_sample_fields, render_phys_sample

    field = torch.randn(4, 16, 16)
    wn = torch.randn(2, 16, 16)
    fields, names = derived_sample_fields(
        [{"HRRR_an": (field, INPUT, 0), "Generated": (field, OUTPUT, 0), "WindNinja": (wn, SIM, 0)}], VARIABLES
    )
    aligned = fields[0]["WindNinja"][0]
    assert torch.isnan(aligned[2:4]).all()
    torch.testing.assert_close(aligned[names.index("wind_speed")], torch.linalg.vector_norm(wn, dim=0))
    fig = render_phys_sample(
        fields=fields[0], terrain=None, aef=None, var_names=names, view_extent=(-1.05e6, -1.02e6, 5e5, 5.3e5)
    )
    titles = {ax.get_title() for ax in fig.axes}
    assert "WindNinja wind_speed" in titles
    assert "WindNinja t2m" not in titles and "WindNinja td" not in titles
    rapsd = next(ax for ax in fig.axes if ax.get_title() == "RAPSD t2m + td")
    assert all("WindNinja" not in line.get_label() for line in rapsd.lines)
    for line in rapsd.lines:
        assert np.isfinite(line.get_ydata()).all()
    plt.close(fig)


# ---------------------------------------------------------------------------
# phys_head.temperature_mean=prior: the thermo lapse prior as the temperature mean
# ---------------------------------------------------------------------------

TEMPS = VARIABLES[2:]


def setup_prior(mode, kind="regular", overrides=()):
    """``setup`` with the temperature mean on the thermo prior: the fake prior spec gains the
    thermo block build_prior_spec would resolve (HRRR stats for the background de-norm, the
    residual ruler, the July CA pins) and, for multi_xt, the hrrr channel views."""
    from vernier.physics import ThermoPriorConfig

    cfg, model, spec, cond, batch, meta, targets = setup(
        mode, kind, overrides=["phys_head.temperature_mean=prior", *overrides]
    )
    ps = spec["prior_spec"]
    bm, bs = _mean_std(cfg.dataset.datasets.hrrr.name, TEMPS)
    rm, rs = _mean_std(cfg.residual_stats_name, TEMPS)
    ps.update(
        thermo_prior_vars=list(TEMPS),
        thermo_pred={"t2m": 2, "td": 3} if mode == "single_xt" else {},
        thermo_bg={"t2m": 2, "td": 3},
        thermo_bg_stats={v: (m, s) for v, m, s in zip(TEMPS, bm, bs)},
        thermo_resid_stats={v: (m, s) for v, m, s in zip(TEMPS, rm, rs)},
        tcfg=ThermoPriorConfig(gamma_t=0.003981, gamma_td=0.003476),
        hrrr_views=["hrrr", "hrrr_temp"] if mode == "multi_xt" else None,
    )
    return cfg, model, spec, cond, batch, meta, targets


def _thermo_prior(spec, batch, cond):
    """{var: (prior K, lifted background K)} straight from the thermo physics."""
    from vernier.train import prior_physics_inputs, thermo_prior_fields

    ps = spec["prior_spec"]
    return thermo_prior_fields(ps, batch, prior_physics_inputs(ps, batch, cond, ps["cfg"]))

