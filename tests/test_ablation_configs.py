"""The configs under ``configs/ablations``: each composes, changes only the settings its row of the paper's
ablation table names, and builds its model at a tiny size."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.test_warm_start import TINY
from vernier.models.conv_decoder import ConvTokenDecoder
from vernier.models.member_dropout import DropoutConfig
from vernier.train import CONFIG_DIR, load_cfg

NO_SPECTRAL = {
    "phys_head.spec_weight": 0.0,
    "phys_head.spec_bands_m": [[600, 800], [400, 600], [200, 400]],
    "phys_head.spec_ref_extrap": False,
}
NO_WIND_PRIOR = {
    "prior.wind_mean": "background",
    "prior.alpha_net_weights": None,
    "prior.H0": 1068.0,
    "prior.proj3d_remove": "full",
    "prior.proj3d_pad_px": 0,
    "prior.proj3d_terrain_sigma_px": 0.0,
    "prior.speed_k0": 0.0,
    "prior.speed_k1": 0.0,
}
NO_THERMO_PRIOR = {
    "prior.thermo.gamma_t": 0,
    "prior.thermo.gamma_td": 0,
    "prior.thermo.gamma_td_up": None,
    "prior.thermo.gamma_t_stab": 0,
    "prior.thermo.gamma_eff_max": 0.0098,
    "prior.thermo.td_cap": False,
    "prior.thermo.td_valley_k": 0.0,
    "prior.thermo.td_valley_d": 150.0,
}
PLAIN_L2 = {
    "loss_weights": None,
    "derived.enabled": False,
    "derived.variables": None,
    "derived.polar_direction_weight": 0,
}
ABSENT = "<absent>"
DET, PROB = "vernier_det", "vernier_prob_weather"

# config -> (the config it extends, every setting that differs from it)
ROWS: dict[str, tuple[str, dict]] = {
    "det_no_prior": (
        DET,
        {
            **NO_WIND_PRIOR,
            **NO_THERMO_PRIOR,
            **NO_SPECTRAL,
            "model.conv_decoder.head_init_std": 1e-4,
            "trainer.grad_skip_factor": 0,
        },
    ),
    "det_no_embedding": (
        DET,
        {
            "token_streams_off": ["aef"],
            "model.conv_decoder.skip_inputs": ["terrain", "xt"],
            "model.input_dropout.aef": 0.0,
        },
    ),
    "det_no_terrain": (DET, {"token_streams_off": ["terrain"], "model.conv_decoder.skip_inputs": ["aef", "xt"]}),
    "det_linear_decoder": (DET, {"model.conv_decoder.terms": ["c"]}),
    "det_unet_decoder": (
        DET,
        {"model.conv_decoder.head": "conv", "model.conv_decoder.hidden": 64, "model.conv_decoder.k": ABSENT},
    ),
    "det_no_spectral": (DET, NO_SPECTRAL),
    "det_no_embedding_dropout": (DET, {"model.input_dropout.aef": 0.0}),
    "det_plain_l2": (DET, PLAIN_L2),
    "det_thermo_only": (
        DET,
        {
            **PLAIN_L2,
            **NO_WIND_PRIOR,
            **NO_SPECTRAL,
            "output_channels": 2,
            "residual_stats_name": "const:t2m=3,td=5",
            "dataset.datasets.hrrr.data_vars.lr": ["t2m", "td"],
            "dataset.datasets.stations.variables": ["t2m", "td"],
            "dataset.datasets.stations.quality_filters.u10": ABSENT,
            "dataset.datasets.stations.quality_filters.v10": ABSENT,
            "checkpoint_selection.det.metrics": ["val/t2m/phys/mae", "val/td/phys/mae"],
            "checkpoint_selection.det.baselines": ["val_hrrr/t2m/phys/mae", "val_hrrr/td/phys/mae"],
        },
    ),
    "det_wind_only": (
        DET,
        {
            **NO_THERMO_PRIOR,
            "output_channels": 2,
            "residual_stats_name": "const:u10=2.5,v10=2.5",
            "dataset.datasets.hrrr.data_vars.lr": ["u10", "v10"],
            "dataset.datasets.stations.variables": ["u10", "v10"],
            "dataset.datasets.stations.quality_filters.t2m": ABSENT,
            "dataset.datasets.stations.quality_filters.td": ABSENT,
            "hrrr_cond_vars": ["cloud_cover", "skin_t", "sp", "soil_moisture", "t2m"],
            "loss_weights.wind_speed": 0.08,
            "checkpoint_selection.det.metrics": ["val/u10/phys/mae", "val/v10/phys/mae"],
            "checkpoint_selection.det.baselines": ["val_hrrr/u10/phys/mae", "val_hrrr/v10/phys/mae"],
        },
    ),
    "det_t3": (DET, {"forecast_corrector.window_hours": 3, "forecast_corrector.lead_hour": "ref"}),
    "prob_dropout_only": (
        PROB,
        {
            "fgn.noise_enabled": False,
            "fgn.mode": "fgn",
            "fgn.surface_source": None,
            "fgn.dropout.train": "independent",
        },
    ),
    "prob_noise_only": (PROB, {"fgn.dropout.train": "off", "fgn.dropout.eval": "off"}),
    "prob_no_speed_crps": (PROB, {"loss_weights.wind_speed": 0.0}),
    "prob_no_spectral": (PROB, {"phys_head.spec_weight": 0.0, "batch_size": 280}),
    "prob_random_init": (PROB, {"trainer.max_steps": 20000}),
}
# Set by the loader from the settings above (the removed token stream, the frame embedder of a multi-hour
# window), and the helper key the U-Net decoder config uses.
DERIVED = ("model.nodes.", "model.streams", "model.frame_embedder.", "unet_decoder.")


def _flat(value, key: str = "", out: dict | None = None) -> dict:
    out = {} if out is None else out
    if isinstance(value, dict) and value:
        for k, v in value.items():
            _flat(v, f"{key}.{k}" if key else str(k), out)
    else:
        out[key] = value
    return out


def _settings(name: str) -> dict:
    """The config as written (interpolations kept, so a value that only follows another one is not counted),
    except the decoder options, which one config sets through an interpolation."""
    cfg = load_cfg(["release.path=/nonexistent"], name)
    settings = OmegaConf.to_container(cfg, resolve=False)
    if "conv_decoder" in cfg.model:
        settings["model"]["conv_decoder"] = OmegaConf.to_container(cfg.model.conv_decoder, resolve=True)
    return _flat(settings)


def test_every_ablation_config_is_covered():
    files = {p.stem for p in (Path(CONFIG_DIR) / "ablations").glob("*.yaml")}
    assert files == set(ROWS)


@pytest.mark.parametrize("name", sorted(ROWS))
def test_only_the_named_settings_differ_from_the_reference(name):
    reference, expected = ROWS[name]
    ref, cur = _settings(reference), _settings("ablations/" + name)
    changed = {
        k: cur.get(k, ABSENT)
        for k in set(ref) | set(cur)
        if not k.startswith(DERIVED) and ref.get(k, ABSENT) != cur.get(k, ABSENT)
    }
    if expected.get("loss_weights", ABSENT) is None:  # the whole block is replaced by null
        changed = {k: v for k, v in changed.items() if not k.startswith("loss_weights.")}
    assert changed == expected


def _model(name: str, *extra: str):
    cfg = load_cfg([*TINY, *extra], "ablations/" + name)
    return cfg, instantiate(cfg.model)


def _token_inputs(cfg) -> set[str]:
    return {str(name) for node in cfg.model.nodes.values() for name in node.inputs}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_the_model_builds(name):
    cfg, model = _model(name)
    channels = int(cfg.output_channels)
    assert model.input_configs["xt"].channels == channels == len(cfg.dataset.datasets.stations.variables)
    assert model.input_configs["hrrr_cond"].channels == len(cfg.hrrr_cond_vars)


def test_removed_streams_are_inputs_of_neither_the_encoder_nor_the_decoder():
    reference, reference_model = _model("det_linear_decoder")
    assert {"aef", "terrain"} <= _token_inputs(reference)
    for name, stream in (("det_no_embedding", "aef"), ("det_no_terrain", "terrain")):
        cfg, model = _model(name)
        assert stream not in _token_inputs(cfg) and stream not in model.conv_skip_inputs
        assert _token_inputs(cfg) == _token_inputs(reference) - {stream}
        assert len(model.stream_infos) == len(reference_model.stream_infos) - 1


def test_decoder_rows_build_their_decoders():
    _, linear = _model("det_linear_decoder")
    assert linear.conv_decoders[0].terms == ("c",)
    _, unet = _model("det_unet_decoder")
    assert isinstance(unet.conv_decoders[0], ConvTokenDecoder)
    assert unet.conv_skip_inputs == ("terrain", "aef", "xt")
    # without a prior the heads that start at zero in the reference start at small random values
    _, no_prior = _model("det_no_prior")
    zero_in_reference = {n for n, p in linear.conv_decoders[0].named_parameters() if not p.detach().any()}
    random_start = {n for n, p in no_prior.conv_decoders[0].named_parameters() if p.detach().any()}
    assert zero_in_reference & random_start


def test_three_hour_window_gets_a_frame_embedder():
    cfg, model = _model("det_t3")
    assert model.frame_embedder is not None
    assert model.input_configs["hrrr"].size[1] == model.input_configs["hrrr_cond"].size[1] == 3
    assert model.input_configs["xt"].size[1] == 1
    _, reference = _model("det_linear_decoder")
    assert reference.frame_embedder is None


def test_probabilistic_rows_switch_one_source_of_spread_off():
    cfg, dropout_only = _model("prob_dropout_only")
    assert dropout_only.fgn_ensemble and not dropout_only.fgn_noise_enabled
    assert DropoutConfig.parse(cfg.fgn.dropout).train == "independent"
    cfg, noise_only = _model("prob_noise_only")
    assert noise_only.fgn_noise_enabled
    policy = DropoutConfig.parse(cfg.fgn.dropout)
    assert policy.train == "off" and policy.eval == "off"
