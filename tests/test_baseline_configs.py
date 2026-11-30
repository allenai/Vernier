"""The configs under ``configs/baselines``: each composes, changes only the settings that define the baseline,
and builds its model at a tiny size."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra.utils import instantiate

from tests.test_ablation_configs import ABSENT, NO_THERMO_PRIOR, NO_WIND_PRIOR, _settings
from tests.test_warm_start import TINY
from vernier.models.unet import SongUNetFM
from vernier.train import CONFIG_DIR, load_cfg

UNET = {
    "unet.model_channels": 96,
    "unet.channel_mult": [1, 2, 2, 4],
    "unet.num_res_blocks": 2,
    "unet.num_heads": 8,
    "unet.head": "fine",
    "unet.cond_upsample_mode": "nearest",
    "unet.exclude_inputs": ["hrrr"],
    "unet.padding_mode": "reflect",
    "phys_head.bg_input": True,
    "phys_head.spec_weight": 0.0,
    "batch_size": 140,
    "trainer.max_steps": 8000,
    "val_schedule": [[1000, 200], [4000, 400], [None, 500]],
}
CORRDIFF = {
    "objective": "fm",
    "regression_loss": "l1",
    "prior.as_mean": True,
    "unet.model_channels": 96,
    "unet.channel_mult": [1, 2, 2, 4],
    "unet.num_res_blocks": 2,
    "unet.num_heads": 8,
    "unet.head": "fine",
    "unet.cond_upsample_mode": "${cond_upsample_mode}",
    "unet.exclude_inputs": [],
    "phys_head.spec_weight": 0.0,
    "loss_weights": None,
    "derived.enabled": False,
    "derived.variables": None,
    "lr": 0.0001,
    "batch_size": 180,
    "trainer.max_steps": 8000,
    "val_every": 500,
    "val_schedule": None,
    "val.nfe": 50,
    "val.n_samples": 1000,
    "val.sampler_alpha": 0.5,
    "val.inline": True,
    "val.viz_frames": [0],
    "val.viz_from_eval_set": True,
    "checkpoint_selection.prob.metrics": "auto",
    "checkpoint_selection.prob.baselines": "auto",
}
# config -> every setting outside the model section that differs from vernier_det
ROWS: dict[str, dict] = {
    "corrdiff": CORRDIFF,
    "unet": UNET,
    "unet_hrrr_only": {
        **UNET,
        **NO_WIND_PRIOR,
        **NO_THERMO_PRIOR,
        "unet.exclude_inputs": ["hrrr", "terrain", "aef"],
        "unet.padding_mode": "zeros",
    },
}


def test_every_baseline_config_is_covered():
    assert {p.stem for p in (Path(CONFIG_DIR) / "baselines").glob("*.yaml")} == set(ROWS)


@pytest.mark.parametrize("name", sorted(ROWS))
def test_only_the_named_settings_differ_from_vernier_det(name):
    ref, cur = _settings("vernier_det"), _settings("baselines/" + name)
    changed = {
        k: cur.get(k, ABSENT)
        for k in set(ref) | set(cur)
        if not k.startswith("model.") and ref.get(k, ABSENT) != cur.get(k, ABSENT)
    }
    if ROWS[name].get("loss_weights", ABSENT) is None:  # the whole block is replaced by null
        changed = {k: v for k, v in changed.items() if not k.startswith("loss_weights.")}
    assert changed == ROWS[name]


@pytest.mark.parametrize("name", sorted(ROWS))
def test_the_model_is_the_unet_with_the_named_inputs(name):
    cfg = load_cfg(TINY, "baselines/" + name)
    assert set(cfg.model) == {"_target_", "inputs", "output_channels", "adaln_embedder", *cfg.unet}
    model = instantiate(cfg.model)
    assert isinstance(model, SongUNetFM)
    # the regression U-Nets read the interpolated HRRR fields (phys_head.bg_input); the flow-matching one reads
    # the prior mean it generates around
    assert ("pmean" if name == "corrdiff" else "bg") in model.input_configs
    assert list(cfg.model.exclude_inputs) == ROWS[name]["unet.exclude_inputs"]
