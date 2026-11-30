"""Unknown ``prior`` / ``prior.thermo`` / ``phys_head`` keys are REFUSED.

build_prior_spec reads every constant with ``.get(key, default)``, so a misspelled key in a
prior_catalog entry used to be ignored and the run trained at the old constant. The allow-list is
the dataclass fields of WindPriorConfig / ThermoPriorConfig plus the glue keys train.py and
phys_head.py read; these tests pin that every shipped config (the two recipe-D shapes with
+station_product=v2 and every catalog entry) passes it, and that a typo is named in the error."""

from __future__ import annotations

import pathlib

import pytest
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from vernier.train import build_prior_spec, check_prior_cfg_keys, load_cfg, prior_cfg_allowed_keys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAT = ROOT / "configs" / "prior_catalog"
WIND = sorted(p.stem for p in (CAT / "wind").glob("*.yaml"))
THERMO = sorted(p.stem for p in (CAT / "thermo").glob("*.yaml"))
RECIPES = ("phys_mean_fc_4vars_covhead_d", "phys_mean_fc_4vars_covhead_reg_halo")


def _cfg(recipe: str, *overrides: str):
    return load_cfg(["region=checkerboard_conus_train", "+station_product=v2", *overrides], config_name=recipe)


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("name", WIND)
def test_every_wind_catalog_entry_passes(recipe, name):
    check_prior_cfg_keys(_cfg(recipe, f"+prior_catalog/wind={name}"))


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("name", THERMO)
def test_every_thermo_catalog_entry_passes(recipe, name):
    check_prior_cfg_keys(_cfg(recipe, f"+prior_catalog/thermo={name}"))


def test_every_yaml_under_configs_uses_known_keys():
    """Raw scan (no compose): no yaml under configs/ carries a prior / prior.thermo / phys_head key
    the allow-list does not know — so no shipped config can trip the check."""
    allowed = prior_cfg_allowed_keys()
    bad = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        doc = yaml.safe_load(path.read_text())
        if not isinstance(doc, dict):
            continue
        prior = doc.get("prior")
        if isinstance(prior, dict):
            bad += [f"{path.name}: prior.{k}" for k in prior if k not in allowed["prior"]]
            thermo = prior.get("thermo")
            if isinstance(thermo, dict):
                bad += [f"{path.name}: prior.thermo.{k}" for k in thermo if k not in allowed["prior.thermo"]]
        head = doc.get("phys_head")
        if isinstance(head, dict):
            bad += [f"{path.name}: phys_head.{k}" for k in head if k not in allowed["phys_head"]]
    assert not bad, bad


def test_allowed_sets_are_the_dataclass_fields_plus_glue():
    import dataclasses

    from vernier.physics import ThermoPriorConfig, WindPriorConfig

    allowed = prior_cfg_allowed_keys()
    wind = {f.name for f in dataclasses.fields(WindPriorConfig)}
    assert "alpha_net" in wind and "alpha_net" not in allowed["prior"]
    assert wind - {"alpha_net"} <= allowed["prior"]
    assert {f.name for f in dataclasses.fields(ThermoPriorConfig)} <= allowed["prior.thermo"]
    for k in ("gain", "halo_inputs", "terrain_halo", "hybrid_fine", "momentum_iters", "momentum_drag"):
        assert k in allowed["prior"], k
    assert "gain" in allowed["prior.thermo"]
    assert {"solver", "pins_solver", "variant", "temperature_mode"} <= allowed["phys_head"]


def test_unknown_top_level_fgn_keys_are_refused():
    """A key the ensemble recipe does not have (here one that older configs carried) is an error, not ignored."""
    from vernier.train import load_cfg

    with pytest.raises(ValueError, match="pert"):
        load_cfg(["+fgn.pert=backbone"], config_name="vernier_prob_weather")
    load_cfg([], config_name="vernier_prob_weather")
