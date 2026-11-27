"""configs/prior_catalog: every wind/thermo entry composes on the covhead recipe with explicit constants."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vernier.physics.prior_pins import PIN_SCALARS, resolve_auto_pins
from vernier.train import load_cfg

RECIPE = "phys_mean_fc_4vars_covhead_reg_halo"
CAT = Path(__file__).resolve().parents[1] / "configs" / "prior_catalog"
WIND = sorted(p.stem for p in (CAT / "wind").glob("*.yaml"))
THERMO = sorted(p.stem for p in (CAT / "thermo").glob("*.yaml"))


def _cfg(*overrides: str):
    return load_cfg(["region=checkerboard_conus_train", *overrides], config_name=RECIPE)


@pytest.mark.parametrize("name", [w for w in WIND if w != "none"])
def test_wind_entries_pin_every_solve_scalar(name):
    p = _cfg(f"+prior_catalog/wind={name}").prior
    assert p.hybrid_fine is None and p.wind_mean == "solve"
    for k in ("h_b", "H0", "rough_gamma", "proj3d_alpha"):
        assert isinstance(p.get(k), (int, float)), f"{name}: prior.{k} must be explicit, got {p.get(k)!r}"


@pytest.mark.parametrize("name", THERMO)
def test_thermo_entries_are_explicit(name):
    t = _cfg(f"+prior_catalog/thermo={name}").prior.thermo
    for k in ("gamma_t", "gamma_td", "gamma_t_stab", "cold_pool_c"):
        assert isinstance(t[k], (int, float)) and 0.0 <= float(t[k]) < 0.02, (name, k, t[k])
    if name == "none" or name.endswith("notd"):
        assert float(t.gamma_td) == 0.0 and not bool(t.td_cap)
    if name == "none":
        assert all(float(t[k]) == 0.0 for k in ("gamma_t", "gamma_t_stab", "cold_pool_c"))


# Owned by the base recipe, not by a catalog entry: a data fix (open-ocean NaN elevation -> 0 m) and the hybrid band count
# (inert: every entry sets hybrid_fine null or wind_mean background).
_BASE_OWNED = {"elev_nan_sea_level", "hybrid_octaves"}


@pytest.mark.parametrize(("group", "name"), [("wind", w) for w in WIND] + [("thermo", t) for t in THERMO])
def test_catalog_entry_is_self_contained(group, name):
    """An entry composes to the same prior on recipe D (which pins the slope fix, face map, speed factor and valley
    moisture) as on its plain base: an older entry must not inherit knobs it was never fitted with."""
    from omegaconf import OmegaConf

    def prior(recipe):
        c = OmegaConf.to_container(load_cfg([f"+prior_catalog/{group}={name}"], config_name=recipe).prior, resolve=True)
        assert isinstance(c, dict)
        return (
            c["thermo"] if group == "thermo" else {k: v for k, v in c.items() if k != "thermo" and k not in _BASE_OWNED}
        )

    on_d, on_base = prior("phys_mean_fc_4vars_covhead_d"), prior("phys_mean_fc_4vars_covhead_reg_halo")
    if "phys_head" not in yaml.safe_load((CAT / group / f"{name}.yaml").read_text()):
        # no solve of its own (wind/none = HRRR background): the solver knobs and solve scalars follow the recipe, inert here
        inert = {"h_b", "H0", "rough_gamma", "proj3d_alpha"}
        on_d = {k: v for k, v in on_d.items() if not k.startswith("momentum_") and k not in inert}
    assert {k: (on_d[k], on_base.get(k)) for k in on_d if on_d[k] != on_base.get(k)} == {}


@pytest.mark.parametrize("name", [w for w in WIND if w != "none"])
def test_catalog_switches_solver_and_pins_together(name):
    """Every wind entry tags its constants with its own solve, and composes on recipe D."""
    cfg = load_cfg([f"+prior_catalog/wind={name}"], config_name="phys_mean_fc_4vars_covhead_d")
    assert cfg.phys_head.pins_solver == cfg.phys_head.solver
