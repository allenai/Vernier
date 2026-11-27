"""``solver_knobs`` is the exact inverse of ``mode_signature`` (vernier/physics/prior_pins.py).

``phys_head.solver=<key>`` is expanded into five ``prior.momentum_*`` knobs by
``solver_knobs``, and the four calibrated scalars marked ``"auto"`` are then resolved by
``resolve_auto_pins``, which re-derives the mode key from those same knobs via
``mode_signature``. If the two ever disagree, a run silently trains one solver mode with
another mode's calibrated pins — the exact failure configs/prior_pins.yaml exists to
prevent. These tests pin the round trip against the registry itself, so a newly
calibrated row that ``solver_knobs`` cannot express fails here rather than in a job.
"""

from __future__ import annotations

import pytest

from vernier.physics.prior_pins import (
    PIN_SCALARS,
    load_registry,
    mode_signature,
    registry_modes,
    resolve_auto_pins,
    solver_knobs,
)

MODES = sorted(registry_modes())


def test_registry_has_rows():
    assert MODES, "configs/prior_pins.yaml has no calibrated rows"


@pytest.mark.parametrize("mode", MODES)
def test_round_trip(mode):
    """Every mode key IN THE REGISTRY expands to knobs that signature back to itself."""
    k = solver_knobs(mode)
    assert set(k) == {
        "momentum_iters",
        "momentum_tol",
        "momentum_scheme",
        "momentum_visc",
        "momentum_drag",
        "momentum_drag_h",
        "momentum_layers",
    }
    assert (
        mode_signature(
            k["momentum_iters"], k["momentum_scheme"], k["momentum_visc"], k["momentum_drag"], k["momentum_layers"]
        )
        == mode
    )


@pytest.mark.parametrize("mode", MODES)
def test_resolves_a_full_pin_set(mode, monkeypatch):
    """The expanded knobs select a registry row carrying all four calibrated scalars (init-only rows
    resolve under the calibration flag)."""
    monkeypatch.setenv("WWM_ALLOW_INIT_ONLY_PINS", "1")
    k = solver_knobs(mode)
    got = resolve_auto_pins(
        dict.fromkeys(PIN_SCALARS, "auto"),
        # resolve_auto_pins keys off the SIGNATURE knobs only (tol is not one of them)
        momentum_iters=k["momentum_iters"],
        momentum_scheme=k["momentum_scheme"],
        momentum_visc=k["momentum_visc"],
        momentum_drag=k["momentum_drag"],
        momentum_layers=k["momentum_layers"],
        target_res_px=240,
        region="conus",
        log=lambda _m: None,
    )
    assert sorted(got) == sorted(PIN_SCALARS)
    assert all(isinstance(v, float) for v in got.values())


def test_full_stack_closure_values():
    """The fsmom closure set is the SHIPPED physics (2026-08-18 refit): tol 0.01, upwind,
    drag 1 over an explicit 10 m surface layer, viscosity RETIRED — pinned in ONE place
    (prior_pins._FULLSTACK). The registry rows were refit at exactly these values."""
    k = solver_knobs("fsmom2")
    assert (k["momentum_iters"], k["momentum_tol"], k["momentum_scheme"]) == (2, 0.01, "upwind")
    assert (k["momentum_visc"], k["momentum_drag"], k["momentum_drag_h"]) == (0.0, 1.0, 10.0)


def test_mass_is_momentum_free():
    assert solver_knobs("mass") == {
        "momentum_iters": 0,
        "momentum_tol": 0.0,
        "momentum_scheme": "central",
        "momentum_visc": 0.0,
        "momentum_drag": 0.0,
        "momentum_drag_h": 10.0,
        "momentum_layers": False,
    }


@pytest.mark.parametrize("bad", ["", "mom", "fsmom", "momX", "full_stack", "momentum_2", "mass_only"])
def test_unknown_mode_lists_the_registry(bad):
    """A stale/legacy preset name fails loudly and names the usable keys."""
    with pytest.raises(KeyError) as e:
        solver_knobs(bad)
    assert all(m in str(e.value) for m in MODES)


def test_registry_modes_matches_the_yaml():
    reg = load_registry()
    assert registry_modes() == {m for r in reg.values() for g in r.values() for m in g}


def test_region_key_maps_split_families_to_conus():
    """Every tile-split family carries the conus pin rows. Several names carry no domain
    word of their own — checkerboard_ca_or, checkerboard_wc and the PR#43 wc_temporal —
    so the FAMILY must map, in the bare-name AND per-split-dict forms (a smoke died on
    the dict form post-merge; the tempWC launch died on wc_temporal 2026-08-31)."""
    from vernier.physics.prior_pins import region_key

    # legacy + CAOR
    assert region_key({"train": "checkerboard_train", "val": "checkerboard_val"}) == "conus"
    assert region_key("checkerboard-conus-stn_train") == "conus"
    # PR#43 families: spatial checkerboards and their temporal twins
    for name in (
        "checkerboard_ca_or_train",
        "checkerboard_conus_train",
        "checkerboard_wc_train",
        "conus_temporal",
        "wc_temporal",
    ):
        assert region_key(name) == "conus", name
        assert region_key({"train": name, "val": name, "test": name}) == "conus", name
    assert region_key("atlantis") == "atlantis"  # unknown stays loud
