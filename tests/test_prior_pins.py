"""Pin-registry guards (configs/prior_pins.yaml + vernier/physics/prior_pins.py).

The registry exists because the four solve scalars are calibrated PER MOMENTUM MODE;
these tests keep it total and honest: every row carries exactly the four scalars, every
mode signature resolves, "auto" resolution picks the right row, explicit values are
untouched, and a missing row fails loudly (never a silent fallback)."""

import pathlib

import pytest
import yaml

from vernier.physics.prior_pins import PIN_SCALARS, load_registry, mode_signature, region_key, resolve_auto_pins

_REG_PATH = str(pathlib.Path(__file__).resolve().parents[1] / "configs" / "prior_pins.yaml")

_MODE_MOMENTUM: dict[str, tuple] = {
    "mass": (0, "central", 0.0, 0.0),
    "mom2": (2, "central", 0.0, 0.0),
    "mom4": (4, "central", 0.0, 0.0),
    "fsmom2": (2, "upwind", 0.2, 2.0),
    "fsmom4": (4, "upwind", 0.2, 2.0),
    "fsmom6": (6, "upwind", 0.2, 2.0),
    "fsmom8": (8, "upwind", 0.2, 2.0),
    # layered momentum loop (momentum_layers=True, 2026-10-19)
    "lfsmom2": (2, "upwind", 0.0, 1.0, True),
    "lfsmom4": (4, "upwind", 0.0, 1.0, True),
    "lfsmom6": (6, "upwind", 0.0, 1.0, True),
    "lfsmom8": (8, "upwind", 0.0, 1.0, True),
    "mdrag6": (6, "dragonly", 0.0, 1.0, True),
}


def _resolve(mode: str, px: int, scalars: dict) -> dict[str, float]:
    it, sc, vi, dr, *ly = _MODE_MOMENTUM[mode]
    return resolve_auto_pins(
        scalars,
        momentum_iters=it,
        momentum_scheme=sc,
        momentum_visc=vi,
        momentum_drag=dr,
        momentum_layers=bool(ly and ly[0]),
        target_res_px=px,
        region="conus",
        path=_REG_PATH,
        log=lambda _s: None,
    )


def test_registry_rows_carry_exactly_the_four_scalars():
    reg = yaml.safe_load(open(_REG_PATH))
    assert reg, "empty registry"
    for region, geoms in reg.items():
        for geom, modes in geoms.items():
            assert geom.endswith("px"), f"{region}/{geom}: geometry keys are '<px>px'"
            for mode, row in modes.items():
                assert set(row) - {"init_only", "solve", "jacobi200"} == set(PIN_SCALARS), (
                    f"{region}/{geom}/{mode}: keys {sorted(row)}"
                )
                assert 50 < row["h_b"] < 500 and 500 < row["H0"] < 10000
                assert 0 < row["rough_gamma"] < 2 and 0 < row["proj3d_alpha"] < 2
                assert 0 < row["stab_k"] < 1 and 0 < row["stab_alpha_k"] < 1


def test_every_registry_mode_has_a_signature_and_resolves(monkeypatch):
    monkeypatch.setenv("WWM_ALLOW_INIT_ONLY_PINS", "1")  # init-only rows resolve for calibration
    reg = load_registry(_REG_PATH)
    for region, geoms in reg.items():
        for geom, modes in geoms.items():
            px = int(geom[:-2])
            for mode in modes:
                it, sc, vi, dr, *ly = _MODE_MOMENTUM[mode]  # KeyError = registry grew an unmodeled mode
                assert mode_signature(it, sc, vi, dr, bool(ly and ly[0])) == mode
                out = _resolve(mode, px, dict.fromkeys(PIN_SCALARS, "auto"))
                assert set(out) == set(PIN_SCALARS) and all(isinstance(v, float) for v in out.values())


def test_explicit_values_win_and_partial_auto_is_partial():
    out = _resolve(
        "fsmom8",
        240,
        {"h_b": 123.0, "H0": "auto", "rough_gamma": 0.5, "proj3d_alpha": "auto", "stab_k": 0.1, "stab_alpha_k": "auto"},
    )
    assert set(out) == {"H0", "proj3d_alpha", "stab_alpha_k"}  # only the "auto" scalars come back
    # assert against the registry FILE, not transcribed literals: the fsmom rows are refitted
    # whenever the shipped physics moves (last: 2026-08-18 drag-depth refit), and a test that
    # hardcodes them fails on every legitimate recalibration while testing nothing about the
    # resolve mechanism this case exists to cover.
    row = load_registry(_REG_PATH)["conus"]["240px"]["fsmom8"]
    assert out == {k: row[k] for k in ("H0", "proj3d_alpha", "stab_alpha_k")}


def test_no_auto_is_a_noop_without_reading_the_registry():
    it, sc, vi, dr = _MODE_MOMENTUM["mass"]
    out = resolve_auto_pins(
        {"h_b": 1.0, "H0": 2.0, "rough_gamma": 3.0, "proj3d_alpha": 4.0, "stab_k": 0.1, "stab_alpha_k": 0.2},
        momentum_iters=it,
        momentum_scheme=sc,
        momentum_visc=vi,
        momentum_drag=dr,
        target_res_px=999999,  # would KeyError if the registry were consulted
        path="/nonexistent",
        log=lambda _s: None,
    )
    assert out == {}


def test_missing_row_and_partial_closures_fail_loudly():
    with pytest.raises(KeyError, match="no registry row"):
        _resolve("fsmom8", 480, dict.fromkeys(PIN_SCALARS, "auto"))  # no 480 rows shipped
    with pytest.raises(KeyError, match="not calibrated"):
        mode_signature(8, "upwind", 0.0, 0.0)  # upwind with NO drag: not a calibrated mode
    # viscosity is retired and NOT part of the signature — visc on/off map to the same row
    assert mode_signature(2, "upwind", 0.0, 1.0) == mode_signature(2, "upwind", 0.2, 2.0) == "fsmom2"


def test_region_key_maps_known_domains_and_surfaces_unknown_ones():
    """Known domains collapse to their registry key (including the per-split dict form);
    an unknown region must NOT silently borrow another domain's scalars."""
    assert region_key("california") == "california"
    assert region_key({"train": "california", "val": "california"}) == "california"
    assert region_key("checkerboard_conus_train") == "conus"
    assert region_key({"train": "checkerboard_conus_train"}) == "conus"
    assert region_key(None) == "" and region_key("") == ""  # unset: no domain evidence -> loud error
    assert region_key("oregon") == "oregon"  # unknown -> loud KeyError downstream
    with pytest.raises(KeyError, match="no registry row"):
        resolve_auto_pins(
            dict.fromkeys(PIN_SCALARS, "auto"),
            momentum_iters=8,
            momentum_scheme="upwind",
            momentum_visc=0.2,
            momentum_drag=2.0,
            target_res_px=240,
            region=region_key("oregon"),
            path=_REG_PATH,
            log=lambda _s: None,
        )


def test_init_only_rows_are_refused_outside_calibration(monkeypatch):
    """fsmom6's 240px row is a midpoint INIT for its first fit: training/eval must not silently use it."""
    monkeypatch.delenv("WWM_ALLOW_INIT_ONLY_PINS", raising=False)
    with pytest.raises(KeyError, match="INIT-ONLY"):
        _resolve("fsmom6", 240, dict.fromkeys(PIN_SCALARS, "auto"))
    monkeypatch.setenv("WWM_ALLOW_INIT_ONLY_PINS", "1")
    assert set(_resolve("fsmom6", 240, dict.fromkeys(PIN_SCALARS, "auto"))) == set(PIN_SCALARS)


def test_layered_modes_are_distinct_and_surface_dragonly_is_refused():
    """2026-10-19: the layered loop is its own calibrated family; drag-only rounds exist only layered (the
    surface re-projection is not idempotent on terrain), and the surface signatures are unchanged."""
    assert mode_signature(6, "upwind", 0.0, 1.0) == "fsmom6"
    assert mode_signature(6, "upwind", 0.0, 1.0, True) == "lfsmom6"
    assert mode_signature(6, "dragonly", 0.0, 1.0, True) == "mdrag6"
    with pytest.raises(KeyError):
        mode_signature(6, "dragonly", 0.0, 1.0)  # surface drag-only: not a calibrated mode
