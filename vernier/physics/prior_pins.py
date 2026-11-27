"""Mode-aware calibrated-scalar pin registry (configs/prior_pins.yaml).

The wind prior's four solve scalars {h_b, H0, rough_gamma, proj3d_alpha} are calibrated
PER MOMENTUM MODE and per tile geometry (the 2026-08-15 240 px mode-x-alpha study), so a
preset that pins one scalar set silently mis-calibrates every other mode. A preset opts
in per scalar by setting the yaml value to the string ``"auto"``; ``build_prior_spec``
calls :func:`resolve_auto_pins`, which selects the registry row matching
(region, target_res_px, momentum-mode signature) and returns values for exactly the
``"auto"`` scalars. Explicit numeric values always win; a missing row is a hard error
(no silent fallback — the dropped-field bug family rule).

Deliberately torch/omegaconf-free so it stays importable anywhere.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

import yaml

PIN_SCALARS = ("h_b", "H0", "rough_gamma", "proj3d_alpha", "stab_k", "stab_alpha_k")

_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "configs", "prior_pins.yaml")


def region_key(region: object) -> str:
    """Map a hydra ``region`` value (a name, or the per-split dict) to a registry key.

    Known calibration domains are matched by substring so both ``california`` and
    ``{train: california, ...}`` land on the same key. Anything unrecognized is returned
    normalized so :func:`resolve_auto_pins` raises its loud "no registry row for
    region=..." error rather than silently serving another domain's scalars."""
    text = str(region or "").lower()
    for key in ("california", "conus"):
        if key in text:
            return key
    # The tile-split families are the standing campaign regions and have always been
    # calibrated against the conus rows: "checkerboard_*" (ca_or / wc / conus, plus the
    # legacy "checkerboard-conus-stn_*") and the PR#43 temporal variants
    # ("wc_temporal" / "conus_temporal"). Several carry no domain word of their own —
    # checkerboard_ca_or, checkerboard_wc and wc_temporal — so map the FAMILY here rather
    # than letting the launch die on the (intentionally loud) unknown-region error.
    # (wc_temporal is the same CA+OR+WA footprint as checkerboard_wc, which already maps
    # here, so the two stay on one calibration by construction.)
    if "checkerboard" in text or "_temporal" in text or "wc" in text:
        return "conus"
    # An UNSET region is not evidence for any domain: return it unchanged so
    # resolve_auto_pins raises its loud "no registry row" error naming what exists.
    return text.strip()


def gate_float(value: object, default: float = 0.0) -> float:
    """Read a scalar for ON/OFF GATING when it may be the registry sentinel ``"auto"``.

    Gating expressions run BEFORE the registry is resolved (e.g. build_prior_spec decides
    whether to wire the hrrr_thermo child from stab_k/stab_alpha_k), so a bare
    ``float(cfg.get(k))`` raises on "auto". "auto" always resolves to a fitted, nonzero
    value, so it counts as ACTIVE here."""
    if isinstance(value, str) and value == "auto":
        return 1.0
    if value is None:
        return float(default)
    assert isinstance(value, (int, float, str)), f"non-numeric gating value {value!r}"
    return float(value)


def mode_signature(iters: int, scheme: str, visc: float, drag: float, layers: bool = False) -> str:
    """Momentum settings -> registry mode key. Raises KeyError for combos the registry
    does not model (partial closure sets) — set the scalars explicitly for those."""
    iters = int(iters)
    if iters <= 0:
        return "mass"
    # VISCOSITY IS NOT PART OF THE SIGNATURE (2026-08-17): Smagorinsky was retired after an
    # on/off A/B measured it null at both depths once the drag depth was corrected, so
    # visc=0.2 and visc=0 map to the SAME row — which is exactly what "null" means. The
    # full stack is defined by what remains: monotone upwind advection + wall drag.
    # LAYERED momentum (momentum_layers=True, 2026-10-19): the rounds carry the 3D column (u3, v3, w)
    # between re-projections. The surface-only loop re-projects an already-projected SURFACE field,
    # which is not idempotent on terrain (one extra round takes a hill crest from 1.64x to 0.50x the
    # background with no advection and no drag); the layered loop is exact there.
    if bool(layers):
        if scheme == "upwind" and float(drag) > 0:
            return f"lfsmom{iters}"
        if scheme == "dragonly" and float(drag) > 0:
            return f"mdrag{iters}"
    elif scheme == "upwind" and float(drag) > 0:
        return f"fsmom{iters}"
    # NB visc is dropped from the fsmom branch only: the retirement evidence rests on
    # monotone upwind supplying implicit dissipation, which central differencing does NOT.
    # The momN rows were fitted at visc=0, so a viscous central run is NOT one of them.
    if scheme == "central" and float(drag) == 0 and float(visc) == 0:
        return f"mom{iters}"
    raise KeyError(
        f"no pin-registry mode for momentum combo (iters={iters}, scheme={scheme!r}, "
        f"drag={drag}) — the calibrated modes are 'mass', 'momN' (central, no drag), "
        f"'fsmomN' (upwind + drag), 'lfsmomN' (layered upwind + drag) and 'mdragN' (layered drag only, no "
        f"advection); this combination (layers={bool(layers)}) is not calibrated. "
        "set h_b/H0/rough_gamma/proj3d_alpha explicitly instead of 'auto'"
    )


# The two momentum closure sets `mode_signature` discriminates on. The `fsmom` values are
# the registry header's own full-stack definition ("momentum_iters=N + tol 0.01 +
# scheme=upwind + visc 0.2 + drag 2"); `mode_signature` only tests visc/drag > 0, so these
# four numbers are pinned HERE and nowhere else.
# The SHIPPED physics per closure family (2026-08-18 refit): the full stack is monotone
# upwind advection + wall drag=1 over an explicit momentum_drag_h=10 m surface layer,
# with Smagorinsky viscosity RETIRED (measured null at both depths once the drag depth
# was corrected; visc is no longer part of mode_signature). momentum_drag_h is emitted
# so a solver key is one-key-complete — and, via apply_phys_head's knob-override guard,
# so prior.momentum_drag_h= can never desync a head run from the calibrated row.
_CENTRAL = {
    "momentum_tol": 0.0,
    "momentum_scheme": "central",
    "momentum_visc": 0.0,
    "momentum_drag": 0.0,
    "momentum_drag_h": 10.0,
}
_FULLSTACK = {
    "momentum_tol": 0.01,
    "momentum_scheme": "upwind",
    "momentum_visc": 0.0,
    "momentum_drag": 1.0,
    "momentum_drag_h": 10.0,
}
# Drag-only rounds: the full stack with the advection term switched off — same drag strength and
# depth, so mdragN vs fsmomN isolates the advection half.
# FIXED ROUNDS (momentum_tol 0, 2026-10-20): a drag sink never converges, so the per-element early stop
# fired on the drag decrement itself — below 0.01 a round over water (0.0068) / ice (0.0094), so a
# water-dominated tile stopped after 1 round while a tile with 30 % land ran all N, and a water pixel's
# prior depended on its tile's land fraction (4-7 %). The layered modes always run N rounds. (The
# lfsmom6/mdrag6 *_err_v2k6L constants were fitted at tol 0.01 on 1a65992; the *_err_v2k6A refits at tol 0.)
_DRAGONLY = {**_FULLSTACK, "momentum_tol": 0.0, "momentum_scheme": "dragonly", "momentum_layers": True}
# The layered full stack: fsmom's advection + drag, with the 3D column carried between rounds.
_LFULLSTACK = {**_FULLSTACK, "momentum_tol": 0.0, "momentum_layers": True}


def solver_knobs(mode: str, path: str | None = None) -> dict:
    """Registry mode key -> the five ``prior.momentum_*`` knobs that produce it.

    The exact inverse of :func:`mode_signature`, written against the SAME key grammar
    (``mass`` / ``mom{N}`` / ``fsmom{N}``) rather than a parallel table, so the two
    directions cannot drift and any new ``momN``/``fsmomN`` row added to
    configs/prior_pins.yaml is covered for free:
    ``mode_signature(**solver_knobs(m)) == m`` for every key the registry uses.

    Selecting a mode is therefore ONE key (``phys_head.solver``): these five knobs are
    written onto the composed cfg, and the four calibrated scalars marked ``"auto"``
    resolve from the registry row for the same mode (:func:`resolve_auto_pins`)."""
    mode = str(mode)
    try:
        if mode == "mass":
            return {"momentum_iters": 0, **_CENTRAL, "momentum_layers": False}
        if mode.startswith("fsmom"):
            return {"momentum_iters": int(mode[len("fsmom") :]), **_FULLSTACK, "momentum_layers": False}
        if mode.startswith("lfsmom"):
            return {"momentum_iters": int(mode[len("lfsmom") :]), **_LFULLSTACK}
        if mode.startswith("mdrag"):
            return {"momentum_iters": int(mode[len("mdrag") :]), **_DRAGONLY}
        if mode.startswith("mom"):
            return {"momentum_iters": int(mode[len("mom") :]), **_CENTRAL, "momentum_layers": False}
    except ValueError:
        pass
    raise KeyError(
        f"unknown solver mode {mode!r} — expected 'mass', 'mom<N>', 'fsmom<N>', 'lfsmom<N>' or 'mdrag<N>'; "
        f"the calibrated rows in configs/prior_pins.yaml are {sorted(registry_modes(path))}"
    )


def registry_modes(path: str | None = None) -> set[str]:
    """Every mode key that has at least one calibrated row, read from the registry —
    the authority on which ``phys_head.solver`` values are actually usable."""
    reg = load_registry(path) or {}
    return {m for region in reg.values() for geom in (region or {}).values() for m in (geom or {})}


def load_registry(path: str | None = None) -> dict:
    with open(path or _DEFAULT_PATH) as f:
        return yaml.safe_load(f)


def _row_for_solve(row: dict, solve: str | None) -> dict:
    """The constants a row holds for ``solve``: a converged row (``solve: fastpoisson``) keeps the
    constants it had on the truncated solve under ``jacobi200``; a jacobi@200 run gets those."""
    if solve == "jacobi@200" and row.get("solve", "jacobi@200") != "jacobi@200" and "jacobi200" in row:
        legacy = {k: v for k, v in row.items() if k not in ("solve", "jacobi200", "init_only")}
        legacy.update(row["jacobi200"])
        return legacy
    return row


def pin_row_solve(
    *,
    momentum_iters: int,
    momentum_scheme: str,
    momentum_visc: float,
    momentum_drag: float,
    target_res_px: int,
    region: str = "conus",
    path: str | None = None,
    solve: str | None = None,
    momentum_layers: bool = False,
) -> str | None:
    """The solve the constants "auto" resolves to (for a run on ``solve``) were fitted on: "fastpoisson" (the
    converged CG) or "jacobi@200" (every fit before 2026-10-14, and a converged row's ``jacobi200`` constants).
    None when there is no such row."""
    mode = mode_signature(momentum_iters, momentum_scheme, momentum_visc, momentum_drag, momentum_layers)
    try:
        row = load_registry(path)[region][f"{int(target_res_px)}px"][mode]
    except (KeyError, TypeError):
        return None
    return str(_row_for_solve(row, solve).get("solve", "jacobi@200"))


def resolve_auto_pins(
    scalars: Mapping[str, object],
    *,
    momentum_iters: int,
    momentum_scheme: str,
    momentum_visc: float,
    momentum_drag: float,
    target_res_px: int,
    region: str = "conus",
    path: str | None = None,
    log: Callable[[str], None] = print,
    solve: str | None = None,
    momentum_layers: bool = False,
) -> dict[str, float]:
    """Return {scalar: value} for exactly the scalars whose configured value is the
    string "auto" (empty dict when none are). KeyError with the available rows when the
    registry has no matching (region, geometry, mode) row."""
    auto = [k for k in PIN_SCALARS if isinstance(scalars.get(k), str) and scalars[k] == "auto"]
    if not auto:
        return {}
    mode = mode_signature(momentum_iters, momentum_scheme, momentum_visc, momentum_drag, momentum_layers)
    geom = f"{int(target_res_px)}px"
    reg = load_registry(path)
    try:
        row = reg[region][geom][mode]
    except (KeyError, TypeError):
        have = {r: {g: sorted(m) for g, m in (reg.get(r) or {}).items()} for r in (reg or {})}
        raise KeyError(
            f"[prior-pins] no registry row for region={region!r} {geom} mode={mode!r} "
            f"(scalars marked 'auto': {auto}); available rows: {have} — calibrate the "
            "missing mode (scripts/calibrate_prior.py) and add it to configs/prior_pins.yaml, "
            "or set the scalars explicitly"
        ) from None
    row = _row_for_solve(row, solve)  # a jacobi@200 run keeps the constants it was trained with
    if row.get("init_only") and os.environ.get("WWM_ALLOW_INIT_ONLY_PINS", "") != "1":
        # An INIT-ONLY row (e.g. fsmom6, a midpoint of its neighbours) is a calibration starting point,
        # not calibrated constants: refuse it everywhere except scripts/calibrate_prior.py (which sets
        # WWM_ALLOW_INIT_ONLY_PINS) so no training/eval run silently uses uncalibrated pins.
        raise KeyError(
            f"[prior-pins] registry row {region}/{geom}/{mode} is INIT-ONLY (uncalibrated); set the scalars "
            "explicitly (e.g. a +prior_catalog/wind=<name> fit) — only calibrate_prior.py may start from it"
        )
    missing = [k for k in auto if k not in row]
    if missing:
        raise KeyError(f"[prior-pins] registry row {region}/{geom}/{mode} lacks {missing}")
    log(f"[prior-pins] {region}/{geom}/{mode}: " + " ".join(f"{k}={float(row[k])}" for k in auto))
    return {k: float(row[k]) for k in auto}
