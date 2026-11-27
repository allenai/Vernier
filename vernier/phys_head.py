"""Train-side glue for the PHYSICS-MEAN wind recipe (wiki/physics/head/wind_head.md).

The PHYSICS lives in :mod:`vernier.physics.wind_head` (pure torch, frozen, no Hydra). This
module is everything Hydra- and training-shaped, kept out of ``train.py``:

  * :func:`apply_phys_head`      — post-compose config surgery + startup validation
  * :func:`build_phys_head_spec` — the runtime spec (frozen physics, decode spaces, losses)
  * :func:`predict_phys_head`    — THE one prediction function, used identically by
                                   training, validation, rendering and offline inference
  * :func:`phys_head_losses`     — the masked station loss (+ default-off base/struct terms)

ONE variant survives the 2026-08 campaign: ``physics_mean`` (configs/phys_mean.yaml,
conditioner=hrrr_an; configs/phys_mean_fc.yaml is the forecast-background twin — the same
solve on forecast(L), lead-aware, analysis-thermo knobs forced off to avoid a valid-time
leak). The SOLVED background physics A = solve(construct(hrrr_{an|fc})) is
computed FIRST, fully detached (no adjoint ever runs), fed to the backbone as the primary
stream (encoded), and delivered as the MEAN — ``final_z = base_z + delta_z``, no solve
after the network, zero residual delivers A itself. The conditioning streams — raw coarse
HRRR, terrain, and the configurable roughness / AEF / auxiliary-HRRR extras — reach the
backbone untouched alongside the encoded mean.

TWO objectives share the variant. ``objective=regression`` (the campaign recipe) puts
encode(A) on the PRIMARY stream and delivers deterministically via
:func:`predict_phys_head`. ``objective=fm`` keeps the primary stream for the noised
interpolant and instead (a) injects encode(A) as a runtime ``pmean`` CONDITIONING stream
(:func:`phys_mean_cond` — ONE solve per batch, shared by every ensemble member and
sampler step), (b) re-centers the FM target on the mean via ``prior.as_mean`` (set by
surgery; the existing as-mean add-back sites restore the delivered convention at
val/render). Both support the configured wind/thermo channel order. FM optionally
penalizes the wind velocity's departure from the zero-residual endpoint
(:func:`phys_head_fm_losses`), gated by ``phys.{t_max,t_power,warmup_steps}``.
``prior.gain`` (the legacy matching-loss reference over-drive) is never used.

The module (and the ``phys_head`` config key) keep their historical name: the three
trainable-head variants (simple_1pass / proposal_1pass / 2pass), artificial stations,
station-pair losses, the pre-solve regularizers and the solver-off control lived here
until the physics_mean merge and can be resurrected from branch
``andos/20260821/wf3d-runaway`` (pre-trim tip ``be3817d``).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import cast

import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from vernier.fgn_mode import ensemble_enabled
from vernier.sample import forward_noised, regression_inputs

VARIANTS = ("physics_mean",)

# Knobs that belonged to the removed 2026-08 head experiments. Rejected LOUDLY so a stale
# config or CLI override fails at compose with a pointer, not silently no-ops.
_REMOVED_KNOBS = (
    "struct_an_weight",
    "struct_pre_weight",
    "struct_ref_gain",
    "pre_energy_weight",
    "pre_energy_band_weights",
    "pre_energy_huber_delta",
    "pre_energy_eps_mps",
    "artificial_stations",
    "coarse_prehead",
    "finecoarse",
    "finecoarse_px",
    "pair_huber_weight",
    "pair_huber_delta_mps",
    "pair_eps",
    "pair_bands",
    "grad_probe",
    "coarse_stats_name",
    "verify_isolation",
    "isolation_atol",
    "isolation_rtol",
    "struct_loss_weight",
)


def hrrr_cond_tag(cfg) -> str:
    """``'fc'`` when the composed hrrr conditioner reads the (init, lead) FORECAST store,
    ``'an'`` when it is a plain time-indexed reader on the ANALYSIS store. The single
    source for every conditioner-mode branch: validation gates here, skill keys log as
    ``skill/<tag>``, and the sample figure labels its input column with it."""
    tgt = str(OmegaConf.select(cfg, "dataset.datasets.hrrr._target_", default="") or "")
    path = str(OmegaConf.select(cfg, "dataset.datasets.hrrr.path", default="") or "")
    if not tgt.endswith("ForecastZarrDataset") and "HRRR_analysis" in path:
        return "an"
    return "fc"


# The prior knobs that read the analysis-store hrrr_thermo / hrrr_cloud children. Under
# conditioner=hrrr_fc they would inject near-truth analysis fields at the forecast valid
# time — a train/inference leak (analysis skin_t/cloud do not exist at forecast lead).
# Keyed by dotted path under ``prior``; the value is the "off" sentinel, and any other value
# (incl. ``"auto"``, which resolves nonzero from the pin registry) is rejected.
_ANALYSIS_THERMO_KNOBS: dict[str, object] = {
    "stab_k": 0.0,
    "stab_alpha_k": 0.0,
    "c_temp": 0.0,
    "mo_stab_k": 0.0,
    "mo_psi": False,
    "alpha_source": "fixed",
    "thermo.gamma_t_stab": 0.0,
    "thermo.cold_pool_c": 0.0,
}


def _require_forecast_safe_prior(cfg: DictConfig) -> None:
    """Reject any analysis-store thermo/cloud prior knob under conditioner=hrrr_fc.

    The mean solve reads whatever the `hrrr` conditioner carries (the forecast), but the
    stability / buoyancy / cloud-alpha terms read hrrr_thermo / hrrr_cloud, which stay on the
    analysis zarr; they must be off until those children are repointed to the forecast store."""
    from vernier.train import conditioner_dtemp_source

    # The thermo prior's dtemp knobs are legal when dtemp = skin_t − t2m comes off the model's
    # own conditioner streams (forecast store under hrrr_fc, so no leak). The wind prior's
    # dtemp knobs still read the analysis child and stay forbidden.
    skip = {"thermo.gamma_t_stab", "thermo.cold_pool_c"} if conditioner_dtemp_source(cfg) is not None else set()
    offenders = []
    # WindNinja was run from the HRRR ANALYSIS at each valid hour: as the wind prior of a forecast
    # recipe it leaks the same near-truth field. Allowed only as a deliberate upper-bound test.
    _uses_wn = str(OmegaConf.select(cfg, "prior.wind_mean", default="solve")) == "wn" or (
        str(OmegaConf.select(cfg, "prior.hybrid_fine", default=None)) == "wn"
    )
    if _uses_wn and not bool(OmegaConf.select(cfg, "prior.allow_analysis_leak", default=False)):
        offenders.append(
            "prior.wind_mean/hybrid_fine='wn' (WindNinja is analysis-driven; set prior.allow_analysis_leak=true)"
        )
    for dotted, off in _ANALYSIS_THERMO_KNOBS.items():
        if dotted in skip:
            continue
        v = OmegaConf.select(cfg, f"prior.{dotted}", default=off)
        if v is None:
            continue  # explicit null = off (same as gate_float's None -> default)
        if isinstance(off, bool):
            if bool(v):
                offenders.append(f"prior.{dotted}={v!r}")
            continue
        if isinstance(off, str):
            if str(v) != off:
                offenders.append(f"prior.{dotted}={v!r}")
            continue
        try:
            is_off = float(v) == 0.0  # every numeric off-sentinel here is 0.0
        except (TypeError, ValueError):
            is_off = False  # e.g. "auto" — resolves nonzero from the registry
        if not is_off:
            offenders.append(f"prior.{dotted}={v!r}")
    if offenders:
        raise ValueError(
            "phys_head.variant=physics_mean under conditioner=hrrr_fc requires the "
            "analysis-store thermo/cloud prior knobs to be OFF — they read hrrr_thermo / "
            "hrrr_cloud on the ANALYSIS zarr, which leaks near-truth fields at the forecast "
            "valid time (analysis skin_t/cloud are unavailable at inference lead): "
            f"{offenders}. Set them to their off value (0 / 'fixed' / false; see "
            "configs/phys_mean_fc.yaml), or repoint the hrrr_thermo / hrrr_cloud children "
            "to the forecast store first."
        )


# ---------------------------------------------------------------------------
# config surgery + startup validation (load_cfg)
# ---------------------------------------------------------------------------


def apply_phys_head(cfg: DictConfig, overrides: list[str] | None = None) -> None:
    """``phys_head.variant``: validate the composed config and expand
    ``phys_head.solver`` into the five ``prior.momentum_*`` knobs.

    Selecting a solver is ONE key. The knobs are written here from
    :func:`vernier.physics.prior_pins.solver_knobs` — overwriting whatever the composed base
    (``prior_terrain``) shipped as its own defaults — and the four calibrated scalars stay
    ``"auto"`` so ``build_prior_spec`` resolves the registry row for the SAME mode.

    ``overrides`` (the CLI list) is checked so that a DELIBERATE ``prior.momentum_*=``
    override is a loud error rather than silently overwritten: it would pair one mode's
    knobs with another mode's calibrated pins, which is exactly the mis-calibration the
    registry exists to prevent. Config-file defaults are not user intent, so they are
    simply replaced; the ``[phys_head]`` startup line echoes the result either way.

    Idempotent: the standalone validator reloads the already-surgered ``cfg.yaml``.
    """
    from vernier.physics.prior_pins import registry_modes, solver_knobs

    ph = cfg.get("phys_head") or {}
    if not ph:
        return  # not a phys_head recipe at all
    _removed = sorted(k for k in _REMOVED_KNOBS if ph.get(k) is not None)
    if _removed:
        raise ValueError(
            f"phys_head.{{{', '.join(_removed)}}} belonged to the removed 2026-08 physics-head "
            "experiments (head variants, artificial stations, station-pair losses, pre-solve "
            "regularizers, struct_ref_gain) — resurrect from branch andos/20260821/wf3d-runaway "
            "(pre-trim tip be3817d); see wiki/physics/head/wind_head.md"
        )
    variant = ph.get("variant", None)
    if variant is None:
        raise ValueError(
            "phys_head.variant=null (the solver-off control) was removed with the head "
            "experiments — the only supported variant is physics_mean; resurrect the control "
            "from branch andos/20260821/wf3d-runaway"
        )
    variant = str(variant)
    if variant not in VARIANTS:
        raise ValueError(f"phys_head.variant must be one of {list(VARIANTS)} (or absent), got {variant!r}")

    def _sel(path: str, default=None):
        return OmegaConf.select(cfg, path, default=default)

    # -- objective / target contract: u10-v10 station downscaling, deterministic or FM --
    obj = str(cfg.get("objective", "fm"))
    if obj not in ("regression", "fm"):
        raise ValueError(
            f"phys_head supports objective=regression (deterministic) or objective=fm "
            f"(flow matching around the mean), got {obj!r}"
        )
    fm = obj == "fm"
    out_vars = list(_sel("dataset.datasets.stations.variables", default=[]) or [])
    temp_mode = ph.get("temperature_mode")
    if temp_mode:
        # phys_head.temperature_mode (vernier/temperature_targets.py): fixed [u10, v10, t2m, td]
        # layout, any objective; the temperature mean is bicubic HRRR or, under
        # temperature_mean=prior, the calibrated thermo lapse prior.
        if out_vars != ["u10", "v10", "t2m", "td"]:
            raise ValueError(f"phys_head.temperature_mode needs [u10, v10, t2m, td] output variables, got {out_vars}")
    elif not {"u10", "v10"} <= set(out_vars):
        # NO-WIND layout (2026-10-27, the thermo-only ceiling arm, e.g. [t2m, td]): no wind channel at all, so no
        # wind solve; every output's mean is the thermo prior (or the background). Needs the wind prior off and the
        # deterministic path; a lone wind component is still an error.
        if {"u10", "v10"} & set(out_vars):
            raise ValueError(f"phys_head needs both wind components [u10, v10] or neither, got {out_vars}")
        if str(OmegaConf.select(cfg, "prior.wind_mean", default="solve")) != "background" or fm:
            raise ValueError(
                f"phys_head without wind outputs ({out_vars}) needs prior.wind_mean=background "
                "(prior_catalog/wind=none; `+` only on recipe D, which does not list the group) "
                "and objective=regression"
            )
    # Any variable subset (thermo-only, wind-only, wind + t2m): the station child gates only the variables it loads, so
    # drop its quality filters for the others (the 4-var base recipe sets all four; an explicit filter for a variable the
    # child does not load is rejected). The split.* filters (the sampler's station-hour feasibility) are kept on purpose:
    # a variable-subset arm then draws the SAME train / val samples as its 4-var twin.
    _qf = OmegaConf.select(cfg, "dataset.datasets.stations.quality_filters")
    if _qf and out_vars and any(k not in out_vars for k in _qf):
        with open_dict(cfg):
            cfg.dataset.datasets.stations.quality_filters = {k: v for k, v in _qf.items() if k in out_vars}
    temp_mean = str(ph.get("temperature_mean", "bicubic"))
    if temp_mean not in ("bicubic", "prior"):
        raise ValueError(f"phys_head.temperature_mean must be 'bicubic' or 'prior', got {temp_mean!r}")
    if temp_mean == "prior" and not temp_mode:
        raise ValueError(
            "phys_head.temperature_mean=prior needs phys_head.temperature_mode; the extra-vars recipes "
            "(phys_mean_fc_4vars) switch their thermo prior with the prior.thermo knobs instead"
        )
    if temp_mean == "prior" and temp_mode == "multi_xt" and fm:
        raise ValueError(
            "phys_head.temperature_mean=prior is not supported for multi_xt under objective=fm: that path "
            "learns the temperature residual directly, with no temperature mean to shift"
        )
    # EXTRA (non-wind) outputs WITHOUT temperature_mode — the 4-var recipe [t2m, td, u10, v10]
    # (+ skin_t): every other channel's mean is the thermo prior where one acts (t2m/td, the
    # prior.thermo knobs), else the interpolated background (mean_z == 0); the network output
    # is its correction. FM carries the same encoded mean on its `pmean` conditioning
    # stream. The ruler must be zero-mean by construction for those channels too,
    # hence `const:`.
    extra_vars = [] if temp_mode else [v for v in out_vars if v not in ("u10", "v10")]
    if extra_vars and not str(cfg.get("residual_stats_name", "")).startswith("const:"):
        raise ValueError(
            f"phys_head: non-wind output variables {extra_vars} require a zero-mean 'const:' "
            "residual_stats_name — every channel's neural output is a CORRECTION around its mean"
        )
    if str(cfg.get("target_mode", "residual")) != "residual":
        raise ValueError("phys_head requires target_mode=residual (station residuals against the background)")
    if str(cfg.get("xt_source", "stations")) != "stations":
        raise ValueError("phys_head supports xt_source=stations only (no sims/bandsplit input modes)")
    if cfg.get("sims"):
        raise ValueError(
            "phys_head is exclusive with cfg.sims — physics_mean has no dense-sims path: the delivered "
            "field is supervised at stations only, and the sims branch of the train step would score "
            "it with station_fm_loss and drop the recipe's own loss terms"
        )

    # -- conditioner / geometry: the mean is the SOLVED background physics --
    #   hrrr_an: A = solve(construct(hrrr_an)) — the analysis physics.
    #   hrrr_fc: A = solve(construct(forecast(L))) — the SAME mesh solve on the FORECAST
    #     background (the solver is background-agnostic — it reads whatever the `hrrr`
    #     conditioner carries — and the backbone is lead-aware via LeadHourEmbedder).
    #     One-shot FGN uses the raw forecast driver.
    #     Forbid analysis-store thermo/cloud leaks (see the helper).
    from vernier.forecast_oneshot import validate_oneshot

    validate_oneshot(cfg)
    if hrrr_cond_tag(cfg) == "fc":
        _require_forecast_safe_prior(cfg)
    if bool(cfg.get("upsample_hrrr", False)):
        raise ValueError(
            "phys_head requires upsample_hrrr=false — the physics reads the RAW coarse HRRR, "
            "and SongUNetFM already lifts coarse conditioners itself"
        )

    # -- physics contract: mesh solver family, JH off --
    prior = cfg.get("prior") or {}
    if str(prior.get("projection", "depth")) != "mesh":
        raise ValueError(
            "phys_head requires prior.projection=mesh — the vertical mesh solvers are the only supported "
            "final operation (the layers/unit/depth family is not a physics_mean path)"
        )
    if bool(prior.get("jh_enabled", True)):
        raise ValueError("phys_head requires prior.jh_enabled=false — Jackson-Hunt is redundant under mesh")
    _dedup_an_store_children(cfg)

    # -- exclusive with the other target/baseline mechanisms --
    if bool(_sel("joint_mean.enabled", default=False)):
        raise ValueError("phys_head.variant is mutually exclusive with joint_mean.enabled")
    if cfg.get("mu_ckpt"):
        raise ValueError("phys_head.variant is mutually exclusive with mu_ckpt (no frozen-mu baseline)")
    if bool(prior.get("as_mean", False)) and not fm:
        raise ValueError(
            "phys_head is exclusive with prior.as_mean under objective=regression — the mean "
            "composition IS the baseline (under objective=fm the surgery sets as_mean itself)"
        )
    if float(_sel("phys.weight", default=0.0) or 0.0) != 0.0:
        raise ValueError(
            "phys_head requires phys.weight=0 — structural regularization on the DELIVERED field is the "
            "(default-off) phys_head.struct_fc_weight term, not the pre-solve CurlDiv matching loss"
        )
    if float(ph.get("base_loss_weight", 0.0) or 0.0) < 0.0 or float(ph.get("struct_fc_weight", 0.0) or 0.0) < 0.0:
        raise ValueError("phys_head.base_loss_weight / struct_fc_weight must be >= 0")
    # Under objective=fm the ceiling scores the one-step DELIVERED estimate mean + x̂1 with its own t-gate
    # (phys_head.spec_t_max / spec_t_power / spec_warmup_steps, defaulting to the FM struct gate phys.*): see
    # fm_wind_spectral_excess. The gate knobs are FM-only.
    _spec_gate = {k: ph.get(k) for k in ("spec_t_max", "spec_t_power", "spec_warmup_steps")}
    if not fm and any(v is not None for v in _spec_gate.values()):
        raise ValueError(
            f"phys_head.spec_t_max / spec_t_power / spec_warmup_steps gate the FM spectral ceiling (objective=fm only); "
            f"the regression ceiling scores the delivered field directly (got {_spec_gate})"
        )
    if fm and (
        (_spec_gate["spec_t_max"] is not None and float(_spec_gate["spec_t_max"]) <= 0)
        or (_spec_gate["spec_t_power"] is not None and float(_spec_gate["spec_t_power"]) < 0)
        or (_spec_gate["spec_warmup_steps"] is not None and int(_spec_gate["spec_warmup_steps"]) < 0)
    ):
        raise ValueError(
            f"phys_head.spec_t_max must be > 0, spec_t_power >= 0, spec_warmup_steps >= 0 (got {_spec_gate})"
        )
    if float(ph.get("spec_weight", 0.0) or 0.0) > 0.0:
        if str(OmegaConf.select(cfg, "prior.wind_mean", default="solve")) == "background":
            raise ValueError(
                "phys_head.spec_weight compares the delivered wind spectrum with the wind PRIOR's; with "
                "prior.wind_mean=background (no wind prior) the reference is zero — turn the term off"
            )
    struct_fc_reduction = str(ph.get("struct_fc_reduction", "l2")).lower()
    if struct_fc_reduction not in {"l1", "l2", "fair_crps", "fair_energy"}:
        raise ValueError(
            f"phys_head.struct_fc_reduction must be 'l1', 'l2', 'fair_crps' or 'fair_energy', got {struct_fc_reduction!r}"
        )
    if struct_fc_reduction in {"fair_crps", "fair_energy"} and (fm or not ensemble_enabled(cfg)):
        raise ValueError(f"phys_head.struct_fc_reduction={struct_fc_reduction} requires FGN regression ensembles")
    dc_normalization = str(ph.get("struct_fc_energy_normalization", "sqrt_count"))
    if dc_normalization not in {"none", "sqrt_count"}:
        raise ValueError(
            "phys_head.struct_fc_energy_normalization must be 'sqrt_count' (legacy 'none' is inert outside ES)"
        )
    if struct_fc_reduction == "fair_energy" and dc_normalization != "sqrt_count":
        raise ValueError(
            "phys_head.struct_fc_energy_normalization must be 'sqrt_count' for fair_energy; raw DivCurl ES was removed"
        )
    _g_reg = ph.get("fm_ref_gain", 1.0)
    if not fm and float(1.0 if _g_reg is None else _g_reg) != 1.0:
        raise ValueError(
            "phys_head.fm_ref_gain is the FM velocity-form reference gain (objective=fm only) — "
            "the regression struct_fc has no gain (the discriminative struct_ref_gain sweep was "
            "monotone-worse and was removed)"
        )
    if fm:
        if float(ph.get("pair_corr_weight", 0.0) or 0.0) > 0.0 or float(ph.get("log_s_weight", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "phys_head.pair_corr_weight / log_s_weight score the DELIVERED field and are defined for "
                "objective=regression only (the fm endpoint estimate is noise-dominated at low t)"
            )
        if float(ph.get("base_loss_weight", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "phys_head.base_loss_weight is a regression-only diagnostic — under objective=fm the "
                "target is already mean-centered (obs − mean), so a station loss against the mean is "
                "a loss against zero"
            )
        _pcfg = cfg.get("phys") or {}
        if float(_pcfg.get("t_max", 1.0)) <= 0 or float(_pcfg.get("t_power", 0.0)) < 0:
            raise ValueError("phys.t_max must be > 0 and phys.t_power >= 0 (the FM struct-term gate)")
        _g_raw = ph.get("fm_ref_gain", 1.0)
        if float(1.0 if _g_raw is None else _g_raw) <= 0.0:
            raise ValueError("phys_head.fm_ref_gain must be > 0 (1 = ungained leash)")
        with open_dict(cfg):
            # (a) the FM target re-centers on the mean: obs − encode(A) at station cells,
            # added back at val/render by the existing as-mean machinery. The shift itself
            # is served from the injected pmean stream (ONE solve per batch), never from a
            # second compute_prior_shift solve.
            cfg.prior.as_mean = True
        # (b) the runtime `pmean` conditioning stream (the FM analog of "the primary
        # stream carries encode(A)"): cloned from xt exactly like the frozen-μ stream.
        _inject_pmean_stream(cfg)

    # -- prior_input_only / bg_input (the UNet revisit on the registered HRRR, 2026-10-07) --
    # prior_input_only: encode(A) stays the primary INPUT but is NOT the delivered mean — the
    # output is background + correction, so the prior is just another input channel.
    # bg_input: the exact 100 m HRRR lift (`bg_lift`, the residual target's own baseline) enters the
    # backbone as the runtime `bg` stream, z-scored like the coarse `hrrr` stream.
    if bool(ph.get("prior_input_only", False)) and fm:
        raise ValueError("phys_head.prior_input_only is a regression knob (objective=fm adds the mean via as_mean)")
    if bool(ph.get("prior_input_only", False)) and float(ph.get("spec_weight", 0.0) or 0.0) > 0.0:
        raise ValueError(
            "phys_head.spec_weight caps the delivered wind against the prior's spectrum, but prior_input_only delivers "
            "background + correction (base_z = 0): the reference would be the floor alone — turn one of them off"
        )
    if bool(ph.get("bg_input", False)):
        if fm:
            raise ValueError("phys_head.bg_input is a regression knob")
        if not bool(cfg.get("hrrr_registered", False)):
            raise ValueError("phys_head.bg_input needs hrrr_registered=true (only then does the loader ship bg_lift)")
        _inject_bg_stream(cfg)

    # -- solver mode -> the five momentum knobs (registry-derived, single source) --
    solver = str(ph.get("solver", "fsmom2"))
    if solver not in registry_modes():
        raise ValueError(
            f"phys_head.solver={solver!r} has no calibrated row in configs/prior_pins.yaml "
            f"(available: {sorted(registry_modes())})"
        )
    # Explicit pins (h_b, H0, rough_gamma, proj3d_alpha) are fitted for ONE solve. A config that
    # pins them names that solve in `phys_head.pins_solver`; flipping only `phys_head.solver`
    # would silently pair the new solve with the old constants.
    pins_solver = ph.get("pins_solver")
    if pins_solver is not None and str(pins_solver) != solver:
        raise ValueError(
            f"phys_head.solver={solver!r} but the prior constants in this config were fitted for "
            f"phys_head.pins_solver={str(pins_solver)!r}. Switch solves with prior_catalog/wind=<name> "
            "(`+` on recipe D; it sets the solver, its constants and pins_solver together), or set new constants and "
            "phys_head.pins_solver to match."
        )
    knobs = solver_knobs(solver)
    forced = sorted({o.split("=", 1)[0].lstrip("+~").removeprefix("prior.") for o in (overrides or [])} & set(knobs))
    if forced:
        raise ValueError(
            f"phys_head runs override the solver knobs {forced} from phys_head.solver={solver!r} "
            f"({knobs}) — setting prior.momentum_* on the CLI would pair these knobs with a DIFFERENT "
            "mode's calibrated pins (resolve_auto_pins keys off the mode signature). Pick the mode with "
            "phys_head.solver=<mass|mom2|mom4|fsmom2|fsmom4|fsmom6|fsmom8|lfsmom6|mdrag6> instead."
        )
    with open_dict(cfg):
        for k, v in knobs.items():
            cfg.prior[k] = v
        # -- CG solve depth: one phys_head-level key (null = the prior preset's official
        # proj3d_iters cap, 1000 under fastpoisson). NOT part of the calibrated mode signature, so overriding it
        # is legal — but constants are fitted at a specific solve (catalog/D pins: jacobi@200; converged fits:
        # fastpoisson to tol), so read skill deltas accordingly.
        si = ph.get("solver_iters")
        if si is not None:
            if int(si) <= 0:
                raise ValueError(f"phys_head.solver_iters must be a positive int, got {si!r}")
            cfg.prior.proj3d_iters = int(si)

    # -- model-visible roughness stream: OFF by default (ablation knob) --
    # The PHYSICS always reads roughness (the un-normalized `roughness` child, shipped by
    # prior_extra_dataset_keys) — this is only about whether the BACKBONE also sees it, as
    # a 3-channel static stream patchified like terrain.
    if not bool(ph.get("rough_stream", False)):
        _drop_rough_stream(cfg)
    _apply_stream_toggles(cfg, ph)


def _dedup_an_store_children(cfg: DictConfig) -> None:
    """conditioner=hrrr_an: the hrrr_cond aux child follows the hrrr child onto the
    ANALYSIS store, where the prior's hrrr_cloud/hrrr_thermo children already live —
    cloud_cover/t2m/skin_t would be fed twice from ONE zarr and fm_loader's
    _check_disjoint_source_vars fail-fasts at loader build (2026-08-24 propfix launch,
    invisible to compose). Those children are inert unless a thermo/cloud knob is on —
    prior_extra_dataset_keys is the single gate — so drop the dead ones; if a knob IS on
    the collision is real: trim hrrr_cond_vars instead. Idempotent (pop of absent keys)."""
    from vernier.train import prior_extra_dataset_keys

    needed = set(prior_extra_dataset_keys(cfg))
    clash = {"hrrr_cloud", "hrrr_thermo"} & needed
    if clash and set(cfg.get("hrrr_cond_vars") or []) & {"cloud_cover", "t2m", "skin_t"}:
        raise ValueError(
            f"phys_head under conditioner=hrrr_an: the prior needs {sorted(clash)} from the same "
            "analysis store the hrrr_cond aux child reads — drop cloud_cover/t2m/skin_t from "
            "hrrr_cond_vars (fm_loader rejects a variable fed twice from one store)"
        )
    with open_dict(cfg):
        for child in ("hrrr_cloud", "hrrr_thermo"):
            if child not in needed:
                (OmegaConf.select(cfg, "dataset.datasets") or {}).pop(child, None)


def _drop_model_stream(cfg: DictConfig, name: str, size_key: str, *, keep_child: bool = False) -> None:
    """Remove one model-visible conditioning stream (input + patchify node + stream entry
    + dataset child + size/dim). Idempotent — the validator reloads an already-surgered
    cfg. Removing a stream RENUMBERS the remaining ones, which is safe because the only
    index-sensitive consumer (``ensure_clean_hrrr_output``, for joint_mean) looks the
    hrrr stream up by node inputs rather than by position. Handles the SongUNetFM shape
    too, where the adapter has already dropped ``nodes``/``streams`` and only ``inputs``
    remains. ``keep_child=True`` drops the MODEL stream only and leaves the dataset child
    (and its size entry) in place — the loader keeps shipping it in the batch for
    non-model consumers such as the physics prior."""
    with open_dict(cfg):
        inputs = cfg.model.get("inputs") or {}
        if name not in inputs:
            return  # already dropped, or a recipe that never had it
        nodes = cfg.model.get("nodes")
        if nodes is not None:
            drop = [n for n, spec in nodes.items() if name in list(spec.get("inputs", []) or [])]
            for n in drop:
                nodes.pop(n, None)
            if cfg.model.get("streams") is not None:
                old_streams = list(cfg.model.streams)
                cfg.model.streams = [s_ for s_ in old_streams if s_ not in drop]
                for output in cfg.model.get("outputs", []):
                    output.stream_idx = list(cfg.model.streams).index(old_streams[output.stream_idx])
        inputs.pop(name, None)
        (cfg.get("dims") or {}).pop(name, None)
        if not keep_child:
            (cfg.get("sizes") or {}).pop(size_key, None)
            (OmegaConf.select(cfg, "dataset.datasets") or {}).pop(name, None)


def _drop_rough_stream(cfg: DictConfig) -> None:
    """Remove the model-visible ``rough`` stream. The PHYSICS is untouched: it reads the
    separate un-normalized ``roughness`` child in physical metres, which
    ``prior_extra_dataset_keys`` always ships. Only the backbone loses sight of the field."""
    _drop_model_stream(cfg, "rough", "rough_size")


def _apply_stream_toggles(cfg: DictConfig, ph) -> None:
    """The model-visible conditioner toggles (physics_mean brief: every non-hrrr input is
    configurable; ``rough_stream`` is the older sibling with its own block). All default
    to today's behavior: terrain + hrrr_cond on, AEF absent.

      * ``terrain_stream=false`` (2026-09-23) drops the terrain stream from the MODEL only:
        the backbone no longer sees elevation, but the dataset child stays and
        ``prior_physics_inputs`` falls back to ``batch["terrain"]`` for the elevation
        field and the target grid, so the lapse / mesh physics is unchanged. The ablation
        arm for "how much of the thermo skill is the network reading terrain vs the
        physics prior carrying it".
      * ``aef_stream`` (default false) keeps/drops the 64-ch AEF embedding stream — a
        model-visible 100 m static context, composed into the phys model/dataset configs
        and DROPPED here when off (child included, so default runs never read the AEF
        zarr). Wired 2026-08-27 for the physmean +AEF arms (skill/an +0.03).
      * ``aux_stream=false`` drops the ``hrrr_cond`` auxiliary-conditioner stream + child.
    """
    if not bool(ph.get("terrain_stream", True)):
        _drop_model_stream(cfg, "terrain", "terrain_size", keep_child=True)
    if not bool(ph.get("aef_stream", False)):
        _drop_model_stream(cfg, "aef", "aef_size")
    if not bool(ph.get("aux_stream", True)):
        _drop_model_stream(cfg, "hrrr_cond", "hrrr_cond_size")


def _inject_bg_stream(cfg: DictConfig) -> None:
    """phys_head.bg_input: add the runtime ``bg`` input — ``bg_lift`` z-scored with the hrrr stream's
    stats, one channel per hrrr variable on the target grid (cloned from xt's geometry). UNet only:
    the EarthDiT would also need a patchify node for it. Idempotent (validator cfg.yaml reload)."""
    if not str(OmegaConf.select(cfg, "model._target_", default="")).endswith("SongUNetFM"):
        raise ValueError("phys_head.bg_input is wired for the UNet (model/size=unet) only")
    inputs = cfg.model.get("inputs")
    if inputs is None or "bg" in inputs or "xt" not in inputs:
        return
    hrrr = OmegaConf.select(cfg, "dataset.datasets.hrrr.data_vars")
    n_bg = len(list(next(iter(hrrr.values())))) if hrrr else 0
    if n_bg == 0:
        raise ValueError("phys_head.bg_input needs the hrrr dataset child")
    xt = cast(dict, OmegaConf.to_container(inputs["xt"], resolve=True))
    with open_dict(cfg):
        cfg.model.inputs.bg = {**xt, "size": [n_bg, *list(xt["size"])[1:]], "resolution": list(xt["resolution"])}


def _inject_pmean_stream(cfg: DictConfig) -> None:
    """objective=fm: add the runtime ``pmean`` conditioning stream to the composed model —
    an InputConfig cloned from ``xt`` (the mean lives on the target grid in the residual
    z-space) plus its own patchify node (xt's patch, conv 3d) appended to the stream DAG.
    The loader never ships it; :func:`phys_mean_cond` computes + injects it per batch —
    the exact pattern of the frozen-μ ``mu`` stream (vernier.train._apply_mu_stream).
    Handles the SongUNetFM shape (``inputs`` only — the adapter channel-concats every
    input). Idempotent (the validator reloads the surgered cfg.yaml)."""
    inputs = OmegaConf.select(cfg, "model.inputs")
    if inputs is None or "pmean" in inputs or "xt" not in inputs:
        return
    xt = cast(dict, OmegaConf.to_container(inputs["xt"], resolve=False))  # keep ${...} unresolved
    nodes = OmegaConf.select(cfg, "model.nodes")
    xt_patch = [1, 1, 1]
    if nodes is not None:
        for node in nodes.values():
            if node.get("type") == "patchify" and "xt" in list(node.get("inputs", []) or []):
                xt_patch = cast(list, OmegaConf.to_container(node.patch, resolve=False))
                break
    with open_dict(cfg):
        cfg.model.inputs.pmean = dict(xt)  # same _target_/size/resolution as the noise stream
        if nodes is not None and OmegaConf.select(cfg, "model.streams") is not None:
            cfg.model.nodes.patchify_pmean = {
                "type": "patchify",
                "inputs": ["pmean"],
                "dim": int(cfg.get("pmean_dim", 512)),
                "patch": xt_patch,
                "conv_type": "3d",
            }
            cfg.model.streams = list(cfg.model.streams) + ["patchify_pmean"]


def ensure_clean_hrrr_output(cfg: DictConfig, *, requested_by: str) -> None:
    """Append the ``clean: true`` output head on the hrrr stream and turn on the directed
    noise-isolation mask, unless already present. Used by ``joint_mean`` (there is ONE
    two-pass attention mechanism, not two)."""
    if not str(OmegaConf.select(cfg, "model._target_", default="")).endswith("EarthDiT"):
        raise ValueError(f"{requested_by} requires an EarthDiT body")
    with open_dict(cfg):
        outputs = list(OmegaConf.to_container(cfg.model.outputs, resolve=False))  # type: ignore[arg-type]
        if not any(o.get("clean") for o in outputs):
            nodes = cfg.model.nodes
            sidx = next(i for i, s in enumerate(cfg.model.streams) if "hrrr" in list(nodes[s].get("inputs", [])))
            outputs.append({"stream_idx": sidx, "out_channels": "${output_channels}", "clean": True})
            cfg.model.outputs = outputs
        cfg.model.noise_isolation = True


# ---------------------------------------------------------------------------
# runtime spec
# ---------------------------------------------------------------------------


def build_phys_head_spec(cfg: DictConfig, prior_spec: dict | None, raw_model, *, verbose: bool = False):
    """``phys_head.variant`` -> the runtime spec (``None`` when off).

    Resolves the frozen :class:`~vernier.physics.WindPhysicsHead` (physics pinned — no
    learnable parameters), the scale-only decode spaces, and the default-off
    base/structural loss knobs. Config surgery and validation already ran in
    :func:`apply_phys_head`."""
    ph = cfg.get("phys_head") or {}
    variant = ph.get("variant", None)
    if variant is None:
        return None
    variant = str(variant)

    from vernier.data.dummy import noise_stream_names
    from vernier.metrics import CurlDivLoss
    from vernier.physics import WindPhysicsHead

    if prior_spec is None:
        raise ValueError(
            "phys_head needs the prior conditioning children (hrrr + terrain + roughness) — compose a "
            "prior recipe (dataset=meta_prior_terrain_rough_aux) so build_prior_spec resolves"
        )
    # uv_idx None = the NO-WIND layout (apply_phys_head allowed it: wind prior off, regression): no wind channel.
    uv_idx = None if prior_spec["uv_idx"] is None else tuple(int(i) for i in prior_spec["uv_idx"])
    n_pred = int(prior_spec["n_pred"])
    if uv_idx is not None and (len(set(uv_idx)) != 2 or not all(0 <= i < n_pred for i in uv_idx)):
        raise ValueError(f"phys_head: invalid wind channel indices uv_idx={uv_idx} for n_pred={n_pred}")
    if ph.get("temperature_mode"):
        expected_channels = 4 if ph.get("temperature_mode") == "single_xt" else 2
        if uv_idx != (0, 1) or n_pred != expected_channels:
            raise ValueError(
                f"phys_head.temperature_mode={ph.get('temperature_mode')} expects a primary stream of "
                f"{expected_channels} channels led by u10, v10, got uv_idx={uv_idx} n_pred={n_pred}"
            )
    rm, rs = prior_spec["resid_mean"].flatten(), prior_spec["resid_std"].flatten()
    if any(float(m) != 0.0 for m in rm):
        raise ValueError(
            "phys_head: the residual stats must be ZERO-MEAN — the neural output is a CORRECTION, and a "
            "mean added to a correction biases the field. The u10/v10 vector-pair funnel in "
            "vernier/data/transforms.py guarantees this; check residual_stats_name"
        )
    if bool(ph.get("compile_solver", False)):
        from vernier.physics.projection3d import compile_solver_kernels

        compile_solver_kernels(log=print if verbose else (lambda _m: None))
    head = WindPhysicsHead(
        prior_spec["cfg"],
        resid_std=(float(rs[0]), float(rs[1])),
        upsample_mode=str(prior_spec["upsample_mode"]),
        solver_mode=str(ph.get("solver", "fsmom2")),
    )
    obj = str(cfg.get("objective", "fm"))
    base_w = float(ph.get("base_loss_weight", 0.0))
    struct_fc_w = float(ph.get("struct_fc_weight", 0.0))
    pair_corr_w = float(ph.get("pair_corr_weight", 0.0) or 0.0)
    pair_min_pairs = int(ph.get("pair_min_pairs", 30) or 0)
    log_s_w = float(ph.get("log_s_weight", 0.0) or 0.0)
    if log_s_w < 0:
        raise ValueError(f"phys_head.log_s_weight must be >= 0 (got {log_s_w})")
    if pair_corr_w < 0 or pair_min_pairs < 2:
        raise ValueError(
            f"phys_head.pair_corr_weight must be >= 0 and pair_min_pairs >= 2 (got {pair_corr_w}, {pair_min_pairs})"
        )
    # Structure-diagnostic bands (train/struct/* telemetry) come from the val
    # diagnostic's cfg.val.struct_bands so train-batch and val
    # curves score the same scales; res_m comes from the prior/target metadata
    # (prior_spec["dx"]), never hardcoded.
    _bands_src = OmegaConf.select(cfg, "val.struct_bands") or []
    _pcfg = cfg.get("phys") or {}
    spec = {
        # Wind channels of the primary stream + its width. (0, 1) / 2 is the wind-only recipe.
        "uv_idx": uv_idx,
        "n_pred": n_pred,
        # Channel names for the per-variable loss telemetry; ch<i> when the prior spec has none.
        "pred_vars": list(prior_spec.get("pred_vars") or [f"ch{i}" for i in range(n_pred)]),
        "variant": variant,
        "objective": obj,  # "regression" (predict_phys_head) | "fm" (phys_mean_cond + euler)
        "head": head,
        "prior_spec": prior_spec,
        "primary": noise_stream_names(raw_model)[0],
        "prior_input_only": bool(ph.get("prior_input_only", False)),
        "bg_input": "bg" in getattr(raw_model, "input_configs", {}),
        "base_w": base_w,
        "struct_fc_w": struct_fc_w,
        "struct_fc_reduction": str(ph.get("struct_fc_reduction", "l2")).lower(),
        "struct_fc_energy_normalization": str(ph.get("struct_fc_energy_normalization", "sqrt_count")),
        "struct_fc_scope": str(OmegaConf.select(cfg, "fgn.divcurl", default="member")),
        "cond_tag": hrrr_cond_tag(cfg),  # raw background used for encoding + skill labels
        # FM struct-term gate — the legacy phys.* machinery verbatim: hard high-t cutoff
        # x t^p weighting (x̂1 is noise-dominated at low t), gate-weighted mean, linear
        # step ramp. Inert under objective=regression (t ≡ 0 there).
        "fm_t_max": float(_pcfg.get("t_max", 1.0)),
        "fm_t_power": float(_pcfg.get("t_power", 2.0)),
        "fm_warmup": max(int(_pcfg.get("warmup_steps", 0) or 0), 1),
        # FM struct reference gain (velocity form): 1 = leash (e = v̂ + x0); g > 1 =
        # match toward g× the mean's texture (e = v̂ + x0 − (g−1)·mean_z).
        "fm_ref_gain": float(1.0 if ph.get("fm_ref_gain", 1.0) is None else ph.get("fm_ref_gain", 1.0)),
        # CurlDiv between the delivered field (mean + residual) and the MEAN itself —
        # final_z/base_z ARE residuals vs the raw background (encode), so the term is
        # exactly CurlDiv(delta_z): "keep the texture the mean gave you".
        "struct_loss": (
            CurlDivLoss(
                band_weights=[float(x) for x in ph.get("struct_band_weights", [0, 1, 1, 1, 1])],
                reduction=str(ph.get("struct_fc_reduction", "l2")),
                energy_normalization=str(ph.get("struct_fc_energy_normalization", "sqrt_count")),
            )
            if struct_fc_w > 0
            else None
        ),
        "struct_bands": [(float(lo), float(hi)) for lo, hi in _bands_src],
        "res_m": float(prior_spec["dx"]),
        # Station-pair losses on the delivered wind (default off), per u10/v10 x val.struct_bands band,
        # pooled over the batch and every DDP rank: placement (1 - corr(Δpred, Δobs)) and amplitude
        # ([log(S_pred / S_obs)]^2, S = Σ squared pair increments).
        "pair_corr_w": pair_corr_w,
        "log_s_w": log_s_w,
        "pair_min_pairs": pair_min_pairs,
    }
    spec_w = float(ph.get("spec_weight", 0.0) or 0.0)
    spec_tau = float(ph.get("spec_tau", 2.0))
    spec_bands = [
        (float(lo), float(hi)) for lo, hi in (ph.get("spec_bands_m") or [[500, 1000], [250, 500], [200, 250]])
    ]
    spec_floor = float(ph.get("spec_floor_frac", 0.01))
    if (
        spec_w < 0
        or spec_tau <= 0
        or spec_floor < 0
        or not spec_bands
        or any(lo <= 0 or hi <= lo for lo, hi in spec_bands)
    ):
        raise ValueError(
            f"phys_head.spec_*: need spec_weight >= 0, spec_tau > 0, spec_floor_frac >= 0 and bands with 0 < lo < hi "
            f"(got {spec_w}, {spec_tau}, {spec_floor}, {spec_bands})"
        )
    # One-sided wind spectral ceiling vs the PRIOR (default off): per sample, the delivered wind's power in each
    # band may reach spec_tau x the prior's; only the overshoot (in log power) is penalised.
    spec.update({"spec_w": spec_w, "spec_tau": spec_tau, "spec_bands_m": spec_bands, "spec_floor_frac": spec_floor})
    # Opt-in: anchor the ceiling's finest band(s) to the prior's OWN spectral slope instead of its power there. A
    # smooth prior (no roughness: ~no power below ~250 m) would otherwise cap the delivered field's finest band at
    # tau x ~0. Per sample, ln P_prior is fit linearly in ln k over the bands inside spec_ref_fit_m and
    # extrapolated to the bands whose upper edge is <= spec_ref_extrap_below_m; the other bands keep the prior.
    ref_x = parse_spec_ref_extrap(ph, spec_bands)
    if ref_x is not None:
        spec["spec_ref_extrap"] = list(ref_x)  # (fit_lo_m, fit_hi_m, below_m)
        # spec_ref_fit_bands_m (default null): measure the prior on THESE bands for the slope fit, whether or not they are
        # ceiling bands (never capped), so a narrower ceiling keeps the 200 m-3.2 km recipe's exact reference
        fit_bands = _ref_fit_bands(ph)
        if fit_bands is not None:
            spec["spec_ref_fit_bands"] = [list(b) for b in fit_bands]
    if obj == "fm":
        # FM gate of the ceiling (fm_wind_spectral_excess): the struct term's phys.* gate unless set — hard t_max
        # cutoff x t^p (x̂1 is noise-dominated at low t), gate-weighted mean, linear step ramp.
        _g = {k: ph.get(k) for k in ("spec_t_max", "spec_t_power", "spec_warmup_steps")}
        spec["spec_t_max"] = spec["fm_t_max"] if _g["spec_t_max"] is None else float(_g["spec_t_max"])
        spec["spec_t_power"] = spec["fm_t_power"] if _g["spec_t_power"] is None else float(_g["spec_t_power"])
        spec["spec_warmup"] = (
            spec["fm_warmup"] if _g["spec_warmup_steps"] is None else max(int(_g["spec_warmup_steps"]), 1)
        )
    if (pair_corr_w > 0 or log_s_w > 0) and not spec["struct_bands"]:
        raise ValueError("phys_head.pair_corr_weight / log_s_weight need val.struct_bands (the pair distance bands)")
    from vernier.temperature_targets import temperature_spec

    spec["temperature"] = temperature_spec(cfg)
    # phys_head.spec_vars (decoder-simple key, merged 2026-11-04): main's ceiling (wind_spectral_excess) covers the
    # u10/v10 pair only; the t2m / td groups (thermo spectral ceiling) were not ported, so they are refused while on.
    spec_vars = [str(v) for v in (ph.get("spec_vars") or ["wind"])]
    if spec_w > 0 and spec_vars != ["wind"]:
        raise ValueError(
            f"phys_head.spec_vars={spec_vars}: only the wind spectral ceiling is on main (the thermo ceiling lives on "
            "yawenz/20261030-decoder-cterm-bottleneck)"
        )
    if base_w > 0:
        import warnings

        warnings.warn(
            "phys_head.base_loss_weight > 0 contributes NO gradient: base_z is the frozen "
            "zero-residual physics, independent of the network. It is a logged reference "
            "term only — use struct_fc_weight for a trainable structural constraint on "
            "the delivered field.",
            stacklevel=2,
        )
    if uv_idx is None:
        _wind_terms = {k: spec.get(k, 0.0) for k in ("struct_fc_w", "spec_w", "pair_corr_w", "log_s_w")}
        _on = sorted(k for k, v in _wind_terms.items() if isinstance(v, (int, float)) and v > 0)
        if _on:
            raise ValueError(f"phys_head: the wind loss terms {_on} need wind outputs (this layout has none)")
    if verbose:
        # Echo the ACTIVE variant + solver preset and every knob they imply: a dropped CLI
        # override should be catchable from the first lines of the log, not post-hoc.
        # (The resolved calibrated scalars are logged separately by the [prior-pins] line.)
        p = prior_spec["cfg"]
        print(
            f"[phys_head] variant={variant} solver={head.solver_mode} "
            f"(momentum: iters={int(p.momentum_iters)} tol={float(p.momentum_tol)} scheme={p.momentum_scheme} "
            f"visc={float(p.momentum_visc)} drag={float(p.momentum_drag)}) "
            f"mesh: layers={int(p.proj3d_layers)} H0={float(p.H0):.0f} alpha={float(p.proj3d_alpha):.4f} "
            f"vgrowth={float(p.proj3d_vgrowth):.2f} cg_iters={int(p.proj3d_iters)} cg_tol={float(p.proj3d_tol):.1e} cg_precond={p.proj3d_precond} "
            f"| objective={obj} cond={spec['cond_tag']} resid_std={[round(s, 4) for s in head.resid_std]} "
            f"base_w={base_w} struct_fc_w={struct_fc_w} "
            f"struct_fc_reduction={spec['struct_fc_reduction']} "
            f"struct_fc_energy_normalization={spec['struct_fc_energy_normalization']} "
            f"struct_fc_scope={spec['struct_fc_scope']} "
            f"pair_corr_w={pair_corr_w} log_s_w={log_s_w} pair_min_pairs={pair_min_pairs}"
            + (
                f" fm_gate(t_max={spec['fm_t_max']} t_power={spec['fm_t_power']} warmup={spec['fm_warmup']}) "
                f"fm_ref_gain={spec['fm_ref_gain']}"
                + (
                    f" spec_w={spec_w} spec_tau={spec_tau} spec_bands_m={spec_bands} spec_floor_frac={spec_floor} "
                    f"spec_ref_extrap={spec.get('spec_ref_extrap')} spec_gate(t_max={spec['spec_t_max']} "
                    f"t_power={spec['spec_t_power']} warmup={spec['spec_warmup']})"
                    if spec_w > 0
                    else ""
                )
                if obj == "fm"
                else ""
            )
        )
    return spec


def phys_inputs(prior_spec: dict, batch: dict, cond_streams: dict, pcfg):
    """Batch -> ``(PhysCtx, pin)``: the wind physics context plus the full
    :func:`vernier.train.prior_physics_inputs` dict it was built from (PHYSICAL units). The
    thermo mean reads the de-normalized ``hrrr`` conditioner, the fine grid and the
    optional thermo child from the same ``pin`` the wind solve uses.

    Reuses :func:`vernier.train.prior_physics_inputs`, so the mean and the prior can never
    disagree about what the physics is fed."""
    from vernier.physics import PhysCtx
    from vernier.train import prior_physics_inputs

    pin = prior_physics_inputs(prior_spec, batch, cond_streams, pcfg)
    ctx = PhysCtx(
        elevation_m=pin["ele"],
        z0=pin["z0"],
        d=pin["d"],
        z0_coarse=pin["z0c"],
        hw=pin["hw"],
        dx=prior_spec["dx"],
        meta=pin["meta"],
        t2m=pin["t2m"],
        skin_t=pin["skin_t"],
        cloud=pin["cloud"],
        rotation=pin["rotation"],  # hrrr_wind_frame=earth: earth winds in/out, grid-frame solve
        elevation_halo=pin.get("ele_halo"),  # prior.terrain_halo: the padded / anomaly-forced solve's terrain
    )
    return ctx, pin


# ---------------------------------------------------------------------------
# THE prediction function
# ---------------------------------------------------------------------------


def _wind_mean(head, prior_spec: dict, u_lr, v_lr, u_bg, v_bg, ctx, diag: dict, wn_uv=None):
    """The physics mean's WIND channels: the mesh solve A = solve(construct(HRRR)), or — under
    ``prior.wind_mean=background`` (the thermo-only ablation) — the interpolated background
    itself, so the wind residual mean is exactly zero and no solve runs, or — under
    ``prior.wind_mean=wn`` — the WindNinja archive's wind (``wn_uv`` from
    :func:`vernier.train.prior_physics_inputs`, background where it has no data), no solve.
    With ``prior.hybrid_fine`` the bands finer than ``hybrid_octaves`` come from a second solve
    (overridden knobs) or WindNinja (:func:`vernier.train.hybrid_wind`)."""
    mode = prior_spec.get("wind_mean", "solve")
    if mode == "background":
        return u_bg, v_bg
    if mode == "wn":
        if wn_uv is None:
            raise ValueError("prior.wind_mean=wn: no WindNinja wind in the physics inputs")
        diag["wn_cover"] = float(wn_uv[2].float().mean())
        return wn_uv[0], wn_uv[1]
    u_prop, v_prop, aux = head.construct(u_lr, v_lr, ctx)
    u_m, v_m = head.solve(u_prop, v_prop, ctx, aux, diag=diag)
    if prior_spec.get("hybrid_wn"):
        from vernier.train import hybrid_wind

        if wn_uv is None:
            raise ValueError("prior.hybrid_fine=wn: no WindNinja wind in the physics inputs")
        diag["wn_cover"] = float(wn_uv[2].float().mean())
        return hybrid_wind(u_m, v_m, wn_uv[0], wn_uv[1], prior_spec["hybrid_octaves"])
    if prior_spec.get("hybrid_fine"):
        from vernier.train import hybrid_wind

        fine = copy.copy(head)
        fine.cfg = dataclasses.replace(head.cfg, **prior_spec["hybrid_fine"])
        fu, fv, faux = fine.construct(u_lr, v_lr, ctx)
        u_f, v_f = fine.solve(fu, fv, ctx, faux, diag={})
        u_m, v_m = hybrid_wind(u_m, v_m, u_f, v_f, prior_spec["hybrid_octaves"])
    return u_m, v_m


@torch.no_grad()
def _fill_thermo_mean(mean_z: torch.Tensor, prior_spec: dict, batch: dict, pin: dict) -> dict:
    """Fill extra-variable mean channels in place and return their physical fields.

    Regression and FM use the same registered background, thermo prior and residual
    ruler. The caller supplies the already prepared physics inputs, so neither the
    wind solve nor its input preparation is repeated for the thermo channels.
    """
    from vernier.train import thermo_prior_fields

    thermo_mean = {}
    for var, (prior_f, bg_f) in thermo_prior_fields(prior_spec, batch, pin).items():
        # apply_phys_head requires a zero-mean const: ruler for the extra-vars layout.
        mean_z[:, prior_spec["thermo_pred"][var]] = (prior_f - bg_f) / prior_spec["thermo_resid_stats"][var][1]
        thermo_mean[var] = prior_f
    return thermo_mean


def predict_phys_head(
    model,
    targets: dict,
    metadata: dict,
    cond_streams: dict,
    batch: dict,
    spec: dict,
    *,
    amp: bool = False,
    num_members: int = 1,
    z: torch.Tensor | None = None,
    dropout_context=None,
    _mean: dict | None = None,
    pyramid_context=None,
) -> dict:
    """THE physics-mean predictor — used identically by training, validation, rendering
    and offline inference. ``_mean`` (``solve_physics_mean`` / ``correct_physics_mean``) supplies an
    already-solved (or Searchlight-stitched) mean instead of solving here.

    PHYSICS AS THE MEAN: A = solve(construct(raw HRRR background)) is
    computed FIRST and fully DETACHED — no adjoint ever runs, the network trains around a
    frozen mean. The primary stream carries encode(A) (the mean in the output's own
    residual z-ruler), and the delivered field is A + decode(delta): NO solve after the
    network, so final_z == base_z + delta_z exactly (encode is linear) and the obs target
    keeps the shared residual z-space bit-for-bit. Zero residual delivers A itself.

    ``targets`` supplies shapes for :func:`regression_inputs` only."""
    ps, head, variant = spec["prior_spec"], spec["head"], spec["variant"]
    if variant != "physics_mean":
        raise ValueError(f"unknown phys_head variant {variant!r}")
    if spec.get("objective") == "fm":
        raise ValueError(
            "predict_phys_head is the deterministic (objective=regression) path — an FM "
            "physics_mean run injects the mean via phys_mean_cond and samples with euler_sample"
        )
    primary = spec["primary"]
    dev = cond_streams["hrrr"].device
    t0 = torch.zeros(cond_streams["hrrr"].shape[0], device=dev, dtype=torch.float32)
    xts = regression_inputs(cond_streams, targets, ps.get("ref_frame") if ps else None)

    # Training passes DDP while validation passes the raw module.
    from vernier.fgn_mode import model_ensemble_enabled

    is_fgn = model_ensemble_enabled(model)
    if z is not None and not is_fgn:
        raise ValueError("explicit z requires FGNEarthDiT")
    if pyramid_context is not None and not is_fgn:
        raise ValueError("pyramid_context requires FGNEarthDiT")
    if num_members != 1 and not is_fgn:
        raise ValueError("num_members>1 requires FGNEarthDiT")

    def _fwd(x: dict) -> list:
        model_kwargs = {"num_members": num_members, "z": z} if is_fgn else {}
        if dropout_context is not None:
            model_kwargs["dropout_context"] = dropout_context
        if pyramid_context is not None:
            model_kwargs["pyramid_context"] = pyramid_context
        if amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return forward_noised(model, x, t0, metadata, cond_streams, **model_kwargs)
        return forward_noised(model, x, t0, metadata, cond_streams, **model_kwargs)

    if _mean is None:
        _mean = solve_physics_mean(spec, batch, cond_streams)
    pin = _mean.get("inputs")
    if pin is None:  # a stitched Searchlight mean carries no batch inputs; the thermo / temperature paths need them
        if spec.get("temperature") or int(spec.get("n_pred", 2)) != 2:
            if not batch:
                raise ValueError("Multi-variable Searchlight needs batch physics inputs")
            _, pin = phys_inputs(ps, batch, cond_streams, head.cfg)
        else:
            pin = {}
    u_bg, v_bg = _mean["u_bg"], _mean["v_bg"]
    # NO-WIND layout (uv_idx None, e.g. the [t2m, td] thermo-only arm): no wind pair, no solve, no wind decode.
    no_wind = spec.get("uv_idx") is None
    if no_wind and is_fgn:
        raise ValueError("the no-wind phys_head layout is deterministic only (no FGN members)")
    # Wind channels of the primary stream (by name, via the prior spec). Two 4-var layouts:
    #  * phys_head.temperature_mode (spec["temperature"]): the mean is wind-only here and the
    #    temperature block below concatenates / routes t2m, td (u10, v10 first, always).
    #  * EXTRA output variables without it (phys_mean_fc_4vars: [t2m, td, u10, v10] [+ skin_t]):
    #    t2m/td take the THERMO prior as their mean — the calibrated lapse physics
    #    (vernier.physics.thermo), on the same detached footing as the wind solve. Its neutral
    #    reference is the lifted background bit-exact, so with every thermo knob at 0 (or no
    #    thermo prior in the spec) those channels sit at mean_z == 0 (mean == interpolated
    #    background) and the network output is their full correction.
    # The wind-only recipe takes the byte-identical legacy path below. Channel axis =
    # ndim-4 for both (B,C,T,H,W) and FGN (K,B,C,T,H,W).
    temp = spec.get("temperature")
    uv = (0, 1) if no_wind else tuple(spec["uv_idx"])
    n_pred = int(spec.get("n_pred", 2))
    wind_only = not no_wind and n_pred == 2 and uv == (0, 1)
    extra = not (temp or wind_only)  # the extra-vars layout: mean_z/final_z carry n_pred channels

    diag: dict = _mean.get("diag", {})  # mesh/momentum convergence diagnostics (filled by the mean solve)
    u_mean: torch.Tensor | None = None
    v_mean: torch.Tensor | None = None
    thermo_mean: dict = {}  # {var: physical-K prior field} — the thermo channels' mean (diagnostics)
    if no_wind:
        # every channel starts at the background (mean_z 0); the thermo prior fills its channels below
        mean_z = torch.zeros(tuple(xts[primary].shape), device=dev, dtype=torch.float32)
    else:
        with torch.no_grad():
            u_mean, v_mean = _mean["u_mean"], _mean["v_mean"]
            mean_z_uv = head.encode(u_mean, v_mean, u_bg, v_bg)  # (B, 2, T, H, W)
        if not extra:
            mean_z = mean_z_uv
        else:
            mean_z = mean_z_uv.new_zeros((mean_z_uv.shape[0], n_pred) + tuple(mean_z_uv.shape[2:]))
            mean_z[:, list(uv)] = mean_z_uv
    if extra:
        thermo_mean = _fill_thermo_mean(mean_z, ps, batch, pin)
    # Only the PRIMARY stream changes; cond_streams (raw coarse HRRR, terrain, and the
    # configured rough/aef/aux extras) pass through untouched, so the backbone sees the
    # mean AND the raw background.
    xts_m = dict(xts)
    mean_in = mean_z.detach()
    xts_m[primary] = mean_in.to(xts[primary].dtype)
    temp_base = None
    if temp:
        from vernier.temperature_targets import temperature_base, temperature_input, temperature_shift

        # temperature_mean=prior: the thermo prior's physical shift, from the SAME physics
        # inputs as the wind solve (None under the bicubic mean).
        shift = temperature_shift(spec, batch, cond_streams, pin)
        temp_x = temperature_input(spec, cond_streams, mean_z.shape[-2:], shift).detach()
        temp_base = temperature_base(spec, temp_x, shift)
        if temp["mode"] == "single_xt":
            xts_m[primary] = torch.cat([mean_in, temp_x], dim=1).to(xts[primary].dtype)
        else:
            xts_m["xt_temp"] = temp_x.to(xts["xt_temp"].dtype)
    if spec.get("bg_input"):
        # the exact 100 m HRRR lift (the residual baseline), z-scored like the coarse hrrr stream
        bm, bs = ps["bg_norm"]
        bg = batch.get("bg_lift")
        if not isinstance(bg, torch.Tensor):
            raise KeyError("phys_head.bg_input needs `bg_lift` in the batch (hrrr_registered ships it)")
        cond_streams = {**cond_streams, "bg": ((bg.float().to(dev) - bm) / bs).to(cond_streams["hrrr"].dtype)}
    preds = _fwd(xts_m)
    # Preserve the fixed physical prior BEFORE a prior-input-only ablation resets
    # the delivery baseline. W4 weights direction by this field, never by A+delta.
    u_prior = None if no_wind else (u_mean, v_mean)
    if spec.get("prior_input_only"):
        # The prior was an INPUT only: deliver background + correction (base_z = 0 is the
        # background in the residual z-space; mean_z stays the input above and in thermo_mean).
        mean_z = torch.zeros_like(mean_z)
        u_mean, v_mean = u_bg, v_bg
    delta_z = preds[0].float()
    if no_wind:
        # no wind pair: every channel is its (thermo-prior or zero) mean + the network's correction
        return {
            "variant": variant,
            "final_z": mean_z + delta_z,
            "finals": {primary: mean_z + delta_z},
            "corrections": {primary: delta_z},
            "base_z": mean_z,
            "delta_z": delta_z,
            "delta": None,
            "u_final": None,
            "u_bg": None,
            "thermo_mean": thermo_mean,
            "diag": diag,
        }
    assert u_mean is not None and v_mean is not None  # the wind layouts (no_wind returned above)
    # the wind pair of the correction — what the head decodes and CurlDiv sees
    delta_z_uv = (
        delta_z if wind_only else delta_z.index_select(delta_z.ndim - 4, torch.as_tensor(uv, device=delta_z.device))
    )
    if is_fgn:
        K, B = delta_z.shape[:2]
        delta = head.decode(delta_z_uv.flatten(0, 1)).reshape(K, B, *delta_z_uv.shape[2:])
        base_z = mean_z
        u_final = u_mean.unsqueeze(0) + delta[:, :, 0]
        v_final = v_mean.unsqueeze(0) + delta[:, :, 1]
        final_z = base_z.unsqueeze(0) + (delta_z if extra else delta_z_uv)
    else:
        delta = head.decode(delta_z_uv)  # (B, 2, T, H, W) m/s — scale-only sigma_r, wind only
        base_z = mean_z
        u_final, v_final = u_mean + delta[:, 0], v_mean + delta[:, 1]
        if not extra:
            final_z = head.encode(u_final, v_final, u_bg, v_bg)
        else:
            # Extra channels: their (thermo-prior or zero) mean + correction. Wind channels:
            # encode(delivered), the same expression as the wind-only path (encode is
            # linear, so it equals base_z + delta_z there too).
            final_z = base_z + delta_z
            final_z[:, list(uv)] = head.encode(u_final, v_final, u_bg, v_bg)
    finals = {primary: final_z}
    # The network's own correction per supervised stream, channel-aligned with ``finals``
    # (final = mean + correction): delta_z for the primary stream (all channels — the wind
    # pair, the extra/thermo channels and the single_xt temperature pair), preds[1] for a
    # separate xt_temp stream. Consumed by the bullseye / fineband station-burn-in metric.
    corrections = {primary: delta_z}
    if temp:
        assert temp_base is not None
        baseline = temp_base.unsqueeze(0) if is_fgn else temp_base
        if temp["mode"] == "single_xt":
            final_z = torch.cat([final_z, baseline + delta_z.narrow(delta_z.ndim - 4, 2, 2)], dim=delta_z.ndim - 4)
            base_z = torch.cat([base_z, temp_base], dim=1)
            finals[primary] = final_z
        else:
            finals["xt_temp"] = baseline + preds[1].float()
            corrections["xt_temp"] = preds[1].float()
    # The delivered field — there is nothing downstream of the network.
    return {
        "variant": variant,
        "final_z": final_z,  # FGN: (K,B,2,T,H,W); base model: (B,2,T,H,W)
        "finals": finals,  # Every supervised stream, in loader residual z-space.
        "corrections": corrections,  # {stream: the network's correction}, aligned with finals
        "base_z": base_z,  # encode(A), broadcastable across FGN members
        "delta_z": delta_z,  # the neural residual (model z)
        "delta": delta,  # its physical decode [m/s]
        "u_final": (u_final, v_final),  # delivered physical wind [m/s]
        "u_mean": (u_mean, v_mean),  # the solved physics mean A [m/s] (None, None on the no-wind layout)
        "u_bg": (u_bg, v_bg),  # raw interpolated background [m/s] — the encode baseline
        "u_prior": u_prior,  # frozen physical prior [m/s], shared across ensemble members
        "thermo_mean": thermo_mean,  # {t2m/td: thermo-prior mean [K]}; empty without a thermo prior
        "diag": diag,  # mesh cg_iters/cg_rel_res + mom_rounds/mom_rel_change
    }


@torch.no_grad()
def solve_physics_mean(spec: dict, batch: dict, cond_streams: dict) -> dict:
    """Detached physics solve, shared by training/validation and Searchlight's physics provider.

    Returns ``{"u_mean", "v_mean", "u_bg", "v_bg", "diag", "inputs"}``; ``u_mean``/``v_mean`` are None
    on the no-wind layout (``uv_idx`` None), where the mean is the background."""
    ps, head = spec["prior_spec"], spec["head"]
    ctx, pin = phys_inputs(ps, batch, cond_streams, head.cfg)
    uv_lr, u_bg, v_bg = pin["uv_lr"], pin["u_bg"], pin["v_bg"]
    diag: dict = {}
    if spec.get("uv_idx") is None:
        return {"u_mean": None, "v_mean": None, "u_bg": u_bg, "v_bg": v_bg, "diag": diag, "inputs": pin}
    u_mean, v_mean = _wind_mean(head, ps, uv_lr[:, 0], uv_lr[:, 1], u_bg, v_bg, ctx, diag, wn_uv=pin.get("wn_uv"))
    return {"u_mean": u_mean, "v_mean": v_mean, "u_bg": u_bg, "v_bg": v_bg, "diag": diag, "inputs": pin}


def correct_physics_mean(
    model,
    targets,
    metadata,
    cond_streams,
    spec,
    mean,
    *,
    amp=False,
    num_members=1,
    z=None,
    dropout_context=None,
    batch=None,
):
    """Apply the training predictor to a previously solved (or Searchlight-stitched) mean."""
    return predict_phys_head(
        model,
        targets,
        metadata,
        cond_streams,
        batch or {},
        spec,
        amp=amp,
        num_members=num_members,
        z=z,
        dropout_context=dropout_context,
        _mean=mean,
    )


def phys_head_sampler(
    spec: dict,
    batch: dict,
    *,
    num_members: int = 1,
    z: torch.Tensor | None = None,
    dropout_context=None,
    pyramid_context=None,
    corrections_out: dict | None = None,
):
    """Wrap :func:`predict_phys_head` in :func:`vernier.sample.regress_predict`'s signature.

    The eval / render / inference sites all select a predictor as
    ``regress_predict if regression else euler_sample`` and then call it uniformly; this
    adapter lets them splice the physics mean in with a one-line change and NO knowledge
    of it, which is what keeps "one prediction function across training, validation,
    rendering and inference" true rather than aspirational.

    ``x0`` carries the noise-stream shapes (it IS ``targets`` at these sites); the recipe
    ignores x0 VALUES; FGN randomness comes from ``z`` (random when omitted).
    ``nfe``/``clean_out`` are inert.

    ``corrections_out``: when given, every call fills it with the network's own correction
    per returned stream (``delta_z`` for the primary, the xt_temp head output otherwise),
    shaped like the returned prediction — the delivered field minus the physics mean. The
    returned predictions themselves are unchanged."""

    @torch.no_grad()
    def _sample(model, x0, *, metadata=None, cond_streams=None, **_ignored):
        single = torch.is_tensor(x0)
        like = {spec["primary"]: x0} if single else x0
        out = predict_phys_head(
            model,
            like,
            metadata or {},
            cond_streams or {},
            batch,
            spec,
            num_members=num_members,
            z=z,
            dropout_context=dropout_context,
            pyramid_context=pyramid_context,
        )

        def _shape(value: torch.Tensor, k: str) -> torch.Tensor:
            pred = value.to(like[k].dtype)
            if num_members == 1 and pred.ndim == like[k].ndim + 1:
                pred = pred[0]
            return pred

        finals = out.get("finals", {spec["primary"]: out["final_z"]})
        result = {k: _shape(value, k) for k, value in finals.items()}
        if corrections_out is not None:
            corrections_out.clear()
            corr = out.get("corrections", {spec["primary"]: out["delta_z"]})
            corrections_out.update({k: _shape(corr[k], k) for k in finals if k in corr})
        return result[spec["primary"]] if single else result

    return _sample


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------


@torch.no_grad()
def per_var_loss_diag(pred: torch.Tensor, target, mask, spec: dict, loss_fn, weights=None) -> dict[str, float]:
    """Per-variable split of the pooled station loss, for telemetry only (no gradient).

    ``loss_final/<var>`` is ``loss_fn`` (the run's own ``masked_mae``/``masked_mse``) on that
    channel alone, in the model's residual z-ruler — the number the pooled loss averages.
    ``loss_share/<var>`` is the channel's fraction of the pooled loss numerator
    (count x per-channel loss), so the shares sum to 1. FGN member predictions (an extra
    leading K axis) are skipped."""
    names = spec.get("pred_vars") or []
    # No station target (FGN member paths / DivCurl-only callers pass None): nothing to split.
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        return {}
    if pred.ndim != target.ndim or pred.shape[1] != len(names):
        return {}
    n_ch = pred.shape[1]
    per_var_mask = mask is not None and mask.shape[1] == n_ch
    losses, counts = [], []
    for i in range(n_ch):
        m_i = mask[:, i : i + 1] if (per_var_mask and mask is not None) else mask
        w_i = weights[i : i + 1] if weights is not None else None  # per-CHANNEL vector
        losses.append(float(loss_fn(pred[:, i : i + 1].float(), target[:, i : i + 1], m_i, weights=w_i)))
        if m_i is None:
            counts.append(float(pred[:, i : i + 1].numel()))
        else:
            counts.append(float(m_i.to(pred.dtype).expand_as(pred[:, i : i + 1]).sum()))
    total = sum(c * v for c, v in zip(counts, losses) if c > 0)
    out: dict[str, float] = {}
    for name, v, c in zip(names, losses, counts):
        if c <= 0:
            continue  # no valid cell for this variable in the batch: nothing to report
        out[f"loss_final/{name}"] = v
        out[f"loss_share/{name}"] = c * v / total if total > 0 else float("nan")
    return out


def phys_head_losses(
    out: dict, final_loss: torch.Tensor, target, mask, spec: dict, loss_fn, weights=None, *, var_diag: bool = True
):
    """``(loss, parts)`` for one step, given the final station loss the caller already
    computed from ``out["final_z"]``.

    The DEFAULT training loss is that final term and NOTHING else. It is the run's
    ``masked_mae``/``masked_mse``, which reduce as ``(err * m).sum() / m.sum()`` over the
    WHOLE batch — so a sample with no stations in its window contributes neither error nor
    count, rather than diluting a per-sample mean with a spurious zero.

    ``base_loss_weight`` (the same loss against the mean itself — diagnostic, zero
    gradient) and ``struct_fc_weight`` (CurlDiv between the delivered field and the mean,
    i.e. exactly CurlDiv(delta_z)) stay configurable and default to 0. There is
    deliberately no dense analysis supervision and no soft mass loss — mass consistency
    is enforced BY the mean solve, not by a penalty.

    ``var_diag=False`` skips the :func:`per_var_loss_diag` telemetry (one host sync per
    channel); the trainer only asks for it on its logging steps."""
    parts: dict = {"final": final_loss}  # loss tensors + the "band_diag" / "var_diag" float dicts
    _vd = per_var_loss_diag(out["final_z"], target, mask, spec, loss_fn, weights) if var_diag else {}
    if _vd:
        parts["var_diag"] = _vd
    loss = final_loss
    if spec["base_w"] > 0:
        # DIAGNOSTIC ONLY — build_phys_head_spec warns about this. base_z is the pure
        # frozen physics with no neural input, so this term has identically zero
        # gradient; it moves the logged number, never the weights.
        parts["base"] = loss_fn(out["base_z"].float(), target, mask, weights=weights)
        loss = loss + spec["base_w"] * parts["base"]
    if spec["struct_fc_w"] > 0:
        # The physics mean cancels from the derivative error, leaving delta_z.
        # Historical `member` scope scores every member independently. FGN's optional
        # `mean` scope first averages the correction and constrains only that product;
        # Fair CRPS/ES retain K and therefore require member scope.
        _bo: dict = {}
        _sl = spec["struct_loss"].to(out["final_z"].device)
        delta_z = out["delta_z"].float()
        # CurlDiv is a functional of the WIND pair; drop any extra (thermo) channels.
        _uv = tuple(spec.get("uv_idx", (0, 1)))
        if int(spec.get("n_pred", 2)) != 2 or _uv != (0, 1):
            delta_z = delta_z.index_select(delta_z.ndim - 4, torch.as_tensor(_uv, device=delta_z.device))
        scope = spec.get("struct_fc_scope", "member")
        if scope == "mean":
            if delta_z.ndim != 6:
                raise ValueError("struct_fc_scope=mean requires an FGN tensor shaped (K,B,2,T,H,W)")
            struct_input = delta_z.mean(0)
        else:
            struct_input = (
                delta_z.flatten(0, 1)
                if delta_z.ndim == 6 and _sl.reduction not in {"fair_crps", "fair_energy"}
                else delta_z
            )
        parts["struct_fc"] = _sl(struct_input, bands_out=_bo).mean()
        loss = loss + spec["struct_fc_w"] * parts["struct_fc"]
        parts.setdefault("band_diag", {}).update({f"struct_fc/{k}": float(v.mean().detach()) for k, v in _bo.items()})
    if spec.get("spec_w", 0.0) > 0:
        parts["spec"], sdiag = wind_spectral_excess(
            out["final_z"],
            out["base_z"],
            tuple(spec.get("uv_idx", (0, 1))),
            res_m=float(spec["res_m"]),
            bands_m=spec["spec_bands_m"],
            tau=float(spec["spec_tau"]),
            floor_frac=float(spec["spec_floor_frac"]),
            ref_extrap=tuple(spec["spec_ref_extrap"]) if spec.get("spec_ref_extrap") else None,
            ref_fit_bands=[tuple(b) for b in spec["spec_ref_fit_bands"]] if spec.get("spec_ref_fit_bands") else None,
        )
        loss = loss + spec["spec_w"] * parts["spec"]
        parts.setdefault("band_diag", {}).update(sdiag)
    pw, lw = spec.get("pair_corr_w", 0.0), spec.get("log_s_w", 0.0)
    if pw > 0 or lw > 0:
        corr, logs, pdiag = _pair_losses(out, target, mask, spec)
        parts["pair_corr"], parts["log_s"] = corr, logs
        # x world size: the pooled losses are global, and DDP averages gradients over ranks
        loss = loss + _world_size() * (pw * corr + lw * logs)
        parts.setdefault("band_diag", {}).update(pdiag)
    return loss, parts


def _band_masks(h: int, w: int, res_m: float, bands_m, device) -> list[torch.Tensor]:
    """Boolean (h, w) masks over the FFT grid, one per ``(lo, hi)`` wavelength band in metres (lo <= wavelength < hi)."""
    fy = torch.fft.fftfreq(h, d=res_m, device=device)[:, None]
    fx = torch.fft.fftfreq(w, d=res_m, device=device)[None, :]
    k = torch.sqrt(fy * fy + fx * fx)
    lam = torch.where(k > 0, 1.0 / k.clamp(min=1e-12), torch.full_like(k, float("inf")))
    masks = [(lam >= lo) & (lam < hi) for lo, hi in bands_m]
    if any(not bool(m.any()) for m in masks):
        raise ValueError(f"spectral bands {bands_m} m: a band holds no FFT bin on a {h}x{w} grid at {res_m} m")
    return masks


def band_power(z: torch.Tensor, idx: tuple[int, ...], res_m: float, bands_m) -> torch.Tensor:
    """Per-sample power summed over the channels ``idx`` in each wavelength band: ``(N, n_bands)``.

    ``z`` is ``(..., C, T, H, W)`` (any leading batch / member dims); every (sample, member, frame) is one
    spectrum. Each field has its mean removed and a 2-D Hann window applied (so the crop edges add no
    spurious fine-scale power); the band power is the mean ``|FFT|^2`` over the FFT bins in the band."""
    h, w = z.shape[-2], z.shape[-1]
    c = len(idx)
    x = z.index_select(z.ndim - 4, torch.as_tensor(idx, device=z.device)).float()  # (..., c, T, H, W)
    x = x.movedim(-4, -3).reshape(-1, c, h, w)  # (N, c, H, W), N = leading dims x T
    win = torch.outer(
        torch.hann_window(h, periodic=False, device=z.device), torch.hann_window(w, periodic=False, device=z.device)
    )
    x = (x - x.mean(dim=(-2, -1), keepdim=True)) * win
    p = (torch.fft.fft2(x).abs() ** 2).sum(1) / float(h * w)  # (N, H, W): summed over the channels
    return torch.stack([p[:, m].mean(-1) for m in _band_masks(h, w, res_m, bands_m, z.device)], dim=-1)


def wind_band_power(z: torch.Tensor, uv_idx: tuple[int, int], res_m: float, bands_m) -> torch.Tensor:
    """Per-sample wind power ``P_u + P_v`` in each wavelength band: ``(N, n_bands)`` (:func:`band_power` on
    the wind pair)."""
    return band_power(z, uv_idx, res_m, bands_m)


def spectral_excess_rows(
    final_z: torch.Tensor,
    base_z: torch.Tensor,
    idx: tuple[int, ...],
    *,
    res_m: float,
    bands_m,
    tau: float,
    floor_frac: float,
    ref_extrap: tuple[float, float, float] | None = None,
    ref_fit_bands=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ceiling's per-row terms ``(relu(e)^2, ln(P_gen / ref))``, each ``(N, n_bands)`` with N = the leading
    dims x T of :func:`band_power` (sample-major). The ratio still carries ``final_z``'s graph. :func:`spectral_excess`
    (the regression term) is the mean of the first; :func:`fm_wind_spectral_excess` gate-weights it per sample."""
    pg = band_power(final_z, idx, res_m, bands_m)
    with torch.no_grad():
        pp = band_power(base_z.detach(), idx, res_m, bands_m)
        if ref_extrap is not None and ref_fit_bands:
            pf = band_power(base_z.detach(), idx, res_m, ref_fit_bands)
            pp = extrapolated_band_ref_from(pp, bands_m, pf, ref_fit_bands, below_m=float(ref_extrap[2]))
        elif ref_extrap is not None:
            pp = extrapolated_band_ref(pp, bands_m, ref_extrap)
        ref = torch.maximum(pp, floor_frac * pp.mean(0, keepdim=True)).clamp(min=1e-20)
    ratio = torch.log(pg.clamp(min=1e-20)) - torch.log(ref)
    return torch.relu(ratio - math.log(tau)).pow(2), ratio


def spectral_excess(
    final_z: torch.Tensor,
    base_z: torch.Tensor,
    idx: tuple[int, ...],
    *,
    res_m: float,
    bands_m,
    tau: float = 2.0,
    floor_frac: float = 0.01,
    name: str = "wind",
    ref_extrap: tuple[float, float, float] | None = None,
    ref_fit_bands=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One-sided spectral ceiling vs the prior on the channels ``idx``: ``(loss, diag)``.

    Per sample and band j: ``e_j = ln P_gen,j - ln max(P_prior,j, f_j) - ln tau`` with ``f_j = floor_frac x`` the
    batch-mean prior power in band j (so near-flat prior tiles — open water, plains — do not give an unbounded
    ratio), and ``loss = mean(relu(e)^2)``. Power below ``tau x`` the prior's costs nothing, and the gradient only
    ever lowers the delivered field's power in the bands that overshoot. ``base_z`` (the prior's residual) is
    detached. FGN (``final_z`` one dim longer than ``base_z``): the K-member ENSEMBLE MEAN is scored, so the
    ceiling never constrains the member spread. ``final_z``/``base_z`` are residuals vs the bicubic background,
    which carries ~no power at sub-km wavelengths, so these are the full-field spectra there.

    ``ref_extrap = (fit_lo_m, fit_hi_m, below_m)``: the reference of every band with upper edge <= ``below_m`` is the
    prior's own spectrum extrapolated from the bands inside ``[fit_lo_m, fit_hi_m]`` (:func:`extrapolated_band_ref`),
    not its power there (the band powers are per-bin means, i.e. a spectral density, so ln P is linear in ln k for a
    power law when the fit and target bands share one edge ratio, as the 2:1 ceiling bands do; unequal ratios bias the
    extrapolation by a few percent). ``ref_fit_bands`` (with ``ref_extrap``): fit the slope on the prior's power in
    THESE bands instead (measured here, never capped; :func:`extrapolated_band_ref_from`), so a ceiling on fewer bands keeps
    the reference of a wider one.

    ``diag``: ``spec/<name>_excess_raw`` = mean ``ln(P_gen / P_prior)`` (no tau, no relu) and one entry per band."""
    if final_z.ndim == base_z.ndim + 1:  # FGN members (K, B, ...): cap the ENSEMBLE MEAN's spectrum, never a member's
        final_z = final_z.mean(0)  # (Ando's adopted form, d6d220bf: a per-member ceiling would shrink the spread)
    excess, ratio = spectral_excess_rows(
        final_z,
        base_z,
        idx,
        res_m=res_m,
        bands_m=bands_m,
        tau=tau,
        floor_frac=floor_frac,
        ref_extrap=ref_extrap,
        ref_fit_bands=ref_fit_bands,
    )
    loss = excess.mean()
    r = ratio.detach().mean(0)
    diag = {f"spec/{name}_excess_raw": float(r.mean())}
    diag.update({f"spec/{name}_excess_raw_{int(lo)}_{int(hi)}m": float(v) for (lo, hi), v in zip(bands_m, r)})
    return loss, diag


def _ref_fit_bands(ph) -> list[tuple[float, float]] | None:
    """``phys_head.spec_ref_fit_bands_m`` (default null) -> the anchor's fit bands, or None (fit on the ceiling bands)."""
    fb = ph.get("spec_ref_fit_bands_m")
    if not fb:
        return None
    out = [(float(lo), float(hi)) for lo, hi in fb]
    if len(out) < 2 or any(not 0 < lo < hi for lo, hi in out):
        raise ValueError(f"phys_head.spec_ref_fit_bands_m: need >= 2 bands with 0 < lo < hi, got {fb}")
    return out


def parse_spec_ref_extrap(ph, spec_bands) -> tuple[float, float, float] | None:
    """``phys_head.spec_ref_extrap`` -> ``(fit_lo_m, fit_hi_m, below_m)`` or None (off). Needs >= 2 ceiling bands inside
    ``spec_ref_fit_m`` and >= 1 band whose upper edge is <= ``spec_ref_extrap_below_m`` (at or below the fit range)."""
    if not bool(ph.get("spec_ref_extrap", False)):
        return None
    fit_m = [float(x) for x in (ph.get("spec_ref_fit_m") or [800, 3200])]
    below = float(ph.get("spec_ref_extrap_below_m", 400))
    fit_bands = _ref_fit_bands(ph)
    if fit_bands is not None:  # the fit bands are measured separately: they need not be ceiling bands
        fit_m = [min(lo for lo, _ in fit_bands), max(hi for _, hi in fit_bands)]
        spec_fit = fit_bands
    else:
        spec_fit = spec_bands
    n_fit = sum(1 for lo, hi in spec_fit if len(fit_m) == 2 and lo >= fit_m[0] and hi <= fit_m[1])
    n_app = sum(1 for lo, hi in spec_bands if hi <= below)
    if len(fit_m) != 2 or n_fit < 2 or n_app < 1 or below > fit_m[0]:
        raise ValueError(
            f"phys_head.spec_ref_extrap: need >= 2 spec_bands_m inside spec_ref_fit_m {fit_m} and >= 1 band with hi <= "
            f"spec_ref_extrap_below_m {below} (<= the fit range), got bands {spec_bands}"
        )
    return (fit_m[0], fit_m[1], below)


def extrapolated_band_ref(pp: torch.Tensor, bands_m, ref_extrap: tuple[float, float, float]) -> torch.Tensor:
    """``pp`` (N, n_bands) with the bands whose upper edge is <= ``below_m`` replaced, per sample, by the least-squares
    power law ``ln P = a + b ln k`` fit over the bands inside ``[fit_lo_m, fit_hi_m]`` (k = the band's geometric-centre
    wavenumber). Bands outside both sets are returned unchanged."""
    fit_lo, fit_hi, below = ref_extrap
    lnk = pp.new_tensor([-0.5 * (math.log(lo) + math.log(hi)) for lo, hi in bands_m])
    fit = [j for j, (lo, hi) in enumerate(bands_m) if lo >= fit_lo and hi <= fit_hi]
    app = [j for j, (lo, hi) in enumerate(bands_m) if hi <= below]
    x = lnk[fit]
    y = torch.log(pp[:, fit].clamp(min=1e-20))
    xm, ym = x.mean(), y.mean(1, keepdim=True)
    b = ((x - xm) * (y - ym)).sum(1, keepdim=True) / (x - xm).pow(2).sum()
    a = ym - b * xm
    out = pp.clone()
    out[:, app] = torch.exp(a + b * lnk[app])
    return out


def extrapolated_band_ref_from(
    pp: torch.Tensor, bands_m, pf: torch.Tensor, fit_bands, *, below_m: float
) -> torch.Tensor:
    """As :func:`extrapolated_band_ref`, but the power law is fit on ``pf`` (N, n_fit), the prior's power in ``fit_bands``
    (measured separately, need not be ceiling bands), and written into the bands of ``pp`` whose upper edge is <= ``below_m``."""
    lnk_f = pf.new_tensor([-0.5 * (math.log(lo) + math.log(hi)) for lo, hi in fit_bands])
    lnk = pp.new_tensor([-0.5 * (math.log(lo) + math.log(hi)) for lo, hi in bands_m])
    app = [j for j, (lo, hi) in enumerate(bands_m) if hi <= below_m]
    y = torch.log(pf.clamp(min=1e-20))
    xm, ym = lnk_f.mean(), y.mean(1, keepdim=True)
    b = ((lnk_f - xm) * (y - ym)).sum(1, keepdim=True) / (lnk_f - xm).pow(2).sum()
    a = ym - b * xm
    out = pp.clone()
    out[:, app] = torch.exp(a + b * lnk[app])
    return out


def wind_spectral_excess(
    final_z: torch.Tensor,
    base_z: torch.Tensor,
    uv_idx: tuple[int, int],
    *,
    res_m: float,
    bands_m,
    tau: float = 2.0,
    floor_frac: float = 0.01,
    ref_extrap: tuple[float, float, float] | None = None,
    ref_fit_bands=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One-sided wind spectral ceiling vs the prior (:func:`spectral_excess` on ``P_u + P_v``)."""
    return spectral_excess(
        final_z,
        base_z,
        uv_idx,
        res_m=res_m,
        bands_m=bands_m,
        tau=tau,
        floor_frac=floor_frac,
        name="wind",
        ref_extrap=ref_extrap,
        ref_fit_bands=ref_fit_bands,
    )


def fm_wind_spectral_excess(
    final_hat: torch.Tensor,
    base_z: torch.Tensor,
    keep: torch.Tensor,
    *,
    res_m: float,
    bands_m,
    tau: float,
    floor_frac: float,
    ref_extrap: tuple[float, float, float] | None = None,
    ref_fit_bands=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """The wind spectral ceiling under objective=fm: ``(raw, diag)``, the GATE-WEIGHTED mean of the per-sample term.

    An FM step never delivers a field, so the ceiling scores the one-step DELIVERED estimate, built the way the FM
    CurlDiv term (train.py ``phys`` block) builds its x̂1: ``final_hat = mean + x̂1`` with ``x̂1 = x_t + (1 - t)·v̂``
    on the wind pair, i.e. the as-mean add-back the sampler applies to a member — the regression term's
    ``final_z = base_z + delta_z`` in the same residual z-ruler. ``base_z`` is the wind prior ``encode(A)`` (detached).
    Both are ``(B, 2, T, H, W)``, wind only (thermo channels never enter).

    Per sample: the regression term's reduction (mean of ``relu(e)^2`` over frames x bands, the reference floored at
    ``floor_frac`` x the batch-mean prior power, optional extrapolated finest-band reference), then — the CurlDiv FM
    machinery — ``raw = sum(per · keep) / sum(keep)`` with ``keep`` the (B,) t-gate. ``diag`` (gate-weighted like
    ``train/phys/*``): ``spec/wind_excess_raw`` (+ one per band) = ``ln(P_gen / ref)`` without tau or relu, and
    ``spec/wind_over_frac`` = the share of (sample, band) cells above the ceiling."""
    b = final_hat.shape[0]
    excess, ratio = spectral_excess_rows(
        final_hat,
        base_z,
        (0, 1),
        res_m=res_m,
        bands_m=bands_m,
        tau=tau,
        floor_frac=floor_frac,
        ref_extrap=ref_extrap,
        ref_fit_bands=ref_fit_bands,
    )
    nb = excess.shape[-1]
    per = excess.reshape(b, -1).mean(1)  # (B,): mean over frames x bands
    keep = keep.float()
    denom = keep.sum().clamp(min=1e-8)
    raw = (per * keep).sum() / denom
    with torch.no_grad():
        rb = (ratio.detach().reshape(b, -1, nb).mean(1) * keep[:, None]).sum(0) / denom  # (nb,)
        over = ((excess.detach() > 0).float().reshape(b, -1, nb).mean(1) * keep[:, None]).sum(0) / denom
    diag = {"spec/wind_excess_raw": float(rb.mean())}
    diag.update({f"spec/wind_excess_raw_{int(lo)}_{int(hi)}m": float(v) for (lo, hi), v in zip(bands_m, rb)})
    diag["spec/wind_over_frac"] = float(over.mean())
    return raw, diag


def _world_size() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _pair_losses(out: dict, target, mask, spec: dict) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """``(1 - r, log-S)`` station-pair corr and amplitude of the DELIVERED wind vs the observed
    wind (physical m/s), from one set of pooled pair statistics.

    The observed wind is the residual target's wind channels through the head's own scale-only
    decoder plus the raw interpolated background — the exact inverse of ``head.encode`` — so the
    pair increments compare the same quantities the station loss does. Pooled over the batch and
    all DDP ranks (one fixed-shape all_reduce, every rank, every step)."""
    from vernier.metrics import pair_struct_losses

    u_f, v_f = out["u_final"]
    if u_f.ndim != 4:
        raise ValueError("phys_head pair corr: deterministic delivered field (B, T, H, W) only, got ensemble members")
    u_b, v_b = out["u_bg"]
    uv = list(spec.get("uv_idx", (0, 1)))
    pred = torch.stack([u_f, v_f], dim=1).float()
    obs = spec["head"].decode(target[:, uv].float()) + torch.stack([u_b, v_b], dim=1).float()
    m = mask if mask.shape[1] == 1 else mask[:, uv]
    m = torch.broadcast_to(m.bool(), pred.shape)
    corr, logs, d = pair_struct_losses(
        pred,
        obs.detach(),
        m,
        [0, 1],
        res_m=spec["res_m"],
        bands=spec["struct_bands"],
        min_pairs=spec.get("pair_min_pairs", 30),
    )
    tags = [f"{int(lo)}_{int(hi)}" for lo, hi in spec["struct_bands"]]
    names = ("u10", "v10")
    pdiag: dict[str, float] = {}
    for k, v in d.items():
        stat, _, bi = k.rpartition("@")
        if stat == "pairs":
            pdiag[f"pair/pairs@{tags[int(bi)]}"] = v
        elif stat.startswith(("corr/", "sratio/")):
            kind, ch = stat.split("/")
            pdiag[f"pair/{kind}/{names[int(ch)]}@{tags[int(bi)]}"] = v
    return corr, logs, pdiag


# Distance-to-nearest-station bins for the residual moment diagnostic [km]: the station cell
# itself, then rings out to the tile interior; tiles with no station form their own bin.
RESID_DIST_EDGES_KM = (0.1, 1.0, 2.0, 5.0, 10.0)
RESID_DIST_LABELS = ("stn", "0.1-1km", "1-2km", "2-5km", "5-10km", "10km+", "nostn")


@torch.no_grad()
def residual_moment_sums(delta_z: torch.Tensor, station_mask: torch.Tensor, res_m: float) -> torch.Tensor:
    """Per-variable, per-distance-bin sums ``(C, n_bins, 3)`` of the unbiased per-pixel moment
    estimates of the member residuals ``delta_z`` ``(K, B, C, T, H, W)`` (model z):

      m^2   ((sum_k r)^2 - sum_k r^2) / (K (K - 1))   — mean over member pairs of r_i r_j; E = m(x)^2
      sigma^2  (K sum_k r^2 - (sum_k r)^2) / (K (K - 1)) — the unbiased member variance; K=2: (r1-r2)^2/2

    and the pixel count, binned by each pixel's distance to the nearest station cell of its tile
    (``station_mask`` ``(B, C|1, T, H, W)``; any variable, any frame). Sums, so they reduce across
    ranks before the ratio; see :func:`residual_moment_log`."""
    k = delta_z.shape[0]
    total, sq = delta_z.sum(0), (delta_z * delta_z).sum(0)  # (B, C, T, H, W)
    m2 = (total * total - sq) / (k * (k - 1))
    s2 = (k * sq - total * total) / (k * (k - 1))
    b, c, _t, h, w = m2.shape
    stn = station_mask.bool().reshape(b, -1, h, w).any(1)  # (B, H, W)
    yy, xx = torch.meshgrid(torch.arange(h, device=m2.device), torch.arange(w, device=m2.device), indexing="ij")
    grid = torch.stack([yy.flatten(), xx.flatten()], 1).float()  # (HW, 2) px
    dist = torch.full((b, h * w), float("inf"), device=m2.device)
    for i in range(b):
        pts = stn[i].flatten().nonzero().squeeze(1)
        if pts.numel():
            dist[i] = torch.cdist(grid, grid[pts]).min(1).values * (res_m / 1000.0)
    edges = torch.tensor(RESID_DIST_EDGES_KM, device=m2.device)
    bins = torch.bucketize(dist, edges, right=True)  # 0 = station cell ... len(edges) = beyond the last edge
    bins = torch.where(torch.isinf(dist), torch.full_like(bins, len(RESID_DIST_LABELS) - 1), bins)
    nb = len(RESID_DIST_LABELS)
    out = torch.zeros(c, nb, 3, device=m2.device, dtype=torch.float64)
    idx = bins.view(b, 1, h * w).expand(b, _t, h * w).reshape(-1)  # frames share the station layout
    for ci in range(c):
        for j, v in enumerate((m2[:, ci].reshape(-1), s2[:, ci].reshape(-1))):
            out[ci, :, j].index_add_(0, idx, v.double())
        out[ci, :, 2].index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
    return out


def residual_moment_log(sums: torch.Tensor, var_names: list[str], prefix: str = "train/resid") -> dict[str, float]:
    """Scalars from :func:`residual_moment_sums`: per variable ``<prefix>/<var>/{m2,sigma2,m2_over_sigma2}``
    pooled over every pixel, and ``.../<name>@<bin>`` per distance bin (bins with no pixels
    skipped). ``m2_over_sigma2`` is the fraction-of-energy tuning target (bias vs spread)."""
    log: dict[str, float] = {}
    s = sums.double().cpu()
    for ci, vn in enumerate(var_names[: s.shape[0]]):
        rows = [("", s[ci].sum(0))] + [(f"@{lab}", s[ci, j]) for j, lab in enumerate(RESID_DIST_LABELS)]
        for tag, row in rows:
            m2, s2, n = row[0], row[1], row[2]
            if float(n) <= 0:
                continue
            log[f"{prefix}/{vn}/m2{tag}"] = float(m2 / n)
            log[f"{prefix}/{vn}/sigma2{tag}"] = float(s2 / n)
            if float(s2) > 0:
                log[f"{prefix}/{vn}/m2_over_sigma2{tag}"] = float(m2 / s2)
    return log


def phys_mean_cond(spec: dict, batch: dict, cond_streams: dict) -> dict:
    """objective=fm: compute the MEAN once and inject it as the ``pmean`` cond stream.

    A = solve(construct(hrrr)) runs under no_grad (no adjoint, exactly the regression
    path's mean solve), with the same thermo prior for extra-variable channels, and
    ``encode(A)`` lands in ``cond_streams["pmean"]`` IN PLACE —
    before any ensemble tiling, so every CRPS member, every sampler step and every
    val pass shares ONE solve per batch. The returned dict serves every other consumer
    of the mean in the step: the as-mean target shift / add-back (``mean_z`` — never a
    second compute_prior_shift solve), the FM struct term and telemetry
    (:func:`phys_head_fm_losses`), and the solver-health diagnostics (``diag``)."""
    head = spec["head"]
    ps = spec["prior_spec"]
    ctx, pin = phys_inputs(ps, batch, cond_streams, head.cfg)
    uv_lr, u_bg, v_bg = pin["uv_lr"], pin["u_bg"], pin["v_bg"]
    diag: dict = {}
    with torch.no_grad():
        u_mean, v_mean = _wind_mean(head, ps, uv_lr[:, 0], uv_lr[:, 1], u_bg, v_bg, ctx, diag, wn_uv=pin.get("wn_uv"))
        mean_z = head.encode(u_mean, v_mean, u_bg, v_bg)
    temp = spec.get("temperature")
    uv = tuple(spec["uv_idx"])
    n_pred = int(spec["n_pred"])
    if not temp and (n_pred != 2 or uv != (0, 1)):
        # Preserve the configured variable order, including [t2m, td, u10, v10].
        # These are exactly the prior features used by the deterministic recipe.
        mean_z_uv = mean_z
        mean_z = mean_z_uv.new_zeros((mean_z_uv.shape[0], n_pred) + tuple(mean_z_uv.shape[2:]))
        mean_z[:, list(uv)] = mean_z_uv
        _fill_thermo_mean(mean_z, ps, batch, pin)
    mean_input = mean_z
    if (temp or {}).get("mode") == "single_xt":
        from vernier.temperature_targets import temperature_base, temperature_input, temperature_shift

        shift = temperature_shift(spec, batch, cond_streams, pin)  # None under the bicubic mean
        temp_x = temperature_input(spec, cond_streams, mean_z.shape[-2:], shift).detach()
        mean_input = torch.cat([mean_z, temp_x], dim=1)
        mean_z = torch.cat([mean_z, temperature_base(spec, temp_x, shift)], dim=1)
    cond_streams["pmean"] = mean_input.to(cond_streams["hrrr"].dtype)
    return {
        "mean_z": mean_z,  # Encoded output baseline; legacy single_xt thermo features use HRRR z-space.
        "u_mean": (u_mean, v_mean),  # physical [m/s] — wind_mag telemetry / figures
        "u_bg": (u_bg, v_bg),
        "diag": diag,  # mesh cg_iters/cg_rel_res + mom_rounds/mom_rel_change
    }


def phys_head_fm_losses(
    spec: dict, pm: dict, v_hat: torch.Tensor, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, step: int
):
    """``(struct_term_or_None, log)`` for one FM step.

    MEAN-REFERENCED VELOCITY FORM (2026-09-01, the jmwbscm2 idiom): the struct term is
    CurlDiv of the VELOCITY error against the velocity that flows to the reference
    endpoint, ``e = v̂ − u_ref`` with ``u_ref = x1_ref − x0``. Under the as-mean target
    the mean IS the zero endpoint, so at the default gain ``e = v̂ + x0`` — the same
    leash on the correction's div/curl energy as the endpoint form, but WITHOUT its
    ``t·x1`` leakage: ``x̂1 = t·x1 + (1−t)·(v̂ + x0)`` mixes in the sparse station
    target, whose zero-fill derivative spikes at station cells are weighted hardest
    exactly where the t-gate weights most.

    ``fm_ref_gain`` g (default 1) turns the leash into MATCHING toward a gained mean:
    the centered reference endpoint becomes ``(g−1)·mean_z``, i.e.
    ``e = v̂ + x0 − (g−1)·mean_z`` — the FM analog of jmwbscm2's ``texture_gain`` on
    the under-textured WindNinja reference (there g=2 on sims; here the reference is
    our own solve). NB the DISCRIMINATIVE struct_ref_gain sweep was monotone-worse —
    but that gained the mean inside a leash on delta; this gains the TARGET the
    velocity error flows toward.

    Gate: the legacy phys.* machinery, ``keep = (t <= t_max)·t^p`` (v̂ is
    noise-dominated at low t), gate-weighted mean, × the linear ``warmup_steps`` ramp.

    ``spec_weight`` > 0 adds the wind spectral ceiling on the one-step DELIVERED estimate
    ``mean + x̂1`` (:func:`fm_wind_spectral_excess`), gated the same way by its own
    ``phys_head.spec_t_max`` / ``spec_t_power`` / ``spec_warmup_steps`` (default: the
    phys.* values above). Both terms are summed into the returned term.

    Telemetry is ALWAYS-ON (weight-independent, detached), still from the endpoint
    estimate x̂1 = x_t + (1−t)·v̂ (the physically meaningful delta): ``corr_mag`` — the
    gate-weighted |decode(x̂1)| (the runaway detector, same key as the regression
    recipe) — ``wind_mag`` of the estimated delivered field, and the mean solve's
    convergence diagnostics."""
    head = spec["head"]
    # Temperature predictions never enter wind decoding or CurlDiv, in FM either.
    uv = list(spec["uv_idx"])
    v_hat, x0, xt = (x[:, uv] for x in (v_hat, x0, xt))
    keep = (t.float() <= spec["fm_t_max"]).float()
    if spec["fm_t_power"]:
        keep = keep * t.float().pow(spec["fm_t_power"])
    denom = keep.sum().clamp(min=1e-8)
    log: dict = {}
    x1_hat_z = (xt + (1.0 - t).view(-1, 1, 1, 1, 1) * v_hat).float()
    with torch.no_grad():
        d = head.decode(x1_hat_z.detach())  # (B, 2, T, H, W) m/s
        log["phys_head/corr_mag"] = float((d.abs().mean(dim=(1, 2, 3, 4)) * keep).sum() / denom)
        u_m, v_m = pm["u_mean"]
        wm = torch.hypot(u_m + d[:, 0], v_m + d[:, 1]).mean(dim=(1, 2, 3))
        log["phys_head/wind_mag"] = float((wm * keep).sum() / denom)
    term = None
    if spec["struct_fc_w"] > 0:
        _bo: dict = {}
        g = float(spec.get("fm_ref_gain", 1.0))
        e = v_hat.float() + x0.float()
        if g != 1.0:
            e = e - (g - 1.0) * pm["mean_z"][:, uv].float()
        _sl = spec["struct_loss"].to(e.device)
        per = _sl(e, bands_out=_bo)  # (B,) — velocity-error div/curl vs the (gained) mean
        raw = (per * keep).sum() / denom
        ramp = min(1.0, (step + 1) / spec["fm_warmup"])
        term = spec["struct_fc_w"] * ramp * raw
        log["phys_head/loss_struct_fc"] = float(raw.detach())
        log["phys_head/wloss_struct_fc"] = float(term.detach())
        log.update({f"phys_head/struct_fc/{k}": float((v.detach() * keep).sum() / denom) for k, v in _bo.items()})
    if spec.get("spec_w", 0.0) > 0:
        # Wind spectral ceiling on the one-step DELIVERED estimate mean + x̂1 (fm_wind_spectral_excess), with its
        # own gate (phys_head.spec_t_*, default = the struct gate above) and ramp. Wind pair only.
        keep_s = (t.float() <= spec["spec_t_max"]).float()
        if spec["spec_t_power"]:
            keep_s = keep_s * t.float().pow(spec["spec_t_power"])
        mean_uv = pm["mean_z"][:, uv].float()
        amc = (spec.get("prior_spec") or {}).get("as_mean_chan")  # the sampler's add-back mask (wind: 1 under as-mean)
        final_hat = x1_hat_z + (mean_uv if amc is None else mean_uv * amc[:, uv].to(mean_uv))
        raw_s, sdiag = fm_wind_spectral_excess(
            final_hat,
            mean_uv,
            keep_s,
            res_m=float(spec["res_m"]),
            bands_m=spec["spec_bands_m"],
            tau=float(spec["spec_tau"]),
            floor_frac=float(spec["spec_floor_frac"]),
            ref_extrap=tuple(spec["spec_ref_extrap"]) if spec.get("spec_ref_extrap") else None,
            ref_fit_bands=[tuple(b) for b in spec["spec_ref_fit_bands"]] if spec.get("spec_ref_fit_bands") else None,
        )
        s_term = spec["spec_w"] * min(1.0, (step + 1) / spec["spec_warmup"]) * raw_s
        term = s_term if term is None else term + s_term
        log["phys_head/loss_spec"] = float(raw_s.detach())
        log["phys_head/wloss_spec"] = float(s_term.detach())
        log.update({f"phys_head/{k}": v for k, v in sdiag.items()})
    for k, v in pm["diag"].items():
        if v is not None:
            log[f"phys_head/{k}"] = float(v)
    return term, log


def fine_head_params(raw_model) -> list[torch.nn.Parameter]:
    """Parameters of the TRAINED OUTPUT HEAD — the grad_head_norm telemetry target.
    EarthDiT: the primary output's final norm + adaLN modulation + unpatchify head
    (output 0 is the noise/fine stream by construction); SongUNetFM:
    ``unet.conv_out`` (fine) or ``cell_head`` (cells); bare UNet: ``conv_out``."""
    if hasattr(raw_model, "unpatchify_modules"):
        mods = [raw_model.final_norms[0], raw_model.final_modulations[0], raw_model.unpatchify_modules[0]]
        if getattr(raw_model, "conv_decoders", None):
            dec = raw_model.conv_decoders[0]  # ConvTokenDecoder: `out`; CovariateDecoder: its C / A / G heads
            mods += dec.output_heads() if hasattr(dec, "output_heads") else [dec.out]
        if getattr(raw_model, "pixel_decoder", None) is not None:  # PixelDiT head replaces the unpatchify
            mods.append(raw_model.pixel_decoder.head)
    elif hasattr(raw_model, "conv_out"):
        mods = [raw_model.conv_out]
    elif hasattr(raw_model, "cell_head"):
        mods = [raw_model.cell_head]
    elif hasattr(getattr(raw_model, "unet", None), "conv_out"):
        mods = [raw_model.unet.conv_out]
    else:
        return []
    return [p for m in mods for p in m.parameters()]


def phys_head_log(out: dict, parts: dict, spec: dict | None = None) -> dict:
    """Scalar telemetry for ``extra_log`` — raw loss parts, the WEIGHTED struct
    contribution, per-band struct diagnostics, neural-correction magnitude, delivered
    wind magnitude, and the mean solve's own convergence diagnostics."""
    parts = dict(parts)
    bdiag = parts.pop("band_diag", None)
    vdiag = parts.pop("var_diag", None)
    log = {f"phys_head/loss_{k}": float(v.detach()) for k, v in parts.items()}
    if spec is not None and "struct_fc" in parts and spec.get("struct_fc_w", 0.0) > 0:
        log["phys_head/wloss_struct_fc"] = spec["struct_fc_w"] * float(parts["struct_fc"].detach())
    if spec is not None and "pair_corr" in parts and spec.get("pair_corr_w", 0.0) > 0:
        log["phys_head/wloss_pair_corr"] = spec["pair_corr_w"] * float(parts["pair_corr"].detach())
    if spec is not None and "log_s" in parts and spec.get("log_s_w", 0.0) > 0:
        log["phys_head/wloss_log_s"] = spec["log_s_w"] * float(parts["log_s"].detach())
    if spec is not None and "spec" in parts and spec.get("spec_w", 0.0) > 0:
        log["phys_head/wloss_spec"] = spec["spec_w"] * float(parts["spec"].detach())
    if bdiag:
        log.update({f"phys_head/{k}": v for k, v in bdiag.items()})
    if vdiag:
        log.update({f"phys_head/{k}": v for k, v in vdiag.items()})
    if out.get("u_final") is None:  # no-wind layout: the correction magnitude in the model z-ruler, no wind
        log["phys_head/corr_mag"] = float(out["delta_z"].detach().abs().mean())
    else:
        log["phys_head/corr_mag"] = float(out["delta"].detach().abs().mean())
        u_f, v_f = out["u_final"]
        log["phys_head/wind_mag"] = float(torch.hypot(u_f, v_f).detach().mean())
    for k, v in out["diag"].items():
        if v is not None:
            log[f"phys_head/{k}"] = float(v)
    return log
