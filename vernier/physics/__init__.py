"""Differentiable wind-physics prior — the WindNinja replacement (wiki/prior.md).

Pure-torch, batched, no file I/O, no Hydra, no torchvision: every module here is
importable and unit-testable in isolation (``tests/physics/``) and runs on CPU
(loader-side) or GPU (train.py batch-side / sampling-time) unchanged.

Pipeline (``compute_wind_prior``): HRRR interp -> Jackson-Hunt linearized terrain
speed-up -> log-profile roughness adjustment -> optional diurnal slope flow ->
mass-consistent spectral projection. The scalar sibling
(``compute_thermo_prior``) downscales t2m/td by a stability-bent elevation
lapse + nocturnal cold pooling + a dew-point lapse with a saturation cap. All
free scalars live in :class:`WindPriorConfig` / :class:`ThermoPriorConfig` and
are calibrated ONCE against station observations (+ the legacy WindNinja
archive as a structural regularizer) by ``scripts/calibrate_prior.py`` — never
fit during training.
"""

from vernier.physics.diurnal import diurnal_slope_wind
from vernier.physics.prior import (
    WindPriorConfig,
    compute_wind_prior,
    construct_wind_preprojection,
    interp_background,
    project_wind,
    upsample_hw,
)
from vernier.physics.prior_pins import registry_modes, solver_knobs
from vernier.physics.projection import central_divergence, mass_project, mass_project_layers
from vernier.physics.roughness import (
    NLCD_Z0_D_TABLE,
    coarse_z0_logmean,
    log_profile_ratio,
    nlcd_to_z0_d,
    stability_factor,
)
from vernier.physics.solar import cos_solar_zenith
from vernier.physics.terrain_flow import jackson_hunt_perturbation
from vernier.physics.thermo import (
    NLCD_THERMAL_TABLE,
    ThermoPriorConfig,
    box_halo_px,
    compute_thermo_prior,
    elevation_anomaly,
    nlcd_to_thermal,
    smooth_elevation,
)
from vernier.physics.wind_head import PhysCtx, WindPhysicsHead

__all__ = [
    "NLCD_THERMAL_TABLE",
    "NLCD_Z0_D_TABLE",
    "PhysCtx",
    "ThermoPriorConfig",
    "WindPhysicsHead",
    "WindPriorConfig",
    "box_halo_px",
    "central_divergence",
    "coarse_z0_logmean",
    "compute_thermo_prior",
    "compute_wind_prior",
    "construct_wind_preprojection",
    "cos_solar_zenith",
    "diurnal_slope_wind",
    "elevation_anomaly",
    "interp_background",
    "jackson_hunt_perturbation",
    "log_profile_ratio",
    "mass_project",
    "mass_project_layers",
    "nlcd_to_thermal",
    "nlcd_to_z0_d",
    "project_wind",
    "registry_modes",
    "smooth_elevation",
    "solver_knobs",
    "stability_factor",
    "upsample_hw",
]
