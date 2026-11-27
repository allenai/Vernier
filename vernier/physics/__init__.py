"""Differentiable physics priors for wind, temperature and dew point.

Pure-torch, batched, no file I/O, no Hydra, no torchvision: every module here is
importable and unit-testable in isolation (``tests/physics/``) and runs on CPU or GPU
unchanged.

``compute_wind_prior``: the coarse background wind interpolated to the fine grid, a 3-D
terrain-following mass-consistent solve (optionally followed by momentum rounds) and a bulk
speed factor. ``compute_thermo_prior``: t2m / td downscaled by a stability-bent elevation
lapse, a split dew-point lapse with valley moisture, and a saturation cap. All free scalars
live in :class:`WindPriorConfig` / :class:`ThermoPriorConfig`; they are calibrated once
against station observations and never fitted during training.
"""

from vernier.physics.prior import (
    SOLVER_MODES,
    WindPriorConfig,
    compute_wind_prior,
    construct_wind_preprojection,
    interp_background,
    project_wind,
    solver_knobs,
    upsample_hw,
)
from vernier.physics.solar import cos_solar_zenith
from vernier.physics.thermo import (
    ThermoPriorConfig,
    box_halo_px,
    compute_thermo_prior,
    elevation_anomaly,
    smooth_elevation,
)
from vernier.physics.wind_head import PhysCtx, WindPhysicsHead

__all__ = [
    "SOLVER_MODES",
    "PhysCtx",
    "ThermoPriorConfig",
    "WindPhysicsHead",
    "WindPriorConfig",
    "box_halo_px",
    "compute_thermo_prior",
    "compute_wind_prior",
    "construct_wind_preprojection",
    "cos_solar_zenith",
    "elevation_anomaly",
    "interp_background",
    "project_wind",
    "smooth_elevation",
    "solver_knobs",
    "upsample_hw",
]
