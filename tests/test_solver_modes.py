"""``phys_head.solver`` -> the ``prior.momentum_*`` values of that solve (``vernier.physics.prior.solver_knobs``)."""

from __future__ import annotations

import dataclasses

import pytest

from vernier.physics import SOLVER_MODES, WindPriorConfig, solver_knobs


def test_the_two_solvers():
    assert set(SOLVER_MODES) == {"mass", "lfsmom2"}


@pytest.mark.parametrize("mode", SOLVER_MODES)
def test_knobs_are_prior_config_fields(mode):
    """apply_phys_head writes the knobs onto ``cfg.prior``; each must be a WindPriorConfig field."""
    fields = {f.name for f in dataclasses.fields(WindPriorConfig)}
    assert set(solver_knobs(mode)) <= fields
    WindPriorConfig(**solver_knobs(mode))  # a legal config


def test_mass_is_momentum_free():
    assert solver_knobs("mass") == {"momentum_iters": 0, "momentum_drag": 0.0, "momentum_drag_h": 10.0}


def test_lfsmom2_runs_two_rounds_with_surface_drag():
    assert solver_knobs("lfsmom2") == {"momentum_iters": 2, "momentum_drag": 1.0, "momentum_drag_h": 10.0}


@pytest.mark.parametrize("bad", ["", "mom", "fsmom2", "lfsmom", "lfsmom6", "mass_only"])
def test_unknown_mode_lists_the_modes(bad):
    with pytest.raises(KeyError) as e:
        solver_knobs(bad)
    assert all(m in str(e.value) for m in SOLVER_MODES)
