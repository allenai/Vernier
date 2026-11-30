"""The dropped-field regression guard: every WindPriorConfig field must be
forwarded by vernier.prior_spec.build_prior_spec's constructor call (the yaml -> config
bridge). Five silent-no-op bugs came from missing forwards (momentum_iters,
holdout variants, and proj3d_iters — which silently ran every solve at the
dataclass default 200 for the whole campaign). This test makes the sixth
impossible."""

import dataclasses
import pathlib
import re

from vernier.physics.prior import WindPriorConfig

# fields that are legitimately NOT yaml-driven
_EXEMPT = {"alpha_net"}  # nn.Module injected by calibrate_prior, not a scalar


def test_build_prior_spec_forwards_every_field():
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("vernier/prior_spec.py").read_text()
    m = re.search(r"pcfg = WindPriorConfig\((.*?)\n    \)", src, re.S)
    assert m, "could not locate the WindPriorConfig ctor in build_prior_spec"
    forwarded = set(re.findall(r"(\w+)=", m.group(1)))
    missing = {f.name for f in dataclasses.fields(WindPriorConfig)} - forwarded - _EXEMPT
    assert not missing, (
        f"WindPriorConfig fields not forwarded by build_prior_spec: {sorted(missing)} — "
        "yaml/CLI values for these are silently ignored (the dropped-field bug family)"
    )


def _yaml_prior_keys():
    import re as _re

    y = pathlib.Path(__file__).resolve().parents[1].joinpath("configs/prior_terrain.yaml").read_text()
    m = _re.search(r"\nprior:\n(.*)", y, _re.S)
    assert m is not None, "no prior: block in prior_terrain.yaml"
    return set(_re.findall(r"\n  (\w+):", m.group(1)))


def test_every_field_is_consumed():
    """A forwarded-but-never-read field is the mirror image of the dropped-field bug."""
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("vernier/physics/prior.py").read_text()
    unread = [
        f.name
        for f in dataclasses.fields(WindPriorConfig)
        if f.name not in _EXEMPT and not re.search(rf"(cfg|self)\.{f.name}\b", src)
    ]
    assert not unread, f"WindPriorConfig fields never consumed in prior.py: {unread}"
