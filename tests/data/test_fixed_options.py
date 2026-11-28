"""Options of the run config with one supported value are refused at any other value."""

from __future__ import annotations

import pytest

from vernier.data.fm_loader import _FIXED_OPTIONS, _check_fixed_options
from vernier.data.transforms import ResidualTransform


def test_supported_values_pass():
    _check_fixed_options({name: values[0] for name, values in _FIXED_OPTIONS.items()})
    _check_fixed_options({"zero_streams": []})
    _check_fixed_options(
        {"residual_kernel_bw": 0.01, "station_dropout_min_keep": 3}
    )  # parameters of options that are off


@pytest.mark.parametrize(
    "option",
    [
        {"flip_h_p": 0.5},
        {"flip_v_p": 0.5},
        {"guarantee_station": True},
        {"station_dropout_p": 0.1},
        {"upsample_hrrr": True},
        {"zero_streams": ["aef"]},
        {"residual_enforce_stations": False},
        {"dense_residual_bg_key": "lr"},
    ],
)
def test_other_values_are_refused(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        _check_fixed_options(option)


def test_unknown_option_is_a_type_error():
    with pytest.raises(TypeError, match="no_such_option"):
        _check_fixed_options({"no_such_option": 1})


@pytest.mark.parametrize("fill", ["raw", "abs_nn", "normed_bicubic", "stn_kernel", "resid_rbf"])
def test_only_the_zero_fill_exists(fill):
    with pytest.raises(ValueError, match="residual_unsup_fill"):
        ResidualTransform(target_key="stations_x", mask_key="stations_mask", masked_fill=fill)
    ResidualTransform(target_key="stations_x", mask_key="stations_mask", masked_fill="zero")
