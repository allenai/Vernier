from __future__ import annotations

from datetime import UTC, datetime

import torch

from vernier.data.dataset import _fractional_day_of_year, _fractional_hour, convert_to_local_solar_time


def test_local_solar_time_uses_longitude_not_civil_timezone():
    solar = convert_to_local_solar_time(
        datetime(2025, 1, 1, 8, 0, tzinfo=UTC),
        torch.tensor([-120.0, 35.0]),
    )

    assert solar == datetime(2025, 1, 1, 0, 0)
    assert _fractional_hour(solar) == 0.0
    assert _fractional_day_of_year(solar) == 1.0


def test_local_solar_time_rolls_day_of_year_across_utc_boundary():
    solar = convert_to_local_solar_time(
        datetime(2025, 12, 31, 23, 30, tzinfo=UTC),
        (30.0, 0.0),
    )

    assert solar == datetime(2026, 1, 1, 1, 30)
    assert _fractional_hour(solar) == 1.5
    assert _fractional_day_of_year(solar) == 1.0625
