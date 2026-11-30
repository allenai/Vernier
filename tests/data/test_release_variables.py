"""A config may ask for some of the variables a release record stores: the reader picks their channels by name."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from vernier.data.dataset import StationDataset
from vernier.data.release.reader import STORED_HRRR_VARIABLES, RecordContext, build_stream, select_hrrr_variables
from vernier.train import load_cfg


def _outputs() -> dict:
    geo = torch.tensor([0.0, 3000.0, 0.0, 3000.0], dtype=torch.float64)
    lr = torch.arange(4 * 1 * 3 * 3, dtype=torch.float32).reshape(4, 1, 3, 3)
    return {
        "hrrr": {"lr": lr, "lr__geo": geo, "meta": {"lead_hour": torch.tensor([7.0])}},
        "hrrr_cond": {"hrrr_cond": 100 + lr, "hrrr_cond__geo": geo.clone()},
    }


def test_the_stored_list_returns_the_stored_read():
    out = _outputs()
    for child, data_vars in STORED_HRRR_VARIABLES.items():
        assert select_hrrr_variables(child, {k: list(v) for k, v in data_vars.items()}, out) is out[child]


def test_a_subset_picks_channels_by_name_and_keeps_the_rest_of_the_read():
    out = _outputs()
    wind = select_hrrr_variables("hrrr", {"lr": ["u10", "v10"]}, out)
    assert torch.equal(wind["lr"], out["hrrr"]["lr"][2:4])
    assert torch.equal(wind["lr__geo"], out["hrrr"]["lr__geo"]) and wind["meta"] is out["hrrr"]["meta"]
    swapped = select_hrrr_variables("hrrr", {"lr": ["td", "t2m"]}, out)
    assert torch.equal(swapped["lr"], out["hrrr"]["lr"][[1, 0]])


def test_a_child_can_read_a_variable_stored_under_the_other_hrrr_child():
    out = _outputs()
    names = ["cloud_cover", "skin_t", "sp", "soil_moisture", "t2m"]
    cond = select_hrrr_variables("hrrr_cond", {"hrrr_cond": names}, out)
    assert cond["hrrr_cond"].shape == (5, 1, 3, 3)
    assert torch.equal(cond["hrrr_cond"][:4], out["hrrr_cond"]["hrrr_cond"])
    assert torch.equal(cond["hrrr_cond"][4], out["hrrr"]["lr"][0])


def test_refusals():
    out = _outputs()
    with pytest.raises(ValueError, match="does not store"):
        select_hrrr_variables("hrrr", {"lr": ["t2m", "precip"]}, out)
    out["hrrr"]["lr__geo"] = out["hrrr"]["lr__geo"] + 1.0
    with pytest.raises(ValueError, match="different grids"):
        select_hrrr_variables("hrrr_cond", {"hrrr_cond": ["sp", "t2m"]}, out)


def _station_read() -> dict:
    values = torch.arange(4 * 1 * 2 * 2, dtype=torch.float32).reshape(4, 1, 2, 2)
    return {
        "stations_x": values,
        "stations_mask": values % 2 == 0,
        "stations_sid": torch.tensor([5]),
        "meta": {"variables": ["t2m", "td", "u10", "v10"], "quality_filters": {"t2m": 6, "td": 6, "u10": 6, "v10": 6}},
    }


def _station_child(variables, records):
    return StationDataset(variables, records=records, record_key="stations", dense_keys=("stations_x", "stations_mask"))


def test_station_child_picks_its_variables():
    records = RecordContext()
    stored = _station_read()
    records.outputs = {"stations": stored}
    assert _station_child(["t2m", "td", "u10", "v10"], records)[None] is stored
    wind = _station_child(["u10", "v10"], records)[None]
    assert torch.equal(wind["stations_x"], stored["stations_x"][2:4])
    assert torch.equal(wind["stations_mask"], stored["stations_mask"][2:4])
    assert wind["meta"]["variables"] == ["u10", "v10"] and wind["meta"]["quality_filters"] == {"u10": 6, "v10": 6}
    assert wind["stations_sid"] is stored["stations_sid"]
    assert stored["meta"]["variables"] == ["t2m", "td", "u10", "v10"] and stored["stations_x"].shape[0] == 4
    with pytest.raises(ValueError, match="does not store"):
        _station_child(["t2m", "rh"], records)[None]


def test_a_longer_hrrr_window_is_refused_with_the_reason():
    cfg = load_cfg(["release.path=/nonexistent"], "ablations/det_t3")
    assert OmegaConf.select(cfg, "forecast_corrector.window_hours") == 3
    with pytest.raises(ValueError, match="stores 1 HRRR frame per sample"):
        build_stream(cfg, "train", model=object())
