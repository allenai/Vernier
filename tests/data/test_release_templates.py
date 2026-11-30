"""The pickled templates of a store are read with an allow-list: a downloaded store cannot run code on load."""

from __future__ import annotations

import os
import pickle
from pathlib import PurePosixPath

import pytest
from pyproj import CRS

from vernier.data.release.store import load_templates


def test_templates_with_plain_values_and_a_projection_load():
    tpl = {"hrrr": {"crs": CRS.from_epsg(4326), "shape": (4, 1, 19, 19), "names": ["u10", "v10"], "fill": float("nan")}}
    out = load_templates(pickle.dumps(tpl))
    assert out["hrrr"]["crs"] == tpl["hrrr"]["crs"] and out["hrrr"]["shape"] == (4, 1, 19, 19)
    assert out["hrrr"]["names"] == ["u10", "v10"]


@pytest.mark.parametrize("value", [os.getcwd, PurePosixPath("a/b"), pickle.Unpickler])
def test_templates_naming_any_other_class_are_refused(value):
    with pytest.raises(pickle.UnpicklingError, match="which a release never does"):
        load_templates(pickle.dumps({"hrrr": value}))
