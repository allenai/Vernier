"""Tests for the `upsample_hrrr` mode.

When on, the HRRR conditioning stream(s) are rewritten to clone the noise (xt) spatial
geometry so their positional embeddings use the same fine token grid; the loader
upsamples the coarse field to match and the crop validation tolerates the coarse slice.
"""

from __future__ import annotations

import pytest

pytest.importorskip("hydra")
from hydra import compose, initialize  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from vernier.train import _apply_upsample_hrrr  # noqa: E402

OmegaConf.register_new_resolver("len", len, replace=True)


def _compose(upsample: bool):
    with initialize(version_base=None, config_path="../configs"):
        ov = ["region=conus", "model/size=S8"] + (["upsample_hrrr=true"] if upsample else [])
        return compose(config_name="terrain_cond_aux", overrides=ov)


def test_validate_crop_geometry_skips_upsample_streams():
    """A coarse hrrr slice (9px) vs a fine model size (256px) raises normally, but is
    tolerated when the stream is flagged upsampled (the loader interpolates it)."""
    from vernier.data.transforms import StreamRandomCrop, validate_crop_geometry

    class _IC:
        def __init__(self, size):
            self.size = list(size)

    class _StubModel:
        # hrrr ('lr' key -> 'hrrr' stream) has been rewritten to the fine 256 geometry.
        input_configs = {"xt": _IC([3, 1, 256, 256]), "hrrr": _IC([3, 1, 256, 256])}
        node_defs = {
            "p0": {"type": "patchify", "inputs": ["xt"], "patch": [1, 8, 8]},
            "p2": {"type": "patchify", "inputs": ["hrrr"], "patch": [1, 8, 8]},
        }

    crop = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "lr": 3000.0},
        key_patch={"stations_x": (8, 8), "lr": (1, 1)},  # hrrr cropped coarse at patch 1
        mask_keys=(),
        target_res_px=256,
        crop_mode="center",
    )
    key_to_stream = {"stations_x": "xt", "lr": "hrrr"}
    model = _StubModel()
    # Without the flag: the 9px hrrr slice != 256px model -> SystemExit.
    with pytest.raises(SystemExit):
        validate_crop_geometry(model, crop, key_to_stream, verbose=False)
    # With the flag: tolerated (loader upsamples the coarse slice to the model size).
    validate_crop_geometry(model, crop, key_to_stream, verbose=False, upsample_streams=frozenset({"hrrr"}))
