"""Tests for `vernier.data.transforms` (z-score normalize + StreamRandomCrop)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
import torch

from vernier.data.transforms import (
    StreamRandomCrop,
    apply_normalize,
    build_normalizers,
    denormalize,
    model_patches,
    validate_crop_geometry,
)


@pytest.fixture
def stats_file(tmp_path):
    payload = {
        "hrrr_an": {
            "stats": {
                "t2m": {"mean": 280.0, "std": 10.0},
                "u10": {"mean": 0.0, "std": 2.0},
                "v10": {"mean": 1.0, "std": 4.0},
            }
        }
    }
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(payload))
    return p


# ----- normalization ---------------------------------------------------


def test_normalize_zscore_per_var_t_folded(stats_file):
    norms = build_normalizers("hrrr_an", {"lr": ["t2m", "u10", "v10"]}, stats_file)
    # (V=3, T=2, H=4, W=4). t2m is plain per-var z-score; the u10/v10 pair shares
    # one isotropic normalizer: mean 0, std = max(2, 4) = 4 (wind-vector geometry).
    x = torch.empty(3, 2, 4, 4)
    x[0], x[1], x[2] = 290.0, 2.0, 5.0
    out = apply_normalize(x, norms["lr"])
    assert out.shape == x.shape
    assert abs(float(out[0].mean()) - 1.0) < 1e-5  # (290 - 280) / 10
    assert abs(float(out[1].mean()) - 0.5) < 1e-5  # 2 / 4 — shared std, mean forced to 0
    assert abs(float(out[2].mean()) - 1.25) < 1e-5  # 5 / 4 — v10's own mean/std ignored


def test_wind_pair_shared_scale_single_component(stats_file):
    # A stream carrying only one component still gets the pair's shared scale.
    norms = build_normalizers("hrrr_an", {"lr": ["u10"]}, stats_file)
    assert norms["lr"].mean == [0.0]
    assert norms["lr"].std == [4.0]


def test_normalize_missing_var_errors(stats_file):
    with pytest.raises(KeyError, match="missing from stats"):
        build_normalizers("hrrr_an", {"lr": ["t2m", "nope"]}, stats_file)


def test_normalize_missing_name_errors(stats_file):
    with pytest.raises(KeyError, match="not in"):
        build_normalizers("does_not_exist", {"lr": ["t2m"]}, stats_file)


def test_denormalize_roundtrip(stats_file):
    norms = build_normalizers("hrrr_an", {"lr": ["t2m", "u10", "v10"]}, stats_file)
    x = torch.randn(3, 2, 4, 4) * torch.tensor([10.0, 2.0, 4.0]).reshape(3, 1, 1, 1) + torch.tensor(
        [280.0, 0.0, 1.0]
    ).reshape(3, 1, 1, 1)
    z = apply_normalize(x, norms["lr"])
    back = denormalize(z, "hrrr_an", ["t2m", "u10", "v10"], stats_file)
    assert torch.allclose(back, x, atol=1e-3)


# ----- StreamRandomCrop ------------------------------------------------


def _crop(crop_mode="center", target_res_px=256):
    return StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0, "surf": 100.0},
        key_patch={"lr": (3, 3), "surf": (16, 16)},
        mask_keys=("stations_mask",),
        target_res_px=target_res_px,
        crop_mode=crop_mode,
    )


def test_crop_sizes_round_up_to_patch():
    crop = _crop()
    # hrrr: 256*100/3000 = 8.53 -> ceil(8.53/3)*3 = 9; target/mask/aef stay 256.
    assert crop.sizes == {"stations_x": (256, 256), "stations_mask": (256, 256), "lr": (9, 9), "surf": (256, 256)}


def test_crop_slices_and_mask_follows_target():
    crop = _crop("center")
    sample = {
        "stations_x": torch.randn(4, 6, 300, 300),
        "stations_mask": torch.ones(4, 6, 300, 300, dtype=torch.bool),
        "lr": torch.randn(4, 6, 12, 12),
        "surf": torch.randn(64, 1, 300, 300),
        "meta": {},
    }
    out = crop(sample)
    assert out["stations_x"].shape[-2:] == (256, 256)
    assert out["stations_mask"].shape[-2:] == (256, 256)
    assert out["lr"].shape[-2:] == (9, 9)
    assert out["surf"].shape[-2:] == (256, 256)
    # mask shares the target's exact box
    assert out["meta"]["crop"]["stations_mask"] == out["meta"]["crop"]["stations_x"]


def test_crop_filters_and_shifts_station_identity():
    """`stations_sid`/`stations_yx` (StationDataset, see vernier/data/dataset.py)
    live on the PRE-crop fetch footprint at the target's resolution: a station outside
    the post-crop window gets sid=-1 (yx=-1); one inside survives with yx shifted into
    post-crop pixel coords."""
    crop = _crop("center")  # target_res_px=256, fetch 300x300 -> offset i=j=(300-256)//2=22
    sid = torch.full((64,), -1, dtype=torch.int64)
    yx = torch.full((64, 2), -1, dtype=torch.int64)
    sid[0], yx[0] = 5, torch.tensor([100, 150])  # inside [22, 278)
    sid[1], yx[1] = 7, torch.tensor([10, 10])  # outside (row < 22)
    sample = {
        "stations_x": torch.randn(4, 6, 300, 300),
        "stations_sid": sid,
        "stations_yx": yx,
        "meta": {},
    }
    out = crop(sample)
    assert int(out["stations_sid"][0]) == 5
    assert int(out["stations_sid"][1]) == -1
    assert torch.equal(out["stations_yx"][0], torch.tensor([100 - 22, 150 - 22]))
    assert torch.equal(out["stations_yx"][1], torch.tensor([-1, -1]))
    # padding (-1 sid) stays -1/-1 regardless of its (also -1) yx
    assert torch.equal(out["stations_sid"][2:], sid[2:])
    assert torch.equal(out["stations_yx"][2:], yx[2:])


def test_crop_center_is_deterministic():
    crop = _crop("center")
    s = {"stations_x": torch.randn(4, 6, 300, 300), "lr": torch.randn(4, 6, 12, 12)}
    a, b = crop(dict(s)), crop(dict(s))
    assert torch.equal(a["stations_x"], b["stations_x"])


def test_center_crop_stamps_target_grid_origin():
    """Under emit_geo the cropped target grid's SW edge relative to the query centroid rides in meta
    (x0_rel, y0_rel) for consumers that place every target cell themselves."""
    s = {
        "stations_x": torch.randn(3, 2, 64, 64),
        "stations_mask": torch.zeros(3, 2, 64, 64, dtype=torch.bool),
        # the dense raster's first cell centre is 3150 m west / south of the centroid (64 px × 100 m fetch)
        "stations_x__geo": torch.tensor([-3150.0, -3150.0, 100.0, 100.0], dtype=torch.float64),
    }
    crop = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "stations_mask": 100.0},
        key_patch={},
        mask_keys=("stations_mask",),
        target_res_px=32,
        crop_mode="center",
    )
    out = crop(s)  # 64 → 32 px centre crop: offset (16, 16)
    assert out["stations_x"].shape[-2:] == (32, 32)
    assert float(out["meta"]["x0_rel"]) == pytest.approx(-3200.0 + 16 * 100.0)
    assert float(out["meta"]["y0_rel"]) == pytest.approx(-3200.0 + 16 * 100.0)


def test_crop_area_tolerance_errors():
    # A coarse stream (9000 m) over a small footprint blows past the 25% area tol.
    with pytest.raises(ValueError, match="footprint area"):
        StreamRandomCrop(
            target_key="stations_x",
            key_grid_res={"stations_x": 100.0, "lr": 9000.0},
            key_patch={"lr": (3, 3)},
            target_res_px=64,  # footprint 6400 m -> lr ceil(0.71/3)*3 = 3px = 27 km >> 6.4 km
            crop_mode="center",
        )


# ----- concentric cropping (keeps the static phys-ALiBi bias honest) ---


def test_snap_px_is_lcm_of_coarse_ratios():
    """Snap stride = lcm of each coarse stream's downsample ratio (target px)."""
    assert _crop("random")._snap_px == 30  # lr 3000/100; surf & mask share the target res
    multi = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "lr": 3000.0, "hres": 9000.0, "surf": 100.0},
        key_patch={"lr": (3, 3), "hres": (3, 3), "surf": (1, 1)},
        target_res_px=256,
        crop_mode="random",
    )
    assert multi._snap_px == 90  # lcm(30, 90, 1)


def test_random_crop_offsets_snap_to_coarse_grid():
    """Random target offsets land on the coarse lattice (stride 30 here), anchored
    at the centered offset, so coarse streams stay concentric per sample."""
    crop = _crop("random")
    h_t, th = 600, 256
    base = round((h_t - th) / 2)  # 172
    sample = {
        "stations_x": torch.randn(1, 1, h_t, h_t),
        "lr": torch.randn(1, 1, 21, 21),  # matroshka-expanded fetch
        "surf": torch.randn(64, 1, h_t, h_t),
    }
    torch.manual_seed(0)
    offsets = {crop(dict(sample))["meta"]["crop"]["stations_x"][0] for _ in range(200)}
    assert len(offsets) > 1  # randomness is live
    assert all((o - base) % 30 == 0 and 0 <= o <= h_t - th for o in offsets)


def test_coarse_stream_crop_is_concentric():
    """The coarse (lr) crop is centered on the target crop in PHYSICAL space — what
    phys-ALiBi's static concentric bias assumes — under both center and random
    (snapped) crops. Exact here since lr's (fetch - crop) px count is even."""
    r_t, r_lr, h_t, th, h_lr = 100.0, 3000.0, 600, 256, 21
    sample = {"stations_x": torch.randn(1, 1, h_t, h_t), "lr": torch.randn(1, 1, h_lr, h_lr)}

    def center_gap(out) -> float:
        oi_t = out["meta"]["crop"]["stations_x"][0]
        oi_l, _, sh_l, _ = out["meta"]["crop"]["lr"]
        c_t = (oi_t + th / 2 - h_t / 2) * r_t  # metres from the shared centroid
        c_l = (oi_l + sh_l / 2 - h_lr / 2) * r_lr
        return abs(c_t - c_l)

    assert center_gap(_crop("center")(dict(sample))) < 1e-6
    crop = _crop("random")
    torch.manual_seed(1)
    assert all(center_gap(crop(dict(sample))) < 1e-6 for _ in range(200))


# ----- validate_crop_geometry (lightweight fake model) -----------------


@dataclass
class _IC:
    size: list


class _FakeModel:
    def __init__(self, hrrr_hw):
        self.input_configs = {
            "xt": _IC([4, 6, 256, 256]),
            "hrrr": _IC([4, 6, hrrr_hw, hrrr_hw]),
            "aef": _IC([64, 1, 256, 256]),
        }
        self.node_defs = {
            "p0": {"type": "patchify", "inputs": ["xt"], "patch": [3, 16, 16]},
            "p1": {"type": "patchify", "inputs": ["aef"], "patch": [1, 16, 16]},
            "p2": {"type": "patchify", "inputs": ["hrrr"], "patch": [3, 3, 3]},
        }


def test_model_patches_extraction():
    m = _FakeModel(9)
    assert model_patches(m) == {"xt": (16, 16), "aef": (16, 16), "hrrr": (3, 3)}


def test_validate_passes_when_consistent(capsys):
    key_to_stream = {"stations_x": "xt", "lr": "hrrr", "surf": "aef"}
    validate_crop_geometry(_FakeModel(9), _crop(), key_to_stream)  # hrrr 9x9 == model 9
    assert "OK" in capsys.readouterr().out


def test_validate_quits_on_mismatch():
    key_to_stream = {"stations_x": "xt", "lr": "hrrr", "surf": "aef"}
    with pytest.raises(SystemExit):
        validate_crop_geometry(_FakeModel(10), _crop(), key_to_stream)  # hrrr 9 != model 10
