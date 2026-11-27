"""Station-aware loader augmentations from PR #32: StationDropout (mask-only
per-station dropout) and StreamRandomCrop's guarantee_station anchored crops."""

import pytest
import torch

from vernier.data.transforms import StationDropout, StreamRandomCrop


def _sample(n=64, stations=((10, 10), (40, 50), (60, 20))):
    x = torch.randn(3, 2, n, n)
    m = torch.zeros(3, 2, n, n, dtype=torch.bool)
    for y, xx in stations:
        m[:, :, y, xx] = True
    return {"stations_x": x, "stations_mask": m}


def _n_stations(m):
    return int(m.reshape(-1, *m.shape[-2:]).any(dim=0).sum())


# ---------------- StationDropout ----------------


def test_station_dropout_off_and_missing_mask():
    s = _sample()
    assert StationDropout(mask_key="stations_mask", p=0.0)(s) is s
    assert StationDropout(mask_key="nope", p=0.9)(s) is s  # missing key → no-op


def test_station_dropout_p1_keeps_min_keep_and_values():
    torch.manual_seed(0)
    s = _sample()
    x_before = s["stations_x"].clone()
    out = StationDropout(mask_key="stations_mask", p=1.0, min_keep=2)(s)
    assert _n_stations(out["stations_mask"]) == 2  # floor holds under p=1
    assert torch.equal(out["stations_x"], x_before)  # mask-only: values untouched


def test_station_dropout_whole_cell_and_rate():
    torch.manual_seed(1)
    drops = 0
    for _ in range(200):
        out = StationDropout(mask_key="stations_mask", p=0.5, min_keep=1)(_sample())
        m = out["stations_mask"]
        # a dropped station loses ALL channels/frames of its cell together
        per_cell = m.reshape(-1, *m.shape[-2:]).float().sum(dim=0)
        assert set(per_cell.unique().tolist()) <= {0.0, float(m.shape[0] * m.shape[1])}
        drops += 3 - _n_stations(m)
    assert 200 <= drops <= 400  # ~½·3·200 = 300 expected, loose bounds


def test_station_dropout_noop_at_or_below_floor():
    s = _sample(stations=((5, 5),))
    out = StationDropout(mask_key="stations_mask", p=1.0, min_keep=1)(s)
    assert _n_stations(out["stations_mask"]) == 1


# ---------------- guarantee_station crops ----------------


def _crop(**kw):
    # NB the mask key must appear in key_grid_res to be cropped (as build_stream_crop
    # arranges in production) — mask keys share the target's exact crop box.
    return StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "stations_mask": 100.0},
        key_patch={},
        mask_keys=("stations_mask",),
        **{"target_res_px": 64, "crop_mode": "random", **kw},
    )


def test_guarantee_station_always_contains_a_station():
    """One station far off-centre in a 300² fetch: every 64² anchored crop keeps it."""
    torch.manual_seed(0)
    crop = _crop(anchor_mask_key="stations_mask", guarantee_station=True)
    for _ in range(50):
        out = crop(_sample(n=300, stations=((30, 250),)))
        assert out["stations_mask"].any(), "anchored random crop lost the station"
        assert out["stations_x"].shape[-2:] == (64, 64)


def test_unanchored_crops_do_miss():
    """Sanity for the test above: WITHOUT the anchor the same geometry misses often."""
    torch.manual_seed(0)
    crop = _crop()
    misses = sum(not crop(_sample(n=300, stations=((30, 250),)))["stations_mask"].any() for _ in range(50))
    assert misses > 10


def test_guarantee_station_no_station_falls_back():
    """Empty mask → unconstrained random crop, no crash."""
    torch.manual_seed(0)
    crop = _crop(anchor_mask_key="stations_mask", guarantee_station=True)
    s = _sample(n=300, stations=())
    out = crop(s)
    assert out["stations_x"].shape[-2:] == (64, 64) and not out["stations_mask"].any()


def test_rand_offset_anchored_window_covers_anchor():
    crop = _crop(anchor_mask_key="stations_mask", guarantee_station=True)
    for a in (0, 5, 150, 295, 299):
        for _ in range(20):
            o = crop._rand_offset_anchored(300, 64, a)
            assert 0 <= o <= 300 - 64
            assert o <= a < o + 64, f"anchor {a} outside [{o}, {o + 64})"


def test_rand_offset_anchored_respects_snap_lattice():
    """With a coarse conditioning stream (30× ratio) offsets stay on the snap
    lattice; when no lattice offset can cover the anchor, best-effort centring.
    90px @ 100m = exactly 3 lr px @ 3000m, so the footprint check is happy."""
    crop = StreamRandomCrop(
        target_key="stations_x",
        key_grid_res={"stations_x": 100.0, "stations_mask": 100.0, "lr": 3000.0},
        key_patch={"lr": (3, 3)},
        mask_keys=("stations_mask",),
        target_res_px=90,
        crop_mode="random",
        anchor_mask_key="stations_mask",
        guarantee_station=True,
    )
    assert crop._snap_px == 30
    base = round((300 - 90) / 2)
    for a in (10, 150, 290):
        o = crop._rand_offset_anchored(300, 90, a)
        assert 0 <= o <= 210
        if (o - base) % 30 == 0:  # on-lattice offsets must actually cover the anchor
            assert o <= a < o + 90


# ---------------- crop origin stamp ----------------


def test_center_crop_stamps_target_grid_origin():
    """Under emit_geo the cropped target grid's SW edge relative to the query centroid rides in meta
    (x0_rel, y0_rel) for consumers that place every target cell themselves (the ConvCNP adapter)."""
    s = _sample(n=64)
    # the dense raster's first cell centre is 3150 m west / south of the centroid (64 px × 100 m fetch)
    s["stations_x__geo"] = torch.tensor([-3150.0, -3150.0, 100.0, 100.0], dtype=torch.float64)
    out = _crop(crop_mode="center", target_res_px=32)(s)  # 64 → 32 px centre crop: offset (16, 16)
    assert out["stations_x"].shape[-2:] == (32, 32)
    assert float(out["meta"]["x0_rel"]) == pytest.approx(-3200.0 + 16 * 100.0)
    assert float(out["meta"]["y0_rel"]) == pytest.approx(-3200.0 + 16 * 100.0)
