"""Domain geometry, the stitch, the readers of a new domain and the checkpoint predictor, on small synthetic stores."""

import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401 -- registers the xarray accessor
import shapely
import torch
import xarray as xr
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

from vernier.eval_metrics import _indexed_fgn_latents
from vernier.fgn_mode import evaluation_dropout_context
from vernier.inference.data import TileReader, axis_window
from vernier.inference.geometry import Domain, Mosaic, parse_leads, time_window
from vernier.inference.model import Predictor, resize_inputs, set_data_paths
from vernier.inference.output import Output, radial_spectrum

CRS = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
INITS = pd.DatetimeIndex(["2020-01-01T00", "2020-01-01T06"])
CONSTANTS = {
    "u10": 3.0,
    "v10": 4.0,
    "t2m": 285.0,
    "td": 280.0,
    "skin_t": 286.0,
    "sp": 100000.0,
    "elevation": 300.0,
    "normal_up": 1.0,
}


@pytest.fixture(autouse=True)
def no_boundary_downloads(monkeypatch):
    # Keep the synthetic tests independent of the Natural Earth download.
    monkeypatch.setattr("vernier.inference.plots.add_boundaries", lambda ax: None)


def tiny_cfg(config="vernier_prob_weather_operational", overrides=()):
    """A release config at a 16 px tile: 8 px patches, a two-block backbone, and two 1 km HRRR cells per side.
    As in the release (five 3 km cells on a 14.4 km tile) the cells do not divide the tile: registered to the
    tile they are 8 px apart, while the model's nominal spacing is 10 px."""
    from vernier.train import load_cfg

    return load_cfg(
        [
            "target_res_px=16",
            "hrrr_res_px=2",
            "half_width_m=1600",
            "backbone_dim=16",
            "num_blocks=2",
            "num_heads=2",
            "dims.terrain=16",
            "dims.hrrr=8",
            "dims.hrrr_cond=8",
            "dims.aef=16",
            "model.conv_decoder.hidden=16",
            "model.conv_decoder.k=2",
            "model.inputs.hrrr.resolution=[1,10,10]",
            "model.inputs.hrrr_cond.resolution=[1,10,10]",
            "phys_head.compile_solver=false",
            "prior.proj3d_layers=4",
            "prior.proj3d_iters=25",
            *overrides,
        ],
        config_name=config,
    )


def write_stores(cfg, folder, *, ramp=False, years=(2020,)):
    """Write the HRRR forecast, terrain and embedding stores the config's children read, and point the children at
    them. Fields are constant, or (``ramp``) linear in x and y so that a shifted or mis-registered read shows."""
    from vernier.data.derived import expand_raw

    for name, child in cfg.dataset.datasets.items():
        if name in ("stations", "hrrr_cond"):
            continue
        coarse = name == "hrrr"
        child.grid_res_m = 1000.0 if coarse else 100.0
        # fine pixel centres at 50 + 100 i; HRRR cell centres at 500 + 1000 j (cell edges on fine pixel edges)
        first, step = (-7500.0, 1000.0) if coarse else (-7950.0, 100.0)
        coords: dict = {"x": np.arange(first, 16000, step), "y": np.arange(first, 16000, step)}
        dims = ["y", "x"]
        variables = expand_raw([v for vs in child.data_vars.values() for v in vs])  # normals -> slope and aspect
        if name == "aef":
            coords.update(year=list(years), band=np.arange(64))
            dims = ["year", "band", *dims]
        if coarse:
            child.wind_frame = "earth"  # the synthetic winds carry no GRIB metadata: declare them earth-relative
            variables += list(cfg.dataset.datasets.hrrr_cond.data_vars.hrrr_cond)
            coords.update(init_time=INITS, lead_hour=np.arange(8))
            dims = ["init_time", "lead_hour", *dims]
        shape = tuple(len(coords[d]) for d in dims)
        x, y = np.meshgrid(coords["x"], coords["y"])
        data = {}
        for v in variables:
            field = np.full(shape, CONSTANTS.get(v, 0.2), dtype=np.float32)
            if ramp and coarse and v == "u10":
                field += (0.001 * x + 0.002 * y).astype(np.float32)
            if ramp and coarse and v == "v10":
                field += (-0.0005 * x + 0.001 * y).astype(np.float32)
            if ramp and name == "terrain" and v == "elevation":
                field += (0.01 * x + 0.02 * y).astype(np.float32)
            if name == "aef":  # every year has its own value: 0.2, 0.3, ...
                field += 0.1 * np.arange(len(years), dtype=np.float32).reshape(-1, 1, 1, 1)
            data[v] = (dims, field)
        ds = xr.Dataset(data, coords=coords).rio.write_crs(CRS)
        if "aspect_earth" in ds:
            ds["aspect_earth"].attrs["frame"] = "earth"
        child.path = str(folder / f"{name}.zarr")
        ds.to_zarr(child.path, mode="w")
    cfg.dataset.datasets.hrrr_cond.grid_res_m = 1000.0
    cfg.dataset.datasets.hrrr_cond.wind_frame = "earth"
    cfg.dataset.datasets.hrrr_cond.path = cfg.dataset.datasets.hrrr.path


def randomize_zero_weights(model, seed=0):
    """The release configs zero-initialise the output heads, so a fresh model delivers the physics mean exactly and
    its members are equal. Give every all-zero weight small random values so the correction is not trivial."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for w in model.parameters():
            if w.dim() > 1 and not bool(w.any()):
                w.copy_(0.05 * torch.randn(w.shape, generator=gen))


def make_checkpoint(
    tmp_path, config="vernier_prob_weather_operational", overrides=(), *, ramp=False, name="final.pt", years=(2020,)
):
    """A synthetic checkpoint with its stores. Returns ``(checkpoint path, config)``."""
    cfg = tiny_cfg(config, overrides)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    write_stores(cfg, tmp_path, ramp=ramp, years=years)
    cfg.data.dataset = cfg.dataset
    torch.manual_seed(0)
    model = instantiate(cfg.model).eval()
    randomize_zero_weights(model)
    checkpoint = tmp_path / name
    state = model.state_dict()
    torch.save(
        {"cfg": OmegaConf.to_container(cfg, resolve=True), "model": state, "ema": state, "step": 123}, checkpoint
    )
    return checkpoint, cfg


def latents(predictor, members, index=0, seed=0):
    return _indexed_fgn_latents(torch.tensor([index]), seed, predictor.rank, members, "cpu")


def test_leads_and_windows():
    assert parse_leads("4:10:2") == [4, 6, 8, 10]
    assert parse_leads("12,4,6") == [4, 6, 12]
    for invalid in ("1,1", "-1", "5:1", "1:3:0"):
        with pytest.raises(ValueError):
            parse_leads(invalid)
    start, stop, lead = time_window("2020-01-01", 6, 5, "last")
    assert start.hour == 2 and stop.hour == 6 and lead == 2
    with pytest.raises(ValueError, match="negative"):
        time_window("2020-01-01", 3, 5, "last")
    start, stop, lead = time_window("2020-01-01T00:00Z", 6, 1, "last")  # the released models: one frame
    assert start == stop == pd.Timestamp("2020-01-01T06") and lead == 6


@pytest.mark.parametrize("blend", ["uniform", "linear"])
def test_210_stride_blends_full_coverage_and_holes(tmp_path, blend):
    poly = shapely.box(0, 0, 40000, 34000).difference(shapely.box(10000, 10000, 13000, 16000))
    domain = Domain.build(poly, "EPSG:3857", 240, 210, 100, np.array([0.0, 0.0]), np.array([1500.0, 1500.0]), 3000)
    mosaic = Mosaic(domain, 2, tmp_path, blend)
    for tile in reversed(domain.tiles):
        x, y = domain.centre(tile)
        # Globally linear fields must reconstruct exactly despite overlapping tiles.
        dx = (np.arange(240) + 0.5 - 120) * 100
        field = (x + dx[None, :]) + 2 * (y + dx[:, None])
        mosaic.add(tile, np.stack([field, field * 2]).astype(np.float32))
    result = mosaic.finish()
    expected = domain.x[None, :] + 2 * domain.y[:, None]
    np.testing.assert_allclose(result[0, domain.mask], expected[domain.mask], rtol=1e-6, atol=0.04)
    assert not domain.mask[np.argmin(abs(domain.y - 12000)), np.argmin(abs(domain.x - 11500))]
    assert min(mosaic.total[domain.mask]) > 0


def test_interior_stitch_discards_overlap_and_keeps_domain_edges(tmp_path):
    domain = Domain(
        x=np.arange(6),
        y=np.arange(4),
        mask=np.ones((4, 6), dtype=bool),
        tiles=[(0, 0), (0, 2)],
        tile_size=4,
        stride=2,
        res_m=1,
        polygon=shapely.box(0, 0, 6, 4),
        crs="EPSG:3857",
    )
    mosaic = Mosaic(domain, 1, tmp_path, "interior")
    mosaic.add(domain.tiles[0], np.ones((1, 4, 4), np.float32))
    mosaic.add(domain.tiles[1], np.full((1, 4, 4), 9, np.float32))
    result = mosaic.finish()[0]
    np.testing.assert_array_equal(result, np.array([[1, 1, 1, 9, 9, 9]] * 4))
    np.testing.assert_array_equal(mosaic.total, np.ones((4, 6)))


def test_coarse_144_context_and_clipping():
    # 144 pixels (14.4 km) retain five 3-km HRRR cells (15 km).
    axis = np.arange(-30000, 30001, 3000.0)
    window = axis_window(axis, 0, 5)
    assert list(axis[(axis >= window.start) & (axis <= window.stop)]) == [-6000, -3000, 0, 3000, 6000]
    with pytest.raises(ValueError, match="coverage"):
        axis_window(axis, 30000, 5)


def test_output_schema_full_resolution_pngs_and_spectral_peak(tmp_path):
    poly = shapely.box(0, 0, 6400, 4800)
    domain = Domain.build(poly, "EPSG:3857", 32, 24, 100, np.zeros(2), np.array([400.0, 400.0]), 800)
    h, w = domain.mask.shape
    wave = np.broadcast_to(np.sin(np.arange(w)[None, :] * 2 * np.pi / 8), (h, w)).astype(np.float32)
    fields = np.stack([wave, wave * 2])[:, None]
    out = Output(tmp_path / "out", domain, [pd.Timestamp("2020-01-01")], [4, 6], 2, ["u10"], {"mode": "forecast"})
    out.write((0, 0), fields, "product")
    list(out.render(plot_members=True))
    out.complete()
    result = xr.open_zarr(out.store)
    assert result.u10.dims == ("init", "lead", "member", "y", "x")
    assert result.member.values.tolist() == [0, 1]  # integer zero must not decode as a fill value
    assert result.valid_time.values[0, 1] == np.datetime64("2020-01-01T06")
    np.testing.assert_allclose(result.u10_std.isel(init=0, lead=0).values[domain.mask], fields.std(0)[0, domain.mask])
    assert np.isnan(result.u10.isel(init=0, lead=1).values).all()  # a product that was not written stays empty
    for name in ("member_000", "member_001", "mean", "stdev"):
        image = Image.open(tmp_path / "out" / "product" / "images" / name / "u10.png")
        assert image.width >= w + 240 and image.height >= h + 120
    assert (tmp_path / "out" / "product" / "rapsd.png").is_file()
    assert (tmp_path / "out" / "product" / "rapsd_10km.png").is_file()
    f, power = radial_spectrum(wave, domain.mask, 100)
    assert abs(1 / f[np.argmax(power)] - 800) < 100


def test_data_paths_follow_the_named_child():
    cfg = OmegaConf.create(
        {
            "dataset": {
                "datasets": {"hrrr": {"path": "/a/h"}, "hrrr_cond": {"path": "/a/h"}, "terrain": {"path": "/a/t"}}
            }
        }
    )
    set_data_paths(cfg, {"hrrr": "/new/h"})
    assert cfg.dataset.datasets.hrrr.path == cfg.dataset.datasets.hrrr_cond.path == "/new/h"
    assert cfg.dataset.datasets.terrain.path == "/a/t"
    set_data_paths(cfg, {"hrrr": "/x", "hrrr_cond": "/y"})
    assert cfg.dataset.datasets.hrrr_cond.path == "/y"
    with pytest.raises(ValueError, match="Unknown data child"):
        set_data_paths(cfg, {"roughness": "/r"})


@pytest.mark.parametrize("config", ["vernier_prob_weather_operational", "vernier_det_operational"])
def test_real_reader_checkpoint_and_physics_prediction(tmp_path, config):
    """The reader, the checkpoint and the ordinary forward on one tile; then the same weights at a larger tile."""
    checkpoint, cfg = make_checkpoint(tmp_path, config)
    p = Predictor(checkpoint, device="cpu")
    assert p.variables == ["t2m", "td", "u10", "v10"] and p.step == 123 and p.trained_size == 16
    assert p.ensemble == (config != "vernier_det_operational")
    members = 2 if p.ensemble else 1
    reader = TileReader(p)
    try:
        sample = reader((2400.0, 2400.0), INITS[0], 4)
        assert "stations_x" not in sample and not sample["mask"].any()  # observations are never read
        assert sample["bg_lift"].shape == (4, 1, 16, 16) and sample["aef"].shape == (64, 1, 16, 16)
        np.testing.assert_allclose(sample["bg_lift"][2].numpy(), 3, atol=1e-4)  # physical HRRR u10
        context = evaluation_dropout_context(p.model, [0], 0, members, "cpu")  # None for Vernier-Det
        result, _ = p.batch([sample], latents(p, members), context)
        assert result["final_z"].shape == (members, 1, 4, 1, 16, 16)
        assert result["u_final"][0].shape == (members, 1, 1, 16, 16)
        assert torch.isfinite(result["final_z"]).all()
        if p.ensemble:  # members differ; one member alone equals that member of the pair
            assert not torch.equal(result["final_z"][0], result["final_z"][1])
            one, _ = p.batch([sample], latents(p, 2)[1:], context.member_block(1, 1))
            torch.testing.assert_close(one["final_z"][0], result["final_z"][1], atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="missing forecast initialization"):
            reader((2400.0, 2400.0), pd.Timestamp("2021-01-01"), 4)
        with pytest.raises(ValueError, match="beyond data coverage"):
            reader((40000.0, 2400.0), INITS[0], 4)
    finally:
        reader.close()
    # Geometry rebuild retains all learned weights.
    larger = Predictor(checkpoint, size=32, device="cpu")
    assert larger.model.input_configs["xt"].size[-1] == 32 and larger.model.input_configs["hrrr"].size[-1] == 4
    larger_reader = TileReader(larger, skip=("aef",))
    try:
        sample = larger_reader((2400.0, 2400.0), INITS[0], 4)
        assert "aef" not in sample and sample["terrain"].shape[-2:] == (32, 32)
    finally:
        larger_reader.close()


def test_checkpoint_hash_matches_loaded_weights_when_the_file_is_replaced(tmp_path, monkeypatch):
    import hashlib

    checkpoint, _ = make_checkpoint(tmp_path)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    original_load = torch.load

    def load_and_replace(*args, **kwargs):
        saved = original_load(*args, **kwargs)
        replacement = tmp_path / "new.pt"
        torch.save({**saved, "step": 999}, replacement)
        replacement.replace(checkpoint)
        return saved

    monkeypatch.setattr(torch, "load", load_and_replace)
    predictor = Predictor(checkpoint, device="cpu")
    assert predictor.step == 123 and predictor.checkpoint_sha256 == digest
    assert original_load(checkpoint, weights_only=False)["step"] == 999


def test_predictor_refuses_what_it_cannot_run(tmp_path):
    checkpoint, cfg = make_checkpoint(tmp_path)
    saved = torch.load(checkpoint, weights_only=False)
    torch.save({**saved, "ema": {}}, tmp_path / "no_ema.pt")
    with pytest.raises(ValueError, match="no EMA weights"):
        Predictor(tmp_path / "no_ema.pt", device="cpu")
    assert Predictor(tmp_path / "no_ema.pt", device="cpu", ema=False).step == 123
    with pytest.raises(ValueError, match="Unknown data child"):
        Predictor(checkpoint, device="cpu", paths={"roughness": "/nowhere"})
    bad = OmegaConf.create(saved["cfg"])
    bad.model.rope_calibration = "banded"
    with pytest.raises(ValueError, match="banded RoPE"):
        resize_inputs(bad, 32)
