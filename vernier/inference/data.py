"""Read the inputs of a tile or a whole domain from the HRRR forecast, terrain and embedding stores.

The readers, normalizers and stream routing are the checkpoint's own (its saved config). The stores are the
dataset children of that config; their paths are given by the caller (``Predictor(paths=...)``). Station
observations are never read: the target stream only supplies its shape.
"""

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pyproj import CRS, Transformer

from vernier.data.dataset import (
    ForecastZarrDataset,
    _fractional_day_of_year,
    _fractional_hour,
    convert_to_local_solar_time,
)
from vernier.data.fm_loader import FMSampleStream, _child_stream, _resolve_terrain_halo
from vernier.data.transforms import MetaNormalize
from vernier.inference.geometry import time_window


def axis_first_centre(axis, centre, count):
    """``(first, spacing)`` of the ``count`` native cell centres nearest ``centre``."""
    axis = np.sort(np.asarray(axis, dtype=float))
    spacing = float(np.median(np.diff(axis)))
    if len(axis) < count or not np.allclose(np.diff(axis), spacing, rtol=1e-5, atol=1e-4):
        raise ValueError("Input grid is too small or is not regular")
    start = int(np.floor((centre - axis[0]) / spacing - (count - 1) / 2 + 0.5))
    if start < 0 or start + count > len(axis):
        raise ValueError(f"Tile context extends beyond data coverage (centre={centre}, cells={count})")
    return float(axis[start]), spacing


def axis_window(axis, centre, count):
    """Select exactly count native cell centres; reject boundary clipping."""
    first, spacing = axis_first_centre(axis, centre, count)
    return slice(first - spacing * 0.49, first + spacing * (count - 1) + spacing * 0.49)


def _window_with_margin(axis, centre, count, margin):
    """``(slice, (pad_lo, pad_hi))``: the ``count`` core cells grown by ``margin`` cells on each side, clamped
    to the store; the pads say how many cells fell outside (in ascending-coordinate order)."""
    first, spacing = axis_first_centre(axis, centre, count)
    sorted_axis = np.sort(np.asarray(axis, dtype=float))
    start = int(round((first - sorted_axis[0]) / spacing))
    lo, hi = start - margin, start + count + margin
    a, b = max(lo, 0), min(hi, len(sorted_axis))
    window = slice(sorted_axis[a] - spacing * 0.49, sorted_axis[b - 1] + spacing * 0.49)
    return window, (a - lo, hi - b)


def _window_clamped(axis, centre, count):
    """``(slice, (pad_lo, pad_hi), (first, spacing))``: the ``count`` cells nearest ``centre`` clamped to the
    store, the cells that fell outside (ascending order) and the unclamped first centre. For a registered coarse
    context at the HRRR grid edge: the context of a large domain (the trained cells-per-pixel ratio plus the
    4-cell halo) reaches past the domain, and a domain at the grid edge has no cells there."""
    sorted_axis = np.sort(np.asarray(axis, dtype=float))
    spacing = float(np.median(np.diff(sorted_axis)))
    if not np.allclose(np.diff(sorted_axis), spacing, rtol=1e-5, atol=1e-4):
        raise ValueError("Input grid is not regular")
    lo = int(np.floor((centre - sorted_axis[0]) / spacing - (count - 1) / 2 + 0.5))
    hi = lo + count
    a, b = max(lo, 0), min(hi, len(sorted_axis))
    if b - a < count // 2:
        raise ValueError(f"Tile context extends beyond data coverage (centre={centre}, cells={count})")
    window = slice(sorted_axis[a] - spacing * 0.49, sorted_axis[b - 1] + spacing * 0.49)
    return window, (a - lo, hi - b), (float(sorted_axis[0] + lo * spacing), spacing)


def _replicate_pad(value, xpad, ypad):
    """Replicate-pad a ``(..., H, W)`` patch by ``(lo, hi)`` cells per axis in ascending-coordinate order
    (the dataset returns rows south-to-north, row 0 = min y, so ``lo`` pads the top of the array)."""
    left, right = xpad
    top, bottom = ypad
    if not any((left, right, top, bottom)):
        return value
    *lead, h, w = value.shape
    flat = torch.nn.functional.pad(value.float().reshape(-1, 1, h, w), (left, right, top, bottom), mode="replicate")
    return flat.reshape(*lead, h + top + bottom, w + left + right).to(value.dtype)


class TileReader:
    def __init__(self, predictor, *, skip=()):
        """``skip``: model streams this reader never fetches (absent from the sample, like a runtime stream).
        A physics-only reader passes ``("aef",)``: the mean solve reads HRRR and terrain only, and the
        embedding of a large domain is tens of GB of host memory."""
        from vernier.prior_spec import prior_extra_dataset_keys, prior_extra_meta_keys

        self.predictor = predictor
        self.skip = frozenset(skip)
        cfg = OmegaConf.create(OmegaConf.to_container(predictor.cfg, resolve=True))
        assert isinstance(cfg, DictConfig)
        self.cfg = cfg
        self.registered = bool(cfg.get("hrrr_registered", False))
        extras = list(prior_extra_dataset_keys(cfg))
        model = predictor.model
        children: dict[str, Any] = {}
        for name, child in cfg.dataset.datasets.items():
            stream = child.get("stream") or name
            if str(child._target_).endswith("StationDataset"):
                # Shape holders only: observations NEVER enter the prediction data path.
                c = OmegaConf.to_container(child, resolve=True)
                assert isinstance(c, dict)
                c.pop("_target_")
                c.update(normalize=False)
                c["dense_keys"] = list(c["dense_keys"])[:2]
                children[name] = SimpleNamespace(**{str(k): v for k, v in c.items()})
            elif stream in self.skip:
                continue
            elif stream in model.input_configs or name in extras:
                children[name] = instantiate(child, output_meta=(name == "hrrr"), _convert_="all")
        self.children = children
        # The run's HRRR wind frame, exactly as the training loader applies it (build_dataset): under
        # hrrr_wind_frame=earth the HRRR children serve their stored *_earth winds (or rotate at the read).
        # Without it an earth-frame checkpoint would be fed grid-relative u/v (up to ~20 deg off at the
        # edges of the HRRR grid).
        from vernier.data.fm_loader import _resolve_terrain_frame, configure_wind_frame
        from vernier.data.wind_frame import cfg_wind_frame, check_terrain_frame

        configure_wind_frame(children, cfg_wind_frame(cfg))
        check_terrain_frame(children, _resolve_terrain_frame(cfg.data), cfg_wind_frame(cfg))
        # hrrr_lift: single_step: every registered coarse key also ships
        # `<key>_fine` = its native cells sampled ONCE at the crop's 100 m pixel centres, and the residual
        # baseline `bg_lift` IS the HRRR child's `_fine` field, as StreamRandomCrop(fine_lift) + ResidualTransform
        # build them; two_step (absent key) keeps the lift of the registered halo patch.
        self.fine_lift = self.registered and str(cfg.get("hrrr_lift", "two_step")) == "single_step"
        self.grid_offsets = {}
        self.hrrr, self.terrain = children["hrrr"], children["terrain"]
        if not isinstance(self.hrrr, ForecastZarrDataset):
            raise ValueError("the HRRR child must be a forecast store (vernier.data.dataset.ForecastZarrDataset)")
        self.res_m = float(next(c.grid_res_m for c in children.values() if getattr(c, "target", False)))
        self.crs = CRS(self.terrain.crs)
        for child in children.values():
            if not hasattr(child, "_dataset"):
                continue
            if CRS(child.crs) != self.crs:
                raise ValueError(f"{child.name}: CRS differs from the output grid; reproject the store first")
            if not child._x_ascending:
                raise ValueError(f"{child.name}: descending x is unsupported by the training orientation helper")
        # prior.terrain_halo (+ crop_halo): fine children that ship a `<key>_halo` margin patch for the
        # thermo prior's dh box, exactly like training's StreamRandomCrop halo_keys ({data key: margin px}).
        self.halo_px: dict[str, int] = _resolve_terrain_halo(cfg.data, None, cfg.dataset)
        self.normalizer = MetaNormalize(children, halo_keys=tuple(self.halo_px))
        self.mapper = FMSampleStream(
            SimpleNamespace(datasets=children),
            model,
            half_width_m=predictor.size * self.res_m / 2,
            extra_keys=extras,
            extra_meta_keys=prior_extra_meta_keys(cfg),
            runtime_streams=self.skip,
            ref_frame=predictor.ref_frame,
            lead_frame=str(cfg.data.get("lead_hour_frame", "start")),
            ship_bg_lift=self.registered,
            halo_keys=tuple(self.halo_px),
        )
        self.to_lonlat = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    def grid_origins(self):
        fine = np.array(
            [float(self.terrain._dataset[d].min()) - self.res_m / 2 for d in (self.terrain.x_dim, self.terrain.y_dim)]
        )
        coarse = np.array([float(self.hrrr._dataset[d].min()) for d in (self.hrrr.x_dim, self.hrrr.y_dim)])
        return fine, coarse, self.hrrr.grid_res_m

    def __call__(self, centre, init, lead):
        """The model-ready sample of the tile centred at ``centre`` (projected metres) for the forecast started at
        ``init``, with the output frame at lead hour ``lead``."""
        p = self.predictor
        start, stop, first_lead = time_window(init, lead, p.frames, p.ref_frame)
        times = pd.date_range(start, stop, freq="h")
        sample: dict = {}
        for name, child in self.children.items():
            if not hasattr(child, "_dataset"):
                stream = _child_stream(name, child)
                ic = p.model.input_configs[stream]
                sample[child.dense_keys[0]] = torch.zeros(len(child.variables), *ic.size[1:])
                sample[child.dense_keys[1]] = torch.zeros_like(sample[child.dense_keys[0]], dtype=torch.bool)
                continue
            stream = _child_stream(name, child)
            grid = child._dataset
            if isinstance(child, ForecastZarrDataset):
                expected = (times - pd.Timestamp(init)).total_seconds() / 3600
                if (
                    pd.Timestamp(init).to_datetime64() not in grid.init_time.values
                    or not np.isin(expected, grid.lead_hour.values).all()
                ):
                    raise ValueError(f"{name}: missing forecast initialization or requested leads {list(expected)}")
            elif "time" in grid.coords and not np.isin(times.values, grid.time.values).all():
                raise ValueError(f"{name}: missing hourly frames in {start} to {stop}")
            ic = p.model.input_configs.get(stream)
            hw = tuple(int(n) for n in ic.size[-2:]) if ic else (math.ceil(p.size * self.res_m / child.grid_res_m),) * 2
            core_hw = hw
            register = self.registered and child.grid_res_m > self.res_m
            if register:
                # Real native support for the registered core and its two-cell halo.
                hw = tuple(max(n + 8, math.ceil(p.size * self.res_m / child.grid_res_m) + 8) for n in hw)
            pads = None
            if register:
                # Clamped to the store and replicate-padded past its edge (a cell at the HRRR boundary).
                x, xpad, xgeo = _window_clamped(grid[child.x_dim].values, centre[0], hw[1])
                y, ypad, ygeo = _window_clamped(grid[child.y_dim].values, centre[1], hw[0])
                pads = (xpad, ypad)
                if any(xpad + ypad):
                    print(
                        f"[inference/grid] {name}: context past the store edge, replicate-padded x={xpad} y={ypad} cells"
                    )
            else:
                x = axis_window(grid[child.x_dim].values, centre[0], hw[1])
                y = axis_window(grid[child.y_dim].values, centre[1], hw[0])
            if child.grid_res_m == self.res_m:
                offset = np.array([(x.start + x.stop) / 2, (y.start + y.stop) / 2]) - centre
                # Terrain anchors the output grid. Other conditioners retain their native
                # grid phase, as in training's independent per-stream crops; do not invent
                # an interpolation of learned AEF features to force coincident centres.
                tolerance = 1e-3 if child is self.terrain else self.res_m / 2 + 1e-3
                if np.any(np.abs(offset) > tolerance):
                    raise ValueError(f"{name}: invalid native-grid offset {offset.tolist()} m")
                if name not in self.grid_offsets:
                    self.grid_offsets[name] = offset.tolist()
                    print(f"[inference/grid] {name}: native crop offset x,y={offset.tolist()} m", flush=True)
            payload = (first_lead, pd.Timestamp(init))
            item = child[(x, y, slice(start, stop + pd.Timedelta(nanoseconds=1), payload))]
            if pads is not None and any(pads[0] + pads[1]):
                for key in child.data_vars:
                    item[key] = _replicate_pad(item[key], *pads)
            for key in child.data_vars:
                value = item[key]
                expected_t = len(times) if "time" in grid.coords or isinstance(child, ForecastZarrDataset) else 1
                if value.shape[-3:] != (expected_t, *hw):
                    raise ValueError(
                        f"{name}/{key}: wrong input shape {value.shape}; expected T,H,W={(expected_t, *hw)}"
                    )
                # Zero-filling invalid native fields would silently create false weather.
                if not torch.isfinite(value).all():
                    raise ValueError(f"{name}/{key}: non-finite input values at {centre}, {start}")
            # Fine halo patches (prior.terrain_halo / crop_halo): `<key>_halo` = the core grown by the
            # margin on every side, replicate-padded where the store ends, exactly like training's
            # StreamRandomCrop halo_keys (vernier.data.transforms.slice_with_margin).
            halo_m = {str(k): self.halo_px[str(k)] for k in child.data_vars if self.halo_px.get(str(k), 0) > 0}
            if halo_m:
                if register:
                    raise ValueError(f"{name}: a halo margin on a registered coarse child is unsupported")
                margin = max(halo_m.values())
                xw, xpad = _window_with_margin(grid[child.x_dim].values, centre[0], hw[1], margin)
                yw, ypad = _window_with_margin(grid[child.y_dim].values, centre[1], hw[0], margin)
                wide_item = child[(xw, yw, slice(start, stop + pd.Timedelta(nanoseconds=1), payload))]
                for key, m in halo_m.items():
                    wide = wide_item[key]
                    trim = margin - m
                    if trim:
                        wide = wide[..., trim : wide.shape[-2] - trim, trim : wide.shape[-1] - trim]
                    item[f"{key}_halo"] = _replicate_pad(wide, xpad, ypad)
            if register:
                from vernier.data.transforms import lift_halo, register_coarse, sample_native

                (xf, dx), (yf, dy) = xgeo, ygeo  # the unclamped window's first centres
                coarse_geo = torch.tensor([xf - centre[0], yf - centre[1], dx, dy])
                first = -(p.size - 1) * self.res_m / 2
                fine_geo = torch.tensor([first, first, self.res_m, self.res_m])
                for key in child.data_vars:
                    if self.fine_lift:
                        fine = sample_native(item[key], coarse_geo, fine_geo, i=0, j=0, th=p.size, tw=p.size)
                        item[key + "_fine"] = fine
                    halo = register_coarse(
                        item[key],
                        coarse_geo,
                        fine_geo,
                        i=0,
                        j=0,
                        th=p.size,
                        tw=p.size,
                        n_r=core_hw[0],
                        n_c=core_hw[1],
                        halo=2,
                    )
                    item[key] = halo[..., 2:-2, 2:-2]
                    item[key + "_halo"] = halo
                    if child is self.hrrr:
                        item["bg_lift"] = (
                            item[key + "_fine"].clone()
                            if self.fine_lift
                            else lift_halo(halo, 2, (p.size, p.size), p.cfg.residual_mode)
                        )
            sample.update(item)
        # Describe the requested fine patch, not the slightly wider coarse context.
        lon, lat = self.to_lonlat.transform(*centre)
        solar = [convert_to_local_solar_time(t, (lon, lat)) for t in times]
        sample["meta"] = {
            "lat": lat,
            "lon": lon,
            "scale": self.hrrr.grid_res_m / 1000,
            "year": torch.tensor([t.year for t in solar]),
            "doy": torch.tensor([_fractional_day_of_year(t) for t in solar]),
            "hour": torch.tensor([_fractional_hour(t) for t in solar]),
        }
        sample["meta"]["lead_hour"] = torch.arange(len(times)).float() + first_lead
        mapped = self.mapper._map_sample(self.normalizer(sample), {"ts_window": (start, stop)})
        if mapped is None:
            raise ValueError("Tile did not produce a complete conditioning window")
        return mapped

    def close(self):
        for child in self.children.values():
            if hasattr(child, "_dataset"):
                child._dataset.close()
