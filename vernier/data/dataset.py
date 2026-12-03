# Parts of this file are copied and modified from TorchGeo 0.8:
# https://github.com/torchgeo/torchgeo/blob/v0.8.0/torchgeo/datasets/geo.py
# TorchGeo's license, which applies to those parts:
#
# MIT License
#
# Copyright (c) TorchGeo Contributors.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The dataset children of the sample stream and the dataset that assembles them.

* :class:`ZarrDataset`          a gridded store read by a ``(x, y, t)`` query (the terrain raster)
* :class:`AEFZarrDataset`       a store of annual embeddings (a ``year`` axis instead of ``time``)
* :class:`ForecastZarrDataset`  an HRRR forecast store addressed by ``(init_time, lead_hour)``
* :class:`StationDataset`       the station observations of a materialized release
* :class:`MetaZarrDataset`      queries every child for one sample and applies the transform pipeline
"""

import abc
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import shapely
import torch
from geopandas import GeoDataFrame
from pyproj import CRS
from torch import Tensor
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

from .derived import DERIVED_VARS, is_derived
from .grid_lattice import GridRegistrationError, check_on_lattice
from .utils import (
    GeoSlice,
    Path,
    array_to_tensor,
    lazy_import,
)


def _hrrr_lcc_proj():
    """The cartopy CRS of the HRRR Lambert conformal grid defined in hrrr_grid.yaml."""
    import cartopy.crs as ccrs
    import yaml

    with open(Path(__file__).with_name("hrrr_grid.yaml")) as f:
        doc = yaml.safe_load(f)
    p = doc["crs"]["parameters"]
    r = doc["crs"]["earth_radius_m"]
    return ccrs.LambertConformal(
        central_longitude=p["lon_origin_deg"],
        central_latitude=p["lat_origin_deg"],
        standard_parallels=(p["lat_1_deg"], p["lat_2_deg"]),
        globe=ccrs.Globe(ellipse=None, semimajor_axis=r, semiminor_axis=r),
    )


DEFAULT_LCC_CRS = _hrrr_lcc_proj()


def convert_to_local_solar_time(time: datetime | pd.Timestamp, centroid: Tensor | Sequence[float]) -> datetime:
    """Convert a UTC timestamp to local mean solar time at a lon/lat centroid.

    This is longitude-based, not civil timezone-based: east-positive longitude
    shifts UTC by 4 minutes per degree. It intentionally ignores political time
    zones and DST so nearby crops have smoothly varying solar metadata.
    """
    lon = float(centroid[0])
    timestamp = pd.Timestamp(time).to_pydatetime()
    if timestamp.tzinfo is None:
        utc_time = timestamp.replace(tzinfo=UTC)
    else:
        utc_time = timestamp.astimezone(UTC)
    return (utc_time + timedelta(minutes=4.0 * lon)).replace(tzinfo=None)


def _fractional_hour(time: datetime) -> float:
    return time.hour + time.minute / 60.0 + time.second / 3600.0 + time.microsecond / 3_600_000_000.0


def _fractional_day_of_year(time: datetime) -> float:
    return time.timetuple().tm_yday + _fractional_hour(time) / 24.0


class TransientReadError(RuntimeError):
    """A storage read failed (``OSError``: I/O error, timeout, missing file) — NOT an out-of-coverage
    query. The sample loader retries the same query (sample identity unchanged) instead of skipping."""


class GeoDataset(Dataset[dict[str, Any]], abc.ABC):
    """Abstract base class of the dataset children: a dataset indexed by a spatiotemporal slice.

    Subclasses must implement ``__getitem__(query)`` returning a sample for a
    given spatiotemporal slice, and populate ``self.index`` with a
    :class:`~geopandas.GeoDataFrame` describing the dataset's spatial extent
    and temporal coverage (one row per source, with an
    :class:`~pandas.IntervalIndex` of (tmin, tmax) intervals as its index).
    """

    index: GeoDataFrame
    _res = (0.0, 0.0)
    #: Enforced grid resolution in metres. Lives on the base so every dataset
    #: carries a uniform ``grid_res_m`` (read by resolution-matching transforms);
    #: concrete subclasses populate it from their config. ``None`` = unset.
    grid_res_m: float | None = None

    def _disambiguate_slice(self, query: GeoSlice) -> tuple[slice, slice, slice]:
        """Disambiguate a partial spatiotemporal slice.

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates to index.

        Returns:
            A fully resolved spatiotemporal slice.
        """
        out = list(self.bounds)

        if isinstance(query, slice):
            query = (query,)

        # For each slice (x, y, t)...
        for i in range(len(query)):
            # For each component (start, stop, step)...
            if query[i].start is not None:
                out[i] = slice(query[i].start, out[i].stop, out[i].step)
            if query[i].stop is not None:
                out[i] = slice(out[i].start, query[i].stop, out[i].step)
            if query[i].step is not None:
                out[i] = slice(out[i].start, out[i].stop, query[i].step)

        geoslice = tuple(out)
        assert len(geoslice) == 3
        return geoslice

    @abc.abstractmethod
    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        """Retrieve input, target, and/or metadata indexed by spatiotemporal slice.

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates to index.

        Returns:
            Sample of input, target, and/or metadata at that index.

        Raises:
            IndexError: If *query* is not found in the index.
        """

    def __len__(self) -> int:
        """Return the number of files in the dataset.

        Returns:
            length of the dataset
        """
        return len(self.index)

    @property
    def bounds(self) -> tuple[slice, slice, slice]:
        """Bounds of the index.

        Returns:
            Bounding x, y, and t slices.
        """
        xmin, ymin, xmax, ymax = self.index.total_bounds
        xres, yres = self.res
        tmin = self.index.index.left.min()
        tmax = self.index.index.right.max()
        tres = 1
        return slice(xmin, xmax, xres), slice(ymin, ymax, yres), slice(tmin, tmax, tres)

    @property
    def crs(self) -> CRS:
        """:term:`coordinate reference system (CRS)` of the dataset.

        Returns:
            The :term:`coordinate reference system (CRS)`.
        """
        _crs: CRS = self.index.crs
        return _crs

    @property
    def res(self) -> tuple[float, float]:
        """Resolution of the dataset in units of CRS.

        Returns:
            The resolution of the dataset.
        """
        return self._res


class ZarrDataset(GeoDataset):
    """Dataset for single consolidated zarr files with spatiotemporal data.

    Optimized for zarr files that are contiguous in space and time. Uses a single-row
    index for compatibility with GeoDataset operations while leveraging xarray's
    efficient chunk-based access patterns.
    """

    def __init__(
        self,
        path: Path | str,
        crs: CRS | Any | None = None,
        res: float | tuple[float, float] | None = None,
        grid_res_m: float | None = None,
        data_vars: dict[str, Sequence[str]] | Sequence[str] | None = None,
        x_dim: str = "lon",
        y_dim: str = "lat",
        transforms: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        output_meta: bool = True,
        chunks: str | dict | None = None,
        name: str | None = None,
        mask_and_scale: bool = True,
        normalize: bool = False,
        stats_path: str | None = None,
        target: bool = False,
        stream: str | None = None,
        normalize_vars: Sequence[str] | None = None,
        rotate_wind: bool = False,
        wind_frame: str | None = None,
        coord_offset_m: Sequence[float] | None = None,
        lattice_tol_m: float = 1.0,
    ) -> None:
        """Initialize a new ZarrDataset instance.

        Args:
            path: path to the consolidated zarr file
            crs: :term:`coordinate reference system (CRS)` to use.
                Can be a pyproj.CRS object or a cartopy CRS object.
                If None, will attempt to read from zarr metadata.
            res: resolution of the dataset in units of CRS
                (defaults to the resolution computed from coordinates)
            grid_res_m: enforced grid resolution in metres — a uniform field
                stored on every dataset (see ``GeoDataset.grid_res_m``), read by
                resolution-matching transforms. Informational here (does not
                override the coordinate-derived spatial ``res``).
            data_vars: variables to load, in one of three forms:
                - ``dict[str, list[str]]``: keyed groups of variable names.
                  Each key becomes a separate tensor in the output dict.
                  E.g. ``{'x': ['CO2CL', 'CO2SC'], 'cond': ['U10M', 'V10M']}``.
                - ``list[str]``: variable names placed under a single ``'x'`` key.
                - ``None``: all variables in the file, placed under ``'x'``.
            x_dim: name of the x spatial dimension (e.g., 'lon', 'longitude', 'x')
            y_dim: name of the y spatial dimension (e.g., 'lat', 'latitude', 'y')
            transforms: a function/transform that takes an input sample
                and returns a transformed version
            output_meta: if True, include 'meta' key in __getitem__ output
                (set to False for secondary datasets in MetaZarrDataset)
            chunks: forwarded to ``xarray.open_dataset(... chunks=...)``.
                Default ``None``: read without Dask, as every config of this repository does.
                ``"auto"`` (Dask auto-sized chunks) and ``{}`` (the file's native zarr chunks,
                required for stores that contain an object-dtype variable like a rioxarray
                ``spatial_ref`` scalar) need the ``dask`` package, which is not a dependency.
            mask_and_scale: forwarded to ``xarray.open_dataset`` (CF ``_FillValue`` / scale decoding).
            name: the stats table this child is normalized with, and its label in messages.
            normalize: z-score this child's output keys (applied by ``MetaNormalize``).
            stats_path: the stats file of ``name`` (None = the bundled default).
            target: this child's grid is the model's target / output grid.
            stream: the model input this child feeds (see ``fm_loader.stream_registry``).
            normalize_vars: restrict the z-score to these variables.
            rotate_wind: rotate the store's GRID-relative wind pairs (``u10``/``v10``,
                ``u80``/``v80``) to EARTH-relative at the read.
                Set by ``fm_loader.build_dataset`` under ``hrrr_wind_frame: earth`` for
                stores whose ``grib_grid_attrs`` declare ``GRIB_uvRelativeToGrid == 1``;
                default off (the store's own frame passes through).
            wind_frame: the frame this child's winds are ALREADY in when its store does
                not say (``earth`` for an earth-relative source). Read only by the
                loader's frame check; never rotates anything itself.
            coord_offset_m: ``[dx, dy]`` metres ADDED to the store's x/y labels at open time,
                for a store whose labels are known not to be its pixel centres (e.g. a store
                labelled at cell EDGES: ``[50, 50]``). Absent / None = 0.
            lattice_tol_m: under ``grid_registration: lattice``, the largest offset (m) of this
                child's (corrected) pixel centres from the fine lattice the loader accepts
                (:func:`vernier.data.grid_lattice.check_on_lattice`). Default 1 m.

        Raises:
            FileNotFoundError: If zarr file is not found.
            ValueError: If CRS cannot be determined from file or user input.
            DependencyNotFoundError: If rioxarray is not installed.
        """
        self.output_meta = output_meta
        self.grid_res_m = float(grid_res_m) if grid_res_m is not None else None
        lazy_import("rioxarray")
        xr = lazy_import("xarray")
        self.x_dim, self.y_dim = x_dim, y_dim

        self.path = path
        if y_dim.startswith("-"):
            # remove the '-' from the y_dim
            self.y_dim = self.y_dim[1:]
            flip_y = True
        else:
            flip_y = False
        if x_dim.startswith("-"):
            # remove the '-' from the x_dim
            self.x_dim = x_dim[1:]
            flip_x = True
        else:
            flip_x = False

        self.transforms = transforms

        if os.fspath(path).endswith(".zarr"):
            # `consolidated=None` tries the fast consolidated path first and
            # falls back to scanning individual .zarray/.zattrs files
            # if `.zmetadata` is missing or stale.
            try:
                self._dataset = xr.open_dataset(
                    path,
                    engine="zarr",
                    consolidated=None,
                    chunks=chunks,
                    decode_times=True,
                    decode_coords="all",
                    mask_and_scale=mask_and_scale,
                )
            except Exception as e:
                raise FileNotFoundError(f"Could not open zarr file at {path}: {e}")

            # Override the 1-D dim coords with their *unmasked* values. xarray's
            # default CF `mask_and_scale` decoding turns any cell whose value
            # equals the array's `_FillValue` into NaN — and zarr defaults
            # `fill_value=0.0` for float coord arrays. When a coord grid lands
            # on the LCC origin (a 100 m grid can hit x=0 exactly),
            # that single NaN destroys monotonicity and breaks every
            # `.sel(x=slice(...))` call downstream.
            #
            # We do a second xarray open with `decode_cf=False` (cheapest way to
            # get raw coord bytes) and assign just x and y back. Variable-level
            # masking on data variables stays intact via the first open.
            _raw = xr.open_dataset(
                path,
                engine="zarr",
                consolidated=None,
                chunks=None,
                decode_cf=False,
                mask_and_scale=False,
            )
            # coord_offset_m: correct labels known not to be the pixel centres (before any flip,
            # so the offset is in the store's own LCC metres).
            off_x, off_y = (float(v) for v in (coord_offset_m or (0.0, 0.0)))
            self.coord_offset_m = (off_x, off_y)
            try:
                if (off_x or off_y) and str(self._dataset.attrs.get("grid", "")).startswith("fine 100 m lattice"):
                    # a store built straight onto the fine lattice has centre labels; an offset would move it
                    # off the lattice
                    raise ValueError(
                        f"{path}: the store says its labels are fine-lattice centres ({self._dataset.attrs['grid']!r}) "
                        f"but the child sets coord_offset_m={list(self.coord_offset_m)}; use [0, 0] for this store"
                    )
                self._dataset = self._dataset.assign_coords(
                    {
                        self.x_dim: _raw[self.x_dim].values.astype(np.float64) + off_x
                        if off_x
                        else _raw[self.x_dim].values,
                        self.y_dim: _raw[self.y_dim].values.astype(np.float64) + off_y
                        if off_y
                        else _raw[self.y_dim].values,
                    }
                )
            finally:
                _raw.close()
        else:
            raise ValueError(f"Invalid path: {path} is not a zarr file or directory")

        # Set spatial dimensions
        self._dataset = self._dataset.rio.set_spatial_dims(x_dim=self.x_dim, y_dim=self.y_dim)

        if flip_y:
            self._dataset = self._dataset.assign_coords(y=-self._dataset.y)
        if flip_x:
            self._dataset = self._dataset.assign_coords(x=-self._dataset.x)

        # Handle CRS - try from file first, then user input
        file_crs = None
        try:
            file_crs = self._dataset.rio.crs
        except Exception:
            pass

        if crs is not None:
            # User provided CRS - convert if needed
            crs = self._convert_crs(crs)
        elif file_crs is not None:
            crs = file_crs
        else:
            crs = DEFAULT_LCC_CRS
            print(f"Using default LCC CRS: {DEFAULT_LCC_CRS}")

        # Write CRS to dataset if not present
        if file_crs is None:
            self._dataset = self._dataset.rio.write_crs(crs)

        # Normalise data_vars into a dict[str, list[str]] form.
        if data_vars is None:
            self.data_vars = {"x": list(self._dataset.data_vars.keys())}
        elif isinstance(data_vars, Mapping):
            self.data_vars = {k: list(v) for k, v in data_vars.items()}
        else:
            self.data_vars = {"x": list(data_vars)}
        self._all_vars: list[str] = [v for group in self.data_vars.values() for v in group]

        self.name = name
        # `target: true` marks the stream whose grid is the model target/output
        # (used as the StreamRandomCrop reference). Exactly one stream sets it.
        self.target = bool(target)
        # Normalization is applied at the META level: `MetaNormalize` loops over
        # the MetaZarrDataset's sub-datasets flagged `normalize` and z-scores
        # their output keys with v2.Normalize (stats keyed by `name`). The child
        # only records the intent + stats source and emits RAW tensors.
        # `normalize_vars` optionally restricts that to a subset of the child's
        # variables (the rest pass through raw, e.g. terrain's unit normals).
        self.normalize = bool(normalize)
        self.normalize_vars = list(normalize_vars) if normalize_vars is not None else None
        self.stats_path = stats_path
        # `stream` names the model input this child's output key feeds — the
        # loader's output-key -> model-stream registry (fm_loader.stream_registry)
        # reads it. Pure routing metadata; the dataset itself never uses it.
        self.stream = stream
        # Wind frame. The (cos, sin) grids are built LAZILY on the
        # first read (and dropped by __getstate__), so a dataset pickled to DataLoader workers
        # ships no arrays and each worker builds its own once.
        self.rotate_wind = bool(rotate_wind)
        self.wind_frame = str(wind_frame).lower() if wind_frame else None
        self._wind_rot: tuple[Any, Any, list[tuple[str, str]]] | None = None
        # grid_registration=lattice: set by
        # fm_loader.configure_grid_registration on FINE children; every cut is then checked
        # against the fine lattice (check_on_lattice). None = the unchecked read.
        self.lattice: Any = None
        self.lattice_tol_m = float(lattice_tol_m)

        # Extract spatial bounds efficiently (first/last coordinate values)
        x_coord = self._dataset[self.x_dim]
        y_coord = self._dataset[self.y_dim]

        xmin = float(x_coord[0].item())
        xmax = float(x_coord[-1].item())
        ymin = float(y_coord[0].item())
        ymax = float(y_coord[-1].item())

        # Ensure proper ordering (min < max)
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymin > ymax:
            ymin, ymax = ymax, ymin

        # Extract temporal bounds efficiently
        if "time" in self._dataset.coords:
            tmin = pd.Timestamp(self._dataset.time[0].item())
            tmax = pd.Timestamp(self._dataset.time[-1].item())
        else:
            # No time dimension - use min/max timestamps
            tmin = pd.Timestamp.min
            tmax = pd.Timestamp.max

        # Compute resolution from coordinates
        if res is None:
            xres = float(abs(x_coord[1].item() - x_coord[0].item()))
            yres = float(abs(y_coord[1].item() - y_coord[0].item()))
            res = (xres, yres)

        if isinstance(res, int | float):
            res = (res, res)

        self._res = res
        # check if self._dataset has crs
        if self._dataset.rio.crs is not None:
            crs = self._dataset.rio.crs
        else:
            raise Warning(f"CRS not found in zarr file at {path} from {self.name}")

        # Create single-row GeoDataFrame for compatibility with GeoDataset interface
        geometry = shapely.box(xmin, ymin, xmax, ymax)
        data = {"filepath": [str(path)]}
        index = pd.IntervalIndex.from_tuples([(tmin, tmax)], closed="both", name="datetime")
        self.index = GeoDataFrame(data, index=index, geometry=[geometry], crs=crs)

        # Detect coordinate ordering for correct .sel() slicing
        self._x_ascending = float(x_coord[0]) < float(x_coord[-1])
        self._y_ascending = float(y_coord[0]) < float(y_coord[-1])

    def _centroid_from_query(self, query: GeoSlice) -> Tensor:
        """Compute query centroid in lon/lat (EPSG:4326) without extra dataset reads."""
        from pyproj import Transformer

        x, y, _ = self._disambiguate_slice(query)
        x_center = (x.start + x.stop) / 2
        y_center = (y.start + y.stop) / 2

        if self.crs == CRS.from_epsg(4326):
            lon, lat = x_center, y_center
        else:
            transformer = Transformer.from_crs(self.crs, CRS.from_epsg(4326), always_xy=True)
            lon, lat = transformer.transform(x_center, y_center)

        return torch.tensor([lon, lat], dtype=torch.float32)

    def _convert_crs(self, crs_input: Any) -> CRS:
        """Convert various CRS inputs (pyproj, cartopy) to pyproj.CRS.

        Args:
            crs_input: CRS input - can be pyproj.CRS or cartopy CRS

        Returns:
            pyproj.CRS object

        Raises:
            ValueError: If CRS input cannot be converted
        """
        # If already a pyproj CRS, return as-is
        if isinstance(crs_input, CRS):
            return crs_input

        # Try to handle cartopy CRS objects
        # Cartopy CRS objects have proj4_init or to_wkt() methods
        if hasattr(crs_input, "proj4_init"):
            try:
                proj4_str = crs_input.proj4_init
                return CRS.from_proj4(proj4_str)
            except Exception as e:
                warnings.warn(
                    f"{self.name}: Failed to convert cartopy CRS using proj4_init: {e}. Trying to_wkt()...",
                    UserWarning,
                )

        if hasattr(crs_input, "to_wkt"):
            try:
                wkt_str = crs_input.to_wkt()
                return CRS.from_wkt(wkt_str)
            except Exception as e:
                raise ValueError(
                    f"{self.name}: Failed to convert CRS input to pyproj.CRS: {e}. Please provide a pyproj.CRS object directly."
                )

        # Try to construct CRS from string representation
        try:  # e.g. if crs_input is a string like "EPSG:4326"
            return CRS.from_user_input(crs_input)
        except Exception as e:
            raise ValueError(f"{self.name}: Could not convert CRS input of type {type(crs_input)} to pyproj.CRS: {e}")

    def _orient_sel(self, x_slice: slice, y_slice: slice) -> dict[str, slice]:
        """Build a sel() dictionary with slices oriented to match coordinate ordering.

        xarray's .sel() requires slice(lo, hi) for ascending coordinates and
        slice(hi, lo)

        Args:
            x_slice: slice for x dimension (start, stop)
            y_slice: slice for y dimension (start, stop)

        Returns:
            Dictionary mapping dimension names to correctly oriented slices.
        """
        x_lo, x_hi = min(x_slice.start, x_slice.stop), max(x_slice.start, x_slice.stop)
        y_lo, y_hi = min(y_slice.start, y_slice.stop), max(y_slice.start, y_slice.stop)

        if self._x_ascending:
            x_sel = slice(x_lo, x_hi)
        else:
            x_sel = slice(x_hi, x_lo)

        if self._y_ascending:
            y_sel = slice(y_lo, y_hi)
        else:
            y_sel = slice(y_hi, y_lo)

        return {self.x_dim: x_sel, self.y_dim: y_sel}

    def _fetch_geo(self, subset, x: slice, y: slice) -> Tensor:
        """``[x_first, y_first, dx, dy]`` (float64): the centre of the first cell of this fetch
        (column 0; row 0 = south after ``_normalize_y_orientation``) RELATIVE to the query
        centroid, and the cell spacings. Lets the crop register a coarse fetch against the
        target crop exactly (``StreamRandomCrop(register_keys=...)``)."""
        xs = np.asarray(subset[self.x_dim].values, dtype=np.float64)
        ys = np.asarray(subset[self.y_dim].values, dtype=np.float64)
        if xs.size < 2 or ys.size < 2:
            raise ValueError(f"{self.name}: emit_geo needs >= 2 cells per axis, got {ys.size}x{xs.size}")
        if not self._x_ascending:
            raise ValueError(f"{self.name}: emit_geo supports ascending x coordinates only")
        cx, cy = (float(x.start) + float(x.stop)) / 2.0, (float(y.start) + float(y.stop)) / 2.0
        return torch.tensor(
            [float(xs.min()) - cx, float(ys.min()) - cy, abs(float(xs[1] - xs[0])), abs(float(ys[1] - ys[0]))],
            dtype=torch.float64,
        )

    def _normalize_y_orientation(self, data: Tensor) -> Tensor:
        """Flip data along y-axis if coordinates are descending,
        so output is always south-to-north (row 0 = southernmost)."""
        if not self._y_ascending:
            return torch.flip(data, dims=[-2])
        return data

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_wind_rot"] = None  # rebuilt lazily per process
        return state

    def _wind_rotation(self) -> tuple[Any, Any, list[tuple[str, str]]]:
        """``(cos a, sin a, pairs)``: the full-grid rotation as ``(y, x)`` DataArrays carrying the
        store's index coords, and the wind pairs this child's reads must rotate AT THE READ. Pairs
        whose earth-relative copies the store already carries (:meth:`_stored_earth_pairs`) are
        served from those copies instead and are not in ``pairs``. Built once per process from the
        store's ``grib_grid_attrs`` + 2-D ``longitude``; raises (outside the read's IndexError net)
        when the store cannot be rotated."""
        if self._wind_rot is None:
            from .wind_frame import pairs_to_rotate, store_rotation

            deps = {k: dv.deps for k, dv in DERIVED_VARS.items()}
            stored = set(self._stored_earth_pairs())
            pairs = [p for p in pairs_to_rotate(self._all_vars, deps) if p not in stored]
            for pair in pairs:
                missing = [c for c in pair if c not in self._dataset.data_vars]
                if missing:
                    raise ValueError(
                        f"{self.name}: rotate_wind needs both members of {pair} but the store lacks {missing}"
                    )
            cos_a, sin_a = store_rotation(self._dataset, self.x_dim, self.y_dim) if pairs else (None, None)
            self._wind_rot = (cos_a, sin_a, pairs)
        return self._wind_rot

    def _earth_copies_certified(self) -> bool:
        """Is the store's stored earth pass certified for its full leading axis? Decided ONCE, on the first call
        (``configure_wind_frame``, main process, full store) and cached, so a per-init view swapped in during a
        read can never flip it (that would leave a pair neither served nor rotated)."""
        cached = getattr(self, "_earth_cert", None)
        if cached is None:
            from .wind_frame import earth_copies_certified

            u = self._dataset["u10"] if "u10" in self._dataset.data_vars else None
            n_leading = int(u.shape[0]) if u is not None and u.ndim >= 3 else None
            cached = earth_copies_certified(self._dataset.attrs, n_leading)
            self._earth_cert = cached
        return bool(cached)

    def _stored_earth_pairs(self) -> list[tuple[str, str]]:
        """Wind pairs this child reads whose EARTH-relative copies the store carries as
        ``<u>_earth`` / ``<v>_earth`` tagged ``wind_frame: earth``. Under
        ``rotate_wind`` those copies are served under the grid names, so a store is never rotated
        twice and the precomputed rotation is the one every reader gets."""
        from .wind_frame import pairs_to_rotate

        deps = {k: dv.deps for k, dv in DERIVED_VARS.items()}
        # Only a store whose earth pass is certified complete (earth_done_fraction == 1) serves its
        # stored copies: unwritten earth chunks read as NaN, and a partly built store would hand the
        # model calm planes. Otherwise rotate the grid winds at the read, which gives the values the
        # stored copies would hold.
        certified = self._earth_copies_certified()
        out = []
        for pu, pv in pairs_to_rotate(self._all_vars, deps):
            names = (f"{pu}_earth", f"{pv}_earth")
            if all(n in self._dataset.data_vars for n in names) and not certified:
                if not getattr(self, "_warned_uncertified_earth", False):
                    warnings.warn(
                        f"{self.name}: {names} exist but the store's earth pass is not certified complete for its "
                        f"current axis (earth_done_fraction={self._dataset.attrs.get('earth_done_fraction')}, "
                        f"earth_certified_n_leading={self._dataset.attrs.get('earth_certified_n_leading')}, "
                        f"earth_stale={self._dataset.attrs.get('earth_stale')}); "
                        "rotating the grid winds at the read instead",
                        stacklevel=2,
                    )
                    self._warned_uncertified_earth = True
                continue
            if all(n in self._dataset.data_vars for n in names):
                frames = [str(self._dataset[n].attrs.get("wind_frame", "")).lower() for n in names]
                if frames != ["earth", "earth"]:
                    raise ValueError(
                        f"{self.name}: {names} exist but are not tagged wind_frame=earth ({frames}); "
                        "refusing to guess their frame"
                    )
                out.append((pu, pv))
        return out

    def _rotate_subset(self, subset, sel_dict: dict[str, slice]):
        """Earth-relative wind pairs in place of the store's grid-relative ones, for an already-sliced
        ``subset``, so every downstream read (raw and derived) sees earth winds. Pairs the store
        carries as ``*_earth`` are taken from those (no arithmetic); the rest are rotated here, with
        angle grids taking the SAME spatial ``.sel`` as the data."""
        out = {}
        for pu, pv in self._stored_earth_pairs():
            out[pu] = subset[f"{pu}_earth"].astype(subset[pu].dtype)
            out[pv] = subset[f"{pv}_earth"].astype(subset[pv].dtype)
        cos_a, sin_a, pairs = self._wind_rotation()
        if pairs:
            c, s = cos_a.sel(sel_dict), sin_a.sel(sel_dict)
            for dim in (self.x_dim, self.y_dim):
                if not np.array_equal(c[dim].values, subset[dim].values):
                    raise ValueError(f"{self.name}: wind-rotation grid does not align with the read on `{dim}`")
            from .wind_frame import rotate_grid_to_earth

            for pu, pv in pairs:
                ue, ve = rotate_grid_to_earth(subset[pu], subset[pv], c, s)
                # xarray orders a product's dims by its first operand: restore the variable's own
                out[pu] = ue.transpose(*subset[pu].dims).astype(subset[pu].dtype)
                out[pv] = ve.transpose(*subset[pv].dims).astype(subset[pv].dtype)
        return subset.assign(out) if out else subset

    @staticmethod
    def _read_var_array(subset, v):
        """Values for variable ``v`` from an already-sliced ``subset``. A derived var
        (:mod:`vernier.data.derived`) is computed on the fly from its raw dependencies
        (e.g. ``wind_speed``/``wind_direction`` from ``u10``/``v10``) — ignoring any
        persisted array of the same name — so the output has the same ``(T,H,W)`` /
        ``(H,W)`` shape as a raw var. A raw var is read directly."""
        if is_derived(v):
            dv = DERIVED_VARS[v]
            return dv.fn(*[subset[d].values for d in dv.deps])
        return subset[v].values

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        """Retrieve input, target, and/or metadata indexed by spatiotemporal slice.

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates to index.

        Returns:
            Sample of input, target, and/or metadata at that index.

        Raises:
            IndexError: If *query* is not found in the dataset bounds.
        """

        x, y, t = self._disambiguate_slice(query)

        # Check if query intersects dataset bounds
        query_box = shapely.box(x.start, y.start, x.stop, y.stop)
        dataset_box = self.index.geometry.iloc[0]

        if not query_box.intersects(dataset_box):
            raise IndexError(f"{self.name}: query: {query} not found in dataset bounds: {self.bounds}")

        # Check temporal overlap. Closed on both ends like the inclusive time slice below: a single-instant query
        # is (a, a] when right-closed, which pandas >= 3.1 treats as overlapping nothing
        query_interval = pd.Interval(t.start, t.stop, closed="both")
        dataset_interval = self.index.index[0]

        if not query_interval.overlaps(dataset_interval):
            raise IndexError(
                f"{self.name}: query time range: {query_interval} does not overlap with dataset time range: {dataset_interval}"
            )
        if self.rotate_wind:
            self._wind_rotation()  # a store that cannot be rotated is a config error, not a coverage miss

        # Use xarray to efficiently slice the dataset
        # This leverages zarr's chunk structure automatically
        try:
            # Slice spatially using .sel() with slices oriented to match coordinate ordering
            sel_dict = self._orient_sel(slice(x.start, x.stop), slice(y.start, y.stop))
            subset = self._dataset.sel(sel_dict)
            if self.lattice is not None:
                # the cut must be exactly the target raster's pixels (raises GridRegistrationError
                # on off-lattice labels; IndexError when the store does not cover the bbox)
                check_on_lattice(
                    subset[self.x_dim].values,
                    subset[self.y_dim].values,
                    x,
                    y,
                    self.lattice,
                    tol_m=self.lattice_tol_m,
                    name=self.name or str(self.path),
                )

            # Slice temporally if time dimension exists
            if "time" in subset.coords:
                subset = subset.sel(time=slice(t.start, t.stop))

            # hrrr_wind_frame=earth: grid-relative wind pairs -> earth-relative BEFORE any
            # variable (raw or derived, e.g. wind_direction) is read.
            if self.rotate_wind:
                subset = self._rotate_subset(subset, sel_dict)

            # No resampling or reprojection: the store is read on its own grid.
            has_time = "time" in subset.coords
            grouped_tensors: dict[str, Tensor] = {}
            for key, var_names in self.data_vars.items():
                tensors = [array_to_tensor(self._read_var_array(subset, v)) for v in var_names]
                stacked = torch.stack(tensors)  # (V, H, W) static or (V, T, H, W) temporal

                if not has_time:
                    # STATIC store -> (C, 1, H, W): fold every leading axis into the channel
                    # dim, then insert the synthetic T=1 frame. The leading axes are the
                    # variable dim PLUS whatever extra dims the variables themselves carry
                    # (the embedding child is one variable over a 64-long `band` axis), and
                    # downstream `fit_shape` reads dim -3 as T — so anything left un-folded
                    # there would be cropped to a single frame, silently dropping channels.
                    stacked = stacked.reshape(-1, *stacked.shape[-2:]).unsqueeze(1)
                grouped_tensors[key] = self._normalize_y_orientation(stacked)

            geo = self._fetch_geo(subset, x, y) if getattr(self, "emit_geo", False) else None
        except GridRegistrationError:
            raise  # a store / config error, never a coverage skip
        except OSError as e:
            # A storage failure (I/O error, timeout, missing chunk file) is NOT a coverage miss: as an
            # IndexError it would make the loader silently drop the sample. The loader retries the
            # SAME query and raises if it keeps failing.
            raise TransientReadError(f"{self.name}: read failed for query {query}: {e}") from e
        except Exception as e:
            raise IndexError(f"{self.name}: Failed to slice zarr dataset with query {query}: {e}")

        sample: dict[str, Any] = dict(grouped_tensors)
        if geo is not None:  # hrrr_registered: the crop places this fetch from its true cell centres
            for key in grouped_tensors:
                sample[f"{key}__geo"] = geo

        if self.output_meta:
            centroid = self._centroid_from_query(query)

            if "time" in subset.coords:
                time_values = subset.time.values
                times = [convert_to_local_solar_time(pd.Timestamp(ts), centroid) for ts in time_values]
                year = torch.tensor([ts.year for ts in times], dtype=torch.int32)
                doy = torch.tensor([_fractional_day_of_year(ts) for ts in times], dtype=torch.float32)
                hour = torch.tensor([_fractional_hour(ts) for ts in times], dtype=torch.float32)
            else:
                year = torch.empty(0, dtype=torch.int32)
                doy = torch.empty(0, dtype=torch.float32)
                hour = torch.empty(0, dtype=torch.float32)

            img_scale_km = torch.tensor(self.res[0] / 1000.0, dtype=torch.float32)
            sample["meta"] = {
                "scale": img_scale_km,
                "lon": centroid[0],
                "lat": centroid[1],
                "year": year,
                "doy": doy,
                "hour": hour,
            }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def __del__(self):
        """Close the dataset when the object is destroyed."""
        if hasattr(self, "_dataset"):
            try:
                self._dataset.close()
            except Exception:
                pass


class AEFZarrDataset(ZarrDataset):
    """ZarrDataset for embedding stores that carry a ``year`` axis instead of
    ``time`` (OlmoEarth, AlphaEarth). The embeddings are annual composites — one map per
    calendar year — so to compose with HRRR's hourly ``time`` the year is picked
    per-query from the query's ``t_slice.start``.

    ``month_threshold`` (1-12) controls the previous-year roll: queries whose
    start month is ``<= month_threshold`` use the *previous* year's embedding
    (because the current year's growing season hasn't finished yet); queries
    later in the year use the current year's. The result is clipped to the
    range of years actually present in the dataset (typically 2017-onwards).

    Examples with ``month_threshold=8``::

        query 2024-07-15  ->  uses 2023 embedding   (month 7 <= 8)
        query 2024-09-15  ->  uses 2024 embedding   (month 9 > 8)
        query 2017-01-05  ->  uses 2016 -> clipped to 2017 (min available)
    """

    def __init__(
        self,
        path,
        *,
        month_threshold: int = 8,
        fixed_year: int | None = None,
        l2_normalize: bool = False,
        **kwargs,
    ):
        # The embeddings may be stored int8-quantized or float32. The dequant is
        # nonlinear (signed-square; see `_dequantize`), which CF scale_factor/
        # add_offset can't express — so open WITHOUT mask_and_scale to keep an
        # int8 store as raw int8. A float32 store is read unchanged and passed
        # through untouched. Callers may still override via mask_and_scale=...
        kwargs.setdefault("mask_and_scale", False)
        super().__init__(path, **kwargs)
        mt = int(month_threshold)
        if not 1 <= mt <= 12:
            raise ValueError(f"AEFZarrDataset: month_threshold must be in [1, 12], got {month_threshold}")
        self.month_threshold = mt
        if "year" not in self._dataset.coords:
            raise ValueError(
                f"AEFZarrDataset: zarr at {path} has no `year` coordinate; "
                "use ZarrDataset directly for stores with a `time` axis."
            )
        self._available_years: list[int] = sorted(int(y) for y in self._dataset.year.values)
        # fixed_year: every query reads this one year's embedding instead of the month_threshold rule.
        self.fixed_year = None if fixed_year is None else int(fixed_year)
        # l2_normalize: re-normalize every dequantized pixel vector to unit L2 norm across bands
        # (all-nodata pixels stay 0), for a store whose pixel vectors are not unit-norm already.
        self.l2_normalize = bool(l2_normalize)
        if self.fixed_year is not None and self.fixed_year not in self._available_years:
            raise ValueError(
                f"AEFZarrDataset: fixed_year={self.fixed_year} is not in the store (have {self._available_years})"
            )

    # int8 NoData sentinel — these cells dequantize to 0 (not the ≈-1.008
    # the signed-square would give for -128).
    INT8_NODATA = -128

    @staticmethod
    def _dequantize(t: Tensor) -> Tensor:
        """Dequantize an int8 embedding tensor to physical floats (signed-square; see
        https://source.coop/tge-labs/aef): ``((v / 127.5) ** 2) * sign(v)``,
        range ≈ [-1, 1]. Missing data is set to **0** — the hardcoded int8 NoData
        sentinel ``-128`` for int8 stores, or any non-finite value for float
        stores (which otherwise pass through unscaled)."""
        if t.dtype == torch.int8:
            # Band by band, in place: a Searchlight domain read (64 bands x 15008^2) is 58 GB in
            # float32, and a whole-tensor expression would hold ~5 such temporaries.
            out = torch.empty(t.shape, dtype=torch.float32)
            for o, v in zip(out, t):
                o.copy_(v).div_(127.5)
                o.mul_(o.abs())  # (v / 127.5) ** 2 * sign(v)
                o[v == AEFZarrDataset.INT8_NODATA] = 0.0
            return out
        out = t.to(torch.float32)
        return torch.nan_to_num(out, nan=-1.0, posinf=1.0, neginf=-1.0)

    @staticmethod
    def _l2_normalize(v: Tensor) -> Tensor:
        """Unit L2 norm per pixel across the band axis (dim 0); zero norm -> divide by 1e-9, so an
        all-zero / nodata pixel stays 0."""
        norm = v.pow(2).sum(dim=0, keepdim=True).sqrt()
        return v / torch.where(norm > 0, norm, torch.full_like(norm, 1e-9))

    def _target_year(self, query: GeoSlice) -> int:
        """Pick the embedding year for `query.t_slice.start` using
        `month_threshold`, clamped to the dataset's available years (or `fixed_year` when set)."""
        if self.fixed_year is not None:
            return self.fixed_year
        _, _, t = self._disambiguate_slice(query)
        ts = pd.Timestamp(t.start)
        target = ts.year - 1 if ts.month <= self.month_threshold else ts.year
        return max(self._available_years[0], min(self._available_years[-1], target))

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        # Temporarily swap in a year-sliced view so ZarrDataset.__getitem__
        # sees a (band, y, x) dataset — restored in `finally` so subsequent
        # queries can pick a different year. Safe under MetaZarrDataset's
        # ThreadPoolExecutor since each child is queried by at most one task
        # per outer __getitem__ call.
        target_year = self._target_year(query)
        full = self._dataset
        try:
            self._dataset = full.sel(year=target_year).squeeze(drop=True)
            sample = super().__getitem__(query)
        finally:
            self._dataset = full
        # Dequantize int8 stores + zero missing data (-128 sentinel / non-finite).
        for key, val in sample.items():
            if key != "meta" and torch.is_tensor(val):
                deq = self._dequantize(val)
                sample[key] = self._l2_normalize(deq) if self.l2_normalize else deq
        return sample


class ForecastZarrDataset(ZarrDataset):
    """ZarrDataset for HRRR-forecast stores indexed by the ``(init_time, lead_hour)`` dimensions.

    ``valid_time`` is **derived** as ``init_time + lead_hour`` — the store's own
    ``valid_time`` field (if any) is never read, so addressing stays purely on the
    ``(init_time, lead_hour)`` axes by design.

    A query carries the per-sample ``(lead_hour, init_time)`` in its time-slice
    ``step`` (packed by :func:`vernier.data.utils._descent_to_geoslice` from a sampling
    trace). We ``.sel`` the init, derive the valid times and
    surface them as the ``time`` dim, and reuse :meth:`ZarrDataset.__getitem__` to
    slice the valid window + build hour/doy/solar meta on the valid times — then
    stamp ``meta['lead_hour']`` for the lead embedder. Mirrors :class:`AEFZarrDataset`
    (swap ``self._dataset`` to a sliced view, restore in ``finally``).

    As a per-sample child of a materialized release the class is constructed on the release's
    coordinate-only copy of the forecast store and its read is the stored record's
    (:func:`vernier.data.release.reader.as_record_child`): the fields are not read here."""

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        for c in ("init_time", "lead_hour"):
            if c not in self._dataset.coords:
                raise ValueError(
                    f"ForecastZarrDataset: zarr at {path} has no `{c}` coordinate; "
                    "use ZarrDataset for stores with a plain `time` axis."
                )

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        _, _, t = self._disambiguate_slice(query)
        payload = t.step
        if not (isinstance(payload, tuple) and len(payload) == 2 and payload[0] is not None):
            raise IndexError(
                f"{self.name}: ForecastZarrDataset needs (lead_hour, init_time) in the time-slice "
                f"step (set by _descent_to_geoslice from a sampling trace); got step={payload!r}"
            )
        lead0, init = payload
        return self._fetch_window(query, lead0, pd.Timestamp(init))

    def _fetch_window(self, query: GeoSlice, lead0: Any, init: pd.Timestamp) -> dict[str, Any]:
        """One ``(init, lead0)`` window: the store collapsed to that init with the derived valid
        times as ``time``, sliced by :meth:`ZarrDataset.__getitem__`, ``lead_hour`` stamped."""
        full = self._dataset
        try:
            # Collapse (init, lead) -> a (var, lead, y, x) view for this init, then
            # surface the DERIVED valid times (init + lead_hour) as the `time` dim so
            # ZarrDataset slices the valid window and builds meta on the valid times.
            v = full.sel(init_time=init)
            valid = pd.DatetimeIndex(init + pd.to_timedelta(v["lead_hour"].values, unit="h"))
            v = (
                v.assign_coords(time=("lead_hour", valid))
                .swap_dims({"lead_hour": "time"})
                .drop_vars(["lead_hour", "valid_time", "init_time"], errors="ignore")
            )
            self._dataset = v
            sample = super().__getitem__(query)
        finally:
            self._dataset = full
        if isinstance(sample.get("meta"), dict):
            # per-frame lead of the fetched window (lead0 + i, one per valid hour, like hour/doy);
            # the loader's _meta_scalar picks the START lead (default) or the reference frame's
            # (forecast_corrector.lead_hour=ref) and `lead_hour_frames` carries the whole array
            n = int(sample["meta"]["hour"].numel()) if torch.is_tensor(sample["meta"].get("hour")) else 1
            sample["meta"]["lead_hour"] = float(lead0) + torch.arange(max(n, 1), dtype=torch.float32)
            # the init as UTC hours since the epoch (exact in float32): with lead_hour it identifies the
            # (init, lead) window for consumers that address the forecast store themselves
            sample["meta"]["init_hour"] = torch.tensor(float(pd.Timestamp(init).value // 3_600_000_000_000))
        return sample


class MetaZarrDataset(GeoDataset):
    """Combines the dataset children into a single dataset.

    Each child's ``data_vars`` (or a StationDataset's ``dense_keys``) controls which keys it
    contributes to the output sample. The first entry in ``datasets`` is the *primary*: its time
    extent, CRS and resolution are the references, and it is the one child that emits ``meta``.

    Instantiated from the run config via recursive ``_target_`` instantiation::

        dataset:
          _target_: vernier.data.dataset.MetaZarrDataset
          datasets:
            hrrr:
              _target_: vernier.data.dataset.ForecastZarrDataset
              path: ...
              data_vars:
                lr: [t2m, td, u10, v10]
            terrain:
              _target_: vernier.data.dataset.ZarrDataset
              path: ...
              data_vars:
                terrain: [elevation, normal_e_earth, normal_n_earth, normal_up]

    The output dict then holds ``{'lr': ..., 'terrain': ..., 'meta': ...}``.
    """

    def __init__(
        self,
        datasets: dict[str, ZarrDataset],
        transforms: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        matroshka: dict[str, float] | None = None,
    ) -> None:
        """Initialize a new MetaZarrDataset instance.

        Args:
            datasets: ordered mapping of ``{output_key: ZarrDataset}``.
                The first key is the primary dataset.
            transforms: optional transform applied to the assembled output dict.
            matroshka: optional mapping of ``{dataset_key: multiplier}``.
                For each listed key, the spatial query is expanded by
                ``multiplier`` around its centroid before being passed to
                that dataset.  E.g. ``{'lowres': 3}`` passes a 3× larger
                spatial window to the ``'lowres'`` dataset while keeping
                the query centroid fixed.  Defaults to no expansion.

        Raises:
            ValueError: if ``datasets`` is empty or a matroshka key is not
                present in ``datasets``.
            RuntimeError: if datasets have no spatial intersection.
        """
        if not datasets:
            raise ValueError("datasets must contain at least one entry")

        if matroshka is not None:
            unknown = set(matroshka.keys()) - set(datasets.keys())
            if unknown:
                raise ValueError(f"matroshka keys {unknown} not found in datasets. Valid keys: {list(datasets.keys())}")
            self.matroshka: dict[str, float] = matroshka
        else:
            self.matroshka = {}

        self.datasets = datasets
        self.transforms = transforms
        # grid_registration=lattice: a `Lattice` set by
        # fm_loader.configure_grid_registration. Every query is snapped onto it (snap_query) before
        # it reaches a child, and matroshka expansions stay on it. None = the query passes through.
        self.lattice: Any = None

        keys = list(datasets.keys())
        self._primary_key = keys[0]
        primary = datasets[self._primary_key]

        # Primary always emits metadata; secondaries do not.
        primary.output_meta = True
        for key in keys[1:]:
            datasets[key].output_meta = False

        # Build a single-row index from the spatial intersection of all datasets
        # and the primary's temporal extent.
        print("    Building joint index...")
        self.index = self._build_joint_index()
        self._res = primary._res

        # Persistent worker pool — recreated lazily on first __getitem__ in
        # each (forked) DataLoader worker process so the threads from the
        # parent process aren't inherited (their stale handles would
        # deadlock the workers).
        self._pool: ThreadPoolExecutor | None = None
        self._pool_pid: int | None = None

    def _ensure_pool(self):
        # Detect process boundary: ThreadPoolExecutor.threads only exist in
        # the process that created them, so after fork the inherited pool
        # object points at threads that never run in the child. Compare PIDs
        # and rebuild on mismatch.
        if self._pool is None or self._pool_pid != os.getpid():
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=len(self.datasets), thread_name_prefix="meta-zarr")
            self._pool_pid = os.getpid()
        return self._pool

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pool"] = None  # threads can't pickle across the fork
        state["_pool_pid"] = None
        return state

    @property
    def _primary(self) -> ZarrDataset:
        return self.datasets[self._primary_key]

    def _build_joint_index(self) -> GeoDataFrame:
        """Spatial intersection of all datasets; temporal extent from primary."""
        items = list(self.datasets.values())
        shared_geom = items[0].index.geometry.iloc[0]
        for ds in items[1:]:
            shared_geom = shared_geom.intersection(ds.index.geometry.iloc[0])
        if shared_geom.is_empty:
            raise RuntimeError("Datasets have no spatial intersection")

        primary_interval = items[0].index.index[0]
        tmin = primary_interval.left
        tmax = primary_interval.right

        interval = pd.IntervalIndex.from_tuples([(tmin, tmax)], closed="both", name="datetime")
        return GeoDataFrame(
            data={"source": ["meta"]},
            index=interval,
            geometry=[shared_geom],
            crs=items[0].crs,
        )

    def _expand_query(self, query: GeoSlice, multiplier: float) -> GeoSlice:
        """Expand a spatial query by *multiplier*, keeping its centroid fixed.

        Args:
            query: original spatiotemporal query.
            multiplier: spatial expansion factor (e.g. 3 = 3× larger area).

        Returns:
            New query with the same centroid and temporal extent but whose
            spatial extent is scaled by *multiplier*. The temporal slice passes
            through UNCHANGED — including its ``step``, which may carry the packed
            ``(lead_hour, init_time)`` payload a :class:`ForecastZarrDataset`
            addresses by (the expansion is purely spatial).
        """
        x, y, t = self._disambiguate_slice(query)
        x_center = (x.start + x.stop) / 2
        y_center = (y.start + y.stop) / 2
        x_half = (x.stop - x.start) / 2 * multiplier
        y_half = (y.stop - y.start) / 2 * multiplier
        return (
            slice(x_center - x_half, x_center + x_half, x.step),
            slice(y_center - y_half, y_center + y_half, y.step),
            slice(t.start, t.stop, t.step),
        )

    def snap_query(self, query: GeoSlice) -> GeoSlice:
        """The query every child actually receives: snapped onto ``self.lattice`` (bbox edges on
        lattice edges) under ``grid_registration: lattice``, unchanged otherwise. Idempotent."""
        return query if self.lattice is None else self.lattice.snap_query(query)

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        """Retrieve a sample from every sub-dataset, keyed by configured names.

        Under ``grid_registration: lattice`` the query is first snapped onto the lattice
        (:meth:`snap_query`). Datasets listed in ``self.matroshka`` receive a spatially expanded
        query (centroid-preserving; lattice-aligned when snapping) before sampling.  All sub-datasets are
        sampled in parallel using a **persistent** worker pool (zarr chunk
        reads release the GIL; spawning a fresh pool per call would add ~1–10
        ms of overhead per query).

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates.

        Returns:
            Dict whose keys come from each sub-dataset's ``data_vars`` dict,
            plus ``'meta'`` from the primary dataset.
        """

        query = self.snap_query(query)
        expand = self._expand_query if self.lattice is None else self.lattice.expand_query

        def _sample(item):
            name, ds = item
            ds_query = expand(query, self.matroshka[name]) if name in self.matroshka else query
            return name, ds[ds_query]

        # Reuse one pool per (forked) worker (see _ensure_pool).
        pool = self._ensure_pool()
        samples: dict[str, dict[str, Any]] = dict(pool.map(_sample, self.datasets.items()))

        # Merge in original insertion order so primary 'meta' takes precedence.
        result: dict[str, Any] = {}
        for name, ds in self.datasets.items():
            sample = samples[name]
            for key, value in sample.items():
                if key != "meta":
                    result[key] = value
            if ds.output_meta and "meta" in sample:
                result["meta"] = sample["meta"]

        if self.transforms is not None:
            result = self.transforms(result)
        return result

    def __len__(self) -> int:
        return len(self.index)

    @property
    def crs(self) -> CRS:
        return self._primary.crs

    @property
    def res(self) -> tuple[float, float]:
        return self._primary.res


# The HRRR Lambert conformal grid every station / 100 m store is projected on (spherical earth, R = 6,371,229 m).
_STATION_LCC = "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"


class StationDataset(GeoDataset):
    """Station observations of a materialized release (vernier/data/release).

    A release stores, per sample, the station child's raw read: the dense ``(V, T, Y, X)`` value raster and its
    mask under ``dense_keys``, the per-sample station identities (``<name>_sid`` / ``<name>_yx``) and the read's
    metadata, with the quality filters already applied. ``__getitem__`` returns the read of the record the release
    reader has loaded into ``records`` (:class:`vernier.data.release.reader.RecordContext`); the query is the
    record's own. No station catalogue, quality bitmaps or hourly files are opened.

    The constructor keeps the configuration the downstream stages read from the child: the variable list, the
    dense keys, the normalization intent and stats source, the model stream, the target flag.
    """

    def __init__(
        self,
        variables: list[str],
        *,
        records: Any,
        record_key: str,
        mode: Literal["dense"] = "dense",
        grid_res_m: float = 100.0,
        quality_filters: dict[str, int] | None = None,
        dense_keys: tuple[str, ...] = ("data", "mask"),
        name: str = "stations",
        normalize: bool = False,
        stats_path: str | None = None,
        target: bool = False,
        stream: str | None = None,
        normalize_vars: list[str] | None = None,
    ) -> None:
        if mode != "dense":
            raise ValueError(f"StationDataset.mode must be 'dense' (the stored reads are dense rasters), got {mode!r}")
        self.records = records
        self.record_key = record_key
        self.variables = list(variables)
        self.mode = mode
        self.grid_res_m = float(grid_res_m)
        # The per-variable K-sigma quality filters the stored reads were built with (already applied to the masks).
        self.quality_filters: dict[str, int] = dict(quality_filters or {})
        # grid_registration=lattice: the fine `Lattice` the dense raster was built on (set by
        # fm_loader.configure_grid_registration).
        self.lattice: Any = None
        self.dense_keys = tuple(dense_keys)
        if len(self.dense_keys) != 2:
            raise ValueError(f"StationDataset.dense_keys must be (value, mask); got {self.dense_keys}")
        self._res = (self.grid_res_m, self.grid_res_m)
        self.name = name
        # Station-identity output keys of a read. Discovered by FMSampleStream via hasattr so the identity
        # pair rides the batch without being treated as a model input stream; filtered + offset by
        # StreamRandomCrop like the value / mask keys (transforms.py).
        self.sid_key = f"{name}_sid"
        self.yx_key = f"{name}_yx"
        # `target: true` marks this as the model-target / output grid (the StreamRandomCrop reference).
        self.target = bool(target)
        # Normalization is applied at the META level (`MetaNormalize`): the child records intent + stats source and
        # ships raw values; only the dense value key is normalized there (never the mask).
        self.normalize = bool(normalize)
        self.normalize_vars = list(normalize_vars) if normalize_vars is not None else None
        self.stats_path = stats_path
        # Model-input routing read by fm_loader.stream_registry (see ZarrDataset).
        self.stream = stream
        # Whole-domain index: only the joint index of the MetaZarrDataset intersects it.
        self.index = GeoDataFrame(
            {"filepath": [""]},
            index=pd.IntervalIndex.from_tuples(
                [(pd.Timestamp("1970-01-01"), pd.Timestamp("2100-01-01"))], closed="both", name="datetime"
            ),
            geometry=[shapely.box(-1e7, -1e7, 1e7, 1e7)],
            crs=_STATION_LCC,
        )

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:  # noqa: ARG002 — the stored read is the record's own query
        out = self.records.outputs
        if out is None or self.record_key not in out:
            raise RuntimeError(f"station child {self.record_key!r}: no release record loaded")
        read = out[self.record_key]
        stored = list(read["meta"]["variables"])
        if stored == self.variables:
            return read
        # A subset (or another order) of the stored variables: pick their channels of the value raster and the mask.
        missing = [v for v in self.variables if v not in stored]
        if missing:
            raise ValueError(
                f"station child {self.record_key!r}: the release does not store {missing} (stored: {stored})"
            )
        channels = [stored.index(v) for v in self.variables]
        read = dict(read)
        for key in self.dense_keys:
            read[key] = read[key][channels]
        filters = {k: v for k, v in (read["meta"].get("quality_filters") or {}).items() if k in self.variables}
        read["meta"] = {**read["meta"], "variables": list(self.variables), "quality_filters": filters}
        return read
