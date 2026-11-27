# Copied and modified from, TorchGeo 0.8
# https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/geo.py
# Licensed under the MIT License.

"""Base classes for all :mod:`torchgeo` datasets."""

import abc
import functools
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import geopandas as gpd
import pandas as pd
import shapely
import torch
import torch.nn.functional as F
from geopandas import GeoDataFrame
from pyproj import CRS
from torch import Tensor
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

# Local imports
from .derived import DERIVED_VARS, expand_raw, is_derived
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


@functools.lru_cache(maxsize=1)
def _timezone_finder() -> Any:
    timezonefinder = lazy_import("timezonefinder")
    return timezonefinder.TimezoneFinder()


@functools.lru_cache(maxsize=4096)
def _timezone_name_at(lon: float, lat: float) -> str:
    timezone_name = _timezone_finder().timezone_at(lng=lon, lat=lat)
    if timezone_name is None:
        raise ValueError(f"No IANA timezone found at centroid lon={lon}, lat={lat}")
    return timezone_name


def convert_to_localtimezone(time: datetime | pd.Timestamp, centroid: Tensor | Sequence[float]) -> datetime:
    """Convert a UTC timestamp to local standard time at a lon/lat centroid.

    The centroid is resolved to an IANA timezone and converted with that zone's
    standard UTC offset, intentionally excluding daylight-saving corrections.
    """
    lon = round(float(centroid[0]), 6)
    lat = round(float(centroid[1]), 6)
    timezone_name = _timezone_name_at(lon, lat)

    timestamp = pd.Timestamp(time).to_pydatetime()
    if timestamp.tzinfo is None:
        utc_time = timestamp.replace(tzinfo=UTC)
    else:
        utc_time = timestamp.astimezone(UTC)

    local_time = utc_time.astimezone(ZoneInfo(timezone_name))
    standard_offset = (local_time.utcoffset() or timedelta()) - (local_time.dst() or timedelta())
    return (utc_time + standard_offset).replace(tzinfo=None)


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
    """Abstract base class for datasets containing geospatial information.

    Geospatial information includes things like:

    * coordinates (latitude, longitude)
    * :term:`coordinate reference system (CRS)`
    * resolution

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

    def __str__(self) -> str:
        """Return the informal string representation of the object.

        Returns:
            informal string representation
        """
        return f"""\
{self.__class__.__name__} Dataset
    type: GeoDataset
    bbox: {self.bounds}
    size: {len(self)}"""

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

    @crs.setter
    def crs(self, new_crs: CRS) -> None:
        """Change the :term:`coordinate reference system (CRS)` of a GeoDataset.

        If ``new_crs == self.crs``, does nothing, otherwise updates the index.

        Args:
            new_crs: New :term:`coordinate reference system (CRS)`.
        """
        if new_crs == self.crs:
            return

        print(f"Converting {self.__class__.__name__} CRS from {self.crs} to {new_crs}")
        self.index.to_crs(new_crs, inplace=True)

    @property
    def res(self) -> tuple[float, float]:
        """Resolution of the dataset in units of CRS.

        Returns:
            The resolution of the dataset.
        """
        return self._res

    @res.setter
    def res(self, new_res: float | tuple[float, float]) -> None:
        """Change the resolution of a GeoDataset.

        Args:
            new_res: New resolution in (xres, yres) format. If a single float is provided, it is used for both
                the x and y resolution.
        """
        if isinstance(new_res, int | float):
            new_res = (new_res, new_res)

        if new_res == self.res:
            return

        print(f"Converting {self.__class__.__name__} res from {self.res} to {new_res}")
        self._res = new_res


class ZarrDataset(GeoDataset):
    """Dataset for single consolidated zarr files with spatiotemporal data.

    Optimized for zarr files that are contiguous in space and time. Uses a single-row
    index for compatibility with GeoDataset operations while leveraging xarray's
    efficient chunk-based access patterns.

    .. versionadded:: 0.9
    """

    def __init__(
        self,
        path: Path | str,
        crs: CRS | Any | None = None,
        res: float | tuple[float, float] | None = None,
        grid_res_m: float | None = None,
        data_vars: dict[str, Sequence[str]] | Sequence[str] | None = None,
        rename: Mapping[str, str] | None = None,
        x_dim: str = "lon",
        y_dim: str = "lat",
        transforms: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        output_meta: bool = True,
        chunks: str | dict | None = "auto",
        name: str | None = None,
        cache_max_bytes: int = 0,
        mask_and_scale: bool = True,
        normalize: bool = False,
        stats_path: str | None = None,
        target: bool = False,
        stream: str | None = None,
        normalize_vars: Sequence[str] | None = None,
        supervise: bool = False,
        residualize: bool = False,
        missing_ok: bool = False,
        dense_time: str | None = None,
        physical_target: bool = False,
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
                Default ``"auto"`` (Dask auto-sized chunks) matches the
                upstream deepC behaviour. Pass ``{}`` to use the file's
                native zarr chunks (required for stores that contain any
                object-dtype variable like a rioxarray ``spatial_ref``
                scalar — auto-sizing can't estimate object bytesize).
                Pass ``None`` to skip Dask entirely.
            cache_max_bytes: when > 0, wrap the underlying zarr store with an
                in-memory LRU cache (``zarr.LRUStoreCache``) bounded by this
                many bytes per process. Compressed chunks stay resident
                between queries; per-query reads still pay the decompress
                cost. Default 0 (no cache). Sized **per worker process** —
                with N DataLoader workers, peak RAM is roughly
                ``cache_max_bytes × N`` once each worker has warmed its own
                copy.
            rotate_wind: rotate the store's GRID-relative wind pairs (``u10``/``v10``,
                ``u80``/``v80``) to EARTH-relative at the read (wiki/data/wind_frame.md).
                Set by ``fm_loader.build_dataset`` under ``hrrr_wind_frame: earth`` for
                stores whose ``grib_grid_attrs`` declare ``GRIB_uvRelativeToGrid == 1``;
                default off (the store's own frame passes through).
            wind_frame: the frame this child's winds are ALREADY in when its store does
                not say (``earth`` for an earth-relative source). Read only by the
                loader's frame check; never rotates anything itself.
            coord_offset_m: ``[dx, dy]`` metres ADDED to the store's x/y labels at open time,
                for a store whose labels are known not to be its pixel centres (e.g. the GLO-30
                terrain store, labelled at cell EDGES: ``[50, 50]``). Absent / None = 0, so an
                old run's saved cfg rescores unchanged (wiki/data/grid_registration.md).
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
        self.cache_max_bytes = int(cache_max_bytes)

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
            # silently falls back to scanning individual .zarray/.zattrs files
            # if `.zmetadata` is missing or stale. This protects us from a
            # specific class of bug where a previous in-place edit replaced
            # an array's dtype/shape (e.g. fix_hrrr_coords.py rewriting x/y)
            # but didn't fully refresh consolidated metadata — without this
            # fallback, xarray decodes the new bytes through the old dtype
            # and produces garbage.
            #
            # If a per-process chunk cache is requested, wrap the store with
            # `zarr.LRUStoreCache`. xarray accepts a store object directly via
            # the zarr engine.
            if self.cache_max_bytes > 0:
                from .dataset_ram import open_lru_cached_store

                self._store = open_lru_cached_store(str(path), max_bytes=self.cache_max_bytes)
                print(
                    f"[zarr-lru] {name or path}: chunk-LRU cache enabled, "
                    f"max={self.cache_max_bytes / 1e9:.1f} GB/process",
                    flush=True,
                )
                open_arg = self._store
            else:
                self._store = None
                open_arg = path
            try:
                self._dataset = xr.open_dataset(
                    open_arg,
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
            # on the LCC origin (e.g. AEF's 100 m grid hits x=0 at index 38635),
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
                    # a store built straight onto the fine lattice (build_olmoearth_lcc --grid lattice) has centre
                    # labels; an offset carried over from the v1005-era config would move it ~27 m off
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
            # raise Warning(
            #     f"CRS not found in zarr file at {path} and not provided by user. "
            #     "Using default LCC CRS"
            # )

        # Write CRS to dataset if not present
        if file_crs is None:
            self._dataset = self._dataset.rio.write_crs(crs)

        # Rename raw store variables before anything reads them (e.g. ECOSTRESS `lst` ->
        # `skin_t`: a supervise child's ResidualTransform matches the HRRR channels by name),
        # so `data_vars`, `_all_vars` and `_read_var_array` all see the new names.
        if rename:
            self._dataset = self._dataset.rename(dict(rename))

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
        # `supervise: true` marks a SUPERVISION-ONLY child: it feeds no model
        # stream (neither noise nor conditioning) and is excluded from the stream
        # registry. The loader ships its (cropped, residualized, normalized) tensor
        # as a dense extra-loss target (`sims_target`) the train/val loops read
        # directly — see fm_loader.stream_registry / FMSampleStream._build_sample.
        self.supervise = bool(supervise)
        # `residualize: true` marks a CONDITIONING child whose tensor is residualized
        # against the HRRR background (like the supervise/target children) before
        # normalization — so the model sees terrain-induced corrections, not absolute
        # values (e.g. WindNinja fed as `WindNinja - HRRR`). Applied in build_loader.
        self.residualize = bool(residualize)
        # `missing_ok: true`: a query window OUTSIDE this child's time range returns
        # empty (0-frame) tensors instead of raising IndexError. For optional
        # supervise children (e.g. the WindNinja sims store): a raise would make
        # MetaZarrDataset drop the WHOLE sample (fm_loader skips it), silently
        # biasing sampling toward the child's coverage. Consumers detect absence
        # via the per-sample availability mask (fm_loader ships `<key>_avail`).
        self.missing_ok = bool(missing_ok)
        # `physical_target: true` (supervise children only): ship the field in its own
        # physical units — no ResidualTransform against the HRRR background (pair with
        # normalize: false). For a supervision signal that is a different quantity from every
        # prediction variable (e.g. ECOSTRESS LST for a scale-free correlation loss on t2m).
        self.physical_target = bool(physical_target)
        # `dense_time: "1h"`: the store's time axis is sparse (e.g. one entry per ECOSTRESS
        # overpass). A window query is reindexed to one frame per hour so it aligns with the
        # dense primary streams (fm_loader marks a window with `< T` frames unavailable).
        # Missing hours are NaN planes (-> all-False availability at those frames).
        self.dense_time = str(dense_time) if dense_time else None
        # Wind frame (wiki/data/wind_frame.md). The (cos, sin) grids are built LAZILY on the
        # first read (and dropped by __getstate__), so a dataset pickled to DataLoader workers
        # ships no arrays and each worker builds its own once.
        self.rotate_wind = bool(rotate_wind)
        self.wind_frame = str(wind_frame).lower() if wind_frame else None
        self._wind_rot: tuple[Any, Any, list[tuple[str, str]]] | None = None
        # grid_registration=lattice (wiki/data/grid_registration.md): set by
        # fm_loader.configure_grid_registration on FINE children; every cut is then checked
        # against the fine lattice (check_on_lattice). None = the legacy unchecked read.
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

        # Check if dataset has native lat/lon coordinates (for centroid calculation)
        self._has_native_latlon = False
        dataset_coords = set(self._dataset.coords.keys())
        # Look for common lat/lon coordinate names
        lat_names = {"lat", "latitude", "lats"}
        lon_names = {"lon", "longitude", "lons"}

        self._lat_coord_name = None
        self._lon_coord_name = None

        for lat_name in lat_names:
            if lat_name in dataset_coords:
                self._lat_coord_name = lat_name
                break

        for lon_name in lon_names:
            if lon_name in dataset_coords:
                self._lon_coord_name = lon_name
                break

        if self._lat_coord_name and self._lon_coord_name:
            self._has_native_latlon = True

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
        ``<u>_earth`` / ``<v>_earth`` tagged ``wind_frame: earth`` (vernier.data.hrrr_fullspan). Under
        ``rotate_wind`` those copies are served under the grid names, so a store is never rotated
        twice and the precomputed rotation is the one every reader gets."""
        from .wind_frame import pairs_to_rotate

        deps = {k: dv.deps for k, dv in DERIVED_VARS.items()}
        # Only a store whose earth pass is certified complete (`hrrr_fullspan finalize` writes
        # earth_done_fraction == 1) serves its stored copies: unwritten earth chunks read as NaN, and a
        # partly built store would hand the model calm planes. Otherwise rotate the grid winds at the
        # read, which gives the values the stored copies would hold.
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
                        "refusing to guess their frame (wiki/data/wind_frame.md)"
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
        # (e.g. the an_ref valid time) is (a, a] when right-closed, which pandas >= 3.1 treats as overlapping nothing
        query_interval = pd.Interval(t.start, t.stop, closed="both")
        dataset_interval = self.index.index[0]

        if not query_interval.overlaps(dataset_interval) and not self.missing_ok:
            raise IndexError(
                f"{self.name}: query time range: {query_interval} does not overlap with dataset time range: {dataset_interval}"
            )
        # missing_ok: fall through — the time slice below yields 0 frames, which the
        # loader turns into an all-False availability mask instead of a dropped sample.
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
                if self.dense_time is not None:
                    # Sparse-time store -> dense hourly axis over the query window
                    # (inclusive both ends, like the primary's `sel`); absent hours -> NaN.
                    tz = getattr(subset.indexes["time"], "tz", None)
                    dense = pd.date_range(pd.Timestamp(t.start), pd.Timestamp(t.stop), freq=self.dense_time, tz=tz)
                    subset = subset.reindex(time=dense)

            # hrrr_wind_frame=earth: grid-relative wind pairs -> earth-relative BEFORE any
            # variable (raw or derived, e.g. wind_direction) is read (wiki/data/wind_frame.md).
            if self.rotate_wind:
                subset = self._rotate_subset(subset, sel_dict)

            # Handle resolution/reprojection if needed: removed for now, assume data is already in the correct resolution
            # target_res = (x.step, y.step)
            # if target_res != self._res or self.crs != subset.rio.crs:
            #     subset = subset.rio.reproject(self.crs, resolution=target_res)

            has_time = "time" in subset.coords
            grouped_tensors: dict[str, Tensor] = {}
            for key, var_names in self.data_vars.items():
                tensors = [array_to_tensor(self._read_var_array(subset, v)) for v in var_names]
                stacked = torch.stack(tensors)  # (V, H, W) static or (V, T, H, W) temporal

                if not has_time:
                    # STATIC store -> (C, 1, H, W): fold every leading axis into the channel
                    # dim, then insert the synthetic T=1 frame. The leading axes are the
                    # variable dim PLUS whatever extra dims the variables themselves carry
                    # (the AEF child is one variable over a 64-long `band` axis), and
                    # downstream `fit_shape` reads dim -3 as T — so anything left un-folded
                    # there gets cropped to a single frame, silently dropping channels.
                    # NB two earlier shapes were both wrong: `squeeze(0).unsqueeze(1)` was a
                    # no-op for V >= 2 but turned a single-var (1,H,W) into (H,1,W), and the
                    # plain `unsqueeze(1)` that replaced it left AEF's band axis in the T slot.
                    stacked = stacked.reshape(-1, *stacked.shape[-2:]).unsqueeze(1)
                grouped_tensors[key] = self._normalize_y_orientation(stacked)

            geo = self._fetch_geo(subset, x, y) if getattr(self, "emit_geo", False) else None
        except GridRegistrationError:
            raise  # a store / config error, never a coverage skip
        except OSError as e:
            # A storage failure (weka hiccup, timeout, missing chunk file) is NOT a coverage miss: as an
            # IndexError it made the loader silently move on to a different sample (and drop val
            # samples). The loader retries the SAME query and raises if it keeps failing.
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

    def get_centroid(self, query: GeoSlice) -> Tensor:
        """Get the spatial centroid of a query in lon/lat (EPSG:4326) coordinates.

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates to index.

        Returns:
            Tensor of shape (2,) containing (longitude, latitude) of the centroid.
        """
        from pyproj import Transformer

        x, y, t = self._disambiguate_slice(query)

        # Calculate centroid in native CRS coordinates
        x_center = (x.start + x.stop) / 2
        y_center = (y.start + y.stop) / 2

        # Option A: Use native lat/lon coordinates if available
        if self._has_native_latlon:
            try:
                # Get the lat/lon values at the query center
                # Slice the dataset to find the nearest point to the centroid
                subset = self._dataset.sel({self.x_dim: x_center, self.y_dim: y_center}, method="nearest")

                lat = float(subset[self._lat_coord_name].values)
                lon = float(subset[self._lon_coord_name].values)

                return torch.tensor([lon, lat], dtype=torch.float32)

            except Exception as e:
                warnings.warn(
                    f"{self.name}: Failed to use native lat/lon coordinates: {e}. Falling back to CRS transformation.",
                    UserWarning,
                )

        # Option B: Transform from native CRS to EPSG:4326
        if self.crs == CRS.from_epsg(4326):
            # Already in lat/lon coordinates
            lon, lat = x_center, y_center
        else:
            # Transform from native CRS to EPSG:4326
            transformer = Transformer.from_crs(self.crs, CRS.from_epsg(4326), always_xy=True)
            lon, lat = transformer.transform(x_center, y_center)

        return torch.tensor([lon, lat], dtype=torch.float32)

    def get_times(self, query: GeoSlice) -> list[datetime]:
        """Get the actual timestamps from the dataset at the query timestep.

        Args:
            query: [xmin:xmax:xres, ymin:ymax:yres, tmin:tmax:tres] coordinates to index.

        Returns:
            List of datetime objects for all timestamps in the query range.
        """
        x, y, t = self._disambiguate_slice(query)
        centroid = self._centroid_from_query(query)

        # Check if dataset has a time dimension
        if "time" not in self._dataset.coords:
            return []

        # Slice the time dimension to get timestamps in the query range
        time_slice = self._dataset.sel(time=slice(t.start, t.stop))
        time_values = time_slice.time.values

        # Convert to Python datetime objects
        datetimes = []
        for time_val in time_values:
            # Handle different time formats (pandas Timestamp, numpy datetime64, etc.)
            if isinstance(time_val, pd.Timestamp):
                datetimes.append(convert_to_localtimezone(time_val.to_pydatetime(), centroid))
            else:
                # Convert numpy datetime64 to pandas Timestamp then to datetime
                datetimes.append(convert_to_localtimezone(pd.Timestamp(time_val).to_pydatetime(), centroid))

        return datetimes

    def compute_stats(
        self,
        variables: list[str] | None = None,
        region: "gpd.GeoDataFrame | Any | None" = None,
    ) -> dict[str, dict[str, float]]:
        """Compute mean and standard deviation for dataset variables.

        Optionally clips the dataset to a spatial region before computing,
        so that pixels outside the region do not contribute.

        Args:
            variables: variable names to compute stats for.
                Defaults to all variables in the dataset (``self._all_vars``).
            region: optional spatial clipping region.  Can be a
                :class:`~geopandas.GeoDataFrame` or any shapely geometry in
                the same CRS as the dataset.  Only grid cells whose centres
                fall within *region* contribute to the statistics.

        Returns:
            Mapping of ``{variable_name: {'mean': float, 'std': float}}``.

        Raises:
            ValueError: if *region* clips the dataset to an empty result.
        """
        tqdm_module = lazy_import("tqdm")

        if variables is None:
            variables = self._all_vars

        ds = self._dataset

        # Clip to region before computing stats
        if region is not None:
            if isinstance(region, gpd.GeoDataFrame):
                geometries = list(region.geometry)
                clip_crs = region.crs
            elif isinstance(region, gpd.GeoSeries):
                geometries = list(region)
                clip_crs = region.crs
            else:
                # Assume a shapely geometry already in dataset CRS
                geometries = [region]
                clip_crs = self.crs

            # Repair any self-intersections introduced by reprojection
            geometries = [shapely.make_valid(g) for g in geometries]

            ds = ds.rio.set_spatial_dims(x_dim=self.x_dim, y_dim=self.y_dim)
            ds = ds.rio.clip(geometries, crs=clip_crs, drop=True, all_touched=False)

        stats: dict[str, dict[str, float]] = {}
        pbar = tqdm_module.tqdm(variables, desc="Computing stats", unit="var")
        for var in pbar:
            if var not in ds:
                warnings.warn(f"{self.name}: Variable '{var}' not found in dataset, skipping.")
                continue

            pbar.set_postfix(var=var)
            data = ds[var]
            # Compute mean and std together via a single dask graph evaluation
            mean_da = data.mean(skipna=True)
            std_da = data.std(skipna=True)
            try:
                import dask

                mean_val, std_val = dask.compute(mean_da, std_da)
            except (ImportError, TypeError):
                print(f"{self.name}: Warning: dask not found, using numpy to compute mean and std for {var}")
                mean_val = mean_da.values
                std_val = std_da.values

            stats[var] = {"mean": float(mean_val), "std": float(std_val)}

        return stats

    def __del__(self):
        """Close the dataset when the object is destroyed."""
        if hasattr(self, "_dataset"):
            try:
                self._dataset.close()
            except Exception:
                pass


class AEFZarrDataset(ZarrDataset):
    """ZarrDataset for AEF-style zarrs that carry a ``year`` axis instead of
    ``time``. AEF embeddings are annual composites — one map per calendar
    year — so to compose with HRRR's hourly ``time`` we pick the year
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
        # AEF embeddings may be stored int8-quantized or float32. The dequant is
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
        # fixed_year: every query reads this one year's embedding (e.g. a store with only recent
        # years: 2024 for train/val, 2025 for a test pass) instead of the month_threshold rule.
        self.fixed_year = None if fixed_year is None else int(fixed_year)
        # l2_normalize: re-normalize every dequantized pixel vector to unit L2 norm across bands
        # (all-nodata pixels stay 0). The AlphaEarth store is unit-norm per pixel already (the
        # build re-normalizes after its average resample, vernier.data.download_aef); the OlmoEarth
        # store v1005 was built without that step (pixel norms < 1), so its child configs set
        # this true. Default False: a saved cfg.yaml without the key reads unchanged.
        self.l2_normalize = bool(l2_normalize)
        if self.fixed_year is not None and self.fixed_year not in self._available_years:
            raise ValueError(
                f"AEFZarrDataset: fixed_year={self.fixed_year} is not in the store (have {self._available_years})"
            )

    # int8 AEF NoData sentinel — these cells dequantize to 0 (not the ≈-1.008
    # the signed-square would give for -128).
    INT8_NODATA = -128

    @staticmethod
    def _dequantize(t: Tensor) -> Tensor:
        """Dequantize an int8 AEF tensor to physical floats (signed-square; see
        https://source.coop/tge-labs/aef): ``((v / 127.5) ** 2) * sign(v)``,
        range ≈ [-1, 1]. Missing data is set to **0** — the hardcoded int8 NoData
        sentinel ``-128`` for int8 stores, or any non-finite value for float
        stores (which otherwise pass through unscaled)."""
        if t.dtype == torch.int8:
            # Band by band, in place: a Searchlight domain read (64 bands x 15008^2) is 58 GB in
            # float32, and the whole-tensor expression held ~5 such temporaries (host OOM, 2026-11-05).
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
        """Unit L2 norm per pixel across the band axis (dim 0) — the AEF build's
        ``normalize_vectors`` (zero norm -> divide by 1e-9, so an all-zero / nodata pixel stays 0)."""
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


_lead_fallback_warned = False  # module state: warn once per PROCESS, never per step


def _warn_lead_fallback(name: str | None, why: str) -> None:
    """Once-per-process notice that a ``lead_offsets`` frame fell back to the valid-time frame."""
    global _lead_fallback_warned
    if not _lead_fallback_warned:
        warnings.warn(
            f"{name}: lead_offsets frame replaced by the valid-time frame: {why} (warns once per process).",
            stacklevel=3,
        )
        _lead_fallback_warned = True


class ForecastZarrDataset(ZarrDataset):
    """ZarrDataset for HRRR-forecast-style stores indexed by the ``(init_time,
    lead_hour)`` dimensions (built by ``gridded_convert2zarr.convert_hrrr_forecast_to_zarr``).

    ``valid_time`` is **derived** as ``init_time + lead_hour`` — the store's own
    ``valid_time`` field (if any) is never read, so addressing stays purely on the
    ``(init_time, lead_hour)`` axes by design.

    A query carries the per-sample ``(lead_hour, init_time)`` in its time-slice
    ``step`` (packed by :func:`vernier.data.utils._descent_to_geoslice` from a
    ``PatchSampler`` trace). We ``.sel`` the init, derive the valid times and
    surface them as the ``time`` dim, and reuse :meth:`ZarrDataset.__getitem__` to
    slice the valid window + build hour/doy/solar meta on the valid times — then
    stamp ``meta['lead_hour']`` for the lead embedder. Mirrors :class:`AEFZarrDataset`
    (swap ``self._dataset`` to a sliced view, restore in ``finally``)."""

    def __init__(self, path, lead_offsets: Sequence[int] | None = None, **kwargs):
        super().__init__(path, **kwargs)
        for c in ("init_time", "lead_hour"):
            if c not in self._dataset.coords:
                raise ValueError(
                    f"ForecastZarrDataset: zarr at {path} has no `{c}` coordinate; "
                    "use ZarrDataset for stores with a plain `time` axis."
                )
        # Lead-offset frames: extra forecast frames around the sampled window from the same
        # init (frame o = the window shifted by o hours, lead ls+o), so nothing leaks from past
        # the init. Stacked along the channel axis, offset-major ([o1: all vars][o2: all vars]...),
        # with T unchanged, so downstream sees an ordinary T=L child with len(offsets)x the
        # channels. 0 is excluded (the valid-time frame is the primary conditioner's). A lead the
        # store lacks for this init (lead < 0, past the last lead, an all-NaN frame) falls back
        # to the valid-time frame, so the sample set is unchanged.
        self.lead_offsets: list[int] | None = None
        if lead_offsets:
            offs = [int(o) for o in lead_offsets]
            if 0 in offs:
                raise ValueError(
                    f"{self.name}: lead_offsets {offs} must exclude 0 — the valid-time frame belongs to "
                    "the primary conditioner stream"
                )
            if len(set(offs)) != len(offs):
                raise ValueError(f"{self.name}: lead_offsets {offs} repeat an offset")
            self.lead_offsets = offs
        self._store_leads = {int(v) for v in np.asarray(self._dataset["lead_hour"].values).ravel()}

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:
        x, y, t = self._disambiguate_slice(query)
        payload = t.step
        if not (isinstance(payload, tuple) and len(payload) == 2 and payload[0] is not None):
            raise IndexError(
                f"{self.name}: ForecastZarrDataset needs (lead_hour, init_time) in the time-slice "
                f"step (set by _descent_to_geoslice from a PatchSampler trace); got step={payload!r}"
            )
        lead0, init = payload
        if self.lead_offsets is None:
            return self._fetch_window(query, lead0, pd.Timestamp(init))
        return self._fetch_lead_offsets((x, y, t), int(lead0), pd.Timestamp(init))

    def _fetch_lead_offsets(self, geo: tuple[slice, slice, slice], lead0: int, init: pd.Timestamp) -> dict[str, Any]:
        """The ``lead_offsets`` frames for the window starting at ``lead0`` (see ``__init__``)."""
        x, y, t = geo
        valid = self._fetch_window(geo, lead0, init)  # fallback frame + the reference T
        stacked: dict[str, list[torch.Tensor]] = {k: [] for k in self.data_vars}
        for o in self.lead_offsets or ():
            shifted = None
            if lead0 + o in self._store_leads:
                dt = pd.Timedelta(hours=o)
                t_o = slice(t.start + dt, t.stop + dt, (lead0 + o, init))
                try:
                    shifted = self._fetch_window((x, y, t_o), lead0 + o, init)
                except (IndexError, KeyError) as e:  # slice / label failure -> the fallback below
                    _warn_lead_fallback(self.name, f"lead {lead0 + o} of init {init} failed to load ({e})")
                    shifted = None
            else:
                _warn_lead_fallback(self.name, f"lead {lead0 + o} is not in the store")
            for k in self.data_vars:
                frame = shifted[k] if shifted is not None else None
                ok = frame is not None and frame.shape == valid[k].shape and bool(torch.isfinite(frame).any())
                if shifted is not None and not ok:
                    _warn_lead_fallback(self.name, f"lead {lead0 + o} of init {init} is all-NaN or mis-shaped")
                stacked[k].append(frame if ok and frame is not None else valid[k])
        out: dict[str, Any] = {k: torch.cat(v, dim=0) for k, v in stacked.items()}
        if "meta" in valid:
            out["meta"] = valid["meta"]
        for k, v in valid.items():  # emit_geo tensors (hrrr_registered) describe the shared window
            if k.endswith("__geo"):
                out[k] = v
        return out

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
    """Combines multiple ZarrDatasets into a single dataset.

    Each ZarrDataset's ``data_vars`` dict controls which keys it contributes to
    the output sample.  The first entry in ``datasets`` is the *primary*: its
    time dimension, CRS, resolution, and (for gridded primaries) xarray handle
    are the canonical references for sampling and metadata. The primary may be a
    non-gridded :class:`StationDataset` (a dense station target at the model's
    resolution); it then carries an ``index``/``crs``/``res`` but no ``_dataset``.

    Compatible with :class:`~vernier.data.sampler.ZarrSampler` -- when the primary is
    a gridded :class:`ZarrDataset` it exposes ``_dataset``, ``_x_ascending``,
    ``_y_ascending``, a single-row ``index``, and the same ``crs`` / ``res`` as
    the primary. (``StationSampler`` doesn't need the xarray handle.)

    Can be instantiated from a Hydra config via recursive ``_target_``
    instantiation::

        dataset:
          _target_: deepC.data.geo.MetaZarrDataset
          datasets:
            primary:
              _target_: deepC.data.geo.ZarrDataset
              path: /data/primary.zarr
              data_vars:
                x: [CO2CL, CO2SC, CO2EM]
                cond: [U10M, V10M]
            secondary:
              _target_: deepC.data.geo.ZarrDataset
              path: /data/secondary.zarr
              data_vars:
                aux: [band_data]
            lowres:
              _target_: deepC.data.geo.ZarrDataset
              path: /data/lowres.zarr
              data_vars:
                lowres: [CO2CL, CO2SC, CO2EM]

    The output dict will contain ``{'x': ..., 'cond': ..., 'aux': ..., 'lowres': ..., 'meta': ...}``.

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
        # grid_registration=lattice (wiki/data/grid_registration.md): a `Lattice` set by
        # fm_loader.configure_grid_registration. Every query is snapped onto it (snap_query) before
        # it reaches a child, and matroshka expansions stay on it. None = the legacy pass-through.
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

        # Expose primary internals for ZarrSampler compatibility — only when the
        # primary is a gridded (xarray-backed) ZarrDataset. A StationDataset
        # primary (dense station target at the model's resolution) has no
        # ``_dataset``; the StationSampler used for that path doesn't read these,
        # and ZarrSampler guards with ``hasattr`` (see sampler.py).
        if hasattr(primary, "_dataset"):
            self._dataset = primary._dataset
            self._x_ascending = primary._x_ascending
            self._y_ascending = primary._y_ascending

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
        ms of overhead at the per-query scale we hit during training).

        For fast GPU transfer use ``DataLoader(pin_memory=True)`` and
        ``tensor.to(device, non_blocking=True)`` in the training loop.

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

    @crs.setter
    def crs(self, new_crs: CRS) -> None:
        self.index.to_crs(new_crs, inplace=True)
        for ds in self.datasets.values():
            ds.crs = new_crs

    @property
    def res(self) -> tuple[float, float]:
        return self._primary.res

    @res.setter
    def res(self, new_res: float | tuple[float, float]) -> None:
        resolved: tuple[float, float] = (new_res, new_res) if isinstance(new_res, int | float) else new_res
        for ds in self.datasets.values():
            ds.res = resolved


###------- Tranforms for keeping right square shape ------


def _resize_sample(sample: dict, size: tuple[int, int] = (128, 128)) -> dict:
    """Resize every spatial tensor in a sample dict to *size* using F.interpolate.

    Handles (C, H, W) and (C, T, H, W) tensors.  Already-correct-size tensors
    and the 'meta' key are passed through unchanged.
    """
    out = {}
    for k, v in sample.items():
        if k == "meta" or not isinstance(v, torch.Tensor) or v.ndim < 3:
            out[k] = v
        elif tuple(v.shape[-2:]) == size:
            out[k] = v
        elif v.ndim == 4:
            C, T, H, W = v.shape
            flat = v.reshape(C * T, 1, H, W).float()
            out[k] = F.interpolate(flat, size=size, mode="bilinear", align_corners=False).reshape(C, T, *size)
        else:  # (C, H, W)
            C, H, W = v.shape
            out[k] = F.interpolate(v.unsqueeze(1).float(), size=size, mode="bilinear", align_corners=False).squeeze(1)
    return out


resize128 = functools.partial(_resize_sample, size=(128, 128))
resize100 = functools.partial(_resize_sample, size=(100, 100))


def _log_transform_sample(
    sample: dict, keys: list[str] | None = None, index: int | None = None, eps: float = 1e-6
) -> dict:
    """Apply log transform to tensors in a sample dict.

    Values are floored to zero before adding *eps*, then log is taken:
        out = log(max(x, 0) + eps)

    Args:
        keys:  list of sample keys to transform. If None, transforms all
               tensor values except 'meta'.
        index: channel index (first tensor dim) to transform. If None,
               all channels are transformed. Only used when a key matches.
        eps:   small offset added after flooring to avoid log(0).
    """
    out = {}
    for k, v in sample.items():
        if k == "meta" or not isinstance(v, torch.Tensor):
            out[k] = v
        elif keys is not None and k not in keys:
            out[k] = v
        elif index is not None:
            t = v.clone()
            t[index] = torch.log(t[index].clamp(min=0.0) + eps)
            out[k] = t
        else:
            out[k] = torch.log(v.clamp(min=0.0) + eps)
    return out


log_transform = functools.partial(_log_transform_sample)
log_emissions = functools.partial(_log_transform_sample, keys=["x"], index=0)


# =====================================================================
# Station observations as a GeoDataset
# =====================================================================


from typing import Literal as _Literal  # noqa: E402

import numpy as np  # noqa: E402
import shapely as _shapely  # noqa: E402

from .observation_operator import NearestGridCellOperator, ObservationOperator  # noqa: E402

def expand_tent_quality_filters(requested: dict[str, int], raw_variables, *, explicit: bool) -> dict[str, int]:
    """Per-variable quality filters for a station child, with tent columns covered.

    A tent column (``<var>_tent``) is gated by its BASE variable's quality mask at the same K: the loader
    maps ``<var>_tent`` to the ``<var>_K<K>`` bitmap (:func:`mask_variable`), so a tent arm sees exactly the
    station-hours a box (mean) arm sees under the same K·sigma (Ando, 2026-10-19). A recipe's
    ``{t2m: K, ...}`` therefore works unchanged for tent targets: this function adds the ``<var>_tent: K``
    key for every tent column the child loads. An explicit ``<var>_tent`` key wins (it still reads the
    base variable's mask). Inherited (subset-spec) keys for variables the child does not load are dropped;
    an EXPLICIT key that matches neither the variable nor its tent column is kept, so the caller's
    validation still rejects it. The ``<var>_tent_K*`` files the mask builder writes (tent columns' own
    sigma) are diagnostics only and are never read here."""
    raw = set(raw_variables)
    out: dict[str, int] = {}
    for var, k in requested.items():
        tent = f"{var}_tent"
        if tent in raw and tent not in requested:
            out[tent] = k
        if var in raw or (explicit and tent not in raw):
            out[var] = k
    return out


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
        mode: _Literal["sparse", "dense"] = "sparse",
        grid_res_m: float = 100.0,
        observation_operator: ObservationOperator | None = None,
        aggregation: _Literal["mean", "sum"] = "mean",
        quality_filters: dict[str, int] | None = None,
        transforms: Callable | None = None,
        dense_keys: tuple[str, ...] = ("data", "mask"),
        name: str = "stations",
        normalize: bool = False,
        stats_path: str | None = None,
        target: bool = False,
        stream: str | None = None,
        normalize_vars: list[str] | None = None,
        wind_exclude_providers: list[str] | tuple[str, ...] | None = None,
        value_columns: _Literal["box", "tent"] = "box",
    ) -> None:
        if mode not in ("sparse", "dense"):
            raise ValueError(f"StationDataset.mode must be 'sparse' or 'dense', got {mode!r}")
        if value_columns not in ("box", "tent"):
            raise ValueError(f"StationDataset.value_columns must be 'box' or 'tent', got {value_columns!r}")
        if aggregation not in ("mean", "sum"):
            raise ValueError(f"StationDataset.aggregation must be 'mean' or 'sum', got {aggregation!r}")
        self.records = records
        self.record_key = record_key
        # Which hourly aggregation the stored values came from: "box" = the +-30 min box mean, "tent" = the
        # triangular-weighted column. The variables keep their box names either way.
        self.value_columns = value_columns
        self.variables = list(variables)
        self._raw_variables = expand_raw(self.variables)
        self.mode = mode
        self.grid_res_m = float(grid_res_m)
        self.observation_operator = observation_operator or NearestGridCellOperator()
        self.aggregation = aggregation
        # The per-variable K-sigma quality filters the stored reads were built with (already applied to the masks).
        self.quality_filters: dict[str, int] = expand_tent_quality_filters(
            dict(quality_filters or {}), self._raw_variables, explicit=quality_filters is not None
        )
        self.transforms = transforms
        # grid_registration=lattice: the HRRR `Lattice` the dense raster was built on (set by
        # fm_loader.configure_grid_registration).
        self.lattice: Any = None
        self.dense_keys = tuple(dense_keys)
        if len(self.dense_keys) != 2:
            raise ValueError(f"StationDataset.dense_keys must be (value, mask); got {self.dense_keys}")
        self._res = (self.grid_res_m, self.grid_res_m)
        self.name = name
        # Station-identity output keys of a dense read. Discovered by FMSampleStream via hasattr so the identity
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
        self.wind_exclude_providers = tuple(sorted(wind_exclude_providers or ()))
        # Whole-domain index: only the joint index of the MetaZarrDataset intersects it.
        self.index = GeoDataFrame(
            {"filepath": [""]},
            index=pd.IntervalIndex.from_tuples(
                [(pd.Timestamp("1970-01-01"), pd.Timestamp("2100-01-01"))], closed="both", name="datetime"
            ),
            geometry=[_shapely.box(-1e7, -1e7, 1e7, 1e7)],
            crs=_STATION_LCC,
        )

    def __getitem__(self, query: GeoSlice) -> dict[str, Any]:  # noqa: ARG002 — the stored read is the record's own query
        out = self.records.outputs
        if out is None or self.record_key not in out:
            raise RuntimeError(f"station child {self.record_key!r}: no release record loaded")
        return out[self.record_key]
