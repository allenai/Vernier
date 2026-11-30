"""Chunked Zarr products, lossless-resolution field PNGs, and domain spectra."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import zarr
from scipy.fft import fft2, fftfreq
from scipy.ndimage import distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vernier.inference.plots import UNITS, member_color, render_fields, render_single_fields


class Output:
    def __init__(self, path, domain, inits, leads, members, variables, provenance):
        self.path, self.domain = Path(path), domain
        self.path.mkdir(parents=True, exist_ok=True)
        self.store = self.path / "fields.zarr"
        if self.store.exists():
            raise FileExistsError(f"Output already exists: {self.store}")
        self.root = zarr.open_group(str(self.store), mode="w")
        self.root.attrs.update(provenance, crs_wkt=domain.crs, complete=False, std_ddof=0)
        self.leads, self.variables = leads, variables
        times = np.asarray(inits, dtype="datetime64[ns]").astype("int64")
        coord = {"init": times, "member": np.arange(members), "y": domain.y, "x": domain.x}
        if leads is not None:
            coord["lead"] = np.asarray(leads)
        for name, value in coord.items():
            a = self.root.create_dataset(name, data=value, fill_value=None)
            a.attrs["_ARRAY_DIMENSIONS"] = [name]
        self.root["init"].attrs.update(units="nanoseconds since 1970-01-01", calendar="proleptic_gregorian")
        for name in ("x", "y"):
            self.root[name].attrs.update(units="m", standard_name=f"projection_{name}_coordinate")
        if leads is not None:
            self.root["lead"].attrs["units"] = "hours"
            valid = times[:, None] + np.asarray(leads)[None, :] * 3_600_000_000_000
            a = self.root.create_dataset("valid_time", data=valid, fill_value=None)
            a.attrs.update(
                _ARRAY_DIMENSIONS=["init", "lead"], units="nanoseconds since 1970-01-01", calendar="proleptic_gregorian"
            )
        self.time_dims = ["init"] + (["lead"] if leads is not None else [])
        shape = [len(inits)] + ([len(leads)] if leads is not None else [])
        self.time_shape = shape
        self.root.create_dataset("domain_mask", data=domain.mask, fill_value=None).attrs["_ARRAY_DIMENSIONS"] = [
            "y",
            "x",
        ]
        for variable in variables:
            for suffix in ("", "_mean", "_std"):
                dims = self.time_dims + (["member"] if not suffix else []) + ["y", "x"]
                full = shape + ([members] if not suffix else []) + [len(domain.y), len(domain.x)]
                chunks = [1] * (len(full) - 2) + [min(256, full[-2]), min(256, full[-1])]
                arr = self.root.create_dataset(
                    variable + suffix, shape=tuple(full), chunks=tuple(chunks), dtype="f4", fill_value=np.nan
                )
                arr.attrs.update(_ARRAY_DIMENSIONS=dims, units=UNITS.get(variable, ""))
        self.records = []
        self.products = []
        self.limits = {v: [float("inf"), -float("inf")] for v in variables}
        self.std_limits = {v: [0.0, 1e-6] for v in variables}
        # Fixed, uniform spatial sample: bounded memory and reproducible across runs.
        pixels = np.flatnonzero(domain.mask)
        if pixels.size > 8192:
            pixels = np.random.default_rng(0).choice(pixels, 8192, replace=False)
        self.scale_pixels = np.unravel_index(pixels, domain.mask.shape)
        self.scale_samples: dict[str, list[np.ndarray]] = {v: [] for v in variables}
        self.std_samples: dict[str, list[np.ndarray]] = {v: [] for v in variables}

    def write(self, index, fields, label):
        d = self.domain
        for ci, name in enumerate(self.variables):
            sample = fields[:, ci, self.scale_pixels[0], self.scale_pixels[1]]
            self.scale_samples[name].append(sample.ravel().copy())
            self.std_samples[name].append(sample.std(0))
            # Work in strips; don't materialize another copy of the full ensemble.
            for y in range(0, len(d.y), 256):
                sl = slice(y, y + 256)
                block = np.where(d.mask[sl], fields[:, ci, sl], np.nan)
                self.root[name][index + (slice(None), sl, slice(None))] = block
                self.root[name + "_mean"][index + (sl, slice(None))] = block.mean(0)
                std = block.std(0, ddof=0)
                self.root[name + "_std"][index + (sl, slice(None))] = std
                finite = block[np.isfinite(block)]
                if finite.size:
                    self.limits[name][0] = min(self.limits[name][0], float(finite.min()))
                    self.limits[name][1] = max(self.limits[name][1], float(finite.max()))
                    self.std_limits[name][1] = max(self.std_limits[name][1], float(np.nanmax(std)))
        folder = self.path / label
        folder.mkdir(exist_ok=True)  # physics may be rendered into it first
        self.products.append((index, label))

    def record(self, label, metrics):
        self.records.append({"product": label, "metrics": metrics})
        (self.path / "metrics.json").write_text(json.dumps(self.records, indent=2, allow_nan=False))

    def write_single(self, group, index, fields, variables):
        """Store a single realization, such as the stitched physics mean or the HRRR background."""
        if fields.shape != (len(variables), *self.domain.mask.shape):
            raise ValueError(f"Incorrect {group} field shape: {fields.shape}")
        root = self.root.require_group(group)
        for ci, variable in enumerate(variables):
            if variable not in root:
                full = self.time_shape + list(self.domain.mask.shape)
                chunks = [1] * len(self.time_shape) + [min(256, full[-2]), min(256, full[-1])]
                arr = root.create_dataset(
                    variable, shape=tuple(full), chunks=tuple(chunks), dtype="f4", fill_value=np.nan
                )
                arr.attrs.update(_ARRAY_DIMENSIONS=self.time_dims + ["y", "x"], units=UNITS.get(variable, ""))
            root[variable][index + (slice(None), slice(None))] = np.where(self.domain.mask, fields[ci], np.nan)

    def render(self, *, plot_members=False, percentiles=(5.0, 95.0)):
        if not 0 <= percentiles[0] < percentiles[1] <= 100:
            raise ValueError("Colour percentiles must satisfy 0 <= low < high <= 100")
        extrema = {name: pair.copy() for name, pair in self.limits.items()}
        std_extrema = {name: pair.copy() for name, pair in self.std_limits.items()}
        for name, pair in self.limits.items():
            sample = np.concatenate(self.scale_samples[name])
            sample = sample[np.isfinite(sample)]
            if sample.size and tuple(percentiles) != (0, 100):
                pair[:] = np.percentile(sample, percentiles).tolist()
                std = np.concatenate(self.std_samples[name])
                std = std[np.isfinite(std)]
                if std.size:
                    self.std_limits[name][1] = max(float(np.percentile(std, percentiles[1])), 1e-6)
            if name in {"u10", "v10"}:
                hi = max(abs(pair[0]), abs(pair[1]), 1e-6)
                pair[:] = [-hi, hi]
            if name == "wind_speed":
                pair[0] = 0.0
            pair[1] = max(pair[1], pair[0] + 1e-6)
        (self.path / "colour_scales.json").write_text(
            json.dumps(
                {
                    "fields": self.limits,
                    "stdev": self.std_limits,
                    "percentiles": list(percentiles),
                    "sample_pixels_per_product": len(self.scale_pixels[0]),
                    "raw_extrema": extrema,
                    "raw_stdev_extrema": std_extrema,
                },
                indent=2,
            )
        )
        for index, label in self.products:
            fields = np.stack([self.root[v][index] for v in self.variables], axis=1)
            folder = self.path / label
            render_fields(
                folder, fields, self.domain, self.variables, self.limits, self.std_limits, plot_members=plot_members
            )
            for source in ("physics", "hrrr"):
                if source in self.root:
                    names = [name for name in ("u10", "v10", "wind_speed") if name in self.root[source]]
                    single = np.stack([self.root[source][name][index] for name in names])
                    render_single_fields(folder / "images" / source, single, self.domain, names, self.limits, source)
                    render_spectra(
                        folder / "images" / source / "rapsd.png",
                        single[None],
                        self.domain.mask,
                        names,
                        self.domain.res_m,
                        single_label=source.upper(),
                    )
            render_spectra(folder / "rapsd.png", fields, self.domain.mask, self.variables, self.domain.res_m)
            del fields
            yield label

    def complete(self):
        self.root.attrs["complete"] = True
        zarr.consolidate_metadata(str(self.store))


def radial_spectrum(field, mask, res_m):
    """Domain-wide, mean-removed, mask-tapered periodogram (rectangular grids supported).

    Taper the polygon boundary rather than introducing a discontinuity at a NaN/zero edge.
    This is a windowed spectrum, not an unbiased estimate of an unobserved rectangular field.
    """
    h, w = field.shape
    taper_width = max(1, min(h, w) * 0.05)
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    window = np.minimum(distance / taper_width, 1).astype(np.float32)
    centre = float(np.sum(np.where(mask, field, 0) * window) / window.sum())
    signal = np.where(mask, field - centre, 0) * window
    power = np.abs(fft2(signal)) ** 2 / max(field.size * float((window**2).sum()), 1e-30)
    radius = np.hypot(fftfreq(h, d=res_m)[:, None], fftfreq(w, d=res_m)[None, :])
    width = 1 / (max(h, w) * res_m)
    bins = np.floor(radius / width).astype(int)
    count = np.bincount(bins.ravel())
    spectrum = np.bincount(bins.ravel(), weights=power.ravel()) / np.maximum(count, 1)
    frequency = (np.arange(len(spectrum)) + 0.5) * width
    valid = (np.arange(len(spectrum)) > 0) & (frequency <= 0.5 / res_m) & (count > 0)
    return frequency[valid], spectrum[valid]


def render_spectra(path, members, mask, variables, res_m, *, single_label=None):
    fig, axes = plt.subplots(1, len(variables), figsize=(5 * len(variables), 4), squeeze=False)
    for ci, (name, ax) in enumerate(zip(variables, axes[0])):
        if single_label is not None:
            f, power = radial_spectrum(members[0, ci], mask, res_m)
            ax.loglog(1 / f / 1000, power, color="black", linewidth=1, label=single_label)
        else:
            spectra = []
            for m, data in enumerate(members[:, ci]):
                f, power = radial_spectrum(data, mask, res_m)
                spectra.append(power)
                ax.loglog(1 / f / 1000, power, color=member_color(m), alpha=0.4, linewidth=0.7, label="_nolegend_")
            ax.loglog(1 / f / 1000, np.mean(spectra, axis=0), color="black", linewidth=1, label="Mean member power")
            f, power = radial_spectrum(members[:, ci].mean(0), mask, res_m)
            ax.loglog(1 / f / 1000, power, color="red", linewidth=1, label="Ensemble mean field")
        ax.set(title=name, xlabel="Wavelength (km)", ylabel=f"Power ({UNITS.get(name, '')})²")
        ax.invert_xaxis()
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left", fontsize=7)
    prefix = f"{single_label} · " if single_label else ""
    fig.suptitle(
        f"{prefix}Whole-domain RAPSD\nMean removed · linear boundary taper · window-power normalized", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    # Reuse the computed spectra: the fine-scale view requires no extra FFTs.
    for ax in axes[0]:
        ax.set_xlim(10, 0.1)
        visible_power = []
        for line in ax.lines:
            wavelength, power = line.get_data()
            valid = (wavelength >= 0.1) & (wavelength <= 10) & np.isfinite(power) & (power > 0)
            visible_power.extend(power[valid])
        if visible_power:
            lo, hi = min(visible_power), max(visible_power)
            ax.set_ylim(lo / 1.2, hi * 1.2)
        nyquist_km = 2 * res_m / 1000
        if nyquist_km > 0.1:
            ax.axvspan(0.1, min(nyquist_km, 10), color="grey", alpha=0.15)
    fig.suptitle(
        f"{prefix}Whole-domain RAPSD · wavelengths 10 km–100 m\n"
        f"Shaded: below the {2 * res_m:g} m grid Nyquist wavelength; no resolved spectrum",
        fontsize=10,
    )
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path.with_name(f"{path.stem}_10km{path.suffix}"), dpi=150)
    plt.close(fig)
