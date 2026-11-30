"""Single-variable maps of a domain, with the boundaries of the sample figures."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from pyproj import CRS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vernier.data.utils import add_boundaries, hrrr_lcc_cartopy

UNITS = {"u10": "m/s", "v10": "m/s", "wind_speed": "m/s", "t2m": "K", "td": "K"}


def member_color(index):
    return matplotlib.colormaps["tab20"](index % 20)


def projection(domain):
    # The stores are on the spherical HRRR Lambert grid; synthetic tests may use Web Mercator.
    import cartopy.crs as ccrs

    if CRS(domain.crs).to_epsg() == 3857:
        return ccrs.Mercator.GOOGLE
    return hrrr_lcc_cartopy()


def extent(domain):
    r = domain.res_m / 2
    return [domain.x[0] - r, domain.x[-1] + r, domain.y[0] - r, domain.y[-1] + r]


def map_image(
    path,
    data,
    domain,
    title,
    *,
    cmap="viridis",
    limits=None,
    units="",
    vectors=None,
):
    """One map pixel per native cell; fixed margins for title and right-hand colourbar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = domain.mask.shape
    # A tiny synthetic domain gets a readable minimum size; real domains retain native resolution.
    scale = max(1, 400 / min(h, w))
    pw, ph = int(w * scale), int(h * scale)
    fw, fh = pw + 240, ph + 120
    fig = plt.figure(figsize=(fw / 100, fh / 100), dpi=100)
    proj = projection(domain)
    ax: Any = fig.add_axes((60 / fw, 60 / fh, pw / fw, ph / fh), projection=proj)
    ax.set_extent(extent(domain), crs=proj)
    if data.ndim == 3:
        data = np.concatenate([data, domain.mask[..., None].astype(float)], axis=-1)
    else:
        data = np.ma.masked_where(~domain.mask, data)
    im = ax.imshow(
        data,
        origin="lower",
        extent=extent(domain),
        transform=proj,
        interpolation="nearest",
        cmap=cmap,
        vmin=limits[0] if limits else None,
        vmax=limits[1] if limits else None,
    )
    if vectors is not None:
        u, v = vectors
        step = max(1, min(h, w) // 48)
        sl = (slice(None, None, step), slice(None, None, step))
        speed = np.hypot(u[sl], v[sl])
        good = domain.mask[sl] & np.isfinite(speed)
        xx, yy = np.meshgrid(domain.x[::step], domain.y[::step])
        ax.quiver(
            xx[good],
            yy[good],
            u[sl][good] / np.maximum(speed[good], 1e-8),
            v[sl][good] / np.maximum(speed[good], 1e-8),
            color="black",
            transform=proj,
            angles="xy",
            pivot="middle",
            scale=65,
            scale_units="width",
            width=0.0015,
        )
    add_boundaries(ax)
    ax.set_title(title, fontsize=14, pad=12)
    if data.ndim != 3:
        cax = fig.add_axes(((pw + 90) / fw, (60 + ph * 0.1) / fh, 25 / fw, ph * 0.8 / fh))
        finite = np.asarray(data.compressed())
        below = bool(limits and finite.size and finite.min() < limits[0])
        above = bool(limits and finite.size and finite.max() > limits[1])
        extend = "both" if below and above else "min" if below else "max" if above else "neither"
        fig.colorbar(im, cax=cax, label=units, extend=extend)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def render_fields(folder, fields, domain, variables, limits, std_limits, *, plot_members=False):
    folder = Path(folder)
    products = [(f"member_{m:03d}", data, False) for m, data in enumerate(fields if plot_members else fields[:1])]
    products += [("mean", fields.mean(0), False), ("stdev", fields.std(0), True)]
    for name, data, std in products:
        for c, variable in enumerate(variables):
            cmap = "magma" if std else ("RdBu_r" if variable in {"u10", "v10"} else "viridis")
            map_image(
                folder / "images" / name / f"{variable}.png",
                data[c],
                domain,
                f"{folder.name} · {name} · {variable}",
                cmap=cmap,
                limits=(std_limits if std else limits)[variable],
                units=UNITS.get(variable, ""),
            )
        if not std and {"u10", "v10"} <= set(variables):
            u, v = data[variables.index("u10")], data[variables.index("v10")]
            map_image(
                folder / "images" / name / "quiver.png",
                np.hypot(u, v),
                domain,
                f"{folder.name} · {name} · wind vectors",
                limits=limits["wind_speed"],
                units="m/s",
                vectors=(u, v),
            )


def render_single_fields(folder, fields, domain, variables, limits, source):
    """Render one stitched wind realization with generated-field colour scales."""
    folder = Path(folder)
    for c, variable in enumerate(variables):
        map_image(
            folder / f"{variable}.png",
            fields[c],
            domain,
            f"{folder.parent.parent.name} · {source} · {variable}",
            cmap="RdBu_r" if variable in {"u10", "v10"} else "viridis",
            limits=limits[variable],
            units=UNITS.get(variable, ""),
        )
    if {"u10", "v10"} <= set(variables):
        u, v = fields[variables.index("u10")], fields[variables.index("v10")]
        map_image(
            folder / "quiver.png",
            np.hypot(u, v),
            domain,
            f"{folder.parent.parent.name} · {source} · wind vectors",
            limits=limits["wind_speed"],
            units="m/s",
            vectors=(u, v),
        )
