"""Composable sample-dict transforms for the MetaZarrDataset pipeline.

Two transforms back the FM downscaler's preprocessing:

* **z-score normalization** — built from ``vernier/data/stats/stats_new.json`` (``_STATS_DEFAULT``) keyed by a
  dataset's ``name`` field, applied per variable with stock
  ``torchvision.transforms.v2.Normalize``. Tensors are ``(V, T, H, W)``; since v2
  normalizes the ``-3`` axis, we fold ``T`` into the batch dim (``movedim``)
  around the call. Exception: wind-component pairs (``_VECTOR_PAIRS``) are
  normalized isotropically — mean 0, shared std = max over the pair, per stats
  table — to preserve wind-vector geometry (see ``_mean_std``).

* **`StreamRandomCrop`** — a slicing-only multi-stream crop. The *target* stream
  (the one with ``target: true`` in the dataset config) is cropped to
  ``target_res_px``; every other stream is sliced to the smallest multiple of
  its patchify patch that still covers the same physical footprint (rounding
  **up**), so it stays patch-divisible without any resize. A hard error fires if
  that rounding distorts the footprint area beyond ``area_tol``. Matroshka
  (centroid-expanded fetch) is intentionally out of scope this round — all
  streams are assumed center-aligned over the same query window.

`validate_crop_geometry` cross-checks the derived per-stream slice sizes against
the model's fixed ``input_configs`` + patchify patches and quits early (with a
printed sizing table) on any mismatch.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
from torchvision.transforms import v2

_STATS_DEFAULT = Path(__file__).with_name("stats") / "stats_new.json"


# ---------------------------------------------------------------------------
# Normalization (stock v2.Normalize, T folded into batch)


# Wind-component pairs share one isotropic normalizer: mean forced to 0 (components
# are ~symmetric around zero) and std = max over the pair, so normalization preserves
# wind-vector geometry (direction, relative speed). The shared std is computed per
# stats table — in residual mode the pair shares the *residual* std (stations_residual),
# the HRRR conditioning stream the absolute hrrr_an std — keeping every stream ~unit
# variance and residual_to_absolute an exact inverse. Each pair is (zonal, meridional)
# and is treated independently: the tent-weighted station companions (``u10_tent``,
# ``v10_tent``; madis-isd-v2) get their own shared scale, never pooled with the box pair.
# Everything keyed on wind-component names (isotropy, const-scale check, flip sign
# rule) derives from this list.
_VECTOR_PAIRS = [("u10", "v10"), ("u10_tent", "v10_tent")]
_ZONAL_COMPONENTS = frozenset(a for a, _ in _VECTOR_PAIRS)  # negated by a horizontal (E–W) flip
_MERIDIONAL_COMPONENTS = frozenset(b for _, b in _VECTOR_PAIRS)  # negated by a vertical (N–S) flip


def _resolve_stats_node(all_stats: dict, name: str, path: Path) -> dict:
    """Resolve a stats ``name`` to its per-variable ``stats`` dict in either the hierarchical
    or the flat layout. Path forms (hierarchical ``stats_new.json``):

    * ``'<stream>'``                          → ``'<stream>/absolute'`` (bare → absolute)
    * ``'<stream>/absolute'``                 → absolute stats
    * ``'<stream>/residual/<source>/<method>'`` → residual stats (e.g. the residual_mode method)

    Back-compat fallbacks: a flat ``'<name>'`` table (old layout), or a ``'_legacy/<name>'``
    table (old flat tables parked under ``_legacy`` in the hierarchical file)."""
    if "/" in name:  # explicit hierarchical path — walk it
        node: object = all_stats
        for part in name.split("/"):
            if not (isinstance(node, dict) and part in node):
                raise KeyError(f"normalize: stats path {name!r} not resolvable in {path} (missing {part!r})")
            node = node[part]
        if not (isinstance(node, dict) and "stats" in node):
            raise KeyError(f"normalize: stats path {name!r} in {path} has no 'stats' node")
        return node["stats"]
    node = all_stats.get(name)
    if isinstance(node, dict):
        abs_node = node.get("absolute")
        if isinstance(abs_node, dict) and "stats" in abs_node:
            return abs_node["stats"]  # bare stream → its absolute table
        if "stats" in node:
            return node["stats"]  # already-flat (legacy-format) table
    legacy = all_stats.get("_legacy", {})
    if isinstance(legacy, dict) and name in legacy and "stats" in legacy[name]:
        return legacy[name]["stats"]  # old flat table parked under _legacy
    streams = sorted(k for k in all_stats if not k.startswith("_"))
    raise KeyError(f"normalize: stats name {name!r} not in {path} (streams {streams})")


def _parse_const_scales(name: str) -> dict[str, float]:
    """Parse a ``'const:t2m=3.0,td=4.0,u10=2.5,v10=2.5'`` stats name into ``{var: scale}``.

    The CONSTANT-scale residual normalizer (design: online-sim / mean-residual family):
    mean 0, std = the fixed physical scale per variable — a unit choice, not an estimate,
    so it never goes stale when the residual's source (raw forecast vs a learned mean μ)
    changes. Wind pairs must be given EQUAL scales (isotropy — preserves vector geometry
    and makes div/curl commute with normalization); enforced here. Derive defensible
    values with ``python -m vernier.data.derive_residual_scale``."""
    scales: dict[str, float] = {}
    for tok in name[len("const:") :].split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"normalize: const scale token {tok!r} is not 'var=scale' (in {name!r})")
        k, v = tok.split("=", 1)
        scales[k.strip()] = float(v)
    bad = [k for k, v in scales.items() if not v > 0]
    if bad:
        raise ValueError(f"normalize: const scales must be > 0; got {bad} in {name!r}")
    for a, b in _VECTOR_PAIRS:
        if a in scales and b in scales and scales[a] != scales[b]:
            raise ValueError(
                f"normalize: const scales for the wind pair ({a},{b}) must be equal "
                f"(isotropy); got {scales[a]} != {scales[b]} in {name!r}"
            )
    return scales


def _resolve_stats_path(stats_path: str | Path | None) -> Path:
    """`None` -> the bundled default; a bare file name (no directory part) that
    does not exist as given -> the same name inside the bundled stats dir
    (`vernier/data/stats/`), so configs can say `stats_path: stats_madis_isd_v2.json`
    without hard-coding a checkout path; anything else is used verbatim."""
    if not stats_path:
        return _STATS_DEFAULT
    p = Path(stats_path)
    if p.parent == Path(".") and not p.exists():
        cand = _STATS_DEFAULT.with_name(p.name)
        if cand.exists():
            return cand
    return p


def _mean_std(name: str, variables: list[str], stats_path: str | Path | None = None) -> tuple[list[float], list[float]]:
    """(mean, std) lists for ``variables`` resolved from ``name`` (see :func:`_resolve_stats_node`
    for the path scheme), with the vector-pair override applied. Single funnel for
    :func:`build_normalizers`, :func:`denormalize` and :func:`normalize_like` so forward and
    inverse agree.

    A ``'const:var=scale,...'`` name bypasses the stats file entirely: mean 0, std = the
    given fixed physical scale (see :func:`_parse_const_scales`)."""
    if name.startswith("const:"):
        scales = _parse_const_scales(name)
        missing = [v for v in variables if v not in scales]
        if missing:
            raise KeyError(f"normalize: variables {missing} missing from const scales (have {sorted(scales)})")
        return [0.0] * len(variables), [scales[v] for v in variables]
    path = _resolve_stats_path(stats_path)
    with open(path) as f:
        all_stats = json.load(f)
    stats = _resolve_stats_node(all_stats, name, path)
    missing = [v for v in variables if v not in stats]
    if missing:
        raise KeyError(f"normalize: variables {missing} missing from stats[{name!r}] (have {sorted(stats)})")
    mean = {v: float(stats[v]["mean"]) for v in variables}
    std = {v: float(stats[v]["std"]) for v in variables}
    for a, b in _VECTOR_PAIRS:
        if a in stats and b in stats:  # shared scale even if only one component is used
            s = max(float(stats[a]["std"]), float(stats[b]["std"]))
            for v in (a, b):
                if v in mean:
                    mean[v], std[v] = 0.0, s
    return [mean[v] for v in variables], [std[v] for v in variables]


def rescale_factors(
    src_name: str, dst_name: str, variables: list[str], stats_path: str | Path | None = None
) -> tuple[list[float], list[float]]:
    """Per-variable ``(scale, offset)`` converting a z-scored tensor from the ``src_name``
    stats table into the ``dst_name`` table's z-space: ``v_dst = v_src·scale + offset`` with
    ``scale = σ_src/σ_dst`` and ``offset = (μ_src − μ_dst)/σ_dst`` (exactly 0 for wind pairs —
    the isotropic funnel zeroes their means). Used to land the SIMS residual target in the
    MODEL's (station-residual) z-units before it enters any loss: with per-source stats
    tables (σ_station ≈ 2·σ_sims) a raw insert silently demands 2× the physical texture."""
    m_src, s_src = _mean_std(src_name, variables, stats_path)
    m_dst, s_dst = _mean_std(dst_name, variables, stats_path)
    scale = [a / b for a, b in zip(s_src, s_dst)]
    offset = [(ma - mb) / b for ma, mb, b in zip(m_src, m_dst, s_dst)]
    return scale, offset


def channel_vars(child) -> dict[str, list[str]]:
    """``{output_key: per-channel variable names}`` for a gridded child. Equal to its
    ``data_vars`` except for a ForecastZarrDataset with ``lead_offsets``, whose frames are
    stacked along the channel axis offset-major: the variable list repeats once per offset
    (so per-channel normalization stats and the u10/v10 sign-flip indices line up)."""
    reps = len(getattr(child, "lead_offsets", None) or []) or 1
    return {k: list(v) * reps for k, v in child.data_vars.items()}


def build_normalizers(
    name: str, data_vars: dict[str, list[str]], stats_path: str | Path | None = None
) -> dict[str, v2.Normalize]:
    """Per output-key ``v2.Normalize`` built from ``stats[name]["stats"]``.

    ``data_vars`` maps each output key to its ordered variable list (the tensor's
    channel order). Raises with a clear message if the name or any variable is
    absent from the stats file.
    """
    return {key: v2.Normalize(*_mean_std(name, variables, stats_path)) for key, variables in data_vars.items()}


def apply_normalize(t: torch.Tensor, normalizer: v2.Normalize) -> torch.Tensor:
    """Apply ``v2.Normalize`` to a ``(V, T, H, W)`` tensor by folding ``T`` into
    the batch dim so v2 normalizes the variable axis."""
    x = t.movedim(1, 0).contiguous().float()  # (T, V, H, W) — V is now the -3 channel axis
    x = normalizer(x)
    return x.movedim(0, 1)  # back to (V, T, H, W)


def denormalize(
    t: torch.Tensor, name: str, variables: list[str], stats_path: str | Path | None = None, *, dim: int = 0
) -> torch.Tensor:
    """Inverse z-score (for de-normalizing model output at inference/metrics).

    ``dim`` is the variable axis: ``0`` for the dataloader's ``(V, T, H, W)``
    samples, ``1`` for batched ``(B, C, T, H, W)`` validation tensors. Stats are
    placed on ``t``'s device so it works on CPU and CUDA."""
    mean, std = _mean_std(name, variables, stats_path)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=t.device)
    std_t = torch.tensor(std, dtype=torch.float32, device=t.device)
    view = [1] * t.ndim
    view[dim] = len(variables)
    return t.float() * std_t.reshape(view) + mean_t.reshape(view)


def elevation_to_normals(elev: torch.Tensor, *, std: float = 1.0, grid_res_m: float = 100.0) -> torch.Tensor:
    """Differentiable upward unit surface normal ``(e, n, up)`` from an elevation
    channel — the torch analog of :mod:`vernier.data.derived`'s slope/aspect normals,
    via central differences (replicate-padded edges) on the model grid.

    ``elev`` is ``(..., 1, T, H, W)`` with W ascending EAST and H ascending NORTH
    (the datasets' normalized orientation). ``std`` is the z-score scale of the
    elevation channel: the physical gradient is ``std × normalized gradient``
    (the mean offset drops out under differentiation), so the decode works
    directly on z-scored elevation. Returns ``(..., 3, T, H, W)`` unit normals
    ``n = (-zx, -zy, 1) / sqrt(zx² + zy² + 1)`` — bounded, unit-norm, exactly
    the encoding of the stored ``normal_e/n/up`` channels."""
    *lead, c, t, h, w = elev.shape
    if c != 1:
        raise ValueError(f"elevation_to_normals: expected a single elevation channel, got C={c}")
    z = elev.reshape(-1, 1, h, w).float() * float(std)  # T folded into batch; physical up to an offset
    zp = torch.nn.functional.pad(z, (1, 1, 1, 1), mode="replicate")
    zx = (zp[..., 1:-1, 2:] - zp[..., 1:-1, :-2]) / (2.0 * grid_res_m)
    zy = (zp[..., 2:, 1:-1] - zp[..., :-2, 1:-1]) / (2.0 * grid_res_m)
    inv = torch.rsqrt(zx * zx + zy * zy + 1.0)
    n = torch.cat([-zx * inv, -zy * inv, inv], dim=1)  # (N, 3, H, W)
    return n.reshape(*lead, t, 3, h, w).movedim(-3, -4)


def denormalize_subset(
    t: torch.Tensor,
    name: str,
    variables: list[str],
    normalize_vars: list[str] | None,
    stats_path: str | Path | None = None,
) -> torch.Tensor:
    """Inverse of :class:`MetaNormalize`'s ``normalize_vars`` subset mode on a
    ``(V, T, H, W)`` sample: de-z-score only the listed channels (``None`` →
    all), leave the rest untouched (e.g. terrain's raw unit normals)."""
    nv = list(variables) if normalize_vars is None else [v for v in variables if v in normalize_vars]
    if not nv:
        return t.float()
    idx = [variables.index(v) for v in nv]
    out = t.float().clone()
    out[idx] = denormalize(out[idx], name, nv, stats_path, dim=0)
    return out


def normalize_like(
    t: torch.Tensor, name: str, variables: list[str], stats_path: str | Path | None = None, *, dim: int = 0
) -> torch.Tensor:
    """Forward z-score ``(x - mean) / std`` — the inverse of :func:`denormalize`,
    batched + device-safe. ``dim`` is the variable axis (0 for ``(V,T,H,W)``, 1 for
    ``(B,C,T,H,W)``). Used to re-express a de-residualized **physical** field in
    normalized units (e.g. eval in normalized-absolute space)."""
    mean, std = _mean_std(name, variables, stats_path)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=t.device)
    std_t = torch.tensor(std, dtype=torch.float32, device=t.device)
    view = [1] * t.ndim
    view[dim] = len(variables)
    return (t.float() - mean_t.reshape(view)) / std_t.reshape(view)


# ---------------------------------------------------------------------------
# Meta-level transforms (composed pipeline on the assembled sample dict)


class Compose:
    """Apply an ordered list of sample-dict transforms (normalize -> crop, etc.).

    A tiny dict-in/dict-out chain — not ``torchvision.transforms.v2.Compose``,
    which assumes image/tensor args rather than the named-stream sample dict the
    MetaZarrDataset emits."""

    def __init__(self, transforms: list):
        self.transforms = list(transforms)

    def __call__(self, sample: dict) -> dict:
        for t in self.transforms:
            sample = t(sample)
        return sample


class MetaNormalize:
    """Meta-level z-score. Loops over the MetaZarrDataset's sub-datasets and, for
    each child flagged ``normalize: true``, applies stock ``v2.Normalize`` to the
    output keys it contributes — stats keyed by the child's ``name`` in
    ``stats.json``, variable order from the child's ``data_vars`` (gridded) or
    ``variables`` (stations). The station mask key is never normalized.

    A child's ``normalize_vars`` restricts the z-score to that subset of its
    variables: the rest get identity (mean 0, std 1) slots — and need no
    stats.json entry — so e.g. terrain z-scores elevation while its unit
    surface normals pass through raw.

    This replaces per-child normalization: children emit raw tensors and all
    transforms compose at the meta level (``normalize -> [residual] -> crop``).
    Normalizers are built once at construction; ``__call__`` only applies them.
    """

    def __init__(self, datasets: dict, stats_path: str | Path | None = None, halo_keys: tuple[str, ...] = ()):
        # ``halo_keys``: keys whose ``<key>_halo`` margin patch (StreamRandomCrop ``halo_keys``, e.g.
        # the terrain under prior.terrain_halo) is z-scored with the key's own normalizer, so the
        # halo is in the same units as its core whichever side of the crop this stage runs on.
        # (The registered HRRR ``<key>_halo`` patches are NOT listed: they stay raw physical.)
        self.halo_keys = tuple(halo_keys)
        self.normalizers: dict[str, v2.Normalize] = {}
        for _name, ds in datasets.items():
            if not getattr(ds, "normalize", False):
                continue
            if hasattr(ds, "dense_keys"):  # StationDataset: only the dense value key
                data_vars = {ds.dense_keys[0]: list(ds.variables)}
            else:  # ZarrDataset: each data_vars group is one output key (lead-offset frames repeat it)
                data_vars = channel_vars(ds)
            child_stats = getattr(ds, "stats_path", None) or stats_path
            nv = getattr(ds, "normalize_vars", None)
            if nv is None:
                self.normalizers.update(build_normalizers(ds.name, data_vars, child_stats))
                continue
            # Subset mode: stats looked up only for the listed vars; the rest
            # get identity slots so one v2.Normalize still covers the tensor.
            for key, variables in data_vars.items():
                sub = [v for v in variables if v in nv]
                lut = dict(zip(sub, zip(*_mean_std(ds.name, sub, child_stats))))
                mean, std = zip(*[lut.get(v, (0.0, 1.0)) for v in variables])
                self.normalizers[key] = v2.Normalize(mean=list(mean), std=list(std))

    def __call__(self, sample: dict) -> dict:
        for key, norm in self.normalizers.items():
            t = sample.get(key)
            if torch.is_tensor(t):
                sample[key] = apply_normalize(t, norm)
            if key in self.halo_keys and torch.is_tensor(th := sample.get(f"{key}_halo")):
                sample[f"{key}_halo"] = apply_normalize(th, norm)
        return sample


def _upsample_hw(t: torch.Tensor, hw: tuple[int, int], mode: str = "nearest") -> torch.Tensor:
    """Spatially upsample the last two dims of ``t`` to ``hw``, preserving every
    leading dim. ``mode='nearest'`` is the vanilla block-replication upsample
    (each coarse cell copied across its fine block); ``'bilinear'`` interpolates
    smoothly; ``'bicubic'`` is the higher-order smooth (cubic-convolution) lift
    that removes the block edges entirely (may slightly overshoot the input range
    near sharp gradients — fine for a residual baseline). Shape-agnostic — works
    for ``(V, T, h, w)`` samples and ``(B, C, T, h, w)`` batches alike
    (interpolation is per-plane independent, so every leading dim is just folded
    into the batch with C=1). Shared by the forward residual and its inverse so
    the two stay consistent."""
    if mode not in ("nearest", "bilinear", "bicubic"):
        raise ValueError(f"upsample mode must be 'nearest', 'bilinear', or 'bicubic', got {mode!r}")
    *lead, h, w = t.shape
    kw = (
        {} if mode == "nearest" else {"align_corners": False}
    )  # nearest rejects align_corners; bilinear/bicubic take it
    up = torch.nn.functional.interpolate(t.float().reshape(-1, 1, h, w), size=tuple(hw), mode=mode, **kw)
    return up.reshape(*lead, *tuple(hw))


def lift_halo(patch: torch.Tensor, halo: int, hw: tuple[int, int], mode: str = "bicubic") -> torch.Tensor:
    """Lift a coarse patch WITH a ``halo``-cell margin onto the ``hw`` fine grid that its CORE
    (the patch minus the halo) covers exactly. Sample positions are those of
    ``_upsample_hw(core, hw, mode)`` (align_corners=False: fine pixel ``c`` sits at core cell
    ``(c + 0.5) * n / W - 0.5``), so in the interior the two are identical; near the edges the
    interpolation reads the real halo cells instead of replicating the core's edge (what a
    bare-core upsample does). ``patch`` is ``(..., n_r + 2*halo, n_c + 2*halo)``."""
    if mode not in ("nearest", "bilinear", "bicubic"):
        raise ValueError(f"lift_halo mode must be 'nearest', 'bilinear', or 'bicubic', got {mode!r}")
    *lead, nr_h, nc_h = patch.shape
    n_r, n_c = nr_h - 2 * halo, nc_h - 2 * halo
    if n_r <= 0 or n_c <= 0:
        raise ValueError(f"lift_halo: patch {nr_h}x{nc_h} too small for halo={halo}")
    h_out, w_out = int(hw[0]), int(hw[1])
    dev = patch.device
    ur = (torch.arange(h_out, device=dev, dtype=torch.float64) + 0.5) * n_r / h_out - 0.5 + halo
    uc = (torch.arange(w_out, device=dev, dtype=torch.float64) + 0.5) * n_c / w_out - 0.5 + halo
    gy = (2.0 * ur / max(nr_h - 1, 1) - 1.0).to(torch.float32)
    gx = (2.0 * uc / max(nc_h - 1, 1) - 1.0).to(torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2) as (x, y)
    flat = patch.float().reshape(1, -1, nr_h, nc_h)
    out = torch.nn.functional.grid_sample(flat, grid, mode=mode, padding_mode="border", align_corners=True)
    return out.reshape(*lead, h_out, w_out)


def register_coarse(
    v: torch.Tensor,
    coarse_geo: torch.Tensor,
    target_geo: torch.Tensor,
    *,
    i: int,
    j: int,
    th: int,
    tw: int,
    n_r: int,
    n_c: int,
    halo: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resample a coarse fetch ``v`` ``(..., h, w)`` onto an ``(n_r + 2*halo) x (n_c + 2*halo)``
    grid ALIGNED with the target crop: the core ``n_r x n_c`` cells tile the crop footprint
    exactly (cell size = footprint / n), the halo extends it by whole cells. ``bilinear`` (default)
    reproduces smooth trends exactly; bicubic (a=-0.75) is not linear-exact and would stack a
    second interpolation error on top of the lift's. Geometry from the
    ``__geo`` tensors (``[x_first, y_first, dx, dy]``: first cell / pixel CENTRE relative to the
    fetch centroid, row 0 = south, and the spacings) — the target's describes its fetch raster,
    ``i``/``j``/``th``/``tw`` its crop box. Values come from interpolating the native cells at
    the registered cell centres (``mode``), so the patch is positioned to sub-cell accuracy."""
    gx0, gy0, gdx, gdy = (float(a) for a in target_geo)
    cx0, cy0, cdx, cdy = (float(a) for a in coarse_geo)
    x_lo = gx0 + (j - 0.5) * gdx  # crop footprint's lower-left EDGE (relative metres)
    y_lo = gy0 + (i - 0.5) * gdy
    dxr, dyr = tw * gdx / n_c, th * gdy / n_r  # registered cell size
    kx = torch.arange(-halo, n_c + halo, dtype=torch.float64)
    ky = torch.arange(-halo, n_r + halo, dtype=torch.float64)
    ux = (x_lo + (kx + 0.5) * dxr - cx0) / cdx  # native (fractional) cell index
    uy = (y_lo + (ky + 0.5) * dyr - cy0) / cdy
    h, w = int(v.shape[-2]), int(v.shape[-1])
    need = 1.0 if mode == "bicubic" else 0.0  # bicubic reads one native cell beyond each side
    if (
        float(ux.min()) < need
        or float(ux.max()) > w - 1 - need - 1e-9
        or float(uy.min()) < need
        or float(uy.max()) > h - 1 - need - 1e-9
    ):
        raise ValueError(
            f"StreamRandomCrop/register_coarse: registered grid (native idx x {float(ux.min()):.2f}..{float(ux.max()):.2f}, "
            f"y {float(uy.min()):.2f}..{float(uy.max()):.2f}) leaves the {h}x{w} coarse fetch — widen its fetch "
            "(hrrr_registered sets the coarse matroshka factor)."
        )
    gx = (2.0 * ux / (w - 1) - 1.0).to(torch.float32)
    gy = (2.0 * uy / (h - 1) - 1.0).to(torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)
    flat = v.float().reshape(1, -1, h, w)
    out = torch.nn.functional.grid_sample(flat, grid, mode=mode, padding_mode="border", align_corners=True)
    return out.reshape(*v.shape[:-2], n_r + 2 * halo, n_c + 2 * halo)


def _keys_cubic_weights(u: torch.Tensor, n: int, a: float = -0.5) -> torch.Tensor:
    """``(len(u), n)`` Keys cubic-convolution weights at fractional indices ``u`` of an ``n``-cell
    axis. ``a = -0.5`` reproduces linear and quadratic fields exactly (torch's bicubic uses -0.75,
    which is not linear-exact). The caller keeps every ``u`` at least one cell inside the axis."""
    i0 = torch.floor(u)
    m = torch.zeros(len(u), n, dtype=torch.float64)
    rows = torch.arange(len(u))
    for o in (-1, 0, 1, 2):
        t = (u - (i0 + o)).abs()
        near = (a + 2) * t**3 - (a + 3) * t**2 + 1
        far = a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
        w = torch.where(t <= 1, near, torch.where(t < 2, far, torch.zeros_like(t)))
        m.index_put_((rows, (i0 + o).long()), w, accumulate=True)
    return m


def sample_native(
    v: torch.Tensor,
    coarse_geo: torch.Tensor,
    target_geo: torch.Tensor,
    *,
    i: int,
    j: int,
    th: int,
    tw: int,
) -> torch.Tensor:
    """Sample a coarse fetch ``v`` ``(..., h, w)`` ONCE at the target crop's pixel centres:
    ``(..., th, tw)`` on the target grid. This is the single-step HRRR lift (``hrrr_lift:
    single_step``): no intermediate registered cells, so no second interpolation, and a pixel's
    value depends only on where it is, not on where the crop landed. Separable Keys cubic
    (a = -0.5, exact on linear fields). Geometry as in :func:`register_coarse` (``__geo``
    tensors, row 0 = south). A missing native cell makes the output NaN wherever it is in the
    4 x 4 support, as ``grid_sample`` would; other cells stay finite."""
    gx0, gy0, gdx, gdy = (float(a) for a in target_geo)
    cx0, cy0, cdx, cdy = (float(a) for a in coarse_geo)
    px = gx0 + (j + torch.arange(tw, dtype=torch.float64)) * gdx  # crop pixel centres (relative m)
    py = gy0 + (i + torch.arange(th, dtype=torch.float64)) * gdy
    ux, uy = (px - cx0) / cdx, (py - cy0) / cdy  # native (fractional) cell index
    h, w = int(v.shape[-2]), int(v.shape[-1])
    if float(ux.min()) < 1.0 or float(ux.max()) >= w - 2 or float(uy.min()) < 1.0 or float(uy.max()) >= h - 2:
        raise ValueError(
            f"StreamRandomCrop/sample_native: crop pixels (native idx x {float(ux.min()):.2f}..{float(ux.max()):.2f}, "
            f"y {float(uy.min()):.2f}..{float(uy.max()):.2f}) leave the {h}x{w} coarse fetch's cubic support — widen "
            "its fetch (hrrr_registered sets the coarse matroshka factor)."
        )
    mx, my = _keys_cubic_weights(ux, w), _keys_cubic_weights(uy, h)
    x = v.double()
    bad = ~torch.isfinite(x)
    out = torch.einsum("ah,...hw,bw->...ab", my, torch.where(bad, torch.zeros_like(x), x), mx)
    if bool(bad.any()):
        reach = torch.einsum("ah,...hw,bw->...ab", (my != 0).double(), bad.double(), (mx != 0).double())
        out = torch.where(reach > 0, torch.full_like(out, float("nan")), out)
    return out.float()


def lift_reach(lift: Callable[[torch.Tensor], torch.Tensor], miss: torch.Tensor) -> torch.Tensor:
    """``miss`` ``(..., h, w)`` (1 = missing coarse cell) lifted through the separable ``lift`` with
    ABSOLUTE weights: exactly 0 where no missing cell is in a fine cell's kernel support, > 0 where
    one is. The signed ``lift(finite) >= 1`` is not a support test: a missing cell under a negative
    bicubic lobe pushes it ABOVE 1. The per-axis weights come from lifting one-hot rows / columns
    (the other axis sums to 1), as :func:`sample_native` builds its NaN reach."""
    h, w = int(miss.shape[-2]), int(miss.shape[-1])
    eye_r = torch.eye(h, device=miss.device)[:, :, None].expand(h, h, w)  # plane k: coarse row k
    eye_c = torch.eye(w, device=miss.device)[:, None, :].expand(w, h, w)  # plane k: coarse column k
    my = lift(eye_r)[:, :, 0].abs().double()  # (h, H): |weight| of coarse row k at fine row y
    mx = lift(eye_c)[:, 0, :].abs().double()  # (w, W)
    return torch.einsum("hy,...hw,wx->...yx", my, miss.double(), mx)


_FILL_INTERP = {"nn": "nearest", "nearest": "nearest", "bilinear": "bilinear", "bicubic": "bicubic"}


def parse_unsup_fill(spec: str) -> tuple[str, str | None, float]:
    """Parse a ``residual_unsup_fill`` spec into ``(kind, interp, sign)``.

    Station-kernel fills (both use the ``kernel_bw`` reach + ``kernel_coarse`` downsample):

    * ``stn_kernel`` — HRRR-FREE long-tailed (Cauchy) kernel blend of the station RESIDUALS
      directly. The good performer / the viz "stn_kernel (long-tail)" row. Returned in physical-
      residual units; the NW blend is an affine-equivariant weighted mean, so MetaNormalize yields
      the kernel blend of the *normalized* station residuals. No interp / sign. **Station cells keep
      the exact obs residual** (the caller's ``where(mask, resid, fill)`` — the kernel only fills the
      gaps). Legacy alias: ``resid_kernel``.
    * ``residual_kernel[_<nn|bilinear|bicubic>]`` — LEGACY "downscaling" prior (kept for now, not
      really used): kernel-interpolate the station OBS and difference against HRRR upsampled with
      ``interp`` (default ``bicubic``). Off-station it reduces to ~ -(HRRR anomaly). Legacy alias:
      ``station_kernel_<interp>``.

    NB the names are close but DISTINCT: ``stn_kernel`` (== legacy ``resid_kernel``) blends the
    residuals; ``residual_kernel`` is the obs-interp − HRRR variant.

    Other kinds — ``interp`` in {nn, bilinear, bicubic}, ``_negative`` flips the sign (abs/normed):

    * ``zero`` (default) — residual 0.
    * ``abs_*`` — ±HRRR (physical), z-scored by the residual stats. ``abs_nn_negative`` == the
      legacy ``raw`` ``-HRRR`` fill (the pre-fix bug).
    * ``normed_*`` — ±(HRRR anomaly): HRRR z-scored by its OWN stats.
    * ``resid_rbf[_cov|_drift]`` — HRRR-FREE RBF / kriging of the station RESIDUALS (exact at the
      stations, decays to 0). Terrain mode in the ``interp`` slot: none / cov / drift.

    ``'raw'`` is kept as the back-compat alias for ``abs_nn_negative``.
    """
    if spec in ("zero", "raw"):
        return ("zero", None, 1.0) if spec == "zero" else ("abs", "nearest", -1.0)
    if spec in ("stn_kernel", "resid_kernel"):  # resid_kernel = legacy alias for the long-tail station kernel
        return ("stn_kernel", None, 1.0)
    if spec == "resid_rbf" or spec.startswith("resid_rbf_"):
        # RBF / kriging of the station RESIDUALS. Terrain mode rides in the `interp` slot:
        # resid_rbf -> "none" (spatial), resid_rbf_cov -> COVARIANCE, resid_rbf_drift -> MEAN.
        m = spec[len("resid_rbf") :].lstrip("_") or "none"
        if m not in ("none", "cov", "drift"):
            raise ValueError(f"residual_unsup_fill: bad rbf mode in {spec!r}; want resid_rbf[_cov|_drift]")
        return ("resid_rbf", m, 1.0)
    if spec == "residual_kernel" or spec.startswith("residual_kernel_") or spec.startswith("station_kernel_"):
        # obs-interp − HRRR (legacy). Bare `residual_kernel` -> bicubic; the old `station_kernel_<interp>`
        # and the new `residual_kernel_<interp>` both carry the HRRR upsample method.
        if spec.startswith("station_kernel_"):
            interp = spec[len("station_kernel_") :]
        elif spec.startswith("residual_kernel_"):
            interp = spec[len("residual_kernel_") :]
        else:
            interp = "bicubic"
        if interp not in _FILL_INTERP:
            raise ValueError(
                f"residual_unsup_fill: bad interp in {spec!r}; want residual_kernel[_{{nn,bilinear,bicubic}}]"
            )
        return "residual_kernel", _FILL_INTERP[interp], 1.0
    sign, body = 1.0, spec
    if body.endswith("_negative"):
        sign, body = -1.0, body[: -len("_negative")]
    kind, _, interp = body.partition("_")
    if kind not in ("abs", "normed") or interp not in _FILL_INTERP:
        raise ValueError(
            f"residual_unsup_fill: unknown spec {spec!r}; expected 'zero', "
            "'{abs,normed}_{nn,bilinear,bicubic}[_negative]', 'stn_kernel', "
            "'residual_kernel[_{nn,bilinear,bicubic}]', or 'resid_rbf[_cov|_drift]'"
        )
    return kind, _FILL_INTERP[interp], sign


def _kernel_obs_interp(
    values: torch.Tensor, mask: torch.Tensor, bw_frac: float = 0.15, coarse: int = 4
) -> torch.Tensor:
    """Long-tailed (Cauchy ``1/(1 + r²/bw²)``) Nadaraya-Watson interpolation of ``values`` at
    the True cells of ``mask``, over every ``(V, T)`` plane of a ``(V, T, H, W)`` tensor.

    The blend ``num/den`` (``num = K*values·mask``, ``den = K*mask``) is a pair of
    convolutions, computed by **zero-padded FFT** (linear -> true distances, no wraparound)
    on a ``coarse``×-downsampled grid then bilinear-upsampled — O(HW/coarse² · log) and
    station-count independent. The obs field is smooth and the kernel wide, so coarse=4 matches
    full-res to ~1% (and is ~6× faster: loop-ready). ``coarse=1`` is exact full resolution.
    """
    fn = torch.nn.functional
    v, t, h, w = values.shape
    mf = mask.to(values.dtype)
    bw2 = (bw_frac * max(h, w)) ** 2
    f = max(1, int(coarse))
    if f > 1:
        vc = fn.avg_pool2d((values * mf).reshape(v * t, 1, h, w), f)  # f² scaling cancels in num/den
        mc = fn.avg_pool2d(mf.reshape(v * t, 1, h, w), f)
        bw2 = bw2 / f**2
    else:
        vc, mc = (values * mf).reshape(v * t, 1, h, w), mf.reshape(v * t, 1, h, w)
    hc, wc = vc.shape[-2:]
    hp, wp = 2 * hc, 2 * wc
    dev = values.device  # device-parameterized so the in-step (GPU) mean_residual fill works too
    ay = (torch.arange(hp, device=dev) - hc).to(values.dtype)
    ax = (torch.arange(wp, device=dev) - wc).to(values.dtype)
    kf = torch.fft.rfft2(torch.fft.ifftshift(1.0 / (1.0 + (ay[:, None] ** 2 + ax[None, :] ** 2) / bw2)))
    vp = torch.zeros(v * t, 1, hp, wp, dtype=values.dtype, device=dev)
    vp[..., :hc, :wc] = vc
    mp = torch.zeros(v * t, 1, hp, wp, dtype=values.dtype, device=dev)
    mp[..., :hc, :wc] = mc
    num = torch.fft.irfft2(torch.fft.rfft2(vp) * kf, (hp, wp))[..., :hc, :wc]
    den = torch.fft.irfft2(torch.fft.rfft2(mp) * kf, (hp, wp))[..., :hc, :wc]
    obs = num / (den + 1e-3)
    if f > 1:
        obs = fn.interpolate(obs, size=(h, w), mode="bilinear", align_corners=False)
    return obs.reshape(v, t, h, w)


def _rbf_krige_fill(
    values: torch.Tensor,
    mask: torch.Tensor,
    terrain: torch.Tensor | None = None,
    bw_frac: float = 0.15,
    mode: str = "none",
    terrain_bw: float = 1.0,
    jitter: float = 1e-6,
    coarse: int = 4,
) -> torch.Tensor:
    """Gaussian-RBF interpolation (== simple kriging: zero-mean prior, ~zero nugget) of ``values``
    at the True cells of ``mask``, over every ``(V, T)`` plane of a ``(V, T, H, W)`` tensor.

    Exact at the stations and **decays to 0** away from them (``none``/``cov``), or to the terrain
    trend (``drift``). RBF interpolation is kriging: the weights solve ``(K_ss + jitter·I) w = v``
    and the field is ``K_gs @ w`` — identical to the simple-kriging posterior mean with ``K`` as the
    covariance and ``jitter`` as the nugget. Everything is computed in ``values``' own units, so when
    ``values`` is the station RESIDUAL the regression/kriging happen in **residual space**.

    ``terrain`` is ``(Ct, H, W)`` covariates (e.g. elevation + 3 surface normals), z-scored per
    channel inside. Modes:

    * ``none``  — spatial Gaussian kernel ``exp(-‖Δxy‖² / 2σ²)``, ``σ = bw_frac·max(H,W)`` px.
    * ``cov``   — spatial × terrain kernel ``·exp(-‖Δterr‖² / 2·terrain_bw²)``; reach follows terrain
      similarity yet the field still ``->0`` far from any station (prior mean 0).
    * ``drift`` — ridge-regress ``values`` on ``[1, terrain]`` (the kriging MEAN) then krige the
      spatial residual; reverts to the fitted terrain trend far from stations (external-drift kriging).
      ``jitter`` is also applied (scaled) to the trend ridge, so it shrinks BOTH the kriged anomaly
      and the trend toward 0 — i.e. cranking ``jitter`` pulls drift toward the residual-zero prior,
      exactly like ``none``/``cov`` (whose prior mean is already 0). Default tiny ``jitter`` ⇒ the
      trend is unregularized and drift reverts to the terrain trend.

    The N×N solve uses full-res station coords; the field is evaluated on a ``coarse``-downsampled grid
    then bilinear-upsampled (smooth field — same speed trick as :func:`_kernel_obs_interp`). Station
    cells are kept exact by the caller's ``where(mask, resid, fill)``, so ``coarse`` only smooths the
    off-station gap fill.
    """
    fn = torch.nn.functional
    v, t, h, w = values.shape
    dty = values.dtype
    dev = values.device  # device-parameterized so the in-step (GPU) mean_residual fill works too
    sig2 = (bw_frac * max(h, w)) ** 2
    tb2 = float(terrain_bw) ** 2
    f = max(1, int(coarse))
    hc, wc = max(1, h // f), max(1, w // f)
    # coarse-cell centres in full-res pixel coords (matches station integer cell indices for f=1)
    gy = torch.arange(hc, dtype=dty, device=dev) * f + (f - 1) / 2
    gx = torch.arange(wc, dtype=dty, device=dev) * f + (f - 1) / 2
    gyx = torch.stack(torch.meshgrid(gy, gx, indexing="ij"), -1).reshape(-1, 2)  # (HWc, 2)
    terr_z: torch.Tensor | None = None
    terr_c: torch.Tensor | None = None
    if terrain is not None and mode != "none":
        tr = terrain.to(dty)  # (Ct, H, W)
        terr_z = (tr - tr.mean((-2, -1), keepdim=True)) / tr.std((-2, -1), keepdim=True).clamp(min=1e-6)
        pooled = fn.avg_pool2d(terr_z.unsqueeze(0), f)[0] if f > 1 else terr_z
        terr_c = pooled.reshape(terr_z.shape[0], -1).T  # (HWc, Ct) terrain at the eval grid
    out = torch.zeros_like(values)
    for vi in range(v):
        mvi = min(vi, mask.shape[0] - 1)
        for ti in range(t):
            m = mask[mvi, ti].bool()
            if not bool(m.any()):
                continue
            sidx = m.nonzero(as_tuple=False)  # (N, 2) station (y, x) cell indices
            scoord = sidx.to(dty)
            sval = values[vi, ti][m]  # (N,) station values (residual space)
            n = sidx.shape[0]
            st = terr_z[:, sidx[:, 0], sidx[:, 1]].T if terr_z is not None else None  # (N, Ct)
            trend_s = trend_g = None
            if mode == "drift" and st is not None and terr_c is not None and n >= st.shape[1] + 2:
                X = torch.cat([torch.ones(n, 1, dtype=dty, device=dev), st], 1)  # (N, 1+Ct)
                # Ridge on the trend coefficients: a 1e-3 floor just conditions the solve, while the
                # `jitter`-scaled, per-column term shrinks the trend toward 0 in lockstep with the
                # kriging nugget below. So cranking `jitter` pulls the WHOLE drift field toward the
                # residual-zero prior (not merely toward the terrain trend) — making jitter's meaning
                # uniform across none/cov/drift. At the default tiny jitter the trend is essentially
                # unregularized, so drift still reverts to the terrain trend far from the stations.
                xtx = X.T @ X
                beta = torch.linalg.solve(xtx + torch.diag(1e-3 + jitter * torch.diagonal(xtx)), X.T @ sval)
                trend_s = X @ beta
                trend_g = torch.cat([torch.ones(gyx.shape[0], 1, dtype=dty, device=dev), terr_c], 1) @ beta
            r = sval - trend_s if trend_s is not None else sval  # spatial residual to krige
            kss = torch.exp(-(torch.cdist(scoord, scoord) ** 2) / (2 * sig2))
            kgs = torch.exp(-(torch.cdist(gyx, scoord) ** 2) / (2 * sig2))
            if mode == "cov" and st is not None and terr_c is not None:
                kss = kss * torch.exp(-(torch.cdist(st, st) ** 2) / (2 * tb2))
                kgs = kgs * torch.exp(-(torch.cdist(terr_c, st) ** 2) / (2 * tb2))
            wts = torch.linalg.solve(kss + jitter * torch.eye(n, dtype=dty, device=dev), r)
            fld = kgs @ wts
            if trend_g is not None:
                fld = fld + trend_g
            fld = fld.reshape(1, 1, hc, wc)
            out[vi, ti] = (
                fn.interpolate(fld, size=(h, w), mode="bilinear", align_corners=False)[0, 0] if f > 1 else fld[0, 0]
            )
    return out


class ResidualTransform:
    """Turn the target into a residual ``obs - HRRR`` on RAW streams, with a configurable
    fill for the **unsupervised** (no-station) cells.

    Runs **before** ``MetaNormalize`` (physical units), so the residual is physical and
    ``MetaNormalize`` then z-scores it with the residual stats (the loader points the
    target child's ``name`` at ``stations_residual``). HRRR is upsampled to the target
    grid and subtracted channel-aligned; the HRRR conditioning stream is left untouched.

    ``mode`` selects the baseline upsample for the residual at SUPERVISED cells: ``'nearest'``
    (default) is the vanilla block-replication baseline — each fine cell's residual is taken
    against its enclosing HRRR cell, which makes the inverse (:func:`residual_to_absolute`)
    cell-exact on a shared grid; ``'bilinear'`` and ``'bicubic'`` use a smooth baseline (no
    block edges; ``'bicubic'`` is the higher-order smooth lift). The inverse stays exact for
    any mode as long as the SAME mode is used both ways (recorded in ``meta['residual_mode']``).

    ``masked_fill`` (needs ``mask_key``) sets the value at the no-station cells, where the
    dense target is a 0.0 fill so the raw ``0 - HRRR`` would be a HRRR-shaped junk fill:

    * ``'zero'`` (default) — residual 0 (obs == HRRR background; bounded, the fix).
    * ``'abs_<nn|bilinear|bicubic>[_negative]'`` — ±HRRR (physical, z-scored by the
      residual stats). ``abs_nn_negative`` is the legacy ``-HRRR`` fill (the pre-fix bug).
    * ``'normed_<nn|bilinear|bicubic>[_negative]'`` — ±(HRRR anomaly): HRRR z-scored by its
      OWN (``hrrr_stats_name``) stats — a bounded, smooth, structured prior in residual
      space. Needs ``variables`` for the per-channel stats lookup.
    * ``'stn_kernel'`` — HRRR-FREE long-tailed (Cauchy) kernel blend of the station RESIDUALS
      directly (``kernel_bw`` reach, ``kernel_coarse`` downsample). The NW blend is affine-
      equivariant, so after MetaNormalize this equals the kernel blend of the *normalized* station
      residuals — the viz "stn_kernel (long-tail)" row. No stats. Legacy alias: ``resid_kernel``.
    * ``'residual_kernel[_<nn|bilinear|bicubic>]'`` — LEGACY "downscaling" prior (kept, not really
      used): kernel-interpolate the station OBS then subtract HRRR upsampled with ``interp``
      (default bicubic). Uses the same ``kernel_bw``/``kernel_coarse``. Legacy alias:
      ``station_kernel_<interp>``.

    Station cells always keep the EXACT obs residual (the ``where(mask, resid, fill)`` below); the
    kernel only fills the unsupervised gaps, so ``kernel_bw`` never affects the station-pixel values.

    ``mask_key=None`` disables the fill (residual everywhere — gridded targets, or the
    pre-fix behavior). Supervised (station) cells always keep the real ``obs - HRRR``.

    **Missing background**: NaN background cells (absent forecast frames, T-slack pad)
    are dropped from supervision — the missing mask rides the same T-fit + upsample with
    ABSOLUTE weights (:func:`lift_reach`, so the whole bilinear/bicubic support is caught,
    negative lobes included; fixed 2026-11-01), tainted cells get residual 0, and
    with ``mask_key`` set they are ALSO removed from the station mask in-place, so loss
    and metrics agree. Zero-filling them in physical units (the pre-fix behavior) put an
    ``obs − 0 K ≈ +284 K`` spike in the target at every station cell of a missing-forecast
    sample — invisible on winds, catastrophic on t2m/td (inflated all residual-mode skill
    baselines).

    NOTE: pre-crop the HRRR fetch spans a slightly larger footprint than the target, so the
    lift carries a small (~5%) edge scale error. Assumes target and HRRR are the same
    variables in the same order (true for ``meta_default``: both ``[t2m, td, u10, v10]``).
    """

    def __init__(
        self,
        *,
        target_key: str,
        hrrr_key: str = "lr",
        mode: str = "nearest",
        bg_channels: list[int] | None = None,
        mask_key: str | None = None,
        masked_fill: str = "zero",
        variables: list[str] | None = None,
        resid_stats_name: str = "stations_residual",
        hrrr_stats_name: str = "hrrr_an",
        stats_path: str | Path | None = None,
        kernel_bw: float = 0.005,
        kernel_coarse: int = 4,
        terrain_key: str | None = "terrain",
        rbf_terrain_bw: float = 1.0,
        rbf_jitter: float = 1e-6,
        enforce_stations: bool = True,
        halo_key: str | None = None,
        halo: int = 0,
        store_bg_key: str | None = None,
        fine_key: str | None = None,
    ):
        if mode not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(f"ResidualTransform mode must be 'nearest', 'bilinear', or 'bicubic', got {mode!r}")
        # hrrr_lift: single_step: ``fine_key`` names the background already sampled at the target's
        # pixel centres (StreamRandomCrop ``<key>_fine``); it replaces the halo lift as the
        # subtracted baseline (the halo patch still supplies the coarse core for the fills).
        self.fine_key = fine_key
        # hrrr_registered: subtract the lift of the REGISTERED halo patch (``halo_key``, raw
        # physical, ``halo`` cells of margin; see register_coarse / lift_halo) instead of
        # upsampling the ``hrrr_key`` fetch. ``store_bg_key``: also leave the exact baseline that
        # was subtracted (physical, on the target grid) in the sample, so every consumer —
        # validator, physics prior — can use the SAME field (no second, different lift).
        self.halo_key = halo_key
        self.halo = int(halo)
        self.store_bg_key = store_bg_key
        self.target_key = target_key
        self.hrrr_key = hrrr_key
        self.mode = mode
        # `bg_channels` selects which background channels to subtract, aligned to
        # the target's channel order — for a target with FEWER variables than the
        # background (e.g. a sims target vs the full HRRR conditioner). None =
        # background already matches the target channel-for-channel.
        self.bg_channels = list(bg_channels) if bg_channels is not None else None
        # Optional dense station mask: where False (no station), the dense target is a 0.0
        # physical fill, so `tgt - HRRR` there is junk (-HRRR). The configured `masked_fill`
        # (default zero) replaces the residual at those cells so the FM input is bounded.
        self.mask_key = mask_key
        self.masked_fill = masked_fill
        self._fill = parse_unsup_fill(masked_fill)
        self.variables = list(variables) if variables is not None else None
        self.resid_stats_name = resid_stats_name
        self.hrrr_stats_name = hrrr_stats_name
        self.stats_path = stats_path
        # kernel half-width as a FRACTION of max(H,W) of the field this runs on — which is the
        # PRE-CROP fetched footprint (this transform runs before the crop stage), NOT the final crop.
        self.kernel_bw = float(kernel_bw)  # stn_kernel / residual_kernel / resid_rbf reach
        self.kernel_coarse = int(kernel_coarse)  # downsample factor for the FFT/RBF eval grid (speed)
        # resid_rbf only: the terrain covariate stream + its kriging knobs. terrain_key is read from
        # the sample at fill time (raw, pre-MetaNormalize); None / absent stream -> spatial-only RBF.
        self.terrain_key = terrain_key
        self.rbf_terrain_bw = float(rbf_terrain_bw)  # terrain length-scale (z-scored units) for `cov`
        self.rbf_jitter = float(rbf_jitter)  # ridge on the kriging Gram (nugget); ~0 -> exact at stations
        # True (default): station cells keep the exact obs residual (the `where` below); the fill only
        # touches the gaps. False: apply the fill EVERYWHERE (no station overwrite) — for viz ablations
        # that want to see the raw fill/kernel without the enforced station spikes. Never use in training.
        self.enforce_stations = bool(enforce_stations)
        if self._fill[0] == "normed" and not self.variables:
            raise ValueError("ResidualTransform: masked_fill='normed_*' needs `variables` for the per-channel stats")

    def _terrain_grid(self, sample: dict, resid: torch.Tensor) -> torch.Tensor | None:
        """The raw terrain covariate stream as a static ``(Ct, H, W)`` grid aligned to ``resid``.

        Returns ``None`` when no terrain stream is present (-> resid_rbf falls back to spatial-only).
        Read pre-MetaNormalize, so elevation is in metres and the normals are unit-ish; ``_rbf_krige_fill``
        z-scores each channel internally. Static (T=1) -> the single frame is broadcast over time.
        """
        if not self.terrain_key:
            return None
        terr = sample.get(self.terrain_key)
        if not isinstance(terr, torch.Tensor):
            return None
        terr = terr.float()
        if terr.ndim == 4:  # (Ct, T, H, W) -> take a single static frame
            terr = terr[:, 0]
        hw = (int(resid.shape[-2]), int(resid.shape[-1]))
        if tuple(terr.shape[-2:]) != hw:
            terr = _upsample_hw(terr.unsqueeze(1), hw, "bilinear")[:, 0]
        return terr

    def _fill_value(
        self,
        tgt: torch.Tensor,
        hr: torch.Tensor,
        resid: torch.Tensor,
        mask: torch.Tensor,
        terrain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Value (physical residual units) for the no-station cells — see ``masked_fill``."""
        kind, interp, sign = self._fill
        if kind == "zero":
            return torch.zeros((), dtype=resid.dtype, device=resid.device)
        if kind == "stn_kernel":
            # HRRR-free: kernel-interpolate the station RESIDUALS directly (no `- up`). The NW
            # blend is affine-equivariant, so MetaNormalize maps this to the kernel blend of the
            # normalized station residuals — the viz "stn_kernel (long-tail)" row.
            return _kernel_obs_interp(resid, mask, self.kernel_bw, self.kernel_coarse)
        if kind == "resid_rbf":
            # HRRR-free: RBF / kriging of the station RESIDUALS (exact at stations, decays to 0).
            # `interp` carries the terrain mode (none|cov|drift); `terrain` is the raw covariate grid.
            # Like stn_kernel the op is affine-equivariant, so MetaNormalize maps it to the kriged
            # NORMALIZED residual; the terrain regression (drift) is thus in residual space.
            return _rbf_krige_fill(
                resid,
                mask,
                terrain,
                self.kernel_bw,
                interp or "none",
                self.rbf_terrain_bw,
                self.rbf_jitter,
                self.kernel_coarse,
            )
        up = _upsample_hw(hr, (int(resid.shape[-2]), int(resid.shape[-1])), interp or "nearest")  # HRRR on target grid
        if kind == "abs":
            return sign * up
        if kind == "residual_kernel":
            # LEGACY "downscaling" prior: kernel-interpolate the station OBS (tgt), minus HRRR(up).
            obs_hat = _kernel_obs_interp(tgt, mask, self.kernel_bw, self.kernel_coarse)
            return obs_hat - up
        # normed: a physical-residual value that MetaNormalize (residual stats) maps to
        # sign × (HRRR anomaly) = sign × (HRRR z-scored by its own stats).
        assert self.variables is not None  # guaranteed by __init__
        dt, dev = resid.dtype, resid.device
        hm, hs = (
            torch.tensor(v, dtype=dt, device=dev).reshape(-1, 1, 1, 1)
            for v in _mean_std(self.hrrr_stats_name, self.variables, self.stats_path)
        )
        rm, rs = (
            torch.tensor(v, dtype=dt, device=dev).reshape(-1, 1, 1, 1)
            for v in _mean_std(self.resid_stats_name, self.variables, self.stats_path)
        )
        return sign * ((up - hm) / hs) * rs + rm

    def __call__(self, sample: dict) -> dict:
        tgt = sample.get(self.target_key)
        use_halo = self.halo_key is not None and isinstance(sample.get(self.halo_key), torch.Tensor)
        hr = sample.get(self.halo_key) if use_halo else sample.get(self.hrrr_key)  # type: ignore[arg-type]
        # isinstance (not torch.is_tensor) so the type checker narrows away the
        # Optional from sample.get(); both must be tensors to subtract.
        if not (isinstance(tgt, torch.Tensor) and isinstance(hr, torch.Tensor)):
            return sample
        if self.bg_channels is not None:
            hr = hr[self.bg_channels]  # select the background channels matching the target's vars
        if hr.shape[0] != tgt.shape[0]:
            raise ValueError(
                f"ResidualTransform: target {self.target_key!r} has {tgt.shape[0]} channels but HRRR "
                f"{self.hrrr_key!r} has {hr.shape[0]} — channel-aligned subtraction needs matching variables."
            )
        # A missing background (NaN frames in the forecast store, or the T-slack
        # zero-pad below) must NOT be zero-filled in PHYSICAL units: `obs - 0` puts a
        # ~+284 K spike in the residual target at every station cell of the sample
        # (winds hide it — 0 m/s is plausible). Track finiteness through the same
        # T-fit + upsample and drop the tainted cells from supervision instead.
        hr = hr.float()
        finite = torch.isfinite(hr).to(hr.dtype)
        hr = torch.nan_to_num(hr, nan=0.0)
        # Align HRRR's frame count to the target's. Pre-crop the two streams can
        # differ in T by the ±1 cell-grid time-slack (HRRR temporal edge) — the
        # same mismatch the non-residual path absorbs via fit_shape downstream.
        # Center crop/pad T here so the subtraction is frame-aligned; spatial is
        # fixed exactly by the upsample below.
        if hr.shape[1] != tgt.shape[1]:
            from vernier.data.fm_loader import fit_shape  # lazy: avoids the fm_loader<->transforms import cycle

            thw = (int(tgt.shape[1]), int(hr.shape[-2]), int(hr.shape[-1]))
            hr = fit_shape(hr, thw)
            finite = fit_shape(finite, thw)  # zero-padded slack frames count as missing
        hw = (int(tgt.shape[-2]), int(tgt.shape[-1]))

        def _lift(x: torch.Tensor) -> torch.Tensor:
            return lift_halo(x, self.halo, hw, self.mode) if use_halo else _upsample_hw(x, hw, self.mode)

        # The baseline source: the coarse patch through _lift, or (single_step) the background
        # already on the target grid, which passes through unchanged.
        src, src_fin, lift = hr, finite, _lift
        fine = sample.get(self.fine_key) if self.fine_key is not None else None
        if isinstance(fine, torch.Tensor):
            fine = (fine[self.bg_channels] if self.bg_channels is not None else fine).float()
            if tuple(fine.shape[-2:]) != hw:
                raise ValueError(f"ResidualTransform: {self.fine_key!r} is {tuple(fine.shape[-2:])}, target is {hw}")
            src_fin = torch.isfinite(fine).to(fine.dtype)
            src = torch.nan_to_num(fine, nan=0.0)
            if src.shape[1] != tgt.shape[1]:
                from vernier.data.fm_loader import fit_shape

                thw = (int(tgt.shape[1]), *hw)
                src, src_fin = fit_shape(src, thw), fit_shape(src_fin, thw)

            def lift(x: torch.Tensor) -> torch.Tensor:
                return x

        up = lift(src)
        if self.store_bg_key is not None:
            if bool((src_fin < 1).any()):
                # Missing background cells were zero-filled in PHYSICAL units above (0 K / 0 m/s):
                # harmless for the residual (those cells leave supervision), but the stored
                # baseline also feeds the physics prior's background under hrrr_registered — so
                # lift a copy whose missing cells hold the patch's per-channel mean instead.
                fin = src_fin > 0
                cnt = fin.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
                mean = (src * fin).sum(dim=(-2, -1), keepdim=True) / cnt
                sample[self.store_bg_key] = lift(torch.where(fin, src, mean.expand_as(src)))
            else:
                sample[self.store_bg_key] = up.clone()
        resid = tgt.float() - up
        # ok: fine cells whose baseline is untouched by any missing coarse cell — no missing cell
        # anywhere in the SAME interp's bilinear/bicubic support (absolute weights; see lift_reach).
        ok = None
        if bool((src_fin < 1).any()):
            ok = lift_reach(lift, 1.0 - src_fin) == 0
            resid = torch.where(ok, resid, torch.zeros((), dtype=resid.dtype, device=resid.device))
        # Replace the unsupervised (no-station) cells with the configured fill; supervised
        # (station) cells keep the real obs - HRRR. mask is (V,T,H,W), aligned to the target
        # here. mask_key=None -> no fill (residual everywhere: gridded target / pre-fix).
        if self.mask_key is not None:
            mask = sample.get(self.mask_key)
            if isinstance(mask, torch.Tensor):
                if ok is not None:
                    # Missing-background station cells are unsupervisable: drop them from
                    # the mask so the loss AND the val metrics see the same exclusion.
                    mask = mask.bool() & ok
                    sample[self.mask_key] = mask
                terr = self._terrain_grid(sample, resid) if self._fill[0] == "resid_rbf" else None
                core = (
                    hr[..., self.halo : hr.shape[-2] - self.halo, self.halo : hr.shape[-1] - self.halo]
                    if use_halo
                    else hr
                )
                fill = self._fill_value(tgt.float(), core, resid, mask, terr)
                # enforce_stations (default): station cells keep the exact residual, fill only in the
                # gaps. Off: fill EVERYWHERE (broadcasts a scalar fill), so ablations see the raw fill.
                resid = (
                    torch.where(mask.bool(), resid, fill) if self.enforce_stations else fill + torch.zeros_like(resid)
                )
        sample[self.target_key] = resid
        meta = sample.get("meta")
        if isinstance(meta, dict):
            meta["residual_mode"] = self.mode  # record so the inverse matches the baseline
        return sample


def residual_to_absolute(
    residual: torch.Tensor,
    hrrr: torch.Tensor,
    *,
    mode: str = "nearest",
    hrrr_normalized: bool = True,
    variables: list[str] | None = None,
    resid_name: str = "stations_residual",
    hrrr_name: str = "hrrr_an",
    stats_path: str | Path | None = None,
    dim: int = 0,
) -> torch.Tensor:
    """Invert :class:`ResidualTransform`: recover the absolute field (physical
    units) as ``HRRR + residual``.

    ``residual`` is the (z-scored) model output on the target grid; ``hrrr`` is
    the conditioning stream (z-scored with the absolute HRRR stats by default,
    pass ``hrrr_normalized=False`` for a raw tensor). Both are de-normalized, HRRR
    is upsampled to the residual's grid with the SAME ``mode`` as the forward
    pass, and the two are added. With ``mode='nearest'`` this is the exact inverse
    on a shared grid; the only error is the geometry caveat noted on
    :class:`ResidualTransform`. ``dim`` is the variable axis (0 for ``(V,T,H,W)``
    samples, 1 for ``(B,C,T,H,W)`` batches)."""
    variables = variables or ["t2m", "td", "u10", "v10"]
    resid_phys = denormalize(residual, resid_name, variables, stats_path, dim=dim)
    hr = denormalize(hrrr, hrrr_name, variables, stats_path, dim=dim) if hrrr_normalized else hrrr.float()
    return resid_phys + _upsample_hw(hr, (int(residual.shape[-2]), int(residual.shape[-1])), mode)


def mean_correct(
    delta_hat: torch.Tensor | float,
    hrrr: torch.Tensor,
    *,
    variables: list[str],
    an_resid_name: str,
    hrrr_name: str = "hrrr_an",
    stats_path: str | Path | None = None,
    dim: int = 1,
    mode: str = "bicubic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-corrected background μ on the hrrr stream's grid (the joint mean head).

    ``delta_hat`` is the mean head's (analysis − forecast) prediction in the
    ``an_resid_name`` z-space (``0`` for the raw-forecast baseline); ``hrrr`` is
    the forecast conditioner z-scored with ``hrrr_name``. A ``delta_hat`` on a
    different spatial grid (e.g. the coarse TRUE Δ against a fine
    ``upsample_hrrr`` conditioner) is lifted to ``hrrr``'s grid with ``mode``
    first. Returns ``(mu_phys, mu_z)``: μ in physical units and re-z-scored with
    ``hrrr_name`` — ``mu_z`` is a drop-in replacement for the hrrr background
    everywhere the residual funnel consumes it (:func:`residual_to_absolute`,
    eval baselines)."""
    mu_phys = denormalize(hrrr, hrrr_name, variables, stats_path, dim=dim)
    if torch.is_tensor(delta_hat):
        assert isinstance(delta_hat, torch.Tensor)  # narrow for mypy in torch-less (pre-commit) envs
        if delta_hat.shape[-2:] != hrrr.shape[-2:]:
            delta_hat = _upsample_hw(delta_hat, (int(hrrr.shape[-2]), int(hrrr.shape[-1])), mode)
        mu_phys = mu_phys + denormalize(delta_hat, an_resid_name, variables, stats_path, dim=dim)
    mu_z = normalize_like(mu_phys, hrrr_name, variables, stats_path, dim=dim)
    return mu_phys, mu_z


def mean_residualize(
    target_z: torch.Tensor,
    mask: torch.Tensor | None,
    mu_phys: torch.Tensor,
    *,
    variables: list[str],
    resid_name: str,
    mode: str = "bicubic",
    stats_path: str | Path | None = None,
    dim: int = 1,
) -> torch.Tensor:
    """In-step FM residual target against a predicted mean (``target_mode:
    mean_residual``): ``r = obs − U(μ)`` at valid cells, physical residual 0
    ("trust μ") elsewhere, z-scored with ``resid_name`` — exactly the loader-side
    :class:`ResidualTransform` + ``MetaNormalize`` convention, relocated to the
    train step where μ exists. ``target_z`` is the obs shipped z-scored with the
    SAME ``resid_name`` (the mean_residual loader mode)."""
    hw = (int(target_z.shape[-2]), int(target_z.shape[-1]))
    obs_phys = denormalize(target_z, resid_name, variables, stats_path, dim=dim)
    r_phys = obs_phys - _upsample_hw(mu_phys, hw, mode)
    if mask is not None:
        r_phys = torch.where(mask.bool(), r_phys, torch.zeros_like(r_phys))
    return normalize_like(r_phys, resid_name, variables, stats_path, dim=dim)


# ---------------------------------------------------------------------------
# Slicing-only multi-stream crop


def _next_multiple(x: float, p: int) -> int:
    """Smallest multiple of ``p`` that is >= ``x`` (rounding up)."""
    return int(math.ceil(x / p)) * int(p)


def slice_with_margin(v: torch.Tensor, oi: int, oj: int, sh: int, sw: int, margin: int) -> torch.Tensor:
    """``v[..., oi - margin : oi + sh + margin, oj - margin : oj + sw + margin]`` with every row /
    column that falls outside ``v`` replicate-padded from its edge — a fixed-shape
    ``(..., sh + 2*margin, sw + 2*margin)`` patch whose core is exactly the ``sh x sw`` crop."""
    h, w = int(v.shape[-2]), int(v.shape[-1])
    r0, r1, c0, c1 = oi - margin, oi + sh + margin, oj - margin, oj + sw + margin
    a, b, c, d = max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)
    x = v[..., a:b, c:d]
    pads = (c - c0, c1 - d, a - r0, r1 - b)  # pad order: left, right, top, bottom
    if not any(pads):
        return x
    *lead, hh, ww = x.shape
    xf = torch.nn.functional.pad(x.float().reshape(-1, 1, hh, ww), pads, mode="replicate")
    return xf.reshape(*lead, hh + pads[2] + pads[3], ww + pads[0] + pads[1]).to(v.dtype)


class StreamRandomCrop:
    """Slice the target stream to ``target_res_px`` and every other stream to the
    same physical footprint (rounded up to its patch multiple). Pure slicing.

    Args:
        target_key: output key of the target stream (``target: true``).
        key_grid_res: ``{output_key: grid_res_m}`` for every spatial key.
        key_patch: ``{output_key: (patch_h, patch_w)}`` for non-target keys
            (used to round the slice up to a patch multiple).
        mask_keys: keys living on the target grid (e.g. ``stations_mask``) — they
            share the target's exact crop box.
        target_res_px: crop size (pixels) on the target stream.
        crop_mode: ``"random"`` or ``"center"``.
        area_tol: max allowed fractional footprint-area change from rounding.
        register_cells: registered coarse cells per crop side for every ``register_keys`` key
            (None = the footprint over the key's grid rounded up, the training rule: 5 for the
            144 px tile). A Searchlight domain (``val.searchlight``) sets it so the tile's
            registered lattice (144 px / 5 = 28.8 px) continues across the domain: 25 at 720 px,
            45 at 1296 px, where the training rule would give 24 / 44 (3 km) cells.
    """

    def __init__(
        self,
        *,
        target_key: str,
        key_grid_res: dict[str, float],
        key_patch: dict[str, tuple[int, int]],
        mask_keys: tuple[str, ...] = (),
        target_res_px: int,
        crop_mode: str = "random",
        area_tol: float = 0.25,
        anchor_mask_key: str | None = None,
        guarantee_station: bool = False,
        center_offset_px: tuple[int, int] = (0, 0),
        register_keys: dict[str, int] | None = None,
        register_mode: str = "bilinear",
        fine_lift: bool = False,
        halo_keys: dict[str, int] | None = None,
        generator: torch.Generator | None = None,
        register_cells: int | None = None,
    ):
        if crop_mode not in ("random", "center"):
            raise ValueError(f"crop_mode must be 'random' or 'center', got {crop_mode!r}")
        # hrrr_registered: coarse keys resampled onto a grid ALIGNED with the target crop (see
        # register_coarse) instead of sliced on whole native cells under the assumption that the
        # coarse fetch is centred on the centroid. {key: halo cells}; the core patch keeps the
        # sized shape (model input unchanged) and ``<key>_halo`` carries the core + halo.
        # fine_lift (hrrr_lift: single_step): every registered key also ships ``<key>_fine``, the
        # native cells sampled once at the crop's 100 m pixel centres (sample_native), which the
        # residual baseline, the prior's halo inputs and the analysis baseline read instead of
        # lifting ``<key>_halo``.
        self.register_keys = dict(register_keys or {})
        self.register_mode = str(register_mode)
        self.fine_lift = bool(fine_lift)
        if self.fine_lift and not self.register_keys:
            raise ValueError("StreamRandomCrop: fine_lift needs registered coarse keys (hrrr_registered)")
        # {key: margin px}: SLICED (non-registered) keys that also ship ``<key>_halo`` = the same crop
        # box grown by the margin on every side, read from the fetch (prior.terrain_halo: the
        # terrain, so dh = h - smooth(h) never sees padding inside the tile). Where the fetch runs
        # out (a random crop near its edge) the shortfall is replicate-padded, so the shape is fixed.
        self.halo_keys = {str(k): int(m) for k, m in (halo_keys or {}).items()}
        if bad := set(self.halo_keys) & set(self.register_keys):
            raise ValueError(
                f"StreamRandomCrop: halo_keys {sorted(bad)} are registered keys (they ship their own halo)"
            )
        # Diagnostic shift of a CENTER crop, (dy, dx) target px (translation tests). Keep it a
        # multiple of the coarse snap stride so every stream moves together (see _snap_px).
        self.center_offset_px = (int(center_offset_px[0]), int(center_offset_px[1]))
        self.target_key = target_key
        self.mask_keys = tuple(mask_keys)
        self.crop_mode = crop_mode
        self.generator = generator
        self.target_res_px = int(target_res_px)
        # Station-aware random crop: when on, a `random` crop is constrained to contain
        # the centre station (the sampler-picked station nearest the fetch centre, found
        # via `anchor_mask_key`), so every crop carries >= 1 station even when the fetch
        # window is much larger than the crop (widen half_width_m for more crop variety).
        self.anchor_mask_key = anchor_mask_key
        self.guarantee_station = bool(guarantee_station)
        r_t = float(key_grid_res[target_key])
        self.footprint_m = self.target_res_px * r_t
        # Per-key grid resolution + the crop snap stride (in target px). The stride
        # is the lcm of every non-target stream's downsample ratio, so a target-crop
        # offset on this lattice lets each coarser stream crop land concentric with
        # the target on integer pixels (see the note above ``_rand_offset``).
        self._target_res = r_t
        self._res = {k: float(v) for k, v in key_grid_res.items()}
        ratios = [
            max(1, round(float(v) / r_t))
            for k, v in key_grid_res.items()
            if k != target_key and k not in self.mask_keys
        ]
        self._snap_px = math.lcm(*ratios) if ratios else 1
        # random-mode degeneracy warning (2026-08-15 review): offsets snap to the lcm
        # stride of the coarse/fine grid ratios; when the per-sample fetch margin is below
        # one stride, every "random" crop IS the center crop (zero augmentation). At the
        # pinned geometries (28000/26000/13000 half-widths) the margin (48/40/20 px) is
        # under the 30 px stride, so random == center silently.
        if self.crop_mode == "random" and self._snap_px > 1:
            warnings.warn(
                f"StreamRandomCrop(random): offsets snap to {self._snap_px}px; if the fetch "
                "margin (half_width beyond footprint/2, in target px) is smaller, crops "
                "degenerate to the center crop with no augmentation.",
                stacklevel=2,
            )

        self.sizes: dict[str, tuple[int, int]] = {}
        self.sizing_table: list[dict] = []
        for key, r in key_grid_res.items():
            r = float(r)
            if key == target_key or key in self.mask_keys:
                sh = sw = self.target_res_px
            elif register_cells and key in self.register_keys:
                sh = sw = int(register_cells)
            else:
                ph, pw = key_patch[key]
                exact = self.footprint_m / r
                sh, sw = _next_multiple(exact, ph), _next_multiple(exact, pw)
            self.sizes[key] = (sh, sw)
            area_dev = (sh * r) * (sw * r) / (self.footprint_m**2) - 1.0
            self.sizing_table.append(
                {
                    "key": key,
                    "grid_res_m": r,
                    "exact_px": self.footprint_m / r,
                    "slice_px": (sh, sw),
                    "actual_foot_m": sh * r,
                    "area_dev": area_dev,
                }
            )
            if area_dev > area_tol:
                raise ValueError(
                    f"StreamRandomCrop: stream {key!r} sliced to {sh}x{sw}px @ {r:.0f}m changes the footprint "
                    f"area by {area_dev:+.1%} (> {area_tol:.0%} tol); reduce its patch size or grid_res_m."
                )

    # ---- concentric cropping (keeps phys-ALiBi honest) ----------------------
    # phys-ALiBi (EarthDiT, ``pos_embed_type='alibi_phys'``) builds its attention
    # bias ONCE from the model's static ``input_configs``, assuming every stream's
    # tokens are *exactly concentric* (``generate_coords_center_aligned_thw``). That
    # bias is a batch-shared buffer — it never sees the per-sample crop. So the data
    # must actually be concentric, or the bias is wrong on every cross-stream pair.
    #
    # A free random crop breaks that: a coarse stream can only be sliced on its own
    # integer cells, so centering it on an arbitrary fine-grid crop rounds its offset
    # by up to ±½ of its cell (±1.5 km @3 km HRRR, ±4.5 km @9 km HRES) — and that slip
    # jitters per sample, which the static bias cannot represent.
    #
    # Fix (Option A): (1) place each coarse stream at the offset that centers it on
    # the target crop in PHYSICAL space (``_concentric_offset`` — all fetches share
    # the query centroid), and (2) snap the random target offset to the coarse
    # lattice (``_rand_offset``) so that physical center lands on integer coarse
    # cells and the rounding in (1) vanishes. Cost: random crops quantize to the
    # coarsest stream's grid (fewer distinct positions); widen ``half_width_m`` to
    # recover crop variety. Center mode is already centered, so it is concentric by
    # construction.

    def _rand_offset(self, n: int, s: int) -> int:
        """Random crop start in ``[0, n-s]`` snapped to the coarse-stream lattice
        (stride ``self._snap_px``), anchored at the centered offset so the centered
        crop is always a valid choice. Falls back to centered when the positional
        slack is smaller than one stride."""
        hi = n - s
        if hi <= 0:
            return 0
        base = round(hi / 2)
        L = self._snap_px
        m_lo, m_hi = math.ceil(-base / L), math.floor((hi - base) / L)
        if m_hi <= m_lo:
            return base
        m = int(torch.randint(m_lo, m_hi + 1, (1,), generator=self.generator).item())
        return base + m * L

    def _station_anchor(self, sample: dict, h_t: int, w_t: int) -> tuple[int, int] | None:
        """Pixel ``(y, x)`` of the valid station cell nearest the target-fetch centre —
        i.e. the sampler-picked centre station. Returns ``None`` when no anchor mask is
        configured / present or the crop has no valid station (caller then falls back to
        an unconstrained random crop)."""
        if self.anchor_mask_key is None:
            return None
        m = sample.get(self.anchor_mask_key)
        if not isinstance(m, torch.Tensor) or m.ndim < 2:
            return None
        valid = m.reshape(-1, m.shape[-2], m.shape[-1]).any(dim=0)  # (H, W): any channel/frame observed
        ys, xs = torch.nonzero(valid != 0, as_tuple=True)
        if ys.numel() == 0:
            return None
        cy, cx = (h_t - 1) / 2.0, (w_t - 1) / 2.0
        d = (ys.float() - cy) ** 2 + (xs.float() - cx) ** 2
        k = int(torch.argmin(d).item())
        return int(ys[k].item()), int(xs[k].item())

    def _rand_offset_anchored(self, n: int, s: int, a: int) -> int:
        """Like :meth:`_rand_offset` but constrained so the crop ``[o, o+s)`` contains
        anchor index ``a``, keeping the same coarse-lattice snapping (stride ``_snap_px``,
        anchored at the centred offset). Falls back to the lattice offset that best
        centres the anchor when no snapped offset can contain it (e.g. a coarse stride)."""
        hi = n - s
        if hi <= 0:
            return 0
        base = round(hi / 2)
        L = self._snap_px
        o_lo, o_hi = max(0, a - s + 1), min(hi, a)  # offsets whose window covers `a`
        m_lo, m_hi = math.ceil((o_lo - base) / L), math.floor((o_hi - base) / L)
        if m_hi < m_lo:
            target_o = min(max(a - s // 2, 0), hi)  # best-effort: centre the anchor
            m = round((target_o - base) / L)
            return int(min(max(base + m * L, 0), hi))
        m = int(torch.randint(m_lo, m_hi + 1, (1,), generator=self.generator).item())
        return base + m * L

    def _concentric_offset(self, i: int, ts: int, n_t: int, s: int, n: int, r: float) -> int:
        """Integer offset that centers a stream's ``s``-px crop on the target crop in
        physical space. ``i``/``ts``/``n_t`` are the target crop offset/size/fetch
        size (px); ``s``/``n`` this stream's crop/fetch size; ``r`` its grid res (m).
        Both fetches are centroid-centered, so the target crop centre sits ``c`` m
        from the centroid and this stream's centre is matched to it."""
        c = (i + ts / 2 - n_t / 2) * self._target_res
        return min(max(round(c / r + (n - s) / 2), 0), n - s)

    def __call__(self, sample: dict) -> dict:
        tgt = sample[self.target_key]
        h_t, w_t = int(tgt.shape[-2]), int(tgt.shape[-1])
        th, tw = self.sizes[self.target_key]
        if th > h_t or tw > w_t:
            raise ValueError(
                f"StreamRandomCrop: target {self.target_key!r} is {h_t}x{w_t}px but crop is {th}x{tw}px — "
                f"increase half_width_m so the target fetch >= target_res_px."
            )
        if self.crop_mode == "center":
            i, j = (h_t - th) // 2 + self.center_offset_px[0], (w_t - tw) // 2 + self.center_offset_px[1]
            if not (0 <= i <= h_t - th and 0 <= j <= w_t - tw):
                raise ValueError(f"StreamRandomCrop: center_offset_px {self.center_offset_px} leaves the fetch")
        else:
            anchor = self._station_anchor(sample, h_t, w_t) if self.guarantee_station else None
            if anchor is None:
                i, j = self._rand_offset(h_t, th), self._rand_offset(w_t, tw)
            else:
                ay, ax = anchor
                i, j = self._rand_offset_anchored(h_t, th, ay), self._rand_offset_anchored(w_t, tw, ax)

        crop_meta: dict[str, tuple[int, int, int, int]] = {}
        out: dict = {}
        for key, v in sample.items():
            if key == "meta" or not torch.is_tensor(v) or v.ndim < 2 or key not in self.sizes:
                out[key] = v
                continue
            sh, sw = self.sizes[key]
            if key in self.register_keys:
                halo = self.register_keys[key]
                tgeo, cgeo = sample.get(f"{self.target_key}__geo"), sample.get(f"{key}__geo")
                if tgeo is None or cgeo is None:
                    raise ValueError(
                        f"StreamRandomCrop: registering {key!r} needs the `{self.target_key}__geo` and `{key}__geo` "
                        "tensors (children must emit_geo)."
                    )
                full = register_coarse(
                    v, cgeo, tgeo, i=i, j=j, th=th, tw=tw, n_r=sh, n_c=sw, halo=halo, mode=self.register_mode
                )
                out[key] = full[..., halo : halo + sh, halo : halo + sw].to(v.dtype)
                out[f"{key}_halo"] = full
                if self.fine_lift:
                    out[f"{key}_fine"] = sample_native(v, cgeo, tgeo, i=i, j=j, th=th, tw=tw)
                crop_meta[key] = (0, 0, sh, sw)
                continue
            if key == self.target_key or key in self.mask_keys:
                oi, oj = i, j
            else:
                h, w = int(v.shape[-2]), int(v.shape[-1])
                if sh > h or sw > w:
                    raise ValueError(
                        f"StreamRandomCrop: stream {key!r} fetched {h}x{w}px but needs {sh}x{sw}px — "
                        f"increase half_width_m (matroshka is out of scope this round)."
                    )
                # Concentric in physical space (not fraction-of-fetch, which assumes
                # equal footprints and breaks under the matroshka fetch expansion).
                oi = self._concentric_offset(i, th, h_t, sh, h, self._res[key])
                oj = self._concentric_offset(j, tw, w_t, sw, w, self._res[key])
            out[key] = v[..., oi : oi + sh, oj : oj + sw]
            crop_meta[key] = (oi, oj, sh, sw)
            if key in self.halo_keys:
                out[f"{key}_halo"] = slice_with_margin(v, oi, oj, sh, sw, self.halo_keys[key])

        # Station identity (StationDataset dense mode, see vernier/data/dataset.py): the
        # `<name>_sid`/`<name>_yx` pair is fixed-width (not spatial, so the generic loop
        # above passed it through unsliced) and describes the PRE-crop fetch footprint at
        # the target's own resolution — filter to stations that survive the crop and shift
        # into post-crop pixel coords (same -1-fill convention as the emitter). Matched by
        # name pattern rather than hardcoded to "stations": any `<x>_sid`/`<x>_yx` pair,
        # always assumed on the TARGET's crop box (true today — the only station child is
        # always `target: true`).
        for sid_key in [k for k in sample if k.endswith("_sid") and k[: -len("_sid")] + "_yx" in sample]:
            yx_key = sid_key[: -len("_sid")] + "_yx"
            sid, yx = out[sid_key], out[yx_key]
            inside = (sid >= 0) & (yx[:, 0] >= i) & (yx[:, 0] < i + th) & (yx[:, 1] >= j) & (yx[:, 1] < j + tw)
            out[sid_key] = torch.where(inside, sid, torch.full_like(sid, -1))
            out[yx_key] = torch.where(inside.unsqueeze(-1), yx - yx.new_tensor([i, j]), torch.full_like(yx, -1))

        meta = dict(out.get("meta") or {})
        meta["crop"] = crop_meta
        tgeo = sample.get(f"{self.target_key}__geo")
        if tgeo is not None:
            # emit_geo (hrrr_registered): first target cell CENTRE relative to the query centroid + spacing →
            # the cropped target grid's SW edge RELATIVE TO THE CENTROID (the centroid itself rides in meta as
            # lon/lat), so a consumer can place every target cell exactly (vernier/convcnp/adapter.py)
            x_first, y_first, dx, dy = (float(a) for a in tgeo)
            meta["x0_rel"] = torch.tensor(x_first - 0.5 * dx + j * dx)
            meta["y0_rel"] = torch.tensor(y_first - 0.5 * dy + i * dy)
        out["meta"] = meta
        return out


class StreamRandomFlip:
    """Random horizontal (east–west, flips W) and/or vertical (north–south, flips H)
    flip applied CONSISTENTLY across every spatial stream + mask of a sample — one
    coin per axis per sample — using ``torchvision.transforms.v2`` functional flips.

    Wind VECTOR components are sign-flipped to stay physical: a horizontal flip negates
    the zonal component (``u10``, ``u10_tent``), a vertical flip negates the meridional one
    (``v10``, ``v10_tent``) — every pair in ``_VECTOR_PAIRS``; ``wind_speed`` is a
    magnitude → invariant. Negation is exact in z-scored space because the wind stats
    are isotropic (mean 0). Pure data-space augmentation — TRAIN ONLY (``p_h=p_v=0``
    for val, the default).

    NB: the model's physical positional embeddings and lat/doy/solar conditioning are
    NOT flipped, so this imposes an E–W/N–S symmetry the data doesn't strictly have
    (Coriolis, terrain, solar geometry) — the usual augmentation tradeoff.

    Args:
        key_vars: ``{output_key: [variable names]}`` for the data streams (used to
            locate ``u10``/``v10`` for the sign flip).
        mask_keys: spatial mask keys (flipped, never sign-flipped).
        p_h / p_v: per-sample flip probabilities for the horizontal / vertical axis.
    """

    def __init__(
        self,
        *,
        key_vars: dict[str, list[str]],
        mask_keys: tuple[str, ...] = (),
        p_h: float = 0.5,
        p_v: float = 0.5,
        generator: torch.Generator | None = None,
    ):
        self.key_vars = {k: list(v) for k, v in key_vars.items()}
        self.mask_keys = tuple(mask_keys)
        self.p_h = float(p_h)
        self.p_v = float(p_v)
        self.generator = generator
        self.last_flips = (False, False)

    def __call__(self, sample: dict) -> dict:
        do_h = self.p_h > 0.0 and bool(torch.rand((), generator=self.generator) < self.p_h)
        do_v = self.p_v > 0.0 and bool(torch.rand((), generator=self.generator) < self.p_v)
        self.last_flips = (do_h, do_v)
        if not (do_h or do_v):
            return sample
        # a key's ``<key>_halo`` margin patch (StreamRandomCrop halo_keys) is centred on the same crop,
        # so it flips with its key (same sign rule)
        base_keys = set(self.key_vars) | set(self.mask_keys)
        for key in base_keys | {f"{k}_halo" for k in base_keys}:
            t = sample.get(key)
            if not isinstance(t, torch.Tensor) or t.ndim < 2:
                continue
            if do_h:
                t = v2.functional.horizontal_flip(t)  # flips the last (W / east–west) axis
            if do_v:
                t = v2.functional.vertical_flip(t)  # flips the H (north–south) axis
            vrs = self.key_vars.get(key.removesuffix("_halo"))  # None for mask keys → spatial flip only
            if (
                vrs
            ):  # every wind-component channel (u10/v10 and the tent pair; lead-offset children stack several frames)
                for i, name in enumerate(vrs):
                    if (do_h and name in _ZONAL_COMPONENTS) or (do_v and name in _MERIDIONAL_COMPONENTS):
                        t[i] = -t[i]
            sample[key] = t
        return sample


class CenterScoreMask:
    """Eval-only: keep only the stations inside the central ``px`` x ``px`` window of the crop by
    zeroing every other cell of the target observation mask (the scored locations). The model
    still reads the whole crop, so a larger-tile model can be scored on the same station cells
    as a smaller-tile run with the same centres (``val.score_center_px``). Only the mask is
    touched; every metric that reads the mask follows it.

    Args:
        mask_key: target observation mask key (e.g. ``stations_mask``).
        px: side of the central window in target pixels; must not exceed the crop.
    """

    def __init__(self, *, mask_key: str, px: int):
        self.mask_key = str(mask_key)
        self.px = int(px)
        if self.px <= 0:
            raise ValueError(f"CenterScoreMask: px must be > 0, got {px}")

    def __call__(self, sample: dict) -> dict:
        m = sample.get(self.mask_key)
        if not isinstance(m, torch.Tensor) or m.ndim < 2:
            return sample
        h, w = int(m.shape[-2]), int(m.shape[-1])
        if self.px > min(h, w):
            raise ValueError(f"CenterScoreMask: px={self.px} exceeds the {h}x{w} crop")
        top, left = (h - self.px) // 2, (w - self.px) // 2
        keep = torch.zeros((h, w), dtype=torch.bool, device=m.device)
        keep[top : top + self.px, left : left + self.px] = True
        sample[self.mask_key] = m * keep.to(m.dtype) if m.dtype != torch.bool else (m & keep)
        return sample


class StationDropout:
    """Train-only augmentation: randomly drop a fraction of the stations in each crop
    by ZEROING their cells in the target observation mask (the loss locations), always
    keeping at least ``min_keep``. Only the MASK is touched — the target *values* (and
    thus the dense x1 the flow integrates toward) are left intact, so the field stays
    consistent with the configured ``residual_unsup_fill`` (no holes punched into it);
    dropout just stochastically subsamples which stations are supervised each step.

    A "station" is any spatial ``(H, W)`` cell observed in ANY channel/frame; the whole
    cell is dropped together. No-op when <= ``min_keep`` stations are present or ``p<=0``.

    Args:
        mask_key: target observation mask key (e.g. ``stations_mask``).
        p: per-station drop probability (independent Bernoulli per crop).
        min_keep: minimum stations retained per crop (re-added at random if a draw would
            otherwise fall below it).
        generator: optional ``torch.Generator`` (the loader re-seeds it per sample).

    The draw is one uniform per (H, W) CELL, not per present station: a cell's keep/drop
    decision (and its ``min_keep`` re-add rank, largest u first) doesn't depend on which other
    cells hold stations — so window lengths T=1/2/3 that observe different station sets make the
    same decision for every shared cell.
    """

    def __init__(self, *, mask_key: str, p: float, min_keep: int = 1, generator: torch.Generator | None = None):
        self.mask_key = str(mask_key)
        self.p = float(p)
        self.min_keep = max(0, int(min_keep))
        self.generator = generator

    def __call__(self, sample: dict) -> dict:
        if self.p <= 0.0:
            return sample
        m = sample.get(self.mask_key)
        if not isinstance(m, torch.Tensor) or m.ndim < 2:
            return sample
        h, w = int(m.shape[-2]), int(m.shape[-1])
        valid = m.reshape(-1, h, w).any(dim=0) != 0  # (H, W): any channel/frame observed
        idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)  # station cells (flat)
        n = int(idx.numel())
        if n <= self.min_keep:
            return sample
        u = torch.rand(h * w, generator=self.generator)[idx]  # one uniform per CELL (T-invariant)
        keep = u >= self.p
        n_keep = int(keep.sum().item())
        if n_keep < self.min_keep:  # re-add drops up to the floor, largest u (closest to kept) first
            dropped = torch.nonzero(~keep, as_tuple=False).squeeze(1)
            readd = dropped[torch.argsort(u[dropped], descending=True)[: self.min_keep - n_keep]]
            keep[readd] = True
        drop_idx = idx[~keep]
        if drop_idx.numel() == 0:
            return sample
        keep_spatial = torch.ones(h * w, dtype=m.dtype)
        keep_spatial[drop_idx] = 0
        sample[self.mask_key] = m * keep_spatial.reshape(h, w)
        return sample


# ---------------------------------------------------------------------------
# Model-consistency validation


def model_patches(model) -> dict[str, tuple[int, int]]:
    """``{input_stream: (patch_h, patch_w)}`` from the model's patchify nodes."""
    out: dict[str, tuple[int, int]] = {}
    for cfg in model.node_defs.values():
        if cfg.get("type") == "patchify":
            patch = list(cfg["patch"])  # [T, H, W]
            for inp in cfg["inputs"]:
                out[inp] = (int(patch[1]), int(patch[2]))
    return out


def validate_crop_geometry(
    model,
    crop: StreamRandomCrop,
    key_to_stream: dict[str, str],
    *,
    verbose: bool = True,
    upsample_streams: frozenset[str] = frozenset(),
) -> None:
    """Cross-check the crop's derived per-stream slice sizes against the model's
    fixed ``input_configs`` and patchify patches. Prints a sizing table and
    raises ``SystemExit`` on any mismatch (model stays fixed — user adjusts
    grid_res_m / patch / target_res_px).

    ``upsample_streams`` (model stream names, the upsample_hrrr case) are cropped on
    their COARSE native grid and interpolated to the fine model size in the loader, so
    their slice intentionally does NOT match the model size — the hard size /
    patch-divisibility check is skipped for them (reported as ``upsampled->model``)."""
    patches = model_patches(model)
    rows: list[tuple] = []
    ok = True
    for entry in crop.sizing_table:
        key = entry["key"]
        stream = key_to_stream.get(key)
        if stream is None or stream not in model.input_configs:
            rows.append((key, "-", entry["slice_px"], "-", "-", entry["area_dev"], "n/a (no model stream)"))
            continue
        sh, sw = entry["slice_px"]
        size = list(model.input_configs[stream].size)  # [C, T, H, W]
        mh, mw = int(size[2]), int(size[3])
        ph, pw = patches.get(stream, (1, 1))
        if stream in upsample_streams:
            # Coarse slice is interpolated to (mh, mw) in the loader — size mismatch is expected.
            rows.append((key, stream, (sh, sw), (mh, mw), (ph, pw), entry["area_dev"], "OK (upsampled->model)"))
            continue
        size_ok = sh == mh and sw == mw
        div_ok = sh % ph == 0 and sw % pw == 0
        good = size_ok and div_ok
        ok = ok and good
        status = "OK" if good else ("size!=model" if not size_ok else "not patch-divisible")
        rows.append((key, stream, (sh, sw), (mh, mw), (ph, pw), entry["area_dev"], status))

    if verbose:
        print(
            "\n[crop geometry] target_res_px="
            f"{crop.target_res_px}  footprint={crop.footprint_m:.0f}m  mode={crop.crop_mode}"
        )
        print(f"  {'key':<16}{'stream':<8}{'slice':<12}{'model':<12}{'patch':<10}{'area_dev':>10}  status")
        for key, stream, sl, ms, pt, dev, status in rows:
            sl_s = f"{sl[0]}x{sl[1]}" if isinstance(sl, tuple) else str(sl)
            ms_s = f"{ms[0]}x{ms[1]}" if isinstance(ms, tuple) else str(ms)
            pt_s = f"{pt[0]}x{pt[1]}" if isinstance(pt, tuple) else str(pt)
            print(f"  {key:<16}{stream:<8}{sl_s:<12}{ms_s:<12}{pt_s:<10}{dev:>+9.1%}  {status}")

    if not ok:
        raise SystemExit(
            "[crop geometry] derived crop sizes do not match the model config (see table above). "
            "Model stays fixed — adjust grid_res_m, patch size, or target_res_px."
        )
