"""Searchlight domain inference: ONE masked forward over a whole domain. See docs/searchlight.md.

Every query token attends only to keys inside a trained-size field of view (FOV): a
per-key-stream half-open box ``[p - R_s, p + R_s)`` whose width is a whole number of
that stream's token spacings, so each query sees exactly the training key count per
axis (clamped inward at the domain edge, like a training tile's edge token). Attention
is flex_attention over a spatially permuted token order so 128-token blocks can be
skipped; RoPE uses the REAL token-centre positions.

The physics mean is solved separately (its own tiling) and stitched; the network sees
``encode(A, u_bg)`` with a domain-wide, georegistered bicubic HRRR background, and each
member is ``A + decode(delta)``.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import shapely
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from vernier.data.dummy import split_batch
from vernier.data.fm_loader import _child_stream, select_frames
from vernier.inference.data import TileReader, axis_first_centre
from vernier.inference.geometry import Domain, Mosaic
from vernier.inference.model import ensemble_shaped
from vernier.models.ms_encoder import PermutedBlockMask
from vernier.phys_head import correct_physics_mean, solve_physics_mean

BLOCK = 128  # flex_attention block size


def searchlight_domain(polygon, crs, res_m, fine_origin, coarse_origin, coarse_res, trained_px, patch_px):
    """One square domain covering ``polygon``, on the TRAINING token/HRRR phase.

    Training tiles are concentric with their HRRR block; the token lattice therefore sits
    at a fixed phase relative to the HRRR cell centres. Shifting the origin by whole
    patches keeps that lattice, so the domain origin is snapped to it (as
    :meth:`Domain.build` does for tiles) and the side is rounded up to whole patches."""
    ratio = coarse_res / res_m
    ncoarse = math.ceil(trained_px / ratio)
    centre = np.asarray(coarse_origin, float) + (ncoarse - 1) * coarse_res / 2
    fine_origin = np.asarray(fine_origin, float)
    anchor = fine_origin + np.rint((centre - trained_px * res_m / 2 - fine_origin) / res_m) * res_m
    step = patch_px * res_m
    lo, hi = np.asarray(polygon.bounds[:2]), np.asarray(polygon.bounds[2:])
    # GeoJSON projection round trips can move a grid-aligned boundary by nanometres.
    origin = anchor + np.floor((lo - anchor) / step + 1e-8) * step
    size = int(np.ceil((hi - origin) / step - 1e-8).max()) * patch_px
    x = origin[0] + (np.arange(size) + 0.5) * res_m
    y = origin[1] + (np.arange(size) + 0.5) * res_m
    mask = shapely.intersects_xy(polygon, x[None, :], y[:, None])
    if not mask.any():
        raise ValueError("Region contains no output pixel centres")
    return Domain(x, y, mask, [(0, 0)], size, size, res_m, polygon, str(crs))


def domain_input_sizes(model, size_px, margin_cells=1, registered=False):
    """Per-input spatial sizes for a ``size_px`` domain: fine inputs exactly cover it;
    coarser inputs cover it plus ``margin_cells`` on every side (bicubic support and
    edge FOV windows)."""
    primary = next(iter(model.input_configs.values()))
    sizes = {}
    for name, inp in model.input_configs.items():
        hw = []
        for axis in (1, 2):
            ratio = float(inp.resolution[axis]) / float(primary.resolution[axis])
            if ratio == 1:
                hw.append(size_px)
            elif registered:
                trained_ratio = float(primary.size[axis + 1]) / float(inp.size[axis + 1])
                hw.append(math.ceil(size_px / trained_ratio))
            else:
                hw.append(math.ceil(size_px / ratio) + 2 * margin_cells)
        sizes[name] = hw
    return sizes


def build_domain_model(predictor, sizes, device):
    """The checkpoint's architecture at domain geometry, with the SAME loaded weights."""
    cfg = OmegaConf.create(OmegaConf.to_container(predictor.cfg, resolve=True))
    assert isinstance(cfg, DictConfig)
    for name, (h, w) in sizes.items():
        cfg.model.inputs[name].size[-2] = h
        cfg.model.inputs[name].size[-1] = w
    model = instantiate(cfg.model).to(device).eval()
    model.load_state_dict(predictor.model.state_dict(), strict=True)
    return model


def check_supported(model):
    if getattr(model, "rope_calibration", "fixed") != "fixed":
        raise ValueError(
            "Searchlight requires fixed RoPE; banded domain resizing would change the trained wavelength ladder"
        )


@dataclass
class StreamGrid:
    """A stream's token lattice in fine pixels from the domain's lower-left EDGE."""

    t: int
    h: int
    w: int
    y0: float  # centre of token (0, 0)
    x0: float
    dy: float  # token spacing
    dx: float

    def centres(self):
        y = self.y0 + np.arange(self.h) * self.dy
        x = self.x0 + np.arange(self.w) * self.dx
        return y, x


def input_first_pixels(model, reader, domain):
    """``{input: (y, x)}`` first-pixel centre in fine px from the domain edge.

    Fine inputs are index-aligned with the domain (training treats every 100 m stream as
    coincident, including AEF's sub-pixel native offset). Coarser inputs use the cells the
    reader actually crops (:func:`axis_first_centre`, the same rule)."""
    res = domain.res_m
    centre = domain.centre((0, 0))
    edge = (domain.x[0] - res / 2, domain.y[0] - res / 2)
    primary = next(iter(model.input_configs.values()))
    children = {}
    for name, child in reader.children.items():
        if hasattr(child, "_dataset"):
            children[_child_stream(name, child)] = child
    first = {}
    for name, inp in model.input_configs.items():
        if list(inp.resolution[1:]) == list(primary.resolution[1:]):
            first[name] = (0.5, 0.5)
            continue
        if reader.registered:
            h, w = inp.size[-2:]
            first[name] = (len(domain.y) / h / 2, len(domain.x) / w / 2)
            continue
        child = children.get(inp.source_stream or name)
        if child is None:
            raise ValueError(f"Cannot locate the source store for coarse input {name!r}")
        if not np.isclose(child.grid_res_m, float(inp.resolution[2]) * res):
            raise ValueError(f"{name}: store spacing {child.grid_res_m} m disagrees with its model resolution")
        h, w = inp.size[-2:]
        grid = child._dataset
        x, _ = axis_first_centre(grid[child.x_dim].values, centre[0], w)
        y, _ = axis_first_centre(grid[child.y_dim].values, centre[1], h)
        first[name] = ((y - edge[1]) / res, (x - edge[0]) / res)
    return first


def stream_grids(model, first):
    """One :class:`StreamGrid` per model stream (``model.stream_infos`` order)."""
    grids = []
    for node, info in zip(model.stream_names, model.stream_infos):
        name = model._node_input_names[node][0]
        (fy, fx), (_, ph, pw), (_, rh, rw) = first[name], info.patch, info.resolution
        t, h, w = info.grid_shape
        # Token centre = first pixel centre + half a patch (in that stream's pixels).
        grids.append(StreamGrid(t, h, w, fy + (ph - 1) / 2 * rh, fx + (pw - 1) / 2 * rw, ph * rh, pw * rw))
    return grids


def apply_real_rope(model, grids):
    """Rebuild the joint RoPE buffers from real token-centre positions."""
    yx = []
    for g in grids:
        y, x = g.centres()
        yy, xx = np.meshgrid(y, x, indexing="ij")
        yx.append(torch.from_numpy(np.stack([yy.ravel(), xx.ravel()], 1)).float().repeat(g.t, 1))
    model.set_rope_spatial_coords(yx)


def fov_counts(model, fov_px):
    """Keys per axis for every stream: the token grid a ``fov_px`` training tile would
    have (the ``resize_inputs`` rounding: 144 px -> 18 fine tokens, 5 HRRR cells)."""
    primary = model.stream_infos[0]
    if fov_px <= 0 or fov_px % primary.patch[1] or fov_px % primary.patch[2]:
        raise ValueError(f"fov_px must be a positive multiple of the {primary.patch[1]} px patch")
    counts = []
    for info in model.stream_infos:
        n = [math.ceil(fov_px * primary.resolution[a] / info.resolution[a] / info.patch[a] - 1e-9) for a in (1, 2)]
        counts.append(tuple(n))
    return counts


@dataclass
class TokenWindows:
    """Packed-order token indices and each query's window start per key stream."""

    stream: np.ndarray  # (N,)
    ti: np.ndarray
    yi: np.ndarray
    xi: np.ndarray
    yc: np.ndarray  # token centre, fine px
    xc: np.ndarray
    ystart: np.ndarray  # (N, S)
    xstart: np.ndarray
    ny: np.ndarray  # (S,) effective keys per axis
    nx: np.ndarray
    offsets: np.ndarray  # (S,) first packed index of every stream


def token_windows(grids, counts):
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("stream", "ti", "yi", "xi", "yc", "xc")}
    offsets = []
    for s, g in enumerate(grids):
        offsets.append(sum(len(p) for p in parts["stream"]))
        t, y, x = np.meshgrid(np.arange(g.t), np.arange(g.h), np.arange(g.w), indexing="ij")
        yc, xc = g.centres()
        parts["stream"].append(np.full(t.size, s))
        parts["ti"].append(t.ravel())
        parts["yi"].append(y.ravel())
        parts["xi"].append(x.ravel())
        parts["yc"].append(yc[y.ravel()])
        parts["xc"].append(xc[x.ravel()])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    ny = np.array([min(n[0], g.h) for n, g in zip(counts, grids)])
    nx = np.array([min(n[1], g.w) for n, g in zip(counts, grids)])
    ystart = np.empty((len(a["stream"]), len(grids)), np.int32)
    xstart = np.empty_like(ystart)
    for s, (g, n) in enumerate(zip(grids, counts)):
        # Half-open [p - n*d/2, p + n*d/2): its first key index, clamped inward.
        ys = np.ceil((a["yc"] - g.y0) / g.dy - n[0] / 2 - 1e-6)
        xs = np.ceil((a["xc"] - g.x0) / g.dx - n[1] / 2 - 1e-6)
        ystart[:, s] = np.clip(ys, 0, g.h - ny[s])
        xstart[:, s] = np.clip(xs, 0, g.w - nx[s])
    return TokenWindows(**a, ystart=ystart, xstart=xstart, ny=ny, nx=nx, offsets=np.array(offsets))


def dense_keep_mask(win):
    """``(1, 1, N, N)`` boolean keep mask in packed order (tests / tiny domains)."""
    s = win.stream
    ys, xs = win.ystart[:, s], win.xstart[:, s]  # (N_q, N_k): each query's start in the key's stream
    keep = (win.yi >= ys) & (win.yi < ys + win.ny[s]) & (win.xi >= xs) & (win.xi < xs + win.nx[s])
    return torch.from_numpy(keep)[None, None]


def searchlight_block_mask(win, group_px=64.0, device="cpu"):
    """Permuted flex BlockMask for the FOV rule, plus build statistics."""
    n = len(win.stream)
    gy, gx = np.floor(win.yc / group_px), np.floor(win.xc / group_px)
    perm = np.lexsort((win.xi, win.yi, win.ti, win.stream, gx, gy))
    inverse = np.argsort(perm)
    nblocks = math.ceil(n / BLOCK)
    # Permuted position of every token, per stream as a (t, h, w) lattice.
    lattices = []
    for s in range(len(win.ny)):
        idx = np.nonzero(win.stream == s)[0]
        t, h, w = win.ti[idx].max() + 1, win.yi[idx].max() + 1, win.xi[idx].max() + 1
        lattices.append((inverse[idx] // BLOCK).reshape(t, h, w))
    gy, gx = gy - gy.min(), gx - gx.min()  # coarse margin cells sit at negative coordinates
    group = (gy * (gx.max() + 1) + gx)[perm]
    rows = []
    for b in range(nblocks):
        q_all, g_all = perm[b * BLOCK : (b + 1) * BLOCK], group[b * BLOCK : (b + 1) * BLOCK]
        blocks = []
        # One union rectangle per spatial group: a block that wraps to the next group row
        # would otherwise span the whole domain width.
        for g in np.unique(g_all):
            q = q_all[g_all == g]
            for s, lat in enumerate(lattices):
                y0, x0 = win.ystart[q, s].min(), win.xstart[q, s].min()
                y1, x1 = win.ystart[q, s].max() + win.ny[s], win.xstart[q, s].max() + win.nx[s]
                blocks.append(np.unique(lat[:, y0:y1, x0:x1]))
        rows.append(np.unique(np.concatenate(blocks)))
    width = max(len(r) for r in rows)
    kv_indices = np.zeros((1, 1, nblocks, width), np.int32)
    for b, r in enumerate(rows):
        kv_indices[0, 0, b, : len(r)] = r
    kv_num = np.array([len(r) for r in rows], np.int32)[None, None]

    # mask_mod lookups in PERMUTED order, padded to whole blocks (padding never attends).
    pad = nblocks * BLOCK
    S = len(win.ny)

    def permuted(values, fill):
        out = np.full((pad, *values.shape[1:]), fill, values.dtype)
        out[:n] = values[perm]
        return torch.from_numpy(out).to(device)

    k_stream = permuted(win.stream.astype(np.int64), 0)
    k_y = permuted(win.yi.astype(np.int32), -1)
    k_x = permuted(win.xi.astype(np.int32), -1)
    q_ys = permuted(win.ystart, 0).reshape(-1)
    q_xs = permuted(win.xstart, 0).reshape(-1)
    ny = torch.from_numpy(win.ny.astype(np.int32)).to(device)
    nx = torch.from_numpy(win.nx.astype(np.int32)).to(device)

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ANN001
        s = k_stream[kv_idx]
        ys, xs = q_ys[q_idx * S + s], q_xs[q_idx * S + s]
        ky, kx = k_y[kv_idx], k_x[kv_idx]
        return (ky >= ys) & (ky < ys + ny[s]) & (kx >= xs) & (kx < xs + nx[s])

    block_mask = BlockMask.from_kv_blocks(
        torch.from_numpy(kv_num).to(device),
        torch.from_numpy(kv_indices).to(device),
        BLOCK_SIZE=BLOCK,
        mask_mod=mask_mod,
        seq_lengths=(n, n),
        compute_q_blocks=False,
    )
    stats = {
        "tokens": n,
        "blocks": nblocks,
        "kv_blocks_mean": float(kv_num.mean()),
        "kv_blocks_max": int(kv_num.max()),
        "block_density": float(kv_num.sum()) / nblocks**2,
    }
    mask = PermutedBlockMask(block_mask, torch.from_numpy(perm).to(device), torch.from_numpy(inverse).to(device))
    return mask, stats


def georef_bicubic(field, first_yx, spacing, size):
    """Bicubic sample of a coarse field at the domain's fine pixel centres, by TRUE position.

    ``field`` is ``(..., h, w)`` with cell ``(0, 0)`` centred at ``first_yx`` (fine px from
    the domain edge) and ``spacing`` fine px between cells. Same cubic kernel and border
    clamp as ``F.interpolate(mode="bicubic")``, but registered to real cell positions
    instead of stretching the crop onto the fine extent."""
    *lead, h, w = field.shape
    px = torch.arange(size, dtype=torch.float32, device=field.device) + 0.5
    gy = 2 * (px - first_yx[0]) / spacing / (h - 1) - 1
    gx = 2 * (px - first_yx[1]) / spacing / (w - 1) - 1
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1)[None]
    planes = field.reshape(1, -1, h, w).float()
    out = F.grid_sample(planes, grid, mode="bicubic", padding_mode="border", align_corners=True)
    return out.reshape(*lead, size, size)


def _physics_extent(domain, reader):
    """``(west, south, east, north)``: the domain, with its NW corner moved OUTWARD onto an
    HRRR cell edge (then onto the fine pixel lattice, <= half a pixel)."""
    res = domain.res_m
    fine, coarse, coarse_res = reader.grid_origins()
    edges = np.asarray(coarse, float) - coarse_res / 2  # an HRRR cell edge per axis
    west, south = domain.x[0] - res / 2, domain.y[0] - res / 2
    east, north = domain.x[-1] + res / 2, domain.y[-1] + res / 2
    west = edges[0] + np.floor((west - edges[0]) / coarse_res + 1e-9) * coarse_res
    north = edges[1] + np.ceil((north - edges[1]) / coarse_res - 1e-9) * coarse_res
    fine = np.asarray(fine, float)
    west = fine[0] + np.floor((west - fine[0]) / res + 1e-6) * res
    north = fine[1] + np.ceil((north - fine[1]) / res - 1e-6) * res
    return west, south, east, north


def full_physics_px(domain, reader, patch_px):
    """Side of the ONE physics tile covering the whole domain (no stitching): the snapped
    extent rounded up to whole HRRR cells (so the solve is concentric with its HRRR block)
    AND whole model patches (the physics predictor is built at this size)."""
    res = domain.res_m
    _, _, coarse_res = reader.grid_origins()
    step = math.lcm(int(round(coarse_res / res)), int(patch_px))
    west, south, east, north = _physics_extent(domain, reader)
    extent = max(east - west, north - south) / res
    return int(math.ceil(extent / step - 1e-9)) * step


def physics_tiles(domain, reader, tile_px, stride):
    """The physics tile lattice for a domain: NW-anchored, striding east and south.

    The start is moved OUTWARD (west/north, by less than one cell) onto an HRRR cell edge so
    that each tile, a whole number of cells wide, is concentric with its HRRR block as in
    training. Tiles continue until they pass both the east and south domain edges; the
    stitched field is clipped back to the domain. Returns a :class:`Domain` whose
    ``tiles`` are bottom-left ``(row, col)`` indices, as :class:`Mosaic` expects."""
    res = domain.res_m
    _, _, coarse_res = reader.grid_origins()
    ratio = coarse_res / res
    if not np.isclose(ratio, round(ratio)) or stride % round(ratio) or tile_px % round(ratio):
        raise ValueError(f"Physics tile ({tile_px}) and stride ({stride}) must be whole {ratio:g} px HRRR cells")
    west, south, east, north = _physics_extent(domain, reader)
    cell = int(round(ratio))
    ncols = 1 + max(0, math.ceil(((east - west) / res - tile_px) / stride - 1e-9))
    nrows = 1 + max(0, math.ceil(((north - south) / res - tile_px) / stride - 1e-9))
    # The lattice is the extent rounded up to whole HRRR cells; the last column / row shifts
    # INWARD onto its edge (a larger overlap; the interior stitch still cuts it at the midpoint
    # between the two solve centres) instead of striding past it — a 7560 px tile would
    # otherwise reach 5000+ px beyond the domain, outside HRRR coverage.
    nx = max(tile_px, math.ceil((east - west) / res / cell - 1e-9) * cell)
    ny = max(tile_px, math.ceil((north - south) / res / cell - 1e-9) * cell)
    x = west + (np.arange(nx) + 0.5) * res
    y = north - ny * res + (np.arange(ny) + 0.5) * res
    rows = sorted({max(0, ny - tile_px - r * stride) for r in range(nrows)}, reverse=True)  # NW first
    cols = sorted({min(c * stride, nx - tile_px) for c in range(ncols)})
    tiles = [(r, c) for r in rows for c in cols]
    box = shapely.box(west, north - ny * res, west + nx * res, north)
    return Domain(x, y, np.ones((ny, nx), bool), tiles, tile_px, stride, res, box, domain.crs)


def stitch_physics(predictor, reader, domain, init, lead, *, tile_px, stride, blend, scratch, tile_batch=1):
    """Solve the physics mean on :func:`physics_tiles` and stitch with ``Mosaic``, clipped to
    the domain. The default rule is ``interior`` at half-tile
    stride: a centre crop, every pixel from the solve whose centre is nearest, the overlaps
    cut at the midpoint between the two centres, nothing blended (also where the last row /
    column shifted inward); ``linear`` blends the overlaps centre-weighted. Returns
    ``(2, H, W)`` u/v [m/s] on the searchlight domain grid and the tile count."""
    import time

    res = domain.res_m
    tiles = physics_tiles(domain, reader, tile_px, stride)
    mosaic = Mosaic(tiles, 2, scratch, blend)
    n_tiles, t0, report = len(tiles.tiles), time.monotonic(), max(1, len(tiles.tiles) // 10)
    mode = "full-domain solve" if n_tiles == 1 else f"{blend} stitch, stride {stride} px"
    print(f"[physics] {n_tiles} tile(s) of {tile_px} px ({mode}) ...", flush=True)
    for j in range(0, n_tiles, tile_batch):
        chunk = tiles.tiles[j : j + tile_batch]
        samples = [reader(tiles.centre(tile), init, lead) for tile in chunk]
        batch = {k: torch.stack([s[k] for s in samples]).to(predictor.device) for k in samples[0]}
        _, _, _, cond = split_batch(batch, predictor.model)
        mean = solve_physics_mean(predictor.spec, batch, cond)
        uv = torch.stack([mean["u_mean"], mean["v_mean"]], dim=1)[:, :, 0].float().cpu().numpy()
        for tile, fields in zip(chunk, uv):
            mosaic.add(tile, fields)
        if (j // tile_batch) % report == 0 or j + tile_batch >= n_tiles:
            done, dt = min(j + tile_batch, n_tiles), time.monotonic() - t0
            print(
                f"[physics] {done}/{n_tiles} tiles in {dt / 60:.1f} min ({(n_tiles - done) * dt / done / 60:.1f} min left)",
                flush=True,
            )
    full = mosaic.finish()
    i0 = int(round((domain.x[0] - tiles.x[0]) / res))
    j0 = int(round((domain.y[0] - tiles.y[0]) / res))
    n = len(domain.x)
    if not (np.isclose(tiles.x[i0], domain.x[0]) and np.isclose(tiles.y[j0], domain.y[0])):
        raise ValueError("Physics tiles are not on the searchlight domain's pixel lattice")
    return np.array(full[:, j0 : j0 + n, i0 : i0 + n]), len(tiles.tiles)


def conv_decoder_halo_px(decoder) -> int:
    """Fine-pixel halo that makes :class:`ChunkedConvDecoder` exact for a ``CovariateDecoder``: its coefficient maps
    are 1x1 heads on the tokens, upsampled bicubically (2 token cells of reach), and every other term is pointwise.
    Two tokens plus one token of margin."""
    return 3 * int(decoder.patch)


class ChunkedConvDecoder(nn.Module):
    """Exact spatially chunked ``CovariateDecoder`` decode (inference only; no parameters of its own).

    The decoder is local (1x1 heads on tokens, bicubic upsampling, pointwise bases), so each core window
    decoded with a ``halo_px`` margin of its own tokens and skip pixels reproduces the full-domain decode
    exactly, chunk-edge effects staying in the halo; chunks that touch the domain edge keep the decoder's own
    edge rule. Cuts the decoder's peak (every term is a full-resolution map) to one chunk's worth."""

    def __init__(self, decoder, token_patch, core_px=2048, halo_px=None):
        super().__init__()
        self.decoder = decoder
        self.token_patch = int(token_patch)
        self.core_px = int(core_px)
        self.halo_px = int(halo_px) if halo_px is not None else conv_decoder_halo_px(decoder)
        if self.core_px % self.token_patch or self.halo_px % self.token_patch:
            raise ValueError(
                f"conv decoder chunk ({core_px}) and halo ({self.halo_px}) must be whole {token_patch} px tokens"
            )

    def forward(self, tokens, skip=None):
        b, _d, t, h, w = tokens.shape
        p = self.token_patch
        core, halo = self.core_px // p, self.halo_px // p
        if skip is not None and tuple(skip.shape[-2:]) != (h * p, w * p):
            raise ValueError(f"skip {tuple(skip.shape[-2:])} is not on the token grid x {p} px ({h * p}, {w * p})")
        out = None
        for y0 in range(0, h, core):
            for x0 in range(0, w, core):
                y1, x1 = min(y0 + core, h), min(x0 + core, w)
                a0, a1 = max(y0 - halo, 0), min(y1 + halo, h)
                b0, b1 = max(x0 - halo, 0), min(x1 + halo, w)
                sub_skip = None if skip is None else skip[..., a0 * p : a1 * p, b0 * p : b1 * p]
                sub = self.decoder(tokens[..., a0:a1, b0:b1], sub_skip)
                if out is None:
                    out = sub.new_empty(b, sub.shape[1], t, h * p, w * p)
                out[..., y0 * p : y1 * p, x0 * p : x1 * p] = sub[
                    ..., (y0 - a0) * p : (y1 - a0) * p, (x0 - b0) * p : (x1 - b0) * p
                ]
        assert out is not None
        return out


class SearchlightPredictor:
    """The checkpoint's model at domain geometry with the FOV mask and real-position RoPE."""

    def __init__(
        self,
        predictor,
        domain,
        *,
        fov_px,
        group_px=64.0,
        margin_cells=1,
        dense=False,
        attn_fp32=None,
        conv_chunk_px=0,
        conv_halo_px=None,
        registered_rope="real",
    ):
        """``registered_rope`` (hrrr_registered checkpoints): where RoPE puts the registered coarse tokens. ``real``
        (the default) = their true centres, ``size / n`` px apart (28.8 px for 5 cells per 144 px); ``nominal``
        = what training's centre-aligned coordinates used, the model's ``resolution`` spacing (30 px for 3 km)
        centred on the domain, which reproduces the tiled predictor exactly on a training-size domain."""
        if registered_rope not in ("real", "nominal"):
            raise ValueError(f"registered_rope must be real or nominal, got {registered_rope!r}")
        self.predictor, self.domain = predictor, domain
        self.size = len(domain.x)
        self.device = predictor.device
        check_supported(predictor.model)
        registered = bool(predictor.cfg.get("hrrr_registered", False))
        model = build_domain_model(
            predictor, domain_input_sizes(predictor.model, self.size, margin_cells, registered), self.device
        )
        # Attention precision at inference: None keeps the checkpoint's `attn_fp32`; True upcasts q/k/v to fp32
        # inside flex_attention (3 x the bf16 q/k/v memory extra at domain scale), False keeps them bf16.
        attns = [blk.attn for blk in model.blocks if hasattr(blk, "attn") and hasattr(blk.attn, "attn_fp32")]
        if attn_fp32 is not None:
            for attn in attns:
                attn.attn_fp32 = bool(attn_fp32)
        self.attn_fp32 = bool(attns[0].attn_fp32) if attns else None
        self.conv_chunk = None
        if int(conv_chunk_px or 0) > 0 and len(getattr(model, "conv_decoders", [])):
            # Covariate / conv decoders: decode in exact halo'd spatial chunks (their terms are full-resolution maps).
            patch = int(model.stream_infos[0].patch[-1])
            for i, dec in enumerate(model.conv_decoders):
                model.conv_decoders[i] = ChunkedConvDecoder(dec, patch, int(conv_chunk_px), conv_halo_px)
            self.conv_chunk = {"chunk_px": int(conv_chunk_px), "halo_px": model.conv_decoders[0].halo_px}
        self.model = model
        # The domain reader: identical routing/normalization, one crop of the whole domain.
        self.reader = TileReader(
            SimpleNamespace(
                cfg=predictor.cfg, model=model, size=self.size, frames=predictor.frames, ref_frame=predictor.ref_frame
            )
        )
        self.first = input_first_pixels(model, self.reader, domain)
        self.grids = stream_grids(model, self.first)
        self.registered_rope = registered_rope if registered else None
        if registered:
            for g, info in zip(self.grids, model.stream_infos):
                if info.resolution[-1] != model.stream_infos[0].resolution[-1]:
                    if registered_rope == "nominal":
                        g.dy = float(info.patch[1] * info.resolution[1] / model.stream_infos[0].resolution[1])
                        g.dx = float(info.patch[2] * info.resolution[2] / model.stream_infos[0].resolution[2])
                        g.y0, g.x0 = (self.size - (g.h - 1) * g.dy) / 2, (self.size - (g.w - 1) * g.dx) / 2
                    else:
                        g.dy, g.dx = self.size / g.h, self.size / g.w
                        g.y0, g.x0 = g.dy / 2, g.dx / 2
        apply_real_rope(model, self.grids)
        self.counts = fov_counts(model, fov_px)
        self.windows = token_windows(self.grids, self.counts)
        if dense:
            model.attention_override = dense_keep_mask(self.windows).to(self.device)
            self.mask_stats = {"tokens": len(self.windows.stream), "backend": "dense SDPA"}
        else:
            model.attention_override, self.mask_stats = searchlight_block_mask(self.windows, group_px, self.device)
            self.mask_stats["backend"] = "flex BlockMask"
        hrrr = model.input_configs["hrrr"]
        self.hrrr_first = self.first["hrrr"]
        self.hrrr_spacing = (
            self.size / int(hrrr.size[-1])
            if registered
            else float(hrrr.resolution[2]) / float(next(iter(model.input_configs.values())).resolution[2])
        )

    def read(self, init, lead):
        return self.reader(self.domain.centre((0, 0)), init, lead)

    @torch.no_grad()
    def __call__(self, sample, physics, latents, *, return_result=False, dropout_context=None, amp=None):
        """``physics`` (2, H, W) stitched mean [m/s]; ``latents`` (K, 1, rank). ``amp``: None = bf16 autocast on
        CUDA (the Searchlight default, a memory lever for domains of 500 km and more); False runs the forward in
        fp32 like the validator.

        Returns members ``(K, 2, H, W)``, the HRRR background ``(2, H, W)`` and each
        member's network correction ``decode(delta)`` ``(K, 2, H, W)`` [m/s], taken from
        the network output BEFORE it is added to the physics mean."""
        self.model.eval()
        spec = self.predictor.spec
        use_amp = self.device.type == "cuda" if amp is None else bool(amp)
        batch = {k: v.unsqueeze(0).to(self.device) for k, v in sample.items()}
        targets, _, meta, cond = split_batch(batch, self.model)
        # Fine conditioning other than the physics' terrain / HRRR in bf16, ONE tensor shared by `batch` and
        # `cond`: the patchify convs run under autocast anyway, and the fp16 + fp32 twins of a 1500 km
        # embedding (29 + 58 GB) pinned for the whole forward do not fit beside the activations.
        if use_amp:  # the autocast (amp) path; CPU convs need matching fp32 dtypes
            for k, v in cond.items():
                if k != "terrain" and not k.startswith("hrrr") and v.dim() == 5:
                    batch[k] = cond[k] = v.to(torch.bfloat16)
        ps = spec["prior_spec"]
        t_fine = int(cond["terrain"].shape[2])
        hrrr = select_frames(cond["hrrr"].float(), t_fine, ps.get("ref_frame"))
        uv = hrrr[:, list(ps["hrrr_uv"])] * ps["hrrr_std"] + ps["hrrr_mean"]  # (1, 2, T, h, w) physical
        if self.reader.registered:
            bg = select_frames(batch["bg_lift"][:, list(ps["hrrr_uv"])].float(), t_fine, ps.get("ref_frame"))
        else:
            bg = georef_bicubic(uv, self.hrrr_first, self.hrrr_spacing, self.size)  # (1, 2, T, H, W)
        a = torch.from_numpy(np.asarray(physics, np.float32)).to(self.device)[None, :, None].expand_as(bg)
        mean = {"u_mean": a[:, 0], "v_mean": a[:, 1], "u_bg": bg[:, 0], "v_bg": bg[:, 1], "diag": {}}
        ensemble = bool(getattr(self.predictor, "ensemble", True))  # False on a deterministic checkpoint (K = 1)
        result = ensemble_shaped(
            correct_physics_mean(
                self.model,
                targets,
                meta,
                cond,
                spec,
                mean,
                amp=use_amp,
                num_members=len(latents) if ensemble else 1,
                z=latents.to(self.device)
                if ensemble
                and getattr(self.model, "fgn_ensemble", True)
                and getattr(self.model, "fgn_noise_enabled", True)
                else None,
                dropout_context=dropout_context if ensemble else None,
                batch=batch,
            )
        )
        if return_result:
            return result, batch, bg
        fields = torch.stack([result["u_final"][0], result["u_final"][1]], dim=2)[:, 0, :, 0]  # K, 2, H, W
        delta = result["delta"][:, 0, :, 0]  # K, 2, H, W: decode(delta_z), pre-addition
        return fields.float().cpu().numpy(), bg[0, :, 0].float().cpu().numpy(), delta.float().cpu().numpy()

    def close(self):
        self.reader.close()
