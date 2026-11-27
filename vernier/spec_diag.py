"""Spectral / EO-imprint diagnostic by land type (``val.spec_diag``), for the dense generated field, the physics prior
and their difference, per 144 px val tile.

Per tile, variable and wavelength band (``BANDS_M``), from Hann-windowed rFFTs:

* ``lp_gen`` / ``lp_prior`` / ``lp_diff``: ln band power of the generated field, the prior and gen - prior (physical units).
* ``r2eo_*``: share of that field's band variance linearly explained by the OlmoEarth embedding's top ``N_EO_PC``
  principal components (per tile), fitted on the band's Fourier coefficients, chance-corrected
  (``(R^2 - p/n) / (1 - p/n)``, n = the band's independent coefficients); NaN (not pooled) where n < 5 p, i.e. for the
  2-7 km band with the embedding PCs. ``r2eo_diff`` = how much of the model's departure from the prior is phase-locked to the
  embedding -- the EO-imprint measure. ``r2eo_prior`` is the prior's own (roughness) EO locking, for reference.
* ``r2ter_*``: the same with terrain elevation as the single regressor (plain magnitude-squared coherence).

Tiles are grouped by relief (elevation std over the tile: flat / hilly / mountain), by dominant NLCD group and by
relief x {crops, pasture, developed, forest, grass_shrub}; plus ``all``. Each metric is pooled as a plain mean over the
tiles of a group (``val_specdiag/<grouping>/<label>/<var>/<metric>@<band>``; ``.../frac_tiles`` = the group's share of all tiles)."""

from __future__ import annotations

import torch

# (100, 800): the owner's imprint band of 2026-11-02; on the 100 m grid it holds every wavelength from the ~141 m diagonal
# Nyquist up to 800 m. (200, 800): the imprint HEADLINE from 2026-11-06 -- the span of the wind spectral ceiling's bands
# (phys_head.spec_bands_m of the S2 recipe: 200-400 / 400-600 / 600-800 m), so the imprint is read on the same scales the
# loss caps; (100, 800) is kept for continuity with the evals scored before. New bands are appended last so the earlier
# bands keep their positions.
IMPRINT_BAND_M: tuple[float, float] = (200.0, 800.0)
BANDS_M: tuple[tuple[float, float], ...] = (
    (2000.0, 7200.0),
    (700.0, 2000.0),
    (300.0, 700.0),
    (200.0, 300.0),
    (100.0, 800.0),
    IMPRINT_BAND_M,
)
RELIEF_EDGES_M = (15.0, 75.0)  # elevation std over the tile: < 15 m flat, 15-75 m hilly, > 75 m mountain
RELIEF_LABELS = ("flat", "hilly", "mountain")
N_EO_PC = 8
HANN_DOF = 2.25  # 2-D Hann window: ~1.5 x 1.5 equivalent bins per independent Fourier coefficient
LC_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("water", (11, 12)),
    ("developed", (21, 22, 23, 24)),
    ("barren", (31,)),
    ("forest", (41, 42, 43)),
    ("grass_shrub", (51, 52, 71, 72, 73, 74)),
    ("pasture", (81,)),
    ("crops", (82,)),
    ("wetland", (90, 95)),
)
LC_CROSS = ("crops", "pasture", "developed", "forest", "grass_shrub")


def _tag(lo: float, hi: float) -> str:
    return f"{int(lo)}_{int(hi)}"


def _band_masks(h: int, w: int, dx: float, device) -> list[torch.Tensor]:
    ky = torch.fft.fftfreq(h, d=dx, device=device)[:, None]
    kx = torch.fft.rfftfreq(w, d=dx, device=device)[None, :]
    lam = 1.0 / torch.sqrt(ky**2 + kx**2).clamp_min(1e-12)
    lam[0, 0] = float("inf")
    return [((lam >= lo) & (lam < hi)).reshape(-1) for lo, hi in BANDS_M]


def _fft(x: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """(N, H, W) real -> (N, H*(W//2+1)) complex, mean removed, Hann-windowed (NaN cells -> the tile mean)."""
    x = torch.nan_to_num(x - x.nanmean(dim=(-2, -1), keepdim=True), nan=0.0, posinf=0.0, neginf=0.0) * win
    return torch.fft.rfft2(x).reshape(x.shape[0], -1)


def _r2(y: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Chance-corrected share of |y|^2 explained by a complex least-squares fit on X. y (N, n), X (N, n, p) -> (N,)."""
    n, p = y.shape[1] / HANN_DOF, X.shape[2]  # Hann-windowed coefficients are correlated: ~n / 2.25 independent
    if n < 5 * p:  # too few independent coefficients for a stable fit (the 2-7 km band with 8 PCs)
        return torch.full((y.shape[0],), float("nan"), device=y.device)
    # ridge-regularized normal equations: a tile with a constant (or all-NaN-filled) embedding / flat terrain gives a
    # rank-deficient X, which plain lstsq on CUDA refuses; those regressors then simply explain nothing
    G = X.mH @ X
    lam = 1e-6 * G.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-30)
    G = G + lam[:, None, None] * torch.eye(p, dtype=G.dtype, device=G.device)
    # solve_ex never raises: a system that is still singular, or non-finite (e.g. NaN principal components of an
    # embedding tile with no data), explains nothing measurable -> NaN, so the tile drops out of the pool. CPU LAPACK
    # already returned NaN for these; cuSOLVER raised and killed the AlphaEarth eval (2026-11-04).
    beta, info = torch.linalg.solve_ex(G, X.mH @ y.unsqueeze(-1))
    res = y.unsqueeze(-1) - X @ beta
    r2 = 1.0 - (res.abs() ** 2).sum((1, 2)) / (y.abs() ** 2).sum(1).clamp_min(1e-30)
    c = p / n
    out = (r2 - c) / (1.0 - c)
    bad = (info != 0) | ~torch.isfinite(G).flatten(1).all(1)
    return torch.where(bad, torch.full_like(out, float("nan")), out)


def tile_labels(elev_m: torch.Tensor, nlcd: torch.Tensor | None) -> dict[str, list[str]]:
    """Per-tile group labels. elev_m (N, H, W) metres; nlcd (N, H, W) raw NLCD codes or None."""
    sd = elev_m.flatten(1).std(1)
    rel = [RELIEF_LABELS[int((s > RELIEF_EDGES_M[0]).item()) + int((s > RELIEF_EDGES_M[1]).item())] for s in sd]
    out = {"all": ["all"] * len(rel), "relief": rel}
    if nlcd is not None:
        codes = nlcd.flatten(1).long()
        frac = torch.stack(
            [torch.isin(codes, torch.tensor(c, device=codes.device)).float().mean(1) for _, c in LC_GROUPS], 1
        )
        dom = [LC_GROUPS[int(i)][0] if float(f.max()) > 0 else "none" for i, f in zip(frac.argmax(1), frac)]
        out["landcover"] = dom
        out["relief_x_landcover"] = [f"{r}_{d}" if d in LC_CROSS else "" for r, d in zip(rel, dom)]
    return out


@torch.no_grad()
def spectral_sums(
    gen: torch.Tensor,
    prior: torch.Tensor | None,
    eo: torch.Tensor | None,
    elev_m: torch.Tensor,
    nlcd: torch.Tensor | None,
    var_names: list[str],
    dx: float = 100.0,
    *,
    ensemble_mean: torch.Tensor | None = None,
) -> dict[str, tuple[float, float]]:
    """gen / prior (N, V, H, W) physical units in ``var_names`` order (u10 / v10 -> an extra wind-speed 'ws'),
    eo (N, E, H, W) embedding (any scale), elev_m (N, H, W), nlcd (N, H, W) or None.
    Optional ``ensemble_mean`` is the mean physical field, not mean member speed or mean R²;
    it adds only ``r2eo_gen@*`` under ``val_ens_mean/specdiag/``, reusing the EO PCs and groups.
    Returns {key: (sum, count)}.
    """
    N, _, H, W = gen.shape
    dev = gen.device
    win = (
        torch.hann_window(H, periodic=False, device=dev)[:, None]
        * torch.hann_window(W, periodic=False, device=dev)[None, :]
    ).float()
    masks = _band_masks(H, W, dx, dev)

    def _with_ws(x: torch.Tensor | None) -> tuple[torch.Tensor | None, list[str]]:
        if x is None:
            return None, list(var_names)
        names = list(var_names)
        if "u10" in names and "v10" in names:
            ws = torch.hypot(x[:, names.index("u10")], x[:, names.index("v10")]).unsqueeze(1)
            return torch.cat([x, ws], 1), names + ["ws"]
        return x, names

    g, names = _with_ws(gen.float())
    assert g is not None
    if ensemble_mean is not None and ensemble_mean.shape != gen.shape:
        raise ValueError("ensemble_mean must have the same shape as gen")
    gm, _ = _with_ws(ensemble_mean.float() if ensemble_mean is not None else None)
    p, _ = _with_ws(prior.float() if prior is not None else None)
    eoF = None
    if eo is not None:  # per-tile top-N_EO_PC principal components of the embedding
        e = torch.nan_to_num(eo.float().flatten(2), nan=0.0, posinf=0.0, neginf=0.0)
        e = e - e.mean(2, keepdim=True)
        k = min(N_EO_PC, e.shape[1])
        U, S, _ = torch.linalg.svd(e @ e.transpose(1, 2))
        pcs = (U[:, :, :k].transpose(1, 2) @ e).reshape(N, k, H, W)
        eoF = torch.stack([_fft(pcs[:, j], win) for j in range(k)], -1)  # (N, nk, k)
    terF = _fft(elev_m.float(), win).unsqueeze(-1)  # (N, nk, 1)
    labels = tile_labels(elev_m.float(), nlcd)
    out: dict[str, list[float]] = {}

    def acc(key: str, vals: torch.Tensor, prefix: str = "val_specdiag") -> None:
        v = vals.detach().cpu().tolist()
        for grouping, labs in labels.items():
            for lab, x in zip(labs, v):
                if not lab or x != x:  # empty label or NaN
                    continue
                kk = f"{prefix}/{grouping}/{lab}/{key}"
                s = out.setdefault(kk, [0.0, 0.0])
                s[0] += float(x)
                s[1] += 1.0

    # tile share per group: 1 for tiles in the group, 0 otherwise, over all tiles (x n_kept = tile count)
    for grouping, labs in labels.items():
        for lab in sorted(set(labs) - {""}):
            kk = f"val_specdiag/{grouping}/{lab}/frac_tiles"
            s = out.setdefault(kk, [0.0, 0.0])
            s[0] += float(sum(1 for x in labs if x == lab))
            s[1] += float(N)
    for vi, vn in enumerate(names):
        fields = {"gen": _fft(g[:, vi], win)}
        meanF = _fft(gm[:, vi], win) if gm is not None and eoF is not None else None
        if p is not None:
            fields["prior"] = _fft(p[:, vi], win)
            fields["diff"] = _fft(g[:, vi] - p[:, vi], win)
        for (lo, hi), m in zip(BANDS_M, masks):
            tag = _tag(lo, hi)
            if meanF is not None and eoF is not None:
                Fb_mean = meanF[:, m]
                pw_mean = (Fb_mean.abs() ** 2).mean(1)
                acc(
                    f"{vn}/r2eo_gen@{tag}",
                    torch.where(pw_mean > 1e-20, _r2(Fb_mean, eoF[:, m]), float("nan")),
                    prefix="val_ens_mean/specdiag",
                )
            for fn, F in fields.items():
                Fb = F[:, m]
                pw = (Fb.abs() ** 2).mean(1)
                # a tile with no power in the band (all-NaN field filled with its mean, or gen == prior exactly for
                # `diff`) has nothing to explain: skip it (NaN is not pooled) instead of scoring R^2 = 1
                ok = pw > 1e-20
                nan = torch.full_like(pw, float("nan"))
                acc(f"{vn}/lp_{fn}@{tag}", torch.where(ok, torch.log(pw.clamp_min(1e-30)), nan))
                if eoF is not None:
                    acc(f"{vn}/r2eo_{fn}@{tag}", torch.where(ok, _r2(Fb, eoF[:, m]), nan))
                acc(f"{vn}/r2ter_{fn}@{tag}", torch.where(ok, _r2(Fb, terF[:, m]), nan))
    return {k: (v[0], v[1]) for k, v in out.items()}
