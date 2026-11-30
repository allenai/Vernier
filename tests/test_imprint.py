"""Embedding-imprint monitors: the val/<var>/imprint/<src>_edge_share and imprint2 metrics."""

from __future__ import annotations

import torch

from vernier.metrics import edge_share_sums, edge_share_sums_by_octave, imprint2_sums, static_edge

D, H = 32, 16


def test_edge_share_reads_co_location_with_static_edges():
    g = torch.Generator().manual_seed(3)
    static = torch.randn(2, 3, 1, 48, 48, generator=g).cumsum(-1).cumsum(-2) / 48  # smooth random land cover
    e = static_edge(static[:, :, 0])
    assert e.shape == (2, 48, 48)
    on_edge = (e > torch.quantile(e.flatten(1), 0.9, dim=1)[:, None, None])[:, None, None]  # the top-10 % edge pixels
    imprinted = torch.randn(2, 4, 1, 48, 48, generator=g) * on_edge  # fine texture only on the edges
    on, total = edge_share_sums(imprinted, static)
    assert on.shape == (4,) and torch.all(on / total > 0.4)
    noise = torch.randn(2, 4, 1, 48, 48, generator=g)  # no preference: the edge set holds ~10 % of the energy
    on, total = edge_share_sums(noise, static)
    assert torch.all((on / total - 0.10).abs() < 0.04)
    on_o, tot_o = edge_share_sums_by_octave(noise, static)  # per octave, fine -> coarse; pooled == the two finest
    assert on_o.shape == (4, 4) and torch.allclose(on_o[:2].sum(0), on) and torch.allclose(tot_o[:2].sum(0), total)
    assert torch.all((on_o / tot_o - 0.10).abs() < 0.06)
    flat = torch.zeros(2, 3, 1, 48, 48)
    flat[..., 24:] = 1.0  # one edge column: a flat static selects only its real edge, not every pixel
    on, total = edge_share_sums(noise, flat)
    assert torch.all(on / total < 0.08)


def _fields(seed=0, b=4, n=64):
    """Synthetic tiles: a blocky embedding (field parcels), smooth terrain, constant z0, a prior wind (u > 0: westerly)."""
    g = torch.Generator().manual_seed(seed)
    emb = torch.zeros(b, 3, n, n)
    blocks = torch.randn(b, 3, n // 8, n // 8, generator=g)
    emb = torch.nn.functional.interpolate(blocks, scale_factor=8, mode="nearest")  # 8-px parcels with sharp edges
    offs = torch.randint(
        0, 8, (b, 2), generator=g
    ).tolist()  # per-tile parcel grid offsets, so tiles' edges do not coincide
    emb = torch.stack([emb[i].roll((int(dy), int(dx)), (1, 2)) for i, (dy, dx) in enumerate(offs)])
    yy = torch.linspace(0, 1, n)[None, :, None].expand(b, n, n)
    terrain = torch.stack(
        [0.05 * yy, torch.zeros_like(yy), torch.zeros_like(yy), torch.ones_like(yy)], 1
    )  # smooth, flat (std < 20 m)
    z0 = torch.full((b, n, n), 0.1)
    uv = torch.stack([torch.full((b, n, n), 4.0), torch.zeros(b, n, n)], 1)
    return emb, terrain, z0, uv, g


def test_imprint2_block_copy_scores_high_and_noise_scores_one():
    emb, terrain, z0, uv, g = _fields()
    copy = emb[:, :1].repeat(1, 4, 1, 1) * 0.5  # a stencil copy of the embedding parcels in every variable
    noise = torch.randn(4, 4, 64, 64, generator=g)
    rs = torch.tensor([3.0, 5.0, 2.5, 2.5])
    c = imprint2_sums(copy, emb, terrain, z0, uv, rs)
    nz = imprint2_sums(noise, emb, terrain, z0, uv, rs)

    def mean(d, k):
        return float(d[k][0] / d[k][1])

    assert mean(c, "2/lift_embonly@200_400") > 3 and mean(c, "2/lift_embonly_flat@200_400") > 3
    assert mean(c, "2/jump_ratio_embonly") > 5 and mean(c, "2/jump_ratio_embonly_flat") > 5
    assert abs(mean(nz, "2/lift_embonly@200_400") - 1) < 0.25 and abs(mean(nz, "2/jump_ratio_embonly") - 1) < 0.25
    assert abs(mean(c, "2/lift_shuffled@200_400") - 1) < 0.6  # another tile's parcels: no preference
    assert mean(c, "2/excess_phys@200_400") > 0 and abs(mean(nz, "2/excess_phys@200_400")) < 0.3 * 2.5**2
    # a copy along u only is all along-wind under a westerly; symmetric about the edge -> asymmetry ~ 0
    copy_u = copy.clone()
    copy_u[:, 3] = 0
    cu = imprint2_sums(copy_u, emb, terrain, z0, uv, rs)
    assert mean(cu, "wind/along_frac@200_400") > 0.9 and abs(mean(cu, "wind/asym_embonly@200_400")) < 0.15
    # a response that lags downwind of each edge: positive asymmetry
    lag = torch.roll(copy, shifts=2, dims=3)  # shifted toward +col = downwind of a westerly
    cl = imprint2_sums(lag, emb, terrain, z0, uv, rs)
    assert mean(cl, "wind/asym_embonly@200_400") > 0.1
    # z0 edges co-located with embedding edges remove those pixels from the embedding-only set
    z0e = torch.where(emb[:, 0] > 0, 0.5, 0.05)
    cz = imprint2_sums(copy, emb, terrain, z0e, uv, rs)
    assert cz["2/lift_embonly@200_400"][1] <= c["2/lift_embonly@200_400"][1]


def test_imprint2_correlation_family():
    emb, terrain, z0, uv, g = _fields(seed=1)
    rs = torch.tensor([3.0, 5.0, 2.5, 2.5])
    n = 64
    # a smooth prior residual (terrain-like bumps) and a terrain with the same bumps so TPI is meaningful
    yy, xx = torch.meshgrid(torch.linspace(0, 6.28, n), torch.linspace(0, 6.28, n), indexing="ij")
    bumps = (torch.sin(3 * yy) * torch.cos(2 * xx))[None].expand(4, n, n)
    prior = bumps[:, None].repeat(1, 4, 1, 1) * 0.3 + 0.02 * torch.randn(4, 4, n, n, generator=g)
    terr_b = terrain.clone()
    terr_b[:, 0] = 0.2 * bumps + terrain[:, 0]  # not flat any more (bumps ~ 140 m)

    def mean(d, k):
        return float(d[k][0] / d[k][1])

    # delta = +prior -> corr_prior ~ +1 ; delta = -prior -> ~ -1
    dp = imprint2_sums(prior, emb, terr_b, z0, uv, rs, prior_resid=prior)
    dm = imprint2_sums(-prior, emb, terr_b, z0, uv, rs, prior_resid=prior)
    assert mean(dp, "0/corr_prior@200_400") > 0.9 and mean(dm, "0/corr_prior@200_400") < -0.9
    # a correction that follows terrain position correlates with TPI (scalar channels), a copy of the embedding does not
    tpi_like = (terr_b[:, 0] - torch.nn.functional.avg_pool2d(terr_b[:, 0][:, None], 7, 1, 3)[:, 0])[:, None].repeat(
        1, 4, 1, 1
    )
    dt = imprint2_sums(tpi_like, emb, terr_b, z0, uv, rs)
    assert mean(dt, "0/corr_tpi300@200_400") > 0.5
    copy = emb[:, :1].repeat(1, 4, 1, 1) * 0.5
    noise = torch.randn(4, 4, n, n, generator=g)
    dc = imprint2_sums(copy, emb, terrain, z0, uv, rs, prior_resid=prior)
    dn = imprint2_sums(noise, emb, terrain, z0, uv, rs, prior_resid=prior)
    # partial edge correlation and HSIC: high for the copy, ~0 for noise, the null ~ the noise level
    assert mean(dc, "2/pcorr_edge_emb@200_400") > 0.3 and abs(mean(dn, "2/pcorr_edge_emb@200_400")) < 0.1
    assert mean(dc, "2/hsic_emb@200_400") > 3 * mean(dc, "2/hsic_emb_null@200_400")
    assert mean(dn, "2/hsic_emb@200_400") < 0.05 and mean(dc, "2/hsic_emb_flat@200_400") > 0.03
    # the prior's own calibration keys exist and a smooth prior is not embedding-locked
    assert abs(mean(dc, "2/pcorr_edge_emb_prior@200_400")) < 0.15 and mean(dc, "2/hsic_emb_prior@200_400") < 0.1


def test_imprint2_degenerate_tiles_stay_finite():
    """A perfectly flat tile (zero terrain gradient, constant z0, constant embedding) is rank-deficient for the partial
    correlation / HSIC controls; the pooled sums must stay finite and such tiles must not count as valid."""
    from vernier.metrics import imprint2_sums

    torch.manual_seed(0)
    B, C, N = 3, 4, 96
    delta = torch.randn(B, C, N, N)
    emb = torch.randn(B, 64, N, N)
    emb[0] = 0.0  # constant embedding: no edges at all
    terrain = torch.randn(B, 4, N, N) * 0.01
    terrain[0] = 0.0
    terrain[1] = 0.0  # flat terrain with a real embedding
    z0 = torch.full((B, N, N), 0.1)
    out = imprint2_sums(delta, emb, terrain, z0, None, torch.tensor([[2.5, 2.5]]))
    bad = [k for k, (sm, n) in out.items() if not (torch.isfinite(sm) and torch.isfinite(n))]
    assert not bad, bad[:5]
    for k in ("0/pcorr_edge_emb@200_400", "0/hsic_emb@200_400"):
        sm, n = out[k]
        assert n <= B and torch.isfinite(sm), (k, sm, n)


def test_imprint2_without_wind_channels():
    """A model for T and Td alone: no wind prior and no wind pair (``uv_idx=()``), so both channels get the
    non-wind diagnostics and no wind key is written."""
    from vernier.metrics import imprint2_sums

    emb, terrain, z0, _uv, g = _fields()
    delta = torch.randn(4, 2, 64, 64, generator=g)
    out = imprint2_sums(delta, emb, terrain, z0, None, torch.tensor([3.0, 5.0]), uv_idx=())
    assert out and all(torch.isfinite(sm) and torch.isfinite(n) for sm, n in out.values())
    heads = {k.split("/", 1)[0] for k in out}
    assert heads == {"0", "1"}
    assert {"0/corr_tpi300@200_400", "1/corr_tpi300@200_400"} <= set(out)  # written for non-wind channels only
