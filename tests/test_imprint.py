"""Embedding-imprint tools (2026-10-22, wiki/imprint.md): the upwind fetch filter + EarthDiT input_fetch knob, the
val/<var>/imprint/<src>_edge_share monitor, and the two recipe-D arm configs."""

from __future__ import annotations

import pytest
import torch

from vernier.metrics import edge_share_sums, edge_share_sums_by_octave, imprint2_sums, static_edge
from vernier.models.earthdit import EarthDiT, InputConfig, fetch_kernels, upwind_fetch_filter
from vernier.train import load_cfg

D, H = 32, 16


def test_fetch_kernels_are_one_sided_and_normalised():
    k = fetch_kernels(2.0, 8, 1.0, "cpu", torch.float32)  # (8, 1, K, K)
    assert k.shape == (8, 1, 17, 17)
    assert torch.allclose(k.sum((-1, -2)), torch.ones(8, 1))
    r = k.shape[-1] // 2
    # bin 0 = wind blowing toward +col (westerly): sources sit at col <= centre (upwind), nothing east of it
    assert k[0, 0, :, r + 1 :].sum() == 0 and k[0, 0, :, :r].sum() > 0.5
    # bin 2 = toward +row (southerly on the south-first grid): sources at row <= centre
    assert k[2, 0, r + 1 :, :].sum() == 0 and k[2, 0, :r, :].sum() > 0.5


def test_fetch_filter_step_edge_follows_the_wind():
    x = torch.zeros(1, 1, 1, 32, 32)
    x[..., 16:] = 1.0  # 0 west of col 16, 1 east of it
    west = torch.zeros(1, 2, 1, 4, 4)
    west[:, 0] = 1.0  # u > 0: westerly
    y = upwind_fetch_filter(x, west, 3.0)[0, 0, 0, 16]
    assert torch.all(y[:16] == 0)  # nothing upwind of the western pixels is nonzero
    assert 0 < y[16] < y[20] < y[28] <= 1.0 + 1e-6 and torch.all(y[16:].diff() >= -1e-6)  # ramps up along the fetch
    east = -west
    z = upwind_fetch_filter(x, east, 3.0)[0, 0, 0, 16]
    assert (
        torch.allclose(z[16:], torch.ones(16)) and 0 < z[11] < z[15] < 1 and torch.all(z[:16].diff() >= -1e-6)
    )  # mirror
    # a uniform field is invariant whatever the wind, and calm pixels take the all-direction mean
    u = torch.full((2, 3, 1, 24, 24), 0.7)
    for uv in (west.expand(2, -1, -1, -1, -1), torch.zeros(2, 2, 1, 4, 4), torch.randn(2, 2, 1, 4, 4)):
        assert torch.allclose(upwind_fetch_filter(u, uv, 2.0), u, atol=1e-5)
    assert upwind_fetch_filter(x, torch.zeros(1, 2, 1, 4, 4), 3.0).shape == x.shape


def _model(**kw):
    torch.manual_seed(0)
    m = EarthDiT(
        inputs={"noise": InputConfig([2, 1, H, H], [1, 1, 1]), "emb": InputConfig([3, 1, H, H], [1, 1, 1])},
        nodes={
            "p0": {"type": "patchify", "inputs": ["noise"], "dim": D, "patch": [1, 4, 4]},
            "p1": {"type": "patchify", "inputs": ["emb"], "dim": D, "patch": [1, 4, 4]},
        },
        streams=["p0", "p1"],
        outputs=[{"stream_idx": 0, "out_channels": 2}],
        pos_embed_type="sincos",
        num_blocks=1,
        num_heads=2,
        zero_init_output=False,
        **kw,
    )
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():  # AdaLN-zero blocks are an identity at init: perturb so the emb stream reaches the output
        for prm in m.parameters():
            prm.add_(0.05 * torch.randn(prm.shape, generator=g))
    return m


def test_input_fetch_knob_filters_the_named_input_with_the_named_wind():
    g = torch.Generator().manual_seed(1)
    noise, emb, t = (
        torch.randn(2, 2, 1, H, H, generator=g),
        torch.randn(2, 3, 1, H, H, generator=g),
        torch.rand(2, generator=g),
    )
    base = _model().eval()
    fetched = _model(input_fetch={"emb": {"length_px": 2.0, "wind": "noise", "uv": [0, 1]}})
    fetched.load_state_dict(base.state_dict())
    fetched.eval()
    with torch.no_grad():
        ref = base(noise, t, emb=emb)
        out = fetched(noise, t, emb=emb)
        assert not torch.allclose(out, ref, atol=1e-4)
        pre = upwind_fetch_filter(emb, noise[:, :2], 2.0)  # == feeding the pre-filtered embedding to the plain model
        assert torch.allclose(out, base(noise, t, emb=pre), atol=1e-5)
    for bad in (
        {"emb": {"length_px": 2.0, "wind": "nope"}},
        {"emb": {"length_px": 0}},
        {"emb": {"length_px": 1, "wind": "noise", "uv": [0, 5]}},
    ):
        with pytest.raises(ValueError):
            _model(input_fetch=bad)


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


def test_psi_atrous_bank_and_no_static_input():
    """psi on the static split's à-trous bank: bands telescope to the prior; without static, psi only sees the prior."""
    from vernier.models.covariate_decoder import CovariateDecoder

    dim, out_ch, patch, static, prior = 16, 4, 4, [0, 1, 2], [3, 4, 5, 6]
    d = CovariateDecoder(dim, out_ch, patch, static, prior, hidden=16, k=4, psi_prior_bands=True, use_gain=False,
                         psi_atrous_octaves=2, psi_use_static=False).eval()  # fmt: skip
    assert d.psi_atrous == 2 and d.band_sigmas == () and d.psi[0].in_channels == 3 * out_ch
    pr = torch.randn(2, out_ch, 24, 24)
    bands = d._bands(pr)
    assert bands.shape == (2, 3 * out_ch, 24, 24)
    assert torch.allclose(bands.view(2, 3, out_ch, 24, 24).sum(1), pr, atol=1e-5)  # à-trous bands sum back exactly
    tokens, skip = torch.randn(2, dim, 1, 6, 6), torch.randn(2, 7, 1, 24, 24)
    out = d(tokens, skip)
    assert out.shape == (2, out_ch, 1, 24, 24)
    # psi ignores the static channels: perturbing them changes the output only through phi (zero-init heads -> no change)
    skip2 = skip.clone()
    skip2[:, :3] += 1.0
    assert torch.allclose(d(tokens, skip2), out)  # all heads zero-init: output 0 either way
    d_static = CovariateDecoder(dim, out_ch, patch, static, prior, hidden=16, k=4, psi_prior_bands=True, use_gain=False,
                                psi_atrous_octaves=2, psi_use_static=True)  # fmt: skip
    assert d_static.psi[0].in_channels == 3 + 3 * out_ch
    with pytest.raises(ValueError):
        CovariateDecoder(dim, out_ch, patch, static, prior, psi_prior_bands=True, use_gain=False, psi_atrous_octaves=0)


def test_phi_fine_off_zeroes_the_finest_octaves_only():
    from vernier.models.covariate_decoder import CovariateDecoder

    dim, out_ch, patch, static, prior = 16, 4, 4, [0, 1, 2], [3, 4, 5, 6]
    torch.manual_seed(0)
    d = CovariateDecoder(dim, out_ch, patch, static, prior, hidden=16, k=4, static_bands=5, phi_fine_off=2).eval()
    with torch.no_grad():
        for h in d.output_heads():  # un-zero the heads so the terms are non-trivial
            h.weight.normal_(0, 0.1)
    comp = d.components(torch.randn(2, dim, 1, 12, 12), torch.randn(2, 7, 1, 48, 48))
    assert torch.all(comp["aphi_band_0"] == 0) and torch.all(comp["aphi_band_1"] == 0)
    assert comp["aphi_band_2"].abs().sum() > 0 and comp["aphi_band_4"].abs().sum() > 0
    with pytest.raises(ValueError):
        CovariateDecoder(dim, out_ch, patch, static, prior, static_bands=5, phi_fine_off=5)
    # psi with a split static basis is allowed (reviewer B's split-phi arm); multi is not
    g = CovariateDecoder(dim, out_ch, patch, static, prior, hidden=16, k=4, static_bands=5, output_groups=[[2, 3], [0, 1]],
                         group_mode="split", psi_prior_bands=True, use_gain=False)  # fmt: skip
    assert g(torch.randn(2, dim, 1, 12, 12), torch.randn(2, 7, 1, 48, 48)).shape == (2, out_ch, 1, 48, 48)
    with pytest.raises(ValueError):
        CovariateDecoder(
            dim,
            out_ch,
            patch,
            static,
            prior,
            static_bands=5,
            output_groups=[[2, 3], [0, 1]],
            group_mode="multi",
            psi_prior_bands=True,
            use_gain=False,
        )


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
