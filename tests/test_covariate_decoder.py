"""CovariateDecoder: zero start, no free texture, no patch grid, detail follows the statics."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from vernier.models.conv_decoder import ConvTokenDecoder
from vernier.models.covariate_decoder import CovariateDecoder
from vernier.train import load_cfg

DIM, OUT, P, NT = 32, 4, 8, 12  # 12x12 tokens -> 96x96 px
STATIC, PRIOR = list(range(0, 6)), list(range(6, 10))  # skip = 6 static ch + 4 prior ch


def _dec(**kw) -> CovariateDecoder:
    torch.manual_seed(0)
    return CovariateDecoder(DIM, OUT, P, STATIC, PRIOR, hidden=16, k=4, **kw).eval()


def _randomise_heads(d: CovariateDecoder) -> None:
    for m in d.output_heads():
        if m is not None:
            torch.nn.init.normal_(m.weight, std=0.5)


def _band_share(x: torch.Tensor, lo: float, hi: float, crop: int = 16) -> float:
    """Share of power at wavelengths in [lo, hi) px: interior crop, de-meaned, Hann-windowed (no
    FFT edge leakage). x: (B, C, T, H, W)."""
    x = x[:, :, 0, crop:-crop, crop:-crop].detach().float()
    x = x - x.mean(dim=(-1, -2), keepdim=True)
    n = x.shape[-1]
    w = torch.hann_window(n, periodic=False)
    f = torch.fft.fft2(x * w[:, None] * w[None, :]).abs().pow(2).mean(dim=(0, 1))
    k = torch.fft.fftfreq(n)
    kk = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    wl = torch.where(kk > 0, 1 / kk, torch.tensor(1e9))
    return float(f[(wl >= lo) & (wl < hi)].sum() / f.sum())


def test_starts_at_exactly_zero():
    d = _dec()
    out = d(torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P))
    assert out.shape == (2, OUT, 1, NT * P, NT * P) and out.abs().max() == 0


def test_uniform_land_surface_gives_no_fine_texture():
    """Constant statics, zero prior: power below 6 px (600 m) is ~1e-7 of the total, about 1000x less
    than the current conv decoder with random weights draws from the same tokens."""
    d = _dec()
    _randomise_heads(d)
    tok = torch.randn(4, DIM, 1, NT, NT)
    skip = torch.zeros(4, 10, 1, NT * P, NT * P)
    skip[:, :6] = 0.7  # uniform terrain / embedding, zero prior
    conv = ConvTokenDecoder(DIM, OUT, P, hidden=16).eval()
    torch.nn.init.normal_(conv.out.weight, std=0.5)
    cov, ref = _band_share(d(tok, skip), 0, 6), _band_share(conv(tok, None), 0, 6)
    assert cov < 1e-5 and ref > 50 * cov


def test_no_patch_grid_in_the_output():
    """Power at the 8 px token period is negligible (the bicubic + blur path cannot draw it)."""
    d = _dec()
    _randomise_heads(d)
    skip = torch.full((4, 10, 1, NT * P, NT * P), 0.3)
    assert _band_share(d(torch.randn(4, DIM, 1, NT, NT), skip), 7.5, 8.5) < 1e-4


def test_fine_detail_follows_a_static_edge():
    """A sharp land-surface edge (column 48): fine-scale energy sits on the edge, not elsewhere."""
    d = _dec()
    _randomise_heads(d)
    assert d.phi is not None
    phi0 = d.phi[0]
    assert isinstance(phi0, torch.nn.Conv2d)
    torch.nn.init.normal_(phi0.weight, std=1.0)
    skip = torch.zeros(2, 10, 1, NT * P, NT * P)
    skip[:, :6, :, :, 48:] = 1.0
    out = d(torch.randn(2, DIM, 1, NT, NT), skip)[:, :, 0].detach()
    fine = (out - torch.nn.functional.avg_pool2d(out, 5, 1, 2, count_include_pad=False))[..., 16:-16, :]
    col = fine.pow(2).mean(dim=(0, 1, 2))  # (W,)
    assert float(col[46:50].mean()) > 8 * float(torch.cat([col[16:40], col[56:80]]).mean())


def test_components_sum_to_the_output():
    d = _dec()
    _randomise_heads(d)
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    comp = d.components(tok, skip)
    out = d(tok, skip)[:, :, 0]
    assert set(comp) >= {"c", "aphi", "g", "gpf", "phi", "a_rms", "prior_fine"}
    assert torch.allclose(comp["c"] + comp["aphi"] + comp["gpf"], out, atol=1e-5)


def test_prior_fp32_keeps_the_fine_bands_exact_under_bf16_autocast():
    """prior_fp32: under bf16 autocast (training) prior_fine matches the fp32 computation; the
    default path rounds the prior to bf16 first and carries visible error."""
    tok = torch.randn(2, DIM, 1, NT, NT)
    skip = torch.randn(2, 10, 1, NT * P, NT * P)
    skip[:, 6:] = 1.5 + 0.1 * skip[:, 6:]  # a prior of ~1.5 z with small fine structure
    with torch.no_grad():
        ref = _dec().components(tok, skip)["prior_fine"].float()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            got = _dec(prior_fp32=True).components(tok, skip)["prior_fine"].float()
            legacy = _dec().components(tok, skip)["prior_fine"].float()
    err = lambda a: float((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())  # noqa: E731
    assert err(got) < 1e-5, err(got)
    assert err(legacy) > 1e-3, err(legacy)


def test_prior_fp32_components_sum_to_the_output():
    d = _dec(prior_fp32=True)
    _randomise_heads(d)
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    comp = d.components(tok, skip)
    out = d(tok, skip)[:, :, 0]
    assert torch.allclose(comp["c"] + comp["aphi"] + comp["gpf"], out, atol=1e-5)


@pytest.mark.parametrize("bands", [1, 5, 6])
@pytest.mark.parametrize("px", [144, 240])
def test_static_bands_zero_start_and_uniform_surface(bands, px):
    d = _dec(static_bands=bands)
    tok = torch.randn(1, DIM, 2, px // P, px // P)
    skip = torch.full((1, 10, 1, px, px), 0.7)
    with torch.no_grad():
        assert torch.count_nonzero(d(tok, skip)) == 0
        _randomise_heads(d)
        comp = d.components(tok, skip)
        out = d(tok, skip)
    assert out.shape == (1, OUT, 2, px, px)
    if bands > 1:
        # Every detail band vanishes on a uniform surface, including boundaries.
        for i in range(bands - 1):
            assert comp[f"aphi_band_{i}"].abs().max() < 1e-5
        torch.testing.assert_close(sum(comp[f"aphi_band_{i}"] for i in range(bands)), comp["aphi"])
        assert all(f"aphi_band_{i}_rms" in d.film_stats for i in range(bands))


@pytest.mark.parametrize("bands", [5, 6])
def test_repeat_single_band_head_preserves_predictions_and_input_gradients(bands):
    """Explicit warm-start conversion: band-major repetition telescopes to the old head."""
    old, new = _dec(), _dec(static_bands=bands)
    _randomise_heads(old)
    state = old.state_dict()
    state["head_a.weight"] = state["head_a.weight"].repeat(bands, 1, 1, 1)
    state["head_a.bias"] = state["head_a.bias"].repeat(bands)
    new.load_state_dict(state, strict=True)
    tok = torch.randn(1, DIM, 2, 7, 9, requires_grad=True)
    skip = torch.randn(1, 10, 1, 56, 72, requires_grad=True)
    ref, got = old(tok, skip), new(tok, skip)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)
    weight = torch.randn_like(ref)
    ref_grad = torch.autograd.grad((ref * weight).sum(), (tok, skip))
    got_grad = torch.autograd.grad((got * weight).sum(), (tok, skip))
    for a, b in zip(got_grad, ref_grad, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("amp", [False, True])
def test_static_band_checkpoint_matches_uncheckpointed_gradients(amp):
    from copy import deepcopy

    d = _dec(static_bands=5)
    _randomise_heads(d)
    recomputed = deepcopy(d).train()
    inputs = (torch.randn(1, DIM, 2, 5, 6), torch.randn(1, 10, 1, 40, 48))
    a = tuple(x.clone().requires_grad_() for x in inputs)
    b = tuple(x.clone().requires_grad_() for x in inputs)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected, actual = d(*a), recomputed(*b)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weight = torch.randn_like(expected)
    ga = torch.autograd.grad((expected * weight).sum(), (*a, *d.parameters()))
    gb = torch.autograd.grad((actual * weight).sum(), (*b, *recomputed.parameters()))
    for ref, got in zip(ga, gb, strict=True):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref)
    per_band = gb[2 + list(dict(recomputed.named_parameters())).index("head_a.weight")].flatten(1)
    assert (per_band.unflatten(0, (5, OUT * d.k)).abs().sum((1, 2)) > 0).all()


def test_bands_are_independently_selectable_and_reconstruct_static_basis():
    from vernier.metrics import atrous_bands

    d = _dec(static_bands=5)
    tok, skip = torch.randn(1, DIM, 1, 7, 9), torch.randn(1, 10, 1, 56, 72)
    # Select a different band at a time for output 0, basis feature 0.
    with torch.no_grad():
        phi = d.components(tok, skip)["phi"]
        bands = atrous_bands(phi, 4)
        torch.testing.assert_close(sum(bands), phi)
        assert d.head_a is not None and d.head_a.bias is not None
        for i in range(5):
            d.head_a.bias.zero_()
            d.head_a.bias[i * OUT * d.k] = 1.0
            comp = d.components(tok, skip)
            torch.testing.assert_close(comp["aphi"][:, 0], bands[i][:, 0], atol=1e-6, rtol=1e-5)
            assert torch.count_nonzero(comp["aphi"][:, 1:]) == 0
            for j in range(5):
                if i != j:
                    assert torch.count_nonzero(comp[f"aphi_band_{j}"]) == 0


@pytest.mark.parametrize("value", [0, 7, True, 2.5, "5"])
def test_invalid_static_band_count(value):
    with pytest.raises(ValueError, match="static_bands"):
        _dec(static_bands=value)


@pytest.mark.parametrize("groups", [None, [[2, 3], [0, 1]]])
def test_static_bands_fullgraph_compile_and_backward(groups):
    from copy import deepcopy

    reference = _dec(static_bands=5, output_groups=groups).train()
    _randomise_heads(reference)
    other = deepcopy(reference)
    compiled = torch.compile(other, backend="aot_eager", fullgraph=True)
    tok, skip = torch.randn(1, DIM, 1, 5, 6), torch.randn(1, 10, 1, 40, 48)
    expected, actual = reference(tok, skip), compiled(tok, skip)
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(actual)
    (expected * weight).mean().backward()
    (actual * weight).mean().backward()
    for a, b in zip(reference.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-7, rtol=1e-4)


@pytest.mark.parametrize("bands", [1, 5])
@pytest.mark.parametrize("prior", [False, True])
def test_grouped_heads_zero_start_and_channel_order(bands, prior):
    d = CovariateDecoder(
        8,
        4,
        8,
        [0, 1],
        [2, 3, 4, 5] if prior else None,
        hidden=8,
        k=2,
        static_bands=bands,
        output_groups=[[2, 3], [0, 1]],
        smooth_px=1,
    )
    tok, skip = torch.randn(1, 8, 2, 5, 7), torch.randn(1, 6, 1, 40, 56)
    assert torch.count_nonzero(d(tok, skip)) == 0
    assert len(d.output_heads()) == (6 if prior else 4)
    # Distinct variable/band coefficients catch accidental group-major A layout.
    with torch.no_grad():
        for group, module in zip(d.output_groups, d.group_heads):
            head = cast(torch.nn.ModuleDict, module)
            cast(torch.Tensor, cast(torch.nn.Conv2d, head["c"]).bias).copy_(torch.tensor(group) + 1.0)
            cast(torch.Tensor, cast(torch.nn.Conv2d, head["a"]).bias).copy_(
                torch.tensor([100 * b + 10 * v + k for b in range(bands) for v in group for k in range(2)])
            )
            if prior:
                cast(torch.Tensor, cast(torch.nn.Conv2d, head["g"]).bias).copy_(torch.tensor(group) + 11.0)
    c, a, g = d._coefficient_maps(torch.randn(2, 8, 5, 7))
    torch.testing.assert_close(c[0, :, 0, 0], torch.arange(1.0, 5.0))
    torch.testing.assert_close(
        a[0, :, 0, 0],
        torch.tensor([100 * b + 10 * v + k for b in range(bands) for v in range(4) for k in range(2)]).float(),
    )
    if prior:
        assert g is not None
        torch.testing.assert_close(g[0, :, 0, 0], torch.arange(11.0, 15.0))
    else:
        assert g is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_heads_are_independent_but_share_basis_and_backbone(dtype):
    d = CovariateDecoder(
        8, 4, 8, [0, 1], [2, 3, 4, 5], hidden=8, k=2, static_bands=5, output_groups=[[2, 3], [0, 1]], smooth_px=1
    ).train()
    for head in d.output_heads():
        torch.nn.init.normal_(head.weight, std=0.1)
    tok = torch.randn(1, 8, 2, 5, 7, requires_grad=True)
    skip = torch.randn(1, 6, 1, 40, 56, requires_grad=True)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        out = d(tok, skip)
        loss = out[:, 2:].float().square().mean()  # wind-only loss
    loss.backward()
    assert out.shape == (1, 4, 2, 40, 56)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in d.group_heads[0].parameters())
    assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in d.group_heads[1].parameters())
    assert tok.grad is not None and skip.grad is not None and d.phi is not None
    assert tok.grad.abs().sum() > 0 and skip.grad[:, :2].abs().sum() > 0
    phi0 = cast(torch.nn.Conv2d, cast(torch.nn.Sequential, d.phi)[0])
    assert phi0.weight.grad is not None and phi0.weight.grad.abs().sum() > 0
    assert skip.grad[:, 2:4].count_nonzero() == 0  # thermo prior cannot affect winds
    with torch.no_grad():
        before = d(tok, skip)
        for p in d.group_heads[0].parameters():
            p.add_(torch.randn_like(p) * 0.2)
        after = d(tok, skip)
    torch.testing.assert_close(after[:, :2], before[:, :2], rtol=0, atol=0)
    assert not torch.equal(after[:, 2:], before[:, 2:])


@pytest.mark.parametrize(
    "groups", [[], [[], [0, 1, 2, 3]], [[0, 1], [1, 3]], [[0, 1]], [[0, 1, 2, 4]], [[False, 1, 2, 3]]]
)
def test_grouped_heads_reject_invalid_partition(groups):
    with pytest.raises(ValueError, match="partition"):
        _dec(output_groups=groups)


@pytest.mark.parametrize("mode", ["split", "multi"])
@pytest.mark.parametrize("bands", [1, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_independent_group_bases_and_context(mode, bands, dtype):
    d = CovariateDecoder(
        12,
        4,
        8,
        [0, 1],
        [2, 3, 4, 5],
        hidden=8,
        k=2,
        static_bands=bands,
        output_groups=[[2, 3], [0, 1]],
        group_mode=mode,
        smooth_px=1,
    ).train()
    tok = torch.randn(1, 12, 2, 5, 7, requires_grad=True)
    skip = torch.randn(1, 6, 1, 40, 56, requires_grad=True)
    assert torch.count_nonzero(d(tok, skip)) == 0
    _randomise_heads(d)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        out = d(tok, skip)
        out[:, :2].float().square().mean().backward()  # thermo-only loss
    assert out.shape == (1, 4, 2, 40, 56)
    for module in (d.group_heads[0], d.group_phi[0]):
        assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in module.parameters())
    for module in (d.group_heads[1], d.group_phi[1]):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert tok.grad is not None and skip.grad is not None
    assert tok.grad.abs().sum() > 0
    assert skip.grad[:, 4:].count_nonzero() == 0
    if mode == "split":
        assert d.proj is not None and d.proj.weight.grad is not None
        assert d.proj.weight.grad.abs().sum() > 0
    else:
        assert d.proj is None and d.down is None and d.up_ctx is None
    # Changing every private wind parameter cannot change temperature outputs.
    with torch.no_grad():
        before = d(tok, skip)
        for module in (d.group_heads[0], d.group_phi[0]):
            for p in module.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        after = d(tok, skip)
    torch.testing.assert_close(after[:, :2], before[:, :2], rtol=0, atol=0)
    assert not torch.equal(after[:, 2:], before[:, 2:])


@pytest.mark.parametrize("mode,groups", [("bad", [[0, 1, 2, 3]]), ("split", None), ("multi", None)])
def test_group_mode_requires_valid_groups(mode, groups):
    with pytest.raises(ValueError, match="group_mode"):
        _dec(group_mode=mode, output_groups=groups)


@pytest.mark.parametrize("bands", [1, 5])
def test_psi_prior_bands_zero_start_and_drops_g(bands):
    """psi on, G off: starts at exactly zero, delivers its own term, no G head."""
    d = _dec(psi_prior_bands=True, use_gain=False, static_bands=bands)
    assert d.head_g is None and d.head_b is not None and d.head_b in d.output_heads()
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    assert d(tok, skip).abs().max() == 0
    _randomise_heads(d)
    comp = d.components(tok.reshape(2, DIM, 1, NT, NT), skip)
    assert "bpsi" in comp and "gpf" not in comp and comp["bpsi"].abs().max() > 0
    total = comp["c"] + comp["aphi"] + comp["bpsi"]
    out = d(tok, skip)
    torch.testing.assert_close(out, total.reshape(2, 1, OUT, NT * P, NT * P).permute(0, 2, 1, 3, 4))
    assert "bpsi_rms" in d.film_stats


def test_psi_coefficients_receive_gradient():
    d = _dec(psi_prior_bands=True, use_gain=False).train()
    for m in d.output_heads():  # break the zero start so every path is live
        torch.nn.init.normal_(m.weight, std=0.1)
    out = d(torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P))
    out.square().mean().backward()
    assert d.head_b is not None and d.head_b.weight.grad is not None and d.head_b.weight.grad.abs().sum() > 0
    psi0 = cast(torch.nn.Conv2d, cast(torch.nn.Sequential, d.psi)[0])
    assert psi0.weight.grad is not None and psi0.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("sigmas", [(), (2.0,), (0.75, 1.5, 3.0, 6.0)])
def test_psi_band_sigmas_set_the_band_count(sigmas):
    """len(sigmas)+1 bands per prior channel; () = the raw prior straight into psi (no decomposition)."""
    d = _dec(psi_prior_bands=True, use_gain=False, psi_band_sigmas=sigmas)
    n = (len(sigmas) + 1) * OUT
    assert d.band_sigmas == tuple(sigmas) and d.band_norm.num_features == n
    assert cast(torch.nn.Conv2d, cast(torch.nn.Sequential, d.psi)[0]).in_channels == len(STATIC) + n
    pr = torch.randn(2, OUT, NT * P, NT * P)
    bands = d._bands(pr)
    assert bands.shape == (2, n, NT * P, NT * P)
    torch.testing.assert_close(bands[:, -OUT:] + bands[:, :-OUT].view(2, len(sigmas), OUT, NT * P, NT * P).sum(1), pr)
    if not sigmas:
        torch.testing.assert_close(bands, pr)  # untouched
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    assert d(tok, skip).abs().max() == 0  # still zero-start
    _randomise_heads(d)
    assert d.components(tok, skip)["bpsi"].abs().max() > 0


def test_psi_band_sigmas_default_is_the_five_band_ladder_and_rejects_bad_ladders():
    assert _dec(psi_prior_bands=True, use_gain=False).band_sigmas == (0.75, 1.5, 3.0, 6.0)
    for bad in [(3.0, 1.5), (1.0, 1.0), (0.0, 2.0), (-1.0,)]:
        with pytest.raises(ValueError, match="psi_band_sigmas"):
            _dec(psi_prior_bands=True, use_gain=False, psi_band_sigmas=bad)


def test_psi_requires_prior_and_shared_head():
    with pytest.raises(ValueError):
        CovariateDecoder(DIM, OUT, P, STATIC, None, hidden=16, k=4, psi_prior_bands=True)
    with pytest.raises(ValueError):
        _dec(
            psi_prior_bands=True, output_groups=[[2, 3], [0, 1]], group_mode="multi"
        )  # split/shared allowed since 2026-10-22


def test_default_decoder_is_unchanged_by_the_psi_options():
    a, b = _dec(), _dec(psi_prior_bands=False, use_gain=True)
    assert a.state_dict().keys() == b.state_dict().keys()

