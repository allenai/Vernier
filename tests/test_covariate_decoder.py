"""CovariateDecoder: zero start, little free texture, detail follows the statics."""

from __future__ import annotations

import pytest
import torch

from vernier.models.conv_decoder import ConvTokenDecoder
from vernier.models.covariate_decoder import CovariateDecoder

DIM, OUT, P, NT = 32, 4, 8, 12  # 12x12 tokens -> 96x96 px
# skip = 6 static ch (two static inputs) + 4 prior ch
STATIC, PRIOR = {"terrain": [0, 1], "embedding": [2, 3, 4, 5]}, list(range(6, 10))


def _dec(**kw) -> CovariateDecoder:
    torch.manual_seed(0)
    return CovariateDecoder(DIM, OUT, P, STATIC, PRIOR, k=4, **kw).eval()


def _randomise_heads(d: CovariateDecoder) -> None:
    for m in d.output_heads():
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


def test_state_dict_layout():
    """The parameter names and shapes of the decoder: C / A / B heads on the raw tokens, one phi per static input."""
    shapes = {k: tuple(v.shape) for k, v in _dec().state_dict().items()}
    assert shapes == {
        "head_c.weight": (OUT, DIM, 1, 1),
        "head_c.bias": (OUT,),
        "head_a.weight": (OUT * 2 * 4, DIM, 1, 1),
        "head_a.bias": (OUT * 2 * 4,),
        "head_b.weight": (OUT * 8, DIM, 1, 1),
        "head_b.bias": (OUT * 8,),
        "phi_split.0.0.weight": (64, 2, 1, 1),
        "phi_split.0.0.bias": (64,),
        "phi_split.0.2.weight": (4, 64, 1, 1),
        "phi_split.0.2.bias": (4,),
        "phi_split.1.0.weight": (64, 4, 1, 1),
        "phi_split.1.0.bias": (64,),
        "phi_split.1.2.weight": (4, 64, 1, 1),
        "phi_split.1.2.bias": (4,),
        "band_norm.running_mean": (OUT,),
        "band_norm.running_var": (OUT,),
        "band_norm.num_batches_tracked": (),
        "psi.0.weight": (64, OUT, 1, 1),
        "psi.0.bias": (64,),
        "psi.2.weight": (8, 64, 1, 1),
        "psi.2.bias": (8,),
    }


def test_uniform_land_surface_gives_no_fine_texture():
    """Constant statics, zero prior: power below 6 px (600 m) is < 1e-4 of the total, several times less
    than the conv decoder with random weights draws from the same tokens."""
    d = _dec()
    _randomise_heads(d)
    tok = torch.randn(4, DIM, 1, NT, NT)
    skip = torch.zeros(4, 10, 1, NT * P, NT * P)
    skip[:, :6] = 0.7  # uniform terrain / embedding, zero prior
    conv = ConvTokenDecoder(DIM, OUT, P, hidden=16).eval()
    torch.nn.init.normal_(conv.out.weight, std=0.5)
    cov, ref = _band_share(d(tok, skip), 0, 6), _band_share(conv(tok, None), 0, 6)
    assert cov < 1e-4 and ref > 5 * cov


def test_no_patch_grid_in_the_output():
    """Power at the 8 px token period stays small: the coefficient maps are bicubic interpolants of the tokens."""
    d = _dec()
    _randomise_heads(d)
    skip = torch.full((4, 10, 1, NT * P, NT * P), 0.3)
    assert _band_share(d(torch.randn(4, DIM, 1, NT, NT), skip), 7.5, 8.5) < 5e-4


def test_fine_detail_follows_a_static_edge():
    """A sharp land-surface edge (column 48): fine-scale energy sits on the edge, not elsewhere."""
    d = _dec()
    _randomise_heads(d)
    for basis in d.phi_split:
        torch.nn.init.normal_(basis[0].weight, std=1.0)
    skip = torch.zeros(2, 10, 1, NT * P, NT * P)
    skip[:, :6, :, :, 48:] = 1.0
    out = d(torch.randn(2, DIM, 1, NT, NT), skip)[:, :, 0].detach()
    fine = (out - torch.nn.functional.avg_pool2d(out, 5, 1, 2, count_include_pad=False))[..., 16:-16, :]
    col = fine.pow(2).mean(dim=(0, 1, 2))  # (W,)
    assert float(col[46:50].mean()) > 4 * float(torch.cat([col[16:40], col[56:80]]).mean())


def test_components_sum_to_the_output_and_are_logged():
    d = _dec()
    _randomise_heads(d)
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    comp = d.components(tok, skip)
    out = d(tok, skip)[:, :, 0]
    assert set(comp) == {"c", "aphi", "aphi_terrain", "aphi_embedding", "phi", "a_rms", "psi", "bpsi"}
    assert comp["phi"].shape[1] == 2 * 4 and comp["psi"].shape[1] == 8
    assert torch.allclose(comp["c"] + comp["aphi"] + comp["bpsi"], out, atol=1e-5)
    assert set(d.film_stats) == {"c_rms", "aphi_rms", "aphi_terrain_rms", "aphi_embedding_rms", "bpsi_rms"}
    d.film_stats = {}
    d.train()(tok, skip)
    assert d.film_stats == {}  # eval-only diagnostics


def test_every_coefficient_head_and_basis_receives_gradient():
    d = _dec().train()
    for m in d.output_heads():  # break the zero start so every path is live
        torch.nn.init.normal_(m.weight, std=0.1)
    out = d(torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P))
    out.square().mean().backward()
    for m in (*d.output_heads(), d.psi[0], d.phi_split[0][0], d.phi_split[1][0]):
        assert m.weight.grad is not None and m.weight.grad.abs().sum() > 0


def test_prior_is_normalised_in_fp32_under_bf16_autocast():
    """Under bf16 autocast (training) the prior reaches psi from the uncast skip: its batch statistics match fp32."""
    tok, skip = torch.randn(2, DIM, 1, NT, NT), torch.randn(2, 10, 1, NT * P, NT * P)
    skip[:, 6:] = 1.5 + 0.1 * skip[:, 6:]  # a prior of ~1.5 z with small fine structure
    ref, amp = _dec().train(), _dec().train()
    with torch.no_grad():
        ref(tok, skip)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = amp(tok, skip)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(amp.band_norm.running_mean, ref.band_norm.running_mean, rtol=1e-6, atol=0)
    torch.testing.assert_close(amp.band_norm.running_var, ref.band_norm.running_var, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "bad",
    [
        dict(static_groups={}),
        dict(static_groups={"terrain": []}),
        dict(prior_idx=[6, 7]),
        dict(head_init_std=-1.0),
    ],
)
def test_invalid_layouts_are_rejected(bad):
    kw = dict(static_groups=STATIC, prior_idx=PRIOR)
    kw.update(bad)
    with pytest.raises(ValueError):
        CovariateDecoder(DIM, OUT, P, **kw)


def test_fullgraph_compile_and_backward():
    d = _dec().train()
    _randomise_heads(d)
    compiled = torch.compile(d, backend="aot_eager", fullgraph=True)
    tok = torch.randn(2, DIM, 1, 4, 4, requires_grad=True)
    out = compiled(tok, torch.randn(2, 10, 1, 4 * P, 4 * P))
    out.square().mean().backward()
    assert tok.grad is not None and torch.isfinite(tok.grad).all()
