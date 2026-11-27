"""SimpleCovariateDecoder ``film`` (adaLN-zero inside every basis) and ``smooth_px: 0``: exact parity at zero init
(also when loading a film-off state dict), the FiLM shapes the basis and back-propagates into the tokens and the ctx
streams, the routes stay separate, the checkpointed training path equals the eval path, and the CLI keys compose."""

from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn.functional as F

from vernier.models.simple_decoder import SimpleCovariateDecoder

DIM, OUT, P, NT = 32, 4, 8, 12  # 12x12 tokens -> 96x96 px
INPUTS = {"terrain": list(range(0, 4)), "aef": list(range(4, 12)), "xt": list(range(12, 16))}
CH = 16
CTX = {"terrain": ["xt", "terrain"], "aef": ["xt", "aef"]}


def _dec(**kw) -> SimpleCovariateDecoder:
    torch.manual_seed(0)
    return SimpleCovariateDecoder(DIM, OUT, P, INPUTS, hidden=16, k=4, bands=5, **kw).eval()


def _inputs(seed: int = 1, ctx: bool = False):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randn(2, DIM, 1, NT, NT, generator=g)
    skip = torch.randn(2, CH, 1, NT * P, NT * P, generator=g)
    c = {"terrain": torch.randn(2, 8, 1, NT, NT, generator=g), "aef": torch.randn(2, 8, 1, NT, NT, generator=g)}
    return (tok, skip, c) if ctx else (tok, skip)


def _randomise(d: SimpleCovariateDecoder, film: bool = True, std: float = 0.5) -> None:
    torch.manual_seed(5)
    for m in d.output_heads():
        if film or m not in [d.head_film[n] for n in d.head_film]:
            torch.nn.init.normal_(m.weight, std=std)


def test_zero_init_film_is_exactly_the_plain_head_and_loads_a_plain_checkpoint():
    plain = _dec()
    _randomise(plain)
    film = _dec(film=True)
    missing, unexpected = film.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and set(missing) == {f"head_film.{n}.{w}" for n in INPUTS for w in ("weight", "bias")}
    tok, skip = _inputs()
    assert torch.equal(plain(tok, skip), film(tok, skip))
    plain.train(), film.train()
    assert torch.equal(plain(tok, skip), film(tok, skip))  # the checkpointed training path too


def test_film_shapes_the_basis_and_the_output():
    d = _dec(film=True)
    _randomise(d, film=False)
    tok, skip = _inputs()
    a = d.components(tok, skip)
    for n in INPUTS:
        torch.nn.init.normal_(cast(torch.nn.Conv2d, d.head_film[n]).weight, std=0.5)
    b = d.components(tok, skip)
    for n in INPUTS:
        assert not torch.allclose(a[f"{n}_basis"], b[f"{n}_basis"]) and float(b[f"{n}_film_scale"].abs().max()) > 0
        assert float(b[f"{n}_basis"].abs().max()) <= 1.0  # still a tanh feature
    assert not torch.allclose(a["aphi"], b["aphi"])
    d(tok, skip)
    assert {"terrain_film_scale_rms", "aef_film_shift_rms", "xt_film_scale_rms"} <= set(d.film_stats)


def test_film_sends_gradient_into_the_tokens_and_the_ctx_streams():
    d = _dec(film=True, ctx=CTX, ctx_dims={"terrain": 8, "aef": 8}).train()
    _randomise(d)
    tok, skip, c = _inputs(ctx=True)
    tok.requires_grad_(True)
    for v in c.values():
        v.requires_grad_(True)
    d(tok, skip, c).pow(2).mean().backward()
    for n in INPUTS:
        grad = cast(torch.nn.Conv2d, d.head_film[n]).weight.grad
        assert grad is not None and float(grad.abs().sum()) > 0
    assert float(c["terrain"].grad.abs().sum()) > 0 and float(c["aef"].grad.abs().sum()) > 0
    # the FiLM path adds its own token gradient: compare with the same model and the FiLM heads zeroed
    g_film = tok.grad.clone()
    tok.grad = None
    with torch.no_grad():
        for n in INPUTS:
            cast(torch.nn.Conv2d, d.head_film[n]).weight.zero_()
    d(tok, skip, c).pow(2).mean().backward()
    assert not torch.allclose(g_film, tok.grad)


def test_routes_stay_separate_with_film():
    d = _dec(film=True)
    _randomise(d)
    tok, skip = _inputs()
    skip2 = skip.clone()
    skip2[:, 4:12] += torch.randn_like(skip2[:, 4:12])
    a, b = d.components(tok, skip), d.components(tok, skip2)
    assert torch.equal(a["terrain"], b["terrain"]) and torch.equal(a["xt"], b["xt"]) and torch.equal(a["c"], b["c"])
    assert not torch.allclose(a["aef"], b["aef"])


def test_checkpointed_training_path_equals_eval_path():
    d = _dec(film=True)
    _randomise(d)
    tok, skip = _inputs()
    with torch.no_grad():
        ev = d(tok, skip)
    d.train()
    tr = d(tok, skip)
    assert torch.allclose(ev, tr, atol=1e-6)


def test_smooth_px_zero_is_bicubic_only():
    d = _dec(smooth_px=0.0)
    x = torch.randn(2, 3, NT, NT)
    assert d.k_smooth.numel() == 1
    assert torch.equal(
        d._up(x, (NT * P, NT * P)), F.interpolate(x, size=(NT * P, NT * P), mode="bicubic", align_corners=False)
    )
    with pytest.raises(ValueError, match="smooth_px"):
        _dec(smooth_px=-1.0)

