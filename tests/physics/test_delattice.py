"""``gauss_blur_hw``: the Gaussian the solve-terrain smoothing (``proj3d_terrain_sigma_px``) applies."""

import torch

from vernier.physics.prior import gauss_blur_hw


def test_gauss_blur_identity_and_smoothing():
    torch.manual_seed(0)
    t = torch.randn(2, 3, 24, 24)
    assert torch.equal(gauss_blur_hw(t, 0.0), t)
    b = gauss_blur_hw(t, 1.5)
    assert b.shape == t.shape
    # variance strictly reduced, mean preserved (replicate padding, normalized kernel)
    assert float(b.var()) < float(t.var())
    assert abs(float(b.mean()) - float(t.mean())) < 0.05


def test_gauss_blur_kills_grid_harmonic():
    """A pixel-scale checkerboard is strongly damped; a smooth large-scale gradient passes
    nearly untouched."""
    xs = torch.arange(32).float()
    checker = ((xs[None, :] // 1 + xs[:, None] // 1) % 2 * 2 - 1)[None]  # px-scale checker
    grad = (xs / 31.0)[None, None, :].expand(1, 32, 32)
    assert float(gauss_blur_hw(checker, 1.0).abs().mean()) < 0.25 * float(checker.abs().mean())
    g2 = gauss_blur_hw(grad, 1.0)
    assert float((g2 - grad).abs().mean()) < 0.02


def test_gauss_blur_differentiable():
    t = torch.randn(1, 16, 16, requires_grad=True)
    gauss_blur_hw(t, 2.0).square().sum().backward()
    assert t.grad is not None
    assert torch.isfinite(t.grad).all() and float(t.grad.abs().sum()) > 0
