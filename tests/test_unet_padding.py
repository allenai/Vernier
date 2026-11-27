"""SongUNet border padding (unet.padding_mode, configs/unet_fc_4vars_d_reflect.yaml).

With zero padding every 3x3 conv sees zeros at the tile border, at all four resolution levels, so a flat input
(open water) comes out with square rings near the edge (2026-11-04, CONUS temporal val case 16). Reflect padding
pads with the field itself: a flat input stays flat up to the border. The mode changes no parameter.
CPU only, tiny synthetic tensors.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from vernier.models.unet import SongUNet
from vernier.train import load_cfg


def _unet(mode: str, seed: int = 0) -> SongUNet:
    torch.manual_seed(seed)
    # 64 channels: every GroupNorm group holds >= 2 channels (the production 96 holds 3). With one channel per group a
    # spatially flat field has zero within-group variance and GroupNorm blows float round-off up into structure.
    net = SongUNet(
        in_channels=3,
        out_channels=2,
        model_channels=64,
        num_heads=4,
        cond_dim=32,
        external_cond=True,
        formulation="A_global_t",
        padding_mode=mode,
    )
    with torch.no_grad():  # the zero-init output conv and AdaGN projections would hide everything at init
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net.eval()


def _border_spread(out: torch.Tensor) -> float:
    """Spatial std of the output (B, C, H, W) — zero for a spatially constant field."""
    return float(out.std(dim=(-2, -1)).max())


@pytest.mark.parametrize("mode", ["reflect", "replicate"])
def test_flat_input_stays_flat_to_the_border(mode):
    x = torch.full((2, 3, 32, 32), 0.7)
    cond = torch.randn(2, 32)
    with torch.no_grad():
        out_pad, out_zero = _unet(mode)(x, cond=cond), _unet("zeros")(x, cond=cond)
    assert _border_spread(out_pad) < 1e-5 * float(out_pad.abs().mean())
    assert _border_spread(out_zero) > 1e-3 * float(out_zero.abs().mean())  # the zero-padded twin has edge structure


def test_default_is_zeros_and_every_padded_conv_follows_the_mode():
    convs = [m for m in SongUNet(model_channels=16, num_heads=2).modules() if isinstance(m, nn.Conv2d)]
    assert {m.padding_mode for m in convs} == {"zeros"}
    net = _unet("reflect")
    padded = [m for m in net.modules() if isinstance(m, nn.Conv2d) and m.padding != (0, 0)]
    unpadded = [m for m in net.modules() if isinstance(m, nn.Conv2d) and m.padding == (0, 0)]
    assert padded and all(m.padding_mode == "reflect" for m in padded)
    assert unpadded and all(m.padding_mode == "zeros" for m in unpadded)  # 1x1 skips / attention projections
    with pytest.raises(ValueError, match="padding_mode"):
        SongUNet(model_channels=16, num_heads=2, padding_mode="circular")


def test_mode_changes_no_parameter():
    """A checkpoint trained under one mode loads strictly under the other (padding is not a parameter)."""
    a, b = _unet("zeros", seed=1), _unet("reflect", seed=2)
    b.load_state_dict(a.state_dict(), strict=True)
    x, cond = torch.randn(1, 3, 32, 32), torch.randn(1, 32)
    with torch.no_grad():
        ya, yb = a(x, cond=cond), b(x, cond=cond)
    # same weights, different border handling: the outputs differ (the innermost attention is global, so no pixel is
    # entirely free of the border) and both are finite
    assert not torch.allclose(ya, yb) and bool(torch.isfinite(ya).all() and torch.isfinite(yb).all())


def test_encoder_only_body_follows_the_mode():
    net = SongUNet(model_channels=16, num_heads=2, decoder=False, padding_mode="reflect")
    assert all(m.padding_mode == "reflect" for m in net.modules() if isinstance(m, nn.Conv2d) and m.padding != (0, 0))

