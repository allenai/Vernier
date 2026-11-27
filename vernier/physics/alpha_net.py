"""Learned stability alpha — a differentiable replacement for WindNinja's Pasquill table.

``AlphaNet`` maps five per-pixel atmospheric-state features to the mesh solve's
flow-around/flow-over ratio ``alpha`` (see ``projection3d.mass_project_mesh``):

    alpha(x, t) = f_theta(dtemp, slope, cos_zen, cloud, speed)   in [alpha_min, alpha_max]

It is the smooth, trainable analogue of the piecewise-constant Pasquill lookup
(``wn_alpha.py``): same physical inputs, same output range [0.2, 5.0] by default,
but with gradients — the implicit-diff solve already provides per-pixel
``dL/dalpha`` (the same path that calibrates ``proj3d_alpha``/``stab_alpha_k``),
so the net can be trained end-to-end against real observations.

Design guardrails (why this is safe to bolt on):

* ~385 parameters (5 -> 16 -> 16 -> 1): a physics dial, not a model. The
  downstream UNet carries the expressive capacity; this only decides how the
  mass-conservation response is ROUTED (around vs over terrain).
* CONSTANT-INIT: the last layer is zero-initialized with its bias set so the
  net outputs exactly ``init_alpha`` everywhere — enabling it is behavior-
  preserving at step 0 and strictly reversible.
* Bounded output: sigmoid onto [alpha_min, alpha_max] (WindNinja's A..F class
  range) — the optimizer cannot push the solver into degenerate regimes.
* SHRINKAGE WARNING: do NOT train this on station MSE alone. Amplitude-
  controlling parameters trained on gauge MSE converge to the r^2-shrinkage
  point (muted texture; see wiki/prior.md). Pair the fit with a structure term
  (``calibrate_prior.py --lambda-struct``) or a downstream task loss.

Integration status: ``WindPriorConfig(alpha_source="learned", alpha_net=net)``
routes this through ``compute_wind_prior`` (mesh only). Wiring exists on the
calibration side (``calibrate_prior.py --fit-alpha-net`` builds the net and adds
``net.parameters()`` to the optimizer; ``eval_prior_dense.py --alpha-net-weights``
scores a trained one) — there is no yaml path, since ``alpha_net`` is an nn.Module.
Not enabled in any pinned recipe: judged null three times against the fixed alpha
(the last time under momentum), so this is kept as tested negative-result code.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["AlphaNet", "build_alpha_features"]

# Feature order is a CONTRACT (train/infer must match): see build_alpha_features.
FEATURES = ("dtemp", "slope", "cos_zen", "cloud", "speed")

# O(1) feature scales: dtemp in units of the stability half-range (stab_dT0-like),
# speed in units of a typical 10 m wind. slope/cos_zen/cloud are already O(1).
_DTEMP_SCALE = 3.0
_SPEED_SCALE = 5.0


class AlphaNet(nn.Module):
    """Per-pixel MLP: (B, 5, H, W) features -> (B, 1, H, W) alpha in [amin, amax]."""

    def __init__(
        self,
        hidden: int = 16,
        alpha_min: float = 0.2,
        alpha_max: float = 5.0,
        init_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if not (alpha_min < init_alpha < alpha_max):
            raise ValueError(f"init_alpha {init_alpha} must lie inside ({alpha_min}, {alpha_max})")
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.net = nn.Sequential(
            nn.Linear(len(FEATURES), hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Constant-init: zero the head so features have no influence at step 0, and
        # set its bias to the logit that makes sigmoid output exactly init_alpha.
        head = self.net[-1]
        assert isinstance(head, nn.Linear)
        nn.init.zeros_(head.weight)
        frac = (float(init_alpha) - self.alpha_min) / (self.alpha_max - self.alpha_min)
        nn.init.constant_(head.bias, math.log(frac / (1.0 - frac)))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.shape[-3] != len(FEATURES):
            raise ValueError(f"AlphaNet: expected {len(FEATURES)} feature channels, got {feats.shape[-3]}")
        z = self.net(feats.movedim(-3, -1))  # (..., H, W, 5) -> (..., H, W, 1)
        a = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(z)
        return a.movedim(-1, -3)  # (..., 1, H, W)


def build_alpha_features(
    speed10: torch.Tensor,
    elevation_m: torch.Tensor,
    dx: float,
    cos_zen: torch.Tensor,
    dtemp: torch.Tensor | None = None,
    cloud_frac: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble the (B, 5, H, W) feature stack in the FEATURES contract order.

    ``speed10``: (B, 1, H, W) 10 m wind speed [m/s] (sets shape/device/dtype).
    ``elevation_m``: broadcastable to (H, W) [m]; slope = |grad h| (dimensionless).
    ``cos_zen``: broadcastable per-sample solar cosine (night clamps to 0).
    ``dtemp``/``cloud_frac``: optional; ABSENT channels are zero-filled — a
    neutral value by construction (dtemp 0 = neutral stability, cloud 0 must
    then be interpreted jointly with cos_zen). Keep availability consistent
    between training and inference: the contract is the CHANNEL, not the source.
    """
    b, _, h, w = speed10.shape
    dev, dt = speed10.device, speed10.dtype

    ele = elevation_m.to(device=dev, dtype=torch.float32)
    if ele.ndim == 2:  # (H, W) static grid
        ele = ele[None, None]
    elif ele.ndim == 3:  # (B, H, W)
        ele = ele[:, None]
    ele4 = torch.broadcast_to(ele, (b, 1, h, w))
    ep = F.pad(ele4, (1, 1, 1, 1), mode="replicate")
    hx = 0.5 * (ep[..., 1:-1, 2:] - ep[..., 1:-1, :-2]) / float(dx)
    hy = 0.5 * (ep[..., 2:, 1:-1] - ep[..., :-2, 1:-1]) / float(dx)
    slope = torch.sqrt(hx.square() + hy.square()).to(dt)

    cz = torch.broadcast_to(cos_zen.to(device=dev, dtype=dt), (b, 1, 1, 1)).clamp_min(0.0).expand(b, 1, h, w)
    dte = (
        torch.zeros(b, 1, h, w, device=dev, dtype=dt)
        if dtemp is None
        else torch.broadcast_to(dtemp.to(device=dev, dtype=dt), (b, 1, h, w)) / _DTEMP_SCALE
    )
    cld = (
        torch.zeros(b, 1, h, w, device=dev, dtype=dt)
        if cloud_frac is None
        else torch.broadcast_to(cloud_frac.to(device=dev, dtype=dt), (b, 1, h, w)).clamp(0.0, 1.0)
    )
    spd = speed10.to(dt) / _SPEED_SCALE
    return torch.cat([dte, slope, cz, cld, spd], dim=-3)
