"""Scale-free ECOSTRESS supervision for an air-temperature channel.

ECOSTRESS measures land-surface temperature. It is not the 2 m air temperature the ``t2m``
channel predicts — by day a dry slope runs 5–15 K above the air, at night the ground sits
below it — so a plain MSE against LST would teach the channel a sun-dependent bias. What LST
shares with t2m is the fine-scale spatial pattern over terrain (valley cold pools, warm
south faces), at a reduced amplitude. This loss supervises exactly that: per tile, the
Pearson correlation between the predicted field and the observation over the
satellite-covered cells. Offset and amplitude drop out by construction.
"""

from __future__ import annotations

import torch


def masked_tile_corr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_cells: int = 64,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(loss, mean_corr, n_valid)`` for a batch of tiles.

    ``pred`` / ``target`` / ``mask`` broadcast to a common ``(N, ...)`` shape; every dim after
    the first is one tile. Cells with ``mask`` False are excluded. A tile counts when it has
    at least ``min_cells`` covered cells and the observation varies over them; the loss is
    the mean of ``1 - r`` over counted tiles (0 when none count, still attached to ``pred`` so
    autograd never sees a detached leaf). ``mean_corr`` is NaN when no tile counts.
    """
    shape = torch.broadcast_shapes(pred.shape, target.shape, mask.shape)
    x = pred.expand(shape).flatten(1).float()
    y = target.expand(shape).flatten(1).float()
    m = mask.expand(shape).flatten(1).to(x.dtype)
    n = m.sum(dim=1)
    n_safe = n.clamp(min=1.0)
    mx = (x * m).sum(dim=1) / n_safe
    my = (y * m).sum(dim=1) / n_safe
    xc = (x - mx[:, None]) * m
    yc = (y - my[:, None]) * m
    cov = (xc * yc).sum(dim=1)
    vx = (xc * xc).sum(dim=1)
    vy = (yc * yc).sum(dim=1)
    valid = (n >= float(min_cells)) & (vy > eps)
    n_valid = int(valid.sum())
    if n_valid == 0:
        zero = x.sum() * 0.0
        return zero, torch.full((), float("nan"), device=x.device), 0
    # Correlate valid tiles only, with the variances clamped before the square root. An
    # uncovered tile has vx == 0 exactly, where d sqrt(vx) / d vx is infinite: times a zero
    # upstream gradient that is NaN, and one NaN poisons every gradient in the batch.
    # Indexing first keeps those tiles out of the graph.
    denom = (vx[valid].clamp_min(eps) * vy[valid].clamp_min(eps)).sqrt()
    r = cov[valid] / denom
    return (1.0 - r).mean(), r.mean().detach(), n_valid
