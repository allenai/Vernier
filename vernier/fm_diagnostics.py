"""Detached, globally count-pooled FM input/target/prediction diagnostics.

These are unweighted diagnostics, never training terms. Non-finite values are
counted only inside the station mask and excluded from numerical moments. Dense
conditioning is checked everywhere. Temporary tensors are bounded by chunks;
only two small packed tensors are reduced across ranks and copied to the host.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DiagnosticMoments:
    rows: list[tuple[str, str]]
    sums: torch.Tensor  # finite count, square sum, non-finite count, mask count
    maxima: torch.Tensor  # -minimum, maximum, absolute maximum


@torch.no_grad()
def _moments(value: torch.Tensor, mask: torch.Tensor | None, chunk_elements: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound working storage, including for non-contiguous per-channel views."""
    value = value.detach()
    mask = None if mask is None else torch.broadcast_to(mask.detach().bool(), value.shape)
    # Split the batch axis before flattening: a strided view must not materialize
    # an entire large embedding stream merely to flatten it.
    per_sample = max(value[0].numel(), 1) if len(value) else 1
    chunk_batch = max(1, chunk_elements // per_sample)
    totals, extrema = [], []
    for start in range(0, len(value), chunk_batch):
        block = value[start : start + chunk_batch].reshape(-1)
        selected = None if mask is None else mask[start : start + chunk_batch].reshape(-1)
        for offset in range(0, block.numel(), chunk_elements):
            x = block[offset : offset + chunk_elements]
            keep = (
                torch.ones_like(x, dtype=torch.bool) if selected is None else selected[offset : offset + chunk_elements]
            )
            finite = torch.isfinite(x)
            valid = keep & finite
            safe = torch.where(valid, x, 0.0).double()
            totals.append(torch.stack([valid.sum(), safe.square().sum(), (keep & ~finite).sum(), keep.sum()]).double())
            extrema.append(
                torch.stack(
                    [
                        -torch.where(valid, safe, torch.inf).amin(),
                        torch.where(valid, safe, -torch.inf).amax(),
                        safe.abs().amax(),
                    ]
                )
            )
    if not totals:
        return value.new_zeros(4, dtype=torch.float64), value.new_tensor(
            [-torch.inf, -torch.inf, 0.0], dtype=torch.float64
        )
    return torch.stack(totals).sum(0), torch.stack(extrema).amax(0)


@torch.no_grad()
def collect_fm_diagnostics(
    endpoints: dict[str, torch.Tensor],
    velocities: dict[str, torch.Tensor],
    predictions: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor | None],
    conditioning: dict[str, torch.Tensor],
    stream_vars: dict[str, list[str]],
    *,
    chunk_elements: int = 4 << 20,
) -> DiagnosticMoments:
    """Local sufficient statistics, preserving per-variable observation masks.

    ``endpoints`` must be the actual clean, centered FM endpoints used this step;
    all values stay in model z-space. Counts refer to station-cell/time values,
    not distinct station identities. All ranks must pass the same stream schema.
    """
    if chunk_elements < 1:
        raise ValueError("chunk_elements must be positive")
    rows: list[tuple[str, str]] = []
    sums, maxima = [], []

    def add(prefix: str, kind: str, value: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        total, maximum = _moments(value, mask, chunk_elements)
        rows.append((prefix, kind))
        sums.append(total)
        maxima.append(maximum)

    for stream in sorted(endpoints):
        endpoint, velocity, prediction = endpoints[stream], velocities[stream], predictions[stream]
        if endpoint.shape != velocity.shape or endpoint.shape != prediction.shape:
            raise ValueError(f"FM diagnostics shape mismatch for {stream}")
        mask = masks.get(stream)
        mask = None if mask is None else torch.broadcast_to(mask.bool(), endpoint.shape)
        names = stream_vars.get(stream, [])
        for channel in range(endpoint.shape[1]):
            name = names[channel] if channel < len(names) else f"ch{channel}"
            prefix = f"fm_diag/{stream}/{name}"
            channel_mask = None if mask is None else mask[:, channel]
            add(prefix, "endpoint", endpoint[:, channel], channel_mask)
            add(prefix, "velocity_target", velocity[:, channel], channel_mask)
            add(prefix, "prediction", prediction[:, channel], channel_mask)
            # Subtract in fp32 even when the forward returned bfloat16. no_grad
            # prevents this diagnostic from retaining an extra autograd graph.
            error = prediction[:, channel].float() - velocity[:, channel].float()
            add(prefix, "velocity_error", error, channel_mask)
    for stream in sorted(conditioning):
        add(f"fm_diag/cond/{stream}", "condition", conditioning[stream])
    return DiagnosticMoments(rows, torch.stack(sums), torch.stack(maxima))


@torch.no_grad()
def finish_fm_diagnostics(
    moments: DiagnosticMoments, *, distributed: bool = False, report: bool = True
) -> dict[str, float]:
    """Pool raw sums/counts and extrema; only reporting ranks synchronize to CPU."""
    if distributed:
        dist.all_reduce(moments.sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(moments.maxima, op=dist.ReduceOp.MAX)
    if not report:
        return {}
    packed = torch.cat([moments.sums, moments.maxima], dim=1).cpu().tolist()
    result: dict[str, float] = {}
    for (prefix, kind), (count, square_sum, bad, selected, neg_min, maximum, absmax) in zip(
        moments.rows, packed, strict=True
    ):
        mean_square = square_sum / count if count else 0.0
        if kind == "velocity_error":
            result[f"{prefix}/velocity_mse"] = mean_square
            result[f"{prefix}/velocity_finite_count"] = count
            result[f"{prefix}/velocity_nonfinite_count"] = bad
        elif kind == "condition":
            result.update(
                {
                    f"{prefix}/rms": mean_square**0.5,
                    f"{prefix}/absmax": absmax,
                    f"{prefix}/min": -neg_min if count else 0.0,
                    f"{prefix}/max": maximum if count else 0.0,
                    f"{prefix}/finite_count": count,
                    f"{prefix}/nonfinite_count": bad,
                }
            )
        else:
            result.update(
                {
                    f"{prefix}/{kind}_rms": mean_square**0.5,
                    f"{prefix}/{kind}_absmax": absmax,
                    f"{prefix}/{kind}_finite_count": count,
                    f"{prefix}/{kind}_nonfinite_count": bad,
                }
            )
            if kind == "endpoint":
                result[f"{prefix}/station_count"] = selected
    return result
