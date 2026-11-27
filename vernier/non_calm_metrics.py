"""Sparse physical u/v and circular direction diagnostics for non-calm observations."""

from __future__ import annotations

import math

import torch

from vernier.metrics import crps_fair_map, rank_histogram_counts
from vernier.wind_crps import circular_fair_crps_map


@torch.no_grad()
def non_calm_vector_sums(members: torch.Tensor, target: torch.Tensor):
    """Score (K,N,2) physical winds already selected by observed speed >=1.6.

    Retain only sparse station values, not extra K-sized dense component fields.
    Directions use meteorological bearings; all angular errors/CRPS are degrees.
    A zero-speed member has uniform direction. A zero ensemble-mean vector has
    no point direction, so its point metrics omit it and expose their own count.
    """
    valid = torch.isfinite(target).all(-1) & torch.isfinite(members).all(0).all(-1)
    x, y = members[:, valid].double(), target[valid].double()
    k, n = x.shape[:2]
    out: dict[str, tuple[float, float]] = {}
    hist: dict[str, list[float]] = {}
    if not n:
        return out, hist

    def add(key, values):
        out[f"non_calm/{key}"] = float(values.sum()), float(values.numel())

    mean = x.mean(0)
    for i, name in enumerate(("u10", "v10")):
        p, r = mean[:, i], y[:, i]
        err = p - r
        pre = f"val_ens_mean/{name}"
        add(f"{pre}/_se", err.square())
        add(f"{pre}/mae", err.abs())
        add(f"{pre}/bias", err)
        add(f"{pre}/mean", p)
        out[f"non_calm/{pre}/count"] = float(n), 1.0
        for suffix, values in (("_pm1", p), ("_pm2", p.square()), ("_rm1", r), ("_rm2", r.square()), ("_pr", p * r)):
            add(f"{pre}/phys/{suffix}", values)
        if k > 1:
            pre = f"val_ens/{name}"
            add(f"{pre}/crps", crps_fair_map(x[:, :, i], r))
            add(f"{pre}/mae", err.abs())
            add(f"{pre}/_ens_var", x[:, :, i].var(0))
            add(f"{pre}/_ensmean_se", err.square())
            add(f"{pre}/_ens_m", torch.full_like(r, k))
            hist[f"non_calm/{name}"] = rank_histogram_counts(x[:, :, i], r)

    theta = torch.atan2(-x[..., 0], -x[..., 1])
    obs_theta = torch.atan2(-y[:, 0], -y[:, 1])
    uniform = x.square().sum(-1) == 0
    if k > 1:
        pre = "val_ens/dir"
        add(f"{pre}/crps", circular_fair_crps_map(theta, obs_theta, uniform) * (180 / math.pi))
        # Uniform members contribute zero mean resultant vector, not a spurious
        # atan2(0,0) bearing. Circular variance stays finite even when R=0.
        c = torch.where(uniform, 0.0, theta.cos()).mean(0)
        s = torch.where(uniform, 0.0, theta.sin()).mean(0)
        add(f"{pre}/circular_variance", (1 - torch.hypot(c, s)).clamp(0, 1))
        out[f"non_calm/{pre}/count"] = float(n), 1.0

    defined = mean.square().sum(-1) > 0
    pre = "val_ens_mean/dir"
    out[f"non_calm/{pre}/count"] = float(defined.sum()), 1.0
    if bool(defined.any()):
        p = torch.atan2(-mean[defined, 0], -mean[defined, 1])
        r = obs_theta[defined]
        delta = torch.remainder(p - r + math.pi, 2 * math.pi) - math.pi
        deg = delta * (180 / math.pi)
        add(f"{pre}/_se", deg.square())
        add(f"{pre}/mae", deg.abs())
        add(f"{pre}/bias", deg)
        add(f"{pre}/cosine_alignment", delta.cos())
        # Sufficient statistics for centered-sine circular correlation. Finalize
        # only after pooling batches/ranks; never correlate raw wrapped angles.
        sp, cp, sr, cr = p.sin(), p.cos(), r.sin(), r.cos()
        for suffix, values in (
            ("sp", sp),
            ("cp", cp),
            ("sr", sr),
            ("cr", cr),
            ("sp2", sp.square()),
            ("sr2", sr.square()),
            ("spcp", sp * cp),
            ("srcr", sr * cr),
            ("spsr", sp * sr),
            ("spcr", sp * cr),
            ("cpsr", cp * sr),
            ("cpcr", cp * cr),
        ):
            add(f"{pre}/_circ_{suffix}", values)
    return out, hist


def finalize_non_calm_direction(out: dict[str, float]) -> None:
    """Consume pooled circular moments; omit correlation when it is undefined."""
    pre = "val_ens_mean/dir"
    moments = {k.removeprefix(f"{pre}/_circ_"): out.pop(k) for k in list(out) if k.startswith(f"{pre}/_circ_")}
    if not moments:
        return
    m = moments
    rp, rr = math.hypot(m["sp"], m["cp"]), math.hypot(m["sr"], m["cr"])
    if min(rp, rr) <= 1e-12:
        return
    sp, cp, sr, cr = m["sp"] / rp, m["cp"] / rp, m["sr"] / rr, m["cr"] / rr
    vp = cp * cp * m["sp2"] + sp * sp * (1 - m["sp2"]) - 2 * sp * cp * m["spcp"]
    vr = cr * cr * m["sr2"] + sr * sr * (1 - m["sr2"]) - 2 * sr * cr * m["srcr"]
    if min(vp, vr) > 1e-12:
        cross = cp * cr * m["spsr"] - cp * sr * m["spcr"] - sp * cr * m["cpsr"] + sp * sr * m["cpcr"]
        out[f"{pre}/corr"] = max(-1.0, min(1.0, cross / math.sqrt(vp * vr)))
