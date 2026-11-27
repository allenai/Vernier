"""ECOSTRESS land-surface temperature as dense supervision for the t2m / td decoders,
through a bottleneck head.

The head predicts LST from the delivered t2m and td alone, plus context that carries no fine
structure of its own, so the only way to explain the satellite's 100 m pattern is through the
thermo channels, while the head (not t2m) absorbs the surface-vs-air offset:

    LST_pred = skin_t_fc(bicubic, K) + ruler_k * MLP_1x1([t2m_z, td_z, ctx..., cos_zen])

``ctx`` = the hrrr_cond conditioner channels (forecast skin_t, cloud cover, soil moisture:
3 km, bicubic-upsampled, so they set the LEVEL and the day/night gain but cannot supply
100 m structure); ``cos_zen`` = cos(solar zenith) from the sample's lat/lon/doy/hour (day
vs night gain). Terrain is deliberately not an input: terrain-driven LST structure must
come through t2m/td. The last layer is zero-initialized so the head
starts as "LST = forecast skin_t" and the loss starts at the forecast baseline.

Loss: masked MSE in ruler units between ``MLP(...)`` and ``(LST_obs - skin_t_fc) / ruler_k``
over the satellite-covered cells (per-cell mean), tiles with fewer than ``min_cells``
covered cells dropped; optional ``night_only`` gate (cos_zen < 0) keeps the daytime
land-cover contrast out of the air channels entirely.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from vernier.physics.solar import cos_solar_zenith

LST_META_KEYS: tuple[str, ...] = ("lat", "lon", "doy", "hour")


class LSTHead(nn.Module):
    """Per-pixel MLP (1x1 convs over ``(B, C, T, H, W)``) -> one channel, zero-init output."""

    def __init__(self, n_in: int, hidden: int = 32, layers: int = 2) -> None:
        super().__init__()
        mods: list[nn.Module] = []
        d = n_in
        for _ in range(int(layers)):
            mods += [nn.Conv3d(d, hidden, kernel_size=1), nn.GELU()]
            d = hidden
        out = nn.Conv3d(d, 1, kernel_size=1)
        nn.init.zeros_(out.weight)
        assert out.bias is not None
        nn.init.zeros_(out.bias)
        mods.append(out)
        self.net = nn.Sequential(*mods)
        self.n_in = int(n_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def lst_head_n_inputs(cfg: DictConfig) -> int:
    lc = cfg.get("lst_head") or {}
    ctx = [v for v in (lc.get("context") or []) if v in list(cfg.get("hrrr_cond_vars") or [])]
    return len(list(lc.get("inputs") or ["t2m", "td"])) + len(ctx) + (1 if bool(lc.get("solar", True)) else 0)


def lst_head_active(cfg: DictConfig) -> bool:
    lc = cfg.get("lst_head")
    return bool(lc) and float(lc.get("weight", 0.0)) > 0


def attach_lst_head(cfg: DictConfig, model: nn.Module, device: torch.device) -> None:
    """Attach the head to the RAW model BEFORE DDP / compile / optimizer / EMA so its
    parameters are synchronized, optimized and shadowed like every other weight."""
    if not lst_head_active(cfg):
        return
    lc = cfg.lst_head
    model.lst_head = LSTHead(
        lst_head_n_inputs(cfg), hidden=int(lc.get("hidden", 32)), layers=int(lc.get("layers", 2))
    ).to(device)


def build_lst_head_spec(cfg: DictConfig, raw_model, stream_vars, noise, device: torch.device, *, verbose=False):
    """Resolve the head's wiring against the composed cfg / model. Returns None when off."""
    if not lst_head_active(cfg):
        return None
    if cfg.get("skin") and float((cfg.get("skin") or {}).get("weight", 0.0)) > 0:
        raise ValueError("cfg.lst_head and cfg.skin are alternative ECOSTRESS supervisions — set one weight to 0")
    lc = cfg.lst_head
    if len(noise) != 1:
        raise ValueError(f"cfg.lst_head requires a single noise stream; model has {noise}.")
    pred_vars = (stream_vars.get(noise[0]) or [])[: raw_model.input_configs[noise[0]].size[0]]
    inputs = [str(v) for v in (lc.get("inputs") or ["t2m", "td"])]
    detach = [str(v) for v in (lc.get("detach") or [])]
    bad = [v for v in detach if v not in inputs]
    if bad:
        raise ValueError(f"cfg.lst_head.detach {bad} must be a subset of inputs {inputs}")
    missing = [v for v in inputs if v not in pred_vars]
    if missing:
        raise ValueError(f"cfg.lst_head.inputs {missing} not in prediction variables {pred_vars}")
    cond_vars = [str(v) for v in (cfg.get("hrrr_cond_vars") or [])]
    if "skin_t" not in cond_vars:
        raise ValueError("cfg.lst_head needs the forecast skin_t on hrrr_cond_vars (the LST baseline)")
    context = [str(v) for v in (lc.get("context") or []) if str(v) in cond_vars]
    target_var = str(lc.get("target_var", "skin_t"))
    sup_key = None
    for c in cfg.dataset.get("datasets", {}).values():
        if not c.get("supervise"):
            continue
        for gk, vs in (c.get("data_vars", {}) or {}).items():
            if target_var in list(vs):
                if not bool(c.get("physical_target", False)):
                    raise ValueError("cfg.lst_head needs the ECOSTRESS child shipped as physical_target: true (Kelvin)")
                sup_key = gk
        if sup_key:
            break
    if sup_key is None:
        raise ValueError(f"cfg.lst_head: no supervise child provides {target_var!r}")
    # forecast skin_t de-normalization off the hrrr_cond child's stats
    from vernier.data.transforms import _mean_std

    cond_child = cfg.dataset.datasets["hrrr_cond"]
    cond_name = str(cond_child.name) if cond_child.get("name") else None
    if cond_name is None:
        raise ValueError("cfg.lst_head: hrrr_cond child has no stats `name` to de-normalize skin_t")
    m, s = _mean_std(cond_name, ["skin_t"])
    spec: dict[str, Any] = {
        "weight": float(lc.weight),
        "idx_in": [pred_vars.index(v) for v in inputs],
        # channels the head may read but must not train (no gradient into their decoders),
        # e.g. td as context without the satellite pulling the dew point
        "detach_mask": [v in detach for v in inputs],
        "ctx_idx": [cond_vars.index(v) for v in context],
        "skin_idx": cond_vars.index("skin_t"),
        "skin_mean": float(m[0]),
        "skin_std": float(s[0]),
        "solar": bool(lc.get("solar", True)),
        "ruler_k": float(lc.get("ruler_k", 6.5)),
        "min_cells": int(lc.get("min_cells", 16)),
        "night_only": bool(lc.get("night_only", False)),
        "key": f"{sup_key}_target",
        "avail_key": f"{sup_key}_avail",
        "n_in": len(inputs) + len(context) + (1 if bool(lc.get("solar", True)) else 0),
        # Gradient matching: extra masked MSE on the x/y pixel differences of predicted vs
        # observed LST, normalised by the observed difference energy (~1 at init); grad_weight
        # scales it inside the λ-weighted loss. 0 = off.
        "grad_w": float(lc.get("grad_weight", 0.0)),
    }
    if not hasattr(raw_model, "lst_head") or raw_model.lst_head.n_in != spec["n_in"]:
        raise ValueError("cfg.lst_head: model has no matching lst_head — attach_lst_head must run before DDP")
    if verbose:
        print(
            f"[lst_head] ECOSTRESS LST <- MLP({inputs}{' detached ' + str(detach) if detach else ''} + ctx {context} + "
            f"{'cos_zen' if spec['solar'] else 'no solar'}) "
            f"λ={spec['weight']} ruler={spec['ruler_k']} K min_cells={spec['min_cells']} night_only={spec['night_only']} "
            f"grad_w={spec['grad_w']} "
            f"(baseline = forecast skin_t; gradients reach the t2m/td decoders through the head only)"
        )
    return spec


def _upsample_to(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    b, c, t, h, w = x.shape
    if (h, w) == hw:
        return x
    up = F.interpolate(x.reshape(b, c * t, h, w).float(), size=hw, mode="bicubic", align_corners=False)
    return up.reshape(b, c, t, *hw)


def lst_head_loss(spec: dict, head: nn.Module, pred_z: torch.Tensor, cond_streams: dict, metadata: dict, batch: dict):
    """``(loss, log)``; ``pred_z`` is the delivered field in model z ``(B, C, T, H, W)``.
    ``loss`` is 0 (attached to ``pred_z``) when no tile counts."""
    p = pred_z.float()
    B, _, T, H, W = p.shape
    cond = _upsample_to(cond_streams["hrrr_cond"].float(), (H, W))
    dm = spec.get("detach_mask") or [False] * len(spec["idx_in"])
    parts = [
        torch.cat([(p[:, i : i + 1].detach() if d else p[:, i : i + 1]) for i, d in zip(spec["idx_in"], dm)], dim=1)
    ]
    if spec["ctx_idx"]:
        parts.append(cond[:, spec["ctx_idx"]])
    cz = None
    if spec["solar"]:
        # split_batch keeps only the model's embedder keys in ``metadata``; the extra solar
        # keys the loader ships for this head (LST_META_KEYS) live in the batch dict.
        def _meta(k: str) -> torch.Tensor:
            v = metadata[k] if k in metadata else batch[k]
            return torch.as_tensor(v).to(p.device).float().view(-1)

        # The loader ships `hour` as local mean solar time (UTC + lon/15 h) and
        # cos_solar_zenith re-applies lon/15, so hand it the UTC hour (as the physics prior does).
        lon = _meta("lon")
        hour_utc = (_meta("hour") - lon / 15.0) % 24.0
        cz = cos_solar_zenith(_meta("lat"), lon, _meta("doy"), hour_utc)
        parts.append(cz.view(B, 1, 1, 1, 1).expand(B, 1, T, H, W).to(p.dtype))
    out = head(torch.cat(parts, dim=1))  # (B, 1, T, H, W) in ruler units
    skin_fc_k = cond[:, spec["skin_idx"] : spec["skin_idx"] + 1] * spec["skin_std"] + spec["skin_mean"]
    lst = torch.as_tensor(batch[spec["key"]]).float()
    avail = torch.as_tensor(batch[spec["avail_key"]]).bool()
    target = (lst - skin_fc_k) / spec["ruler_k"]
    n_cells = avail.flatten(1).sum(dim=1)
    tile_ok = n_cells >= spec["min_cells"]
    if spec["night_only"] and cz is not None:
        tile_ok = tile_ok & (cz < 0)
    m = (avail & tile_ok.view(B, 1, 1, 1, 1)).to(p.dtype)
    denom = m.sum()
    n_tiles = int(tile_ok.sum())
    if denom <= 0:
        return p.sum() * 0.0, {"lst/loss": 0.0, "lst/n_tiles": 0.0, "lst/avail_frac": float(avail.float().mean())}
    e2 = (out - target) ** 2
    loss = (e2 * m).sum() / denom
    grad_loss = None
    if float(spec.get("grad_w", 0.0)) > 0:
        # pixel differences along x and y; a pair counts only when BOTH cells are valid
        num = out.new_zeros(())
        ref = out.new_zeros(())
        for d in (-1, -2):
            po, to, mo = out.narrow(d, 1, out.shape[d] - 1) - out.narrow(d, 0, out.shape[d] - 1), None, None
            to = target.narrow(d, 1, target.shape[d] - 1) - target.narrow(d, 0, target.shape[d] - 1)
            mo = m.narrow(d, 1, m.shape[d] - 1) * m.narrow(d, 0, m.shape[d] - 1)
            num = num + (((po - to) ** 2) * mo).sum()
            ref = ref + ((to**2) * mo).sum()
        grad_loss = num / ref.clamp_min(1e-8)
        loss = loss + float(spec["grad_w"]) * grad_loss
    log = {
        "lst/loss": float(loss.detach()),
        "lst/rmse_k": float(((e2 * m).sum() / denom).detach().sqrt()) * spec["ruler_k"],
        "lst/n_tiles": float(n_tiles),
        "lst/avail_frac": float(avail.float().mean()),
        "lst/pred_std_k": float(out.detach()[m.bool()].std()) * spec["ruler_k"] if n_tiles else 0.0,
    }
    if grad_loss is not None:
        log["lst/grad_loss"] = float(grad_loss.detach())
    return loss, log
