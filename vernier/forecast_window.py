"""Shared forecast-window conditioning for MSEncoder and its ensemble modes."""

from omegaconf import DictConfig, OmegaConf, open_dict


def apply_rope_anchor(cfg: DictConfig) -> None:
    """``forecast_corrector.rope_anchor``: ``centre`` (default — the historical temporal alignment) |
    ``ref`` = anchor every stream's temporal RoPE on ``forecast_corrector.ref_frame`` (the frame a
    single-frame product describes), i.e. ``model.rope_temporal_anchor = ref_frame``. Only meaningful
    on a multi-hour window (T=1 anchors coincide); an explicit ``model.rope_temporal_anchor`` wins.
    See wiki/pos_embed.md §5."""
    mode = str(OmegaConf.select(cfg, "forecast_corrector.rope_anchor", default="centre")).strip().lower()
    if mode == "centre" or OmegaConf.select(cfg, "model.inputs") is None:
        return
    if mode != "ref":
        raise ValueError(f"forecast_corrector.rope_anchor must be centre|ref, got {mode!r}")
    if OmegaConf.select(cfg, "model.rope_temporal_anchor", default="centre") != "centre":
        return  # explicit model knob wins
    ref = OmegaConf.select(cfg, "forecast_corrector.ref_frame", default="last")
    with open_dict(cfg):
        cfg.model.rope_temporal_anchor = ref


def apply_frame_embedder(cfg: DictConfig) -> None:
    """Attach per-frame time conditioning to streams carrying a forecast window.

    ``forecast_corrector.frame_embed`` retains its saved-config spelling and
    supports auto (multi-hour windows only), true, or false.
    """
    if OmegaConf.select(cfg, "model.inputs") is None:
        return
    mode = str(OmegaConf.select(cfg, "forecast_corrector.frame_embed", default="auto"))
    fe = frame_embedder_cfg(cfg, mode, "hrrr", knob="forecast_corrector.frame_embed")
    if fe is not None:
        with open_dict(cfg):
            cfg.model.frame_embedder = fe


def frame_embedder_cfg(cfg: DictConfig, mode: str, anchor_stream: str, *, knob: str) -> dict | None:
    """Per-frame time conditioning for a multi-hour window, or None.

    One ``(B, T, D)`` embedding of each frame's own solar hour and day of year, added to the tokens
    of the MULTI-FRAME streams only — the coarse hrrr + aux, which share a token dim. It is additive
    to the 1-D temporal RoPE (which already rotates the frames apart by index) and to the global
    AdaLN vector (which describes the single ``forecast_corrector.ref_frame``). ``mode``: auto (on
    iff the window is multi-frame) | true | false. A model that already declares a frame_embedder
    is left alone."""
    mode = mode.strip().lower()
    window = int(OmegaConf.select(cfg, "forecast_corrector.window_hours", default=1) or 1)
    want = window > 1 if mode == "auto" else mode in ("true", "1", "yes", "on")
    if not want or OmegaConf.select(cfg, "model.frame_embedder", default=None) is not None:
        return None
    if mode != "auto" and window < 2:
        raise ValueError(f"{knob} is on but forecast_corrector.window_hours is 1")
    # every stream carrying the window must share one token dim (add_frame_embeddings is additive)
    multi = [n for n, c in cfg.model.inputs.items() if int(OmegaConf.select(cfg, f"sizes.{n}_size")[1]) == window]
    dims = {n: int(OmegaConf.select(cfg, f"dims.{n}")) for n in multi}
    if anchor_stream not in dims:
        raise ValueError(f"{knob}: the stream {anchor_stream!r} carries no {window}-frame window")
    if len(set(dims.values())) != 1:
        raise ValueError(f"{knob}: multi-frame streams must share a token dim, got {dims}")
    head_stream = anchor_stream
    d = dims[head_stream]
    half = max(8, d // 2)
    return {
        "_target_": "vernier.models.embed.FrameEmbedder",
        "embedder_list": [
            {"_target_": "vernier.models.embed.TimeOfDayEmbedder", "dim": half, "keys": "hour_frames"},
            {"_target_": "vernier.models.embed.DayOfYearEmbedder", "dim": half, "keys": "doy_frames"},
        ],
        "dim": d,
    }
