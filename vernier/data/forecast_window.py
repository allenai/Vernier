"""Frame selection shared by forecast loaders and rendering."""


def reference_frame(spec, frames: int) -> int:
    """Index of the window frame the GLOBAL AdaLN scalars (hour, doy) and the sample panels
    describe. ``last`` (the default) is the longest lead of the window, ``first`` its start,
    ``centre`` the middle; an integer picks a frame directly (negative counts from the end).
    Every choice collapses to frame 0 at ``window_hours: 1``."""
    if frames < 1:
        raise ValueError("frames must be positive")
    named = {"last": frames - 1, "first": 0, "centre": frames // 2, "center": frames // 2}
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key not in named:
            raise ValueError(f"ref_frame must be one of {sorted(named)} or an int, got {spec!r}")
        return named[key]
    i = int(spec)
    i = frames + i if i < 0 else i
    if not 0 <= i < frames:
        raise ValueError(f"ref_frame {spec} out of range for a {frames}-frame window")
    return i
