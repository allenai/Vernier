"""Searchlight: forecast a whole region with one masked forward per forecast hour.

    python -m vernier.searchlight /models/vernier-prob-hrrr-ops \\
        --data /data/vernier-training_v1.zarr --region region.geojson \\
        --init 2025-01-07T00 --valid 2025-01-07T15 --members 32 --out /scratch/topanga

A checkpoint is a folder holding ``final.pt`` (and ``cfg.yaml``), or a ``.pt`` file. Several checkpoints form one
ensemble. The HRRR forecast is downloaded from the public archive; terrain and embedding are read from the data
release. The members are written to ``<out>/fields.zarr``. See docs/searchlight.md.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from omegaconf import OmegaConf

from vernier.inference.searchlight_forecast import (
    NOISE_KEYS,
    PHYSICS_BLENDS,
    default_options,
    requested_products,
    run_forecast,
)

try:
    from dotenv import load_dotenv

    load_dotenv()  # VERNIER_RELEASE from a .env file, as the trainer reads it
except ImportError:
    pass


def parse_checkpoint(entry: str) -> tuple[Path, float]:
    """``PATH[:WEIGHT]`` -> ``(checkpoint file, weight)``. A folder stands for its ``final.pt``; the weight
    defaults to 1."""
    text = str(entry).strip()
    head, sep, tail = text.rpartition(":")
    weight = 1.0
    if sep and head and re.fullmatch(r"[0-9]*\.?[0-9]+(e-?[0-9]+)?", tail or ""):
        text, weight = head, float(tail)
        if weight <= 0:
            raise ValueError(f"checkpoint {entry!r}: the weight must be positive")
    path = Path(text).expanduser()
    if path.is_dir():
        path = path / "final.pt"
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    return path, weight


def static_paths(args) -> dict[str, str]:
    """The terrain and embedding stores: ``--terrain`` / ``--embedding``, else those of the data release
    (``--data`` or ``$VERNIER_RELEASE``)."""
    from vernier.inference.static import release_static

    release = args.data or os.environ.get("VERNIER_RELEASE")
    defaults = release_static(release) if release else {}
    paths = {"terrain": args.terrain or defaults.get("terrain"), "aef": args.embedding or defaults.get("aef")}
    missing = [flag for flag, name in (("--terrain", "terrain"), ("--embedding", "aef")) if not paths[name]]
    if missing:
        raise SystemExit(
            f"No store for {' and '.join(missing)}: give the data release with --data (or set VERNIER_RELEASE), "
            "whose static/ folder holds terrain and embedding, or pass the stores themselves."
        )
    return {k: str(v) for k, v in paths.items()}


def fetched_hrrr(checkpoints, products, cache: Path) -> str:
    """Download the HRRR fields the checkpoints read for ``products`` and build the forecast store in ``cache``."""
    import torch

    from vernier.inference import hrrr_fetch

    hrrr_fetch.check_decoder()
    variables: list[str] = []
    frames, ref_frame = 1, None
    for path, _ in checkpoints:
        cfg = OmegaConf.create(torch.load(path, map_location="cpu", weights_only=False)["cfg"])
        variables += [v for v in hrrr_fetch.model_variables(cfg) if v not in variables]
        frames = max(frames, *(int(inp.size[1]) for inp in cfg.model.inputs.values()))
        ref_frame = cfg.data.get("ref_frame")
    files = hrrr_fetch.window_leads(products, frames, ref_frame)
    print(f"[hrrr] {len(files)} forecast file(s) from {hrrr_fetch.AWS_BASE}: {', '.join(variables)}", flush=True)
    return str(hrrr_fetch.build_store(files, cache, cache / "hrrr_forecast.zarr", variables))


def parser() -> argparse.ArgumentParser:
    d = default_options()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "checkpoint",
        nargs="+",
        metavar="CHECKPOINT[:WEIGHT]",
        help="a checkpoint folder (its final.pt) or a .pt file; several form one ensemble, the members split in "
        "proportion to the weights (default 1 each)",
    )
    p.add_argument("--region", type=Path, required=True, help="GeoJSON polygon in EPSG:4326 (longitude, latitude)")
    p.add_argument("--init", action="append", required=True, help="HRRR initialisation (UTC); repeat for more")
    p.add_argument("--valid", action="append", help="valid time to forecast (UTC); repeat for more")
    p.add_argument("--leads", help="or the lead hours: 6,12,18 or an inclusive range 1:24[:step]")
    p.add_argument("--out", type=Path, required=True, help="output folder (a finished one is never overwritten)")
    p.add_argument("--data", help="the data release, for terrain and embedding (default: $VERNIER_RELEASE)")
    p.add_argument("--terrain", help="terrain store (Zarr, 100 m) instead of the data release's")
    p.add_argument("--embedding", help="OlmoEarth embedding store (Zarr, 100 m) instead of the data release's")
    p.add_argument("--hrrr", help="an HRRR forecast store (Zarr) to read instead of downloading")
    p.add_argument("--hrrr-cache", type=Path, help="folder for the downloaded HRRR files (default: <out>/hrrr_cache)")
    p.add_argument("--members", type=int, default=d.members, help="ensemble size (Vernier-Det gives one field)")
    p.add_argument("--member-batch", type=int, default=d.member_batch, help="members per forward")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument(
        "--noise-key",
        choices=NOISE_KEYS,
        default=d.noise_key,
        help="what seeds each member's noise and dropout mask: init (default) = one draw per forecast "
        "initialisation, so a member is coherent across lead hours; frame = a fresh draw per hour; domain = one "
        "draw for every initialisation and hour",
    )
    p.add_argument("--no-ema", dest="ema", action="store_false", help="use the raw weights, not the EMA weights")
    p.add_argument("--device", help="default: cuda if available, else cpu")
    p.add_argument("--physics-mode", choices=("tiled", "full"), default=d.physics_mode)
    p.add_argument("--physics-tile-px", type=int, default=d.physics_tile_px)
    p.add_argument("--physics-stride", type=int, default=d.physics_stride)
    p.add_argument("--physics-blend", choices=PHYSICS_BLENDS, default=d.physics_blend)
    p.add_argument("--fov-px", type=int, default=d.fov_px, help="attention field of view; default the trained tile")
    p.add_argument("--attn-fp32", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--conv-chunk-px", type=int, default=d.conv_chunk_px, help="decode in spatial chunks of this size")
    p.add_argument("--domain-max-pixels", type=int, default=d.domain_max_pixels, help="refuse larger domains")
    p.add_argument("--save-npz", action="store_true", help="also write one .npz file per forecast hour")
    p.add_argument("--save-hrrr", action="store_true", help="also store the HRRR wind background in fields.zarr")
    p.add_argument("--plots", action="store_true", help="render PNG maps and spectra of every forecast hour")
    p.add_argument("--plot-members", action="store_true", help="with --plots: every member, not only member 0")
    p.add_argument("--wandb-project", help="also log the run to Weights & Biases (off by default)")
    return p


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    import torch

    checkpoints = [parse_checkpoint(entry) for entry in args.checkpoint]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    opt = OmegaConf.create(
        {
            "inits": list(args.init),
            "leads": args.leads,
            "valid": list(args.valid or []),
            "members": args.members,
            "member_batch": args.member_batch,
            "seed": args.seed,
            "noise_key": args.noise_key,
            "ema": args.ema,
            "fov_px": args.fov_px,
            "physics_mode": args.physics_mode,
            "physics_tile_px": args.physics_tile_px,
            "physics_stride": args.physics_stride,
            "physics_blend": args.physics_blend,
            "attn_fp32": {"auto": None, "true": True, "false": False}[args.attn_fp32],
            "conv_chunk_px": args.conv_chunk_px,
            "domain_max_pixels": args.domain_max_pixels,
            "save_npz": args.save_npz,
            "save_hrrr": args.save_hrrr,
            "plots": args.plots,
            "plot_members": args.plot_members,
        }
    )
    products = requested_products(opt.inits, opt.leads, opt.valid)
    if (args.out / "fields.zarr").exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    paths = static_paths(args)
    paths["hrrr"] = args.hrrr or fetched_hrrr(checkpoints, products, args.hrrr_cache or args.out / "hrrr_cache")
    run = None
    if args.wandb_project:
        import wandb

        config = {**OmegaConf.to_container(opt), "checkpoints": [str(p) for p, _ in checkpoints]}
        run = wandb.init(project=args.wandb_project, name=args.out.name, job_type="searchlight", config=config)
    ok = False
    try:
        run_forecast(
            checkpoints,
            paths,
            args.region,
            args.out,
            opt,
            device,
            tracker=None if run is None else (lambda label, timing: run.log({"product": label, **timing})),
        )
        ok = True
    finally:
        if run is not None:
            run.finish(exit_code=0 if ok else 1)


if __name__ == "__main__":
    main()
