"""The released Vernier checkpoints: their names, configs and checksums, and loading them.

    python -m vernier.weights list
    python -m vernier.weights check WEIGHTS_DIR [NAME ...] [--device cuda] [--no-sha]

Each released checkpoint is a folder ``<name>/`` holding ``final.pt`` (the weights, the EMA weights and the run
config) and ``cfg.yaml`` (the same config, readable). ``check`` compares each ``final.pt`` with the SHA-256 in
:data:`RELEASED` and builds the model from the stored config, loading every tensor strictly (the raw and the EMA
weights). A folder that passes is a run folder for ``vernier.validate``, a checkpoint for ``vernier.searchlight``
and a valid ``init_weights``.

In Python::

    from vernier.weights import load
    predictor = load("vernier-det-ops", root="/models", device="cuda")   # or load("/models/vernier-det-ops")

Download them with ``hf download allenai/vernier --local-dir /models`` (:data:`WEIGHTS_URL`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Where the released checkpoints are downloaded from (hf download allenai/vernier --local-dir DIR).
WEIGHTS_URL: str | None = "https://huggingface.co/allenai/vernier"


@dataclass(frozen=True)
class Released:
    name: str
    model: str  # what it is
    dataset: str  # release dataset it was trained on: spatio_temporal or operational
    config: str  # the config (and overrides) it was trained with
    step: int
    size_bytes: int
    sha256: str  # of final.pt


RELEASED: dict[str, Released] = {
    r.name: r
    for r in (
        # Trained on all stations in the HRRR domain (the operational models). Vernier-Prob's 64-member ensemble is the two
        # Vernier-Prob checkpoints together, 32 members each.
        Released(
            "vernier-det-ops",
            "Vernier-Det",
            "operational",
            "vernier_det_operational",
            4000,
            1035278010,
            "b008caaa556db1caaae3685112feea8b1821b979aee3e2dfd1baed0856872b06",
        ),
        Released(
            "vernier-prob-hrrr-ops",
            "Vernier-Prob, weather-conditioned noise injection",
            "operational",
            "vernier_prob_weather_operational",
            10000,
            1136942548,
            "f9f4da360a29ac5c4bd0ac73f5c9be43d70dfaa9523080c7498e30b5b225d4bb",
        ),
        Released(
            "vernier-prob-global-ops",
            "Vernier-Prob, global noise injection",
            "operational",
            "vernier_prob_global_operational",
            10000,
            1138520146,
            "ccd9b4820880a2da0f926df9500e5d44c67769e914a94ba6d5390c4528f81125",
        ),
        # The same three models with spectral-loss threshold tau = 3.5 (the set the demo uses).
        Released(
            "vernier-det-ops-tau35",
            "Vernier-Det, tau 3.5",
            "operational",
            "vernier_det_operational phys_head.spec_tau=3.5",
            4000,
            1035278010,
            "23eb7b1067186f0e995fb4841460f9a54a171da8092a62ef1fb598462adb4f99",
        ),
        Released(
            "vernier-prob-hrrr-ops-tau35",
            "Vernier-Prob, weather-conditioned noise injection, tau 3.5",
            "operational",
            "vernier_prob_weather_operational phys_head.spec_tau=3.5",
            10000,
            1136942548,
            "5e7215a8a36db5130e039f6dc213be53abbdfa76087edbbf174b97193414abcd",
        ),
        Released(
            "vernier-prob-global-ops-tau35",
            "Vernier-Prob, global noise injection, tau 3.5",
            "operational",
            "vernier_prob_global_operational phys_head.spec_tau=3.5 batch_size=140",
            10000,
            1138520146,
            "ddb3e77b2d33eca04ee5dac7a20f9e3a2c3d00f1bd29368b0a3978976268fbea",
        ),
    )
}


def checkpoint_file(path: str | os.PathLike, root: str | os.PathLike | None = None) -> Path:
    """The ``final.pt`` of a checkpoint given as a ``.pt`` file, a folder, or a released name under ``root``
    (default ``$VERNIER_WEIGHTS``)."""
    p = Path(path)
    if not p.exists() and str(path) in RELEASED:
        base = root if root is not None else os.environ.get("VERNIER_WEIGHTS")
        if base is None:
            raise FileNotFoundError(f"{path} is a released name: give root= or set VERNIER_WEIGHTS to its folder")
        p = Path(base) / str(path)
    if p.is_dir():
        p = p / "final.pt"
    if not p.is_file():
        raise FileNotFoundError(f"No checkpoint at {p}")
    return p


def sha256(path: str | os.PathLike) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, root=None, device="cuda", ema=True, size=None):
    """A :class:`vernier.inference.model.Predictor` for a released checkpoint (name, folder or ``.pt`` file):
    the model built from the checkpoint's own config with every tensor loaded strictly (the EMA weights by
    default), ready for ``Predictor.batch``."""
    from vernier.inference.model import Predictor

    return Predictor(checkpoint_file(path, root), size=size, device=device, ema=ema)


def check(root: str | os.PathLike, names: list[str] | None = None, device: str = "cpu", verify_sha: bool = True) -> int:
    """Verify and load released checkpoints under ``root``; return the number that failed."""
    names = names or [n for n in RELEASED if (Path(root) / n).exists()]
    if not names:
        print(f"No released checkpoint folder under {root}", flush=True)
        return 1
    failed = 0
    for name in names:
        try:
            file = checkpoint_file(name, root)
            expected = RELEASED.get(name)
            if verify_sha and expected is not None:
                if file.stat().st_size != expected.size_bytes:
                    raise ValueError(f"size {file.stat().st_size} != {expected.size_bytes}")
                digest = sha256(file)
                if digest != expected.sha256:
                    raise ValueError(f"sha256 {digest} != {expected.sha256}")
            predictor = load(file, device=device)
            n_params = sum(p.numel() for p in predictor.model.parameters())
            if expected is not None and predictor.step != expected.step:
                raise ValueError(f"step {predictor.step} != {expected.step}")
            kind = f"ensemble (rank {predictor.rank})" if predictor.ensemble else "deterministic"
            print(f"OK   {name}: {n_params / 1e6:.1f}M parameters, {kind}, variables {predictor.variables}", flush=True)
            del predictor
        except Exception as e:  # report every checkpoint, then fail
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    return failed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the released checkpoints")
    c = sub.add_parser("check", help="verify and load released checkpoints in a folder")
    c.add_argument("root", help="folder holding one sub-folder per released checkpoint")
    c.add_argument("names", nargs="*", help="checkpoints to check (default: every released name present)")
    c.add_argument("--device", default="cpu")
    c.add_argument("--no-sha", action="store_true", help="skip the SHA-256 check (it reads each 1 GB file)")
    args = p.parse_args(argv)
    if args.command == "list":
        print(f"Download: {WEIGHTS_URL or 'not published yet'}")
        for r in RELEASED.values():
            print(f"{r.name:32s} {r.model:58s} {r.dataset:16s} {r.config}")
        return 0
    return 1 if check(args.root, args.names, args.device, not args.no_sha) else 0


if __name__ == "__main__":
    sys.exit(main())
