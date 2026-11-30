"""Check that this code reads a release's samples exactly as they were when the release was built.

Every record carries ``hash``: blake2b-64 of the model-ready sample the loader produced at build time. This tool reads
samples with :class:`~vernier.data.release.reader.MaterializedSampleDataset` and compares their hashes::

    python -m vernier.data.release.verify /path/to/vernier-training_v1.1.zarr --group spatio_temporal --split train --n 64

Only TRAIN samples of release v1 can be compared. The stored hash of a val / test sample also covers its HRRR-analysis
reference (``an_ref``), which this reader does not load, and from release v1.1 on the store ships no hashes at all. In
those cases the tool reads the samples and reports their keys; the files themselves are checked against the manifest
(``python -m vernier.data.release.manifest check``).
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import torch

# Keys of children the stored hashes do not cover (hash rule v2 of the release).
HASH_SKIP_KEYS = ("roughness", "nlcd")


def sample_hash(s: dict) -> int:
    """blake2b-64 over the sorted keys of a model-ready sample: each key, then the tensor's dtype, shape and bytes."""
    h = hashlib.blake2b(digest_size=8)
    for k in sorted(s):
        if k in HASH_SKIP_KEYS:
            continue
        v = s[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.reshape(-1).numpy().tobytes() if t.numel() else b"")
        else:
            h.update(repr(v).encode())
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def main(argv: list[str] | None = None) -> int:
    from vernier.data.release.reader import open_dataset

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("release", help="the release root (vernier-training_v1.1.zarr)")
    ap.add_argument("--group", default="spatio_temporal", choices=("spatio_temporal", "operational"))
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--config", default=None, help="repository config name (default: the group's Vernier-Det config)")
    ap.add_argument("--start", type=int, default=0, help="first sample index")
    ap.add_argument("--n", type=int, default=32, help="number of consecutive samples")
    ap.add_argument("overrides", nargs="*", help="config overrides (key=value)")
    a = ap.parse_args(argv)

    ds = open_dataset(a.release, a.split, group=a.group, config=a.config, overrides=a.overrides)
    stop = min(len(ds), a.start + a.n)
    has_hashes = ds.source.has_hashes
    comparable = a.split == "train" and has_hashes
    n_ok = n_bad = n_dropped = 0
    keys: set[str] = set()
    for i in range(a.start, stop):
        s = ds.sample(i)
        if s is None:
            n_dropped += 1
            continue
        keys |= set(s)
        if not comparable:
            n_ok += 1
            continue
        if sample_hash(s) == ds.source.hash(i):
            n_ok += 1
        else:
            n_bad += 1
            print(f"MISMATCH sample {i}: {sample_hash(s)} != stored {ds.source.hash(i)}", flush=True)
    if comparable:
        what = "match the stored hash"
    elif not has_hashes:
        what = "read (this store ships no per-sample hashes; check its files with vernier.data.release.manifest)"
    else:
        what = "read (hash not comparable: the stored one covers an_ref)"
    print(f"{a.group}/{a.split} [{a.start}, {stop}): {n_ok} {what}, {n_bad} mismatch, {n_dropped} dropped draws")
    print(f"keys: {sorted(keys)}")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
