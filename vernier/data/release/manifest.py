"""The manifest of a release: one line per file with its size and sha256, and the tools that build and check it.

    python -m vernier.data.release.manifest build /path/to/vernier-training_v1.1.zarr MANIFEST.tsv
    python -m vernier.data.release.manifest check /path/to/vernier-training_v1.1.zarr MANIFEST.tsv

``build`` is run once, by whoever hosts the store; the manifest is published at ``<store address>/MANIFEST.tsv``.
``check`` compares a local copy with it and lists files that are missing, have another size or another hash;
``--group`` and ``--split`` limit the check to what :mod:`vernier.data.release.download` fetches for them.

Format: a header line ``# vernier release manifest v1``, then ``<sha256>\\t<size in bytes>\\t<path>`` per file, sorted
by path. Paths are relative to the store root and use ``/``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HEADER = "# vernier release manifest v1"
NAME = "MANIFEST.tsv"
GROUPS = ("spatio_temporal", "operational")
SPLITS = ("train", "val", "test")
_BLOCK = 1 << 20


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    sha256: str


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_BLOCK):
            h.update(block)
    return h.hexdigest()


def list_files(root: Path) -> list[str]:
    """Every file under ``root`` as a sorted list of ``/``-separated relative paths (the manifest itself excluded)."""
    out = []
    for folder, _dirs, files in os.walk(root):
        rel = Path(folder).relative_to(root)
        out.extend((rel / f).as_posix() for f in files)
    return sorted(p for p in out if p != NAME and not p.endswith(".part"))


def build(root: Path, workers: int = 8) -> list[Entry]:
    paths = list_files(root)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        hashes = list(pool.map(lambda p: file_sha256(root / p), paths))
    return [Entry(p, (root / p).stat().st_size, h) for p, h in zip(paths, hashes, strict=True)]


def dumps(entries: list[Entry]) -> str:
    return HEADER + "\n" + "".join(f"{e.sha256}\t{e.size}\t{e.path}\n" for e in sorted(entries, key=lambda e: e.path))


def loads(text: str) -> list[Entry]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != HEADER:
        raise ValueError(f"not a release manifest: the first line must be {HEADER!r}")
    out = []
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3 or len(parts[0]) != 64 or not parts[1].isdigit():
            raise ValueError(f"manifest line {n} is malformed: {line[:80]!r}")
        path = parts[2]
        if path.startswith("/") or ".." in Path(path).parts:
            raise ValueError(f"manifest line {n} names a path outside the store: {path!r}")
        out.append(Entry(path, int(parts[1]), parts[0]))
    return out


def select(entries: list[Entry], group: str | None = None, split: str | None = None) -> list[Entry]:
    """The files a reader of ``group`` / ``split`` needs. With neither, all of them.

    A group needs its own folder plus everything outside the group folders (the static rasters, ``meta`` and the root
    metadata). A split needs, of its group's folder, that split plus the group's files outside the split folders
    (attributes, static coverage)."""
    if split is not None and group is None:
        raise ValueError("a split needs its group")
    if group is None:
        return list(entries)
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    out = []
    for e in entries:
        parts = e.path.split("/")
        if parts[0] in GROUPS:
            if parts[0] != group:
                continue
            if split is not None and len(parts) > 1 and parts[1] in SPLITS and parts[1] != split:
                continue
        out.append(e)
    return out


def check(root: Path, entries: list[Entry], *, hashes: bool = True, workers: int = 8) -> dict[str, list[str]]:
    """Compare the files under ``root`` with ``entries``. Returns the paths that are ``missing``, have another
    ``size`` or another ``hash`` (the hash is read only when the size matches and ``hashes`` is set)."""
    bad: dict[str, list[str]] = {"missing": [], "size": [], "hash": []}
    to_hash = []
    for e in entries:
        p = root / e.path
        if not p.is_file():
            bad["missing"].append(e.path)
        elif p.stat().st_size != e.size:
            bad["size"].append(e.path)
        elif hashes:
            to_hash.append(e)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for e, h in zip(to_hash, pool.map(lambda e: file_sha256(root / e.path), to_hash), strict=True):
            if h != e.sha256:
                bad["hash"].append(e.path)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="hash every file of a store and write its manifest")
    b.add_argument("release")
    b.add_argument("out", help="where to write the manifest (publish it as <store address>/MANIFEST.tsv)")
    b.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("check", help="compare a local store with a manifest")
    c.add_argument("release")
    c.add_argument("manifest", nargs="?", default=None, help=f"default: <release>/{NAME}")
    c.add_argument("--group", default=None, choices=GROUPS)
    c.add_argument("--split", default=None, choices=SPLITS)
    c.add_argument("--sizes-only", action="store_true", help="skip the hashes")
    c.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    root = Path(a.release)
    if a.cmd == "build":
        entries = build(root, a.workers)
        Path(a.out).write_text(dumps(entries))
        print(f"{len(entries)} files, {sum(e.size for e in entries) / 1e9:.1f} GB -> {a.out}")
        return 0
    entries = select(loads(Path(a.manifest or root / NAME).read_text()), a.group, a.split)
    bad = check(root, entries, hashes=not a.sizes_only, workers=a.workers)
    n_bad = sum(len(v) for v in bad.values())
    for kind, paths in bad.items():
        for p in paths[:20]:
            print(f"{kind}: {p}")
        if len(paths) > 20:
            print(f"{kind}: ... and {len(paths) - 20} more")
    print(
        f"{len(entries) - n_bad} of {len(entries)} files match the manifest"
        + ("" if not a.sizes_only else " (sizes only)")
    )
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
