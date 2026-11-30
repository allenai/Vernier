"""Pack the folders of a release that hold many small files into tar files, for hosts that limit the number of files.

    python -m vernier.data.release.pack build /path/vernier-training_v1.1.zarr /staging/vernier-training_v1.1.zarr
    python -m vernier.data.release.pack check /staging/vernier-training_v1.1.zarr

``build`` writes, to the second folder, what gets uploaded: every folder of the store with at least ``--min-files``
files becomes ``<folder>.pack/00000.tar``, ``00001.tar``, ... of at most ``--pack-size`` bytes each, and every other
file is copied as it is. Beside them it writes the store's manifest (``MANIFEST.tsv``, unchanged: it lists the files of
the store, not the tar files) and ``PACKS.tsv``. :mod:`vernier.data.release.download` reads both, unpacks the tar files
as they arrive and checks each file against the manifest, so the downloaded store is file for file the original one.
``check`` compares an upload folder with its two lists.

The tar files are not compressed (the chunks already are) and are written the same way on every run: files in path
order, no owner, no time stamp.

``PACKS.tsv``: a header line ``# vernier release packs v1``, then
``<sha256>\\t<size in bytes>\\t<tar path>\\t<first file>\\t<last file>`` per tar file. A tar file holds the files of
its folder whose paths lie between the first and the last, in path order.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from vernier.data.release import manifest as mf

HEADER = "# vernier release packs v1"
NAME = "PACKS.tsv"
SUFFIX = ".pack"
MIN_FILES = 5000
PACK_SIZE = 8_000_000_000


@dataclass(frozen=True)
class Pack:
    path: str
    size: int
    sha256: str
    first: str
    last: str

    @property
    def folder(self) -> str:
        """The folder of the store whose files this tar file holds."""
        return self.path.rsplit("/", 1)[0].removesuffix(SUFFIX)


def _folder(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def plan(
    entries: list[mf.Entry], min_files: int = MIN_FILES, pack_size: int = PACK_SIZE
) -> list[tuple[str, list[mf.Entry]]]:
    """``(tar path, its files)`` for every tar file to write: folders with at least ``min_files`` files, their files
    in path order, cut so that no tar file holds more than ``pack_size`` bytes of them (one file may exceed it)."""
    by_folder: dict[str, list[mf.Entry]] = defaultdict(list)
    for e in entries:
        by_folder[_folder(e.path)].append(e)
    out = []
    for folder in sorted(by_folder):
        files = sorted(by_folder[folder], key=lambda e: e.path)
        if not folder or len(files) < min_files:
            continue
        shards: list[list[mf.Entry]] = [[]]
        size = 0
        for e in files:
            if shards[-1] and size + e.size > pack_size:
                shards.append([])
                size = 0
            shards[-1].append(e)
            size += e.size
        out.extend((f"{folder}{SUFFIX}/{i:05d}.tar", shard) for i, shard in enumerate(shards))
    return out


def dumps(packs: list[Pack]) -> str:
    return HEADER + "\n" + "".join(f"{p.sha256}\t{p.size}\t{p.path}\t{p.first}\t{p.last}\n" for p in packs)


def loads(text: str) -> list[Pack]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != HEADER:
        raise ValueError(f"not a release pack list: the first line must be {HEADER!r}")
    out = []
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 5 or len(parts[0]) != 64 or not parts[1].isdigit():
            raise ValueError(f"pack list line {n} is malformed: {line[:80]!r}")
        for path in parts[2:]:
            if path.startswith("/") or ".." in Path(path).parts:
                raise ValueError(f"pack list line {n} names a path outside the store: {path!r}")
        out.append(Pack(parts[2], int(parts[1]), parts[0], parts[3], parts[4]))
    return out


def members(packs: list[Pack], entries: list[mf.Entry]) -> dict[str, Pack]:
    """The tar file that holds each of ``entries``, by path. Files that are served on their own are left out."""
    by_folder: dict[str, list[Pack]] = defaultdict(list)
    for p in packs:
        by_folder[p.folder].append(p)
    out = {}
    for e in entries:
        for p in by_folder.get(_folder(e.path), ()):
            if p.first <= e.path <= p.last:
                out[e.path] = p
                break
    return out


class _Hashing:
    """A write-only file that hashes and counts what passes through it."""

    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, data: bytes) -> int:
        self.f.write(data)
        self.h.update(data)
        self.n += len(data)
        return len(data)


def write_pack(root: Path, files: list[mf.Entry], target: Path) -> tuple[int, str]:
    """Write ``files`` of the store at ``root`` to the tar file ``target``. Returns its size and sha256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as raw:
        out = _Hashing(raw)
        with tarfile.open(fileobj=out, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for e in files:
                src = root / e.path
                if src.stat().st_size != e.size:
                    raise OSError(f"{e.path}: {src.stat().st_size} bytes on disk, the manifest says {e.size}")
                info = tarfile.TarInfo(e.path)
                info.size, info.mode, info.mtime = e.size, 0o644, 0
                with open(src, "rb") as f:
                    tar.addfile(info, f)
    os.replace(part, target)
    return out.n, out.h.hexdigest()


def build(
    root: Path,
    dest: Path,
    entries: list[mf.Entry],
    *,
    min_files: int = MIN_FILES,
    pack_size: int = PACK_SIZE,
    workers: int = 8,
    log=print,
) -> list[Pack]:
    """Write the upload folder ``dest`` of the store at ``root``, whose manifest is ``entries``."""
    todo = plan(entries, min_files, pack_size)
    packed = {e.path for _path, files in todo for e in files}
    loose = [e for e in entries if e.path not in packed]
    log(
        f"{len(packed)} files into {len(todo)} tar files, {len(loose)} files copied "
        f"({sum(e.size for e in entries) / 1e9:.1f} GB in all)"
    )
    dest.mkdir(parents=True, exist_ok=True)

    def copy(e: mf.Entry) -> None:
        target = dest / e.path
        if target.is_file() and target.stat().st_size == e.size:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / e.path, target)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(copy, loose))
        done = list(pool.map(lambda t: write_pack(root, t[1], dest / t[0]), todo))
    packs = [
        Pack(path, size, sha, files[0].path, files[-1].path)
        for (path, files), (size, sha) in zip(todo, done, strict=True)
    ]
    (dest / mf.NAME).write_text(mf.dumps(entries))
    (dest / NAME).write_text(dumps(packs))
    return packs


def check(dest: Path, *, hashes: bool = True, workers: int = 8) -> dict[str, list[str]]:
    """Compare the upload folder ``dest`` with its lists: the tar files with the pack list, and the files served on
    their own with the manifest. Returns the paths that are ``missing`` or have another ``size`` or ``hash``, and the
    files in the folder that neither list names (``unlisted``)."""
    entries = mf.loads((dest / mf.NAME).read_text())
    packs = loads((dest / NAME).read_text())
    inside = members(packs, entries)
    loose = [e for e in entries if e.path not in inside]
    bad = mf.check(dest, loose + [mf.Entry(p.path, p.size, p.sha256) for p in packs], hashes=hashes, workers=workers)
    listed = {e.path for e in loose} | {p.path for p in packs} | {NAME}
    bad["unlisted"] = [p for p in mf.list_files(dest) if p not in listed]
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the upload folder of a store")
    b.add_argument("release")
    b.add_argument("dest", help="the upload folder (needs as much free space as the store)")
    b.add_argument("--manifest", default=None, help=f"the store's manifest (default: <release>/{mf.NAME})")
    b.add_argument("--min-files", type=int, default=MIN_FILES, help="pack folders with at least this many files")
    b.add_argument("--pack-size", type=float, default=PACK_SIZE, help="largest tar file, in bytes")
    b.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("check", help="compare an upload folder with its manifest and pack list")
    c.add_argument("dest")
    c.add_argument("--sizes-only", action="store_true", help="skip the hashes")
    c.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    if a.cmd == "build":
        root = Path(a.release)
        entries = mf.loads(Path(a.manifest or root / mf.NAME).read_text())
        packs = build(root, Path(a.dest), entries, min_files=a.min_files, pack_size=int(a.pack_size), workers=a.workers)
        n_files = len(entries) - len(members(packs, entries)) + len(packs) + 2
        print(f"{a.dest}: {n_files} files to upload, {len(packs)} of them tar files")
        return 0
    bad = check(Path(a.dest), hashes=not a.sizes_only, workers=a.workers)
    for kind, paths in bad.items():
        for p in paths[:20]:
            print(f"{kind}: {p}")
        if len(paths) > 20:
            print(f"{kind}: ... and {len(paths) - 20} more")
    n_bad = sum(len(v) for v in bad.values())
    print("the upload folder matches its lists" if not n_bad else f"{n_bad} files do not match")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
