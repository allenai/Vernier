"""Download a release, or one dataset or split of it, and check every file against the manifest.

    python -m vernier.data.release.download /data/vernier-training_v1.1.zarr --url https://<host>/vernier-training_v1.1.zarr
    python -m vernier.data.release.download /data/vernier-training_v1.1.zarr --group spatio_temporal --split test

The address is ``--url`` or ``$VERNIER_RELEASE_URL``: an ``http(s)://`` address, or a folder (a mounted copy). The
store's manifest (``<address>/MANIFEST.tsv``, see :mod:`vernier.data.release.manifest`) lists every file with its size
and sha256. Files already present with the right size are kept, so an interrupted download resumes where it stopped;
``--recheck`` hashes them again. Each file is written under a ``.part`` name and renamed once its hash matches. At the
end a few samples are read back with :mod:`vernier.data.release.verify`.

A host that limits the number of files serves the large folders as tar files, listed in ``<address>/PACKS.tsv`` (see
:mod:`vernier.data.release.pack`). The command then unpacks them as they arrive, checking each file against the
manifest in the same way, and the result is the same store.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vernier.data.release import manifest as mf
from vernier.data.release import pack as pk

ENV_URL = "VERNIER_RELEASE_URL"
_BLOCK = 1 << 20
_RETRIES = 4


def _is_remote(base: str) -> bool:
    return urllib.parse.urlparse(base).scheme in ("http", "https")


def _open(base: str, rel: str):
    """A readable binary stream of ``rel`` under ``base`` (an http(s) address or a folder)."""
    if _is_remote(base):
        url = base.rstrip("/") + "/" + urllib.parse.quote(rel)
        return urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "vernier-download"}), timeout=120
        )
    return open(Path(base.removeprefix("file://")) / rel, "rb")


def fetch_manifest(base: str, manifest: str | None = None) -> str:
    """The manifest text: ``manifest`` (a file or an http(s) address) when given, else ``<base>/MANIFEST.tsv``."""
    if manifest is None:
        src = _open(base, mf.NAME)
    elif _is_remote(manifest):
        src = urllib.request.urlopen(
            urllib.request.Request(manifest, headers={"User-Agent": "vernier-download"}), timeout=120
        )
    else:
        src = open(manifest, "rb")
    with src as f:
        return f.read().decode()


def fetch_packs(base: str) -> list[pk.Pack]:
    """The tar files the address serves in place of folders: ``<base>/PACKS.tsv``, or none when it has no such list."""
    try:
        with _open(base, pk.NAME) as f:
            return pk.loads(f.read().decode())
    except FileNotFoundError:
        return []
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise


def _write_checked(src, entry: mf.Entry, dest: Path) -> None:
    """Copy the stream ``src`` to ``dest / entry.path`` through a ``.part`` file; refuse another size or sha256."""
    target = dest / entry.path
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        h = hashlib.sha256()
        n = 0
        with open(part, "wb") as out:
            while block := src.read(_BLOCK):
                out.write(block)
                h.update(block)
                n += len(block)
        if n != entry.size or h.hexdigest() != entry.sha256:
            raise OSError(
                f"{entry.path}: got {n} bytes, sha256 {h.hexdigest()[:12]}; the manifest says {entry.size} bytes, {entry.sha256[:12]}"
            )
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def fetch_pack(base: str, pack: pk.Pack, wanted: list[mf.Entry], dest: Path, done=lambda _e: None) -> None:
    """Read the tar file ``pack`` once and write the ``wanted`` files it holds, each checked against the manifest.
    Anything else in the tar file is skipped. Retries on a failed read, a mismatch or a missing file."""
    left = {e.path: e for e in wanted}
    last: Exception | None = None
    for attempt in range(_RETRIES):
        try:
            with _open(base, pack.path) as src, tarfile.open(fileobj=src, mode="r|") as tar:
                for info in tar:
                    entry = left.get(info.name)
                    if entry is None or not info.isfile():
                        continue
                    _write_checked(tar.extractfile(info), entry, dest)
                    del left[info.name]
                    done(entry)
                    if not left:
                        return
            raise OSError(f"{pack.path} lacks {len(left)} files of the manifest, the first is {next(iter(left))}")
        except (OSError, urllib.error.URLError, tarfile.TarError) as e:
            last = e
            time.sleep(min(30, 2**attempt))
    raise OSError(f"could not fetch {pack.path} after {_RETRIES} tries: {last}")


def fetch_file(base: str, entry: mf.Entry, dest: Path) -> None:
    """Fetch one file to ``dest / entry.path``, checking size and sha256; retries on a failed read or a mismatch."""
    last: Exception | None = None
    for attempt in range(_RETRIES):
        try:
            with _open(base, entry.path) as src:
                _write_checked(src, entry, dest)
            return
        except (OSError, urllib.error.URLError) as e:
            last = e
            time.sleep(min(30, 2**attempt))
    raise OSError(f"could not fetch {entry.path} after {_RETRIES} tries: {last}")


def download(
    base: str,
    dest: Path,
    *,
    group: str | None = None,
    split: str | None = None,
    workers: int = 16,
    recheck: bool = False,
    manifest: str | None = None,
    log=print,
) -> list[mf.Entry]:
    """Fetch the selected part of the store at ``base`` into ``dest``. Returns the manifest entries now present."""
    text = fetch_manifest(base, manifest)
    entries = mf.select(mf.loads(text), group, split)
    dest.mkdir(parents=True, exist_ok=True)
    present = mf.check(dest, entries, hashes=recheck, workers=workers)
    todo_paths = set(present["missing"]) | set(present["size"]) | set(present["hash"])
    todo = [e for e in entries if e.path in todo_paths]
    need = sum(e.size for e in todo)
    free = shutil.disk_usage(dest).free
    log(
        f"{len(entries)} files selected ({sum(e.size for e in entries) / 1e9:.1f} GB); {len(todo)} to fetch ({need / 1e9:.1f} GB)"
    )
    if need > free:
        raise OSError(f"{dest} has {free / 1e9:.1f} GB free and the download needs {need / 1e9:.1f} GB")
    inside = pk.members(fetch_packs(base), todo) if todo else {}
    by_pack: dict[pk.Pack, list[mf.Entry]] = {}
    for e in todo:
        if e.path in inside:
            by_pack.setdefault(inside[e.path], []).append(e)
    if by_pack:
        log(f"{len(inside)} of them come in {len(by_pack)} tar files")
    done_bytes = 0
    done_files = 0
    lock = threading.Lock()
    t0 = last = time.time()

    def done(e: mf.Entry) -> None:
        nonlocal done_bytes, done_files, last
        with lock:
            done_files += 1
            done_bytes += e.size
            now = time.time()
            if now - last > 30:
                last = now
                rate = done_bytes / max(now - t0, 1e-6)
                left = (need - done_bytes) / max(rate, 1.0)
                log(
                    f"  {done_files}/{len(todo)} files, {done_bytes / 1e9:.1f}/{need / 1e9:.1f} GB, {rate / 1e6:.0f} MB/s, about {left / 60:.0f} min left"
                )

    def one(e: mf.Entry) -> None:
        fetch_file(base, e, dest)
        done(e)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, e) for e in todo if e.path not in inside]
        futures += [pool.submit(fetch_pack, base, p, files, dest, done) for p, files in by_pack.items()]
        for fut in as_completed(futures):
            fut.result()
    (dest / mf.NAME).write_text(text)
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dest", help="local folder of the store, e.g. /data/vernier-training_v1.1.zarr")
    ap.add_argument("--url", default=os.environ.get(ENV_URL), help=f"address of the hosted store (default: ${ENV_URL})")
    ap.add_argument("--group", default=None, choices=mf.GROUPS, help="one dataset only (default: both)")
    ap.add_argument("--split", default=None, choices=mf.SPLITS, help="one split of --group only")
    ap.add_argument("--manifest", default=None, help="the manifest, when it is not at <address>/MANIFEST.tsv")
    ap.add_argument("--workers", type=int, default=16, help="parallel transfers")
    ap.add_argument("--recheck", action="store_true", help="hash the files already present, not only compare sizes")
    ap.add_argument("--no-verify", action="store_true", help="skip reading samples back at the end")
    a = ap.parse_args(argv)
    if not a.url:
        ap.error(f"give the address of the hosted store with --url or ${ENV_URL}")
    if a.split and not a.group:
        ap.error("--split needs --group")

    dest = Path(a.dest)
    download(a.url, dest, group=a.group, split=a.split, workers=a.workers, recheck=a.recheck, manifest=a.manifest)
    print(f"downloaded to {dest}; set VERNIER_RELEASE={dest}")
    if a.no_verify:
        return 0
    from vernier.data.release import verify

    status = 0
    for group in [a.group] if a.group else list(mf.GROUPS):
        status |= verify.main([str(dest), "--group", group, "--split", a.split or "train", "--n", "64"])
    return status


if __name__ == "__main__":
    sys.exit(main())
