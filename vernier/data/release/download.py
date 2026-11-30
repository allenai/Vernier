"""Download a release, or one dataset or split of it, and check every file against the manifest.

    python -m vernier.data.release.download /data/vernier-training_v1.1.zarr --url https://<host>/vernier-training_v1.1.zarr
    python -m vernier.data.release.download /data/vernier-training_v1.1.zarr --group spatio_temporal --split test

The address is ``--url`` or ``$VERNIER_RELEASE_URL``: an ``http(s)://`` address, or a folder (a mounted copy). The
store's manifest (``<address>/MANIFEST.tsv``, see :mod:`vernier.data.release.manifest`) lists every file with its size
and sha256. Files already present with the right size are kept, so an interrupted download resumes where it stopped;
``--recheck`` hashes them again. Each file is written under a ``.part`` name and renamed once its hash matches. At the
end a few samples are read back with :mod:`vernier.data.release.verify`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vernier.data.release import manifest as mf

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


def fetch_file(base: str, entry: mf.Entry, dest: Path) -> None:
    """Fetch one file to ``dest / entry.path``, checking size and sha256; retries on a failed read or a mismatch."""
    target = dest / entry.path
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    last: Exception | None = None
    for attempt in range(_RETRIES):
        try:
            h = hashlib.sha256()
            n = 0
            with _open(base, entry.path) as src, open(part, "wb") as out:
                while block := src.read(_BLOCK):
                    out.write(block)
                    h.update(block)
                    n += len(block)
            if n != entry.size or h.hexdigest() != entry.sha256:
                raise OSError(
                    f"{entry.path}: got {n} bytes, sha256 {h.hexdigest()[:12]}; the manifest says {entry.size} bytes, {entry.sha256[:12]}"
                )
            os.replace(part, target)
            return
        except (OSError, urllib.error.URLError) as e:
            last = e
            part.unlink(missing_ok=True)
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
    done_bytes = 0
    done_files = 0
    lock = threading.Lock()
    t0 = last = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch_file, base, e, dest): e for e in todo}
        for fut in as_completed(futures):
            fut.result()
            with lock:
                done_files += 1
                done_bytes += futures[fut].size
                now = time.time()
                if now - last > 30:
                    last = now
                    rate = done_bytes / max(now - t0, 1e-6)
                    left = (need - done_bytes) / max(rate, 1.0)
                    log(
                        f"  {done_files}/{len(todo)} files, {done_bytes / 1e9:.1f}/{need / 1e9:.1f} GB, {rate / 1e6:.0f} MB/s, about {left / 60:.0f} min left"
                    )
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
