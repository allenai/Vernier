"""The release manifest and the download command, on a small fake store (plain files, no zarr needed)."""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

import pytest

from vernier.data.release import download as dl
from vernier.data.release import manifest as mf

FILES = {
    ".zgroup": b"{}",
    ".zmetadata": b'{"metadata": {}}',
    "static/terrain.zarr/0.0": b"terrain" * 100,
    "meta/assets/stats.json": b"{}",
    "spatio_temporal/provenance.json": b"{}",
    "spatio_temporal/configs/default.yaml": b"a: 1\n",
    "spatio_temporal/train/index/0": b"st-train" * 1000,
    "spatio_temporal/val/index/0": b"st-val",
    "spatio_temporal/test/index/0": b"st-test",
    "operational/train/index/0": b"op-train",
    "operational/test/index/0": b"op-test",
}


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "src.zarr"
    for rel, data in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (root / mf.NAME).write_text(mf.dumps(mf.build(root, workers=2)))
    return root


@pytest.fixture
def served(store: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(store))
    handler.log_message = lambda *a, **k: None  # type: ignore[method-assign]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()


def _files(root: Path) -> set[str]:
    return set(mf.list_files(root))


def test_manifest_lists_every_file_and_round_trips(store: Path):
    entries = mf.build(store, workers=2)
    assert {e.path for e in entries} == set(FILES)
    assert mf.loads(mf.dumps(entries)) == entries
    e = next(e for e in entries if e.path == "spatio_temporal/val/index/0")
    assert e.size == len(b"st-val") and e.sha256 == mf.file_sha256(store / e.path)


def test_select_keeps_what_a_group_or_a_split_needs(store: Path):
    entries = mf.loads((store / mf.NAME).read_text())
    assert len(mf.select(entries)) == len(FILES)
    group = {e.path for e in mf.select(entries, "spatio_temporal")}
    assert group == {p for p in FILES if not p.startswith("operational/")}
    split = {e.path for e in mf.select(entries, "spatio_temporal", "test")}
    assert split == {p for p in group if "/train/" not in p and "/val/" not in p}
    assert "spatio_temporal/configs/default.yaml" in split and "static/terrain.zarr/0.0" in split
    with pytest.raises(ValueError, match="a split needs its group"):
        mf.select(entries, None, "test")


@pytest.mark.parametrize("bad", ["../outside", "/etc/passwd", "a/../../b"])
def test_manifest_refuses_paths_outside_the_store(bad: str):
    with pytest.raises(ValueError, match="outside the store"):
        mf.loads(f"{mf.HEADER}\n{'0' * 64}\t1\t{bad}\n")


def test_manifest_refuses_another_file():
    with pytest.raises(ValueError, match="not a release manifest"):
        mf.loads("<html>not found</html>")


def test_download_over_http_gives_an_identical_store(served: str, store: Path, tmp_path: Path):
    dest = tmp_path / "dest.zarr"
    entries = dl.download(served, dest, workers=4, log=lambda *_: None)
    assert len(entries) == len(FILES)
    assert _files(dest) == set(FILES)
    assert all((dest / p).read_bytes() == data for p, data in FILES.items())
    assert mf.check(dest, entries) == {"missing": [], "size": [], "hash": []}
    assert not list(dest.rglob("*.part"))


def test_download_of_one_split_from_a_folder(store: Path, tmp_path: Path):
    dest = tmp_path / "dest.zarr"
    dl.download(str(store), dest, group="operational", split="test", log=lambda *_: None)
    assert _files(dest) == {
        p for p in FILES if not p.startswith("spatio_temporal/") and p != "operational/train/index/0"
    }


def test_download_resumes_and_refetches_only_what_is_wrong(store: Path, tmp_path: Path, monkeypatch):
    dest = tmp_path / "dest.zarr"
    dl.download(str(store), dest, log=lambda *_: None)
    (dest / "spatio_temporal/val/index/0").unlink()  # missing
    (dest / "operational/test/index/0").write_bytes(b"short")  # another size
    (dest / "operational/train/index/0").write_bytes(b"OP-TRAIN")  # same size, other bytes
    fetched = []
    real = dl.fetch_file
    monkeypatch.setattr(dl, "fetch_file", lambda base, e, d: (fetched.append(e.path), real(base, e, d))[1])
    dl.download(str(store), dest, log=lambda *_: None)
    assert sorted(fetched) == ["operational/test/index/0", "spatio_temporal/val/index/0"]
    fetched.clear()
    dl.download(str(store), dest, recheck=True, log=lambda *_: None)
    assert fetched == ["operational/train/index/0"]
    assert (dest / "operational/train/index/0").read_bytes() == b"op-train"


def test_a_file_that_does_not_match_the_manifest_is_refused(store: Path, tmp_path: Path, monkeypatch):
    (store / "spatio_temporal/test/index/0").write_bytes(b"ST-TEST")  # same size as the manifest's, other hash
    monkeypatch.setattr(dl, "_RETRIES", 2)
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    dest = tmp_path / "dest.zarr"
    with pytest.raises(OSError, match="could not fetch spatio_temporal/test/index/0 after 2 tries"):
        dl.download(str(store), dest, group="spatio_temporal", split="test", workers=1, log=lambda *_: None)
    assert not (dest / "spatio_temporal/test/index/0").exists()
    assert not list(dest.rglob("*.part"))


def test_check_command_reports_and_fails(store: Path, tmp_path: Path, capsys):
    dest = tmp_path / "dest.zarr"
    dl.download(str(store), dest, log=lambda *_: None)
    assert mf.main(["check", str(dest)]) == 0
    (dest / "meta/assets/stats.json").write_bytes(b"[]")
    assert mf.main(["check", str(dest)]) == 1
    out = capsys.readouterr().out
    assert "hash: meta/assets/stats.json" in out and f"{len(FILES) - 1} of {len(FILES)} files match" in out


def test_command_needs_an_address(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.delenv(dl.ENV_URL, raising=False)
    with pytest.raises(SystemExit):
        dl.main([str(tmp_path / "dest.zarr")])
    assert "--url" in capsys.readouterr().err


def test_command_downloads_without_reading_samples_back(store: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setenv(dl.ENV_URL, str(store))
    dest = tmp_path / "dest.zarr"
    assert dl.main([str(dest), "--group", "spatio_temporal", "--split", "val", "--no-verify"]) == 0
    assert (dest / "spatio_temporal/val/index/0").read_bytes() == b"st-val"
    assert (dest / mf.NAME).is_file()


def test_manifest_kept_apart_from_the_store(store: Path, tmp_path: Path):
    apart = tmp_path / "apart.tsv"
    (store / mf.NAME).rename(apart)
    dest = tmp_path / "dest.zarr"
    with pytest.raises(OSError):
        dl.download(str(store), dest, log=lambda *_: None)
    dl.download(str(store), dest, group="operational", manifest=str(apart), log=lambda *_: None)
    assert (dest / "operational/train/index/0").read_bytes() == b"op-train"
    assert (dest / mf.NAME).read_text() == apart.read_text()
