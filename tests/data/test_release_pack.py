"""Packing a release for upload and downloading it back, on a small fake store (plain files, no zarr needed)."""

from __future__ import annotations

import functools
import http.server
import io
import tarfile
import threading
from pathlib import Path

import pytest

from vernier.data.release import download as dl
from vernier.data.release import manifest as mf
from vernier.data.release import pack as pk

EMB = {f"static/oe64.zarr/embedding/0.{i}.0": bytes([65 + i]) * (100 + 10 * i) for i in range(7)}
FILES = {
    ".zgroup": b"{}",
    "static/oe64.zarr/.zgroup": b"{}",
    "static/oe64.zarr/embedding/.zarray": b'{"chunks": [1]}',
    **EMB,
    "meta/assets/stats.json": b"{}",
    "spatio_temporal/train/index/0": b"st-train" * 50,
    "spatio_temporal/test/index/0": b"st-test",
    "operational/test/index/0": b"op-test",
}
PACKED = {p for p in FILES if p.startswith("static/oe64.zarr/embedding/")}  # 8 files, the only folder with 5 or more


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
def upload(store: Path, tmp_path: Path) -> Path:
    dest = tmp_path / "upload.zarr"
    assert pk.main(["build", str(store), str(dest), "--min-files", "5", "--pack-size", "400", "--workers", "2"]) == 0
    return dest


@pytest.fixture
def served(upload: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(upload))
    handler.log_message = lambda *a, **k: None  # type: ignore[method-assign]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()


def _same_as_source(dest: Path) -> bool:
    return set(mf.list_files(dest)) == set(FILES) and all((dest / p).read_bytes() == d for p, d in FILES.items())


def test_plan_packs_only_large_folders_and_cuts_by_size(store: Path):
    entries = mf.loads((store / mf.NAME).read_text())
    todo = pk.plan(entries, min_files=5, pack_size=400)
    assert [path for path, _files in todo] == [f"static/oe64.zarr/embedding.pack/{i:05d}.tar" for i in range(3)]
    assert [e.path for _path, files in todo for e in files] == sorted(PACKED)
    assert all(sum(e.size for e in files) <= 400 for _path, files in todo)
    assert pk.plan(entries, min_files=9) == []
    one_each = pk.plan(entries, min_files=5, pack_size=1)  # a file larger than the limit still gets a tar file
    assert [len(files) for _path, files in one_each] == [1] * len(PACKED)


def test_upload_folder_holds_tar_files_in_place_of_the_folder(upload: Path, store: Path):
    files = set(mf.list_files(upload))
    assert files == (set(FILES) - PACKED) | {f"static/oe64.zarr/embedding.pack/{i:05d}.tar" for i in range(3)} | {
        pk.NAME
    }
    assert (upload / mf.NAME).read_text() == (store / mf.NAME).read_text()
    packs = pk.loads((upload / pk.NAME).read_text())
    assert pk.loads(pk.dumps(packs)) == packs
    assert all(
        (upload / p.path).stat().st_size == p.size and mf.file_sha256(upload / p.path) == p.sha256 for p in packs
    )
    assert {p.folder for p in packs} == {"static/oe64.zarr/embedding"}
    inside = pk.members(packs, mf.loads((store / mf.NAME).read_text()))
    assert set(inside) == PACKED


def test_packing_twice_gives_the_same_bytes(store: Path, upload: Path, tmp_path: Path):
    again = tmp_path / "again.zarr"
    pk.build(store, again, mf.loads((store / mf.NAME).read_text()), min_files=5, pack_size=400, log=lambda *_: None)
    assert (again / pk.NAME).read_text() == (upload / pk.NAME).read_text()


@pytest.mark.parametrize("over_http", [False, True])
def test_download_of_a_packed_upload_gives_the_original_store(
    upload: Path, served: str, tmp_path: Path, over_http: bool
):
    dest = tmp_path / "dest.zarr"
    entries = dl.download(served if over_http else str(upload), dest, workers=4, log=lambda *_: None)
    assert _same_as_source(dest)
    assert mf.check(dest, entries) == {"missing": [], "size": [], "hash": []}
    assert not list(dest.rglob("*.part")) and not list(dest.rglob("*.tar"))


def test_download_of_one_split_still_gets_the_packed_static_files(upload: Path, tmp_path: Path):
    dest = tmp_path / "dest.zarr"
    dl.download(str(upload), dest, group="operational", split="test", log=lambda *_: None)
    assert set(mf.list_files(dest)) == {p for p in FILES if not p.startswith("spatio_temporal/")}


def test_resume_reads_only_the_tar_files_with_something_missing(upload: Path, tmp_path: Path, monkeypatch):
    dest = tmp_path / "dest.zarr"
    dl.download(str(upload), dest, log=lambda *_: None)
    lost = sorted(EMB)[-1]
    (dest / lost).unlink()
    opened = []
    real = dl._open
    monkeypatch.setattr(dl, "_open", lambda base, rel: (opened.append(rel), real(base, rel))[1])
    dl.download(str(upload), dest, log=lambda *_: None)
    assert [p for p in opened if p.endswith(".tar")] == ["static/oe64.zarr/embedding.pack/00002.tar"]
    assert _same_as_source(dest)
    opened.clear()
    dl.download(str(upload), dest, log=lambda *_: None)  # nothing to fetch: not even the pack list is read
    assert opened == [mf.NAME]


def _rewrite(tar_path: Path, change) -> None:
    """Rewrite a tar file, passing each (name, data) through ``change`` (which returns a list of (name, data))."""
    with tarfile.open(tar_path) as tar:
        items = [(m.name, tar.extractfile(m).read()) for m in tar]
    with tarfile.open(tar_path, "w") as tar:
        for name, data in [x for item in items for x in change(*item)]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_a_changed_file_inside_a_tar_file_is_refused(upload: Path, tmp_path: Path, monkeypatch):
    first = sorted(EMB)[0]
    _rewrite(
        upload / "static/oe64.zarr/embedding.pack/00000.tar",
        lambda name, data: [(name, data.lower() if name == first else data)],
    )
    monkeypatch.setattr(dl, "_RETRIES", 2)
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    dest = tmp_path / "dest.zarr"
    with pytest.raises(OSError, match="could not fetch static/oe64.zarr/embedding.pack/00000.tar after 2 tries"):
        dl.download(str(upload), dest, workers=1, log=lambda *_: None)
    assert not (dest / first).exists() and not list(dest.rglob("*.part"))


def test_a_tar_file_without_one_of_its_files_is_refused(upload: Path, tmp_path: Path, monkeypatch):
    first = sorted(EMB)[0]
    _rewrite(
        upload / "static/oe64.zarr/embedding.pack/00000.tar", lambda name, data: [] if name == first else [(name, data)]
    )
    monkeypatch.setattr(dl, "_RETRIES", 1)
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    with pytest.raises(OSError, match="lacks 1 files of the manifest"):
        dl.download(str(upload), tmp_path / "dest.zarr", workers=1, log=lambda *_: None)


def test_files_the_manifest_does_not_list_are_never_written(upload: Path, tmp_path: Path):
    _rewrite(
        upload / "static/oe64.zarr/embedding.pack/00000.tar",
        lambda name, data: [("../outside.txt", b"x"), ("static/extra.bin", b"x"), (name, data)],
    )
    dest = tmp_path / "dest.zarr"
    dl.download(str(upload), dest, log=lambda *_: None)
    assert _same_as_source(dest)
    assert not (tmp_path / "outside.txt").exists()


def test_check_command_of_the_upload_folder(upload: Path, capsys):
    assert pk.main(["check", str(upload)]) == 0
    assert "matches its lists" in capsys.readouterr().out
    tar_path = upload / "static/oe64.zarr/embedding.pack/00001.tar"
    data = bytearray(tar_path.read_bytes())
    data[600] ^= 1
    tar_path.write_bytes(bytes(data))
    (upload / "meta/assets/stats.json").unlink()
    (upload / "stray.txt").write_bytes(b"x")
    assert pk.main(["check", str(upload)]) == 1
    out = capsys.readouterr().out
    assert "hash: static/oe64.zarr/embedding.pack/00001.tar" in out
    assert "missing: meta/assets/stats.json" in out and "unlisted: stray.txt" in out


@pytest.mark.parametrize("bad", ["../outside.tar", "/etc/x.tar"])
def test_pack_list_refuses_paths_outside_the_store(bad: str):
    with pytest.raises(ValueError, match="outside the store"):
        pk.loads(f"{pk.HEADER}\n{'0' * 64}\t1\t{bad}\ta\tb\n")
    with pytest.raises(ValueError, match="not a release pack list"):
        pk.loads("<html>not found</html>")
