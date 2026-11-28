"""A storage hiccup must not change which sample is drawn: the loader retries the SAME query on a
TransientReadError (OSError at read time) and raises if it persists — only real out-of-coverage
queries (IndexError) skip to the next draw."""

from __future__ import annotations

import pytest

import vernier.data.fm_loader as fl
from vernier.data.dataset import TransientReadError


class _Flaky:
    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls: list[str] = []

    def __getitem__(self, q):
        self.calls.append(q)
        if len(self.calls) <= self.fail_times:
            raise TransientReadError("storage hiccup")
        return {"ok": q}


def _stream(ds):
    s = fl.FMSampleStream.__new__(fl.FMSampleStream)
    s.__dict__["dataset"] = ds
    return s


def test_transient_failures_retry_the_same_query(monkeypatch):
    monkeypatch.setattr(fl.time, "sleep", lambda _s: None)
    ds = _Flaky(fail_times=3)
    s = _stream(ds)
    assert s._read_with_retry("q42") == {"ok": "q42"}
    assert ds.calls == ["q42"] * 4 and s.n_read_retries == 3


def test_persistent_failure_raises_instead_of_skipping(monkeypatch):
    monkeypatch.setattr(fl.time, "sleep", lambda _s: None)
    s = _stream(_Flaky(fail_times=100))
    with pytest.raises(TransientReadError):
        s._read_with_retry("q")


def test_transient_read_error_is_not_an_index_error():
    """IndexError means 'outside coverage, take the next draw' to the loader — a read failure must not be one."""
    assert not issubclass(TransientReadError, IndexError)
