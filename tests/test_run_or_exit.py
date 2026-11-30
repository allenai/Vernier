"""A failed run ends its process: vernier.ddp.run_or_exit."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest


def _run(body: str) -> subprocess.CompletedProcess:
    code = "from vernier.ddp import run_or_exit\n" + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def test_an_error_ends_the_process_even_with_a_thread_that_never_finishes():
    out = _run(
        """
        import threading

        def fail(x):
            threading.Thread(target=threading.Event().wait).start()  # non-daemon: a normal exit would wait on it for ever
            raise RuntimeError(f"out of memory {x}")

        run_or_exit(fail, 7)
        """
    )
    assert out.returncode == 1
    assert "RuntimeError: out of memory 7" in out.stderr and "Traceback" in out.stderr


def test_an_error_stops_the_child_processes():
    out = _run(
        """
        import multiprocessing, time

        def fail():
            child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(600,))
            child.start()
            print(child.pid, flush=True)
            raise RuntimeError("boom")

        run_or_exit(fail)
        """
    )
    assert out.returncode == 1
    pid = int(out.stdout.strip())
    with pytest.raises(ProcessLookupError):  # the child is gone (it is reaped by init once it has been terminated)
        for _ in range(50):
            os.kill(pid, 0)
            time.sleep(0.1)


def test_success_returns_and_system_exit_passes_through():
    assert _run("run_or_exit(lambda: None); print('after')").stdout.strip() == "after"
    out = _run("run_or_exit(lambda: (_ for _ in ()).throw(SystemExit(3)))")
    assert out.returncode == 3


@pytest.mark.parametrize("module", ["vernier.train", "vernier.validate"])
def test_entry_points_use_it(module: str):
    import importlib
    import inspect

    assert "run_or_exit(run" in inspect.getsource(importlib.import_module(module).main)
