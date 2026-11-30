"""The release loaders start their workers by fork, so the run-time dataset classes need no pickling."""

from __future__ import annotations

import inspect
import multiprocessing

import torch

from vernier.data.release import reader


def test_workers_are_forked_where_the_platform_can_fork():
    ctx = reader.worker_context()
    if "fork" in multiprocessing.get_all_start_methods():
        assert ctx is not None and ctx.get_start_method() == "fork"
    else:
        assert ctx is None


def test_both_loaders_ask_for_that_context():
    for fn in (reader.release_train_loader, reader.release_eval_loader):
        assert "multiprocessing_context=worker_context()" in inspect.getsource(fn)


class _Local(torch.utils.data.Dataset):
    """A dataset whose items come from a class that cannot be pickled, like the reader's record children."""

    def __init__(self):
        self.child = type("RunTimeChild", (), {"value": lambda self, i: i * 2})()

    def __len__(self):
        return 6

    def __getitem__(self, i):
        return torch.tensor(self.child.value(i))


def test_a_dataset_with_run_time_classes_loads_through_forked_workers():
    ctx = reader.worker_context()
    if ctx is None:
        return
    loader = torch.utils.data.DataLoader(_Local(), batch_size=3, num_workers=2, multiprocessing_context=ctx)
    assert torch.cat(list(loader)).tolist() == [0, 2, 4, 6, 8, 10]
