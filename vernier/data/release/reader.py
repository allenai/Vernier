"""Read a materialized release: the model-ready samples the models were trained, validated and tested on.

A release stores, per sample, the sampling trace and the RAW reads of the per-sample dataset children (the HRRR
forecast fields and the station observations), and the static rasters (terrain, embeddings) once. Reading sample
``i`` replays its record through the loader's deterministic stages:

* the ``MetaZarrDataset`` children, transforms, crop and :class:`~vernier.data.fm_loader.FMSampleStream` mapping are
  built from the run config (:func:`vernier.data.fm_loader.build_sample_stream`);
* the per-sample children (``hrrr``, ``hrrr_cond``, ``stations``) return the record's stored read. The HRRR children
  are constructed from the release's coordinate-only copy of the HRRR archive (``meta/hrrr_forecast.zarr``), so their
  grid and attributes are known, but no HRRR field is read from an archive;
* the static children (``terrain``, ``aef``) read the release's mirrors under ``static/``;
* the per-sample random stages are re-seeded as when the release was built: train ``(seed, i, attempt)``, val / test
  ``(val.seed, i)``.

:class:`MaterializedSampleDataset` is the map-style dataset; :func:`release_train_loader` and
:func:`release_eval_loader` are the loaders of ``vernier.train`` / ``vernier.validate``. The run config names the release::

    release:
      path: /path/to/vernier-training_v1.1.zarr
      group: spatio_temporal   # or operational

Nothing outside the release is opened. Release v1 also stored an HRRR-analysis reference with each validation /
test record (``an_ref``); it is never opened, and release v1.1 does not ship it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from vernier.data.release.store import ReleaseSplit

# Dataset children whose reads change per sample (stored per record); every other child is static (stored once).
PER_SAMPLE_CHILDREN = ("hrrr", "hrrr_cond", "stations")
RELEASE_GROUPS = ("spatio_temporal", "operational")
STATION_ID_SPACE = 1 << 20  # > any raw station-array position (the merged station product holds ~85k stations)


# ----------------------------------------------------------------------------- the release node


def release_cfg(cfg: DictConfig) -> DictConfig:
    """The run config's ``release`` node. A path is required: the release is the only data source."""
    node = OmegaConf.select(cfg, "release")
    if node is None or not node.get("path"):
        raise ValueError(
            "release.path is not set: point it at the materialized release, e.g. "
            "release.path=/path/to/vernier-training_v1.1.zarr (or set the VERNIER_RELEASE environment variable)"
        )
    return node


def release_group(rc: DictConfig) -> str:
    """``release.group``: the dataset of the release (``spatio_temporal`` | ``operational``)."""
    return str(rc.get("group") or "")


def release_groups(path: str | Path) -> list[str]:
    """The datasets of a release root: its top-level Zarr groups that hold a split group."""
    p = Path(path)
    if not p.is_dir():
        return []
    return sorted(
        d.name
        for d in p.iterdir()
        if (d / ".zgroup").exists() and any((d / s / ".zgroup").exists() for s in ("train", "val", "test"))
    )


def open_split(path: str | Path, split: str, group: str = "") -> ReleaseSplit:
    """One split of a release root (``<path>/<group>/<split>``), reading only the per-sample children's records."""
    p = Path(path)
    key = f"{group.strip('/')}/{split}" if group else split
    if not (p / key / ".zgroup").exists():
        have = release_groups(p)
        hint = f"; this release holds the datasets {have}: set release.group" if have and not group else ""
        raise FileNotFoundError(f"{p}: no split group '{key}'{hint}")
    return ReleaseSplit(p, key, children=PER_SAMPLE_CHILDREN)


# ----------------------------------------------------------------------------- record-backed children


class RecordContext:
    """The record being read: ``{child name: stored raw read}``, set before each sample is built."""

    def __init__(self) -> None:
        self.outputs: dict[str, Any] | None = None


# Channel order of the stored HRRR reads: the variable lists of the data config the release was built with
# (``dataset.datasets.<child>.data_vars``). Both children are reads of one forecast on one grid.
STORED_HRRR_VARIABLES: dict[str, dict[str, tuple[str, ...]]] = {
    "hrrr": {"lr": ("t2m", "td", "u10", "v10")},
    "hrrr_cond": {"hrrr_cond": ("cloud_cover", "skin_t", "sp", "soil_moisture")},
}
STORED_HRRR_FRAMES = 1  # every record holds the forecast hour of its target, no earlier hour


def select_hrrr_variables(name: str, data_vars: dict, outputs: dict[str, Any]) -> dict[str, Any]:
    """The stored read of HRRR child ``name`` with the channels its config asks for (``data_vars``: ``{key:
    variables}``). The stored read is returned as it is when the config asks for the stored list. Otherwise the
    channels are picked by name, from this child's read or from the other HRRR child's (a model without wind
    outputs reads 2 m temperature as an auxiliary field)."""
    read = outputs[name]
    stored = STORED_HRRR_VARIABLES.get(name)
    if stored is None or {k: tuple(v) for k, v in data_vars.items()} == stored:
        return read
    pool: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for child, keys in STORED_HRRR_VARIABLES.items():
        for key, variables in keys.items():
            if child in outputs and key in outputs[child]:
                for channel, variable in enumerate(variables):
                    pool[variable] = (outputs[child][key][channel], outputs[child][f"{key}__geo"])
    out = {k: v for k, v in read.items() if k not in stored and k.removesuffix("__geo") not in stored}
    geo = read[f"{next(iter(stored))}__geo"]
    for key, variables in data_vars.items():
        missing = [v for v in variables if v not in pool]
        if missing:
            raise ValueError(
                f"dataset child {name!r}: the release does not store the HRRR variable(s) {missing} "
                f"(stored: {sorted(pool)})"
            )
        if any(not torch.equal(pool[v][1], geo) for v in variables):
            raise ValueError(f"dataset child {name!r}: {list(variables)} are stored on different grids")
        out[key] = torch.stack([pool[v][0] for v in variables])
        out[f"{key}__geo"] = geo
    return out


def _record_getitem(self, query):  # noqa: ARG001 — the query is the record's (its fetch box is stored)
    out = self._records.outputs
    if out is None or self._record_key not in out:
        raise RuntimeError(f"dataset child {self._record_key!r}: no release record loaded")
    return select_hrrr_variables(self._record_key, self.data_vars, out)


_RECORD_CLASSES: dict[type, type] = {}


def as_record_child(child: Any, records: RecordContext, name: str) -> Any:
    """Turn a constructed gridded child into a record-backed one: same class (``isinstance`` checks and every
    attribute keep working), ``__getitem__`` from the record."""
    cls = type(child)
    if cls not in _RECORD_CLASSES:
        _RECORD_CLASSES[cls] = type(f"Record{cls.__name__}", (cls,), {"__getitem__": _record_getitem})
    child.__class__ = _RECORD_CLASSES[cls]
    child._records = records
    child._record_key = name
    return child


def _child_overrides(cfg: DictConfig, records: RecordContext) -> dict:
    """``{child name: factory}`` for the per-sample children (:func:`vernier.data.fm_loader.build_dataset`)."""
    from hydra.utils import instantiate

    out: dict = {}
    for name, child in cfg.dataset.datasets.items():
        if name not in PER_SAMPLE_CHILDREN:
            if str(child.get("_target_", "")).endswith("StationDataset"):
                raise ValueError(f"station child {name!r} is not one of the release's {PER_SAMPLE_CHILDREN}")
            continue
        if str(child.get("_target_", "")).endswith("StationDataset"):

            def _station(c, _n=name):
                return instantiate(c, records=records, record_key=_n, _convert_="all")

            out[name] = _station
        else:

            def _gridded(c, _n=name):
                return as_record_child(instantiate(c, _convert_="all"), records, _n)

            out[name] = _gridded
    return out


# ----------------------------------------------------------------------------- the sample stream


def build_stream(
    cfg: DictConfig,
    split: str,
    *,
    model=None,
    extra_keys: tuple[str, ...] | None = None,
    extra_meta_keys: tuple[str, ...] | None = None,
):
    """``(stream, records, seed)``: the :class:`~vernier.data.fm_loader.FMSampleStream` of ``split`` with the
    per-sample children backed by ``records``. Train: the training stream's stages (random crop, augmentation);
    val / test: the fixed evaluation set's (centre crop, no augmentation). ``extra_keys`` / ``extra_meta_keys``
    (None = what the physics prior needs) are shipped in the batch without being model inputs."""
    from hydra.utils import instantiate

    from vernier.data.fm_loader import build_sample_stream
    from vernier.train import eval_stream_kwargs, train_stream_kwargs
    from vernier.prior_spec import prior_extra_dataset_keys, prior_extra_meta_keys

    cfg = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)))
    OmegaConf.register_new_resolver("len", len, replace=True)
    window = int(OmegaConf.select(cfg, "forecast_corrector.window_hours", default=1) or 1)
    if window != STORED_HRRR_FRAMES:
        raise ValueError(
            f"forecast_corrector.window_hours={window}: the release stores {STORED_HRRR_FRAMES} HRRR frame per "
            "sample (the forecast hour of the target), so a longer input window cannot be read from it"
        )
    if model is None:
        model = instantiate(cfg.model)
    extra = tuple(extra_keys) if extra_keys is not None else prior_extra_dataset_keys(cfg)
    meta = tuple(extra_meta_keys) if extra_meta_keys is not None else prior_extra_meta_keys(cfg)
    records = RecordContext()
    if split == "train":
        seed = int(cfg.seed if cfg.get("train_stream_seed") is None else cfg.train_stream_seed)
        kwargs = train_stream_kwargs(cfg)
    else:
        seed = int(cfg.val.get("seed", 1234))
        kwargs = eval_stream_kwargs(cfg)
    stream = build_sample_stream(
        cfg.data,
        model,
        seed=seed,
        extra_keys=extra,
        extra_meta_keys=meta,
        child_overrides=_child_overrides(cfg, records),
        **kwargs,
    )
    return stream, records, seed


class MaterializedSampleDataset(torch.utils.data.Dataset):
    """Map-style dataset over one split of a release: ``ds[i]`` is model-ready sample ``i`` (plus ``idx``), or
    ``None`` for a fixed val / test draw that was dropped when the release was built (collate with
    :func:`vernier.data.fm_loader._filter_none_collate`).

    ``path``: the release root; ``cfg``: the run config (its ``release.group`` selects the dataset unless ``group``
    is given). Use :func:`open_dataset` to build one from a config name."""

    def __init__(
        self,
        path: str | Path,
        cfg: DictConfig,
        split: str,
        *,
        group: str | None = None,
        model=None,
        extra_keys: tuple[str, ...] | None = None,
        extra_meta_keys: tuple[str, ...] | None = None,
        n: int | None = None,
    ):
        self.split = split
        if group is None:
            group = release_group(release_cfg(cfg))
        self.source = open_split(path, split, group)
        # n: serve only the first n records (a fixed eval set is index-addressed, so its first n draws ARE the n-draw
        # set: spatio_temporal/val holds the 50k rescore set, the in-loop val reads its first val.n_samples = 5k)
        self.n = int(self.source.n) if n is None else int(n)
        if not 0 < self.n <= int(self.source.n):
            raise ValueError(f"{split}: {self.n:,} draws asked; the release's {split} holds {int(self.source.n):,}")
        self.builder, self._records, self.seed = build_stream(
            cfg, split, model=model, extra_keys=extra_keys, extra_meta_keys=extra_meta_keys
        )
        self._traces: list[dict] | None = None
        self._keep: list[bool] | None = None

    def __len__(self) -> int:
        return self.n

    def sample(self, i: int) -> dict | None:
        """The model-ready sample ``i`` WITHOUT ``idx``."""
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(f"sample {i} outside the release's {len(self)}")
        if not self.source.ok(i):
            if self.split == "train":
                raise RuntimeError(f"train sample {i} is not ok in the release")
            return None
        self._records.outputs = self.source.child_outputs(i)
        try:
            if self.split == "train":
                self.builder.seed_augmentations(self.seed, i, self.source.attempt(i))
            else:
                self.builder.seed_augmentations(self.seed, i)
            out = self.builder._build_sample(self.source.trace(i))
        finally:
            self._records.outputs = None
        if out is None:
            raise RuntimeError(
                f"sample {i}: the record was rejected by the loader (it was kept when the release was built)"
            )
        return out

    def __getitem__(self, i: int) -> dict | None:
        out = self.sample(i)
        if out is not None:
            out["idx"] = torch.tensor(int(i), dtype=torch.int64)
        return out

    def viz_sample(self, i: int) -> tuple[dict, dict, dict] | None:
        """``(trace, raw read, model-ready sample + idx)`` of eval draw ``i`` for the validator's sample figures, which
        are the set's first accepted draws (``render_val_samples``)."""
        from vernier.data.utils import _descent_to_geoslice

        i = int(i)
        if not self.source.ok(i):
            return None
        trace = self.source.trace(i)
        self._records.outputs = self.source.child_outputs(i)
        try:
            self.builder.seed_augmentations(self.seed, i)
            raw = self.builder._read_with_retry(_descent_to_geoslice(trace, self.builder.half_width_m))
            mapped = self.builder._map_sample(raw, trace)
        finally:
            self._records.outputs = None
        if mapped is None:
            return None
        mapped["idx"] = torch.tensor(i, dtype=torch.int64)
        return trace, raw, mapped

    @property
    def station_exposure(self) -> SimpleNamespace:
        """For the validator's ``stations/{unique,hours}`` counters: an identity ``compact_rank`` over every raw
        station-array position (the records' ``stations_sid``), so ``unique`` counts the distinct stations a pass
        scores."""
        return SimpleNamespace(compact_rank=np.arange(STATION_ID_SPACE, dtype=np.int64), n_kept=STATION_ID_SPACE)

    @property
    def traces(self) -> list[dict]:
        """Every sample's trace (decoded once; the validator's geo logger / ROI filter read ``dataset.traces``)."""
        if self._traces is None:
            self._traces = [self.source.trace(i) for i in range(len(self))]
        return self._traces

    @property
    def keep(self) -> list[bool]:
        if self._keep is None:
            self._keep = [bool(self.source.ok(i)) for i in range(len(self))]
        return self._keep


def open_dataset(
    path: str | Path,
    split: str,
    *,
    group: str = "spatio_temporal",
    config: str | None = None,
    overrides: list[str] | None = None,
    **kwargs,
) -> MaterializedSampleDataset:
    """A release split as a standalone dataset, built from a repository config (default: ``vernier_det`` for
    ``spatio_temporal``, ``vernier_det_operational`` for ``operational``; the probabilistic models read the same
    samples)::

        train = open_dataset("/path/to/vernier-training_v1.1.zarr", "train")
        sample = train[0]
    """
    from vernier.train import load_cfg

    if config is None:
        config = {"spatio_temporal": "vernier_det", "operational": "vernier_det_operational"}[group]
    cfg = load_cfg([f"release.path={path}", f"release.group={group}", *(overrides or [])], config)
    return MaterializedSampleDataset(path, cfg, split, group=group, **kwargs)


def worker_context():
    """How the loaders start their worker processes: by ``fork`` where the platform has it.

    The dataset holds classes built at run time, which cannot be pickled, so the workers must inherit it. Python 3.14
    made ``forkserver`` the default on Linux, which pickles the dataset and fails; asking for ``fork`` keeps every
    supported Python on the method the release was tested with. Returns None where ``fork`` does not exist."""
    import multiprocessing

    return multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else None


# ----------------------------------------------------------------------------- loaders of vernier.train / vernier.validate


def release_train_loader(
    cfg: DictConfig,
    model,
    *,
    batch_size: int,
    rank: int,
    world_size: int,
    start_index: int,
    pin_memory: bool,
    num_workers: int,
    prefetch_factor: int,
    extra_keys: tuple[str, ...] | None = None,
    extra_meta_keys: tuple[str, ...] | None = None,
):
    """The TRAIN loader: :class:`MaterializedSampleDataset` + :class:`~vernier.data.fm_loader.GlobalBatchSampler`.
    Index-addressed: global batch ``b`` is samples ``[start + b*G, start + (b+1)*G)`` with ``G = batch_size *
    world_size`` and rank ``r`` takes its contiguous slice, so the sample sequence is the same for any GPU count and
    a resume continues at ``start_index``."""
    from vernier.data.fm_loader import GlobalBatchSampler, _worker_init_fs

    rc = release_cfg(cfg)
    ds = MaterializedSampleDataset(
        str(rc.path), cfg, "train", model=model, extra_keys=extra_keys, extra_meta_keys=extra_meta_keys
    )
    kw: dict = dict(
        batch_sampler=GlobalBatchSampler(batch_size, rank=rank, world_size=world_size, start=start_index),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        kw.update(prefetch_factor=prefetch_factor, persistent_workers=True, worker_init_fn=_worker_init_fs)
        kw.update(multiprocessing_context=worker_context())
    return torch.utils.data.DataLoader(ds, **kw)


def release_eval_loader(
    cfg: DictConfig,
    model,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    distribute_val: bool,
    extra_keys: tuple[str, ...] = (),
    extra_meta_keys: tuple[str, ...] = (),
):
    """The fixed val / test loader (``cfg.eval_split``): the split's first ``val.n_samples`` draws, strided per rank
    (the union over ranks is the whole set, no padding), dropped draws removed in collate."""
    from vernier.data.fm_loader import _filter_none_collate, _worker_init_fs
    from vernier.train import _val_sample_batch

    rc = release_cfg(cfg)
    split = str(cfg.get("eval_split", "val"))
    ds = MaterializedSampleDataset(
        str(rc.path),
        cfg,
        split,
        model=model,
        extra_keys=tuple(extra_keys),
        extra_meta_keys=tuple(extra_meta_keys),
        n=int(cfg.val.n_samples),
    )
    r, ws = (rank, world_size) if distribute_val else (0, 1)
    nw = int(cfg.val.get("num_workers", 0))
    kw: dict = dict(
        batch_size=_val_sample_batch(cfg),
        sampler=list(range(int(r), len(ds), max(1, int(ws)))),
        pin_memory=device.type == "cuda",
        num_workers=nw,
        collate_fn=_filter_none_collate,
    )
    if nw > 0:
        kw.update(
            prefetch_factor=int(cfg.val.get("prefetch_factor", int(cfg.trainer.get("prefetch_factor", 2)))),
            persistent_workers=False,
            worker_init_fn=_worker_init_fs,
            multiprocessing_context=worker_context(),
        )
    return torch.utils.data.DataLoader(ds, **kw)
