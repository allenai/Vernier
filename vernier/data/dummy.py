"""Random-tensor dataset that matches an instantiated EarthDiT's geometry.

The model is the source of truth for input shapes (``model.input_configs``) and
the conditioning-metadata keys its embedders consume. This module derives both
from the model so the dummy data tracks the YAML automatically — the same
philosophy the HRRR integration test uses. It exists so training can run
end-to-end (DDP, FM loss, logging, checkpointing) before the real xarray/zarr
loader lands.
"""

from __future__ import annotations

import numpy as np
import torch
from pyproj import CRS
from torch.utils.data import Dataset

from vernier.data.observation_operator import GridSpec, NearestGridCellOperator, densify_stations

# Domain-appropriate ranges for known conditioning keys; anything else falls
# back to a standard normal (enough for a dummy run).
METADATA_RANGES: dict[str, tuple[float, float]] = {
    "hour": (0.0, 24.0),
    "lat": (-90.0, 90.0),
    "lats": (-90.0, 90.0),
    "lon": (-180.0, 180.0),
    "lons": (-180.0, 180.0),
    "doy": (1.0, 365.0),
}


def required_metadata_keys(model) -> set[str]:
    """Conditioning keys the embedders need, minus those the model auto-fills
    (``timestep`` and ``frame``)."""
    declared = getattr(model, "metadata_keys", None)
    if declared is not None:  # models without AdaLN embedders (ConvCNP) declare their keys directly
        return set(declared)
    embedders = list(getattr(model.adaln_embedder, "embedder_list", []))
    if getattr(model, "frame_embedder", None) is not None:
        embedders += list(model.frame_embedder.embedder_list)
    keys: set[str] = set()
    for emb in embedders:
        k = getattr(emb, "keys", None)
        if isinstance(k, str):
            keys.add(k)
        elif k is not None:
            keys.update(k)
    return keys - {"timestep", "frame"}


def _sample_metadata(keys, generator: torch.Generator) -> dict[str, torch.Tensor]:
    meta: dict[str, torch.Tensor] = {}
    for key in keys:
        if key in METADATA_RANGES:
            lo, hi = METADATA_RANGES[key]
            meta[key] = torch.rand((), generator=generator) * (hi - lo) + lo
        else:
            meta[key] = torch.randn((), generator=generator)
    return meta


class DummyDataset(Dataset):
    """Per-sample random tensors for every configured input stream plus the
    conditioning metadata the model's embedders expect.

    ``__getitem__`` returns a flat dict: one ``(C, T, H, W)`` tensor per input
    stream. The primary stream (streams[0], the model's ``xt`` slot) is fed the
    noised xt at runtime, so its random x1 is keyed ``target``; every other
    stream keeps its own name — which is exactly the multi-target batch
    convention too (an extra noise stream's x1 ships under its stream name), so
    multi-output models need no special casing here. Plus one scalar tensor per
    metadata key. The default DataLoader collate stacks these into a batch.
    """

    def __init__(self, model, n_samples: int = 1024, seed: int = 0):
        self.input_sizes = {name: list(cfg.size) for name, cfg in model.input_configs.items()}
        self.metadata_keys = sorted(required_metadata_keys(model))
        self.n_samples = n_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed + idx)
        # streams[0] (the model's xt slot) is fed the noised xt at runtime; emit
        # its random x1 under "target" to match split_batch and the real loader.
        primary = next(iter(self.input_sizes))
        sample: dict[str, torch.Tensor] = {
            ("target" if name == primary else name): torch.randn(size, generator=g)
            for name, size in self.input_sizes.items()
        }
        sample.update(_sample_metadata(self.metadata_keys, g))
        return sample


def make_dummy_dataset(model, n_samples: int = 1024, seed: int = 0) -> DummyDataset:
    """Factory used by ``configs/data/dummy.yaml`` (a ``_partial_`` target called
    with the instantiated model)."""
    return DummyDataset(model, n_samples=n_samples, seed=seed)


class DummyStationDataset(Dataset):
    """Dummy data that exercises the FULL station pipeline without ``/weka``:
    one random tensor per non-primary model stream plus a random station cloud
    (random values + a random binary validity mask) scattered onto the target
    grid through the **same** ``ObservationOperator`` + ``densify_stations`` path
    as real stations. So the obs-operator masking and the masked FM loss are
    identical to the real ``data=stations`` run — only the numbers are random.

    Per-sample dict matches the real loader: ``target`` (densified
    ``stations_x``, the FM x1), ``mask`` (obs-operator ``stations_mask``), one
    tensor per other stream under its name (conditioning AND extra noise
    streams — the multi-target batch convention), and the embedder metadata.
    """

    def __init__(
        self,
        model,
        n_samples: int = 512,
        seed: int = 0,
        n_stations: int = 300,
        missing_frac: float = 0.5,
        grid_res_m: float = 100.0,
        operator=None,
    ):
        primary = next(iter(model.input_configs))
        self.target_size = list(model.input_configs[primary].size)  # [V, T, H, W]
        self.stream_sizes = {s: list(c.size) for s, c in model.input_configs.items() if s != primary}
        self.metadata_keys = sorted(required_metadata_keys(model))
        self.n_samples = n_samples
        self.seed = seed
        self.n_stations = n_stations
        self.missing_frac = missing_frac
        self.grid_res_m = float(grid_res_m)
        self.operator = operator or NearestGridCellOperator()
        self._crs = CRS.from_epsg(3857)  # placeholder; densify math is CRS-agnostic

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed + idx)
        rng = np.random.default_rng(self.seed + idx)
        v, t, h, w = self.target_size
        res = self.grid_res_m
        grid = GridSpec(0.0, 0.0, res, res, w, h, self._crs)

        # Random station cloud within the grid extent + random validity mask.
        coords = np.column_stack(
            [rng.uniform(0.0, w * res, self.n_stations), rng.uniform(0.0, h * res, self.n_stations)]
        )
        values = torch.randn(self.n_stations, t, v, generator=g)
        valid = torch.rand(self.n_stations, t, v, generator=g) > self.missing_frac
        stations_x, stations_mask = densify_stations(coords, values, valid, grid, self.operator)

        sample: dict[str, torch.Tensor] = {
            "target": stations_x,  # FM x1 (V, T, H, W)
            "mask": stations_mask,  # obs-operator mask (V, T, H, W)
        }
        sample.update({s: torch.randn(size, generator=g) for s, size in self.stream_sizes.items()})
        sample.update(_sample_metadata(self.metadata_keys, g))
        return sample


def make_dummy_station_dataset(model, **kwargs) -> DummyStationDataset:
    """Factory for ``configs/data/stations_dummy.yaml`` (a ``_partial_`` target
    called with the instantiated model)."""
    return DummyStationDataset(model, **kwargs)


def noise_stream_names(model) -> list[str]:
    """Input names of the model's noise/target streams, primary first.

    EarthDiT derives them from ``output_defs`` (one per output head); models
    without the property (e.g. SongUNetFM) have a single noise stream — the
    primary input."""
    names = getattr(model, "noise_stream_names", None)
    return list(names) if names else [next(iter(model.input_configs))]


def split_batch(batch: dict[str, torch.Tensor], model) -> tuple[dict, dict, dict, dict]:
    """Split a collated batch into ``(targets, masks, metadata, cond_streams)``.

    ``targets`` holds the data endpoint x1 per noise stream (primary first):
    the primary's x1 ships under batch key ``target`` (mask under ``mask``);
    every additional noise stream ``s`` ships under its own name (optional mask
    ``f"{s}_mask"``). All noised inputs are fed by train.py at runtime, so noise
    streams are excluded from ``cond_streams`` (the conditioning kwargs for
    ``model.forward``); ``metadata`` are the embedder scalars. ``masks`` maps
    each noise stream to its loss mask or ``None``.
    """
    meta_keys = set(required_metadata_keys(model))
    noise = noise_stream_names(model)
    targets = {k: batch["target" if i == 0 else k] for i, k in enumerate(noise)}
    masks = {k: batch.get("mask" if i == 0 else f"{k}_mask") for i, k in enumerate(noise)}
    # Conditioning ships through shared memory as fp16 (see FMSampleStream) to
    # shrink the /dev/shm footprint; upcast to float here so the model and the
    # no-AMP/CPU path see the same dtype as before. `.float()` on an already-fp32
    # tensor (the dummy path) is a no-op. Runtime-injected streams (the frozen-μ
    # `mu` under target_mode=mean_residual) are absent from the batch — they are
    # added to cond_streams in-step (vernier.mean_residual.mean_residual_batch); a
    # stream that is missing at forward time still errors loudly in the model.
    cond_streams = {k: batch[k].float() for k in model.input_configs if k not in noise and k in batch}
    metadata = {k: batch[k] for k in meta_keys if k in batch}
    return targets, masks, metadata, cond_streams


def supervise_target(batch: dict[str, torch.Tensor], key: str = "sims_target") -> torch.Tensor | None:
    """The dense supervision-only target (``supervise=True`` child) the loader ships
    under ``f"{data_var}_target"`` — NOT a model stream, so it is absent from
    :func:`split_batch`. Returned fp32 in the child's (residualized, normalized)
    space; ``None`` when the batch carries no such target (e.g. the dummy path).
    Pair with an observation mask synthesized at loss time and a residual-space
    rescale into the prediction's comparison space."""
    return batch.get(key)
