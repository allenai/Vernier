# Vernier

Learning to resolve subkilometer surface weather from observations.

> **Status: extraction in progress.** This repository is being extracted from the internal research codebase. The
> training and validation path below runs from the materialized data release, with the model, physics prior and data
> code reduced to what the paper's models use. The trainer and the evaluation code still carry some metric families
> the paper does not report, and Searchlight inference, the baselines and the paper scripts are not here yet.

## Data

Training, validation and testing read one store, the materialized release `vernier-training_v1.zarr`. It holds every
sample Vernier-Det and Vernier-Prob were trained, validated and tested on (the HRRR forecast fields and station
observations of each sample, and the terrain and OlmoEarth embedding rasters the samples touch) in two datasets:

| `release.group` | Train | Validation | Test |
|---|---|---|---|
| `spatio_temporal` | 11.2 M samples, checkerboard train cells, 2017–2025 | 50,000 draws, held-out cells | 50,000 draws, held-out cells, January–September 2026 |
| `operational` | 11.2 M samples, all CONUS, 2017–2025 | 5,000 draws | 50,000 draws, January–September 2026 |

Point the code at it with `release.path=/path/to/vernier-training_v1.zarr` or the `VERNIER_RELEASE` environment
variable. Nothing outside the store is read.

```python
from vernier.data.release.reader import open_dataset

train = open_dataset("/path/to/vernier-training_v1.zarr", "train", group="spatio_temporal")
sample = train[0]   # the model-ready dict of training sample 0
```

Check that this code reads the store's training samples exactly as they were built:

```bash
python -m vernier.data.release.verify /path/to/vernier-training_v1.zarr --group spatio_temporal --split train --n 64
```

## Train

```bash
export VERNIER_RELEASE=/path/to/vernier-training_v1.zarr
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det run_name=my_det
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_prob_weather run_name=my_prob init_weights=runs/<my_det run>/final.pt
```

| Config | Model |
|---|---|
| `vernier_det` | Vernier-Det with the spectral loss; `phys_head.spec_weight=0` for the model without it |
| `vernier_det_operational` | Vernier-Det trained on all CONUS stations |
| `vernier_prob_weather`, `vernier_prob_global` | Vernier-Prob with weather-conditioned or global noise, warm-started from a Vernier-Det checkpoint |
| `vernier_prob_weather_operational`, `vernier_prob_global_operational` | the same, on all CONUS stations |

Runs are written under `runs/` (or `VERNIER_RUNS`). The training samples are index-addressed: the sample sequence is
the same for any number of GPUs, and a restarted run continues where it stopped.
