# Vernier

Learning to resolve subkilometer surface weather from observations.

Vernier corrects HRRR forecasts of 10 m wind, 2 m temperature and dew point to a 100 m grid, trained on weather-station
observations. Vernier-Det gives one field; Vernier-Prob gives an ensemble.

> **Status: extraction in progress.** Vernier-Det, Vernier-Prob, the ablation rows and the trained baselines (U-Net,
> CorrDiff) train and validate from the materialized data release. Searchlight forecasts a whole region from a trained
> model; it is tested on synthetic data only. ConvCNP, the other baselines and the paper scripts are not here yet.

## Install

```bash
uv sync            # or: pip install -e .
```

Python 3.11 or newer. On Linux this installs the PyTorch CUDA 12.8 wheels.

## Data

Everything is read from one store, `vernier-training_v1.zarr` (525 GB): the samples the models were trained, validated
and tested on, in two datasets (`spatio_temporal` and `operational`). Download it, or one dataset or split of it:

```bash
python -m vernier.data.release.download /data/vernier-training_v1.zarr --url <address of the hosted store>
```

The command checks every file against the store's manifest and reads a few samples back.

[docs/data.md](docs/data.md) describes the store, partial downloads and how to read it as a dataset.

## Train

```bash
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det \
    --data /data/vernier-training_v1.zarr --out /scratch/runs run_name=my_det
```

`--data` (the store) and `--out` (where run folders are written) are required. To leave them out of every command, set
`VERNIER_RELEASE` and `VERNIER_RUNS` in the environment or in a `.env` file (copy `.env.example`):

```bash
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_prob_weather run_name=my_prob init_weights=/scratch/runs/<my_det run>/final.pt
```

| Config | Model |
|---|---|
| `vernier_det` | Vernier-Det with the spectral loss (`ablations/det_no_spectral` is the model without it) |
| `vernier_prob_weather`, `vernier_prob_global` | Vernier-Prob with weather-conditioned or global noise, warm-started from Vernier-Det |
| `*_operational` | the same three models trained on all CONUS stations |
| `ablations/*`, `baselines/*` | one config per row of the ablation table and per trained baseline: [docs/ablations.md](docs/ablations.md) |

Any config value can be overridden on the command line as `key=value`. Metrics are printed and written to the run
folder. To also log to Weights & Biases, run `wandb login` once (or set `WANDB_API_KEY`) and add
`--wandb-project <name>`.

[docs/running.md](docs/running.md) covers other GPU counts and sizes, resuming, preemption, shared memory and a
Slurm example.

## Evaluate

Score a checkpoint of a finished run on the validation set:

```bash
python -m vernier.validate /scratch/runs/<run> val.rescore=final.pt val.n_samples=50000
```

### Checkpoints saved before this release

A checkpoint written by the code the paper was run with stores a config under the old names. Convert it once,
naming the config it corresponds to; the weights are copied unchanged:

```bash
python -m vernier.convert_checkpoint old/final.pt runs/vernier_det/final.pt vernier_det
```

The folder of the new file is then a run folder for `vernier.validate`, and the file is a valid `init_weights`.

## Forecast a region

Searchlight runs a trained model over a region of any size, one forward pass per forecast hour. It downloads the
HRRR forecast itself and reads terrain and embedding from the data release:

```bash
pip install 'vernier[hrrr]'      # once: the GRIB decoder for the HRRR download
python -m vernier.searchlight /models/vernier-prob-hrrr-ops --region region.geojson \
    --init 2025-01-07T00 --valid 2025-01-07T15 --members 32 --out /scratch/forecast
```

[docs/searchlight.md](docs/searchlight.md) describes the inputs and outputs, ensembles of two checkpoints and
`--noise-key`, which keeps each member coherent across the lead times of a forecast.

## Tests

```bash
pytest
```
