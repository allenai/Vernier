# Ablation and baseline configs

One config per row of the paper's ablation table, in `configs/ablations/`, and one per trained baseline, in
`configs/baselines/`. Each file extends its reference config and lists only the settings it changes, so the file
is the definition of the row:

```bash
torchrun --standalone --nproc_per_node=8 -m vernier.train ablations/det_no_prior run_name=det_no_prior
```

Every ablation row is trained and scored like its reference (validation stations, 50k samples).

## Baselines

Rows of the main results table that are trained or scored with this code.

| Table row | Config | Notes |
|---|---|---|
| HRRR interp. | none | every validation logs it as `val_hrrr/...` |
| HRRR stn. corr. | `baselines/unet_hrrr_only` | the U-Net with HRRR as its only input |
| Physics prior | none | score a `vernier_det` run with `val.score_prior=full` |
| U-Net | `baselines/unet` | |
| CorrDiff | `baselines/corrdiff` | flow matching around the physics prior; members are sampled with 50 Euler steps |
| ConvCNP | not available yet | its code will be added; the data needed to train it is not part of the data release |

## Deterministic rows

Reference: `vernier_det`. The ± of the reference row is the spread over `seed=42`, `43` and `44`.

| Table row | Config | Notes |
|---|---|---|
| No prior | `ablations/det_no_prior` | |
| No embedding | `ablations/det_no_embedding` | |
| No terrain | `ablations/det_no_terrain` | |
| Linear (decoder) | `ablations/det_linear_decoder` | |
| U-Net (decoder) | `ablations/det_unet_decoder` | |
| No spectral loss | `ablations/det_no_spectral` | also the Vernier-Det row of the main results table |
| No embedding dropout | `ablations/det_no_embedding_dropout` | |
| Plain L2 | `ablations/det_plain_l2` | |
| AlphaEarth | not supported | the AlphaEarth embedding is not in the data release |
| Separate thermo / wind | `ablations/det_thermo_only` and `ablations/det_wind_only` | two models: the first gives the T and Td columns, the second the wind columns |
| T = 3 | `ablations/det_t3` | **not supported for now: it cannot be trained or scored from the data release**, which stores one HRRR frame per sample; the config builds the model and loads the paper run's checkpoint. Scored, like its reference, with `val.min_scored_lead=3` |

## Probabilistic rows

Reference: `vernier_prob_weather` (Forecast\* in the table). Each run starts from a deterministic checkpoint,
`init_weights=<run>/final.pt`: the `vernier_det` run, unless the row says otherwise.

| Table row | Config | Notes |
|---|---|---|
| Global\* | `vernier_prob_global` | |
| MC dropout only | `ablations/prob_dropout_only` | |
| Noise modulation only | `ablations/prob_noise_only` | |
| No speed CRPS | `ablations/prob_no_speed_crps` | |
| No spectral loss | `ablations/prob_no_spectral` | start from the `ablations/det_no_spectral` run. The config sets 280 samples per GPU, as the paper's run on 4 larger GPUs; that does not fit in 80 GB. On 8 GPUs of 80 GB add `batch_size=140`: the same global batch |
| Random init (2x steps) | `ablations/prob_random_init` | no `init_weights` |
| Diff. seeds | `vernier_prob_weather` with `seed=42` and `seed=43` | scored as one ensemble, see below |
| Diff. models | `vernier_prob_weather` and `vernier_prob_global` | scored as one ensemble: this is Vernier-Prob |

Two checkpoints are scored as one ensemble, half of the members from each, with

```bash
python -m vernier.validate runs/<run A> val.rescore=final.pt "val.rescore_ensemble=[final.pt,runs/<run B>/final.pt]"
```

## What was checked

For each config (all but the two rows without one), against the run behind the table row:

- every setting the config shares with the run's saved config has the same value, apart from the data paths and the
  evaluation defaults that also differ for the reference config;
- the run's final checkpoint loads into the model the config builds, with no missing or unexpected weights;
- three training steps and a validation pass run from the data release on CPU, and the run's final checkpoint is
  scored on release samples (all but `det_t3`, see above).

The runs themselves have not been repeated from the release.

The two-variable models read two of the four stored variables of each sample. The release holds the samples drawn
for the four-variable models; the paper's two-variable runs drew theirs with the same sampler settings.
