# Models

| File | What it holds | Used by |
|---|---|---|
| `ms_encoder.py` | `MSEncoder`, the multi-stream encoder: a transformer that attends jointly over all input streams | Vernier-Det, and the base of Vernier-Prob |
| `covariate_decoder.py` | `CovariateDecoder`, the surface-anchored decoder that turns the encoder's tokens into a 100 m correction | Vernier-Det and Vernier-Prob |
| `fgn.py` | `FGNMSEncoder`, `MSEncoder` with a noise draw per ensemble member, injected through AdaLN | Vernier-Prob |
| `member_dropout.py` | Feed-forward dropout with masks that can be shared or drawn per member | Vernier-Prob, the MC-dropout ablation |
| `embed.py` | Conditioning embedders (time of day, lead hour, solar insolation, ...) and the rotary position helpers | `MSEncoder` |
| `conv_decoder.py` | `ConvTokenDecoder`, a convolutional decoder with a learned fine-scale path | the U-Net decoder ablation |
| `unet.py` | `SongUNet`, and `SongUNetFM`, which gives it the `MSEncoder` interface | the U-Net and CorrDiff baselines |
| `checkpoint_ensemble.py` | Runs two or more checkpoints as one ensemble, members split evenly between them | scoring Vernier-Prob (32 + 32 members) |
| not in this repository | ConvCNP | the ConvCNP baseline (see [Baselines](#baselines)) |

## Vernier

![Vernier model architecture](../../docs/figures/vernier_architecture.png)

Vernier is a multi-stream encoder followed by a surface-anchored decoder:

- **Encoder (`MSEncoder`).** Each input enters as its own token stream at its own resolution: the physics prior
  (`xt`), the HRRR forecast (`hrrr`), auxiliary HRRR fields (`hrrr_cond`), terrain and the Earth embedding (`aef`).
  The 100 m inputs are cut into patches; each HRRR cell is one token. Every block runs one joint attention over all
  streams, with rotary positions on the ground and AdaLN conditioning on time of day, lead hour and solar insolation.
- **Decoder (`CovariateDecoder`).** Linear heads on the prior stream's output tokens predict coefficient maps, which
  are upsampled to 100 m. Small per-pixel networks turn the 100 m inputs (terrain, embedding, prior) into features. The
  correction at each pixel is the coefficients times the features, plus a smooth term, so fine-scale detail can only
  come from the surface inputs and the prior. Its heads start at zero, so an untrained model returns the prior.

The decoder is not a separate model: `MSEncoder` builds it from the `conv_decoder` section of the config
(`configs/vernier_det.yaml`):

```yaml
model:
  _target_: vernier.models.ms_encoder.MSEncoder
  conv_decoder:
    head: covariate                    # CovariateDecoder (conv: ConvTokenDecoder)
    skip_inputs: [terrain, aef, xt]    # the 100 m fields the decoder reads per pixel; xt is the prior
    k: 8                               # features per static input
```

Building it and running one forward pass in its three stages (what `model(xt, t, metadata, **inputs)` does):

```python
from hydra.utils import instantiate
from vernier.train import load_cfg

cfg = load_cfg([], "vernier_det")
model = instantiate(cfg.model)                    # MSEncoder with a CovariateDecoder

state = model.encode_tokens(prior, t, metadata,   # one token stream per input
                            hrrr=hrrr, hrrr_cond=hrrr_aux, terrain=terrain, aef=embedding)
tokens = model.run_backbone(state)                # joint attention over all streams
delta = model.decode_tokens(tokens, state)        # CovariateDecoder: correction to the prior, (B, 4, T, 144, 144)
```

Vernier-Prob uses `FGNMSEncoder` in place of `MSEncoder` (`configs/vernier_prob_weather.yaml`,
`configs/vernier_prob_global.yaml`): the same encoder and decoder, plus a noise draw per member and member dropout.
All members share the decoder's features and differ only in its coefficients.

## Baselines

### U-Net

`SongUNet` in `unet.py`: a convolutional U-Net with the same inputs, physics prior, targets and loss as Vernier-Det.
It reads HRRR interpolated to 100 m as one more input channel instead of as HRRR tokens, and trains for twice the
steps. `SongUNetFM` wraps it in the `MSEncoder` interface, so the trainer and the validator use it unchanged.

- `configs/baselines/unet.yaml`: the U-Net row of the paper's tables.
- `configs/baselines/unet_hrrr_only.yaml`: the "HRRR stn. corr." row, the same U-Net with HRRR as its only input
  (no terrain, no embedding, no prior).

### CorrDiff

The same `SongUNetFM`, trained by flow matching around the physics prior: the prior is the mean, and the U-Net
generates the residual to the observations from noise. Ensemble members are sampled with Euler steps (50 by default).
It uses the same inputs and prior as Vernier-Det, without the spectral loss. Config: `configs/baselines/corrdiff.yaml`.

### ConvCNP

The ConvCNP baseline is not part of this repository. The one in the paper is a port of the ConvCNP station downscaler of
[Sousa et al. (2026)](https://github.com/pedro15sousa/tessera-downscaling), which follows the architecture of
[Vaughan et al. (2022)](https://github.com/annavaughan/convCNPClimate). Our version adds a joint Gaussian head for the
two wind components, a 100 m surface descriptor (terrain and the Earth embedding) at each station, and HRRR forecasts
as its context.

It cannot be trained from the released dataset. A ConvCNP reads the whole gridded forecast of the domain at once and
is trained against every station in the domain at that hour, while the dataset stores 14.4 km crops around sampled
stations. Training it needs the full-domain HRRR forecasts and the station observations, which are not part of the
release. Adding its code is tracked as a post-release item.
