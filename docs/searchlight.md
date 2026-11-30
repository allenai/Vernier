# Searchlight: forecasts over a whole region

Vernier is trained on 14.4 km tiles. Searchlight runs a trained model over a region of any size in **one forward pass
per forecast hour**, without stitching tiles. Every token attends only to the tokens inside a field of view the size
of a training tile, and that window moves with the token. The network therefore sees what it saw in training, and
its output has no seams.

Searchlight works with Vernier-Det (one field) and Vernier-Prob (an ensemble).

**What has been tested.** The code is covered by tests on small synthetic stores, on CPU: a domain of the training
size gives the same result as the ordinary forward, the sparse attention mask equals a dense mask, and the member
noise follows `noise_key` as described below. This package has not yet been run on a GPU with the released weights
and real data. Scoring a forecast against station observations is not part of this package: the data release holds
observations only inside its training and test tiles.

## What you need

| Input | Argument | What it is |
|---|---|---|
| Checkpoint | first argument | A folder holding `final.pt` and `cfg.yaml`, such as a released `vernier-prob-hrrr-ops`, or a `.pt` file. |
| Region | `--region` | A GeoJSON polygon in longitude and latitude (EPSG:4326). |
| HRRR forecasts | `--hrrr` | A Zarr store of HRRR forecasts on the HRRR 3 km grid. |
| Terrain | `--terrain` | A Zarr store of the 100 m terrain. |
| Embedding | `--embedding` | A Zarr store of the 100 m OlmoEarth embedding. |

No path has a default. The stores must cover the region and a margin around it: the model reads a few HRRR cells
beyond the region, and the physics prior is solved on tiles at least 24 km wide. When a store is too small, the
reader stops with an error that names it.

The stores have the layout the model was trained on. The checkpoint's config (`cfg.yaml`, under `dataset.datasets`)
lists the variables each one must hold:

- **HRRR forecasts**: dimensions `init_time`, `lead_hour`, `y`, `x`. Variables `t2m`, `td`, `u10`, `v10`,
  `cloud_cover`, `skin_t`, `sp` and `soil_moisture`. The released models use earth-relative winds, and HRRR winds
  are relative to its grid: the store must carry the GRIB grid attributes (`grib_grid_attrs`, with
  `GRIB_uvRelativeToGrid: 1`). The winds are then rotated when read, or taken from the copies `u10_earth` and
  `v10_earth` when the store has them.
- **Terrain**: dimensions `y`, `x` on the 100 m grid, in the HRRR Lambert projection. Variables `elevation`, `slope`
  and `aspect_earth` (tagged `frame: earth`).
- **Embedding**: dimensions `year`, `band` (64), `y`, `x` on the same 100 m grid. Variable `embedding`.

The data release holds terrain and embedding only where its samples lie, and no HRRR fields outside its samples, so
it cannot serve a new region. Where full stores will be published is not decided yet.

## Run a forecast

```bash
python -m vernier.searchlight /models/vernier-prob-hrrr-ops \
    --region palisades.geojson \
    --hrrr /data/hrrr_forecast.zarr --terrain /data/terrain.zarr --embedding /data/oe64.zarr \
    --init 2025-01-07T12 --leads 1:24 --members 32 \
    --out /scratch/palisades
```

`--init` is the start of an HRRR forecast (UTC); repeat it for several forecasts. `--leads` are the forecast hours to
produce: a list (`6,12,18`) or an inclusive range (`1:24`, `0:48:3`). The output folder must not exist.

The model runs on the smallest square that holds the region, aligned to the model's 8-pixel patches. Pixels outside
the polygon are stored as missing.

### Output

`<out>/fields.zarr` holds, for every variable (`t2m`, `td`, `u10`, `v10`, `wind_speed`):

- `<variable>` with dimensions `init`, `lead`, `member`, `y`, `x`;
- `<variable>_mean` and `<variable>_std` over the members;
- the group `physics`: the wind of the physics prior, before the network's correction;
- with `--save-hrrr`, the group `hrrr`: the HRRR wind interpolated to the 100 m grid.

Temperatures are in kelvin and winds in m/s. `x` and `y` are in metres in the HRRR Lambert projection (attribute
`crs_wkt`). The store's attributes record the checkpoints, their SHA-256, the seed, `noise_key` and the physics
options. `metrics.json` lists the timing of each forecast hour. `--plots` also writes PNG maps and spectra.

The members of one forecast hour are held in host memory before they are written: 32 members on a 1000 × 1000 pixel
domain take about 1 GB, and the size grows with the area.

## Two checkpoints as one ensemble

Give several checkpoints to pool their members into one ensemble. The paper's operational forecast uses two
Vernier-Prob models, one with weather-conditioned noise and one with global noise, with 32 members each:

```bash
python -m vernier.searchlight /models/vernier-prob-hrrr-ops /models/<second Vernier-Prob checkpoint> \
    --members 64 ...
```

`--members` is the size of the whole ensemble. It is split evenly, or in proportion to weights given as
`CHECKPOINT:WEIGHT` (for example `a:3 b:1`). The first checkpoint generates members 0 to 31 and the second members 32
to 63. The checkpoints must predict the same variables on the same tile size. When they share the same physics
prior, it is solved once.

## Member noise across lead times: `noise_key`

Each member has two random parts: the noise fed to the model, and the member's dropout mask. `noise_key` says how
often they are drawn again:

| `noise_key` | One draw per | Use it for |
|---|---|---|
| `init` (default) | region and forecast initialisation | Forecasts over several lead times. Member *k* uses the same noise and the same dropout mask at every lead of that forecast, so it is one coherent scenario in time. |
| `frame` | initialisation and lead | Independent hourly snapshots. A member's number means nothing from one lead to the next. |
| `domain` | region | One fixed draw for every initialisation and lead. |

On the command line:

```bash
python -m vernier.searchlight ... --noise-key init
```

From Python, it is the option `noise_key` of `vernier.inference.searchlight_forecast.run_forecast`:

```python
opt = {"inits": ["2025-01-07T12"], "leads": "1:24", "members": 32, "noise_key": "init"}
```

Things to know:

- Use `init` whenever members are followed in time: time series at a point, accumulated or maximum values over a
  period, animations. With `frame`, member 3 at 14:00 and member 3 at 15:00 are unrelated draws.
- Scores of a single hour are the same under every key. Only the behaviour over time changes.
- Both the noise and the dropout mask follow the key. A model without member dropout at evaluation only has the
  noise. Vernier-Det has neither and gives one field.
- With two checkpoints as one ensemble, each checkpoint keeps its own member numbers, so members stay coherent
  across leads there too.
- `--seed` selects the ensemble. Under `init`, the same seed and initialisation give the same draw whatever the
  member batch size and the leads requested. Under `frame` the draw depends on the position of the hour in the
  list of requested initialisations and leads.
- The key does not depend on the shape of the region: two regions run with the same seed and initialisation use the
  same member noise.

In the Palisades case study of the paper (4 initialisations × 24 h, 16 + 16 members), run with the code the paper
used:

| Measure | `frame` | `init` | Real error (observation − ensemble mean) |
|---|---|---|---|
| Correlation of a member's anomaly after one hour | 0.07 | 0.84 | 0.76 to 0.79 |
| Hourly CRPS | 1.187 | 1.172 | |
| CRPS of the 24 h mean | 0.969 | 0.841 | |

## How it works

- **Field of view.** A token may attend to the keys within half a training tile of it, in every input: 18 × 18
  tokens of the 100 m inputs and 5 × 5 HRRR cells for a 144-pixel tile. At the edge of the domain the window shifts
  inward instead of shrinking. `--fov-px` enlarges it.
- **Attention.** The mask is block-sparse: tokens are ordered by position, so that blocks of tokens outside the
  window are skipped (`torch.nn.attention.flex_attention`).
- **Positions.** The rotary position embedding uses the true position of every token in the domain.
- **Physics prior.** The prior is solved on its own tiles, of the training size rounded up to whole HRRR cells
  (240 pixels), half a tile apart. Each pixel takes the solve whose centre is nearest (`--physics-blend interior`);
  nothing is averaged. `--physics-mode full` solves the whole domain at once and needs more memory.
- **Members.** A member is the physics prior plus the network's correction for that member's noise.

## Large domains

Memory grows with the area. The command prints the number of tokens and a rough estimate of the activation memory
before it starts.

| Option | Effect |
|---|---|
| `--member-batch` | Members per forward (default 4). Lower it first. |
| `--conv-chunk-px 2048` | Decode the output in spatial chunks. The result is the same. |
| `--attn-fp32 false` | Keep attention in bf16 where the checkpoint uses fp32. |
| `--domain-max-pixels` | Refuse a region larger than this instead of running out of memory. |

On a GPU the forward runs in bf16.
