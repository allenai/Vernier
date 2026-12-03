# Vernier training data, release v1.1

`vernier-training_v1.1.zarr` holds the samples on which Vernier-Det and Vernier-Prob were trained, validated and tested
for both results tables of the paper. It is one Zarr v2 store, about 525 GB, with consolidated metadata. It is
self-contained: the unchanged data loader rebuilds every model-ready sample from the store alone, without the sampler,
the station catalog, or the HRRR, station and surface archives.

Release v1.1 is v1 with the observations of seven non-permissively licensed station networks removed, without the HRRR
analysis, and without per-sample hashes. [Station networks removed](#v11-station-networks-removed-for-licensing) describes the change and
[Station-hours removed](#station-hours-removed) lists its cost per split. Its station observations are NOAA MADIS and NOAA
ISD values; [Station sources](#station-sources-noaa-madis-and-noaa-isd) describes the check against NOAA's archive and
the 36 wind values it removed.

## Contents

| Dataset | Split | Samples | Definition |
|---|---|---:|---|
| `spatio_temporal` (paper Table 1) | `train` | 11,200,000 | The training stream of Vernier-Prob: 10,000 steps of 1,120 draws, seed 42, training cells, 2017–2025. Vernier-Det (4,000 steps of 2,240) trained on the first 8,960,000. |
| | `val` | 50,000 | The fixed validation draws of the ablation table (seed 1234), validation cells, 2017–2025. The first 5,000 are the validation set monitored during training. |
| | `test` | 50,000 | The spatio-temporal holdout of Table 1: test cells, January–September 2026. |
| `operational` (paper Table 2) | `train` | 11,200,000 | The same stream over all stations in the HRRR domain, 2017–2025. |
| | `val` | 5,000 | The monitoring set used during training (2024, overlaps training). |
| | `test` | 50,000 | The HRRR-domain test of Table 2: the fixed 2026 tiles, January–September 2026. |

Each record holds:

* **The sampler's trace:** anchor station, valid time, HRRR initialization and lead, and the fetch box.
* **The raw reads of the per-sample inputs:**
  * the HRRR forecast fields;
  * the station observations of the 28.8 × 28.8 km fetch window on the 100 m grid: four variables (10 m u and v, 2 m
    temperature and dew point), a validity mask per variable, and each station's index and pixel.

Tensors are stored losslessly; sparse ones are stored as their non-fill values and indices.

The static surface layers (terrain and the 64-dimensional OlmoEarth embeddings) are stored once under `static/` and
shared by both datasets. They are byte-identical copies of the source chunks that some sample's fetch box touches.

Besides the samples, the store holds a coordinate-only copy of the HRRR forecast archive, which the loader opens for
metadata (`meta/`). The run configurations, the normalization statistics, the split regions and the grid definition
are part of this repository (`configs/` and `vernier/data/`), not of the store.

## How the data were prepared for release

1. **Materialization.** We ran the training sampler and data loader index by index on CPU and recorded each sample's
   trace and raw reads. Draw *i* depends only on the seed and *i*, so the stored splits are exactly the draws the
   published models saw, independent of the GPU count.
2. **Verification.** Each record carried a hash of the model-ready sample produced by the original pipeline.
   * Replaying all 22,555,000 records from the store through the unchanged loader reproduced every hash, with 0
     mismatches.
   * An audit of file accesses confirmed that a replay reads nothing outside the store.
   * The replayed test splits reproduce the published station-hour counts: 222,388 (Table 1) and 264,960 (Table 2).
3. **Unused layers removed.** Two static layers of the original pipeline are not shipped.
   * Aerodynamic roughness enters the physics prior only through an exponent that is zero in the released models, so
     the prior is identical without it.
   * NLCD land cover was used only for the land-cover groups of the stratified evaluation, which therefore cannot be
     computed from the store.

   All records were verified again after the removal. v1.1 also drops the HRRR analysis (step 8).
4. **Self-contained store.** The HRRR coordinate stub is embedded, and the configurations, statistics, regions and
   grid definition ship with the code, so a copy of the store is all a user needs besides the code.
5. **Retraining check.** We retrained the models of both tables from the store alone, with the original
   configurations, seeds and step counts. Each Vernier-Prob arm started from the Vernier-Det retrained on the store, and
   the two arms again form a 32 + 32-member ensemble. Results are in [Retraining from the store](#retraining-from-the-store).
6. **Licensing (v1.1).** The observations of seven station networks whose licenses do not permit redistribution were
   removed ([below](#v11-station-networks-removed-for-licensing)).
7. **Per-sample hashes removed (v1.1).** The per-sample hash arrays (`hash`, `hash_v0`) were needed only for step 2,
   and they no longer match the edited records. They are not shipped, and neither is any attribute describing them.
8. **HRRR analysis removed (v1.1).** The evaluation splits of v1 also held the co-located HRRR analysis (`an_ref`,
   about 500 MB). It fed only the validator's analysis baseline metrics; no model reads it, and no table of the paper
   uses those metrics. v1.1 does not store it, nor its coordinate stub. The HRRR-analysis normalization statistics the
   models use are part of this repository's statistics files and are unchanged.

9. **Check against NOAA (v1.1, 2026-12-01).** Every value of the ISD stations was compared with NOAA's public ISD
   archive, and the 36 wind values that were not NOAA's were removed
   ([below](#station-sources-noaa-madis-and-noaa-isd)).

Each split's attribute `not_stored` lists the loader inputs that the store leaves out (`roughness`, `nlcd`, `an_ref`).
The reader builds samples without them and turns off the evaluation features that would need them.

## Retraining from the store

These are the same 50k test draws as the paper. Vernier-Det rows give MAE and R_pair. Vernier-Prob rows give fCRPS,
the spread–skill ratio (SSR) and member R_pair of the 64-member ensemble. ws is wind speed (m/s), dir is wind direction
(degrees), T and Td are temperature and dew point (°C).

| Model | Trained on | ws | dir | T | Td | SSR ws / T / Td | R_pair ws / T / Td |
|---|---|---:|---:|---:|---:|---|---|
| **Spatio-temporal holdout (Table 1)** | | | | | | | |
| Vernier-Det | original pipeline | 0.826 | 33.45 | 1.284 | 1.567 | | 0.496 / 0.530 / 0.428 |
| | released store, v1 | 0.825 | 33.54 | 1.283 | 1.568 | | 0.504 / 0.530 / 0.423 |
| | released store, v1.1 | 0.824 | 33.56 | 1.281 | 1.564 | | 0.512 / 0.527 / 0.425 |
| Vernier-Det + spectral loss | original pipeline | 0.846 | 33.32 | 1.277 | 1.562 | | 0.467 / 0.535 / 0.434 |
| | released store, v1 | 0.843 | 33.76 | 1.277 | 1.560 | | 0.480 / 0.545 / 0.432 |
| Vernier-Prob | original pipeline | 0.562 | 23.97 | 0.906 | 1.116 | 0.894 / 0.945 / 0.920 | 0.408 / 0.454 / 0.355 |
| | released store, v1 | 0.562 | 23.99 | 0.906 | 1.110 | 0.879 / 0.937 / 0.931 | 0.415 / 0.464 / 0.369 |
| | released store, v1.1 | 0.561 | 23.97 | 0.906 | 1.114 | 0.902 / 0.948 / 0.923 | 0.419 / 0.463 / 0.357 |
| **HRRR domain, 2026 (Table 2)** | | | | | | | |
| Vernier-Det | original pipeline | 0.732 | – | 1.189 | 1.524 | | 0.623 / 0.666 / 0.443 |
| | released store, v1 | 0.732 | – | 1.187 | 1.525 | | 0.623 / 0.665 / 0.443 |
| | released store, v1.1 | 0.734 | – | 1.186 | 1.523 | | 0.622 / 0.666 / 0.445 |
| Vernier-Prob | original pipeline | 0.465 | 20.23 | 0.832 | 1.076 | 0.986 / 0.976 / 0.933 | 0.605 / 0.626 / 0.411 |
| | released store, v1 | 0.466 | 20.29 | 0.833 | 1.074 | 0.985 / 0.980 / 0.937 | 0.604 / 0.630 / 0.408 |
| | released store, v1.1 | 0.465 | 20.23 | 0.832 | 1.073 | 0.993 / 0.981 / 0.926 | 0.605 / 0.632 / 0.416 |

* MAE and fCRPS agree to within 0.6%, except the direction MAE of Vernier-Det with the spectral loss, which is 1.3%
  higher.
* SSR and R_pair agree to within 0.016.
* Table 2 reports no direction error for Vernier-Det.
* The v1 rows were trained before the network removal. The v1.1 rows were trained on v1.1 with this repository's
  code, as the paper's runs were (Vernier-Det, then each Vernier-Prob arm started from it), and scored on the v1.1
  test splits. Vernier-Det with the spectral loss was not retrained on v1.1.
* The v1.1 rows were trained before the 36 wind values were removed on 2026-12-01. The test splits hold none of them.

## v1.1: station networks removed for licensing

| Network | MADIS category | Stations |
|---|---:|---:|
| NDAWN | 4 | 128 |
| WT-Meso | 4 | 123 |
| CAIC | 4 | 71 |
| WSAgMet | 4 | 38 |
| SDSMeso | 4 | 29 |
| PSU-PATC | 4 | 16 |
| CO_E-470 | 2 | 9 |
| **Total** | | **414** |

Of the 414 stations, 195 appear in at least one stored sample: WT-Meso 123, WSAgMet 31, NDAWN 25, PSU-PATC 10 and
CO_E-470 6. No CAIC or SDSMeso station appears in any sample.

The stations were identified by the provider field of the merged MADIS station catalog. Every record that lists one of
them was edited as follows:

* the pixel holding the station is cleared in all four variables and in the validity masks;
* the station is removed from the record's station list and pixel list;
* the record's station count is reduced.

All other records are unchanged, byte for byte. Everything else in the store is identical to v1: HRRR inputs, static
layers, traces and configurations.

Stations that share a pixel are averaged into that pixel, so clearing a pixel would also remove any permitted station in
it. This never happened: no removed station shared a pixel with a permitted one.

Training draws anchored on one of these stations are kept, without that station's observations: 30,962 spatio-temporal
and 36,755 operational training draws (0.3% each), 252 spatio-temporal validation draws and 11 operational test draws.
Their trace still records the anchor's identifier and location.

## Station-hours removed

A station-hour is one station pixel with at least one valid variable in one sample. This is the count the paper reports
for its test sets. For the evaluation splits it is counted in the centred 14.4 × 14.4 km crop that is scored. Training
crops are drawn at random, so training splits are counted in the full 28.8 × 28.8 km fetch window that is stored.
Station-hours that recur in overlapping samples are counted once per sample.

| Dataset | Split | Samples changed | Station-hours, v1 | Removed | Share |
|---|---|---:|---:|---:|---:|
| `spatio_temporal` | `train` (window) | 174,834 | 129,896,591 | 61,806 | 0.05% |
| | `val` (scored crop) | 1,494 | 225,844 | 477 | 0.21% |
| | `test` (scored crop) | 0 | 222,388 | 0 | 0 |
| `operational` | `train` (window) | 204,246 | 136,930,324 | 94,796 | 0.07% |
| | `val` (scored crop) | 14 | 25,468 | 5 | 0.02% |
| | `test` (scored crop) | 141 | 264,960 | 75 | 0.03% |

In the full fetch windows of the evaluation splits, v1.1 removes:

* spatio-temporal val: 1,112 of 551,733 station-hours;
* operational val: 20 of 71,354;
* operational test: 265 of 758,382.

Per network: station-hours removed (stations with at least one removed station-hour). Training splits are counted in
the fetch window and evaluation splits in the scored crop, as above.

| Network | `spatio_temporal/train` | `spatio_temporal/val` | `operational/train` | `operational/val` | `operational/test` |
|---|---:|---:|---:|---:|---:|
| WT-Meso | 46,726 (84) | 269 (19) | 53,920 (123) | 0 | 0 |
| CO_E-470 | 14,940 (3) | 208 (3) | 40,696 (6) | 5 (3) | 75 (6) |
| WSAgMet | 68 (21) | 0 | 94 (23) | 0 | 0 |
| NDAWN | 43 (19) | 0 | 53 (25) | 0 | 0 |
| PSU-PATC | 29 (8) | 0 | 33 (10) | 0 | 0 |
| CAIC, SDSMeso | 0 | 0 | 0 | 0 | 0 |
| **Total** | **61,806** | **477** | **94,796** | **5** | **75** |

The same observation can appear in several overlapping samples. Counted once per station and hour, the store held
120,602 distinct station-hours of these networks: WT-Meso 74,219, CO_E-470 46,315, WSAgMet 32, NDAWN 25 and PSU-PATC 11.

**Effect on the paper's evaluation:**

* The spatio-temporal test split (Table 1) contains none of these stations and is unchanged.
* Two other splits lose a small share of their station-hours: the spatio-temporal validation split (the ablation table)
  loses 0.21%, and the operational test split (Table 2) loses 0.03%.
* Scores computed on v1.1 can therefore differ slightly from the published ones, which used all stations.

### The paper's models scored on v1.1

The paper's checkpoints, scored by this code on the v1.1 test splits: the same 50,000 draws and the same columns as in
[Retraining from the store](#retraining-from-the-store).

| Model | Scored on | ws | dir | T | Td | SSR ws / T / Td | R_pair ws / T / Td |
|---|---|---:|---:|---:|---:|---|---|
| **Spatio-temporal holdout (Table 1)** | | | | | | | |
| Vernier-Det | paper | 0.826 | 33.45 | 1.284 | 1.567 | | 0.496 / 0.530 / 0.428 |
| | v1.1 | 0.826 | 33.45 | 1.284 | 1.567 | | 0.496 / 0.530 / 0.428 |
| Vernier-Det + spectral loss | paper | 0.846 | 33.32 | 1.277 | 1.562 | | 0.467 / 0.535 / 0.434 |
| | v1.1 | 0.846 | 33.32 | 1.277 | 1.562 | | 0.467 / 0.535 / 0.434 |
| Vernier-Prob | paper | 0.562 | 23.97 | 0.906 | 1.116 | 0.894 / 0.945 / 0.920 | 0.408 / 0.454 / 0.355 |
| | v1.1 | 0.562 | 23.97 | 0.906 | 1.116 | 0.894 / 0.945 / 0.920 | 0.408 / 0.454 / 0.354 |
| **HRRR domain, 2026 (Table 2)** | | | | | | | |
| Vernier-Det | paper | 0.732 | – | 1.189 | 1.524 | | 0.623 / 0.666 / 0.443 |
| | v1.1 | 0.732 | – | 1.189 | 1.524 | | 0.622 / 0.666 / 0.443 |
| Vernier-Prob | paper | 0.465 | 20.23 | 0.832 | 1.076 | 0.986 / 0.976 / 0.933 | 0.605 / 0.626 / 0.411 |
| | v1.1 | 0.465 | 20.22 | 0.832 | 1.076 | 0.986 / 0.976 / 0.933 | 0.604 / 0.626 / 0.412 |

* Table 1 is reproduced exactly. The one differing digit is rounding: the Td member R_pair is 0.3545 in both.
* Table 2 moves by at most 0.001 (0.01° in direction), from the 75 station-hours that v1.1 removes from its test
  split.
* Vernier-Det's biases and the ensemble-mean MAE agree in the same way: all are equal to the printed precision, except
  the ensemble-mean T MAE of Table 2 (1.175 against 1.176).
* The rows above were scored on 8 H100 GPUs. Scored again on 8 A100 GPUs, the paper's checkpoints and the models
  retrained on v1.1 give every number of both tables to the printed precision: the values differ by less than 0.01%.
* [docs/running.md](../../../docs/running.md#the-papers-tables) gives the commands.

## Station sources: NOAA MADIS and NOAA ISD

The station observations come from two NOAA sources: MADIS (METAR, mesonet, Climate Reference Network and maritime
stations) and the Integrated Surface Database (ISD). The ISD stations were read through HadISD v3.4.3.2025f, which
keeps one ISD report per hour and drops the values that fail its quality control. 114 ISD stations appear in the store,
with 0.1% of its station cells, all in the training and validation splits.

We compared every value of these stations in the store with NOAA's public ISD archive (`noaa-global-hourly-pds`). A
value matches when an ISD report within 30 minutes of the hour carries the identical value: 0.1 °C for temperature and
dew point, and 0.1 m/s and 1° for wind (a calm report matches whatever its direction code).

| Variable | Values in the store | Identical to the NOAA ISD record | Not NOAA's |
|---|---:|---:|---:|
| Temperature | 211,349 | 211,349 | 0 |
| Dew point | 200,729 | 200,729 | 0 |
| Wind (u and v) | 205,918 | 205,882 | 36 |

* **The 36 were HadISD values.** HadISD held a wind of 0 m/s where the NOAA report has no wind speed. They were in
  five stations in northern Mexico (`761220-99999` 28, `762250-99999` 4, `763820-99999` 2, `763930-99999` 1 and
  `764050-99999` 1), in the two training splits: 17 spatio-temporal and 19 operational.
* **They were removed on 2026-12-01.** The u and v of those 36 station cells are no longer valid. Their temperature
  and dew point match NOAA and are kept, so no station-hour count changes.
* **What remains is NOAA's.** After the removal every value of the ISD stations is identical to the NOAA ISD record.
  The station data are therefore NOAA-compliant in this sense: each value is a NOAA MADIS or NOAA ISD observation, and
  no HadISD data remain in the store.

## Changes from v1

* The observations of the seven networks above are removed from the `stations` group of every split. Only the
  `stations_x`, `stations_mask`, `stations_sid`, `stations_yx` and `meta/n_stations` leaves change.
* The `hash` and `hash_v0` arrays are removed from every split, together with the `hash_rule` attributes.
* The HRRR analysis is removed: the `an_ref` groups of the validation and test splits, their codec templates, and
  `meta/hrrr_analysis.zarr`.
* Each split's attributes list what the store leaves out (`not_stored`).
* The attributes record the change (`v1_1`, `masked_networks` and `masked_counts`).
* 36 wind values that were HadISD's and not NOAA's are removed (data revision of 2026-12-01,
  [above](#station-sources-noaa-madis-and-noaa-isd)). Their validity flags are set to false in the `stations_mask`
  leaf of the two training splits (33 chunk files), and the splits' attribute `removed_values` records it. The values
  themselves were zeros, which the store does not hold.
* Build records are removed (metadata revision of 2026-11-30): the embedded copies of the run configurations,
  statistics and regions, the build reports, and the `provenance.json` files. The attributes no longer name files or
  code of the machines the release was built on. No array changed, and nothing the loader reads was removed.

## Using the store

Downloading, checking and reading the store with this code is described in [docs/data.md](../../../docs/data.md).
