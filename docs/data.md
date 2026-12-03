# The training data

`vernier-training_v1.1.zarr` holds every sample Vernier-Det and Vernier-Prob were trained, validated and tested on.
A model is trained, validated and tested from this one store; nothing else is read.

How the store was made, what was checked, and what release v1.1 removes for licensing reasons is described in
[vernier/data/release/README.md](../vernier/data/release/README.md).

## What it holds

One Zarr v2 store of 525 GB (489 GiB) in about 246,000 files, with two datasets:

| Dataset | Split | Samples | What it is |
|---|---|---|---|
| `spatio_temporal` | `train` | 11,200,000 | checkerboard train cells, 2017–2025. Vernier-Prob reads all of it, Vernier-Det the first 8,960,000 |
| | `val` | 50,000 | validation cells, 2017–2025: the set of the ablation table. Validation during training reads the first 5,000 |
| | `test` | 50,000 | test cells, January–September 2026: the main results table |
| `operational` | `train` | 11,200,000 | all cells of the HRRR domain, 2017–2025 |
| | `val` | 5,000 | 2024, in-sample: used only during training |
| | `test` | 50,000 | January–September 2026: the operational results table, HRRR domain |

```
vernier-training_v1.1.zarr/
  spatio_temporal/
    train/  val/  test/     one group per split; rows are samples in index order
  operational/              same structure
  static/                   terrain and the OlmoEarth embedding, only the chunks the samples touch
  meta/                     the coordinates of the HRRR forecast archive
  MANIFEST.tsv              size and sha256 of every file
```

Most of the size is the static rasters, which every split reads:

| Part | Size |
|---|---|
| `static/` (terrain and embedding) | 394 GB |
| `train` of one dataset | 65 GB |
| `val` or `test` of one dataset | under 0.5 GB |

Per sample the store keeps the sampling trace (station, time, forecast initialisation and lead) and the raw reads the
loader made for it: the HRRR forecast fields and the station observations. Reading a sample replays them through the
loader's transforms, so it gives exactly the tensors the paper's models saw. The station observations are NOAA MADIS
and NOAA ISD values; 36 wind values that were not NOAA's were removed on 2026-12-01 (see the README above).

Not in the store: roughness and land cover (no released model reads them), earlier HRRR frames (so the T = 3 ablation
row cannot be trained from it), the AlphaEarth embedding, and the Pacific Northwest test of the operational table.

## Download

```bash
python -m vernier.data.release.download /data/vernier-training_v1.1.zarr --url https://huggingface.co/datasets/allenai/vernier-training/resolve/main
```

`--group spatio_temporal` fetches one dataset, and `--group spatio_temporal --split test` one split of it, each with
the static rasters and the metadata it needs (so no download is smaller than 394 GB). The address can also be given as `$VERNIER_RELEASE_URL`. Every file is
checked against the manifest as it arrives. An interrupted download resumes: files already present with the right size
are kept. At the end the command reads 64 samples back through the loader.

The release is hosted at [allenai/vernier-training](https://huggingface.co/datasets/allenai/vernier-training); for another copy on Hugging Face the address is
`https://huggingface.co/datasets/<organisation>/<name>/resolve/main`.

Then point the code at the store:

```bash
export VERNIER_RELEASE=/data/vernier-training_v1.1.zarr
```

## Check a copy

```bash
python -m vernier.data.release.manifest check $VERNIER_RELEASE                      # every file: size and sha256
python -m vernier.data.release.verify $VERNIER_RELEASE --group spatio_temporal --split train --n 64
```

`manifest check` takes the same `--group` and `--split` as the download, and `--sizes-only` skips the hashes.
`verify` reads samples through the loader, which shows that this code can use the copy. The store ships no per-sample
hashes, so the manifest check is what proves the files are intact.

## Read it as a dataset

```python
from vernier.data.release.reader import open_dataset

train = open_dataset("/data/vernier-training_v1.1.zarr", "train", group="spatio_temporal")
sample = train[0]   # the model-ready tensors of sample 0
```

- **Read in order.** Rows are stored by sample index and decoded about 1,000 at a time, so a sequential pass is fast and
  random access is slow. The training loader reads consecutive runs.
- **Dropped draws.** A validation or test draw that was rejected when the release was built reads as `None`.
- **Configs.** `open_dataset` builds the loader from a config of this repository (`vernier_det` by default); pass
  `config=` and `overrides=` for another.

## For whoever hosts the store

```bash
python -m vernier.data.release.manifest build /path/to/vernier-training_v1.1.zarr MANIFEST.tsv --workers 64
```

Publish the result as `MANIFEST.tsv` at the root of the hosted store. Any server that serves the files over HTTPS
under one address works.

Most of the store's 246,000 files are in ten folders of `static/`. For a host that limits the number of files per
repository or per folder, such as Hugging Face, pack those folders first and upload the packed folder instead:

```bash
python -m vernier.data.release.pack build /path/to/vernier-training_v1.1.zarr /staging/vernier-training_v1.1.zarr --workers 32
python -m vernier.data.release.pack check /staging/vernier-training_v1.1.zarr
```

- **What it writes.** Every folder with 5,000 files or more becomes a few tar files of at most 8 GB
  (`<folder>.pack/00000.tar`, ...). The other files are copied. `MANIFEST.tsv` is unchanged and `PACKS.tsv` lists the
  tar files. The packed folder has about 21,000 files.
- **What a user sees.** Nothing changes: the download command reads `PACKS.tsv`, unpacks each tar file as it arrives
  and checks every file against the manifest, so the downloaded store is file for file the original one.
- **Space.** The packed folder needs as much free space as the store.
