"""Reader of the materialized data release (``vernier-training_v1.1.zarr``).

The release stores every sample Vernier-Det and Vernier-Prob were trained, validated and tested on: per sample, the
sampling trace and the raw reads of the per-sample dataset children (HRRR forecast fields, station observations), and
the static rasters (terrain, OlmoEarth embeddings) once on their native 100 m grid. Reading a record through the
loader's deterministic stages (:class:`vernier.data.fm_loader.FMSampleStream`: transforms, crop, lifts, normalization)
gives the model-ready sample.

* :mod:`.reader`  the dataset (:class:`~vernier.data.release.reader.MaterializedSampleDataset`) and the train / eval loaders
* :mod:`.store`   per-sample record access (:class:`~vernier.data.release.store.ReleaseSplit`)
* :mod:`.codec`   the lossless per-child encoding of the records
* :mod:`.manifest` and :mod:`.download`  the file manifest (sizes and sha256) and the download command
* :mod:`.verify`  compare samples with the hashes stored in the release
"""
