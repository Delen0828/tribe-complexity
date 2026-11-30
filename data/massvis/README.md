# MASSVIS

`example/` contains thumbnails and stimulus-onset fsaverage5 predictions for
12 real MASSVIS images. The four source categories each contribute images
with human complexity ratings near 20, 50, and 80. The manifest records
original file names, rating values, source hashes, and the input prediction
archive hashes. The NPZ stores one 20,484-vertex response per row in manifest
order. [MASSVIS dataset](https://massvis.mit.edu/)

The source PNGs for the full analysis are distributed in six archives.
Extract them into the repository's `data/` directory, so the six folders are
`data/government`, `data/news`, `data/science`, and `data/vis1` through
`data/vis3`. Local copies of the archives can be kept in `data/massvis/archives/`.
See the [annotations](annotations/README.md) for provenance and the
[research scripts](../../src/tribe/README.md) for the complete environment
setup. From the repository root:

```sh
python data/massvis/annotations/build.py
python src/tribe/dataset.py --scope all --predict --device cuda
python scripts/build-massvis-example.py
```

The full archive may include a truncated image (ID 4259). See the
[recovery procedure](annotations/stats/README.md#parcel-control-and-matched-baselines).

`references/` contains the study publications. `stimuli/` and `history/`
contain inputs and historical responses for the original two-image comparisons.
