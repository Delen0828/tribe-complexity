# Stimulus Brain Lab

Explore simulated whole-brain fMRI responses to images. The lab includes 12 MASSVIS charts and infographics with saved TRIBE v2 predictions at stimulus onset. Choose any of the 31 MASSVIS labels to group the responses, compare group means or differences from the dataset mean, and inspect the stimuli. Numeric counts such as the number of colors use up to three ranges with similar group sizes. Images with the same count stay together.

## Start the lab

From the repository root, use Python 3.11 to set up the lab. Browsing the bundled example does not require model weights.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[web]'
./scripts/start-visualizer-dev.sh
```

The lab opens at **http://127.0.0.1:8000/lab/**. Use `--no-open` for a headless machine. If a saved MASSVIS run is available at `run/tribe/outputs/massvis_all/`, the Lab also offers that collection and shows prediction coverage.

## Run inference on your images

Install the encoder with `python -m pip install '.[web,encode]'`. On CPU-only Linux hosts, first install the CPU versions of PyTorch and Torchvision.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install '.[web,encode]'
```

Select **Upload**, add 1–19 still PNG, JPEG, or WebP images, then enter each group name once. Check the groups that apply to each image and run inference. An image can belong to multiple groups. Images can be up to 5 MiB each, 40 MiB per batch, and 16 megapixels per image.

The launcher selects CUDA when available and falls back to CPU. You can also specify `--device cpu`, `--device cuda`, or `--cpu-threads N`. The first inference needs about 4.8 GB for model weights. CPU inference needs at least 8 GB of available RAM. Runs use the local `run/` directory, and the original uploads are removed after inference. Keep the results URL to reopen a run. Anyone with that URL can access the results and their thumbnails.

## Repository

`main` tracks the lab frontend and backend, the encoder, the bundled MASSVIS example, and the local launcher. The `dev` branch preserves the research archive, dataset processing tools, study materials, and previous tests. Model weights and generated responses stay local.

The [MASSVIS manifest](data/massvis/example/manifest.json) records each original filename, its source and prediction hashes, and its annotations. Package code uses the [MIT License](LICENSE). TRIBE v2 code and weights use CC BY-NC 4.0. Upstream terms apply to datasets, atlases, and model assets. [MASSVIS dataset](https://massvis.mit.edu/) · [TRIBE v2 source](https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7)
