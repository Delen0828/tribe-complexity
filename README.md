# Stimulus Brain Lab

Explore simulated whole-brain fMRI responses to images with TRIBE v2. The lab includes 12 MASSVIS charts and infographics with saved predictions. Group them by human complexity rating or source category, switch cortical views, and inspect the images behind each group mean. The lab also displays differences from the dataset mean on a shared scale in model units. These are model predictions of an average subject at stimulus onset.

## Start the lab

Use Python 3.11 from the repository root. The example uses saved predictions and can run without model weights.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[web]'
./scripts/start-visualizer-dev.sh
```

Open **http://127.0.0.1:8000/lab/**. The original study explorers are available from **Research archive**.

To enable upload inference, also install the pinned encoder dependencies. For a CPU-only install on Linux, install the CPU wheels before adding the encoder extra.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install '.[web,encode]'
./scripts/start-visualizer-dev.sh --device auto
```

Choose **Upload**, select 1–19 still PNG, JPEG, or WebP images, and optionally name the dataset and assign an image group to each file. Images can be up to 5 MiB each, 40 MiB per batch, and 16 megapixels per image. The lab can display each group or each image individually. It runs one inference job at a time. Keep the results URL to reopen a run. This URL grants access to the results and their thumbnails to anyone who has it.

The first inference needs about 4.8 GB for the pretrained checkpoints. CPU inference needs at least 8 GB of available RAM and may take several minutes per image. The launcher defaults to CUDA when available, with CPU as the fallback. Use `--device cpu` to force CPU, `--device cuda` with a matching CUDA PyTorch build, or `--cpu-threads N` to tune CPU inference. Downloaded weights and job results are stored under `run/`. The originals sent through the lab are removed after inference finishes.

## MASSVIS and repository layout

| Path | Contents |
| --- | --- |
| `web/` | Lab, HTTP API, rendering, and the study explorers |
| `src/stimulus_brain/` | Installable simulation and decoding package |
| `src/tribe/` | Research scripts for simulating and analyzing reference studies |
| `data/massvis/` | Bundled lab example, annotations, stimuli, references, and historical output |
| `data/studies/` | Study manifests and the Ashcraft study |
| `scripts/` | Lab launchers and the example dataset builder |
| `run/` | Local model cache, batch outputs, and uploaded dataset results |

The bundled MASSVIS example uses three images from each source category, with ratings near 20, 50, and 80. The example manifest records source and prediction hashes. When a larger MASSVIS run exists under `run/tribe/outputs/massvis_all/`, the lab also offers the full dataset and reports how many simulations are available. For instructions to run the full collection or regenerate the bundled example, see the [MASSVIS data notes](data/massvis/README.md).

## Run simulation and decoding from the CLI

The CLI simulation takes a CSV with `stimulus_id`, `modality`, and `media_path` columns. Use `image` for the modality and image paths relative to the CSV. It presents each image in a separate three-second static clip and saves a validated fMRI response bundle. Each response stores three samples (0, 1, and 2 seconds) across 20,484 fsaverage5 vertices, in left-then-right hemisphere order.

```sh
stimulus-brain simulate study/stimuli.csv --output-dir run/study/fmri --device auto
python -m pip install '.[decode]'
stimulus-brain decode run/study/fmri --output-dir run/study/terms --top-k 10
```

The decoder uses the first response sample to rank terms from the pretrained Gradec Neurosynth GC-LDA model. The [Python API](src/stimulus_brain/__init__.py) exposes the same two stages.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m unittest discover -s src/tribe -v
python -m unittest discover -s data/massvis/annotations -v
```

The research tests use local study inputs and optional dependencies. With the lab running, an installed Playwright test runner and Chromium can exercise grouped MASSVIS maps, the upload limit, and real inference on bundled MASSVIS images.

```sh
node tests/test_lab.cjs http://127.0.0.1:8000/
```

Package code is available under the [MIT License](LICENSE). TRIBE v2 and its model weights are available under CC BY-NC 4.0. Upstream terms apply to the datasets, atlases, and model assets. [MASSVIS dataset](https://massvis.mit.edu/) · [TRIBE v2 source](https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7) · [Gradec source](https://github.com/JulioAPeraza/gradec/tree/208330f32638ae07b5a20e7ae0c75c0bac2bccca)
