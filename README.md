# TRIBE v2 as a simulated brain

`stimulus-brain` takes a folder of study images and a JSON file of labels. It uses pretrained TRIBE v2 to simulate one cortical fMRI response per image, then scores the saved responses with one or more pretrained models. The output directory contains the response bundle and a single predictions CSV.

## Install

Use Python 3.11 and Git. The encoder and decoder were tested on Linux x86-64. A first run needs about 4.8 GB for the TRIBE v2 and V-JEPA 2 weights, plus space for Python dependencies. Allow at least 8 GB of available RAM for CPU encoding.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install '.[encode]'
```

For CUDA, install matching CUDA builds of PyTorch 2.6.0 and Torchvision 0.21.0 and use `--device cuda`. The encoder defaults to CPU with two PyTorch threads. `--cpu-threads` adjusts CPU inference parallelism, and `--device auto` selects CUDA when available. MoviePy supplies FFmpeg.

The bundled MASSVIS model and custom affine checkpoints also work in a prediction-only installation with `pip install .`. Add the `decode` extra to use Gradec, whose asset cache needs about 0.73 GB. The model downloads are checked against pinned SHA-256 hashes. [TRIBE v2 model card](https://huggingface.co/facebook/tribev2)

## First example: MASSVIS

From the repository root, extract the MASSVIS image archives so that folders such as `government/`, `science/` and `vis1/` sit under `data/`. The shell script converts the repository's published annotations to the input JSON format, simulates the responses and applies the frozen MASSVIS complexity model. `MASSVIS_DATA_DIR` can point to another image root with the same layout. [MASSVIS dataset](https://massvis.mit.edu/) · [Complexity annotation provenance](label/README.md)

```bash
./examples/run_massvis.sh run/massvis --device auto
head -n 3 run/massvis/predictions.csv
```

The default selects two images at opposite ends of the held-out rating range. With `MASSVIS_LIMIT=0`, the script selects the entire 1,159-image duplicate-grouped holdout. Use a separate output directory when the selection changes. `MASSVIS_SCOPE=all MASSVIS_LIMIT=0` selects all 5,800 annotated images and records each image's training or holdout partition. The full corpus needs a readable copy of image 4259, which is truncated in the local archive. [Image recovery procedure](label/stats/README.md#parcel-control-and-matched-baselines)

The Ridge model was fit on 4,641 training responses using their human complexity ratings and all 61,452 simulated response values. Its holdout MAE was 8.44 points on the 0–100 rating scale. The example carries the observed rating in `labels_json` for comparison. The bundled model is intended for chart images, and its regression scores are unclipped. [Training and holdout analysis](label/stats/README.md) · [Checkpoint provenance](src/stimulus_brain/models/massvis-complexity.json)

## Run your own study

Create a UTF-8 JSON file with a `stimuli` array. IDs must be unique and case-sensitive. Each `image` is a path relative to the image directory and can include subdirectories. Use the `labels` object for study annotations, including nested values, or use `{}` when you only need an ID and path.

```json
{
  "stimuli": [
    {"stimulus_id": "s001", "image": "charts/bar.png", "labels": {"chart_type": "bar"}},
    {"stimulus_id": "s002", "image": "charts/line.png", "labels": {"chart_type": "line"}}
  ]
}
```

```bash
stimulus-brain run study/images study/labels.json --output-dir run/study \
  --model massvis-complexity
```

Repeat `--model` to combine pretrained models in the same CSV.

| Model | Output |
| --- | --- |
| `massvis-complexity` | Predicted mean human complexity rating from a frozen Ridge model fitted on MASSVIS. |
| `gclda-terms` | Ranked neuroscience terms from the pretrained Gradec Neurosynth GC-LDA model. Install `.[decode]`. Use `--top-k` to limit the terms per image. |
| Path to a `.npz` | One or more numeric metrics from a custom pretrained affine checkpoint. |

To use a custom checkpoint, save `metric_names` as a one-dimensional Unicode array, `weights` as a floating-point array of shape `(metrics, 3, 20484)` and `intercepts` as a floating-point array of shape `(metrics,)`. Each score is the sum of elementwise weights times the native response, plus its intercept. Export any fitted feature standardization into the weights and intercepts before use. Train against the response geometry and time order described below.

## Outputs and replay

```text
run/study/
├── fmri/
│   ├── responses.json
│   └── <one NPZ per stimulus>
├── predictions.csv
└── prediction.json
```

- `fmri/responses.json` maps stimulus IDs to NPZ files and records image hashes, study metadata and the encoding protocol. Each NPZ contains a finite float32 `signal` of shape `(3, 20484)` and `times_seconds` equal to `[0, 1, 2]`. Vertices are ordered left hemisphere then right, with 10,242 vertices per fsaverage5 hemisphere including the medial wall.
- `predictions.csv` has one row per stimulus, model and metric. The `prediction` column holds the score. `rank` is populated for Gradec terms. The `image` and `labels_json` columns carry study metadata for joining or evaluation. The scoring models receive only the response array and timestamps.
- `prediction.json` records the model provenance, response manifest hash and CSV hash.

Each input is presented on an independent timeline as a three-second static clip with a white background. The encoder exports the average-subject signal in native model units at 1 Hz, with stimulus-onset timestamps. Gradec scores t=0 after removing the medial wall and retaining positive spatial z-scores. Gradec scores are term-association weights.

The `run` command resumes from validated responses. A change to labels alone updates the metadata and CSV while reusing the arrays. Changed image bytes, stimulus IDs or encoder settings require a new output directory.

You can run the stages independently and move the `fmri/` bundle to a prediction-only machine.

```bash
stimulus-brain simulate study/images study/labels.json --output-dir run/study/fmri
stimulus-brain predict run/study/fmri --output-dir run/study --model massvis-complexity
```

The Python API exposes the same stages.

```python
from stimulus_brain import predict, run_study, simulate

csv_path = run_study("study/images", "study/labels.json",
                     output_dir="run/study", models=["massvis-complexity"])
```

The legacy CSV input to `simulate` and the standalone `decode` terms export are still available.

## Tests and provenance

```bash
python -m unittest discover -s tests -v
```

`label/stats/export_massvis_model.py` can regenerate the bundled checkpoint from the verified response cache and reproduce the prior grouped holdout predictions. See the analysis setup and prerequisite runs in the [MASSVIS statistics README](label/stats/README.md).

- Package code and the synthetic image example are available under the [MIT License](LICENSE).
- TRIBE v2 code and weights are CC BY-NC 4.0. The software pins the code revision and model snapshots. [TRIBE v2 source](https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7) · [TRIBE v2 checkpoint](https://huggingface.co/facebook/tribev2/tree/f894e783020944dcd96e5568550afe2aa9743f9f) · [V-JEPA 2 checkpoint](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256/tree/875c192b7b704b87d1e1d99345769632dd5f739a)
- Gradec code is Apache-2.0. The pretrained Neurosynth model, surface maps and neuromaps atlas retain their upstream terms. [Gradec source](https://github.com/JulioAPeraza/gradec/tree/208330f32638ae07b5a20e7ae0c75c0bac2bccca) · [Gradec assets](https://osf.io/xzfrt/) · [neuromaps](https://github.com/netneurolab/neuromaps)
