# Stimulus Brain

Stimulus Brain turns a CSV of still images into simulated cortical time series with pretrained TRIBE v2. A separate command ranks neuroscience terms from the saved arrays using the pretrained Gradec Neurosynth GC-LDA decoder. You can copy a response bundle to another machine and decode it there with just the decoder installed.

This is the still-image submission prototype in [spec.md](spec.md). Its terms describe associations learned from neuroimaging literature. A human-fMRI comparison would require independently measured responses. Video, audio, text, image retrieval and image generation remain future release work.

## Install

Use Python 3.11 and Git. Linux x86-64 is the validated platform. The encoding stack uses MoviePy's bundled FFmpeg. Allow at least 12 GB of free disk space for Python dependencies, downloaded checkpoints and intermediate files. On CPU, plan for at least 8 GB of available RAM. Encoding defaults to two CPU threads and one stimulus at a time. Use `--cpu-threads` to tune host load. CUDA is opt-in with `--device cuda`.

Run the following commands from the directory containing this README.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# CPU-only PyTorch wheels. For CUDA, select matching 2.6.0 / 0.21.0 CUDA wheels.
python -m pip install --no-compile --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install --no-compile '.[encode,decode]'
```

For a decoding-only installation, use `python -m pip install --no-compile '.[decode]'` in a fresh environment and omit the PyTorch command. The first use fetches public model assets. The encoder needs about 4.8 GB of Hugging Face files. The decoder needs about 0.73 GB from OSF. The package checks every downloaded model file against a pinned SHA-256 before loading it.

## Run the example

```bash
python examples/make_demo.py run/study
stimulus-brain simulate run/study/stimuli.csv --output-dir run/responses --device cpu
stimulus-brain decode run/responses --output-dir run/terms
head run/terms/terms.csv
```

The example draws a stylized face and a landscape. It exercises the pipeline with two original images and is too small for a semantic evaluation. To preview just a few results, use `--top-k 20` with a new decoding output directory. Keep all terms for analyses of ranks across the full vocabulary.

### Use your own images

Save a UTF-8 CSV with these headers. Resolve media paths relative to the CSV. IDs are case-sensitive and unique. Leave interval fields empty for images, and keep ground-truth labels in a separate table keyed by ID.

```csv
stimulus_id,modality,media_path
s001,image,media/portrait.png
s002,image,media/landscape.jpg
```

The same stages are available from Python.

```python
from stimulus_brain import simulate, decode

responses = simulate("study/stimuli.csv", output_dir="run/responses", device="cpu")
terms = decode(responses, output_dir="run/terms")
print(terms)
```

Both functions return a `pathlib.Path`. `simulate` returns the path to `responses.json`. `decode` also accepts the directory containing that file and returns the path to `terms.csv`.

## Outputs and replay

- **Responses.** `responses.json` records the source and output hashes, protocol, model assets, geometry and per-item preparation. Each ID points to one NPZ containing a `signal` float32 array with shape `(3, 20484)` and a `times_seconds` array. Each hemisphere has 10,242 vertices. Columns are left then right in fsaverage5 order, including the medial wall.
- **Ranked terms.** `terms.csv` gives the stimulus ID, decoder revision, window, one-based rank, term and score type. `decoding.json` records the exact response file hashes, decoder assets and result hash. Higher scores rank first, with alphabetical ordering for ties. Interpret the signed scores as relative ranking weights.
- **Resume.** Repeat a simulation command in the same directory to validate and reuse completed responses. An interrupted run retains each completed item. Changed source bytes or encoder settings require a new response directory. Repeat a decode command in the same output directory to validate and reuse its results. Use separate output directories for different decoder options.
- **Offline replay.** Copy `responses.json` and the referenced NPZ files. Once the decoder assets are cached, run the decode command in a fresh process with only that bundle and the cache. Use `--decoder-cache` to point to an existing cache on another machine. Its default is `${XDG_CACHE_HOME:-~/.cache}/stimulus-brain/decoder`. The encoder also accepts `--hub-cache` and `--feature-cache`.

Invalid input is reported with its CSV row and ID. For example, an absent image on the second line produces `row 2 (stimulus_id 's001'): media file does not exist: media/portrait.png`.

## Signal and decoder protocol

Each image is composited on white and fitted into the centered 256 × 256 area of a 292 × 292 frame. The encoder receives a three-second, 16 fps, silent H.264 clip with limited-range BT.709 and all-intra QP 10. TRIBE runs every image on an independent timeline and exports all three 1 Hz average-subject predictions in native model units. The checkpoint was trained with a five-second offset for measured fMRI targets. Upstream inference receives video events only, so the target extractor is absent and the saved stimulus timestamps undergo zero additional shift.

The decoder uses the prespecified half-open interval `[0, 1)`, which contains the t=0 sample. It averages samples in the window, selects the Gradec cortical vertices in left-then-right order, and keeps the positive part of the spatial z-score using the population standard deviation. A uniform map produces zero weights. Gradec's released surface maps produce topic weights by matrix multiplication, followed by multiplication by the model's word-by-topic matrix. No term labels are supplied during scoring.

For a face/place experiment, freeze the term mapping and test set before decoding. Report the sample counts, uncertainty, terms absent from the vocabulary, and discrimination against shuffled labels and a constant-score baseline. Keep any measured-response comparison separate.

## Validation

The two-image demo ran on Linux x86-64 with Python 3.11 and an AMD Ryzen 5 7600X, using two CPU threads and cached model files. Encoding took 4 min 45 s and peaked at 5.7 GiB of sampled process RAM. Decoding took about 5 s and peaked at 1.6 GiB of process RAM. The run used zero GPU memory and produced two finite `(3, 20484)` arrays and 6,456 ranked rows.

A fresh virtual environment with the CPU-only PyTorch wheels also ran both stages on one image. Encoding took 2 min 25 s with 5.1 GiB peak RAM. Decoding took 4.7 s and exported all 3,228 terms. Re-running the two-image simulation preserved the response manifest and both array hashes.

A separate decoder-only environment reproduced the entire CSV byte for byte after the source images and manifest were moved away. Shuffling rows and relabelling IDs preserved the scores for each signal. Swapping arrays moved the scores with the signal. The surface fixture matched Gradec's own scores exactly for all 3,228 terms and verified the 9,354 left and 9,361 right vertices selected by the released mask.

Run the offline contract checks with `python -m unittest discover -s tests -v`. To reproduce the scoring check, pass the `gradec/decode.py` and `gradec/utils.py` files from the pinned Gradec commit to `python tests/verify_gradec.py`. The script validates those reference files by checksum before running their scoring and masking functions.

## Provenance and terms

- The package code and synthetic example generator are available under the [MIT License](LICENSE).
- TRIBE v2 code and weights are CC BY-NC 4.0. The encoder uses the pinned TRIBE Git revision and Hugging Face snapshots declared in the run manifest. [TRIBE v2 source](https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7) · [TRIBE v2 checkpoint](https://huggingface.co/facebook/tribev2/tree/f894e783020944dcd96e5568550afe2aa9743f9f) · [V-JEPA 2 checkpoint (Apache-2.0)](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256/tree/875c192b7b704b87d1e1d99345769632dd5f739a)
- Gradec code is Apache-2.0. The Neurosynth model and surface maps are downloaded from the authors' OSF release. The fsaverage5 atlas is downloaded from the neuromaps release. These files retain their upstream terms and are distributed by their upstream hosts. [Gradec source](https://github.com/JulioAPeraza/gradec/tree/208330f32638ae07b5a20e7ae0c75c0bac2bccca) · [Gradec data](https://osf.io/xzfrt/) · [neuromaps](https://github.com/netneurolab/neuromaps)
