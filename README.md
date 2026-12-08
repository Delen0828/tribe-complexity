# SimuBrain

Explore simulated whole-brain fMRI responses to images. MASSVIS provides charts and infographics with saved TRIBE v2 predictions. Choose a human annotation or **IVC complexity** to compare group means or differences from the dataset mean.

## Start the lab

From the repository root, use Python 3.11 to set up the lab.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[web]'
./scripts/start-visualizer-dev.sh
```

The lab opens at **http://127.0.0.1:8000/lab/**. Use `--no-open` for a headless machine.

The lab finds MASSVIS in `run/tribe/outputs/` or in the downloaded archive's `asset/run/tribe/outputs/`. Keep the extracted `asset/` directory at the repository root. The lab uses the first location with `massvis_all/selection.json`, combines matching prediction NPZ and JSON files from the main and supplemental runs there, and shows the resulting coverage. The `dev` branch's `data/massvis/README.md` documents how to generate the caches from the original dataset.

## IVC complexity

Select **IVC complexity** under **Group by**. The lab ranks the full MASSVIS selection by score and groups it into Low, Mid and High thirds, just as it does for perceived complexity. **Numeric value** uses the continuous IVC score.

The calculation uses four entropy and seven PNG compression features with the authors' original training coefficients. To preserve the full charts at the paper's external validation resolution, the calculation fits each image proportionally onto a white 375 × 375 canvas. It encodes PNGs with Pillow, whose byte counts can differ from MATLAB's. [Zhou et al., Neural dissociation between computational and subjective image complexity](https://doi.org/10.1037/aca0000605)

The lab reads the bundled `asset/data/massvis/annotations/output/ivc.csv`. To regenerate the scores from the verified MASSVIS images or cached inputs, run `python -m web.ivc` in the lab environment.

## Ridge interpretability

Open **Ridge interpretability** from the lab to view cortical maps for ROI ablation, grouped permutation, and signed Haufe patterns. The analysis uses all three saved TRIBE v2 time points and groups cross-validation folds by source image hash.

The page reads a precomputed report. In the lab's Python environment with PyTorch installed, generate it from the complete MASSVIS cache with `python -m web.interpret_ridge`. The command uses CUDA when available and accepts `--device cpu`. It saves resumable fold checkpoints and publishes the report and maps under `run/tribe/outputs/complexity_comparison/ridge_interpretability/`.

Run the numerical test with `python -m unittest web.test_interpret_ridge`. With Playwright and Chromium available, run `node web/test_interpretability.cjs` while the lab is running. Add `--fixture` to exercise the browser controls with test data before the report is generated.

## Predict labels from fMRI

Pick a label in **Group by**, then check the models you want to compare and choose a training percentage in **Predict from fMRI**. **Train and test** uses the same training and test images for all selected models. The overall table shows one column per model. Expand a model's **by group** section for its scores on each group. Models use the 20,484 vertex values at stimulus onset for each image. Exact duplicate images stay in the same partition. The lab shows the actual train/test counts after splitting.

Ridge, RBF SVM, and decision trees can predict group labels or numeric values. For numeric labels, **Numeric value** also offers linear regression and Lasso. Classification reports accuracy, macro F1, and precision, recall, and F1 by group. Numeric prediction reports MAE, RMSE, and R², with errors by group. The classification baseline always predicts the most common training class. The numeric baseline always predicts the mean training value. For uploads, selecting a group lets the model predict membership in that group when both classes have sufficient examples.

## Run inference on your images

Install the encoder with `python -m pip install '.[web,encode]'`. On CPU-only Linux hosts, first install the CPU versions of PyTorch and Torchvision.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install '.[web,encode]'
```

Select **Upload**, add 1–19 still PNG, JPEG, or WebP images, then enter each group name once. Check the groups that apply to each image and run inference. An image can belong to multiple groups. Images can be up to 5 MiB each, 40 MiB per batch, and 16 megapixels per image.

The launcher selects CUDA when available and falls back to CPU. You can also specify `--device cpu`, `--device cuda`, or `--cpu-threads N`. The first inference needs about 4.8 GB for model weights. CPU inference needs at least 8 GB of available RAM. Runs use the local `run/` directory, and the original uploads are removed after inference. Keep the results URL to reopen a run. Anyone with that URL can access the results and their thumbnails.

## Repository

`main` tracks the lab frontend and backend, the encoder, and the local launcher. The `dev` branch preserves the research archive, dataset processing tools, study materials, and previous tests. Data, model weights, and generated responses stay local.

Package code uses the [MIT License](LICENSE). TRIBE v2 code and weights use CC BY-NC 4.0. Upstream terms apply to datasets, atlases, and model assets. [MASSVIS dataset](https://massvis.mit.edu/) · [TRIBE v2 source](https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7)
