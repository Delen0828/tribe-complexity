# SimuBrain

Explore simulated whole-brain fMRI responses to images. MASSVIS provides charts and infographics with saved TRIBE v2 predictions. Choose a grouping variable on the **X axis** and optionally another on the **Y axis**. Each cell shows the group mean or difference from the dataset mean for that combination. Select a cell to browse its images.

Response maps use zero-centered linear color scales in TRIBE v2 model units. Group means use −0.5 to +0.5, and differences from the dataset mean use −0.2 to +0.2. Each range is fixed across variables, datasets, and cortical views. Values outside the display range use the endpoint colors.

## Start the lab

From the repository root, use Python 3.11 to set up the lab.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[web]'
./scripts/start-visualizer-dev.sh
```

The lab opens at **http://127.0.0.1:8000/lab/**. Use `--no-open` for a headless machine.

The lab finds MASSVIS in `run/tribe/outputs/` or in the downloaded archive's `asset/run/tribe/outputs/`. Keep the extracted `asset/` directory at the repository root. For pad responses, the lab uses the first location with `massvis_all/selection.json` and combines matching prediction NPZ and JSON files from the main and supplemental runs there. For fit responses, it looks for `massvis_fit/responses.json` and its prediction NPZ files. In the **Dataset** panel, choose **Pad** or **Fit** under **TRIBE simulation** to switch runs. The response summary shows the resize mode and how many images have finished inference. The `dev` branch's `data/massvis/README.md` documents how to generate the pad caches from the original dataset.

The lab builds a local cache of verified stimulus-onset responses in `run/tribe/cache/visualizer/`. It uses about 454 MiB per complete MASSVIS mode. The lab reuses it across server restarts and rebuilds it when the response files change.

Open **MASSVIS explorer** in the Dataset panel to browse all 5,800 visualizations in a separate browser tab. Look up a study index or select a histogram bar to inspect an image, its perceived-complexity ratings, and its published annotations.

## IVC complexity

Select **IVC complexity** on either axis. The lab uses the Pad scores in Pad mode and the Fit scores in Fit mode. It ranks the full MASSVIS selection for the selected mode and groups it into Low, Mid and High thirds. With IVC on the X axis, **Numeric value** uses the continuous score for that mode.

The calculation uses four entropy and seven PNG compression features with the authors' original training coefficients. Both modes use a 375 × 375 image. **Pad** preserves the aspect ratio and fills the margins with white. **Fit** stretches the image to 1:1 and fills the square with the chart. Pillow's PNG byte counts can differ from MATLAB's. [Zhou et al., Neural dissociation between computational and subjective image complexity](https://doi.org/10.1037/aca0000605)

Run `python -m web.ivc --mode pad` to write `asset/data/massvis/annotations/output/ivc.csv` or `python -m web.ivc --mode fit` to write `ivc_fit.csv` beside it. Both commands use the verified MASSVIS images or cached inputs.

## Edge density

Select **Edge density** on either axis to group the full MASSVIS selection into Low, Mid and High thirds. **Numeric value** uses the continuous 0–1 fraction, and the MASSVIS explorer plots it as a percentage with a marker for the selected image. Pad and Fit use the same source-image scores.

The calculation takes the first frame of each verified image, composites transparency over white, and resizes the grayscale image to 375 pixels on the longest side at its original aspect ratio. Canny uses a Gaussian sigma of 1 pixel and fixed thresholds of 0.10 and 0.20 on the 0–1 grayscale scale. Edge density is the detected edge-pixel count divided by all pixels in the resized image. [What Makes a Visualization Image Complex?](https://people.cs.nott.ac.uk/blaramee/research/visImage/complexity/chu25what.pdf#page=3) · [scikit-image Canny documentation](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.canny)

To regenerate `asset/data/massvis/annotations/output/edge_density.csv`, install `.[edge-density]` and run `python -m web.edge_density`.

## Prepare MASSVIS for TRIBE v2

In an environment with the encoder dependencies, run `PYTHONPATH=src python -m web.prepare_massvis --mode fit`. The preparation command writes the clips and a portable manifest under `run/tribe/prepared/massvis_fit/`. Fit fills the encoder's 256 × 256 center crop with the stretched chart. The encoded video retains the 18-pixel rim that the model crops away. Both TRIBE preparation and IVC use the first frame of animated MASSVIS images. Use `--mode pad` for the proportional version in `massvis_pad/`.

For later inference, copy `prepared.json` and its `videos/` directory together to the server. From the repository root on the server, run the prepared bundle with the installed encoder.

```sh
PYTHONPATH=src python - <<'PY'
from stimulus_brain import simulate

simulate('run/tribe/prepared/massvis_fit/prepared.json', prepared=True,
         output_dir='run/tribe/outputs/massvis_fit', device='cuda',
         hub_cache='run/tribe/cache/huggingface/hub')
PY
```

Rerun the same command to resume an interrupted fit run. The lab can read the completed fit responses while inference is running.

For parallel inference, save the example as a Python script, put the `simulate` call under `if __name__ == '__main__':`, and pass `workers=4`. Each worker loads a model on the selected device. You can change the worker count when resuming from the same output directory.

## Ridge interpretability

Open **Ridge interpretability** from the lab, then choose **Pad** or **Fit** to view that run’s cortical maps for ROI ablation, grouped permutation, signed Haufe patterns, and region-only prediction. Each region-only Ridge model uses all three time points from a single Destrieux region in one hemisphere to predict the continuous perceived complexity score. The map and sortable table show its pooled held-out R². The two runs use the same image folds, grouped by source image hash.

With PyTorch installed in the lab's `.venv`, run `.venv/bin/python -m web.interpret_ridge` to generate both reports from the complete MASSVIS caches. Use `--mode pad` or `--mode fit` to generate one report. The command uses CUDA when available and accepts `--device cpu`. It saves resumable fold checkpoints, out-of-fold predictions, and browser maps under the `pad/` and `fit/` subdirectories of `run/tribe/outputs/complexity_comparison/ridge_interpretability/`.

On Blackwell GPUs, use PyTorch 2.7 or newer built for CUDA 12.8 or newer. Ridge analyzes saved predictions and needs PyTorch and the lab dependencies. [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/)

Run the numerical test with `python -m unittest web.test_interpret_ridge`. With Playwright and Chromium available, run `node web/test_interpretability.cjs` while the lab is running. Add `--fixture` to exercise the browser controls with test data before the report is generated.

## Predict labels from fMRI

Pick the prediction target on the **X axis**, then check the models you want to compare and choose a training percentage in **Predict from fMRI**. **Train and test** uses the same training and test images for all selected models. The overall table shows one column per model. Expand a model's **by group** section for its scores on each group. Models use the 20,484 vertex values at stimulus onset for each image. Exact duplicate images stay in the same partition. The lab shows the actual train/test counts after splitting.

Ridge, RBF SVM, and decision trees can predict group labels or numeric values. For numeric labels, **Numeric value** also offers linear regression and Lasso. Classification reports accuracy, macro F1, and precision, recall, and F1 by group. Numeric prediction reports MAE, RMSE, and R², with errors by group. The classification baseline always predicts the most common training class. The numeric baseline always predicts the mean training value. For uploads, selecting a group lets the model predict membership in that group when both classes have sufficient examples.

The lab uses CUDA for MASSVIS training when it finds a compatible PyTorch installation. It retries a model on CPU if CUDA runs out of memory or cannot complete the model. Small uploads run on CPU. Use `--device cpu` to force CPU execution or `--device cuda:N` to select a GPU. RBF SVM builds its kernel on the GPU and fits the support vectors with libsvm on the CPU. Lasso uses the GPU to screen vertices and the CPU to fit the selected subset.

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
