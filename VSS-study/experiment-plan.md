# MASSVIS study of feature sources for perceived complexity

## Research question

How accurately do TRIBE v2 cortical predictions, published image metadata, and V-JEPA 2 image embeddings predict the mean human rating of perceived complexity (PC)? Compare the feature sources within images where Pad IVC and human ratings disagree (A) and within images where they agree (B). Then compare the size of each pairwise difference between A and B.

## 1. Common cohort and fold assignment

Use the existing MASSVIS Pad selection, source-image hashes, published annotations and individual ratings, and cached TRIBE onset responses. Join inputs by image ID. PC is the published mean of the ten individual ratings on the original 0–100 scale. Log missing inputs and evaluate every feature source on the same eligible images. Retain the lowest image index per exact source hash before examining scores. Group documented alternate filenames and pixel-identical Pad renders under one identity for splitting. Follow the repository's documented recovery for image `4259.png`.

Use one shuffled five-fold split by stimulus identity (seed 42). Reproduce the previous MASSVIS folds if the common cohort is identical. In each round, train on all four training folds, including the middle cells, and predict continuous PC for every image in the test fold. Use the natural source and chart-type distributions. Keep the matching folds and evaluation definition fixed across the three feature sources.

## 2. Feature sources and readout

| Feature source | Model inputs |
|---|---|
| TRIBE v2 | The 20,484 cached predicted cortical values at stimulus onset for Pad stimuli. |
| MASSVIS metadata | Published source category (four indicators), chart count, number of distinct chart types, 12 chart-type presence flags, quantitative and categorical variable counts, nine text-presence flags, black-and-white and non-white-background flags, number of distinct colors, and multi-panel status. Exclude filenames, IDs, IVC, PC, the individual ratings and rating-derived fields. These human-supplied annotations represent a supervised metadata comparison. |
| V-JEPA 2 | The frozen `facebook/vjepa2-vitg-fpc64-256` encoder checkpoint used by this repository. Take the first decoded frame of the same archived Pad clip, repeat it twice to form one static tubelet, apply the checkpoint's 256 × 256 preprocessing, and mean-pool the final normalized encoder layer over its 256 spatial tokens to produce 1,408 features. Run the encoder in bfloat16 and pool in float32. This is a standalone static-image embedding. The archived TRIBE response used TRIBE's own 64-frame, multi-layer backbone input. |

Use a separate linear Ridge readout with intercept and fixed alpha 100 for each feature source in each fold. Fit a per-feature standard scaler using only training images. The fixed readout compares each representation under a single decoding rule. Generate and save all held-out predictions before assigning evaluation cells. Pad IVC is used for group membership.

## 3. A and B evaluation groups

For each fold, calculate the 1/3 and 2/3 quantiles of Pad IVC and PC using only training images, with linear interpolation. Apply the cutoffs to held-out images. Values strictly below and strictly above the respective cutoffs are low and high. Boundary ties and all remaining values are middle.

| Group | Held-out corner cells |
|---|---|
| A, disagreement | Low IVC / high PC and high IVC / low PC |
| B, agreement | Low IVC / low PC and high IVC / high PC |

Report the image count and each feature source's MAE in each of the four corner cells. Within A and B, average the two corresponding cell MAEs with equal weight. Report each source's A−B MAE and its overall image-weighted MAE across all nine cells. Include the source and chart composition of the four corner cells using the published source categories, bars, maps, non-white background and multi-panel status.

## 4. Paired feature-source contrasts

For every pair, subtract the first feature source's absolute error from the second's on the same held-out image. Average this paired difference within each corner, then equally weight the two corners in each group. A positive difference favors the first source. Report the paired difference within A, within B, and the difference between them (A−B). Give the interaction's orientation explicitly, so a positive interaction means the first source has a larger relative advantage in A.

Use one shared set of 2,000 stimulus-identity bootstrap resamples with replacement (NumPy seed 42). Keep all records and predictions for a resampled identity together. Recompute the cell and group means, each source's A−B MAE, and the paired contrasts on each draw. Report pointwise 2.5th and 97.5th percentiles for the within-group paired contrasts, the interactions, and each source's A−B MAE. These descriptive intervals are conditional on the fixed cross-validated predictions.

## 5. Interpretation and reproducibility

Assess each source's errors in both groups alongside the paired differences. A and B are naturally occurring groups defined using observed ratings and IVC. Differences can reflect source composition, visual properties, the annotated features available to the metadata model, or the chosen representation and readout. The TRIBE versus V-JEPA 2 contrast compares complete pipelines that differ in encoder inputs and pooling as well as cortical supervision. Treat this as an internal MASSVIS evaluation.

Use repository data, model weights, and response caches as read-only inputs. Keep scripts under `VSS-study/scripts/` and all revised study artifacts under `VSS-study/outputs/source-comparison/`. Preserve the initial IVC-baseline run in its existing location.

Save `folds.csv`, `unscored_predictions.csv`, `predictions.csv`, `source_mae.csv`, `paired_contrasts.csv`, and `results.md`, along with input provenance and exclusion audits. Verify disjoint train and test identities, one finite prediction per eligible image and source, exhaustive cell counts, and equality of each aggregate paired difference to the difference between its MAEs.

## Fit edge-density comparison

The [Pad IVC analysis](outputs/source-comparison/IVC/results.md) uses the protocol above. The [Fit edge-density analysis](outputs/source-comparison/EdgeDensity/results.md) uses the same feature sources, fixed Ridge readout, tertile rule and paired bootstrap. Fit resizes the chart directly to 256 × 256. TRIBE v2 onset responses and V-JEPA 2 embeddings come from the same verified Fit clips. Evaluate groups using Canny edge density from the decoded 256 × 256 Fit crop and the published PC ratings. Compute Canny on grayscale with sigma 1 pixel and thresholds 0.10 and 0.20 on the 0–1 intensity scale. Edge density is the fraction of crop pixels marked as edges.

Keep the established stimulus identities and link matching Fit crops and recovered source hashes before assigning folds. In A, low edge density pairs with high PC and high edge density pairs with low PC. In B, both measures are low or both are high. Both reports include figures for held-out MAE, paired contrasts with pointwise 95% intervals, and cell composition.

From the repository root, run `.venv/bin/python -B VSS-study/scripts/compare_sources.py --metric edge-density`. To regenerate missing embeddings from the local model checkpoint and Fit clips, first run `.venv/bin/python -B VSS-study/scripts/extract_vjepa2.py --mode fit`.
