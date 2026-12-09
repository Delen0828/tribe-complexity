# MASSVIS spatial-frequency ablation

The study evaluated 5,800 matched image sets. The clean-image TRIBE Ridge decoder had an MAE of **8.20** complexity points. MAE reached **27.51** under high-frequency noise and **12.93** under low-frequency noise. The mean absolute prediction shifts from the same clean image were **26.90** and **10.00** points, respectively. High minus low MAE was **+14.58** points (95% paired bootstrap CI **+14.30 to +14.88**).

All errors use the published mean human rating of the *original* chart. The study measured human ratings for clean stimuli. The noise data measure the decoder’s sensitivity to a changed input, and the image examples document reading interference qualitatively. [MASSVIS rating study](https://doi.org/10.1145/3706599.3719983)

## Accuracy and paired changes

| Input | MAE | RMSE | R² | Pearson r | Spearman ρ | Mean signed error |
|---|---:|---:|---:|---:|---:|---:|
| Original | 8.20 | 10.36 | 0.760 | 0.872 | 0.877 | +0.02 |
| High frequency | 27.51 | 31.57 | -1.226 | 0.621 | 0.611 | +26.86 |
| Low frequency | 12.93 | 15.92 | 0.434 | 0.827 | 0.837 | +9.82 |

![Predicted against rated perceived complexity in all conditions](predicted_vs_rated.png)

Each point below pairs the predictions for the original and perturbed versions of the same held-out chart. The dashed diagonal marks zero change. Points above it show an increase.

![Same-image prediction pairs for original versus high- and low-frequency noise](predicted_vs_original.png)

| Contrast | Statistic | Points | 95% CI |
|---|---|---:|---:|
| High frequency − original | Mean signed prediction difference | +26.84 | [+26.51, +27.19] |
| High frequency − original | Mean absolute prediction difference | +26.90 | [+26.58, +27.25] |
| High frequency − original | Change in MAE against original ratings | +19.31 | [+18.88, +19.74] |
| Low frequency − original | Mean signed prediction difference | +9.81 | [+9.62, +10.00] |
| Low frequency − original | Mean absolute prediction difference | +10.00 | [+9.81, +10.18] |
| Low frequency − original | Change in MAE against original ratings | +4.73 | [+4.48, +4.96] |
| High frequency − low frequency | Mean signed prediction difference | +17.04 | [+16.80, +17.29] |
| High frequency − low frequency | Mean absolute prediction difference | +17.25 | [+17.02, +17.50] |
| High frequency − low frequency | Change in MAE against original ratings | +14.58 | [+14.30, +14.88] |

High-frequency noise moved **90.8%** of images by at least 10 points and **66.7%** by at least 20. Low-frequency noise moved **41.7%** and **10.8%** by those amounts. The 90th percentiles of absolute shifts were 44.31 and 20.60 points.

In the lowest human-rating third, the mean signed shifts were +37.31 points for high-frequency noise and +16.16 for low-frequency noise. In the highest third, they were +19.12 and +4.81 points. The predictions used the full Ridge output range, including 304 high-frequency predictions above the original 100-point ceiling.

![Distributions of the paired shifts and their trend by original human rating](paired_shifts.png)

## Edge density and readability

| Input | Canny edge density | Edge-density change | Residual RMS luminance | Residual power above 0.06 cycles/pixel | Edge-only MAE |
|---|---:|---:|---:|---:|---:|
| Original | 15.23% | — | — | — | 16.63 |
| High frequency | 32.77% | +17.54 pp | 0.147 | 96.4% | 31.04 |
| Low frequency | 16.85% | +1.62 pp | 0.149 | 4.9% | 17.19 |

The high-frequency condition changed Canny edge density by **+17.54 percentage points** on average, with a **+30.13**-point shift from the edge-only linear control. The low-frequency condition changed edge density by **+1.62 percentage points**, with a **+2.78**-point shift from that control. Within each condition, the Pearson correlation of the paired change in edge density with the paired TRIBE prediction shift was **+0.602** for high frequency and **+0.378** for low frequency. The mean luminance changes relative to clean were -0.041 and -0.041 on a 0–1 scale.

The matched luminance changes, stronger response to fine texture, and association with added edges support sensitivity to fine-scale cues. A single Canny density measure captures only part of the pattern. With broad shading, the TRIBE prediction rose +9.81 points on average and the edge-only prediction rose +2.78. On clean charts the edge-only model had an MAE of 16.63, compared with 8.20 for the TRIBE decoder.

![Paired Canny edge-density changes versus paired prediction shifts](edge_density_vs_shift.png)

Visual review found that in 1500.png, the fine texture competes with the panel letters, axis ticks, and traces, while the broad patches darken parts of both heatmaps and several labels. In 2650.png, the fine texture competes with the small headings and percentage labels, while broad patches wash out parts of the header and map annotations. In 5730.png, fine texture interferes with the scatterplot outlines and bar labels, while broad shading reduces contrast in sections of the dot plots and blot labels. These examples were chosen before seeing the decoder results. The two conditions can affect readability to different degrees.

The examples label the noise passbands in cycles per image, measured along the chart’s longest side.

![Original, high-frequency and low-frequency charts with noise passbands, original ratings and paired predictions](stimulus_examples.png)

## Design and interpretation

- Both datasets include all 5,800 source IDs, at the dimensions of the corresponding source image. We composited transparency on white and used the first frame where the source was animated. We generated two achromatic noise fields with radially band-pass filtered Gaussian noise. The nominal bands were 0.095–0.23 and 0.009–0.029 cycles per pixel on the resized chart, with an upper bound for small source images to limit aliasing. The seed was derived from the source SHA-256 and master seed 42. We calibrated gains per source toward 0.155 RMS luminance difference before resizing and compression, and report realized strength after clipping and encoding. Additive clipping can change mean luminance and put power outside the nominal bands. Chart content fills the same region of the white Pad canvas in all three conditions.
- TRIBE used the pinned model weights, static 64-frame V-JEPA input with 8,192 tokens, the repository’s Pad geometry and matching H.264 settings, and the trained cortical network. All 48 decoded frames of each of the 12 pilot clips matched the single-frame encoding byte for byte. The two perturbed sets used FP16 autocast for V-JEPA operations and FP32 for the brain readout. Six clean chart responses were checked against the repository’s full TRIBE inference path at FP32. The largest absolute difference in Ridge prediction between mixed precision and FP32 across the 18 validation examples was 0.117 points. The precision audit also records differences between newly generated and cached clean cortical responses. [TRIBE v2 model](https://huggingface.co/facebook/tribev2)
- We trained five Ridge readouts on clean MASSVIS cortical predictions only. Each used training-fold per-vertex standardization, an intercept, alpha = 100 and 20,484 predicted cortical values at stimulus onset. Each readout scored the original and both variants for its held-out IDs. We used the established MASSVIS identity folds and one training representative per exact source duplicate. All 5,800 IDs enter evaluation, including the 21 duplicate records under their representative’s fold. We verified the clean predictions against the earlier readout on the 5,779 representatives. The edge-only comparison used the same clean training rows and a one-feature linear regression of the rating on Canny density.
- Canny density is the fraction of chart-region pixels detected as edges at the 256-pixel longest-side model scale, excluding white padding, with Gaussian sigma 1 and thresholds 0.10/0.20. We measured noise power from the luminance difference between the decoded original and perturbed chart regions, after mean subtraction and a Hann window. Bootstrap intervals use 2,000 resamples of stimulus identities, keep all variants and duplicate IDs together and condition on the fitted models.
- Both bands interfere with visual access to the chart as they change low-level image statistics. The comparison tests how the complete TRIBE-to-Ridge pipeline responds to these interventions. The edge-only control and the within-condition correlations measure how closely the resulting shifts follow edge density. Quantifying how much the decoder relies on low-level features and how people would rate a corrupted chart require different measurements.

## Files and reproduction

- [Per-image ratings, predictions and shifts](image_predictions.csv)
- [Decoder metrics](decoder_metrics.csv), [paired contrasts](paired_contrasts.csv), [rating-tertile breakdown](rating_tertiles.csv), [edge diagnostics](edge_diagnostics.csv), and [precision checks](precision_checks.csv)
- Figures are also available as PDFs. [Predicted vs. rated](predicted_vs_rated.pdf), [predicted vs. original](predicted_vs_original.pdf), [paired shifts](paired_shifts.pdf), [edge diagnostics](edge_density_vs_shift.pdf), [examples](stimulus_examples.pdf)
- Local data are under `run/tribe/ablation/massvis-frequency/`. The `high/` and `low/` folders contain native-size PNGs named by MASSVIS ID. The `frames/` directory contains the matched decoded RGB frames. The `receipts/` directory records input hashes and diagnostics. The `responses/` directory contains the two TRIBE arrays of shape 3 × 20,484 per ID at 0, 1 and 2 s.
- From repository root, run `.venv/bin/python VSS-study/scripts/prepare_frequency_ablation.py`, `.venv/bin/python VSS-study/scripts/encode_frequency_ablation.py` and `.venv/bin/python VSS-study/scripts/analyze_frequency_ablation.py`. The encoder uses a local model cache and CUDA.

[Full stimulus manifest with dimensions and SHA-256 hashes](stimulus_manifest.csv)
