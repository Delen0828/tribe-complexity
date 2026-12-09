# MASSVIS spatial-frequency ablation · Fit

The study evaluated 5,800 matched image sets. The clean-image TRIBE Ridge decoder had an MAE of **8.14** complexity points. MAE reached **20.86** under high-frequency noise and **13.31** under low-frequency noise. The mean absolute prediction shifts from the same clean image were **19.68** and **10.74** points, respectively. High minus low MAE was **+7.55** points (95% paired bootstrap CI **+7.30 to +7.79**).

All errors use the published mean human rating of the *original* chart. The study measured human ratings for clean stimuli. The noise data measure the decoder’s sensitivity to a changed input, and the image examples document reading interference qualitatively. [MASSVIS rating study](https://doi.org/10.1145/3706599.3719983)

## Accuracy and paired changes

| Input | MAE | RMSE | R² | Pearson r | Spearman ρ | Mean signed error |
|---|---:|---:|---:|---:|---:|---:|
| Original | 8.14 | 10.28 | 0.764 | 0.874 | 0.878 | -0.00 |
| High frequency | 20.86 | 24.90 | -0.385 | 0.680 | 0.679 | +19.35 |
| Low frequency | 13.31 | 16.28 | 0.408 | 0.829 | 0.838 | +10.52 |

![Predicted against rated perceived complexity in all conditions](predicted_vs_rated.png)

Each point below pairs the predictions for the original and perturbed versions of the same held-out chart. The dashed diagonal marks zero change. Points above it show an increase.

![Same-image prediction pairs for original versus high- and low-frequency noise](predicted_vs_original.png)

Each dot marks the original prediction at the image’s original Canny edge density. The line extends to the noisy prediction, in green for an increase or red for a decrease.

![Original and noisy predicted scores by original Canny edge density](paired_prediction_edge_density.png)

| Contrast | Statistic | Points | 95% CI |
|---|---|---:|---:|
| High frequency − original | Mean signed prediction difference | +19.35 | [+19.05, +19.66] |
| High frequency − original | Mean absolute prediction difference | +19.68 | [+19.38, +19.97] |
| High frequency − original | Change in MAE against original ratings | +12.71 | [+12.34, +13.08] |
| Low frequency − original | Mean signed prediction difference | +10.52 | [+10.34, +10.71] |
| Low frequency − original | Mean absolute prediction difference | +10.74 | [+10.57, +10.92] |
| Low frequency − original | Change in MAE against original ratings | +5.16 | [+4.91, +5.39] |
| High frequency − low frequency | Mean signed prediction difference | +8.83 | [+8.59, +9.08] |
| High frequency − low frequency | Mean absolute prediction difference | +10.67 | [+10.49, +10.87] |
| High frequency − low frequency | Change in MAE against original ratings | +7.55 | [+7.30, +7.79] |

High-frequency noise moved **77.3%** of images by at least 10 points and **45.9%** by at least 20. Low-frequency noise moved **49.7%** and **10.0%** by those amounts. The 90th percentiles of absolute shifts were 35.53 and 20.01 points.

In the lowest human-rating third, the mean signed shifts were +29.46 points for high-frequency noise and +15.94 for low-frequency noise. In the highest third, they were +11.35 and +5.10 points. The predictions used the full Ridge output range, including 5 high-frequency predictions above the original 100-point ceiling.

![Distributions of the paired shifts and their trend by original human rating](paired_shifts.png)

## Edge density and stimulus examples

| Input | Canny edge density | Edge-density change | Residual RMS luminance | Residual power above 0.06 cycles/pixel | Edge-only MAE |
|---|---:|---:|---:|---:|---:|
| Original | 13.82% | — | — | — | 16.36 |
| High frequency | 33.17% | +19.35 pp | 0.155 | 96.7% | 38.91 |
| Low frequency | 15.21% | +1.40 pp | 0.155 | 5.2% | 17.23 |

The high-frequency condition changed Canny edge density by **+19.35 percentage points** on average, with a **+38.81**-point shift from the edge-only linear control. The low-frequency condition changed edge density by **+1.40 percentage points**, with a **+2.80**-point shift from that control. Within each condition, the Pearson correlation of the paired change in edge density with the paired TRIBE prediction shift was **+0.559** for high frequency and **+0.281** for low frequency. The mean luminance changes relative to clean were -0.039 and -0.039 on a 0–1 scale.

On clean charts the edge-only model had an MAE of 16.36. Its mean prediction shifts show how the linear control responds to changes in overall edge density.

![Paired Canny edge-density changes versus paired prediction shifts](edge_density_vs_shift.png)

The examples were chosen before inference. Their noise passbands are labeled in cycles across the full model input.

![Original, high-frequency and low-frequency charts with noise passbands, original ratings and paired predictions](stimulus_examples.png)

## Design and interpretation

- Fit stretches each chart to fill the square model input. The clean input is the 256 × 256 center crop of the first decoded frame of the corresponding archived clip. Both frequency variants are generated on that square, after geometry and video decoding. We use radially band-pass filtered Gaussian noise with fixed bands of 0.095–0.23 and 0.009–0.029 cycles per model-input pixel. The source SHA-256 and master seed 42 yield the same initial field in both resize modes. Gains are calibrated per image and band toward 0.155 RMS luminance difference over the square. Clipping can change mean luminance and put power outside the nominal band.
- TRIBE used the pinned model weights, static 64-frame V-JEPA input with 8,192 tokens, and the trained cortical network. The final PNGs went directly to model normalization, with geometry and clipping already applied. The two perturbed sets used FP16 autocast for V-JEPA operations and FP32 for the brain readout. Six clean responses were checked against the full TRIBE inference path at FP32. The largest absolute difference in Ridge prediction between mixed precision and FP32 across the 18 validation examples was 0.133 points. [TRIBE v2 model](https://huggingface.co/facebook/tribev2)
- We trained five Ridge readouts on archived clean Fit cortical predictions. Each used training-fold per-vertex standardization, an intercept, alpha = 100 and 20,484 cortical values at stimulus onset. Each scored the original and both variants for its held-out IDs. We used the established MASSVIS identity folds and one training representative per exact source duplicate. The 21 duplicates were evaluated in their representative’s fold. The edge-only comparison used the same clean training rows and a one-feature linear regression of the rating on Canny density.
- Canny density is the fraction of edge pixels over the full square input, measured with Gaussian sigma 1 and thresholds 0.10/0.20. We measured noise power from the luminance difference between the clean and perturbed inputs, after mean subtraction and a Hann window. Bootstrap intervals use 2,000 resamples of stimulus identities, keep all variants and duplicate IDs together and condition on the fitted models.
- Both bands interfere with visual access to the chart as they change low-level image statistics. The comparison tests how the complete TRIBE-to-Ridge pipeline responds to these interventions. The edge-only control and the within-condition correlations measure how closely the resulting shifts follow edge density. Quantifying how much the decoder relies on low-level features and how people would rate a corrupted chart require different measurements.

## Files and reproduction

- [Per-image ratings, predictions and shifts](image_predictions.csv)
- [Decoder metrics](decoder_metrics.csv), [paired contrasts](paired_contrasts.csv), [rating-tertile breakdown](rating_tertiles.csv), [edge diagnostics](edge_diagnostics.csv), and [precision checks](precision_checks.csv)
- Figures are also available as PDFs. [Predicted vs. rated](predicted_vs_rated.pdf), [predicted vs. original](predicted_vs_original.pdf), [paired predictions by edge density](paired_prediction_edge_density.pdf), [paired shifts](paired_shifts.pdf), [edge diagnostics](edge_density_vs_shift.pdf), [examples](stimulus_examples.pdf)
- Local data are under `run/tribe/ablation/massvis-frequency-post-preprocessing/fit/`. The `original/`, `high/` and `low/` folders contain the exact 256 × 256 RGB model-input PNGs named by MASSVIS ID. The `receipts/` directory records input hashes and diagnostics. The `responses/` directory contains the two TRIBE arrays of shape 3 × 20,484 per ID at 0, 1 and 2 s.
- From the repository root, run `.venv/bin/python VSS-study/scripts/prepare_frequency_ablation.py --mode fit`, `.venv/bin/python VSS-study/scripts/encode_frequency_ablation.py --mode fit` and `.venv/bin/python VSS-study/scripts/analyze_frequency_ablation.py --mode fit`. The encoder uses a local model cache and CUDA.

[Full stimulus manifest with dimensions and SHA-256 hashes](stimulus_manifest.csv)
