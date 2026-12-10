# Predicting perceived complexity on Fit MASSVIS images

On 5,779 images in shared nested cross-validation, V-JEPA 2 and TRIBE v2 predicted perceived complexity with nearly identical accuracy. Both improved on human-labeled metadata by about 1.7–1.8 MAE points on the 0–100 rating scale. The noise controls show that both encoders carry image-specific predictive signal beyond source category. The TRIBE region results show broad redundancy and weak anatomical specificity for complexity.

## Ridge benchmark

| Ridge input | MAE ↓ | RMSE ↓ | Held-out R² ↑ | Spearman ρ ↑ |
|---|---:|---:|---:|---:|
| Training mean | 17.97 | 21.15 | −0.0001 | −0.007 |
| Source category | 11.29 | 14.40 | 0.537 | 0.693 |
| Fit IVC and Canny edge density | 15.96 | 18.80 | 0.209 | 0.479 |
| Human-labeled metadata | 9.86 | 12.66 | 0.642 | 0.807 |
| V-JEPA 2 | **8.07** | **10.20** | **0.767** | 0.879 |
| TRIBE v2 | 8.12 | 10.25 | 0.765 | 0.879 |

The paired V-JEPA 2 minus TRIBE MAE difference was **−0.05 points** (95% bootstrap interval **−0.17 to +0.07**). Relative to metadata, V-JEPA 2 reduced MAE by **1.79** (1.59 to 1.99) and TRIBE by **1.74** (1.54 to 1.95). Both encoders also improved on a Ridge using source, Fit IVC and Canny together. Adding V-JEPA 2 or TRIBE to those cues reduced MAE from 10.25 to 7.72 or 7.75, respectively. Combining V-JEPA 2 and TRIBE gave 7.98 MAE, a 0.09-point improvement over V-JEPA 2 alone (0.06 to 0.13). The two representations share a backbone and use different temporal inputs and pooling, so this incremental gain has several possible sources.

![Held-out complexity predictions versus published ratings](results/benchmark.png)

[All models](results/benchmark.csv) · [Paired MAE differences](results/paired_mae.csv) · [By source category](results/by_source.csv) · [Image-level predictions and folds](results/predictions.csv)

## TRIBE v2 interpretability

**Predictive signal survives the noise controls.** TRIBE’s observed R² was **0.765**. The highest R² across the 199 global label shuffles was **0.001**. The highest across 199 within-source shuffles was **0.429**. Both permutation p-values were **0.005**, the resolution of this run. Source category is itself predictive, and the within-source result shows that category alone accounts for only part of the model’s held-out signal. The perturbation results below also show that the readout reacts strongly to added image noise.

**The ROI rankings provide limited support for the neuroscience prior.** The left superior temporal sulcus had the highest Destrieux ROI-only R² (**0.7594**). The right superior frontal gyrus had the lowest ROI-only MAE (**8.23**). Neither overlaps the selected HCP visual groups on this surface. Early visual cortex had the best full-size HCP region-only R² (**0.765**), while the somatomotor comparison set was close (**0.765**, before rounding 0.76455 versus 0.76475). Zhou et al. found a stronger association between subjective natural-scene complexity and higher-level visual regions including lateral occipital, occipital place, parahippocampal and retrosplenial cortex than with early visual cortex. The present result uses chart ratings, simulated fMRI and atlas proxies for those functional regions. [Zhou et al.](https://doi.org/10.1037/aca0000605) · [Glasser et al.](https://www.nature.com/articles/nature18933)

| HCP set | Vertices | All-vertex R² | Mean R² at 111 vertices |
|---|---:|---:|---:|
| Early visual | 1,328 | 0.765 | 0.704 |
| Lateral occipital | 111 | 0.710 | 0.710 |
| Posterior ventral | 223 | 0.736 | 0.702 |
| Parahippocampal | 194 | 0.729 | 0.706 |
| Retrosplenial | 131 | 0.714 | 0.706 |
| Dorsal occipital | 168 | 0.727 | 0.710 |
| Auditory comparison | 257 | 0.751 | 0.712 |
| Somatomotor comparison | 1,653 | 0.765 | 0.706 |

**Vertex count affects what can be decoded from a region.** The 111-vertex comparison uses the entire lateral occipital set, about 8% of early visual cortex and about 7% of the somatomotor set. It estimates performance with the same number of vertex features. Full-ROI scores estimate performance with each region’s complete spatial coverage. The analysis traces each region from 32 vertices to its own full size, with 20 random subsets at each intermediate count. Early visual and somatomotor scores rise together, from R² 0.705 and 0.704 at 111 vertices to 0.758 and 0.759 at 512. Both reach about 0.764 at 1,024 vertices. Their close performance extends across the range where both can be compared. Matching feature count is an established control in fMRI multivoxel pattern analysis. Even at a fixed count, sampling can change spatial coverage and correlations among vertices. [ROI-size analysis in fMRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC7116248/) · [Spatial correlations in fMRI decoding](https://pmc.ncbi.nlm.nih.gov/articles/PMC3704671/) · [Vertex-count scores](results/roi_size_curve.csv) · [Individual draws](results/roi_size_draws.csv)

**Predictive information is redundant across simulated cortex.** At equal size, all eight HCP sets had mean R² between **0.702 and 0.712**. Permuting the left superior frontal gyrus in held-out inputs lowered full-decoder R² by **0.435**, while deleting that region and refitting changed R² by **less than 0.0001**. Across all 148 Destrieux regions, the maximum R² drop after deletion and refit was **0.00006**. Permutation disrupts correlations among regions that the fitted decoder can use, while refitting lets the remaining regions supply similar information. The results support decodable, image-related structure in TRIBE’s predicted responses. They leave open how much of that structure is due to its brain-trained mapping versus features shared with the visual backbone. Direct localization in human cortex would require measured fMRI on these stimuli. [TRIBE v2 model](https://huggingface.co/facebook/tribev2)

[Full ROI ranking, deletions, permutations, Haufe patterns and atlas overlap](results/tribe_regions.csv) · [Label permutation tests](results/label_nulls.csv) · [All null draws](results/label_null_draws.csv)

## V-JEPA 2 interpretability

**Pretraining matters.** The observed R² was **0.767**, above the maximum global-shuffle R² of **0.003** and the maximum within-source-shuffle R² of **0.430** (both p = 0.005). A randomly initialized ViT-g with the same token pooling reached R² **0.199**, while the pretrained patch projection reached **0.305**. Performance rose through blocks 10 and 20 and peaked among the layers tested at block 30 (**0.774**, **7.95 MAE**). These frozen-feature probes show that much more information is linearly accessible after the learned transformer blocks. The block-30 result is a layer comparison on this cohort. An independent evaluation would be needed to confirm the ranking after layer selection. [V-JEPA 2 frozen evaluation](https://arxiv.org/abs/2506.09985) · [Randomization tests in computer vision](https://arxiv.org/abs/1810.03292)

![TRIBE decoding across vertex counts, the Ridge benchmark with standard errors, and the HCP-MMP cortical map](results/representation_probes.png)

The left panel compares the six HCP visual and scene-related sets with the auditory and somatomotor control sets. Each curve uses vertices pooled from the parcels in that set. Horizontal lines show the human metadata, final-layer V-JEPA 2, and whole-brain TRIBE v2 benchmarks. The right panel compares pooled out-of-fold R² for TRIBE, V-JEPA 2, human metadata, and the random-weight V-JEPA 2 control. Error bars show ±1 standard error from 2,000 paired stimulus-identity bootstrap draws, conditional on the out-of-fold predictions. The cortical panel shows fits for 360 individual HCP-MMP parcels, each using all vertices within its own parcel. [Figure PDF](results/representation_probes.pdf) · [HCP vertex-count scores](results/roi_size_curve.csv) · [HCP parcel scores](results/hcp_parcels.csv)

**Local cues survive disrupted layout.** Refitting Ridge on final-layer embeddings of shuffled 32 × 32 pixel tiles reached **8.48 MAE** (R² **0.742**) against the original chart ratings. Applying the clean-trained readout to those same shuffled images raised predictions by **16.27 points** on average and increased MAE to **17.69**. Local texture, color, text fragments and other statistics that survive shuffling can carry much of the predictive signal. The clean decoder is sensitive to the intervention, which changes both the global layout and boundaries between tiles.

**Edge-rich locations have greater occlusion effects.** Across a fixed random sample of 160 held-out charts, dropping the 16 input tokens for one 64 × 64 tile before self-attention changed the prediction by **0.94 points** on average in absolute value. The same clean-image Ridge scored the mean of the 240 visible output tokens. Within charts, dropping a tile in the densest-edge quartile changed the prediction by **0.16 points more** in absolute value than dropping a tile in the sparsest quartile (95% chart bootstrap interval **0.07 to 0.24**). [V-JEPA 2 masking](https://arxiv.org/html/2506.09985v1#S2) · [Occlusion sensitivity in computer vision](https://arxiv.org/abs/1311.2901) · [Visual clutter and feature congestion](https://pubmed.ncbi.nlm.nih.gov/18217832/)

![Chart crops and signed prediction changes from dropping each tile’s input tokens](results/vjepa2_occlusion_examples.png)

The sliding-window overlays show the prediction change from blurring one 16 × 16 pixel window at a time on the same four charts, with an 8-pixel stride and a Gaussian blur of σ = 3 pixels. Each pixel receives the mean shift across its covering windows. The overlays use bilinear interpolation for display, and smaller shifts are more transparent. [Occlusion averaging](https://captum.ai/api/occlusion.html) · [Overlay PDF](results/vjepa2_occlusion_overlays.pdf) · [Overlay PNG](results/vjepa2_occlusion_overlays.png)

The 15-chart grid uses the same sliding-window analysis. Columns are 20-point bins of human-rated complexity, with boundary ratings assigned to the higher bin and 100 included in the last bin. Rows are cohort-wide thirds of chart-level Canny edge density. Within each cell, the chart closest to the cell’s median edge density is shown. Ties favor the chart closest to the complexity bin midpoint, then the lowest image index. All panels share one color scale. [Grid PDF](results/vjepa2_occlusion_grid.pdf) · [Grid PNG](results/vjepa2_occlusion_grid.png)

[Layer probes and random-weight control](results/benchmark.csv) · [Occlusion statistics](results/vjepa2_occlusion_summary.csv) · [Per-cell results](results/vjepa2_occlusions.csv)

## Matched image-noise interventions

The same held-out charts and calibrated perturbations were used for both encoders. Every Ridge in this table was fitted on clean charts. Positive shifts indicate higher predicted complexity after perturbation. The errors use original-chart ratings, which are the available human measurements.

| Readout | Image condition | Mean prediction shift | MAE | MAE change vs. clean (95% interval) |
|---|---|---:|---:|---:|
| TRIBE v2 | High-frequency noise | +21.22 | 22.56 | +14.44 (14.03 to 14.82) |
| TRIBE v2 | Low-frequency noise | +9.38 | 12.65 | +4.53 (4.29 to 4.77) |
| V-JEPA 2 | High-frequency noise | +19.35 | 20.49 | +12.42 (12.04 to 12.77) |
| V-JEPA 2 | Low-frequency noise | +11.21 | 13.49 | +5.42 (5.16 to 5.66) |
| V-JEPA 2 | Shuffled tiles | +16.27 | 17.69 | +9.62 (9.30 to 9.92) |

Both readouts are sensitive to visual image statistics, particularly the tested high-frequency corruption. That sensitivity coexists with accurate out-of-fold prediction on the clean images. Human judgments of perturbed-chart complexity would require ratings of those variants. The largest mixed-precision versus FP32 difference among the six archived TRIBE clean validation cases was **0.16 points** with the new Ridge weights. [Full interventions](results/image_interventions.csv) · [Precision checks](results/tribe_precision_checks.csv)

## Scope and verification

The analysis uses preprocessed Fit inputs throughout, onset-only TRIBE representations to match the previous VSS benchmark, and shared five-fold grouped cross-validation with four inner folds. Each image has one finite held-out prediction per decoder. The rerun reproduced the cached clean V-JEPA 2 embeddings exactly on this GPU. Ridge solutions were spot-checked against scikit-learn in both primal and dual form, and each outer fold’s ROI deletion was checked against a direct refit. This is an internal MASSVIS evaluation. Visually similar charts with different hashes or chart templates can recur across folds, and the perturbations can change multiple image properties simultaneously.

[Methods and reproduction](README.md) · [Selected penalties](results/fold_alphas.csv) · [Provenance](results/provenance.json)
