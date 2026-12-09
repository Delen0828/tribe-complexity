# MASSVIS feature-source comparison with IVC

With Pad preprocessing, overall MAE across 5,779 held-out images was 8.20 for TRIBE v2, 9.87 for MASSVIS metadata, 8.23 for V-JEPA 2, in perceived-complexity (PC) points.

## Held-out MAE

MAE is the mean absolute difference from the published human rating on the 0–100 scale. In group A, IVC is low and PC is high, or the reverse. In group B, both measures are low or both are high. A and B give their two corners equal weight. Overall gives every held-out image equal weight.

![Held-out MAE for the three feature sources with Pad preprocessing](held_out_mae.png)

| Population | Images | TRIBE v2 | MASSVIS metadata | V-JEPA 2 |
|---|---:|---:|---:|---:|
| Low IVC / High PC | 566 | 9.93 | 10.64 | 9.72 |
| High IVC / Low PC | 684 | 8.44 | 9.63 | 8.57 |
| Low IVC / Low PC | 572 | 9.45 | 11.22 | 8.76 |
| High IVC / High PC | 685 | 8.65 | 10.81 | 8.67 |
| A | 1,250 | 9.18 | 10.13 | 9.15 |
| B | 1,257 | 9.05 | 11.01 | 8.72 |
| Overall | 5,779 | 8.20 | 9.87 | 8.23 |

| Feature source | MAE in A minus MAE in B (95% interval) |
|---|---:|
| TRIBE v2 | +0.13 [-0.41, +0.65] |
| MASSVIS metadata | -0.88 [-1.63, -0.20] |
| V-JEPA 2 | +0.43 [-0.15, +0.95] |

## Paired differences

Each comparison subtracts the first source’s absolute error from the second’s on the same images. Positive differences favor the first source in that group. A positive A−B difference means the first source has a larger relative advantage in A. Brackets show pointwise 95% intervals from 2,000 shared stimulus-identity bootstrap draws, conditional on the saved predictions.

![Paired error differences and 95% intervals with Pad preprocessing](paired_differences.png)

| First source | Second source | A (95% interval) | B (95% interval) | A−B (95% interval) |
|---|---|---:|---:|---:|
| TRIBE v2 | MASSVIS metadata | +0.95 [+0.47, +1.38] | +1.97 [+1.50, +2.47] | -1.02 [-1.74, -0.38] |
| TRIBE v2 | V-JEPA 2 | -0.03 [-0.33, +0.26] | -0.33 [-0.63, -0.02] | +0.30 [-0.12, +0.73] |
| MASSVIS metadata | V-JEPA 2 | -0.98 [-1.44, -0.52] | -2.30 [-2.80, -1.80] | +1.31 [+0.67, +2.04] |

The smallest MAE came from V-JEPA 2 in A, V-JEPA 2 in B, and TRIBE v2 overall.

Source composition, the supplied human annotations, and the chosen model inputs and readout can all affect the differences in this internal MASSVIS evaluation. The TRIBE and standalone V-JEPA 2 pipelines differ in encoder inputs and pooling as well as cortical supervision, so their MAE contrast compares the full representations.

## Corner-cell composition

Each percentage uses the total count in its cell. Chart types can overlap.

![Counts and dataset source composition by IVC and PC](cell_composition.png)

| Held-out cell | Government | Infographic | News | Science | Bar chart | Map | Non-white background | Multi-panel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Low IVC / High PC | 10/566 (1.8%) | 148/566 (26.1%) | 4/566 (0.7%) | 404/566 (71.4%) | 234/566 (41.3%) | 35/566 (6.2%) | 122/566 (21.6%) | 472/566 (83.4%) |
| High IVC / Low PC | 54/684 (7.9%) | 172/684 (25.1%) | 451/684 (65.9%) | 7/684 (1.0%) | 302/684 (44.2%) | 101/684 (14.8%) | 586/684 (85.7%) | 280/684 (40.9%) |
| Low IVC / Low PC | 337/572 (58.9%) | 79/572 (13.8%) | 73/572 (12.8%) | 83/572 (14.5%) | 201/572 (35.1%) | 41/572 (7.2%) | 83/572 (14.5%) | 175/572 (30.6%) |
| High IVC / High PC | 2/685 (0.3%) | 89/685 (13.0%) | 22/685 (3.2%) | 572/685 (83.5%) | 262/685 (38.2%) | 48/685 (7.0%) | 135/685 (19.7%) | 587/685 (85.7%) |

### All cell counts

| IVC | Low PC | Middle PC | High PC |
|---|---:|---:|---:|
| Low | 572 | 790 | 566 |
| Middle | 664 | 590 | 666 |
| High | 684 | 562 | 685 |

## Inputs and model fitting

The MASSVIS selection contained 5,800 published images. The shared cohort covered 5,779 images and 5,779 stimulus identities. 21 exact-hash duplicate records were excluded. 0 images had missing inputs. The cohort used the documented source-image recovery for 4259.png. PC was checked against ten ratings per image.

- TRIBE v2 used 20,484 predicted onset values from the verified Pad response receipts.
- Metadata used 33 published fields and source indicators. Exact input columns were chart_count, chart_types_count, quantitative, categorical, color_count, area, bar, circle, diagram, distribution, grid_or_matrix, line, map, point, table, text, trees_or_networks, no_text, axes_labels, axes_text, titles, annotations, captions, legend_text, legend_title, text_only, black_and_white, background_color, multi_panel, source_G, source_I, source_N, source_S.
- V-JEPA 2 used 1,408 frozen features from facebook/vjepa2-vitg-fpc64-256 revision 875c192b7b704b87d1e1d99345769632dd5f739a. The encoder processed one tubelet made from two copies of the first decoded frame of each archived Pad clip. Spatial mean pooling used the final normalized encoder output, with bfloat16 inference and float32 pooling. The cached TRIBE encoder uses 64 repeated frames and multiple layers.

Every feature source used a training-only per-feature standard scaler and a float64 Ridge readout with an intercept, fixed alpha 100 and the Cholesky solver. Models used the same four training folds and one test fold in each round. The grouping measure supplied evaluation cutoffs only. Training-fold 1/3 and 2/3 quantiles define the cutoffs. Values tied at a cutoff belong to the middle tertile. Fold assignment and bootstrap used seed 42.

| Fold | Train | Test | IVC lower | IVC upper | PC lower | PC upper |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,623 | 1,156 | -3.427064921 | -2.672074435 | 39.4 | 61.9 |
| 2 | 4,623 | 1,156 | -3.428859867 | -2.659642767 | 39.2 | 62.13333333 |
| 3 | 4,623 | 1,156 | -3.430945567 | -2.688894876 | 39.3 | 61.8 |
| 4 | 4,623 | 1,156 | -3.432167249 | -2.658685264 | 39.4 | 62.2 |
| 5 | 4,624 | 1,155 | -3.428853871 | -2.661549041 | 39.4 | 61.6 |

## Verification and reproducibility

Train and test stimulus identities were disjoint in all folds. Every eligible image had one finite held-out prediction per feature source. The nine counts summed to the full cohort. Cell and group paired differences matched the differences between their MAEs. Predictions were written before assigning the held-out cells.

The PDF figures are available for export. [Held-out MAE](held_out_mae.pdf), [paired differences](paired_differences.pdf), and [cell composition](cell_composition.pdf).

From the repository root, run `.venv/bin/python -B VSS-study/scripts/compare_sources.py --metric ivc`. If the embedding cache needs to be created, first run `.venv/bin/python -B VSS-study/scripts/extract_vjepa2.py --mode pad`. The extractor uses CUDA and verifies the local checkpoint and Pad clip checksums.

| Input | SHA-256 |
|---|---|
| `asset/run/tribe/outputs/massvis_all/selection.json` | `648949592512ff960aa3bce2e50cd9a881588ea2407774969885a80e3d58866e` |
| `asset/data/massvis/annotations/output/ivc.csv` | `2eeab704947352c1a5267fcc25fd29683381c0988bceedb09c664fbd1934caf3` |
| `asset/data/massvis/annotations/source/annotations.csv` | `1cf37d004ae2d18e9f9d4748390d6af314205f87e667a7f6df3e71b5a55ab6c9` |
| `asset/data/massvis/annotations/source/ratings.csv` | `2723d3344c7c613d4d78cf7b25f0de72c5c76e9b8ff7e6672b132d2cab4124b5` |
| `asset/data/massvis/annotations/output/report.json` | `cbd074da7bc82e136a7e5cd027ab03d6c9c987cc577e95580b4ed715b4aaf31f` |
| `VSS-study/outputs/source-comparison/IVC/vjepa2_embeddings.npz` | `76ceb46b13c49480ace6b236d9a8ef3c498a0e416f783e729959688ab5cdf69e` |
| `VSS-study/outputs/source-comparison/IVC/vjepa2_provenance.json` | `7fafbd098cedfae19ec084c3533f3483d9efcd55468ddbd56e1b311fdc935268` |
