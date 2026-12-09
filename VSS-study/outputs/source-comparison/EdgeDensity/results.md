# MASSVIS feature-source comparison with edge density

With Fit preprocessing, overall MAE across 5,779 held-out images was 8.14 for TRIBE v2, 9.87 for MASSVIS metadata, 8.26 for V-JEPA 2, in perceived-complexity (PC) points.

## Held-out MAE

MAE is the mean absolute difference from the published human rating on the 0–100 scale. In group A, edge density is low and PC is high, or the reverse. In group B, both measures are low or both are high. A and B give their two corners equal weight. Overall gives every held-out image equal weight.

![Held-out MAE for the three feature sources with Fit preprocessing](held_out_mae.png)

| Population | Images | TRIBE v2 | MASSVIS metadata | V-JEPA 2 |
|---|---:|---:|---:|---:|
| Low Edge density / High PC | 264 | 11.58 | 9.74 | 10.79 |
| High Edge density / Low PC | 237 | 12.09 | 11.86 | 10.96 |
| Low Edge density / Low PC | 1,169 | 7.51 | 9.99 | 7.42 |
| High Edge density / High PC | 846 | 8.41 | 11.92 | 8.75 |
| A | 501 | 11.83 | 10.80 | 10.87 |
| B | 2,015 | 7.96 | 10.95 | 8.09 |
| Overall | 5,779 | 8.14 | 9.87 | 8.26 |

| Feature source | MAE in A minus MAE in B (95% interval) |
|---|---:|
| TRIBE v2 | +3.87 [+3.12, +4.66] |
| MASSVIS metadata | -0.16 [-1.04, +0.71] |
| V-JEPA 2 | +2.79 [+2.06, +3.57] |

## Paired differences

Each comparison subtracts the first source’s absolute error from the second’s on the same images. Positive differences favor the first source in that group. A positive A−B difference means the first source has a larger relative advantage in A. Brackets show pointwise 95% intervals from 2,000 shared stimulus-identity bootstrap draws, conditional on the saved predictions.

![Paired error differences and 95% intervals with Fit preprocessing](paired_differences.png)

| First source | Second source | A (95% interval) | B (95% interval) | A−B (95% interval) |
|---|---|---:|---:|---:|
| TRIBE v2 | MASSVIS metadata | -1.03 [-1.82, -0.32] | +3.00 [+2.64, +3.37] | -4.03 [-4.92, -3.19] |
| TRIBE v2 | V-JEPA 2 | -0.96 [-1.49, -0.42] | +0.13 [-0.12, +0.37] | -1.09 [-1.66, -0.49] |
| MASSVIS metadata | V-JEPA 2 | +0.08 [-0.71, +0.90] | -2.87 [-3.27, -2.49] | +2.95 [+2.06, +3.86] |

The smallest MAE came from MASSVIS metadata in A, TRIBE v2 in B, and TRIBE v2 overall.
The TRIBE v2 and metadata ranking reverses across the two groups. The two group-specific intervals lie on opposite sides of zero.
The interval for the difference between metadata and V-JEPA 2 in A includes zero.

Source composition, the supplied human annotations, and the chosen model inputs and readout can all affect the differences in this internal MASSVIS evaluation. The TRIBE and standalone V-JEPA 2 pipelines differ in encoder inputs and pooling as well as cortical supervision, so their MAE contrast compares the full representations.
The IVC comparison uses Pad preprocessing and IVC grouping. Differences between the reports combine the change in preprocessing with the change in the grouping measure. [IVC comparison](../IVC/results.md)

## Corner-cell composition

Each percentage uses the total count in its cell. Chart types can overlap.

![Counts and dataset source composition by Edge density and PC](cell_composition.png)

| Held-out cell | Government | Infographic | News | Science | Bar chart | Map | Non-white background | Multi-panel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Low Edge density / High PC | 5/264 (1.9%) | 26/264 (9.8%) | 4/264 (1.5%) | 229/264 (86.7%) | 76/264 (28.8%) | 6/264 (2.3%) | 30/264 (11.4%) | 195/264 (73.9%) |
| High Edge density / Low PC | 28/237 (11.8%) | 148/237 (62.4%) | 56/237 (23.6%) | 5/237 (2.1%) | 72/237 (30.4%) | 38/237 (16.0%) | 176/237 (74.3%) | 132/237 (55.7%) |
| Low Edge density / Low PC | 472/1,169 (40.4%) | 114/1,169 (9.8%) | 497/1,169 (42.5%) | 86/1,169 (7.4%) | 535/1,169 (45.8%) | 106/1,169 (9.1%) | 534/1,169 (45.7%) | 362/1,169 (31.0%) |
| High Edge density / High PC | 3/846 (0.4%) | 198/846 (23.4%) | 34/846 (4.0%) | 611/846 (72.2%) | 362/846 (42.8%) | 72/846 (8.5%) | 213/846 (25.2%) | 738/846 (87.2%) |

### All cell counts

| Edge density | Low PC | Middle PC | High PC |
|---|---:|---:|---:|
| Low | 1169 | 496 | 264 |
| Middle | 514 | 600 | 807 |
| High | 237 | 846 | 846 |

## Inputs and model fitting

The MASSVIS selection contained 5,800 published images. The shared cohort covered 5,779 images and 5,779 stimulus identities. 21 exact-hash duplicate records were excluded. 0 images had missing inputs. The cohort used the documented source-image recovery for 4259.png. PC was checked against ten ratings per image.

- TRIBE v2 used 20,484 predicted onset values from the verified Fit response receipts.
- Metadata used 33 published fields and source indicators. Exact input columns were chart_count, chart_types_count, quantitative, categorical, color_count, area, bar, circle, diagram, distribution, grid_or_matrix, line, map, point, table, text, trees_or_networks, no_text, axes_labels, axes_text, titles, annotations, captions, legend_text, legend_title, text_only, black_and_white, background_color, multi_panel, source_G, source_I, source_N, source_S.
- V-JEPA 2 used 1,408 frozen features from facebook/vjepa2-vitg-fpc64-256 revision 875c192b7b704b87d1e1d99345769632dd5f739a. The encoder processed one tubelet made from two copies of the first decoded frame of each archived Fit clip. Spatial mean pooling used the final normalized encoder output, with bfloat16 inference and float32 pooling. The cached TRIBE encoder uses 64 repeated frames and multiple layers.
- Canny edge density is the fraction of pixels marked as edges in the center 256 × 256 crop of the decoded Fit frame. The crop contains the source image resized directly to a square. Canny used grayscale intensities on the 0–1 scale, Gaussian sigma 1 pixel, and fixed thresholds 0.10 and 0.20. The edge-density cutoffs below are fractions.
- Stimulus identities retain the archived alias and Pad render links. Matching Fit crops and recovered source hashes also link identities before fold assignment.

Every feature source used a training-only per-feature standard scaler and a float64 Ridge readout with an intercept, fixed alpha 100 and the Cholesky solver. Models used the same four training folds and one test fold in each round. The grouping measure supplied evaluation cutoffs only. Training-fold 1/3 and 2/3 quantiles define the cutoffs. Values tied at a cutoff belong to the middle tertile. Fold assignment and bootstrap used seed 42.

| Fold | Train | Test | Edge density lower | Edge density upper | PC lower | PC upper |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,623 | 1,156 | 0.1146240234 | 0.1565907796 | 39.4 | 61.9 |
| 2 | 4,623 | 1,156 | 0.1153157552 | 0.1567382812 | 39.2 | 62.13333333 |
| 3 | 4,623 | 1,156 | 0.1141459147 | 0.1561635335 | 39.3 | 61.8 |
| 4 | 4,623 | 1,156 | 0.114054362 | 0.1566060384 | 39.4 | 62.2 |
| 5 | 4,624 | 1,155 | 0.1154327393 | 0.157623291 | 39.4 | 61.6 |

## Verification and reproducibility

Train and test stimulus identities were disjoint in all folds. Every eligible image had one finite held-out prediction per feature source. The nine counts summed to the full cohort. Cell and group paired differences matched the differences between their MAEs. Predictions were written before assigning the held-out cells.

The PDF figures are available for export. [Held-out MAE](held_out_mae.pdf), [paired differences](paired_differences.pdf), and [cell composition](cell_composition.pdf).

From the repository root, run `.venv/bin/python -B VSS-study/scripts/compare_sources.py --metric edge-density`. If the embedding cache needs to be created, first run `.venv/bin/python -B VSS-study/scripts/extract_vjepa2.py --mode fit`. The extractor uses CUDA and verifies the local checkpoint and Fit clip checksums.

| Input | SHA-256 |
|---|---|
| `asset/run/tribe/outputs/massvis_all/selection.json` | `648949592512ff960aa3bce2e50cd9a881588ea2407774969885a80e3d58866e` |
| `asset/data/massvis/annotations/source/annotations.csv` | `1cf37d004ae2d18e9f9d4748390d6af314205f87e667a7f6df3e71b5a55ab6c9` |
| `asset/data/massvis/annotations/source/ratings.csv` | `2723d3344c7c613d4d78cf7b25f0de72c5c76e9b8ff7e6672b132d2cab4124b5` |
| `VSS-study/outputs/source-comparison/IVC/folds.csv` | `ec2eb0423805c442d618fbf04f73531a41a0fd88ad812fa12561fc813554195e` |
| `run/tribe/prepared/massvis_fit/prepared.json` | `8eb53a7d235d0e229beb87ce42ddaf87b961491aad9ae1abe21001aae6228bb8` |
| `run/tribe/outputs/massvis_fit/responses.json` | `386756a11ce33484f845f2dbe15235fe1cbca67d6c0641569fd0f9c6444ec870` |
| `asset/run/tribe/outputs/complexity_comparison/recovered/4259.json` | `dfa33e458a1c9e43b9e270814d24e88e102f20857aed3ee131effdbf191097a4` |
| `run/tribe/cache/vss-study/fit/vjepa2_embeddings.npz` | `34107251210ab5640aec3fbcbc62a0091b1abcc408d7b797d7a85c2c71c3437a` |
| `run/tribe/cache/vss-study/fit/vjepa2_provenance.json` | `90f637426b5db9e17bb09a695f9293e9009d8fae6c3f807344fcbbb7203fe3f2` |
