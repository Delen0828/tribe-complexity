# MASSVIS Pad held-out prediction study

The equal-cell-weight A−B gain contrast was **-1.08 PC points** (95% stimulus bootstrap interval **-1.83 to -0.30**). TRIBE improved more over IVC in B than in A. Across all 5,779 images, IVC MAE was 18.01 and TRIBE MAE was 8.20 PC points (gain +9.81).

## Inputs and model fitting

The Pad selection contained 5,800 published image IDs. 21 exact source-hash duplicates were excluded by retaining the lowest image index per hash before reading the scores. 0 images had missing inputs (none). The common evaluation set comprised 5,779 images across 5,779 stimulus identities. The published PC mean was checked against ten individual ratings per image on the 0–100 scale. The input and exclusion audits are in [missing_inputs.csv](missing_inputs.csv) and [duplicate_exclusions.csv](duplicate_exclusions.csv).

Identity matching used the selection’s original source hashes, the 6 documented filename aliases and pixel-identical 375 × 375 Pad renders of the verified cached images. After source-hash deduplication, 0 identities had multiple eligible images. Identity matching covered documented and exact matches. The repository’s documented recovered Pad inputs were used for `4259.png`. For these records, the Pad IVC table is keyed to the original source hash and the response receipt is keyed to the recovered image hash. The repository recovery record links the two digests. The analysis uses the existing Pad IVC scores as supplied.

The experiment used one shuffled five-fold split of numerically sorted unique stimulus identities (seed 42). Each model was fit from scratch on all four training folds. The IVC model was ordinary least squares with an intercept and one continuous Pad IVC feature. The TRIBE model used the 20,484 predicted vertex values at stimulus onset, standardized per vertex using training means and population standard deviations, followed by Ridge with an intercept and alpha = 100 (Cholesky solver, float64 fitting). Model outputs were continuous PC predictions without clipping. The split and held-out predictions were saved before assigning evaluation cells.

## Fold-specific cutoffs

The training-fold 1/3 and 2/3 quantiles used linear interpolation. Held-out values strictly below the lower cutoff were low and values strictly above the upper cutoff were high. All other values, including ties at either cutoff, were middle.

| Fold | Training images | Test images | IVC lower | IVC upper | PC lower | PC upper |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,623 | 1,156 | -3.427064921 | -2.672074435 | 39.4 | 61.9 |
| 2 | 4,623 | 1,156 | -3.428859867 | -2.659642767 | 39.2 | 62.13333333 |
| 3 | 4,623 | 1,156 | -3.430945567 | -2.688894876 | 39.3 | 61.8 |
| 4 | 4,623 | 1,156 | -3.432167249 | -2.658685264 | 39.4 | 62.2 |
| 5 | 4,624 | 1,155 | -3.428853871 | -2.661549041 | 39.4 | 61.6 |

## Held-out performance

Each cell gives every image equal weight. IVC IQR is shown as Q1–Q3. MAE and gain are in PC rating points. Gain is IVC absolute error minus TRIBE absolute error.

| Group | Held-out cell | Images | IVC median | IVC IQR (Q1–Q3) | IVC MAE | TRIBE MAE | Mean gain |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Low IVC / High PC | 566 | -3.7627 | -3.9805 to -3.5863 | 22.35 | 9.93 | +12.43 |
| A | High IVC / Low PC | 684 | -2.1519 | -2.4229 to -1.7659 | 24.56 | 8.44 | +16.12 |
| B | Low IVC / Low PC | 572 | -3.7826 | -3.9998 to -3.6078 | 23.92 | 9.45 | +14.48 |
| B | High IVC / High PC | 685 | -2.0659 | -2.4003 to -1.6072 | 24.88 | 8.65 | +16.23 |

| Population | IVC MAE | TRIBE MAE | Mean gain |
|---|---:|---:|---:|
| A, equal-weight cells | 23.46 | 9.18 | +14.28 |
| B, equal-weight cells | 24.40 | 9.05 | +15.35 |
| All nine cells, equal-weight images | 18.01 | 8.20 | +9.81 |

TRIBE’s equal-cell-weight MAE in A minus its MAE in B was **+0.13 PC points**. The primary interval used 2,000 bootstrap draws with replacement from all held-out stimulus identities (NumPy PCG64, seed 42). Each draw kept every sampled identity’s records and both predictions together, then recomputed the four corner-cell mean gains and the equal-weight A−B contrast. The 2.5th and 97.5th percentiles describe sampling variation conditional on the saved predictions.

### All evaluation cells

| IVC level | Low PC | Middle PC | High PC |
|---|---:|---:|---:|
| Low IVC | 572 | 790 | 566 |
| Middle IVC | 664 | 590 | 666 |
| High IVC | 684 | 562 | 685 |

## Corner-cell composition

Every percentage uses the total number of images in its cell as the denominator. Source is the published MASSVIS source category. Chart types can overlap.

| Group | Held-out cell | Government | Infographic | News | Science | Bar chart | Map | Non-white background | Multi-panel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Low IVC / High PC | 10/566 (1.8%) | 148/566 (26.1%) | 4/566 (0.7%) | 404/566 (71.4%) | 234/566 (41.3%) | 35/566 (6.2%) | 122/566 (21.6%) | 472/566 (83.4%) |
| A | High IVC / Low PC | 54/684 (7.9%) | 172/684 (25.1%) | 451/684 (65.9%) | 7/684 (1.0%) | 302/684 (44.2%) | 101/684 (14.8%) | 586/684 (85.7%) | 280/684 (40.9%) |
| B | Low IVC / Low PC | 337/572 (58.9%) | 79/572 (13.8%) | 73/572 (12.8%) | 83/572 (14.5%) | 201/572 (35.1%) | 41/572 (7.2%) | 83/572 (14.5%) | 175/572 (30.6%) |
| B | High IVC / High PC | 2/685 (0.3%) | 89/685 (13.0%) | 22/685 (3.2%) | 572/685 (83.5%) | 262/685 (38.2%) | 48/685 (7.0%) | 135/685 (19.7%) | 587/685 (85.7%) |

Science had the largest spread among source shares, from 1.0% in High IVC / Low PC to 83.5% in High IVC / High PC. Bar charts ranged from 35.1% to 44.2%, with their highest share in High IVC / Low PC. Maps ranged from 6.2% to 14.8%, with their highest share in High IVC / Low PC.

## Interpretation

TRIBE’s mean gain in A was +12.43 points for low IVC / high PC and +16.12 points for high IVC / low PC. Across the two B cells, its equal-weight gain was +15.35 points. Selection into A used disagreement between IVC and the observed rating extremes, which can give the IVC baseline more room to improve. The primary contrast describes error differences for these observed MASSVIS groups. Source style, layout and image properties omitted by IVC can contribute. The full-dataset plots motivated the hypothesis, making this an internal cross-validated evaluation on MASSVIS.

## Verification and reproducibility

Training and test identities were disjoint in every fold. Every eligible image had one finite held-out prediction per model. The nine cell counts summed to the full evaluation count, and each cell’s mean gain matched IVC MAE minus TRIBE MAE.

Run `.venv/bin/python -B VSS-study/scripts/run_experiment.py` from the repository root. This run used Python 3.12.3, NumPy 2.2.6, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.9.1. The stimulus images and NPZ files were verified against their SHA-256 records.

| Input | SHA-256 |
|---|---|
| `asset/run/tribe/outputs/massvis_all/selection.json` | `648949592512ff960aa3bce2e50cd9a881588ea2407774969885a80e3d58866e` |
| `asset/data/massvis/annotations/output/ivc.csv` | `2eeab704947352c1a5267fcc25fd29683381c0988bceedb09c664fbd1934caf3` |
| `asset/data/massvis/annotations/source/annotations.csv` | `1cf37d004ae2d18e9f9d4748390d6af314205f87e667a7f6df3e71b5a55ab6c9` |
| `asset/data/massvis/annotations/source/ratings.csv` | `2723d3344c7c613d4d78cf7b25f0de72c5c76e9b8ff7e6672b132d2cab4124b5` |
| `asset/data/massvis/annotations/output/report.json` | `cbd074da7bc82e136a7e5cd027ab03d6c9c987cc577e95580b4ed715b4aaf31f` |
