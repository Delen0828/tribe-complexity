"""Render the MASSVIS frequency study figures and report."""
import matplotlib

matplotlib.use('Agg')

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from prepare_frequency_ablation import BANDS, CONDITIONS, EXAMPLES, INPUT_SIZE, ROOT, TARGET_RMS
from stimulus_brain._io import atomic_output, read_json

LABELS = {'original': 'Original', 'high': 'High frequency', 'low': 'Low frequency'}
COLORS = {'original': '#26384c', 'high': '#972d50', 'low': '#146e73'}


def configure_plot():
    plt.rcParams.update({
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.labelcolor': '#243247',
        'axes.titleweight': 'bold', 'axes.titlesize': 11,
        'axes.edgecolor': '#7d8995', 'axes.facecolor': '#fafbfd',
        'xtick.color': '#344052', 'ytick.color': '#344052',
        'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': '#223148',
        'figure.facecolor': '#ffffff', 'savefig.facecolor': '#ffffff',
    })


def save(figure, directory, name):
    for extension in ('png', 'pdf'):
        with atomic_output(directory / f'{name}.{extension}', 'wb') as handle:
            figure.savefig(handle, format=extension, dpi=170, bbox_inches='tight', pad_inches=0.16)
    plt.close(figure)


def density_legend(figure, axes, meshes):
    peak = max(mesh.get_array().max() for mesh in meshes)
    for mesh in meshes:
        mesh.set_clim(1, max(2, peak))
    figure.colorbar(meshes[0], ax=axes, label='Images per hexagon', shrink=.81)


def parity_plot(frame, summary, destination):
    predictions = frame[[f'{name}_prediction' for name in CONDITIONS]].to_numpy()
    lo = int(np.floor(min(0, predictions.min()) / 10) * 10)
    hi = int(np.ceil(max(100, predictions.max()) / 10) * 10)
    figure, axes = plt.subplots(1, 3, figsize=(11.4, 3.75), layout='constrained', sharey=True)
    meshes = []
    for axis, name in zip(axes, CONDITIONS):
        meshes.append(axis.hexbin(frame['observed_pc'], frame[f'{name}_prediction'],
                                  gridsize=30, extent=(0, 100, lo, hi), mincnt=1,
                                  cmap='viridis', norm=LogNorm(), linewidths=0))
        axis.plot([0, 100], [0, 100], color='#456079', ls='--', lw=0.9)
        row = summary.loc[name]
        axis.set_title(f'{LABELS[name]}\nMAE {row.mae:.1f}  ·  $R^2$ {row.r2:.2f}', loc='left', pad=9)
        axis.set(xlim=(0, 100), ylim=(lo, hi), xticks=[0, 25, 50, 75, 100])
    density_legend(figure, axes, meshes)
    figure.supylabel('Ridge-predicted complexity')
    figure.supxlabel('Published perceived complexity of the original image')
    save(figure, destination, 'predicted_vs_rated')


def paired_prediction_plot(frame, destination, *, name='predicted_vs_original', title=None):
    predictions = frame[[f'{name}_prediction' for name in CONDITIONS]].to_numpy()
    limits = (np.floor(predictions.min() / 20) * 20, np.ceil(predictions.max() / 20) * 20)
    original = frame['original_prediction']
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), layout='constrained',
                               sharex=True, sharey=True)
    for axis, band in zip(axes, BANDS):
        perturbed = frame[f'{band}_prediction']
        change = (perturbed - original).mean()
        axis.scatter(original, perturbed, color=COLORS[band], s=8, alpha=.22,
                     linewidths=0, rasterized=True)
        axis.plot(limits, limits, color='#456079', ls='--', lw=1, label='No change')
        axis.set(xlim=limits, ylim=limits, aspect='equal')
        axis.set_title(f'{LABELS[band]}\nMean change {change:+.1f} points', loc='left', pad=9)
        axis.grid(color='#d9e0e8', linewidth=.6)
        axis.set_axisbelow(True)
    axes[0].legend(loc='lower right', frameon=False)
    if title:
        figure.suptitle(title)
    figure.supylabel('Prediction for the same chart with noise (points)')
    figure.supxlabel('Prediction for the original chart (points)')
    save(figure, destination, name)


def paired_prediction_edge_density_plot(frame, destination):
    original = frame['original_prediction'].to_numpy()
    edge_density = frame['original_edge_density'].to_numpy() * 100
    scores = frame[[f'{name}_prediction' for name in CONDITIONS]].to_numpy()
    xlim = (0, max(40, 5 * np.ceil(edge_density.max() / 5)))
    ylim = (min(-20, scores.min() - 1), max(120, scores.max() + 1))
    clean_color, increase_color, decrease_color = '#344457', '#187547', '#bb343b'
    figure, axes = plt.subplots(2, 1, figsize=(10.8, 11.2), layout='constrained',
                               sharex=True, sharey=True)
    x = np.repeat(edge_density[:, None], 2, axis=1)
    for axis, name in zip(axes, BANDS):
        perturbed = frame[f'{name}_prediction'].to_numpy()
        y = np.column_stack((original, perturbed))
        segments = np.stack((x, y), axis=-1)
        increase = perturbed > original
        decrease = perturbed < original
        for mask, color, opacity, zorder in (
            (increase, increase_color, .05, 2),
            (decrease, decrease_color, .13, 3),
        ):
            axis.add_collection(LineCollection(segments[mask], colors=color, linewidths=.55,
                                               alpha=opacity, zorder=zorder, rasterized=True))
        axis.scatter(edge_density, original, color=clean_color, s=5, alpha=.36,
                     linewidths=0, rasterized=True)
        axis.set(xlim=xlim, ylim=ylim)
        axis.set_box_aspect(.5)
        axis.set_title(LABELS[name], loc='left', pad=8)
        axis.grid(color='#d9e0e8', linewidth=.6)
        axis.set_axisbelow(True)
    figure.legend(handles=[
        Line2D([], [], color=clean_color, marker='o', linestyle='none', markersize=4,
               label='Original prediction'),
        Line2D([], [], color=increase_color, label='Increase'),
        Line2D([], [], color=decrease_color, label='Decrease'),
    ], loc='outside upper center', ncols=3, frameon=False)
    figure.supylabel('Predicted complexity (points)')
    figure.supxlabel('Original Canny edge density (%)')
    save(figure, destination, 'paired_prediction_edge_density')


def shifts_plot(frame, destination):
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), layout='constrained')
    cutoffs = np.linspace(0, 100, 11)
    bins = np.clip(np.searchsorted(cutoffs, frame['observed_pc'], side='right') - 1, 0, 9)
    for name in ('high', 'low'):
        color = COLORS[name]
        shift = frame[f'{name}_shift'].to_numpy()
        ordered = np.sort(shift)
        axes[0].plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered),
                     color=color, lw=2.2, label=LABELS[name])
        q = np.array([np.quantile(shift[bins == i], [.1, .5, .9])
                      if np.any(bins == i) else [np.nan] * 3 for i in range(10)])
        centers = (cutoffs[1:] + cutoffs[:-1]) / 2
        axes[1].fill_between(centers, q[:, 0], q[:, 2], color=color, alpha=0.15)
        axes[1].plot(centers, q[:, 1], color=color, lw=2.2, marker='o', ms=4)
    axes[0].axvline(0, color='#89939b', lw=.8)
    axes[0].axhline(.5, color='#89939b', lw=.8, ls=':')
    axes[0].set(title='Distribution of paired changes',
                xlabel='Perturbed prediction − original prediction (points)',
                ylabel='Fraction of images at or below change', ylim=(0, 1.01))
    axes[0].legend(frameon=False, loc='lower right')
    axes[1].axhline(0, color='#89939b', lw=.8)
    axes[1].set(title='Change by original human rating',
                xlabel='Published rating (10-point bins)',
                ylabel='Median change and 10th–90th percentile (points)')
    save(figure, destination, 'paired_shifts')


def edges_plot(frame, edges, destination):
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 3.85), layout='constrained', sharex=True, sharey=True)
    delta_edges = frame[['high_delta_edges_pp', 'low_delta_edges_pp']].to_numpy()
    shifts = frame[['high_shift', 'low_shift']].to_numpy()
    xmin = min(-5, np.floor(delta_edges.min() / 5) * 5)
    xmax = max(10, np.ceil(delta_edges.max() / 5) * 5)
    ymin = min(-10, np.floor(shifts.min() / 10) * 10)
    ymax = max(10, np.ceil(shifts.max() / 10) * 10)
    meshes = []
    for axis, name in zip(axes, ('high', 'low')):
        meshes.append(axis.hexbin(frame[f'{name}_delta_edges_pp'], frame[f'{name}_shift'], gridsize=38,
                                  extent=(xmin, xmax, ymin, ymax), mincnt=1, cmap='viridis',
                                  norm=LogNorm(), linewidths=0))
        axis.axvline(0, color='#89939b', lw=.8)
        axis.axhline(0, color='#89939b', lw=.8)
        axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
        r = edges.loc[name, 'pearson_edge_delta_vs_pc_shift']
        axis.set_title(f'{LABELS[name]}  ·  Pearson $r$ = {r:+.2f}', loc='left')
    density_legend(figure, axes, meshes)
    figure.supxlabel('Change in Canny edge density (percentage points)')
    figure.supylabel('Change in predicted complexity (points)')
    save(figure, destination, 'edge_density_vs_shift')


def example_plot(frame, destination, data):
    available = set(frame['index'])
    ids = [i for i in EXAMPLES if i in available]
    if not ids:
        return
    headings = {'original': LABELS['original']}
    for name, (lower, upper) in BANDS.items():
        headings[name] = f'{LABELS[name]} · {lower * INPUT_SIZE:.1f}–{upper * INPUT_SIZE:.1f} cycles'
    figure, axes = plt.subplots(len(ids), 3, figsize=(10.8, 2.2 * len(ids)),
                               layout='constrained', squeeze=False)
    figure.suptitle(f'Model inputs at {INPUT_SIZE} × {INPUT_SIZE} pixels', fontsize=10)
    for i, (index, row) in enumerate(zip(ids, axes)):
        scores = frame.loc[frame['index'] == index].iloc[0]
        receipt = read_json(data / 'receipts' / f'{index}.json')
        for axis, name in zip(row, CONDITIONS):
            with Image.open(data / receipt[name]['image']) as picture:
                axis.imshow(picture, interpolation='nearest')
            axis.set_axis_off()
            points = scores[f'{name}_prediction']
            caption = (f'{index}.png  ·  Rating {scores.observed_pc:.1f}  ·  Predicted {points:.1f}'
                       if name == 'original' else f'Predicted {points:.1f}  ({scores[f"{name}_shift"]:+.1f})')
            title = f'{headings[name]}\n{caption}' if i == 0 else caption
            axis.set_title(title, fontsize=9, color=COLORS[name], loc='center')
    save(figure, destination, 'stimulus_examples')


def values_table(summary):
    lines = [
        '| Input | MAE | RMSE | R² | Pearson r | Spearman ρ | Mean signed error |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, v in summary.iterrows():
        lines.append(f'| {LABELS[name]} | {v.mae:.2f} | {v.rmse:.2f} | {v.r2:.3f} | '
                     f'{v.pearson:.3f} | {v.spearman:.3f} | {v.bias:+.2f} |')
    return '\n'.join(lines)


def contrasts_table(pairs):
    names = {'mean_prediction_difference': 'Mean signed prediction difference',
             'mean_abs_prediction_difference': 'Mean absolute prediction difference',
             'delta_mae': 'Change in MAE against original ratings'}
    lines = ['| Contrast | Statistic | Points | 95% CI |', '|---|---|---:|---:|']
    for r in pairs.itertuples():
        lines.append(f'| {LABELS[r.first]} − {LABELS[r.second].lower()} | {names[r.measure]} | '
                     f'{r.points:+.2f} | [{r.lower_95:+.2f}, {r.upper_95:+.2f}] |')
    return '\n'.join(lines)


def manipulation_table(edges):
    lines = ['| Input | Canny edge density | Edge-density change | Residual RMS luminance | '
             'Residual power above 0.06 cycles/pixel | Edge-only MAE |',
             '|---|---:|---:|---:|---:|---:|']
    for name, e in edges.iterrows():
        change = f'{e.mean_canny_delta_pp:+.2f} pp' if name != 'original' else '—'
        rms = f'{e.mean_luma_rms:.3f}' if name != 'original' else '—'
        power = f'{e.mean_power_above_0_06:.1%}' if name != 'original' else '—'
        lines.append(f'| {LABELS[name]} | {e.mean_canny_density_pct:.2f}% | {change} | '
                     f'{rms} | {power} | {e.edge_only_mae:.2f} |')
    return '\n'.join(lines)


def write_report(frame, summary, pairs, edges, groups, precision, destination, *, data, mode, partial):
    configure_plot()
    parity_plot(frame, summary, destination)
    paired_prediction_plot(frame, destination)
    paired_prediction_edge_density_plot(frame, destination)
    shifts_plot(frame, destination)
    edges_plot(frame, edges, destination)
    example_plot(frame, destination, data)
    high = summary.loc['high']
    low = summary.loc['low']
    original = summary.loc['original']
    difference = pairs.query("first == 'high' and second == 'low' and measure == 'delta_mae'").iloc[0]
    high_edge = edges.loc['high']
    low_edge = edges.loc['low']
    count = f'The study evaluated {len(frame):,} matched image sets.'
    if partial:
        count = f'**Interim results for {len(frame):,} of 5,800 matched image sets.**'
    precision_pc = precision['ridge_mixed_vs_fp32_shift'].abs().max()
    by_rating = groups.pivot(index='group', columns='condition', values='mean_shift')
    geometry = {
        'fit': 'Fit stretches each chart to fill the square model input.',
        'pad': 'Pad preserves each chart’s aspect ratio and centers it on white. Noise also covers the padding.',
    }[mode]
    pad_audit = (' Clean Pad predictions reproduced the previous decoder on the 5,779 representatives.'
                 if mode == 'pad' else '')
    report = f"""# MASSVIS spatial-frequency ablation · {mode.title()}

{count} The clean-image TRIBE Ridge decoder had an MAE of **{original.mae:.2f}** complexity points. MAE reached **{high.mae:.2f}** under high-frequency noise and **{low.mae:.2f}** under low-frequency noise. The mean absolute prediction shifts from the same clean image were **{high.mean_abs_shift:.2f}** and **{low.mean_abs_shift:.2f}** points, respectively. High minus low MAE was **{difference.points:+.2f}** points (95% paired bootstrap CI **{difference.lower_95:+.2f} to {difference.upper_95:+.2f}**).

All errors use the published mean human rating of the *original* chart. The study measured human ratings for clean stimuli. The noise data measure the decoder’s sensitivity to a changed input, and the image examples document reading interference qualitatively. [MASSVIS rating study](https://doi.org/10.1145/3706599.3719983)

## Accuracy and paired changes

{values_table(summary)}

![Predicted against rated perceived complexity in all conditions](predicted_vs_rated.png)

Each point below pairs the predictions for the original and perturbed versions of the same held-out chart. The dashed diagonal marks zero change. Points above it show an increase.

![Same-image prediction pairs for original versus high- and low-frequency noise](predicted_vs_original.png)

Each dot marks the original prediction at the image’s original Canny edge density. The line extends to the noisy prediction, in green for an increase or red for a decrease.

![Original and noisy predicted scores by original Canny edge density](paired_prediction_edge_density.png)

{contrasts_table(pairs)}

High-frequency noise moved **{high.share_abs_shift_ge_10:.1%}** of images by at least 10 points and **{high.share_abs_shift_ge_20:.1%}** by at least 20. Low-frequency noise moved **{low.share_abs_shift_ge_10:.1%}** and **{low.share_abs_shift_ge_20:.1%}** by those amounts. The 90th percentiles of absolute shifts were {high.p90_abs_shift:.2f} and {low.p90_abs_shift:.2f} points.

In the lowest human-rating third, the mean signed shifts were {by_rating.loc['Low', 'high']:+.2f} points for high-frequency noise and {by_rating.loc['Low', 'low']:+.2f} for low-frequency noise. In the highest third, they were {by_rating.loc['High', 'high']:+.2f} and {by_rating.loc['High', 'low']:+.2f} points. The predictions used the full Ridge output range, including {int(high.predictions_above_100):,} high-frequency predictions above the original 100-point ceiling.

![Distributions of the paired shifts and their trend by original human rating](paired_shifts.png)

## Edge density and stimulus examples

{manipulation_table(edges)}

The high-frequency condition changed Canny edge density by **{high_edge.mean_canny_delta_pp:+.2f} percentage points** on average, with a **{high_edge.edge_only_mean_shift:+.2f}**-point shift from the edge-only linear control. The low-frequency condition changed edge density by **{low_edge.mean_canny_delta_pp:+.2f} percentage points**, with a **{low_edge.edge_only_mean_shift:+.2f}**-point shift from that control. Within each condition, the Pearson correlation of the paired change in edge density with the paired TRIBE prediction shift was **{high_edge.pearson_edge_delta_vs_pc_shift:+.3f}** for high frequency and **{low_edge.pearson_edge_delta_vs_pc_shift:+.3f}** for low frequency. The mean luminance changes relative to clean were {high_edge.mean_luma_change:+.3f} and {low_edge.mean_luma_change:+.3f} on a 0–1 scale.

On clean charts the edge-only model had an MAE of {edges.loc['original', 'edge_only_mae']:.2f}. Its mean prediction shifts show how the linear control responds to changes in overall edge density.

![Paired Canny edge-density changes versus paired prediction shifts](edge_density_vs_shift.png)

The examples were chosen before inference. Their noise passbands are labeled in cycles across the full model input.

![Original, high-frequency and low-frequency charts with noise passbands, original ratings and paired predictions](stimulus_examples.png)

## Design and interpretation

- {geometry} The clean input is the {INPUT_SIZE} × {INPUT_SIZE} center crop of the first decoded frame of the corresponding archived clip. Both frequency variants are generated on that square, after geometry and video decoding. We use radially band-pass filtered Gaussian noise with fixed bands of 0.095–0.23 and 0.009–0.029 cycles per model-input pixel. The source SHA-256 and master seed 42 yield the same initial field in both resize modes. Gains are calibrated per image and band toward {TARGET_RMS} RMS luminance difference over the square. Clipping can change mean luminance and put power outside the nominal band.
- TRIBE used the pinned model weights, static 64-frame V-JEPA input with 8,192 tokens, and the trained cortical network. The final PNGs went directly to model normalization, with geometry and clipping already applied. The two perturbed sets used FP16 autocast for V-JEPA operations and FP32 for the brain readout. Six clean responses were checked against the full TRIBE inference path at FP32. The largest absolute difference in Ridge prediction between mixed precision and FP32 across the 18 validation examples was {precision_pc:.3f} points. [TRIBE v2 model](https://huggingface.co/facebook/tribev2)
- We trained five Ridge readouts on archived clean {mode.title()} cortical predictions. Each used training-fold per-vertex standardization, an intercept, alpha = 100 and 20,484 cortical values at stimulus onset. Each scored the original and both variants for its held-out IDs. We used the established MASSVIS identity folds and one training representative per exact source duplicate. The 21 duplicates were evaluated in their representative’s fold.{pad_audit} The edge-only comparison used the same clean training rows and a one-feature linear regression of the rating on Canny density.
- Canny density is the fraction of edge pixels over the full square input, measured with Gaussian sigma 1 and thresholds 0.10/0.20. We measured noise power from the luminance difference between the clean and perturbed inputs, after mean subtraction and a Hann window. Bootstrap intervals use 2,000 resamples of stimulus identities, keep all variants and duplicate IDs together and condition on the fitted models.
- Both bands interfere with visual access to the chart as they change low-level image statistics. The comparison tests how the complete TRIBE-to-Ridge pipeline responds to these interventions. The edge-only control and the within-condition correlations measure how closely the resulting shifts follow edge density. Quantifying how much the decoder relies on low-level features and how people would rate a corrupted chart require different measurements.

## Files and reproduction

- [Per-image ratings, predictions and shifts](image_predictions.csv)
- [Decoder metrics](decoder_metrics.csv), [paired contrasts](paired_contrasts.csv), [rating-tertile breakdown](rating_tertiles.csv), [edge diagnostics](edge_diagnostics.csv), and [precision checks](precision_checks.csv)
- Figures are also available as PDFs. [Predicted vs. rated](predicted_vs_rated.pdf), [predicted vs. original](predicted_vs_original.pdf), [paired predictions by edge density](paired_prediction_edge_density.pdf), [paired shifts](paired_shifts.pdf), [edge diagnostics](edge_density_vs_shift.pdf), [examples](stimulus_examples.pdf)
- Local data are under `{data.relative_to(ROOT)}/`. The `original/`, `high/` and `low/` folders contain the exact 256 × 256 RGB model-input PNGs named by MASSVIS ID. The `receipts/` directory records input hashes and diagnostics. The `responses/` directory contains the two TRIBE arrays of shape 3 × 20,484 per ID at 0, 1 and 2 s.
- From the repository root, run `.venv/bin/python VSS-study/scripts/prepare_frequency_ablation.py --mode {mode}`, `.venv/bin/python VSS-study/scripts/encode_frequency_ablation.py --mode {mode}` and `.venv/bin/python VSS-study/scripts/analyze_frequency_ablation.py --mode {mode}`. The encoder uses a local model cache and CUDA.
"""
    if not partial:
        report += '\n[Full stimulus manifest with dimensions and SHA-256 hashes](stimulus_manifest.csv)\n'
    with atomic_output(destination / 'results.md') as handle:
        handle.write(report)
