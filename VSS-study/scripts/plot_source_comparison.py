"""Render the held-out errors, paired contrasts, and composition for a source comparison."""
import matplotlib

matplotlib.use('Agg')

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from run_experiment import CATEGORIES, LEVELS
from stimulus_brain._io import atomic_output

SOURCE_COLORS = ('#1a628b', '#a84928', '#217a60')
GROUP_COLORS = ('#77529b', '#137579', '#3c465a')
CATEGORY_COLORS = ('#577b9e', '#dfab61', '#9f6294', '#448374')


def save(figure, output, filename):
    for suffix in ('png', 'pdf'):
        with atomic_output(output / f'{filename}.{suffix}', 'wb') as handle:
            figure.savefig(handle, format=suffix, dpi=180, bbox_inches='tight', pad_inches=.14)
    plt.close(figure)


def held_out_mae(mae, grouping, corner_labels, sources, output):
    populations = ['Overall', 'A', 'B', *corner_labels]
    labels = ['All images', 'A · Disagreement', 'B · Agreement', *corner_labels]
    table = mae.pivot(index='population', columns='source', values='mae').loc[populations]
    figure, ax = plt.subplots(figsize=(8.3, 4.7), layout='constrained')
    for offset, (source, color) in enumerate(zip(sources, SOURCE_COLORS, strict=True)):
        ax.plot(table[source], np.arange(len(labels)) + (offset - 1) * .21, 'o',
                color=color, markersize=5.5, label=sources[source])
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('Mean absolute error (perceived-complexity points)')
    figure.suptitle(f'Held-out error by feature source · {grouping}', x=.02, ha='left', fontweight='bold')
    ax.axhline(2.5, color='#c9d0da', linewidth=.9)
    ax.grid(axis='x', color='#dce2ea', linewidth=.8)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncols=3, frameon=False, borderaxespad=0)
    save(figure, output, 'held_out_mae')


def paired_differences(contrasts, grouping, sources, output):
    figure, ax = plt.subplots(figsize=(8.3, 4.5), layout='constrained')
    pair_labels = []
    grouped = contrasts.groupby(['first_source', 'second_source'], sort=False)
    for i, ((first, second), group) in enumerate(grouped):
        pair_labels.append(f'{sources[first]} vs. {sources[second]}')
        for j, (row, color, marker) in enumerate(zip(group.itertuples(), GROUP_COLORS,
                                                     ('o', 's', 'D'), strict=True)):
            y = i + (j - 1) * .22
            ax.hlines(y, row.ci_lower, row.ci_upper, color=color, linewidth=1.5)
            ax.plot(row.mae_difference, y, marker, color=color, markersize=5.5,
                    label=row.population if i == 0 else None)
    ax.axvline(0, color='#525f70', linewidth=1, linestyle='--')
    ax.set_yticks(np.arange(len(pair_labels)), pair_labels)
    ax.set_ylim(len(pair_labels) - .5, -.5)
    ax.set_xlabel('Paired MAE difference (second source minus first), in PC points')
    figure.suptitle(f'Paired differences with 95% intervals · {grouping}', x=.02, ha='left',
                    fontweight='bold')
    ax.grid(axis='x', color='#dce2ea', linewidth=.8)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncols=3, frameon=False, borderaxespad=0)
    save(figure, output, 'paired_differences')


def cell_composition(counts, cells, label, grouping, corner_labels, output):
    matrix = np.array([[counts[f'{low_level} {label} / {pc_level} PC'] for pc_level in LEVELS]
                       for low_level in LEVELS])
    figure, (heatmap, composition) = plt.subplots(
        1, 2, figsize=(10.8, 4.3), gridspec_kw={'width_ratios': [1, 1.65]}, layout='constrained')
    figure.suptitle(f'Evaluation groups · {grouping}', x=.02, ha='left', fontweight='bold')
    heatmap.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max() * 1.08)
    for (i, j), count in np.ndenumerate(matrix):
        group = 'B' if i == j else 'A'
        text = f'{count:,}\n{group}' if i in (0, 2) and j in (0, 2) else f'{count:,}'
        color = 'white' if count > matrix.max() * .65 else '#233448'
        heatmap.text(j, i, text, ha='center', va='center', color=color, fontweight='bold')
    heatmap.set_xticks(range(3), LEVELS)
    heatmap.set_yticks(range(3), LEVELS)
    heatmap.set(xlabel='Perceived complexity', ylabel=label)
    heatmap.set_title('Images per held-out cell', loc='left')

    start = np.zeros(len(cells))
    positions = np.arange(len(cells))
    for (code, category), color in zip(CATEGORIES.items(), CATEGORY_COLORS, strict=True):
        shares = np.array([cell['category'].eq(code).mean() for cell in cells])
        composition.barh(positions, shares, left=start, height=.54, label=category, color=color)
        start += shares
    composition.set_yticks(positions, corner_labels)
    composition.invert_yaxis()
    composition.set(xlim=(0, 1), xlabel='Share of images in cell')
    composition.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    composition.set_title('Dataset source in each corner', loc='left')
    composition.legend(loc='upper left', bbox_to_anchor=(0, -.19), ncols=2, frameon=False)
    save(figure, output, 'cell_composition')


def plot_results(counts, cells, mae, contrasts, label, mode, corner_labels, sources, output):
    grouping = f'{label} ({mode})'
    with plt.rc_context({
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
        'axes.edgecolor': '#7d8995', 'axes.labelcolor': '#243247', 'axes.titleweight': 'bold',
        'xtick.color': '#344052', 'ytick.color': '#344052', 'text.color': '#223148',
    }):
        held_out_mae(mae, grouping, corner_labels, sources, output)
        paired_differences(contrasts, grouping, sources, output)
        cell_composition(counts, cells, label, grouping, corner_labels, output)
