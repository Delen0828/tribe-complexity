"""Compare matched Ridge readouts for three MASSVIS feature sources."""
import argparse
import os
from itertools import combinations
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2]
                                          / 'run/tribe/cache/vss-study/.matplotlib'))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_experiment import (ALPHA, ANNOTATIONS, CATEGORIES, CORNERS, DRAWS, FEATURES, FOLDS,
                            LEVELS, OUTPUT as ORIGINAL_OUTPUT, ROOT, SEED, assign_cells,
                            assign_folds, load_inputs, write_csv)
from stimulus_brain._io import atomic_output, read_json, sha256, write_json

OUTPUT = ORIGINAL_OUTPUT / 'source-comparison'
IVC_OUTPUT = OUTPUT / 'IVC'
EDGE_OUTPUT = OUTPUT / 'EdgeDensity'
SOURCES = {'tribe': 'TRIBE v2', 'metadata': 'MASSVIS metadata', 'vjepa2': 'V-JEPA 2'}
PREDICTIONS = [f'{source}_prediction' for source in SOURCES]
ERRORS = [f'{source}_absolute_error' for source in SOURCES]
GROUPS = ('A', 'B', 'A−B')
COUNTS = ['chart_count', 'chart_types_count', 'quantitative', 'categorical', 'color_count']
FLAGS = [
    'area', 'bar', 'circle', 'diagram', 'distribution', 'grid_or_matrix', 'line', 'map',
    'point', 'table', 'text', 'trees_or_networks', 'no_text', 'axes_labels', 'axes_text',
    'titles', 'annotations', 'captions', 'legend_text', 'legend_title', 'text_only',
    'black_and_white', 'background_color', 'multi_panel',
]


def feature_sources(metric, output):
    embedding_dir = IVC_OUTPUT
    if metric == 'edge_density':
        from extract_vjepa2 import FIT_OUTPUT
        from fit_source_inputs import fit_inputs

        embedding_dir = FIT_OUTPUT
        provenance = read_json(embedding_dir / 'vjepa2_provenance.json')
        frame, tribe, audit = fit_inputs(output, IVC_OUTPUT / 'folds.csv', provenance)
    else:
        provenance = read_json(embedding_dir / 'vjepa2_provenance.json')
        if provenance.get('resize_mode', 'pad') != 'pad':
            raise ValueError('The IVC comparison expects V-JEPA 2 embeddings from Pad clips.')
        frame, tribe, audit = load_inputs(output)

    annotations = pd.read_csv(ANNOTATIONS / 'source/annotations.csv').set_index('image_id')
    assert annotations.index.is_unique
    metadata = annotations.reindex(frame['image_id'])[['category', *COUNTS, *FLAGS]]
    metadata_available = metadata.notna().all(axis=1).to_numpy()
    labels = metadata.loc[metadata_available]
    assert labels['category'].isin(CATEGORIES).all()
    assert labels[FLAGS].isin([0, 1]).all().all()
    assert np.isfinite(labels[COUNTS]).all().all() and (labels[COUNTS] >= 0).all().all()
    design = metadata[COUNTS + FLAGS].copy()
    for code in CATEGORIES:
        design[f'source_{code}'] = metadata['category'] == code

    embedding_path = embedding_dir / 'vjepa2_embeddings.npz'
    if sha256(embedding_path) != provenance['embedding_sha256']:
        raise ValueError('V-JEPA 2 embedding archive checksum mismatch')
    if metric == 'edge_density':
        write_json(output / 'vjepa2_provenance.json', provenance)
    with np.load(embedding_path, allow_pickle=False) as embedding:
        index = pd.Index(embedding['index'])
        vjepa = embedding['embeddings']
    assert index.is_unique and vjepa.shape == (len(index), provenance['dimensions'])
    assert len(index) == provenance['images']
    assert np.isfinite(vjepa).all()
    positions = index.get_indexer(frame['index'])
    vjepa_available = positions >= 0
    for available, name in [(metadata_available, 'metadata'), (vjepa_available, 'vjepa2')]:
        audit['missing'].extend(dict(image_id=image_id, missing_inputs=name)
                                for image_id in frame.loc[~available, 'image_id'])
    write_csv('missing_inputs.csv', pd.DataFrame(audit['missing'],
              columns=['image_id', 'missing_inputs']), output)

    eligible = metadata_available & vjepa_available
    matrices = {'tribe': tribe if eligible.all() else tribe[eligible],
                'metadata': design.to_numpy(dtype=float)[eligible],
                'vjepa2': vjepa[positions[eligible]]}
    frame = frame.loc[eligible].reset_index(drop=True)
    assert frame['image_id'].is_unique
    for key, matrix in matrices.items():
        print(f'{SOURCES[key]} uses {matrix.shape[1]:,} features for {len(matrix):,} images', flush=True)
    audit['inputs'].extend([embedding_path, embedding_dir / 'vjepa2_provenance.json'])
    return frame, matrices, audit, provenance, list(design.columns)


def predict(frame, matrices, metric, output):
    frame['fold'] = assign_folds(frame['stimulus_identity'])
    folds = frame[['image_id', 'stimulus_identity', 'fold']]
    write_csv('folds.csv', folds, output)
    raw = frame[['image_id', 'fold', metric, 'observed_pc']].copy()
    observed = frame['observed_pc'].to_numpy()
    coverage = np.zeros(len(frame), dtype=int)
    predictions = np.full((len(frame), len(matrices)), np.nan)
    for fold in range(1, FOLDS + 1):
        test = frame['fold'].to_numpy() == fold
        train = ~test
        assert set(frame.loc[train, 'stimulus_identity']).isdisjoint(
            frame.loc[test, 'stimulus_identity'])
        for i, matrix in enumerate(matrices.values()):
            x_train = matrix[train].astype(np.float64, copy=False)
            x_test = matrix[test].astype(np.float64, copy=False)
            scaler = StandardScaler(copy=False).fit(x_train)
            model = Ridge(alpha=ALPHA, fit_intercept=True, solver='cholesky', copy_X=False)
            model.fit(scaler.transform(x_train), observed[train])
            predictions[test, i] = model.predict(scaler.transform(x_test))
        coverage[test] += 1
        print(f'Fold {fold} finished with {test.sum():,} test images for all sources', flush=True)
    assert np.isfinite(predictions).all() and np.all(coverage == 1)
    raw[PREDICTIONS] = predictions
    write_csv('unscored_predictions.csv', raw, output)


def evaluate(frame, metric, label, output):
    floats = [metric, 'observed_pc', *PREDICTIONS]
    raw = pd.read_csv(output / 'unscored_predictions.csv', converters=dict.fromkeys(floats, float))
    assert raw['image_id'].equals(frame['image_id']) and raw['fold'].equals(frame['fold'])
    cutoffs = assign_cells(raw, metric, label)
    for prediction, error in zip(PREDICTIONS, ERRORS):
        raw[error] = (raw[prediction] - raw['observed_pc']).abs()
    scored = frame[['stimulus_identity', 'category', *FEATURES]].join(raw)
    write_csv('predictions.csv', scored.drop(columns=[f'{metric}_level', 'pc_level']), output)
    return scored, cutoffs


def summarize(scored, corner_labels, output):
    grid = scored.groupby('evaluation_cell')
    assert grid.size().sum() == len(scored) and len(grid) == 9
    cells = [grid.get_group(label) for label in corner_labels]
    corner_mae = np.vstack([cell[ERRORS].mean() for cell in cells])
    a = corner_mae[:2].mean(axis=0)
    b = corner_mae[2:].mean(axis=0)
    group_mae = np.stack((a, b, a - b))

    cluster, identities = pd.factorize(scored['stimulus_identity'])
    counts = np.zeros((len(identities), len(cells)), dtype=int)
    sums = np.zeros((len(identities), len(cells), len(SOURCES)))
    for i, cell in enumerate(cells):
        np.add.at(counts[:, i], cluster[cell.index], 1)
        np.add.at(sums[:, i, :], cluster[cell.index], cell[ERRORS].to_numpy())
    rng = np.random.default_rng(SEED)
    bootstrap = np.empty((DRAWS, len(GROUPS), len(SOURCES)))
    for draw in range(DRAWS):
        weights = np.bincount(rng.integers(len(identities), size=len(identities)),
                              minlength=len(identities))
        totals = weights @ counts
        if np.any(totals == 0):
            raise ValueError(f'Bootstrap draw {draw + 1} has an empty corner cell')
        mae = np.einsum('i,ijk->jk', weights, sums) / totals[:, None]
        boot_a, boot_b = mae[:2].mean(axis=0), mae[2:].mean(axis=0)
        bootstrap[draw] = (boot_a, boot_b, boot_a - boot_b)

    mae_rows = []
    populations = [(label, len(cell), values) for label, cell, values in
                   zip(corner_labels, cells, corner_mae)]
    populations.extend([('A', len(cells[0]) + len(cells[1]), a),
                        ('B', len(cells[2]) + len(cells[3]), b),
                        ('A−B', None, a - b), ('Overall', len(scored), scored[ERRORS].mean())])
    for population, n, values in populations:
        for i, (source, value) in enumerate(zip(SOURCES, values)):
            lo, hi = (np.percentile(bootstrap[:, 2, i], [2.5, 97.5])
                      if population == 'A−B' else (None, None))
            mae_rows.append(dict(population=population, images=n, source=source,
                                 mae=value, ci_lower=lo, ci_upper=hi))
    mae = pd.DataFrame(mae_rows)
    mae['images'] = mae['images'].astype('Int64')
    contrasts = []
    for i, j in combinations(range(len(SOURCES)), 2):
        first, second = list(SOURCES)[i], list(SOURCES)[j]
        pair_by_cell = np.array([(cell[ERRORS[j]] - cell[ERRORS[i]]).mean() for cell in cells])
        np.testing.assert_allclose(pair_by_cell, corner_mae[:, j] - corner_mae[:, i],
                                   rtol=0, atol=1e-12)
        delta_a, delta_b = pair_by_cell[:2].mean(), pair_by_cell[2:].mean()
        pair = [delta_a, delta_b, delta_a - delta_b]
        np.testing.assert_allclose(pair, group_mae[:, j] - group_mae[:, i], rtol=0, atol=1e-12)
        for k, population in enumerate(GROUPS):
            lo, hi = np.percentile(bootstrap[:, k, j] - bootstrap[:, k, i], [2.5, 97.5])
            contrasts.append(dict(first_source=first, second_source=second, population=population,
                                  mae_difference=pair[k], ci_lower=lo, ci_upper=hi))
    contrast = pd.DataFrame(contrasts)
    write_csv('source_mae.csv', mae, output)
    write_csv('paired_contrasts.csv', contrast, output)
    return grid, cells, mae, contrast


def report(scored, cutoffs, grid, cells, mae, contrasts, audit, provenance, metadata_columns,
           label, corner_labels, output):
    table = mae.pivot(index='population', columns='source', values='mae')
    names = list(SOURCES.values())
    overall = ', '.join(f'{table.at["Overall", source]:.2f} for {name}'
                        for source, name in SOURCES.items())
    mode = provenance.get('resize_mode', 'pad').title()
    source_mode = f'{mode} preprocessing'
    metric_name = label.lower() if mode == 'Fit' else label
    lines = [
        f'# MASSVIS feature-source comparison with {metric_name}',
        '',
        f'With {source_mode}, overall MAE across {len(scored):,} held-out images '
        f'was {overall}, in perceived-complexity (PC) points.',
        '',
        '## Held-out MAE',
        '',
        'MAE is the mean absolute difference from the published human rating on the 0–100 scale. '
        f'In group A, {metric_name} is low and PC is high, or the reverse. In group B, both '
        'measures are low or both are high. A and B give their two corners equal weight. '
        'Overall gives every held-out image equal weight.',
        '',
        f'![Held-out MAE for the three feature sources with {source_mode}](held_out_mae.png)',
        '',
        '| Population | Images | ' + ' | '.join(names) + ' |',
        '|---|---:|---:|---:|---:|',
    ]
    for name in [*corner_labels, 'A', 'B', 'Overall']:
        n = mae.loc[mae['population'] == name, 'images'].iloc[0]
        values = ' | '.join(f'{table.at[name, source]:.2f}' for source in SOURCES)
        lines.append(f'| {name} | {n:,} | {values} |')
    lines.extend([
        '',
        '| Feature source | MAE in A minus MAE in B (95% interval) |',
        '|---|---:|',
    ])
    for row in mae.loc[mae['population'] == 'A−B'].itertuples():
        lines.append(f'| {SOURCES[row.source]} | {row.mae:+.2f} '
                     f'[{row.ci_lower:+.2f}, {row.ci_upper:+.2f}] |')
    lines.extend([
        '',
        '## Paired differences',
        '',
        'Each comparison subtracts the first source’s absolute error from the second’s on the '
        'same images. Positive differences favor the first source in that group. A positive '
        'A−B difference means the first source has a larger relative advantage in A. Brackets '
        'show pointwise 95% intervals from 2,000 shared stimulus-identity bootstrap draws, '
        'conditional on the saved predictions.',
        '',
        f'![Paired error differences and 95% intervals with {source_mode}](paired_differences.png)',
        '',
        '| First source | Second source | A (95% interval) | B (95% interval) | A−B (95% interval) |',
        '|---|---|---:|---:|---:|',
    ])
    for (first, second), group in contrasts.groupby(['first_source', 'second_source'], sort=False):
        values = ' | '.join(f'{r.mae_difference:+.2f} [{r.ci_lower:+.2f}, {r.ci_upper:+.2f}]'
                            for r in group.itertuples())
        lines.append(f'| {SOURCES[first]} | {SOURCES[second]} | {values} |')
    winners = {name: SOURCES[table.loc[name].idxmin()] for name in ('A', 'B', 'Overall')}
    lines.extend([
        '',
        f'The smallest MAE came from {winners["A"]} in A, {winners["B"]} in B, '
        f'and {winners["Overall"]} overall.',
    ])
    pairs = contrasts.set_index(['first_source', 'second_source', 'population']).sort_index()
    tribe_metadata = pairs.loc[('tribe', 'metadata')]
    if tribe_metadata.at['A', 'ci_upper'] < 0 < tribe_metadata.at['B', 'ci_lower']:
        lines.append('The TRIBE v2 and metadata ranking reverses across the two groups. The two '
                     'group-specific intervals lie on opposite sides of zero.')
    vjepa_metadata = pairs.loc[('metadata', 'vjepa2', 'A')]
    if vjepa_metadata['ci_lower'] <= 0 <= vjepa_metadata['ci_upper']:
        lines.append('The interval for the difference between metadata and V-JEPA 2 in A '
                     'includes zero.')
    lines.extend([
        '',
        'Source composition, the supplied human annotations, and the chosen model inputs and '
        'readout can all affect the differences in this internal MASSVIS evaluation. The TRIBE '
        'and standalone V-JEPA 2 pipelines differ in encoder inputs and pooling as well as '
        'cortical supervision, so their MAE contrast compares the full representations.',
    ])
    if mode == 'Fit':
        lines.extend([
            'The IVC comparison uses Pad preprocessing and IVC grouping. '
            'Differences between the reports combine the change in preprocessing with the change '
            'in the grouping measure. [IVC comparison](../IVC/results.md)',
        ])
    lines.extend([
        '',
        '## Corner-cell composition',
        '',
        'Each percentage uses the total count in its cell. Chart types can overlap.',
        '',
        f'![Counts and dataset source composition by {label} and PC](cell_composition.png)',
        '',
        '| Held-out cell | ' + ' | '.join([*CATEGORIES.values(), *FEATURES.values()]) + ' |',
        '|---|' + '---:|' * (len(CATEGORIES) + len(FEATURES)),
    ])
    for corner, cell in zip(corner_labels, cells):
        counts = [int(cell['category'].eq(code).sum()) for code in CATEGORIES]
        counts.extend(int(cell[key].sum()) for key in FEATURES)
        values = ' | '.join(f'{count:,}/{len(cell):,} ({count / len(cell):.1%})' for count in counts)
        lines.append(f'| {corner} | {values} |')
    lines.extend(['', '### All cell counts', '', f'| {label} | Low PC | Middle PC | High PC |',
                  '|---|---:|---:|---:|'])
    for level in LEVELS:
        counts = ' | '.join(str(len(grid.get_group(f'{level} {label} / {pc} PC'))) for pc in LEVELS)
        lines.append(f'| {level} | {counts} |')
    missing = {row['image_id'] for row in audit['missing']}
    recoveries = ', '.join(audit['recoveries'])
    recovery_line = (
        f'The cohort used the documented source-image recovery for {recoveries}. ' if recoveries else ''
    )
    lines.extend([
        '',
        '## Inputs and model fitting',
        '',
        f'The MASSVIS selection contained {audit["total"]:,} published images. The shared cohort covered '
        f'{len(scored):,} images and {scored["stimulus_identity"].nunique():,} stimulus identities. '
        f'{len(audit["duplicates"]):,} exact-hash duplicate records were excluded. '
        f'{len(missing):,} images had missing inputs. '
        f'{recovery_line}PC was checked against ten ratings per image.',
        '',
        f'- TRIBE v2 used 20,484 predicted onset values from the verified {mode} response receipts.',
        f'- Metadata used {len(metadata_columns)} published fields and source indicators. '
        f'Exact input columns were {", ".join(metadata_columns)}.',
        f'- V-JEPA 2 used {provenance["dimensions"]:,} frozen features from '
        f'{provenance["model"]} revision {provenance["revision"]}. The encoder processed '
        f'one tubelet made from two copies of the first decoded frame of each archived {mode} clip. '
        'Spatial mean pooling used the final normalized encoder output, with bfloat16 inference '
        'and float32 pooling. The cached TRIBE encoder uses 64 repeated frames and multiple layers.',
    ])
    if mode == 'Fit':
        lines.extend([
            '- Canny edge density is the fraction of pixels marked as edges in the center 256 × 256 '
            'crop of the decoded Fit frame. The crop contains the source image resized directly to '
            'a square. Canny used grayscale intensities on the 0–1 scale, Gaussian sigma 1 pixel, '
            'and fixed thresholds 0.10 and 0.20. The edge-density cutoffs below are fractions.',
            '- Stimulus identities retain the archived alias and Pad render links. Matching Fit '
            'crops and recovered source hashes also link identities before fold assignment.',
        ])
    lines.extend([
        '',
        'Every feature source used a training-only per-feature standard scaler and a float64 '
        'Ridge readout with an intercept, fixed alpha 100 and the Cholesky solver. Models used '
        'the same four training folds and one test fold in each round. The grouping measure '
        'supplied evaluation cutoffs only. Training-fold 1/3 and 2/3 quantiles define the '
        'cutoffs. Values tied at a cutoff belong to the middle tertile. Fold assignment and '
        'bootstrap used seed 42.',
        '',
        f'| Fold | Train | Test | {label} lower | {label} upper | PC lower | PC upper |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ])
    lines.extend(f'| {fold} | {train:,} | {test:,} | {il:.10g} | {iu:.10g} | {pl:.10g} | {pu:.10g} |'
                 for fold, train, test, il, iu, pl, pu in cutoffs)
    lines.extend([
        '',
        '## Verification and reproducibility',
        '',
        'Train and test stimulus identities were disjoint in all folds. Every eligible image '
        'had one finite held-out prediction per feature source. The nine counts summed to the '
        'full cohort. Cell and group paired differences matched the differences between their '
        'MAEs. Predictions were written before assigning the held-out cells.',
        '',
        'The PDF figures are available for export. [Held-out MAE](held_out_mae.pdf), '
        '[paired differences](paired_differences.pdf), and [cell composition](cell_composition.pdf).',
        '',
        'From the repository root, run '
        f'`.venv/bin/python -B VSS-study/scripts/compare_sources.py --metric '
        f'{"edge-density" if mode == "Fit" else "ivc"}`. If the embedding cache needs '
        f'to be created, first run `.venv/bin/python -B VSS-study/scripts/extract_vjepa2.py '
        f'--mode {mode.lower()}`. The extractor uses CUDA and verifies the local checkpoint '
        f'and {mode} clip checksums.',
        '',
        '| Input | SHA-256 |',
        '|---|---|',
    ])
    lines.extend(f'| `{path.relative_to(ROOT)}` | `{sha256(path)}` |' for path in audit['inputs'])
    with atomic_output(output / 'results.md') as handle:
        handle.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric', choices=('ivc', 'edge-density'), default='ivc',
                        help='Use IVC with Pad inputs or Canny edge density with Fit inputs.')
    metric = parser.parse_args().metric.replace('-', '_')
    label, output = ('IVC', IVC_OUTPUT) if metric == 'ivc' else ('Edge density', EDGE_OUTPUT)
    corner_labels = [f'{LEVELS[i]} {label} / {LEVELS[j]} PC' for i, j in CORNERS]
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=8):
        frame, matrices, audit, provenance, metadata_columns = feature_sources(metric, output)
        predict(frame, matrices, metric, output)
        del matrices
        scored, cutoffs = evaluate(frame, metric, label, output)
        grid, cells, mae, contrasts = summarize(scored, corner_labels, output)
        report(scored, cutoffs, grid, cells, mae, contrasts, audit, provenance, metadata_columns,
               label, corner_labels, output)
    from plot_source_comparison import plot_results

    mode = provenance.get('resize_mode', 'pad').title()
    plot_results(grid.size(), cells, mae, contrasts, label, mode, corner_labels, SOURCES, output)
    print(f'Wrote {output.relative_to(ROOT)}/results.md', flush=True)


if __name__ == '__main__':
    main()
