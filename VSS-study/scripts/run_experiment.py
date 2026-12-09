"""Run the prespecified MASSVIS Pad experiment and write its audit files."""
import hashlib
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'VSS-study/outputs'
ANNOTATIONS = ROOT / 'asset/data/massvis/annotations'
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / '.matplotlib'))

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from stimulus_brain._io import atomic_output, read_json, sha256
from web.ivc import rgb_canvas
from web.massvis import (CATEGORIES, IVC_PATH, SELECTION_PATH, cached_predictions,
                         massvis_outputs, read_cached_response)

SEED = 42
FOLDS = 5
ALPHA = 100
DRAWS = 2000
VERTICES = 20484
LEVELS = ('Low', 'Middle', 'High')
CORNERS = [(0, 2), (2, 0), (0, 0), (2, 2)]
MEASURES = ['ivc_absolute_error', 'tribe_absolute_error', 'gain']
FEATURES = {'bar': 'Bar chart', 'map': 'Map', 'background_color': 'Non-white background',
            'multi_panel': 'Multi-panel'}
PUBLISHED_PC = 'mean_human_complexity_rating'


def write_csv(name, frame, output=OUTPUT):
    with atomic_output(output / name) as handle:
        frame.to_csv(handle, index=False)


def load_inputs(output=OUTPUT):
    outputs = massvis_outputs(ROOT)
    if outputs is None:
        raise FileNotFoundError('MASSVIS Pad selection is unavailable')
    selection_path = outputs / SELECTION_PATH
    selection = read_json(selection_path)
    population = sorted(selection['rows'], key=lambda row: row['index'])
    assert len({r['index'] for r in population}) == len(population)

    # Choose exact-hash representatives by index before reading either score table.
    representative = {}
    retained_by_hash = {}
    for row in population:
        index = row['index']
        digest = row.get('sha256')
        representative[index] = retained_by_hash.setdefault(digest, index) if digest else index

    annotation_path = ANNOTATIONS / 'source/annotations.csv'
    ratings_path = ANNOTATIONS / 'source/ratings.csv'
    alias_path = ANNOTATIONS / 'output/report.json'
    aliases = read_json(alias_path)['aliases']
    original_names = {Path(row['image_path']).name: row['filename'] for row in aliases}
    annotations = pd.read_csv(annotation_path).set_index('image_id')
    raw_ratings = pd.read_csv(ratings_path)
    assert raw_ratings['response'].between(0, 100).all()
    ratings = raw_ratings.groupby('image_id')['response'].agg(['size', 'mean'])
    ivc = pd.read_csv(ROOT / IVC_PATH).set_index('index')
    assert annotations.index.is_unique and ivc.index.is_unique
    responses = {
        row['index']: (row, signal, receipt, image)
        for row, signal, receipt, image in cached_predictions(outputs, population)
    }

    # Merge identifiers transitively through source bytes, documented filename
    # aliases and exactly matching Pad renders (including re-encoded copies).
    parents = {row['index']: row['index'] for row in population}
    first_seen = {}

    def identity(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def link(index, key):
        left, right = sorted((identity(index), identity(first_seen.setdefault(key, index))))
        parents[right] = left

    def read_input(source):
        row, signal, receipt, image = source
        if sha256(image) != row['sha256']:
            raise ValueError(f'Source image hash mismatch for {row["index"]}')
        render_hash = hashlib.sha256(rgb_canvas(image).tobytes()).hexdigest()
        onset = read_cached_response(row, signal, receipt, selection)
        return render_hash, onset

    records = []
    missing_rows = []
    duplicate_rows = []
    recoveries = []
    pending = []
    for row in population:
        index = row['index']
        image_id = f'{index}.png'
        digest = row.get('sha256')
        if digest:
            link(index, ('hash', digest))
        filename = row['filename']
        link(index, ('filename', original_names.get(filename, filename)))
        annotation = annotations.loc[image_id] if image_id in annotations.index else None
        rating = ratings.loc[image_id] if image_id in ratings.index else None
        score = ivc.loc[index] if index in ivc.index else None
        source = responses.get(index)
        missing = []
        if not digest:
            missing.append('source_hash')
        if annotation is None or pd.isna(annotation[PUBLISHED_PC]):
            missing.append('published_pc')
        if rating is None or rating['size'] != 10:
            missing.append('ten_individual_ratings')
        if score is None or pd.isna(score['ivc_score']):
            missing.append('pad_ivc')
        elif digest and score['source_sha256'] != digest:
            raise ValueError(f'IVC source hash mismatch for {image_id}')
        if source is None:
            missing.append('pad_tribe_response')
        elif not source[3].is_file():
            missing.append('verified_cached_source_image')
        if missing:
            missing_rows.append(dict(image_id=image_id, missing_inputs=','.join(missing)))
        if annotation is not None and rating is not None and rating['size'] == 10:
            if pd.notna(annotation[PUBLISHED_PC]):
                assert math.isclose(float(annotation[PUBLISHED_PC]), rating['mean'],
                                    rel_tol=0, abs_tol=1e-9), image_id
        kept = representative[index]
        if kept != index:
            duplicate_rows.append(dict(image_id=image_id, retained_image_id=f'{kept}.png',
                                       source_sha256=digest))
        if missing or index != kept:
            continue
        assert math.isfinite(score['ivc_score']), image_id
        assert annotation['category'] in CATEGORIES, image_id
        assert annotation[list(FEATURES)].isin([0, 1]).all(), image_id
        input_digest = source[0]['sha256']
        if digest != input_digest:
            recoveries.append(image_id)
        records.append(dict(image_id=image_id, index=index, source_sha256=digest,
                            pad_input_sha256=input_digest, ivc=score['ivc_score'],
                            observed_pc=annotation[PUBLISHED_PC],
                            category=annotation['category'], **annotation[list(FEATURES)].to_dict()))
        pending.append(source)

    write_csv('missing_inputs.csv', pd.DataFrame(missing_rows, columns=['image_id', 'missing_inputs']), output)
    write_csv('duplicate_exclusions.csv', pd.DataFrame(
        duplicate_rows, columns=['image_id', 'retained_image_id', 'source_sha256']), output)

    print(f'Verifying and reading {len(records):,} Pad responses and source images', flush=True)
    vertices = np.empty((len(records), VERTICES), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (render_hash, onset) in enumerate(pool.map(read_input, pending)):
            row = records[i]
            link(row['index'], ('pad_render', render_hash))
            vertices[i] = onset
            if (i + 1) % 1000 == 0 or i + 1 == len(records):
                print(f'Verified {i + 1:,}/{len(records):,}', flush=True)
    frame = pd.DataFrame(records)
    frame['stimulus_identity'] = [f'{identity(index)}.png' for index in frame['index']]
    assert len(population) == len(frame) + len(
        {row['image_id'] for row in missing_rows + duplicate_rows})
    inputs = [selection_path, ROOT / IVC_PATH, annotation_path, ratings_path, alias_path]
    audit = dict(total=len(population), missing=missing_rows, duplicates=duplicate_rows,
                 recoveries=recoveries, aliases=len(aliases), inputs=inputs)
    return frame, vertices, audit


def assign_folds(stimulus_identity):
    identities = sorted(stimulus_identity.unique(), key=lambda value: int(Path(value).stem))
    fold_by_identity = {}
    for fold, (_, test) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(identities), 1):
        fold_by_identity.update({identities[i]: fold for i in test})
    return stimulus_identity.map(fold_by_identity)


def predict(frame, vertices):
    frame['fold'] = assign_folds(frame['stimulus_identity'])
    write_csv('folds.csv', frame[['image_id', 'stimulus_identity', 'fold']])

    predictions = np.full((len(frame), 2), np.nan)
    coverage = np.zeros(len(frame), dtype=int)
    ivc = frame['ivc'].to_numpy().reshape(-1, 1)
    pc = frame['observed_pc'].to_numpy()
    for fold in range(1, FOLDS + 1):
        test = frame['fold'].to_numpy() == fold
        train = ~test
        assert set(frame.loc[train, 'stimulus_identity']).isdisjoint(
            frame.loc[test, 'stimulus_identity'])
        baseline = LinearRegression(fit_intercept=True).fit(ivc[train], pc[train])
        predictions[test, 0] = baseline.predict(ivc[test])
        training = vertices[train].astype(np.float64)
        held_out = vertices[test].astype(np.float64)
        scaler = StandardScaler(copy=False).fit(training)
        decoder = Ridge(alpha=ALPHA, fit_intercept=True, solver='cholesky', copy_X=False)
        decoder.fit(scaler.transform(training), pc[train])
        predictions[test, 1] = decoder.predict(scaler.transform(held_out))
        coverage[test] += 1
        print(f'Fold {fold} completed with {train.sum():,} training and {test.sum():,} test images',
              flush=True)
        del training, held_out
    assert frame['image_id'].is_unique and np.all(coverage == 1) and np.isfinite(predictions).all()
    raw = frame[['image_id', 'fold', 'ivc', 'observed_pc']].assign(
        ivc_prediction=predictions[:, 0], tribe_prediction=predictions[:, 1])
    write_csv('unscored_predictions.csv', raw)


def assign_cells(raw, metric='ivc', label='IVC'):
    cutoffs = []
    levels = np.full((len(raw), 2), -1, dtype=int)
    columns = [metric, 'observed_pc']
    for fold in range(1, FOLDS + 1):
        test = raw['fold'] == fold
        train = ~test
        lower, upper = np.quantile(raw.loc[train, columns], [1 / 3, 2 / 3], axis=0, method='linear')
        values = raw.loc[test, columns].to_numpy()
        levels[test] = np.where(values < lower, 0, np.where(values > upper, 2, 1))
        cutoffs.append((fold, train.sum(), test.sum(), lower[0], upper[0], lower[1], upper[1]))
    assert np.all(levels >= 0)
    raw[f'{metric}_level'], raw['pc_level'] = levels.T
    raw['evaluation_cell'] = [f'{LEVELS[i]} {label} / {LEVELS[j]} PC' for i, j in levels]
    raw['group'] = ['A' if (i, j) in CORNERS[:2] else 'B' if (i, j) in CORNERS[2:] else ''
                    for i, j in levels]
    return cutoffs


def evaluate(frame):
    float_columns = ['ivc', 'observed_pc', 'ivc_prediction', 'tribe_prediction']
    raw = pd.read_csv(OUTPUT / 'unscored_predictions.csv', converters=dict.fromkeys(float_columns, float))
    assert raw['image_id'].equals(frame['image_id']) and raw['fold'].equals(frame['fold'])
    cutoffs = assign_cells(raw)
    raw['ivc_absolute_error'] = (raw['ivc_prediction'] - raw['observed_pc']).abs()
    raw['tribe_absolute_error'] = (raw['tribe_prediction'] - raw['observed_pc']).abs()
    raw['gain'] = raw['ivc_absolute_error'] - raw['tribe_absolute_error']
    write_csv('predictions.csv', raw.drop(columns=['ivc_level', 'pc_level']))
    return frame[['stimulus_identity', 'category', *FEATURES]].join(raw), cutoffs


def bootstrap(frame):
    identity_ids, identities = pd.factorize(frame['stimulus_identity'])
    counts = np.zeros((len(identities), len(CORNERS)), dtype=int)
    sums = np.zeros_like(counts, dtype=float)
    for i, (ivc, pc) in enumerate(CORNERS):
        mask = (frame['ivc_level'] == ivc) & (frame['pc_level'] == pc)
        np.add.at(counts[:, i], identity_ids[mask], 1)
        np.add.at(sums[:, i], identity_ids[mask], frame.loc[mask, 'gain'].to_numpy())
    rng = np.random.default_rng(SEED)
    contrasts = np.empty(DRAWS)
    for draw in range(DRAWS):
        sample = rng.integers(len(identities), size=len(identities))
        totals = counts[sample].sum(axis=0)
        if np.any(totals == 0):
            raise ValueError(f'Bootstrap draw {draw + 1} has an empty corner cell')
        means = sums[sample].sum(axis=0) / totals
        contrasts[draw] = means[:2].mean() - means[2:].mean()
    return np.quantile(contrasts, [0.025, 0.975], method='linear')


def render_report(frame, cutoffs, audit):
    grid = frame.groupby(['ivc_level', 'pc_level'])
    counts = grid.size().unstack(fill_value=0).reindex(
        index=range(3), columns=range(3), fill_value=0)
    assert counts.to_numpy().sum() == len(frame)
    means = grid[MEASURES].mean()
    np.testing.assert_allclose(means['gain'],
                               means['ivc_absolute_error'] - means['tribe_absolute_error'],
                               rtol=0, atol=1e-12)
    a = means.loc[CORNERS[:2]].mean()
    b = means.loc[CORNERS[2:]].mean()
    all_images = frame[MEASURES].mean()
    contrast = a['gain'] - b['gain']
    tribe_gap = a['tribe_absolute_error'] - b['tribe_absolute_error']
    interval = bootstrap(frame)
    group_counts = frame['stimulus_identity'].value_counts()
    duplicate_count = len(audit['duplicates'])
    missing_count = len(audit['missing'])
    missing_summary = ', '.join(f'{key} ({count:,})' for key, count in
                                Counter(k for row in audit['missing']
                                        for k in row['missing_inputs'].split(',')).items())
    recoveries = ', '.join(f'`{item}`' for item in audit['recoveries']) or 'none'
    corner_names = [f'{LEVELS[x]} IVC / {LEVELS[y]} PC' for x, y in CORNERS]
    if contrast > 0:
        contrast_text = 'TRIBE improved more over IVC in A than in B.'
    elif contrast < 0:
        contrast_text = 'TRIBE improved more over IVC in B than in A.'
    else:
        contrast_text = 'TRIBE showed the same gain over IVC in A and B.'
    lines = [
        '# MASSVIS Pad held-out prediction study',
        '',
        f'The equal-cell-weight A−B gain contrast was **{contrast:+.2f} PC points** '
        f'(95% stimulus bootstrap interval **{interval[0]:+.2f} to {interval[1]:+.2f}**). '
        f'{contrast_text} Across all {len(frame):,} images, IVC MAE was '
        f'{all_images.iloc[0]:.2f} and TRIBE MAE was {all_images.iloc[1]:.2f} PC points '
        f'(gain {all_images["gain"]:+.2f}).',
        '',
        '## Inputs and model fitting',
        '',
        f'The Pad selection contained {audit["total"]:,} published image IDs. '
        f'{duplicate_count:,} exact source-hash duplicates were excluded by retaining the lowest '
        f'image index per hash before reading the scores. {missing_count:,} images had missing '
        f'inputs ({missing_summary or "none"}). The common evaluation set comprised {len(frame):,} '
        f'images across {len(group_counts):,} stimulus identities. The published PC mean was '
        'checked against ten individual ratings per image on the 0–100 scale. '
        'The input and exclusion audits are in [missing_inputs.csv](missing_inputs.csv) and '
        '[duplicate_exclusions.csv](duplicate_exclusions.csv).',
        '',
        f'Identity matching used the selection’s original source hashes, the {audit["aliases"]} '
        f'documented filename aliases and pixel-identical 375 × 375 Pad renders of the verified '
        f'cached images. After source-hash deduplication, {(group_counts > 1).sum():,} identities '
        'had multiple eligible images. Identity matching covered documented and exact matches. '
        'The repository’s documented recovered Pad inputs were used for '
        f'{recoveries}. For these records, the Pad IVC table is keyed to the original source hash and '
        'the response receipt is keyed to the recovered image hash. The repository recovery '
        'record links the two digests. The analysis uses the existing Pad IVC scores as supplied.',
        '',
        'The experiment used one shuffled five-fold split of numerically sorted unique stimulus '
        'identities (seed 42). Each model was fit from scratch on all four training folds. '
        'The IVC model was ordinary least squares with an intercept and one continuous Pad IVC '
        'feature. The TRIBE model used the 20,484 predicted vertex values at stimulus onset, '
        'standardized per vertex using training means and population standard deviations, followed '
        'by Ridge with an intercept and alpha = 100 (Cholesky solver, float64 fitting). '
        'Model outputs were continuous PC predictions without clipping. The split and held-out '
        'predictions were saved before assigning evaluation cells.',
        '',
        '## Fold-specific cutoffs',
        '',
        'The training-fold 1/3 and 2/3 quantiles used linear interpolation. Held-out values '
        'strictly below the lower cutoff were low and values strictly above the upper cutoff '
        'were high. All other values, including ties at either cutoff, were middle.',
        '',
        '| Fold | Training images | Test images | IVC lower | IVC upper | PC lower | PC upper |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    lines.extend(f'| {fold} | {train:,} | {test:,} | {il:.10g} | {iu:.10g} | {pl:.10g} | {pu:.10g} |'
                 for fold, train, test, il, iu, pl, pu in cutoffs)
    lines.extend([
        '',
        '## Held-out performance',
        '',
        'Each cell gives every image equal weight. IVC IQR is shown as Q1–Q3. '
        'MAE and gain are in PC rating points. Gain is IVC absolute error minus TRIBE absolute error.',
        '',
        '| Group | Held-out cell | Images | IVC median | IVC IQR (Q1–Q3) | IVC MAE | TRIBE MAE | Mean gain |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    composition = []
    proportions = []
    for i, key in enumerate(CORNERS):
        cell = grid.get_group(key)
        n = len(cell)
        q1, median, q3 = cell['ivc'].quantile([0.25, 0.50, 0.75])
        ivc_mae, tribe_mae, gain = means.loc[key]
        group = 'A' if i < 2 else 'B'
        lines.append(f'| {group} | {corner_names[i]} | {n:,} | {median:.4f} | {q1:.4f} to {q3:.4f} '
                     f'| {ivc_mae:.2f} | {tribe_mae:.2f} | {gain:+.2f} |')
        values = [int((cell['category'] == category).sum()) for category in CATEGORIES]
        values.extend(int(cell[feature].sum()) for feature in FEATURES)
        proportions.append(np.asarray(values) / n)
        shares = ' | '.join(f'{value:,}/{n:,} ({value / n:.1%})' for value in values)
        composition.append(f'| {group} | {corner_names[i]} | {shares} |')
    proportions = np.asarray(proportions)
    source_index = np.ptp(proportions[:, :len(CATEGORIES)], axis=0).argmax()
    source_shares = proportions[:, source_index]
    source_name = list(CATEGORIES.values())[source_index]
    source_low, source_high = source_shares.argmin(), source_shares.argmax()
    bars = proportions[:, len(CATEGORIES)]
    maps = proportions[:, len(CATEGORIES) + 1]
    lines.extend([
        '',
        '| Population | IVC MAE | TRIBE MAE | Mean gain |',
        '|---|---:|---:|---:|',
    ])
    for name, (ivc_mae, tribe_mae, gain) in [('A, equal-weight cells', a), ('B, equal-weight cells', b),
                                            ('All nine cells, equal-weight images', all_images)]:
        lines.append(f'| {name} | {ivc_mae:.2f} | {tribe_mae:.2f} | {gain:+.2f} |')
    lines.extend([
        '',
        f'TRIBE’s equal-cell-weight MAE in A minus its MAE in B was **{tribe_gap:+.2f} PC points**. '
        f'The primary interval used {DRAWS:,} bootstrap draws with replacement from all held-out '
        'stimulus identities (NumPy PCG64, seed 42). Each draw kept every sampled identity’s records '
        'and both predictions together, then recomputed the four corner-cell mean gains and the '
        'equal-weight A−B contrast. The 2.5th and 97.5th percentiles describe sampling variation '
        'conditional on the saved predictions.',
        '',
        '### All evaluation cells',
        '',
        '| IVC level | Low PC | Middle PC | High PC |',
        '|---|---:|---:|---:|',
    ])
    lines.extend(f'| {level} IVC | ' + ' | '.join(f'{n:,}' for n in counts.loc[i]) + ' |'
                 for i, level in enumerate(LEVELS))
    lines.extend([
        '',
        '## Corner-cell composition',
        '',
        'Every percentage uses the total number of images in its cell as the denominator. '
        'Source is the published MASSVIS source category. Chart types can overlap.',
        '',
        '| Group | Held-out cell | ' + ' | '.join([*CATEGORIES.values(), *FEATURES.values()]) + ' |',
        '|---|---|' + '---:|' * (len(CATEGORIES) + len(FEATURES)),
        *composition,
        '',
        f'{source_name} had the largest spread among source shares, from '
        f'{source_shares[source_low]:.1%} in {corner_names[source_low]} to '
        f'{source_shares[source_high]:.1%} in {corner_names[source_high]}. '
        f'Bar charts ranged from {bars.min():.1%} to {bars.max():.1%}, with their highest share '
        f'in {corner_names[bars.argmax()]}. Maps ranged from {maps.min():.1%} to {maps.max():.1%}, '
        f'with their highest share in {corner_names[maps.argmax()]}.',
        '',
        '## Interpretation',
        '',
        f'TRIBE’s mean gain in A was {means.loc[CORNERS[0], "gain"]:+.2f} points for low IVC / high PC '
        f'and {means.loc[CORNERS[1], "gain"]:+.2f} points for high IVC / low PC. Across the two B cells, '
        f'its equal-weight gain was {b["gain"]:+.2f} points. Selection into A used disagreement '
        'between IVC and the observed rating extremes, which can give the IVC baseline more '
        'room to improve. The primary contrast describes error differences for these observed '
        'MASSVIS groups. Source style, layout and image properties omitted by IVC can contribute. '
        'The full-dataset plots motivated the hypothesis, making this an internal cross-validated '
        'evaluation on MASSVIS.',
        '',
        '## Verification and reproducibility',
        '',
        'Training and test identities were disjoint in every fold. Every eligible image had one '
        'finite held-out prediction per model. The nine cell counts summed to the full evaluation '
        'count, and each cell’s mean gain matched IVC MAE minus TRIBE MAE.',
        '',
        'Run `.venv/bin/python -B VSS-study/scripts/run_experiment.py` from the repository root. '
        f'This run used Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas '
        f'{pd.__version__}, SciPy {scipy.__version__} and scikit-learn {sklearn.__version__}. '
        'The stimulus images and NPZ files were verified against their SHA-256 records.',
        '',
        '| Input | SHA-256 |',
        '|---|---|',
    ])
    lines.extend(f'| `{path.relative_to(ROOT)}` | `{sha256(path)}` |' for path in audit['inputs'])
    with atomic_output(OUTPUT / 'results.md') as handle:
        handle.write('\n'.join(lines) + '\n')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=8):
        frame, vertices, audit = load_inputs()
        print(f'{len(frame):,} eligible images across {frame["stimulus_identity"].nunique():,} '
              'identities', flush=True)
        predict(frame, vertices)
        evaluated, cutoffs = evaluate(frame)
        render_report(evaluated, cutoffs, audit)
    print(f'Wrote {OUTPUT.relative_to(ROOT)}/results.md', flush=True)


if __name__ == '__main__':
    main()
