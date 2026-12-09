"""Fit clean-image Ridge folds and report paired MASSVIS frequency-shift results."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare_frequency_ablation import (
    BANDS, CONDITIONS, INPUT_SIZE, PIPELINE, SEED, add_mode_argument, data_dir, output_dir, sources,
)

os.environ.setdefault('MPLCONFIGDIR', str(data_dir('pad').parent / '.matplotlib'))

from run_experiment import ALPHA, ANNOTATIONS, DRAWS, FOLDS, PUBLISHED_PC
from run_experiment import OUTPUT as PREVIOUS_OUTPUT
from stimulus_brain._io import atomic_output, read_json, sha256
from stimulus_brain._responses import validate_signal


def write_csv(name, frame, directory):
    with atomic_output(directory / name) as handle:
        frame.to_csv(handle, index=False, float_format='%.9g')


def load_cohort():
    labels = pd.read_csv(ANNOTATIONS / 'source/annotations.csv').set_index('image_id')
    ratings = pd.read_csv(ANNOTATIONS / 'source/ratings.csv').groupby('image_id')['response']
    np.testing.assert_allclose(ratings.mean().loc[labels.index], labels[PUBLISHED_PC], rtol=0, atol=1e-9)
    assert ratings.size().eq(10).all()
    folds = pd.read_csv(PREVIOUS_OUTPUT / 'folds.csv').set_index('image_id')
    duplicates = pd.read_csv(PREVIOUS_OUTPUT / 'duplicate_exclusions.csv').set_index('image_id')
    groups = folds.join(duplicates[['retained_image_id']], how='outer')
    groups['representative'] = groups['retained_image_id'].fillna(groups.index.to_series())
    groups['fold'] = groups['representative'].map(folds['fold']).astype(int)
    groups['stimulus_identity'] = groups['representative'].map(folds['stimulus_identity'])
    assert groups.groupby('stimulus_identity')['fold'].nunique().eq(1).all()
    frame = labels[[PUBLISHED_PC, 'category']].rename(columns={PUBLISHED_PC: 'observed_pc'}).join(
        groups[['representative', 'fold', 'stimulus_identity']], validate='1:1')
    frame['index'] = frame.index.str.removesuffix('.png').astype(int)
    frame = frame.sort_values('index')
    assert len(frame) == 5800 and not frame.isna().any().any()
    return frame.reset_index()


def fit_ridge(frame, data, mode):
    originals = sources(mode)
    records = (originals[i] for i in frame['index'])
    with ThreadPoolExecutor(max_workers=6) as pool:
        vertices = np.stack(list(pool.map(lambda record: record.response()[0].copy(), records)))
    prediction = np.full(len(frame), np.nan)
    weights = []
    intercepts = []
    observed = frame['observed_pc'].to_numpy()
    representatives = frame['image_id'] == frame['representative']
    for fold in range(1, FOLDS + 1):
        test = frame['fold'] == fold
        train = ~test & representatives
        assert set(frame.loc[test, 'stimulus_identity']).isdisjoint(frame.loc[train, 'stimulus_identity'])
        training = vertices[train].astype(np.float64)
        with threadpool_limits(limits=8):
            scaler = StandardScaler(copy=False)
            reg = Ridge(alpha=ALPHA, solver='cholesky', copy_X=False)
            reg.fit(scaler.fit_transform(training), observed[train])
            coef = reg.coef_ / scaler.scale_
            intercept = reg.intercept_ - scaler.mean_ @ coef
            prediction[test] = vertices[test] @ coef + intercept
        weights.append(coef)
        intercepts.append(intercept)
        print(f'Clean Ridge fold {fold} trained on {train.sum():,} originals', flush=True)
    assert np.isfinite(prediction).all()
    if mode == 'pad':
        prior = pd.read_csv(PREVIOUS_OUTPUT / 'unscored_predictions.csv').set_index('image_id')
        np.testing.assert_allclose(prediction[representatives],
                                   prior.loc[frame.loc[representatives, 'image_id'], 'tribe_prediction'],
                                   atol=5e-6, rtol=1e-6)
        print('Clean Pad out-of-fold predictions reproduce the prior MASSVIS Ridge run', flush=True)
    with atomic_output(data / 'ridge.npz', 'wb') as handle:
        np.savez(handle, coefficients=np.stack(weights), intercepts=intercepts,
                 original_predictions=prediction, image_ids=frame['image_id'].to_numpy(dtype=str),
                 folds=frame['fold'].to_numpy(), resize_mode=mode)


def image_results(full, data, mode, *, partial_run=False):
    available = {int(p.stem) for p in (data / 'responses').glob('*.npz')}
    if available - set(full['index']):
        raise ValueError('Unknown image in TRIBE response directory')
    if not partial_run and len(available) != len(full):
        raise ValueError(f'Full report requires all {len(full):,} pairs. Found {len(available):,}.')
    selected = full['index'].isin(available)
    frame = full.loc[selected].copy()
    with np.load(data / 'ridge.npz', allow_pickle=False) as ridge:
        if ridge['resize_mode'].item() != mode:
            raise ValueError('Ridge model was fitted in a different resize mode')
        np.testing.assert_array_equal(ridge['image_ids'], full['image_id'])
        np.testing.assert_array_equal(ridge['folds'], full['fold'])
        weights = ridge['coefficients']
        intercepts = ridge['intercepts']
        frame['original_prediction'] = ridge['original_predictions'][selected]
    records = []
    for index, fold in zip(frame['index'], frame['fold']):
        receipt = read_json(data / 'receipts' / f'{index}.json')
        digests = [receipt[condition]['image_sha256'] for condition in BANDS]
        record = {}
        with np.load(data / 'responses' / f'{index}.npz', allow_pickle=False) as responses:
            if (receipt['pipeline'] != PIPELINE or receipt['resize_mode'] != mode
                    or responses['resize_mode'].item() != mode
                    or not np.array_equal(responses['input_sha256'], digests)):
                raise ValueError(f'Response and stimulus provenance differ for image {index}')
            for condition in CONDITIONS:
                record[f'{condition}_edge_density'] = receipt[condition]['edge_density']
            for condition in BANDS:
                signal = responses[condition]
                validate_signal(signal, responses['times'])
                record[f'{condition}_prediction'] = signal[0] @ weights[fold - 1] + intercepts[fold - 1]
                for name in ('delta_luma_rms', 'delta_mean_luma', 'delta_band_power_share',
                             'delta_power_above_0_06'):
                    record[f'{condition}_{name}'] = receipt[condition][name]
        records.append(record)
    frame = frame.join(pd.DataFrame(records, index=frame.index))
    for condition in CONDITIONS:
        frame[f'{condition}_error'] = frame[f'{condition}_prediction'] - frame['observed_pc']
        frame[f'{condition}_abs_error'] = frame[f'{condition}_error'].abs()
    for condition in BANDS:
        frame[f'{condition}_shift'] = frame[f'{condition}_prediction'] - frame['original_prediction']
        frame[f'{condition}_delta_abs_error'] = frame[f'{condition}_abs_error'] - frame['original_abs_error']
        frame[f'{condition}_delta_edges_pp'] = (
            frame[f'{condition}_edge_density'] - frame['original_edge_density']) * 100
    return frame


def condition_stats(frame):
    rating = frame['observed_pc'].to_numpy()
    rows = []
    for condition in CONDITIONS:
        prediction = frame[f'{condition}_prediction'].to_numpy()
        error = prediction - rating
        shift = prediction - frame['original_prediction'].to_numpy()
        rows.append(dict(
            condition=condition, images=len(frame), mean_prediction=prediction.mean(),
            bias=error.mean(), mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
            r2=1 - np.mean(error**2) / np.var(rating),
            pearson=np.corrcoef(prediction, rating)[0, 1],
            spearman=np.corrcoef(rankdata(prediction), rankdata(rating))[0, 1],
            mean_shift=shift.mean(), median_shift=np.median(shift),
            mean_abs_shift=np.abs(shift).mean(),
            median_abs_shift=np.median(np.abs(shift)),
            p90_abs_shift=np.quantile(np.abs(shift), 0.90),
            share_abs_shift_ge_10=np.mean(np.abs(shift) >= 10),
            share_abs_shift_ge_20=np.mean(np.abs(shift) >= 20),
            predictions_below_0=int(np.sum(prediction < 0)),
            predictions_above_100=int(np.sum(prediction > 100))))
    return pd.DataFrame(rows).set_index('condition')


def paired_stats(frame):
    contrasts = [(name, 'original') for name in BANDS] + [('high', 'low')]
    arrays = []
    for x, y in contrasts:
        shift = frame[f'{x}_prediction'] - frame[f'{y}_prediction']
        arrays.extend((shift, shift.abs(), frame[f'{x}_abs_error'] - frame[f'{y}_abs_error']))
    arr = np.column_stack(arrays)
    identity, index = np.unique(frame['stimulus_identity'], return_inverse=True)
    sums = np.zeros((len(identity), arr.shape[1]), dtype=np.float64)
    np.add.at(sums, index, arr)
    sizes = np.bincount(index)
    rng = np.random.default_rng(SEED)
    estimates = np.empty((DRAWS, arr.shape[1]))
    for i in range(DRAWS):
        draw = rng.integers(len(identity), size=len(identity))
        estimates[i] = sums[draw].sum(axis=0) / sizes[draw].sum()
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    metrics = ('mean_prediction_difference', 'mean_abs_prediction_difference', 'delta_mae')
    rows = []
    for j, (x, y) in enumerate(contrasts):
        for k, name in enumerate(metrics):
            i = 3 * j + k
            rows.append(dict(first=x, second=y, measure=name, points=arr[:, i].mean(),
                             lower_95=bounds[0, i], upper_95=bounds[1, i]))
    return pd.DataFrame(rows)


def edge_stats(frame, full, data):
    # Fit the transparent edge-only control on the clean model inputs in each fold.
    original_edges = np.array([read_json(data / 'receipts' / f'{idx}.json')['original']['edge_density']
                               for idx in full['index']])
    for fold in range(1, FOLDS + 1):
        train = (full['fold'] != fold) & (full['image_id'] == full['representative'])
        test = frame['fold'] == fold
        reg = LinearRegression().fit(original_edges[train, None], full.loc[train, 'observed_pc'])
        for name in CONDITIONS:
            frame.loc[test, f'{name}_edge_only_prediction'] = reg.predict(
                frame.loc[test, [f'{name}_edge_density']].to_numpy())
    truth = frame['observed_pc']
    results = []
    for name in CONDITIONS:
        row = dict(condition=name, mean_canny_density_pct=100 * frame[f'{name}_edge_density'].mean(),
                   edge_only_mae=abs(frame[f'{name}_edge_only_prediction'] - truth).mean())
        if name in BANDS:
            shift = frame[f'{name}_shift']
            edges = frame[f'{name}_delta_edges_pp']
            results_x = frame[f'{name}_edge_only_prediction'] - frame['original_edge_only_prediction']
            row.update(
                mean_canny_delta_pp=edges.mean(), mean_luma_rms=frame[f'{name}_delta_luma_rms'].mean(),
                mean_luma_change=frame[f'{name}_delta_mean_luma'].mean(),
                mean_in_band_power=frame[f'{name}_delta_band_power_share'].mean(),
                mean_power_above_0_06=frame[f'{name}_delta_power_above_0_06'].mean(),
                pearson_edge_delta_vs_pc_shift=edges.corr(shift),
                spearman_edge_delta_vs_pc_shift=edges.corr(shift, method='spearman'),
                edge_only_mean_shift=results_x.mean(),
            )
        results.append(row)
    return pd.DataFrame(results).set_index('condition')


def rating_groups(frame, full):
    lower, upper = full['observed_pc'].quantile([1 / 3, 2 / 3])
    pc = frame['observed_pc']
    groups = [('Low', pc < lower), ('Middle', (pc >= lower) & (pc <= upper)), ('High', pc > upper)]
    rows = []
    for group, mask in groups:
        for condition in CONDITIONS:
            group_rows = frame.loc[mask]
            shift = group_rows[f'{condition}_prediction'] - group_rows['original_prediction']
            rows.append(dict(group=group, condition=condition, images=len(group_rows),
                             lower_cutoff=lower, upper_cutoff=upper,
                             mae=group_rows[f'{condition}_abs_error'].mean(),
                             mean_shift=shift.mean(), mean_abs_shift=shift.abs().mean()))
    return pd.DataFrame(rows)


def verify_stimuli(frame, data, mode):
    """Verify and inventory the PNGs used as model inputs."""
    expected = {f'{i}.png' for i in frame['index']}
    for condition in CONDITIONS:
        if {p.name for p in (data / condition).glob('*.png')} != expected:
            raise ValueError(f'Unexpected {condition} dataset membership')

    def inspect(index):
        receipt = read_json(data / 'receipts' / f'{index}.json')
        left, top, right, bottom = receipt['chart_box']
        record = dict(image_id=f'{index}.png', resize_mode=mode,
                      source_sha256=receipt['source_sha256'],
                      source_width=receipt['source_size'][0], source_height=receipt['source_size'][1],
                      width=INPUT_SIZE, height=INPUT_SIZE, chart_left=left, chart_top=top,
                      chart_right=right, chart_bottom=bottom,
                      original_video_sha256=receipt['original_video_sha256'])
        for condition in CONDITIONS:
            variant = receipt[condition]
            path = data / variant['image']
            with Image.open(path) as image:
                if image.size != (INPUT_SIZE, INPUT_SIZE) or image.mode != 'RGB':
                    raise ValueError(f'Invalid stimulus geometry for {path}')
            if sha256(path) != variant['image_sha256']:
                raise ValueError(f'Model input hash mismatch for {path}')
            record[f'{condition}_path'] = variant['image']
            record[f'{condition}_sha256'] = variant['image_sha256']
        return record

    with ThreadPoolExecutor(max_workers=8) as pool:
        return pd.DataFrame(pool.map(inspect, frame['index']))


def precision_stats(full, validation, data, mode):
    results = []
    with np.load(data / 'ridge.npz', allow_pickle=False) as ridge:
        weights = ridge['coefficients']
    provenance = read_json(data / 'inference_provenance.json')
    if provenance['pipeline'] != PIPELINE or provenance['resize_mode'] != mode:
        raise ValueError('Precision checks came from a different pipeline or resize mode')
    for row in provenance['reference_checks']:
        index, condition = row['index'], row['condition']
        fold = full.loc[full['index'] == index, 'fold'].item()
        key = f'{index}/{condition}'
        difference = validation[f'{key}/mixed'][0] - validation[f'{key}/fp32'][0]
        results.append(row | dict(ridge_mixed_vs_fp32_shift=float(difference @ weights[fold - 1])))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--fit-only', action='store_true')
    modes.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    data = data_dir(args.mode)
    data.mkdir(parents=True, exist_ok=True)
    full = load_cohort()
    if args.fit_only or not (data / 'ridge.npz').is_file():
        fit_ridge(full, data, args.mode)
    if args.fit_only:
        return
    destination = data / 'interim' if args.partial else output_dir(args.mode)
    destination.mkdir(parents=True, exist_ok=True)
    frame = image_results(full, data, args.mode, partial_run=args.partial)
    summary = condition_stats(frame)
    pairs = paired_stats(frame)
    edges = edge_stats(frame, full, data)
    groups = rating_groups(frame, full)
    with np.load(data / 'precision_validation.npz', allow_pickle=False) as validation:
        precision = precision_stats(full, validation, data, args.mode)
    if not args.partial:
        write_csv('stimulus_manifest.csv', verify_stimuli(frame, data, args.mode), destination)
    write_csv('image_predictions.csv', frame, destination)
    write_csv('decoder_metrics.csv', summary.reset_index(), destination)
    write_csv('paired_contrasts.csv', pairs, destination)
    write_csv('edge_diagnostics.csv', edges.reset_index(), destination)
    write_csv('rating_tertiles.csv', groups, destination)
    write_csv('precision_checks.csv', precision, destination)

    from report_frequency_ablation import write_report
    write_report(frame, summary, pairs, edges, groups, precision, destination,
                 data=data, mode=args.mode, partial=args.partial)
    print(f'Report written for {len(frame):,} matched originals and variants at {destination}', flush=True)


if __name__ == '__main__':
    main()
