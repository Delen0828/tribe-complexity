"""Plot held-out V-JEPA 2 and metadata scores on the post-preprocessing frequency stimuli."""
import argparse
import hashlib
from functools import partial

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_frequency_ablation import ALPHA, FOLDS, load_cohort
from compare_sources import ANNOTATIONS, CATEGORIES, COUNTS, FLAGS
from encode_frequency_ablation import read_frame
from extract_vjepa2 import DIMENSIONS, FIT_OUTPUT, MODELS, VIDEO_REPO, encode_frames, load_encoder
from prepare_frequency_ablation import CONDITIONS, PIPELINE, data_dir, output_dir
from report_frequency_ablation import configure_plot, paired_prediction_plot
from stimulus_brain._io import atomic_output, read_json, sha256

REVISION = MODELS[VIDEO_REPO]['revision']


def read_receipts(frame, mode):
    data = data_dir(mode)
    receipts = [read_json(data / 'receipts' / f'{index}.json') for index in frame['index']]
    for index, receipt in zip(frame['index'], receipts, strict=True):
        if (receipt['index'], receipt['pipeline'], receipt['resize_mode']) != (index, PIPELINE, mode):
            raise ValueError(f'Unexpected {mode} stimulus receipt for image {index}')
    return pd.DataFrame(receipts).set_index('index')


def fit_controls(receipts):
    cache = FIT_OUTPUT / 'ridge-interpretability'
    archive = cache / 'vjepa2_controls.npz'
    manifest = cache / 'vjepa2_controls.json'
    if not archive.is_file() or not manifest.is_file():
        return None
    info = read_json(manifest)
    if (info['preprocess'] != 'fit' or info['revision'] != REVISION
            or info['archive_sha256'] != sha256(archive)):
        raise ValueError('Unexpected Fit V-JEPA 2 controls archive')
    with np.load(archive, allow_pickle=False) as saved:
        ids = saved['index']
        hashes = receipts.loc[ids, list(CONDITIONS)].map(lambda entry: entry['image_sha256'])
        lines = (f"{index}:{':'.join(row)}\n" for index, *row in hashes.itertuples(name=None))
        if hashlib.sha256(''.join(lines).encode()).hexdigest() != info['image_manifest']:
            raise ValueError('Fit V-JEPA 2 controls and frequency stimuli differ')
        return pd.Index(ids), {condition: saved[condition] for condition in CONDITIONS}


def vjepa_features(frame, mode):
    data = data_dir(mode)
    receipts = read_receipts(frame, mode)
    controls = fit_controls(receipts) if mode == 'fit' else None
    ids = frame['index'].to_numpy()
    positions = controls[0].get_indexer(ids) if controls else np.full(len(ids), -1)
    available = positions >= 0
    matrices = {}
    encoder = None
    for condition in CONDITIONS:
        entries = receipts.loc[ids, condition]
        hashes = entries.map(lambda entry: entry['image_sha256']).to_numpy(dtype=str)
        cache = data / f'vjepa2_{condition}_embeddings.npz'
        features = None
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                if (saved['revision'].item() == REVISION and np.array_equal(saved['index'], ids)
                        and np.array_equal(saved['image_sha256'], hashes)):
                    features = saved['embeddings']
        if features is None:
            features = np.empty((len(ids), DIMENSIONS), dtype=np.float32)
            if controls:
                features[available] = controls[1][condition][positions[available]]
            if not available.all():
                if encoder is None:
                    encoder = load_encoder()
                features[~available] = encode_frames(
                    *encoder, entries.iloc[~available].tolist(), partial(read_frame, data),
                    f'{mode.title()} {condition} images', do_resize=False, do_center_crop=False,
                )
            with atomic_output(cache, 'wb') as handle:
                np.savez(handle, embeddings=features, index=ids, image_sha256=hashes, revision=REVISION)
        if features.shape != (len(ids), DIMENSIONS) or not np.isfinite(features).all():
            raise ValueError(f'Invalid V-JEPA 2 embeddings for {mode} {condition}')
        matrices[condition] = features
    return matrices


def metadata_features(frame):
    annotations = pd.read_csv(ANNOTATIONS / 'source/annotations.csv').set_index('image_id')
    metadata = annotations.loc[frame['image_id'], ['category', *COUNTS, *FLAGS]]
    design = metadata[COUNTS + FLAGS].copy()
    if (not metadata['category'].isin(CATEGORIES).all() or not metadata[FLAGS].isin([0, 1]).all().all()
            or not np.isfinite(metadata[COUNTS]).all().all() or (metadata[COUNTS] < 0).any().any()):
        raise ValueError('Invalid published metadata inputs')
    for code in CATEGORIES:
        design[f'source_{code}'] = metadata['category'] == code
    return design.to_numpy(dtype=np.float64)


def fold_predictions(frame, matrices):
    ratings = frame['observed_pc'].to_numpy()
    representatives = frame['image_id'] == frame['representative']
    predictions = np.full((len(frame), len(matrices)), np.nan)
    with threadpool_limits(limits=8):
        for fold in range(1, FOLDS + 1):
            test = frame['fold'] == fold
            train = ~test & representatives
            assert set(frame.loc[train, 'stimulus_identity']).isdisjoint(frame.loc[test, 'stimulus_identity'])
            clean = matrices['original'][train].astype(np.float64, copy=False)
            scaler = StandardScaler(copy=False).fit(clean)
            ridge = Ridge(alpha=ALPHA, solver='cholesky', copy_X=False)
            ridge.fit(scaler.transform(clean), ratings[train])
            for column, features in enumerate(matrices.values()):
                held_out = features[test].astype(np.float64, copy=False)
                predictions[test, column] = ridge.predict(scaler.transform(held_out))
    if not np.isfinite(predictions).all():
        raise ValueError('Missing held-out complexity predictions')
    return pd.DataFrame(predictions, columns=[f'{condition}_prediction' for condition in matrices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('fit', 'pad', 'both'), default='both')
    args = parser.parse_args()
    modes = ('fit', 'pad') if args.mode == 'both' else (args.mode,)
    frame = load_cohort()
    metadata = fold_predictions(frame, {'original': metadata_features(frame)})
    metadata = metadata.assign(high_prediction=metadata.original_prediction,
                               low_prediction=metadata.original_prediction)
    configure_plot()
    for mode in modes:
        destination = output_dir(mode)
        paired_prediction_plot(metadata, destination, name='predicted_vs_original_metadata',
                               title=f'MASSVIS metadata · {mode.title()}\nSame published annotations in all conditions')
        predictions = fold_predictions(frame, vjepa_features(frame, mode))
        paired_prediction_plot(predictions, destination, name='predicted_vs_original_vjepa2',
                               title=f'V-JEPA 2 · {mode.title()}')
        shifts = predictions[['high_prediction', 'low_prediction']].sub(predictions.original_prediction, axis=0)
        print(f'{mode.title()}: {len(frame):,} held-out charts, V-JEPA 2 mean shifts '
              f'{shifts.high_prediction.mean():+.2f} high, {shifts.low_prediction.mean():+.2f} low', flush=True)


if __name__ == '__main__':
    main()
