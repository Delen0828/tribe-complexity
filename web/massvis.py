"""MASSVIS annotations and verified stimulus-onset response files."""
import csv
import hashlib
import json
import math

import numpy as np

from stimulus_brain._encoder import PROTOCOL, TRIBE_REPO
from stimulus_brain._io import read_json, sha256
from web.analysis import TERTILE_LABELS, tertile_membership

MASSVIS_PATH = 'run/tribe/outputs'
MASSVIS_PATHS = (MASSVIS_PATH, f'asset/{MASSVIS_PATH}')
SELECTION_PATH = 'massvis_all/selection.json'
IVC_PATH = 'asset/data/massvis/annotations/output/ivc.csv'
IVC_FIT_PATH = 'asset/data/massvis/annotations/output/ivc_fit.csv'
CACHE_FOLDERS = ('massvis_all', 'complexity_comparison/completed', 'massvis_sample',
                 'gpu_smoke', 'complexity_comparison/recovered_run')
RECOVERED = 'complexity_comparison/recovered'
LABELS = {'complexity': 'Perceived complexity',
 'charts': 'Number of charts',
 'colors': 'Number of distinct colors',
 'quantitative': 'Number of quantitative variables',
 'categorical': 'Number of categorical variables',
 'chart_types': 'Number of distinct chart types',
 'no_text': 'Text presence',
 'axes_labels': 'Axis labels',
 'axes_text': 'Axis text',
 'titles': 'Titles',
 'annotations': 'Annotations',
 'captions': 'Captions',
 'legend_text': 'Legend text',
 'legend_title': 'Legend titles',
 'text_only': 'Text only',
 'black_and_white': 'Black and white',
 'background_color': 'Non-white background',
 'multi_panel': 'Multiple panels',
 'area': 'Area chart',
 'bar': 'Bar chart',
 'circle': 'Circle chart',
 'diagram': 'Diagram',
 'distribution': 'Distribution chart',
 'grid_or_matrix': 'Grid or matrix',
 'line': 'Line chart',
 'map': 'Map',
 'point': 'Point chart',
 'table': 'Table',
 'text': 'Text chart',
 'trees_or_networks': 'Trees or networks',
 'category': 'Source category'}
COUNTS = ('charts', 'colors', 'quantitative', 'categorical', 'chart_types')
CATEGORIES = {'G': 'Government', 'I': 'Infographic', 'N': 'News', 'S': 'Science'}


def describe(rows, population, ivc_scores=None, ivc_fit_scores=None):
    scores = {row['index']: row['score'] for row in population}
    if not scores or not all(math.isfinite(value) and 0 <= value <= 100 for value in scores.values()):
        raise ValueError('Invalid perceived complexity scores')
    perceived = tertile_membership(scores)
    definitions = []
    for key, label in LABELS.items():
        if key == 'complexity':
            definitions.append(dict(key=key, label=label, kind='tertile',
                                    values=TERTILE_LABELS, numeric_field='score'))
        elif key == 'category':
            definitions.append(dict(key=key, label=label, kind='category', values=CATEGORIES))
        elif key == 'no_text':
            definitions.append(dict(key=key, label=label, kind='binary',
                                    values={'0': 'With text', '1': 'Without text'}))
        else:
            kind = 'range' if key in COUNTS else 'binary'
            definitions.append(dict(key=key, label=label, kind=kind))
    rows = [dict(row, attributes=dict(row['attributes'], complexity=perceived[row['index']]))
            for row in rows]
    ivc_definitions = []
    for key, label, field, scores in (
            ('ivc', 'IVC complexity (pad)', 'ivc_score', ivc_scores),
            ('ivc_fit', 'IVC complexity (fit)', 'ivc_fit_score', ivc_fit_scores)):
        if not scores:
            continue
        groups = tertile_membership(scores)
        ivc_definitions.append(dict(key=key, label=label, kind='tertile',
                                    values=TERTILE_LABELS, numeric_field=field))
        for row in rows:
            index = row['index']
            row['attributes'][key] = groups[index]
            row[field] = scores[index]
    definitions[1:1] = ivc_definitions
    return rows, definitions


def read_ivc_scores(path, population):
    expected = {row['index']: row['sha256'] for row in population}
    scores = {}
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            index = int(row['index'])
            if expected.get(index) != row['source_sha256']:
                continue
            score = float(row['ivc_score'])
            if index in scores or not math.isfinite(score):
                raise ValueError(f'Invalid IVC score for MASSVIS image {index}')
            scores[index] = score
    # Rank against the full selection so groups are stable as predictions arrive.
    return scores if scores.keys() == expected.keys() else None


def massvis_outputs(root):
    return next((root / path for path in MASSVIS_PATHS
                 if (root / path / SELECTION_PATH).is_file()), None)


def cached_predictions(outputs, population):
    remaining = {row['index']: row for row in population}
    for name in CACHE_FOLDERS:
        directory = outputs / name
        for receipt in sorted(directory.glob('prediction_*.json')):
            index = receipt.stem.removeprefix('prediction_')
            if not index.isdecimal() or int(index) not in remaining:
                continue
            signal = receipt.with_suffix('.npz')
            if not signal.is_file():
                continue
            row = remaining.pop(int(index))
            image = directory / 'inputs' / f'{index}.png'
            if name == f'{RECOVERED}_run':
                recovery = outputs / RECOVERED / f'{index}.json'
                image = recovery.with_suffix('.png')
                info = read_json(recovery)
                if info['original_sha256'] != row['sha256'] or sha256(image) != info['recovered_sha256']:
                    raise ValueError(f'Invalid MASSVIS recovery for {index}')
                row = dict(row, sha256=info['recovered_sha256'])
            yield row, signal, receipt, image


def cached_image_sources(outputs, population):
    return {row['index']: (image, row['sha256'])
            for row, _, _, image in cached_predictions(outputs, population)}


def verified_image_source(root, row, cached_inputs):
    original = (root / row['image_path'], row['sha256'])
    cached = cached_inputs.get(row['index'])
    candidates = (cached, original) if cached else (original,)
    for path, expected in candidates:
        if path.is_file() and sha256(path) == expected:
            return path, expected
    raise ValueError(f'No verified image for MASSVIS image {row["index"]}: {row["filename"]}')


def read_cached_response(row, path, receipt_path, selection, *, full=False):
    receipt = read_json(receipt_path)
    identity = dict(protocol=PROTOCOL['name'], source_sha256=row['sha256'],
                    background_rgb=selection['background_rgb'], model=TRIBE_REPO)
    if selection.get('precision', 'fp32') != 'fp32':
        identity['precision'] = selection['precision']
    if receipt['identity'] != identity or sha256(path) != receipt['prediction_sha256']:
        raise ValueError(f'Stale or corrupted MASSVIS prediction for {row["index"]}')
    with np.load(path, allow_pickle=False) as saved:
        values = saved['predictions']
        if values.shape != (3, 20484) or not np.isfinite(values).all():
            raise ValueError(f'Invalid MASSVIS prediction for {row["index"]}')
        np.testing.assert_array_equal(saved['times'], [0, 1, 2])
        return values if full else values[0].copy()


def load_cached(root, snapshot, progress=None):
    if progress:
        progress('Finding saved responses…')
    outputs = massvis_outputs(root)
    if outputs is None:
        raise FileNotFoundError('MASSVIS is unavailable. Set up the local MASSVIS cache as described in README.md.')
    path = outputs / SELECTION_PATH
    selection = read_json(path)
    predictions = sorted(cached_predictions(outputs, selection['rows']), key=lambda item: item[0]['index'])
    if not predictions:
        raise FileNotFoundError('No completed MASSVIS predictions.')
    files = [path] + [f for _, signal, receipt, _ in predictions for f in (signal, receipt)]
    ivc_paths = [root / name for name in (IVC_PATH, IVC_FIT_PATH)]
    files.extend(path for path in ivc_paths if path.is_file())
    fingerprint = hashlib.sha256(json.dumps([
        (p.relative_to(root).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
        for p in files]).encode()).hexdigest()
    if snapshot is not None and snapshot[0]['revision'] == fingerprint:
        return snapshot
    rows = [dict(index=row['index'], score=row['score'], filename=row['filename'],
                 attributes=row['attributes'], image='/' + image.relative_to(root).as_posix())
            for row, _, _, image in predictions]
    ivc_scores = [read_ivc_scores(path, selection['rows']) if path.is_file() else None
                  for path in ivc_paths]
    rows, attributes = describe(rows, selection['rows'], *ivc_scores)
    count, selected = len(rows), len(selection['rows'])
    maps = np.empty((count, 20484), dtype=np.float32)
    if progress:
        progress('Reading responses…', 0, count)
    for i, (row, signal, receipt, _) in enumerate(predictions, start=1):
        maps[i - 1] = read_cached_response(row, signal, receipt, selection)
        if progress and (i % 64 == 0 or i == count):
            progress('Reading responses…', i, count)
    metadata = dict(dataset='massvis', title='MASSVIS', resize_mode='pad', attributes=attributes, rows=rows,
                    count=count, selected_count=selected, complete=count == selected,
                    revision=fingerprint,
                    source_hashes={row['index']: row['sha256'] for row, *_ in predictions})
    return metadata, maps
