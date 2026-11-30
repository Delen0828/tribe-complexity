"""MASSVIS annotations and verified stimulus-onset response files."""
import hashlib
import json

import numpy as np

from stimulus_brain._encoder import PROTOCOL, TRIBE_REPO
from stimulus_brain._io import read_json, sha256
from web.analysis import complexity_tertiles

EXAMPLE_PATH = 'data/massvis/example'
RUNS = {'massvis_all': 'MASSVIS · Full dataset', 'massvis_sample': 'MASSVIS · Sample'}
LABELS = {'complexity': 'Perceived complexity',
 'charts': 'Number of charts',
 'colors': 'Number of distinct colors',
 'quantitative': 'Number of quantitative variables',
 'categorical': 'Number of categorical variables',
 'chart_types': 'Number of distinct chart types',
 'no_text': 'No text',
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


def describe(rows, population):
    definitions = []
    for key, label in LABELS.items():
        if key == 'category':
            definitions.append(dict(key=key, label=label, kind='category', values=CATEGORIES))
        else:
            kind = 'bin' if key == 'complexity' else 'range' if key in COUNTS else 'binary'
            definitions.append(dict(key=key, label=label, kind=kind))
    return complexity_tertiles(rows, definitions, population)


def load_example(root):
    folder = root / EXAMPLE_PATH
    manifest = read_json(folder / 'manifest.json')
    rows = [dict(index=row['index'], score=row['score'], filename=row['filename'],
                 attributes=row['attributes'], image=f'/{EXAMPLE_PATH}/images/{row["index"]}.webp')
            for row in manifest['rows']]
    rows, attributes = describe(rows, rows)
    with np.load(folder / 'maps.npz', allow_pickle=False) as saved:
        maps = saved['maps']
    if maps.shape != (len(rows), 20484) or maps.dtype != np.float32 or not np.isfinite(maps).all():
        raise ValueError('Invalid MASSVIS example responses')
    revision = hashlib.sha256((folder / 'manifest.json').read_bytes() + maps.tobytes()).hexdigest()
    return (dict(dataset='massvis', title='MASSVIS', attributes=attributes, rows=rows,
                 count=len(rows), selected_count=len(rows), complete=True, revision=revision), maps)


def completed_predictions(folder, population):
    for row in population:
        basename = f'prediction_{row["index"]}'
        signal, receipt = folder / f'{basename}.npz', folder / f'{basename}.json'
        if signal.is_file() and receipt.is_file():
            yield row, signal, receipt


def read_cached_response(row, path, receipt_path, selection):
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
        return values[0].copy()


def load_cached(root, dataset, snapshots):
    folder = root / 'run/tribe/outputs' / dataset
    path = folder / 'selection.json'
    if not path.is_file():
        raise FileNotFoundError('MASSVIS predictions unavailable')
    selection = read_json(path)
    predictions = list(completed_predictions(folder, selection['rows']))
    if not predictions:
        raise FileNotFoundError('No completed MASSVIS predictions')
    files = [path] + [f for _, signal, receipt in predictions for f in (signal, receipt)]
    fingerprint = hashlib.sha256(json.dumps([
        (p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files]).encode()).hexdigest()
    previous = snapshots.get(dataset)
    if previous is not None and previous[0]['revision'] == fingerprint:
        return previous
    prefix = '/' + folder.relative_to(root).as_posix()
    rows = [dict(index=row['index'], score=row['score'], filename=row['filename'],
                 attributes=row['attributes'], image=f'{prefix}/inputs/{row["index"]}.png')
            for row, _, _ in predictions]
    rows, attributes = describe(rows, selection['rows'])
    maps = np.stack([read_cached_response(row, signal, receipt, selection) for row, signal, receipt in predictions])
    count, selected = len(rows), len(selection['rows'])
    snapshots[dataset] = (dict(dataset=dataset, title=RUNS[dataset], attributes=attributes, rows=rows,
                               count=count, selected_count=selected, complete=count == selected,
                               revision=fingerprint), maps)
    return snapshots[dataset]
