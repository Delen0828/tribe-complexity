"""MASSVIS annotations and verified stimulus-onset response files."""
import csv
import hashlib
import json
import math
import os
import re

import numpy as np

from stimulus_brain._encoder import PROTOCOL, TRIBE_REPO, image_protocol
from stimulus_brain._io import atomic_output, read_json, sha256
from stimulus_brain._responses import MANIFEST_NAME, load_response_run, read_response, response_name
from web.analysis import TERTILE_LABELS, tertile_membership

MASSVIS_PATH = 'run/tribe/outputs'
MASSVIS_PATHS = (MASSVIS_PATH, f'asset/{MASSVIS_PATH}')
SELECTION_PATH = 'massvis_all/selection.json'
FIT_PATH = f'massvis_fit/{MANIFEST_NAME}'
IVC_PATH = 'asset/data/massvis/annotations/output/ivc.csv'
IVC_FIT_PATH = 'asset/data/massvis/annotations/output/ivc_fit.csv'
EDGE_DENSITY_PATH = 'asset/data/massvis/annotations/output/edge_density.csv'
CACHE_FOLDERS = ('massvis_all', 'complexity_comparison/completed', 'massvis_sample',
                 'gpu_smoke', 'complexity_comparison/recovered_run')
RECOVERED = 'complexity_comparison/recovered'
ANNOTATIONS_PATH = 'data/massvis/annotations/output/labels.json'
ORIGINAL_IMAGE_PATH = r'data/(?:government|news|science|vis[123])/[^/]+\.png'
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


def describe(rows, population, ivc_scores=None, edge_scores=None):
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
    image_metrics = []
    for key, label, field, values in (('ivc', 'IVC complexity', 'ivc_score', ivc_scores),
                                      ('edge_density', 'Edge density', 'edge_density', edge_scores)):
        if not values:
            continue
        groups = tertile_membership(values)
        image_metrics.append(dict(key=key, label=label, kind='tertile',
                                  values=TERTILE_LABELS, numeric_field=field))
        for row in rows:
            index = row['index']
            row['attributes'][key] = groups[index]
            row[field] = values[index]
    definitions[1:1] = image_metrics
    return rows, definitions


def image_score_paths(root, resize_mode='pad'):
    paths = {'ivc_score': root / (IVC_FIT_PATH if resize_mode == 'fit' else IVC_PATH),
             'edge_density': root / EDGE_DENSITY_PATH}
    return {field: path for field, path in paths.items() if path.is_file()}


def read_image_scores(path, population, field, *, require_complete=True):
    expected = {row['index']: row['sha256'] for row in population}
    scores = {}
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            index = int(row['index'])
            if expected.get(index) != row['source_sha256']:
                continue
            score = float(row[field])
            if (index in scores or not math.isfinite(score)
                    or (field == 'edge_density' and not 0 <= score <= 1)):
                raise ValueError(f'Invalid {field} for MASSVIS image {index}')
            scores[index] = score
    # Analysis ranks against the full selection so groups are stable as predictions arrive.
    return scores if not require_complete or scores.keys() == expected.keys() else None


def massvis_outputs(root):
    return next((root / path for path in MASSVIS_PATHS
                 if (root / path / SELECTION_PATH).is_file()), None)


def scored_annotations(root):
    labels = root / 'asset' / ANNOTATIONS_PATH
    if not labels.is_file():
        labels = root / ANNOTATIONS_PATH
    if not labels.is_file():
        raise FileNotFoundError('MASSVIS annotations are unavailable. Extract the asset bundle described in README.md.')

    with labels.open(encoding='utf-8') as file:
        rows = json.load(file)
    scores = {}
    paths = image_score_paths(root)
    outputs = massvis_outputs(root)
    if paths and outputs is not None:
        population = read_json(outputs / SELECTION_PATH)['rows']
        scores = {field: read_image_scores(path, population, field, require_complete=False)
                  for field, path in paths.items()}
    ivc_scores = scores.get('ivc_score', {})
    edge_scores = scores.get('edge_density', {})
    for row in rows:
        row['ivc_score'] = ivc_scores.get(row['index'])
        row['edge_density'] = edge_scores.get(row['index'])
    return rows


def explorer_annotations(root):
    rows = scored_annotations(root)
    cached = {}
    folders = (*(f'{name}/inputs' for name in CACHE_FOLDERS), RECOVERED)
    for location in MASSVIS_PATHS:
        outputs = root / location
        for folder in folders:
            for image in (outputs / folder).glob('*.png'):
                if image.stem.isdecimal() and image.is_file() and image.resolve() == image:
                    cached.setdefault(int(image.stem), (image, folder == RECOVERED))

    for row in rows:
        original = row['image_path']
        image, recovered = cached.get(row['index'], (None, False))
        if original and re.fullmatch(ORIGINAL_IMAGE_PATH, original):
            for base in (root, root / 'asset'):
                candidate = base / original
                if candidate.is_file() and candidate.resolve() == candidate:
                    image, recovered = candidate, False
                    break
        row['image_path'] = image.relative_to(root).as_posix() if image else None
        if recovered:
            row['image_match'] = 'recovered'
    return rows


def complexity_relationship(root, metric):
    from scipy.stats import linregress, t

    variables = {'ivc': ('IVC complexity', 'ivc_score', 1),
                 'edge_density': ('Edge density', 'edge_density', 100)}
    if metric not in variables:
        raise ValueError('Choose IVC complexity or edge density.')
    label, field, scale = variables[metric]
    rows = scored_annotations(root)
    points = []
    for row in rows:
        x = row[field]
        y = row.get('mean_human_complexity_rating')
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            points.append(dict(index=row['index'], x=x * scale, y=y))

    result = dict(label=label, unit='%' if scale == 100 else '', points=points,
                  total_count=len(rows), fit=None)
    if len(points) < 2:
        return result
    x = [point['x'] for point in points]
    y = [point['y'] for point in points]
    if min(x) == max(x):
        return result

    if min(y) == max(y):
        result['fit'] = dict(slope=0.0, intercept=y[0], r=None, r_squared=None,
                             p_value=None, slope_ci=None)
    else:
        fit = linregress(x, y)
        degrees = len(points) - 2
        margin = float(t.ppf(0.975, degrees) * fit.stderr) if degrees else None
        result['fit'] = dict(slope=float(fit.slope), intercept=float(fit.intercept),
                             r=float(fit.rvalue), r_squared=float(fit.rvalue ** 2),
                             p_value=float(fit.pvalue) if degrees else None,
                             slope_ci=[float(fit.slope) - margin, float(fit.slope) + margin]
                             if margin is not None else None)
    return result


def fit_manifest(root):
    return next((root / path / FIT_PATH for path in MASSVIS_PATHS
                 if (root / path / FIT_PATH).is_file()), None)


def cached_predictions(outputs, population):
    remaining = {row['index']: row for row in population}
    for name in CACHE_FOLDERS:
        if not remaining:
            break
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


def read_still_rgb(source):
    from PIL import Image

    with Image.open(source) as image:
        rgba = image.convert('RGBA')
    white = Image.new('RGBA', rgba.size, 'white')
    white.alpha_composite(rgba)
    return white.convert('RGB')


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


def fit_predictions(root, outputs, population, run, directory):
    encoding = run['encoding']
    if encoding.get('encoder') != 'tribev2' or encoding['protocol'] != image_protocol('fit'):
        raise ValueError('The MASSVIS fit cache requires TRIBE v2 fit responses.')
    hashes = run.get('source_hashes')
    if not isinstance(hashes, dict):
        raise ValueError('The MASSVIS fit cache is missing source hashes.')
    images = cached_image_sources(outputs, population)
    rows = {str(row['index']): row for row in population}
    for stimulus_id, record in run['responses'].items():
        row = rows.get(stimulus_id)
        if row is None:
            raise ValueError(f'Unknown MASSVIS fit stimulus {stimulus_id}.')
        digest = hashes.get(stimulus_id)
        image, cached_digest = images.get(row['index'], (None, None))
        if image is None or digest != cached_digest or not image.is_file():
            image, original_digest = verified_image_source(root, row, {})
            if digest != original_digest:
                raise ValueError(f'Source mismatch for MASSVIS fit stimulus {stimulus_id}.')
        yield dict(row, sha256=digest), directory / response_name(stimulus_id), record, image


def load_maps(cache, revision, predictions, selection, progress):
    shape = (len(predictions), 20484)
    dtype = np.dtype('<f4')
    header = revision.encode('ascii')
    try:
        with cache.open('rb') as handle:
            if (handle.read(len(header)) == header
                    and os.fstat(handle.fileno()).st_size == len(header) + math.prod(shape) * dtype.itemsize):
                return np.memmap(handle, mode='r', dtype=dtype, offset=len(header), shape=shape)
    except (OSError, ValueError):
        pass

    maps = np.empty(shape, dtype=dtype)
    if progress:
        progress('Reading responses…', 0, len(maps))
    for i, (row, signal, receipt, _) in enumerate(predictions, start=1):
        if isinstance(receipt, dict):
            values, _ = read_response(signal.parent, receipt)
            maps[i - 1] = values[0]
        else:
            maps[i - 1] = read_cached_response(row, signal, receipt, selection)
        if progress and (i % 64 == 0 or i == len(maps)):
            progress('Reading responses…', i, len(maps))
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(cache, 'wb') as handle:
            handle.write(header)
            handle.write(memoryview(maps).cast('B'))
    except OSError:
        # A read-only or full cache directory can still serve verified responses.
        pass
    return maps


def load_cached(root, snapshot, progress=None, *, resize_mode='pad'):
    if progress:
        progress('Finding saved responses…')
    outputs = massvis_outputs(root)
    if outputs is None:
        raise FileNotFoundError('MASSVIS is unavailable. Set up the local MASSVIS cache as described in README.md.')
    path = outputs / SELECTION_PATH
    root_prefix = root.as_posix().rstrip('/') + '/'
    file_stats = []

    def track(file):
        stat = file.stat()
        file_stats.append((file.as_posix().removeprefix(root_prefix), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))

    track(path)
    selection = read_json(path)
    population = selection['rows']
    if resize_mode == 'fit':
        manifest = fit_manifest(root)
        if manifest is None:
            raise FileNotFoundError('MASSVIS fit responses are unavailable. See README.md for inference setup.')
        track(manifest)
        run = load_response_run(manifest)
        if not run['responses']:
            raise FileNotFoundError('No completed MASSVIS fit predictions yet.')
        for key in sorted(run['responses']):
            track(manifest.parent / response_name(key))
        predictions = fit_predictions(root, outputs, population, run, manifest.parent)
    else:
        predictions = sorted(cached_predictions(outputs, population), key=lambda item: item[0]['index'])
        if not predictions:
            raise FileNotFoundError('No completed MASSVIS predictions.')
        recovered = outputs / RECOVERED
        for _, signal, receipt, image in predictions:
            track(signal)
            track(receipt)
            if image.parent == recovered:
                track(image)
                track(image.with_suffix('.json'))
    maps_revision = hashlib.sha256(json.dumps(['massvis-v1', resize_mode, file_stats]).encode()).hexdigest()
    score_paths = image_score_paths(root, resize_mode)
    fingerprint = maps_revision
    if score_paths:
        start = len(file_stats)
        for path in score_paths.values():
            track(path)
        fingerprint = hashlib.sha256(json.dumps([maps_revision, *file_stats[start:]]).encode()).hexdigest()
    if snapshot is not None and snapshot[0]['revision'] == fingerprint:
        return snapshot
    if resize_mode == 'fit':
        predictions = sorted(predictions, key=lambda item: item[0]['index'])
    rows = []
    for row, _, _, image in predictions:
        path = image.as_posix()
        if not path.startswith(root_prefix):
            raise ValueError(f'MASSVIS image is outside the lab directory: {image}')
        rows.append(dict(index=row['index'], score=row['score'], filename=row['filename'],
                         attributes=row['attributes'], image=path[len(root_prefix) - 1:]))
    scores = {field: read_image_scores(path, population, field) for field, path in score_paths.items()}
    rows, attributes = describe(rows, population, scores.get('ivc_score'), scores.get('edge_density'))
    count, selected = len(rows), len(population)
    cache = root / 'run/tribe/cache/visualizer' / f'massvis-{resize_mode}.f32'
    maps = load_maps(cache, maps_revision, predictions, selection, progress)
    metadata = dict(dataset='massvis_fit' if resize_mode == 'fit' else 'massvis', title='MASSVIS',
                    resize_mode=resize_mode, attributes=attributes, rows=rows,
                    count=count, selected_count=selected, complete=count == selected,
                    revision=fingerprint,
                    source_hashes={row['index']: row['sha256'] for row, *_ in predictions})
    return metadata, maps
