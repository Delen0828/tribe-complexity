"""Serve the visualizer and render selected prediction aggregates with Nilearn."""
import argparse
import errno
from collections import OrderedDict
import csv
from functools import partial
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import threading
import webbrowser
from urllib.parse import parse_qs, unquote, urlsplit, urlunsplit

import numpy as np

from stimulus_brain._io import read_json
from web.analysis import RESPONSE_COLOR_LIMITS, aggregate_xy
from web.evaluation import cuda_backend, evaluate
from web.lab import MAX_FORM_BYTES, UPLOAD_ID, UPLOAD_PATH, UploadError, Uploads, parse_upload
from web.massvis import (CATEGORIES, CACHE_FOLDERS, EDGE_DENSITY_PATH, MASSVIS_PATH,
                         ORIGINAL_IMAGE_PATH, RECOVERED, SELECTION_PATH, complexity_relationship,
                         explorer_annotations, fit_manifest, load_cached, massvis_outputs,
                         read_image_scores)

ROOT = Path(__file__).resolve().parents[1]
PROGRESS_MIME = 'application/x-ndjson'
COMPARISON_PATH = 'VSS-study/outputs/source-comparison/IVC/predictions.csv'
PUBLIC_ASSETS = re.compile(
    r'web/lab/(?:index\.html|lab\.(?:css|js)|'
    r'(?:interpretability|massvis-explorer|massvis-relationship|prediction-comparison)\.(?:html|css|js)'
    r'|prediction-comparison-chart\.js)'
    rf'|(?:asset/)?{ORIGINAL_IMAGE_PATH}'
    rf'|(?:asset/)?{MASSVIS_PATH}/(?:{"|".join(CACHE_FOLDERS)})/inputs/\d+\.png'
    rf'|(?:asset/)?{MASSVIS_PATH}/{RECOVERED}/\d+\.png'
    rf'|{MASSVIS_PATH}/complexity_comparison/ridge_interpretability/(?:(?:pad|fit)/)?(?:report\.json|'
    r'[0-9a-f]{64}/(?:ablation|permutation|region_only|haufe-[0-2])-'
    r'(?:both-ventral|(?:left|right)-(?:lateral|medial))\.png)'
)


class Visualizer:
    def __init__(self, root=ROOT, *, public=False, device='auto', cpu_threads=2):
        self.root = Path(root).resolve()
        self.public = public
        self.uploads = Uploads(self.root, device=device, cpu_threads=cpu_threads)
        self.device = device
        self.massvis_snapshots = {}
        self.massvis_locks = {mode: threading.Lock() for mode in ('pad', 'fit')}
        self.cpu_threads = cpu_threads
        self.grids = OrderedDict()
        self.lock = threading.RLock()
        self.plot_lock = threading.Lock()
        self.training_lock = threading.Lock()

    def catalog(self):
        available = massvis_outputs(self.root) is not None
        return [dict(id='massvis', label='MASSVIS (TRIBE pad)', available=available),
                dict(id='massvis_fit', label='MASSVIS (TRIBE fit)',
                     available=available and fit_manifest(self.root) is not None)]

    def prediction_comparison(self):
        columns = ('ivc', 'observed_pc', 'tribe_prediction', 'metadata_prediction',
                   'tribe_absolute_error', 'metadata_absolute_error')
        edge_scores = {}
        edge_path = self.root / EDGE_DENSITY_PATH
        outputs = massvis_outputs(self.root)
        if edge_path.is_file() and outputs is not None:
            population = read_json(outputs / SELECTION_PATH)['rows']
            scores = read_image_scores(edge_path, population, 'edge_density', require_complete=False)
            edge_scores = {f'{index}.png': score for index, score in scores.items()}

        predictions = []
        with (self.root / COMPARISON_PATH).open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                ivc_cell, pc_cell = row['evaluation_cell'].split(' / ')
                predictions.append(dict(
                    image_id=row['image_id'], category=CATEGORIES.get(row['category'], row['category']),
                    ivc_cell=ivc_cell.removesuffix(' IVC'), pc_cell=pc_cell.removesuffix(' PC'),
                    edge_density=edge_scores.get(row['image_id']), edge_density_cell=None,
                    group=row['group'] or 'Middle cells', fold=int(row['fold']),
                    bar='Yes' if row['bar'] == '1' else 'No', map='Yes' if row['map'] == '1' else 'No',
                    background_color='Yes' if row['background_color'] == '1' else 'No',
                    multi_panel='Yes' if row['multi_panel'] == '1' else 'No',
                    **{key: float(row[key]) for key in columns},
                ))

        # Use each fold's training images to set cutoffs, as for the saved IVC cells.
        scored = [row for row in predictions if row['edge_density'] is not None]
        for fold in {row['fold'] for row in scored}:
            training = [row['edge_density'] for row in scored if row['fold'] != fold]
            if not training:
                continue
            lower, upper = np.quantile(training, [1 / 3, 2 / 3], method='linear')
            for row in scored:
                if row['fold'] == fold:
                    value = row['edge_density']
                    row['edge_density_cell'] = 'Low' if value < lower else 'High' if value > upper else 'Middle'
        return predictions

    def load(self, dataset, progress=None, *, revision=None):
        if dataset in ('massvis', 'massvis_all', 'massvis_fit'):
            mode = 'fit' if dataset == 'massvis_fit' else 'pad'
            snapshot = self.massvis_snapshots.get(mode)
            if snapshot is not None and snapshot[0]['revision'] == revision:
                return snapshot
            with self.massvis_locks[mode]:
                snapshot = self.massvis_snapshots.get(mode)
                if snapshot is not None and snapshot[0]['revision'] == revision:
                    return snapshot
                snapshot = load_cached(self.root, snapshot, progress, resize_mode=mode)
                self.massvis_snapshots[mode] = snapshot
                return snapshot
        if re.fullmatch(UPLOAD_ID, dataset):
            return self.uploads.load(dataset, progress)
        raise FileNotFoundError('Predictions unavailable')

    def report(self, dataset, progress=None, *, revision=None):
        metadata, _ = self.load(dataset, progress)
        if revision is not None and metadata['revision'] == revision:
            return None
        return {key: value for key, value in metadata.items() if key != 'source_hashes'}

    def train_and_test(self, config, progress=None):
        required = {'dataset', 'target', 'mode', 'models', 'train_percent'}
        if (not isinstance(config, dict) or not required <= config.keys()
                or config.keys() - required - {'selected_group', 'revision'}
                or not isinstance(config['dataset'], str)):
            raise ValueError('Invalid model settings.')
        if not self.training_lock.acquire(blocking=False):
            raise UploadError('A model is training. Try again when it finishes.', 409)
        try:
            dataset = config['dataset']
            revision = config.get('revision')
            metadata, maps = self.load(dataset, progress, revision=revision)
            if revision is not None and revision != metadata['revision']:
                raise ValueError('Predictions changed. Reopen the dataset before training.')
            return evaluate(metadata, maps, threads=self.cpu_threads, progress=progress, device=self.device,
                            **{key: value for key, value in config.items() if key not in ('dataset', 'revision')})
        finally:
            self.training_lock.release()

    def analysis(self, dataset, x, y, statistic, *, revision=None):
        metadata, maps = self.load(dataset, revision=revision)
        limit = RESPONSE_COLOR_LIMITS.get(statistic)
        identity = ['response-model-units-v1', limit, metadata['revision'], dataset, x, y, statistic]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        with self.lock:
            if key not in self.grids:
                self.grids[key] = aggregate_xy(metadata['rows'], maps, metadata['attributes'], x, y, statistic)
            grid = self.grids[key]
            self.grids.move_to_end(key)
            while len(self.grids) > 4:
                self.grids.popitem(last=False)
        cells = [{k: v for k, v in cell.items() if k != 'values'} for cell in grid['cells']]
        return dict(id=key, revision=metadata['revision'], axes=grid['axes'], cells=cells,
                    limit=grid['limit'], color_scale='fixed-model-units')

    def render(self, grid_id, x, y, views, source=None):
        if views not in ('inferior', 'four', 'all'):
            raise ValueError('Invalid cortical view')
        digest = hashlib.sha256(json.dumps([grid_id, x, y, views, 'nilearn-v1']).encode()).hexdigest()
        cache = self.root / 'run/tribe/cache/visualizer' / f'{digest}.png'
        if cache.is_file():
            return cache.read_bytes()
        if grid_id not in self.grids and source:
            refreshed = self.analysis(source.get('dataset', 'massvis'),
                                      source.get('x_axis', ''), source.get('y_axis', ''),
                                      source.get('statistic', 'mean'), revision=source.get('revision'))
            if refreshed['id'] != grid_id:
                raise ValueError('Predictions changed; refresh the grid')
        with self.lock:
            grid = self.grids.get(grid_id)
            if grid is None:
                raise ValueError('Analysis expired; refresh the grid')
            cell = next((c for c in grid['cells'] if str(c['x']) == x and str(c['y']) == y), None)
            if cell is None or not cell['count']:
                raise ValueError('Empty cell')
        with self.plot_lock:
            if not cache.is_file():
                # Nilearn/Matplotlib are loaded only when the browser requests a map.
                os.environ.setdefault('MPLCONFIGDIR', str(self.root / 'run/tribe/cache/matplotlib'))
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                from nilearn import datasets
                from web.cortical import brain
                fs = datasets.fetch_surf_fsaverage(mesh='fsaverage5', data_dir=str(self.root / 'run/tribe/cache/nilearn'))
                panels = ([('both', 'ventral')] if views == 'inferior' else
                          [('left', 'lateral'), ('left', 'medial'), ('right', 'lateral'), ('right', 'medial')]
                          + ([('both', 'ventral')] if views == 'all' else []))
                columns = 1 if views == 'inferior' else 2
                rows = (len(panels) + columns - 1) // columns
                fig = plt.figure(figsize=(3 * columns, 2.7 * rows), facecolor='white')
                try:
                    spec = fig.add_gridspec(rows, columns, hspace=0, wspace=0)
                    for i, (hemi, view) in enumerate(panels):
                        ax = brain(fig, spec[i // columns, i % columns], fs, cell['values'], hemi, view,
                                   grid['limit'])
                        if views == 'inferior':
                            ax.set_title('')
                    fig.subplots_adjust(left=0, right=1, top=.96, bottom=0)
                    buffer = io.BytesIO()
                    fig.savefig(buffer, format='png', dpi=95, facecolor='white')
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cache.with_suffix(f'.{os.getpid()}.tmp')
                    temporary.write_bytes(buffer.getvalue())
                    temporary.replace(cache)
                finally:
                    plt.close(fig)
            return cache.read_bytes()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, visualizer, **kwargs):
        self.visualizer = visualizer
        super().__init__(*args, directory=str(visualizer.root), **kwargs)

    def reply(self, value, status=200, mime='application/json'):
        body = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
        compressible = mime == 'application/json' and len(body) >= 32_768
        encodings = self.headers.get('Accept-Encoding', '').lower().split(',')
        compress = compressible and any(encoding.strip() == 'gzip' for encoding in encodings)
        if compress:
            body = gzip.compress(body, compresslevel=1, mtime=0)
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        if compressible:
            self.send_header('Vary', 'Accept-Encoding')
        if compress:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header('Cache-Control', 'private, max-age=86400' if mime == 'image/png' else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def reply_operation(self, operation):
        if PROGRESS_MIME not in self.headers.get('Accept', ''):
            self.reply(operation())
            return
        self.close_connection = True
        self.send_response(200)
        self.send_header('Content-Type', PROGRESS_MIME)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()

        def emit(record):
            self.wfile.write((json.dumps(record, allow_nan=False) + '\n').encode())
            self.wfile.flush()

        def progress(message, completed=None, total=None):
            emit(dict(progress=dict(message=message, completed=completed, total=total)))

        try:
            emit(dict(result=operation(progress=progress)))
        except (FileNotFoundError, ValueError, AssertionError) as error:
            emit(dict(error=str(error)))
        except (KeyError, StopIteration):
            emit(dict(error='Predictions unavailable'))

    def send_head(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        aliases = {'/': '/lab/', '/lab': '/lab/', '/visualizer': '/lab/', '/visualizer/': '/lab/',
                   '/data.html': '/lab/massvis-explorer.html', '/web/data.html': '/lab/massvis-explorer.html'}
        target = aliases.get(path)
        if target:
            self.send_response(302)
            self.send_header('Location', urlunsplit(('', '', target, url.query, '')))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return None
        if path.startswith('/lab/'):
            self.path = '/web' + self.path
        root = self.visualizer.root
        requested = Path(self.translate_path(self.path))
        resolved = requested.resolve()
        if (any(p.startswith('.') for p in Path(path).parts) or not resolved.is_relative_to(root)
                or resolved.is_relative_to(root / UPLOAD_PATH)):
            self.send_error(404)
            return None
        if self.visualizer.public:
            if requested == root / 'web/lab':
                requested /= 'index.html'
            asset = requested.relative_to(root).as_posix()
            if (requested.resolve() != requested or not requested.is_file() or
                    not PUBLIC_ASSETS.fullmatch(asset)):
                self.send_error(404)
                return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)
        return None

    def do_POST(self):
        if self.path not in ('/api/lab/uploads', '/api/lab/evaluate'):
            self.reply(dict(error='Unknown endpoint'), 404)
            return
        try:
            origin = self.headers.get('Origin')
            if (self.headers.get('Sec-Fetch-Site') == 'cross-site'
                    or (origin and urlsplit(origin).netloc != self.headers.get('Host'))):
                raise UploadError('Send this request from the lab page on this server.', 403)
            is_upload = self.path == '/api/lab/uploads'
            try:
                size = int(self.headers.get('Content-Length', ''))
            except ValueError as error:
                raise UploadError('The request needs a Content-Length.', 411) from error
            if not 0 < size <= (MAX_FORM_BYTES if is_upload else 8192):
                raise UploadError('Upload a batch of at most 40 MB.' if is_upload
                                  else 'Model settings are too large or empty.', 413)
            self.connection.settimeout(60)
            body = self.rfile.read(size)
            if len(body) != size:
                raise UploadError('The request ended before all data arrived.')
            if is_upload:
                self.reply(self.visualizer.uploads.start(*parse_upload(self.headers.get('Content-Type'), body)), 202)
            else:
                if self.headers.get_content_type() != 'application/json':
                    raise UploadError('Send model settings as JSON.', 415)
                self.reply_operation(partial(self.visualizer.train_and_test, json.loads(body)))
        except UploadError as error:
            self.reply(dict(error=str(error)), error.status)
        except FileNotFoundError as error:
            self.reply(dict(error=str(error)), 404)
        except ValueError as error:
            self.reply(dict(error=str(error)), 400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        if not url.path.startswith('/api/'):
            super().do_GET()
            return
        query = {key: values[0] for key, values in parse_qs(url.query, keep_blank_values=True).items()}
        try:
            if url.path == '/api/reports':
                self.reply(self.visualizer.catalog())
            elif url.path == '/api/lab/massvis-explorer':
                self.reply(explorer_annotations(self.visualizer.root))
            elif url.path == '/api/lab/massvis-relationship':
                self.reply(complexity_relationship(self.visualizer.root, query.get('metric', 'ivc')))
            elif url.path == '/api/lab/prediction-comparison':
                self.reply(self.visualizer.prediction_comparison())
            elif url.path == '/api/report':
                self.reply_operation(partial(self.visualizer.report, query.get('dataset', 'massvis'),
                                             revision=query.get('revision')))
            elif url.path == '/api/analysis':
                self.reply(self.visualizer.analysis(query.get('dataset', 'massvis'),
                                                    query.get('x', ''), query.get('y', ''), query.get('statistic', 'mean'),
                                                    revision=query.get('revision')))
            elif url.path == '/api/map':
                self.reply(self.visualizer.render(query.get('id', ''), query.get('x', ''), query.get('y', ''),
                                                  query.get('views', 'inferior'), source=query), mime='image/png')
            elif match := re.fullmatch(rf'/api/lab/uploads/({UPLOAD_ID})', url.path):
                self.reply(self.visualizer.uploads.status(match[1]))
            elif match := re.fullmatch(rf'/api/lab/image/({UPLOAD_ID})/([1-9]\d?)', url.path):
                directory = self.visualizer.uploads.directory(match[1])
                self.reply((directory / f'images/{match[2]}.webp').read_bytes(), mime='image/webp')
            else:
                self.reply(dict(error='Unknown endpoint'), 404)
        except FileNotFoundError as error:
            self.reply(dict(error=str(error)), 404)
        except (KeyError, StopIteration):
            self.reply(dict(error='Predictions unavailable'), 404)
        except (ValueError, AssertionError) as error:
            self.reply(dict(error=str(error)), 400)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--public', action='store_true', help='Serve only lab assets and published results')
    parser.add_argument('--open', action='store_true', dest='open_browser', help='Open the frontend in your browser')
    parser.add_argument('--device', default='auto', help='Inference and prediction device (auto, cpu, cuda, or cuda:N)')
    parser.add_argument('--cpu-threads', type=int, default=2, help='CPU threads for inference and prediction')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535 (0 selects a free port)')
    if args.cpu_threads < 1 or not re.fullmatch(r'auto|cpu|cuda(?::\d+)?', args.device):
        parser.error('Use a positive --cpu-threads and --device auto, cpu, cuda, or cuda:N')
    try:
        viewer = Visualizer(public=args.public, device=args.device, cpu_threads=args.cpu_threads)
        server = ThreadingHTTPServer((args.host, args.port), partial(Handler, visualizer=viewer))
    except OSError as error:
        hint = ('Choose another port with --port 8001.\n'
                if error.errno == errno.EADDRINUSE else '')
        parser.exit(1, f'Cannot start visualizer on {args.host}:{args.port}: {error}\n' + hint)
    host = '127.0.0.1' if args.host == '0.0.0.0' else args.host
    url = f'http://{host}:{server.server_port}/lab/'
    print(f'Lab: {url}', flush=True)
    print(f'API: http://{host}:{server.server_port}/api/reports\nPress Ctrl+C to stop.', flush=True)
    if args.device != 'cpu':
        threading.Thread(target=cuda_backend, args=(args.device,), daemon=True).start()
    if args.open_browser:
        # Browser launch must not block the HTTP loop (e.g. a terminal browser).
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
