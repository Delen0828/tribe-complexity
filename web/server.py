"""Serve the visualizer and render selected prediction aggregates with Nilearn."""
import argparse
import errno
from collections import OrderedDict
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import webbrowser
from urllib.parse import parse_qs, unquote, urlsplit, urlunsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tribe'))
sys.path.insert(0, str(ROOT))
from dataset import attribute_metadata, load_predictions, report_rows
from studies import study_variables
from web.analysis import aggregate_xy, complexity_tertiles
from web.lab import MAX_FORM_BYTES, UPLOAD_ID, UPLOAD_PATH, UploadError, Uploads, load_example, parse_upload

STUDIES = {
    'kylie_bar': ('kylie', 'bar'), 'kylie_area': ('kylie', 'area'),
    'hayeong_color': ('hayeong', 'color'),
    'hayeong_hand_drawn': ('hayeong', 'hand_drawn'),
    'arunkumar_experiment_1': ('arunkumar', 'experiment_1'),
    'arunkumar_experiment_2': ('arunkumar', 'experiment_2'),
}
TITLES = {'massvis_sample': 'MassVis · Sample', 'massvis_all': 'MassVis · All',
          'kylie': "Kylie's study", 'hayeong': "Hayeong's study",
          'arunkumar': "Arunkumar's study · Both experiments",
          'ashcraft': 'Ashcraft · Controlled scatterplots'}
PUBLIC_FILES = {
    'index.html', 'data/massvis/annotations/output/labels.json', 'data/massvis/annotations/source/ratings.csv',
    'data/massvis/stimuli/4849.png', 'data/studies/manifests/arunkumar.json',
    'run/tribe/outputs/complexity_comparison/ridge_interpretability/report.json',
    *(f'data/studies/ashcraft/{name}' for name in (
        'study_conditions.csv', 'visual_conditions.csv', 'study_parameters.csv', 'REPRODUCTION.md',
    )),
}
PUBLIC_ASSETS = re.compile(
    r'web/[\w-]+\.(?:html|css|js)'
    r'|web/lab/[\w-]+\.(?:html|css|js)'
    r'|data/massvis/example/images/\d+\.webp'
    r'|data/(?:government|news|science|vis[123])/[^/]+\.png'
    r'|data/Arunkumar/Stimuli/(?:Expt 1 - 500 stimuli|Expt 2 - 100 stimuli)/[^/]+\.(?i:png|jpe?g)'
    r'|run/tribe/outputs/(?:' + '|'.join(TITLES) + r')/inputs/\d+\.png'
    r'|run/tribe/outputs/complexity_comparison/ridge_interpretability/[a-f0-9]{64}/[\w-]+\.png'
)


class Visualizer:
    def __init__(self, root=ROOT, *, public=False, device='auto', cpu_threads=2):
        self.root = Path(root).resolve()
        self.public = public
        self.outputs = self.root / 'run/tribe/outputs'
        self.uploads = Uploads(self.root, device=device, cpu_threads=cpu_threads)
        self.snapshots = OrderedDict()
        self.grids = OrderedDict()
        self.lock = threading.RLock()
        self.plot_lock = threading.Lock()

    def folder(self, dataset, data=''):
        if data:
            relative = unquote(data).lstrip('/')
            if relative.startswith('tribe/outputs/'):
                relative = 'run/' + relative
            path = (self.root / relative).resolve()
            if path.name not in ('explorer.json', 'selection.json'):
                raise ValueError('Invalid report path')
            folder = path.parent
        else:
            if not dataset or '/' in dataset or '\\' in dataset or dataset in ('.', '..'):
                raise ValueError('Invalid dataset')
            folder = (self.outputs / STUDIES.get(dataset, (dataset,))[0]).resolve()
        if not folder.is_relative_to(self.root) or not folder.is_dir():
            raise FileNotFoundError('Report unavailable')
        if self.public and (folder.parent != self.outputs or folder.name not in TITLES):
            raise FileNotFoundError('Report unavailable')
        return folder

    def catalog(self):
        items = []
        for name in ('massvis_sample', 'massvis_all', 'kylie', 'hayeong', 'arunkumar', 'ashcraft', *STUDIES):
            folder = self.outputs / STUDIES.get(name, (name,))[0]
            items.append(dict(id=name, label=TITLES.get(name, name.replace('_', ' ').title()),
                              available=(folder / 'selection.json').is_file()))
        return items

    def load(self, dataset, data=''):
        if not data and dataset == 'massvis':
            return load_example(self.root)
        if not data and re.fullmatch(UPLOAD_ID, dataset):
            return self.uploads.load(dataset)
        folder = self.folder(dataset, data)
        path = folder / 'selection.json'
        with self.lock:
            selection = json.loads(path.read_text())
            rows = report_rows(selection['rows'], folder, allow_partial=True)
            files = [path] + [folder / f'prediction_{r["index"]}{suffix}'
                             for r in rows for suffix in ('.npz', '.json')]
            fingerprint = hashlib.sha256(json.dumps([
                (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files]).encode()).hexdigest()
            snapshot = self.snapshots.get(folder)
            if snapshot is None or snapshot['revision'] != fingerprint:
                maps, _ = load_predictions(rows, folder, selection['background_rgb'], selection.get('precision', 'fp32'))
                snapshot = dict(revision=fingerprint, rows=rows, maps=maps, selection=selection, folder=folder)
                self.snapshots[folder] = snapshot
            self.snapshots.move_to_end(folder)
            while len(self.snapshots) > 2:
                self.snapshots.popitem(last=False)
            selection = snapshot['selection']
            attributes = selection.get('attributes', attribute_metadata())
            title = TITLES.get(dataset) if not data else None
            title = title or selection.get('title') or folder.name
            selected_count = len(selection['rows'])
            if not data and dataset in STUDIES:
                parent, comparison_id = STUDIES[dataset]
                manifest = json.loads((self.root / f'data/studies/manifests/{parent}.json').read_text())
                comparison = next(c for c in manifest['comparisons'] if c['id'] == comparison_id)
                included = set(comparison['indices'])
                positions = [i for i, row in enumerate(snapshot['rows']) if row['index'] in included]
                rows = [snapshot['rows'][i] for i in positions]
                maps = snapshot['maps'][positions]
                attributes = comparison['attributes']
                title = comparison['title']
                selected_count = len(included)
            else:
                rows, maps = snapshot['rows'], snapshot['maps']
            if selection.get('dataset') == 'hayeong':
                included = {row['index'] for row in selection['rows'] if row['attributes']['experiment'] == 2}
                if not data and dataset in STUDIES:
                    included.intersection_update(comparison['indices'])
                positions = [i for i, row in enumerate(rows) if row['index'] in included]
                rows, maps = [rows[i] for i in positions], maps[positions]
                selected_count = len(included)
                attributes = [a for a in attributes if a['key'] != 'experiment']
            if not rows:
                raise FileNotFoundError('No completed predictions')
            rows, attributes = study_variables(selection.get('dataset'), rows, attributes)
            if selection.get('dataset', 'massvis') == 'massvis':
                rows, attributes = complexity_tertiles(rows, attributes, selection['rows'])
            public_rows = []
            prefix = '/' + folder.relative_to(self.root).as_posix()
            for row in rows:
                item = {k: v for k, v in row.items() if k not in ('source', 'sha256')}
                item['image'] = f'{prefix}/inputs/{row["index"]}.png'
                public_rows.append(item)
            revision = hashlib.sha256(json.dumps([
                fingerprint, attributes, [row['attributes'] for row in public_rows]], sort_keys=True).encode()).hexdigest()
            metadata = dict(title=title, dataset=selection.get('dataset', 'massvis'),
                            description=selection.get('description', ''), sampling=selection.get('sampling', ''),
                            count=len(rows), selected_count=selected_count, complete=len(rows) == selected_count,
                            attributes=attributes, rows=public_rows, revision=revision,
                            selection=None if self.public else prefix + '/selection.json')
            return metadata, maps

    def analysis(self, dataset, data, x, y, statistic):
        metadata, maps = self.load(dataset, data)
        key = hashlib.sha256(json.dumps([metadata['revision'], dataset, data, x, y, statistic]).encode()).hexdigest()
        with self.lock:
            if key not in self.grids:
                grid = aggregate_xy(metadata['rows'], maps, metadata['attributes'], x, y, statistic)
                self.grids[key] = grid
            grid = self.grids[key]
            self.grids.move_to_end(key)
            while len(self.grids) > 4:
                self.grids.popitem(last=False)
        cells = [{k: v for k, v in cell.items() if k != 'values'} for cell in grid['cells']]
        return dict(id=key, revision=metadata['revision'], axes=grid['axes'], cells=cells, limit=grid['limit'])

    def render(self, grid_id, x, y, views, source=None):
        if views not in ('inferior', 'four', 'all'):
            raise ValueError('Invalid cortical view')
        digest = hashlib.sha256(json.dumps([grid_id, x, y, views, 'nilearn-v1']).encode()).hexdigest()
        cache = self.root / 'run/tribe/cache/visualizer' / f'{digest}.png'
        if cache.is_file():
            return cache.read_bytes()
        if grid_id not in self.grids and source:
            refreshed = self.analysis(source.get('dataset', 'massvis_sample'), source.get('data', ''),
                                      source.get('x_axis', ''), source.get('y_axis', ''), source.get('statistic', 'mean'))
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
                        ax = brain(fig, spec[i // columns, i % columns], fs, cell['values'], hemi, view, grid['limit'])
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
        body = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'private, max-age=86400' if mime == 'image/png' else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def send_head(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        aliases = {'/': '/lab/', '/lab': '/lab/', '/visualizer': '/web/', '/web': '/web/'}
        target = aliases.get(path)
        if path.startswith('/visualizer/'):
            target = '/web/' + url.path.removeprefix('/visualizer/')
        if path.startswith('/tribe/outputs/'):
            target = '/run' + url.path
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
            if requested in (root / 'web', root / 'web/lab'):
                requested /= 'index.html'
            asset = requested.relative_to(root).as_posix()
            if (requested.resolve() != requested or not requested.is_file() or
                    not (asset in PUBLIC_FILES or PUBLIC_ASSETS.fullmatch(asset))):
                self.send_error(404)
                return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)
        return None

    def do_POST(self):
        if self.path != '/api/lab/uploads':
            self.reply(dict(error='Unknown endpoint'), 404)
            return
        try:
            origin = self.headers.get('Origin')
            if (self.headers.get('Sec-Fetch-Site') == 'cross-site'
                    or (origin and urlsplit(origin).netloc != self.headers.get('Host'))):
                raise UploadError('Upload from the lab page on this server.', 403)
            try:
                size = int(self.headers.get('Content-Length', ''))
            except ValueError as error:
                raise UploadError('The upload needs a Content-Length.', 411) from error
            if not 0 < size <= MAX_FORM_BYTES:
                raise UploadError('Upload a batch of at most 40 MB.', 413)
            self.connection.settimeout(60)
            body = self.rfile.read(size)
            if len(body) != size:
                raise UploadError('The upload ended before all files arrived.')
            self.reply(self.visualizer.uploads.start(*parse_upload(self.headers.get('Content-Type'), body)), 202)
        except UploadError as error:
            self.reply(dict(error=str(error)), error.status)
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
            elif url.path == '/api/report':
                self.reply(self.visualizer.load(query.get('dataset', 'massvis_sample'), query.get('data', ''))[0])
            elif url.path == '/api/analysis':
                self.reply(self.visualizer.analysis(query.get('dataset', 'massvis_sample'), query.get('data', ''),
                                                    query.get('x', ''), query.get('y', ''), query.get('statistic', 'mean')))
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
        except (FileNotFoundError, KeyError, StopIteration):
            self.reply(dict(error='Predictions unavailable'), 404)
        except (ValueError, AssertionError) as error:
            self.reply(dict(error=str(error)), 400)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--public', action='store_true', help='Serve only published visualizer assets and studies')
    parser.add_argument('--open', action='store_true', dest='open_browser', help='Open the frontend in your browser')
    parser.add_argument('--device', default='auto', help='Upload inference device (auto, cpu, cuda, or cuda:N)')
    parser.add_argument('--cpu-threads', type=int, default=2, help='PyTorch CPU threads for inference')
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
