"""Bundled MASSVIS responses and uploaded TRIBE v2 inference jobs."""
import csv
from email import policy
from email.parser import BytesParser
import hashlib
from io import BytesIO
import json
import logging
from pathlib import PurePosixPath
import re
from shutil import rmtree
from threading import Thread
from uuid import uuid4

from filelock import FileLock, Timeout
import numpy as np
from PIL import Image

from stimulus_brain import simulate
from stimulus_brain._io import read_json, write_json
from stimulus_brain._responses import load_response_run, read_response

from web.analysis import complexity_tertiles

EXAMPLE_PATH = 'data/massvis/example'
UPLOAD_PATH = 'run/lab/uploads'
UPLOAD_ID = r'upload-[a-f0-9]{32}'
MAX_IMAGES = 19
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_FORM_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
IMAGE_SUFFIXES = {'PNG': 'png', 'JPEG': 'jpg', 'WEBP': 'webp'}
CATEGORIES = {'G': 'Government', 'I': 'Infographic', 'N': 'News', 'S': 'Science'}


class UploadError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def load_example(root):
    folder = root / EXAMPLE_PATH
    manifest = read_json(folder / 'manifest.json')
    rows = [dict(index=row['index'], score=row['score'], filename=row['filename'],
                 attributes={'complexity': 0, 'category': row['attributes']['category']},
                 image=f'/{EXAMPLE_PATH}/images/{row["index"]}.webp')
            for row in manifest['rows']]
    attributes = [dict(key='complexity', label='Perceived complexity', kind='bin'),
                  dict(key='category', label='Source category', kind='category', values=CATEGORIES)]
    rows, attributes = complexity_tertiles(rows, attributes, rows)
    with np.load(folder / 'maps.npz', allow_pickle=False) as saved:
        maps = saved['maps']
    if maps.shape != (len(rows), 20484) or maps.dtype != np.float32 or not np.isfinite(maps).all():
        raise ValueError('Invalid MASSVIS example responses')
    revision = hashlib.sha256((folder / 'manifest.json').read_bytes() + maps.tobytes()).hexdigest()
    return (dict(dataset='massvis', title='MASSVIS', attributes=attributes, rows=rows,
                 count=len(rows), selected_count=len(rows), complete=True, revision=revision), maps)


def parse_upload(content_type, body):
    if not content_type or not content_type.lower().startswith('multipart/form-data'):
        raise UploadError('Send the dataset as a multipart form.')
    header = content_type.encode('ascii', errors='replace')
    message = BytesParser(policy=policy.default).parsebytes(b'Content-Type: ' + header + b'\r\n\r\n' + body)
    if message.get_content_type() != 'multipart/form-data' or not message.is_multipart() or message.defects:
        raise UploadError('Invalid upload form.')
    images, metadata = [], None
    seen_metadata = False
    for part in message.iter_parts():
        field = part.get_param('name', header='content-disposition')
        if part.get_content_disposition() != 'form-data' or part.is_multipart() or part.defects:
            raise UploadError('Invalid upload form.')
        if field == 'images' and part.get_filename():
            if len(images) == MAX_IMAGES:
                raise UploadError(f'Upload 1–{MAX_IMAGES} images per dataset.')
            name = PurePosixPath(part.get_filename().replace('\\', '/')).name[:160]
            payload = part.get_payload(decode=True)
            if not payload or len(payload) > MAX_IMAGE_BYTES:
                raise UploadError(f'{name}: each image must be at most 5 MB.', 413)
            images.append((name, payload))
        elif field == 'metadata' and not seen_metadata:
            seen_metadata = True
            try:
                payload = part.get_payload(decode=True)
                if len(payload) > 4096:
                    raise ValueError
                metadata = json.loads(payload.decode('utf-8'))
            except (TypeError, ValueError) as error:
                raise UploadError('Invalid dataset name or groups.') from error
        else:
            raise UploadError('Unexpected upload field.')
    if not images:
        raise UploadError(f'Upload 1–{MAX_IMAGES} images per dataset.')
    if sum(len(payload) for _, payload in images) > MAX_UPLOAD_BYTES:
        raise UploadError('Upload a batch of at most 40 MB.', 413)
    if not seen_metadata:
        metadata = {}
    if not isinstance(metadata, dict):
        raise UploadError('Invalid dataset name or groups.')
    title = metadata.get('title', '')
    groups = metadata.get('groups', [''] * len(images))
    if (not isinstance(title, str) or len(title) > 80 or not isinstance(groups, list)
            or len(groups) != len(images) or any(not isinstance(group, str) or len(group) > 48 for group in groups)):
        raise UploadError('Invalid dataset name or groups.')
    title = title.strip() or 'Uploaded dataset'
    return title, [(name, payload, group.strip() or 'All images') for (name, payload), group in zip(images, groups)]


class Uploads:
    def __init__(self, root, device='auto', cpu_threads=2):
        self.folder = root / UPLOAD_PATH
        self.hub_cache = root / 'run/tribe/cache/huggingface/hub'
        self.device = device
        self.cpu_threads = cpu_threads

    def directory(self, dataset):
        if not re.fullmatch(UPLOAD_ID, dataset):
            raise FileNotFoundError(dataset)
        return self.folder / dataset

    def worker_lock(self):
        return FileLock(self.folder / '.inference.lock', timeout=0, thread_local=False)

    def start(self, title, images):
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = self.worker_lock()
        try:
            lock.acquire()
        except Timeout as error:
            raise UploadError('Inference is busy. Try again when the current run finishes.', 409) from error
        dataset = f'upload-{uuid4().hex}'
        directory = self.directory(dataset)
        try:
            directory.mkdir(mode=0o700)
            (directory / 'images').mkdir()
            (directory / 'inputs').mkdir()
            rows = []
            with (directory / 'stimuli.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(['stimulus_id', 'modality', 'media_path'])
                for index, (filename, payload, group) in enumerate(images, start=1):
                    suffix = self.save_image(directory, index, filename, payload)
                    writer.writerow([index, 'image', f'inputs/{index}.{suffix}'])
                    rows.append(dict(index=index, filename=filename, label=filename,
                                     image=f'/api/lab/image/{dataset}/{index}',
                                     attributes={'group': group, 'stimulus': index}))
            state = dict(id=dataset, title=title, status='running', count=len(rows))
            write_json(directory / 'status.json', state)
            write_json(directory / 'rows.json', dict(rows=rows))
            Thread(target=self.run, args=(directory, state, lock), daemon=True).start()
        except BaseException:
            rmtree(directory, ignore_errors=True)
            lock.release()
            raise
        return state

    @staticmethod
    def save_image(directory, index, filename, payload):
        try:
            with Image.open(BytesIO(payload), formats=list(IMAGE_SUFFIXES)) as image:
                if getattr(image, 'n_frames', 1) != 1 or image.width * image.height > 16_000_000:
                    raise ValueError
                suffix = IMAGE_SUFFIXES[image.format]
                image.load()
                image.thumbnail((360, 240), Image.Resampling.LANCZOS)
                image.convert('RGBA').save(directory / f'images/{index}.webp', quality=88)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise UploadError(f'{filename}: choose a readable still PNG, JPEG, or WebP under 16 megapixels.') from error
        (directory / f'inputs/{index}.{suffix}').write_bytes(payload)
        return suffix

    def run(self, directory, state, lock):
        try:
            simulate(directory / 'stimuli.csv', output_dir=directory / 'fmri',
                     hub_cache=self.hub_cache, device=self.device, cpu_threads=self.cpu_threads)
            write_json(directory / 'status.json', dict(state, status='complete'))
        except Exception:
            logging.exception('TRIBE v2 inference failed for %s', state['id'])
            write_json(directory / 'status.json', dict(
                state, status='failed', error='Inference failed. Check the server log and encoder setup, then retry.'))
        finally:
            rmtree(directory / 'inputs', ignore_errors=True)
            lock.release()

    def status(self, dataset):
        directory = self.directory(dataset)
        path = directory / 'status.json'
        if not path.is_file():
            raise FileNotFoundError(dataset)
        state = read_json(path)
        progress = directory / 'fmri/responses.json'
        state['completed'] = len(read_json(progress)['responses']) if progress.is_file() else 0
        if state['status'] == 'running':
            try:
                with self.worker_lock():
                    # The worker may have finished between reading state and taking its lock.
                    latest = read_json(path)
                    if latest['status'] == 'running':
                        latest.update(status='failed', error='Inference was interrupted. Upload the dataset again.')
                    state.update(latest)
            except Timeout:
                pass
        if state['status'] == 'complete':
            state['completed'] = state['count']
        return state

    def load(self, dataset):
        directory = self.directory(dataset)
        state = self.status(dataset)
        if state['status'] != 'complete':
            raise FileNotFoundError('Inference results are unavailable')
        rows = read_json(directory / 'rows.json')['rows']
        path = directory / 'fmri/responses.json'
        manifest = load_response_run(path)
        if manifest['status'] != 'complete' or manifest['expected_ids'] != [str(row['index']) for row in rows]:
            raise ValueError('Incomplete upload response bundle')
        maps = np.stack([read_response(path.parent, manifest['responses'][key])[0][0]
                         for key in manifest['expected_ids']])
        attributes = [
            dict(key='group', kind='category', label='Uploaded group'),
            dict(key='stimulus', kind='category', label='Individual image',
                 values={str(row['index']): row['filename'] for row in rows}),
        ]
        return (dict(dataset=dataset, title=state['title'], attributes=attributes, rows=rows,
                     count=len(rows), selected_count=len(rows), complete=True, revision=dataset), maps)
