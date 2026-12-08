"""Prepare portable MASSVIS stimulus videos for a later TRIBE v2 run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from stimulus_brain._encoder import RESIZE_MODES, image_protocol, prepare_image
from stimulus_brain._io import read_json, sha256, write_json
from stimulus_brain._responses import PREPARED_FORMAT
from web.massvis import (SELECTION_PATH, cached_image_sources, massvis_outputs,
                         verified_image_source)


def prepare_stimulus(row, *, root, directory, cached_inputs, mode):
    index = row['index']
    source, digest = verified_image_source(root, row, cached_inputs)
    file = f'videos/{index}.mp4'
    video = directory / file
    receipt = directory / 'receipts' / f'{index}.json'
    if receipt.is_file() and video.is_file():
        try:
            record = read_json(receipt)
        except ValueError:
            record = {}
        if ((record.get('stimulus_id'), record.get('file'), record.get('source_sha256'))
                == (str(index), file, digest)
                and record.get('preparation', {}).get('prepared_video_sha256') == sha256(video)):
            return record

    with TemporaryDirectory(dir=video.parent) as temporary:
        rendered = Path(temporary) / video.name
        # MASSVIS treated image files as stills. Match IVC by using the first frame.
        try:
            preparation = prepare_image(source, rendered, resize_mode=mode, use_first_frame=True)
        except (OSError, ValueError) as error:
            raise ValueError(f'Cannot prepare MASSVIS image {index} ({row["filename"]}): {error}') from error
        if sha256(source) != digest:
            raise ValueError(f'Source changed during preparation for MASSVIS image {index}.')
        rendered.replace(video)
    record = dict(stimulus_id=str(index), file=file, source_sha256=digest, preparation=preparation)
    write_json(receipt, record)
    return record


def build(root, mode, workers):
    protocol = image_protocol(mode)
    outputs = massvis_outputs(root)
    if outputs is None:
        raise FileNotFoundError('Set up the MASSVIS selection as described in README.md.')
    population = read_json(outputs / SELECTION_PATH)['rows']
    cached_inputs = cached_image_sources(outputs, population)
    directory = root / 'run/tribe/prepared' / f'massvis_{mode}'
    directory.mkdir(parents=True, exist_ok=True)
    prepare = partial(prepare_stimulus, root=root, directory=directory,
                      cached_inputs=cached_inputs, mode=mode)
    manifest = directory / 'prepared.json'
    with FileLock(directory / '.prepare.lock'):
        (directory / 'videos').mkdir(exist_ok=True)
        (directory / 'receipts').mkdir(exist_ok=True)
        records = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(prepare, population):
                records.append(record)
                count = len(records)
                if count % 250 == 0 or count == len(population):
                    print(f'Prepared {count:,}/{len(population):,} TRIBE clips ({mode})', flush=True)
        write_json(manifest, dict(format=PREPARED_FORMAT, resize_mode=mode, protocol=protocol,
                                  stimuli=records))
    print(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=RESIZE_MODES, default='pad')
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    build(Path(__file__).resolve().parents[1], args.mode, args.workers)


if __name__ == '__main__':
    main()
