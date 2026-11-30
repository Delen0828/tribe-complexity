"""Build a portable lab sample from the verified MASSVIS prediction cache."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tribe'))
from dataset import load_prediction, report_rows
from preprocessing import PROTOCOL


def main():
    source = ROOT / 'run/tribe/outputs/massvis_all'
    target = ROOT / 'data/massvis/example'
    images = target / 'images'
    images.mkdir(parents=True, exist_ok=True)
    selection = json.loads((source / 'selection.json').read_text())
    rows = report_rows(selection['rows'], source, allow_partial=True)
    examples = []
    maps = []
    for category in ('G', 'I', 'N', 'S'):
        candidates = [row for row in rows if row['attributes']['category'] == category]
        for score in (20, 50, 80):
            row = min(candidates, key=lambda row: (abs(row['score'] - score), row['index']))
            candidates.remove(row)
            stimulus = ROOT / row['image_path']
            if hashlib.sha256(stimulus.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'MASSVIS source image changed: {stimulus}')
            signal, receipt = load_prediction(row, source, selection['background_rgb'],
                                              selection.get('precision', 'fp32'))
            index = row['index']
            with Image.open(stimulus) as image:
                image.thumbnail((360, 240), Image.Resampling.LANCZOS)
                image.convert('RGB').save(images / f'{index}.webp', quality=88)
            maps.append(signal[0])
            examples.append({key: row[key] for key in ('index', 'score', 'filename', 'image_path', 'attributes', 'sha256')}
                            | {'prediction_sha256': receipt['prediction_sha256']})
    np.savez_compressed(target / 'maps.npz', maps=np.asarray(maps))
    (target / 'manifest.json').write_text(json.dumps({
        'protocol': PROTOCOL, 'time_seconds': 0, 'rows': examples,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
