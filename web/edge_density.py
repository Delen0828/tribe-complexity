"""Compute Canny edge density for the verified MASSVIS images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import os
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import canny

from stimulus_brain._io import atomic_output, read_json, sha256
from web.massvis import (EDGE_DENSITY_PATH, SELECTION_PATH, cached_image_sources,
                         massvis_outputs, read_still_rgb, verified_image_source)

LONG_SIDE = 375


def canny_density(gray):
    """Return the fraction of edge pixels in a prepared grayscale image."""
    intensity = np.asarray(gray, dtype=np.float64) / 255
    edges = canny(intensity, sigma=1, low_threshold=0.10, high_threshold=0.20)
    return float(edges.mean())


def edge_density(source):
    gray = read_still_rgb(source).convert('L')
    scale = LONG_SIDE / max(gray.size)
    size = tuple(max(1, round(side * scale)) for side in gray.size)
    return canny_density(gray.resize(size, Image.Resampling.LANCZOS))


def score_row(row, *, root, cached_inputs):
    source, image_hash = verified_image_source(root, row, cached_inputs)
    score = edge_density(source)
    if sha256(source) != image_hash:
        raise ValueError(f'Source changed while scoring MASSVIS image {row["index"]}.')
    source_hash = row['sha256']
    return row['index'], source_hash, image_hash if image_hash != source_hash else '', score


def build(root, workers):
    outputs = massvis_outputs(root)
    if outputs is None:
        raise FileNotFoundError('Set up the MASSVIS selection as described in README.md.')
    population = read_json(outputs / SELECTION_PATH)['rows']
    score = partial(score_row, root=root, cached_inputs=cached_image_sources(outputs, population))
    path = root / EDGE_DENSITY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('index', 'source_sha256', 'recovered_sha256', 'edge_density'))
        for count, result in enumerate(pool.map(score, population), start=1):
            writer.writerow(result)
            if count % 250 == 0 or count == len(population):
                print(f'Scored {count:,}/{len(population):,} MASSVIS images', flush=True)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    build(Path(__file__).resolve().parents[1], args.workers)


if __name__ == '__main__':
    main()
