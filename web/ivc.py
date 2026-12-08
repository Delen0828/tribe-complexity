"""Compute Zhou et al.'s IVC scores for the MASSVIS selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from io import BytesIO
import os
from pathlib import Path
from zlib import Z_FILTERED

from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import convolve1d

from stimulus_brain._encoder import RESIZE_MODES
from stimulus_brain._io import atomic_output, read_json
from web.massvis import (IVC_FIT_PATH, IVC_PATH, SELECTION_PATH, cached_image_sources,
                         massvis_outputs, verified_image_source)

CANVAS_SIZE = (375, 375)
GRAY_WEIGHTS = (0.298936, 0.587043, 0.114021)
PYRAMID_KERNEL = (1, 5, 10, 10, 5, 1, 1)
# CorrTrainingWeights uses gray/H/S/V entropy, then RGB, H/S/V and fixed H/S/V PNG sizes.
WEIGHTS = (-5.850e-2, 9.793e-2, 3.034e-1, 3.332e-1,
           -1.183e-5, -4.978e-6, -1.962e-5, 4.143e-5, 1.192e-5, 2.034e-5, -1.083e-5)
INTERCEPT = -5.140


def rgb_canvas(source, mode='pad'):
    with Image.open(source) as image:
        rgba = image.convert('RGBA')
    white = Image.new('RGBA', rgba.size, 'white')
    white.alpha_composite(rgba)
    rgb = white.convert('RGB')
    if mode == 'fit':
        return rgb.resize(CANVAS_SIZE, Image.Resampling.LANCZOS)
    if mode != 'pad':
        raise ValueError(f'Unknown image resize mode {mode!r}. Use pad or fit.')
    fitted = ImageOps.contain(rgb, CANVAS_SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', CANVAS_SIZE, 'white')
    canvas.paste(fitted, tuple((size - fitted_size) // 2
                              for size, fitted_size in zip(CANVAS_SIZE, fitted.size)))
    return canvas


def quantize(values):
    return np.floor(np.clip(values, 0, 1) * 255 + 0.5).astype(np.uint8)


def entropy(channel):
    counts = np.bincount(quantize(channel).ravel())
    probabilities = counts[counts > 0] / channel.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def subsample(rgb):
    """Blur and halve the image, renormalizing the truncated filter at each edge."""
    for axis in (0, 1):
        size = rgb.shape[axis]
        # Only the first three pyramid levels enter IVC. MASSVIS uses a 375 px canvas.
        normalizer = convolve1d(np.ones(size), PYRAMID_KERNEL, mode='constant')
        shape = (size, 1, 1) if axis == 0 else (1, size, 1)
        rgb = convolve1d(rgb, PYRAMID_KERNEL, axis=axis, mode='constant') / normalizer.reshape(shape)
    height, width = rgb.shape[:2]
    return rgb[:height - height % 2:2, :width - width % 2:2]


def minimum_png_bytes(image):
    sizes = []
    for rotation in (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                     Image.Transpose.ROTATE_270):
        rotated = image if rotation is None else image.transpose(rotation)
        with BytesIO() as buffer:
            rotated.save(buffer, format='PNG', optimize=True, compress_type=Z_FILTERED)
            sizes.append(buffer.tell())
    return min(sizes)


def features(image):
    rgb = np.asarray(image, dtype=np.float64) / 255
    level_two = subsample(rgb)
    level_three = subsample(level_two)
    hsv = rgb_to_hsv(rgb)
    entropies = (entropy(np.einsum('ijk,k->ij', level_three, GRAY_WEIGHTS)),
                 entropy(hsv[..., 0]),
                 entropy(rgb_to_hsv(level_two)[..., 1]),
                 entropy(level_three.max(axis=2)))

    variants = [image, *(Image.fromarray(quantize(hsv[..., i])) for i in range(3))]
    fixed = (0.5, 1.0, 0.5)
    for channel in range(3):
        modified = np.empty_like(hsv)
        modified[...] = fixed
        modified[..., channel] = hsv[..., channel]
        variants.append(Image.fromarray(quantize(hsv_to_rgb(modified))))
    return (*entropies, *(minimum_png_bytes(variant) for variant in variants))


def score_row(row, *, root, cached_inputs, mode='pad'):
    path, _ = verified_image_source(root, row, cached_inputs)
    score = INTERCEPT + np.dot(WEIGHTS, features(rgb_canvas(path, mode)))
    return row['index'], row['sha256'], float(score)


def build(root, workers, mode='pad'):
    if mode not in RESIZE_MODES:
        raise ValueError(f'Unknown image resize mode {mode!r}. Use pad or fit.')
    outputs = massvis_outputs(root)
    if outputs is None:
        raise FileNotFoundError('Set up the MASSVIS selection as described in README.md.')
    population = read_json(outputs / SELECTION_PATH)['rows']
    cached_inputs = cached_image_sources(outputs, population)
    score = partial(score_row, root=root, cached_inputs=cached_inputs, mode=mode)
    path = root / (IVC_FIT_PATH if mode == 'fit' else IVC_PATH)
    with atomic_output(path) as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('index', 'source_sha256', 'ivc_score'))
        for count, result in enumerate(pool.map(score, population), start=1):
            writer.writerow(result)
            if count % 250 == 0 or count == len(population):
                print(f'Scored {count:,}/{len(population):,} MASSVIS images ({mode})', flush=True)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=RESIZE_MODES, default='pad')
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    build(Path(__file__).resolve().parents[1], args.workers, args.mode)


if __name__ == '__main__':
    main()
