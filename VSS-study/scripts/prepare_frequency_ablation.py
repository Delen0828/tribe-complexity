"""Build native-resolution MASSVIS frequency variants and their matched TRIBE inputs."""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extract_vjepa2 import first_frame
from stimulus_brain._encoder import write_static_clip
from stimulus_brain._io import atomic_output, read_json, sha256, write_json
from web.edge_density import canny_density
from web.massvis import SELECTION_PATH, cached_predictions, massvis_outputs, read_still_rgb

DATA = ROOT / 'run/tribe/ablation/massvis-frequency'
OUTPUT = ROOT / 'VSS-study/outputs/frequency-ablation'
BANDS = {'high': (0.095, 0.23), 'low': (0.009, 0.029)}
TARGET_RMS = 0.155
SEED = 42
EXAMPLES = (0, 1500, 2650, 4860, 5280, 5730)
CONDITIONS = ('original', *BANDS)


def sources():
    outputs = massvis_outputs(ROOT)
    population = read_json(outputs / SELECTION_PATH)['rows']
    if len(population) != 5800:
        raise ValueError('Expected the complete MASSVIS selection of 5,800 images')
    records = {}
    for row, response, receipt, path in cached_predictions(outputs, population):
        prepared = read_json(receipt)['prepared']
        video_path = Path(prepared['video'])
        video_parts = video_path.parts[video_path.parts.index('inputs'):]
        index = row['index']
        records[index] = (row['sha256'], path, response.parent.joinpath(*video_parts),
                          prepared['video_sha256'], prepared['stimulus_box'])
    if set(records) != {row['index'] for row in population}:
        raise ValueError('Missing archived source or TRIBE response')
    return records


def run_order(records):
    return [*EXAMPLES, *(int(i) for i in np.random.default_rng(SEED).permutation(sorted(records))
                         if i not in EXAMPLES)]


def frequency_grid(size):
    w, h = size
    return np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])


def noise_field(size, native_size, digest, band):
    # Crop a draw from a full square so narrow charts retain both noise bands.
    w, h = size
    rng = np.random.default_rng([SEED, int(digest[:16], 16)])
    white = rng.standard_normal((256, 256))
    radius = frequency_grid((256, 256))
    lo, hi = band
    hi = min(hi, 0.44 * min(n / m for n, m in zip(native_size, size)))
    lo = min(lo, hi * 0.65)
    spectrum = np.fft.fft2(white) * ((radius >= lo) & (radius <= hi))
    field = np.fft.ifft2(spectrum).real[:h, :w]
    field = (field - field.mean()) / field.std()
    return Image.fromarray(field.astype(np.float32)), (lo, hi)


def scaled_overlay(source, field, size):
    source_small = np.asarray(source.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    noise_small = np.asarray(field, dtype=np.float32)[..., None]
    luminance = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lower, upper = 0.0, 180.0
    for _ in range(13):
        gain = (lower + upper) / 2
        residual = np.clip(source_small + gain * noise_small, 0, 255) - source_small
        gray_residual = np.einsum('hwc,c->hw', residual, luminance)
        if np.sqrt(np.mean(gray_residual ** 2)) < TARGET_RMS * 255:
            lower = gain
        else:
            upper = gain
    return (lower + upper) / 2


def add_noise(source, size, digest, band):
    field, cutoffs = noise_field(size, source.size, digest, band)
    gain = scaled_overlay(source, field, size)
    noise = np.asarray(field.resize(source.size, Image.Resampling.BICUBIC))
    original = np.asarray(source)
    pixels = np.empty_like(original)
    for start in range(0, source.height, 256):
        stop = start + 256
        stripe = noise[start:stop, :, None] * gain + original[start:stop]
        pixels[start:stop] = np.rint(np.clip(stripe, 0, 255)).astype(np.uint8)
    return Image.fromarray(pixels), gain, cutoffs


def gray(crop):
    return np.asarray(Image.fromarray(crop).convert('L'), dtype=np.float64) / 255


def diagnostics(original, variant, cutoffs):
    residual = gray(variant) - gray(original)
    height, width = residual.shape
    taper = np.hanning(height)[:, None] * np.hanning(width)[None, :]
    power = abs(np.fft.fft2((residual - residual.mean()) * taper)) ** 2
    radius = frequency_grid((width, height))
    lo, hi = cutoffs
    # Integrate slightly beyond each nominal band for crop/window broadening.
    in_band = (radius >= lo * 0.75) & (radius <= hi * 1.25)
    return dict(
        delta_luma_rms=float(np.sqrt(np.mean(residual ** 2))),
        delta_mean_luma=float(residual.mean()),
        delta_band_power_share=float(power[in_band].sum() / power.sum()),
        delta_power_above_0_06=float(power[radius >= 0.06].sum() / power.sum()),
    )


def save_png(path, image):
    with atomic_output(path, 'wb') as handle:
        image.save(handle, format='PNG', compress_level=1)


def prepare(index, records):
    receipt_path = DATA / 'receipts' / f'{index}.json'
    frame_path = DATA / 'frames' / f'{index}.npz'
    if receipt_path.is_file() and frame_path.is_file():
        receipt = read_json(receipt_path)
        if (sha256(frame_path) == receipt['frames_sha256']
                and all((DATA / receipt[name]['image']).is_file() for name in BANDS)):
            return

    digest, path, video, video_sha, box = records[index]
    if sha256(path) != digest:
        raise ValueError(f'Source mismatch for image {index}')
    original = read_still_rgb(path)
    l, t, r, b = box
    size = (r - l, b - t)
    frames = {'original': first_frame((index, video, video_sha))}
    crop = np.s_[t:b, l:r]
    original_gray = gray(frames['original'][crop])
    receipt = dict(index=index, source_size=list(original.size), source_sha256=digest,
                   original_video_sha256=video_sha,
                   original=dict(edge_density=canny_density(original_gray * 255)))
    for name, band in BANDS.items():
        noisy, gain, cutoffs = add_noise(original, size, digest, band)
        image_path = DATA / name / f'{index}.png'
        save_png(image_path, noisy)
        canvas = Image.new('RGB', (292, 292), 'white')
        canvas.paste(noisy.resize(size, Image.Resampling.LANCZOS), (l, t))
        with TemporaryDirectory() as folder:
            clip = Path(folder) / 'frame.mp4'
            write_static_clip(canvas, clip, duration=1 / 16)
            frames[name] = first_frame((index, clip, sha256(clip)))
        realized_crop = frames[name][crop]
        receipt[name] = dict(
            image=str(image_path.relative_to(DATA)), image_sha256=sha256(image_path),
            additive_gain_8bit=float(gain), band=list(cutoffs),
            edge_density=canny_density(gray(realized_crop) * 255),
            **diagnostics(frames['original'][crop], realized_crop, cutoffs),
        )
    with atomic_output(frame_path, 'wb') as handle:
        np.savez(handle, **frames)
    receipt['frames_sha256'] = sha256(frame_path)
    write_json(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--examples', action='store_true')
    args = parser.parse_args()
    for folder in ('high', 'low', 'frames', 'receipts'):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    records = sources()
    order = EXAMPLES if args.examples else run_order(records)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(partial(prepare, records=records), order), 1):
            if count == 1 or count % 200 == 0 or count == len(order):
                print(f'Prepared both variants for {count:,}/{len(order):,} images', flush=True)


if __name__ == '__main__':
    main()
