"""Build MASSVIS frequency variants on the final Fit or Pad model input."""
import argparse
import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extract_vjepa2 import first_frame, fit_archive
from stimulus_brain._encoder import RESIZE_MODES
from stimulus_brain._io import atomic_output, read_json, sha256, write_json
from stimulus_brain._responses import read_response
from web.edge_density import canny_density
from web.massvis import SELECTION_PATH, cached_predictions, massvis_outputs, read_cached_response

BANDS = {'high': (0.095, 0.23), 'low': (0.009, 0.029)}
TARGET_RMS = 0.155
SEED = 42
EXAMPLES = (0, 1500, 2650, 4860, 5280, 5730)
CONDITIONS = ('original', *BANDS)
INPUT_SIZE = 256
PIPELINE = 'post-preprocessing-v1'


def add_mode_argument(parser):
    parser.add_argument('--mode', choices=RESIZE_MODES, default='pad')


def data_dir(mode):
    return ROOT / 'run/tribe/ablation/massvis-frequency-post-preprocessing' / mode


def output_dir(mode):
    return ROOT / 'VSS-study/outputs/frequency-ablation-post-preprocessing' / mode


@dataclass(frozen=True)
class CleanStimulus:
    source_sha256: str
    source_size: list[int]
    video: Path
    video_sha256: str
    crop: list[int]
    chart_box: list[int]
    response: Callable[[], np.ndarray]


def fit_response(archive, record):
    return read_response(archive, record)[0]


def sources(mode):
    outputs = massvis_outputs(ROOT)
    selection = read_json(outputs / SELECTION_PATH)
    population = selection['rows']
    if len(population) != 5800:
        raise ValueError('Expected the complete MASSVIS selection of 5,800 images')

    records = {}
    if mode == 'fit':
        clips, manifest, run = fit_archive()
        for row in population:
            index, key = row['index'], str(row['index'])
            clip = clips[key]
            prepared = clip.preparation
            records[index] = CleanStimulus(
                run['source_hashes'][key], prepared['original_size_pixels'],
                clip.path, prepared['prepared_video_sha256'], prepared['encoder_crop_box'],
                prepared['image_box'], partial(fit_response, manifest.parent, run['responses'][key]))
    else:
        for row, response, receipt, _ in cached_predictions(outputs, population):
            prepared = read_json(receipt)['prepared']
            video_path = Path(prepared['video'])
            video_parts = video_path.parts[video_path.parts.index('inputs'):]
            records[row['index']] = CleanStimulus(
                row['sha256'], prepared['original_size'], response.parent.joinpath(*video_parts),
                prepared['video_sha256'], prepared['encoder_crop_box'], prepared['stimulus_box'],
                partial(read_cached_response, row, response, receipt, selection, full=True))
    if set(records) != {row['index'] for row in population}:
        raise ValueError(f'Missing archived {mode} input or TRIBE response')
    return records


def run_order(records):
    return [*EXAMPLES, *(int(i) for i in np.random.default_rng(SEED).permutation(sorted(records))
                         if i not in EXAMPLES)]


FREQUENCIES = np.fft.fftfreq(INPUT_SIZE)
RADIUS = np.hypot(FREQUENCIES[:, None], FREQUENCIES[None, :])
TAPER = np.hanning(INPUT_SIZE)[:, None] * np.hanning(INPUT_SIZE)[None, :]
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def add_noise(original, spectrum, band):
    lo, hi = band
    field = np.fft.ifft2(spectrum * ((RADIUS >= lo) & (RADIUS <= hi))).real
    field = (field / field.std()).astype(np.float32)[..., None]
    source = original.astype(np.float32)
    lower, upper = 0.0, 180.0
    for _ in range(13):
        gain = (lower + upper) / 2
        residual = np.clip(source + gain * field, 0, 255) - source
        gray_residual = np.einsum('hwc,c->hw', residual, LUMA_WEIGHTS)
        if np.sqrt(np.mean(gray_residual ** 2)) < TARGET_RMS * 255:
            lower = gain
        else:
            upper = gain
    gain = (lower + upper) / 2
    return np.rint(np.clip(source + gain * field, 0, 255)).astype(np.uint8), gain


def gray(frame):
    return np.asarray(Image.fromarray(frame).convert('L'), dtype=np.float64)


def diagnostics(original_gray, variant_gray, band):
    residual = (variant_gray - original_gray) / 255
    power = abs(np.fft.fft2((residual - residual.mean()) * TAPER)) ** 2
    lo, hi = band
    in_band = (RADIUS >= lo * 0.75) & (RADIUS <= hi * 1.25)
    return dict(
        delta_luma_rms=float(np.sqrt(np.mean(residual ** 2))),
        delta_mean_luma=float(residual.mean()),
        delta_band_power_share=float(power[in_band].sum() / power.sum()),
        delta_power_above_0_06=float(power[RADIUS >= 0.06].sum() / power.sum()),
    )


def save_png(path, pixels):
    with atomic_output(path, 'wb') as handle:
        Image.fromarray(pixels).save(handle, format='PNG', compress_level=1)
    return sha256(path)


def prepare(index, records, data, mode):
    receipt_path = data / 'receipts' / f'{index}.json'
    source = records[index]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if (receipt.get('pipeline') == PIPELINE and receipt.get('resize_mode') == mode
                and receipt.get('original_video_sha256') == source.video_sha256
                and all((data / receipt[name]['image']).is_file()
                        and sha256(data / receipt[name]['image']) == receipt[name]['image_sha256']
                        for name in CONDITIONS)):
            return

    l, t, r, b = source.crop
    original = first_frame((index, source.video, source.video_sha256))[t:b, l:r]
    if original.shape != (INPUT_SIZE, INPUT_SIZE, 3):
        raise ValueError(f'Unexpected model input dimensions for {index} in {mode} mode')
    original_gray = gray(original)
    chart_box = [value - offset for value, offset in zip(source.chart_box, (l, t, l, t))]
    receipt = dict(index=index, pipeline=PIPELINE, resize_mode=mode, source_size=source.source_size,
                   chart_box=chart_box, source_sha256=source.source_sha256,
                   original_video_sha256=source.video_sha256)
    rng = np.random.default_rng([SEED, int(source.source_sha256[:16], 16)])
    spectrum = np.fft.fft2(rng.standard_normal((INPUT_SIZE, INPUT_SIZE)))
    for name in CONDITIONS:
        image_path = Path(name) / f'{index}.png'
        pixels, values, stats = original, original_gray, {}
        if name in BANDS:
            band = BANDS[name]
            pixels, gain = add_noise(original, spectrum, band)
            values = gray(pixels)
            stats = dict(additive_gain_8bit=gain, band=list(band),
                         **diagnostics(original_gray, values, band))
        receipt[name] = dict(image=str(image_path), image_sha256=save_png(data / image_path, pixels),
                             edge_density=canny_density(values), **stats)
    write_json(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument('--workers', type=int, default=min(10, os.cpu_count() or 1))
    parser.add_argument('--examples', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    data = data_dir(args.mode)
    for folder in (*CONDITIONS, 'receipts'):
        (data / folder).mkdir(parents=True, exist_ok=True)
    records = sources(args.mode)
    order = EXAMPLES if args.examples else run_order(records)
    with FileLock(data / '.prepare.lock'):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for count, _ in enumerate(pool.map(partial(prepare, records=records, data=data, mode=args.mode),
                                               order), 1):
                if count == 1 or count % 200 == 0 or count == len(order):
                    print(f'Prepared {count:,}/{len(order):,} image sets ({args.mode})', flush=True)


if __name__ == '__main__':
    main()
