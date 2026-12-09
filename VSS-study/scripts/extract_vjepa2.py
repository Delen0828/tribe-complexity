"""Extract frozen V-JEPA 2 image embeddings from the archived MASSVIS clips."""
import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'VSS-study/outputs/source-comparison/IVC'
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import transformers
from moviepy.config import FFMPEG_BINARY
from transformers import AutoModel, AutoVideoProcessor

from stimulus_brain._encoder import MODELS, RESIZE_MODES, VIDEO_REPO
from stimulus_brain._io import atomic_output, read_json, sha256
from stimulus_brain._responses import load_prepared_stimuli, load_response_run
from web.massvis import SELECTION_PATH, cached_predictions, fit_manifest, massvis_outputs

BATCH_SIZE = 32
CANVAS = 292
DIMENSIONS = 1408
FRAMES = 2
FIT_OUTPUT = ROOT / 'run/tribe/cache/vss-study/fit'
FIT_PREPARED = ROOT / 'run/tribe/prepared/massvis_fit/prepared.json'


def pad_clips():
    outputs = massvis_outputs(ROOT)
    selection = read_json(outputs / SELECTION_PATH)
    population = sorted(selection['rows'], key=lambda row: row['index'])
    original_source = {row['index']: row['sha256'] for row in population}
    seen = set()
    receipts = {row['index']: (signal, receipt) for row, signal, receipt, _
                in cached_predictions(outputs, population)}
    for index, digest in original_source.items():
        if digest in seen:
            continue
        seen.add(digest)
        if index not in receipts:
            continue
        signal, receipt = receipts[index]
        prepared = read_json(receipt)['prepared']
        archived_path = Path(prepared['video'])
        suffix = archived_path.parts[archived_path.parts.index('inputs') + 1:]
        yield index, signal.parent.joinpath('inputs', *suffix), prepared['video_sha256']


def fit_archive():
    stimuli, source_hashes, mode, manifest_hash = load_prepared_stimuli(FIT_PREPARED)
    responses = fit_manifest(ROOT)
    if responses is None:
        raise FileNotFoundError('The MASSVIS Fit response manifest is unavailable.')
    run = load_response_run(responses)
    if (mode != 'fit' or run['encoding']['protocol']['resize_mode'] != 'fit'
            or run['encoding'].get('prepared_manifest_sha256') != manifest_hash
            or run['source_hashes'] != source_hashes):
        raise ValueError('The Fit TRIBE responses and V-JEPA 2 input clips must share a manifest.')
    return {item.id: item for item in stimuli}, responses, run


def fit_clips():
    clips, _, _ = fit_archive()
    selection = read_json(massvis_outputs(ROOT) / SELECTION_PATH)
    seen = set()
    for row in sorted(selection['rows'], key=lambda row: row['index']):
        index, source_hash = row['index'], row['sha256']
        if source_hash in seen:
            continue
        seen.add(source_hash)
        clip = clips[str(index)]
        yield index, clip.path, clip.preparation['prepared_video_sha256']


def first_frame(record):
    index, path, digest = record
    if sha256(path) != digest:
        raise ValueError(f'Clip hash mismatch for image {index}')
    pixels = subprocess.check_output([
        FFMPEG_BINARY, '-nostdin', '-v', 'error', '-threads', '1', '-i', str(path),
        '-frames:v', '1', '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ])
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(CANVAS, CANVAS, 3)
    return image.copy()


def clip_manifest_digest(records):
    ordered_digests = ''.join(f'{index}:{digest}\n' for index, _, digest in records)
    return hashlib.sha256(ordered_digests.encode()).hexdigest()


def load_encoder():
    spec = MODELS[VIDEO_REPO]
    assets = (ROOT / 'run/tribe/cache/huggingface/hub'
              / ('models--' + VIDEO_REPO.replace('/', '--')) / 'snapshots' / spec['revision'])
    for name, digest in spec['files'].items():
        if sha256(assets / name) != digest:
            raise ValueError(f'V-JEPA 2 checkpoint file hash mismatch for {name}')

    torch.set_num_threads(4)
    model = AutoModel.from_pretrained(assets, dtype=torch.bfloat16, attn_implementation='sdpa',
                                      local_files_only=True).to('cuda').eval()
    processor = AutoVideoProcessor.from_pretrained(assets, local_files_only=True, do_rescale=True)
    assert model.config.tubelet_size == FRAMES and model.config.hidden_size == DIMENSIONS
    return model, processor


def encode_frames(model, processor, records, read_image, label, **geometry):
    features = np.empty((len(records), DIMENSIONS), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=12) as pool, torch.inference_mode():
        processed = pool.map(read_image, records)
        for start in range(0, len(features), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(features))
            videos = [[image] * FRAMES for image in (next(processed) for _ in range(end - start))]
            inputs = processor(videos=videos, return_tensors='pt', **geometry)
            pixels = inputs['pixel_values_videos'].to(device='cuda', dtype=torch.bfloat16)
            tokens = model.encoder(pixel_values_videos=pixels).last_hidden_state
            assert tokens.shape == (end - start, 256, DIMENSIONS)
            features[start:end] = tokens.float().mean(dim=1).cpu().numpy()
            if start == 0 or end % 512 == 0 or end == len(features):
                print(f'Embedded {end:,}/{len(features):,} {label}', flush=True)

    assert np.isfinite(features).all()
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=RESIZE_MODES, default='pad')
    mode = parser.parse_args().mode
    output = FIT_OUTPUT if mode == 'fit' else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    spec = MODELS[VIDEO_REPO]
    model, processor = load_encoder()
    records = list(fit_clips() if mode == 'fit' else pad_clips())
    features = encode_frames(model, processor, records, first_frame, f'{mode.title()} clips')
    with atomic_output(output / 'vjepa2_embeddings.npz', 'wb') as handle:
        np.savez(handle, index=np.array([r[0] for r in records]), embeddings=features)
    info = dict(model=VIDEO_REPO, revision=spec['revision'], files=spec['files'],
                images=len(records), dimensions=DIMENSIONS, frames=FRAMES,
                resize_mode=mode,
                input=f'First frame of each archived {mode.title()} clip, repeated to one tubelet',
                pooling='Mean of the final normalized encoder layer over 256 patch tokens',
                dtype='bfloat16 encoder, float32 pooling', torch=str(torch.__version__),
                transformers=transformers.__version__, cuda=torch.version.cuda,
                ffmpeg=subprocess.check_output([FFMPEG_BINARY, '-version'], text=True).splitlines()[0],
                gpu=torch.cuda.get_device_name(),
                embedding_sha256=sha256(output / 'vjepa2_embeddings.npz'))
    info[f'{mode}_clip_manifest_sha256'] = clip_manifest_digest(records)
    with atomic_output(output / 'vjepa2_provenance.json') as handle:
        json.dump(info, handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
