"""Extract frozen V-JEPA 2 image embeddings from the archived MASSVIS Pad clips."""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'VSS-study/outputs/source-comparison'
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import transformers
from moviepy.config import FFMPEG_BINARY
from transformers import AutoModel, AutoVideoProcessor

from stimulus_brain._encoder import MODELS, VIDEO_REPO
from stimulus_brain._io import atomic_output, read_json, sha256
from web.massvis import SELECTION_PATH, cached_predictions, massvis_outputs

BATCH_SIZE = 32
CANVAS = 292
DIMENSIONS = 1408
FRAMES = 2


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


def first_frame(record):
    index, path, digest = record
    if sha256(path) != digest:
        raise ValueError(f'Pad clip hash mismatch for image {index}')
    pixels = subprocess.check_output([
        FFMPEG_BINARY, '-nostdin', '-v', 'error', '-threads', '1', '-i', str(path),
        '-frames:v', '1', '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ])
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(CANVAS, CANVAS, 3)
    return image.copy()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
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
    records = list(pad_clips())
    features = np.empty((len(records), DIMENSIONS), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=12) as pool, torch.inference_mode():
        processed = pool.map(first_frame, records)
        for start in range(0, len(features), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(features))
            videos = [[image] * FRAMES for image in (next(processed) for _ in range(end - start))]
            inputs = processor(videos=videos, return_tensors='pt')
            pixels = inputs['pixel_values_videos'].to(device='cuda', dtype=torch.bfloat16)
            tokens = model.encoder(pixel_values_videos=pixels).last_hidden_state
            assert tokens.shape == (end - start, 256, DIMENSIONS)
            features[start:end] = tokens.float().mean(dim=1).cpu().numpy()
            if start == 0 or end % 512 == 0 or end == len(features):
                print(f'Embedded {end:,}/{len(features):,} Pad clips', flush=True)

    assert np.isfinite(features).all()
    with atomic_output(OUTPUT / 'vjepa2_embeddings.npz', 'wb') as handle:
        np.savez(handle, index=np.array([r[0] for r in records]), embeddings=features)
    ordered_digests = ''.join(f'{index}:{digest}\n' for index, _, digest in records)
    info = dict(model=VIDEO_REPO, revision=spec['revision'], files=spec['files'],
                images=len(records), dimensions=DIMENSIONS, frames=FRAMES,
                input='First frame of each archived Pad clip, repeated to one tubelet',
                pooling='Mean of the final normalized encoder layer over 256 patch tokens',
                dtype='bfloat16 encoder, float32 pooling', torch=str(torch.__version__),
                transformers=transformers.__version__, cuda=torch.version.cuda,
                ffmpeg=subprocess.check_output([FFMPEG_BINARY, '-version'], text=True).splitlines()[0],
                gpu=torch.cuda.get_device_name(),
                pad_clip_manifest_sha256=hashlib.sha256(ordered_digests.encode()).hexdigest(),
                embedding_sha256=sha256(OUTPUT / 'vjepa2_embeddings.npz'))
    with atomic_output(OUTPUT / 'vjepa2_provenance.json') as handle:
        json.dump(info, handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
