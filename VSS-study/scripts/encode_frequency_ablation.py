"""Run the pinned 64-frame TRIBE v2 Pad encoder on both MASSVIS perturbations."""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from neuralset.dataloader import SegmentData
from transformers import AutoModel, AutoVideoProcessor

from prepare_frequency_ablation import BANDS, CONDITIONS, DATA, EXAMPLES, ROOT, run_order, sources
from stimulus_brain._encoder import MODELS, VIDEO_REPO, TribeEncoder, _pooled_forward
from stimulus_brain._io import atomic_output, read_json, sha256, write_json
from stimulus_brain._responses import SAMPLE_TIMES, validate_signal
from web.massvis import SELECTION_PATH, cached_predictions, massvis_outputs, read_cached_response

HUB = ROOT / 'run/tribe/cache/huggingface/hub'


class StaticTribe:
    def __init__(self, template_clip):
        self.tmp = TemporaryDirectory(prefix='massvis-frequency-tribe-')
        self.encoder = TribeEncoder('cuda', 2, HUB, Path(self.tmp.name))
        self.encoder.video_model = AutoModel.from_pretrained(
            self.encoder.video_assets, dtype=torch.float32, attn_implementation='sdpa',
            local_files_only=True).cuda().eval()
        self.encoder.processor = AutoVideoProcessor.from_pretrained(
            self.encoder.video_assets, do_rescale=True, local_files_only=True)
        self.model = self.encoder.model._model
        batches = []
        handle = self.model.register_forward_pre_hook(lambda _model, args: batches.append(args[0]))
        try:
            self.reference, times = self.encoder.predict(template_clip)
        finally:
            handle.remove()
        validate_signal(self.reference, times)
        if len(batches) != 1 or len(batches[0].segments) != 1:
            raise ValueError('Unexpected TRIBE segment batching')
        self.batch = batches[0]
        video = self.batch.data['video']
        self.video_mask = video.abs().sum(dim=(1, 2), keepdim=True) > 0
        np.testing.assert_allclose(
            video[..., self.video_mask.flatten()].cpu().numpy(),
            np.repeat(video[..., self.video_mask.flatten()][..., :1].cpu().numpy(),
                      self.video_mask.sum().item(), axis=-1), atol=0, rtol=0)
        starts = self.batch.segments[0].start + np.flatnonzero(self.kept)
        np.testing.assert_array_equal(starts, SAMPLE_TIMES)

    @property
    def kept(self):
        segment = self.batch.segments[0]
        tr = self.encoder.model.data.TR
        return [len(segment.copy(offset=t, duration=tr).ns_events) > 0
                for t in np.arange(0, segment.duration - 1e-2, tr)]

    def pixels(self, frame):
        # The processor treats each identical frame independently.
        return self.encoder.processor(videos=[frame] * 2, return_tensors='pt')[
            'pixel_values_videos'].cuda().repeat(1, 32, 1, 1, 1)

    def predict(self, frame, *, mixed=True):
        with torch.inference_mode():
            with torch.autocast('cuda', dtype=torch.float16, enabled=mixed):
                pooled = _pooled_forward(self.encoder.video_model, self.pixels(frame))
            extractor = self.encoder.model.data.video_feature.image
            selected = extractor._aggregate_tokens(pooled[0])
            projector_input = extractor._aggregate_layers(selected[:, :, None].numpy())
            data = dict(self.batch.data)
            data['video'] = torch.from_numpy(projector_input).cuda()[None] * self.video_mask
            signal = self.model(SegmentData(segments=self.batch.segments, data=data))
            signal = signal[0, :, self.kept].T.contiguous().cpu().numpy()
        validate_signal(signal, SAMPLE_TIMES)
        return signal


def validate(encoder, records):
    outputs = massvis_outputs(ROOT)
    selection = read_json(outputs / SELECTION_PATH)
    archive = {row['index']: (row, p, receipt) for row, p, receipt, _
               in cached_predictions(outputs, selection['rows'])}
    checks = []
    validation_data = {}
    for index in EXAMPLES:
        with np.load(DATA / 'frames' / f'{index}.npz', allow_pickle=False) as frames:
            for condition in CONDITIONS:
                fp32 = encoder.predict(frames[condition], mixed=False)
                mixed = encoder.predict(frames[condition], mixed=True)
                validation_data[f'{index}/{condition}/fp32'] = fp32
                validation_data[f'{index}/{condition}/mixed'] = mixed
                entry = dict(index=index, condition=condition,
                             mixed_vs_fp32_rmse=float(np.sqrt(np.mean((fp32-mixed)**2))),
                             fp32_response_sd=float(fp32.std()))
                if condition == 'original':
                    cached = read_cached_response(*archive[index], selection, full=True)
                    entry['current_fp32_vs_archived_rmse'] = float(np.sqrt(np.mean((cached-fp32)**2)))
                    if index == EXAMPLES[0]:
                        np.testing.assert_allclose(encoder.reference, fp32, rtol=1e-4, atol=1e-5)
                    else:
                        ref, times = encoder.encoder.predict(records[index][2])
                        validate_signal(ref, times)
                        np.testing.assert_allclose(ref, fp32, rtol=1e-4, atol=1e-5)
                if entry['mixed_vs_fp32_rmse'] > 0.01:
                    raise ValueError(f'Unexpected mixed precision difference {entry}')
                checks.append(entry)
    with atomic_output(DATA / 'precision_validation.npz', 'wb') as handle:
        np.savez(handle, **validation_data)
    write_json(DATA / 'inference_provenance.json', dict(
        assets=MODELS, gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
        frames=64, tokens=8192, pooled_states=41, response_shape=[3, 20484],
        precision='FP16 autocast of V-JEPA matrix operations, FP32 cortical readout',
        reference_checks=checks,
    ))
    print('Verified static inference against the public TRIBE prediction path and float32', flush=True)


def wait_for_frames(index):
    from time import sleep

    path = DATA / 'frames' / f'{index}.npz'
    receipt = DATA / 'receipts' / f'{index}.json'
    for _ in range(1200):
        if receipt.is_file():
            digest = read_json(receipt)['frames_sha256']
            if sha256(path) != digest:
                raise ValueError(f'Input frames hash mismatch for {index}')
            return path, digest
        sleep(0.5)
    raise TimeoutError(f'Preparation has not produced image {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.getLogger('tribev2').setLevel(logging.ERROR)
    (DATA / 'responses').mkdir(exist_ok=True)
    records = sources()
    order = EXAMPLES if args.examples else run_order(records)
    with FileLock(str(DATA / '.encode.lock')):
        encoder = StaticTribe(records[EXAMPLES[0]][2])
        validate(encoder, records)
        started = perf_counter()
        for count, index in enumerate(order, 1):
            frames_path, digest = wait_for_frames(index)
            dest = DATA / 'responses' / f'{index}.npz'
            if dest.is_file():
                with np.load(dest, allow_pickle=False) as saved:
                    if (saved['frames_sha256'].item() == digest
                            and saved['run_id'].item() == 'static_pad_autocast_fp16_v1'):
                        for condition in BANDS:
                            validate_signal(saved[condition], saved['times'])
                        continue
            with np.load(frames_path, allow_pickle=False) as frames:
                values = {condition: encoder.predict(frames[condition]) for condition in BANDS}
            with atomic_output(dest, 'wb') as handle:
                np.savez_compressed(handle, **values, frames_sha256=digest, times=SAMPLE_TIMES,
                                    run_id='static_pad_autocast_fp16_v1')
            if count == 1 or count % 100 == 0 or count == len(order):
                print(f'Inferred both variants for {count:,}/{len(order):,} images '
                      f'in {perf_counter()-started:.1f} s', flush=True)


if __name__ == '__main__':
    main()
