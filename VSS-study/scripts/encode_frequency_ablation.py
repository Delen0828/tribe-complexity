"""Run pinned 64-frame TRIBE v2 on the prepared MASSVIS perturbations."""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from neuralset.dataloader import SegmentData
from PIL import Image
from transformers import AutoModel, AutoVideoProcessor

from prepare_frequency_ablation import (
    BANDS, CONDITIONS, EXAMPLES, INPUT_SIZE, PIPELINE, ROOT, add_mode_argument, data_dir,
    run_order, sources,
)
from stimulus_brain._encoder import MODELS, VIDEO_REPO, TribeEncoder, _pooled_forward
from stimulus_brain._io import atomic_output, read_json, sha256, write_json
from stimulus_brain._responses import SAMPLE_TIMES, validate_signal

HUB = ROOT / 'run/tribe/cache/huggingface/hub'
RUN_ID = 'static_fp16_post-preprocessing-v1'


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
        # The prepared frame is already the encoder's 256 px center crop.
        processed = self.encoder.processor(videos=[frame] * 2, return_tensors='pt',
                                           do_resize=False, do_center_crop=False)
        return processed['pixel_values_videos'].cuda().repeat(1, 32, 1, 1, 1)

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


def read_frame(data, entry):
    path = data / entry['image']
    if sha256(path) != entry['image_sha256']:
        raise ValueError(f'Input image hash mismatch for {path}')
    with Image.open(path) as image:
        if image.size != (INPUT_SIZE, INPUT_SIZE) or image.mode != 'RGB':
            raise ValueError(f'Unexpected input image geometry for {path}')
        return np.array(image)


def validate(encoder, records, data, mode):
    checks = []
    validation_data = {}
    for index in EXAMPLES:
        receipt = wait_for_receipt(index, data, mode)
        for condition in CONDITIONS:
            frame = read_frame(data, receipt[condition])
            fp32 = encoder.predict(frame, mixed=False)
            mixed = encoder.predict(frame, mixed=True)
            validation_data[f'{index}/{condition}/fp32'] = fp32
            validation_data[f'{index}/{condition}/mixed'] = mixed
            entry = dict(index=index, condition=condition,
                         mixed_vs_fp32_rmse=float(np.sqrt(np.mean((fp32-mixed)**2))),
                         fp32_response_sd=float(fp32.std()))
            if condition == 'original':
                cached = records[index].response()
                entry['current_fp32_vs_archived_rmse'] = float(np.sqrt(np.mean((cached-fp32)**2)))
                if index == EXAMPLES[0]:
                    ref = encoder.reference
                else:
                    ref, times = encoder.encoder.predict(records[index].video)
                    validate_signal(ref, times)
                np.testing.assert_allclose(ref, fp32, rtol=1e-4, atol=1e-5)
            if entry['mixed_vs_fp32_rmse'] > 0.01:
                raise ValueError(f'Unexpected mixed precision difference {entry}')
            checks.append(entry)
    with atomic_output(data / 'precision_validation.npz', 'wb') as handle:
        np.savez(handle, **validation_data)
    write_json(data / 'inference_provenance.json', dict(
        pipeline=PIPELINE, resize_mode=mode, run_id=RUN_ID, input_size=[INPUT_SIZE, INPUT_SIZE],
        assets=MODELS, gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
        frames=64, tokens=8192, pooled_states=41, response_shape=[3, 20484],
        precision='FP16 autocast of V-JEPA matrix operations, FP32 cortical readout',
        reference_checks=checks,
    ))
    print('Verified static inference against the public TRIBE prediction path and float32', flush=True)


def wait_for_receipt(index, data, mode):
    from time import sleep

    path = data / 'receipts' / f'{index}.json'
    for _ in range(1200):
        if path.is_file():
            receipt = read_json(path)
            if receipt['pipeline'] != PIPELINE or receipt['resize_mode'] != mode:
                raise ValueError(f'Unexpected stimulus pipeline in {path}')
            return receipt
        sleep(0.5)
    raise TimeoutError(f'Preparation has not produced image {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument('--examples', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.getLogger('tribev2').setLevel(logging.ERROR)
    data = data_dir(args.mode)
    (data / 'responses').mkdir(parents=True, exist_ok=True)
    records = sources(args.mode)
    order = EXAMPLES if args.examples else run_order(records)
    with FileLock(data / '.encode.lock'):
        encoder = StaticTribe(records[EXAMPLES[0]].video)
        validate(encoder, records, data, args.mode)
        started = perf_counter()
        for count, index in enumerate(order, 1):
            receipt = wait_for_receipt(index, data, args.mode)
            digests = [receipt[condition]['image_sha256'] for condition in BANDS]
            dest = data / 'responses' / f'{index}.npz'
            if dest.is_file():
                with np.load(dest, allow_pickle=False) as saved:
                    if (np.array_equal(saved['input_sha256'], digests)
                            and saved['run_id'].item() == RUN_ID
                            and saved['resize_mode'].item() == args.mode):
                        for condition in BANDS:
                            validate_signal(saved[condition], saved['times'])
                        continue
            values = {condition: encoder.predict(read_frame(data, receipt[condition]))
                      for condition in BANDS}
            with atomic_output(dest, 'wb') as handle:
                np.savez_compressed(handle, **values, input_sha256=digests, times=SAMPLE_TIMES,
                                    run_id=RUN_ID, resize_mode=args.mode)
            if count == 1 or count % 100 == 0 or count == len(order):
                print(f'Inferred {count:,}/{len(order):,} image sets ({args.mode}) '
                      f'in {perf_counter()-started:.1f} s', flush=True)


if __name__ == '__main__':
    main()
