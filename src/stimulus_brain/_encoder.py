"""Pretrained TRIBE v2 with the repository's static-image protocol."""
from contextlib import contextmanager
from importlib import metadata
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from ._io import sha256

TRIBE_COMMIT = "af58661791a351a448a489042a28f6c37e1c14b7"
TRIBE_REPO = "facebook/tribev2"
VIDEO_REPO = "facebook/vjepa2-vitg-fpc64-256"
MODELS = {
    TRIBE_REPO: {
        "revision": "f894e783020944dcd96e5568550afe2aa9743f9f",
        "files": {
            "config.yaml": "a17212a257dfd91424e20a5fa8640d107fbbf79e842b6b2d72d17d24399dc9ef",
            "best.ckpt": "9c79ffff6b642b7b0c71d558c935fb3fa33f2788bfb509feead94fafbba2f321",
        },
    },
    VIDEO_REPO: {
        "revision": "875c192b7b704b87d1e1d99345769632dd5f739a",
        "files": {
            "config.json": "d76799e52c1a5cf6b1e9204857232dd8047b034a9538e89e0c215df6859210c2",
            "model.safetensors": "f205e77aa2ade168db6b09d4bc420d156141f64ab964278a9c181a2bdf2a232b",
            "video_preprocessor_config.json": "d2fab4418fc0390b62c4cd72ade56908a7929f80c62288adbe10dd8d23421227",
        },
    },
}
PROTOCOL = {
    "name": "paper_3s_t0_bt709_center256_v3",
    "active_tracks": ["video"],
    "duration_seconds": 3,
    "fps": 16,
    "canvas_pixels": [292, 292],
    "fit_pixels": [256, 256],
    "background_rgb": [255, 255, 255],
    "video": "H.264 High, all-intra, QP 10, YUV420, limited-range BT.709",
    "feature_window_seconds": 4.0,
    "feature_hz": 2.0,
    "sample_hz": 1.0,
    "trained_fmri_target_offset_seconds": 5.0,
    "inference_timestamp_shift_seconds": 0.0,
    "time_reference": "stimulus onset",
}
RESIZE_MODES = ("pad", "fit")
_POOL_LOCK = Lock()


def _check_install():
    try:
        dist = metadata.distribution("tribev2")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except metadata.PackageNotFoundError as exc:
        raise ValueError("Install stimulus-brain[encode] to simulate responses.") from exc
    if direct.get("vcs_info", {}).get("commit_id") != TRIBE_COMMIT:
        raise ValueError(f"Install the pinned TRIBE v2 Git revision {TRIBE_COMMIT} using the encode extra.")


def _model_assets(hub_cache):
    from huggingface_hub import hf_hub_download

    locations = {}
    for repo, spec in MODELS.items():
        for filename, digest in spec["files"].items():
            try:
                path = Path(hf_hub_download(
                    repo, filename, revision=spec["revision"], cache_dir=hub_cache
                ))
            except Exception as exc:
                raise ValueError(f"Could not fetch {repo}/{filename} at {spec['revision']}: {exc}") from exc
            if sha256(path) != digest:
                raise ValueError(f"Checksum mismatch for {path}. Replace the damaged Hugging Face cache entry.")
            locations[repo] = path.parent
    return locations


def image_protocol(resize_mode):
    if resize_mode == "pad":
        return PROTOCOL
    if resize_mode == "fit":
        return dict(PROTOCOL, name="paper_3s_t0_bt709_center256_fit_v1", resize_mode="fit")
    raise ValueError(f"Unknown image resize mode {resize_mode!r}. Use pad or fit.")


def prepare_image(source, video, *, resize_mode="pad", use_first_frame=False):
    from PIL import Image

    image_protocol(resize_mode)
    # The outer 18 pixels on each edge are cropped by the pretrained processor.
    with Image.open(source) as source_image:
        animated = getattr(source_image, "n_frames", 1) != 1
        if animated and not use_first_frame:
            raise ValueError("This protocol requires a still image. The media is animated.")
        original_size = source_image.size
        if resize_mode == "fit":
            size = (256, 256)
        else:
            scale = 256 / max(original_size)
            size = tuple(max(1, min(256, round(value * scale))) for value in original_size)
        composite = Image.new("RGBA", original_size, (255, 255, 255, 255))
        composite.alpha_composite(source_image.convert("RGBA"))
        stimulus = composite.convert("RGB").resize(size, Image.Resampling.LANCZOS)

    left, top = ((292 - value) // 2 for value in size)
    canvas = Image.new("RGB", (292, 292), "white")
    canvas.paste(stimulus, (left, top))
    if resize_mode == "fit":
        repeat_encoded_frame(canvas, video)
    else:
        write_static_clip(canvas, video, duration=3)
    preparation = {
        "original_size_pixels": list(original_size),
        "image_box": [left, top, left + size[0], top + size[1]],
        "encoder_crop_box": [18, 18, 274, 274],
        "prepared_video_sha256": sha256(video),
    }
    if animated:
        preparation["source_frame"] = 0
    return preparation


def write_static_clip(canvas, video, *, duration):
    from moviepy import ImageClip

    with ImageClip(np.asarray(canvas)).with_duration(duration) as clip:
        clip.write_videofile(
            str(video), fps=16, codec="libx264", audio=False, threads=1, logger=None,
            ffmpeg_params=[
                "-qp", "10", "-g", "1", "-preset", "slow",
                "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,"
                "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-pix_fmt", "yuv420p", "-profile:v", "high", "-color_range", "tv",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart",
            ],
        )


def repeat_encoded_frame(canvas, video):
    """Reuse a single H.264 intra frame for the 48 identical frames of a fit clip."""
    import subprocess
    from moviepy.config import FFMPEG_BINARY

    with TemporaryDirectory() as temporary:
        frame = Path(temporary) / "frame.mp4"
        write_static_clip(canvas, frame, duration=1 / 16)
        subprocess.run([FFMPEG_BINARY, "-v", "error", "-y", "-stream_loop", "47", "-i", str(frame),
                        "-c", "copy", "-movflags", "+faststart", str(video)], check=True)


def _pooled_forward(model, pixels):
    import torch

    pooled = []
    layers = model.encoder.layer

    def initial(_module, inputs):
        pooled.append(inputs[0].mean(dim=1, keepdim=True))

    def output(_module, _inputs, result):
        pooled.append(result[0].mean(dim=1, keepdim=True))

    handles = [layers[0].register_forward_pre_hook(initial)]
    handles.extend(layer.register_forward_hook(output) for layer in layers)
    try:
        model(pixel_values_videos=pixels, output_hidden_states=False,
              output_attentions=False, skip_predictor=True)
        if len(pooled) != len(layers) + 1:
            raise ValueError("Unexpected V-JEPA hidden-state layout")
        return torch.stack(pooled, dim=1).float().cpu()
    finally:
        for handle in handles:
            handle.remove()


class TribeEncoder:
    """Reuse V-JEPA across stimuli and compute identical static windows once."""

    def __init__(self, device, cpu_threads, hub_cache, feature_cache):
        _check_install()
        import torch
        from tribev2 import TribeModel

        self.device = torch.device(device)
        self.video_model = None
        self.processor = None
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Try device='cpu'.")
        self.cpu_threads = cpu_threads
        assets = _model_assets(hub_cache)
        self.video_assets = assets[VIDEO_REPO]
        self.model = TribeModel.from_pretrained(
            assets[TRIBE_REPO], cache_folder=feature_cache, device=device,
            config_update={
                "data.num_workers": 0,
                "data.batch_size": 1,
                # Neuralset accepts device types. The bridge moves V-JEPA to self.device.
                "data.video_feature.image.device": self.device.type,
                "data.video_feature.use_audio": False,
            },
        )
        video = self.model.data.video_feature
        neuro = self.model.data.neuro
        if (video.image.token_aggregation, video.frequency, video.clip_duration,
                self.model.data.TR, neuro.offset, neuro.projection.mesh) != (
                    "mean", 2.0, 4.0, 1.0, 5.0, "fsaverage5"):
            raise ValueError("TRIBE checkpoint does not match the declared geometry or timing")

    @contextmanager
    def _video_bridge(self):
        import torch
        from neuralset.extractors.image import _fix_pixel_values
        from neuralset.extractors.video import _HFVideoModel
        from transformers import AutoModel, AutoVideoProcessor

        cached_frames = None
        cached_features = None

        def initialize(wrapper, model_name, pretrained=True, layer_type="", num_frames=None):
            if (model_name != VIDEO_REPO or not pretrained or layer_type
                    or num_frames not in (None, 64)):
                raise ValueError("Unexpected V-JEPA configuration")
            if self.video_model is None:
                self.video_model = AutoModel.from_pretrained(self.video_assets, dtype=torch.float32)
                self.video_model.to(self.device).eval()
                self.processor = AutoVideoProcessor.from_pretrained(self.video_assets, do_rescale=True)
            wrapper.model = self.video_model
            wrapper.num_frames = 64

        def predict(_wrapper, images, audio=None):
            nonlocal cached_frames, cached_features
            if audio is not None or images.shape[0] != 64 or not np.all(images == images[0]):
                raise ValueError("Static-image protocol requires identical frames with a silent clip")
            if cached_frames is None or not np.array_equal(images[0], cached_frames):
                inputs = self.processor(videos=list(images), return_tensors="pt")
                _fix_pixel_values(inputs)
                pixels = inputs["pixel_values_videos"].to(self.device)
                with torch.inference_mode():
                    cached_features = _pooled_forward(self.video_model, pixels)
                cached_frames = images[0].copy()
            return cached_features

        with _POOL_LOCK:
            original_init = _HFVideoModel.__init__
            original_predict = _HFVideoModel.predict_hidden_states
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(self.cpu_threads)
                _HFVideoModel.__init__ = initialize
                _HFVideoModel.predict_hidden_states = predict
                yield
            finally:
                _HFVideoModel.__init__ = original_init
                _HFVideoModel.predict_hidden_states = original_predict
                torch.set_num_threads(threads)

    def predict(self, video):
        import pandas as pd

        events = pd.DataFrame([{
            "type": "Video", "filepath": str(video), "start": 0.0, "duration": 3.0,
            "timeline": "stimulus", "subject": "default",
        }])
        with self._video_bridge():
            values, segments = self.model.predict(events, verbose=False)
        return values, np.asarray([segment.start for segment in segments], dtype=np.float64)


def encoder_identity(device, cpu_threads, *, resize_mode="pad"):
    protocol = image_protocol(resize_mode)
    _check_install()
    from moviepy.config import FFMPEG_BINARY
    import subprocess
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    ffmpeg = subprocess.check_output([FFMPEG_BINARY, "-version"], text=True).splitlines()[0]
    packages = ("torch", "torchvision", "transformers", "neuralset", "neuraltrain",
                "exca", "numpy", "pandas", "pillow", "moviepy", "imageio-ffmpeg")
    return {
        "encoder": "tribev2",
        "code_revision": TRIBE_COMMIT,
        "model_assets": MODELS,
        "protocol": protocol,
        "runtime": {name: metadata.version(name) for name in packages} | {"ffmpeg": ffmpeg},
        "device": device,
        "precision": "float32",
        "cpu_threads": cpu_threads,
    }
