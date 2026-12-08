"""Dataset ingestion and portable response bundles."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
import csv
from dataclasses import dataclass
from functools import cache
from hashlib import sha256 as text_hash
from itertools import islice
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np

from ._encoder import RESIZE_MODES, TribeEncoder, encoder_identity, image_protocol, prepare_image
from ._io import atomic_output, read_json, sha256, write_json

SURFACE = {
    "template": "fsaverage",
    "mesh": "fsaverage5",
    "density": "10k",
    "hemisphere_order": ["L", "R"],
    "vertices_per_hemisphere": 10242,
    "vertex_selection": "full_mesh_including_medial_wall",
    "subject": "average",
    "units": "native_model_units",
}
SAMPLE_TIMES = np.array([0.0, 1.0, 2.0])
RESPONSE_FORMAT = "stimulus-brain/responses-v1"
MANIFEST_NAME = "responses.json"
PREPARED_FORMAT = "stimulus-brain/prepared-images-v1"


@dataclass(frozen=True)
class Stimulus:
    id: str
    row: int
    path: Path
    preparation: dict | None = None

    def location(self):
        return f"row {self.row} (stimulus_id {self.id!r})"


def load_stimuli(manifest):
    entries = []
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        required = {"stimulus_id", "modality", "media_path"}
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("Manifest needs unique headers including stimulus_id, modality, and media_path")
        try:
            for row in reader:
                location = f"row {reader.line_num}"
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{location}: wrong number of CSV fields")
                stimulus_id = row["stimulus_id"]
                location += f" (stimulus_id {stimulus_id!r})"
                if (not stimulus_id or stimulus_id.strip() != stimulus_id
                        or any(ord(char) < 32 for char in stimulus_id)):
                    raise ValueError(f"{location}: stimulus ID must be nonempty and contain no control characters or surrounding whitespace")
                if stimulus_id in seen:
                    raise ValueError(f"{location}: duplicate stimulus ID")
                if row["modality"] != "image":
                    raise ValueError(f"{location}: unsupported modality {row['modality']!r}. This prototype accepts still images.")
                if any(row.get(field, "").strip() for field in ("start_seconds", "stop_seconds", "start", "stop")):
                    raise ValueError(f"{location}: start/stop intervals require timed media")
                media = Path(row["media_path"])
                if media.is_absolute() or not row["media_path"]:
                    raise ValueError(f"{location}: media_path must be relative to the manifest")
                path = (manifest.parent / media).resolve()
                if not path.is_file():
                    raise ValueError(f"{location}: media file does not exist: {media}")
                entries.append(Stimulus(stimulus_id, reader.line_num, path))
                seen.add(stimulus_id)
        except csv.Error as exc:
            raise ValueError(f"row {reader.line_num}: invalid CSV: {exc}") from exc
    if not entries:
        raise ValueError("Manifest contains no stimuli")
    return entries


def load_prepared_stimuli(manifest):
    manifest = Path(manifest).resolve()
    bundle = read_json(manifest)
    resize_mode = bundle.get("resize_mode")
    records = bundle.get("stimuli")
    if (bundle.get("format") != PREPARED_FORMAT or resize_mode not in RESIZE_MODES
            or bundle.get("protocol") != image_protocol(resize_mode)
            or not isinstance(records, list) or not records):
        raise ValueError("Invalid prepared stimulus manifest")
    stimuli, source_hashes = [], {}
    for row, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not isinstance(record.get("preparation"), dict):
            raise ValueError(f"Invalid prepared stimulus at record {row}")
        stimulus_id, filename, source_hash = (record.get(key) for key in
                                                ("stimulus_id", "file", "source_sha256"))
        preparation = record["preparation"]
        video_hash = preparation.get("prepared_video_sha256")
        if not all(isinstance(value, str) for value in (stimulus_id, filename, source_hash, video_hash)):
            raise ValueError(f"Invalid prepared stimulus at record {row}")
        filename = Path(filename)
        path = (manifest.parent / filename).resolve()
        if (not stimulus_id or stimulus_id.strip() != stimulus_id
                or any(ord(char) < 32 for char in stimulus_id) or stimulus_id in source_hashes
                or filename.is_absolute() or filename.suffix != ".mp4"
                or not path.is_relative_to(manifest.parent) or not path.is_file()
                or not re.fullmatch(r"[0-9a-f]{64}", source_hash)
                or not re.fullmatch(r"[0-9a-f]{64}", video_hash)):
            raise ValueError(f"Invalid prepared stimulus at record {row}")
        stimuli.append(Stimulus(stimulus_id, row, path, preparation))
        source_hashes[stimulus_id] = source_hash
    manifest_hash = text_hash(json.dumps(bundle, sort_keys=True).encode("utf-8")).hexdigest()
    return stimuli, source_hashes, resize_mode, manifest_hash


def response_name(stimulus_id):
    return text_hash(stimulus_id.encode("utf-8")).hexdigest() + ".npz"


def validate_signal(values, times):
    if (values.shape != (3, 20484) or values.dtype.newbyteorder("=") != np.dtype("float32")
            or not np.isfinite(values).all()):
        raise ValueError("Expected a finite float32 response with shape (3, 20484)")
    if not np.array_equal(times, SAMPLE_TIMES):
        raise ValueError("Unexpected response timestamps. The image protocol requires 0, 1, 2 seconds.")


def read_response(directory, record):
    stimulus_id = record["stimulus_id"]
    filename = response_name(stimulus_id)
    path = directory / filename
    try:
        if record.get("file") != filename or sha256(path) != record.get("sha256"):
            raise ValueError("response path or SHA-256 mismatch")
        with np.load(path, allow_pickle=False) as archive:
            values, times = archive["signal"], archive["times_seconds"]
        validate_signal(values, times)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid saved response for {stimulus_id!r}: {exc}") from exc
    return values, times


def load_response_run(path):
    run = read_json(path)
    if run.get("format") != RESPONSE_FORMAT:
        raise ValueError(f"{path} is not a stimulus-brain response manifest")
    if run.get("surface") != SURFACE:
        raise ValueError("Incompatible response surface: expected average-subject fsaverage5 in L/R order with the full medial wall")
    identity = run.get("encoding")
    if (not isinstance(identity, dict)
            or identity.get("protocol") not in [image_protocol(mode) for mode in RESIZE_MODES]):
        raise ValueError("Unsupported encoding protocol or timing metadata")
    expected = run.get("expected_ids")
    rows = run.get("responses")
    if (not isinstance(expected, list) or not expected
            or any(not isinstance(item, str) or not item for item in expected)
            or len(set(expected)) != len(expected) or not isinstance(rows, dict)
            or set(rows) - set(expected)
            or any(not isinstance(row, dict) or row.get("stimulus_id") != key for key, row in rows.items())):
        raise ValueError(f"Invalid response records in {path}")
    return run


def stimulus_predictor(device, cpu_threads, hub_cache, features, mode, checksums):
    @cache
    def model():
        return TribeEncoder(device, cpu_threads, hub_cache, features)

    def predict(item):
        started = perf_counter()
        try:
            with ExitStack() as media:
                if item.preparation is None:
                    # Transient media paths keep upstream feature-cache keys independent.
                    temporary = media.enter_context(TemporaryDirectory(prefix="stimulus-brain-"))
                    video = Path(temporary) / "stimulus.mp4"
                    preparation = prepare_image(item.path, video, resize_mode=mode)
                    if sha256(item.path) != checksums[item.id]:
                        raise ValueError("source changed during preparation")
                else:
                    video = item.path
                    preparation = item.preparation
                    if sha256(video) != preparation["prepared_video_sha256"]:
                        raise ValueError("prepared video SHA-256 mismatch")
                values, times = model().predict(video)
            validate_signal(values, times)
        except Exception as exc:
            raise ValueError(f"{item.location()}: {exc}") from exc
        return values, times, preparation, started

    return predict


def initialize_prediction_worker(device, cpu_threads, hub_cache, features, mode, checksums):
    global worker_predictor
    worker_predictor = stimulus_predictor(device, cpu_threads, hub_cache,
                                         features / f"worker-{os.getpid()}", mode, checksums)


def predict_in_worker(item):
    return worker_predictor(item)


def parallel_predictions(items, workers, predictor_args):
    items = iter(items)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=initialize_prediction_worker, initargs=predictor_args) as pool:
        pending = {pool.submit(predict_in_worker, item): item for item in islice(items, workers)}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                item = pending.pop(future)
                result = future.result()
                next_item = next(items, None)
                if next_item is not None:
                    pending[pool.submit(predict_in_worker, next_item)] = next_item
                yield item, result


def simulate(manifest, *, encoder="tribev2", output_dir, device="cpu", cpu_threads=2,
             hub_cache=None, feature_cache=None, resize_mode=None, prepared=False, workers=1):
    """Encode images or prepared clips, optionally with independent model workers."""
    if encoder != "tribev2":
        raise ValueError(f"Unknown encoder {encoder!r}. Use tribev2.")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    manifest = Path(manifest).resolve()
    if prepared:
        stimuli, checksums, mode, manifest_hash = load_prepared_stimuli(manifest)
        if resize_mode is not None and resize_mode != mode:
            raise ValueError("Resize mode differs from the prepared stimulus manifest")
    else:
        stimuli = load_stimuli(manifest)
        checksums = {item.id: sha256(item.path) for item in stimuli}
        mode = "pad" if resize_mode is None else resize_mode
    identity = encoder_identity(device, cpu_threads, resize_mode=mode)
    if prepared:
        identity["prepared_manifest_sha256"] = manifest_hash
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST_NAME
    with FileLock(str(directory / ".run.lock")), ExitStack() as cleanup:
        if (directory / "decoding.json").exists():
            raise ValueError("Use a response output directory separate from the decoding run")
        if path.exists():
            run = load_response_run(path)
            if run["encoding"] != identity or run.get("source_hashes") != checksums:
                raise ValueError("Source or encoder identity differs from the saved run. Choose a new response directory.")
        else:
            run = {
                "format": RESPONSE_FORMAT, "surface": SURFACE, "encoding": identity,
                "source_hashes": checksums, "responses": {},
            }
        run["expected_ids"] = list(checksums)
        run["status"] = "running"
        write_json(path, run)
        records = run["responses"]
        pending = []
        for item in stimuli:
            if item.id in records:
                try:
                    read_response(directory, records[item.id])
                    continue
                except ValueError:
                    del records[item.id]
                    write_json(path, run)
            pending.append(item)
        if not pending:
            run["status"] = "complete"
            write_json(path, run)
            return path
        features = (Path(feature_cache).resolve() if feature_cache else
                    Path(cleanup.enter_context(TemporaryDirectory(prefix="stimulus-brain-features-"))))
        predictor_args = (identity["device"], cpu_threads, hub_cache, features, mode, checksums)
        worker_count = min(workers, len(pending))
        if worker_count > 1:
            predictions = cleanup.enter_context(closing(parallel_predictions(pending, worker_count, predictor_args)))
        else:
            predict = stimulus_predictor(*predictor_args)
            predictions = ((item, predict(item)) for item in pending)
        for item, (values, times, preparation, started) in predictions:
            filename = response_name(item.id)
            try:
                with atomic_output(directory / filename, "wb") as handle:
                    np.savez_compressed(handle, signal=values, times_seconds=times)
                records[item.id] = {
                    "stimulus_id": item.id, "file": filename,
                    "sha256": sha256(directory / filename), "preparation": preparation,
                    "elapsed_seconds": perf_counter() - started,
                }
                write_json(path, run)
            except Exception as exc:
                raise ValueError(f"{item.location()}: {exc}") from exc
        run["status"] = "complete"
        write_json(path, run)
    return path
