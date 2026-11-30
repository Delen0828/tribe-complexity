"""Dataset ingestion and portable response bundles."""
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from hashlib import sha256 as text_hash
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np

from ._encoder import PROTOCOL, TribeEncoder, encoder_identity, prepare_image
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


@dataclass(frozen=True)
class Stimulus:
    id: str
    row: int
    path: Path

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
    if not isinstance(identity, dict) or identity.get("protocol") != PROTOCOL:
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


def simulate(manifest, *, encoder="tribev2", output_dir, device="cpu", cpu_threads=2,
             hub_cache=None, feature_cache=None):
    """Encode the manifest's still images and return the path to responses.json."""
    if encoder != "tribev2":
        raise ValueError(f"Unknown encoder {encoder!r}. Use tribev2.")
    manifest = Path(manifest).resolve()
    stimuli = load_stimuli(manifest)
    checksums = {item.id: sha256(item.path) for item in stimuli}
    identity = encoder_identity(device, cpu_threads)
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
        model = None
        for item in stimuli:
            if item.id in records:
                try:
                    read_response(directory, records[item.id])
                    continue
                except ValueError:
                    del records[item.id]
                    write_json(path, run)
            started = perf_counter()
            filename = response_name(item.id)
            try:
                # Unique transient media paths also keep upstream feature-cache keys independent.
                with TemporaryDirectory(prefix="stimulus-brain-") as temporary:
                    video = Path(temporary) / "stimulus.mp4"
                    prepared = prepare_image(item.path, video)
                    if sha256(item.path) != checksums[item.id]:
                        raise ValueError("source changed during preparation")
                    if model is None:
                        features = (Path(feature_cache).resolve() if feature_cache
                                    else Path(cleanup.enter_context(TemporaryDirectory(prefix="stimulus-brain-features-"))))
                        model = TribeEncoder(identity["device"], cpu_threads, hub_cache, features)
                    values, times = model.predict(video)
                validate_signal(values, times)
                with atomic_output(directory / filename, "wb") as handle:
                    np.savez_compressed(handle, signal=values, times_seconds=times)
                records[item.id] = {
                    "stimulus_id": item.id, "file": filename,
                    "sha256": sha256(directory / filename), "preparation": prepared,
                    "elapsed_seconds": perf_counter() - started,
                }
                write_json(path, run)
            except Exception as exc:
                raise ValueError(f"{item.location()}: {exc}") from exc
        run["status"] = "complete"
        write_json(path, run)
    return path
