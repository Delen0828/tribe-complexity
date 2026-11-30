"""Gradec GC-LDA scoring on a declared window of the saved cortical signal."""
import csv
import gzip
from importlib.metadata import version
import os
from pathlib import Path
import pickle
import tarfile
from time import perf_counter

from filelock import FileLock
import numpy as np

from ._io import atomic_output, checked_asset, read_json, sha256, write_json
from ._responses import MANIFEST_NAME, SURFACE, load_response_run, read_response

GRADEC_REVISION = "208330f32638ae07b5a20e7ae0c75c0bac2bccca"
ASSETS = {
    "model": {
        "name": "gclda_neurosynth_model.pkl.gz",
        "url": "https://osf.io/download/bg8ef/",
        "digest": "dfb8a7787f51c34cb32e1a94179220c159ad55b354ad35e0c62b27c054a80877",
    },
    "surface_maps": {
        "name": "source-neurosynth_desc-gclda200_space-fsaverage_density-10k_metamaps.npz",
        "url": "https://osf.io/download/w2xj3/",
        "digest": "e2a58fbff89ae7aedb2c0dff252d787900add989e66796d410f5208eee15204a",
    },
    "atlas": {
        "name": "fsaverage10k.tar.gz",
        "url": "https://files.osf.io/v1/resources/4mw3a/providers/osfstorage/60b684ab9096b7021b63cf6b",
        "digest": "b35676be4ee5df8d06069aa33e8a08e776a06bf9d6610fa2849386a48efeaefd",
    },
}
DECODER = {
    "name": "gclda-terms",
    "revision": "gradec-neurosynth-gclda200-fsaverage10k-v1",
    "gradec_reference_commit": GRADEC_REVISION,
    "assets": ASSETS,
    "accepted_surface": SURFACE,
    "sample_hz": 1.0,
    "interval_seconds": [0.0, 1.0],
    "interval_end_exclusive": True,
    "time_aggregation": "mean",
    "normalization": "remove medial wall, then retain positive spatial z-scores (population SD)",
    "output_kind": "term",
    "score_type": "gclda_word_weight",
}
DECODING_FORMAT = "stimulus-brain/decoding-v1"
FIELDS = (
    "stimulus_id", "decoder_revision", "interval_start_seconds", "interval_stop_seconds",
    "output_kind", "term", "rank", "score", "score_type",
)


def decoder_assets(directory=None):
    if directory is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        directory = cache_root / "stimulus-brain" / "decoder"
    return {key: checked_asset(Path(directory), **asset) for key, asset in ASSETS.items()}


def load_mask(atlas):
    from hashlib import sha256 as hash_bytes

    import nibabel as nib

    expected = {
        "L": "0435fe1c089adbc9dcd35f910b71cd336f65ee10209771eb60b8112d50d8bd59",
        "R": "ae660ca428cd17f204267d87a4be2c1801ae43940e9f474d79f648977b256752",
    }
    masks = []
    with tarfile.open(atlas, "r:gz") as archive:
        for hemisphere, digest in expected.items():
            name = f"tpl-fsaverage_den-10k_hemi-{hemisphere}_desc-nomedialwall_dparc.label.gii"
            with archive.extractfile(f"atlases/fsaverage/{name}") as handle:
                labels = nib.gifti.GiftiImage.from_bytes(handle.read()).agg_data()
            mask = np.asarray(labels) != 0
            if mask.shape != (10242,) or hash_bytes(mask.tobytes()).hexdigest() != digest:
                raise ValueError(f"Incompatible Gradec medial-wall mask for hemisphere {hemisphere}")
            masks.append(mask)
    return np.concatenate(masks)


def cortical_map(values, times, mask):
    start, stop = DECODER["interval_seconds"]
    selected = (times >= start) & (times < stop)
    if np.count_nonzero(selected) != 1 or times[selected][0] != start:
        raise ValueError("GC-LDA requires the 1 Hz sample in [0, 1) stimulus-relative seconds")
    signal = values[selected].mean(axis=0, dtype=np.float64)[mask]
    centered = signal - signal.mean()
    scale = signal.std()
    if scale == 0:
        return np.zeros_like(signal)
    return np.maximum(centered / scale, 0)


class GCLDATerms:
    """The scorer receives only a cortical array and its stimulus-relative times."""

    def __init__(self, paths):
        self.mask = load_mask(paths["atlas"])
        with np.load(paths["surface_maps"], allow_pickle=False) as archive:
            self.maps = archive["arr"]
        # The published NiMARE pickle is only opened after verifying its release digest.
        with gzip.open(paths["model"], "rb") as handle:
            model = pickle.load(handle)
        self.vocabulary = np.asarray(model.vocabulary, dtype=str)
        self.word_given_topic = np.asarray(model.p_word_g_topic_, dtype=np.float64)
        if (self.maps.shape != (200, 18715) or self.mask.sum() != self.maps.shape[1]
                or not np.isfinite(self.maps).all()
                or self.vocabulary.ndim != 1 or len(set(self.vocabulary)) != len(self.vocabulary)
                or self.word_given_topic.shape != (len(self.vocabulary), self.maps.shape[0])
                or not np.isfinite(self.word_given_topic).all()):
            raise ValueError("The pinned Gradec model, topic maps and mask do not align")

    def scores(self, values, times):
        activation = cortical_map(values, times, self.mask)
        score = self.word_given_topic @ (self.maps @ activation)
        if not np.isfinite(score).all():
            raise ValueError("Decoder produced nonfinite scores")
        return score


def decode(responses, *, decoder="gclda-terms", output_dir, decoder_cache=None, top_k=None):
    """Decode a response manifest or directory and return the path to terms.csv."""
    if decoder != DECODER["name"]:
        raise ValueError(f"Decoder {decoder!r} is unavailable. The available decoder is gclda-terms.")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    source = Path(responses).resolve()
    if source.is_dir():
        source /= MANIFEST_NAME
    directory = Path(output_dir).resolve()
    if directory == source.parent:
        raise ValueError("Use a decoding output directory separate from the response run")

    if not source.is_file():
        raise ValueError(f"Cannot find response manifest {source}")
    # Portable bundles can be read from a read-only directory. Validate response
    # hashes against the snapshot as each array is read.
    manifest_hash = sha256(source)
    run = load_response_run(source)
    if sha256(source) != manifest_hash:
        raise ValueError("Response manifest changed while being read. Retry after simulation completes.")
    ids = run["expected_ids"]
    records = run["responses"]
    if run.get("status") != "complete" or set(records) != set(ids):
        raise ValueError("Response run is incomplete. Resume simulation before decoding.")
    identity = {
        "decoder": DECODER, "top_k": top_k,
        "responses": [{"stimulus_id": key, "sha256": records[key].get("sha256")} for key in ids],
    }

    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "terms.csv"
    manifest = directory / "decoding.json"
    with FileLock(str(directory / ".run.lock")):
        if (directory / MANIFEST_NAME).exists():
            raise ValueError("Use a decoding output directory separate from the response run")
        if manifest.exists():
            previous = read_json(manifest)
            if previous.get("format") != DECODING_FORMAT or previous.get("identity") != identity:
                raise ValueError("Response or decoder identity differs from the saved run. Choose a new decoding directory.")
            if (previous.get("status") == "complete" and result.is_file()
                    and previous.get("output_sha256") == sha256(result)
                    and previous.get("response_manifest_sha256") == manifest_hash):
                for key in ids:
                    read_response(source.parent, records[key])
                if sha256(source) != manifest_hash:
                    raise ValueError("Response manifest changed during validation. Retry after simulation completes.")
                return result
        elif result.exists():
            raise ValueError("terms.csv already exists without a decoding manifest. Choose a new decoding directory.")

        receipt = {
            "format": DECODING_FORMAT, "identity": identity, "output": result.name,
            "response_manifest_sha256": manifest_hash,
        }
        write_json(manifest, receipt | {"status": "running"})
        started = perf_counter()
        try:
            import nibabel
            import nimare  # noqa: F401  (the published checkpoint uses NiMARE classes)
        except ImportError as exc:
            raise ValueError("Install stimulus-brain[decode] to use gclda-terms.") from exc
        scorer = None
        count = 0
        start, stop = DECODER["interval_seconds"]
        with atomic_output(result) as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(FIELDS)
            for key in ids:
                signal, times = read_response(source.parent, records[key])
                if scorer is None:
                    scorer = GCLDATerms(decoder_assets(decoder_cache))
                scores = scorer.scores(signal, times)
                order = np.lexsort((scorer.vocabulary, -scores))[:top_k]
                writer.writerows(
                    (key, DECODER["revision"], start, stop, DECODER["output_kind"],
                     scorer.vocabulary[index], rank, float(scores[index]), DECODER["score_type"])
                    for rank, index in enumerate(order, start=1)
                )
                count += len(order)
            if sha256(source) != manifest_hash:
                raise ValueError("Response manifest changed during decoding. Retry after simulation completes.")
        write_json(manifest, receipt | {
            "status": "complete", "output_sha256": sha256(result),
            "rows": count, "elapsed_seconds": perf_counter() - started,
            "runtime": {"numpy": np.__version__, "nibabel": nibabel.__version__, "nimare": version("nimare")},
        })
    return result
