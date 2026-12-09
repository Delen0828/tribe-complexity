"""Verified Fit stimuli, ratings, feature matrices, and grouped CV inputs."""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "scripts")]

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold

from compare_sources import ANNOTATIONS, CATEGORIES, COUNTS, FLAGS, IVC_OUTPUT
from extract_vjepa2 import FIT_OUTPUT, fit_archive, fit_clips
from prepare_frequency_ablation import BANDS, PIPELINE, data_dir
from stimulus_brain._io import read_json, sha256
from stimulus_brain._responses import read_response, validate_signal
from web.massvis import SELECTION_PATH, massvis_outputs

CACHE = FIT_OUTPUT / "ridge-interpretability"
SEED = 42
FIT_IMAGES = data_dir("fit")
RATING = "mean_human_complexity_rating"
IDENTITIES = IVC_OUTPUT / "folds.csv"
METADATA = [*COUNTS, *FLAGS, *(f"source_{code}" for code in CATEGORIES)]


def fit_inputs():
    clips, response_path, run = fit_archive()
    ordered = list(fit_clips())
    ids = np.array([index for index, _, _ in ordered])
    provenance = read_json(FIT_OUTPUT / "vjepa2_provenance.json")
    clip_digest = hashlib.sha256("".join(f"{i}:{digest}\n" for i, _, digest in ordered).encode()).hexdigest()
    embedding_path = FIT_OUTPUT / "vjepa2_embeddings.npz"
    if (provenance["resize_mode"] != "fit" or provenance["fit_clip_manifest_sha256"] != clip_digest
            or provenance["embedding_sha256"] != sha256(embedding_path)):
        raise ValueError("V-JEPA 2 Fit embeddings and archived clips failed provenance validation")
    with np.load(embedding_path, allow_pickle=False) as saved:
        if not np.array_equal(ids, saved["index"]):
            raise ValueError("Fit embedding ID mismatch")
        clean = saved["embeddings"]
    if clean.shape != (len(ids), provenance["dimensions"]) or not np.isfinite(clean).all():
        raise ValueError("Invalid V-JEPA 2 Fit embedding matrix")

    def receipt(index):
        record = read_json(FIT_IMAGES / "receipts" / f"{index}.json")
        key = str(index)
        if (record["resize_mode"] != "fit" or record["pipeline"] != PIPELINE
                or record["original_video_sha256"] != clips[key].preparation["prepared_video_sha256"]
                or record["source_sha256"] != run["source_hashes"][key]
                or record["chart_box"] != [0, 0, 256, 256]):
            raise ValueError(f"Fit image and clip receipts disagree at {index}")
        return record

    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(receipt, ids))
    return ids, clean, receipts, response_path, run


def read_image(receipt, condition):
    record = receipt[condition]
    path = FIT_IMAGES / record["image"]
    if sha256(path) != record["image_sha256"]:
        raise ValueError(f"Image checksum mismatch for {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (256, 256):
            raise ValueError(f"Unexpected Fit geometry for {path}")
        return np.array(image)


def cohort(ids, receipts):
    paths = [ANNOTATIONS / "source/annotations.csv", ANNOTATIONS / "source/ratings.csv",
             ANNOTATIONS / "output/ivc_fit.csv", IDENTITIES]
    image_ids = pd.Index([f"{index}.png" for index in ids], name="image_id")
    annotations = pd.read_csv(paths[0]).set_index("image_id").loc[image_ids]
    responses = pd.read_csv(paths[1])
    rating = responses.groupby("image_id")["response"].agg(["mean", "size"]).loc[image_ids]
    if not (responses["response"].between(0, 100).all() and rating["size"].eq(10).all()):
        raise ValueError("Expected ten published ratings per chart on the 0–100 scale")
    np.testing.assert_allclose(annotations[RATING], rating["mean"], atol=1e-9, rtol=0)
    design = annotations[COUNTS + FLAGS].copy()
    if not (annotations["category"].isin(CATEGORIES).all()
            and annotations[FLAGS].isin([0, 1]).all().all()
            and np.isfinite(design).all().all() and (design >= 0).all().all()):
        raise ValueError("Invalid published annotation features")
    for code in CATEGORIES:
        design[f"source_{code}"] = annotations["category"] == code
    legacy = pd.read_csv(IDENTITIES).set_index("image_id").loc[image_ids, "stimulus_identity"]
    ivc = pd.read_csv(paths[2]).set_index("index").loc[ids]
    if not np.array_equal(ivc["source_sha256"], [r["source_sha256"] for r in receipts]):
        # One original source is unavailable. Its verified recovery is used by
        # both encoders and by the independently computed repository IVC table.
        mismatch = ids[ivc["source_sha256"] != [r["source_sha256"] for r in receipts]]
        if mismatch.tolist() != [4259]:
            raise ValueError(f"Unexpected Fit IVC source mismatch at {mismatch}")
    low_level = np.column_stack((ivc["ivc_score"], [r["original"]["edge_density"] for r in receipts]))
    if not np.isfinite(low_level).all():
        raise ValueError("Non-finite Fit IVC or Canny density")

    # Keep established alias/render identities and additionally link identical
    # Fit inputs and recovered source bytes. Retain one row per exact source
    # hash upstream, as in extract_vjepa2.fit_clips.
    parents = {index: index for index in ids}
    first = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, identity, receipt in zip(ids, legacy, receipts, strict=True):
        for key in (("identity", identity), ("source", receipt["source_sha256"]),
                    ("render", receipt["original"]["image_sha256"])):
            a, b = sorted((root(index), root(first.setdefault(key, index))))
            parents[b] = a
    frame = pd.DataFrame(dict(index=ids, image_id=image_ids, observed=rating["mean"].to_numpy(),
                              category=annotations["category"].to_numpy(),
                              identity=[root(index) for index in ids]))
    groups = frame["identity"].to_numpy()
    for fold, (train, test) in enumerate(splits(np.arange(len(ids)), groups, 5), 1):
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("Stimulus identity crossed outer folds")
        frame.loc[test, "fold"] = fold
    frame["fold"] = frame["fold"].astype(int)
    return frame, design.to_numpy(dtype=np.float64), low_level, paths


def splits(indices, groups, n_splits):
    cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return [(indices[fit], indices[test]) for fit, test in cv.split(indices, groups=groups[indices])]


def tribe_inputs(ids, receipts, response_path, run):
    provenance = read_json(FIT_IMAGES / "inference_provenance.json")
    if provenance["resize_mode"] != "fit" or provenance["pipeline"] != PIPELINE:
        raise ValueError("Incompatible TRIBE perturbation archive")

    def load(item):
        index, receipt = item
        clean, _ = read_response(response_path.parent, run["responses"][str(index)])
        with np.load(FIT_IMAGES / "responses" / f"{index}.npz", allow_pickle=False) as saved:
            if (saved["resize_mode"].item() != "fit" or saved["run_id"].item() != provenance["run_id"]
                    or not np.array_equal(saved["input_sha256"], [receipt[c]["image_sha256"] for c in BANDS])):
                raise ValueError(f"TRIBE perturbation receipt mismatch at {index}")
            rows = [clean[0]]
            for condition in BANDS:
                validate_signal(saved[condition], saved["times"])
                rows.append(saved[condition][0])
        return rows

    matrices = {key: np.empty((len(ids), 20484), dtype=np.float32) for key in ("original", *BANDS)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, values in enumerate(pool.map(load, zip(ids, receipts, strict=True))):
            for matrix, value in zip(matrices.values(), values, strict=True):
                matrix[i] = value
    return matrices


def image_manifest(ids, receipts):
    data = "".join(f"{index}:{':'.join(r[c]['image_sha256'] for c in ('original', *BANDS))}\n"
                   for index, r in zip(ids, receipts, strict=True))
    return hashlib.sha256(data.encode()).hexdigest()


def selection_path():
    return massvis_outputs(ROOT) / SELECTION_PATH
