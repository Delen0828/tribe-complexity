"""Run a balanced Fit stimulus experiment on panel grouping and edge texture."""
import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "run/tribe/cache/vss-study/direct-fit"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / ".matplotlib"))

from extract_vjepa2 import first_frame
from run_experiment import ANNOTATIONS, FOLDS, SEED, assign_folds
from stimulus_brain import simulate
from stimulus_brain._encoder import image_protocol, prepare_image
from stimulus_brain._io import atomic_output, read_json, sha256, write_json
from stimulus_brain._responses import PREPARED_FORMAT, load_prepared_stimuli, load_response_run
from web.edge_density import canny_density
from web.ivc import CANVAS_SIZE
from web.massvis import SELECTION_PATH, fit_manifest, fit_predictions, massvis_outputs, read_still_rgb

CHART_PAIRS = [("bar", "line"), ("bar", "map"), ("line", "diagram"), ("map", "diagram"), ("bar", "point")]
FRAME_COLORS = [(30, 126, 185), (190, 74, 35)]
FRAME_POSITIONS = [(16, 16), (136, 16), (16, 136), (136, 136)]
FRAME_SIZE = 104
FRAME_WIDTH = 4
CONDITIONS = list(product(("sparse", "dense"), ("aligned", "mixed"), (0, 1)))


def fit_sources():
    output = massvis_outputs(ROOT)
    response_path = fit_manifest(ROOT)
    if output is None or response_path is None:
        raise FileNotFoundError("Set up the MASSVIS selection and Fit responses as described in README.md.")
    population = sorted(read_json(output / SELECTION_PATH)["rows"], key=lambda row: row["index"])
    archived = ROOT / "run/tribe/prepared/massvis_fit/prepared.json"
    prepared, source_hashes, mode, manifest_hash = load_prepared_stimuli(archived)
    run = load_response_run(response_path)
    if (mode != "fit" or run["encoding"]["prepared_manifest_sha256"] != manifest_hash
            or run["source_hashes"] != source_hashes):
        raise ValueError("The prepared Fit stimuli and archived TRIBE responses must describe the same images.")
    inputs = {
        f"{row['index']}.png": (image, row["sha256"])
        for row, _, _, image in fit_predictions(ROOT, output, population, run, response_path.parent)
    }
    clips = {f"{clip.id}.png": clip for clip in prepared}
    sources = pd.DataFrame(population).drop_duplicates("sha256").set_index("index")
    sources.index = sources.index.map(lambda index: f"{index}.png")
    labels = pd.read_csv(ANNOTATIONS / "source/annotations.csv").set_index("image_id")
    sources["filename"] = labels.loc[sources.index, "filename"]
    clip_hashes = [clips[image_id].preparation["prepared_video_sha256"] for image_id in sources.index]
    if not sources["filename"].is_unique or len(set(clip_hashes)) != len(sources):
        raise ValueError("Expected distinct Fit stimulus identities after source deduplication.")
    sources["fold"] = assign_folds(sources.index.to_series())
    return sources.join(labels.drop(columns=["filename"])), inputs, clips


def select_quartets(sources):
    eligible = sources.query("single_panel == 1 and chart_count == 1 and chart_types_count == 1")
    rng = np.random.default_rng(SEED)
    chosen = set()
    for fold in range(1, FOLDS + 1):
        candidates = eligible[eligible["fold"] == fold]
        for trial, (left, right) in enumerate(CHART_PAIRS, 1):
            tiles = []
            for index, chart_type in enumerate((left, right)):
                available = candidates.index[(candidates[chart_type] == 1) & ~candidates.index.isin(chosen)]
                selected = rng.choice(available.to_numpy(), size=2, replace=False)
                chosen.update(selected)
                tiles.extend((image_id, chart_type, index, rank) for rank, image_id in enumerate(selected))
            rng.shuffle(tiles)
            yield dict(quartet=f"f{fold}-q{trial}", fold=fold, tiles=tiles)


def load_tile(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Chart tile source hash mismatch: {path.name}")
    size = FRAME_SIZE - 2 * FRAME_WIDTH
    return read_still_rgb(path).resize((size, size), Image.Resampling.LANCZOS)


def make_variant(tiles, assignments, texture, grouping, palette):
    image = Image.new("RGB", (256, 256), "white")
    # The same gray pixels are arranged in broad or narrow bands. Four white gaps
    # isolate the textured margin from the panel frames.
    band = 28 if texture == "sparse" else 4
    gray = np.where(np.arange(224) // band % 2, 80, 240).astype(np.uint8)
    strip = Image.fromarray(np.tile(gray, (8, 1))).convert("RGB")
    for position in ((16, 4), (16, 244)):
        image.paste(strip, position)
    for position in ((4, 16), (244, 16)):
        image.paste(strip.transpose(Image.Transpose.ROTATE_90), position)
    for tile, (left, top), (_, _, kind, rank) in zip(tiles, FRAME_POSITIONS, assignments):
        color_index = kind if grouping == "aligned" else rank
        color = FRAME_COLORS[color_index ^ palette]
        image.paste(color, (left, top, left + FRAME_SIZE, top + FRAME_SIZE))
        image.paste(tile, (left + FRAME_WIDTH, top + FRAME_WIDTH))
    return image


def prepare_variant(row, directory):
    path = directory / "images" / f"{row['stimulus_id']}.png"
    video = directory / "videos" / f"{row['stimulus_id']}.mp4"
    preparation = prepare_image(path, video, resize_mode="fit")
    return dict(stimulus_id=row["stimulus_id"], file=str(video.relative_to(directory)),
                source_sha256=sha256(path), preparation=preparation)


def verify_variants(variants, directory, clips):
    """Verify the manipulated edge density and collateral gray changes after H.264."""
    records = []
    for variant in variants:
        clip = clips[variant["stimulus_id"]]
        video = directory / clip["file"]
        decoded = first_frame((variant["stimulus_id"], video, clip["preparation"]["prepared_video_sha256"]))
        left, top, right, bottom = clip["preparation"]["encoder_crop_box"]
        gray = Image.fromarray(decoded[top:bottom, left:right]).convert("L")
        fit_gray = gray.resize(CANVAS_SIZE, Image.Resampling.LANCZOS)
        records.append({**variant, "edge_256": canny_density(gray), "edge_375": canny_density(fit_gray),
                        "gray_mean_256": float(np.asarray(gray).mean()),
                        "gray_sd_256": float(np.asarray(gray).std())})
    checked = pd.DataFrame(records)
    for column in ("edge_256", "edge_375"):
        table = checked.pivot(index=["quartet", "palette"], columns=["grouping", "texture"], values=column)
        for group in ("aligned", "mixed"):
            if (table[group]["dense"] - table[group]["sparse"]).min() < 0.01:
                raise ValueError(f"Texture must increase {column} by at least 1 percentage point.")
        for texture in ("sparse", "dense"):
            if (table["aligned"][texture] - table["mixed"][texture]).abs().max() > 0.003:
                raise ValueError(f"Grouping changed {column} by more than 0.3 percentage points.")
    return checked


def write_table(frame, path):
    with atomic_output(path) as handle:
        frame.to_csv(handle, index=False)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "images").mkdir(exist_ok=True)
    (directory / "videos").mkdir(exist_ok=True)
    sources, inputs, archive = fit_sources()
    quartets = list(select_quartets(sources))
    rows, variants = [], []
    for quartet in quartets:
        assignments = quartet["tiles"]
        tile_ids = [source for source, *_ in assignments]
        tiles = [load_tile(*inputs[source]) for source in tile_ids]
        rows.extend(dict(quartet=quartet["quartet"], fold=quartet["fold"], position=position,
                         image_id=source, chart_type=chart_type, source_sha256=inputs[source][1])
                    for position, (source, chart_type, _, _) in enumerate(assignments))
        color_histogram = None
        for texture, grouping, palette in CONDITIONS:
            stimulus_id = f"{quartet['quartet']}-{texture}-{grouping}-p{palette}"
            image = make_variant(tiles, assignments, texture, grouping, palette)
            rgb = np.asarray(image, dtype=np.uint32)
            colors = np.sort((rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]).ravel())
            if color_histogram is None:
                color_histogram = colors
            elif not np.array_equal(color_histogram, colors):
                raise ValueError(f"Color histogram changed in {stimulus_id}.")
            image.save(directory / "images" / f"{stimulus_id}.png")
            variants.append(dict(stimulus_id=stimulus_id, quartet=quartet["quartet"], fold=quartet["fold"],
                                 texture=texture, grouping=grouping, palette=palette))

    with ThreadPoolExecutor(max_workers=8) as pool:
        prepared = list(pool.map(lambda row: prepare_variant(row, directory), variants))
    checked = verify_variants(variants, directory, {row["stimulus_id"]: row for row in prepared})
    calibrations = []
    for fold in sorted({row["fold"] for row in rows}):
        source = next(row["image_id"] for row in rows if row["fold"] == fold)
        clip = archive[source]
        stimulus_id = f"calibration-f{fold}"
        file = f"videos/{stimulus_id}.mp4"
        shutil.copyfile(clip.path, directory / file)
        prepared.append(dict(stimulus_id=stimulus_id, file=file, source_sha256=inputs[source][1],
                             preparation=clip.preparation))
        calibrations.append(dict(stimulus_id=stimulus_id, fold=fold, image_id=source))
    write_table(pd.DataFrame(rows), directory / "quartets.csv")
    write_table(checked, directory / "variants.csv")
    write_table(pd.DataFrame(calibrations), directory / "calibrations.csv")
    manifest = directory / "prepared.json"
    write_json(manifest, dict(format=PREPARED_FORMAT, resize_mode="fit", protocol=image_protocol("fit"),
                              stimuli=prepared))
    print(f"Verified {len(checked)} variants from {len(quartets)} held-out chart quartets.", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Generate and verify the images without inference.")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with FileLock(str(CACHE / ".intervention.lock")):
        manifest = prepare(CACHE)
        if not args.prepare_only:
            simulate(manifest, prepared=True, output_dir=CACHE / "responses", device="cuda", cpu_threads=2,
                     hub_cache=ROOT / "run/tribe/cache/huggingface/hub")


if __name__ == "__main__":
    main()
