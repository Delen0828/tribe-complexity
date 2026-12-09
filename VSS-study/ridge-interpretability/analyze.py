"""Run the Fit-only MASSVIS benchmark and interpretation on common grouped folds."""
import argparse
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from skimage.feature import canny

from inputs import (BANDS, CACHE, HERE, METADATA, ROOT, SEED, cohort, fit_inputs, image_manifest,
                    read_image, selection_path, tribe_inputs)
from regions import explain_fold, regions, summarize_regions
from ridge import ALPHAS, apply_decoder, decode
from stimulus_brain._io import atomic_output, read_json, sha256
from web.interpret_ridge import save_npz

OUTPUT = HERE / "results"
PERMUTATIONS = 199
BOOTSTRAPS = 2000
DISPLAY = {
    "mean": "Training mean",
    "source": "Source category",
    "image_stats": "Fit IVC + Canny",
    "metadata": "Human metadata",
    "vjepa2": "V-JEPA 2",
    "tribe": "TRIBE v2",
    "visual_cues": "Source + Fit IVC + Canny",
    "metadata_and_cues": "Metadata + Fit IVC + Canny",
    "cues_vjepa2": "Source + Fit IVC + Canny + V-JEPA 2",
    "cues_tribe": "Source + Fit IVC + Canny + TRIBE",
    "combined": "V-JEPA 2 + TRIBE",
    "patch_projection": "V-JEPA 2 patch projection",
    "block_10": "V-JEPA 2 block 10",
    "block_20": "V-JEPA 2 block 20",
    "block_30": "V-JEPA 2 block 30",
    "random_encoder": "Random V-JEPA 2",
    "shuffled_blocks": "V-JEPA 2 refit on shuffled tiles",
}
MAIN = ("mean", "source", "image_stats", "metadata", "vjepa2", "tribe")
PRIMARY = ("metadata", "vjepa2", "tribe")
CHECKED = ("vjepa2", "tribe")


def label_nulls(frame):
    """Exchange complete stimulus groups of the same size and source profile."""
    y = frame["observed"].to_numpy()
    rng = np.random.default_rng(SEED)
    mappings = []
    for control_source in (False, True):
        strata = defaultdict(list)
        for _, group in frame.groupby("identity", sort=False):
            key = tuple(group["category"]) if control_source else (len(group),)
            strata[key].append(group.index.to_numpy())
        permutations = np.broadcast_to(y[:, None], (len(y), PERMUTATIONS)).copy()
        for members in strata.values():
            positions = np.vstack(members)
            for draw in range(PERMUTATIONS):
                permutations[positions, draw] = y[positions[rng.permutation(len(positions))]]
        mappings.append(permutations)
    return np.column_stack([y, *mappings])


def controls(ids, receipts):
    path = CACHE / "vjepa2_controls.npz"
    provenance = read_json(CACHE / "vjepa2_controls.json")
    if (provenance["preprocess"] != "fit" or provenance["archive_sha256"] != sha256(path)
            or provenance["image_manifest"] != image_manifest(ids, receipts)):
        raise ValueError("V-JEPA 2 control archive failed provenance validation")
    with np.load(path, allow_pickle=False) as data:
        result = dict(data)
    if not np.array_equal(result.pop("index"), ids):
        raise ValueError("V-JEPA 2 control archive indexed to other stimuli")
    if not all(np.isfinite(feature).all() for feature in result.values()):
        raise ValueError("V-JEPA 2 control archive has non-finite values")
    return result, provenance


def metrics(y, pred):
    error = pred - y
    return dict(mae=np.abs(error).mean(), rmse=np.sqrt(np.square(error).mean()),
                r2=1 - np.square(error).sum() / np.square(y - y.mean()).sum(),
                pearson_r=pearsonr(y, pred).statistic, spearman_r=spearmanr(y, pred).statistic)


def bootstrap(groups):
    _, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = np.vstack([np.bincount(rng.integers(inverse.max() + 1, size=inverse.max() + 1),
                                   minlength=inverse.max() + 1) for _ in range(BOOTSTRAPS)])
    weights = draws[:, inverse].astype(np.float64)
    return weights / weights.sum(axis=1, keepdims=True)


def interval(weights, delta):
    return np.quantile(weights @ delta, [0.025, 0.975])


def summarize_models(frame, preds, y_null, null_pred, weights, output):
    y = frame["observed"].to_numpy()
    stats = pd.DataFrame([dict(model=name, **metrics(y, preds[name])) for name in DISPLAY])
    stats.to_csv(output / "benchmark.csv", index=False)

    by_source = [dict(category=category, model=name, n=len(group),
                      **metrics(y[group.index], preds[name][group.index]))
                 for category, group in frame.groupby("category") for name in MAIN]
    pd.DataFrame(by_source).to_csv(output / "by_source.csv", index=False)

    pairs = list(combinations(PRIMARY, 2)) + [
        ("visual_cues", "cues_vjepa2"), ("visual_cues", "cues_tribe"),
        ("vjepa2", "combined"), ("tribe", "combined")]
    comparisons = []
    for first, second in pairs:
        delta = np.abs(preds[first] - y) - np.abs(preds[second] - y)
        lo, hi = interval(weights, delta)
        comparisons.append(dict(first=first, second=second, mae_first_minus_second=delta.mean(),
                                ci_lower=lo, ci_upper=hi))
    pd.DataFrame(comparisons).to_csv(output / "paired_mae.csv", index=False)

    total = np.square(y_null - y_null.mean(axis=0)).sum(axis=0)
    rows, draws = [], {}
    for method, predictions in null_pred.items():
        r2 = 1 - np.square(predictions - y_null).sum(axis=0) / total
        np.testing.assert_allclose(r2[0], stats.set_index("model").loc[method, "r2"])
        for name, scores in (("global", r2[1:PERMUTATIONS + 1]), ("within_source", r2[PERMUTATIONS + 1:])):
            key = f"{method}_{name}"
            draws[key] = scores
            rows.append(dict(model=method, null=name, observed_r2=r2[0], median_null_r2=np.median(scores),
                             null_r2_95=np.quantile(scores, .95), max_null_r2=scores.max(),
                             p=(1 + np.count_nonzero(scores >= r2[0])) / (len(scores) + 1)))
    pd.DataFrame(rows).to_csv(output / "label_nulls.csv", index=False)
    pd.DataFrame(draws).to_csv(output / "label_null_draws.csv", index=False)


def summarize_interventions(y, predictions, weights, output):
    rows = []
    for source in CHECKED:
        clean = predictions[source]
        conditions = ["high", "low"] if source == "tribe" else ["high", "low", "shuffled_blocks"]
        for condition in conditions:
            scores = predictions[f"{source}_{condition}"]
            shift = scores - clean
            delta = np.abs(scores - y) - np.abs(clean - y)
            shift_lo, shift_hi = interval(weights, shift)
            lo, hi = interval(weights, delta)
            rows.append(dict(model=source, condition=condition, **metrics(y, scores),
                             mean_shift=shift.mean(), shift_ci_lower=shift_lo, shift_ci_upper=shift_hi,
                             mean_abs_shift=np.abs(shift).mean(), delta_mae=delta.mean(),
                             delta_mae_ci_lower=lo, delta_mae_ci_upper=hi))
    pd.DataFrame(rows).to_csv(output / "image_interventions.csv", index=False)


def summarize_occlusions(frame, receipts, sample, shifts, output):
    sample_rows = frame.iloc[sample]
    rows = []
    for i, (row, changes) in enumerate(zip(sample_rows.itertuples(), shifts, strict=True)):
        pixels = read_image(receipts[sample[i]], "original") / 255
        edges = canny(pixels @ np.array([.299, .587, .114]), sigma=1, low_threshold=.10, high_threshold=.20)
        density = edges.reshape(4, 64, 4, 64).mean(axis=(1, 3)).ravel()
        for j, (effect, edge) in enumerate(zip(changes, density, strict=True)):
            rows.append(dict(index=row.index, fold=row.fold, cell=j, edge_density=edge,
                             prediction_shift=effect, abs_prediction_shift=abs(effect)))
    table = pd.DataFrame(rows)
    table.to_csv(output / "vjepa2_occlusions.csv", index=False)
    delta = []
    for _, group in table.groupby("index"):
        if group["edge_density"].nunique() > 1:
            order = group.sort_values("edge_density", kind="stable")["abs_prediction_shift"].to_numpy()
            delta.append(order[-4:].mean() - order[:4].mean())
    rng = np.random.default_rng(SEED)
    low, high = np.quantile(rng.choice(delta, (BOOTSTRAPS, len(delta))).mean(axis=1), [.025, .975])
    pd.DataFrame([dict(images=len(sample), nonconstant_edge_images=len(delta),
                       mean_abs_shift=table["abs_prediction_shift"].mean(),
                       edge_quartile_diff=np.mean(delta), ci_lower=low, ci_upper=high)]).to_csv(
                           output / "vjepa2_occlusion_summary.csv", index=False)


def run(device, output):
    ids, cached, receipts, response_path, run = fit_inputs()
    frame, metadata, cues, input_paths = cohort(ids, receipts)
    groups = frame["identity"].to_numpy()
    y = frame["observed"].to_numpy()
    print(f"Loading checked archives for {len(frame):,} images and {len(set(groups)):,} identities", flush=True)
    embeddings, control_provenance = controls(ids, receipts)
    tribe = tribe_inputs(ids, receipts, response_path, run)
    print("Fit responses and matched image controls validated", flush=True)
    definitions = regions()
    y_null = label_nulls(frame)
    target = torch.as_tensor(y_null, device=device)
    source = metadata[:, -4:]
    specs = {
        "source": [source], "image_stats": [cues], "metadata": [metadata],
        "tribe": [tribe["original"]], "vjepa2": [embeddings["original"]],
        "visual_cues": [source, cues], "metadata_and_cues": [metadata, cues],
        "cues_vjepa2": [source, cues, embeddings["original"]],
        "cues_tribe": [source, cues, tribe["original"]],
        "combined": [embeddings["original"], tribe["original"]],
        **{key: [embeddings[key]] for key in ("patch_projection", "block_10", "block_20", "block_30",
                                              "random_encoder", "shuffled_blocks")},
    }
    occlusion_ids = embeddings["occlusion_index"]
    sample = np.searchsorted(ids, occlusion_ids)
    np.testing.assert_array_equal(ids[sample], occlusion_ids)
    occlusions = np.stack([embeddings[f"cell_{j}"] for j in range(16)], axis=1)
    perturbations = {
        "tribe": {key: tribe[key] for key in BANDS},
        "vjepa2": {key: embeddings[key] for key in (*BANDS, "shuffled_blocks")},
    }
    predictions = {key: np.full(len(y), np.nan) for key in DISPLAY}
    predictions["vjepa2_cached"] = np.full(len(y), np.nan)
    for model, variants in perturbations.items():
        predictions.update({f"{model}_{key}": np.full(len(y), np.nan) for key in variants})
    null_pred = {key: np.full(y_null.shape, np.nan) for key in CHECKED}
    region_results, tuning, precision = [], [], []
    shifts = np.full(occlusions.shape[:2], np.nan)
    atlas_paths = definitions[-1]
    precision_archive = response_path.parents[2] / "ablation/massvis-frequency-post-preprocessing/fit/precision_validation.npz"
    with np.load(precision_archive, allow_pickle=False) as saved:
        mixed_checks = {key.split("/")[0]: saved[key][0] - saved[key.replace("mixed", "fp32")][0]
                        for key in saved.files if key.endswith("original/mixed")}
    new_archive_rmse = float(np.sqrt(np.mean((cached - embeddings["original"]) ** 2)))
    print(f"Previous versus regenerated clean V-JEPA 2 embedding RMSE {new_archive_rmse:.8f}", flush=True)
    for fold in range(1, 6):
        test = np.flatnonzero(frame["fold"].to_numpy() == fold)
        train = np.flatnonzero(frame["fold"].to_numpy() != fold)
        predictions["mean"][test] = y[train].mean()
        for name, blocks in specs.items():
            features = np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]
            matrix = torch.as_tensor(features, dtype=torch.float64, device=device)
            results = decode(matrix, target if name in CHECKED else target[:, :1], train, test,
                             groups, [b.shape[1] for b in blocks])
            pred, alpha, w, center, standardized = results
            predictions[name][test] = pred[:, 0]
            tuning.append(dict(model=name, fold=fold, alpha=alpha[0], train=len(train), test=len(test)))
            if name not in CHECKED:
                continue
            null_pred[name][test] = pred
            for condition, raw in perturbations[name].items():
                values = torch.as_tensor(raw[test], dtype=torch.float64, device=device)
                predictions[f"{name}_{condition}"][test] = apply_decoder(values, w, center, standardized)
            if name == "vjepa2":
                predictions["vjepa2_cached"][test] = apply_decoder(
                    torch.as_tensor(cached[test], device=device), w, center, standardized)
                in_fold = np.isin(sample, test)
                values = torch.as_tensor(occlusions[in_fold], device=device)
                shifts[in_fold] = (apply_decoder(values, w, center, standardized)
                                   - predictions[name][sample[in_fold], None])
            else:
                raw_w = (w / standardized.scale).cpu().numpy()
                for index in ids[test]:
                    if str(index) in mixed_checks:
                        precision.append(dict(index=index, fold=fold,
                                              mixed_minus_fp32_ridge=float(mixed_checks[str(index)] @ raw_w)))
                print(f"Fold {fold}/5 TRIBE ROI probes and ablations", flush=True)
                region_results.append(explain_fold(matrix, target[:, :1], train, test, groups, alpha[0],
                                                  pred[:, 0], w, center, standardized, definitions,
                                                  np.random.default_rng([SEED, fold])))
        print(f"Fold {fold}/5 complete", flush=True)
    if not all(np.isfinite(array).all() for array in [*predictions.values(), *null_pred.values(), shifts]):
        raise ValueError("Incomplete out-of-fold predictions")
    frame.assign(**predictions).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(output / "fold_alphas.csv", index=False)
    pd.DataFrame(precision).to_csv(output / "tribe_precision_checks.csv", index=False)
    weights = bootstrap(groups)
    summarize_models(frame, predictions, y_null, null_pred, weights, output)
    summarize_interventions(y, predictions, weights, output)
    _, roi_audit = summarize_regions(y, predictions["tribe"], region_results, definitions, output)
    save_npz(CACHE / "roi_predictions.npz", index=ids, **roi_audit)
    summarize_occlusions(frame, receipts, sample, shifts, output)
    with atomic_output(output / "provenance.json") as handle:
        json.dump(dict(preprocess="fit", images=len(ids), identities=len(set(groups)), device=str(device),
                       seed=SEED, folds=5, inner_folds=4, alphas=ALPHAS.tolist(), metadata=METADATA,
                       label_permutations=PERMUTATIONS, bootstrap_draws=BOOTSTRAPS,
                       embedding_reproduction_rmse=new_archive_rmse, control_extraction=control_provenance,
                       responses_encoding=run["encoding"],
                       input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                                     [selection_path(), response_path, *input_paths, *atlas_paths]}),
                  handle, indent=2)
        handle.write("\n")
    print(f"Wrote results to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run(torch.device(args.device), OUTPUT)


if __name__ == "__main__":
    main()
