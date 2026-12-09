"""Measure ROI-only held-out Ridge performance across vertex counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

from analyze import OUTPUT
from inputs import ROOT, SEED, cohort, fit_inputs
from regions import region_predictions, regions
from stimulus_brain._io import read_json, sha256
from stimulus_brain._responses import read_response

VERTEX_COUNTS = (32, 64, 111, 160, 200, 256, 512, 1024)
DESTRIEUX_COUNTS = (8, 10, 12, 16, 32, 64, 128, 256, 384)
SUBSAMPLES = 20


def destrieux_extremes(summary):
    ranked = summary.loc[summary["atlas"].eq("Destrieux")].sort_values(
        ["only_r2", "region"], ascending=[False, True])
    return pd.concat([ranked.head(3), ranked.tail(3)]).set_index("region")


def load_onsets(ids, response_path, run, vertices, device):
    def read(index):
        values, _ = read_response(response_path.parent, run["responses"][str(index)])
        return values[0, vertices]

    with ThreadPoolExecutor(max_workers=8) as pool:
        return torch.as_tensor(np.stack(list(pool.map(read, ids))), dtype=torch.float64, device=device)


def run(device, output, atlas):
    ids, _, receipts, response_path, response_run = fit_inputs()
    frame, _, _, _ = cohort(ids, receipts)
    original = pd.read_csv(output / "predictions.csv")
    columns = ["index", "identity", "fold", "observed"]
    pd.testing.assert_frame_equal(frame[columns], original[columns], check_exact=False, atol=1e-12, rtol=0)
    summary = pd.read_csv(output / "tribe_regions.csv")
    anatomical, functional, _, _, paths = regions()
    if atlas == "destrieux":
        full = destrieux_extremes(summary)
        selected = {name: anatomical[name] for name in full.index}
        counts = DESTRIEUX_COUNTS
        prefix = "destrieux_"
    else:
        full = summary.loc[summary["atlas"].eq("HCP-MMP")].set_index("region")
        selected = functional
        counts = VERTEX_COUNTS
        prefix = ""
    manifest_hashes = read_json(output / "provenance.json")["input_sha256"]
    for path in [response_path, *paths]:
        if manifest_hashes[str(path.relative_to(ROOT))] != sha256(path):
            raise ValueError(f"Input changed since the benchmark at {path}")

    all_vertices = np.unique(np.concatenate(list(selected.values())))
    print(f"Reading {len(ids):,} Fit TRIBE responses", flush=True)
    matrix = load_onsets(ids, response_path, response_run, all_vertices, device)
    folds = frame["fold"].to_numpy()
    groups = frame["identity"].to_numpy()
    splits = [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)) for fold in np.unique(folds)]
    y = frame["observed"].to_numpy(copy=True)
    target = torch.as_tensor(y[:, None], device=device)
    sst = np.square(y - y.mean()).sum()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, vertices in selected.items():
        print(f"Fitting nested vertex subsamples for {name}", flush=True)
        indices = np.searchsorted(all_vertices, vertices)
        draws = [rng.permutation(indices) for _ in range(SUBSAMPLES)]
        for count in sorted({len(indices), *(n for n in counts if n <= len(indices))}):
            entire_roi = count == len(indices)
            subsets = [indices] if entire_roi else [np.sort(draw[:count]) for draw in draws]
            for draw, subset in enumerate(subsets, 1):
                prediction = np.full(len(y), np.nan)
                for train, test in splits:
                    prediction[test] = region_predictions(matrix, target, train, test, groups, subset)
                if not np.isfinite(prediction).all():
                    raise ValueError("Incomplete out-of-fold predictions")
                r2 = 1 - np.square(y - prediction).sum() / sst
                if entire_roi:
                    np.testing.assert_allclose(r2, full.at[name, "only_r2"], atol=1e-9, rtol=0)
                rows.append(dict(region=name, vertices=count, full_roi=entire_roi, draw=draw,
                                 r2=r2, mae=np.abs(y - prediction).mean()))

    scores = pd.DataFrame(rows)
    scores.to_csv(output / f"{prefix}roi_size_draws.csv", index=False)
    summary = scores.groupby(["region", "vertices", "full_roi"], as_index=False).agg(
        draws=("r2", "size"), r2_mean=("r2", "mean"), mae_mean=("mae", "mean"),
        r2_p10=("r2", lambda values: values.quantile(.10)),
        r2_p90=("r2", lambda values: values.quantile(.90)),
    )
    summary.to_csv(output / f"{prefix}roi_size_curve.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--atlas", choices=("hcp", "destrieux"), default="hcp",
                        help="use all eight HCP groups or the six extreme Destrieux ROIs")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(torch.device(args.device), OUTPUT, args.atlas)
