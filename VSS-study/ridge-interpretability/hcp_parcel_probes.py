"""Evaluate one Ridge readout for each HCP-MMP parcel on the study folds."""
import argparse

import numpy as np
import pandas as pd
import torch

from analyze import OUTPUT
from inputs import ROOT, cohort, fit_inputs
from regions import HCP_PATHS, hcp_surface, region_predictions
from roi_size_curve import load_onsets
from stimulus_brain._io import atomic_output, read_json, sha256


def run(device, output):
    ids, _, receipts, response_path, response_run = fit_inputs()
    frame, _, _, _ = cohort(ids, receipts)
    original = pd.read_csv(output / "predictions.csv")
    columns = ["index", "identity", "fold", "observed"]
    pd.testing.assert_frame_equal(frame[columns], original[columns],
                                  check_exact=False, atol=1e-12, rtol=0)
    manifest_hashes = read_json(output / "provenance.json")["input_sha256"]
    for path in (response_path, *HCP_PATHS):
        if manifest_hashes[str(path.relative_to(ROOT))] != sha256(path):
            raise ValueError(f"Input changed since the benchmark at {path}")

    labels = hcp_surface()
    included = np.flatnonzero(labels != "")
    matrix = load_onsets(ids, response_path, response_run, included, device)
    mapped = labels[included]
    parcels = np.unique(mapped)
    y = frame["observed"].to_numpy(copy=True)
    target = torch.as_tensor(y[:, None], device=device)
    groups = frame["identity"].to_numpy()
    folds = frame["fold"].to_numpy()
    splits = [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
              for fold in np.unique(folds)]
    sst = np.square(y - y.mean()).sum()

    rows = []
    for name in parcels:
        vertices = np.flatnonzero(mapped == name)
        prediction = np.full(len(y), np.nan)
        for train, test in splits:
            prediction[test] = region_predictions(matrix, target, train, test, groups, vertices)
        if not np.isfinite(prediction).all():
            raise ValueError(f"Incomplete out-of-fold predictions for {name}")
        error = y - prediction
        rows.append(dict(parcel=name, hemisphere=name[0], vertices=len(vertices),
                         only_r2=1 - np.square(error).sum() / sst,
                         only_mae=np.abs(error).mean()))
        if len(rows) % 60 == 0:
            print(f"Scored {len(rows)}/{len(parcels)} HCP parcels", flush=True)
    with atomic_output(output / "hcp_parcels.csv") as handle:
        pd.DataFrame(rows).to_csv(handle, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(torch.device(args.device), OUTPUT)
