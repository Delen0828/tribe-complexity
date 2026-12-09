"""TRIBE onset Ridge localization with lab ROI statistics and HCP priors."""

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from inputs import ROOT, SEED
from ridge import decode
from web.interpret_ridge import cortical_regions, permutation_predictions

ATLAS = ROOT / "run/tribe/cache/nilearn"
HCP = ATLAS / "hcp_mmp1_fsaverage5"
HCP_PATHS = tuple(HCP / f"fsaverage5.{side}h.HCP_MMP1.label.gii" for side in "lr")
PRIOR = {
    "Early visual": ("V1", "V2", "V3", "V4"),
    "Lateral occipital": ("LO1", "LO2", "LO3"),
    "Posterior ventral": ("PIT", "FFC", "VVC"),
    "Parahippocampal": ("PHA1", "PHA2", "PHA3"),
    "Retrosplenial": ("RSC",),
    "Dorsal occipital": ("V3A", "V3B", "V7"),
    "Auditory control": ("A1", "MBelt", "LBelt", "PBelt"),
    "Somatomotor control": ("1", "2", "3a", "3b", "4"),
}
DRAWS = 30
MATCHES = 5


def hcp_surface():
    """Return native HCP parcel names in the response file's vertex order."""
    hcp = []
    for path, hemisphere in zip(HCP_PATHS, "LR", strict=True):
        atlas = nib.load(path)
        mapping = {label.key: label.label for label in atlas.labeltable.labels
                   if label.label.startswith(f"{hemisphere}_") and label.label.endswith("_ROI")}
        values = atlas.darrays[0].data
        if values.shape != (10242,) or len(mapping) != 180 or set(mapping) - set(values):
            raise ValueError(f"Expected 180 mapped fsaverage5 HCP parcels in {path}")
        hcp.extend(mapping.get(int(code), "") for code in values)
    return np.asarray(hcp)


def regions():
    hemis, names = cortical_regions(ATLAS)
    labels = np.concatenate([hemis["left"], hemis["right"]])
    anatomical = {name: np.flatnonzero(labels == key) for key, name in names.items() if key}
    hcp = np.array([name[2:-4] for name in hcp_surface()])
    if len(hcp) != len(labels):
        raise ValueError("HCP and Destrieux surface dimensions disagree")
    functional = {name: np.flatnonzero(np.isin(hcp, codes)) for name, codes in PRIOR.items()}
    if min(map(len, functional.values())) < 1:
        raise ValueError("Missing HCP prior regions")
    smallest = min(map(len, functional.values()))
    rng = np.random.default_rng(SEED)
    matched = {name: [np.sort(rng.choice(vertices, smallest, replace=False)) for _ in range(MATCHES)]
               for name, vertices in functional.items()}
    return anatomical, functional, matched, hcp, [*HCP_PATHS, *sorted((ATLAS / "destrieux_surface").glob("*.annot"))]


def region_predictions(matrix, target, train, test, groups, columns):
    predictions, _, _, _, _ = decode(matrix[:, columns], target, train, test, groups, [len(columns)])
    return predictions[:, 0]


def explain_fold(matrix, y, train, test, groups, alpha, prediction, w, center, features,
                 definitions, rng):
    anatomical, functional, matched, _, _ = definitions
    regions = list(anatomical.items()) + list(functional.items())
    x, z = features.train, features.test
    full_train = x @ w
    centered = full_train - full_train.mean()
    pattern = ((centered @ x) * features.scale / centered.square().sum()).cpu().numpy()

    # Exact fixed-alpha deletion of each block from the full Ridge model.
    # Let L L^T = X X^T + alpha I and P = L^-1 X. The deletion uses the
    # small positive-definite system I - P_roi^T P_roi (Woodbury identity).
    kernel = x @ x.T
    kernel.diagonal().add_(alpha)
    chol = torch.linalg.cholesky(kernel)
    projected = torch.linalg.solve_triangular(chol, x, upper=False)
    dual = torch.cholesky_solve(y[train] - center, chol)[:, 0]
    cross = torch.linalg.solve_triangular(chol, x @ z.T, upper=False)
    parts, removed, alone = [], [], []
    for name, columns in regions:
        q = projected[:, columns]
        kernel = -(q.T @ q)
        kernel.diagonal().add_(1)
        correction = torch.linalg.solve(kernel, x[:, columns].T @ dual)
        removed.append(prediction + ((cross.T @ (q @ correction))
                                    - z[:, columns] @ correction).cpu().numpy())
        parts.append((z[:, columns] @ w[columns]).cpu().numpy())
        alone.append(region_predictions(matrix, y, train, test, groups, columns))

    # Direct refit cross-check of the first deletion in each outer fold.
    keep = np.setdiff1d(np.arange(x.shape[1]), regions[0][1])
    reduced_x = x[:, keep]
    reduced_kernel = reduced_x @ reduced_x.T
    reduced_kernel.diagonal().add_(alpha)
    reduced_dual = torch.cholesky_solve(y[train] - center, torch.linalg.cholesky(reduced_kernel))
    refit = ((z[:, keep] @ reduced_x.T) @ reduced_dual + center)[:, 0].cpu().numpy()
    np.testing.assert_allclose(removed[0], refit, atol=1e-7, rtol=0)

    parts = np.column_stack(parts)
    observed = y[test, 0].cpu().numpy()
    perm_sse = np.vstack([np.square(observed[:, None] - permutation_predictions(
        prediction, parts, rng.permutation(len(test)))).sum(axis=0) for _ in range(DRAWS)])
    equal = np.column_stack([region_predictions(matrix, y, train, test, groups, columns)
                             for draws in matched.values() for columns in draws])
    return (test, np.column_stack(alone), np.column_stack(removed), perm_sse, pattern, equal)


def summarize_regions(y, full, results, definitions, output):
    anatomical, functional, matched, hcp, _ = definitions
    alone, removed, equal = [np.empty((len(y), n)) for n in
                             (len(anatomical) + len(functional), len(anatomical) + len(functional),
                              len(matched) * MATCHES)]
    for test, a, r, _, _, m in results:
        alone[test], removed[test], equal[test] = a, r, m
    sst = np.square(y - y.mean()).sum()
    sse = np.square(y - full).sum()
    perm = sum(r[3] for r in results).mean(axis=0)
    patterns = np.average([r[4] for r in results], axis=0, weights=[len(y) - len(r[0]) for r in results])
    r2 = 1 - np.square(y[:, None] - alone).sum(axis=0) / sst
    ablation = (np.square(y[:, None] - removed).sum(axis=0) - sse) / sst
    names = [*anatomical, *functional]
    rows = []
    for i, (name, columns) in enumerate((anatomical | functional).items()):
        entry = dict(region=name, atlas="Destrieux" if name in anatomical else "HCP-MMP",
                     vertices=len(columns), only_r2=r2[i], only_mae=np.abs(y - alone[:, i]).mean(),
                     delete_delta_r2=ablation[i], permute_delta_r2=(perm[i] - sse) / sst,
                     haufe_mean=float(patterns[columns].mean()),
                     haufe_rms=float(np.sqrt(np.mean(patterns[columns] ** 2))))
        if name in anatomical:
            for division, codes in PRIOR.items():
                entry[f"fraction_{division}"] = np.isin(hcp[columns], codes).mean()
        else:
            slot = list(matched).index(name)
            scores = 1 - np.square(y[:, None] - equal[:, slot*MATCHES:(slot+1)*MATCHES]).sum(axis=0) / sst
            entry.update(equal_vertices=len(matched[name][0]), equal_mean_r2=scores.mean(),
                         equal_min_r2=scores.min(), equal_max_r2=scores.max(),
                         hcp_areas=" ".join(PRIOR[name]))
        rows.append(entry)
    df = pd.DataFrame(rows).sort_values(["atlas", "only_r2"], ascending=[True, False])
    df.to_csv(output / "tribe_regions.csv", index=False)
    return df, dict(region_names=np.array(names), only=alone, removed=removed, matched_only=equal,
                    haufe=patterns, permutation_sse=sum(r[3] for r in results))
