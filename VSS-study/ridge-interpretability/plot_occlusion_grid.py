"""Compare sliding-window occlusion across complexity bins and edge-density tiers."""
from itertools import product

import numpy as np
import pandas as pd
import torch

from inputs import fit_inputs
from plot_patch_occlusions import draw_overlay, sliding_overlays
from plot_results import OUTPUT, Normalize, plt, save

BIN_WIDTH = 20
BIN_STARTS = tuple(range(0, 100, BIN_WIDTH))
EDGE_TIERS = ("High", "Mid", "Low")


def select_examples(points, edge_density):
    low, high = edge_density.quantile([1 / 3, 2 / 3])
    complexity_bins = pd.cut(points["observed"], [*BIN_STARTS, np.nextafter(100.0, np.inf)],
                             right=False, labels=BIN_STARTS)
    edge_tiers = pd.cut(edge_density, [-np.inf, low, high, np.inf], labels=EDGE_TIERS[::-1])
    candidates = points.assign(edge_density=edge_density, complexity_bin=complexity_bins, edge_tier=edge_tiers)
    groups = candidates.groupby(["edge_tier", "complexity_bin"], observed=True)
    chosen = []
    for tier, lower in product(EDGE_TIERS, BIN_STARTS):
        group = groups.get_group((tier, lower))
        edge_gap = (group["edge_density"] - group["edge_density"].median()).abs()
        rating_gap = (group["observed"] - (lower + BIN_WIDTH / 2)).abs()
        representative = np.lexsort((group.index, rating_gap, edge_gap))[0]
        chosen.append(group.index[representative])
    return candidates.loc[chosen], (low, high)


def plot_grid(images, examples, shifts, cutoffs):
    fig = plt.figure(figsize=(15.4, 9.4), layout="constrained")
    grid = fig.add_gridspec(4, 7, height_ratios=[.13, 1, 1, 1],
                           width_ratios=[.45, 1, 1, 1, 1, 1, .09])
    fig.suptitle("V-JEPA 2 sliding-window occlusion by perceived complexity and edge density", fontsize=16)
    low, high = cutoffs
    edge_labels = (f"High\n> {high:.2%}", f"Mid\n{low:.2%}–{high:.2%}", f"Low\n≤ {low:.2%}")
    for col, lower in enumerate(BIN_STARTS, start=1):
        header = fig.add_subplot(grid[0, col])
        header.text(.5, .5, f"{lower}–{lower + BIN_WIDTH}", ha="center", va="center", fontsize=12,
                    fontweight="bold")
        header.axis("off")
    for row, label in enumerate(edge_labels, start=1):
        header = fig.add_subplot(grid[row, 0])
        header.text(.9, .5, label, ha="right", va="center", fontsize=11, fontweight="bold")
        header.axis("off")

    limit = np.abs(shifts).max() or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    cmap = plt.colormaps["RdBu"]
    for pixels, example, values in zip(images, examples.itertuples(), shifts, strict=True):
        row = EDGE_TIERS.index(example.edge_tier) + 1
        col = BIN_STARTS.index(example.complexity_bin) + 1
        ax = fig.add_subplot(grid[row, col])
        draw_overlay(ax, pixels, values, norm, cmap)
        ax.set_title(f"{example.Index}.png  ·  Rated {example.observed:.1f}\n"
                     f"Predicted {example.vjepa2:.1f}  ·  Edges {example.edge_density:.2%}", fontsize=9)
    bar = fig.add_subplot(grid[1:, -1])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, label="Blurred − original (points)")
    save(fig, "vjepa2_occlusion_grid")


def main():
    torch.set_num_threads(4)
    ids, clean, receipts, _, _ = fit_inputs()
    points = pd.read_csv(OUTPUT / "predictions.csv").set_index("index")
    np.testing.assert_array_equal(points.index, ids)
    edge_density = pd.Series([receipt["original"]["edge_density"] for receipt in receipts], index=ids)
    examples, cutoffs = select_examples(points, edge_density)
    print(examples[["edge_tier", "complexity_bin", "observed", "edge_density"]].to_string(), flush=True)
    images, shifts = sliding_overlays(ids, clean, receipts, points, examples)
    plot_grid(images, examples, shifts, cutoffs)


if __name__ == "__main__":
    main()
