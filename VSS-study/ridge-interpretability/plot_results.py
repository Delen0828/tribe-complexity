"""Render study figures from the out-of-fold results."""
import os

from inputs import CACHE, fit_inputs, read_image

os.environ["MPLCONFIGDIR"] = str(CACHE / "matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from matplotlib.legend import Legend
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

from analyze import DISPLAY, OUTPUT, PRIMARY, bootstrap
from regions import ATLAS, PRIOR, hcp_surface
from stimulus_brain._io import read_json

BLUE = "#205c82"
ORANGE = "#bc643b"
GRAY = "#7b858a"
CORTICAL_CMAP = "viridis"
CONTROL_LABELS = {"Auditory control": "Auditory", "Somatomotor control": "Somatomotor"}


def benchmark():
    scores = pd.read_csv(OUTPUT / "benchmark.csv").set_index("model")
    points = pd.read_csv(OUTPUT / "predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True, sharey=True, layout="constrained")
    bottom = min(0, 10 * np.floor(points[list(PRIMARY)].min().min() / 10))
    top = max(100, 10 * np.ceil(points[list(PRIMARY)].max().max() / 10))
    for ax, model in zip(axes, PRIMARY, strict=True):
        hexes = ax.hexbin(points["observed"], points[model], gridsize=35, extent=(0, 100, bottom, top),
                          mincnt=1, cmap="Blues", norm=LogNorm(vmin=1, vmax=140))
        ax.plot([0, 100], [0, 100], ls="--", lw=.8, color=GRAY)
        row = scores.loc[model]
        ax.set_title(f"{DISPLAY[model]}\nMAE {row.mae:.2f}  ·  R² {row.r2:.3f}", fontsize=10)
        ax.set_aspect("equal")
        ax.set(xticks=range(0, 101, 25), yticks=range(0, 101, 25), xlim=(0, 100), ylim=(bottom, top))
    fig.colorbar(hexes, ax=axes, label="Charts per bin", shrink=.75, pad=.01)
    axes[0].set_ylabel("Predicted complexity")
    fig.supxlabel("Mean human complexity rating")
    save(fig, "benchmark")


def benchmark_r2_se(models):
    points = pd.read_csv(OUTPUT / "predictions.csv", usecols=["identity", "observed", *models])
    weights = bootstrap(points["identity"].to_numpy())
    y = points["observed"].to_numpy()
    target_variance = weights @ np.square(y) - np.square(weights @ y)
    squared_errors = np.square(points[models].to_numpy() - y[:, None])
    draws = 1 - (weights @ squared_errors) / target_variance[:, None]
    return draws.std(axis=0, ddof=1)


def diagnostic_summary():
    roi = pd.read_csv(OUTPUT / "roi_size_curve.csv")
    full = pd.read_csv(OUTPUT / "tribe_regions.csv").set_index("region")["only_r2"].loc[list(PRIOR)]
    endpoints = roi.loc[roi["full_roi"]].set_index("region")["r2_mean"].sort_index()
    pd.testing.assert_series_equal(endpoints, full.sort_index(), check_names=False, rtol=0, atol=1e-9)
    scores = pd.read_csv(OUTPUT / "benchmark.csv").set_index("model")
    models = ["tribe", "vjepa2", "metadata", "random_encoder"]
    bar_labels = [DISPLAY[model] for model in models[:-1]] + ["V-JEPA 2 random weights"]
    bar_r2 = scores.loc[models, "r2"].to_numpy()
    bar_se = benchmark_r2_se(models)
    fig = plt.figure(layout="constrained", figsize=(12.2, 8.1))
    upper, lower = fig.subfigures(2, 1, height_ratios=(1.4, 1))
    cells = upper.add_gridspec(2, 2, height_ratios=(1, .24), width_ratios=(1.4, 1))
    a = upper.add_subplot(cells[0, 0])
    b = upper.add_subplot(cells[0, 1])
    legends = upper.add_subplot(cells[1, 0])
    legends.axis("off")
    visual = {name: name for name in PRIOR if name not in CONTROL_LABELS}
    groups = (
        ("Visual and scene-related groups", visual,
         ("#2166ac", "#956a08", "#16855e", "#ac3c75", "#167e86", "#6860a7"), "-", 0, 2),
        ("Comparison groups", CONTROL_LABELS, ("#313a43", "#b6521f"), "--", .68, 1),
    )
    markers = ("o", "s", "^", "v", "P", "X")
    for title, labels_by_region, colors, style, left, columns in groups:
        handles = []
        for (name, label), color, marker in zip(labels_by_region.items(), colors,
                                                  markers[:len(colors)], strict=True):
            values = roi[roi["region"].eq(name)].sort_values("vertices")
            label = f"{label}  {full.at[name]:.3f}"
            line, = a.plot(values["vertices"], values["r2_mean"], color=color, lw=1.35,
                           linestyle=style, marker=marker, markersize=3, label=label)
            handles.append(line)
            a.fill_between(values["vertices"], values["r2_p10"], values["r2_p90"],
                           color=color, alpha=.065, linewidth=0)
            entire = values.loc[values["full_roi"]]
            a.scatter(entire["vertices"], entire["r2_mean"], color=color,
                      marker="D", s=22, zorder=4, edgecolors="white", linewidths=.35)
        legend = Legend(legends, handles, [line.get_label() for line in handles],
                        title=title, loc="upper left", borderaxespad=0,
                        bbox_to_anchor=(left, 1), ncols=columns, frameon=False, fontsize=8,
                        title_fontsize=9, columnspacing=1.25, alignment="left")
        legends.add_artist(legend)
    legends.text(.68, .08, "◆  Full ROI", fontsize=8, color="#303843")
    for model, line in (("metadata", ":"), ("vjepa2", "--")):
        score = scores.at[model, "r2"]
        a.axhline(score, color="#4b5563", linestyle=line, lw=1, zorder=1)
        a.annotate(f"{DISPLAY[model]}  {score:.3f}", xy=(.99, score),
                   xycoords=a.get_yaxis_transform(), xytext=(0, 5), textcoords="offset points",
                   ha="right", va="bottom", fontsize=8, color="#303843")
    tribe_r2 = scores.at["tribe", "r2"]
    tribe_color = "#852b3c"
    a.axhline(tribe_r2, color=tribe_color, linestyle=(0, (6, 3)), lw=1, zorder=1)
    a.annotate(f"{DISPLAY['tribe']} (all ROIs)  {tribe_r2:.3f}", xy=(.01, tribe_r2),
               xycoords=a.get_yaxis_transform(), xytext=(0, -5), textcoords="offset points",
               ha="left", va="top", fontsize=8, color=tribe_color)
    a.set_xscale("log", base=2)
    a.set_xticks([32, 64, 128, 256, 512, 1024, 1653])
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_locator(MaxNLocator(nbins=6))
    a.margins(y=.07)
    a.set(xlabel="Vertices used (log scale)", ylabel="Out-of-fold R²",
          title="TRIBE v2 HCP region-only Ridge")
    b.barh(bar_labels, bar_r2, xerr=bar_se, color=[BLUE, BLUE, BLUE, GRAY], height=.58,
           error_kw={"ecolor": "#263341", "elinewidth": 1.25, "capsize": 4})
    b.invert_yaxis()
    for i, (score, se) in enumerate(zip(bar_r2, bar_se, strict=True)):
        b.text(score + se + .015, i, f"{score:.3f}", va="center", fontsize=8)
    b.set(xlabel="Out-of-fold R²\nError bars show ±1 bootstrap SE", xlim=(0, .9),
          title="Perceived complexity benchmark")
    b.xaxis.set_major_locator(MaxNLocator(nbins=6))
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is a else "x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    cortical_probe_panel(fig, lower)
    save(fig, "representation_probes")


def cortical_probe_panel(fig, panel):
    from nilearn.datasets import fetch_surf_fsaverage
    from nilearn.plotting import plot_surf_stat_map
    from nilearn.surface import PolyMesh, load_surf_data

    fs = fetch_surf_fsaverage(mesh="fsaverage5", data_dir=ATLAS)
    labels = hcp_surface()
    hcp = pd.read_csv(OUTPUT / "hcp_parcels.csv").set_index("parcel")
    counts = pd.Series(labels[labels != ""]).value_counts().sort_index()
    pd.testing.assert_series_equal(counts, hcp["vertices"].sort_index(), check_names=False)
    vertices = pd.Series(labels).map(hcp["only_r2"]).to_numpy()
    vmin = np.floor(np.nanmin(vertices) * 20) / 20
    vmax = np.ceil(np.nanmax(vertices) * 20) / 20
    meshes = {hemi: fs[f"infl_{hemi}"] for hemi in ("left", "right")}
    backgrounds = {hemi: load_surf_data(fs[f"sulc_{hemi}"]) for hemi in ("left", "right")}
    meshes["both"] = PolyMesh(**meshes)
    backgrounds["both"] = np.concatenate(list(backgrounds.values()))
    views = [("left", "lateral"), ("left", "medial"), ("both", "ventral"),
             ("right", "medial"), ("right", "lateral")]
    left, right = np.split(vertices, 2)
    values = {"left": left, "right": right, "both": vertices}
    axes = panel.subplots(1, len(views), subplot_kw={"projection": "3d"})
    for ax, (hemi, view) in zip(axes, views, strict=True):
        plot_surf_stat_map(meshes[hemi], values[hemi], hemi=hemi, view=view,
                           bg_map=backgrounds[hemi], cmap=CORTICAL_CMAP, vmin=vmin, vmax=vmax,
                           symmetric_cbar=False, colorbar=False, axes=ax, figure=fig)
        ax.set_title("Ventral" if hemi == "both" else f"{hemi.capitalize()} {view}", fontsize=9, pad=0)
        if hemi == "both":
            ax.view_init(elev=-90, azim=90)
            for x, label in ((.22, "R"), (.78, "L")):
                ax.text2D(x, .04, label, transform=ax.transAxes, ha="center", fontsize=8)
    panel.suptitle("TRIBE v2 HCP-MMP parcel-only Ridge", fontsize=12)
    cmap = plt.cm.ScalarMappable(norm=Normalize(vmin, vmax, clip=True), cmap=CORTICAL_CMAP)
    panel.colorbar(cmap, ax=axes, label="Out-of-fold R²", ticks=np.arange(vmin, vmax + .025, .05),
                   orientation="horizontal", shrink=.43, fraction=.07, pad=.04)


def occlusion_examples(points, data):
    categories = points.loc[data["index"].unique()].groupby("category")
    return [group.index[0] for _, group in categories]


def occlusion():
    ids, _, receipts, _, _ = fit_inputs()
    points = pd.read_csv(OUTPUT / "predictions.csv").set_index("index")
    data = pd.read_csv(OUTPUT / "vjepa2_occlusions.csv")
    method = read_json(OUTPUT / "provenance.json")["control_extraction"].get("occlusion_method")
    label = "Token drop − original (points)" if method == "drop_tile_input_tokens_before_attention" else "Masked − original (points)"
    examples = occlusion_examples(points, data)
    fig, axes = plt.subplots(2, len(examples), figsize=(8.5, 4.8), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1]})
    limit = max(1, max(data.loc[data["index"].isin(examples), "abs_prediction_shift"]))
    for i, index in enumerate(examples):
        pixels = read_image(receipts[np.searchsorted(ids, index)], "original")
        axes[0, i].imshow(pixels)
        rating, prediction = points.loc[index, ["observed", "vjepa2"]]
        axes[0, i].set_title(f"{index}.png  ·  Rated {rating:.1f}\nPredicted {prediction:.1f}", fontsize=9)
        values = data[data["index"].eq(index)].sort_values("cell")["prediction_shift"].to_numpy()
        heatmap = axes[1, i].imshow(values.reshape(4, 4), cmap="RdBu", vmin=-limit, vmax=limit)
        for j, value in enumerate(values):
            r, c = divmod(j, 4)
            axes[1, i].text(c, r, f"{value:+.1f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(value) > .65*limit else "black")
    for ax in axes.flat:
        ax.axis("off")
    fig.colorbar(heatmap, ax=axes[1, :], label=label, shrink=.8)
    save(fig, "vjepa2_occlusion_examples")


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=180)
    fig.savefig(OUTPUT / f"{name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    benchmark()
    diagnostic_summary()
    occlusion()
