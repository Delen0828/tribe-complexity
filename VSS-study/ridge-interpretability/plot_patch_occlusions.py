"""Render overlapping V-JEPA 2 blur occlusion overlays for the four study examples."""
from itertools import product

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, zoom

from extract_controls import BATCH_SIZE, FRAMES, MODELS, VIDEO_REPO, load_encoder, mean_tokens
from inputs import fit_inputs, read_image
from plot_results import OUTPUT, Normalize, occlusion_examples, plt, save
from ridge import RidgePath, StandardizedSplit, apply_decoder

WINDOW = 16
STRIDE = 8
BLUR_SIGMA = 3.0


@torch.inference_mode()
def encode_windows(model, processor, images, windows, clean):
    videos = [[image] * FRAMES for image in images]
    pixels = processor(videos=videos, do_resize=False, do_center_crop=False,
                       return_tensors="pt")["pixel_values_videos"]
    # Apply the spatial Gaussian independently to each frame and RGB channel.
    blurred = gaussian_filter(pixels.numpy(), sigma=(0, 0, 0, BLUR_SIGMA, BLUR_SIGMA), mode="reflect")
    pixels = pixels.to(device="cuda", dtype=torch.bfloat16)
    blurred = torch.as_tensor(blurred, device=pixels.device, dtype=pixels.dtype)
    # Match the batch size used for the clean reference embeddings.
    reference_ids = torch.arange(BATCH_SIZE, device=pixels.device) % len(images)
    reference = mean_tokens(model.encoder(pixel_values_videos=pixels[reference_ids]).last_hidden_state)
    np.testing.assert_allclose(reference[:len(images)], clean, atol=0.002, rtol=0)

    starts = torch.as_tensor(windows, device=pixels.device)
    rows = torch.arange(pixels.shape[-2], device=pixels.device)[None, :]
    cols = torch.arange(pixels.shape[-1], device=pixels.device)[None, :]
    count = len(images) * len(windows)
    padded_count = count + (-count % BATCH_SIZE)
    indices = torch.arange(padded_count, device=pixels.device).clamp_max(count - 1)
    embeddings = []
    for batch_ids in indices.split(BATCH_SIZE):
        image_ids = batch_ids // len(windows)
        top, left = starts[batch_ids % len(windows)].T
        top, left = top[:, None], left[:, None]
        inside_rows = (rows >= top) & (rows < top + WINDOW)
        inside_cols = (cols >= left) & (cols < left + WINDOW)
        window = inside_rows[:, :, None] & inside_cols[:, None, :]
        batch = torch.where(window[:, None, None], blurred[image_ids], pixels[image_ids])
        tokens = model.encoder(pixel_values_videos=batch).last_hidden_state
        embeddings.append(mean_tokens(tokens))
    features = np.concatenate(embeddings)[:count]
    return features.reshape(len(images), len(windows), -1)


def score_shifts(clean, masked, points, examples):
    matrix = torch.as_tensor(clean, dtype=torch.float64, device="cuda")
    ratings = torch.tensor(points["observed"].to_numpy(), device=matrix.device)
    alphas = pd.read_csv(OUTPUT / "fold_alphas.csv").query("model == 'vjepa2'").set_index("fold")["alpha"]
    folds = points["fold"].to_numpy()
    example_folds = examples["fold"].to_numpy()
    predictions = examples["vjepa2"].to_numpy()
    shifts = np.empty(masked.shape[:2], dtype=np.float64)
    for fold in np.unique(example_folds):
        test = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        standardized = StandardizedSplit.from_matrix(matrix, train, test, [matrix.shape[1]])
        ridge = RidgePath(standardized, ratings[train, None])
        weights = ridge.decoder(alphas.at[fold])
        center = ridge.center[0]
        baseline = apply_decoder(matrix[test], weights, center, standardized)
        np.testing.assert_allclose(baseline, points["vjepa2"].to_numpy()[test], atol=1e-7, rtol=0)
        in_fold = example_folds == fold
        features = torch.as_tensor(masked[in_fold], device=matrix.device)
        shifts[in_fold] = apply_decoder(features, weights, center, standardized) - predictions[in_fold, None]
    if not np.isfinite(shifts).all():
        raise ValueError("Non-finite window occlusion shifts")
    return shifts


def average_overlaps(shifts, windows, height, width):
    totals = np.zeros((len(shifts), height, width))
    coverage = np.zeros((height, width), dtype=int)
    for (top, left), shift in zip(windows, shifts.T, strict=True):
        rows = slice(top, top + WINDOW)
        cols = slice(left, left + WINDOW)
        totals[:, rows, cols] += shift[:, None, None]
        coverage[rows, cols] += 1
    if np.any(coverage == 0):
        raise ValueError("Sliding windows must cover every image pixel")
    return totals / coverage


def draw_overlay(ax, pixels, values, norm, cmap):
    height, width = pixels.shape[:2]
    extent = (0, width, height, 0)
    # Each stride cell shares one overlap mean. Interpolate the cell centers for display.
    centers = values[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE]
    display = zoom(centers, STRIDE, order=1, mode="nearest", grid_mode=True)
    overlay = cmap(norm(display))
    overlay[..., 3] = 0.72 * np.sqrt(np.abs(display) / norm.vmax)
    ax.imshow(pixels, extent=extent, interpolation="nearest")
    ax.imshow(overlay, extent=extent, interpolation="nearest")
    ax.axis("off")


def plot_overlays(images, examples, shifts):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.2), layout="constrained")
    limit = np.abs(shifts).max() or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    cmap = plt.colormaps["RdBu"]
    for ax, pixels, example, values in zip(axes.flat, images, examples.itertuples(), shifts, strict=True):
        draw_overlay(ax, pixels, values, norm, cmap)
        ax.set_title(f"{example.Index}.png  ·  Rated {example.observed:.1f}  ·  Predicted {example.vjepa2:.1f}")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=.74,
                 label="Blurred − original (points)")
    save(fig, "vjepa2_occlusion_overlays")


def sliding_overlays(ids, clean, receipts, points, examples):
    sample = np.searchsorted(ids, examples.index)
    images = [read_image(receipts[i], "original") for i in sample]
    height, width = images[0].shape[:2]
    windows = list(product(range(0, height - WINDOW + 1, STRIDE), range(0, width - WINDOW + 1, STRIDE)))
    model, processor = load_encoder(MODELS[VIDEO_REPO])
    print(f"Encoding {len(windows):,} blurred windows per chart", flush=True)
    masked = encode_windows(model, processor, images, windows, clean[sample])
    shifts = score_shifts(clean, masked, points, examples)
    return images, average_overlaps(shifts, windows, height, width)


def main():
    torch.set_num_threads(4)
    ids, clean, receipts, _, _ = fit_inputs()
    points = pd.read_csv(OUTPUT / "predictions.csv").set_index("index")
    np.testing.assert_array_equal(points.index, ids)
    coarse = pd.read_csv(OUTPUT / "vjepa2_occlusions.csv")
    examples = points.loc[occlusion_examples(points, coarse)]
    images, shifts = sliding_overlays(ids, clean, receipts, points, examples)
    plot_overlays(images, examples, shifts)


if __name__ == "__main__":
    main()
