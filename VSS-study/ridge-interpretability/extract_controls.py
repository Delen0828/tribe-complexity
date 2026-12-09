"""Extract V-JEPA 2 controls on checked 256 px Fit crops and interventions."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoVideoProcessor

from inputs import CACHE, ROOT, SEED, fit_inputs, image_manifest, read_image
from extract_vjepa2 import BATCH_SIZE, FRAMES, MODELS, VIDEO_REPO
from stimulus_brain._io import atomic_output, sha256

LAYER_BLOCKS = (10, 20, 30)
OCCLUSION_IMAGES = 160
GRID = 4
BLOCK = 32


def shuffle_blocks(image, index):
    rng = np.random.default_rng([SEED, int(index)])
    width = 256 // BLOCK
    tiles = image.reshape(width, BLOCK, width, BLOCK, 3).transpose(0, 2, 1, 3, 4)
    order = rng.permutation(width * width)
    return (tiles.reshape(-1, BLOCK, BLOCK, 3)[order]
            .reshape(tiles.shape).transpose(0, 2, 1, 3, 4).reshape(image.shape))


def mean_tokens(tokens):
    return tokens.float().mean(dim=1).cpu().numpy()


def encode_visible_patches(encoder, patches, positions):
    hidden_states = patches.index_select(1, positions)
    # Keep the original spatial positions for rotary embeddings in every layer.
    position_mask = positions.unsqueeze(0).expand(patches.shape[0], -1)
    for layer in encoder.layer:
        hidden_states = layer(hidden_states, position_mask=position_mask)[0]
    return encoder.layernorm(hidden_states)


def encode(model, processor, records, variants, *, layers=False, occlude=False, occlusion_grid=GRID):
    results = {}
    if occlude:
        crop_size = model.config.crop_size
        tile_size = crop_size // occlusion_grid
        patch_size = model.config.patch_size
        if crop_size % occlusion_grid or tile_size % patch_size or FRAMES != model.config.tubelet_size:
            raise ValueError("Occlusion requires patch-aligned tiles in a single tubelet")
        patches_per_side = tile_size // patch_size
        tile_ids = torch.arange(occlusion_grid ** 2, device="cuda").reshape(occlusion_grid, occlusion_grid)
        tile_ids = tile_ids.repeat_interleave(patches_per_side, 0).repeat_interleave(patches_per_side, 1).flatten()
        visible_positions = [torch.where(tile_ids != cell)[0] for cell in range(occlusion_grid ** 2)]
    for variant in variants:
        print(f"Encoding {variant}", flush=True)
        pooled = {}
        hooks = []
        if layers:
            def save_layer(name):
                def hook(_, __, output):
                    tokens = output[0] if isinstance(output, tuple) else output
                    pooled[name] = mean_tokens(tokens)
                return hook

            hooks.append(model.encoder.embeddings.register_forward_hook(save_layer("patch_projection")))
            for block in LAYER_BLOCKS:
                hooks.append(model.encoder.layer[block - 1].register_forward_hook(save_layer(f"block_{block}")))

        def get_image(record):
            index, receipt = record
            condition = variant if variant in ("high", "low") else "original"
            image = read_image(receipt, condition)
            return shuffle_blocks(image, index) if variant == "shuffled_blocks" else image

        try:
            with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
                pixels = pool.map(get_image, records)
                for start in range(0, len(records), BATCH_SIZE):
                    count = min(BATCH_SIZE, len(records) - start)
                    videos = [[next(pixels)] * FRAMES for _ in range(count)]
                    batch = processor(videos=videos, do_resize=False, do_center_crop=False,
                                      return_tensors="pt")["pixel_values_videos"]
                    batch = batch.to(device="cuda", dtype=torch.bfloat16)
                    tokens = model.encoder(pixel_values_videos=batch).last_hidden_state
                    if tokens.shape != (count, 256, 1408):
                        raise ValueError(f"Unexpected V-JEPA 2 token shape {tokens.shape}")
                    results.setdefault(variant, []).append(mean_tokens(tokens))
                    for key, values in pooled.items():
                        results.setdefault(key, []).append(values)
                    if occlude:
                        patches = model.encoder.embeddings(batch)
                        if start == 0:
                            positions = torch.arange(tile_ids.numel(), device=patches.device)
                            all_visible = encode_visible_patches(model.encoder, patches, positions)
                            torch.testing.assert_close(all_visible, tokens)
                        for cell, positions in enumerate(visible_positions):
                            visible = encode_visible_patches(model.encoder, patches, positions)
                            results.setdefault(f"cell_{cell}", []).append(mean_tokens(visible))
                    if (start + count) % 1024 == 0 or start + count == len(records):
                        print(f"  {start + count:,}/{len(records):,}", flush=True)
        finally:
            for hook in hooks:
                hook.remove()
    return {key: np.concatenate(values) for key, values in results.items()}


def load_encoder(spec):
    assets = (ROOT / "run/tribe/cache/huggingface/hub"
              / ("models--" + VIDEO_REPO.replace("/", "--")) / "snapshots" / spec["revision"])
    for name, digest in spec["files"].items():
        if sha256(assets / name) != digest:
            raise ValueError(f"V-JEPA 2 checkpoint checksum mismatch for {name}")
    trained = AutoModel.from_pretrained(assets, dtype=torch.bfloat16, attn_implementation="sdpa",
                                        local_files_only=True).cuda().eval()
    processor = AutoVideoProcessor.from_pretrained(assets, local_files_only=True, do_rescale=True)
    return trained, processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="check the encoder path on four images")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    CACHE.mkdir(parents=True, exist_ok=True)
    ids, clean, receipts, _, _ = fit_inputs()
    manifest = image_manifest(ids, receipts)
    if args.smoke:
        ids, clean, receipts = ids[:4], clean[:4], receipts[:4]
    records = list(zip(ids, receipts, strict=True))
    spec = MODELS[VIDEO_REPO]
    trained, processor = load_encoder(spec)
    features = encode(trained, processor, records, ["original"], layers=True)
    archive_rmse = float(np.sqrt(np.mean((features["original"] - clean) ** 2)))
    print(f"Previously cached clean embedding RMSE {archive_rmse:.6f}", flush=True)
    features.update(encode(trained, processor, records, ["high", "low", "shuffled_blocks"]))
    sample = np.sort(np.random.default_rng(SEED).choice(len(ids), min(len(ids), OCCLUSION_IMAGES), replace=False))
    examples = [records[i] for i in sample]
    masked = encode(trained, processor, examples, ["occlusion_clean"], occlude=True)
    np.testing.assert_allclose(masked.pop("occlusion_clean"), features["original"][sample], atol=0.002, rtol=0)
    config = trained.config
    del trained
    random = AutoModel.from_config(config, attn_implementation="sdpa").to("cuda", torch.bfloat16).eval()
    features.update(encode(random, processor, records, ["random_encoder"]))
    if not all(np.isfinite(values).all() for values in [*features.values(), *masked.values()]):
        raise ValueError("Non-finite V-JEPA 2 control features")
    if args.smoke:
        return
    archive = CACHE / "vjepa2_controls.npz"
    with atomic_output(archive, "wb") as handle:
        np.savez(handle, index=ids, occlusion_index=ids[sample], **features, **masked)
    with atomic_output(CACHE / "vjepa2_controls.json") as handle:
        json.dump(dict(revision=spec["revision"], preprocess="fit", image_manifest=manifest,
                       archive_sha256=sha256(archive), extraction_code_sha256=sha256(__file__),
                       previous_embedding_rmse=archive_rmse, seed=SEED, layers=LAYER_BLOCKS, occlusion_grid=GRID,
                       occlusion_method="drop_tile_input_tokens_before_attention", block_px=BLOCK,
                       dtype="bfloat16, float32 mean pooling", torch=str(torch.__version__),
                       transformers=transformers.__version__, gpu=torch.cuda.get_device_name()),
                  handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
