"""Compare actual released GC-LDA scoring to the pinned Gradec reference methods."""
import argparse
import ast
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd

from stimulus_brain._decoder import GCLDATerms, decoder_assets
from stimulus_brain._io import sha256


def reference_function(path, digest, name, namespace, class_name=None):
    if sha256(path) != digest:
        raise ValueError(f"{path} does not match the pinned Gradec revision")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    scope = tree.body
    if class_name:
        scope = next(node.body for node in scope if isinstance(node, ast.ClassDef) and node.name == class_name)
    function = next(node for node in scope if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decode_source", type=Path, help="Gradec gradec/decode.py at the pinned commit")
    parser.add_argument("utils_source", type=Path, help="Gradec gradec/utils.py at the pinned commit")
    parser.add_argument("--decoder-cache", type=Path)
    args = parser.parse_args()
    assets = decoder_assets(args.decoder_cache)
    decoder = GCLDATerms(assets)

    # Extract the two upstream reference functions only. Their other imports are
    # for Gradec's fetcher and training stack. Supply the already checked assets.
    transform = reference_function(
        args.decode_source, "5d68a36eba3cdf8a8cfae8c7513db1e42bbf6fc0af1447b5814907146646dcc8",
        "transform", {"np": np, "pd": pd}, "GCLDADecoder",
    )
    with TemporaryDirectory() as temporary:
        paths = []
        with tarfile.open(assets["atlas"], "r:gz") as archive:
            for hemisphere in ("L", "R"):
                name = f"tpl-fsaverage_den-10k_hemi-{hemisphere}_desc-nomedialwall_dparc.label.gii"
                path = Path(temporary) / name
                with archive.extractfile(f"atlases/fsaverage/{name}") as handle:
                    path.write_bytes(handle.read())
                paths.append(path)
        remove_wall = reference_function(
            args.utils_source, "0b18b19931bab2f8118f87d56a0a52b6e30f75c4f78e7b1ba3e7eff677fe2b7c",
            "_rm_medial_wall", {"np": np, "nib": nib, "fetch_atlas": lambda *a, **kw: {"medial": paths},
                                "N_VERTICES_PH": {"fsaverage": {"10k": 10242}},
                                "N_VERTICES": {"fsaverage": {"10k": 18715}}},
        )
        left = np.linspace(-2, 3, 10242, dtype=np.float32)
        right = 5 + np.cos(np.linspace(0, 6, 10242, dtype=np.float32))
        kwargs = {"space": "fsaverage", "density": "10k"}
        masked_left, masked_right = remove_wall(left, right, join=False, **kwargs)
        assert len(masked_left) == 9354 and len(masked_right) == 9361
        np.testing.assert_array_equal(masked_left, left[decoder.mask[:10242]])
        np.testing.assert_array_equal(masked_right, right[decoder.mask[10242:]])
        masked = remove_wall(left, right, **kwargs).astype(np.float64)
        activation = ((masked - masked.mean()) / masked.std()).clip(min=0)

    reference = SimpleNamespace(maps_=decoder.maps, use_fetchers=False, model=SimpleNamespace(
        p_word_g_topic_=decoder.word_given_topic, vocabulary=decoder.vocabulary,
    ))
    expected = transform(reference, [activation], method="gclda")[0]
    values = np.stack([np.concatenate([left, right]), np.ones(20484), np.zeros(20484)]).astype(np.float32)
    actual = decoder.scores(values, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(expected.index, decoder.vocabulary)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    print(f"Gradec parity across {len(actual)} terms. Maximum absolute difference {max(abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()
