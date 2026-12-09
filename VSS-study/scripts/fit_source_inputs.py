"""Load verified Fit responses and Canny scores for the MASSVIS comparison."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from extract_vjepa2 import FIT_PREPARED, clip_manifest_digest, first_frame, fit_archive
from run_experiment import ANNOTATIONS, CATEGORIES, FEATURES, PUBLISHED_PC, ROOT, VERTICES, write_csv
from stimulus_brain._io import read_json
from stimulus_brain._responses import read_response
from web.edge_density import canny_density
from web.massvis import RECOVERED, SELECTION_PATH, massvis_outputs


def fit_inputs(output, identity_path, embedding_provenance):
    selection = massvis_outputs(ROOT) / SELECTION_PATH
    population = sorted(read_json(selection)['rows'], key=lambda row: row['index'])
    annotation_path = ANNOTATIONS / 'source/annotations.csv'
    ratings_path = ANNOTATIONS / 'source/ratings.csv'
    annotations = pd.read_csv(annotation_path).set_index('image_id')
    ratings = pd.read_csv(ratings_path)
    assert ratings['response'].between(0, 100).all()
    ratings = ratings.groupby('image_id')['response'].agg(['size', 'mean'])
    legacy = pd.read_csv(identity_path).set_index('image_id')['stimulus_identity']
    assert annotations.index.is_unique and legacy.index.is_unique

    clips, response_path, run = fit_archive()
    recovery_path = selection.parents[1] / RECOVERED / '4259.json'
    recovery = read_json(recovery_path)
    records, pending, duplicates, missing, recoveries, clip_records = [], [], [], [], [], []
    first_by_hash = {}
    for row in population:
        index, digest = row['index'], row['sha256']
        key, image_id = str(index), f'{index}.png'
        first = first_by_hash.setdefault(digest, index)
        if first != index:
            duplicates.append(dict(image_id=image_id, retained_image_id=f'{first}.png',
                                   source_sha256=digest))
            continue

        clip = clips[key]
        source_digest = run['source_hashes'][key]
        if source_digest != digest:
            if (recovery['image_id'], recovery['original_sha256'], recovery['recovered_sha256']) != (
                    image_id, digest, source_digest):
                raise ValueError(f'Fit source checksum mismatch for {image_id}')
            recoveries.append(image_id)
        clip_record = (index, clip.path, clip.preparation['prepared_video_sha256'])
        clip_records.append(clip_record)

        absent = []
        if image_id not in annotations.index or pd.isna(annotations.at[image_id, PUBLISHED_PC]):
            absent.append('published_pc')
        if image_id not in ratings.index or ratings.at[image_id, 'size'] != 10:
            absent.append('ten_individual_ratings')
        response = run['responses'].get(key)
        if response is None:
            absent.append('fit_tribe_response')
        if absent:
            missing.append(dict(image_id=image_id, missing_inputs=','.join(absent)))
            continue

        annotation = annotations.loc[image_id]
        np.testing.assert_allclose(annotation[PUBLISHED_PC], ratings.at[image_id, 'mean'],
                                   atol=1e-9, rtol=0, err_msg=image_id)
        assert annotation['category'] in CATEGORIES
        assert annotation[list(FEATURES)].isin([0, 1]).all()
        if (response['preparation'] != clip.preparation
                or clip.preparation['image_box'] != clip.preparation['encoder_crop_box']):
            raise ValueError(f'TRIBE response or crop geometry differs from the Fit clip for {image_id}')
        records.append(dict(index=index, image_id=image_id, fit_source_sha256=source_digest,
                            observed_pc=annotation[PUBLISHED_PC], category=annotation['category'],
                            **annotation[list(FEATURES)].to_dict()))
        pending.append((clip_record, clip.preparation['encoder_crop_box'], response))

    if (embedding_provenance.get('resize_mode') != 'fit'
            or embedding_provenance['fit_clip_manifest_sha256'] != clip_manifest_digest(clip_records)):
        raise ValueError('V-JEPA 2 embeddings and TRIBE responses must use the same archived Fit clips.')
    write_csv('duplicate_exclusions.csv', pd.DataFrame(
        duplicates, columns=['image_id', 'retained_image_id', 'source_sha256']), output)

    def read_input(item):
        clip_record, (left, top, right, bottom), response = item
        rgb = first_frame(clip_record)[top:bottom, left:right]
        if rgb.shape != (256, 256, 3):
            raise ValueError(f'Unexpected Fit crop size for {clip_record[0]}')
        edge_density = canny_density(Image.fromarray(rgb).convert('L'))
        values, _ = read_response(response_path.parent, response)
        return edge_density, hashlib.sha256(rgb.tobytes()).hexdigest(), values[0]

    print(f'Verifying {len(records):,} Fit clips and responses and scoring Canny edges', flush=True)
    vertices = np.empty((len(records), VERTICES), dtype=np.float32)
    parents = {row['index']: row['index'] for row in records}
    first_seen = {}

    def identity(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (edge_density, render, onset) in enumerate(pool.map(read_input, pending)):
            row = records[i]
            index = row['index']
            row['edge_density'] = edge_density
            vertices[i] = onset
            keys = [('legacy', legacy.get(row['image_id'], row['image_id'])),
                    ('source', row['fit_source_sha256']), ('render', render)]
            for key in keys:
                low, high = sorted((identity(index), identity(first_seen.setdefault(key, index))))
                parents[high] = low
            if (i + 1) % 1000 == 0 or i + 1 == len(records):
                print(f'Verified {i + 1:,}/{len(records):,}', flush=True)

    frame = pd.DataFrame(records)
    frame['stimulus_identity'] = [f'{identity(index)}.png' for index in frame['index']]
    assert frame['image_id'].is_unique and frame['edge_density'].between(0, 1).all()
    assert len(population) == len(frame) + len(duplicates) + len(missing)
    inputs = [selection, annotation_path, ratings_path, identity_path, FIT_PREPARED, response_path,
              recovery_path]
    audit = dict(total=len(population), missing=missing, duplicates=duplicates,
                 recoveries=recoveries, inputs=inputs)
    return frame, vertices, audit
