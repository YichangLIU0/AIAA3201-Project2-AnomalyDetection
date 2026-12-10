"""Freeze random-reference and matched-geometry VisA experiments, then extract DINO scores."""
import argparse
import csv
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from shared_protocol.data import load_manifest
from shared_protocol.protocol import (
    ANOMALYDINO_REVISION, CATEGORIES, MANIFEST_ROOT, OFFICIAL_SPLIT_SHA256, PACKAGE, ROOT, SEEDS, SHOTS, save_json, sha256,
)
from run_oneshot_pooling import read


EXTRA_CATEGORIES = ('macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4')
REFERENCE_SEEDS = (2026120601, 2026120602, 2026120603)
GROUPS = [(shots, seed) for shots in SHOTS for seed in SEEDS]
GEOMETRY_SIZE = 518
BASE_Q = .95
FULL_Q = .925


def revision(repository):
    return subprocess.check_output(['git', f'--git-dir={repository / ".git"}', 'rev-parse', 'HEAD'],
                                   text=True).strip()


def official_rows():
    split = PACKAGE / 'upstream/spot_diff_1cls.csv'
    if sha256(split) != OFFICIAL_SPLIT_SHA256:
        raise ValueError('VisA official split checksum mismatch')
    with split.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def freeze(assets, output):
    selection = ROOT / 'results/part3_full_stack_audit/selected.json'
    record = read(selection)
    if (record['method'], record['q'], record['selected_on'], record['check_used_for_selection'],
            record['dev_admissible']) != ('full', FULL_Q, 'development', False, True):
        raise ValueError('Full model does not match the recorded DEV selection')
    if sha256(selection.with_name('split_plan.json')) != record['split_sha256']:
        raise ValueError('DEV split checksum does not match the recorded selection')
    clip_checkpoint = assets / 'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth'
    clip_revision = revision(assets / 'third_party/AnomalyCLIP')
    plan = dict(
        official_split_sha256=OFFICIAL_SPLIT_SHA256,
        prior_dev_selection_sha256=sha256(selection),
        reference_seeds=list(REFERENCE_SEEDS),
        randomization='Python random.Random("visa-reference:<category>:<seed>").sample(sorted(pool), 8); '
                      '1/2/4/8-shot prefixes; independent draws; reuse paired references between methods',
        part2=dict(scales=[448], layers=[12], pooling='top-1%', final_quantile=BASE_Q),
        full=dict(scales=[448, 672], layers=[6, 12], layer_fusion='arithmetic mean',
                  pooling=[.3, .7], pooling_normalization_quantile=.95,
                  scale_fusion='equal mean after P95 normalization', final_quantile=FULL_Q),
        geometry=dict(size=GEOMETRY_SIZE, resize='PIL bicubic square, model-specific normalization',
                      dino='Part 2 with pinned random references', clip='upstream frozen zero-shot',
                      clip_revision=clip_revision, clip_backbone_sha256=sha256(assets/'checkpoints/ViT-L-14-336px.pt'),
                      clip_checkpoint_sha256=sha256(clip_checkpoint), clip_calibration_quantile=BASE_Q),
        metrics=['image_auroc', 'image_ap', 'fp', 'fn', 'small_fn', 'pixel_auroc', 'pixel_ap', 'aupro_03'],
        summary='All configurations, per-category and per-shot; category macro mean and sample SD across draws. '
                'Report both existing and matched geometry. No selection on CHECK or on any test scores.',
        categories={},
    )
    rows = official_rows()
    for category in (*CATEGORIES, *EXTRA_CATEGORIES):
        if category in CATEGORIES:
            manifest = load_manifest(category)
            cal, pool = manifest['calibration'], manifest['normal_training_pool']
            test = {sample['path'] for sample in manifest['test']}
            manifest_sha = sha256(MANIFEST_ROOT / f'{category}.json')
        else:
            subset = [row for row in rows if row['object'] == category]
            normal = sorted(row['image'] for row in subset if row['split'] == 'train' and row['label'] == 'normal')
            cal, pool = normal[:20], normal[20:]
            test = {row['image'] for row in subset if row['split'] == 'test'}
            manifest_sha = None
        draws = [random.Random(f'visa-reference:{category}:{seed}').sample(sorted(pool), 8)
                 for seed in REFERENCE_SEEDS]
        if len(set(cal)) != 20 or test.intersection((*pool, *cal)) or set(cal).intersection(pool):
            raise ValueError(f'Training, calibration and test paths are not disjoint: {category}')
        plan['categories'][category] = dict(calibration=cal, draws=draws, normal_pool_size=len(pool),
                                           test_count=len(test), manifest_sha256=manifest_sha)
    target = output / 'frozen_protocol.json'
    if target.exists():
        if read(target) != plan:
            raise ValueError('Frozen protocol differs from requested experiment')
    else:
        save_json(target, plan)
    print(f'Frozen protocol {sha256(target)} at {target}', flush=True)
    return plan


def inputs(assets, category, entry, rows):
    if category in CATEGORIES:
        data = assets / 'data/VisA_pytorch/1cls'
        manifest = load_manifest(category)
        if entry['manifest_sha256'] != sha256(MANIFEST_ROOT / f'{category}.json'):
            raise ValueError(f'Prepared manifest changed: {category}')
    else:
        data = assets / 'data/VisA'
        samples = []
        for row in sorted(rows, key=lambda value: value['image']):
            if row['object'] != category or row['split'] != 'test':
                continue
            with Image.open(data / row['image']) as image:
                width, height = image.size
            mask_path = row['mask'] if row['label'] != 'normal' else None
            pixels = 0
            if mask_path:
                with Image.open(data / mask_path) as mask:
                    if mask.size != (width, height):
                        raise ValueError(f'GT shape differs from input: {row["image"]}')
                    pixels = int(np.count_nonzero(np.asarray(mask)))
                if not pixels:
                    raise ValueError(f'Empty anomalous mask: {mask_path}')
            samples.append(dict(path=row['image'], label=int(mask_path is not None), mask=mask_path,
                                height=height, width=width, anomaly_pixels=pixels))
        manifest = dict(category=category, test=samples)
        paths = sorted({*entry['calibration'], *(path for draw in entry['draws'] for path in draw),
                        *(sample['path'] for sample in samples)})
        manifest['inventory'] = [dict(path=path, sha256=sha256(data/path)) for path in paths]
    hashes = {item['path']: item['sha256'] for item in manifest['inventory']}
    cal = {hashes[path] for path in entry['calibration']}
    refs = {hashes[path] for draw in entry['draws'] for path in draw}
    test = {hashes[sample['path']] for sample in manifest['test']}
    if cal & refs or cal & test or refs & test or len(manifest['test']) != entry['test_count']:
        raise ValueError(f'Calibration, reference or official test content overlaps in {category}')
    if any(len({hashes[path] for path in draw}) != len(draw) for draw in entry['draws']):
        raise ValueError(f'Identical reference content within a draw in {category}')
    return data, manifest


def square(image):
    size = (GEOMETRY_SIZE, GEOMETRY_SIZE)
    return np.asarray(image.resize(size, Image.Resampling.BICUBIC))


def score_category(category, data, manifest, entry, model, mask_model, directory, augment, top1):
    import torch
    from run_full_fusion_stack import CombinedBank, dino, extract, pair_score, project_mask

    scale = model.smaller_edge_size
    path = directory / f'{category}_{scale}.npz'
    table = path.with_suffix('.csv')
    if path.is_file() and table.is_file():
        return
    geometry = scale == GEOMETRY_SIZE
    if geometry:
        native_augment = augment

        def augment(rgb):
            return [square(Image.fromarray(view)) for view in native_augment(rgb)]

    cv2.setNumThreads(1)
    np.random.seed(0)
    bank = CombinedBank(model, data, manifest, augment, None, nested_draws=entry['draws'])
    print(f'{category} {scale}: reference banks ready', flush=True)
    queries = []
    sample_paths = [*entry['calibration'], *(sample['path'] for sample in manifest['test'])]
    mask_path = directory/f'{category}_448_masks.npz'
    if scale == 672 and mask_path.is_file():
        with np.load(mask_path, allow_pickle=False) as masks:
            for index, rel in enumerate(sample_paths):
                shape = tuple(masks['shapes'][index])
                smaller_mask = masks[f'mask_{index}']
                mid, last, large_shape = extract(model, dino.read_rgb(data/rel))
                queries.append((rel, mid, last, large_shape, project_mask(smaller_mask, shape, large_shape)))
    else:
        for rel in sample_paths:
            if geometry:
                with Image.open(data/rel) as image:
                    rgb = square(image.convert('RGB'))
            else:
                rgb = dino.read_rgb(data/rel)
            mid, last, shape = extract(mask_model, rgb)
            mask = mask_model.compute_background_mask(last, shape, threshold=10, masking_type=True).reshape(-1)
            if model is not mask_model:
                mid, last, target = extract(model, rgb)
                mask, shape = project_mask(mask, shape, target), target
            queries.append((rel, mid, last, shape, mask))
        if scale == 448:
            np.savez(mask_path.with_suffix('.tmp.npz'), shapes=np.array([row[3] for row in queries]),
                     **{f'mask_{i}': row[4] for i, row in enumerate(queries)})
            mask_path.with_suffix('.tmp.npz').replace(mask_path)
    print(f'{category} {scale}: extracted {len(queries)} query features', flush=True)
    torch.cuda.empty_cache()
    last_maps = bank.layer_distances(queries, 1, 'frozen supplement', category, scale)
    mid_maps = None if geometry else bank.layer_distances(queries, 0, 'frozen supplement', category, scale)
    scores, grids = [], {}
    for i, (sample, last) in enumerate(zip(sample_paths, last_maps, strict=True)):
        fused = .5*(last + mid_maps[i]) if mid_maps is not None else None
        for group, (shots, seed) in enumerate(GROUPS):
            row = dict(category=category, scale=scale, shots=shots, seed=seed, path=sample,
                       split='cal' if i < 20 else 'test', last_top1=float(top1(last[group].ravel())))
            if fused is not None:
                row.update(arithmetic_top1=float(top1(fused[group].ravel())), arithmetic_pair=pair_score(fused[group]))
            scores.append(row)
        if i >= 20:
            grids[f'last_{i-20:04d}'] = last if scale != 672 else np.empty(0, dtype=np.float32)
            if fused is not None:
                grids[f'fused_{i-20:04d}'] = fused
    np.savez(path.with_suffix('.tmp.npz'), **grids)
    path.with_suffix('.tmp.npz').replace(path)
    pd.DataFrame(scores).to_csv(table.with_suffix('.tmp.csv'), index=False)
    table.with_suffix('.tmp.csv').replace(table)
    save_json(path.with_name(f'{path.stem}_precision.json'), dict(max_fp32_audit_error=bank.max_audit_error))
    torch.cuda.empty_cache()
    print(f'{category} {scale}: completed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('freeze', 'core', 'geometry', 'extra'), required=True)
    args = parser.parse_args()
    assets = args.assets.resolve()
    if args.phase == 'freeze':
        freeze(assets, args.out)
        return
    import torch
    from run_full_fusion_stack import DINOV2_REVISION, WEIGHTS, dino
    from threadpoolctl import threadpool_limits

    protocol_path = args.out/'frozen_protocol.json'
    plan = read(protocol_path)
    if plan != freeze(assets, args.out):
        raise ValueError('Evaluation plan differs from the frozen plan')
    dino.ROOT, dino.UPSTREAM = assets, assets/'third_party/AnomalyDINO'
    if (sha256(assets/'checkpoints/dinov2_vits14_pretrain.pth') != WEIGHTS
            or revision(dino.UPSTREAM) != ANOMALYDINO_REVISION
            or revision(assets/'third_party/dinov2') != DINOV2_REVISION):
        raise ValueError('Unexpected DINO weights or upstream revision')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(0)
    torch.set_num_threads(1)
    scales = (GEOMETRY_SIZE,) if args.phase == 'geometry' else (448, 672)
    models = []
    for size in scales:
        dino.RESOLUTION = size
        models.append(dino.load_model())
    augment, _, top1 = dino.import_upstream()
    directory = args.out/args.phase
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory/'environment.json', dict(protocol_sha256=sha256(protocol_path), dino_weights=WEIGHTS,
                                                gpu=torch.cuda.get_device_name(), torch=torch.__version__))
    rows = official_rows()
    categories = EXTRA_CATEGORIES if args.phase == 'extra' else CATEGORIES
    with threadpool_limits(1):
        for category in categories:
            entry = plan['categories'][category]
            data, manifest = inputs(assets, category, entry, rows)
            for model in models:
                score_category(category, data, manifest, entry, model, models[0], directory, augment, top1)


if __name__ == '__main__':
    main()
