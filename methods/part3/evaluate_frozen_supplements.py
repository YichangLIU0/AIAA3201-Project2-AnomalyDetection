"""Evaluate every frozen VisA run, using only training normals for numerical cutoffs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import sleep

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from evaluate_full_fusion_stack import score as full_score
from run_frozen_supplements import (
    BASE_Q, CATEGORIES, EXTRA_CATEGORIES, FULL_Q, GEOMETRY_SIZE, GROUPS, ROOT, inputs, official_rows, read,
)
from shared_protocol.data import load_mask
from shared_protocol.metrics import pixel_statistics_stream
from shared_protocol.protocol import sha256


IMAGE_METRICS = ['image_auroc', 'image_ap', 'fpr', 'fnr', 'small_fnr']
PIXEL_METRICS = ['pixel_auroc', 'pixel_ap', 'aupro_03']
COUNTS = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']
IDENTITY = ['category', 'shots', 'seed', 'path', 'split']


def image_stats(scores, calibration, samples, q):
    if len(calibration) != 20 or not np.isfinite(calibration).all() or not np.isfinite(scores).all():
        raise ValueError('Expected finite scores including exactly 20 normal calibration images')
    cutoff = float(np.quantile(calibration, q, method='linear'))
    alarms = scores > cutoff
    labels = np.array([s['label'] for s in samples], dtype=bool)
    small = np.array([s['label'] and s['anomaly_pixels'] < 4*(min(s['height'], s['width'])/32)**2
                      for s in samples], dtype=bool)
    result = dict(image_auroc=roc_auc_score(labels, scores), image_ap=average_precision_score(labels, scores),
                  fp=int((alarms & ~labels).sum()), fn=int((~alarms & labels).sum()),
                  small_fn=int((~alarms & small).sum()), normals=int((~labels).sum()),
                  anomalies=int(labels.sum()), small=int(small.sum()), q=q, cutoff=cutoff)
    decisions = pd.DataFrame(dict(path=[s['path'] for s in samples], label=labels, small=small,
                                  score=scores, alarm=alarms, cutoff=cutoff))
    return result, decisions


def write_csv(frame, path):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def get_scores(directory, category, scales):
    if len(scales) == 1:
        return pd.read_csv(directory/f'{category}_{scales[0]}.csv')
    left, right = [pd.read_csv(directory/f'{category}_{scale}.csv') for scale in scales]
    merged = left.merge(right, on=IDENTITY, suffixes=('_448', '_672'), validate='one_to_one')
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError(f'Missing paired scales for {category}')
    return merged


def native_scores(grid, mask):
    resized = cv2.resize(grid, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(resized, (33, 33), 4, borderType=cv2.BORDER_REFLECT)


def pixels_by_group(directory, category, scales, samples, data, methods, progress):
    shapes = [(sample['height'], sample['width']) for sample in samples]
    masks = [np.packbits(load_mask(sample, data), axis=None) for sample in samples]
    with np.load(directory/f'{category}_{scales[0]}.npz', allow_pickle=False) as archive:
        baseline = [archive[f'last_{i:04d}'] for i in range(len(samples))]
        fused = None
        if len(scales) > 1:
            with np.load(directory/f'{category}_{scales[1]}.npz', allow_pickle=False) as large:
                fused = []
                for i in range(len(masks)):
                    left, right = archive[f'fused_{i:04d}'], large[f'fused_{i:04d}']
                    output_size = (right.shape[-1], right.shape[-2])
                    projected = [cv2.resize(grid, output_size, interpolation=cv2.INTER_LINEAR)
                                 for grid in left]
                    fused.append(.5*(np.stack(projected) + right))
    rows = pd.read_csv(progress).to_dict('records') if progress.is_file() else []
    for row in rows:
        row.setdefault('smoothing_backend', 'scipy_ndimage')
    completed = {(row['method'], row['shots'], row['seed']) for row in rows}
    for method in methods:
        grids = fused if method == 'full' else baseline
        for group, (shots, seed) in enumerate(GROUPS):
            if (method, shots, seed) in completed:
                continue
            def pairs():
                for grid, packed, shape in zip(grids, masks, shapes, strict=True):
                    mask = np.unpackbits(packed, count=shape[0]*shape[1]).reshape(shape).view(bool)
                    yield native_scores(grid[group], mask), mask

            metrics = pixel_statistics_stream(pairs, background_chunk_pixels=16_000_000)
            rows.append(dict(method=method, category=category, shots=shots, seed=seed,
                             smoothing_backend='opencv', **metrics))
            write_csv(pd.DataFrame(rows), progress)
            print(f'{directory.name} {category} {method} {shots}-shot draw {seed}: pixel metrics complete', flush=True)
    return pd.DataFrame(rows)


def evaluate_category(assets, out, phase, category, entry, with_pixels):
    cv2.setNumThreads(1)
    directory = out/phase
    scales = (GEOMETRY_SIZE,) if phase == 'geometry' else (448, 672)
    metrics_path = directory/f'{category}_image_metrics.csv'
    pixel_path = directory/f'{category}_pixel_metrics.csv'
    methods = ('dino_518_square',) if phase == 'geometry' else ('part2', 'full')
    data, manifest = inputs(assets, category, entry, official_rows() if phase == 'extra' else [])
    samples = manifest['test']
    with threadpool_limits(1):
        if not metrics_path.is_file():
            frame = get_scores(directory, category, scales)
            counts, decisions = [], []
            for (shots, seed), subset in frame.groupby(['shots', 'seed']):
                is_cal = subset.split.eq('cal')
                if (list(subset.loc[~is_cal, 'path']) != [s['path'] for s in samples]
                        or list(subset.loc[is_cal, 'path']) != entry['calibration']):
                    raise ValueError(f'Image scores differ from the frozen calibration and test lists: {category}')
                for method in methods:
                    scores = (full_score(subset, 'arithmetic', scales, True, is_cal) if method == 'full'
                              else subset['last_top1_448' if method == 'part2' else 'last_top1'].to_numpy())
                    stats, items = image_stats(scores[~is_cal], scores[is_cal], samples,
                                               FULL_Q if method == 'full' else BASE_Q)
                    key = dict(method=method, category=category, shots=shots, seed=seed)
                    counts.append(dict(**key, **stats))
                    decisions.append(items.assign(**key))
            if len(counts) != len(GROUPS)*len(methods):
                raise ValueError(f'Missing frozen runs: {category}')
            write_csv(pd.concat(decisions, ignore_index=True), directory/f'{category}_decisions.csv')
            write_csv(pd.DataFrame(counts), metrics_path)
            print(f'{phase} {category}: all image metrics complete', flush=True)
        if with_pixels and not pixel_path.is_file():
            progress = directory/f'{category}_pixel_progress.csv'
            write_csv(pixels_by_group(directory, category, scales, samples, data, methods, progress), pixel_path)


def archived_clip(assets, plan):
    results = []
    for category in CATEGORIES:
        archive = ROOT / f'results/part2_anomalyclip/runs/{category}/zero_shot_seed0'
        run, metrics = (read(archive/name) for name in ('run.json', 'metrics_reeval.json'))
        setup, entry = run['run_config'], plan['categories'][category]
        if (run['manifest_sha256'] != entry['manifest_sha256'] or run['reference_paths'] or run['integration_only']
                or setup['input_resolution'] != GEOMETRY_SIZE or 'bicubic squash' not in setup['input_preprocessing']
                or setup['upstream_commit'] != plan['geometry']['clip_revision']
                or setup['backbone_sha256'] != plan['geometry']['clip_backbone_sha256']
                or setup['checkpoint_sha256'] != plan['geometry']['clip_checkpoint_sha256']
                or run['calibration_paths'] != entry['calibration'] or metrics['status'] != 'success'):
            raise ValueError(f'Archived AnomalyCLIP does not match the frozen geometry protocol: {category}')
        _, manifest = inputs(assets, category, entry, [])
        if [item['path'] for item in run['test']] != [item['path'] for item in manifest['test']]:
            raise ValueError(f'Archived AnomalyCLIP and DINO test lists differ: {category}')
        stats, _ = image_stats(np.array([item['score'] for item in run['test']]), np.array(run['calibration_scores']),
                               manifest['test'], BASE_Q)
        if not all(np.isclose(stats[k], metrics[k]) for k in ('image_auroc', 'image_ap')) or not np.isclose(
                stats['cutoff'], metrics['image_threshold']):
            raise ValueError(f'Archived AnomalyCLIP image statistics do not reproduce: {category}')
        results.append(dict(category=category, method='clip_518_square', shots=0, seed=0, **stats,
                            **{metric: metrics[metric] for metric in PIXEL_METRICS}))
    return pd.DataFrame(results)


def summarize(frame):
    frame = frame.assign(fpr=frame.fp/frame.normals, fnr=frame.fn/frame.anomalies,
                         small_fnr=frame.small_fn/frame.small)
    metrics = IMAGE_METRICS + [m for m in PIXEL_METRICS if m in frame]
    # Each draw weights categories equally. Pooled error counts are reported separately.
    by_seed = frame.groupby(['method', 'shots', 'seed'], as_index=False)[metrics].mean()
    macro = by_seed.groupby(['method', 'shots'])[metrics].agg(['mean', 'std'])
    macro.columns = ['_'.join(columns) for columns in macro.columns]
    return by_seed, macro.reset_index(), frame.groupby(['method', 'shots'], as_index=False)[COUNTS].sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--phase', choices=('core', 'geometry', 'extra', 'all'), default='all')
    parser.add_argument('--image-only', action='store_true')
    parser.add_argument('--follow', action='store_true', help='wait for the frozen score artifacts to appear')
    args = parser.parse_args()
    protocol = args.out/'frozen_protocol.json'
    plan = read(protocol)
    phases = ('core', 'geometry', 'extra') if args.phase == 'all' else (args.phase,)
    extensions = ('csv',) if args.image_only else ('csv', 'npz')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {(phase, category) for phase in phases
                   for category in (EXTRA_CATEGORIES if phase == 'extra' else CATEGORIES)}
        active = {}
        while pending or active:
            for unit in sorted(pending):
                phase, category = unit
                scales = (GEOMETRY_SIZE,) if phase == 'geometry' else (448, 672)
                directory = args.out/phase
                ready = all((directory/f'{category}_{scale}.{ext}').is_file()
                            for scale in scales for ext in extensions)
                if not ready:
                    if args.follow:
                        continue
                    raise FileNotFoundError(f'Score artifacts are incomplete for {phase} {category}')
                if read(directory/'environment.json')['protocol_sha256'] != sha256(protocol):
                    raise ValueError(f'Extraction protocol mismatch in {phase}')
                active[unit] = pool.submit(evaluate_category, args.assets.resolve(), args.out, phase, category,
                                           plan['categories'][category], not args.image_only)
                pending.remove(unit)
            for unit in [unit for unit, task in active.items() if task.done()]:
                active.pop(unit).result()
            if pending or active:
                sleep(5)
    for phase in phases:
        directory = args.out/phase
        categories = EXTRA_CATEGORIES if phase == 'extra' else CATEGORIES
        frame = pd.concat([pd.read_csv(directory/f'{c}_image_metrics.csv') for c in categories], ignore_index=True)
        if not args.image_only:
            pixels = pd.concat([pd.read_csv(directory/f'{c}_pixel_metrics.csv') for c in categories], ignore_index=True)
            frame = frame.merge(pixels, on=['category', 'method', 'shots', 'seed'], validate='one_to_one')
        if phase == 'geometry':
            clip_frame = archived_clip(args.assets.resolve(), plan)
            if args.image_only:
                clip_frame = clip_frame.drop(columns=list(PIXEL_METRICS))
            frame = pd.concat([frame, clip_frame], ignore_index=True)
        write_csv(frame, directory/'per_run.csv')
        for name, table in zip(('macro_by_draw', 'macro_by_shot', 'pooled_counts'), summarize(frame), strict=True):
            write_csv(table, directory/f'{name}.csv')
        print(f'{phase}: {len(frame)} run rows verified and summarized', flush=True)


if __name__ == '__main__':
    main()
