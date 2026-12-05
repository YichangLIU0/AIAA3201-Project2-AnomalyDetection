"""Compare peak-pair and top-three-pair 3/7 pooling at P95 across VisA shot budgets."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import CLASSES, dino, run_category
from oneshot_p95_recall import extra_scores, weighted
from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, local_scores, normal_threshold, read
from shared_protocol.experiments import expected_references
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256, SHOTS, official_references, sha256


ALL_CLASSES = (*CATEGORIES, *CLASSES)
COUNTS = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']


def cached_grids(grid_root, category, shots):
    manifest = read(ROOT / f'shared_protocol/manifests/{category}.json')
    tests = manifest['test']
    calibration = manifest['calibration']
    samples = {'cal': [(path, 0, 0) for path in calibration],
               'test': [(item['path'], item['label'], int(
                   item['label'] and item['anomaly_pixels'] < 4 * (min(item['width'], item['height']) / 32)**2))
                        for item in tests]}
    rows = []
    for seed in SEEDS:
        key = Path(category) / f'{shots}shot_seed{seed}'
        record = read(ROOT / 'results/part3_dualscale/runs' / key / 'run.json')
        archive = grid_root / key / 'grids.npz'
        references = expected_references(manifest, shots, seed)
        if (record['test_paths'] != [item['path'] for item in tests]
                or record['calibration_paths'] != calibration
                or record['reference_paths'] != references
                or sha256(archive) != record['grids_sha256']):
            raise ValueError(f'Archive or metadata mismatch for {key}')
        with np.load(archive, allow_pickle=False) as grids:
            for split, items in samples.items():
                for index, (path, label, small) in enumerate(items):
                    grid = grids[f'{split}448_{index:04d}'].astype(np.float32)
                    glob, _, pair, _ = local_scores(grid)
                    rows.append(dict(category=category, seed=seed, ref='|'.join(references), path=path,
                                     split=split, label=label, small=small, global_score=glob, pair=pair,
                                     top3_pairs=extra_scores(grid)['top3_pairs']))
    return pd.DataFrame(rows)


def validate(frame, rows, category, shots):
    train = sorted(row['image'] for row in rows if row['object'] == category and row['split'] == 'train')
    test = sorted((Path(row['image']).name, int(row['label'] != 'normal'))
                  for row in rows if row['object'] == category and row['split'] == 'test')
    if (set(frame.category) != {category} or set(frame.seed) != set(SEEDS)
            or set(frame.split) != {'cal', 'test'} or frame.duplicated(['seed', 'path']).any()):
        raise ValueError(f'Invalid cached scores for {category} {shots}-shot')
    # Original six-class archives use the reformatted VisA filenames and directories.
    for seed, group in frame.groupby('seed'):
        refs, = group.ref.unique()
        actual_refs = [Path(path).name for path in refs.split('|')]
        expected_refs = [Path(path).name for path in official_references(train[20:], shots, seed)]
        actual_cal = sorted(Path(path).name for path in group.loc[group.split == 'cal', 'path'])
        actual_test = sorted((Path(row.path).name, row.label)
                             for row in group.loc[group.split == 'test'].itertuples())
        if (actual_refs != expected_refs or actual_cal != [Path(path).name for path in train[:20]]
                or actual_test != test):
            raise ValueError(f'Score cache split or reference mismatch for {category} {shots}-shot seed {seed}')


def predict(frame, shots, source):
    decisions = []
    for _, group in frame.groupby(['category', 'seed']):
        cal = group.split == 'cal'
        test = group.loc[~cal, ['category', 'seed', 'path', 'label', 'small']]
        for rule, branch in [('joint_3_7', 'pair'), ('joint_3_7_top3_pairs', 'top3_pairs')]:
            score = weighted(group, branch, .7)
            threshold = normal_threshold(score[cal])
            decisions.append(test.assign(shots=shots, rule=rule, threshold=threshold,
                                         score=score[~cal], alarm=score[~cal] > threshold, source=source))
    return pd.concat(decisions, ignore_index=True)


def summarize(predictions, out):
    rows = predictions.assign(normals=1-predictions.label, anomalies=predictions.label,
                              fp=predictions.alarm & (predictions.label == 0),
                              fn=~predictions.alarm & (predictions.label == 1),
                              small_fn=~predictions.alarm & (predictions.small == 1))
    rows.groupby(['shots', 'category', 'seed', 'rule', 'source'])[COUNTS].sum().to_csv(out / 'per_run.csv')
    totals = rows.groupby(['shots', 'rule'])[COUNTS].sum()
    totals = totals.assign(fpr=totals.fp / totals.normals, recall=1 - totals.fn / totals.anomalies,
                           small_recall=1 - totals.small_fn / totals.small)
    totals.to_csv(out / 'summary.csv')
    print(totals.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--grid-root', type=Path, help='Verified original VisA-six patch archives')
    parser.add_argument('--one-shot-cache', type=Path, help='Previously computed 1-shot per-category score CSVs')
    parser.add_argument('--shots', type=int, choices=SHOTS, nargs='+', default=SHOTS)
    parser.add_argument('--categories', choices=ALL_CLASSES, nargs='+', default=ALL_CLASSES)
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT / 'third_party/AnomalyDINO'
    data = dino.ROOT / 'data/VisA'
    split = data / 'split_csv/1cls.csv'
    if sha256(split) != OFFICIAL_SPLIT_SHA256:
        raise ValueError('Unexpected VisA split hash')
    with split.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    args.out.mkdir(parents=True, exist_ok=True)
    model = None
    predictions = []
    with threadpool_limits(1):
        for shots in dict.fromkeys(args.shots):
            for category in dict.fromkeys(args.categories):
                target = args.out / 'raw_scores' / f'{shots}shot_{category}.csv'
                if args.grid_root and category in CATEGORIES:
                    frame, source = cached_grids(args.grid_root, category, shots), 'verified_grids'
                elif shots == 1 and args.one_shot_cache:
                    cached = pd.read_csv(args.one_shot_cache / f'{category}_scores.csv')
                    frame, source = cached[cached.seed.isin(SEEDS)], 'cached_1shot'
                elif target.is_file():
                    frame, source = pd.read_csv(target), 'online_448'
                else:
                    if model is None:
                        weights = dino.ROOT / 'checkpoints/dinov2_vits14_pretrain.pth'
                        if sha256(weights) != 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9':
                            raise ValueError('Unexpected DINOv2 weights hash')
                        sys.path.insert(0, str(dino.UPSTREAM))
                        from src.utils import augment_image
                        model = dino.load_model()
                    np.random.seed(0)
                    torch.manual_seed(0)
                    frame = run_category(model, augment_image, rows, category, data, shots=shots,
                                         extra_scores=extra_scores)
                    source = 'online_448'
                    validate(frame, rows, category, shots)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix('.tmp')
                    frame.to_csv(temporary, index=False)
                    temporary.replace(target)
                validate(frame, rows, category, shots)
                predictions.append(predict(frame, shots, source))
                print(f'Finished {category} {shots}-shot ({source})', flush=True)
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(args.out / 'predictions.csv', index=False)
    summarize(all_predictions, args.out)


if __name__ == '__main__':
    main()
