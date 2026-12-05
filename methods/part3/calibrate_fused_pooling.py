"""Evaluate fixed 1-shot pooling scores with an expanded normal-only calibration set."""
import argparse
import math
import random
from pathlib import Path

import numpy as np

from run_dualscale import Branches, fuse_grids, load_models, project_mask, rdo
from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, local_scores, read, write_csv
from shared_protocol.data import load_manifest
from shared_protocol.experiments import expected_references
from shared_protocol.protocol import save_json, sha256


RULES = ('weighted_pair_70', 'fuse_joint')
WEIGHT_HASH = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'


def score_branches(grid448, grid672):
    # Apply the same quantization as the original test distance archives.
    grid448 = grid448.astype(np.float16).astype(np.float32)
    grid672 = grid672.astype(np.float16).astype(np.float32)
    fused = fuse_grids(grid448, grid672)
    return np.array([
        np.asarray(local_scores(grid))[[0, 2]] for grid in (grid448, fused)
    ])


def image_scores(branches, normalizers):
    normalized = branches / normalizers
    return np.stack((normalized[:, 0] @ [0.3, 0.7], normalized[:, 1].max(axis=1)), axis=1)


def tail_threshold(scores):
    rank = math.ceil(0.95 * (len(scores) + 1))
    return float(np.sort(scores)[rank - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--grid-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    args = parser.parse_args()
    categories = list(dict.fromkeys(args.categories))
    rdo.ROOT = args.assets.resolve()
    rdo.UPSTREAM = rdo.ROOT / 'third_party/AnomalyDINO'
    data_root = rdo.ROOT / 'data/VisA_pytorch/1cls'
    if sha256(rdo.ROOT / 'checkpoints/dinov2_vits14_pretrain.pth') != WEIGHT_HASH:
        raise ValueError('DINOv2 checkpoint hash mismatch')

    splits = {}
    for category in categories:
        manifest = load_manifest(category)
        references = {seed: expected_references(manifest, 1, seed) for seed in SEEDS}
        reserved = set(manifest['calibration']).union(*references.values())
        pool = sorted(set(manifest['normal_training_pool']) - reserved)
        extra = random.Random(20261204).sample(pool, 100)
        splits[category] = dict(original=manifest['calibration'], extended=extra, references=references)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / 'calibration_split.json', dict(sample_seed=20261204, alpha=0.05,
              normalization='fixed original 20 cached normal grids', categories=splits))

    import torch
    from threadpoolctl import threadpool_limits

    models = load_models()
    tools = rdo.import_upstream()
    rows, calibration_rows = [], []
    with threadpool_limits(1):
        for category in categories:
            split = splits[category]
            manifest = load_manifest(category)
            branches = {seed: Branches(models, tools, [data_root / ref for ref in split['references'][seed]])
                        for seed in SEEDS}
            live = {seed: [] for seed in SEEDS}
            np.random.seed(0)
            for path in split['original'] + split['extended']:
                image = rdo.read_rgb(data_root / path)
                f4, mask, g4 = rdo.extract(models[0], image, masking=True)
                f6, _, g6 = rdo.extract(models[1], image, masking=False)
                mask6 = project_mask(mask, g4, g6)
                for seed, bank in branches.items():
                    d4 = rdo.patch_distances(bank.nn448, f4, mask, g4)
                    d6 = rdo.patch_distances(bank.nn672, f6, mask6, g6)
                    live[seed].append(score_branches(d4, d6))

            items = manifest['test']
            labels = np.array([item['label'] == 1 for item in items])
            small = np.array([item['label'] == 1 and
                              item['anomaly_pixels'] < 4 * (min(item['width'], item['height']) / 32) ** 2
                              for item in items])
            for seed in SEEDS:
                key = Path(category) / f'1shot_seed{seed}'
                record = read(ROOT / 'results/part3_dualscale/runs' / key / 'run.json')
                cache = args.grid_root / key / 'grids.npz'
                if (record['test_paths'] != [item['path'] for item in items]
                        or record['reference_paths'] != split['references'][seed]
                        or record['calibration_paths'] != split['original']
                        or record['grids_sha256'] != sha256(cache)):
                    raise ValueError(f'Cache and manifest mismatch for {key}')
                with np.load(cache, allow_pickle=False) as archive:
                    def read_grids(prefix, n):
                        return np.array([score_branches(archive[f'{prefix}448_{i:04d}'],
                                                        archive[f'{prefix}672_{i:04d}']) for i in range(n)])

                    original = read_grids('cal', 20)
                    test = read_grids('test', len(items))
                normalizers = np.quantile(original, 0.95, axis=0)
                cached_scores = image_scores(original, normalizers)
                live_scores = image_scores(np.array(live[seed]), normalizers)
                test_scores = image_scores(test, normalizers)
                for i, method in enumerate(RULES):
                    drift = np.max(np.abs(live_scores[:20, i] - cached_scores[:, i]))
                    for path, score in zip(split['extended'], live_scores[20:, i]):
                        calibration_rows.append(dict(category=category, seed=seed, method=method,
                                                     path=path, score=float(score)))
                    for n, cal in [(20, cached_scores[:, i]), (100, live_scores[20:, i])]:
                        threshold = tail_threshold(cal)
                        alarms = test_scores[:, i] > threshold
                        rows.append(dict(category=category, seed=seed, method=method, n_cal=n,
                                         threshold=threshold, normals=int((~labels).sum()),
                                         small=int(small.sum()), fp=int((~labels & alarms).sum()),
                                         small_fn=int((small & ~alarms).sum()),
                                         larger_fn=int((labels & ~small & ~alarms).sum()),
                                         max_old_cal_score_drift=float(drift)))
            print(f'Finished {category} on {torch.cuda.get_device_name(0)}', flush=True)

    write_csv(args.out / 'per_run.csv', rows)
    write_csv(args.out / 'calibration_scores.csv', calibration_rows)
    summary = []
    for method in RULES:
        for n in (20, 100):
            group = [row for row in rows if row['method'] == method and row['n_cal'] == n]
            counts = {k: sum(row[k] for row in group) for k in ('normals', 'fp', 'small_fn', 'larger_fn')}
            summary.append(dict(method=method, n_cal=n, **counts,
                                fpr_pct=round(100 * counts['fp'] / counts['normals'], 2)))
    write_csv(args.out / 'summary.csv', summary)


if __name__ == '__main__':
    main()
