"""Evaluate the frozen dual-scale, arithmetic-layer pixel map at native size."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, read
from shared_protocol.data import load_manifest, load_mask
from shared_protocol.metrics import pixel_statistics_stream
from shared_protocol.protocol import SHOTS


GROUPS = [(k, s) for k in SHOTS for s in SEEDS]


def native_map(short, large, shape):
    up = cv2.resize(short, large.shape[::-1], interpolation=cv2.INTER_LINEAR)
    fused = .5*(up + large)
    return gaussian_filter(cv2.resize(fused, shape[::-1], interpolation=cv2.INTER_LINEAR), sigma=4)


def evaluate_category(category, output, data):
    target = output/f'{category}_pixel_auroc.csv'
    if target.is_file():
        return
    cv2.setNumThreads(1)
    items = load_manifest(category)['test']
    masks = [load_mask(item, data) for item in items]
    rows = []
    with threadpool_limits(1), np.load(output/f'{category}_448_maps.npz') as small, np.load(
            output/f'{category}_672_maps.npz') as large:
        keys = [f'map_{i:04d}' for i in range(len(items))]
        if set(keys) != set(small.files) or set(keys) != set(large.files):
            raise ValueError(f'Saved map count differs from official manifest for {category}')
        grids = [(small[k], large[k]) for k in keys]
        for i, (shots, seed) in enumerate(GROUPS):
            def pairs():
                for (left, right), mask in zip(grids, masks, strict=True):
                    yield native_map(left[i], right[i], mask.shape), mask
            auc = pixel_statistics_stream(pairs, optional_metrics=False)['pixel_auroc']
            baseline = read(ROOT/f'results/part2_dino/runs/{category}/{shots}shot_seed{seed}/metrics_reeval.json')
            rows.append(dict(category=category, shots=shots, seed=seed, part2_pixel_auroc=baseline['pixel_auroc'],
                             full_pixel_auroc=auc, n_test=len(items)))
            print(f'Pixel AUROC: {category}, {shots}-shot, seed {seed} completed', flush=True)
    tmp = target.with_suffix(f'.{os.getpid()}.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(target)
    print(f'Pixel AUROC: {category} completed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    result = args.out/'test'
    data = args.assets/'data/VisA_pytorch/1cls'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate_category, c, result, data) for c in CATEGORIES]
        for task in tasks:
            task.result()
    rows = pd.concat([pd.read_csv(result/f'{c}_pixel_auroc.csv') for c in CATEGORIES], ignore_index=True)
    rows.to_csv(result/'pixel_auroc.csv', index=False)
    cols = ['part2_pixel_auroc', 'full_pixel_auroc']
    macro = rows.groupby(['shots','seed'])[cols].mean().groupby('shots')[cols].agg(['mean','std'])
    macro.to_csv(result/'pixel_auroc_macro.csv')
    print(macro.to_string(), flush=True)


if __name__ == '__main__':
    main()
