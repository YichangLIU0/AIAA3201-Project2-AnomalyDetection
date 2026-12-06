"""Compute all mandatory §6.2 native-size pixel metrics (Pixel AUROC, Pixel AP, AUPRO@0.30) across 72 runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'methods/part3') not in sys.path:
    sys.path.insert(0, str(ROOT / 'methods/part3'))

from run_oneshot_pooling import CATEGORIES, SEEDS, read
from shared_protocol.data import load_manifest, load_mask
from shared_protocol.metrics import pixel_statistics_stream
from shared_protocol.protocol import SHOTS

GROUPS = [(k, s) for k in SHOTS for s in SEEDS]


def native_map(short: np.ndarray, large: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    up = cv2.resize(short, large.shape[::-1], interpolation=cv2.INTER_LINEAR)
    fused = 0.5 * (up + large)
    return gaussian_filter(cv2.resize(fused, shape[::-1], interpolation=cv2.INTER_LINEAR), sigma=4)


def evaluate_category(category: str, maps_dir: Path, out_dir: Path, data_dir: Path):
    target = out_dir / f'{category}_pixel_mandatory.csv'
    if target.is_file():
        print(f'Reusing cached {target.name}', flush=True)
        return
    cv2.setNumThreads(1)
    items = load_manifest(category)['test']
    masks = [load_mask(item, data_dir) for item in items]
    rows = []
    with threadpool_limits(1), np.load(maps_dir / f'{category}_448_maps.npz') as small, np.load(
            maps_dir / f'{category}_672_maps.npz') as large:
        keys = [f'map_{i:04d}' for i in range(len(items))]
        if set(keys) != set(small.files) or set(keys) != set(large.files):
            raise ValueError(f'Saved map count differs from official manifest for {category}')
        grids = [(small[k], large[k]) for k in keys]
        for i, (shots, seed) in enumerate(GROUPS):
            # Precompute native maps once per (shots, seed) to avoid running cv2.resize + gaussian_filter twice in 2-pass stream!
            native_maps = [native_map(left[i], right[i], mask.shape) for (left, right), mask in zip(grids, masks, strict=True)]
            stats = pixel_statistics_stream(lambda: zip(native_maps, masks), optional_metrics=True, pro_limit=0.30)
            del native_maps
            baseline = read(ROOT / f'results/part2_dino/runs/{category}/{shots}shot_seed{seed}/metrics_reeval.json')
            rows.append(dict(
                category=category, shots=shots, seed=seed, n_test=len(items),
                part2_pixel_auroc=baseline['pixel_auroc'],
                part2_pixel_ap=baseline['pixel_ap'],
                part2_aupro_03=baseline['aupro_03'],
                full_pixel_auroc=stats['pixel_auroc'],
                full_pixel_ap=stats['pixel_ap'],
                full_aupro_03=stats['aupro_03'],
            ))
            print(f'Pixel mandatory ({category}, {shots}-shot, seed {seed}): '
                  f'AUROC={stats["pixel_auroc"]:.4f} AP={stats["pixel_ap"]:.4f} AUPRO={stats["aupro_03"]:.4f}', flush=True)
    tmp = target.with_suffix(f'.{os.getpid()}.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--maps-dir', type=Path, default=ROOT / 'results/part3_full_stack_audit/test')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/part3_combination_grid/pixel_mandatory')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.assets / 'data/VisA_pytorch/1cls'

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate_category, c, args.maps_dir, args.out_dir, data_dir) for c in CATEGORIES]
        for t in tasks:
            t.result()

    rows = pd.concat([pd.read_csv(args.out_dir / f'{c}_pixel_mandatory.csv') for c in CATEGORIES], ignore_index=True)
    rows.to_csv(args.out_dir / 'pixel_mandatory_per_run.csv', index=False)

    # Verify exact parity with earlier pixel_auroc.csv
    prev = pd.read_csv(args.maps_dir / 'pixel_auroc.csv')
    merged = rows.merge(prev, on=['category', 'shots', 'seed'], suffixes=('', '_prev'))
    max_diff = float(np.max(np.abs(merged['full_pixel_auroc'] - merged['full_pixel_auroc_prev'])))
    if max_diff > 1e-12:
        raise ValueError(f'pixel_auroc mismatch vs previous run: {max_diff}')

    cols = ['part2_pixel_auroc', 'full_pixel_auroc', 'part2_pixel_ap', 'full_pixel_ap', 'part2_aupro_03', 'full_aupro_03']
    by_seed = rows.groupby(['shots', 'seed'])[cols].mean()
    macro_rows = []
    for sh, g in by_seed.groupby('shots'):
        rec = dict(shots=int(sh))
        for c in cols:
            rec[f'{c}_mean'] = float(g[c].mean())
            rec[f'{c}_sd'] = float(g[c].std(ddof=1))
            rec[f'{c}_pop_sd'] = float(g[c].std(ddof=0))
        macro_rows.append(rec)
    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(args.out_dir / 'pixel_mandatory_macro.csv', index=False)
    print(f'Max diff vs previous pixel_auroc.csv: {max_diff:.2e}')
    print(macro_df[['shots', 'part2_pixel_auroc_mean', 'full_pixel_auroc_mean',
                    'part2_pixel_ap_mean', 'full_pixel_ap_mean',
                    'part2_aupro_03_mean', 'full_aupro_03_mean']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
