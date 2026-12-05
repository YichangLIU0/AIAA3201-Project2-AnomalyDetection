"""Evaluate a fixed foreground-boundary penalty on saved one-shot patch grids."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from oneshot_brightness import evaluate
from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, local_scores, read


BOUNDARY_WEIGHT = 0.75


def score(grid):
    grid = grid.astype(np.float32)
    # Masked cells were stored as zeros in these archives.
    foreground = (grid > 0).astype(np.uint8)
    interior = cv2.erode(foreground, np.ones((3, 3), dtype=np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    global_score, _, original_pair, _ = local_scores(grid)
    best_penalized = 0.0
    raw_peak_touches_boundary = False
    best = -1.0
    for values, core in ((grid, interior), (grid.T, interior.T)):
        pair_scores = (values[:, :-1] + values[:, 1:]) / 2
        touches_boundary = ~(core[:, :-1] & core[:, 1:])
        index = np.unravel_index(pair_scores.argmax(), pair_scores.shape)
        if pair_scores[index] > best:
            best = pair_scores[index]
            raw_peak_touches_boundary = bool(touches_boundary[index])
        weights = np.where(touches_boundary, BOUNDARY_WEIGHT, 1.0)
        best_penalized = max(best_penalized, (pair_scores * weights).max())
    return global_score, original_pair, best_penalized, raw_peak_touches_boundary


def load_run(category, seed, grid_root):
    key = Path(category) / f'1shot_seed{seed}'
    record = read(ROOT / 'results/part3_dualscale/runs' / key / 'run.json')
    manifest = read(ROOT / f'shared_protocol/manifests/{category}.json')
    data = grid_root / key / 'grids.npz'
    tests = manifest['test']
    if (hashlib.sha256(data.read_bytes()).hexdigest() != record['grids_sha256']
            or [item['path'] for item in tests] != record['test_paths']
            or manifest['calibration'] != record['calibration_paths']):
        raise ValueError(f'Grid archive or manifest mismatch for {key}')
    samples = {
        'cal': [(path, False, False) for path in record['calibration_paths']],
        'test': [(item['path'], bool(item['label']), bool(item['label']) and
                  item['anomaly_pixels'] < 4 * (min(item['width'], item['height']) / 32)**2)
                 for item in tests],
    }
    result = []
    with np.load(data, allow_pickle=False) as archive:
        for split, items in samples.items():
            for index, (path, label, small) in enumerate(items):
                global_score, pair, penalized, boundary = score(archive[f'{split}448_{index:04d}'])
                for rule, pair_score in (('baseline', pair), ('boundary_penalty', penalized)):
                    result.append(dict(category=category, seed=seed, path=path, split=split, label=int(label),
                                       small=int(small), rule=rule, global_score=global_score, pair=pair_score,
                                       raw_peak_touches_boundary=int(boundary)))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    frames = [load_run(category, seed, args.grid_root) for category in CATEGORIES for seed in SEEDS]
    evaluate(pd.concat(frames, ignore_index=True), args.out)


if __name__ == '__main__':
    main()
