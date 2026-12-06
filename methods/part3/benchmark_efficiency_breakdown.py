"""Benchmark §6.2 mandatory efficiency breakdown: feature time, scoring time, peak GPU memory, and memory-bank size."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'methods/part3') not in sys.path:
    sys.path.insert(0, str(ROOT / 'methods/part3'))

from audit_joint_37 import dino, pair_score
from evaluate_full_fusion_pixels import native_map
from run_dualscale import project_mask
from run_full_fusion_stack import extract
from run_oneshot_pooling import normal_threshold, read
from shared_protocol.data import load_manifest
from shared_protocol.experiments import expected_references
from shared_protocol.protocol import SHOTS


RULES = ('part2', 'only_3_7', 'fast_448', 'full_dual')


def build_banks(models, data, refs, augment, rule):
    views = [img for ref in refs for img in augment(dino.read_rgb(data / ref))]
    if rule in ('part2', 'only_3_7'):
        arr = np.concatenate([dino.extract(models[0], rgb, False)[0] for rgb in views]).astype(np.float32, copy=False)
        patches = int(arr.shape[0])
        bank_bytes = int(arr.nbytes)
        return [dino.NearestNeighbour(arr)], patches, bank_bytes
    if rule == 'fast_448':
        layers = [extract(models[0], rgb) for rgb in views]
        arrs = [np.concatenate([l[i] for l in layers]).astype(np.float32, copy=False) for i in (0, 1)]
        patches = sum(int(a.shape[0]) for a in arrs)
        bank_bytes = sum(int(a.nbytes) for a in arrs)
        return [[dino.NearestNeighbour(a) for a in arrs]], patches, bank_bytes
    if rule == 'full_dual':
        banks = []
        patches, bank_bytes = 0, 0
        for m in models:
            layers = [extract(m, rgb) for rgb in views]
            arrs = [np.concatenate([l[i] for l in layers]).astype(np.float32, copy=False) for i in (0, 1)]
            patches += sum(int(a.shape[0]) for a in arrs)
            bank_bytes += sum(int(a.nbytes) for a in arrs)
            banks.append([dino.NearestNeighbour(a) for a in arrs])
        return banks, patches, bank_bytes
    raise ValueError(rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--audit-dir', type=Path, default=ROOT / 'results/part3_full_stack_audit')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/part3_combination_grid/efficiency')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT / 'third_party/AnomalyDINO'
    data = dino.ROOT / 'data/VisA_pytorch/1cls'
    sys.path.insert(0, str(dino.UPSTREAM))
    augment, heatmap, top = dino.import_upstream()
    frozen_q = read(args.audit_dir / 'selected.json')['q']

    rows = []
    with threadpool_limits(1):
        for rule in RULES:
            dino.RESOLUTION = 448
            models = [dino.load_model()]
            if rule == 'full_dual':
                dino.RESOLUTION = 672
                models.append(dino.load_model())

            for category in ('candle', 'pipe_fryum'):
                manifest = load_manifest(category)
                test_paths = [x['path'] for x in manifest['test']]
                samples = [test_paths[i] for i in np.linspace(0, len(test_paths) - 1, 6, dtype=int)]
                scores_tables = [pd.read_csv(args.audit_dir / 'test' / f'{category}_{res}.csv') for res in (448, 672)]

                for shots in SHOTS:
                    refs = expected_references(manifest, shots, 0)
                    t_bank0 = time.perf_counter()
                    banks, bank_patches, bank_bytes = build_banks(models, data, refs, augment, rule)
                    torch.cuda.synchronize()
                    bank_build_s = time.perf_counter() - t_bank0

                    cal = [df.loc[df.shots.eq(shots) & df.seed.eq(0) & df.split.eq('cal')] for df in scores_tables]
                    if rule == 'part2':
                        threshold = normal_threshold(cal[0].last_top1)
                    elif rule == 'only_3_7':
                        b_cal = cal[0][['last_top1', 'last_pair']].to_numpy()
                        norms448 = np.array([normal_threshold(v) for v in b_cal.T])
                        threshold = normal_threshold((b_cal / norms448) @ [0.3, 0.7])
                    elif rule == 'fast_448':
                        b_cal = cal[0][['arithmetic_top1', 'arithmetic_pair']].to_numpy()
                        norms448 = np.array([normal_threshold(v) for v in b_cal.T])
                        threshold = float(np.quantile((b_cal / norms448) @ [0.3, 0.7], frozen_q, method='linear'))
                    else:
                        branch_cal = [g[['arithmetic_top1', 'arithmetic_pair']].to_numpy() for g in cal]
                        norms = np.array([[normal_threshold(v) for v in g.T] for g in branch_cal])
                        joint_cal = [(g / n) @ [0.3, 0.7] for g, n in zip(branch_cal, norms)]
                        scale_norms = [normal_threshold(v) for v in joint_cal]
                        threshold = float(np.quantile(
                            np.mean(np.array(joint_cal) / np.array(scale_norms)[:, None], axis=0),
                            frozen_q, method='linear'
                        ))

                    for idx, path in enumerate([samples[0]] * 2 + samples):
                        rgb = dino.read_rgb(data / path)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()

                        # Phase 1: Feature extraction + PCA mask
                        if rule in ('part2', 'only_3_7'):
                            feats, mask, grid = dino.extract(models[0], rgb, True)
                        elif rule == 'fast_448':
                            mid, last, grid = extract(models[0], rgb)
                            mask = models[0].compute_background_mask(last, grid, threshold=10, masking_type=True).reshape(-1)
                        else:
                            mid, last, grid = extract(models[0], rgb)
                            mask = models[0].compute_background_mask(last, grid, threshold=10, masking_type=True).reshape(-1)
                            mid2, last2, grid2 = extract(models[1], rgb)
                            mask2 = project_mask(mask, grid, grid2)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()

                        # Phase 2: 1-NN scoring + image score + native-size anomaly map
                        if rule == 'part2':
                            raw = dino.patch_distances(banks[0], feats, mask, grid)
                            sc = top(raw.ravel())
                            _ = heatmap(raw, rgb.shape[:2])
                        elif rule == 'only_3_7':
                            raw = dino.patch_distances(banks[0], feats, mask, grid)
                            vec = np.array([top(raw.ravel()), pair_score(raw)])
                            sc = float((vec / norms448) @ [0.3, 0.7])
                            _ = heatmap(raw, rgb.shape[:2])
                        elif rule == 'fast_448':
                            m_map = dino.patch_distances(banks[0][0], mid, mask, grid)
                            l_map = dino.patch_distances(banks[0][1], last, mask, grid)
                            g_map = 0.5 * (m_map + l_map)
                            vec = np.array([top(g_map.ravel()), pair_score(g_map)])
                            sc = float((vec / norms448) @ [0.3, 0.7])
                            _ = heatmap(g_map, rgb.shape[:2])
                        else:
                            maps = []
                            for bk, (m, l, mk, sh) in zip(banks, [(mid, last, mask, grid), (mid2, last2, mask2, grid2)], strict=True):
                                maps.append(0.5 * (dino.patch_distances(bk[0], m, mk, sh) + dino.patch_distances(bk[1], l, mk, sh)))
                            raw_mat = np.array([(top(g.ravel()), pair_score(g)) for g in maps])
                            sc = float(((raw_mat / norms) @ [0.3, 0.7] / scale_norms).mean())
                            _ = native_map(*maps, rgb.shape[:2])
                        _ = sc > threshold
                        torch.cuda.synchronize()
                        t2 = time.perf_counter()

                        if idx >= 2:
                            rows.append(dict(
                                rule=rule, category=category, shots=int(shots), seed=0, path=path,
                                gpu=torch.cuda.get_device_name(0),
                                feature_ms=(t1 - t0) * 1e3,
                                scoring_ms=(t2 - t1) * 1e3,
                                total_ms=(t2 - t0) * 1e3,
                                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                                bank_patches=bank_patches,
                                bank_fp32_mib=bank_bytes / 2**20,
                                bank_build_s=bank_build_s,
                            ))
                    del banks
                    print(f'Benchmarked {rule} | {category} | {shots}-shot', flush=True)
            del models
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / 'efficiency_per_image.csv', index=False)
    summary = df.groupby(['rule', 'shots'], as_index=False).agg(
        n=('total_ms', 'size'),
        feature_ms_mean=('feature_ms', 'mean'),
        scoring_ms_mean=('scoring_ms', 'mean'),
        total_ms_mean=('total_ms', 'mean'),
        peak_allocated_mib=('peak_allocated_mib', 'max'),
        peak_reserved_mib=('peak_reserved_mib', 'max'),
        bank_patches_mean=('bank_patches', 'mean'),
        bank_fp32_mib_mean=('bank_fp32_mib', 'mean'),
        bank_build_s_mean=('bank_build_s', 'mean'),
    )
    summary.to_csv(args.out_dir / 'efficiency_summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
