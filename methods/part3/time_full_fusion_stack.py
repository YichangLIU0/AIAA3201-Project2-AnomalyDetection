"""Measure representative end-to-end latency of Part 2 and the frozen Full Stack."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_joint_37 import dino, pair_score
from evaluate_full_fusion_pixels import native_map
from run_dualscale import project_mask
from run_full_fusion_stack import extract
from run_oneshot_pooling import normal_threshold, read
from shared_protocol.data import load_manifest
from shared_protocol.experiments import expected_references


def build(model, data, refs, augment, full):
    views = [image for ref in refs for image in augment(dino.read_rgb(data/ref))]
    if not full:
        return dino.NearestNeighbour(np.concatenate([dino.extract(model, rgb, False)[0] for rgb in views]))
    layers = [extract(model, rgb) for rgb in views]
    return [dino.NearestNeighbour(np.concatenate([layer[i] for layer in layers])) for i in (0,1)]


def components(models, banks, rgb, rule, top):
    if rule == 'part2':
        feats, mask, grid = dino.extract(models[0], rgb, True)
        raw = dino.patch_distances(banks[0], feats, mask, grid)
        return np.array([top(raw.ravel())]), [raw]
    middle, last, grid = extract(models[0], rgb)
    mask = models[0].compute_background_mask(last, grid, threshold=10, masking_type=True).reshape(-1)
    mid2, last2, grid2 = extract(models[1], rgb)
    mask2 = project_mask(mask, grid, grid2)
    grids = []
    for bank, (m, l, mk, shape) in zip(banks, [(middle,last,mask,grid),(mid2,last2,mask2,grid2)], strict=True):
        mid_map = dino.patch_distances(bank[0], m, mk, shape)
        last_map = dino.patch_distances(bank[1], l, mk, shape)
        grids.append(.5*(mid_map+last_map))
    return np.array([(top(g.ravel()), pair_score(g)) for g in grids]), grids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    frozen = read(args.out/'selected.json')
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA_pytorch/1cls'
    sys.path.insert(0, str(dino.UPSTREAM))
    augment, heatmap, top = dino.import_upstream()
    rows = []
    with threadpool_limits(1):
        for rule in ('part2','full'):
            dino.RESOLUTION = 448
            models = [dino.load_model()]
            if rule == 'full':
                dino.RESOLUTION = 672
                models.append(dino.load_model())
            for category in ('candle','pipe_fryum'):
                manifest = load_manifest(category)
                test = [x['path'] for x in manifest['test']]
                samples = [test[i] for i in np.linspace(0,len(test)-1,8,dtype=int)]
                scores = [pd.read_csv(args.out/'test'/f'{category}_{res}.csv') for res in (448,672)]
                for shots in (1,8):
                    refs = expected_references(manifest, shots, 0)
                    banks = [build(model, data, refs, augment, rule == 'full') for model in models]
                    cal = [df.loc[df.shots.eq(shots) & df.seed.eq(0) & df.split.eq('cal')] for df in scores]
                    if rule == 'part2':
                        threshold = normal_threshold(cal[0].last_top1)
                    else:
                        branch_cal = [g[['arithmetic_top1','arithmetic_pair']].to_numpy() for g in cal]
                        norms = np.array([[normal_threshold(v) for v in g.T] for g in branch_cal])
                        joint_cal = [(g/n) @ [.3,.7] for g,n in zip(branch_cal,norms)]
                        scale = [normal_threshold(v) for v in joint_cal]
                        threshold = float(np.quantile(np.mean(np.array(joint_cal)/np.array(scale)[:,None], axis=0),
                                                      frozen['q'], method='linear'))
                    for i, path in enumerate([samples[0]]*3 + samples):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        rgb = dino.read_rgb(data/path)
                        raw, maps = components(models,banks,rgb,rule,top)
                        if rule == 'part2':
                            score, pixel = raw[0], heatmap(maps[0],rgb.shape[:2])
                        else:
                            score = ((raw/norms) @ [.3,.7] / scale).mean()
                            pixel = native_map(*maps,rgb.shape[:2])
                        _ = score > threshold
                        torch.cuda.synchronize()
                        if i >= 3:
                            rows.append(dict(rule=rule,category=category,shots=shots,seed=0,path=path,
                                             gpu=torch.cuda.get_device_name(0),ms=(time.perf_counter()-start)*1e3,
                                             peak_mib=torch.cuda.max_memory_allocated()/2**20))
                    del banks
                    print('Timed',rule,category,shots,flush=True)
            del models
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out/'test'/'timing_per_image.csv',index=False)
    frame.groupby(['shots','rule']).agg(n=('ms','size'),mean_ms=('ms','mean'),
                                        peak_mib=('peak_mib','max')).to_csv(args.out/'test'/'timing_summary.csv')


if __name__ == '__main__':
    main()
