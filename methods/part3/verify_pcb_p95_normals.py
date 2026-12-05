"""Check fixed PCB scores on 100 additional normal training-pool images per category."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import dino
from run_oneshot_pooling import local_scores, normal_threshold
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Completed one-shot P95 comparison folder')
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA'
    split_file = data/'split_csv/1cls.csv'
    assert hashlib.sha256(split_file.read_bytes()).hexdigest() == OFFICIAL_SPLIT_SHA256
    assert hashlib.sha256((dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth').read_bytes()).hexdigest() == 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    split = pd.read_csv(split_file)
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    model = dino.load_model()
    records = []
    with threadpool_limits(1):
        for category in ('pcb1', 'pcb2', 'pcb3', 'pcb4'):
            previous = pd.read_csv(args.out/f'{category}_scores.csv')
            normals = split.query("object == @category and split == 'train' and label == 'normal'")
            pool = sorted(set(normals.image) - set(previous.path) - set(previous.ref))
            sampled = sorted(random.Random(20261204).sample(pool, 100))
            banks = []
            for seed, group in previous.groupby('seed'):
                ref, = group.ref.unique()
                views = augment_image(dino.read_rgb(data/ref))
                bank = dino.NearestNeighbour(np.concatenate([dino.extract(model, v, False)[0] for v in views]))
                cal = group.loc[group.split == 'cal', ['global_score','pair']].to_numpy()
                scale = np.array([normal_threshold(column) for column in cal.T])
                base_cut = normal_threshold((cal / scale) @ [.3,.7])
                geo_cut = normal_threshold(np.sqrt(cal.prod(axis=1)))
                banks.append((seed, bank, scale, base_cut, geo_cut))
            np.random.seed(0)
            for path in sampled:
                feats, mask, shape = dino.extract(model, dino.read_rgb(data/path), True)
                for seed, bank, scale, base_cut, geo_cut in banks:
                    grid = dino.patch_distances(bank, feats, mask, shape)
                    glob, _, pair, _ = local_scores(grid)
                    raw = np.array([glob,pair], dtype=float)
                    base = (raw / scale) @ [.3,.7]
                    geo = np.sqrt(raw.prod())
                    records.append(dict(category=category, path=path, seed=seed, base_score=base, geo_score=geo,
                                        base_cut=base_cut, geo_cut=geo_cut, base_alarm=base > base_cut,
                                        geo_alarm=geo > geo_cut))
            print('Checked', category, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(args.out/'extra_pcb_normals.csv', index=False)
    print(table.groupby(table.seed < 3)[['base_alarm','geo_alarm']].sum())


if __name__ == '__main__':
    main()
