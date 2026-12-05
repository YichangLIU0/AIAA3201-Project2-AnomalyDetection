"""Paired P95-only comparison on three original and three new one-image references."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import CLASSES, dino, run_category
from run_oneshot_pooling import CATEGORIES, ROOT, normal_threshold
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256


def extra_scores(grid):
    pairs = np.concatenate([((grid[:, 1:] + grid[:, :-1]) / 2).ravel(),
                            ((grid[1:] + grid[:-1]) / 2).ravel()])
    foreground = grid[grid > 0]
    return dict(top3_pairs=float(np.partition(pairs, -3)[-3:].mean()),
                foreground_median=float(np.median(foreground)) if foreground.size else 0.)


def weighted(group, branch, weight, offset=0.):
    features = group[['global_score', branch]].to_numpy() - np.asarray(offset)
    cal = features[group.split == 'cal']
    scales = [normal_threshold(col) for col in cal.T]
    if min(scales) <= 0:
        raise ValueError('Invalid calibration scale')
    return (features / scales) @ [1 - weight, weight]


def predict(frame):
    parts = []
    for _, g in frame.groupby(['category', 'seed']):
        rules = dict(baseline=weighted(g, 'pair', .7), equal=weighted(g, 'pair', .5),
                     geometric=np.sqrt(g.global_score * g.pair),
                     top3=weighted(g, 'top3_pairs', .7),
                     centered=weighted(g, 'pair', .7, .5 * g[['foreground_median']].to_numpy()))
        # Predefined product-family variant. PCB family is known before inspecting the image.
        is_pcb = g.category.iloc[0] in ('pcb1', 'pcb2', 'pcb3', 'pcb4')
        rules['geometric_pcb'] = rules['geometric'] if is_pcb else rules['baseline']
        for rule, values in rules.items():
            cut = normal_threshold(values[g.split == 'cal'])
            tests = g.split == 'test'
            parts.append(g.loc[tests, ['category','seed','ref','path','label','small']].assign(
                rule=rule, score=np.asarray(values)[tests], threshold=cut, alarm=np.asarray(values)[tests] > cut))
    return pd.concat(parts, ignore_index=True)


def summarize(pred, out):
    base = pred[pred.rule == 'baseline'][['category', 'seed', 'path', 'alarm']].rename(columns={'alarm':'base'})
    paired = pred.merge(base, on=['category','seed','path'], validate='many_to_one')
    paired['refs'] = np.where(paired.seed < 3, 'original', 'new')
    paired['classes'] = np.where(paired.category.isin(CATEGORIES), 'original6', 'additional6')
    paired = paired.assign(normals=1-paired.label, anomalies=paired.label,
                           fp=paired.alarm & (paired.label == 0), fn=~paired.alarm & (paired.label == 1),
                           small_fn=~paired.alarm & (paired.small == 1),
                           fp_fixed=paired.base & ~paired.alarm & (paired.label == 0),
                           fp_added=~paired.base & paired.alarm & (paired.label == 0),
                           all_lost=paired.base & ~paired.alarm & (paired.label == 1),
                           all_gained=~paired.base & paired.alarm & (paired.label == 1),
                           small_lost=paired.base & ~paired.alarm & (paired.small == 1),
                           small_gained=~paired.base & paired.alarm & (paired.small == 1))
    counts = ['normals','anomalies','small','fp','fn','small_fn','fp_fixed','fp_added',
              'all_lost','all_gained','small_lost','small_gained']
    paired.groupby(['refs','category','seed','rule'])[counts].sum().to_csv(out/'per_run.csv')
    both = pd.concat([paired, paired.assign(classes='all12')])
    summary = both.groupby(['refs','classes','rule'])[counts].sum().reset_index()
    summary.to_csv(out/'summary.csv', index=False)
    return summary


def paired_intervals(predictions):
    """Pair methods and cluster the three reference runs for each test image."""
    rng = np.random.default_rng(20261204)
    rows = []
    for refs, group in predictions.groupby(np.where(predictions.seed < 3, 'original', 'new')):
        for metric, eligible in [('fpr', group.label == 0), ('recall', group.label == 1),
                                 ('small_recall', group.small == 1)]:
            alarms = group[eligible].pivot(index=['category', 'path', 'seed'], columns='rule', values='alarm')
            assert alarms.notna().all().all() and (alarms.groupby(level=['category','path']).size() == 3).all()
            diff = alarms.astype(float).sub(alarms.baseline.astype(float), axis=0).drop(columns='baseline')
            images = diff.groupby(level=['category', 'path']).mean()
            draws = np.zeros((5000, len(images.columns)))
            for _, category in images.groupby(level='category'):
                n = len(category)
                draws += rng.multinomial(n, np.full(n, 1/n), size=len(draws)) @ category.to_numpy()
            bounds = np.quantile(draws / len(images), [.025,.975], axis=0)
            for i, rule in enumerate(images.columns):
                rows.append(dict(refs=refs, metric=metric, rule=rule, delta=images[rule].mean(),
                                 low95=bounds[0,i], high95=bounds[1,i]))
    return pd.DataFrame(rows)


def audit_original(predictions):
    """Compare original-reference baseline decisions against the previous VisA-12 experiment."""
    results = ROOT/'results'
    old = pd.read_csv(results/'part3_pooling_finalists_visa6/predictions.csv')
    prior = [old.query("shots == 1 and calibration == 'p95' and rule == 'weighted_pair_70'")]
    for category in CLASSES:
        frame = pd.read_csv(results/f'part3_pooling_finalists_visa12/additional6/{category}_scores.csv')
        for _, group in frame.groupby('seed'):
            scores = weighted(group, 'pair', .7)
            test = group.split == 'test'
            cut = normal_threshold(scores[~test])
            prior.append(group[test].assign(alarm=scores[test] > cut))
    previous = pd.concat(prior, ignore_index=True)
    current = predictions.query("seed < 3 and rule == 'baseline'").copy()
    keys = ['category','seed','file','label','small']
    for frame in (previous, current):
        frame['file'] = frame.path.map(lambda path: Path(path).name)
    joined = current.merge(previous[keys+['alarm']], on=keys, validate='one_to_one', suffixes=('', '_prior'))
    assert len(joined) == len(previous) == len(current)
    joined['flip'] = joined.alarm != joined.alarm_prior
    return joined.groupby(['category','seed']).agg(decisions=('alarm','size'), flips=('flip','sum'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA'
    split = data/'split_csv/1cls.csv'
    assert hashlib.sha256(split.read_bytes()).hexdigest() == OFFICIAL_SPLIT_SHA256
    assert hashlib.sha256((dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth').read_bytes()).hexdigest() == 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    with split.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    args.out.mkdir(exist_ok=True, parents=True)
    model = None
    predictions = []
    with threadpool_limits(1):
        for category in (*CATEGORIES, *CLASSES):
            cache = args.out / f'{category}_scores.csv'
            if not cache.exists():
                if model is None:
                    model = dino.load_model()
                np.random.seed(0)
                torch.manual_seed(0)
                frame = run_category(model, augment_image, rows, category, data, extra_references=3,
                                     extra_scores=extra_scores)
                temporary = cache.with_suffix('.tmp')
                frame.to_csv(temporary, index=False)
                temporary.replace(cache)
            frame = pd.read_csv(cache)
            test = {r['image'] for r in rows if r['object'] == category and r['split'] == 'test'}
            train = sorted(r['image'] for r in rows if r['object'] == category and r['split'] == 'train')
            assert set(frame.seed) == set(range(6)) and not frame.duplicated(['seed','path']).any()
            for seed, group in frame.groupby('seed'):
                assert set(group.ref) == {train[20 + seed]} and set(group.category) == {category}
                assert set(group.loc[group.split == 'cal','path']) == set(train[:20])
                assert set(group.loc[group.split == 'test','path']) == test
            predictions.append(predict(frame))
            print('Completed', category, flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(args.out/'predictions.csv', index=False)
    summary = summarize(pred, args.out)
    audit_original(pred).to_csv(args.out/'original_baseline_audit.csv')
    paired_intervals(pred).to_csv(args.out/'paired_intervals.csv', index=False)
    print(summary.query("classes == 'all12'").to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
