"""Compare general one-shot pooling rules with Part 2 on official and held-out VisA images."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import CLASSES, dino
from oneshot_p95_recall import extra_scores
from run_oneshot_pooling import CATEGORIES, local_scores, normal_threshold, read
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256


RULES = ('part2', 'weighted_3_7', 'equal', 'geometric', 'top3')


def compute_scores(model, augment, data, category, refs, paths):
    banks = []
    for ref in refs:
        views = augment(dino.read_rgb(data / ref))
        tokens = np.concatenate([dino.extract(model, view, False)[0] for view in views])
        banks.append(dino.NearestNeighbour(tokens))
    np.random.seed(0)
    torch.manual_seed(0)
    rows = []
    for path in paths:
        features, mask, shape = dino.extract(model, dino.read_rgb(data / path), True)
        for seed, bank in enumerate(banks):
            grid = dino.patch_distances(bank, features, mask, shape)
            global_score, _, pair, _ = local_scores(grid)
            rows.append(dict(category=category, seed=seed, ref=refs[seed], path=path, split='holdout',
                             label=0, small=0, global_score=float(global_score), pair=float(pair),
                             top3_pairs=extra_scores(grid)['top3_pairs']))
    return pd.DataFrame(rows)


def predict(frame):
    rows = []
    for _, group in frame.groupby(['category', 'seed']):
        cal = group.split == 'cal'
        glob = group.global_score.to_numpy()
        pair = group.pair.to_numpy()
        top3 = group.top3_pairs.to_numpy()
        global_norm = glob / normal_threshold(glob[cal])
        pair_norm = pair / normal_threshold(pair[cal])
        top3_norm = top3 / normal_threshold(top3[cal])
        scores = (glob, .3 * global_norm + .7 * pair_norm, .5 * (global_norm + pair_norm),
                  np.sqrt(glob * pair), .3 * global_norm + .7 * top3_norm)
        test = group.loc[~cal, ['category', 'seed', 'path', 'split', 'label', 'small']]
        for rule, score in zip(RULES, scores, strict=True):
            threshold = normal_threshold(score[cal])
            rows.append(test.assign(rule=rule, score=score[~cal], threshold=threshold,
                                    alarm=score[~cal] > threshold))
    return pd.concat(rows, ignore_index=True)


def summarize(predictions):
    rows = predictions.assign(refs=np.where(predictions.seed < 3, 'original', 'new'),
                              normals=1 - predictions.label, anomalies=predictions.label,
                              fp=predictions.alarm & (predictions.label == 0),
                              fn=~predictions.alarm & (predictions.label == 1),
                              small_fn=~predictions.alarm & (predictions.small == 1))
    counts = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']
    combined = pd.concat([rows, rows.assign(refs='combined')])
    totals = combined.groupby(['split', 'refs', 'rule'])[counts].sum()
    return totals


def paired_intervals(predictions):
    rng = np.random.default_rng(20261206)
    rows = []
    for split, group in predictions.groupby('split'):
        eligible = {'fpr': group.label == 0}
        if split == 'test':
            eligible.update(recall=group.label == 1, small_recall=group.small == 1)
        for metric, mask in eligible.items():
            alarms = group[mask].pivot(index=['category', 'path', 'seed'], columns='rule', values='alarm')
            assert alarms.notna().all().all()
            assert (alarms.groupby(level=['category', 'path']).size() == 6).all()
            delta = alarms.astype(float).sub(alarms.part2.astype(float), axis=0).drop(columns='part2')
            by_image = delta.groupby(level=['category', 'path']).mean()
            draws = np.zeros((5_000, len(by_image.columns)))
            for _, category in by_image.groupby(level='category'):
                n = len(category)
                counts = rng.multinomial(n, np.full(n, 1 / n), size=len(draws))
                draws += counts @ category.to_numpy()
            limits = np.quantile(draws / len(by_image), [.025, .975], axis=0)
            for i, rule in enumerate(by_image.columns):
                rows.append(dict(split=split, metric=metric, rule=rule, delta=by_image[rule].mean(),
                                 low95=limits[0, i], high95=limits[1, i]))
    return pd.DataFrame(rows)


def calibration_sensitivity(frame, rounds=12):
    """Repeat normal-only 20/30 calibration splits as a sensitivity analysis."""
    rng = np.random.default_rng(20261207)
    normals = frame.loc[frame.split == 'holdout', ['category', 'path']].drop_duplicates()
    official = frame[frame.split == 'test']
    summaries = []
    for index in range(rounds):
        chosen = set()
        for _, group in normals.groupby('category'):
            assert len(group) == 50
            chosen.update(rng.choice(sorted(group.path), size=20, replace=False))
        extra = frame[frame.split == 'holdout'].copy()
        extra.loc[extra.path.isin(chosen), 'split'] = 'cal'
        predictions = predict(pd.concat([official, extra], ignore_index=True))
        totals = summarize(predictions).reset_index().query("refs == 'combined'")
        summaries.append(totals.assign(draw=index))
    return pd.concat(summaries, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'previous', 'pcb', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--earlier-calibration', required=True, type=Path)
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT / 'third_party/AnomalyDINO'
    data = dino.ROOT / 'data/VisA'
    split_path = data / 'split_csv/1cls.csv'
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == OFFICIAL_SPLIT_SHA256
    weights = dino.ROOT / 'checkpoints/dinov2_vits14_pretrain.pth'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    split = pd.read_csv(split_path)
    earlier = read(args.earlier_calibration)['categories']
    args.out.mkdir(parents=True, exist_ok=True)
    model = None
    predictions = []
    score_tables = []
    with threadpool_limits(1):
        for category in (*CATEGORIES, *CLASSES):
            previous = pd.read_csv(args.previous / f'{category}_scores.csv')
            refs = previous.groupby('seed').ref.first().sort_index().tolist()
            eligible = set(split.query("object == @category and split == 'train' and label == 'normal'").image)
            eligible -= set(previous.path) | set(refs)
            earlier_names = {Path(path).name for path in earlier.get(category, {}).get('extended', [])}
            eligible = {path for path in eligible if Path(path).name not in earlier_names}
            pcb_file = args.pcb / f'{category}_scores.csv'
            if category.startswith('pcb'):
                eligible -= set(pd.read_csv(pcb_file, usecols=['path']).path)
            paths = sorted(random.Random(20261206).sample(sorted(eligible), 50))
            target = args.out / f'{category}_holdout.csv'
            if not target.exists():
                if model is None:
                    model = dino.load_model()
                holdout = compute_scores(model, augment_image, data, category, refs, paths)
                temporary = target.with_suffix('.tmp')
                holdout.to_csv(temporary, index=False)
                temporary.replace(target)
            holdout = pd.read_csv(target)
            assert len(holdout) == 300 and not holdout.duplicated(['path', 'seed']).any()
            assert set(holdout.path) == set(paths) and set(holdout.seed) == set(range(6))
            assert holdout.groupby('seed').ref.first().sort_index().tolist() == refs
            scores = pd.concat([previous, holdout], ignore_index=True)
            score_tables.append(scores)
            predictions.append(predict(scores))
            print('Completed', category, flush=True)
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(args.out / 'predictions.csv', index=False)
    summary = summarize(all_predictions)
    summary.to_csv(args.out / 'summary.csv')
    paired_intervals(all_predictions).to_csv(args.out / 'paired_intervals.csv', index=False)
    calibration_sensitivity(pd.concat(score_tables, ignore_index=True)).to_csv(
        args.out / 'calibration_sensitivity.csv', index=False)
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
