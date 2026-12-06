"""Summarize the official VisA-six evaluation and training-side selection uncertainty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ['image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_03', 'image_fpr', 'image_fnr']
VALIDATION_COUNTS = ['fp', 'fn', 'small_fn']


def plain_aggregation(per_run):
    per_category = per_run.groupby(['shots', 'category', 'rule'])[METRICS].agg(['mean', 'std'])
    per_category.columns = ['_'.join(column) for column in per_category.columns]
    per_seed = per_run.groupby(['shots', 'seed', 'rule'])[METRICS].mean()
    macro = per_seed.groupby(['shots', 'rule'])[METRICS].agg(['mean', 'std'])
    macro.columns = ['_'.join(column) for column in macro.columns]
    return per_category, per_seed, macro


def intervals(frame, key, comparator, methods, metrics, rng):
    # All repeated reference decisions and synthetic variants retain their original source-image cluster.
    results = []
    for metric, select in metrics.items():
        sample = frame.loc[select]
        columns = ['category', key, 'seed']
        if 'variant' in sample:
            columns.append('variant')
        alarms = sample.pivot(index=columns, columns='rule', values='alarm')
        if alarms.isna().any().any():
            raise ValueError('Unpaired decisions')
        diff = alarms[methods].astype(int).sub(alarms[comparator].astype(int), axis=0)
        means = diff.groupby(level=['category', key]).mean()
        bootstrap = np.zeros((10_000, len(methods)))
        for _, group in means.groupby(level='category'):
            n = len(group)
            counts = rng.multinomial(n, np.full(n, 1/n), size=len(bootstrap))
            bootstrap += counts @ group.to_numpy()
        low, high = np.quantile(bootstrap / len(means), [.025, .975], axis=0)
        results.extend(dict(metric=metric, comparator=comparator, rule=rule, delta=means[rule].mean(),
                            low95=low[index], high95=high[index], n_source_images=len(means))
                       for index, rule in enumerate(methods))
    return results


def comparisons(predictions, validation):
    rows = []
    rng = np.random.default_rng(20261208)
    for shots, group in predictions.groupby('shots'):
        rows.extend(dict(scope='official', shots=shots, **record) for record in intervals(
            group, 'path', 'part2', ['joint_3_7'],
            dict(fpr=group.label.eq(0), recall=group.label.eq(1), small_recall=group.small.eq(1)), rng))
    rows.extend(dict(scope='train_side_synthetic', shots=1, **record) for record in intervals(
        validation, 'source_path', 'part2', ['weighted_3_7', 'weighted_5_5', 'geometric'],
        dict(fpr=validation.label.eq(0), recall=validation.label.eq(1), small_recall=validation.small.eq(1)), rng))
    return pd.DataFrame(rows)


def validation_sensitivity(predictions):
    counts = predictions.assign(fp=predictions.alarm & predictions.label.eq(0),
                                fn=~predictions.alarm & predictions.label.eq(1),
                                small_fn=~predictions.alarm & predictions.small.eq(1))
    subsets = [('all', counts)]
    subsets.extend((f'leave_out_{c}', counts[counts.category != c]) for c in sorted(counts.category.unique()))
    subsets.extend((f'seed_{seed}', rows) for seed, rows in counts.groupby('seed'))
    out = []
    for subset, rows in subsets:
        sums = rows.groupby('rule')[VALIDATION_COUNTS].sum()
        base = sums.loc['part2']
        eligible = sums.fp.lt(base.fp) & sums.fn.le(base.fn) & sums.small_fn.le(base.small_fn)
        ordered = sums[eligible].sort_values(['fp','small_fn','fn'])
        selected = (ordered.index[ordered.eq(ordered.iloc[0]).all(axis=1)].tolist()
                    if len(ordered) else ['part2'])
        out.append(sums.assign(subset=subset, eligible=eligible, selected=sums.index.isin(selected)))
    return pd.concat(out).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--validation', required=True, type=Path)
    args = parser.parse_args()
    per_run = pd.read_csv(args.out/'per_run.csv')
    p = pd.read_csv(args.out/'predictions.csv')
    validation = pd.read_csv(args.validation/'predictions.csv')
    if (len(per_run) != 216 or len(p) != 960*4*3*2
            or per_run.duplicated(['category','shots','seed','rule']).any()
            or p.duplicated(['category','path','shots','seed','rule']).any()):
        raise ValueError('Official matrix is incomplete or duplicated')
    for filename, table in zip(('per_category_mean_sd.csv','macro_per_seed.csv','macro_mean_sd.csv'),
                               plain_aggregation(per_run), strict=True):
        table.to_csv(args.out/filename)
    outcomes = p.assign(normals=1-p.label, anomalies=p.label,
                        fp=p.alarm & p.label.eq(0), fn=~p.alarm & p.label.eq(1),
                        small_fn=~p.alarm & p.small.eq(1))
    outcomes.groupby(['shots','rule'])[['normals','anomalies','small','fp','fn','small_fn']].sum().to_csv(
        args.out/'threshold_counts.csv')
    comparisons(p, validation).to_csv(args.out/'paired_intervals.csv', index=False)
    validation_sensitivity(validation).to_csv(args.out/'validation_sensitivity.csv', index=False)
    timing = args.out/'timing_per_image.csv'
    if timing.exists():
        samples = pd.read_csv(timing)
        summary = samples.groupby(['shots','rule','device']).agg(n_images=('path','size'), mean_ms=('ms','mean'),
                                                                 peak_mib=('peak_mib','max'))
        summary.to_csv(args.out/'timing_summary.csv')


if __name__ == '__main__':
    main()
