"""Apply the preregistered fusion-stack ablations to saved score tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_oneshot_pooling import CATEGORIES, normal_threshold, read
from shared_protocol.protocol import save_json, sha256
from summarize_joint_37_audit import intervals


QUANTILES = (.9, .925, .95, .975)
SCORE_KEYS = ['category', 'shots', 'seed', 'path', 'variant', 'split', 'label', 'small']
METRICS = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']


def score(values, layer, scales, joint, cal):
    branches = []
    for scale in scales:
        top = values[f'{layer}_top1_{scale}'].to_numpy()
        if joint:
            pair = values[f'{layer}_pair_{scale}'].to_numpy()
            branch = .3*top/normal_threshold(top[cal]) + .7*pair/normal_threshold(pair[cal])
        else:
            branch = top
        branches.append(branch)
    if len(branches) == 1:
        return branches[0]
    return np.mean([branch/normal_threshold(branch[cal]) for branch in branches], axis=0)


def predict(frame, scope, selected_q=None):
    designs = {
        'part2': ('last', (448,), False),
        'only_layer': ('arithmetic', (448,), False),
        'only_3_7': ('last', (448,), True),
        'only_scale': ('last', (448, 672), False),
        'full': ('arithmetic', (448, 672), True),
        'full_no_layer': ('last', (448, 672), True),
        'full_no_3_7': ('arithmetic', (448, 672), False),
        'full_448_only': ('arithmetic', (448,), True),
        'full_672_only': ('arithmetic', (672,), True),
        'full_geo_layer': ('geometric', (448, 672), True),
    }
    if scope == 'test':
        # Include all of the same frozen controls as secondary diagnostics, without selecting on test.
        base_q = (.95,)
    else:
        base_q = QUANTILES
    rows, decisions = [], []
    for (category, shots, seed), values in frame.groupby(['category', 'shots', 'seed']):
        cal = values.split.eq('cal')
        assert int(cal.sum()) == 20 and not values.loc[cal, 'label'].any()
        for method, setting in designs.items():
            scores = score(values, *setting, cal)
            if method in ('part2', 'full'):
                qs = base_q
            else:
                qs = (.95,)
            if selected_q is not None and method in ('full', 'full_no_layer', 'full_no_3_7',
                                                      'full_448_only', 'full_672_only', 'full_geo_layer'):
                qs = sorted({*qs, selected_q})
            for q in qs:
                cut = float(np.quantile(scores[cal], q, method='linear'))
                for split, g in values.loc[~cal].groupby('split'):
                    sub_scores = scores[values.split.eq(split)]
                    alarm = sub_scores > cut
                    positives = g.label.to_numpy(dtype=bool)
                    small = g.small.to_numpy(dtype=bool)
                    rows.append(dict(category=category, shots=shots, seed=seed, method=method, q=q, split=split,
                                     normals=int(sum(~positives)), anomalies=int(sum(positives)),
                                     small=int(sum(small)), fp=int(sum(alarm & ~positives)),
                                     fn=int(sum(~alarm & positives)), small_fn=int(sum(~alarm & small)),
                                     auc=roc_auc_score(positives, sub_scores),
                                     ap=average_precision_score(positives, sub_scores), threshold=cut))
                    if method in ('part2', 'only_3_7', 'full'):
                        decisions.append(g[SCORE_KEYS].assign(method=method, q=q, score=sub_scores,
                                                              threshold=cut, alarm=alarm))
    return pd.DataFrame(rows), pd.concat(decisions, ignore_index=True)


def select(dev):
    baseline = dev.query("method == 'part2' and q == .95").iloc[0]
    choices = dev.query("method == 'full'").copy()
    choices['admissible'] = choices.fp.le(baseline.fp) & choices.small_fn.le(baseline.small_fn)
    choices['distance_to_P95'] = (choices.q-.95).abs()
    eligible = choices[choices.admissible].sort_values(['fn','fp','distance_to_P95','q'])
    selected = float(eligible.q.iloc[0]) if len(eligible) else .95
    return selected, choices, bool(len(eligible))


def summarize(results):
    groups = results.groupby(['split','method','q'])
    totals = groups[METRICS].sum()
    totals[['auc','ap']] = groups[['auc','ap']].mean()
    totals['fpr'] = totals.fp / totals.normals
    totals['recall'] = 1 - totals.fn / totals.anomalies
    totals['small_recall'] = 1 - totals.small_fn / totals.small
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scope', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    scope = args.scope
    output = args.out/scope
    tables = []
    for category in CATEGORIES:
        a,b = [pd.read_csv(output/f'{category}_{scale}.csv') for scale in (448,672)]
        merged = a.merge(b, on=SCORE_KEYS, suffixes=('_448','_672'), validate='one_to_one')
        if len(merged) != len(a) or len(merged) != len(b):
            raise ValueError(f'Scales did not share samples for {category}')
        if scope == 'validation':
            for field, missing in [('changed_pixels', 0), ('placement', '')]:
                if not merged[f'{field}_448'].fillna(missing).eq(merged[f'{field}_672'].fillna(missing)).all():
                    raise ValueError(f'Synthetic inputs differ across scales in {category}')
        tables.append(merged)
    frame = pd.concat(tables, ignore_index=True)
    selected_q = read(args.out/'selected.json')['q'] if scope == 'test' else None
    results, decisions = predict(frame, scope, selected_q)
    totals = summarize(results)
    if scope == 'validation':
        final, choices, admissible = select(totals.loc['development'].reset_index())
        record = dict(q=final, dev_admissible=admissible, method='full', selected_on='development',
                      split_sha256=sha256(args.out/'split_plan.json'), check_used_for_selection=False)
        freeze = args.out/'selected.json'
        if freeze.is_file() and read(freeze) != record:
            raise ValueError('Re-evaluated validation would change the frozen configuration')
        save_json(freeze, record)
        choices.to_csv(output/'threshold_selection.csv', index=False)
        print(record, flush=True)
        if final != .95:
            results, decisions = predict(frame, scope, final)
            totals = summarize(results)
        selected_q = final
    results.to_csv(output/'per_run.csv', index=False)
    totals.to_csv(output/'metrics.csv')
    decisions.to_csv(output/'predictions.csv', index=False)
    paired = decisions.loc[
        (decisions.method.isin(['part2','only_3_7']) & decisions.q.eq(.95))
        | (decisions.method.eq('full') & decisions.q.eq(selected_q))].rename(columns={'method':'rule'}).copy()
    paired['seed'] += 10 * paired.shots
    bands = []
    rng = np.random.default_rng(20261209)
    for split, group in paired.groupby('split'):
        metrics = dict(fpr=group.label.eq(0), recall=group.label.eq(1), small_recall=group.small.eq(1))
        for reference in ('part2','only_3_7'):
            bands.extend(dict(split=split, **row) for row in intervals(
                group, 'path', reference, ['full'], metrics, rng))
    pd.DataFrame(bands).to_csv(output/'paired_intervals.csv', index=False)
    if scope == 'test':
        shot_bands = []
        for shots, group in paired.groupby('shots'):
            metrics = dict(fpr=group.label.eq(0), recall=group.label.eq(1), small_recall=group.small.eq(1))
            for reference in ('part2', 'only_3_7'):
                shot_bands.extend(dict(shots=shots, **row) for row in intervals(
                    group, 'path', reference, ['full'], metrics, rng))
        pd.DataFrame(shot_bands).to_csv(output/'paired_intervals_by_shot.csv', index=False)
    by_seed = results.groupby(['split','shots','seed','method','q'])[['auc','ap']].mean()
    by_seed.groupby(['split','shots','method','q']).agg(['mean','std']).to_csv(output/'macro_by_shot.csv')
    print(totals.reset_index().query("method in ['part2','only_3_7','full']")[[
        'split','method','q','fp','fn','small_fn','auc']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
