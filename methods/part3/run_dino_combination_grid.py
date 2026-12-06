"""Zero-leakage full-factorial fusion operator & 2^4 module combination grid for AnomalyDINO."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'methods/part3') not in sys.path:
    sys.path.insert(0, str(ROOT / 'methods/part3'))

from run_oneshot_pooling import CATEGORIES, normal_threshold
from shared_protocol.protocol import save_json, sha256
from summarize_joint_37_audit import intervals

SCORE_KEYS = ['category', 'shots', 'seed', 'path', 'variant', 'split', 'label', 'small']
COUNT_COLS = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']

LAYERS = ('last', 'arithmetic', 'geometric')
POOLINGS = ('top1', 'pair', 'arith_3_7', 'arith_5_5', 'geomean')
SCALES = ('448', '672', 'dual_arith_50_50', 'dual_arith_30_70', 'dual_geo', 'dual_gate_p85')
QUANTILES = (0.90, 0.925, 0.95, 0.975)


def load_scope_table(audit_dir: Path, scope: str) -> pd.DataFrame:
    out = audit_dir / scope
    tables = []
    for cat in CATEGORIES:
        a = pd.read_csv(out / f'{cat}_448.csv')
        b = pd.read_csv(out / f'{cat}_672.csv')
        merged = a.merge(b, on=SCORE_KEYS, suffixes=('_448', '_672'), validate='one_to_one')
        if len(merged) != len(a) or len(merged) != len(b):
            raise ValueError(f'Mismatched rows across scales for {cat} in {scope}')
        tables.append(merged)
    return pd.concat(tables, ignore_index=True)


def single_scale_branch(values: pd.DataFrame, layer: str, pooling: str, scale: int, cal: np.ndarray) -> np.ndarray:
    top = values[f'{layer}_top1_{scale}'].to_numpy(dtype=np.float64)
    if pooling == 'top1':
        return top
    pair = values[f'{layer}_pair_{scale}'].to_numpy(dtype=np.float64)
    if pooling == 'pair':
        return pair
    nt = top / normal_threshold(top[cal])
    npair = pair / normal_threshold(pair[cal])
    if pooling == 'arith_3_7':
        return 0.3 * nt + 0.7 * npair
    if pooling == 'arith_5_5':
        return 0.5 * nt + 0.5 * npair
    if pooling == 'geomean':
        return np.sqrt(np.maximum(nt, 0.0) * np.maximum(npair, 0.0))
    raise ValueError(f'Unknown pooling: {pooling}')


def compute_scores_and_alarms(values: pd.DataFrame, layer: str, pooling: str, scale_rule: str,
                              qs: tuple[float, ...], cal: np.ndarray):
    if scale_rule == '448':
        s = single_scale_branch(values, layer, pooling, 448, cal)
        gate = np.ones(len(s), dtype=bool)
    elif scale_rule == '672':
        s = single_scale_branch(values, layer, pooling, 672, cal)
        gate = np.ones(len(s), dtype=bool)
    else:
        b448 = single_scale_branch(values, layer, pooling, 448, cal)
        b672 = single_scale_branch(values, layer, pooling, 672, cal)
        n448 = b448 / normal_threshold(b448[cal])
        n672 = b672 / normal_threshold(b672[cal])
        if scale_rule == 'dual_arith_50_50':
            s = 0.5 * n448 + 0.5 * n672
            gate = np.ones(len(s), dtype=bool)
        elif scale_rule == 'dual_arith_30_70':
            s = 0.3 * n448 + 0.7 * n672
            gate = np.ones(len(s), dtype=bool)
        elif scale_rule == 'dual_geo':
            s = np.sqrt(np.maximum(n448, 0.0) * np.maximum(n672, 0.0))
            gate = np.ones(len(s), dtype=bool)
        elif scale_rule == 'dual_gate_p85':
            s = 0.5 * n448 + 0.5 * n672
            g448 = float(np.quantile(n448[cal], 0.85, method='linear'))
            g672 = float(np.quantile(n672[cal], 0.85, method='linear'))
            gate = (n448 >= g448) & (n672 >= g672)
        else:
            raise ValueError(f'Unknown scale_rule: {scale_rule}')
    alarms = {}
    cuts = {}
    for q in qs:
        cut = float(np.quantile(s[cal], q, method='linear'))
        cuts[q] = cut
        alarms[q] = (s > cut) & gate
    return s, cuts, alarms


def config_id(layer: str, pooling: str, scale_rule: str, q: float) -> str:
    return f'{layer}__{pooling}__{scale_rule}__P{q*100:g}'


def evaluate_configs(frame: pd.DataFrame, configs: list[tuple[str, str, str, tuple[float, ...]]],
                     keep_decisions: set[str] | None = None):
    rows = []
    decision_parts = []
    for (category, shots, seed), values in frame.groupby(['category', 'shots', 'seed'], sort=True):
        cal = values.split.eq('cal').to_numpy()
        if int(cal.sum()) != 20 or values.loc[cal, 'label'].any():
            raise ValueError(f'Invalid calibration set for {category} {shots}-shot seed {seed}')
        non_cal = values.loc[~cal]
        split_masks = {sp: values.split.eq(sp).to_numpy() for sp in non_cal.split.unique()}
        split_frames = {sp: values.loc[m] for sp, m in split_masks.items()}
        split_pos = {sp: df.label.to_numpy(dtype=bool) for sp, df in split_frames.items()}
        split_small = {sp: df.small.to_numpy(dtype=bool) for sp, df in split_frames.items()}

        for layer, pooling, scale_rule, qs in configs:
            scores, cuts, alarms = compute_scores_and_alarms(values, layer, pooling, scale_rule, qs, cal)
            for sp, m in split_masks.items():
                sub_s = scores[m]
                pos = split_pos[sp]
                sm = split_small[sp]
                auc = float(roc_auc_score(pos, sub_s))
                ap = float(average_precision_score(pos, sub_s))
                n_norm = int((~pos).sum())
                n_anom = int(pos.sum())
                n_sm = int(sm.sum())
                for q in qs:
                    cid = config_id(layer, pooling, scale_rule, q)
                    al = alarms[q][m]
                    fp = int((al & ~pos).sum())
                    fn = int((~al & pos).sum())
                    sfn = int((~al & sm).sum())
                    rows.append(dict(
                        config_id=cid, layer=layer, pooling=pooling, scale=scale_rule, q=q,
                        category=category, shots=int(shots), seed=int(seed), split=sp,
                        normals=n_norm, anomalies=n_anom, small=n_sm,
                        fp=fp, fn=fn, small_fn=sfn,
                        fpr=fp / n_norm, fnr=fn / n_anom,
                        auc=auc, ap=ap, threshold=cuts[q]
                    ))
                    if keep_decisions and cid in keep_decisions:
                        decision_parts.append(split_frames[sp][SCORE_KEYS].assign(
                            rule=cid, score=sub_s, threshold=cuts[q], alarm=al
                        ))
    decisions = pd.concat(decision_parts, ignore_index=True) if decision_parts else pd.DataFrame()
    return pd.DataFrame(rows), decisions


def aggregate_split(per_run: pd.DataFrame, split: str) -> pd.DataFrame:
    sub = per_run.loc[per_run.split.eq(split)]
    grp = sub.groupby(['config_id', 'layer', 'pooling', 'scale', 'q'], as_index=False, sort=False)
    totals = grp[COUNT_COLS].sum()
    means = grp[['auc', 'ap']].mean()
    out = totals.merge(means, on=['config_id', 'layer', 'pooling', 'scale', 'q'])
    out['fpr'] = out['fp'] / out['normals']
    out['fnr'] = out['fn'] / out['anomalies']
    out['recall'] = 1.0 - out['fnr']
    out['small_recall'] = 1.0 - out['small_fn'] / out['small']
    out['dist_p95'] = (out['q'] - 0.95).abs()
    return out


def pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    # Non-dominated on (fp, fn, small_fn), all to be minimized (tie-breaking higher auc).
    pts = df[['fp', 'fn', 'small_fn', 'auc']].to_numpy()
    keep = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        better_or_eq = (pts[:, 0] <= pts[i, 0]) & (pts[:, 1] <= pts[i, 1]) & (pts[:, 2] <= pts[i, 2])
        strictly_better = (pts[:, 0] < pts[i, 0]) | (pts[:, 1] < pts[i, 1]) | (pts[:, 2] < pts[i, 2]) | (
            better_or_eq & (pts[:, 3] > pts[i, 3] + 1e-12)
        )
        if np.any(better_or_eq & strictly_better):
            keep[i] = False
    return df.loc[keep].sort_values(['fp', 'fn', 'small_fn']).reset_index(drop=True)


def select_tracks_on_dev(dev_df: pd.DataFrame) -> dict:
    base = dev_df.loc[dev_df.config_id.eq('last__top1__448__P95')].iloc[0]
    base_fp = int(base.fp)
    base_sfn = int(base.small_fn)

    def pick(mask: pd.Series, fallback: str) -> dict:
        cand = dev_df.loc[mask].copy()
        if cand.empty:
            row = dev_df.loc[dev_df.config_id.eq(fallback)].iloc[0]
            return dict(selected=fallback, admissible=False, dev_fp=int(row.fp),
                        dev_fn=int(row.fn), dev_small_fn=int(row.small_fn), dev_auc=float(row.auc))
        cand['order'] = np.arange(len(cand))
        winner = cand.sort_values(['fn', 'small_fn', 'fp', 'dist_p95', 'order']).iloc[0]
        return dict(
            selected=str(winner.config_id),
            layer=str(winner.layer),
            pooling=str(winner.pooling),
            scale=str(winner.scale),
            q=float(winner.q),
            admissible=True,
            dev_fp=int(winner.fp),
            dev_fn=int(winner.fn),
            dev_small_fn=int(winner.small_fn),
            dev_fpr=float(winner.fpr),
            dev_recall=float(winner.recall),
            dev_small_recall=float(winner.small_recall),
            dev_auc=float(winner.auc),
        )

    mod96 = dev_df.layer.isin(['arithmetic', 'geometric']) & dev_df.pooling.isin(['arith_3_7', 'arith_5_5', 'geomean']) & dev_df.scale.isin(['dual_arith_50_50', 'dual_arith_30_70', 'dual_geo', 'dual_gate_p85'])
    mod24_448 = dev_df.layer.isin(['arithmetic', 'geometric']) & dev_df.pooling.isin(['arith_3_7', 'arith_5_5', 'geomean']) & dev_df.scale.eq('448')

    return dict(
        selection_split='development',
        check_touched_for_selection=False,
        official_test_touched_for_selection=False,
        baseline_part2_dev=dict(config_id='last__top1__448__P95', fp=base_fp,
                                fn=int(base.fn), small_fn=base_sfn, auc=float(base.auc)),
        tracks=dict(
            # Genuine 4-module fusion operator tracks (all 4 modules active)
            modular4_best_overall=pick(
                mod96 & dev_df.fp.le(base_fp) & dev_df.small_fn.le(base_sfn),
                'arithmetic__arith_3_7__dual_arith_50_50__P95'
            ),
            modular4_low_fpr_10pct=pick(
                mod96 & dev_df.fpr.le(0.10) & dev_df.small_fn.le(base_sfn),
                'arithmetic__arith_3_7__dual_arith_50_50__P95'
            ),
            modular4_ultra_low_fpr_8pct=pick(
                mod96 & dev_df.fpr.le(0.08) & dev_df.small_fn.le(base_sfn),
                'arithmetic__arith_3_7__dual_arith_50_50__P97.5'
            ),
            modular3_fast_448=pick(
                mod24_448 & dev_df.fp.le(base_fp) & dev_df.small_fn.le(base_sfn),
                'arithmetic__arith_3_7__448__P95'
            ),
            # Unconstrained 360-grid tracks (for diagnostic comparison of synthetic spot overfitting)
            unconstrained_best_overall=pick(
                dev_df.fp.le(base_fp) & dev_df.small_fn.le(base_sfn),
                'last__top1__448__P95'
            ),
            unconstrained_low_fpr_10pct=pick(
                dev_df.fpr.le(0.10) & dev_df.small_fn.le(base_sfn),
                'last__top1__448__P95'
            ),
            unconstrained_fast_448=pick(
                dev_df.scale.eq('448') & dev_df.fp.le(base_fp) & dev_df.small_fn.le(base_sfn),
                'last__top1__448__P95'
            ),
        ),
    )


def build_single_module_table(dev_df: pd.DataFrame, check_df: pd.DataFrame, per_run_val: pd.DataFrame):
    specs = [
        # Module 1: Pooling (448, last, P95) across all 4 shots
        ('M1_pooling', 'last__top1__448__P95'),
        ('M1_pooling', 'last__pair__448__P95'),
        ('M1_pooling', 'last__arith_3_7__448__P95'),
        ('M1_pooling', 'last__arith_5_5__448__P95'),
        ('M1_pooling', 'last__geomean__448__P95'),
        # Module 2: Layer (448, top1, P95)
        ('M2_layer', 'last__top1__448__P95'),
        ('M2_layer', 'arithmetic__top1__448__P95'),
        ('M2_layer', 'geometric__top1__448__P95'),
        # Module 3: Scale (last, top1, P95)
        ('M3_scale', 'last__top1__448__P95'),
        ('M3_scale', 'last__top1__672__P95'),
        ('M3_scale', 'last__top1__dual_arith_50_50__P95'),
        ('M3_scale', 'last__top1__dual_arith_30_70__P95'),
        ('M3_scale', 'last__top1__dual_geo__P95'),
        ('M3_scale', 'last__top1__dual_gate_p85__P95'),
        # Module 4: Threshold on baseline vs on preregistered 4-module stack
        ('M4_threshold_baseline', 'last__top1__448__P90'),
        ('M4_threshold_baseline', 'last__top1__448__P92.5'),
        ('M4_threshold_baseline', 'last__top1__448__P95'),
        ('M4_threshold_baseline', 'last__top1__448__P97.5'),
        ('M4_threshold_fullstack', 'arithmetic__arith_3_7__dual_arith_50_50__P90'),
        ('M4_threshold_fullstack', 'arithmetic__arith_3_7__dual_arith_50_50__P92.5'),
        ('M4_threshold_fullstack', 'arithmetic__arith_3_7__dual_arith_50_50__P95'),
        ('M4_threshold_fullstack', 'arithmetic__arith_3_7__dual_arith_50_50__P97.5'),
    ]
    rows = []
    by_shot_rows = []
    dev_map = dev_df.set_index('config_id')
    chk_map = check_df.set_index('config_id')
    for module, cid in specs:
        d = dev_map.loc[cid]
        c = chk_map.loc[cid]
        rows.append(dict(
            module_group=module, config_id=cid,
            layer=d.layer, pooling=d.pooling, scale=d.scale, q=d.q,
            dev_fp=int(d.fp), dev_fn=int(d.fn), dev_small_fn=int(d.small_fn),
            dev_fpr=float(d.fpr), dev_recall=float(d.recall), dev_small_recall=float(d.small_recall), dev_auc=float(d.auc),
            check_fp=int(c.fp), check_fn=int(c.fn), check_small_fn=int(c.small_fn),
            check_fpr=float(c.fpr), check_recall=float(c.recall), check_small_recall=float(c.small_recall), check_auc=float(c.auc),
        ))
        sub = per_run_val.loc[per_run_val.config_id.eq(cid)]
        for (sp, sh), g in sub.groupby(['split', 'shots']):
            by_shot_rows.append(dict(
                module_group=module, config_id=cid, split=sp, shots=int(sh),
                normals=int(g.normals.sum()), anomalies=int(g.anomalies.sum()), small=int(g.small.sum()),
                fp=int(g.fp.sum()), fn=int(g.fn.sum()), small_fn=int(g.small_fn.sum()),
                auc_macro=float(g.auc.mean()), ap_macro=float(g.ap.mean()),
            ))
    return pd.DataFrame(rows), pd.DataFrame(by_shot_rows)


def build_lattice_16(df_a: pd.DataFrame, df_b: pd.DataFrame | None = None) -> pd.DataFrame:
    # Complete 2^4 = 16 subset lattice over (Layer=arithmetic, Pool=arith_3_7, Scale=dual_arith_50_50, Threshold=P92.5)
    map_a = df_a.set_index('config_id')
    map_b = df_b.set_index('config_id') if df_b is not None else None
    rows = []
    for b_layer in (0, 1):
        for b_pool in (0, 1):
            for b_scale in (0, 1):
                for b_q in (0, 1):
                    layer = 'arithmetic' if b_layer else 'last'
                    pool = 'arith_3_7' if b_pool else 'top1'
                    scale = 'dual_arith_50_50' if b_scale else '448'
                    q = 0.925 if b_q else 0.95
                    cid = config_id(layer, pool, scale, q)
                    a = map_a.loc[cid]
                    active = []
                    if b_layer:
                        active.append('Layer(L6+L12)')
                    if b_pool:
                        active.append('3/7_Pair')
                    if b_scale:
                        active.append('DualScale(448+672)')
                    if b_q:
                        active.append('P92.5')
                    label_str = ' + '.join(active) if active else 'Baseline (Part 2: L12, top1, 448, P95)'
                    rec = dict(
                        n_modules=b_layer + b_pool + b_scale + b_q,
                        has_layer=b_layer, has_3_7=b_pool, has_dualscale=b_scale, has_p925=b_q,
                        combination=label_str, config_id=cid,
                    )
                    if map_b is not None:
                        b = map_b.loc[cid]
                        rec.update(dict(
                            dev_fp=int(a.fp), dev_fn=int(a.fn), dev_small_fn=int(a.small_fn),
                            dev_fpr=float(a.fpr), dev_recall=float(a.recall), dev_small_recall=float(a.small_recall), dev_auc=float(a.auc),
                            check_fp=int(b.fp), check_fn=int(b.fn), check_small_fn=int(b.small_fn),
                            check_fpr=float(b.fpr), check_recall=float(b.recall), check_small_recall=float(b.small_recall), check_auc=float(b.auc),
                        ))
                    else:
                        rec.update(dict(
                            test_fp=int(a.fp), test_fn=int(a.fn), test_small_fn=int(a.small_fn),
                            test_fpr=float(a.fpr), test_recall=float(a.recall), test_small_recall=float(a.small_recall),
                            test_auc_macro=float(a.auc), test_ap_macro=float(a.ap),
                        ))
                    rows.append(rec)
    return pd.DataFrame(rows).sort_values(['n_modules', 'has_3_7', 'has_layer', 'has_dualscale', 'has_p925']).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, default=ROOT / 'results/part3_full_stack_audit')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/part3_combination_grid')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evaluate full 360-config grid on validation (DEV + CHECK, but select strictly on DEV)
    all_specs = [(l, p, s, QUANTILES) for l in LAYERS for p in POOLINGS for s in SCALES]
    val_frame = load_scope_table(args.audit_dir, 'validation')
    per_run_val, _ = evaluate_configs(val_frame, all_specs, keep_decisions=None)

    dev_df = aggregate_split(per_run_val, 'development')
    check_df = aggregate_split(per_run_val, 'check')

    dev_df.to_csv(args.out_dir / 'dev_grid_360.csv', index=False)
    check_df.to_csv(args.out_dir / 'check_grid_360_audit_only.csv', index=False)
    pareto_df = pareto_frontier(dev_df)
    pareto_df.to_csv(args.out_dir / 'dev_pareto_frontier.csv', index=False)

    # 2. Select canonical tracks purely on DEV
    selection = select_tracks_on_dev(dev_df)
    selection['split_plan_sha256'] = sha256(args.audit_dir / 'split_plan.json')
    save_json(args.out_dir / 'selected_tracks.json', selection)

    # 3. Single-module validation across all 4 shots & complete 2^4 = 16 combination lattice on DEV + CHECK
    single_mod_df, single_mod_shot_df = build_single_module_table(dev_df, check_df, per_run_val)
    single_mod_df.to_csv(args.out_dir / 'single_module_validation.csv', index=False)
    single_mod_shot_df.to_csv(args.out_dir / 'single_module_by_shot.csv', index=False)

    lattice_val = build_lattice_16(dev_df, check_df)
    lattice_val.to_csv(args.out_dir / 'lattice_16_validation.csv', index=False)

    # 4. Collect frozen reference & selected configurations for paired bootstrap on CHECK and frozen evaluation on TEST
    frozen_ids = {
        'last__top1__448__P95',                                  # Part 2 Baseline
        'last__arith_3_7__448__P95',                             # Single-module 3/7 Baseline
        'arithmetic__arith_3_7__dual_arith_50_50__P92.5',        # Preregistered 4-Module Stack
        'arithmetic__arith_3_7__dual_arith_50_50__P95',          # Preregistered 4-Module Stack @ P95
        'geometric__arith_3_7__dual_arith_50_50__P92.5',         # Geometric-layer 4-Module Stack @ P92.5
    }
    for track_info in selection['tracks'].values():
        frozen_ids.add(track_info['selected'])

    # Re-extract decisions ONLY for frozen_ids on validation to compute exact paired bootstrap CIs on DEV and CHECK
    frozen_specs = []
    seen_triples = {}
    for cid in sorted(frozen_ids):
        l, p, s, qstr = cid.split('__')
        q = float(qstr[1:]) / 100.0
        seen_triples.setdefault((l, p, s), set()).add(q)
    for (l, p, s), qset in seen_triples.items():
        frozen_specs.append((l, p, s, tuple(sorted(qset))))

    _, val_decisions = evaluate_configs(val_frame, frozen_specs, keep_decisions=frozen_ids)
    val_paired = val_decisions.copy()
    val_paired['seed'] = val_paired['seed'] + 10 * val_paired['shots']
    rng = np.random.default_rng(20261210)
    val_ci_rows = []
    comparators = ['last__top1__448__P95', 'arithmetic__arith_3_7__dual_arith_50_50__P92.5']
    for sp, grp in val_paired.groupby('split'):
        metrics = dict(fpr=grp.label.eq(0), recall=grp.label.eq(1), small_recall=grp.small.eq(1))
        for comp in comparators:
            targets = [c for c in sorted(frozen_ids) if c != comp]
            val_ci_rows.extend(dict(split=sp, **r) for r in intervals(grp, 'path', comp, targets, metrics, rng))
    pd.DataFrame(val_ci_rows).to_csv(args.out_dir / 'validation_paired_intervals.csv', index=False)

    check_verif = check_df.loc[check_df.config_id.isin(frozen_ids)].copy()
    dev_sub = dev_df.set_index('config_id').loc[check_verif.config_id]
    check_verif.insert(5, 'dev_fp', dev_sub.fp.to_numpy())
    check_verif.insert(6, 'dev_fn', dev_sub.fn.to_numpy())
    check_verif.insert(7, 'dev_small_fn', dev_sub.small_fn.to_numpy())
    check_verif.to_csv(args.out_dir / 'check_verification.csv', index=False)

    # 5. Official TEST evaluation: ONLY frozen tracks + 2^4 structural lattice (secondary diagnostics, zero tuning)
    lattice_ids = set(lattice_val.config_id.tolist())
    test_eval_ids = frozen_ids | lattice_ids
    test_triples = {}
    for cid in sorted(test_eval_ids):
        l, p, s, qstr = cid.split('__')
        q = float(qstr[1:]) / 100.0
        test_triples.setdefault((l, p, s), set()).add(q)
    test_specs = [(l, p, s, tuple(sorted(qs))) for (l, p, s), qs in test_triples.items()]

    test_frame = load_scope_table(args.audit_dir, 'test')
    per_run_test, test_decisions = evaluate_configs(test_frame, test_specs, keep_decisions=frozen_ids)
    per_run_test.to_csv(args.out_dir / 'test_per_run.csv', index=False)

    test_totals = aggregate_split(per_run_test, 'test')
    lattice_test = build_lattice_16(test_totals)
    lattice_test.to_csv(args.out_dir / 'lattice_16_test_secondary.csv', index=False)

    frozen_test = test_totals.loc[test_totals.config_id.isin(frozen_ids)].sort_values(['fn', 'fp']).reset_index(drop=True)
    frozen_test.to_csv(args.out_dir / 'test_frozen_summary.csv', index=False)

    # Per-shot 3-seed macro mean ± std (ddof=1 sample std AND ddof=0 population std) for frozen configs
    sub_frozen = per_run_test.loc[per_run_test.config_id.isin(frozen_ids)]
    by_seed = sub_frozen.groupby(['config_id', 'shots', 'seed'], as_index=False)[['auc', 'ap', 'fpr', 'fnr']].mean()
    macro_rows = []
    for (cid, sh), g in by_seed.groupby(['config_id', 'shots']):
        cnt = sub_frozen.loc[sub_frozen.config_id.eq(cid) & sub_frozen.shots.eq(sh)]
        macro_rows.append(dict(
            config_id=cid, shots=int(sh),
            image_auroc_mean=float(g.auc.mean()), image_auroc_sd=float(g.auc.std(ddof=1)), image_auroc_pop_sd=float(g.auc.std(ddof=0)),
            image_ap_mean=float(g.ap.mean()), image_ap_sd=float(g.ap.std(ddof=1)),
            fpr_macro_mean=float(g.fpr.mean()), fpr_macro_sd=float(g.fpr.std(ddof=1)),
            fnr_macro_mean=float(g.fnr.mean()), fnr_macro_sd=float(g.fnr.std(ddof=1)),
            fp=int(cnt.fp.sum()), fn=int(cnt.fn.sum()), small_fn=int(cnt.small_fn.sum()),
        ))
    macro_df = pd.DataFrame(macro_rows).sort_values(['shots', 'config_id']).reset_index(drop=True)
    macro_df.to_csv(args.out_dir / 'test_macro_by_shot.csv', index=False)

    # Per-category summary across all 12 runs (4 shots x 3 seeds) and at 8-shot
    cat_grp = sub_frozen.groupby(['config_id', 'category'], as_index=False).agg(
        fp=('fp', 'sum'), fn=('fn', 'sum'), small_fn=('small_fn', 'sum'),
        image_auroc_mean=('auc', 'mean'), image_ap_mean=('ap', 'mean'),
        fpr_mean=('fpr', 'mean'), fnr_mean=('fnr', 'mean')
    )
    cat_grp.to_csv(args.out_dir / 'test_per_category.csv', index=False)

    # Paired bootstrap CIs on official TEST (pooled across shots and per-shot)
    test_paired = test_decisions.copy()
    test_paired_pooled = test_paired.copy()
    test_paired_pooled['seed'] = test_paired_pooled['seed'] + 10 * test_paired_pooled['shots']
    test_ci_rows = []
    metrics_pooled = dict(
        fpr=test_paired_pooled.label.eq(0),
        recall=test_paired_pooled.label.eq(1),
        small_recall=test_paired_pooled.small.eq(1),
    )
    for comp in comparators:
        targets = [c for c in sorted(frozen_ids) if c != comp]
        test_ci_rows.extend(dict(shots='all', **r) for r in intervals(
            test_paired_pooled, 'path', comp, targets, metrics_pooled, rng))
    for sh, grp in test_paired.groupby('shots'):
        m_sh = dict(fpr=grp.label.eq(0), recall=grp.label.eq(1), small_recall=grp.small.eq(1))
        for comp in comparators:
            targets = [c for c in sorted(frozen_ids) if c != comp]
            test_ci_rows.extend(dict(shots=str(int(sh)), **r) for r in intervals(
                grp, 'path', comp, targets, m_sh, rng))
    pd.DataFrame(test_ci_rows).to_csv(args.out_dir / 'test_paired_intervals.csv', index=False)

    print('=== DEV SELECTED TRACKS ===')
    for k, v in selection['tracks'].items():
        print(f"  {k}: {v['selected']} | DEV FP={v['dev_fp']} FN={v['dev_fn']} small_FN={v['dev_small_fn']} AUC={v['dev_auc']:.4f}")
    print('\n=== CHECK VERIFICATION ===')
    print(check_verif[['config_id', 'dev_fp', 'dev_fn', 'dev_small_fn', 'fp', 'fn', 'small_fn', 'auc']].to_string(index=False))
    print('\n=== FROZEN OFFICIAL TEST SUMMARY ===')
    print(frozen_test[['config_id', 'fp', 'fn', 'small_fn', 'fpr', 'recall', 'small_recall', 'auc', 'ap']].to_string(index=False))


if __name__ == '__main__':
    main()
