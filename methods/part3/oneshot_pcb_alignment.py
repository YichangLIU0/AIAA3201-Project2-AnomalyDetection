"""PCB pose normalization and position-aware matching at the calibrated P95 point."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import CLASSES, dino
from run_oneshot_pooling import CATEGORIES, local_scores, normal_threshold
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256


def alignment_transform(rgb):
    height, width = rgb.shape[:2]
    thumb = cv2.resize(rgb, (400, round(height * 400 / width)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (85, 55, 25), (135, 255, 255))
    filled = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    fallback = contour is None or cv2.contourArea(contour) < .02 * blue.size
    if fallback:
        center, size, angle = (width / 2, height / 2), (width, height), 0.
    else:
        points = contour.astype(np.float32) * np.array([width / 400, height / thumb.shape[0]], np.float32)
        center, size, angle = cv2.minAreaRect(points)
    long_side, short_side = sorted(size, reverse=True)
    if size[1] > size[0]:
        angle += 90
    scale = min(672 * .65 / long_side, 448 * .58 / short_side)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += np.array([336, 224]) - center
    return matrix, fallback


def align(rgb):
    matrix, fallback = alignment_transform(rgb)
    crop = cv2.warpAffine(rgb, matrix, (672, 448), borderMode=cv2.BORDER_REPLICATE)
    return crop, fallback


def unit_tensor(array):
    return F.normalize(torch.as_tensor(array, device='cuda'), dim=-1)


def aligned_scores(query, keep, bank, allowed, shape):
    # Both reference orientations have their own token grid in canonical coordinates.
    similarities = torch.matmul(query[keep], bank.transpose(1, 2))
    global_best = similarities.amax(dim=(0, 2))
    local_best = similarities.masked_fill(~allowed[keep].unsqueeze(0), -2.).amax(dim=(0, 2))
    scores = []
    for best in (global_best, local_best):
        distances = torch.zeros(query.shape[0], device=query.device)
        distances[keep] = (1 - best).clamp_min(0)
        glob, _, pair, _ = local_scores(distances.cpu().numpy().reshape(shape))
        scores.append(float(np.sqrt(glob * pair)))
    return scores


def run_category(model, augment, data, split, previous, old_extra):
    category = previous.category.iloc[0]
    test = split.query("object == @category and split == 'test'").set_index('image')
    pool = set(split.query("object == @category and split == 'train' and label == 'normal'").image)
    prior_extra = set(old_extra.loc[old_extra.category == category, 'path'])
    eligible = sorted(pool - set(previous.path) - set(previous.ref) - prior_extra)
    fresh = set(random.Random(20261205).sample(eligible, 100))
    assert fresh.isdisjoint(test.index) and len(prior_extra) == len(fresh) == 100
    refs = previous.groupby('seed').ref.first().sort_index()
    banks = []
    for ref in refs:
        rgb = dino.read_rgb(data / ref)
        crop, _ = align(rgb)
        views = [crop, np.ascontiguousarray(crop[::-1, ::-1])]
        features = [dino.extract(model, view, False) for view in views]
        canonical = unit_tensor(np.stack([v[0] for v in features]))
        shape = features[0][2]
        original = dino.NearestNeighbour(np.concatenate(
            [dino.extract(model, v, False)[0] for v in augment(rgb)]))
        banks.append((original, canonical))
    coords = torch.cartesian_prod(torch.arange(shape[0], device='cuda'), torch.arange(shape[1], device='cuda'))
    allowed = (coords[:, None] - coords[None]).abs().amax(dim=-1) <= 4
    by_path = previous.groupby('path')
    samples = previous[previous.seed == 0][['path','split','label','small']].to_dict('records')
    samples += [dict(path=p, split=tag, label=0, small=0) for tag, paths in
                [('previous_normals', prior_extra), ('fresh_normals', fresh)] for p in sorted(paths)]
    np.random.seed(0)
    records = []
    for sample in samples:
        path = sample['path']
        rgb = dino.read_rgb(data/path)
        crop, fallback = align(rgb)
        feats, mask, grid = dino.extract(model, crop, True)
        assert grid == shape
        query = unit_tensor(feats)
        keep = torch.as_tensor(mask, device='cuda')
        if sample['split'] in ('cal', 'test'):
            raw = by_path.get_group(path).set_index('seed')
        else:
            raw = None
            original_features, original_mask, original_shape = dino.extract(model, rgb, True)
        for seed, (original, canonical) in enumerate(banks):
            if raw is None:
                raw_grid = dino.patch_distances(original, original_features, original_mask, original_shape)
                glob, _, pair, _ = local_scores(raw_grid)
            else:
                glob, pair = raw.loc[seed, ['global_score','pair']]
            global_geo, local_geo = aligned_scores(query, keep, canonical, allowed, shape)
            records.append(dict(**sample, category=category, seed=seed, ref=refs[seed],
                                global_score=float(glob), pair=float(pair), aligned=global_geo,
                                spatial=local_geo, fallback=int(fallback)))
    return pd.DataFrame(records)


def predict(frame):
    predictions = []
    for _, group in frame.groupby(['category','seed']):
        is_cal = group.split == 'cal'
        raw = group[['global_score','pair']].to_numpy()
        scales = np.array([normal_threshold(v) for v in raw[is_cal].T])
        geo = np.sqrt(raw.prod(axis=1))
        candidates = dict(part2_top1pct=raw[:, 0], weighted_3_7=(raw / scales) @ [.3,.7],
                          geometric=geo, aligned=group.aligned,
                          spatial=group.spatial, blend_aligned=np.sqrt(geo * group.aligned),
                          blend_spatial=np.sqrt(geo * group.spatial))
        candidates['agreement'] = np.minimum(geo / normal_threshold(geo[is_cal]),
                                              group.spatial / normal_threshold(group.loc[is_cal, 'spatial']))
        for rule, values in candidates.items():
            cut = normal_threshold(values[is_cal])
            predictions.append(group.loc[~is_cal, ['category','seed','path','split','label','small']].assign(
                rule=rule, score=np.asarray(values)[~is_cal], threshold=cut, alarm=np.asarray(values)[~is_cal]>cut))
    return pd.concat(predictions, ignore_index=True)


def paired_intervals(predictions):
    """Quantify image-sampling uncertainty with all six reference decisions paired."""
    rng = np.random.default_rng(20261205)
    intervals = []
    for split, group in predictions.groupby('split'):
        populations = {'fpr': group.label == 0}
        if split == 'test':
            populations.update(recall=group.label == 1, small_recall=group.small == 1)
        for metric, eligible in populations.items():
            alarms = group.loc[eligible].pivot(index=['category', 'path', 'seed'], columns='rule', values='alarm')
            assert alarms.notna().all().all()
            assert (alarms.groupby(level=['category', 'path']).size() == 6).all()
            for comparator in ('part2_top1pct', 'weighted_3_7', 'geometric'):
                difference = alarms.astype(float).sub(alarms[comparator].astype(float), axis=0)
                by_image = difference.groupby(level=['category', 'path']).mean()
                replicates = np.zeros((5000, len(by_image.columns)))
                for _, category in by_image.groupby(level='category'):
                    n = len(category)
                    counts = rng.multinomial(n, np.full(n, 1/n), size=len(replicates))
                    replicates += counts @ category.to_numpy()
                limits = np.quantile(replicates / len(by_image), [.025, .975], axis=0)
                for column, rule in enumerate(by_image.columns):
                    if rule != comparator:
                        intervals.append(dict(split=split, metric=metric, comparator=comparator, rule=rule,
                                              delta=by_image[rule].mean(),
                                              low95=limits[0, column], high95=limits[1, column]))
    return pd.DataFrame(intervals)


def visa12_impact(previous, pcb_predictions):
    """Compare the PCB-only change with the Part 2 scoring rule on all 12 classes."""
    methods = {'part2_top1pct': 'part2', 'blend_aligned': 'pcb_alignment_only'}
    selected = pcb_predictions.query("split == 'test'").loc[pcb_predictions.rule.isin(methods)].copy()
    selected['rule'] = selected.rule.map(methods)
    parts = [selected]
    non_pcb = (*CATEGORIES, *(category for category in CLASSES if not category.startswith('pcb')))
    for category in non_pcb:
        frame = pd.read_csv(previous / f'{category}_scores.csv')
        for _, group in frame.groupby('seed'):
            cut = normal_threshold(group.loc[group.split == 'cal', 'global_score'])
            tests = group.loc[group.split == 'test', ['category', 'seed', 'path', 'split', 'label', 'small']]
            decisions = tests.assign(alarm=group.loc[tests.index, 'global_score'] > cut)
            parts.extend(decisions.assign(rule=rule) for rule in methods.values())
    joined = pd.concat(parts, ignore_index=True)
    keys = ['category', 'seed', 'path']
    assert len(joined) == 2162 * 6 * 2 and not joined.duplicated([*keys, 'rule']).any()
    comparator = joined.query("rule == 'part2'")[keys + ['label', 'small']]
    treatment = joined.query("rule == 'pcb_alignment_only'")[keys + ['label', 'small']]
    assert len(comparator.merge(treatment, on=[*keys, 'label', 'small'], validate='one_to_one')) == len(comparator)
    joined = joined.assign(refs=np.where(joined.seed < 3, 'original', 'new'),
                           normals=1 - joined.label, anomalies=joined.label,
                           fp=joined.alarm & (joined.label == 0),
                           fn=~joined.alarm & (joined.label == 1),
                           small_fn=~joined.alarm & (joined.small == 1))
    counts = ['normals', 'anomalies', 'small', 'fp', 'fn', 'small_fn']
    combined = pd.concat([joined, joined.assign(refs='combined')])
    totals = combined.groupby(['refs', 'rule'])[counts].sum()
    return totals.assign(fpr=totals.fp / totals.normals,
                         recall=1 - totals.fn / totals.anomalies,
                         small_recall=1 - totals.small_fn / totals.small)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets','previous','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA'
    split_file = data/'split_csv/1cls.csv'
    assert hashlib.sha256(split_file.read_bytes()).hexdigest() == OFFICIAL_SPLIT_SHA256
    weights = dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    args.out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(split_file)
    old_extra = pd.read_csv(args.previous/'extra_pcb_normals.csv')
    tables = []
    model = None
    with threadpool_limits(1):
        for category in ('pcb1','pcb2','pcb3','pcb4'):
            target = args.out/f'{category}_scores.csv'
            previous = pd.read_csv(args.previous/f'{category}_scores.csv')
            if not target.exists():
                if model is None:
                    model = dino.load_model()
                frame = run_category(model, augment_image, data, split, previous, old_extra)
                temporary = target.with_suffix('.tmp')
                frame.to_csv(temporary, index=False)
                temporary.replace(target)
            frame = pd.read_csv(target)
            assert len(frame) == len(previous) + 1200 and not frame.duplicated(['seed','path']).any()
            assert np.isfinite(frame[['global_score','pair','aligned','spatial']]).all().all()
            tables.append(predict(frame))
            print('Completed', category, flush=True)
    pred = pd.concat(tables, ignore_index=True)
    pred.to_csv(args.out/'predictions.csv', index=False)
    summary = pred.assign(refs=np.where(pred.seed < 3,'original','new'), normals=1-pred.label,
                          fp=pred.alarm & (pred.label==0), fn=~pred.alarm & (pred.label==1),
                          small_fn=~pred.alarm & (pred.small==1))
    counts = ['normals','label','small','fp','fn','small_fn']
    summary.groupby(['category','seed','split','rule'])[counts].sum().to_csv(args.out/'per_run.csv')
    totals = summary.groupby(['refs','split','rule'])[counts].sum()
    totals.to_csv(args.out/'summary.csv')
    paired_intervals(pred).to_csv(args.out/'paired_intervals.csv', index=False)
    visa12_impact(args.previous, pred).to_csv(args.out/'visa12_impact.csv')
    print(totals.to_string(), flush=True)


if __name__ == '__main__':
    main()
