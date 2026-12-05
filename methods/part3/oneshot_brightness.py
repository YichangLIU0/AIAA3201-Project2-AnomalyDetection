"""Paired one-shot brightness ablations on candle and pcb2, with fixed calibration."""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import dino
from run_oneshot_pooling import ROOT, local_scores, normal_threshold
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256, official_references


CATEGORIES = ('candle', 'pcb2')
RULES = ('baseline', 'query_stability', 'reference_aug')
PANEL_NORMALS = {'candle': {'0488'}, 'pcb2': {'0174', '0423', '0974'}}


def dim(rgb):
    return np.rint(rgb.astype(np.float32) * 0.90).astype(np.uint8)


def peak_pair(grid):
    options = []
    for axis, oriented in enumerate((grid, grid.T)):
        pairs = (oriented[:, 1:] + oriented[:, :-1]) * 0.5
        a, b = np.unravel_index(pairs.argmax(), pairs.shape)
        y, x = (a, b) if axis == 0 else (b, a)
        options.append((float(pairs[a, b]), int(y), int(x), axis))
    return max(options, key=lambda item: item[0])


def bank(model, views):
    return dino.NearestNeighbour(np.concatenate([dino.extract(model, v, False)[0] for v in views]))


def panel(out, rgb, grid, altered, ref_views, model, feats, shape, original_bank):
    import torch
    _, y, x, axis = peak_pair(grid)
    idx = y * shape[1] + x
    q = torch.from_numpy(dino.l2n(feats[idx:idx+1])).to(original_bank.device)
    flat = int((q @ original_bank.bank.T).argmax().item())
    _, _, ref_shape = dino.extract(model, ref_views[0], False)
    view, token = divmod(flat, int(np.prod(ref_shape)))
    ry, rx = divmod(token, ref_shape[1])

    def draw(frame, gy, gx, sh, direction=None):
        pic = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (384, 288))
        w = (2 if direction == 0 else 1)
        h = (2 if direction == 1 else 1)
        cv2.rectangle(pic, (gx*384//sh[1], gy*288//sh[0]),
                      ((gx+w)*384//sh[1]-1, (gy+h)*288//sh[0]-1), (0, 60, 255), 2)
        return cv2.copyMakeBorder(pic, 24, 0, 0, 0, cv2.BORDER_CONSTANT)

    _, dy, dx, da = peak_pair(altered)
    pics = [draw(rgb, y, x, shape, axis), draw(dim(rgb), dy, dx, shape, da),
            draw(ref_views[view], ry, rx, ref_shape)]
    for pic, title in zip(pics, ['Original peak pair', 'Dimmed peak pair', 'Reference NN of first original patch']):
        cv2.putText(pic,title,(3,17),cv2.FONT_HERSHEY_SIMPLEX,0.49,(255,255,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(out), np.hstack(pics)):
        raise OSError(out)


def sample_plan(category, split):
    rows = split[split.object == category]
    train = sorted(rows.loc[rows.split == 'train', 'image'])
    cal = train[:20]
    tests = rows[rows.split == 'test'].sort_values('image')
    refs = [official_references(train[20:], 1, s)[0] for s in range(3)]
    assert set(cal).isdisjoint(refs) and set(train).isdisjoint(tests.image)
    samples = [(p, 'cal', False, '') for p in cal] + [
        (r.image, 'test', r.label != 'normal', r.mask) for r in tests.itertuples()]
    return refs, samples


def validate_scores(frame, category, refs, samples):
    keys = ['category', 'seed', 'reference', 'path', 'split', 'label', 'rule']
    expected = {(category, seed, ref, path, split_name, int(label), rule)
                for seed, ref in enumerate(refs) for path, split_name, label, _ in samples
                for rule in RULES}
    actual = set(frame[keys].itertuples(index=False, name=None))
    if len(frame) != len(expected) or actual != expected:
        raise ValueError(f'Saved score rows do not match the experiment plan for {category}')
    if not np.isfinite(frame[['global_score', 'pair']].to_numpy()).all():
        raise ValueError(f'Nonfinite scores for {category}')


def run(category, model, augment, data, refs, samples, out):
    banks = []
    for ref in refs:
        rgb = dino.read_rgb(data / ref)
        views = augment(rgb)
        banks.append((bank(model, views), bank(model, augment(dim(rgb))), views))
    anomaly_example = next(path for path, _, label, _ in samples if label)
    records = []
    np.random.seed(0)
    for path, split_name, label, gt in samples:
        rgb = dino.read_rgb(data / path)
        f, mask, shape = dino.extract(model, rgb, True)
        alt, _, _ = dino.extract(model, dim(rgb), False)
        small = False
        if label:
            mask_gt = cv2.imread(str(data / gt), cv2.IMREAD_GRAYSCALE)
            assert mask_gt.shape == rgb.shape[:2] and mask_gt.any()
            small = np.count_nonzero(mask_gt) < 4 * (min(rgb.shape[:2])/32)**2
        for seed, (nn, dark_nn, views) in enumerate(banks):
            def grid(index, features):
                return dino.patch_distances(index, features, mask, shape)
            original = grid(nn, f)
            altered = grid(nn, alt)
            extended = np.minimum(original, grid(dark_nn, f))
            g, _, p, _ = local_scores(original)
            eg, _, ep, _ = local_scores(extended)
            _, _, stable_pair, _ = local_scores((original + altered) / 2)
            _, y, x, axis = peak_pair(original)
            _, dy, dx, da = peak_pair(altered)
            endpoint = (y + int(axis == 1), x + int(axis == 0))
            retention = float((altered[y,x] + altered[endpoint]) / (2*p)) if p else np.nan
            for rule, global_score, pair in [('baseline', g, p), ('query_stability', g, stable_pair),
                                             ('reference_aug', eg, ep)]:
                records.append(dict(category=category, seed=seed, reference=refs[seed], path=path,
                                    split=split_name, label=int(label), small=int(small), rule=rule,
                                    global_score=global_score, pair=pair, peak_y=y, peak_x=x, axis=axis,
                                    dim_y=dy, dim_x=dx, dim_axis=da, retention=retention))
            is_selected_normal = not label and split_name == 'test' and Path(path).stem in PANEL_NORMALS[category]
            if is_selected_normal or path == anomaly_example:
                panel(out / f'{category}_{Path(path).stem}_seed{seed}.jpg',rgb,original,altered,
                      views,model,f,shape,nn)
    return pd.DataFrame(records)


def evaluate(scores, out):
    metrics, predictions = [], []
    for (cat, seed, rule), rows in scores.groupby(['category','seed','rule']):
        cal = rows[rows.split == 'cal'][['global_score','pair']].to_numpy(dtype=float)
        test = rows[rows.split == 'test'].copy()
        scales = np.quantile(cal, .95, axis=0)
        assert len(cal) == 20 and min(scales) > 0
        normal = (cal / scales) @ [.3, .7]
        test['score'] = (test[['global_score','pair']].to_numpy() / scales) @ [.3, .7]
        threshold = normal_threshold(normal)
        alarm = test.score > threshold
        predictions.append(test.assign(point='p95', threshold=threshold, alarm=alarm))
        metrics.append(dict(category=cat, seed=seed, rule=rule, point='p95', normals=sum(test.label == 0),
                            anomalies=sum(test.label == 1), small=sum(test.small), fp=sum(alarm & (test.label == 0)),
                            fn=sum(~alarm & (test.label == 1)), small_fn=sum(~alarm & (test.small == 1))))
    result = pd.DataFrame(metrics)
    result.to_csv(out/'per_run.csv',index=False)
    predictions = pd.concat(predictions)
    predictions.to_csv(out/'predictions.csv',index=False)
    matched = []
    for (category, seed, point), group in predictions.groupby(['category', 'seed', 'point']):
        baseline = group[group.rule == 'baseline']
        target = int((baseline.alarm & (baseline.small == 1)).sum())
        for rule, rows in group.groupby('rule'):
            # Use the highest cutoff that recovers at least as many small defects.
            # This test-label diagnostic does not supply operational thresholds.
            small_scores = rows.loc[rows.small == 1, 'score'].sort_values(ascending=False)
            cutoff = small_scores.iloc[target - 1] if target else np.inf
            alarms = rows.score >= cutoff
            matched.append(dict(category=category, seed=seed, point=point, rule=rule,
                                target_small_tp=target, small_tp=int((alarms & (rows.small == 1)).sum()),
                                fp=int((alarms & (rows.label == 0)).sum()),
                                fn=int((~alarms & (rows.label == 1)).sum())))
    pd.DataFrame(matched).to_csv(out/'matched_small_recall.csv', index=False)
    print(result.groupby(['point','rule']).sum(numeric_only=True).drop(columns='seed'),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--resume', action='store_true', help='Reuse complete category score tables')
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA'
    split_path = data/'split_csv/1cls.csv'
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == OFFICIAL_SPLIT_SHA256
    weights = dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    sys.path.insert(0,str(dino.UPSTREAM))
    from src.utils import augment_image
    args.out.mkdir(parents=True, exist_ok=args.resume)
    split = pd.read_csv(split_path)
    model = None
    scores = []
    with threadpool_limits(1):
        for category in CATEGORIES:
            refs, samples = sample_plan(category, split)
            target = args.out / f'{category}_scores.csv'
            if args.resume and target.exists():
                frame = pd.read_csv(target)
                validate_scores(frame, category, refs, samples)
                print('Reused complete scores for', category, flush=True)
            else:
                if model is None:
                    model = dino.load_model()
                frame = run(category, model, augment_image, data, refs, samples, args.out)
                validate_scores(frame, category, refs, samples)
                temporary = target.with_suffix('.csv.tmp')
                frame.to_csv(temporary, index=False)
                temporary.replace(target)
            scores.append(frame)
            print('Finished',category,flush=True)
    evaluate(pd.concat(scores),args.out)


if __name__ == '__main__':
    main()
