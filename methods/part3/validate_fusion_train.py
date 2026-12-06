"""Select a fixed fusion rule on held-out VisA training images and synthetic defects."""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from extend_pooling_visa12 import dino
from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, local_scores, normal_threshold, read
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256, SHOTS, official_references, save_json, sha256


SPLIT_SEED = 20261208
VALIDATION_PER_CLASS = 40
VARIANTS = ('normal', 'tone_small', 'tone_large', 'texture_small', 'texture_large')
CANDIDATES = ('weighted_3_7', 'weighted_5_5', 'geometric')
SELECTION_RULES = ('part2', *CANDIDATES)
SCORES = ['global_score', 'pair']
COUNTS = ['normal_count', 'defect_count', 'small_count', 'fp', 'fn', 'small_fn']


def build_plan(split):
    earlier = read(ROOT/'results/part3_calibration100_20261204_093248/calibration_split.json')['categories']
    holdout = ROOT/'results/part3_oneshot_pooling_holdout_p95'
    rng = random.Random(SPLIT_SEED)
    plan = {}
    for category in CATEGORIES:
        category_rows = split[split.object == category]
        normal_train = sorted(category_rows.loc[
            (category_rows.split == 'train') & (category_rows.label == 'normal'), 'image'])
        official_test_paths = set(category_rows.loc[category_rows.split == 'test', 'image'])
        calibration, pool = normal_train[:20], normal_train[20:]
        refs = [official_references(pool, 1, seed)[0] for seed in SEEDS]
        other_refs = {path for shots in SHOTS for seed in SEEDS
                      for path in official_references(pool, shots, seed)}
        excluded_names = {Path(path).name for path in earlier[category]['extended']}
        excluded_paths = set(pd.read_csv(holdout/f'{category}_holdout.csv', usecols=['path']).path)
        eligible = [path for path in pool if path not in other_refs and path not in excluded_paths
                    and Path(path).name not in excluded_names]
        validation = sorted(rng.sample(eligible, VALIDATION_PER_CLASS))
        expected = calibration + refs + validation
        if len(expected) != len(set(expected)) or set(expected) & official_test_paths:
            raise ValueError(f'Validation, calibration, reference or test overlap in {category}')
        plan[category] = dict(calibration=calibration, references=refs, validation=validation)
    return dict(sample_seed=SPLIT_SEED, categories=plan)


def perturb(image, mask, grid, variant, rng):
    mode, size = variant.split('_')
    patch = min(image.shape[:2]) / 32
    area_range = (1.5, 3.0) if size == 'small' else (8., 12.)
    area = rng.uniform(*area_range) * patch**2
    aspect = rng.uniform(.7, 1.4)
    radius_x = np.sqrt(area * aspect / np.pi)
    radius_y = np.sqrt(area / (aspect * np.pi))
    foreground = mask.reshape(grid).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    interior = cv2.erode(foreground, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    locations = np.argwhere(interior if interior.any() else foreground)
    placement = 'pca_foreground'
    if not len(locations):
        # Use locally textured cells away from the border when PCA supplies no foreground.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        size_xy = (grid[1], grid[0])
        mean = cv2.resize(gray, size_xy, interpolation=cv2.INTER_AREA)
        variance = cv2.resize(gray**2, size_xy, interpolation=cv2.INTER_AREA) - mean**2
        pad_y, pad_x = max(1, grid[0]//10), max(1, grid[1]//10)
        central = variance[pad_y:-pad_y, pad_x:-pad_x]
        locations = np.argwhere(central >= np.quantile(central, .75)) + [pad_y, pad_x]
        placement = 'central_texture'
    gy, gx = locations[rng.integers(len(locations))]
    height, width = image.shape[:2]
    cx = np.clip((gx + .5) * patch, radius_x, width - radius_x - 1)
    cy = np.clip((gy + .5) * patch, radius_y, height - radius_y - 1)
    x0, x1 = int(cx - radius_x), min(width, int(np.ceil(cx + radius_x)) + 1)
    y0, y1 = int(cy - radius_y), min(height, int(np.ceil(cy + radius_y)) + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    radius = np.hypot((xx - cx) / radius_x, (yy - cy) / radius_y)
    weight = np.clip((1 - radius) / .25, 0., 1.)[..., None]
    region = image[y0:y1, x0:x1].astype(np.float32)
    if mode == 'tone':
        sign = 1. if region.mean() < 127.5 else -1.
        delta = sign * rng.uniform(18., 42.)
    else:
        noise = rng.uniform(-44., 44., size=(4, 4, 3)).astype(np.float32)
        delta = cv2.resize(noise, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    changed = np.rint(np.clip(region + weight * delta, 0, 255)).astype(np.uint8)
    pixels = int(np.count_nonzero(np.any(changed != region, axis=-1)))
    actual_small = pixels < 4 * patch**2
    if pixels == 0 or actual_small != (size == 'small'):
        raise ValueError(f'Unexpected synthetic defect area for {variant}: {pixels} pixels')
    result = image.copy()
    result[y0:y1, x0:x1] = changed
    return result, pixels, int(actual_small), placement


def score_category(model, augment, data, category, plan):
    banks = []
    for path in plan['references']:
        images = augment(dino.read_rgb(data/path))
        features = [dino.extract(model, image, False)[0] for image in images]
        banks.append(dino.NearestNeighbour(np.concatenate(features)))
    np.random.seed(0)
    torch.manual_seed(0)
    synthetic_rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, CATEGORIES.index(category)]))
    rows = []

    def record(path, variant, split, small, pixels, extracted, placement='none'):
        features, mask, shape = extracted
        for seed, bank in enumerate(banks):
            grid = dino.patch_distances(bank, features, mask, shape)
            global_score, _, pair, _ = local_scores(grid)
            rows.append(dict(category=category, seed=seed, source_path=path, split=split, variant=variant,
                             label=int(variant != 'normal'), small=small, changed_pixels=pixels,
                             placement=placement, global_score=global_score, pair=pair))

    for path in plan['calibration']:
        record(path, 'normal', 'cal', 0, 0, dino.extract(model, dino.read_rgb(data/path), True))
    for path in plan['validation']:
        image = dino.read_rgb(data/path)
        original = dino.extract(model, image, True)
        record(path, 'normal', 'validation', 0, 0, original)
        for variant in VARIANTS[1:]:
            altered, pixels, small, placement = perturb(image, original[1], original[2], variant, synthetic_rng)
            record(path, variant, 'validation', small, pixels, dino.extract(model, altered, True), placement)
    return pd.DataFrame(rows)


def validate_scores(frame, category, plan):
    keys = ['category', 'seed', 'source_path', 'split', 'variant']
    expected = {(category, seed, path, split, variant) for seed in SEEDS
                for split, paths, variants in [('cal', plan['calibration'], ('normal',)),
                                              ('validation', plan['validation'], VARIANTS)]
                for path in paths for variant in variants}
    found = set(frame[keys].itertuples(index=False, name=None))
    if len(frame) != len(expected) or found != expected:
        raise ValueError(f'Unexpected cached paths or variants for {category}')
    if (not np.isfinite(frame[SCORES]).all().all()
            or not frame.label.eq(frame.variant.ne('normal')).all()
            or not frame.small.eq(frame.variant.str.endswith('_small')).all()):
        raise ValueError(f'Invalid labels or scores in cache for {category}')


def predict(frame):
    decisions = []
    for _, group in frame.groupby(['category', 'seed']):
        cal = group.split == 'cal'
        features = group[SCORES].to_numpy(dtype=float)
        scales = [normal_threshold(values) for values in features[cal].T]
        if min(scales) <= 0:
            raise ValueError('Nonpositive P95 for branch normalization')
        normalized = features / scales
        rules = dict(part2=features[:, 0], weighted_3_7=normalized @ [.3, .7],
                     weighted_5_5=normalized @ [.5, .5], geometric=np.sqrt(features.prod(axis=1)),
                     pair_only=features[:, 1], normalized_max=normalized.max(axis=1))
        columns = ['category', 'seed', 'source_path', 'variant', 'label', 'small', 'changed_pixels', 'placement']
        validation = group.loc[~cal, columns]
        for rule, scores in rules.items():
            cut = normal_threshold(scores[cal])
            decisions.append(validation.assign(rule=rule, score=scores[~cal], threshold=cut,
                                               alarm=scores[~cal] > cut))
    return pd.concat(decisions, ignore_index=True)


def summarize(predictions):
    counts = predictions.assign(normal_count=1-predictions.label, defect_count=predictions.label,
                                small_count=predictions.small,
                                fp=predictions.alarm & predictions.label.eq(0),
                                fn=~predictions.alarm & predictions.label.eq(1),
                                small_fn=~predictions.alarm & predictions.small.eq(1))
    per_run = counts.groupby(['category', 'seed', 'rule', 'variant'])[COUNTS].sum()
    totals = counts.groupby('rule')[COUNTS].sum()
    totals['fpr'] = totals.fp / totals.normal_count
    totals['recall'] = 1 - totals.fn / totals.defect_count
    totals['small_recall'] = 1 - totals.small_fn / totals.small_count
    return totals, per_run


def report(predictions, out):
    # The two post-selection ablations must not enter the predefined candidate ranking.
    ablation_totals, ablation_runs = summarize(predictions)
    predictions.to_csv(out/'posthoc_ablation_predictions.csv', index=False)
    ablation_totals.to_csv(out/'posthoc_ablation_summary.csv')
    ablation_runs.reorder_levels(['category', 'seed', 'variant', 'rule']).sort_index().to_csv(
        out/'posthoc_ablation_per_run.csv')

    selection_predictions = predictions[predictions.rule.isin(SELECTION_RULES)]
    selection_predictions.to_csv(out/'predictions.csv', index=False)
    totals, per_run = summarize(selection_predictions)
    per_run.to_csv(out/'per_run.csv')
    baseline = totals.loc['part2']
    totals['eligible'] = ((totals.fp < baseline.fp) & (totals.fn <= baseline.fn)
                          & (totals.small_fn <= baseline.small_fn))
    ranking = ['fp', 'small_fn', 'fn']
    eligible = totals.loc[list(CANDIDATES)].query('eligible').sort_values(ranking)
    selected = (eligible.index[eligible[ranking].eq(eligible.iloc[0][ranking]).all(axis=1)].tolist()
                if len(eligible) else ['part2'])
    status = 'selected' if len(eligible) else 'no_eligible_candidate'
    if len(selected) > 1:
        status = 'tie'
    totals.to_csv(out/'summary.csv')
    save_json(out/'selection.json', dict(status=status, selected=selected, selection_order=ranking,
                                        calibration='linear P95', official_test_images_used=0))
    print(totals.to_string(), flush=True)
    print(f'{status}: {", ".join(selected)}', flush=True)
    print('\nPost-selection ablations:', flush=True)
    print(ablation_totals.loc[['pair_only', 'normalized_max']].to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--plan-only', action='store_true', help='Save split without loading images or the model')
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA'
    split_file = data/'split_csv/1cls.csv'
    if sha256(split_file) != OFFICIAL_SPLIT_SHA256:
        raise ValueError('Unexpected VisA split hash')
    plan = build_plan(pd.read_csv(split_file))
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out/'split_plan.json'
    if plan_path.is_file() and read(plan_path) != plan:
        raise ValueError('Existing output directory contains a different split')
    save_json(plan_path, plan)
    print(f'Saved split with {len(CATEGORIES) * VALIDATION_PER_CLASS} validation source images', flush=True)
    if args.plan_only:
        return
    weights = dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth'
    if sha256(weights) != 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9':
        raise ValueError('Unexpected DINOv2 checkpoint hash')
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    model = None
    tables = []
    with threadpool_limits(1):
        for category, category_plan in plan['categories'].items():
            target = args.out/f'{category}_scores.csv'
            if not target.exists():
                if model is None:
                    model = dino.load_model()
                frame = score_category(model, augment_image, data, category, category_plan)
                validate_scores(frame, category, category_plan)
                temporary = target.with_suffix('.tmp')
                frame.to_csv(temporary, index=False)
                temporary.replace(target)
            frame = pd.read_csv(target)
            validate_scores(frame, category, category_plan)
            tables.append(predict(frame))
            print(f'Finished {category}', flush=True)
    predictions = pd.concat(tables, ignore_index=True)
    report(predictions, args.out)


if __name__ == '__main__':
    main()
