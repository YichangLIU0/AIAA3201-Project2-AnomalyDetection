"""Run the three frozen 1-shot pooling candidates on the six additional VisA classes."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from run_oneshot_pooling import ROOT, local_scores, normal_threshold
from shared_protocol.protocol import OFFICIAL_SPLIT_SHA256, official_references

sys.path.insert(0, str(ROOT / "methods/part2"))
import run_dino_official as dino

CLASSES = ("macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4")


def run_category(model, augment, rows, category, data, *, shots=1, extra_references=0, extra_scores=None):
    train = sorted(r["image"] for r in rows if r["object"] == category and r["split"] == "train")
    test = sorted((r for r in rows if r["object"] == category and r["split"] == "test"), key=lambda r: r["image"])
    calibration = train[:20]
    if shots != 1 and extra_references:
        raise ValueError('Extra reference configurations are supported only in one-shot')
    reference_sets = [official_references(train[20:], shots, seed) for seed in range(3)]
    reference_sets.extend([path] for path in train[23:23 + extra_references])
    refs = [path for group in reference_sets for path in group]
    if len(set(refs)) != 3 * shots + extra_references or set(refs).intersection(calibration):
        raise ValueError(f'Invalid reference set for {category}')
    assert set(train).isdisjoint(r["image"] for r in test)
    banks = []
    for group in reference_sets:
        features = [dino.extract(model, view, masking=False)[0]
                    for ref in group for view in augment(dino.read_rgb(data/ref))]
        banks.append(dino.NearestNeighbour(np.concatenate(features)))
    records = []
    samples = [dict(image=p, split="cal", label="normal", mask="") for p in calibration] + test
    for sample in samples:
        path = sample["image"]
        rgb = dino.read_rgb(data/path)
        features, mask, shape = dino.extract(model, rgb, masking=True)
        anomalous = sample["label"] != "normal"
        small = False
        if anomalous:
            import cv2
            gt = cv2.imread(str(data/sample["mask"]), cv2.IMREAD_GRAYSCALE)
            if gt is None or gt.shape != rgb.shape[:2] or not gt.any():
                raise ValueError(f"Invalid ground truth for {path}")
            small = np.count_nonzero(gt) < 4 * (min(gt.shape)/32)**2
        for seed, bank in enumerate(banks):
            grid = dino.patch_distances(bank, features, mask, shape)
            global_score, _, pair, _ = local_scores(grid)
            record = dict(category=category, seed=seed, ref="|".join(reference_sets[seed]), path=path, split=sample["split"],
                          label=int(anomalous), small=int(small), global_score=float(global_score), pair=float(pair))
            if extra_scores is not None:
                record.update(extra_scores(grid))
            records.append(record)
    return pd.DataFrame(records)


def evaluate(frame, predictions=None):
    rows = []
    for (category, seed), group in frame.groupby(["category", "seed"]):
        cal = group.loc[group.split == "cal", ["global_score", "pair"]].to_numpy()
        test = group.loc[group.split == "test"]
        raw = test[["global_score", "pair"]].to_numpy()
        scale = np.array([normal_threshold(x) for x in cal.T])
        if min(scale) <= 0:
            raise ValueError(f"Invalid normalization: {category} seed {seed}")
        rules = [("top1pct", cal[:, 0], raw[:, 0]),
                 ("joint_hv_geomean", np.sqrt(cal.prod(axis=1)), np.sqrt(raw.prod(axis=1)))]
        for pct in (50, 70):
            weights = np.array([100-pct, pct])/100
            rules.append((f"weighted_pair_{pct}", (cal/scale)@weights, (raw/scale)@weights))
        small = test.small.to_numpy(bool)
        labels = test.label.to_numpy(bool)
        for rule, normal_scores, scores in rules:
            for point, threshold in (("p95", normal_threshold(normal_scores)), ("max-normal", max(normal_scores))):
                pred = scores > threshold
                if predictions is not None:
                    predictions.append(test[["category", "seed", "path", "label", "small"]].assign(
                        rule=rule, calibration=point, alarm=pred, score=scores, threshold=threshold))
                rows.append(dict(category=category, seed=seed, rule=rule, calibration=point, threshold=threshold,
                                 fp=sum(pred & ~labels), normals=sum(~labels), small_fn=sum(small & ~pred),
                                 small=sum(small), all_fn=sum(labels & ~pred), anomalies=sum(labels),
                                 image_auroc=roc_auc_score(labels,scores), image_ap=average_precision_score(labels,scores)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT / "third_party/AnomalyDINO"
    data = dino.ROOT / "data/VisA"
    split = data / "split_csv/1cls.csv"
    if hashlib.sha256(split.read_bytes()).hexdigest() != OFFICIAL_SPLIT_SHA256:
        raise ValueError("Unexpected VisA split")
    weights = dino.ROOT / "checkpoints/dinov2_vits14_pretrain.pth"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9":
        raise ValueError("DINO weight hash mismatch")
    rows = list(csv.DictReader(split.open(encoding="utf-8-sig")))
    sys.path.insert(0, str(dino.UPSTREAM))
    from src.utils import augment_image
    model = dino.load_model()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = []
    with threadpool_limits(1):
        for category in CLASSES:
            np.random.seed(0)
            torch.manual_seed(0)
            # Use the same query features and mask for all three reference banks.
            frame = run_category(model, augment_image, rows, category, data)
            frame.to_csv(args.out / f"{category}_scores.csv", index=False)
            tables.append(evaluate(frame))
            print(f"Finished {category}: {len(frame)} scores", flush=True)
    pd.concat(tables).to_csv(args.out / "per_run.csv", index=False)


if __name__ == "__main__":
    main()
