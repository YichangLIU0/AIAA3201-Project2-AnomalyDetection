"""Combine matched 1-shot results and compare the three fusion rules by image."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from extend_pooling_visa12 import CLASSES, evaluate

RULES = ("weighted_pair_70", "weighted_pair_50", "joint_hv_geomean")
COUNTS = ["fp", "normals", "small_fn", "small", "all_fn", "anomalies"]


def paired_intervals(predictions):
    """Stratify by category and resample images with all their reference runs."""
    rng = np.random.default_rng(0)
    rows = []
    for (scope, point), group in predictions.groupby(["scope", "calibration"]):
        for metric, relevant in (("fpr", group.label == 0), ("small_fnr", group.small == 1)):
            alarms = group.loc[relevant].pivot(index=["category", "path", "seed"], columns="rule", values="alarm")
            assert alarms.notna().all().all()
            for left, right in combinations(RULES, 2):
                difference = alarms[left].astype(int) - alarms[right].astype(int)
                if metric == "small_fnr":
                    difference = -difference
                assert (difference.groupby(level=["category", "path"]).size() == 3).all()
                images = difference.groupby(level=["category", "path"]).mean()
                bootstrap = np.zeros(5000)
                for _, values in images.groupby(level="category"):
                    bootstrap += rng.choice(values.to_numpy(), (len(bootstrap), len(values))).sum(axis=1)
                low, high = np.quantile(bootstrap / len(images), [0.025, 0.975])
                rows.append(dict(scope=scope, calibration=point, metric=metric, left=left, right=right,
                                 delta=images.mean(), low95=low, high95=high))
    return pd.DataFrame(rows)


def compare_at_matched_fpr(predictions):
    """Use test normals to compare score rankings at shared false-alarm budgets."""
    rows = []
    for (scope, category, seed), group in predictions.groupby(["scope", "category", "seed"]):
        baseline = group.loc[(group.rule == "top1pct") & (group.label == 0)]
        budgets = {"up_to_5pct": len(baseline) // 20, "baseline_fp": int(baseline.alarm.sum())}
        for rule, scored in group.groupby("rule"):
            normal_scores = np.sort(scored.loc[scored.label == 0, "score"])[::-1]
            for budget, allowed in budgets.items():
                threshold = normal_scores[allowed] if allowed < len(normal_scores) else -np.inf
                alarms = scored.score > threshold
                rows.append(dict(scope=scope, category=category, seed=seed, rule=rule, budget=budget,
                                 fp=int((alarms & (scored.label == 0)).sum()), normals=len(normal_scores),
                                 small_fn=int((~alarms & (scored.small == 1)).sum()), small=int(scored.small.sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visa6", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = pd.read_csv(args.visa6 / "per_run.csv").query("shots == 1").assign(scope="original6")
    added_dir = args.out / "additional6"
    saved = pd.read_csv(added_dir / "per_run.csv")
    added_preds = []
    added = evaluate(pd.concat([pd.read_csv(added_dir / f"{c}_scores.csv") for c in CLASSES]), added_preds)
    pd.testing.assert_frame_equal(added.reset_index(drop=True), saved.reset_index(drop=True), check_dtype=False)
    added = added.assign(scope="additional6")
    assert len(original) == len(added) == 6 * 3 * 4 * 2

    runs = pd.concat([original, added], ignore_index=True)
    full = pd.concat([runs, runs.assign(scope="all12")])
    by = full.groupby(["scope", "calibration", "rule"])
    summary = by[COUNTS].sum()
    assert (summary.loc["all12", "normals"] == 962 * 3).all()
    assert (summary.loc["all12", "anomalies"] == 1200 * 3).all()
    summary["fpr"] = summary.fp / summary.normals
    summary["small_fnr"] = summary.small_fn / summary.small
    summary["overall_fnr"] = summary.all_fn / summary.anomalies
    for metric in ("image_auroc", "image_ap"):
        summary["macro_" + metric] = by[metric].mean()
    summary.to_csv(args.out / "summary.csv")
    runs.to_csv(args.out / "per_run.csv", index=False)
    runs.groupby(["scope", "category", "calibration", "rule"])[COUNTS].sum().to_csv(args.out / "per_category.csv")

    columns = ["category", "seed", "path", "label", "small", "rule", "calibration", "alarm", "score"]
    original_preds = pd.read_csv(args.visa6 / "predictions.csv").query("shots == 1")[columns].assign(scope="original6")
    predictions = pd.concat([original_preds, pd.concat(added_preds)[columns].assign(scope="additional6")])
    paired_intervals(pd.concat([predictions, predictions.assign(scope="all12")])).to_csv(
        args.out / "paired_intervals.csv", index=False)
    matched = compare_at_matched_fpr(predictions.loc[predictions.calibration == "max-normal"])
    pd.concat([matched, matched.assign(scope="all12")]).groupby(["scope", "budget", "rule"])[
        ["fp", "normals", "small_fn", "small"]].sum().to_csv(args.out / "matched_fpr.csv")


if __name__ == "__main__":
    main()
