"""Paired comparison of three frozen pooling rules and the 448 baseline."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, evaluate_run, read
from shared_protocol.protocol import SHOTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=SHOTS, nargs="+", default=list(SHOTS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-contrast", action="store_true", help="Compare raw and local-contrast pair pooling")
    args = parser.parse_args()
    all_metrics, all_audits, all_predictions = [], [], []
    for shots in dict.fromkeys(args.shots):
        for category in CATEGORIES:
            for seed in SEEDS:
                formal = read(ROOT / "results/part2_dino/runs" / category / f"{shots}shot_seed{seed}" / "metrics.json")
                for point in ("p95", "max-normal"):
                    rows, preds, audit = evaluate_run(
                        category, seed, args.grid_root, point, shots=shots, finalists=True,
                        local_contrast=args.local_contrast,
                    )
                    if point == "p95":
                        all_audits.append(dict(shots=shots, **audit))
                    frame = pd.DataFrame(preds).assign(shots=shots, calibration=point)
                    all_predictions.append(frame)
                    for row in rows:
                        g = frame.loc[frame.rule == row["rule"]]
                        all_metrics.append(dict(shots=shots, calibration=point, **row,
                            image_auroc=roc_auc_score(g.label, g.score), image_ap=average_precision_score(g.label, g.score),
                            **{k: formal[k] for k in ("pixel_auroc", "pixel_ap", "aupro_03")},
                            anomalies=int(g.label.sum())))
        print(f"Finished {shots}-shot", flush=True)
    runs = pd.DataFrame(all_metrics)
    keys = ["shots", "calibration", "rule"]
    counts = ["small", "small_fn", "normals", "fp", "anomalies", "all_fn", "small_fn_at_5pct"]
    if args.local_contrast:
        runs["larger_fn"] = runs.all_fn - runs.small_fn
        counts.extend(("larger_fn", "small_fn_at_baseline_fp", "fp_at_baseline_fp"))
    summaries = []
    for name, data in [("all", runs), ("without_cashew", runs.loc[runs.category != "cashew"])]:
        by = data.groupby(keys)
        summary = by[counts].sum()
        summary["small_recall"] = 1 - summary.small_fn / summary.small
        summary["micro_fpr"] = summary.fp / summary.normals
        for metric in ("image_auroc", "image_ap"):
            summary["macro_" + metric] = by[metric].mean()
            # First average categories within seed, then measure reference-seed variation.
            summary[metric + "_seed_sd"] = data.groupby(keys + ["seed"])[metric].mean().groupby(keys).std()
        summaries.append(summary.reset_index().assign(scope=name))
    args.out.mkdir(exist_ok=True, parents=True)
    for filename, frame in (("summary", pd.concat(summaries)), ("per_run", runs),
                            ("baseline_audit", pd.DataFrame(all_audits)), ("predictions", pd.concat(all_predictions))):
        frame.to_csv(args.out / (filename + ".csv"), index=False)


if __name__ == "__main__":
    main()
