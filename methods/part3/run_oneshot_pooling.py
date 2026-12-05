"""Compare fixed image-scoring rules on the saved 1-shot 448 patch grids."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared_protocol.metrics import normal_threshold
from shared_protocol.protocol import CATEGORIES, SEEDS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def local_scores(grid):
    grid = grid.astype(np.float32)
    ranked = np.sort(grid.ravel())
    count = max(1, int(ranked.size * 0.01))
    pair = max((grid[1:] + grid[:-1]).max(), (grid[:, 1:] + grid[:, :-1]).max()) / 2
    diagonal = max((grid[1:, 1:] + grid[:-1, :-1]).max(),
                   (grid[1:, :-1] + grid[:-1, 1:]).max()) / 2
    return ranked[-count:].mean(), ranked[-3:].mean(), pair, max(pair, diagonal)


def local_pair_contrast(grid):
    """Maximum pair mean minus the median of its one-patch foreground ring."""
    grid = grid.astype(np.float32)
    ring = np.ones((3, 4), dtype=bool)
    ring[1, 1:3] = False
    best = 0.0
    # The cache stores zero for masked patches and does not store the mask.
    for oriented in (grid, grid.T):
        pair_mean = (oriented[:, :-1] + oriented[:, 1:]) / 2
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(oriented, 1), (3, 4))
        neighbors = windows[..., ring]
        valid = (oriented[:, :-1] > 0) & (oriented[:, 1:] > 0) & (neighbors > 0).any(axis=-1)
        if valid.any():
            foreground = neighbors[valid]
            median = np.nanmedian(np.where(foreground > 0, foreground, np.nan), axis=1)
            best = max(best, float((pair_mean[valid] - median).max()))
    return best


def evaluate_run(category, seed, cache, operating_point="p95", weighted=False, shots=1, finalists=False,
                 local_contrast=False):
    folder = Path(category) / f"{shots}shot_seed{seed}"
    formal = read(ROOT / "results/part2_dino/runs" / folder / "run.json")
    record = read(ROOT / "results/part3_dualscale/runs" / folder / "run.json")
    manifest = read(ROOT / f"shared_protocol/manifests/{category}.json")
    items = manifest["test"]
    paths = [x["path"] for x in items]
    archive = cache / folder / "grids.npz"
    if (record["test_paths"] != paths or [x["path"] for x in formal["test"]] != paths
            or record["calibration_paths"] != formal["calibration_paths"]
            or record["calibration_paths"] != manifest["calibration"]
            or record["reference_paths"] != formal["reference_paths"]
            or len(formal["reference_paths"]) != shots
            or hashlib.sha256(archive.read_bytes()).hexdigest() != record["grids_sha256"]):
        raise ValueError(f"Input mismatch for {folder}")
    def score_grid(grid):
        scores = local_scores(grid)
        return (*scores, local_pair_contrast(grid)) if local_contrast else scores

    with np.load(archive, allow_pickle=False) as grids:
        cal, test = [
            np.array([score_grid(grids[f"{split}448_{i:04d}"]) for i in range(n)], dtype=float)
            for split, n in [("cal", len(manifest["calibration"])), ("test", len(items))]
        ]
    official_cal = formal["calibration_scores"]
    official_test = np.array([x["score"] for x in formal["test"]])
    cached_original = test[:, 0] > normal_threshold(cal[:, 0])
    official = official_test > normal_threshold(official_cal)
    audit = dict(category=category, seed=seed, max_abs_test_error=max(abs(test[:, 0]-official_test)),
                 max_abs_cal_error=max(abs(cal[:, 0]-official_cal)), decision_flips=int(sum(cached_original != official)))
    choose_threshold = np.max if operating_point == "max-normal" else normal_threshold
    baseline = test[:, 0] > choose_threshold(cal[:, 0])
    labels = np.array([bool(x["label"]) for x in items])
    small = np.array([bool(x["label"]) and x["anomaly_pixels"] < 4 * (min(x["width"], x["height"])/32)**2
                      for x in items])
    # Scale both branches on calibration normals, then recalibrate their maximum.
    names = ("top1pct", "top3", "adjacent_pair", "adjacent_pair_8")
    rules = [(name, cal[:, i], test[:, i]) for i, name in enumerate(names)]
    joint_rules = [("joint", 2), ("joint_8", 3)]
    if local_contrast:
        joint_rules.append(("joint_local_contrast", 4))
    for name, column in joint_rules:
        branches = [0, column]
        scales = [normal_threshold(cal[:, i]) for i in branches]
        if min(scales) <= 0:
            raise ValueError(f"Nonpositive normalization scale for {folder}")
        rules.append((name, (cal[:, branches] / scales).max(axis=1), (test[:, branches] / scales).max(axis=1)))
    # For a geometric mean, constant branch scales cancel against its recalibrated threshold.
    rules.append(("joint_hv_geomean", np.sqrt(cal[:, 0] * cal[:, 2]),
                  np.sqrt(test[:, 0] * test[:, 2])))
    if weighted or finalists:
        # The two endpoints already appear as top1pct and adjacent_pair.
        hv_scales = [normal_threshold(cal[:, i]) for i in (0, 2)]
        hv_cal = cal[:, [0, 2]] / hv_scales
        hv_test = test[:, [0, 2]] / hv_scales
        for pair_percent in ((50, 70) if finalists else range(10, 100, 10)):
            weights = np.array([100 - pair_percent, pair_percent]) / 100
            rules.append((f"weighted_pair_{pair_percent}", hv_cal @ weights, hv_test @ weights))
    if finalists:
        finalist_rules = {"top1pct", "joint_hv_geomean", "weighted_pair_50", "weighted_pair_70"}
        if local_contrast:
            finalist_rules.update(("joint", "joint_local_contrast"))
        rules = [rule for rule in rules if rule[0] in finalist_rules]
    metrics, predictions = [], []
    for name, cal_scores, scores in rules:
        threshold = choose_threshold(cal_scores)
        pred = scores > threshold
        normals = np.sort(scores[~labels])[::-1]
        # Test ROC diagnostic only. All operational decisions above use calibration normals.
        at5 = scores > normals[len(normals) // 20]
        metrics.append(dict(category=category, seed=seed, rule=name, threshold=threshold,
                            small=int(sum(small)), normals=len(normals), small_fn=int(sum(small & ~pred)),
                            all_fn=int(sum(labels & ~pred)), fp=int(sum(~labels & pred)),
                            small_recovered=int(sum(small & ~baseline & pred)),
                            small_lost=int(sum(small & baseline & ~pred)), small_fn_at_5pct=int(sum(small & ~at5))))
        if local_contrast:
            budget = int(sum(baseline & ~labels))
            cutoff = normals[budget] if budget < len(normals) else -np.inf
            comparable = scores > cutoff
            metrics[-1].update(small_fn_at_baseline_fp=int(sum(small & ~comparable)),
                               fp_at_baseline_fp=int(sum(~labels & comparable)))
        predictions.extend(dict(category=category, seed=seed, rule=name, path=p, label=int(l),
                                small=int(sm), score=float(v), threshold=threshold, alarm=int(a))
                           for p, l, sm, v, a in zip(paths, labels, small, scores, pred))
    return metrics, predictions, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-root", type=Path, required=True, help="Directory containing category/1shot_seed*/grids.npz")
    parser.add_argument("--operating-point", choices=("p95", "max-normal"), default="p95",
                        help="Set the final alarm threshold per run using calibration normals only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weighted", action="store_true", help="Sweep horizontal/vertical pair weights in 10 percent steps")
    args = parser.parse_args()
    if args.out is None:
        suffix = "" if args.operating_point == "p95" else "_max_normal"
        if args.weighted:
            suffix = "_weighted" + suffix
        args.out = ROOT / "results" / f"part3_oneshot_pooling{suffix}"
    metrics, predictions, audits = [], [], []
    for category in CATEGORIES:
        for seed in SEEDS:
            rows, pred, audit = evaluate_run(category, seed, args.grid_root, args.operating_point, args.weighted)
            metrics.extend(rows)
            predictions.extend(pred)
            audits.append(audit)
    summary = []
    for scope in ("all", "without_cashew", *CATEGORIES):
        for rule in dict.fromkeys(row["rule"] for row in metrics):
            group = [r for r in metrics if r["rule"] == rule and
                     (scope == "all" or scope == r["category"] or (scope == "without_cashew" and r["category"] != "cashew"))]
            counts = {k: sum(r[k] for r in group) for k in
                      ("small", "normals", "small_fn", "all_fn", "fp", "small_recovered", "small_lost", "small_fn_at_5pct")}
            summary.append(dict(scope=scope, rule=rule, **counts))
            if scope == "all":
                print(f"{rule:14s} small FN {counts['small_fn']}/{counts['small']}, FP {counts['fp']}/{counts['normals']}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("per_run", metrics), ("predictions", predictions), ("baseline_audit", audits)):
        write_csv(args.out / f"{name}.csv", rows)
    print(f"Completed {len(audits)} runs. Output: {args.out.resolve()}")


if __name__ == "__main__":
    main()
