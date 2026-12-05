"""Join saved scores against the common VisA test manifest and plot the eight-shot comparison."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared_protocol.data import load_manifest
from shared_protocol.metrics import image_statistics
from shared_protocol.protocol import CATEGORIES

RESULTS = ROOT / "results"
OUT = RESULTS / "patchcore_comparison"
MODELS = {"Template": "part1_template", "ECC": "part1_ecc_full", "AE": "part1_ae",
          "CLIP": "part2_anomalyclip", "DINO": "part2_dino", "DINO dual": "part3_dualscale",
          "PatchCore": "patchcore_comparison"}
KEYS = ["image_auroc", "pixel_auroc", "image_ap", "pixel_ap", "aupro_03", "image_fpr", "image_fnr"]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def observation(model, category, seed, manifest):
    folder = RESULTS / MODELS[model] / "runs" / category
    run_key = {"AE": f"seed{seed}", "CLIP": "zero_shot_seed0"}.get(model, f"8shot_seed{seed}")
    folder = folder / run_key
    if model == "PatchCore":
        raw = load(OUT / category / f"seed{seed}.json")
        metrics = raw["metrics"]
    else:
        filename = "prediction_manifest.json" if model in ("Template", "ECC") else "run.json"
        raw = load(folder / filename)
        metrics = load(folder / ("metrics_fuse.json" if model == "DINO dual" else "metrics.json"))
    if model == "DINO dual":
        paths = raw["test_paths"]
        scores = raw["configs"]["fuse"]["test_scores"]
        calibration = raw["configs"]["fuse"]["calibration_scores"]
    else:
        paths = [r["path"] for r in raw["test"]]
        scores = [r["score"] for r in raw["test"]]
        calibration = ([r["score"] for r in raw["calibration"]] if model == "AE" else raw["calibration_scores"])
    assert paths == [r["path"] for r in manifest["test"]]
    cal_paths = [r["path"] for r in raw["calibration"]] if model == "AE" else raw["calibration_paths"]
    assert cal_paths == manifest["calibration"]
    if model not in ("CLIP", "AE"):
        assert raw["reference_paths"] == manifest["references"]["8"][str(seed)]
    labels = np.array([r["label"] for r in manifest["test"]], dtype=bool)
    rebuilt = image_statistics(scores, calibration, labels)
    for k in ("image_auroc", "image_ap", "image_fpr", "image_fnr", "image_threshold"):
        assert np.isclose(rebuilt[k], metrics[k], atol=1e-8), (model, category, seed, k)
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    measured = {k: metrics[k] for k in KEYS}
    measured["tpr_at_fpr05_test_roc"] = float(tpr[fpr <= .05].max())
    return measured, np.asarray(scores) > metrics["image_threshold"], labels, (fpr, tpr)


def write_table(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_low_fpr(curves, macro):
    grid = np.arange(251) / 1000
    styles = [
        ("DINO", "AnomalyDINO", "#245f87"),
        ("PatchCore", "PatchCore", "#a3512e"),
        ("DINO dual", "Dual-scale DINO", "#397657"),
    ]
    calibrated = {row["model"]: row for row in macro}
    fig, ax = plt.subplots(figsize=(8.5, 5.1))
    for model, label, color in styles:
        if model not in curves:
            continue
        # At each FPR budget, use the last attainable empirical ROC point.
        attainable = [tpr[np.searchsorted(fpr, grid, side="right") - 1]
                      for fpr, tpr in curves[model]]
        recall = 100 * np.mean(attainable, axis=0)
        ax.step(100 * grid, recall, where="post", color=color, label=label, linewidth=2)
        actual = calibrated[model]
        ax.scatter(100 * actual["image_fpr"], 100 * (1 - actual["image_fnr"]),
                   marker="D", s=48, color=color, edgecolors="white", linewidths=.8, zorder=4)
    ax.axvline(5, linestyle="--", linewidth=1, color="#687482")
    ax.text(5.25, 53, "5% false-alarm budget", color="#516170", fontsize=9)
    ax.set(title="Eight-shot detection at low false-alarm rates",
           xlabel="False-positive rate (%)", ylabel="Anomaly recall (%)",
           xlim=(0, 25), ylim=(50, 100))
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", frameon=False)
    fig.text(.13, .025, "Lines: test ROC averaged over six categories and three seeds.\n"
             "Diamonds: rates at thresholds set using 20 normal calibration images per category.",
             fontsize=9, color="#394c5c")
    fig.tight_layout(rect=(0,.1,1,1))
    fig.savefig(OUT / "low_fpr_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-only", action="store_true")
    args = parser.parse_args()
    names = [m for m in MODELS if m != "PatchCore" or not args.existing_only]
    rows, paired = [], []
    size_counts = {}
    curves = {}
    edges = [0, 1, 4, 16, float("inf")]
    bands = ["<1", "1-4", "4-16", "16+"]
    for category in CATEGORIES:
        manifest = load_manifest(category)
        defect_area = np.array([r.get("anomaly_pixels", 0) / (14 * min(r["width"],r["height"]) / 448)**2
                                for r in manifest["test"]])
        for seed in range(3):
            dino_record = observation("DINO", category, seed, manifest)
            dino = dino_record[1]
            for name in names:
                metrics, pred, labels, roc = (dino_record if name == "DINO"
                                             else observation(name, category, seed, manifest))
                if name in ("DINO", "PatchCore", "DINO dual"):
                    curves.setdefault(name, []).append(roc)
                if name != "CLIP" or seed == 0:
                    rows.append(dict(model=name, category=category, seed=seed, **metrics))
                    for low, high, band in zip(edges, edges[1:], bands):
                        selected = labels & (defect_area >= low) & (defect_area < high)
                        counts = size_counts.setdefault((name,band), [0,0])
                        counts[0] += int((pred & selected).sum())
                        counts[1] += int(selected.sum())
                if name == "DINO":
                    continue
                paired.append(dict(model=name, category=category, seed=seed,
                    anomaly_only_dino=int((labels & dino & ~pred).sum()),
                    anomaly_only_other=int((labels & ~dino & pred).sum()),
                    normal_only_dino_fp=int((~labels & dino & ~pred).sum()),
                    normal_only_other_fp=int((~labels & ~dino & pred).sum())))
    macro = []
    for name in names:
        cells = [r for r in rows if r["model"] == name]
        mean = {k: np.mean([r[k] for r in cells]) for k in [*KEYS, "tpr_at_fpr05_test_roc"]}
        macro.append(dict(model=name, **mean))
    write_table("recall_by_defect_area.csv", [
        dict(model=m, area_in_dino_patches=b, detected=n, decisions=total, recall=n/total)
        for (m,b),(n,total) in size_counts.items()
    ])
    write_table("metrics_per_run.csv", rows)
    write_table("paired_disagreements.csv", paired)
    write_table("macro_metrics.csv", macro)
    print(*macro, sep="\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios":[1.32, 1]})
    by_category = np.array([[np.mean([r["image_auroc"] for r in rows if r["model"] == n and r["category"] == c])
                             for c in CATEGORIES] for n in names])
    display = {"DINO": "AnomalyDINO", "CLIP": "AnomalyCLIP", "DINO dual": "Dual-scale DINO"}
    labels = [display.get(n,n) for n in names]
    ax = axes[0]
    ax.imshow(by_category, cmap="Blues", vmin=.4, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=25, ha="right")
    ax.set_yticks(range(len(names)), labels)
    for i, row in enumerate(by_category):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v>.76 else "#173652")
    ax.set_title("Image AUROC by category", loc="left", fontweight="bold")
    ax = axes[1]
    y = np.arange(len(names))
    ax.barh(y-.17, [100*r["image_fpr"] for r in macro], height=.32, color="#cf7444", label="False alarms (FPR)")
    ax.barh(y+.17, [100*r["image_fnr"] for r in macro], height=.32, color="#37759a", label="Misses (FNR)")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Six-category macro rate (%)")
    ax.set_title("Errors at calibrated thresholds", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    fig.text(.01, .012, "VisA, 960 test images. Few-shot methods: 8 references, 3 seeds. AE: full normal training pool, 3 seeds. AnomalyCLIP: zero-shot.", fontsize=9)
    fig.tight_layout(rect=(0,.065,1,1))
    fig.savefig(OUT / "model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_low_fpr(curves, macro)


if __name__ == "__main__":
    main()
