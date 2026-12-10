import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

out = Path(sys.argv[1])
def load(name):
    return json.loads((out / name).read_text(encoding="utf-8"))

def load_csv(name):
    return pd.read_csv(out / name, float_precision="round_trip")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

keys = ["category", "shots", "seed", "configuration"]
counts = ["normal_n", "anomaly_n", "small_n", "tn", "fp", "tp", "fn", "small_fn"]
rank_metrics = ["image_auroc", "image_ap"]

def alias(path):
    return path.replace("\\", "/").casefold()

def rank_metrics_independent(labels, scores):
    pos = int(labels.sum())
    neg = len(labels) - pos
    auc = (rankdata(scores)[labels].sum() - pos * (pos + 1) / 2) / (pos * neg)
    order = np.argsort(scores)[::-1]
    descending = scores[order]
    last_at_score = np.r_[np.flatnonzero(descending[1:] != descending[:-1]), len(scores) - 1]
    tp = labels[order].cumsum()[last_at_score]
    precision = tp / (last_at_score + 1)
    ap = (np.diff(np.r_[0, tp]) / pos * precision).sum()
    return auc, ap

def compare(observed, reference, by):
    joined = observed.merge(reference, on=by, suffixes=("_verify", "_file"),
                            how="outer", validate="1:1", indicator=True)
    assert joined._merge.eq("both").all(), by
    for key in counts:
        assert np.array_equal(joined[f"{key}_verify"], joined[f"{key}_file"]), (by, key)
    for key in rank_metrics:
        assert np.allclose(joined[f"{key}_verify"], joined[f"{key}_file"], atol=1e-13, rtol=0), (by,key)

plan = load("data_split_manifest.json")
seal = load("dev_selection_frozen.json")
protocol = load("protocol.json")
check = load("check2_completed.json")
configs = list(protocol["configurations"])
assert check["frozen_selection_sha256"] == sha(out / "dev_selection_frozen.json")
assert check["results_sha256"] == sha(out / "check2_summary.csv")
assert check["selected_configuration"] == seal["selected_configuration"]
assert check["completed_at_utc"] > seal["frozen_at_utc"]
for k, digest in seal["sealed_inputs"].items():
    assert sha(out / k) == digest, k
block_paths, block_hashes, check_paths, check_hashes = set(), set(), set(), set()
for records in plan["categories"].values():
    inv = records["inventory"]
    assert len(records["check2"]) == len(records["development"]) == 24
    block_paths.update(map(alias, records["blocked"]))
    block_hashes.update(inv[p] for p in records["blocked"])
    check_paths.update(map(alias, records["check2"]))
    check_hashes.update(inv[p] for p in records["check2"])
assert len(check_paths) == len(check_hashes) == 144
assert not check_paths & block_paths and not check_hashes & block_hashes
r = load_csv("dev_reproduction.csv")
assert r.passed.all() and r.published_grid_replays.all()
assert r.mismatched_decisions.eq(0).all() and r.mismatch_changed_pixels.eq(0).all() and r.mismatch_placement.eq(0).all()
calibration = load_csv("calibration_scores.csv")
assert len(calibration) == 1440
by_phase = {}
for phase, split in [("dev","development"), ("check2","check2")]:
    decisions = load_csv(phase + "_per_image.csv")
    assert len(decisions) == 27648
    assert decisions.split.eq(split).all()
    assert set(decisions.configuration) == set(configs)
    assert not decisions.duplicated(keys + ["path","variant"]).any()
    assert set(decisions.shots) == {1,2,4,8}
    assert set(decisions.seed) == {0,1,2}
    assert decisions.small.le(decisions.label).all()
    computed = []
    for (cat, shots, seed, config), g in decisions.groupby(keys):
        cm = calibration.loc[
            calibration.category.eq(cat) & calibration.shots.eq(shots) & calibration.seed.eq(seed)
        ]
        plan_cat = plan["categories"][cat]
        assert set(cm.path) == set(plan_cat["calibration"]) and len(cm) == 20
        assert cm.label.eq(0).all()
        expect = {(item["path"], variant, label, small) for item in plan_cat["dev_samples" if phase == "dev" else "check2_samples"]
                  for variant, label, small in (("normal", 0, 0), (item["synthetic_variant"], 1,
                                                                   int(item["synthetic_variant"].endswith("_small"))))}
        assert set(g[["path","variant","label","small"]].itertuples(index=False, name=None)) == expect
        y, small = g.label.to_numpy(bool), g.small.to_numpy(bool)
        scores = g.score.to_numpy()
        alarm = scores > np.quantile(cm[config].to_numpy(), .95)
        assert np.array_equal(alarm, g.alarm.to_numpy(bool))
        assert np.allclose(np.quantile(cm[config], .95), g.threshold, atol=1e-15, rtol=0)
        auc, ap = rank_metrics_independent(y, scores)
        computed.append(dict(category=cat,shots=shots,seed=seed,configuration=config,
                             normal_n=int((~y).sum()), anomaly_n=int(y.sum()), small_n=int(small.sum()),
                             tn=int((~alarm & ~y).sum()), fp=int((alarm & ~y).sum()), tp=int((alarm & y).sum()),
                             fn=int((~alarm & y).sum()), small_fn=int((~alarm & small).sum()),
                             image_auroc=auc, image_ap=ap))
    per_run = pd.DataFrame(computed)
    assert len(per_run) == 576
    compare(per_run, load_csv(phase + "_per_run.csv"), keys)
    aggregation = {**dict.fromkeys(counts, "sum"), **dict.fromkeys(rank_metrics, "mean")}
    for label, groups in [("by_shot",["shots"]), ("by_category",["category"]), ("summary",[])]:
        by = groups + ["configuration"]
        aggregate = per_run.groupby(by, as_index=False).agg(aggregation)
        compare(aggregate, load_csv(f"{phase}_{label}.csv"), by)
    timing = load_csv(phase + "_timing_per_image.csv")
    assert timing.seconds.gt(0).all()
    feature = timing.component.eq("feature_extraction")
    retrieve = timing.component.eq("cosine_retrieval")
    assert timing.loc[feature & timing.stage.eq(split),"count"].sum() == 288
    assert timing.loc[retrieve & timing.stage.eq(split),"count"].sum() == 1152
    assert len(load_csv(f"{phase}_peak_gpu.csv")) == 24
    by_phase[phase] = dict(scores=len(decisions), independent_per_run_recalculations=len(per_run),
                          by_shot_rows=len(load_csv(f"{phase}_by_shot.csv")),
                          unique_normal_sources=decisions.path.nunique(), finite_retrieval_and_extraction_timing=True)

summary = load_csv("dev_summary.csv").set_index("configuration")
baseline = summary.loc[protocol["baseline"]]
eligible = [c for c in configs if summary.loc[c,"fp"] <= baseline.fp and summary.loc[c,"small_fn"] <= baseline.small_fn]
winner = min(eligible, key=lambda c: tuple(summary.loc[c, ["fn","fp","small_fn"]]) + (configs.index(c),))
assert winner == seal["selected_configuration"] == summary.index[summary.dev_selected][0]
verification = dict(
    status="passed", independently_recomputed=["P95 thresholds", "predictions", *counts, *rank_metrics,
                                              "shot/category/overall aggregates", "DEV selection"],
    phases=by_phase, unique_check2_source_paths=len(check_paths), unique_check2_source_hashes=len(check_hashes),
    frozen_selection_and_artifact_hashes_verified=True, configuration=winner,
)
(out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
print(json.dumps(verification, indent=2))
