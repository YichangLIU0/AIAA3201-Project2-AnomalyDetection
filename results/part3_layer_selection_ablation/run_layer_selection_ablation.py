"""Train-only DINOv2 layer-selection ablation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits


LAYERS = {3: 2, 6: 5, 9: 8, 12: 11}
CONFIGS = {
    "L3 only": (3,), "L6 only": (6,), "L9 only": (9,), "L12 only": (12,),
    "Arithmetic L3+L12": (3, 12), "Arithmetic L6+L12": (6, 12),
    "Arithmetic L9+L12": (9, 12), "Geometric L6+L12": (6, 12),
}
BASE = "L12 only"
ARITH = "Arithmetic L6+L12"
GEO = "Geometric L6+L12"
CANDIDATES = tuple(CONFIGS)
CONTROL = (BASE, ARITH, GEO)
CHECK_COUNT = 24
CHECK_SEED = 20261210
SOURCE_REV = "6e9e44179a1447d4fcb7821b5cb3a54b92e94e5f"
METRIC_TOLERANCE = 1e-4
SCORE_TOLERANCE = 5e-5
KEYS = ["category", "shots", "seed", "split", "path", "variant", "label", "small"]
COUNTS = ["normal_n", "anomaly_n", "small_n", "tn", "fp", "tp", "fn", "small_fn"]
RANK_METRICS = ["image_auroc", "image_ap"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(path):
    return path.replace("\\", "/").casefold()


def output_json(path, value, freeze=False):
    if freeze and path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def output_csv(path, frame):
    pending = path.with_suffix(".tmp")
    frame.to_csv(pending, index=False)
    pending.replace(path)


def git_rev(repo):
    return subprocess.check_output(["git", "-c", f"safe.directory={repo.as_posix()}",
                                    f"--git-dir={repo / '.git'}", "rev-parse", "HEAD"],
                                   text=True).strip()


def import_protocol(source):
    sys.path[:0] = [str(source / "methods/part3"), str(source)]
    from run_full_fusion_stack import (
        ANOMALYDINO_REVISION, CATEGORIES, DINOV2_REVISION, GROUPS, PLAN_SEED,
        VARIANTS, WEIGHTS, dino, expected_references, load_manifest, perturb,
    )
    return argparse.Namespace(**{key: value for key, value in locals().items() if key != "source"})


def preregister(args, ref):
    prior = args.source / "results/part3_full_stack_audit"
    history_files = {
        "stack": prior / "split_plan.json",
        "peer": args.project / "github_clean_worktree/results/part3_train_only_validation/validation_manifest.json",
        "fusion_train": args.source / "results/part3_fusion_train_validation/split_plan.json",
        "cal100": args.source / "results/part3_calibration100_20261204_093248/calibration_split.json",
        "preparation": args.source / "results/part3_c_preparation/preparation.json",
        "dualscale_heldout": args.project / "github_clean_worktree/results/part3_dualscale/heldout/candle.json",
    }
    history = {key: read(path) for key, path in history_files.items()}
    history_files["local_diagnostic_code"] = (
        args.project / "outputs/part3_cross_layer_diagnostics/diagnose_cross_layer.py"
    )
    if "holdout_path = manifest['normal_training_pool'][-1]" not in (
        history_files["local_diagnostic_code"].read_text(encoding="utf-8-sig")
    ):
        raise ValueError("The local diagnostic source rule changed")
    holdout = args.source / "results/part3_oneshot_pooling_holdout_p95"
    for cat in ref.CATEGORIES:
        history_files[f"pooling_holdout_{cat}"] = holdout / f"{cat}_holdout.csv"

    source_manifest = {c: ref.load_manifest(c) for c in ref.CATEGORIES}
    # Use the frozen inventory as an identity denylist. Never open official test images or masks.
    test_sha = {x["sha256"] for m in source_manifest.values() for x in m["inventory"]
                if "/test/" in x["path"]}
    data = args.project / "data/VisA_pytorch/1cls"
    all_sources, all_blocked_hashes = {}, set(test_sha)
    for cat, manifest in source_manifest.items():
        cal = manifest["calibration"]
        groups = [{"shots": k, "seed": s, "paths": ref.expected_references(manifest, k, s)}
                  for k, s in ref.GROUPS]
        refs = sorted({p for group in groups for p in group["paths"]})
        dev = history["stack"]["categories"][cat]["development"]
        old_check = history["stack"]["categories"][cat]["check"]
        previous = history["peer"]["categories"][cat]
        earlier = history["fusion_train"]["categories"][cat]
        extended_cal = history["cal100"]["categories"][cat]
        holdout_df = pd.read_csv(history_files[f"pooling_holdout_{cat}"], usecols=["path", "ref"])
        exclusions = {
            "calibration": cal, "reference_blocks": refs, "development": dev, "observed_check": old_check,
            "peer_calibration": previous["calibration"],
            "peer_references": [p for g in previous["references"] for p in g["paths"]],
            "peer_development_and_check": [r["path"] for split in ("development", "check")
                                           for r in previous[split]],
            "earlier_pooling_validation": earlier["validation"] + earlier["calibration"] + earlier["references"],
            "extended_calibration": extended_cal["original"] + extended_cal["extended"],
            "pooling_holdout": sorted(set(holdout_df.path) | set(holdout_df.ref)),
            "synthetic_preparation_examples": [r["normal_training_path"] for r in history["preparation"]["examples"]
                                                if r["category"] == cat],
            "cross_layer_diagnostic_probe": [manifest["normal_training_pool"][-1]],
            "dualscale_heldout_normals": history["dualscale_heldout"]["heldout_paths"] if cat == "candle" else [],
        }
        inventory = {r["path"]: r["sha256"] for r in manifest["inventory"]
                     if r["path"].startswith(f"{cat}/train/good/")}
        expected = set(cal) | set(manifest["normal_training_pool"])
        found = {file.relative_to(data).as_posix() for file in (data / cat / "train/good").iterdir()
                 if file.is_file()}
        if expected != set(inventory) or expected != found:
            raise ValueError(f"Local normal-training pool differs from the locked inventory: {cat}")
        print(f"HASH {cat}: {len(inventory)} normal training sources", flush=True)
        for path, digest in inventory.items():
            actual = data / path
            if not actual.resolve().is_relative_to((data / cat / "train/good").resolve()):
                raise ValueError(f"Training image resolves outside the training directory: {path}")
            if sha(actual) != digest:
                raise ValueError(f"Training image content differs from the manifest: {path}")
        by_name = {Path(p).name.casefold(): p for p in inventory}
        mapped = {}
        for name, entries in exclusions.items():
            names = {Path(p).name.casefold() for p in entries}
            if names - by_name.keys():
                raise ValueError(f"Unmatched history paths in {cat}/{name}: {names - by_name.keys()}")
            for original in set(entries):
                if "/Data/Images/Normal/" in original:
                    raw = args.project / "data/VisA" / original
                    canonical_path = by_name[Path(original).name.casefold()]
                    if sha(raw) != inventory[canonical_path]:
                        raise ValueError(f"Historical source alias has different bytes: {original}")
            mapped[name] = sorted(by_name[n] for n in names)
        blocked = set().union(*map(set, mapped.values()))
        all_blocked_hashes.update(inventory[p] for p in blocked)
        primary = [set(cal), set(refs), set(dev), set(old_check)]
        for i, a in enumerate(primary):
            for b in primary[i + 1:]:
                if set(map(canonical, a)) & set(map(canonical, b)) or (
                    {inventory[x] for x in a} & {inventory[x] for x in b}
                ):
                    raise ValueError(f"Historical roles overlap: {cat}")
        if any(inventory[p] in test_sha for p in set.union(*primary)):
            raise ValueError(f"Historical training-side content aliases official test image: {cat}")
        all_sources[cat] = dict(calibration=cal, references=groups, development=dev,
                                observed_check=old_check, excluded_history=mapped,
                                blocked=sorted(blocked), inventory=inventory)

    roles = {role: {e["inventory"][p] for e in all_sources.values() for p in e[role]}
             for role in ("calibration", "development", "observed_check")}
    roles["references"] = {e["inventory"][p] for e in all_sources.values()
                            for group in e["references"] for p in group["paths"]}
    for i, (name, digests) in enumerate(roles.items()):
        for other, previous in list(roles.items())[:i]:
            if digests & previous:
                raise ValueError(f"Cross-category source overlaps between {name} and {other}")
    selected_hashes = set()
    for cat, entries in all_sources.items():
        inventory = entries["inventory"]
        candidates = sorted(
            (p for p, digest in inventory.items() if p not in entries["blocked"] and digest not in all_blocked_hashes),
            key=lambda p: hashlib.sha256(f"layer-check2-{CHECK_SEED}:{p}".encode()).hexdigest(),
        )
        unique = {}
        for path in candidates:
            unique.setdefault(inventory[path], path)
        entries["eligible_check2_unseen_unique"] = len(unique)
        check2 = []
        for digest, path in unique.items():
            if digest not in selected_hashes:
                check2.append(path)
                selected_hashes.add(digest)
                if len(check2) == CHECK_COUNT:
                    break
        entries["check2"] = check2
        entries["check2_samples"] = [
            {"path": p, "sha256": inventory[p], "synthetic_variant": ref.VARIANTS[1 + i % 4]}
            for i, p in enumerate(check2)
        ]
        entries["dev_samples"] = [
            {"path": p, "sha256": inventory[p], "synthetic_variant": ref.VARIANTS[1 + i % 4]}
            for i, p in enumerate(entries["development"])
        ]
    ready = all(len(e["check2"]) == CHECK_COUNT for e in all_sources.values())
    protocol = dict(
        source_checkout=SOURCE_REV, model="Frozen DINOv2 ViT-S/14", checkpoint_sha256=ref.WEIGHTS,
        dinov2_commit=ref.DINOV2_REVISION, anomalydino_commit=ref.ANOMALYDINO_REVISION,
        resolution_short_edge=448, feature_layer_indices=list(LAYERS.values()),
        query_foreground="Shared L12 PCA, threshold 10, adaptive masking, NumPy seed 0 per category and phase",
        reference_foreground="Unmasked, 8 rotations, official reference blocks",
        nn="Independent float32 unit-normalized banks, exhaustive cosine 1-NN, background distances zero",
        fusion="Pointwise equal-weight arithmetic or geometric distance-map fusion before pooling",
        score="Upstream top-1% mean using floor, including zeroed background",
        calibration="Linear P95 on the same 20 normals for each category/shot/reference block/config, NG strictly above P95",
        configurations=CONFIGS, configuration_order=CANDIDATES, baseline=BASE,
        selection="DEV pooled FP <= baseline FP and small_FN <= baseline small_FN, then minimize FN",
        tie_break=["lower FP", "lower small_FN", "declared configuration order"],
        check_scope="All eight frozen DEV candidates evaluated once on CHECK2; DEV winner versus L12 is primary",
        check_does_not_reselect=True,
        independence_scope=("Disjoint from known VisA-six DINO/Part 3 development, holdout, references and calibration. "
                            "Part 1 full-pool AE training used the normal pool in a separate detector."),
        check2_sources_per_category=CHECK_COUNT, check2_order_key=f"SHA256(layer-check2-{CHECK_SEED}:<path>)",
        check2_synthetic_rng_seed=CHECK_SEED,
        dev_synthetic_rng_seed=ref.PLAN_SEED, synthetic_variants=ref.VARIANTS[1:],
        small="Changed area less than four 448-scale patch-equivalents; two of four variants",
        metrics="Counts summed across blocks; AUROC/AP macro-averaged across category-shot-block cells",
        reproduction_gate=dict(score_max_abs=SCORE_TOLERANCE, macro_metric_abs=METRIC_TOLERANCE,
                               require_same_defect_metadata=True, require_same_decisions=True),
    )
    # JSON normalization keeps frozen files stable when verifying after a restart.
    protocol = json.loads(json.dumps(protocol))
    plan = dict(original_split_seed=history["stack"]["seed"],
                source_files_sha256={key: sha(path) for key, path in history_files.items()},
                official_test_metadata_hash_denylists_only=len(test_sha),
                check2_full_size_available=ready, categories=all_sources)
    output_json(args.out / "protocol.json", protocol, freeze=True)
    output_json(args.out / "data_split_manifest.json", plan, freeze=True)
    return plan


def np_atomic(path, **arrays):
    staged = path.with_suffix(".tmp")
    with staged.open("wb") as handle:
        np.savez(handle, **arrays)
    staged.replace(path)


def load_model(args, ref):
    assets = args.project / "tmp/capsules_dino_recompute"
    weights = assets / "checkpoints/dinov2_vits14_pretrain.pth"
    if sha(weights) != ref.WEIGHTS:
        raise ValueError("Unexpected checkpoint SHA256")
    # Use the cached checkpoint with the exact source snapshots from the archived run.
    if git_rev(args.source / "third_party/AnomalyDINO") != ref.ANOMALYDINO_REVISION:
        raise ValueError("Unexpected AnomalyDINO revision")
    if git_rev(args.source / "third_party/dinov2") != ref.DINOV2_REVISION:
        raise ValueError("Unexpected DINOv2 revision")
    ref.dino.ROOT = args.source
    ref.dino.UPSTREAM = args.source / "third_party/AnomalyDINO"
    ref.dino.RESOLUTION = 448
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # The existing loader expects the checkpoint at source/checkpoints. The wrapper and
    # preprocessing are unchanged.
    if sha(args.source / "checkpoints" / weights.name) != ref.WEIGHTS:
        raise ValueError("Unexpected checkpoint at the loader path")
    net = ref.dino.load_model()
    net.model.requires_grad_(False)
    augment, _, top = ref.dino.import_upstream()
    return net, augment, top


def sync():
    torch.cuda.synchronize()


def normalized(x, ref):
    return ref.dino.l2n(x)


@torch.inference_mode()
def build_references(net, augment, ref, paths, data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "reference_metadata.json"
    if status.exists():
        metadata = read(status)
        if metadata["paths"] != paths or not all((folder / f"ref{i:02}.npz").is_file() for i in range(len(paths))):
            raise ValueError("Reference cache does not match the manifest")
        return metadata
    offsets, times = [0], []
    for i, path in enumerate(paths):
        sync()
        start = time.perf_counter()
        views = [net.prepare_image(im)[0] for im in augment(ref.dino.read_rgb(data / path))]
        if len(views) != 8:
            raise ValueError("Expected eight reference rotations")
        step = 4 if views[0].shape[-1] * views[0].shape[-2] <= 530_000 else 2
        tokens = {layer: [] for layer in LAYERS}
        for index in range(0, len(views), step):
            batch = torch.stack(views[index:index + step]).to(net.device)
            feats = net.model.get_intermediate_layers(batch, n=list(LAYERS.values()))
            for layer, array in zip(LAYERS, feats, strict=True):
                tokens[layer].append(array.flatten(0, 1).cpu().numpy())
        sync()
        seconds = time.perf_counter() - start
        values = {f"L{layer}": normalized(np.concatenate(entries), ref) for layer, entries in tokens.items()}
        offsets.append(offsets[-1] + len(values["L12"]))
        times.append(dict(category=path.split("/")[0], stage="references", component="feature_extraction",
                          layer="shared_3_6_9_12", path=path, variant="8_rotations",
                          count=8, seconds=seconds))
        np_atomic(folder / f"ref{i:02}.npz", **values)
    metadata = dict(paths=paths, offsets=offsets, timing=times)
    output_json(status, metadata)
    return metadata


@torch.inference_mode()
def extract_query(net, ref, rgb):
    sync()
    start = time.perf_counter()
    tensor, shape = net.prepare_image(rgb)
    values = net.model.get_intermediate_layers(tensor.unsqueeze(0).to(net.device), n=list(LAYERS.values()))
    values = [a[0].cpu().numpy() for a in values]
    sync()
    seconds = time.perf_counter() - start
    mask = net.compute_background_mask(values[-1], shape, threshold=10, masking_type=True).reshape(-1)
    return dict(mask=mask, grid=np.array(shape), **{
        f"L{layer}": normalized(value[mask], ref) for layer, value in zip(LAYERS, values, strict=True)
    }), seconds


def build_queries(net, ref, cat, entries, split, data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "query_metadata.json"
    if status.exists():
        ready = read(status)
        if not all((folder / f"query{i:03}.npz").is_file() for i in range(len(ready["samples"]))):
            raise ValueError("Query cache is incomplete")
        return ready
    np.random.seed(0)
    seed = ref.PLAN_SEED if split == "development" else CHECK_SEED
    rng = np.random.default_rng(np.random.SeedSequence([seed, ref.CATEGORIES.index(cat)]))
    rows, timing = [], []

    def stash(path, variant, values, seconds, row_split, label=0, small=0, changed_pixels=0, placement=""):
        np_atomic(folder / f"query{len(rows):03}.npz", **values)
        rows.append(dict(path=path, variant=variant, split=row_split, label=label, small=small,
                         changed_pixels=changed_pixels, placement=placement))
        timing.append(dict(category=cat, stage=row_split, component="feature_extraction",
                           layer="shared_3_6_9_12", path=path, variant=variant,
                           count=1, seconds=seconds))

    if split == "development":
        for path in entries["calibration"]:
            rgb = ref.dino.read_rgb(data / path)
            values, seconds = extract_query(net, ref, rgb)
            stash(path, "normal", values, seconds, "cal")
    for i, path in enumerate(entries[split]):
        rgb = ref.dino.read_rgb(data / path)
        values, seconds = extract_query(net, ref, rgb)
        stash(path, "normal", values, seconds, split)
        variant = ref.VARIANTS[1 + i % 4]
        damaged, pixels, small, placement = ref.perturb(rgb, values["mask"], tuple(values["grid"]), variant, rng)
        values, seconds = extract_query(net, ref, damaged)
        stash(path, variant, values, seconds, split, 1, small, pixels, placement)
    ready = dict(samples=rows, timing=timing)
    output_json(status, ready)
    return ready


@torch.inference_mode()
def retrieve_layer(net, ref, cat, entries, split, layer, references, ref_folder, queries, query_folder):
    path = query_folder / f"distances_L{layer}.npz"
    result_meta = query_folder / f"retrieval_L{layer}.json"
    if path.exists() and result_meta.exists():
        return
    torch.cuda.reset_peak_memory_stats()
    offsets = references["offsets"]
    group_ranges = []
    for group in entries["references"]:
        paths = group["paths"]
        first = references["paths"].index(paths[0])
        if paths != references["paths"][first:first + len(paths)]:
            raise ValueError("Historical reference group is not a contiguous block")
        group_ranges.append((offsets[first], offsets[first + len(paths)]))
    boundaries = sorted({b for group in group_ranges for b in group})
    pieces = list(zip(boundaries, boundaries[1:]))
    coverage = [(boundaries.index(lo), boundaries.index(hi)) for lo, hi in group_ranges]
    bank = torch.empty((offsets[-1], 384), dtype=torch.float32, device=net.device)
    for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        with np.load(ref_folder / f"ref{i:02}.npz", allow_pickle=False) as archive:
            bank[lo:hi].copy_(torch.from_numpy(archive[f"L{layer}"]))
    sync()
    maps, timing = {}, []
    for i, row in enumerate(queries["samples"]):
        with np.load(query_folder / f"query{i:03}.npz", allow_pickle=False) as archive:
            mask, grid = archive["mask"], archive["grid"]
            query = torch.from_numpy(archive[f"L{layer}"])
        start = time.perf_counter()
        slabs = []
        for chunk in query.to(net.device).split(256):
            if not len(chunk):
                continue
            similarities = chunk @ bank.T
            segment_max = torch.stack([similarities[:, lo:hi].amax(1) for lo, hi in pieces])
            del similarities
            best = torch.stack([segment_max[lo:hi].amax(0) for lo, hi in coverage])
            slabs.append((1 - best).clamp_min_(0))
        scores = np.zeros((len(ref.GROUPS), len(mask)), dtype=np.float32)
        if slabs:
            scores[:, mask] = torch.cat(slabs, dim=1).cpu().numpy()
        sync()
        seconds = time.perf_counter() - start
        maps[f"map{i:03}"] = scores.reshape(len(ref.GROUPS), *grid)
        timing.append(dict(category=cat, stage=row["split"], component="cosine_retrieval", layer=f"L{layer}",
                           path=row["path"], variant=row["variant"], count=1, seconds=seconds,
                           fg_patches=int(mask.sum()), bank_tokens=offsets[-1]))
    peak = torch.cuda.max_memory_allocated() / 2**20
    np_atomic(path, **maps)
    output_json(result_meta, dict(layer=layer, elapsed_seconds=sum(x["seconds"] for x in timing),
                                  peak_allocated_mib=peak, timing=timing))
    print(f"{split} {cat} L{layer}: exhaustive cosine retrieval {sum(x['seconds'] for x in timing):.1f}s"
          f" | peak allocated {peak:.0f} MiB", flush=True)


def scores_for(ref, configurations, top, cat, folder, queries):
    layers = sorted({l for c in configurations for l in CONFIGS[c]})
    loaded = {}
    for layer in layers:
        with np.load(folder / f"distances_L{layer}.npz", allow_pickle=False) as archive:
            loaded[layer] = dict(archive)
    rows = []
    for i, sample in enumerate(queries["samples"]):
        name = f"map{i:03}"
        for j, (shots, seed) in enumerate(ref.GROUPS):
            scores = {}
            for config in configurations:
                maps = [loaded[layer][name][j] for layer in CONFIGS[config]]
                if len(maps) == 1:
                    fused = maps[0]
                elif config == GEO:
                    fused = np.sqrt(maps[0] * maps[1])
                else:
                    fused = .5 * (maps[0] + maps[1])
                scores[config] = float(top(fused.ravel()))
            rows.append(dict(category=cat, shots=shots, seed=seed, **sample, **scores))
    return pd.DataFrame(rows)


def run_scoring(args, ref, plan, net, augment, top, split, configurations):
    frame, timing, peaks = [], [], []
    data = args.project / "data/VisA_pytorch/1cls"
    layers = sorted({l for config in configurations for l in CONFIGS[config]})
    for cat, entries in plan["categories"].items():
        key = sha(args.out / "data_split_manifest.json")[:16]
        folder = args.cache / key / cat
        ref_dir, query_dir = folder / "refs", folder / split
        ref_paths = [p for g in entries["references"] if g["shots"] == 8 for p in g["paths"]]
        references = build_references(net, augment, ref, ref_paths, data, ref_dir)
        queries = build_queries(net, ref, cat, entries, split, data, query_dir)
        print(f"{split} {cat}: {len(ref_paths)} references, {len(queries['samples'])} queries ready", flush=True)
        for layer in layers:
            retrieve_layer(net, ref, cat, entries, split, layer, references, ref_dir, queries, query_dir)
            perf = read(query_dir / f"retrieval_L{layer}.json")
            timing.extend(perf["timing"])
            peaks.append(dict(category=cat, phase=split, layer=layer, peak_allocated_mib=perf["peak_allocated_mib"]))
        timing.extend(queries["timing"])
        if split == "development":
            timing.extend(references["timing"])
        frame.append(scores_for(ref, configurations, top, cat, query_dir, queries))
    return pd.concat(frame, ignore_index=True), pd.DataFrame(timing), pd.DataFrame(peaks)


def evaluate(raw, configurations, split, calibration=None):
    if calibration is None:
        calibration = raw.loc[raw.split.eq("cal")]
    results, scoring = [], []
    for (cat, shots, seed), g in raw.groupby(["category", "shots", "seed"], sort=False):
        sample = g.loc[g.split.eq(split)]
        cal = calibration.loc[
            calibration.category.eq(cat) & calibration.shots.eq(shots) & calibration.seed.eq(seed)]
        if len(cal) != 20 or cal.label.any() or cal.path.nunique() != 20:
            raise ValueError("Expected the original 20 distinct normal calibration images")
        pos, small = sample.label.to_numpy(bool), sample.small.to_numpy(bool)
        if (len(sample), int(pos.sum()), int(small.sum())) != (48, 24, 12):
            raise ValueError(f"Unbalanced split {split} {cat}: {len(sample)}, {pos.sum()}, {small.sum()}")
        for config in configurations:
            threshold = float(np.quantile(cal[config], .95, method="linear"))
            score = sample[config].to_numpy()
            if not np.isfinite(score).all() or not np.isfinite(threshold):
                raise ValueError("Nonfinite anomaly score")
            alarm = score > threshold
            results.append(dict(split=split, category=cat, shots=shots, seed=seed, configuration=config,
                                threshold=threshold, normal_n=int((~pos).sum()), anomaly_n=int(pos.sum()),
                                small_n=int(small.sum()), tn=int((~alarm & ~pos).sum()),
                                fp=int((alarm & ~pos).sum()), tp=int((alarm & pos).sum()),
                                fn=int((~alarm & pos).sum()), small_fn=int((~alarm & small).sum()),
                                image_auroc=roc_auc_score(pos, score), image_ap=average_precision_score(pos, score)))
            scoring.append(sample[KEYS + ["changed_pixels", "placement"]].assign(
                configuration=config, score=score, threshold=threshold, alarm=alarm.astype(int)))
    return pd.DataFrame(results), pd.concat(scoring, ignore_index=True)


def summarize(results, keys):
    agg = {**dict.fromkeys(COUNTS, "sum"), **dict.fromkeys(RANK_METRICS, "mean")}
    totals = results.groupby(keys + ["configuration"], sort=False, as_index=False).agg(agg)
    totals["fpr"] = totals.fp / totals.normal_n
    totals["fnr"] = totals.fn / totals.anomaly_n
    totals["small_fnr"] = totals.small_fn / totals.small_n
    totals["accuracy"] = (totals.tp + totals.tn) / (totals.normal_n + totals.anomaly_n)
    totals["recall"] = totals.tp / totals.anomaly_n
    totals["precision"] = totals.tp / (totals.tp + totals.fp)
    totals["f1"] = 2 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)
    return totals


def grid_baseline(args):
    csv_file = args.source / "results/part3_combination_grid/dev_grid_360.csv"
    id_map = {"last__top1__448__P95": BASE, "arithmetic__top1__448__P95": ARITH,
              "geometric__top1__448__P95": GEO}
    return pd.read_csv(csv_file).loc[lambda frame: frame.config_id.isin(id_map)].assign(
        configuration=lambda frame: frame.config_id.map(id_map)
    ).set_index("configuration")


def reproduce(args, ref, raw):
    print("REPRODUCTION compare new scores against archived DEV and published grid", flush=True)
    original_parts = []
    for category in ref.CATEGORIES:
        file = args.source / f"results/part3_full_stack_audit/validation/{category}_448.csv"
        with file.open(newline="", encoding="utf-8-sig") as handle:
            original_parts.append(pd.DataFrame(row for row in csv.DictReader(handle)
                                               if row["split"] in ("cal", "development")))
    old = pd.concat(original_parts, ignore_index=True).rename(
        columns={"last_top1": BASE, "arithmetic_top1": ARITH, "geometric_top1": GEO})
    old = old.astype({**dict.fromkeys(["shots", "seed", "label", "small"], int),
                      **dict.fromkeys(CONTROL, float)})
    old["changed_pixels"] = pd.to_numeric(old.changed_pixels).fillna(0).astype(int)
    new_rows, new_predictions = evaluate(raw, CONTROL, "development")
    old_rows, old_predictions = evaluate(old, CONTROL, "development")
    old_total = summarize(old_rows, []).set_index("configuration")
    new_total = summarize(new_rows, []).set_index("configuration")
    grid = grid_baseline(args)
    merged = old_predictions.merge(new_predictions, on=KEYS + ["configuration"], suffixes=("_old", "_new"),
                                   validate="1:1", how="outer", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Archived and new DEV sample identities differ")
    scores = old.merge(raw, on=KEYS, suffixes=("_old", "_new"), validate="1:1", how="outer", indicator=True)
    if not scores._merge.eq("both").all():
        raise ValueError("Archived and new full DEV/calibration sample identities differ")
    records = []
    for config in CONTROL:
        pairs = merged.loc[merged.configuration.eq(config)]
        actual, prior = new_total.loc[config], old_total.loc[config]
        published = grid.loc[config]
        row = dict(configuration=config, new_fp=int(actual.fp), new_fn=int(actual.fn),
                   new_small_fn=int(actual.small_fn), archive_fp=int(published.fp), archive_fn=int(published.fn),
                   archive_small_fn=int(published.small_fn), new_image_auroc=float(actual.image_auroc),
                   archive_image_auroc=float(published.auc), new_image_ap=float(actual.image_ap),
                   archive_image_ap=float(published.ap),
                   max_abs_score_difference=float((scores[f"{config}_old"] - scores[f"{config}_new"]).abs().max()),
                   max_abs_threshold_difference=float((pairs.threshold_old - pairs.threshold_new).abs().max()),
                   mismatched_decisions=int((pairs.alarm_old != pairs.alarm_new).sum()),
                   mismatch_changed_pixels=int((pairs.changed_pixels_old != pairs.changed_pixels_new).sum()),
                   mismatch_placement=int((pairs.placement_old != pairs.placement_new).sum()))
        row["published_grid_replays"] = (
            (prior.fp, prior.fn, prior.small_fn) == (published.fp, published.fn, published.small_fn)
            and abs(prior.image_auroc - published.auc) < 1e-12 and abs(prior.image_ap - published.ap) < 1e-12
        )
        row["passed"] = bool(
            row["published_grid_replays"]
            and (actual.fp, actual.fn, actual.small_fn) == (published.fp, published.fn, published.small_fn)
            and not any(row[k] for k in ("mismatched_decisions", "mismatch_changed_pixels", "mismatch_placement"))
            and row["max_abs_score_difference"] <= SCORE_TOLERANCE
            and abs(actual.image_auroc - published.auc) <= METRIC_TOLERANCE
            and abs(actual.image_ap - published.ap) <= METRIC_TOLERANCE
        )
        records.append(row)
    output_csv(args.out / "dev_reproduction.csv", pd.DataFrame(records))
    diff_columns = KEYS + [f"{config}_{suffix}" for config in CONTROL for suffix in ("old", "new")]
    output_csv(args.out / "dev_reproduction_score_differences.csv", scores[diff_columns])
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    if not all(x["passed"] for x in records if x["configuration"] in (BASE, ARITH)):
        raise RuntimeError("Historical DEV reproduction gate did not pass. Selection remains pending.")


def audit_pairs(predictions, split, winner):
    wide = predictions.pivot(index=KEYS, columns="configuration", values="alarm").reset_index()
    rows = []
    for current in CANDIDATES:
        if current == BASE:
            continue
        others = set(CONFIGS[current]) - {12}
        controls = [BASE]
        if len(CONFIGS[current]) == 2:
            controls.extend(f"L{l} only" for l in sorted(others))
        for control in controls:
            for kind, mask in (
                ("normal", wide.label.eq(0)), ("synthetic", wide.label.eq(1)), ("small", wide.small.eq(1))
            ):
                a, b = wide.loc[mask, [current, control]].to_numpy(bool).T
                rows.append(dict(split=split, configuration=current, control=control, selected=current == winner,
                                 sample_group=kind, candidate_alarm_only=int((a & ~b).sum()),
                                 control_alarm_only=int((~a & b).sum()), both_alarm=int((a & b).sum()),
                                 neither_alarm=int((~a & ~b).sum())))
    for config in [c for c in CANDIDATES if len(CONFIGS[c]) == 2]:
        middle = f"L{CONFIGS[config][0]} only"
        for kind, mask in (("synthetic", wide.label.eq(1)), ("small", wide.small.eq(1))):
            for state, keep in {
                "both_single_layers_hit": wide[middle].eq(1) & wide[BASE].eq(1),
                "only_intermediate_hit": wide[middle].eq(1) & wide[BASE].eq(0),
                "only_L12_hit": wide[middle].eq(0) & wide[BASE].eq(1),
                "both_single_layers_miss": wide[middle].eq(0) & wide[BASE].eq(0),
            }.items():
                cell = wide.loc[mask & keep, config]
                rows.append(dict(split=split, configuration=config, control="component outcomes: " + state,
                                 selected=config == winner, sample_group=kind,
                                 candidate_alarm_only=None, control_alarm_only=None,
                                 both_alarm=None, neither_alarm=None, group_n=len(cell), fusion_alarm=int(cell.sum())))
    return pd.DataFrame(rows)


def write_phase(args, phase, runs, predictions, timing, peaks, winner):
    output_csv(args.out / f"{phase}_per_image.csv", predictions)
    output_csv(args.out / f"{phase}_per_run.csv", runs)
    output_csv(args.out / f"{phase}_by_shot.csv", summarize(runs, ["shots"]))
    output_csv(args.out / f"{phase}_by_category.csv", summarize(runs, ["category"]))
    output_csv(args.out / f"{phase}_paired_decisions.csv", audit_pairs(predictions, phase, winner))
    output_csv(args.out / f"{phase}_timing_per_image.csv", timing)
    output_csv(args.out / f"{phase}_peak_gpu.csv", peaks)
    timed = timing.groupby(["stage", "component", "layer"], sort=False, as_index=False).agg(
        timed_calls=("seconds", "size"), input_count=("count", "sum"), total_s=("seconds", "sum"),
        median_call_s=("seconds", "median"), mean_call_s=("seconds", "mean"))
    output_csv(args.out / f"{phase}_timing_summary.csv", timed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "source", "out", "cache"):
        parser.add_argument(f"--{name}", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--stage", choices=("plan", "dev", "check2"), required=True)
    args = parser.parse_args()
    if git_rev(args.source) != SOURCE_REV:
        raise ValueError("Use the pinned project source checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    ref = import_protocol(args.source)
    plan = preregister(args, ref) if args.stage != "check2" else read(args.out / "data_split_manifest.json")
    if args.stage == "plan":
        return
    frozen = args.out / "dev_selection_frozen.json"
    if args.stage == "check2":
        selection = read(frozen)
        for name, digest in selection["sealed_inputs"].items():
            if sha(args.out / name) != digest:
                raise ValueError(f"Frozen selection input changed: {name}")
        if not plan["check2_full_size_available"]:
            raise ValueError("The balanced 24-per-class CHECK2 is unavailable")
        check2_paths = [p for e in plan["categories"].values() for p in e["check2"]]
        seen_paths = [p for e in plan["categories"].values() for p in e["blocked"]]
        inventory = {p: h for e in plan["categories"].values() for p, h in e["inventory"].items()}
        holdout_hashes = {inventory[p] for p in check2_paths}
        if (len(holdout_hashes) != len(check2_paths) or
            set(map(canonical, check2_paths)) & set(map(canonical, seen_paths)) or
            holdout_hashes & {inventory[p] for p in seen_paths}):
            raise ValueError("CHECK2 is not isolated")
        for p in check2_paths:
            if sha(args.project / "data/VisA_pytorch/1cls" / p) != inventory[p]:
                raise ValueError(f"CHECK2 image changed after DEV freeze: {p}")
        output_json(args.out / "check2_isolation.json", dict(
            sources=len(check2_paths), unique_sha256=len(holdout_hashes), mixed_roles_path_matches=0,
            mixed_roles_sha256_matches=0, official_test_sha256_matches=0,
            checked_after_dev_freeze_sha256=sha(frozen), all_sources_from_normal_training=True))
    print(f"RUN {args.stage} on {torch.cuda.get_device_name(0)}", flush=True)
    model, augment, top = load_model(args, ref)
    output_json(args.out / "environment.json", dict(
        torch=torch.__version__, torchvision=__import__("torchvision").__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0), numpy=np.__version__, sklearn=sklearn.__version__,
        opencv=cv2.__version__, pandas=pd.__version__, python=sys.version,
        source_checkout=SOURCE_REV, checkpoint_sha256=ref.WEIGHTS,
        precision="float32 normalized embeddings, highest precision CUDA matmul, TF32 disabled"), freeze=True)
    with threadpool_limits(1):
        cv2.setNumThreads(1)
        if args.stage == "dev":
            historical, _, _ = run_scoring(args, ref, plan, model, augment, top, "development", CONTROL)
            reproduce(args, ref, historical)
            raw, timing, peaks = run_scoring(args, ref, plan, model, augment, top, "development", CANDIDATES)
            runs, predictions = evaluate(raw, CANDIDATES, "development")
            summary = summarize(runs, [])
            base = summary.loc[summary.configuration.eq(BASE)].iloc[0]
            summary["dev_admissible"] = (summary.fp <= base.fp) & (summary.small_fn <= base.small_fn)
            eligible = summary[summary.dev_admissible].sort_values(["fn", "fp", "small_fn"], kind="stable")
            winner = eligible.iloc[0].configuration
            summary["dev_selected"] = summary.configuration.eq(winner)
            output_csv(args.out / "dev_summary.csv", summary)
            output_csv(args.out / "calibration_scores.csv", raw.loc[raw.split.eq("cal")])
            write_phase(args, "dev", runs, predictions, timing, peaks, winner)
            sealed = ["protocol.json", "data_split_manifest.json", "dev_summary.csv", "dev_reproduction.csv",
                      "dev_per_image.csv", "calibration_scores.csv", "environment.json"]
            record = dict(selected_on="development", selected_configuration=winner,
                          pool_caps=dict(fp=int(base.fp), small_fn=int(base.small_fn)),
                          check2_evaluated=False, check2_used_for_selection=False,
                          check2_evaluation_configurations=CANDIDATES,
                          sealed_inputs={name: sha(args.out / name) for name in sealed})
            if frozen.exists():
                if read(frozen)["sealed_inputs"] != record["sealed_inputs"]:
                    raise ValueError("A rerun would change the existing DEV freeze")
            else:
                output_json(frozen, dict(**record, frozen_at_utc=datetime.now(timezone.utc).isoformat()))
        else:
            winner = selection["selected_configuration"]
            raw, timing, peaks = run_scoring(args, ref, plan, model, augment, top, "check2", CANDIDATES)
            cal = pd.read_csv(args.out / "calibration_scores.csv", float_precision="round_trip")
            runs, predictions = evaluate(raw, CANDIDATES, "check2", cal)
            summary = summarize(runs, [])
            summary["frozen_dev_selected"] = summary.configuration.eq(winner)
            output_csv(args.out / "check2_summary.csv", summary)
            write_phase(args, "check2", runs, predictions, timing, peaks, winner)
            output_json(args.out / "check2_completed.json", dict(
                frozen_selection_sha256=sha(frozen), completed_at_utc=datetime.now(timezone.utc).isoformat(),
                results_sha256=sha(args.out / "check2_summary.csv"), selected_configuration=winner))
    print(summary.to_string(index=False), flush=True)
    print(f"COMPLETED {args.stage}: frozen DEV winner {winner}", flush=True)


if __name__ == "__main__":
    main()
