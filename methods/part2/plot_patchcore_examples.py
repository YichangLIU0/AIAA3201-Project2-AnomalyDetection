"""Recreate a paired example figure using hash-verified formal DINO and CLIP maps."""
import argparse
import hashlib
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import run_patchcore_comparison as pc
from compare_saved_models import OUT, RESULTS, load


@pc.torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--server-maps", type=Path, required=True)
    args = parser.parse_args()
    category = "candle"
    manifest = pc.load_manifest(category)
    patch = load(OUT / category / "seed0.json")
    runs = {}
    limits = {}
    for key, folder, subdir in [
        ("DINO", "part2_dino", "8shot_seed0"),
        ("AnomalyCLIP", "part2_anomalyclip", "zero_shot_seed0"),
    ]:
        base = RESULTS / folder / "runs" / category / subdir
        runs[key] = load(base / "run.json")
        limits[key] = load(base / "metrics.json")["image_threshold"]
    limits["PatchCore"] = patch["metrics"]["image_threshold"]
    runs["PatchCore"] = patch
    labels = np.array([r["label"] for r in manifest["test"]], dtype=bool)
    predictions = {key: np.array([r["score"] for r in run["test"]]) > limits[key] for key, run in runs.items()}
    selected = []
    rules = [(labels & predictions["PatchCore"] & ~predictions["DINO"], "DINO miss / PC hit"),
             (labels & ~predictions["PatchCore"] & predictions["DINO"], "DINO hit / PC miss"),
             (labels & ~predictions["PatchCore"] & ~predictions["DINO"], "DINO + PC miss")]
    for eligible, title in rules:
        indices = np.flatnonzero(eligible)
        if len(indices):
            selected.append((int(indices[0]), title))
    assert selected
    pc.torch.backends.cuda.matmul.allow_tf32 = False
    pc.torch.backends.cudnn.allow_tf32 = False
    backbone = pc.torchvision.models.wide_resnet50_2(weights=None)
    weights = pc.ROOT / "checkpoints/wide_resnet50_2-95faca4d.pth"
    backbone.load_state_dict(pc.torch.load(weights, map_location="cpu", weights_only=True))
    model = pc.PatchCore(pc.torch.device("cuda"))
    model.load(backbone.eval(), ["layer2","layer3"], pc.torch.device("cuda"), (3,448,448), 1024, 1024)
    bank = pc.make_bank(pc.torch.cat([pc.embed(model, args.data_root / p)[0] for p in patch["reference_paths"]]), 0)
    fig, axes = plt.subplots(len(selected), 5, figsize=(13, 2.8*len(selected)), squeeze=False)
    for row, (idx, rule) in enumerate(selected):
        sample = manifest["test"][idx]
        path = args.data_root / sample["path"]
        image = np.asarray(Image.open(path).convert("RGB"))
        mask = pc.load_mask(sample, args.data_root)
        feat, shape, hw = pc.embed(model, path)
        grid = pc.torch.cdist(feat, bank).amin(dim=1).square().reshape(shape).cpu().numpy()
        np.testing.assert_allclose(grid.max(), patch["test"][idx]["score"], rtol=.001, atol=.0001)
        smooth = gaussian_filter(cv2.resize(grid, hw[::-1]), sigma=4)
        maps = {"PatchCore": cv2.resize(smooth, mask.shape[::-1])}
        for key, folder, sub in [("DINO","dino","8shot_seed0"),("AnomalyCLIP","anomalyclip","zero_shot_seed0")]:
            record = runs[key]["test"][idx]
            assert sample["path"] == record["path"]
            saved = args.server_maps / folder / category / sub / record["map"]
            assert hashlib.sha256(saved.read_bytes()).hexdigest() == record["map_sha256"]
            maps[key] = np.load(saved)
        axes[row,0].imshow(image)
        axes[row,0].set_title(f"{path.name} | {rule}", fontsize=10)
        axes[row,1].imshow(image)
        axes[row,1].contour(mask, levels=[.5], colors=["#39ff8e"], linewidths=1)
        axes[row,1].set_title("Defect outline", fontsize=10)
        for col, key in enumerate(["DINO","PatchCore","AnomalyCLIP"], start=2):
            heat = maps[key]
            axes[row,col].imshow(image)
            lo, hi = np.percentile(heat,[1,99.9])
            axes[row,col].imshow(heat, cmap="inferno", alpha=.65, vmin=lo, vmax=hi)
            axes[row,col].contour(mask, levels=[.5], colors=["#39ff8e"], linewidths=.7)
            score = runs[key]["test"][idx]["score"]
            decision = "NG" if predictions[key][idx] else "OK"
            axes[row,col].set_title(f"{key}  {decision}\n{score:.3f} / {limits[key]:.3f}", fontsize=10)
        for ax in axes[row]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "paired_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print([(manifest["test"][i]["path"], rule) for i, rule in selected])


if __name__ == "__main__":
    main()
