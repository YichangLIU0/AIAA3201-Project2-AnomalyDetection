"""Eight-shot PaDiM-style comparison using ResNet18 layer1/2/3 and regularized per-position covariance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import models, transforms

from shared_protocol.data import load_manifest, load_mask
from shared_protocol.metrics import image_statistics, pixel_statistics_stream
from shared_protocol.protocol import CATEGORIES, PROTOCOL_ID

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/padim_8shot"
GRID, DIM, RIDGE = 56, 32, 0.01
PREPROCESS = transforms.Compose([
    transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def extract(net, path, channels):
    with Image.open(path) as img:
        x = PREPROCESS(img.convert("RGB"))
    h, w = x.shape[-2:]
    x = x[:, :h-h%14, :w-w%14].unsqueeze(0).to(channels.device)
    shape = tuple(x.shape[-2:])
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    maps = []
    for layer in (net.layer1, net.layer2, net.layer3):
        x = layer(x)
        maps.append(F.interpolate(x, (GRID, GRID), mode="bilinear", align_corners=False))
    values = torch.cat(maps, dim=1)[0, channels].flatten(1).T
    return values, shape


def run(net, channels, data, category, seed, identity):
    out = OUT / category / f"seed{seed}.json"
    manifest = load_manifest(category)
    refs = manifest["references"]["8"][str(seed)]
    cal = manifest["calibration"]
    test = manifest["test"]
    if out.exists():
        prior = json.loads(out.read_text(encoding="utf8"))
        if (prior["config"] != identity or prior["reference_paths"] != refs or prior["calibration_paths"] != cal
                or [r["path"] for r in prior["test"]] != [r["path"] for r in test]):
            raise ValueError(f"Existing result differs from the requested configuration: {out}")
        print("Already complete:", category, seed, flush=True)
        return
    print("Fitting", category, seed, flush=True)
    bank = torch.stack([extract(net, data / p, channels)[0] for p in refs], dim=1)
    mean = bank.mean(dim=1)
    centered = bank - mean[:, None, :]
    cov = centered.transpose(1, 2) @ centered / (len(refs)-1)
    factor = torch.linalg.cholesky(cov + RIDGE * torch.eye(DIM, device=channels.device))
    scores, grids, shapes = [], [], []
    for i, path in enumerate(cal + [r["path"] for r in test]):
        embedding, hw = extract(net, data / path, channels)
        z = torch.linalg.solve_triangular(factor, (embedding-mean).unsqueeze(-1), upper=False)
        grid = z.flatten(1).norm(dim=1).reshape(GRID, GRID).cpu().numpy()
        smooth = gaussian_filter(cv2.resize(grid, hw[::-1]), sigma=4)
        scores.append(float(smooth.max()))
        if i >= len(cal):
            grids.append(grid)
            shapes.append(hw)
        if (i+1) % 50 == 0:
            print(category, seed, i+1, "images", flush=True)

    def pairs():
        for row, grid, hw in zip(test, grids, shapes):
            mask = load_mask(row, data)
            smooth = gaussian_filter(cv2.resize(grid, hw[::-1]), sigma=4)
            yield cv2.resize(smooth, mask.shape[::-1]), mask

    metrics = image_statistics(scores[len(cal):], scores[:len(cal)], [r["label"] for r in test])
    print("Evaluating native-resolution maps", category, seed, flush=True)
    metrics.update(pixel_statistics_stream(pairs))
    result = dict(config=identity, category=category, seed=seed, shots=8, reference_paths=refs,
                  calibration_paths=cal, calibration_scores=scores[:len(cal)], metrics=metrics,
                  test=[dict(path=r["path"], score=s) for r,s in zip(test,scores[len(cal):])])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    tmp.replace(out)
    print("Saved", out, flush=True)


def summarize():
    keys = ("image_auroc","pixel_auroc","image_ap","pixel_ap","aupro_03","image_fpr","image_fnr")
    metrics = []
    identity = None
    for c in CATEGORIES:
        for s in range(3):
            path = OUT / c / f"seed{s}.json"
            if not path.exists():
                raise SystemExit(f"Missing run: {path}")
            row = json.loads(path.read_text(encoding="utf8"))
            if (row["category"],row["seed"],row["shots"]) != (c,s,8) or (identity and identity != row["config"]):
                raise ValueError(f"Incompatible result: {path}")
            identity = row["config"]
            metrics.append(row["metrics"])
    with (ROOT / "results/patchcore_comparison/macro_metrics.csv").open(encoding="utf8") as f:
        rows = [{k:r[k] for k in ("model",*keys)} for r in csv.DictReader(f) if r["model"] in ("DINO","PatchCore")]
    rows.append(dict(model="PaDiM-8shot", **{k:np.mean([r[k] for r in metrics]) for k in keys}))
    with (OUT/"comparison.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["model",*keys])
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", OUT/"comparison.csv")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path)
    parser.add_argument("--categories",nargs="+",choices=CATEGORIES,default=CATEGORIES)
    parser.add_argument("--seeds",nargs="+",type=int,choices=(0,1,2),default=(0,1,2))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        return summarize()
    if args.data_root is None:
        parser.error("--data-root is required for inference")
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if not digest.startswith("f37072fd"):
        raise ValueError(f"Unexpected ResNet18 weights: {weights}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.eval().to(device)
    channels = torch.randperm(448,generator=torch.Generator().manual_seed(0))[:DIM].to(device)
    identity = dict(protocol=PROTOCOL_ID, weights_sha256=digest, grid=GRID, ridge=RIDGE,
                    channel_indices=channels.tolist(), runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print("Device:", device, flush=True)
    for category in args.categories:
        for seed in args.seeds:
            run(net,channels,args.data_root,category,seed,identity)


if __name__ == "__main__":
    main()
