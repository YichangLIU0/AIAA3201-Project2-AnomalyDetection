"""Eight-shot PatchCore comparison on the frozen VisA manifests (run from the repo root)."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/patchcore-inspection/src"),
                str(ROOT / "third_party/patchcore-deps")]
from patchcore.patchcore import PatchCore
from patchcore.sampler import ApproximateGreedyCoresetSampler
from shared_protocol.data import load_manifest, load_mask
from shared_protocol.metrics import image_statistics, pixel_statistics_stream
from shared_protocol.protocol import CATEGORIES, PROTOCOL_ID

WEIGHT_HASH = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
TRANSFORM = transforms.Compose([
    transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def embed(model, path):
    with Image.open(path) as image:
        x = TRANSFORM(image.convert("RGB"))
    h, w = x.shape[-2:]
    x = x[:, :h - h % 14, :w - w % 14]
    features, shapes = model._embed(x[None].cuda(), detach=False, provide_patch_shapes=True)
    return features, tuple(shapes[0]), tuple(x.shape[-2:])


def make_bank(features, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return ApproximateGreedyCoresetSampler(.1, torch.device("cuda")).run(features)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def one_category(model, data, category, out):
    manifest = load_manifest(category)
    seeds = [s for s in range(3) if not (out / category / f"seed{s}.json").exists()]
    if not seeds:
        return
    refs = {s: manifest["references"]["8"][str(s)] for s in seeds}
    calibration = manifest["calibration"]
    test = manifest["test"]
    paths = calibration + [row["path"] for row in test]
    banks = {}
    bank_times = {}
    for seed in seeds:
        start = time.perf_counter()
        bank_input = torch.cat([embed(model, data / p)[0] for p in refs[seed]])
        banks[seed] = make_bank(bank_input, seed)
        del bank_input
        torch.cuda.synchronize()
        bank_times[seed] = time.perf_counter() - start
    grids = {s: [] for s in seeds}
    scores = {s: [] for s in seeds}
    scoring_seconds = dict.fromkeys(seeds, 0.)
    shapes = []
    extract_seconds = 0.
    torch.cuda.reset_peak_memory_stats()
    for i, path in enumerate(paths):
        start = time.perf_counter()
        features, grid_shape, image_shape = embed(model, data / path)
        torch.cuda.synchronize()
        extract_seconds += time.perf_counter() - start
        shapes.append(image_shape)
        for seed in seeds:
            start = time.perf_counter()
            distances = torch.cdist(features, banks[seed]).amin(dim=1).square()
            grid = distances.reshape(grid_shape).cpu().numpy()
            if i == 0:
                cpu_bank = banks[seed].cpu().numpy()
                queries = features[:8].cpu().numpy()
                exact = [np.square(cpu_bank - q).sum(axis=1).min() for q in queries]
                np.testing.assert_allclose(grid.ravel()[:8], exact, rtol=.002, atol=.0001)
            scores[seed].append(float(grid.max()))
            if i >= len(calibration):
                grids[seed].append(grid)
            scoring_seconds[seed] += time.perf_counter() - start
        if i % 50 == 0:
            print(category, i, "/", len(paths), flush=True)
    for seed in seeds:
        def pairs():
            for grid, row, shape in zip(grids[seed], test, shapes[len(calibration):]):
                smooth = gaussian_filter(cv2.resize(grid, shape[::-1], interpolation=cv2.INTER_LINEAR), sigma=4)
                mask = load_mask(row, data)
                yield cv2.resize(smooth, mask.shape[::-1], interpolation=cv2.INTER_LINEAR), mask

        test_scores = scores[seed][len(calibration):]
        cal_scores = scores[seed][:len(calibration)]
        metrics = image_statistics(test_scores, cal_scores, [r["label"] for r in test])
        metrics.update(pixel_statistics_stream(pairs))
        save_json(out / category / f"seed{seed}.json", dict(
            protocol_id=PROTOCOL_ID, category=category, shots=8, seed=seed,
            reference_paths=refs[seed], calibration_paths=calibration, calibration_scores=cal_scores,
            test=[dict(path=r["path"], score=v) for r, v in zip(test, test_scores)],
            metrics=metrics, bank_vectors=len(banks[seed]), bank_bytes=banks[seed].numel()*4,
            bank_seconds=bank_times[seed], feature_ms_including_io=1000*extract_seconds/len(paths),
            search_ms_including_transfer=1000*scoring_seconds[seed]/len(paths),
            peak_gpu_bytes_with_multiple_banks=torch.cuda.max_memory_allocated(),
        ))
        print("saved", category, seed, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    weights = ROOT / "checkpoints/wide_resnet50_2-95faca4d.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == WEIGHT_HASH
    out = ROOT / "results/patchcore_comparison"
    config = dict(upstream="amazon-science/patchcore-inspection@fcaa92f124fb1ad74a7acf56726decd4b27cbcad",
                  weights_sha256=WEIGHT_HASH, layers=["layer2", "layer3"], coreset=.1, shots=8,
                  seeds=[0,1,2], categories=list(CATEGORIES), backbone="wide_resnet50_2 ImageNet1K V1",
                  preprocess="short edge 448 bicubic, ImageNet normalization, bottom/right crop to multiple of 14",
                  embedding="official PatchCore patchsize 3, 1024->1024", score="max squared L2 1-NN",
                  map="bilinear to input, Gaussian sigma=4, bilinear to native dimensions",
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, torchvision=torchvision.__version__,
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise RuntimeError("Existing experiment uses a different configuration")
    save_json(out / "config.json", config)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    backbone = torchvision.models.wide_resnet50_2(weights=None)
    backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = PatchCore(torch.device("cuda"))
    model.load(backbone.eval(), ["layer2","layer3"], torch.device("cuda"), (3,448,448), 1024, 1024)
    for category in CATEGORIES:
        one_category(model, args.data_root, category, out)


if __name__ == "__main__":
    main()
