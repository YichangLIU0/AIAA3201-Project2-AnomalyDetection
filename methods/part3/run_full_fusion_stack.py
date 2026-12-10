"""Cached float32 score extraction for the frozen VisA-six fusion-stack comparison."""
import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_joint_37 import DINOV2_REVISION, WEIGHTS, dino, pair_score
from run_dualscale import project_mask
from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, read
from shared_protocol.data import load_manifest
from shared_protocol.experiments import expected_references
from shared_protocol.protocol import ANOMALYDINO_REVISION, SHOTS, save_json, sha256
from validate_fusion_train import perturb, VARIANTS


GROUPS = [(shots, seed) for shots in SHOTS for seed in SEEDS]
LAYER_RULES = ('last', 'arithmetic', 'geometric')
PLAN_SEED = 20261209


def plan_validation(manifests, colleague):
    rng = random.Random(PLAN_SEED)
    peer = read(colleague)['categories']
    our = read(ROOT/'results/part3_fusion_train_validation/split_plan.json')['categories']
    old_cal = read(ROOT/'results/part3_calibration100_20261204_093248/calibration_split.json')['categories']
    result = {}
    for category, manifest in manifests.items():
        refs = {p for k, s in GROUPS for p in expected_references(manifest, k, s)}
        earlier_holdout = pd.read_csv(ROOT/f'results/part3_oneshot_pooling_holdout_p95/{category}_holdout.csv')
        exclusions = [*refs, *manifest['calibration'], *our[category]['validation'],
                      *old_cal[category]['extended'], *earlier_holdout.path]
        for split in ('development', 'check'):
            exclusions.extend(row['path'] for row in peer[category][split])
        names = {Path(p).name for p in exclusions}
        hashes = {r['sha256'] for r in manifest['inventory']
                  if r['path'] in exclusions or Path(r['path']).name in names or '/test/' in r['path']}
        eligible = {r['sha256']: r['path'] for r in manifest['inventory']
                    if r['path'] in manifest['normal_training_pool'] and r['sha256'] not in hashes}
        selected = rng.sample(sorted(eligible.values()), 48)
        result[category] = {split: selected[i:i+24] for split, i in (('development', 0), ('check', 24))}
    return dict(seed=PLAN_SEED, categories=result)


def extract(model, rgb):
    tensor, shape = model.prepare_image(rgb)
    with torch.inference_mode():
        mid, last = model.model.get_intermediate_layers(
            tensor.unsqueeze(0).to(model.device), n=[5, 11])
    return mid[0].cpu().numpy(), last[0].cpu().numpy(), tuple(shape)


def reference_features(model, images):
    entries = [model.prepare_image(image)[0] for image in images]
    outputs = [[], []]
    # Each reference's eight rotated views have identical tensor dimensions.
    step = 4 if entries[0].shape[-1] * entries[0].shape[-2] <= 530_000 else 2
    for index in range(0, len(entries), step):
        batch = torch.stack(entries[index:index+step]).to(model.device)
        with torch.inference_mode():
            layers = model.model.get_intermediate_layers(batch, n=[5, 11])
        for parts, features in zip(outputs, layers, strict=True):
            parts.append(features.flatten(0, 1).cpu().numpy())
    return [np.concatenate(parts) for parts in outputs]


def sample_rows(model, data, manifest, scope, plan):
    rng = np.random.default_rng(np.random.SeedSequence([PLAN_SEED, CATEGORIES.index(manifest['category'])]))
    items = [(dict(path=p, variant='normal', split='cal', label=0, small=0), None)
             for p in manifest['calibration']]
    if scope == 'validation':
        for split, paths in plan.items():
            items.extend((dict(path=p, variant='normal', split=split, label=0, small=0),
                          VARIANTS[1 + i % 4]) for i, p in enumerate(paths))
    else:
        items.extend((dict(path=row['path'], variant='real', split='test', label=row['label'],
                           small=int(row['label'] and
                                     row['anomaly_pixels'] < 4 * (min(row['height'], row['width'])/32)**2)), None)
                     for row in manifest['test'])
    for metadata, variant in items:
        rgb = dino.read_rgb(data/metadata['path'])
        mid, last, shape = extract(model, rgb)
        mask = model.compute_background_mask(last, shape, threshold=10, masking_type=True).reshape(-1)
        yield metadata, rgb, (mid, last, shape, mask)
        if variant:
            altered, pixels, small, placement = perturb(rgb, mask, shape, variant, rng)
            mid, last, shape = extract(model, altered)
            mask = model.compute_background_mask(last, shape, threshold=10, masking_type=True).reshape(-1)
            yield dict(**{k: v for k, v in metadata.items() if k not in ('variant', 'label', 'small')},
                       variant=variant, label=1, small=small, changed_pixels=pixels, placement=placement), altered, (
                           mid, last, shape, mask)


class CombinedBank:
    """Compute the exact nearest neighbor of every fixed reference block from shared products."""
    def __init__(self, model, data, manifest, augment, cache_root, *, nested_draws=None):
        if nested_draws is None:
            refs = [r for seed in SEEDS for r in expected_references(manifest, 8, seed)]
        else:
            if len(nested_draws) != len(SEEDS) or any(
                    len(draw) != max(SHOTS) or len(set(draw)) != len(draw) for draw in nested_draws):
                raise ValueError('Expected one draw of distinct references per seed')
            refs = [r for draw in nested_draws for r in draw]
        if cache_root is not None:
            cache_root.mkdir(parents=True, exist_ok=True)
            stem = cache_root/f'{manifest["category"]}_{model.smaller_edge_size}'
            grid_file, metadata = stem.with_suffix('.npz'), stem.with_suffix('.json')
        frozen = dict(refs=refs, source_hashes={s['path']:s['sha256'] for s in manifest['inventory']
                                              if s['path'] in refs}, weights=WEIGHTS,
                      indexes=[5,11], resolution=model.smaller_edge_size)
        offsets = [0]
        if cache_root is not None and grid_file.exists() and metadata.exists() and read(metadata) == frozen:
            with np.load(grid_file, allow_pickle=False) as archive:
                self.full = [archive['mid'], archive['last']]
                offsets = archive['offsets'].tolist()
        else:
            tokens = [[], []]
            for path in refs:
                views = reference_features(model, augment(dino.read_rgb(data/path)))
                for index in range(2):
                    tokens[index].append(views[index])
                offsets.append(offsets[-1] + len(tokens[0][-1]))
            self.full = [dino.l2n(np.concatenate(parts)) for parts in tokens]
            if cache_root is not None:
                temporary = grid_file.with_suffix('.tmp.npz')
                np.savez(temporary, mid=self.full[0], last=self.full[1], offsets=offsets)
                temporary.replace(grid_file)
                save_json(metadata, frozen)
        self.ranges = []
        self.reference_ranges = []
        for shots, seed in GROUPS:
            if nested_draws is None:
                paths = expected_references(manifest, shots, seed)
                i = refs.index(paths[0])
                if paths != refs[i:i+shots]:
                    raise ValueError('Reference group does not form a contiguous block')
            else:
                i = seed * max(SHOTS)
            self.ranges.append((offsets[i], offsets[i+shots]))
            self.reference_ranges.append((i, i + shots))
        self.offsets = offsets
        self.device = model.device
        self.max_audit_error = 0.

    def maximum(self, scores):
        return torch.stack([scores[:, lo:hi].amax(1) for lo, hi in self.ranges])

    def shortlist(self, batch, bank, half_bank):
        approx = batch.half() @ half_bank.T
        lengths = np.diff(self.offsets)
        if np.all(lengths == lengths[0]):
            values, ids = approx.reshape(len(batch), -1, int(lengths[0])).topk(k=8)
            starts = torch.tensor(self.offsets[:-1], device=batch.device)
            ids = ids + starts[None,:,None]
        else:
            values, ids = zip(*(approx[:, lo:hi].topk(k=8)
                                for lo, hi in zip(self.offsets[:-1], self.offsets[1:])), strict=True)
            values = torch.stack(values, dim=1)
            ids = torch.stack([cols + lo for cols, lo in zip(ids, self.offsets[:-1])], dim=1)
        del approx
        exact_shortlist = (bank[ids] * batch[:,None,None,:]).sum(dim=-1).amax(-1)
        # Unit-normalized vectors have a conservative FP16 dot-product error bound of .002.
        # An omitted neighbor can beat the approximate winner only within twice that margin.
        ambiguous = (values[...,0] - values[...,-1] <= .004)
        affected = ambiguous.any(dim=0).nonzero().flatten().cpu().tolist()
        for ref in affected:
            selected = ambiguous[:,ref]
            lo, hi = self.offsets[ref:ref+2]
            exact_shortlist[selected,ref] = (batch[selected] @ bank[lo:hi].T).amax(1)
        return torch.stack([exact_shortlist[:, lo:hi].amax(1) for lo, hi in self.reference_ranges])

    def layer_distances(self, queries, index, scope, category, scale):
        bank = torch.from_numpy(self.full[index]).to(self.device)
        half_bank = bank.half()
        layer_maps = []
        audit_needed = True
        for image_index, (_, mid, last, shape, mask) in enumerate(queries):
            features = (mid,last)[index]
            query = torch.from_numpy(dino.l2n(features[mask])).to(self.device)
            output = np.zeros((len(GROUPS), len(mask)), dtype=np.float32)
            chunks = []
            # Bound similarity-buffer size to avoid paging on the 4 GiB laptop GPU.
            for batch in query.split(128):
                if not len(batch):
                    continue
                best = self.shortlist(batch, bank, half_bank)
                if audit_needed:
                    exact = self.maximum(batch[:32] @ bank.T)
                    error = float((exact - best[:, :32]).abs().max().item())
                    self.max_audit_error = max(self.max_audit_error,error)
                    audit_needed = False
                    if error > 8e-6:
                        raise ValueError(f'Accelerated nearest-neighbor check failed: {error}')
                chunks.append((1-best).clamp_min(0))
            if chunks:
                output[:, mask] = torch.cat(chunks, dim=1).cpu().numpy()
            layer_maps.append(output.reshape((len(GROUPS), *shape)))
            if (image_index + 1) % 40 == 0:
                print(f'{scope}: {category} {scale} layer {index} scored {image_index+1} images', flush=True)
        return layer_maps


def run_category(models, data, manifest, augment, top1, scope, plan, out):
    category = manifest['category']
    # Build and score one scale at a time. The deterministic source order provides identical synthetic inputs.
    for scale, model in zip((448, 672), models, strict=True):
        result_path = out/f'{category}_{scale}.csv'
        grids_path = out/f'{category}_{scale}_maps.npz'
        if result_path.exists() and (scope != 'test' or grids_path.exists()):
            continue
        bank = CombinedBank(model, data, manifest, augment, ROOT/'tmp/full_fusion_bank_cache')
        print(f'{scope}: {category} {scale} reference banks ready', flush=True)
        rows = []
        grids = {}
        queries = []
        np.random.seed(0)
        for item, rgb, features in sample_rows(models[0], data, manifest, scope, plan):
            mid, last, shape, mask = features
            if scale == 672:
                mid, last, target_shape = extract(model, rgb)
                mask = project_mask(mask, shape, target_shape)
                shape = target_shape
            queries.append((item, mid, last, shape, mask))
        print(f'{scope}: {category} {scale} extracted {len(queries)} images', flush=True)
        torch.cuda.empty_cache()
        middle_maps = bank.layer_distances(queries, 0, scope, category, scale)
        torch.cuda.empty_cache()
        last_maps = bank.layer_distances(queries, 1, scope, category, scale)
        for image_index, (query, middle, last) in enumerate(zip(queries, middle_maps, last_maps, strict=True)):
            item = query[0]
            maps = dict(last=last, arithmetic=.5*(last+middle), geometric=np.sqrt(last*middle))
            for i, (shots, seed) in enumerate(GROUPS):
                values = {}
                for rule in LAYER_RULES:
                    grid = maps[rule][i]
                    values[f'{rule}_top1'] = float(top1(grid.ravel()))
                    values[f'{rule}_pair'] = pair_score(grid)
                rows.append(dict(category=category, shots=shots, seed=seed, scale=scale, **item, **values))
            if scope == 'test' and item['split'] == 'test':
                grids[f'map_{image_index-20:04d}'] = maps['arithmetic']
        if grids:
            temporary = grids_path.with_name(grids_path.stem + '.tmp.npz')
            np.savez(temporary, **grids)
            temporary.replace(grids_path)
        temporary = result_path.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(result_path)
        save_json(out/f'{category}_{scale}_precision.json',
                  dict(mode='FP16 shortlist with FP32 refinement and ambiguity fallback',
                       max_paired_distance_error=bank.max_audit_error))
        del bank
        torch.cuda.empty_cache()
        print(f'{scope}: {category} {scale} complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--colleague', required=True, type=Path)
    parser.add_argument('--scope', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    if args.scope == 'test' and not (args.out/'selected.json').is_file():
        raise ValueError('Freeze the validation selection before scoring the official split')
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA_pytorch/1cls'
    def revision(path):
        return subprocess.check_output(['git', f'--git-dir={path/".git"}', 'rev-parse', 'HEAD'], text=True).strip()
    if (sha256(dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth') != WEIGHTS
            or revision(dino.UPSTREAM) != ANOMALYDINO_REVISION
            or revision(dino.ROOT/'third_party/dinov2') != DINOV2_REVISION):
        raise ValueError('Unexpected network weights or upstream version')
    manifests = {c: load_manifest(c) for c in CATEGORIES}
    plan = plan_validation(manifests, args.colleague)
    output = args.out/args.scope
    output.mkdir(parents=True, exist_ok=True)
    frozen = args.out/'split_plan.json'
    if frozen.exists() and read(frozen) != plan:
        raise ValueError('The requested validation dataset differs from the frozen split')
    save_json(frozen, plan)
    if args.scope == 'test':
        selection = read(args.out/'selected.json')
        if selection['selected_on'] != 'development' or selection['split_sha256'] != sha256(frozen):
            raise ValueError('The official evaluation does not match the frozen development split')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dino.RESOLUTION = 448
    model448 = dino.load_model()
    dino.RESOLUTION = 672
    model672 = dino.load_model()
    augment, _, top1 = dino.import_upstream()
    with threadpool_limits(1):
        for category, manifest in manifests.items():
            run_category((model448, model672), data, manifest, augment, top1, args.scope,
                         plan['categories'][category], output)
    save_json(output/'environment.json', dict(device=torch.cuda.get_device_name(0),
                                              torch=torch.__version__, weights_sha256=WEIGHTS))


if __name__ == '__main__':
    main()
