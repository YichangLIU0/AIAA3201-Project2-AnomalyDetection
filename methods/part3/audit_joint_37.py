"""Re-evaluate the frozen 3/7 image score against course baselines on VisA-six."""
import argparse
import gc
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_oneshot_pooling import CATEGORIES, ROOT, SEEDS, normal_threshold, read
from methods.part2 import run_dino_official as dino
from methods.part1.template import TemplateDetector
from shared_protocol.data import load_manifest, load_mask, verify_inventory
from shared_protocol.experiments import expected_references
from shared_protocol.metrics import image_statistics
from shared_protocol.protocol import ANOMALYDINO_REVISION, SHOTS, save_json, sha256


DINOV2_REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHTS = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
PIXEL = ('pixel_auroc', 'pixel_ap', 'aupro_03')
EXAMPLES = {
    'candle': 'candle/test/good/0488.JPG',
    'capsules': 'capsules/test/bad/087.JPG',
    'cashew': 'cashew/test/bad/063.JPG',
    'chewinggum': 'chewinggum/test/bad/033.JPG',
    'fryum': 'fryum/test/bad/038.JPG',
    'pipe_fryum': 'pipe_fryum/test/good/400.JPG',
}


def pair_score(grid):
    return float(max((grid[:, 1:] + grid[:, :-1]).max(), (grid[1:] + grid[:-1]).max()) * .5)


def joint_score(components, scales):
    return components[..., 0] / scales[0] * .3 + components[..., 1] / scales[1] * .7


def make_bank(model, data, references, augment, feature_cache):
    for reference in references:
        if reference not in feature_cache:
            views = augment(dino.read_rgb(data/reference))
            feature_cache[reference] = np.concatenate([dino.extract(model, view, False)[0] for view in views])
    return dino.NearestNeighbour(np.concatenate([feature_cache[ref] for ref in references]))


def score_template(folder, manifest, references):
    record = read(folder/'prediction_manifest.json')
    metrics = read(folder/'metrics.json')
    if (record['reference_paths'] != references or record['calibration_paths'] != manifest['calibration']
            or [item['path'] for item in record['test']] != [item['path'] for item in manifest['test']]):
        raise ValueError(f'Template split or reference mismatch for {folder}')
    return metrics


def prepare_category(model, data, manifest):
    np.random.seed(0)
    torch.manual_seed(0)
    return [dino.extract(model, dino.read_rgb(data/path), True) for path in
            [*manifest['calibration'], *(item['path'] for item in manifest['test'])]]


def save_case(out, category, sample, data, grid, dists2map, calibration, test_scores):
    rgb = dino.read_rgb(data/sample['path'])
    gt = load_mask(sample, data)
    heat = dists2map(grid, rgb.shape[:2])
    if heat.shape != gt.shape:
        raise ValueError('Native map and mask geometry differ')
    native = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = native.copy()
    overlay[gt] = np.rint(.45 * overlay[gt] + .55 * np.array([0, 0, 255])).astype(np.uint8)
    upper = max(float(np.quantile(heat, .999)), 1e-8)
    colored = cv2.applyColorMap(np.rint(np.clip(heat/upper, 0., 1.)*255).astype(np.uint8),
                                cv2.COLORMAP_INFERNO)
    thumb_w = 330
    thumb_h = round(thumb_w * native.shape[0] / native.shape[1])
    panel = np.hstack([cv2.resize(im, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                       for im in (native, overlay, colored)])
    panel = cv2.copyMakeBorder(panel, 25, 24, 0, 0, cv2.BORDER_CONSTANT)
    for k, text in enumerate(('Input', 'Ground truth overlay', 'Shared anomaly map')):
        cv2.putText(panel, text, (8 + thumb_w*k, 18), cv2.FONT_HERSHEY_SIMPLEX, .53, (255,255,255), 1, cv2.LINE_AA)
    line = f'{sample["path"]}   GT={"NG" if sample["label"] else "OK"}'
    data_row = dict(category=category, path=sample['path'], label=sample['label'],
                    anomaly_pixels=int(gt.sum()))
    for rule, scores in test_scores.items():
        threshold = normal_threshold(calibration[rule])
        decision = 'NG' if scores > threshold else 'OK'
        line += f'   {rule} {decision} ({scores:.3f}/{threshold:.3f})'
        data_row.update({f'{rule}_score': scores, f'{rule}_threshold': threshold, f'{rule}_alarm': decision == 'NG'})
    cv2.putText(panel, line, (8, panel.shape[0]-7), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
    path = out/'cases'/f'{category}.jpg'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), panel):
        raise OSError(path)
    return data_row


def evaluate_category(model, data, manifest, tools, out):
    augment, dists2map, mean_top1p = tools
    category = manifest['category']
    items = manifest['test']
    labels = np.array([item['label'] for item in items], dtype=bool)
    small = np.array([item['label'] == 1 and item['anomaly_pixels'] < 4*(min(item['width'], item['height'])/32)**2
                      for item in items])
    case_index = next(i for i, item in enumerate(items) if item['path'] == EXAMPLES[category])
    rows, decisions, audits = [], [], []
    extracted = prepare_category(model, data, manifest)
    feature_cache = {}
    for shots in SHOTS:
        for seed in SEEDS:
            key = Path(category)/f'{shots}shot_seed{seed}'
            references = expected_references(manifest, shots, seed)
            formal = ROOT/'results/part2_dino/runs'/key
            record = read(formal/'run.json')
            metrics = read(formal/'metrics_reeval.json')
            archived = read(ROOT/'results/part3_dualscale/runs'/key/'metrics_s448.json')
            if (record['reference_paths'] != references or record['calibration_paths'] != manifest['calibration']
                    or [item['path'] for item in record['test']] != [item['path'] for item in items]
                    or any(metrics[k] != archived[k] for k in PIXEL)):
                raise ValueError(f'Formal data or pixel audit differs for {key}')
            bank = make_bank(model, data, references, augment, feature_cache)
            components = []
            for index, (feats, mask, shape) in enumerate(extracted):
                grid = dino.patch_distances(bank, feats, mask, shape)
                components.append((mean_top1p(grid.ravel()), pair_score(grid)))
                if shots == 1 and seed == 0 and index == case_index + 20:
                    case_grid = grid.copy()
            components = np.array(components, dtype=float)
            cal, test = components[:20], components[20:]
            scales = [normal_threshold(values) for values in cal.T]
            rule_tables = {'part2': (cal[:, 0], test[:, 0]),
                           'joint_3_7': (joint_score(cal, scales), joint_score(test, scales))}
            if shots == 1 and seed == 0:
                qualitative = save_case(out, category, items[case_index], data, case_grid, dists2map,
                                        {k: values[0] for k, values in rule_tables.items()},
                                        {k: float(values[1][case_index]) for k, values in rule_tables.items()})
            historical = np.array([item['score'] for item in record['test']])
            historical_alarm = historical > normal_threshold(record['calibration_scores'])
            audits.append(dict(category=category, shots=shots, seed=seed, n_test=len(test),
                               max_score_drift=float(abs(test[:, 0]-historical).max()),
                               max_calibration_drift=float(abs(cal[:, 0]-record['calibration_scores']).max()),
                               p95_decision_flips=int(sum(historical_alarm != (test[:, 0] > normal_threshold(cal[:, 0]))))))
            for rule, (cal_scores, scores) in rule_tables.items():
                m = image_statistics(scores, cal_scores, labels)
                alarm = scores > m['image_threshold']
                rows.append(dict(category=category, shots=shots, seed=seed, rule=rule,
                                 small_fn=int(sum(~alarm & small)), small_count=int(sum(small)),
                                 **m, **{k: metrics[k] for k in PIXEL},
                                 pixel_source='shared archived formal Part 2 native maps'))
                decisions.extend(dict(category=category, shots=shots, seed=seed, rule=rule,
                                      path=item['path'], label=item['label'], small=int(is_small),
                                      score=float(score), threshold=m['image_threshold'], alarm=bool(prediction))
                                 for item, is_small, score, prediction in zip(items, small, scores, alarm))
            template = score_template(ROOT/'results/part1_template/runs'/key, manifest, references)
            rows.append(dict(category=category, shots=shots, seed=seed, rule='template',
                             pixel_source='archived formal Template', **{k: template[k] for k in
                                 ('image_auroc','image_ap','image_fpr','image_fnr','image_threshold',
                                  'n_test','n_test_normal','n_test_anomaly',*PIXEL)}))
            del bank
    return rows, decisions, audits, qualitative


def timed_category(model, data, manifest, tools, run_metrics, n_images=8):
    augment, dists2map, mean_top1p = tools
    category = manifest['category']
    samples = sorted(manifest['test'], key=lambda row: sha256(data/row['path']))[:n_images]
    cache, timings = {}, []
    for shots in SHOTS:
        refs = expected_references(manifest, shots, 0)
        bank = make_bank(model, data, refs, augment, cache)
        calibration = []
        for path in manifest['calibration']:
            feats, mask, shape = dino.extract(model, dino.read_rgb(data/path), True)
            grid = dino.patch_distances(bank, feats, mask, shape)
            calibration.append((mean_top1p(grid.ravel()), pair_score(grid)))
        scales = [normal_threshold(values) for values in np.array(calibration).T]
        cutoffs = run_metrics.query("category == @category and shots == @shots and seed == 0").set_index('rule').image_threshold

        def infer(path, rule):
            rgb = dino.read_rgb(data/path)
            feats, mask, shape = dino.extract(model, rgb, True)
            grid = dino.patch_distances(bank, feats, mask, shape)
            score = mean_top1p(grid.ravel())
            if rule == 'joint_3_7':
                score = joint_score(np.array([score, pair_score(grid)]), scales)
            return score > cutoffs[rule], dists2map(grid, rgb.shape[:2])

        for rule in ('part2', 'joint_3_7'):
            for _ in range(3):
                infer(samples[0]['path'], rule)
        for index, sample in enumerate(samples):
            order = ('part2', 'joint_3_7') if index % 2 == 0 else ('joint_3_7', 'part2')
            for rule in order:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                infer(sample['path'], rule)
                torch.cuda.synchronize()
                timings.append(dict(category=category, shots=shots, seed=0, rule=rule,
                                    path=sample['path'], ms=1000*(time.perf_counter()-start),
                                    peak_mib=torch.cuda.max_memory_allocated()/2**20, device='cuda'))
        del bank
        template = TemplateDetector([data/ref for ref in refs])
        for _ in range(3):
            template.predict_path(data/samples[0]['path'])
        for sample in samples:
            start = time.perf_counter()
            template.predict_path(data/sample['path']).score > cutoffs['template']
            timings.append(dict(category=category, shots=shots, seed=0, rule='template',
                                path=sample['path'], ms=1000*(time.perf_counter()-start),
                                peak_mib=0., device='cpu'))
    return timings


def backend_parity(model, data, manifest, tools):
    augment, _, mean_top1p = tools
    samples = [next(item for item in manifest['test'] if item['label'] == label) for label in (0, 1)]
    query = [dino.extract(model, dino.read_rgb(data/item['path']), True) for item in samples]
    cache, results, gpu_grids = {}, [], {}
    worker_input = {f'query_{i}': feats[mask] for i, (feats, mask, _) in enumerate(query)}
    for shots in SHOTS:
        refs = expected_references(manifest, shots, 0)
        torch_bank = make_bank(model, data, refs, augment, cache)
        worker_input[f'bank_{shots}'] = np.concatenate([cache[ref] for ref in refs])
        for i, (feats, mask, shape) in enumerate(query):
            gpu_grids[shots, i] = dino.patch_distances(torch_bank, feats, mask, shape)
        del torch_bank
    # The installed Windows Torch and FAISS wheels use different OpenMP runtimes.
    with tempfile.TemporaryDirectory(prefix='joint37-faiss-') as folder:
        source, target = Path(folder)/'features.npz', Path(folder)/'distances.npz'
        np.savez(source, **worker_input)
        worker = Path(__file__).with_name('audit_joint_37_faiss.py')
        subprocess.run([sys.executable, str(worker), str(source), str(target)], check=True)
        with np.load(target, allow_pickle=False) as worker_output:
            for (shots, i), gpu in gpu_grids.items():
                _, mask, shape = query[i]
                cpu = np.zeros(mask.shape, dtype=np.float32)
                cpu[mask] = worker_output[f'dist_{shots}_{i}']
                cpu = cpu.reshape(shape)
                results.append(dict(category=manifest['category'], shots=shots, seed=0, path=samples[i]['path'],
                                    max_grid_diff=float(abs(gpu-cpu).max()),
                                    top1_diff=float(abs(mean_top1p(gpu.ravel())-mean_top1p(cpu.ravel()))),
                                    pair_diff=float(abs(pair_score(gpu)-pair_score(cpu)))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--timing-only', action='store_true')
    args = parser.parse_args()
    prereq = ROOT/'results/part3_fusion_train_validation/selection.json'
    if read(prereq)['selected'] != ['weighted_3_7']:
        raise ValueError('The training-side validation did not freeze 3/7')
    dino.ROOT = args.assets.resolve()
    dino.UPSTREAM = dino.ROOT/'third_party/AnomalyDINO'
    data = dino.ROOT/'data/VisA_pytorch/1cls'
    def revision(path):
        return subprocess.check_output(['git', f'--git-dir={path/".git"}', 'rev-parse', 'HEAD'], text=True).strip()

    if (sha256(dino.ROOT/'checkpoints/dinov2_vits14_pretrain.pth') != WEIGHTS
            or revision(dino.UPSTREAM) != ANOMALYDINO_REVISION
            or revision(dino.ROOT/'third_party/dinov2') != DINOV2_REVISION):
        raise ValueError('The local AnomalyDINO, DINOv2 or weights differ from Part 2')
    args.out.mkdir(parents=True, exist_ok=True)
    dino.RESOLUTION = 448
    device = torch.cuda.get_device_name(0)
    model = dino.load_model()
    tools = dino.import_upstream()
    manifests = {category: load_manifest(category) for category in CATEGORIES}
    with threadpool_limits(1):
        if args.timing_only:
            recorded = pd.read_csv(args.out/'per_run.csv')
            timings = []
            for category, manifest in manifests.items():
                timings.extend(timed_category(model, data, manifest, tools, recorded))
                print('Timed', category, flush=True)
            timings = pd.DataFrame(timings)
            timings['accelerator'] = np.where(timings.device.eq('cuda'), device, 'none')
            timings.assign(resolution=448).to_csv(args.out/'timing_per_image.csv', index=False)
            parity = []
            for category, manifest in manifests.items():
                parity.extend(backend_parity(model, data, manifest, tools))
                print('Checked torch vs FAISS', category, flush=True)
            pd.DataFrame(parity).to_csv(args.out/'backend_parity.csv', index=False)
            return
        for category, manifest in manifests.items():
            verify_inventory(manifest, data)
            target = args.out/f'{category}_cached_audit.json'
            if not target.is_file():
                rows, decisions, audits, case = evaluate_category(model, data, manifest, tools, args.out)
                tmp = target.with_suffix('.tmp')
                save_json(tmp, dict(rows=rows, decisions=decisions, audits=audits, case=case))
                tmp.replace(target)
            gc.collect()
            print('Finished', category, flush=True)
    for key, filename in [('rows','per_run.csv'), ('decisions','predictions.csv'), ('audits','part2_parity.csv')]:
        pd.DataFrame([row for category in CATEGORIES for row in
                      read(args.out/f'{category}_cached_audit.json')[key]]).to_csv(args.out/filename, index=False)
    pd.DataFrame([read(args.out/f'{category}_cached_audit.json')['case'] for category in CATEGORIES]).to_csv(
        args.out/'case_decisions.csv', index=False)
    save_json(args.out/'environment.json', dict(gpu=device, torch=torch.__version__, resolution=448,
                                                weights_sha256=WEIGHTS, selection_sha256=sha256(prereq)))


if __name__ == '__main__':
    main()
