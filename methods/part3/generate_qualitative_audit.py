"""Generate §6.2 mandatory qualitative evaluation: >=20 categorized FP/FN cases with 4-panel visualizations
(Input RGB | Ground-Truth Mask | Native Anomaly Map | Thresholded Prediction & OK/NG Decision)."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'methods/part3') not in sys.path:
    sys.path.insert(0, str(ROOT / 'methods/part3'))

from evaluate_full_fusion_pixels import native_map
from run_oneshot_pooling import CATEGORIES, SEEDS, normal_threshold
from shared_protocol.data import load_manifest, load_mask
from shared_protocol.protocol import SHOTS

GROUPS = [(k, s) for k in SHOTS for s in SEEDS]


def classify_error(is_fp: bool, defect_patches: float, peak_dist_patches: float, ratio: float, near_edge: bool) -> tuple[str, str]:
    if is_fp:
        if near_edge:
            return (
                'FP-1: 边缘轮廓/姿态差异 (Boundary & Pose Shift)',
                '正常样本边缘或局部几何姿态与有限参考库存在细微偏移，边缘高响应越过校准阈值'
            )
        return (
            'FP-2: 表面纹理/反光噪声 (Surface Texture & Highlight)',
            '正常样本表面蜡纹、颗粒纹理或局部高光产生集中 patch 距离，触发误报'
        )
    if peak_dist_patches <= 1.2:
        return (
            'FN-1: 局部已响应但整图分数未过线 (Localized Peak, Score Below Cut)',
            f'原尺寸热图峰值距真实缺陷仅 {peak_dist_patches:.2f} patch，但微小缺陷（{defect_patches:.2f} patch）整图聚合分仍低于阈值（比值 {ratio:.3f}）'
        )
    if defect_patches < 2.0:
        return (
            'FN-2: 亚/单 Patch 微小低对比缺陷未主导响应 (Tiny/Low-Contrast Sub-Patch Miss)',
            f'缺陷面积仅 {defect_patches:.2f} patch，对比度弱，被正常表面结构差异掩盖（峰值距标注 {peak_dist_patches:.2f} patch）'
        )
    return (
        'FN-3: 细长/结构型缺陷响应分散 (Thin/Structural Defect Dispersion)',
        f'缺陷呈细长或暗部形态（{defect_patches:.2f} patch），双层 DINO 特征未形成主导峰（峰值距标注 {peak_dist_patches:.2f} patch）'
    )


def render_four_panel(rgb: np.ndarray, mask: np.ndarray, amap: np.ndarray,
                      pixel_cut: float, title_left: str, title_right: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    target_w = 340
    target_h = int(round(h * target_w / w))

    def resize_rgb(im):
        return cv2.resize(im, (target_w, target_h), interpolation=cv2.INTER_AREA)

    m_small = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
    contours, _ = cv2.findContours(m_small.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Panel 1: Input RGB
    p1 = resize_rgb(rgb).copy()

    # Panel 2: Ground-Truth Mask Overlay
    p2 = (resize_rgb(rgb).astype(np.float32) * 0.55).astype(np.uint8)
    p2[m_small] = np.clip(0.35 * p2[m_small] + 0.65 * np.array([0, 255, 180]), 0, 255).astype(np.uint8)
    cv2.drawContours(p2, contours, -1, (0, 255, 255), 2)

    # Panel 3: Native Anomaly Map (display normalized to [0, max(1.35*pixel_cut, p99.8)])
    a_small = cv2.resize(amap, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    hi = max(float(pixel_cut * 1.35), float(np.quantile(a_small, 0.998)), 1e-6)
    norm_u8 = np.clip(a_small / hi * 255.0, 0, 255).astype(np.uint8)
    p3_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    p3 = cv2.cvtColor(p3_bgr, cv2.COLOR_BGR2RGB)
    if contours:
        cv2.drawContours(p3, contours, -1, (0, 255, 255), 1)

    # Panel 4: Thresholded Binary Prediction (calibration-only pixel threshold) + GT contour
    pred_bin = a_small > pixel_cut
    p4 = (resize_rgb(rgb).astype(np.float32) * 0.35).astype(np.uint8)
    # Red = predicted anomalous region; Cyan contour = Ground Truth
    p4[pred_bin] = np.array([255, 70, 70], dtype=np.uint8)
    if contours:
        cv2.drawContours(p4, contours, -1, (0, 255, 255), 2)

    headers = ['1. Input Image', '2. Ground-Truth Mask', '3. Native Anomaly Map', '4. Thresholded Pred']
    cols = []
    for head, pan in zip(headers, (p1, p2, p3, p4)):
        bar = np.full((28, target_w, 3), 28, dtype=np.uint8)
        cv2.putText(bar, head, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
        cols.append(np.vstack([bar, pan]))
    sep = np.full((cols[0].shape[0], 4, 3), 45, dtype=np.uint8)
    grid = np.hstack([cols[0], sep, cols[1], sep, cols[2], sep, cols[3]])

    footer = np.full((52, grid.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(footer, title_left, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(footer, title_right, (12, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 235, 255), 1, cv2.LINE_AA)
    return np.vstack([grid, footer])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--audit-dir', type=Path, default=ROOT / 'results/part3_full_stack_audit')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/part3_combination_grid/qualitative')
    args = parser.parse_args()
    panels_dir = args.out_dir / 'panels'
    panels_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.assets / 'data/VisA_pytorch/1cls'

    preds = pd.read_csv(args.audit_dir / 'test/predictions.csv')
    full_preds = preds.loc[preds.method.eq('full') & preds.q.eq(0.925)].copy()
    part2_preds = preds.loc[preds.method.eq('part2') & preds.q.eq(0.95)].set_index(['category', 'shots', 'seed', 'path'])

    # Select 24 distinct error cases (4 per category: aiming for 2 FP + 2 FN; fallback to 1-shot seed 0 if 8-shot seed 0 has <2)
    selected_rows = []
    for cat in CATEGORIES:
        manifest = load_manifest(cat)
        items = manifest['test']
        path_to_idx = {it['path']: idx for idx, it in enumerate(items)}
        cal448 = pd.read_csv(args.audit_dir / f'test/{cat}_448.csv')
        cal672 = pd.read_csv(args.audit_dir / f'test/{cat}_672.csv')

        picks = []
        for err_type in ('FP', 'FN'):
            chosen = []
            for sh in (8, 1, 4, 2):
                sub = full_preds.loc[full_preds.category.eq(cat) & full_preds.shots.eq(sh) & full_preds.seed.eq(0)].copy()
                if err_type == 'FP':
                    err = sub.loc[(sub.label == 0) & (sub.alarm == True)].copy()
                    err['severity'] = err['score'] / err['threshold']
                    err = err.sort_values('severity', ascending=False)
                else:
                    err = sub.loc[(sub.label == 1) & (sub.alarm == False)].copy()
                    err['severity'] = err['score'] / err['threshold']
                    err = err.sort_values('severity', ascending=True)
                for _, r in err.iterrows():
                    if r['path'] not in {x['path'] for x in chosen} and r['path'] not in {x['path'] for x in picks}:
                        chosen.append(r.to_dict())
                        if len(chosen) == 2:
                            break
                if len(chosen) == 2:
                    break
            picks.extend(chosen)

        with np.load(args.audit_dir / f'test/{cat}_448_maps.npz') as m448, np.load(
                args.audit_dir / f'test/{cat}_672_maps.npz') as m672:
            for rank_idx, rec in enumerate(picks, start=1):
                sh, sd = int(rec['shots']), int(rec['seed'])
                g_idx = GROUPS.index((sh, sd))
                img_idx = path_to_idx[rec['path']]
                item = items[img_idx]
                rgb = cv2.cvtColor(cv2.imread(str(data_dir / rec['path']), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                mask = load_mask(item, data_dir)
                amap = native_map(m448[f'map_{img_idx:04d}'][g_idx], m672[f'map_{img_idx:04d}'][g_idx], mask.shape)

                # Calibration-only pixel threshold (strictly from the 20 normal calibration images, no test labels!)
                c4 = cal448.loc[cal448.shots.eq(sh) & cal448.seed.eq(sd) & cal448.split.eq('cal'), 'arithmetic_top1']
                c6 = cal672.loc[cal672.shots.eq(sh) & cal672.seed.eq(sd) & cal672.split.eq('cal'), 'arithmetic_top1']
                pixel_cut = 0.5 * (normal_threshold(c4) + normal_threshold(c6))

                h, w = mask.shape
                patch_px = min(h, w) / 32.0
                defect_patches = float(mask.sum()) / (patch_px ** 2)
                py, px = np.unravel_index(int(np.argmax(amap)), amap.shape)

                # Check if peak is near silhouette/image border or object boundary via simple intensity gradient / border band
                border_band = min(h, w) * 0.14
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                grad = np.hypot(gx, gy)
                y0, y1 = max(0, py - 15), min(h, py + 16)
                x0, x1 = max(0, px - 15), min(w, px + 16)
                near_edge = bool(
                    py < border_band or py > h - border_band or px < border_band or px > w - border_band
                    or np.percentile(grad[y0:y1, x0:x1], 90) > np.percentile(grad, 82)
                )

                is_fp = int(rec['label']) == 0
                if not is_fp and mask.any():
                    dist_map = distance_transform_edt(~mask)
                    peak_dist_patches = float(dist_map[py, px]) / patch_px
                else:
                    peak_dist_patches = np.nan

                ratio = float(rec['score']) / float(rec['threshold'])
                cause_code, cause_note = classify_error(is_fp, defect_patches, peak_dist_patches, ratio, near_edge)
                p2_row = part2_preds.loc[(cat, sh, sd, rec['path'])]
                p2_dec = 'NG' if bool(p2_row['alarm']) else 'OK'
                full_dec = 'NG' if bool(rec['alarm']) else 'OK'
                err_tag = 'FP' if is_fp else 'FN'

                fname = f'{len(selected_rows)+1:02d}_{cat}_{err_tag.lower()}_{Path(rec["path"]).stem}_{sh}shot.jpg'
                t_left = f"{cat} | {rec['path']} | {sh}-shot seed {sd} | GT={'Normal' if is_fp else 'Anomaly'} -> Pred={full_dec} ({err_tag})"
                t_right = f"Full score/cut={ratio:.3f} (Part2={p2_dec}) | {cause_code.split(' ')[0]}"
                panel = render_four_panel(rgb, mask, amap, pixel_cut, t_left, t_right)
                cv2.imwrite(str(panels_dir / fname), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

                selected_rows.append(dict(
                    case_id=len(selected_rows) + 1,
                    category=cat,
                    shots=sh,
                    seed=sd,
                    path=rec['path'],
                    error_type=err_tag,
                    gt_label=int(rec['label']),
                    full_decision=full_dec,
                    part2_decision=p2_dec,
                    full_score=float(rec['score']),
                    full_threshold=float(rec['threshold']),
                    score_to_threshold_ratio=ratio,
                    defect_area_patches=0.0 if is_fp else defect_patches,
                    peak_dist_to_gt_patches=peak_dist_patches,
                    cause_category=cause_code,
                    explanation=cause_note,
                    panel_file=f'panels/{fname}',
                ))
                print(f'Rendered qualitative case {len(selected_rows):02d}: {fname} ({cause_code})', flush=True)

    out_df = pd.DataFrame(selected_rows)
    out_df.to_csv(args.out_dir / 'error_categorization_24cases.csv', index=False)
    cause_summary = out_df.groupby(['error_type', 'cause_category'], as_index=False).size().rename(columns={'size': 'count'})
    cause_summary.to_csv(args.out_dir / 'error_cause_summary.csv', index=False)
    print('\n=== CAUSE SUMMARY (N=24) ===')
    print(cause_summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
