# AIAA3201 Project 2 — Few-Shot Industrial Visual Anomaly Detection

Maintained by [YichangLIU0](https://github.com/YichangLIU0).

This project studies image-level anomaly detection and pixel-level defect localization using a small set of normal reference images. On six VisA categories, the full Part 3 model raised Image AUROC from 96.62% to 98.01% and Pixel AP from 48.64% to 54.54% in a frozen 8-shot comparison. Mean inference time on the same device increased from 251 to 655 ms per image.

[Results across four shot settings](results/part3_combination_grid/test_macro_by_shot.csv) · [24 error panels](results/part3_combination_grid/qualitative/panels/) · [Random-reference and 12-category evaluations](results/part3_frozen_supplements/README.md)

## Experiments and results

| Part and method | Saved evidence | Results and reproduction |
| --- | --- | --- |
| 1 · Template | 72 runs with per-image predictions and hard cases | [Results](results/part1_template/实验结果与错误分析.md) · [Run guide](methods/part1/开始运行.md) |
| 1 · ECC | 72 matched runs with registration fallbacks | [Results](results/part1_ecc_full/ECC结果与基准对照.md) · [Run guide](methods/part1/ECC对照方案.md) |
| 1 · Autoencoder | 18 runs across six categories and three training seeds | [Results](results/part1_ae/AE正式结果与分析.md) · [Training guide](methods/part1/AE实验方案.md) |
| 2 · AnomalyDINO / AnomalyCLIP | 72 DINO runs and six zero-shot CLIP runs | [DINO report](results/part2_dino/PART2_REPORT.md) · [CLIP summary](results/part2_anomalyclip/summary/aggregate.json) · [Run guide](methods/part2/README.md) |
| 2 · PatchCore / PaDiM | Matched 8-shot comparisons on six categories | [PatchCore results](results/patchcore_comparison/模型差异分析.md) · [PatchCore run guide](results/patchcore_comparison/复现说明.md) · [PaDiM results](results/padim_8shot/) |
| 3 · Dual-scale DINO | 72 runs each at 448, 672, and with dual-scale fusion | [Results](results/part3_dualscale/README.md) · [Runner](methods/part3/run_dualscale.py) |
| 3 · Global and adjacent-patch pooling | Training-side selection of 3:7 weighting and frozen 1/2/4/8-shot evaluation | [DEV selection](results/part3_fusion_train_validation/README.md) · [Frozen evaluation](results/part3_joint37_formal_audit/报告.md) |
| 3 · Full model | L6+L12, 3:7 pooling, dual scale, and P92.5. Includes a 360-configuration training-side grid, pixel metrics, timing, and 24 error panels. | [Results](results/part3_combination_grid/README.md) · [Report](results/part3_full_stack_audit/报告.md) · [Reproduce](results/part3_full_stack_audit/复现.md) |
| 3 · Layer selection | Eight candidate configurations on DEV with frozen verification on CHECK2 | [Experiment guide](results/part3_layer_selection_ablation/README.md) · [DEV summary](results/part3_layer_selection_ablation/dev_summary.csv) · [CHECK2 summary](results/part3_layer_selection_ablation/check2_summary.csv) |
| 3 · Selective prediction | 162 Template, ECC, and AE runs with risk–coverage and review costs | [Method](methods/part3/README.md) · [Template](results/part3_f_template/选择性预测结果与限制.md) · [ECC](results/part3_f_ecc/选择性预测结果与限制.md) · [AE](results/part3_f_ae/选择性预测结果与限制.md) |
| 3 · Synthetic defects | Two generators, change masks, and a lightweight head | [Preparation](results/part3_c_preparation/说明.md) · [DINO interface](methods/part2/dino_interface.py) |
| Supplementary comparisons | Random reference draws, matched 518 × 518 input geometry, and six additional VisA categories | [Results and reproduction](results/part3_frozen_supplements/README.md) |

### Six-category macro averages

Few-shot rows report 8-shot results across three fixed reference blocks. AE uses the full normal training pool and three training seeds. AnomalyCLIP runs once per category. See the [random-reference results](results/part3_frozen_supplements/core/macro_by_shot.csv) for means and standard deviations across three random draws.

| Method | Setting | Image AUROC | Pixel AUROC | False-positive rate | False-negative rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Template | 8-shot | 0.6128 | 0.7669 | 5.17% | 87.06% |
| ECC | 8-shot | 0.6383 | 0.7700 | 11.44% | 73.50% |
| AE | Full normal training pool | 0.7777 | 0.6440 | 6.89% | 54.72% |
| AnomalyDINO 448 | 8-shot | 0.9662 | 0.9821 | 15.96% | 9.39% |
| PatchCore | 8-shot | 0.9640 | 0.9741 | 10.61% | 11.44% |
| AnomalyCLIP | Zero-shot inference | 0.8698 | 0.9660 | 18.78% | 25.33% |
| Dual-scale DINO 448 + 672 | 8-shot | 0.9731 | 0.9850 | 18.93% | 7.17% |
| 3:7 pooling only (448, P95) | 8-shot | 0.9700 | 0.9821 | 13.46% | 6.94% |
| Full model (L6+L12, 3:7 pooling, dual scale, P92.5) | 8-shot | 0.9801 | 0.9859 | 14.67% | 4.39% |

ECC and dual-scale fusion reduce misses and increase false alarms in their respective comparisons. The dual-scale report documents timing and sample counts. AE uses a different training budget from the few-shot methods. Interpret CPU and GPU timings in light of their hardware and measurement scope. AnomalyCLIP uses upstream prompt weights trained on the MVTec AD test set and calibrates its threshold on normal VisA images. Selective prediction routes REVIEW cases to human review while preserving detector scores.

The 3:7 pooling configuration and full model operating point were selected on training-side DEV and verified on CHECK. Alarm thresholds use normal calibration images. Early method exploration consulted official VisA test results. The official scores reported here are evaluations of frozen configurations on that same split. See the [frozen protocol](results/part3_full_stack_audit/protocol.md).

## Reproduction

### Shared protocol and data

The `visa6_sorted20_official_refs_native_v2` protocol covers candle, capsules, cashew, chewinggum, fryum, and pipe_fryum. The first 20 normal training images per category, sorted by filename, are reserved for calibration. Few-shot experiments share fixed references for 1, 2, 4, and 8 shots. Indices 0, 1, and 2 identify the three sorted reference blocks. All 960 official test images are retained, and pixel evaluation uses native-resolution annotations. See the [shared protocol](shared_protocol/README_先看这里.md) and [fixed manifests](shared_protocol/manifests/).

Activate the environment from the repository root. The shared tools and Template can run on CPU using the [Template dependencies](methods/part1/requirements-experiment-lock.txt). Follow each method’s GPU setup guide for AE, DINO, and CLIP. See [model and weight provenance](methods/part2/PROVENANCE.md) for pinned upstream dependencies and weights.

```powershell
python -m shared_protocol.download_visa
python -m shared_protocol.prepare
python -m shared_protocol.check_ready --output-dir outputs/smoke/data_check
```

If you already have the matching data version, place it in `data/VisA_pytorch/1cls/` and run the readiness check. The repository includes summaries and representative cases. Data, external weights, and large raw predictions are stored outside Git.

### Single-run examples

Use the environment for each method. These commands write to `outputs/smoke/`. Run Template before ECC so ECC can read its output.

```powershell
python -m methods.part1.run_template --categories candle --shots 1 --seeds 0 --output-root outputs/smoke/template --result-root outputs/smoke/template_results
python -m methods.part1.run_ecc_full --categories candle --shots 1 --seeds 0 --data-root data/VisA_pytorch/1cls --baseline-root outputs/smoke/template --output-root outputs/smoke/ecc --result-root outputs/smoke/ecc_results
python -m methods.part1.run_ae --categories candle --seeds 0 --data-root data/VisA_pytorch/1cls --output outputs/smoke/ae --results outputs/smoke/ae_results
python methods/part2/run_dino_formal.py --categories candle --shots 1 --seeds 0 --out-dir outputs/smoke/dino
python methods/part2/run_anomalyclip_formal.py --categories candle --out-dir outputs/smoke/anomalyclip
python methods/part3/run_dualscale.py --categories candle --shots 1 --seeds 0 --out-dir outputs/smoke/dualscale
```

Each run uses the full test split of its selected category. Part 2 runners require 20 GB of free disk space to remain after a run by default. To compare the 448-pixel heatmaps from the dual-scale run against the original DINO outputs, place those outputs in `outputs/dino/`.

### Full model and supplementary experiments

The [full-model reproduction guide](results/part3_full_stack_audit/复现.md) covers feature extraction, scoring, pixel metrics, and case generation. The [supplementary experiment guide](results/part3_frozen_supplements/README.md) includes fixed reference manifests, per-run results, and commands for random references, matched geometry, and the additional categories.

See the [upstream sources](shared_protocol/upstream/sources.json) for data, code, versions, and licenses, and the [experiment history](ARCHIVE.md) for the submission scope.

AI assistance was used in implementation, validation, and documentation. Project members must inspect the work and follow course disclosure requirements.
