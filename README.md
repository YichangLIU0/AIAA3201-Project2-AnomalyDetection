# AIAA3201 Project 2 — Few-Shot Industrial Visual Anomaly Detection

项目维护者 [YichangLIU0](https://github.com/YichangLIU0)

本项目以六类 VisA 工业图像为共同基准，比较异常检测和定位方法。Part 3 的整图评分融合另做了全 12 类 1/2/4/8-shot 扩展。下表链接到已保存的实验、分析和复现入口。

## 实验与结果

| 部分 | 已保存的实验 | 结果和复现入口 |
| --- | --- | --- |
| Part 1 · Template | 72 组，含逐图预测、指标和困难案例 | [结果](results/part1_template/实验结果与错误分析.md) · [运行](methods/part1/开始运行.md) |
| Part 1 · ECC | 72 组，与 Template 配对，含配准回退和案例 | [结果](results/part1_ecc_full/ECC结果与基准对照.md) · [运行](methods/part1/ECC对照方案.md) |
| Part 1 · AE | 六类 × 三训练 seed，共 18 组，含全部权重和训练退化记录 | [结果](results/part1_ae/AE正式结果与分析.md) · [运行](methods/part1/AE实验方案.md) |
| Part 2 · AnomalyDINO / AnomalyCLIP | 72 组 DINO 与 6 组 CLIP zero-shot，含逐图分数和困难样本面板 | [结果](results/part2_dino/PART2_REPORT.md) · [CLIP 汇总](results/part2_anomalyclip/summary/aggregate.json) · [运行](methods/part2/README.md) |
| Part 2 · PatchCore / PaDiM 扩展对照 | 相同 8-shot 参考图、六类、三个 seed | [PatchCore 差异与案例](results/patchcore_comparison/模型差异分析.md) · [PatchCore 复现](results/patchcore_comparison/复现说明.md) · [PaDiM 结果](results/padim_8shot/) |
| Part 3 · 双尺度 DINO | 448、672 和双尺度融合各 72 组，含配对、定位和计时分析 | [结果与限制](results/part3_dualscale/README.md) · [运行](methods/part3/run_dualscale.py) |
| Part 3 · 全局与相邻 Patch 分数加权融合（3∶7） | 全 12 类 1/2/4/8-shot，含最高三个相邻对、PCB 对齐、留出正常图与六类正式复验 | [全量对照](results/part3_top3_pairs_visa12_all_shots/README.md) · [训练侧选型](results/part3_fusion_train_validation/README.md) · [六类正式复验](results/part3_joint37_formal_audit/报告.md) |
| Part 3 · 四模块完整组合（L6+L12 + 3/7 + 双尺度 + P92.5） | 独立 DEV/CHECK 验证、360 组融合算子与 $2^4$ 组合格、72 组官方复验、原尺寸 Pixel AP/AUPRO、效率拆解与 24 例分类四联图 | [组合网格与合规补验](results/part3_combination_grid/README.md) · [补验报告](results/part3_full_stack_audit/报告.md) · [复现说明](results/part3_full_stack_audit/复现.md) |
| Part 3 · 选择性预测（F） | Template、ECC、AE 共 162 组，含风险–覆盖率曲线和人工复核成本 | [方法](methods/part3/README.md) · [Template](results/part3_f_template/选择性预测结果与限制.md) · [ECC](results/part3_f_ecc/选择性预测结果与限制.md) · [AE](results/part3_f_ae/选择性预测结果与限制.md) |
| Part 3 · 合成缺陷（C） | 已准备两种生成器、变化掩码、轻量头和六类训练图示例 | [准备记录](results/part3_c_preparation/说明.md) · [DINO 特征接口](methods/part2/dino_interface.py) |

### 六类宏平均

few-shot 方法展示 8-shot、三个参考 seed 的均值。AE 使用完整正常训练池及三个训练 seed，CLIP 每类运行一次。

| 方法 | 设置 | Image AUROC | Pixel AUROC | 误报率 | 漏报率 |
| --- | --- | ---: | ---: | ---: | ---: |
| Template | 8-shot | 0.6128 | 0.7669 | 5.17% | 87.06% |
| ECC | 8-shot | 0.6383 | 0.7700 | 11.44% | 73.50% |
| AE | 完整正常训练池 | 0.7777 | 0.6440 | 6.89% | 54.72% |
| AnomalyDINO 448 | 8-shot | 0.9662 | 0.9821 | 15.96% | 9.39% |
| PatchCore | 8-shot | 0.9640 | 0.9741 | 10.61% | 11.44% |
| AnomalyCLIP | zero-shot 推理 | 0.8698 | 0.9660 | 18.78% | 25.33% |
| 双尺度 DINO 448 + 672 | 8-shot | 0.9731 | 0.9850 | 18.93% | 7.17% |
| 单独 3/7（448，P95） | 8-shot | 0.9700 | 0.9821 | 13.46% | 6.94% |
| 四模块完整组合（L6+L12 + 3/7 + 双尺度，P92.5） | 8-shot | 0.9801 | 0.9859 | 14.67% | 4.39% |

ECC 和双尺度融合在各自对照中减少漏报，同时增加误报。双尺度还增加推理耗时，计时范围及样本量见双尺度报告。AE 与 few-shot 方法的训练预算不同，CPU 与 GPU 耗时应结合各自设备和计时范围解读。CLIP 使用上游在 MVTec AD 测试集上训练的提示权重，并用 VisA 正常图做阈值校准。F 的 REVIEW 计为人工复核，原始检测器分数保持不变。

## 复现

### 公共协议与数据

使用 `visa6_sorted20_official_refs_native_v2`。六类为 `candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、`pipe_fryum`。每类前 20 张按文件名排序的正常训练图专用于阈值校准。few-shot 共享 1/2/4/8-shot 和 seed 0/1/2 的参考清单。六类共保留 960 张官方测试图，像素评价使用原尺寸标注。见[公共协议说明](shared_protocol/README_先看这里.md)与[固定清单](shared_protocol/manifests/)。

先在仓库根目录激活环境。公共工具和 Template 可用 CPU 环境，按 [Template 依赖](methods/part1/requirements-experiment-lock.txt)安装。AE 与 DINO/CLIP 使用各自的 GPU 环境，按上表的运行说明安装。Part 2 和双尺度还需要固定版本的上游代码和权重，详见[版本与权重来源](methods/part2/PROVENANCE.md)。

在准备数据的环境中运行以下命令。

```powershell
python -m shared_protocol.download_visa
python -m shared_protocol.prepare
python -m shared_protocol.check_ready --output-dir outputs/smoke/data_check
```

已有同一版本数据时，可直接放到 `data/VisA_pytorch/1cls/` 并执行最后一步。数据、外部权重与大体积原始预测保存在 Git 以外，仓库中的汇总和案例图可直接阅读。

### 单组运行入口

以下命令写到 `outputs/smoke/`。在每种方法的环境下运行对应命令。ECC 需要先完成第一条 Template 命令。

```powershell
python -m methods.part1.run_template --categories candle --shots 1 --seeds 0 --output-root outputs/smoke/template --result-root outputs/smoke/template_results
python -m methods.part1.run_ecc_full --categories candle --shots 1 --seeds 0 --data-root data/VisA_pytorch/1cls --baseline-root outputs/smoke/template --output-root outputs/smoke/ecc --result-root outputs/smoke/ecc_results
python -m methods.part1.run_ae --categories candle --seeds 0 --data-root data/VisA_pytorch/1cls --output outputs/smoke/ae --results outputs/smoke/ae_results
python methods/part2/run_dino_formal.py --categories candle --shots 1 --seeds 0 --out-dir outputs/smoke/dino
python methods/part2/run_anomalyclip_formal.py --categories candle --out-dir outputs/smoke/anomalyclip
python methods/part3/run_dualscale.py --categories candle --shots 1 --seeds 0 --out-dir outputs/smoke/dualscale
```

单组运行仍读取该类别的完整测试集。Part 2 运行器默认要求运行后保留至少 20 GB 可用磁盘空间；完整实验与分析命令见各方法说明。若要核对双尺度运行中的 448 热图，将对应 DINO 原始热图保存在默认的 `outputs/dino/`。

## 提交材料与收尾

- 困难样本已生成面板，人工复核待完成。入口为 [Part 2 检查清单](results/part2_failure_analysis/HARD_SAMPLE_REVIEW.md)和[双尺度案例](results/part3_dualscale/analysis/panels/)。
- F 的 DINO 正式对照待运行。现有读取函数可读入 Part 2 的 72 组逐图测试分数、校准分数与参考清单。
- C 的 DINO 合成图特征联调、评分头训练和真实缺陷对照待完成。
- 新协议的最终报告、Demo、视频和 Canvas 提交待确认。已有实验报告和案例见上表。

数据与固定实现的来源、版本及许可证见 [上游来源](shared_protocol/upstream/sources.json)。旧报告、旧 Demo 与旧协议结果见 [旧版归档说明](ARCHIVE.md)。

AI assistance was used in implementation, validation, and documentation. Project members must inspect the work and follow course disclosure requirements.
