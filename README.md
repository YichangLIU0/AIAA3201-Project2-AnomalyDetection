# AIAA3201 Project 2 — Few-Shot Industrial Visual Anomaly Detection

项目维护者 [YichangLIU0](https://github.com/YichangLIU0)

本项目以六类 VisA 工业图像为共同基准，在少量正常参考图下进行整图异常检测与像素定位。Part 3 的四模块模型在固定参考的 8-shot 冻结复验中，将 Image AUROC 从 96.62% 提高到 98.01%，Pixel AP 从 48.64% 提高到 54.54%，同机平均推理时延从 251 ms 增至 655 ms。

[四档 shot 主结果](results/part3_combination_grid/test_macro_by_shot.csv) · [24 例误报与漏检四联图](results/part3_combination_grid/qualitative/panels/) · [三组随机参考与全 12 类补验](results/part3_frozen_supplements/README.md)

## 实验与结果

| 部分 | 已保存的实验 | 结果和复现入口 |
| --- | --- | --- |
| Part 1 · Template | 72 组，含逐图预测、指标和困难案例 | [结果](results/part1_template/实验结果与错误分析.md) · [运行](methods/part1/开始运行.md) |
| Part 1 · ECC | 72 组，与 Template 配对，含配准回退和案例 | [结果](results/part1_ecc_full/ECC结果与基准对照.md) · [运行](methods/part1/ECC对照方案.md) |
| Part 1 · AE | 六类 × 三训练 seed，共 18 组，含全部权重和训练退化记录 | [结果](results/part1_ae/AE正式结果与分析.md) · [运行](methods/part1/AE实验方案.md) |
| Part 2 · AnomalyDINO / AnomalyCLIP | 72 组 DINO 与 6 组 CLIP zero-shot，含逐图分数和困难样本面板 | [结果](results/part2_dino/PART2_REPORT.md) · [CLIP 汇总](results/part2_anomalyclip/summary/aggregate.json) · [运行](methods/part2/README.md) |
| Part 2 · PatchCore / PaDiM 扩展对照 | 相同 8-shot 参考图、六类、三个 seed | [PatchCore 差异与案例](results/patchcore_comparison/模型差异分析.md) · [PatchCore 复现](results/patchcore_comparison/复现说明.md) · [PaDiM 结果](results/padim_8shot/) |
| Part 3 · 双尺度 DINO | 448、672 和双尺度融合各 72 组，含配对、定位和计时分析 | [结果与限制](results/part3_dualscale/README.md) · [运行](methods/part3/run_dualscale.py) |
| Part 3 · 全局与相邻 Patch 分数加权融合（3∶7） | 训练侧留出正常图与合成缺陷选型，配置冻结后复验六类 1/2/4/8-shot | [训练侧选型](results/part3_fusion_train_validation/README.md) · [六类冻结复验](results/part3_joint37_formal_audit/报告.md) |
| Part 3 · 四模块完整组合（L6+L12 + 3/7 + 双尺度 + P92.5） | 独立 DEV/CHECK 验证、360 组融合算子与 $2^4$ 组合格、72 组官方复验、原尺寸 Pixel AP/AUPRO、效率拆解与 24 例分类四联图 | [训练侧组合网格与冻结复验](results/part3_combination_grid/README.md) · [补验报告](results/part3_full_stack_audit/报告.md) · [复现说明](results/part3_full_stack_audit/复现.md) |
| Part 3 · 层选择（L3/L6/L9/L12） | 八种配置的 DEV 对照和 CHECK2 冻结复核 | [实验、复现与核对](results/part3_layer_selection_ablation/README.md) · [DEV 汇总](results/part3_layer_selection_ablation/dev_summary.csv) · [CHECK2 汇总](results/part3_layer_selection_ablation/check2_summary.csv) |
| Part 3 · 选择性预测（F） | Template、ECC、AE 共 162 组，含风险–覆盖率曲线和人工复核成本 | [方法](methods/part3/README.md) · [Template](results/part3_f_template/选择性预测结果与限制.md) · [ECC](results/part3_f_ecc/选择性预测结果与限制.md) · [AE](results/part3_f_ae/选择性预测结果与限制.md) |
| Part 3 · 合成缺陷（C） | 已准备两种生成器、变化掩码、轻量头和六类训练图示例 | [准备记录](results/part3_c_preparation/说明.md) · [DINO 特征接口](methods/part2/dino_interface.py) |
| 补充对照 · 随机参考、匹配输入几何与额外六类 | 六类的三组随机参考对照、DINO/CLIP 的 518×518 输入几何对照，以及其余六类的四档 shot 评估 | [补验结果与复现](results/part3_frozen_supplements/README.md) |

### 六类宏平均

下表的 few-shot 结果采用 8-shot，均值来自按文件名排序划分的三个固定参考块。AE 使用完整正常训练池及三个训练 seed，CLIP 每类运行一次。随机参考抽样及其均值和标准差见[补验结果](results/part3_frozen_supplements/core/macro_by_shot.csv)。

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

3/7 与四模块工作点由训练侧 DEV 验证确定，CHECK 用于复核，每类报警阈值由正常校准图计算。早期方法探索曾参考 VisA 官方测试结果。这里保留的官方指标是冻结配置在既有划分上的复验，适用范围见[冻结协议](results/part3_full_stack_audit/protocol.md)。

## 复现

### 公共协议与数据

使用 `visa6_sorted20_official_refs_native_v2`。六类为 `candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、`pipe_fryum`。每类前 20 张按文件名排序的正常训练图专用于阈值校准。few-shot 主实验共用 1/2/4/8-shot 的固定参考清单，索引 0/1/2 对应 AnomalyDINO 上游的三个排序块。六类共保留 960 张官方测试图，像素评价使用原尺寸标注。见[公共协议说明](shared_protocol/README_先看这里.md)与[固定清单](shared_protocol/manifests/)。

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

### 四模块与补充实验

[四模块复现说明](results/part3_full_stack_audit/复现.md)提供特征提取、评分、像素指标和案例生成的执行顺序。[补充实验复现说明](results/part3_frozen_supplements/README.md)提供冻结的参考清单、逐运行指标与随机抽样、匹配几何和额外类别的运行命令。

数据与固定实现的来源、版本及许可证见 [上游来源](shared_protocol/upstream/sources.json)。提交范围与历史实验说明见[实验记录说明](ARCHIVE.md)。

AI assistance was used in implementation, validation, and documentation. Project members must inspect the work and follow course disclosure requirements.
