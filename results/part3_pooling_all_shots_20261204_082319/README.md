# Part 3 联合评分的跨 shot 复验

本次 PowerShell 复验于 2026-12-04 保存。**全局与相邻 Patch 分数加权融合（3∶7）**在 VisA 原六类的 1、2、4、8-shot 下，均减少了正常图误报、全部异常图漏检和小缺陷漏检。英文名称为 **Weighted Fusion of Global and Adjacent-Patch Scores (3:7)**，结果文件中记作 `weighted_pair_70`。

## 实验口径

本次覆盖 candle、capsules、cashew、chewinggum、fryum、pipe_fryum，每档 shot 各使用三个参考 seed，共 72 个类别与参考组。每个参考组对原版、3/7、5/5 和几何平均做配对比较。3/7 固定使用 30% 的原版 top-1% 整图分数和 70% 的最强水平或竖直相邻对分数，先将两路分数除以各自的正常校准分数第 95 百分位，再加权。

主结果沿用 Part 2 的常规报警线。每个类别、shot、seed 和评分方法用同组 20 张正常校准图的最终整图分数取线性第 95 百分位。测试图分数严格超过阈值时报警。每档有 1,080 次正常图判断、1,800 次异常图判断，其中 1,161 次对应小缺陷。表中的次数包含同一张图在三个参考 seed 下的重复判断，小缺陷指人工标注面积小于四个 patch 的异常图。

## 常规报警线

每格按「原版 → 3/7」读取。AUROC 和 AP 是先按类别与参考 seed 算整图指标，再取宏平均。

| Shot | 正常图误报 | 全部异常漏检 | 小缺陷漏检 | 整图 AUROC | 整图 AP |
|---:|---:|---:|---:|---:|---:|
| 1 | 157 → 126 | 285 → 240 | 269 → 221 | 0.9461 → 0.9522 | 0.9677 → 0.9705 |
| 2 | 154 → 128 | 230 → 190 | 220 → 179 | 0.9533 → 0.9601 | 0.9716 → 0.9751 |
| 4 | 154 → 141 | 211 → 171 | 203 → 163 | 0.9615 → 0.9674 | 0.9765 → 0.9796 |
| 8 | 172 → 142 | 169 → 125 | 163 → 119 | 0.9662 → 0.9699 | 0.9787 → 0.9813 |

3/7 在四档分别少漏 48、41、40、44 次小缺陷，漏检率分别下降 4.13、3.53、3.45、3.79 个百分点。固定评分规则从 1-shot 迁移到其余三档后，观察到的绝对改善幅度相近。原六类常规线下，3/7 在 1-shot 和 4-shot 的总体误报比 5/5 更少，小缺陷漏检分别多 1 次和 2 次。在 2-shot 和 8-shot，3/7 的总体误报与小缺陷漏检均少于 5/5 和几何平均。评分规则的比较仍有类别和工作点差异。

## 严格报警线

取同组 20 张正常校准图的最高分定阈值，每格同样按「原版 → 3/7」读取。

| Shot | 正常图误报 | 全部异常漏检 | 小缺陷漏检 |
|---:|---:|---:|---:|
| 1 | 57 → 49 | 507 → 481 | 472 → 430 |
| 2 | 78 → 58 | 386 → 382 | 369 → 339 |
| 4 | 81 → 68 | 377 → 356 | 358 → 317 |
| 8 | 78 → 61 | 307 → 275 | 296 → 249 |

严格线下四档仍同时减少误报与漏检。3/7 的总体误报率在 1-shot 降至 4.54%，在 2、4、8-shot 分别为 5.37%、6.30%、5.65%。约 5% 的实测误报约束因此需要按 shot 单独报告。

## 报告表述

> We developed the 3:7 score fusion in the one-shot setting and applied the same fixed weights at 2, 4, and 8 shots. Across the six VisA categories, it reduced false alarms and both overall and small-defect misses at every shot count under the standard calibration protocol. Small-defect misses decreased by 40–48 decisions per setting.

这次实验验证了固定规则在原六类不同参考图预算下的表现。四档 shot 共用一批测试图，因此结果属于跨参考预算复验。全 12 类的扩展结果覆盖 1-shot。两种方法在每组使用同一份缓存的 448 尺度 float16 patch 距离，只重算整图评分和报警阈值。原版复算与正式记录有 1 次正常图报警差异，发生于 chewinggum 的 8-shot seed 1。实验结果反映整图报警，像素定位使用原有分数图。

[完整汇总](summary.csv) · [各类别与参考组](per_run.csv) · [逐图分数与判断](https://github.com/YichangLIU0/AIAA3201-Project2-AnomalyDetection/blob/1481b45786bfbf719b5325557bc1e64c0897e5ba/results/part3_pooling_all_shots_20261204_082319/predictions.csv) · [原版缓存复算核对](baseline_audit.csv) · [3/7 选型过程与 12 类结果](../part3_pooling_finalists_visa12/3比7联合评分选型与实验记录.md) · [复现实验脚本](../../methods/part3/compare_pooling_finalists.py)
