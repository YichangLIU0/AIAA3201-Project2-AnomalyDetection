# VisA 全 12 类多 shot 相邻对评分复验

原 3/7 联合评分仍是 Part 3 的主方案。用最高三个相邻对的均值替换原局部分支后，四档 shot 的全部异常和小缺陷召回均提高。只有 1-shot 同时减少误报，且另一组 1-shot 参考图上的误报增加。项目的正式基线为 Part 2 原版 AnomalyDINO，使用全图最高 1% patch 距离的均值。

## 实验条件

使用 VisA 官方划分，覆盖 12 类、1/2/4/8-shot、每档 3 个参考 seed，共 144 组配对。两种规则共用 448 DINOv2 特征、参考图和前 20 张正常校准图。每路先除以自身的校准 P95，然后按 30% 全局分数和 70% 局部分数融合。整图报警阈值为各自组合分数的校准 P95。分数严格超过阈值时报警。

原 3/7 使用最高水平或竖直相邻对，新规则使用最高三个相邻对的均值。这三个对允许重叠。小缺陷依据原图标注面积是否小于 4 个 448 尺度 patch 定义。每档覆盖 2,162 张不同官方测试图，在三个参考配置下产生 2,886 次正常判断、3,600 次异常判断和 2,334 次小缺陷判断。

## 配对结果

每格显示原 3/7 → 三个相邻对。误报和漏检次数越少越好。

| Shot | 误报 | 全部漏检 | 小缺陷漏检 |
|---:|---:|---:|---:|
| 1 | 287 → 273 | 1,351 → 1,305 | 896 → 876 |
| 2 | 296 → 304 | 1,139 → 1,087 | 734 → 729 |
| 4 | 340 → 378 | 951 → 873 | 598 → 551 |
| 8 | 344 → 378 | 783 → 733 | 506 → 469 |

4-shot 的 38 次净新增误报有 26 次来自 candle。8-shot 的 34 次净新增误报中，macaroni2 和 pcb2 分别多报 13 次与 11 次。使用另一组 1-shot 参考时，三对均值的误报为 292 次，原 3/7 为 280 次。新留出的 600 张正常图上，两者分别误报 355 和 346 次，Part 2 原版误报 329 次。这些数据支持将三对均值作为召回对照，并保留原 3/7 作为当前 Part 3 主方案。

[各 shot 汇总](summary.csv) · [逐类别及参考配置](per_run.csv) · [逐图预测](predictions.csv) · [新参考复验](../part3_p95_recall_12class/summary.csv) · [留出正常图复验](../part3_oneshot_pooling_holdout_p95/README.md)

## 其他误报优化尝试

| 尝试 | 主要结果 |
|---|---|
| [亮度扰动和前景边界降权](../part3_oneshot_brightness_candle_pcb2/README.md) | 参考图亮度增强在 candle 和 pcb2 少报 6 次，多漏 3 次异常。查询稳定性少报 1 次，多漏 2 次。统一边界降权在原六类增加 17 次误报，同时少漏 27 次。 |
| [PCB 几何平均](../part3_p95_recall_12class/README.md) | 相对 3/7，两组参考的 12 类合计均少报、少漏。额外 400 张 PCB 正常图上，两种规则各误报 157 次。 |
| [PCB 原图与对齐图融合](../part3_pcb_alignment_p95/README.md) | 相对 Part 2 原版，四类 PCB 合计误报 168 → 155，全部漏检 1,375 → 1,354，小缺陷漏检 680 → 611。只将该规则用于 PCB 时，12 类合计少报 13 次、少漏 21 次异常。 |
| [全 12 类通用评分与留出复验](../part3_oneshot_pooling_holdout_p95/README.md) | 3/7、5/5、几何平均与三对均值均降低官方测试漏检。换用留出正常图，四种评分的误报均高于 Part 2 原版。 |

## PowerShell 复现

从仓库根目录运行。将 `$assets` 设为已准备 VisA、AnomalyDINO、DINOv2 权重及 Python 环境的本机目录。`--grid-root` 和 `--one-shot-cache` 可复用已核验的原六类 patch 网格和 one-shot 分数；省略可用 GPU 重新生成对应分数。下列命令把新输出写入独立目录。

```powershell
$assets = 'C:/path/to/AIAA3201_Project2_AnomalyDetection'
$python = Join-Path $assets '.venv/Scripts/python.exe'
& $python -u './methods/part3/compare_top3_pairs_visa12.py' `
  --assets $assets `
  --shots 1 2 4 8 `
  --out './outputs/part3_top3_pairs_visa12_repro'
```

已保存结果对原六类使用校验过的 448 patch 网格，对新增六类使用同一实现的在线 448 分数或此前保存的 1-shot 分数。每个类别内，两种规则共享同一份输入。复验比较的是整图报警，多个 shot 和参考配置共享官方测试图。
