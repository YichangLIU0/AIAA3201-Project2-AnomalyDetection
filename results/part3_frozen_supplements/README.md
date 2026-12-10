# VisA 补充实验

三组实验使用 VisA 官方 1cls 划分。[冻结协议](frozen_protocol.json)记录每类的参考图、校准图、随机 seed 和权重校验值。两个 DINO 检测器共用三组随机参考抽样，每次抽八张正常训练图，取前 1、2、4 或 8 张。每类的 20 张校准正常图只用于计算阈值。基线用 P95，完整模型用训练侧验证选出的 P92.5。

| 实验 | 对照 | 结果 |
| --- | --- | --- |
| 六类随机参考 | 原始输入几何的 448 AnomalyDINO 与四模块模型，1/2/4/8-shot | [各 shot 均值与标准差](core/macro_by_shot.csv) · [逐运行](core/per_run.csv) · [逐抽样](core/macro_by_draw.csv) · [误报与漏检计数](core/pooled_counts.csv) |
| 匹配输入几何 | 六类 AnomalyDINO 与 zero-shot AnomalyCLIP，共用 518×518 双三次缩放，各自使用模型标准归一化 | [各 shot 均值与标准差](geometry/macro_by_shot.csv) · [逐运行](geometry/per_run.csv) · [逐抽样](geometry/macro_by_draw.csv) · [误报与漏检计数](geometry/pooled_counts.csv) |
| 额外六类 | 两个冻结检测器在 macaroni1、macaroni2、pcb1–4 上的 1/2/4/8-shot 结果 | [各 shot 均值与标准差](extra/macro_by_shot.csv) · [逐运行](extra/per_run.csv) · [逐抽样](extra/macro_by_draw.csv) · [误报与漏检计数](extra/pooled_counts.csv) |

共保存 366 行逐运行指标。宏平均先在每组参考抽样内对类别等权，再计算三组的均值和样本标准差。AnomalyCLIP 每类运行一次。汇总计数中的同一张图可在不同 shot 或参考抽样下重复计入。像素指标使用原尺寸标注，AUPRO 使用八邻域，FPR 积分上限为 0.30。官方 test split 曾用于前期方法探索，这些补验使用冻结配置评估该划分。

## 复现

先按[四模块复现说明](../part3_full_stack_audit/复现.md)准备 CUDA Python 环境、六类 1cls 数据及 DINO 依赖。公共准备脚本会解包六类主实验数据。复现额外六类前，将同一 VisA 官方压缩包的其余类别目录也解包到 `data/VisA/`（例如 `data/VisA/pcb1/Data/`）。脚本读取仓库中固定版本的 1cls CSV。另按 [Part 2 Setup](../../methods/part2/README.md#setup-not-stored-in-git)准备 AnomalyCLIP 仓库、提示权重和 CLIP backbone 权重。匹配几何评估会从仓库内已归档的 AnomalyCLIP 记录重算整图指标并读取像素指标。

从仓库根目录运行。若资产位于独立目录，将 `$Assets` 设为该目录。距离图和重新计算的结果写到 `outputs/`。

```powershell
$Assets = (Get-Location).Path
$Python = Join-Path $Assets '.venv/Scripts/python.exe'
$Output = 'outputs/reproduce/frozen_supplements'
$env:PYTHONPATH = (Get-Location).Path
New-Item -ItemType Directory -Force $Output | Out-Null
Copy-Item results/part3_frozen_supplements/frozen_protocol.json "$Output/frozen_protocol.json"

foreach ($Phase in @('freeze', 'core', 'geometry', 'extra')) {
    & $Python -u methods/part3/run_frozen_supplements.py --assets $Assets --out $Output --phase $Phase
    if ($LASTEXITCODE -ne 0) { throw "Failed during $Phase" }
}
& $Python -u methods/part3/evaluate_frozen_supplements.py --assets $Assets --out $Output --workers 4
```

`freeze` 会校验参考抽样及资产与随附的协议一致。已有某阶段的分数 CSV 时，可对评估命令加 `--phase <core|geometry|extra> --image-only`，仅重算整图指标。像素指标需要该阶段的 `.npz` 距离图。环境记录见 [六类](core/environment.json)、[匹配几何](geometry/environment.json)和[额外六类](extra/environment.json)。
