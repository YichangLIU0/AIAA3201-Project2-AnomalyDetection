# Layer Selection Ablation

本目录记录六类 VisA 的训练侧消融，DEV 与 CHECK2 的八个配置均完成。用原 DEV 的归档结果核对 L12、算术 L6+L12 和几何 L6+L12 后，按固定规则选中算术 L6+L12。配置冻结后运行 CHECK2。

## 结果与证据

| 文件 | 内容 |
|---|---|
| [protocol.json](protocol.json)、[data_split_manifest.json](data_split_manifest.json) | 固定变量、选型规则、数据来源、参考块、合成缺陷配方、历史排除清单与正常训练图 SHA256 |
| [dev_reproduction.csv](dev_reproduction.csv) | 重新提取后与历史 DEV 逐图告警、分数和汇总指标的核对 |
| [dev_summary.csv](dev_summary.csv)、[check2_summary.csv](check2_summary.csv) | 八种配置的 FP、FN、small_FN、Image AUROC/AP 及分类指标 |
| [dev_per_image.csv](dev_per_image.csv)、[check2_per_image.csv](check2_per_image.csv)、[calibration_scores.csv](calibration_scores.csv) | 每图每配置每个 shot/reference block 的原始分数与判定，以及固定校准集分数 |
| [dev_by_shot.csv](dev_by_shot.csv)、[check2_by_shot.csv](check2_by_shot.csv) | 每个 shot 的聚合指标。另存逐类别、逐参考块和配对判定表 |
| [dev_selection_frozen.json](dev_selection_frozen.json)、[check2_isolation.json](check2_isolation.json)、[check2_completed.json](check2_completed.json) | DEV 冻结配置和哈希、CHECK2 隔离、验证完成记录 |
| [dev_timing_summary.csv](dev_timing_summary.csv)、[check2_timing_summary.csv](check2_timing_summary.csv) | 特征提取和检索的汇总耗时。另存逐图和显存峰值记录 |
| [verification.json](verification.json) | 从逐图结果重算阈值、分类、AUROC/AP、各层汇总并核对冻结哈希的结果 |
| [中文分析](analysis_zh.md)、[英文 Report 段落](report_paragraph.tex) | 结果解读与可插入 LaTeX 稿件的段落 |

在 CHECK2 评分前，额外核对了原双尺度的 candle 正常留出样本与本地跨层诊断的样本。更新排除清单后，DEV 汇总 CSV 的 SHA256 与第一次运行相同，且冻结配置相同。CHECK2 使用最终排除清单采样。

## 复现命令

在包含 data、tmp 和本仓库的项目外层准备数据和固定版本源码。按下文准备依赖并激活 Python 环境后，在本仓库根目录运行以下 PowerShell。固定版本的源码可以从[同一 GitHub 仓库的原始提交](https://github.com/YichangLIU0/AIAA3201-Project2-AnomalyDetection/tree/6e9e44179a1447d4fcb7821b5cb3a54b92e94e5f) 检出到指定目录。初始基线复现、八组比较与冻结在 DEV 阶段完成。CHECK2 阶段验证冻结哈希并复用 DEV 校准分数。

```powershell
$repo = $PWD.Path
$root = (Get-Item -LiteralPath $repo).Parent.FullName
$src = Join-Path $root 'tmp/part3_layer_ablation_upstream_6e9e441'
$out = Join-Path $repo 'results/part3_layer_selection_ablation'
$cache = Join-Path $root 'tmp/part3_layer_selection_cache'
$python = (Get-Command python).Source
$runner = Join-Path $out 'run_layer_selection_ablation.py'

$env:PYTHONPATH = Join-Path $src '.local-deps'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:XFORMERS_DISABLED = '1'
$env:MPLCONFIGDIR = Join-Path $cache 'mplconfig'

& $python -u $runner --project $root --source $src --out $out --cache $cache --stage dev
if ($LASTEXITCODE -ne 0) { throw 'DEV did not complete' }
& $python -u $runner --project $root --source $src --out $out --cache $cache --stage check2
if ($LASTEXITCODE -ne 0) { throw 'CHECK2 did not complete' }
& $python (Join-Path $out 'verify_ablation_artifacts.py') $out
```

要在同一台机器重新执行所有前向及检索，把上述 out 和 cache 换为新的目录，并先把 runner 和验证脚本的路径指向当前目录中的脚本。使用现有 cache 会复用已完成的参考特征、查询特征和距离图，计时记录来自实际计算阶段。

依赖和资产版本见 [environment.json](environment.json) 及 [protocol.json](protocol.json)。参考代码 checkout 固定在 6e9e44179a1447d4fcb7821b5cb3a54b92e94e5f。复用本地 data/VisA_pytorch/1cls 与 data/VisA 的正常训练图。源 checkout 需要 methods、shared_protocol 及 results 下的 part3_combination_grid、part3_full_stack_audit、part3_fusion_train_validation、part3_calibration100_20261204_093248、part3_oneshot_pooling_holdout_p95 和 part3_c_preparation。固定版本的 AnomalyDINO 和 DINOv2 位于源 checkout 的 third_party，已有 dinov2_vits14_pretrain.pth 复制至源 checkout 的 checkpoints。pandas 2.2.3、tifffile 2025.5.10、pytz 2025.2、tqdm 4.67.1 和 colorama 0.4.6 安装在隔离的 .local-deps 路径。
