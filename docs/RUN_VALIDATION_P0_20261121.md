# RGBDT Baseline P0-1 详细验证与置信度扫描

实验日期为 2026-11-21。基准为 `rgbdt-50epoch-w4-20261120-141814-406454Z` 的 `weights/best.pt`，指标对照来自同一 Run 的训练 CSV 第 50 行。结果目录为 [rgbdt-p0-1-20261121-014315Z](../runs/val/rgbdt-p0-1-20261121-014315Z/)。

## Baseline 复现

| 指标 | 原训练 CSV（Epoch 50） | 本次详细验证 | 差值 |
|---|---:|---:|---:|
| mAP50-95 | 0.19175 | 0.19175277 | +0.00000277 |
| mAP50 | 0.35304 | 0.35304201 | +0.00000201 |
| Precision | 0.52512 | 0.52512433 | +0.00000433 |
| Recall | 0.34386 | 0.34385993 | −0.00000007 |
| mAP75 | — | 0.17597134 | — |

**复现成功。** 四项指标及三项验证损失均和原 CSV 的五位小数完全一致。表中的非零差值来自本次同时导出未舍入指标。600 张验证图共计 4,027 个实例，日志记录原生标签读取过程去除 1 条重复标注。总体统计和运行参数见 [overall.json](../runs/val/rgbdt-p0-1-20261121-014315Z/overall.json)。

## 每类表现

P、R 取整体最大 F1 对应的共同阈值约 0.267。原始数值及各类出现图像数见 [per_class.csv](../runs/val/rgbdt-p0-1-20261121-014315Z/detailed/per_class.csv)。

| 类别 | 实例 | 图像 | Precision | Recall | AP50 | AP75 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| person | 1,541 | 337 | 0.652 | 0.445 | 0.514 | 0.208 | 0.246 |
| boat | 40 | 18 | 0.317 | 0.150 | 0.158 | 0.081 | 0.087 |
| animal | 833 | 237 | 0.560 | 0.401 | 0.454 | 0.158 | 0.207 |
| seat | 161 | 83 | 0.545 | 0.621 | 0.637 | 0.496 | 0.434 |
| sign | 218 | 125 | 0.297 | 0.156 | 0.125 | 0.070 | 0.070 |
| bicycle | 203 | 63 | 0.418 | 0.266 | 0.257 | 0.048 | 0.090 |
| car | 439 | 110 | 0.473 | 0.590 | 0.477 | 0.205 | 0.243 |
| ball | 25 | 20 | 0.446 | 0.067 | 0.083 | 0.047 | 0.050 |
| light | 412 | 137 | 0.560 | 0.563 | 0.508 | 0.322 | 0.301 |
| garbage can | 74 | 58 | 0.530 | 0.149 | 0.232 | 0.153 | 0.157 |
| uav | 71 | 51 | 0.504 | 0.718 | 0.681 | 0.224 | 0.326 |
| tricycle | 10 | 7 | 1.000 | 0.000 | 0.109 | 0.100 | 0.090 |

- **低 AP。** AP50-95 最低依次是 ball、sign、boat、tricycle、bicycle。ball、boat、tricycle 的样本量分别为 25、40、10，足以提示困难，三者的排序和微小差距可靠性有限。sign 在 125 张图中有 218 个实例，bicycle 有 203 个，低 AP 值得优先复查。tricycle 的 P=1 出现在共同阈值下无召回的曲线边界，实际在 `conf=0.25` 未匹配到任何 tricycle。
- **低 Recall。** tricycle、ball、garbage can、boat、sign 最低。按混淆矩阵的未匹配真值数量计，person 有 803 个、animal 有 464 个，两者占全部 2,131 个未匹配真值的 59.5%。sign 有 182 个，bicycle 有 142 个，分别占该类真值的 83.5% 和 70.0%。
- **分类与定位。** 混淆矩阵在其内部阈值下有 34 个已匹配但类别错误的真值，以及 2,131 个未匹配真值。现有证据优先指向目标覆盖与打分，再排查定位。bicycle 的 AP50 为 0.257、AP75 为 0.048，建议在这类优先查看候选框的定位误差。uav、person、animal 在收紧 IoU 后也有较大的 AP 落差。矩阵的未匹配计数无法区分低分、定位偏差及完全无候选框。见 [PR 曲线](../runs/val/rgbdt-p0-1-20261121-014315Z/detailed/BoxPR_curve.png)、[混淆矩阵](../runs/val/rgbdt-p0-1-20261121-014315Z/detailed/confusion_matrix_normalized.png) 和 [原始计数](../runs/val/rgbdt-p0-1-20261121-014315Z/detailed/confusion_counts.csv)。

## 置信度扫描

| conf | mAP50-95 | mAP50 | Precision | Recall | 固定阈值 P | 固定阈值 R | 预测框总数 | 框/图 | NMS 与匹配（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.19446 | 0.35702 | 0.52512 | 0.34386 | 0.03902 | 0.57896 | 58,935 | 98.23 | 2.08 |
| 0.01 | 0.20012 | 0.36542 | 0.52512 | 0.34386 | 0.07694 | 0.56402 | 33,220 | 55.37 | 1.96 |
| 0.05 | 0.20357 | 0.36583 | 0.44179 | 0.34386 | 0.15565 | 0.47863 | 13,291 | 22.15 | 2.23 |
| 0.10 | 0.21820 | 0.38278 | 0.44179 | 0.34386 | 0.24602 | 0.43070 | 7,870 | 13.12 | 1.84 |
| 0.25 | 0.25005 | 0.41136 | 0.43240 | 0.34160 | 0.41784 | 0.34744 | 3,371 | 5.62 | 1.68 |

固定阈值 P/R 为 IoU 0.50 的逐类宏平均。表中每档耗时仅覆盖该档独立的 NMS 与匹配，包含同步；详细验证加五档扫描共用前向，整个验证调用共 40.03 秒，含绘图和数据等待。原始结果见 [thresholds.csv](../runs/val/rgbdt-p0-1-20261121-014315Z/sweep/thresholds.csv) 与 [逐类固定阈值计数](../runs/val/rgbdt-p0-1-20261121-014315Z/sweep/per_class_operating_points.csv)。

1. **实测变化。** 相对同为 100 框上限的 0.001 档，0.25 的原生 mAP50-95 上升 0.05559，mAP50 上升 0.05434。固定阈值 Precision 由 3.90% 升到 41.78%，Recall 由 57.90% 降到 34.74%，少匹配 1,094 个真值（2,906 → 1,812）。person 少 426 个，animal 少 324 个；sign 从 92/218 降到 34/218，bicycle 从 118/203 降到 56/203。0.25 档有 83 张图无预测框。0.001 档则有 561/600 张图达到 100 框上限。
2. **代码事实与实测诊断。** 当前 `compute_ap` 从最后一个实测 PR 点线性插值到 `(Recall=1, Precision=0)`，并把插值面积计入 AP。用各类最后一点的 TP、预测数和真值数，按源码的 101 点梯形积分重新核算，IoU 0.50 下，仅最大可达召回之后的采样点贡献，就从 0.00730 升到 0.12178。该段增加的 0.11449 超过原生 AP50 的净增量。AP50-95 的各 IoU 尾部未单独导出，精确贡献待量化。
3. **判断。** `conf=0.25` 在当前验证器口径下明显牺牲 IoU 0.50 的检测覆盖，同时显著减少误报。当前 mAP 的升幅受插值实现影响，单靠这张表无法判断官方评分将如何变化。0.001 到 0.01 保留了 2,847/2,906 个真值匹配，同时减少 43.6% 的预测框。这是值得在相同提交后处理与明确评分口径下验证的候选点。单次留出集结果未提供统计显著性或跨场景泛化结论。

## 下一项训练实验

**仅做一组 100 epoch 的同配置对照。** 在同一划分、同一种子、同一初始化方式和模型下，从头运行 100 epoch，沿用原优化器策略和最后 10 轮关闭 Mosaic 的规则。原 CSV 的第 41→50 轮 mAP50-95 从约 0.174 升到 0.192，详细验证又确认 person、animal 两个大样本类有大量遗漏，以及 sign、bicycle 的可复核弱项。延长训练能先检验原先的训练量是否限制了转换为高分、准确预测的能力。比较时固定 Baseline 验证设置，同时跟踪固定阈值 TP/R 和这些类别的 AP75。更长训练能否改善罕见类、低分排序或严格 IoU 指标，仍是待验假设。

## 数据与实验口径

- 训练参数快照和 checkpoint 指向同一个 `multimodal_70_30.yaml`。YAML 及两份文件列表的修改时间与 Run 启动时间相符。训练集 1,400 张、验证集 600 张，规范化后的路径交集为 0。验证加载器接收的图像集合与列表完全一致，通过标签统计得到 12 类实例数。路径检查的范围是文件路径，场景或采集序列是否跨集未验证。
- `best.pt` 加载为七通道 `DetectionModel`，类别 ID 与 YAML 一致。该 checkpoint 的 `epoch` 字段为 `-1`，符合训练结束后剥离优化器的格式。第 50 轮是对照 CSV 行和该曲线的最佳 mAP50-95 行。输入文件的 SHA-256、验证类别计数及运行环境见 [inputs.json](../runs/val/rgbdt-p0-1-20261121-014315Z/inputs.json)。
- 详细验证调用训练内的 `DetectionValidator`，加载未融合的 checkpoint 权重，CUDA FP16、`imgsz=1024`、矩形批处理、验证 batch 16、8 个加载 worker、`conf=0.001`、`max_det=300`、NMS IoU 0.7、`plots=True`。原快照的训练 batch 为 8，训练器给验证加载器使用双倍 batch，且验证数据集启用矩形批处理。详细验证开启绘图以导出诊断产物。
- 五档扫描共用同一批数据及模型前向输出。每档在独立的输出张量上执行原生 NMS 和匹配，统一 `max_det=100`、NMS IoU 0.7，并沿用相同图像尺寸、精度和预处理。扫描结果的阈值比较以扫描中的 `0.001` 为基准。
- 代码调用链为 `BaseValidator.__call__ → DetectionValidator.postprocess → nms.non_max_suppression(multi_label=True)`，使用按类别 NMS。当前提交脚本的 `conf=0.25` 走 `DetectionPredictor.postprocess`，调用 NMS 时沿用默认 `multi_label=False`，预测入口也有自己的其他推理设置。本次数值适用于固定的验证器口径，对提交链路的量化收益仍待验证。
- Ultralytics 的 Precision、Recall 取各类别平均平滑 F1 最大时的共同阈值。扫描额外导出输入阈值处的 IoU 0.50 精确匹配计数和宏平均 P/R，可直接观察固定阈值的覆盖率。混淆矩阵在验证输入 `conf=0.001` 时内部用 `conf>0.25`、匹配 `IoU>0.45`，行是预测类、列是真实类，背景行是未匹配真值。
- AP75 可从原生验证器的 10 个 IoU 阈值直接导出。该常规检测验证接口对本数据集未提供按大小分组 AP，本次沿用原生评价且未分尺度。

## 后台执行与文件同步

Windows 使用 PowerShell 7 计划任务，登录用户的交互会话、有限权限、手动触发，输出目录独立于 Baseline。启动器通过 `conda run --no-capture-output -n fusion python -B -u` 执行 [验证入口](../validate_rgbdt_p0.py)，并单独保存 [stdout.log](../runs/val/rgbdt-p0-1-20261121-014315Z/stdout.log)、[stderr.log](../runs/val/rgbdt-p0-1-20261121-014315Z/stderr.log) 和 [task_status.json](../runs/val/rgbdt-p0-1-20261121-014315Z/task_status.json)。验证进程只在自身存活期间请求 Windows 保持系统运行，结束时释放请求。Windows 全局电源策略未改动。

计划任务名为 `MMD-rgbdt-p0-1-20261121-014315Z`。运行目录为 `C:\Users\96451\projects\mmd\runs\val\rgbdt-p0-1-20261121-014315Z`。Windows 上的计划任务操作如下，其中 `$dir` 指向新建且已用 SCP 上传两个入口脚本的独立目录。

```powershell
$task = "MMD-$(Split-Path $dir -Leaf)"
$entry = Join-Path $dir 'run_validation_p0_windows.ps1'
$action = New-ScheduledTaskAction -Execute (Get-Command pwsh).Source `
  -Argument ('-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -RunDir "{1}"' -f $entry,$dir) `
  -WorkingDirectory 'C:\Users\96451\projects\mmd'
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
  -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
  -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings
Start-ScheduledTask -TaskName $task
Get-ScheduledTask -TaskName $task | Get-ScheduledTaskInfo
```

首轮计划任务退出码为 1。checkpoint 加载函数把模型参数恢复为字典，训练内损失函数需要属性式参数。验证入口据原训练快照转换了这个对象，并在新目录启动第二轮。首轮目录及 [错误日志](../runs/val/rgbdt-p0-1-20261121-20261121-014106Z/stderr.log) 保留。两轮均沿用同一权重、划分及实验定义。

启动用的 SSH 会话 PowerShell PID 为 12856，任务启动后该会话正常退出。重新连接的 SSH 查询确认 PID 12856 已不存在，计划任务仍为 Running。验证 Python PID 25124 在 Windows 登录 Session 1 中持续运行，随后于 10:44:46（JST）记录到 496/600 张，10:44:52 记录到 600/600 张。10:44:57 启动器记录退出码 0，后续计划任务查询也返回 `LastTaskResult=0`。见 [SSH 持续运行证据](../runs/val/rgbdt-p0-1-20261121-014315Z/ssh_persistence.json)。

Mac 使用 `ssh tianxuan` 检查与启动，用 `scp` 定向上传入口，并在任务结束后执行以下同步。报告直接写于 Mac 工作区。

```bash
scp -r tianxuan:/C:/Users/96451/projects/mmd/runs/val/rgbdt-p0-1-20261121-014315Z runs/val/
```

验证入口通过 Python 语法检查，启动器通过远端 PowerShell 语法检查，`git diff --check` 通过。成功轮全部 23 个 Windows 文件在 Mac 上通过大小和 SHA-256 核对。关键 CSV、JSON、图和 stdout 均非空。成功轮 stderr 为空，首轮的非空 stderr 单独保留。输入权重、原 args/CSV 和原划分文件在实验结束时的 SHA-256 与实验前一致。见 [同步校验清单](../runs/val/rgbdt-p0-1-20261121-014315Z/sync_manifest.json)。

本次新增文件为 `validate_rgbdt_p0.py`、`run_validation_p0_windows.ps1`、本报告及两个独立实验目录中的产物。训练及提交代码、原 Run 和划分保留原状。首轮入口参数问题经一次最小修复解决，未触发停止条件。实验未训练模型、未使用官方测试集，未创建 Git 提交。
