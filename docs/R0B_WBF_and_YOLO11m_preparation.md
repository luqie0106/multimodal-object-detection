# R0-B WBF 与 YOLO11m 训练准备

2026-11-22 · 启动器与命令已准备

## 阶段 A · BT1-A + BT1-B WBF

本地打开了两份 BT1 checkpoint，确认模型输入分别为 7、3 通道，类别名称和顺序都与评分器的 12 类契约一致。固定清单包含 600 个不同的图像 stem，SHA256 为 `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`。原始 A 日志确认 600/600、34,828 个输出框、退出码 0。B 的 JSON 有完整的 12 类和 10 个 IoU 阈值，未记录当时的命令、权重或清单哈希。R0-B 自身由同一个清单解析一次，两份权重依次使用同一图像列表。当前入口在训练类别顺序检查之后，对两份权重都收集原图归一化 `xywhn`。

本地只发现两份 BT1 比赛分数和 A 的运行日志，未发现 BT1 提交 ZIP 或 cap 前逐图候选。现有单模入口在写 ZIP 前执行 top 100，ZIP 即使拉回也无法恢复可能被丢弃或量化的框。没有证据证明已有单模 ZIP 与 R0-B 的未截断候选等价，当前无需额外拉回旧 ZIP。R0-B 循环对每份权重各推理一次，直接复用已有 [评分入口](../make_results_zip.py#L101)、[WBF](../postproc_eval.py#L45) 和 [同一比赛评分器](../e05_competition_eval.py#L76)。

| 项目 | 固定配置 |
| --- | --- |
| 模型 | BT1-A RGBDT + BT1-B RGB，权重 1:1 |
| 两路推理 | 1024，conf .001，类别感知 single-label NMS .70，batch 1，FP32，TTA 关闭 |
| 融合 | 接收各模型 NMS 后的候选，收集上限每图每模型 1,000，WBF IoU .75 |
| 最终输出和评分 | WBF 后按置信度取每图最多 100 框，重读提交 ZIP，以固定 600 图跑同一个比赛 scorer |
| 对照 | [A 原始成绩](../runs/val/wave0/zip-bt1a/score.json) 42.3655% 与 [B 原始成绩](../runs/val/wave0/zip-bt1b/score.json) 42.3925%，均为比赛口径 mAP50–95 |

### 推送与启动

Mac 仓库根目录仅推送 [WBF 启动器](../run_bt1ab_wbf_windows.ps1)。天选已有 BT1 单模评分入口与依赖，Wave0 日志记录过 WBF。无需覆盖已有评分代码或同步权重。

```bash
python3 sync_windows.py push --file run_bt1ab_wbf_windows.ps1
```

在天选 PowerShell 或 SSH 进入的 PowerShell 中执行。保持运行任务的 Windows 用户登录，并等 GPU 空闲。启动器注册一次性手动触发任务，启动信息返回后可以断开 SSH。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
$tokens = $null
$parseErrors = $null
$launcher = (Resolve-Path '.\run_bt1ab_wbf_windows.ps1').Path
[void][System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors.Message -join "`n") }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcher
```

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
$task = 'MMD-r0b-wbf-bt1ab'
$logs = 'runs/val/wave0/wbf-bt1ab-logs'
(Get-ScheduledTask -TaskName $task).State
Get-ScheduledTaskInfo -TaskName $task | Select-Object LastRunTime, LastTaskResult
if (Test-Path "$logs/exit_code.txt") { Get-Content "$logs/exit_code.txt" }
Get-Content "$logs/stdout.log" -Tail 20
Get-Content "$logs/stderr.log" -Tail 20
```

退出码为 0 后，在 Mac 拉回评分、ZIP 和日志。调度器的状态值可能在评分启动前或结束后都显示 `Ready`，以持久化退出文件和结果文件判断评分是否完成。

```bash
python3 sync_windows.py pull \
  --file runs/val/wave0/wbf-bt1ab/score.json \
  --file runs/val/wave0/wbf-bt1ab/results.zip \
  --file runs/val/wave0/wbf-bt1ab-logs/stdout.log \
  --file runs/val/wave0/wbf-bt1ab-logs/stderr.log \
  --file runs/val/wave0/wbf-bt1ab-logs/exit_code.txt
```

### 用户执行结果

用户已在天选启动计划任务并拉回五份产物。本地 [stdout](../runs/val/wave0/wbf-bt1ab-logs/stdout.log) 显示两模型均到 600/600，stderr 为 0 字节，退出码为 0。使用现有归档校验器打开 [results.zip](../runs/val/wave0/wbf-bt1ab/results.zip)，确认 600 个 TXT 与固定清单逐一对应、所有预测行合法、共 39,744 框。每图 2–100 框，中位数 67.5，223/600 图达到上限。已核算 [score.json](../runs/val/wave0/wbf-bt1ab/score.json) 的 12 类、十个 IoU 阈值及总体均值，并和日志核对。本地无 GT，没有重新评分。Windows 计划任务执行已得到产物印证，运行途中是否实际断开 SSH 未核实。

| 比赛口径 | BT1-A | BT1-B | WBF | 较 A（百分点） | 较 B（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP50-95 | 42.3655% | 42.3925% | 45.1788% | +2.8132 | +2.7863 |
| mAP50 | 68.0857% | 68.5188% | 70.5662% | +2.4805 | +2.0474 |
| AP75 | 43.6093% | 43.0527% | 46.6842% | +3.0749 | +3.6316 |

| 类别 | BT1-A AP50–95 | BT1-B AP50–95 | WBF AP50–95 | 较该类较强单模（百分点） |
| --- | ---: | ---: | ---: | ---: |
| person | 44.48% | 44.12% | 46.13% | +1.66 |
| boat | 40.32% | 40.09% | 42.08% | +1.76 |
| animal | 48.93% | 48.24% | 50.77% | +1.84 |
| seat | 66.86% | 63.19% | 67.62% | +0.77 |
| sign | 34.26% | 34.33% | 35.83% | +1.50 |
| bicycle | 36.94% | 36.54% | 38.61% | +1.67 |
| car | 44.46% | 44.30% | 46.61% | +2.15 |
| ball | 20.37% | 16.62% | 21.35% | +0.98 |
| light | 39.45% | 42.08% | 43.49% | +1.42 |
| garbage can | 43.02% | 39.02% | 44.12% | +1.10 |
| uav | 50.83% | 51.01% | 52.66% | +1.65 |
| tricycle | 38.47% | 49.17% | 52.85% | +3.68 |

- 12 类、10 个 IoU 阈值均超过两组单模。增益最大的 IoU 档位是 .80，较该阈值的较强单模改善 4.466 个百分点。AP75 提升超过 AP50，支持进一步检查框定位与置信度排序。汇总 AP 无法单独归因给候选互补、坐标平均或置信度变化。
- 排除只有 10 个 GT 的 tricycle 后，剩余 11 类宏均值仍为 WBF 44.4815%、A 42.7196%、B 41.7760%，相对剩余类别的较强单模 A 领先 1.7618 个百分点。三轮车影响幅度，广泛增益仍存在。
- 在固定 holdout 上将这一档等权 WBF 冻结为目前最高分配置，YOLO11m 单模仍应和 BT1-B 的同口径成绩比较，也可把 45.1788% 用作最终系统对照。现有产物缺少两组单模的逐图预测，无法计算三者的配对区间。验证集点估计尚不能量化线上榜单收益，最终 WBF 提交仍需结合赛题许可。

## 阶段 B · 规则与 YOLO11m RGB

### 比赛文档核对

| 事项 | 文档明确规定 | 需确认或未规定 |
| --- | --- | --- |
| 模态 | p.1、3–4、7 要求空间对齐的 RGB、热红外、Depth 三模态融合，并处理标签及模态噪声 | RGB-only YOLO11m 用于内部对照。若用于最终系统的 RGB 分支，需确认含三模态分支的 late fusion 集成能满足赛题 |
| 数据和预训练 | p.7 限用赛事官方训练集，禁止扩充外部训练数据、用测试数据训练或人工干预测试预测 | 未明确规定允许公开的外部数据预训练 checkpoint。COCO 预训练的 YOLO11s/m 在用于提交前均需确认 |
| 集成 | p.4–5 允许较宽的算法类型与创新空间 | 未直接规定可否使用多模型、WBF 或 TTA。内部实验结果不能替代参赛许可 |
| 算力、大小、时限、环境 | p.6–7 对计算资源和硬件无强制限制，框架不限定。训练、推理必须能本地离线完成，禁止调用在线服务或 API | 未给出模型大小、推理耗时上限或离线第三方包白名单。线下安装并可离线运行的依赖还应符合平台条款 |
| 格式和命名 | p.4、7 要求每张测试图一个同名 TXT，无预测写空文件。每行 `class_id cx cy w h confidence`，坐标归一化，每图最多 100 框。p.7 指定压缩包名 `resuls.zip` | 工具本地产物名为 `results.zip`。上传前核对平台实际接收名称，按赛题要求命名 |

规则来源为 [跨校竞赛说明.pdf](跨校竞赛说明.pdf)。Ultralytics 官方列有 `yolo11m.pt` 检测 checkpoint，拟沿用 BT1-B 相同的 [官方 v8.3.0 发布系列](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。官方来源说明权重的出处，赛事是否准用仍待确认。已检查本地 `weights/pretrained`，其中只有 `yolo11s.pt`，天选是否已有 m 权重未验证。本次未下载权重。启动器要求天选已有 `weights/pretrained/yolo11m.pt`，模型加载前会检查路径。若缺失，由用户决定是否取得 [官方资产](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt) 并放到该路径。训练 provenance 会记录 SHA256、版本、授权和来源 URL。

### 训练配置与显存验收

训练复用 [train_bt.py](../train_bt.py)。与 BT1-B 相同的 1400/600 划分、RGB、1024、60 epoch、`nbs=16`、seed 0、workers 2、AMP、数据增强、Mosaic 最后 10 轮关闭以及 AdamW auto 路径。对照的主要变化是 s→m 规模及对应官方 checkpoint。若 batch 4 因显存失败，另开 batch 2 的 smoke，正式训练沿用实际通过的配置。batch 降低会改变真实微批大小、每轮步数与 warmup 的步数，梯度累积预算保持 16，两个配置仍有混杂差异。

| 模式 | 训练实际 batch | 原生验证 batch | warmup 后梯度累积 | 输出运行目录 |
| --- | ---: | ---: | ---: | --- |
| Smoke 4 | 4 | 8 | 4 | `runs/rgbdt/r1-rgb-yolo11m-1024-b4-60ep-smoke` |
| Train 4 | 4 | 8 | 4 | `runs/rgbdt/r1-rgb-yolo11m-1024-b4-60ep` |
| Smoke 2 | 2 | 4 | 8 | `runs/rgbdt/r1-rgb-yolo11m-1024-b2-60ep-smoke` |
| Train 2 | 2 | 4 | 8 | `runs/rgbdt/r1-rgb-yolo11m-1024-b2-60ep` |

`--smoke-first-epoch` 保留 60 轮调度、全量训练集、原生验证和 3 轮 warmup。到第一轮完整训练、验证和 checkpoint 保存结束后退出，沿用 trainer 的 best.pt 最终验证。它检查实际 batch、CUDA AMP scaler、AdamW 已建立状态和验证数值有限。退出码为 0 后检查 stdout 的 `BT smoke passed first fit epoch`、`BT epoch=1/60`、600 张验证图、峰值 allocated / reserved，以及只有一轮的 `results.csv`。PyTorch 峰值统计覆盖其 allocator，整卡显存可另用 `nvidia-smi` 查看。第一轮通过只证明该次完整训练/验证可行，完整 warmup、关 Mosaic 和长时间运行的稳定性仍待实测。现有数据不足以预测 YOLO11m batch 4 或 2 的显存可行性。

### 推送、运行、查询和拉回

在 Mac 仓库根目录推送两个文件。固定划分和已有依赖由天选沿用，`train_bt.py` 自行核对固定划分哈希。

```bash
python3 sync_windows.py push \
  --file run_yolo11m_rgb_windows.ps1 \
  --file train_bt.py
```

先等 WBF 或其他 GPU 工作退出，再在天选 PowerShell 执行语法检查与 smoke。下面每个模式都是独立手动启动。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
$tokens = $null
$parseErrors = $null
$launcher = (Resolve-Path '.\run_yolo11m_rgb_windows.ps1').Path
[void][System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors.Message -join "`n") }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcher -Mode Smoke -Batch 4
```

确认 `Smoke -Batch 4` 因显存失败后，可手动执行 `-Mode Smoke -Batch 2`。要开始正式训练时，用已验证的 batch 单独执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_yolo11m_rgb_windows.ps1 -Mode Train -Batch 4
```

正式训练结束且退出码为 0 后，可单独启动同口径评分。它使用对应 `best.pt`、固定 600 图、单模 1024/.001/.70、TTA 关闭、最终每图 top 100，产物位于 `runs/val/wave0/r1-rgb-yolo11m-1024-b4-60ep-score` 与相邻的 `-score-logs`。若成功的训练 batch 为 2，请同步修改命令和目录：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_yolo11m_rgb_windows.ps1 -Mode Score -Batch 4
```

天选查询示例以 batch 4 smoke 为例。正式任务去掉 `-smoke`，评分任务改为 `MMD-r1-rgb-yolo11m-1024-b4-60ep-score` 及上述评分日志目录。任务由 Task Scheduler 执行，断开 SSH 时保持用户 Windows 会话登录。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
$name = 'r1-rgb-yolo11m-1024-b4-60ep-smoke'
$logs = "runs/rgbdt/$name"
(Get-ScheduledTask -TaskName "MMD-$name").State
Get-ScheduledTaskInfo -TaskName "MMD-$name" | Select-Object LastRunTime, LastTaskResult
if (Test-Path "$logs/exit_code.txt") { Get-Content "$logs/exit_code.txt" }
Get-Content "$logs/stdout.log" -Tail 20
Get-Content "$logs/stderr.log" -Tail 20
```

Mac 端成功后增量取回指定的数据。Smoke 使用带 `-smoke` 的目录，权重只需在正式训练时取回。失败仅拉回已经存在的日志与退出码，可保留取证。

```bash
run=runs/rgbdt/r1-rgb-yolo11m-1024-b4-60ep
python3 sync_windows.py pull \
  --file "$run/args.yaml" --file "$run/results.csv" --file "$run/provenance.json" \
  --file "$run/stdout.log" --file "$run/stderr.log" --file "$run/exit_code.txt" \
  --file "$run/weights/best.pt" --file "$run/weights/last.pt"

score=runs/val/wave0/r1-rgb-yolo11m-1024-b4-60ep-score
python3 sync_windows.py pull \
  --file "$score/score.json" --file "$score/results.zip" \
  --file "$score-logs/stdout.log" --file "$score-logs/stderr.log" --file "$score-logs/exit_code.txt"
```

阶段 B 已在 Mac 核对 Python 语法、划分哈希和第一轮停止回调，原有 BT 训练测试 15 项全部通过。CPU 使用合成权重核对本地 YOLO11m 架构，将 80 类头切换为 12 类时匹配 643/649 个张量，其余六个张量均为分类输出层。官方 YOLO11m checkpoint 尚未在本次验证中读取，Windows 参数解析和真实 GPU smoke 尚待执行。阶段 A 与阶段 B 都未由本次任务启动。
