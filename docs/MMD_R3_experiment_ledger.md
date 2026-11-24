# MMD R3 实验台账

2026-11-23。沿用 [R1 台账](R1_experiment_ledger.md) 的历史记录和 [最佳配置](MMD_best_holdout.md)。首批只开下面列出的训练。所有差值用百分点（pp）。

## 基线复核与决策

| 配置 | 比赛 mAP50–95 | 原始记录，相对 `runs/val/` |
|---|---:|---|
| BT1-A，YOLO11s RGBDT | 42.3655% | `wave0/zip-bt1a/score.json` |
| BT1-B，YOLO11s RGB | 42.3925% | `wave0/zip-bt1b/score.json` |
| R0-B，两成员 WBF | 45.1788% | `wave0/wbf-bt1ab/score.json` |
| 四成员 WBF | 46.3894% | `bt1ab-multiscale-1024-1152/score.json` |
| 五成员 WBF + TTA | 46.5826% | `bt1-followups/tta/comparison.json` |
| **六成员 WBF + TTA** | **46.8626%** | `bt1-followups/tta/comparison.json`，`bt1-followups-logs/tta.exit_code.txt` 为 0 |
| YOLO11m RGB，1024/60 epoch | 41.6674% | `wave0/r1-rgb-yolo11m-1024-b4-60ep-score/score.json` |

- **E1**。六成员相对五成员 +0.2800 pp，相对四成员 +0.4732 pp，相对 R0-B +1.6838 pp。AP50/75/90/95 为 72.3712/49.0228/15.2956/4.2994%。本地差 50% **3.1374 pp**。无我方线上成绩。复核两份 BT1 best.pt、YOLO11s 初始化、Windows 评分与留出清单 SHA-256。六成员按 A1024、B1024、A1152、B1152、B1024 水平翻转、A1024 水平翻转顺序，WBF IoU=.75、等权、conf=.001、类内 NMS .70、每图最多 100 框。最佳文档已固化，沿用其提交入口。历史运行 Git SHA、Windows 评分环境锁及平台验收仍缺，当前 Windows Git HEAD 未知。
- **E1**。消融在 A 上将 IR 清零下降约 0.6311 pp，Depth 清零下降 0.1993 pp。单次遮蔽测的是现有模型对输入的依赖，无法给出重训后的模态贡献或某个场景的独立增益。官方需要三模态及噪声处理，最终路线保留 A 类三模态分支。复核官方文本与预训练 provenance，已有 YOLO11s 来源为 Ultralytics assets v8.3.0，checkpoint 版本 8.2.100，自带 AGPL-3.0 标识。比赛规则禁止扩充外部数据，对预训练初始化未明确许可，当前仅按工作解释开展内部对照。PDF 第 7 页指定 `resuls.zip`，项目记录的 Notebook 提示为 `results.zip`，正式上传前以当前赛题平台显示确认。
- **E1**。历史 RGB YOLO11s 60 轮 1.240 小时，batch 4、nbs 16、workers 2，日志实际 AdamW lr=.000625、beta1=.9，源码 auto 将 bias warmup 置零。没有发现第二 seed 或等效纯 RGB 1024/100、1280/100 的训练与比赛评分。E04 是 RGBDT 1024，E08 是另一种 RGBDT 1280 配方。E08 batch 4 的 1280 历史训练在关闭 Mosaic 附近遇到 Windows commit/pagefile WinError 1455，续跑到 100 轮，缺相同口径比赛评分。此故障区别于早期 batch 8 的 CUDA OOM。YOLO11m 低于 11s 约 0.7251 pp，只支持暂缓按原 60 轮配方扩大容量。
- **E1，REJECTED**。四成员固定对照下，每类保底约 −0.0043 pp，坐标中位数 −0.2479 pp。NMS .80 单模型 −0.4345 pp，四成员替换 −0.3215 pp。六成员 ROI RGB −0.1039 pp，ROI RGB+IR −0.0625 pp。原始路径依次为 `bt1-followups/offline/comparison.json`、`bt1-followups/nms/comparison.json`、`bt1-roi-refine-retry1/comparison.json`。历史 ROI 首次启动曾被 GPU 进程检查挡住，重试产生评分并退出 0。保留原失败和重试记录。有同分布折外候选或可复现逐框机制后，才考虑新的回归或质量排序策略。

## 本轮执行记录

| ID / 状态 | 假设、对照和唯一主要变量 | 原始产物、得分和用途 |
|---|---|---|
| R3-D0 / COMPLETED | 固定 Windows 五成员及 A 翻转缓存复放，对照 B1024 单标签的 pre-NMS、NMS .70、六成员候选并集、WBF、Top-100。并对比训练和留出清单的完整 stem 与可能的序列前缀。 | 本地 `runs/val/mmd-r3-cpu-cache-audit-20261123/comparison.json`，退出 0，约 5.37 秒 CPU，0 GPU 小时。无新增 mAP，不进入最佳版本选择。 |
| R3-D1 / READY，执行 BLOCKED | 同一 GT 下比较 A/B 各自 1024→1152 推理、各阶段 .50/.75/.90/.95 一对一覆盖、类别与错误类别几何覆盖、尺寸/分辨率切片、WBF 前后最佳同类 IoU。固定 Top-100 的 GT oracle 仅隔离排序；固定特征和岭回归仅用可识别序列做三折探索。 | Windows `runs/val/mmd-r3-candidate-diagnostics/`，尚无得分与退出码。Mac 缺 Train2000 原始图像/GT，SSH 被拒。即使探索得分提高，也须用训练侧场景折外候选另做正式校准和验证。 |
| B2 / 比赛评分 JSON 已核验 | 相对 BT1-B 只变训练 seed 0→1。YOLO11s RGB/1024/60，沿用 auto 及同样有效设置，跑 1 个完整 epoch 的同日程 smoke。 | `runs/rgbdt/mmd-r3-b2-rgb-1024-b4-60ep-seed1` 和 `runs/val/` 下同名目录。预计约 1.25h，训练闸门 1.7h。实际训练 1.538 小时，退出 0；单模型 42.9394%，替换 b1024 后 47.0791%；较六成员对照 +0.2165 pp。评分日志与提交 ZIP 待归档。 |
| R0 / READY，执行 BLOCKED | 对比历史 seed 0 的 60 轮同尺度模型，150 轮使用显式 AdamW，复刻实际 auto 的初始参数。总日程变化也改变 LR 曲线和关闭 Mosaic 的绝对轮次，作为整体日程效果。1 个完整 epoch 同日程 smoke。 | `runs/rgbdt/mmd-r3-r0-rgb-1024-b4-150ep-seed0` 及评分同名目录。按实测 Smoke 推算用时，受本次 GPU 截止窗口约束。 |
| R1 / READY，执行 BLOCKED | 只改变 R0 训练尺寸 1024→1280，固定 seed、增强、调度和优化器。通过连续 6 个完整 epoch 的同日程 smoke 后才评估是否投入正式训练。 | `runs/rgbdt/mmd-r3-r1-rgb-1280-b4-150ep-seed0` 及评分同名目录。在 R0 完整成功后串行启动，受同一 GPU 截止窗口约束。 |

E2 缓存诊断：B1024 pre-NMS 168,499 框，NMS .70 58,294。A 在 1024/1152 分别 48,990 / 44,925，B 为 58,294 / 52,449。六成员并集 311,411，WBF 后合法并通过分数过滤 83,039，截断后 40,626。数量变化同时包含去重、过滤和截断，不能推成 GT 损失。历史四成员 .90 一对一覆盖为截断前 888、后 883，历史 B probe 的 pre-NMS/0.70 同阈值覆盖为 1215/761。原始缓存缺其他成员的 pre-NMS，不能作六成员的端到端 NMS 归因。

E2 清单检查：1400/600，完整 stem 零交集。以最后一个“下划线+数字帧号”前的字符作代理序列，有 285 张满足该格式，76 张与训练共享 66 个前缀。此定义包含额外文件名模式，和 R2 使用的分母不同。前缀共现表明场景相关风险，不能证明像素近重复。E1 历史统计显示 Train2000 的 360p 占比 7.45%，Test1000 为 15.50%。600 张参与了历史成员选择，并用于基于原生验证的 best.pt 选择，有选择偏差。后续场景折按真实序列/时间段及近重复簇处理，评分保留旧 600 图作为历史坐标。现无已证实的外部数据、测试集训练或测试标签使用。

共用训练配置为 `batch=4 nbs=16 workers=2 amp=True close_mosaic=10`，保持历史增强与 1400/600 清单。R0/R1 固定 `AdamW lr0=.000625 momentum=.9 warmup_epochs=3 warmup_momentum=.8 warmup_bias_lr=0 lrf=.01 cos_lr=False`。若 1280 调整实际 batch，则记录 BN、更新步数和显存差异，必要时用新 batch 做一个匹配 1024 对照。所有 Score 使用固定 1024 推理，分开记录单模型、缓存六成员对照和唯一的 `b1024` 槽位替换，部署预算保持六次推理。1280 推理自身效果安排为独立对照。按原图分辨率报告 AP 及样本构成，尺寸报告候选覆盖而非尺寸 AP。每轮原生 CSV、训练时间、显存峰值和本地比赛 JSON 分开归档。训练侧校准先冻结，后续同规模替换获益必须与类别、IoU 和场景稳定性一致才能固化。B2 只有两 seed，不能给出可靠方差估计。

累计实际 GPU 用时 **0/10h**。三个训练闸门合计 8.0h，smoke 合计 0.59h，三次评分预留合计约 0.5h，其余用于轮边界与初始化开销。每个预算为墙钟，训练在轮边界检查，计划任务另有 5 小时上限。核对每项实际用时后再启动下一项，首批累计预计接近 10h 时暂停新增作业。CPU Diagnose 可先完成，与 GPU 训练错峰读盘。下一项优先 B2，获得种子对照和固定槽位替换分数后推进 R0。若只能分配约两小时且目标单纯是改进检测器，可优先 R0；若 R0 稳定且小框高 IoU 缺口明确，再开 R1。替代架构、融合与高 IoU 专项见[路线图](MMD_R3_experiment_roadmap.md)。

## 2026-11-23 B2 回收与夜间安排

B2 正式训练的七个文件已拉回。退出 0，完成 60 epoch，日志报告 1.538 小时。原生验证 mAP50–95 在第 57 轮为 44.139%，第 60 轮为 44.096%。B2 比赛评分目录和日志在拉取时均缺失，须先执行 `-Experiment B2 -Mode Score`，等评分退出码为 0 后再拉评分产物。D1 已拉回 `stderr.log` 和退出码 1。日志确认旧启动器在 provenance 阶段执行 `git rev-parse HEAD` 失败，Python 诊断未开始。这是 D1 的失败记录，与 B2 比赛评分分开。

夜间安排已修订。用户先分别运行 R0 的 1 轮和 R1 的 6 轮 Smoke，均使用 150 轮正式日程验证。睡前由用户手动运行 `schedule_mmd_r3_trains_windows.ps1`，注册并立即启动一项可断开 SSH 的 Windows 任务。它先复核两项 Smoke 的退出码、成功标记和逐轮显存峰值，再串行跑 R0 → R1 各 150 轮。正式训练从原预训练权重独立初始化；R0 未完整成功则 R1 不启动。比赛评分仍由用户独立触发。

GPU 截止为 11 月 24 日 12:00 JST，同一绝对时刻为 03:00 UTC。任务请求 Windows 防空闲休眠。截止前五分钟开始在训练和验证批次边界协作停止，也可通过 `runs/r3-trains.stop` 请求停止。退出 75 表示截止或手动请求；保留最近完整轮的 `last.pt`（若已有）。遇到 CUDA OOM 退出 76，仅在该实验 Smoke 峰值保留显存低于 5120 MiB 且正式 `last.pt` 存在时原参数续跑一次，续跑日志独立。恢复会把正式运行从 `last.pt` 的下一个完整轮继续至 150。本机制无法中断已经卡住的 CUDA 调用，故无法对驱动挂起作硬截止保证。此次只修改并检查代码，任务注册与训练均待用户执行。

### B2 比赛评分复核

原始评分为 `runs/val/mmd-r3-b2-rgb-1024-b4-60ep-seed1/comparison.json`，SHA-256 为 `a6c67a8ada8c36f4fd1eca90e8f27c96d959e49a5cef36d37bb9764cf82049ba`。600 图清单、五成员候选缓存、A1024 翻转缓存、历史评分对照的 SHA-256 均与本地文件匹配。六成员对照的汇总与完整类别/IoU 分数都精确复现历史结果。

| 比赛评分 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| 历史六成员对照 | 46.8626% | 72.3712% | 49.0228% | 15.2956% | 4.2994% |
| B2 单模型 | 42.9394% | 68.8321% | 44.3308% | 13.4026% | 3.6172% |
| 六成员，仅用 B2 替换 b1024 | 47.0791% | 72.3607% | 49.8115% | 16.0726% | 4.5576% |

B2 单模型较 BT1-B 的 42.3925% 提高 0.5469 pp。等成员数替换提高 0.2165 pp，AP75/AP90 分别提高 0.7887/0.7771 pp，AP50 基本持平。UAV、球、垃圾桶有所改善，三轮车下降约 2.17 pp；不据单一留出集与单次种子比较推断稳定性。B2 只替换原图的 b1024 槽位，原 BT1-B 仍保留 b1152 与 b1024_flip。B2 checkpoint SHA-256（评分记录）为 `7beb74cc8873cd81f7ea65e28b7beb6e631e99e612dc01993d62c2f443ad7ab0`。新候选是已见最高本地比赛评分，距 50% 还有 2.9209 pp；待补评分退出码、归档 ZIP 并实物核验 checkpoint 后再更新已固化版本。

## Windows 执行与结果同步

B2 首次 Smoke 退出 1。天选未安装 Git，旧启动器在写 provenance 时执行了 `git rev-parse HEAD`，Python 训练尚未启动。保留原 `runs/rgbdt/mmd-r3-b2-rgb-1024-b4-60ep-seed1-smoke-logs/` 及其退出码。修复后从 Mac 随启动器同步可选的 HEAD 文件，Windows 直接读取；缺少有效 SHA 时记录 `git_head: null`。该 SHA 对应 Mac 同步时的基线提交，实际运行文件仍按现有 SHA-256 记录。

若三个 R3 脚本已经推送过，只需在 Mac 仓库根目录增量同步修复和 HEAD 文件。

```bash
git rev-parse --verify HEAD > runs/r3-source-commit.txt &&
  python3 sync_windows.py push --file run_mmd_r3_windows.ps1 --file runs/r3-source-commit.txt
```

在天选仓库目录重跑本次 B2 Smoke，输出后缀为 `-smoke-retry1`，日志后缀为 `-smoke-retry1-logs`。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_windows.ps1 -Experiment B2 -Mode Smoke -SmokeAttempt 2
```

如果后续另行启动正式 B2，使用相同的 `-SmokeAttempt 2`，使训练入口查验本次重试的退出码。

在 Mac 仓库根目录增量推送本轮改动。旧缓存通常已在天选。如果 Windows 报某个缓存缺失，用同一个命令的 `--file <仓库相对路径> --missing-only` 单独补齐，保留同名历史产物。

```bash
python3 sync_windows.py push \
  --file train_bt.py --file r3_evaluate.py --file run_mmd_r3_windows.ps1
```

从 Mac Terminal 登录 `ssh tianxuan`。在天选仓库的 PowerShell 7 中执行。先看 GPU 与现有任务再启动。计划任务沿用登录用户，SSH 可以断开，Windows 用户需保持登录。启动器只认 GPU PID 与 Python 进程的交集，以及正在运行的 MMD GPU 计划任务。桌面/图形客户端和未使用 GPU 的 Python 不阻挡，CPU Diagnose 可独立执行。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
nvidia-smi
Get-ScheduledTask -TaskName 'MMD-*' | Select-Object TaskName, State
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_windows.ps1 -Mode Diagnose
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_windows.ps1 -Experiment B2 -Mode Smoke
```

完成 smoke 后先检查 `runs/rgbdt/mmd-r3-b2-rgb-1024-b4-60ep-seed1-smoke-logs/exit_code.txt` 为 0。分两次执行下面命令，训练退出 0 后再执行 Score。R0 和 R1 使用同一命令，将 `B2` 改为对应 ID，各自先运行 Smoke。已有同名目录时脚本退出，以保护已完成和失败的试验产物。启动阶段 GPU 预检失败，可在 GPU 自然空闲后重新启动原命令。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_windows.ps1 -Experiment B2 -Mode Train
# 训练结束并检查退出码为 0 后执行。
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_windows.ps1 -Experiment B2 -Mode Score
```

在 Windows 查询退出码、状态。训练和评分的日志位置由启动器返回，进度条写入 stdout 文件。详细日志通过增量拉回阅读。

```powershell
Get-ScheduledTask -TaskName 'MMD-mmd-r3-*' | Select-Object TaskName, State
Get-ChildItem runs/rgbdt/*r3*-logs/exit_code.txt, runs/val/*r3*-logs/exit_code.txt |
  ForEach-Object { [pscustomobject]@{ File = $_.FullName; ExitCode = Get-Content $_.FullName } }
```

Mac 拉回 B2 训练和评分原始产物。R0 替换为 `mmd-r3-r0-rgb-1024-b4-150ep-seed0`，R1 为 `mmd-r3-r1-rgb-1280-b4-150ep-seed0`。先拉日志或明确文件存在后按阶段拉取。

```bash
run=mmd-r3-b2-rgb-1024-b4-60ep-seed1
python3 sync_windows.py pull \
  --file "runs/rgbdt/$run/args.yaml" --file "runs/rgbdt/$run/results.csv" \
  --file "runs/rgbdt/$run/provenance.json" \
  --file "runs/rgbdt/$run-logs/provenance.json" \
  --file "runs/rgbdt/$run-logs/stdout.log" --file "runs/rgbdt/$run-logs/stderr.log" \
  --file "runs/rgbdt/$run-logs/exit_code.txt"
python3 sync_windows.py pull \
  --file "runs/val/$run/comparison.json" --file "runs/val/$run/six_control.zip" \
  --file "runs/val/$run/single.zip" --file "runs/val/$run/replace_b1024.zip" \
  --file "runs/val/$run/replacement_candidates.json.gz" \
  --file "runs/val/$run-logs/provenance.json" \
  --file "runs/val/$run-logs/stdout.log" --file "runs/val/$run-logs/stderr.log" \
  --file "runs/val/$run-logs/exit_code.txt"
diag=runs/val/mmd-r3-candidate-diagnostics
python3 sync_windows.py pull --file "$diag/comparison.json" \
  --file "$diag-logs/stdout.log" --file "$diag-logs/stderr.log" --file "$diag-logs/exit_code.txt"
```

如果评分成功且新模型需要固化，单独拉回 `runs/rgbdt/$run/weights/best.pt` 核对评分记录中的 SHA-256。复跑本地 D0 需使用一个新的输出目录，例如 `python -B r3_evaluate.py --cache-only --output runs/val/mmd-r3-cpu-cache-audit-repeat`。Mac 已通过 30 项仓库复用测试和合成覆盖、融合变化与序列三折测试。Windows PowerShell 7、GPU 和真实带标签评分仍待实际验证。
