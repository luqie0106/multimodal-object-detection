# MMD R5-A：F1 受控替换评分

2026-11-25（JST）。冻结 F1 的历史原件记录本地 **49.8449%**、AP50 **74.4142%**、AP75 **54.5021%**、AP90 **17.4653%**。队长已确认冻结版本线上 **50.1%**。本轮 F1 复放与 A0～A5 评分待天选执行。[冻结配置](../mmd_r4b_frozen.json) · [历史评分原件](../runs/val/mmd-r4b-p0/scored-final-followup/comparison.json)

| 权重 | F1 通道与 WBF 权重 | 训练预算 |
|---|---|---:|
| a · 三模态 | a1024 0.5、a1152 0.5、a1024_flip 0.5 | 60 轮 |
| b · RGB | b1152 1、b1024_flip 1 | 60 轮 |
| r0 · RGB | **r0_1024 1** | 150 轮 |
| r1 · RGB | r1_1280 2、r1_1280_flip 1、r1_1536 1、r1_tiles_2x2 0.5 | 150 轮 |
| b2long · RGB | b2long_1024 1、b2long_1280 1 | 150 轮 |

六组都替换同一条 **r0_1024**，理由是 R0 与 A0 都是 RGB、YOLO11s P3/P4/P5、1024、seed 0，且该权重在 F1 中只有一个视图。A2–A4 放入同一槽位以测输入模态是否带来可比较的增量。F1 内已有的 60 轮 b 和 a 分别是历史 RGB 和三模态参照，它们的 1152、flip 或三路候选仍按冻结版本参与。候选源顺序、WBF 固定权重 / IoU .75 / avg、置信门槛 .001、类内 NMS .70、候选上限 1000、Top-100 与八位十进制 TXT 均沿用历史口径。

| 输出 | 解释 |
|---|---|
| F1 | 重放 12 路缓存，并核对历史原件的完整 120 个类×IoU AP 值 |
| F1-A0 − F1 | 60 轮 A0 替换 150 轮 R0 的工程效果，包含训练预算和数据配方差异 |
| F1-A1/A2/A3/A4 − F1-A0 | 同 60 轮、同槽、同推理配额下的技术增量 |
| F1-A5 − F1-A0 | 两个 seed 的同预算差，提供一次变异量级观察 |
| E300 A0–A5 | 六个实验自己的场景隔离比较，含 pre/post-NMS、Top-100、尺度覆盖、模态析因、场景配对区间 |

旧 600 中，452 张用于 R5-A Fit、64 张用于 Select，只有 84 张来自 E300。完整 600 分数用于复放和技术排查。84 张单列的结果仍继承 F1 历史选模，且只有 1 个 tricycle 和 4 个 ball GT。E300 的单模型比较用于检查 60 轮方向本身。作为长训练依据，优先看 E 的整体分数与机制信号，再核对同槽是否保有 AP75/AP90 及候选互补。A0 与成熟 R0 的落差单独报告。

所有历史成员直接读取原缓存，包含 R3 的八路和 R4-B 新增的四路。各模型从 `r5a_complete.json` 对应的 `best.pt` 读取，启动前核对完成轮数、配置/划分/权重哈希及输入文件，历史缓存校验失败即停止并报告路径。每个模型单进程采集 600∪300 共 816 张。若 E 缓存已有且通过校验，只前向 516 张。已成功发布的缓存可在重新启动后复用。输出 `results/comparison.json`、每例的 `results.zip`、单槽诊断、候选数和 IoU .50/.75/.90 一对一召回。E300 报告另在 `scene-e/comparison.json`。

## 启动、监控、拉回

在 Mac 推送评分及 R6 的增量。天选上继续使用现有项目安装、数据及 R4-B 历史缓存。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file r5a_f1_replacement.py --file run_mmd_r5a_f1_windows.ps1 \
  --file r5a_collect_candidates.py --file r5a_evaluate.py \
  --file r6_train.py --file mmd_r6_experiments.json --file run_mmd_r6_windows.ps1
```

A4 结束后在天选 PowerShell 7 执行：

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Status
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_f1_windows.ps1 -Mode Start
```

也可在 Mac 直接发出启动命令：

```zsh
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -Command "Set-Location C:/Users/96451/projects/mmd; & ./run_mmd_r5a_f1_windows.ps1 -Mode Start"'
```

实时看阶段状态与两个分离日志。开启尾随前先运行状态命令，确认阶段日志已出现。Ctrl-C 只退出独立的日志查看。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_f1_windows.ps1 -Mode Status
$job = (Get-Content runs/val/mmd-r5a-f1/current-job.txt -Raw).Trim()
$stage = Get-Content "$job/status.json" -Raw | ConvertFrom-Json
Get-Content $stage.stderr -Tail 30
Get-Content $stage.stdout -Tail 25 -Wait
```

完成后在 Mac 拉回评分与 A4 的最小终态。进程退出 0 且两个报告均存在才视为整批完成。

```zsh
cd /Users/hualaiwu/Documents/mmd
pointer=runs/val/mmd-r5a-f1/current-job.txt
python3 sync_windows.py pull --file "$pointer"
job=$(tr -d '\r\n' < "$pointer")
python3 sync_windows.py pull \
  --file "$job/status.json" --file "$job/exit_code.txt" \
  --file "$job/results/comparison.json" --file "$job/scene-e/comparison.json" \
  --file runs/rgbdt/mmd-r5a-a4/args.yaml \
  --file runs/rgbdt/mmd-r5a-a4/results.csv \
  --file runs/rgbdt/mmd-r5a-a4/r5a_complete.json
```

如预检失败，先看 `$job/preflight/stderr.log`。若缺历史评分原件而原候选缓存仍在，可以用相同路径单独把本机已校验的 `runs/val/mmd-r4b-p0/scored-final-followup/comparison.json` 增量推到天选。若缺缓存，以本地备份或同一历史作业目录恢复报告所指路径后重新启动。预检不会触发历史模型推理。

现有 Windows 原件显示 R1 的 600 张 1024 前向约 24 秒。六组各跑最多 816 张，加上新结构、模态 I/O、原始候选采集和两个 CPU 评分阶段，暂留 **约 8–20 分钟**，以阶段日志实测为准。若 A4 完成标记或任一训练、历史缓存校验失败，先处理该条证据再正式评分。
