# MMD R5-A 本地结果审阅

2026-11-25（JST）。`results.csv` 对应训练期间的 Select 验证曲线。E 集及比赛口径评分另见 [F1 受控替换](MMD_R5A_F1_replacement_review.md)。

## 当前状态快照

最新本地队列快照 `runs/val/mmd-r5a-job-20261124-222817-logs/status.json` 的 `updated_utc` 为 `2026-11-25T03:48:58.9780898Z`：队列状态为 `running`，当前组 A4、`current_epoch=43`，A0/A2/A1/A5/A3 已在其 `queue.json` 中记为 `SUCCESS`，A4 仍为 `RUNNING`。这只是该快照时刻的状态，不表示现在仍在运行或 A4 已完成。队列记录 A0、A2、A1、A5、A3 的子进程退出码均为 0、恢复次数为 0；未记录失败/恢复尝试。

| 组 | 本地曲线 | 行数 | 曲线最高 mAP50–95 | 最高轮 | 第 60 轮 mAP50–95 | 备注 |
|---|---|---:|---:|---:|---:|---|
| A0 | 有 | 60 | 0.25518 | 47 | 0.23068 | seed 0 |
| A1 | 有 | 60 | 0.25405 | 41 | 0.23945 | seed 0，P2 |
| A2 | 有 | 60 | 0.24918 | 47 | 0.24013 | seed 0，RGB+IR |
| A3 | 有 | 60 | 0.24103 | 45 | 0.22821 | seed 0，RGB+Depth |
| A4 | 无 | — | — | — | — | 快照中训练进行到 43 轮；本机没有该组 run 文件 |
| A5 | 有 | 60 | 0.27063 | 52 | 0.25897 | seed 1 |

以上峰值仅对已拉回 CSV 逐轮读取所得，供曲线核对，不是 E 评分或显著性结论。各组 `args.yaml` 声明 `epochs=60`、`batch=4`、`imgsz=1024`、`workers=2`、`amp=true`、`optimizer=AdamW`、`seed` 与预期相符；A0–A3/A5 均显示 `resume: false`。各组初始权重路径相同，为 Windows 上的 `weights\\pretrained\\yolo11s.pt`，但本机尚无 provenance 文件或训练日志来核对内容哈希、数据划分哈希、初始化迁移明细和实际优化器更新数。

## 收敛、成本与长训练候选

下表为原生 Select 百分数。Top 5 按 60 轮的单轮 mAP50–95 排序，末 15 轮标准差单位为百分点。队列墙钟含进程启动及训练收尾。

| 组 | 结构与输入合同 | 第 1 / 10 / 20 / 30 / 40 / 50 / 60 轮 | Top 5 均值 | 末 15 轮均值 ± SD | CSV 累计 / 队列墙钟 |
|---|---|---|---:|---:|---:|
| A0 | RGB，P3/P4/P5，seed 0 | 14.703 / 15.568 / 19.814 / 21.813 / 24.182 / 24.722 / 23.068 | 25.0546% | 24.0975 ± 0.7657 | 64.1 / 65.4 分 |
| A1 | RGB，加 stride-4 P2，seed 0 | 13.770 / 16.353 / 20.560 / 22.729 / 24.690 / 24.586 / 23.945 | 24.8834% | 24.3861 ± 0.2517 | 166.4 / 167.4 分 |
| A2 | RGB+IR，6 通道，seed 0 | 13.724 / 14.830 / 19.215 / 22.643 / 22.707 / 23.757 / 24.013 | 24.4722% | 23.8705 ± 0.5752 | 174.4 / 175.5 分 |
| A3 | RGB+Depth，4 通道，seed 0 | 13.559 / 15.784 / 19.909 / 22.168 / 23.365 / 23.024 / 22.821 | 23.7782% | 22.8519 ± 0.4671 | 134.6 / 135.4 分 |
| A4 | RGB+IR+Depth，7 通道，seed 0（合同） | 本机无曲线 | — | — | 43 轮快照滚动 218.4 秒/轮 |
| A5 | RGB，P3/P4/P5，seed 1 | 16.157 / 16.562 / 18.721 / 25.842 / 23.104 / 25.410 / 25.897 | 26.5186% | 25.4607 ± 0.8440 | 95.6 / 96.4 分 |

结构及模态合同交叉核对 [实验配置](../mmd_r5a_experiments.json)、[训练入口](../r5a_train.py) 与 [P2 模型](../ultralytics/cfg/models/multimodal/rgb-p2-yolo11.yaml)。各组 args 的 `model` 均是初始权重路径，实际迁移后的结构仍以远端 checkpoint 和原始 provenance 复核。

- A1 峰值较 A0 −0.113 pp、Top 5 −0.1712 pp，末 15 轮均值 +0.2886 pp、波动更小，墙钟约 2.56 倍。P2 是否值得长训取决于 E 的小目标高 IoU 覆盖及同槽收益。
- A2 峰值 −0.600 pp，A3 −1.415 pp。A2 末轮 +0.945 pp，A3 末轮 −0.247 pp，均与 A0 峰值比较方向或量级不同。先看 E 的模态互补及 A4 双模态增量，再决定延长哪组。
- A5 峰值 +1.545 pp、Top 5 +1.4640 pp。两个种子只给出一对观察，不能估计稳定的随机方差。A5 保留为长训练候选。A0 保留为同预算控制。A0/A5 的墙钟差也不归因于 seed。

## 配置与证据限制

- 本机只有 A0/A1/A2/A3/A5 的 `args.yaml` 与 `results.csv`，没有 `.pt` checkpoint、`r5a_provenance.json`、`r5a_optimizer.json`、`r5a_epochs.jsonl`、`r5a_complete.json`、原始 stdout/stderr、逐轮资源遥测或训练进程记录。队列退出码 0 加上 60 行 CSV 是完成的相互支持证据，但远端成功完成标记和对应 checkpoint 尚未拉回核验。
- A4 的唯一当前证据是队列状态快照；其原始输出、配置、CSV、checkpoint 和完成标记均未在本机。不可把它标为完成。
- `args.yaml` 中 `augmentations: []`，但也记录 `auto_augment: randaugment` 与 `erasing: 0.4`（Ultralytics 保存的其他配置字段）。仅凭 args 文件无法判定这些字段是否实际作用于检测训练，或是否与冻结配方完全一致；需结合原始启动日志、provenance 和运行时解析配置审阅。
- 本机没有 R5-A E 候选缓存或评分报告。当前曲线的 mAP 不能回答 A0–A5 在 E 上的对照问题；不能据此晋级、淘汰或比较模型。
- 不存在本地 current-job 指针文件，不能确认上述队列快照是否仍是远端最新版本。`status.json` 指向的 stage log 路径已在快照中记录，但其目录内容未出现在本机。

## 建议拉回的原始证据

在 Mac 项目目录执行。第一步刷新 current pointer，再按 pointer 拉回最新状态和队列；若 pointer 不存在，直接使用已知 job 路径并从 Windows 状态命令确认它仍是当前作业：

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py pull --file runs/val/mmd-r5a-job-current.txt
job=$(tr -d '\r\n' < runs/val/mmd-r5a-job-current.txt)
python3 sync_windows.py pull --file "$job/status.json" --file "$job/queue.json" --file "$job/job.log" --file "$job/exit_code.txt"
```

对该 job 的 `stage_logs` 中每个路径（A0、A2、A1、A5、A3、A4，以及若有的 `*-recovery-logs`），拉回训练原始日志和遥测：

```zsh
python3 sync_windows.py pull \
  --file runs/val/mmd-r5a-a0-trainserial-20261124-222821-logs/stdout.log \
  --file runs/val/mmd-r5a-a0-trainserial-20261124-222821-logs/stderr.log \
  --file runs/val/mmd-r5a-a0-trainserial-20261124-222821-logs/exit_code.txt \
  --file runs/val/mmd-r5a-a0-trainserial-20261124-222821-logs/process.json \
  --file runs/val/mmd-r5a-a0-trainserial-20261124-222821-logs/telemetry.csv
```

将例子中的 A0 路径替换为每个阶段实际路径。另从每组 `runs/rgbdt/mmd-r5a-aN/` 拉回 `args.yaml`、`results.csv`、`r5a_provenance.json`、`r5a_optimizer.json`、`r5a_epochs.jsonl`、`r5a_complete.json` 及 `weights/best.pt`、`weights/last.pt`（若需核 checkpoint）。A4 在完成前可以先拉回 args、曲线和 epoch 遥测，以便确认实时进度；完成后刷新状态并再拉一次终态文件。若存在恢复尝试，还需取回恢复 stage 的 `checkpoint.stdout.log`、`checkpoint.stderr.log`、`health.json`、`ntstatus.txt`（若生成），以及原目录下 checkpoint 与训练元数据。

当前实现说明中的通用拉回流程会收集队列、stage 日志以及 provenance/优化器/epoch/完成元数据；建议另外显式拉回两个 checkpoint 和 `process.json`，它们是本轮核实 checkpoint 身份与实际进程退出情况所需的证据。不要只依据 status 的进度字段代替原始日志和退出码文件。
