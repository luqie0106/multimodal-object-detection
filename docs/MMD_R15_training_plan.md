# MMD R15：新架构100轮与弹性交付

## 冻结决策与当前执行

用户最新修订优先于最初60轮设想：**RF-DETR Large100 → DEIMv2 Large100**，均Train1400/H600，优先1024。次序须经CUDA Smoke确认。RF Medium Full仅条件性后续；不自动安排DEIM-D-FINE Full、RF1280、YOLO、seed重复或低收益消融。

当前正式最佳为用户报告 **V09 56.6%，13/111，提交2026-11-29 00:22**；V08→V09 +1.4 pp，首次→V09 +6.5 pp。近期58.2%，中期60%，后续65%/70%，截止2026-12-27。Windows检查时钟为2026-11-28 23:30 +08:00；执行日志保留实际机器时钟，平台时间按用户反馈记账。

V09冻结配方不改：Y十二路总3.5/RT2/DEIM2/RF Final4，三异构成员NMS .70，标准WBF .75。独立H600配方代理56.8599114%。

## RF Large：完整配方

机器配置：`mmd_r15_rf_large.json`；运行：`r15_rf.py`。复用 `.r12-envs/rfdetr` 的官方1.12.1、Torch2.7.1+cu128、Lightning2.6.6。

- **官方2026 Large** `RFDETRLargeConfig` / `rf-detr-large-2026.pth`，不是弃用的旧Large，也不是XL。
- Train1400/H600，RGB三通道、固定12类0–11；前向保留官方13输出槽，导出过滤保留槽12及零面积框。
- 1024，microbatch2，累积8，有效batch16；官方gradient checkpointing、FP16 AMP、FP32模型/AdamW/EMA可恢复状态。
- 100轮，AdamW lr1e-4 / encoder1.5e-4 / wd1e-4，2轮warmup，完整100轮cosine到0.1倍；不早停。
- 官方固定尺度训练增强；multi_scale/expanded_scales关闭，eval_batch1、workers2；每10轮原生验证，最终轮强制验证。
- 框架每轮`last.ckpt`；每25轮完整归档、原生Best EMA。官方归档使用零基epoch文件名，25/50/75/100对应24/49/74/99，最终以checkpoint内部epoch为准。
- Final100 EMA为主，Best为带H600选轮偏差的次要成果。
- 原生候选必须用官方validation PIL保比例resize/normalize、padding/mask及原生FP16 postprocessor；禁止旧普通predict接口替换已验收原生路径。

### 历史Medium曲线及预算理由

原始证据已取回 `runs/ops/r15-preparation/rf_medium_{metrics.csv,config.json,complete.json}`。原生EMA AP：10/30/50/60/80/100轮分别48.8203/52.8223/53.6363/53.3096/52.0512/52.0787%。train loss从50轮4.2987降至100轮3.5742，bbox与GIoU loss也下降。没有配置末段增强关闭；使用100轮cosine和EMA，不能归因于某个未经验证的增强突变。

该现象与泛化退化/过拟合相容，也可能包含调度、EMA及评估波动的影响；不能确定单一根因。新Large按最新授权充分训练100轮并保留中段，**不因Medium的Best50擅自截断Large**。Medium历史100轮9.11h、非验证轮约320秒、峰值reserved2668MiB，只作参考，Large按真实Smoke重估。

## 技术准入和队列契约

DEIMv2采用官方DINOv3-S/16+空间适配器Large、4层细化decoder，公开COCO初始化。官方68轮配方明确重定时为100轮：flat50、增强停止92、最后8轮低增强、matcher切换77，三轮warmup；保留官方ImageNet normalization/Mosaic/MixUp/CopyBlend与参数组。候选microbatch2/累积8/有效16：按官方参考batch32线性缩放global LR2.5e-4、DINO6.25e-6；官方batch缩放指导对应EMA.99995/warmups2000。若实测b2内存失败，只先尝试b1/a16并记录BN/增强差异，不直接降模型/分辨率。CPU数值迁移已通过且无需安装依赖；额外GPU探针覆盖epoch4/50/92增强阶段。

启动器 `run_mmd_r15_windows.ps1`，机器队列 `mmd_r15_queue.json`。逐任务：来源/数据/初始化检查 → 完整epoch1 → 从完整状态恢复epoch2 → 24图原生导出 → 双原生评分一致性 → 统一比赛预览评分 → 准入。

正式任务只接受配置和runtime哈希相同的准入。使用既有 `Local\MMD-R5A-GPU` 互斥、Job Object、计划任务，ExecutionTimeLimit=0；各工作负载stdout/stderr直接进入不同日志。健康训练无墙钟截止。单项失败保留原始错误、跳过依赖步骤；清理及资源恢复通过后才继续无依赖已准入任务。

停止/恢复不会更换模型初始化或重置日程。RF数值恢复沿用已验证Lightning路径，启动器额外归档`metrics.before-resume-*.csv`，防止官方CSV logger重建当前文件时丢失早期Best的验证依据；评分验收联合读取已归档曲线，成果目录一并保留。

正式任务完成后依次导出Final/Best完整H600、原生评分、统一评分与有限融合评价，然后进入下一模型。每个模型独立目录可拉回，含checkpoint、配置、候选及SHA、评分、日志、退出码和成果索引。完整checkpoint用同卷硬链接交付，避免重复占用磁盘。

## 评分协议（预先固定）

`r15_score.py`：原始GT、严格recall>的101点AP、固定12类、IoU.50:.05:.95、conf cutoff/top100沿用比赛口径。记录mAP50–95/AP50/AP75/AP90/AP95及逐类。

只保留单模raw、单模NMS.70，以及两项融合强对照：

1. V09独立代理新增新模型（RF w4，DEIMv2 w2）；其余权重不变。
2. 固定槽位替换（RF替旧RF4；DEIMv2替旧DEIM2）；NMS.70/WBF.75不变。

先重建V09并验收代理分数，不扫权重。Best明确选轮偏差；H600有历史反复选择及跨split共享场景，不能称新盲测。任何后续Train2000资产的H600仅健康/生产迁移验收，不参与独立排名或融合选权。Test1000不用于研究，不自动提交。

## 累计交付窗口

从首个正式训练实际开始计时。10–12h、20–22h、24–36h仅交付规划；实测Smoke后补预计完成点与任务ID。若完整训练未完成，交付已有25/50/75 checkpoint身份、原生验证曲线、loss/LR/EMA和健康记录。完整评分优先任务结束后做，不为窗口抢占或扰乱正在训练的GPU。

首轮实测初估（待DEIM恢复轮复核）：RF约324秒/训练轮，完整100轮含验证约9–10h；DEIM第一完整轮含600图原生验证及保存 **603.63秒**，低增强轮约10分钟。最高目标数128图的强增强探针耗时较高，不能直接冒称平均轮速；按阶段变化与温控留裕量，DEIM100暂估 **18–26h**，两项含逐项评分合计约 **28–37h**。

| 累计窗口 | 预计可交付 |
|---|---|
| 10–12h | RF Large100 Final/Best、完整H600原生/统一/两项固定融合评价；DEIM开始或初期曲线 |
| 20–22h | RF成果已独立可拉回；DEIM通常已有25/50档中的部分归档及原生验证曲线，具体以完成epoch为准 |
| 24–36h | DEIM50/75/100按实际进度；若100完成，立即输出完整独立评分；较慢情形顺延至36h以后 |

窗口附近优先拉取已落盘的原生曲线和固定归档；不强制抢占正式训练进行中间H600导出。Checkpoint轮数承诺是保存策略，不是预先保证在某个小时完成。

超过36h仍健康则继续当前100轮并自动顺延。两高优先模型评分前不自动填入低价值任务；提前完成后按独立单模/固定槽位实际收益决定后续全量对象。

## 命令约定

在Windows根目录 `C:\Users\96451\projects\mmd`：

```powershell
pwsh -NoProfile -File .\run_mmd_r15_windows.ps1 -Mode Status -JobId JOB
pwsh -NoProfile -File .\run_mmd_r15_windows.ps1 -Mode Stop -JobId JOB
# cooperative stop在epoch边界保存后结束；恢复保持原完整调度
pwsh -NoProfile -File .\run_mmd_r15_windows.ps1 -Mode Start -Kind Queue -JobId JOB -Resume
```

## 已登记执行队列及精确运维

正式队列Job **`20261129-003315`**，计划任务 **`MMD-R15-Queue`**；来源快照及机器配方：
`C:\Users\96451\projects\mmd\runs\val\mmd-r15-jobs\job-20261129-003315\{plan.json,launch.json,source\}`。

顺序：RF Large100（准入Job20261128-234914）→Final/Best导出/双评分/两融合对照→独立交付→DEIMv2 Large100（准入Job20261129-000712）→同样逐项评分交付。两项准入主退出0。每项执行前核对准入成功及runtime/config SHA；不存在缺准入自动训练。队列已于2026-11-29 00:33:15 +08:00启动，正式开始时间以`rf-large-1400-train`阶段记录为准。

**实际正式训练已确认**：RF阶段00:33:29 +08:00开始，00:34:49状态running、GPU99%、整卡3446MiB、60.25°C，原始记录 `runs/ops/r15-preparation/formal-start.txt`。首窗口对应11月29日约10:33–12:33，第二窗口20:33–22:33，第三窗口11月30日00:33–12:33（均+08:00）；实际推迟只影响交付进度，不改变100轮训练。

### Mac可直接执行

```zsh
# 队列状态，包含当前阶段；终态打印最终退出码
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r15_windows.ps1 -Mode Status -JobId 20261129-003315'

# 已完成epoch、原生验证曲线、checkpoint清单（只读，不加载模型）
ssh tianxuan 'C:/Users/96451/.conda/envs/fusion/python.exe C:/Users/96451/projects/mmd/r15_status.py --job-id 20261129-003315'

# 合作停止整个队列：当前训练完成当轮及保存后退出75，不启动后续模型
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r15_windows.ps1 -Mode Stop -JobId 20261129-003315'

# 上述任务已停止后恢复：沿用原配置/optimizer/EMA/scaler/scheduler/轮数
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r15_windows.ps1 -Mode Start -Kind Queue -JobId 20261129-003315 -Resume'

# 轻量训练曲线和最近完成epoch；不流式打印进度条
scp 'tianxuan:C:/Users/96451/projects/mmd/runs/rgbdt/mmd-r15-rf-large-1400-20261129-003315-queue/progress.json' runs/ops/r15-preparation/rf-large-progress.json
scp 'tianxuan:C:/Users/96451/projects/mmd/runs/rgbdt/mmd-r15-rf-large-1400-20261129-003315-queue/metrics.csv' runs/ops/r15-preparation/rf-large-metrics.csv

# 某一阶段status=completed且exit_code=0即可独立拉回；无需等待第二模型
mkdir -p runs/val/mmd-r15-jobs/job-20261129-003315
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400' runs/val/mmd-r15-jobs/job-20261129-003315/
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400' runs/val/mmd-r15-jobs/job-20261129-003315/

# 拉回后仅做字节/哈希验收，不在Mac重跑评分
python3 r15_verify_bundle.py runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400
python3 r15_verify_bundle.py runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400
```

两个阶段分别含`final/`、`best/`完整raw候选和原生评分，`final-score/`、`best-score/`统一/融合结果，`checkpoints/`、`evidence/{source,logs}/`、`artifact_index.json`、`status.json`、`exit_code.txt`。队列主日志：`job-20261129-003315/logs/<模型>-<阶段>-<时间>/{stdout.log,stderr.log,exit_code.txt,process.json,telemetry.jsonl}`；退出0后阶段索引记录全部交付文件SHA256。

如进程异常退出后没有checkpoint，保留该失败阶段并用新Job重新开始该独立模型；不把它称为断点恢复。若正式训练成功、后续导出/评分失败，Resume跳过已成功训练，从失败步骤恢复；不重复训练。`Stop`不杀健康进程；硬停计划任务只用于无法响应的故障，不能用来兑现交付窗口。
