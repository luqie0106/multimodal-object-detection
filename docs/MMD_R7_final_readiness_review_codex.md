# MMD R7 夜间正式队列最终独立准入审查

审查日期：2026-11-25（JST）。审查对象：当前 Mac 工作树及已拉回的原始证据。

## 结论：GO WITH RISKS

**允许用户手动启动冻结队列。未发现必须在今晚启动前修复的训练精度或队列阻断问题。** checkpoint 精度修复有效；修复后的 R1-full `214539` 和 RT-DETR `215359` 均有真实 CUDA 计划中断、恢复和成功退出证据，且本地代码身份匹配。

存在一项明确不符合预期的启动器实现：注册表补丁无条件吞掉查询异常，不能声称它“只处理值不存在”。该字段仅用于环境快照，不参与准入或恢复控制，因此列为非阻断缺陷，允许今晚运行。不要为了修饰这一字段临时修改已冻结启动器；修改会改变 R1 Smoke 身份。

本次没有访问 SSH、Git remote，没有启动训练、GPU 推理或评分，没有修改训练代码。只新增本报告。无法独立确认远端此刻的代码、权重、空闲状态、磁盘或电源；这些限制本身不构成 NO-GO。

## 1. Checkpoint 修复和恢复语义

直接审查 `train_bt.py:save_resumable_checkpoint`、实际工作树 diff、证据目录中的修复 diff、R1/RT-DETR 子类以及 Ultralytics 加载实现。

- 保存 EMA 为 `deepcopy(unwrap_model(trainer.ema.ema))`；optimizer 为 `deepcopy(trainer.optimizer.state_dict())`。两处旧 FP16 转换均已移除，没有 clamp、数值填补或静默修正。
- `torch.save` / `torch.load` 保留 dtype 与张量值。加载路径 `ultralytics/nn/tasks.py:load_checkpoint` 转为 FP32；`trainer._load_checkpoint_state` 加载 optimizer/scaler，并将 EMA 的 FP32 state_dict 加载至 EMA。原 FP32 状态不会再次被量化。
- R1 `FullTrainer` 与 RT-DETR `CandidateTrainer` 均重写 `save_model` 调用该共享函数；重写 `final_eval` 保留 resumable last.pt。原生 `trainer.save_model` 以及 `Model.save` 中仍有 FP16 导出代码，但本队列保存路径不调用它们。
- epoch、best_fitness、EMA updates、optimizer、scaler、配方、指标和日志进入 payload；同文件系统临时文件、flush/fsync、replace 发布 checkpoint。检查器保留配方、数据、epoch、日志连续性与 EMA finite 检查，没有放宽。
- scheduler 没有单独保存 state_dict：按固定配方重建，恢复 optimizer 中 LR，设置 `scheduler.last_epoch = start_epoch - 1`。R1/RT 子类检查恢复的 epoch、LR、EMA updates 与 optimizer 非空；原始恢复日志符合这些条件。
- **恢复不是逐位复现训练轨迹。** payload 的 `model=None`，在线模型从 EMA 初始化，未保存独立在线参数、RNG 和数据加载器状态；不是恢复到中断前原始在线模型。此行为沿用 Ultralytics 语义，不是此次精度修复新增。精度修复保证已保存 EMA/optimizer 不再被 FP16 破坏，不承诺无中断等价。
- R1 通过 optimizer post-hook 统计实际 step；RT 的 `optimizer_updates` 实际写的是 EMA updates，AMP scaler 跳过 step 时仍可能增加，故不能将 RT 的 383→543 严格表述为实际应用了 160 次参数更新。

CPU 验证使用现有 `/Users/hualaiwu/.conda/envs/fusion/bin/python`，未安装依赖：

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python -m unittest discover -s tests -p test_bt_train.py
/Users/hualaiwu/.conda/envs/fusion/bin/python -m unittest discover -s tests -p 'test_r7_*.py'
```

**17 + 25 项全部通过。** 新测试用梯度 `1e-4` 产生约 `1e-11` 二阶矩，要求保存及 optimizer reload 后精确相等且仍大于 0；EMA BatchNorm running_var 设为 `1e5`，要求 FP32、finite 且精确等于原值。另在内存中换回旧保存函数执行该测试，得到预期的 1 failure、0 errors；直接 CPU 验证 FP16 的 `1e-11→0`、`1e5→inf`。未落盘修改源码。

首次误用系统 Python 3.14 的模块入口因缺 cv2 在导入时失败，随后改用上述现有 fusion 环境；不把导入失败记作通过，也不把本地 CPU 测试称作 CUDA 验证。

## 2. Windows 注册表补丁

`run_mmd_r7_windows.ps1:135` 实际为 `try { Get-ItemProperty ... -ErrorAction Stop } catch { $null }`。

**发现 R7-F01，非阻断缺陷：** 不仅正常缺值，权限拒绝、注册表 provider 故障等真实查询错误也被吞掉，最终写 `pending_file_rename=false`。若查询成功且值非空，则仍正确记 true；另外两个待重启键仍独立记录。该快照没有根据 pending 状态拒绝启动的逻辑，因此它从来不是强制待重启准入门。

`214227` 的失败归档与 `214539` 的 environment.json 支持缺值修复后的真实运行，但不能证明异常分类正确。后续应只捕获已识别的缺值异常，其他异常透明上抛或明确记录未知；今晚无需因此重跑训练 Smoke。Mac 无 pwsh，本次未执行真实注册表故障注入。

## 3. 四组 Smoke 的原始证据

直接读取 `runs/rgbdt/*-smoke/results.csv`、已保存 job 的 stdout/stderr、退出码、checkpoint inspector 输出、success marker、validation.json、preview/report.json 和 telemetry.csv。未读取其他 Agent 的独立研究结论作为准入依据。

| 项目 | R1 修复前 190724 | R1 修复后 214539 | RT AMP 修复前 205247 | RT AMP 修复后 215359 |
|---|---|---|---|---|
| 本地 job 完整日志 / 总退出码 | 未找到 / 无法独立复核 | 有 / 0 | 有 / 0 | 有 / 0 |
| 两次训练退出码 | 未找到 | 75 / 75 | 75 / 75 | 75 / 75 |
| 两次 checkpoint 检查退出码 | 未找到 | 0 / 0 | 0 / 0 | 0 / 0 |
| CSV epoch | 1→2 | 1→2 | 1→2 | 1→2 |
| EMA updates | 375→584 | 375→584 | 383→543 | 383→543 |
| R1 实际 optimizer steps | 368→577 | 368→577 | 见上节计数限制 | 见上节计数限制 |
| EMA / optimizer 保存 dtype | FP16 / FP16 | FP32 / FP32 | FP16 / FP16 | FP32 / FP32 |
| exp_avg_sq 零值占比 | 0.65594% | 0% | 44.89321% | 0.75579% |
| exp_avg 非零且 exp_avg_sq 为零，占全部参数 | 0.64908% | 0% | 41.50926% | 0% |
| EMA 非有限张量 | 0 | 0 | 0 | 0 |
| finite running_var 最大值 | 9.84375 | 9.609269 | 2692.0 | 2929.077393 |
| checkpoint 字节数 | 57,104,675 | 113,758,435 | 198,057,194 | 395,175,530 |
| CSV 累计时间 s，epoch1 / epoch2 | 119.152 / 243.020 | 126.213 / 249.240 | 227.781 / 446.525 | 222.996 / 437.451 |

上述 dtype、矩统计、EMA 范围和文件大小来自 `docs/evidence/r7_checkpoint_precision/{pre_fix_stats,post_fix_stats}.json`。已独立审查生成脚本 `ckpt_stats.py` 的分母与 finite 统计逻辑，但 **本地未带这些 Smoke 权重，不能重新 torch.load 核算**。这是保存的 checkpoint 扫描证据，不伪称本次直接检查过权重。扫描只给 running_var 的 finite 最大值，不提供 EMA 全体张量 min/max。

R1 修复前仅能直接核查 CSV 和扫描 JSON，不能把缺失的 `190724` job 日志称为已完整复核。该历史对照缺口不影响当前 `214539` 的准入。

| loss 顺序 | 修复前 epoch1 | 修复后 epoch1 | 修复前恢复 epoch2 | 修复后恢复 epoch2 |
|---|---|---|---|---|
| R1 box / cls / dfl | 1.56097 / 2.92580 / 1.34936 | 1.56097 / 2.92580 / 1.34936 | 1.64825 / 1.85413 / 1.40577 | 1.64584 / 1.84901 / 1.42223 |
| RT giou / cls / l1 | 1.23157 / 6.20587 / 0.51560 | 1.24998 / 6.24011 / 0.52687 | 1.98002 / 0.46187 / 6.59807 | 0.65258 / 0.80695 / 0.18715 |

RT 修复前后均完成 H600 600 图验证及 24 图候选导出；验证/导出退出码均为 0，checkpoint 摘要在 inspector、验证报告、导出报告和 success marker 间一致。H600 原生 mAP50–95 为 **0.0000181793 → 0.248240287**；导出耗时 **4.191 → 4.107 s**。不把两轮原生验证等同正式比赛成绩。

RT 日志的轮墙钟为 229.8 / 220.1 → 225.0 / 216.5 s，peak reserved 为 3968 / 4136 → 3968 / 4138 MiB。修复后 R1 的 BT 日志为 127.7 / 124.1 s，reserved 4600 / 4642 MiB，allocated 4241 / 4242 MiB；进程记录均 CleanupOk=true、清理后活跃进程=0。

R1 修复后 Commit 最高 27206.9 / 48420.8 MiB，约 56.2%；RT 修复后采样最高 52.2%。RT telemetry 保留一次 CIM 超时诊断，后续重试获得有效 Commit；因此“没有任何 Commit 查询错误”不准确，但无耗尽/准入失败证据。RT 不保存独立 process.json，清理成功以 launcher 在 CleanupOk 为 false 时必抛错且最终退出 0 的控制流佐证。

**保存耗时未单独测量。** checkpoint 约翻倍，整轮耗时未见明显恶化；不能由此断言保存成本为零。各配置只有一次前后样本，EMA 与 optimizer 保存精度同时改变，且 RT 第一轮本身也有波动，不能把 loss 或 AP 的变化单独归因于二阶矩下溢。

R1 两轮 Smoke 的 val 列全零且 candidate_export=not_started 符合设计：完整 150 轮才验证 H600，两轮不执行 R1 候选导出。不能把 R1 两轮 Smoke 描述为完成了 H600 验证。

## 4. Smoke 身份和夜间队列

按 PowerShell 的实际文件顺序与 Windows 路径字符串在本地重算身份：

- R1 `214539` code_digest **0f466f78167ba3380dbe53d0cce0c9b7d4f9e1916695a179699328539308a455**，与当前本地源码/启动器/共享适配器/split 匹配。权重登记 SHA256 为 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`。
- RT `215359` 的 **21 个身份分量全部匹配本地文件**，包含实际预训练权重和 AMP JSON；config SHA256 为 `206ff385b4418fffff6be656f96e8259c41f26ba3da72d0642e0a0b67890e4e0`。
- RT `205247` 与当前身份仅 train_bt.py 分量不同，旧标记不符合配置化 Night 的严格身份检查。未绕过哈希。无配置旧路由存在忽略 launcher 首分量的兼容逻辑，今晚明确带 `-Config`，不进入该分支。
- R1 Smoke checkpoint 当前远端是否仍存在且摘要匹配，只能由 R1 启动时 Assert-SmokePassed 实时验证；本地没有 Smoke 权重，未替代该检查。

正常成功路径：**R1-full 2000 图 / 1280 / b4 / 150 epochs → RT-DETR-L 1400 图 / 1024 / b2 / AMP / 100 epochs → holdout 候选导出 → 固定槽位评分 → F2 H600**。

`run_mmd_r7_rtdetr_windows.ps1` 顺序等待 R1 子进程；R1 自持共享 mutex，交还后 RT 重新获取；Python 作业使用独立 Windows Job Object，结束时清理整个进程树，清理失败停止队列。阶段之间检查 GPU/Commit 健康；stdout/stderr 分离到文件，没有向 SSH 渲染训练进度。

每个训练最多一次合格 checkpoint 自动恢复，保持 batch、imgsz、AMP、日程。OOM/Commit/native crash/GPU unavailable 只在健康恢复且 checkpoint 合格后重试；共享故障终止。一般 Python 错误不盲目重试。R1 局部 FAILED 且资源健康时可以继续 RT；此时最终非零且不执行 F2。RT 局部失败但 R1 成功、资源健康时仍可执行 F2；导出/评分抛错则进入外层失败处理。故阶段状态应分开看，不能只看末条日志。

`ExecutionTimeLimit=TimeSpan.Zero`，训练 `time=None`，未传 DeadlineUtc；估时与 Estimates 不参与硬截止。16–22 h 不是超时限制。新 Smoke 外推 R1 约 5.2 h、RT 约 6 h，12–14 h 总估计只作参考，允许继续运行。

Stop 写入顶层和 R1 stop.requested，在训练/验证/采集边界退出；保留上一完整 epoch checkpoint，可能损失本轮未保存进度。**再次运行 Night 会创建新 Job，不会自动续接手动停止的旧 Job**；已有“一次恢复”是同一次队列内的故障恢复。CPU 评分阶段未逐批检查 stop，可能等当前评分结束后才返回。

输出均在新 R7 run/job/cache 目录；冻结 F1 文件作为输入读取，Night 没有覆盖 `submission/mmd-r4b-f1-v1-code.zip` 或正式提交文件的路径，没有比赛上传/提交动作。H600 对 R1-full 是训练集内诊断，不能作为独立泛化提分证据。

## 5. 手动执行命令

以下命令供用户在自己的 Mac 终端执行，本次未执行。保持 Windows 登录、接通电源。

启动：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -Config C:\Users\96451\projects\mmd\mmd_r7_rtdetr_b2_1024_amp.json'
```

记录输出 Job ID，以它替换下面 JOB_ID。SSH 断开不影响计划任务。

监控（只输出状态和 GPU 摘要）：

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Status -JobId JOB_ID; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader'
```

协作停止：

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Stop -JobId JOB_ID'
```

先拉状态（训练期间也可执行）：

```bash
job=JOB_ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/status.json"
```

全部成功后拉核心结果：

```bash
job=JOB_ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/status.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/exit_code.txt" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/queue.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/r1-full/queue.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/comparison.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/f2-h600-diagnostic/h600_diagnostic_only.json" \
  --file "runs/rgbdt/mmd-r7-r1-full-$job-r1-train/results.csv" \
  --file "runs/rgbdt/mmd-r7-r1-full-$job-r1-train/bt_complete.json" \
  --file "runs/rgbdt/mmd-r7-rtdetr-$job-night/results.csv" \
  --file "runs/rgbdt/mmd-r7-rtdetr-$job-night/r7_rtdetr_complete.json"
```

`--file` 要求文件存在；失败或尚未完成时先拉 status，再按其中阶段拉已有日志/exit_code，不照搬“全部成功”清单。

## 6. 剩余风险与后续假设

阻断性缺陷：本次未发现。

非阻断风险：R7-F01 注册表查询异常被吞；EMA 初始化在线模型而非完整轨迹恢复；RT attempted-step 计数；两轮未覆盖长训 AMP 收敛、末期验证显存、长期 Commit 波动；Smoke 权重未带回且远端实时状态无法独立验证。文档前部关于旧 FP16 状态/旧有效标记的描述应以后部精度修复章节及本次重算为准。

后续研究假设：连续不中断与中断恢复对照、EMA/optimizer 精度各自贡献、长期恢复后的最终 AP。它们不属于今晚准入的必要条件，不为此延迟正式训练。

## 7. 注册表修复后增量复核：Job 20261125-222128

本节更新此前注册表缺陷和 R1 有效身份；前文保留为历史审查记录。结论仍为 **GO WITH RISKS，允许手动启动**，R7-F01 已关闭，剩余为前述长训与恢复语义风险。

本次检查时所需材料已存在 Mac，无需重复 SSH 或重新传输。新增 Smoke 任务目录 24 个文件、对应训练目录 6 个、`docs/evidence/r7_registry_patch/` 4 个，共 34 个证据文件、565829 字节；另有已更新的 `docs/MMD_R7_execution_plan.md`，交接材料合计 35 个文件（不含本审查报告）。这些目录无模型权重，旧 Job 证据仍在；本次未改写原始证据。

实际源码使用 RegistryKey.GetValue 的默认缺值语义，没有 catch；打开键和读取权限等异常直接传播。回归脚本覆盖缺值、空值、有值、UnauthorizedAccessException 传播和真实注册表正常读取。已保存的天选执行输出为 PASS、exit code 0；本次未在 Mac 执行 PowerShell，也未制造真实权限故障。

独立核对新 Smoke：总退出码 0、state=completed；两次训练各 75、两次 checkpoint 检查各 0；四阶段 stderr 均为空，process.json 均 CleanupOk=true、清理后进程为 0、TimedOut=false。恢复起点 epoch2 / scheduler_last_epoch0，实际 optimizer steps 368→577，EMA updates 375→584，累计 fit 时间 123.264→241.060 s；loss 与上次修复后 R1 记录一致。

按启动器原顺序重算当前 R1 身份，得到 `e2ed61323f09bd14b8cd7f37ad71aaefb9ab02577595c3b2b2503d2a72999a69`，与 `222128/smoke_success.json` 一致。`sha256_local_vs_remote.txt` 的 18 项保存摘要全部与当前本地文件重算一致；归档测试脚本与 tests 下脚本字节相同。远端一致性来自该次已保存核对记录，不冒充本次远端实时核验。

当前有效标记为 R1 **222128**、RT-DETR **215359**；R1 启动器不在 RT 的身份列表中，此次注册表修复无需重跑 RT Smoke。启动、监控、停止及拉回命令沿用第 5 节。未执行 Night 或任何 GPU 作业。
