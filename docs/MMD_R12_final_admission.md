# R12 最终准入与夜间手动启动

正式最佳54.2%。本次仅修改RF checkpoint契约及分辨率；DEIM Large 1024/b2、训练100轮、Train1400/H600、优化器、评分配方不变。复用原Job20261127-205630的DEIM准入和其继承的Job20261127-194144 RT TTA，不重跑两者。

## 当前状态与根因边界

本地可确认旧校验硬编码`native_amp_scaling_state`，并在callback `on_save_checkpoint`中要求完整状态。本次改为Lightning MixedPrecision类名字段`MixedPrecision`，在最终`CheckpointIO.save_checkpoint`入口检查完整数值状态，然后原样委托既有Lightning CheckpointIO。metadata callback只写identity/telemetry；load callback检查完整已加载payload，`on_train_start`核对框架恢复后的optimizer moments、LR、scheduler、GradScaler、global_step。没有重新实现序列化或恢复。

模型、浮点buffer、EMA、optimizer仍要求FP32且有限。scheduler/GradScaler保留必要完整性检查。其余callback管理状态不做递归数值解释、不添加哨兵白名单。

**尚不能从当前本地证据断言本次异常由“时序”还是“旧字段名”主导。**Windows CPU验收直接读取实际安装的Lightning2.6.6源码（dump、restore、precision state_dict/load_state_dict），记录callback-save时precision是否已存在，运行真实RFDETREMACallback、BestModelCallback、两类ModelCheckpoint的保存→停止→加载→恢复→继续保存；使用真实CPU GradScaler和MixedPrecision，不初始化CUDA。以该输出确认实际契约，不把参考版本当实机证据。

本机没有Lightning/RF-DETR，SSH被沙箱拒绝；没有更改/安装Python依赖。Mac针对性20项测试：19通过、1项真实RF回调测试因未安装跳过。Windows实际CPU生命周期、PowerShell及CUDA尚待下面执行，不能标记为通过。

## 高分辨率配置

固定官方源码`f29e2a8bbb7cdcb8920bf74a335062f88a35046d`：`config.py:RFDETRMediumConfig`定义patch_size16、num_windows2；`detr.py`检查尺寸按32对齐；`ModelConfig._sync_pe_with_resolution`自动同步PE，`models/weights.py:interpolate_position_embeddings`处理预训练PE插值。

仅两个顺序候选：**M-1024-b2-a8 → M-768-b2-a8**。1024合法，PE64×64。调用官方配置自动同步，取消适配器显式覆盖PE。保持官方Medium预训练、batch2、累积8、AMP、100epochs及原训练策略。不做网格搜索。

仅CUDA_OOM/MEMORY_HEADROOM触发退回768；普通Python错误保留现场并停止，不降分辨率、不自动绕过RF。用户补充：先保留并修复问题，只有确认操作时间不足时才走DEIMOnly。

## 1. Mac增量推送

```zsh
cd /Users/hualaiwu/Documents/mmd
zsh ./r12_checkpoint_push.zsh
```

只推送该脚本显式清单；不改环境、共享hardlink payload、旧Job、DEIM权重或RT结果。推送前旧RF任务应已失败退出；不要向仍运行的任务覆盖源码。

## 2. Windows实际CPU验收

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -File .\run_mmd_r12_final_cpu.ps1
if ($LASTEXITCODE -ne 0) { throw 'CPU验收失败，先保留并修复；不要启动RF CUDA' }
```

日志：`runs/val/r12-final-cpu-时间戳/`；`lifecycle/framework.json`含实际保存/恢复源码、版本、来源hash；`lifecycle/lifecycle.json`含precision key、hook观察值、epoch1/epoch2 global_step和模型/buffer/EMA恢复核对结果。stdout/stderr/exit_code分开落盘。CPU两轮是8条合成数据，不读竞赛测试集、不跑真实RF backbone。

## 3. 准备新队列并手动启动

从原始已完整通过DEIM准入的205630迁移，不从215057等后续失败Job推断准入。旧3个源码hash及原RF配方hash重建原身份；其他共同代码/DEIM来源必须不变。现有恢复工具再次CPU inspect原DEIM完整checkpoint，核对24图预览和RT源/预测/cache/评分hash，创建新Job。原205630、213241、215057等全部失败记录保持原样。

```powershell
$night = Get-Date -Format yyyyMMdd-HHmmss
& .\.r11-envs\deim\Scripts\python.exe .\r12_rf_recover.py --source-job 20261127-205630 --new-job $night
if ($LASTEXITCODE -ne 0) { throw '旧准入核验失败；保留现场，先修复' }
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $night -Resume
if ($LASTEXITCODE -ne 0) { throw '计划任务启动失败' }
```

新plan清空旧rf_profile，采用1024→768的固定内存降级顺序。顺序：复用已有DEIM/RT证据→RF epoch1保存→恢复epoch2→24图候选导出→DEIM100轮→DEIM H600导出/评分→RF准入配置100轮→RF H600导出/评分→异构联合评分。两次Smoke训练进程预期退出75、导出0；最终epoch检查、AdamW/EMA/loop进度检查和512MiB显存余量门限不变。

没有健康训练运行时长上限，ScheduledTask ExecutionTimeLimit=0。任务启动立即返回，断SSH后继续。普通RF工程错误、或两个尺寸都未通过内存准入时，停止并保留失败供修复，不自动跳过；不要直接Resume源码已变的旧Job。

## 4. 监控、速度、显存与恢复状态

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $night
Get-Content "runs/val/mmd-r12-jobs/job-$night/status.json" -Raw
Get-Content "runs/val/mmd-r12-jobs/job-$night/stages.json" -Raw
nvidia-smi
# Smoke通过后，查看最终实际准入（profile可能为1024或768）：
Get-Content "runs/val/mmd-r12-jobs/job-$night/rf-admission.json" -Raw
```

`rf-admission.json.checkpoint`记录peak allocated/reserved、设备总显存、每轮seconds、累计耗时、global_step、optimizer_steps_max、ema_updates；同Job的`rf-*-epoch1.json`记录恢复前状态。各Stage目录telemetry.csv保留nvidia查询的实际占用/空闲及系统内存。不能把此前768的2GB/265秒当1024实测数据。

若失败，拉回该Job全部小型日志及CPU验收目录后针对性修复。停止仅在用户决定时协作请求：

```powershell
# pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Stop -JobId $night
```

## 5. 确认时间不足时的DEIMOnly

**此为手动止损入口，不在普通RF错误时自动使用。**确认RF队列已经退出、GPU释放后，使用新Job执行；不要与主Queue并行。仍复用205630的DEIM准入。

```powershell
$deimNight = Get-Date -Format yyyyMMdd-HHmmss
& .\.r11-envs\deim\Scripts\python.exe .\r12_rf_recover.py --source-job 20261127-205630 --new-job $deimNight --kind DEIMOnly
if ($LASTEXITCODE -ne 0) { throw 'DEIM原始准入核验失败' }
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode DEIMOnly -JobId $deimNight -Resume
if ($LASTEXITCODE -ne 0) { throw 'DEIM计划任务启动失败' }
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $deimNight
```

该入口只运行DEIM正式训练、候选导出和评分；不触发RF Smoke或RT TTA。若DEIM正式训练已经在其他Job启动/完成，不再运行本命令重训。

## 6. Mac拉回

替换实际ID（DEIMOnly则用deimNight）：

```zsh
cd /Users/hualaiwu/Documents/mmd
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/r12-final-cpu-YYYYMMDD-HHMMSS' runs/val/
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-jobs/job-YYYYMMDD-HHMMSS' runs/val/mmd-r12-jobs/
```

Job目录包含阶段日志、退出码、准入、候选和评分，不包含runs/rgbdt模型权重；不拉回整个训练目录。所有步骤由用户手动执行，Agent没有启动CUDA或正式训练。
