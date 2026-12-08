# R12 DEIM增强接口修复与RF100轮接续

当前正式最佳V06=54.2%；V07=53.9%，不替换生产基准。本补丁不执行GPU操作，不改环境、共享Torch文件、官方源码或历史成果。

## 根因与修复

固定DEIM commit `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`的ConvertPILImage/ConvertBoxes仅实现旧`_transform`。torchvision0.22.1的真实Transform.forward调用`transform`，因此epoch0第一次ConvertPILImage触发基类NotImplementedError；之后ConvertBoxes同样会失败。不是OOM，不应降级模型。

新增r12_deim_transforms.py，仅给这两个DEIM类绑定旧方法到新接口；同类PadToSize绑定make_params/transform，并适配get_size和fill字典的others键。PadToSize不在冻结增强链中，但旧参数接口问题一并明确修复。Mosaic/Compose使用自有forward，RandomIoUCrop沿用原生参数生成接口，不改概率或算法。完整固定增强链已审查，未删除任何增强。生产runtime先验证官方源码，再安装内存适配；Windows spawn worker通过顶层worker_init_fn再次安装，不覆盖Torch已有随机种子。

本地30项CPU回归通过；zsh语法与git diff --check通过。本地回归通过真实官方0.22.1 Transform.forward复现两个converter错误并验证修复后的像素/框数值；参数生成、填充、worker安装、严格身份、真实官方YAML合并及接续边界均有回归。Mac没有目标Windows环境和真实数据，本地回归不代表Windows实际数据验收。PowerShell回归需Windows执行。

## RF正式预算100轮

所有入口读取同一mmd_r12_rfdetr.json，顶层与train.epochs均100。官方module_model.configure_optimizers根据实际总optimizer steps计算managed cosine；warmup仍2轮，cosine覆盖其后98轮，min_factor仍.1。不存在固定第60轮完成降幅再追加40轮低学习率的情况。官方函数的真实CPU回归检查第60轮仍处于衰减途中、第100轮到.1及scheduler恢复状态。

eval_interval仍10，共10次正式验证；最终固定epoch100 EMA，不按H600挑checkpoint。last.ckpt仍每个epoch保存完整恢复状态；checkpoint_interval由61改101，维持“正式预算内不额外积累interval全状态归档”的磁盘策略。优化器、EMA、scaler、loops、scheduler和源码/数据/配方身份检查不变。Smoke也使用完整100轮调度，在epoch1暂停、恢复到epoch2再暂停并导出24图，不把短Smoke当2轮调度。旧60轮checkpoint/准入不会被冒认为100轮兼容。RFOnly与完整Queue共享同一配方。

纯正式训练时间现在为100×DEIM实测每轮秒数+100×RF实测每轮秒数，另加10次RF验证、导出、Smoke和CPU评分。RF训练部分较60轮约增67%，实际耗时仍需CUDA Smoke。20小时只是资源估算，调度器无执行时限，健康训练允许顺延。

## 推送与Windows CPU实际验收

Mac项目根目录：

```zsh
zsh ./r12_transform_push.zsh
```

Windows当前用户终端、项目根目录：

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -File .\tests\test_r12_rf_only.ps1
if ($LASTEXITCODE -ne 0) { throw 'PowerShell regression failed' }
& .\.r11-envs\deim\Scripts\python.exe -m unittest tests.test_r12_deim_transforms tests.test_r12_deim_data_check tests.test_r12_deim_recover
if ($LASTEXITCODE -ne 0) { throw 'CPU regression failed' }
$check = "runs/val/r12-deim-data-check-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory $check | Out-Null
& .\.r11-envs\deim\Scripts\python.exe .\r12_deim_data_check.py --profile L-1024-b2 --output "$check/data" 1> "$check/stdout.log" 2> "$check/stderr.log"
$checkExit = $LASTEXITCODE
Set-Content "$check/exit_code.txt" $checkExit -Encoding ascii
if ($checkExit -ne 0) { throw "Actual data check failed: $check/stderr.log" }
Get-Content "$check/data/report.json" -Raw
```

实际验收使用原Train1400/H600、全部增强、epoch0/3/4/49/50/87/88/99、Mosaic/MixUp四分支、真实collate及spawn双worker的train/val各2批；验证图像/框/类别契约。验收进程及子进程屏蔽GPU可见性，训练进程不受影响。必须exit0、passed=true、CUDA_initialized=false，不能以loader构造成功替代。详细协议见MMD_R12_data_check.md。

## 保留失败记录并准备接续

不要对201052直接-Resume：增强适配、启动器及RF100轮预算改变了严格身份。以下CPU命令验证真实失败traceback、进程已清理、没有意外checkpoint、继承的RT原始缓存/评分/源码哈希，再创建新prepared接续Job。保留201052、原194144和旧Smoke目录，归档旧固定preflight目录，复用两项RT成功阶段。

```powershell
$next = Get-Date -Format yyyyMMdd-HHmmss
& .\.r11-envs\deim\Scripts\python.exe .\r12_deim_recover.py --source-job 20261127-201052 --new-job $next --failure transform-api
if ($LASTEXITCODE -ne 0) { throw 'Successor preparation failed; preserve evidence' }
```

CPU验收通过后，下面是用户手动启动的独立DEIM CUDA验收：真实epoch1→checkpoint恢复→epoch2→24图候选、优化器/EMA推进及显存门槛。成功后Queue复用其匹配准入，不重复Smoke。

```powershell
$smoke = Get-Date -Format yyyyMMdd-HHmmss
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode DEIMSmoke -JobId $smoke -AfterR10JobId 20261127-082551
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $smoke
```

独立Smoke成功退出后，启动已prepared接续Job：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $next -Resume
```

也可在CPU验收通过并准备接续后，直接执行上述Queue命令；其冻结AutoAdmit会完成相同Smoke及RF独立准入，然后正式训练，不必另外启动DEIMSmoke。无论哪种方式，均不重跑RT TTA或V07。后台计划任务沿用当前用户Limited Principal、GPU互斥和断线继续机制。

## DEIM未通过时独立RF路径

若实际CPU数据验收仍失败，保留日志，先启动RFOnly新Job；它不做DEIM preflight或训练，也不运行TTA。已有预训练合规准入仍必须满足。一次启动自动执行RF真实save/resume/export Smoke、首个通过显存门槛的正式100轮、H600导出与评分；Python API错误不判OOM，不静默降级。

```powershell
$rfJob = Get-Date -Format yyyyMMdd-HHmmss
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode RFOnly -JobId $rfJob -AfterR10JobId 20261127-082551
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $rfJob
# 仅独立RF Smoke（若希望先审查，不同时启动RFOnly）：
# pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode RFSmoke -AfterR10JobId 20261127-082551
```

二选一：RFOnly完成正式训练后，不再启动含RF正式阶段的完整Queue，避免重复训练；DEIM修复后的独立训练沿用R11 DEIMSmoke/DEIMTrain入口。不同时手动启动两条实验链。

## 监控、停止、拉回

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $next
Get-Content "runs/val/mmd-r12-jobs/job-$next/status.json" -Raw
Get-ChildItem "runs/val/mmd-r12-jobs/job-$next" -Recurse -Filter stderr.log | Sort-Object LastWriteTime | Select-Object -Last 3 FullName,LastWriteTime
nvidia-smi
# 需要用户协作停止时：
# pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Stop -JobId $next
```

Mac替换实际新JobId，精确拉回证据，不拉checkpoint或重新计算成果：

```zsh
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-jobs/job-YYYYMMDD-HHMMSS' runs/val/mmd-r12-jobs/
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/r12-deim-data-check-YYYYMMDD-HHMMSS' runs/val/
```

本地未读取到这次Windows203038完整原始目录，不声称已实机修复。接续工具在Windows核对实际原始记录，任何不符合已识别故障的情况都明确失败，不改历史manifest、不伪造身份。
