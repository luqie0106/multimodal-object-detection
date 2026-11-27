# MMD R11 操作与验收

2026-11-27（JST）。当前正式最佳52.9%（版本05，F3+RT1400）。R10 RTfull 已通过真实 CUDA Smoke（用户确认），当前正式任务不变。本轮没有启动、停止或修改任何远端作业。

## Setup启动故障修复（20261127-130733）

根因：`ValidatePattern`不仅在命令行绑定时验证，也约束被标注参数变量的后续赋值。Setup/Prepare的可选`after_r10_job_id`与`profile`在plan中为空，Run反序列化后再赋值触发原正则失败；显式传入依赖仍会被plan覆盖。初始化原在try外，导致没有状态/日志/退出码。

修复：两个可选字符串允许空值或合法格式，GPU阶段仍强制非空RTfull依赖；Run的plan读取、源码身份核验、辅助脚本加载及mutex创建均移入异常记录范围。失败保存完整ErrorRecord/脚本堆栈、status.json和exit_code.txt。所有实验配方不变，Queue顺序改为RT TTA→DEIM-D-FINE→IR-only。

Mac精确补丁推送（无需重推权重或其他训练代码）：

```bash
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file run_mmd_r11_windows.ps1 \
  --file tests/test_r11_windows_runtime.ps1 \
  --file docs/MMD_R11_execution_plan.md
```

Mac发起Windows验收：

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\tests\test_r11_windows.ps1'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\tests\test_r11_windows_runtime.ps1'
```

回归测试用真实子pwsh执行真实Run脚本，仅在临时副本中替换进程边界，覆盖null/空plan、显式命令行被空plan覆盖、合法可选值、Prepare、缺GPU依赖和旧代码身份失败落盘，以及非法参数绑定。不会运行Python、安装包、访问网络、创建计划任务或初始化CUDA。Mac没有pwsh，当前未执行此项实机回归；应以Windows输出为准。

验收通过后，启动新Setup Job并查询状态：

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Setup'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Status'
```

保留旧Job `20261127-130733`的plan原件及所有前台失败记录，不对它更新身份、覆写或Resume；新Setup默认新时间戳。Setup只安装到`.r11-envs/deim`，不会改fusion；不依赖RTfull结束，也不会获取CUDA或启动GPU任务。当前RTfull `20261127-082551`保持原样。

如果后续实际发生下载故障，先按新Job的stderr识别具体URL/包，再在Mac下载该固定commit源码、官方权重或匹配Windows/Python/CUDA的wheel后精确推送。不得直接搬Mac编译wheel，不提前扩大网络排查或改fusion依赖。

## 1. Mac：增量推送

在项目目录运行：

```bash
cd /Users/hualaiwu/Documents/mmd
zsh r11_push.zsh
```

精确文件清单在 `r11_push.zsh`。只推 R11 新代码、测试、配置、文档，以及评分依赖的 R9 CPU 辅助代码和两个训练侧场景清单；不推权重、训练输出或整个仓库。R7/R10 和 Ultralytics 现有文件不在推送清单内，避免改动活跃任务源码。Windows 应已有 R7/R10 成熟运行时、冻结 `.e02-split`、Train2000 解压数据、F1 十二路 H600 缓存、RT1400 checkpoint/原始候选及 YOLO26 原始候选，缺少任一项应补齐原件，不重新推理或替代它。

## 2. Mac：通过 SSH 做 Windows CPU 环境准备

先运行 PowerShell 语法检查和 Python 测试，均不初始化 GPU。DEIM 源码集成测试需要下一步 Setup 下载的官方源码；此处先测其余四个模块。

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\tests\test_r11_windows.ps1'
ssh tianxuan 'pwsh -NoProfile -Command "Set-Location C:\Users\96451\projects\mmd; & C:\Users\96451\.conda\envs\fusion\python.exe -m unittest tests.test_r11_candidate_eval tests.test_r11_ir tests.test_r11_multimodal_diagnostics tests.test_r11_rt_views; exit $LASTEXITCODE"'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Setup'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Status'
```

Setup 是独立后台 CPU 安装任务。必须等待其 **最终退出码0** 后继续；状态命令可重复执行，不把“已启动”视为完成。独立 venv `.r11-envs/deim` 使用现有 fusion Python 创建，但 pip 只指向新解释器。安装 Torch2.7.1/cu128、torchvision0.22.1，官方其余 requirements，transformers4.51.3、numpy<2.3、Pillow、gdown5.2.0、ensemble-boxes1.0.9；保存 pip freeze/check 结果。不会升级 fusion。Setup 下载官方 L/M/S COCO checkpoint 并记录 SHA256；实际字节哈希必须由下载记录给出，本机尚无这些权重，不伪造预期哈希。

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Prepare'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Status'
```

Prepare 复制原始 IR 字节和标签到派生目录；将冻结 RGB1400/H600 标签转换为 COCO（0–11 类，原始像素 xywh），不修改原始标签。等最终退出码0，再执行：

```bash
ssh tianxuan 'pwsh -NoProfile -Command "Set-Location C:\Users\96451\projects\mmd; & C:\Users\96451\.conda\envs\fusion\python.exe -m unittest tests.test_r11_deim; exit $LASTEXITCODE"'
```

依赖安装或官方源码集成测试失败即停止，不在 fusion 里安装新架构依赖。Setup 失败重试时使用新 JobId（默认自动生成），保留旧日志；未注册下载临时文件必须先核查，不会静默覆盖。

## 3. Mac：用户手动启动下一队列

完成上述 CPU 准备后，可手动提交下列队列。它先等待 R10 **正式 Train** 作业的最终退出码0，再争用共享 GPU 锁；不会停止或修改 R10。默认绑定 R10 `current-job.txt` 指向的 Train Job，若指向 Smoke 则明确拒绝。

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Queue'
```

固定顺序：RT1400 翻转1024与高分1280导出 → 六组固定总权重CPU评分 → DEIM有限规模Smoke → 唯一准入规模100轮/导出/统一评分 → IR epoch1中断/恢复epoch2/24图 → IR60轮/导出/统一评分。RF-DETR 不在自动队列内。

DEIM Smoke顺序为 L1024/b2 → L1024/b1累积2 → M1024/b2 → M1024/b1累积2 → S1024/b2。仅 CUDA OOM 或峰值reserved距离设备总显存不足512MiB时降级；映射、恢复、非有限loss、依赖等错误立即失败。第一个通过者进入唯一正式训练，不做三规模完整训练。batch1不等价于batch2的BN与mixup，详见研究报告。

每个Smoke沿用正式日程，从epoch1保存后退出75，再恢复推进epoch2退出75，检查optimizer/EMA/调度/GradScaler和24图候选身份。正式训练由准入记录绑定代码、数据、配置和初始化。Smoke两次退出75是预期；整个Smoke任务成功退出码为0。

若希望逐阶段人工审查，而不自动衔接正式训练，在 Mac 分别运行下列命令；每条完成后检查 Status 的最终退出码再启动下一条：

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode RTViews'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode IRSmoke'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode IRTrain'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode DEIMSmoke'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode DEIMTrain'
```

不要同时启动整队列与这些单独GPU阶段。Queue会明确授权自动衔接IR及DEIM正式训练；本轮助手未执行任何启动命令。没有强制时间上限，健康训练允许顺延。

## 4. Mac：监控、协作停止、恢复

```bash
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Status'
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r11_windows.ps1 -Mode Stop'
```

Stop 写入R11自己的停止请求；训练/导出在批次或图像边界退出75，不影响R10。训练恢复使用最后完整epoch checkpoint，当前未提交epoch可能重算。CPU单次评分和环境安装的停止请求可能在子阶段退出后才响应，不能保证立即停止。

整队列恢复（默认取最近R11 JobId）：

```bash
ssh tianxuan 'pwsh -NoProfile -Command "Set-Location C:\Users\96451\projects\mmd; $j=(Get-Content runs\val\mmd-r11-jobs\current-job.txt -Raw).Trim(); & .\run_mmd_r11_windows.ps1 -Mode Queue -JobId $j -Resume"'
```

单独IRTrain/DEIMTrain恢复，把上面 `-Mode Queue` 改为该作业原Mode。Resume要求源代码身份一致；若因bug必须修改源代码，原Job拒绝恢复，先审查checkpoint身份并制定单独恢复操作，不能绕过身份门禁。正式训练完成后评分失败的恢复会检查完成checkpoint并跳过训练。

每个正式阶段只对已识别资源故障做一次恢复尝试；无法恢复就退出，保留原始失败。Smoke的计划中断已自动衔接；若在Smoke中途额外人为停止或异常退出，不保证Queue自动恢复到任意微批位置，应保留失败Job并以新的独立Smoke Job重新准入。对部分写入的候选/评分输出，先保存并检查残留，再决定重跑该CPU阶段，不自动删证据。两个计划任务不能同时持有共享GPU锁。

直接在 **Windows SSH PowerShell终端**操作时，先执行 `Set-Location C:\Users\96451\projects\mmd`，再运行 `pwsh -NoProfile -File .\run_mmd_r11_windows.ps1 -Mode Status` 等对应命令，无需嵌套 `ssh`。

## 5. Mac：批量拉回证据

R11 Job目录含原始候选、评分、各阶段stdout/stderr/exit_code、遥测和计划，不包含训练checkpoint。阶段完成或作业停止后拉回，避免读到正在更新的文件：

```bash
mkdir -p runs/val
scp -r tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r11-jobs runs/val/
python3 sync_windows.py pull --file weights/pretrained/deim/registry.json
```

训练checkpoint仍在 `runs/rgbdt/mmd-r11-*-<JobId>-{smoke,train}`；正式大权重不需要全部拉回。按需用下面命令仅拉回训练记录（sync_windows忽略权重，默认也不收JSON）：

```bash
python3 sync_windows.py pull
```

完整证据以Job目录内的准入记录、checkpoint检查输出、候选report、comparison.json以及environment下的freeze为索引；需要checkpoint张量做独立审查时，在训练停止后按已记录run精确拉取，不拉整个weights或datasets。

## 6. 当前验收边界

本地32项Python unittest通过；Windows PowerShell解析检查脚本已提供但本机没有pwsh，未执行。DEIM官方源码epoch函数已做CPU执行测试，但独立环境解析、所有官方模型实例化、公开权重头映射、Windows后台、8GB显存及真实CUDA保存/恢复均待实机门禁。此文档不宣称R11 CUDA已通过。
