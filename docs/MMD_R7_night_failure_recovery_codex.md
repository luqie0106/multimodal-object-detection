# R7 Night 故障恢复与第二次提交准备

## 2026-11-26 第二次提交产物已就绪

Test Job `20261126-094847` 已完成必要推理、WBF及verify，最终project-version因上次推送漏掉`r4b_submission.py`而ImportError。现已仅在Mac补齐项目包并做真实独立归档验收；结果ZIP、manifest及旧失败记录保持字节不变。1000图、53740框，项目代码包297项。**不再重跑Test入口，也不运行RT。** 当前提交材料、根因、同步清单与仅CPU打包恢复命令以 [项目版本包恢复报告](MMD_R7_F2_project_version_recovery_codex.md) 为准；本文下方启动命令保留为历史。


更新：2026-11-26（JST）。最新优先级：**先手动运行 R1-full Test1000 推理并提交，获得平台分数后再恢复 RT-DETR 验收与训练**。本次未启动任何 GPU 任务或比赛提交，未访问 SSH/Git remote，未重训 R1-full。

## 结论与准入状态

- R1-full 的 CSV、两级退出码、完成标记及训练 stdout 支持完整完成 150 epochs。保留原 checkpoint。
- RT-DETR 首次 Night 参数构造有确定的空输出问题，已修复；Windows PowerShell 实际绑定回归尚未执行，不宣称实机验收通过。
- 新增 `-CompletedR1JobId 20261125-223518`，只验证已完成 R1，再启动新的 RT-DETR run。该路径与 Test1000 提交互不依赖。
- RT 启动器属于 Smoke 身份文件，修改后原配置 Smoke 身份不匹配。未改旧标记、未放宽比较；待未来单独运行必要的 Smoke。CPU 回归、Smoke、正式 Night 是三个独立操作。
- 第二次提交选用已预登记的 **F2-replace**：F1 的四路 R1 替换为全量 R1 同视图，其他八路、顺序、权重、WBF 不变。选择理由是受控替换和全量训练，不能用训练内 H600 分数证明泛化提分。

## 故障证据和最小修复

原始证据：`runs/val/mmd-r7-rtdetr-jobs/job-20261125-223518/{status,queue}.json`。总退出码 80；RT 行 `State=FAILED`、`Attempts=[]`、`Checkpoint=null`，开始与结束 Unix 时间均为 1795643880。说明异常发生在子进程结果记录前，与“PythonArgs 为 null”一致，并非 CUDA 训练失败。

调用链：`Invoke-R5AQueue -Run` → `Invoke-RTStage` → `Invoke-Stage` → `Invoke-R5AChildProcess` 的 mandatory `string[] PythonArgs` 绑定。首次没有 checkpoint，旧代码将空数组作为 `if` 分支的管道输出，赋值结果成为 `$null`；拼入公共参数后产生 null 元素。Smoke 的调用显式传入 `--interrupt-after-epoch` 等非空数组，未覆盖这个首次正式路径。

```diff
- $resume = if ($checkpoint) { @('--resume') } else { @() }
+ $resume = @()
+ if ($checkpoint) { $resume += '--resume' }
  $result = Invoke-RTStage $stage 'fit' $resume
```

这是修复数组构造源头，没有添加空值兜底或修改子进程参数契约。新增 PowerShell 回归直接抽取并执行启动器真实 Night `-Run` 回调、两个 stage 函数和实际队列策略，以具有相同 mandatory 参数的进程 stub 验证初次/恢复 argv、失败状态，并尝试复现旧表达式的绑定错误。**因本机无 pwsh，上述解释尚待此 Windows 回归实证确认。**

F2 为什么仍执行：旧控制流只要求 Night、R1 exit=0、总 code!=75，因此 RT 队列返回 80 后会跳过 RT 导出与固定槽位评分，继续 F2。F2 成功不覆盖非零总 code。实际 status 正是 RT FAILED、export/score not_started、F2 completed。新恢复模式要求前面阶段 code=0 才进入联合诊断；失败不会误报完成。

## 本次改动及验证

- `run_mmd_r7_rtdetr_windows.ps1`：修复 null 构造；新增已完成 R1 来源参数、校验与跳过训练分支；新 Job 不覆盖旧目录；复用旧 F2 候选；训练、导出、固定槽位成功后才联合评分。
- `r7_night_recovery.py`：CPU 校验原任务两级 exit=0、完成标记/权重 SHA、epoch149、optimizer19091、EMA/optimizer FP32 与有限性；联合诊断在 F2-replace/add 中只将原 r0_1024 槽替换为 RT 候选，保留权重。读取并附带原 F2 结果，不重复原评分。
- `run_mmd_r7_f2_windows.ps1`：独立 Test 路径在新增推理前校验 R1 checkpoint 和需要的旧 F1 缓存；输出即时阶段状态；ZIP 独立校验后自动生成项目版本包。与 RT Smoke/准入没有依赖。
- `r7_f2_code_package.py`：项目包包含新增校验入口，无权重、数据或缓存。
- `watch_mmd_r7_windows.ps1`：JOB、ERR、LOG、对齐最近五轮 CSV、GPU 功耗/显存/利用率监控。
- `r7_f2_runtime.py`、冻结 recipe、训练参数、FP32 保存代码、注册表异常处理均未改动，旧候选 runtime 身份不受本补丁改变。

本机现有 Anaconda Python：新增三项恢复/联合诊断/项目包测试通过；原 RT 生命周期、配置与 F2 recipe 十项通过，共 **13 项**。项目包测试实际生成并回读 285 项归档，确认包含校验器且无 `.pt`。联合诊断测试使用合成数据与 stub，不等同真实 WBF 验收。更广的 R7 suite 受本机缺少 `torch`、`ensemble_boxes` 限制，未安装依赖。`py_compile` 通过。Windows PowerShell 正式回调回归、注册表实机回归、修改后 Smoke、Test 启动器实机运行均待执行；没有伪造 PASS。

## R1-full 成果审查

原件：`runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/{args.yaml,results.csv,bt_complete.json}`；训练日志在旧 Night 的 `r1-full/train-attempt-1/`。

150 行 epoch 精确为 1…150，无缺轮/重复；CSV 全部数值有限，无 NaN/Inf。训练 stderr 为空，stdout 有 150 条 BT 轮记录，无训练数值异常。args：RGB、AdamW、1280、batch4、150ep、AMP、warmup3、val=false。

| 轮次 | 平均 box loss | 平均 cls loss | 平均 dfl loss | 平均日志轮耗时 s |
|---|---:|---:|---:|---:|
| 1–10 | 1.651201 | 1.817559 | 1.412387 | 105.90 |
| 11–50 | 1.333548 | 1.020623 | 1.200177 | 146.29 |
| 51–100 | 1.076471 | 0.683090 | 1.049705 | 195.41 |
| 101–140 | 0.907578 | 0.538031 | 0.972924 | 195.69 |
| 141–150 | 0.792149 | 0.434728 | 0.923214 | 196.80 |

epoch1 loss=1.56097/2.9258/1.34936，末轮=0.77929/0.42296/0.91786。总体收敛，初期增强/warmup 不保证逐轮单调。总时间26475.9s=7.3544h；训练 stdout 四舍五入为7.355h。CSV 累计时间差 min/median/max=103.77/195.10/210.90s。明显存在快慢两个阶段，但没有同步亮/熄屏事件和 telemetry，**不能把变化归因为熄屏或给出功耗差**。

学习率三组一致：epoch1=.000207917，epoch3=.000616339，epoch50=.000422875，epoch100=.000216625，epoch150=.000010375；符合 warmup 后下降。optimizer 368→19091，EMA375→19104，末轮 decay=.999828948。EMA 与 optimizer 相差13，AMP 跳过部分更新与此兼容；仅凭计数不证明具体每一步的原因，未将二者强制等同。

末轮 peak allocated/reserved=4613/5368MiB；第一轮4241/4600MiB。外层有24次 CIM 内存查询超时警告；训练仍完成，不能用这些警告代替资源采样。当前缺少 telemetry，无法审查实际 Commit/功率/利用率序列。

仅末轮验证非零：P=.93903、R=.92811、mAP50=.96196、mAP50–95=.77562。源码 `trainer.py` 在 final_epoch 即使 val=false 也验证，`FullTrainer.final_eval` 保留last.pt，符合该记录。**这600张参与训练，末轮指标不是独立验证分数。**

checkpoint 用户报告大小114019233 bytes；完成标记记录 SHA256 `74491deb4275695428215edb3361caa78f20271244d8c1deea3dc18ff4713d20`，与 F2 JSON 一致。完成标记文件本地 SHA 与 F2 的 training_complete 摘要匹配。未拉权重，不能声称独立检查过此权重实际张量精度/有限性；已有 Smoke 的 FP32 证据仅支持代码修复。新增 CPU verifier 会在 Windows 的 Test preflight 对这一份权重做实际检查并将元数据写入日志。

## H600 重叠与 F2 结果

本地固定1400/600名单均存在，原文件 SHA 与训练代码冻结摘要一致。按 `prepare_data(full=True)` 重建 Windows 绝对路径及 CRLF 字节，重建 train2000 SHA=`4ed689a02bf93dc3148d720e067036faf588955171ab3c215b29c3fe16ab304a`、val600 SHA=`eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`，**均与这次 bt_complete 标记精确相符**。按文件名核对 H600 与 Train2000 交集600/600。不是仅凭数据集名称推断，也未使用测试集训练/调参。

完整读取 `f2-h600-diagnostic/h600_diagnostic_only.json`。没有 RT-DETR 成员，不能称完整联合融合。

| 配置 | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % |
|---|---:|---:|---:|---:|---:|
| F1 | 49.844860 | 74.414228 | 54.502096 | 17.465311 | 5.917240 |
| F2-replace | 69.144870 | 90.388954 | 78.929021 | 34.329739 | 10.232800 |
| F2-add | 65.628203 | 87.865846 | 75.180191 | 30.250645 | 8.694868 |

相对F1为+19.300010/+15.783343pp，全部12类AP提高；replace高于add3.516666pp。只能说明训练内候选及融合行为，不证明平台会提高19pp，也不覆盖历史F1留出最佳或正式50.1%。

成员与权重：共同八路 `a1024(.5), b2long_1024(1), a1152(.5), b1152(1), b1024_flip(1), a1024_flip(.5), r0_1024(1), b2long_1280(1)`。F1旧四路 `r1_1280(2), r1_1280_flip(1), r1_1536(1), r1_tiles_2x2(.5)`；replace以`r1full_1280/r1full_1280_flip/r1full_1536/r1full_tiles_2x2`同权替换，add则追加，分别12/16成员。对应 checkpoint 为已完成全量R1，不是RT。

WBF stderr 有3472条独立 `UserWarning: Zero area box skipped:`，3472组不同坐标，全为零高度、没有零宽度。当前 `fuse` 把坐标裁到[0,1]，边界外框可裁成 y1=y2=0或1，再由 WBF跳过。source行 `warnings.warn(...)` 不重复计数。这些退化框无正面积，不能匹配正常GT；跳过机制未修改。没有候选逐图数据，无法给出占总输入框比例或按配置/类别的贡献；不能声称影响恰为0分，也不为消除警告修改冻结后处理。

## 立即下一步：第二次 Test1000 提交准备

**只准备命令，用户手动启动。无须先运行任何 RT 回归/Smoke。** 首次成功提交原件是 `runs/val/mmd-test1000-mmd-r4b-f1-v1/submission_manifest.json`：1000图、53349框、冻结配置 SHA `2fe5f5bfab8d43f7a5cfb6d5f6326aebdb4f5b730c806b62772ea1c5d5d5f3fd`。本次保留其 ZIP/TXT/manifest格式。旧有效候选在Windows `runs/val/mmd-test1000-candidates-v1/candidates`，本机没有该缓存；预检检查所需八路源记录、runtime、checkpoint、scope和字节摘要，缺失/变更即停止，不自动重采旧模型。

Mac 推送（不传权重/数据）：

```bash
python3 sync_windows.py push \
  --file run_mmd_r7_f2_windows.ps1 \
  --file r7_f2_runtime.py --file r7_f2_recipe.py --file r7_f2_v1.json \
  --file r7_f2_code_package.py --file r4b_submission.py --file r7_night_recovery.py \
  --file watch_mmd_r7_windows.ps1 \
  --file submission/mmd-r4b-f1-v1-code.zip
```

Windows PowerShell7 启动：下段仅寻找原 Test1000.zip，若候选不唯一则停止并列出路径，按实际文件设 `$testZip` 后重跑启动行。Mac原ZIP已确认在`/Users/hualaiwu/Downloads/Test1000.zip`，未假定Windows一定在Downloads。

```powershell
Set-Location C:\Users\96451\projects\mmd
$ErrorActionPreference='Stop'
$zipCandidates=@('.\Test1000.zip', '.\datasets\Test1000.zip', "$env:USERPROFILE\Downloads\Test1000.zip") |
    Where-Object { Test-Path -LiteralPath $_ } | ForEach-Object {(Get-Item -LiteralPath $_).FullName} | Select-Object -Unique
if (@($zipCandidates).Count -ne 1) { $zipCandidates; throw 'Set $testZip to the actual original Test1000.zip, then run the launcher line.' }
$testZip=@($zipCandidates)[0]
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_f2_windows.ps1 `
  -Mode Test -R1JobId 20261125-223518-r1 -Variant F2-replace -TestZip $testZip
```

启动器立即返回Job ID和日志路径，计划任务接管，SSH断开后工作继续；没有固定执行时限。阶段为 R1 CPU校验 → 八路旧F1缓存校验 → 四路R1-full新视图推理（有有效缓存则复用）→ WBF打包 → 独立回读校验 → 项目版本ZIP。**未生成任何真实第二次提交文件，必须等用户运行后才存在。**

Windows 监控（Ctrl+C退出监控不停止任务）：

```powershell
pwsh -NoProfile -File .\watch_mmd_r7_windows.ps1 -JobType F2
```

安全协作停止：`pwsh -NoProfile -File .\run_mmd_r7_f2_windows.ps1 -Mode Stop -JobId JOB_ID`。

输出位置（将JOB_ID换为启动器实际返回值）：

```text
runs/val/mmd-r7-f2/job-JOB_ID/F2-replace/results.zip
runs/val/mmd-r7-f2/job-JOB_ID/F2-replace/submission_manifest.json
runs/val/mmd-r7-f2/job-JOB_ID/F2-replace/test_ids.json
runs/val/mmd-r7-f2/job-JOB_ID/F2-replace/project_version.zip
```

Mac 拉回（先查看Status确认总退出码0；不拉权重）：

```bash
job=JOB_ID
base="runs/val/mmd-r7-f2/job-$job"
python3 sync_windows.py pull \
  --file "$base/status.json" --file "$base/exit_code.txt" \
  --file "$base/r1-checkpoint-check/stdout.log" \
  --file "$base/r1-checkpoint-check/stderr.log" \
  --file "$base/f1-cache-check/stdout.log" --file "$base/f1-cache-check/stderr.log" \
  --file "$base/collect/stdout.log" --file "$base/collect/stderr.log" \
  --file "$base/verify/stdout.log" --file "$base/verify/stderr.log" \
  --file "$base/project-version/stdout.log" --file "$base/project-version/stderr.log" \
  --file "$base/F2-replace/results.zip" \
  --file "$base/F2-replace/submission_manifest.json" \
  --file "$base/F2-replace/test_ids.json" \
  --file "$base/F2-replace/project_version.zip"
```

沿用首次成功提交方式：结果附件选 `results.zip`，另一个附件选 `submission_manifest.json`；平台项目新版本材料使用 `project_version.zip`。代码包不含权重；原checkpoint继续保留在Windows，若平台版本要求附权重，按manifest列出的成员SHA/path补充相应权重，不使用代码包中的说明替代实际权重。只做手动上传，平台真实成绩回来后再决定是否采用新版本。

## 后置：RT-DETR 三个独立执行步骤

此节暂缓，**不与Test1000绑定、不自动连跑**。配置仍为RT-DETR-L、1024、batch2、AMP、workers2、nbs16、100ep，FP32 checkpoint机制不变。

Mac单独推送：

```bash
python3 sync_windows.py push \
  --file run_mmd_r7_rtdetr_windows.ps1 --file r7_night_recovery.py \
  --file tests/test_r7_night_call.ps1 --file tests/test_r7_night_recovery.py \
  --file mmd_r7_rtdetr_b2_1024_amp.json --file watch_mmd_r7_windows.ps1
```

步骤1，Windows CPU回归（输出留文件，不启动GPU）：

```powershell
New-Item -ItemType Directory runs\val\r7-recovery-check -Force | Out-Null
pwsh -NoProfile -File tests\test_r7_night_call.ps1 1> runs\val\r7-recovery-check\stdout.log 2> runs\val\r7-recovery-check\stderr.log
$LASTEXITCODE
```

须实际退出0并看到PASS；失败则检查stderr并修复，不执行后续步骤。可另行运行现有 `tests/test_r7_windows_env_snapshot.ps1` 检查注册表异常传播；本补丁未改该函数。

步骤2，未来单独启动必要的身份更新Smoke（非正式训练）：

```powershell
pwsh -NoProfile -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Smoke -Config .\mmd_r7_rtdetr_b2_1024_amp.json
```

步骤3，未来CPU回归、Smoke分别验收成功后，用户单独启动正式续跑：

```powershell
pwsh -NoProfile -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -CompletedR1JobId 20261125-223518 -Config .\mmd_r7_rtdetr_b2_1024_amp.json
```

新Job不覆盖昨晚原件，不重训R1-full。监控：`pwsh -NoProfile -File .\watch_mmd_r7_windows.ps1 -JobType RTDETR`。后续拉回：

```bash
job=JOB_ID
base="runs/val/mmd-r7-rtdetr-jobs/job-$job"
python3 sync_windows.py pull \
  --file "$base/status.json" --file "$base/exit_code.txt" --file "$base/queue.json" \
  --file "$base/r1-full-verification/stdout.log" --file "$base/r1-full-verification/stderr.log" \
  --file "$base/train-attempt-1/stdout.log" --file "$base/train-attempt-1/stderr.log" \
  --file "$base/train-attempt-1/telemetry.csv" \
  --file "$base/candidate-export/report.json" \
  --file "$base/comparison.json" --file "$base/f2-joint.json" \
  --file "runs/rgbdt/mmd-r7-rtdetr-$job-night/results.csv"
```

## 研究终止与剩余边界

证据已足以选择受控Test1000实验，停止额外全局研究和权重搜索。下一决策依据是第二次平台分数，而非训练内H600。现阶段真正未完成事项：Windows回归、新Smoke、Test1000新增推理/打包实机运行、该full checkpoint实际FP32检查、功率/亮屏事件关联。前三者按上述分离步骤执行；checkpoint检查已放在Test preflight，不等待RT。若Test预检失败，仅定位对应输入/缓存问题，不回到R1训练。

如需补全资源时间序列，可独立增量拉回下列小文件，不作为第二次Test1000的前置条件；仍需亮/熄屏事件时间才能作因果比较：

```bash
python3 sync_windows.py pull \
  --file runs/val/mmd-r7-rtdetr-jobs/job-20261125-223518/baseline.json \
  --file runs/val/mmd-r7-rtdetr-jobs/job-20261125-223518/r1-full/environment.json \
  --file runs/val/mmd-r7-rtdetr-jobs/job-20261125-223518/r1-full/train-attempt-1/telemetry.csv
```
