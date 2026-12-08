# MMD R8 执行计划

**今晚16小时串行扩展入口见第10节；第1–9节独立入口继续保留。16小时不是终止期限。**

2026-11-26（JST）。线上基准50.8%。本文件只交付命令，未执行同步、GPU、正式CPU评分或提交。

## 1. 顺序与硬门槛

1. 当前RT Job `20261126-101940`沿原队列运行到结束，不改文件/参数/任务状态，不抢GPU锁。
2. 原候选导出完成即可单独启动CPU E0；不依赖污染的F2联合评分结论。若原作业因后续F2工程步骤失败，E0仍可使用已成功训练/导出的有效材料；E1须等原作业退出并释放GPU锁。
3. 两组E1 Smoke必须分别成功退出0，且代码/初始化/checkpoint身份匹配；再由用户手动启动正式Train。新启动器不继承R1旧Smoke。
4. E1正式依次R0-full、B2Long-full，两个150轮完成后，用户手动启动F3。只导出三个新视图，保留原F2其余九路。
5. F3结果及项目版本包独立校验成功后，用户人工提交；不运行F3 H600作为泛化证据。

所有Windows命令在`C:\Users\96451\projects\mmd`下执行。也可从Mac使用下列SSH形式；启动器在后台计划任务执行并立即返回ID和日志，SSH断线不终止工作。不要通过SSH前台直接跑Python工作负载或stream训练日志。

## 2. 增量推送（Mac）

当前RT正在运行期间先保留此命令，建议原队列退出后执行，避免更新其共享源文件身份。没有下载/权重推送或整个运行目录同步。下列文件包括必要的共享依赖、测试及两份场景定义；`sync_windows.py`只传变化的文件。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 - <<'PY'
import subprocess, sys
files = [
 'r8_e0.py', 'r8_e1.py', 'r8_f3.py',
 'run_mmd_r8_e0_windows.ps1', 'run_mmd_r8_e1_windows.ps1', 'run_mmd_r8_f3_windows.ps1',
 'tests/test_r8_e0.py', 'tests/test_r8_e1.py', 'tests/test_r8_f3.py', 'tests/test_r8_e1_windows.ps1',
 'train_bt.py', 'multimodal_config.py', 'r5a_windows_process.ps1', 'r5a_windows_queue.ps1',
 'r7_night_recovery.py', 'run_mmd_r7_f2_windows.ps1',
 'r7_11m_complement.py', 'r7_f2_recipe.py', 'r7_f2_runtime.py', 'r7_f2_code_package.py', 'r7_f2_v1.json',
 'r4b_submission.py', 'r4b_collect_candidates.py', 'r4b_evaluate.py', 'mmd_r4b_frozen.json',
 'r5a_f1_replacement.py', 'r5a_collect_candidates.py', 'r5a_evaluate.py', 'r5a_train.py',
 'r5a_scene_split.py',
 'r4a_quality_geometry.py', 'r4a_scene_split.py', 'r3_evaluate.py', 'r3_long_eval.py',
 'bt1ab_candidate_eval.py', 'bt1ab_followup_eval.py',
 'e05_competition_eval.py', 'e06_inference_eval.py', 'make_results_zip.py', 'postproc_eval.py',
 'runs/val/mmd-r4a-scene-reviewed.json', 'runs/val/mmd-r4-claude-diagnostics/scene_lists.json',
 'docs/MMD_R8_final_cross_review_codex.md', 'docs/MMD_R8_execution_plan.md', 'docs/MMD_global_research_backlog.md',
]
subprocess.run([sys.executable, 'sync_windows.py', 'push',
                *[arg for name in files for arg in ('--file', name)]], check=True)
PY
```

前提是天选已经有R7正式任务的框架、固定split、训练数据、预训练YOLO11s、原F1代码归档和历史缓存。本批不会安装依赖或重建这些目录。若预检提示缺失，按具体缺失项补齐，不能删验收或重写sidecar来通过。

## 3. Windows CPU预检

在Windows PowerShell7执行：

```powershell
Set-Location C:\Users\96451\projects\mmd
$py='C:\Users\96451\.conda\envs\fusion\python.exe'
& $py -m unittest discover -s tests -p 'test_r8_*.py'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\test_r8_e1_windows.ps1
& $py r8_f3.py show-plan
```

这些仅运行合成CPU测试与配方展示。18项新增Python测试通过的本地证据不能代替本机PowerShell/CUDA验收。`show-plan`应输出12路，只有r0_1024、b2long_1024、b2long_1280为f3_full，权重均1。

## 4. E0 v2：同一RT导出，三个融合变体

Mac启动（只启动CPU，不调用GPU）：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e0_windows.ps1 -Mode Start -SourceJobId 20261126-101940'
```

记下返回的`EvaluationId`，以下以`E0_ID`代指该实际值。Windows查看：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_e0_windows.ps1 -Mode Status -EvaluationId E0_ID
Get-Content runs/val/mmd-r8-e0/job-E0_ID/stdout.log -Tail 12
Get-Content runs/val/mmd-r8-e0/job-E0_ID/stderr.log -Tail 30
```

Status只输出状态、日志位置和退出码；如需看工作日志，在Windows本机查看上述文件，不在SSH终端渲染进度条。

输入默认：原Job下`candidate-export/{candidates.json.gz,report.json}`，对应`status.rtdetr_run`的训练run，最新train-attempt的成功退出码。若最新attempt失败，不猜测应使用哪份checkpoint，先核对原Job；无需重新GPU导出以获得新增/替换变体。E0检查100轮last、1400/600、候选字节、类顺序及F1基准，输出三个变体的完整CPU报告到`comparison.json`。

默认200次场景块配对bootstrap，CPU耗时未实测，不承诺1–2h完成。E0进程限制OMP/MKL线程2；可以与E1共用主机，但若CPU/内存影响GPU吞吐，优先E1后再评分，不另开大量并行回放。

## 5. E1：两次Smoke和正式启动

**必须原RT整项任务退出且GPU空闲。** 先启动R0 Smoke：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Smoke -Experiment R0-full'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Status'
```

等该Smoke最终exit0，再运行B2Long Smoke：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Smoke -Experiment B2Long-full'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Status'
```

每个Smoke内部执行完整150轮调度的epoch1计划exit75、CPU检查、恢复epoch2计划exit75、再次CPU检查；整个Smoke验收成功才exit0并写`smoke_success.json`。不要把内部75误判为Smoke失败，也不能接受仅有一轮输出就继续。

两组Smoke均exit0后，手动启动正式队列：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Train'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_e1_windows.ps1 -Mode Status'
```

记下正式`E1_JOB`，不能用之前Smoke的ID。正式run：

- `runs/rgbdt/mmd-r8-e1-R0-full-E1_JOB-train`
- `runs/rgbdt/mmd-r8-e1-B2Long-full-E1_JOB-train`

日志：`runs/val/mmd-r8-e1-jobs/job-E1_JOB/{R0-full,B2Long-full}/train-attempt-N/{stdout.log,stderr.log,exit_code.txt,process.json}`。根目录有`queue.json/status.json/exit_code.txt`；健康检查/恢复检查按候选隔离。

Windows本机监控与可选安全停止：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_e1_windows.ps1 -Mode Status -JobId E1_JOB
Get-Content runs/rgbdt/mmd-r8-e1-R0-full-E1_JOB-train/results.csv -Tail 3
Get-Content runs/rgbdt/mmd-r8-e1-B2Long-full-E1_JOB-train/results.csv -Tail 3
# 仅在确需停止时手动运行：
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_e1_windows.ps1 -Mode Stop -JobId E1_JOB
```

共享队列对OOM/commit/native/GPU类故障，健康恢复且checkpoint/CSV/LR/EMA/optimizer验收通过后仅重试一次；Python配方/共享输入错误不盲重试。所有原attempt退出码保留。跨作业迁移进度不在本批新造机制，整个launcher被杀或人工停机后先核对原run，再制作原run恢复命令，不能以新Train ID冒充resume。

预算：历史R0/B2Long分别3.358/2.382h，按数据量粗缩放约4.8/3.4h；本批smoke实测优先。150轮、batch4、1024、seed0/1及优化器固定，不设健康训练墙钟终止。末轮H600只作训练内健康观察。

## 6. F3：三视图导出、融合、结果与项目版本包

两项E1完成后，Windows执行（替换两个占位值）：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_f3_windows.ps1 -Mode Start -E1JobId E1_JOB -TestZip 'C:\实际路径\Test1000.zip'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_f3_windows.ps1 -Mode Status
```

SSH形式：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_f3_windows.ps1 -Mode Start -E1JobId E1_JOB -TestZip "C:\实际路径\Test1000.zip"'
```

默认R1checkpoint=`runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt`，R1候选=`runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates`；与已提交F2 manifest对应。若实际远端位置不同，用`-R1Checkpoint`/`-R1CacheRoot`传真实原路径，不复制、改名或重新采样来伪装旧缓存。

新三路候选存在`runs/val/mmd-r8-f3/e1-E1_JOB/candidates`，sidecar匹配则复用；正式F3 Job返回`F3_JOB`，阶段：CPU preflight→collect→pack→verify→project-version。preflight在GPU前验证完成checkpoint、Test1000官方ZIP ID和保留缓存；每阶段stdout/stderr/exit_code分开保存。任务无墙钟上限、共享GPU锁和Job Object；原F1/F2文件不变。

产物：`runs/val/mmd-r8-f3/job-F3_JOB/F3/{results.zip,submission_manifest.json,test_ids.json,project_version.zip}`。项目包含本地vendor/runtime、冻结配置、原F1代码归档、依赖及逐文件SHA，排除数据/权重。没有自动提交。

若原GPU导出成功、打包失败，保留缓存和失败日志；先修复原因，然后使用`r8_f3.py pack/verify/pack-project`明确指向原缓存作CPU恢复，不运行整个新F3作业重做推理。精确参数可由该Job的启动参数和`python r8_f3.py --help`取得；不自动覆写已存在结果目录。

## 7. 结果拉回（Mac）

把下面三个值改为各阶段实际返回ID；这是拉取已有结果，不运行评分或GPU。只在对应阶段成功生成文件后拉取，缺文件时按其失败阶段看日志，不伪造完成文件。

```bash
cd /Users/hualaiwu/Documents/mmd
E0_ID=实际E0评价ID
E1_JOB=实际E1正式ID
F3_JOB=实际F3任务ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r8-e0/job-$E0_ID/comparison.json" \
  --file "runs/val/mmd-r8-e0/job-$E0_ID/status.json" \
  --file "runs/val/mmd-r8-e0/job-$E0_ID/exit_code.txt" \
  --file "runs/val/mmd-r8-e0/job-$E0_ID/stdout.log" \
  --file "runs/val/mmd-r8-e0/job-$E0_ID/stderr.log"
python3 sync_windows.py pull \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/queue.json" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/status.json" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/exit_code.txt" \
  --file "runs/rgbdt/mmd-r8-e1-R0-full-$E1_JOB-train/args.yaml" \
  --file "runs/rgbdt/mmd-r8-e1-R0-full-$E1_JOB-train/provenance.json" \
  --file "runs/rgbdt/mmd-r8-e1-R0-full-$E1_JOB-train/results.csv" \
  --file "runs/rgbdt/mmd-r8-e1-R0-full-$E1_JOB-train/bt_complete.json" \
  --file "runs/rgbdt/mmd-r8-e1-B2Long-full-$E1_JOB-train/args.yaml" \
  --file "runs/rgbdt/mmd-r8-e1-B2Long-full-$E1_JOB-train/provenance.json" \
  --file "runs/rgbdt/mmd-r8-e1-B2Long-full-$E1_JOB-train/results.csv" \
  --file "runs/rgbdt/mmd-r8-e1-B2Long-full-$E1_JOB-train/bt_complete.json"
python3 sync_windows.py pull \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/status.json" \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/exit_code.txt" \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/F3/results.zip" \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/F3/submission_manifest.json" \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/F3/test_ids.json" \
  --file "runs/val/mmd-r8-f3/job-$F3_JOB/F3/project_version.zip"
```

E1原始attempt日志也必须归档。按queue.json记录的实际attempt数重复`--file`拉取，如：

```bash
python3 sync_windows.py pull \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/R0-full/train-attempt-1/stdout.log" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/R0-full/train-attempt-1/stderr.log" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/R0-full/train-attempt-1/exit_code.txt" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/B2Long-full/train-attempt-1/stdout.log" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/B2Long-full/train-attempt-1/stderr.log" \
  --file "runs/val/mmd-r8-e1-jobs/job-$E1_JOB/B2Long-full/train-attempt-1/exit_code.txt"
```

若有attempt2、recovery或Smoke任务，同样保留其原始stdout/stderr/exit、smoke_success、checkpoint检查和环境记录；不能只拉成功的一次。F3各阶段日志按preflight/collect/pack/verify/project-version同理。权重不默认拉回，缓存不入Git。

## 8. 验证与最终准入

本地Python：新增18项、R7相关29项、共享checkpoint训练17项，共64项通过。Windows PowerShell尚未执行。新增测试包含实际WBF/比赛AP、多个重复GT匹配、置信度过滤、场景重复采样、第三变体判据、RT身份拒绝、E1 phase2真实参数、合成1000ID缓存融合/ZIP校验及项目包干净解压CLI。

本环境无pwsh，本批Windows语法/任务生命周期/Job Object与CUDA实机尚未验证，不把静态检查或模拟算真实运行。E0原RT材料缺失与E1 Smoke未执行是当前真实GPU准入门槛。最终结论 **GO WITH GATES：先Windows CPU预检与两组Smoke，成功后手动正式启动；不需等待新一轮研究。**

## 9. RT-DETR 第三次正式提交候选分支（2026-11-26补充）

此分支不等E1/F3，不重训RT-full。原RT `20261126-101940`完成100轮并导出H600→E0 v2→用户确认一个变体→原队列退出/GPU空闲后，手动启动一次Test1000导出及打包。F2原配置和已提交候选不改。**E0用F1评价；交付候选用F2-replace作基线。这个迁移尚未由独立泛化实验证实，F2 H600不参与选变体。**

| E0 / CLI变体名 | 正式F2-replace上的操作 | 成员数 |
|---|---|---:|
| replace-r0-w1 | 仅r0_1024槽替换为RT@1024，权重1 | 12 |
| add-w1 | 原12路不变，追加RT@1024，权重1 | 13 |
| add-w0.5 | 原12路不变，追加RT@1024，权重.5 | 13 |

`VARIANT`不是默认推荐，必须在看E0后替换为上表中用户明确确认的一项。`-ConfirmSelection`记录该手动决定，不会自动选择最高分、不使用F2 H600调权、不自动提交平台。E0必须是`mmd-r8-e0-v2`且RT checkpoint摘要与本次100轮last完全一致；工程验证失败或E0尚未生成时不能绕过。

实现：`r8_rt_submission.py`与`run_mmd_r8_rt_submit_windows.ps1`。复用R7 configured RT inspector/collector、原F2逐成员缓存契约与官方评分格式校验、既有WBF、Job Object和项目包依赖检查。新增候选路径对所有三变体共享：

`runs/val/mmd-r8-rt-submit/source-20261126-101940/candidate-export/{candidates.json.gz,report.json,results.zip}`。

其中`results.zip`是RT单模型导出伴随文件，不是最终融合提交包。缓存已存在且身份匹配时，跳过collector；缓存损坏/不完整则报错保留，不自动重新推理或覆写。GPU导出尚未完整写出前的中断不承诺无损续图；完整候选一旦存在，打包/项目包失败不需要再次GPU。

### 9.1 增量推送与CPU预检

新增文件可先同步，**下面包含共享依赖的完整推送建议等原RT队列退出后再执行**，避免运行中改变源文件身份。只传增量，不传数据、权重或大缓存；读取文件清单后检查本地缺失，不能静默漏传依赖。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 - <<'PY'
import subprocess, sys
from pathlib import Path
files = [
 'r8_rt_submission.py', 'run_mmd_r8_rt_submit_windows.ps1', 'tests/test_r8_rt_submission.py',
 'r7_rtdetr.py', 'r7_rtdetr_configured.py', 'mmd_r7_rtdetr_b2_1024_amp.json',
 'r7_f2_recipe.py', 'r7_f2_runtime.py', 'r7_f2_code_package.py', 'r7_f2_v1.json',
 'r4b_submission.py', 'r4b_collect_candidates.py', 'run_mmd_r7_f2_windows.ps1', 'r7_night_recovery.py',
 'r7_11m_complement.py', 'r5a_windows_process.ps1', 'train_bt.py', 'multimodal_config.py',
 'bt1ab_candidate_eval.py', 'bt1ab_followup_eval.py', 'r3_evaluate.py', 'r3_long_eval.py',
 'r4a_quality_geometry.py', 'r4a_scene_split.py', 'r4b_evaluate.py',
 'r5a_collect_candidates.py', 'r5a_evaluate.py', 'r5a_f1_replacement.py',
 'e05_competition_eval.py', 'e06_inference_eval.py', 'make_results_zip.py', 'postproc_eval.py',
 'mmd_r4b_frozen.json', 'LICENSE', 'docs/MMD_R8_execution_plan.md',
 # 测试复用的合成缓存helper；生产链路不依赖测试文件：
 'tests/test_r8_f3.py', 'r8_f3.py',
]
assert all(Path(p).is_file() for p in files), 'Missing local source; stop instead of omitting it'
subprocess.run([sys.executable,'sync_windows.py','push',
                *[arg for p in files for arg in ('--file',p)]], check=True)
PY
```

项目包还复用Windows现有`submission/mmd-r4b-f1-v1-code.zip`、固定split和本地Ultralytics fork；原F2任务成功所需内容已经是前提。CPU preflight在GPU前检查归档的CRC/SHA、冻结配置、运行代码与所有本地import依赖；缺任何一个则停止，按实际缺项增量补传，不自动安装/下载。不会盲目同步整个vendor目录。

Windows仓库根目录CPU测试：

```powershell
& 'C:\Users\96451\.conda\envs\fusion\python.exe' -m unittest tests.test_r8_rt_submission -v
```

### 9.2 手动启动及监控

看完E0并确认变体后，从Mac执行（替换`VARIANT`、`E0_ID`及实际ZIP绝对路径）：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_rt_submit_windows.ps1 -Mode Start -Variant VARIANT -ConfirmSelection -E0Result "C:\Users\96451\projects\mmd\runs\val\mmd-r8-e0\job-E0_ID\comparison.json" -TestZip "C:\实际路径\Test1000.zip"'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_rt_submit_windows.ps1 -Mode Status'
```

启动后立即返回`RT_SUBMIT_JOB`与日志位置。后台阶段为preflight→collect（匹配缓存则复用）→pack→verify→project-version。每阶段独立stdout/stderr/exit_code/process.json，根目录status/exit/failure记录保留；不把训练进度条stream到SSH终端。原任务仍持锁或GPU忙时拒绝Start，不干预任务。任务无强制墙钟期限。

默认输入固定为原RT最终run：`runs/rgbdt/mmd-r7-rtdetr-20261126-101940-night/weights/last.pt`，最新训练attempt退出码、原configured100轮complete marker；原F2结果目录`runs/val/mmd-r7-f2/job-20261126-094847/F2-replace`，以及第6节同一旧F1/R1候选路径。会重新校验原F2结果/manifest与所有sidecar，确保用的是已绑定的成员，不能把其他模型候选混入。

Windows本机详细日志与可选停止：

```powershell
Get-Content runs/val/mmd-r8-rt-submit/job-RT_SUBMIT_JOB/status.json
Get-Content runs/val/mmd-r8-rt-submit/job-RT_SUBMIT_JOB/collect/stdout.log -Tail 12
Get-Content runs/val/mmd-r8-rt-submit/job-RT_SUBMIT_JOB/collect/stderr.log -Tail 30
# 仅在需要时手动运行：
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_rt_submit_windows.ps1 -Mode Stop -JobId RT_SUBMIT_JOB
```

最终四件材料在：`runs/val/mmd-r8-rt-submit/job-RT_SUBMIT_JOB/VARIANT/`。

manifest记录E0字节SHA、用户确认、变体成员和权重、原F2 manifest/结果摘要、RT checkpoint/候选摘要、完整成员provenance及官方ID。verify不运行WBF/GPU，重新打开官方ZIP、原基线及候选sidecar、checkpoint marker和结果CRC/类别/坐标/100框上限；项目包包含RT运行代码/配置、完整本地vendor、原F1归档、requirements、E0选择证据与逐文件SHA。模型张量和比赛数据单独按manifest提供，不放进代码包。

### 9.3 打包失败：仅CPU恢复

完整Test1000缓存生成后，以下命令**没有collect入口，也不获取GPU锁**；会建立新的恢复Job，原失败日志、候选和已有材料全部保留，重复CPU融合/打包可在另一GPU作业运行时进行（注意主机内存）。

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_rt_submit_windows.ps1 -Mode Recover -Variant VARIANT -ConfirmSelection -E0Result "C:\Users\96451\projects\mmd\runs\val\mmd-r8-e0\job-E0_ID\comparison.json" -TestZip "C:\实际路径\Test1000.zip"'
```

记下新的`RT_SUBMIT_JOB`，以新Job拉回。缓存缺失或摘要不符时直接失败，不偷偷改回GPU推理。项目包如果只是上次写到`.partial`，原目录保留；Recover在新目录生成，避免覆写失败证据。若仅需原目录的project重打包，可使用Python `project` 子命令与原Job同一组选项（不运行collect），但应同样经后台进程分离日志；推荐直接用上面的Recover，减少手写参数遗漏。

### 9.4 拉回四件材料和原始日志

```bash
cd /Users/hualaiwu/Documents/mmd
export RT_SUBMIT_JOB=实际任务或恢复ID
VARIANT=用户确认的变体名
python3 sync_windows.py pull \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/$VARIANT/results.zip" \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/$VARIANT/submission_manifest.json" \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/$VARIANT/test_ids.json" \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/$VARIANT/project_version.zip" \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/status.json" \
 --file "runs/val/mmd-r8-rt-submit/job-$RT_SUBMIT_JOB/exit_code.txt"
python3 - <<'PY'
import os, subprocess, sys
# 先执行 export RT_SUBMIT_JOB=实际ID；Recover没有collect阶段。
job=os.environ['RT_SUBMIT_JOB']
root=f'runs/val/mmd-r8-rt-submit/job-{job}'
stages=['preflight','pack','verify','project-version']
# 首次Start的Job另加 'collect'；恢复Job不能假设有该阶段。
files=[f'{root}/{stage}/{name}' for stage in stages for name in ('stdout.log','stderr.log','exit_code.txt','process.json')]
subprocess.run([sys.executable,'sync_windows.py','pull',*[v for p in files for v in ('--file',p)]],check=True)
PY
```

首次Start还需归档collect日志与RT export report；大候选gzip保留天选，不默认拉回或入Git。失败Job单独归档failure.txt、已存在阶段的原退出码，不能只保存最终恢复成功记录。

### 9.5 本分支验收状态

本分支新增6项CPU测试通过（`python -m unittest tests.test_r8_rt_submission -v`，6 tests / exit0）。覆盖三个配方不变项、显式选择/E0同checkpoint绑定、当前Job最终inspector/退出码、真实合成1000图F2缓存复用与三变体打包/独立verify、项目包干净解压CLI、缓存复用不调用collector、损坏缓存拒绝、依赖缺失提前失败、CPU恢复及manifest篡改拒绝。本地CPU通过，PowerShell任务生命周期及真实CUDA导出仍待实机，未自行启动任何GPU/评分/平台提交。该分支不改E1/F3优先级或既有研究结论。

## 10. 今晚约16小时：E1 → F3 → YOLO26 首轮

按用户最新决定，优先官方公开YOLO26预训练、记录实际来源与初始化；不再展开来源研究，不以提交次数作为实验预算约束。每次提交仍由用户操作并保留完整版本记录。本节不启动任何GPU，不改变当前RT或冻结E0/E1/F1/F2/F3；所有实机Smoke与夜间任务由用户启动。

### 10.1 已准备的实验

| 项目 | 冻结的首轮选择 |
|---|---|
| 模型/数据 | 官方YOLO26s检测权重，RGB，固定Train1400/H600，无训练图重叠 |
| 训练 | 1024 / batch4 / 150ep / AMP / nbs16 / workers2 / seed0 |
| 优化 | 显式AdamW，lr0=.000625，lrf=.01，warmup3；完整参数在`mmd_r8_yolo26.json`中 |
| 选择 | 150轮末`last.pt`，H600不挑best；不早停、不设墙钟杀健康训练 |
| checkpoint | 沿用FP32 EMA/optimizer保存；恢复optimizer/scaler/LR/EMA/CSV及YOLO26渐进loss状态 |
| 候选 | 显式`end2end=False`选择one-to-many；conf .001、同类NMS .70、max_det1000、rect True、half False；最终WBF/top100沿冻结F1 |
| 评价 | 单模 + F1替r0w1 / 追加w1 / 追加w.5；E0同一评分器、逐类/场景、补回、同类集新场景、200次场景块bootstrap |

这是一份受控微调配方，**不是声称复现官方MuSGD COCO训练配方**。官方公开权重有O365v1→COCO初始化链，具体预训练metadata和本次文件SHA写入provenance，按用户最新口径采用，不再追加审批研究。官方说明：[YOLO26 training recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe)。模型机制来源：[官方模型文档](https://docs.ultralytics.com/models/yolo26)。

本地已核查：26 YAML、双检测分支、reg_max=1（无DFL）、E2ELoss的o2m .8→.1渐进监督、one2many topk10 / one2one topk7→1、TAL小框候选扩张。本地接口通过`end2end=False`选dense头；不直接照抄较新网页的`nms`开关。predictor先切head再AutoBackend融合，保留one2many，避免默认端到端fuse剪掉dense分支。

现有`train_bt.py`的迁移检查限定旧模型，full路径还绑定Train2000，不能直接原样套YOLO26。新增`r8_yolo26.py`仅适配本模型生命周期，仍复用共享prepare_data/FP32保存/故障检查；`r8_yolo26_eval.py`复用E0，未重建AP/WBF框架。渐进loss状态必须单独恢复，否则断点会重新从.8起步；本批已纳入保存、公式校验与CPU测试。

### 10.2 增量推送

原RT运行中不要更新共享训练文件。下面列出的新文件可先准备；建议原RT任务结束后，连同此前第2节基础依赖一起做一次增量推送。没有下载或安装动作。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
 --file r8_yolo26.py \
 --file mmd_r8_yolo26.json \
 --file r8_yolo26_gate.py \
 --file r8_yolo26_eval.py \
 --file run_mmd_r8_yolo26_windows.ps1 \
 --file run_mmd_r8_night_windows.ps1 \
 --file tests/test_r8_yolo26.py \
 --file tests/test_r8_yolo26_eval.py \
 --file tests/test_r8_yolo26_gate.py \
 --file tests/test_r8_night_windows.ps1 \
 --file docs/MMD_R8_execution_plan.md \
 --file docs/MMD_global_research_backlog.md
```

E0/F3与共享进程/队列代码使用前面已交付版本，未为本次修改这些源文件。YOLO26评估所需旧F1/H600缓存、场景定义沿第2节推送与R7已有缓存，不重新生成旧候选。

### 10.3 官方权重：用户执行下载与记录

当前没有本批已验收的YOLO26权重。**以下是交付给用户确认/执行的下载命令，本轮未执行。** 使用官方assets发布地址，无新框架安装；若已有该文件，先读取SHA和嵌入metadata，不覆盖旧文件。

Windows PowerShell7：

```powershell
Set-Location C:\Users\96451\projects\mmd
New-Item -ItemType Directory -Force weights/pretrained | Out-Null
# 仅在确认尚未下载且准备采用官方权重后执行；不覆盖既有版本：
if(Test-Path weights/pretrained/yolo26s.pt){throw 'Weights already exist; inspect and register their SHA instead of overwriting.'}
Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt' -OutFile weights/pretrained/yolo26s.pt
$ysha=(Get-FileHash weights/pretrained/yolo26s.pt -Algorithm SHA256).Hash.ToLowerInvariant()
$ysha
```

`$ysha`是本次初始化文件的预登记身份，不冒充官方签名。后续Smoke、Train、恢复和评价始终传同一实际SHA，不自行从另一份权重换亲本。preflight会核对RGB/scale s/reg_max1/80类双头、库路径和完整配置；provenance同时保存发布URL、SHA、初始化checkpoint版本/训练参数信息及O365→COCO来源。环境已有torch/torchvision等依赖，缺依赖时先列具体缺项，不自动pip安装。

### 10.4 预检与三组Smoke

Windows仓库根目录：

```powershell
$py='C:\Users\96451\.conda\envs\fusion\python.exe'
$ysha=(Get-FileHash weights/pretrained/yolo26s.pt -Algorithm SHA256).Hash.ToLowerInvariant()
& $py -m unittest tests.test_r8_yolo26 tests.test_r8_yolo26_eval tests.test_r8_yolo26_gate -v
pwsh -NoProfile -ExecutionPolicy Bypass -File tests/test_r8_night_windows.ps1
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_yolo26_windows.ps1 -Mode Preflight -WeightsSha256 $ysha
```

不等待夜间自动衔接来替代准入：**当前RT先退出/GPU空闲，R0-full Smoke→B2Long-full Smoke→YOLO26 Smoke分别完成再启动Night。** E1两组仍用第5节原命令；若已有与当前字节完全匹配的有效Smoke，不需要无故重做。YOLO26如下：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_yolo26_windows.ps1 -Mode Smoke -WeightsSha256 $ysha
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_yolo26_windows.ps1 -Mode Status
```

记下返回的`Y26_SMOKE_ID`。后台内部完成：epoch1计划exit75→CPU检查→恢复epoch2计划exit75→CPU检查→24张候选导出→原图像素xyxy和归一化xyxyn一致性/类别/范围/有限性检查→准入marker。至少一个有效框，空导出不能作为映射通过。必须整个Smoke exit0且`smoke_success.json`生成，不能把内部预期75当作失败或只凭loss几行判通过。

GPU峰值reserved和每轮墙钟在原始stdout记录；marker还给出第一轮/恢复轮耗时和150轮粗外推。batch4未验收前**不能称8GB可行**；OOM只拒绝当前batch4准入，不自动改batch/分辨率。若需batch2，显式改配方并重新全部绑定的YOLO26Smoke，不临时运行时降配。

映射报告在`runs/val/mmd-r8-yolo26-smoke/job-Y26_SMOKE_ID/candidate-preview/report.json`；原始checkpoint两轮与所有退出码保留。准入指纹覆盖训练/导出核心代码、本地vendor与配置；修改后不能沿用旧smoke标记。

### 10.5 一次启动整夜串行任务

三组均通过后，在Windows执行；替换Smoke实际ID及ZIP路径：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_night_windows.ps1 -Mode Start -IncludeYOLO26 -YOLO26SmokeJobId Y26_SMOKE_ID -WeightsSha256 $ysha -TestZip 'C:\实际路径\Test1000.zip'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_night_windows.ps1 -Mode Status
```

Mac SSH形式（把`Y26_SHA256`替换为已登记64位小写摘要）：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_night_windows.ps1 -Mode Start -IncludeYOLO26 -YOLO26SmokeJobId Y26_SMOKE_ID -WeightsSha256 Y26_SHA256 -TestZip "C:\实际路径\Test1000.zip"'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r8_night_windows.ps1 -Mode Status'
```

返回`NIGHT_ID`；R0/B2/F3各自原Job ID会写入Night的status.json，不能拿Night ID冒充E1/F3 ID。YOLO26正式run为`mmd-r8-yolo26-NIGHT_ID-train`。Night控制器本身不占GPU，调用原E1/F3后台启动器并等其真实退出码，随后才占共享GPU锁执行YOLO26。每阶段stdout/stderr/process/exit分开；控制器和工作负载均在计划任务中，SSH断线不影响。

三组smoke门槛：YOLO26 gate在Night安排前验证，原E1启动器在任何正式训练前验证两组匹配marker。若YOLO26未通过，以下入口仍可独立运行E1/F3，不会降低E1门槛：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_night_windows.ps1 -Mode Start -TestZip 'C:\实际路径\Test1000.zip'
```

阶段顺序严格为：原E1（R0-full→B2Long-full）→原F3（Test1000导出/融合/验证/代码包）→YOLO26s150轮→H600单次dense导出→统一E0机制评分。候选导出成功后评分失败，只恢复CPU评分；不重推理。该队列不包含自动平台提交。

F3独立pack/project-version阶段TypeError/项目打包ImportError等失败，不自动否决YOLO26：原失败保留，重新检查GPU/共享资源和YOLO26 preflight通过后继续。F3候选GPU阶段、verify完整性、SHA/sidecar/官方IDs异常、OOM/驱动/commit等不按“孤立工程错误”放行。YOLO26训练沿共享一次有界健康恢复；完整epoch/optimizer/LR/EMA/渐进loss/CSV不符时拒绝resume。若F3包失败但YOLO26完成，Night最终exit1并标记`completed-with-f3-packaging-failure`，不能把缺失提交材料掩盖成整队成功。

### 10.6 监控、停止、拉回与CPU恢复

Windows本机查看详细日志；SSH仅使用Status，不渲染训练进度条：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_night_windows.ps1 -Mode Status -JobId NIGHT_ID
Get-Content runs/rgbdt/mmd-r8-yolo26-NIGHT_ID-train/results.csv -Tail 3
Get-Content runs/val/mmd-r8-night/job-NIGHT_ID/yolo26-train-attempt-1/stderr.log -Tail 25
# 只有确需停止时执行，控制器会将停止请求转发到当前E1/F3，或传给YOLO26：
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r8_night_windows.ps1 -Mode Stop -JobId NIGHT_ID
```

Mac拉回（实际存在的阶段才能请求，失败/未开始阶段不能伪造）：

```bash
export NIGHT_ID=实际夜间任务ID
python3 sync_windows.py pull \
 --file "runs/val/mmd-r8-night/job-$NIGHT_ID/status.json" \
 --file "runs/val/mmd-r8-night/job-$NIGHT_ID/exit_code.txt" \
 --file "runs/val/mmd-r8-night/job-$NIGHT_ID/yolo26-queue.json" \
 --file "runs/val/mmd-r8-night/job-$NIGHT_ID/yolo26-comparison.json" \
 --file "runs/val/mmd-r8-night/job-$NIGHT_ID/yolo26-candidates/report.json" \
 --file "runs/rgbdt/mmd-r8-yolo26-$NIGHT_ID-train/results.csv" \
 --file "runs/rgbdt/mmd-r8-yolo26-$NIGHT_ID-train/r8_yolo26_provenance.json" \
 --file "runs/rgbdt/mmd-r8-yolo26-$NIGHT_ID-train/r8_yolo26_complete.json"
python3 - <<'PY'
import os,subprocess,sys
job=os.environ['NIGHT_ID'];root=f'runs/val/mmd-r8-night/job-{job}'
stages=['e1-launch','f3-launch','yolo26-preflight','yolo26-train-attempt-1','yolo26-collect','yolo26-score']
files=[f'{root}/{stage}/{name}' for stage in stages for name in ('stdout.log','stderr.log','exit_code.txt','process.json')]
subprocess.run([sys.executable,'sync_windows.py','pull',*[v for p in files for v in ('--file',p)]],check=True)
PY
```

如有attempt2、recovery、F3-isolated-failure.json及failure.txt也必须按实际路径拉回，不删原失败。E1/F3材料按第7节各自ID拉回。YOLO26候选gzip/权重保留天选不默认下载或入Git；Smoke成功记录、两轮CSV、检查与映射证据也应一并归档。

若仅CPU评价失败，使用已保存600图候选，在Windows将下面Python命令的stdout/stderr直接重定向到新的独立日志目录，不调用collect：

```powershell
$recover='runs/val/mmd-r8-night/job-NIGHT_ID/score-recovery'
New-Item -ItemType Directory -Path $recover | Out-Null
$p=Start-Process -FilePath 'C:\Users\96451\.conda\envs\fusion\python.exe' -ArgumentList @('r8_yolo26_eval.py','--run-name','mmd-r8-yolo26-NIGHT_ID-train','--weights-sha256','Y26_SHA256','--candidate-dir','runs/val/mmd-r8-night/job-NIGHT_ID/yolo26-candidates','--output',"$recover/comparison.json") -Wait -PassThru -RedirectStandardOutput "$recover/stdout.log" -RedirectStandardError "$recover/stderr.log"
Set-Content "$recover/exit_code.txt" -Value $p.ExitCode
```

此段供Windows本机CPU恢复；若要SSH断线继续，使用现有计划任务启动方式，不在SSH直接前台执行本段。训练整个launcher被杀/人工停止后的跨Job恢复仍先核对原run，不以新ID重训冒充续跑。

### 10.7 时间和当前准入

历史实测R0 3.358h、B2Long2.382h，按全量数据粗缩放E1约4.8+3.4=8.2h。YOLO26尚无本机Smoke耗时，不能引用其他架构/T4耗时当实测；暂为资源规划预留约4–7h，F3/候选导出/CPU评分另留约1–3h，总约13–18h，只是区间估计。完成YOLO26Smoke后以`smoke_success.json.timing`中恢复轮耗时粗外推150轮，并结合GPU峰值/稳定性修正。前两轮warmup不是成熟吞吐，不能承诺恰好16h结束。

**准入为PREPARED / CUDA GATED**：本轮新增16项CPU测试（训练9、评价3、Smoke门控与坐标4）及E0复用回归8项，共24项通过；`git diff --check`通过。Windows PowerShell语法/后台生命周期尚待执行，提供的`tests/test_r8_night_windows.ps1`会解析真实脚本并检验F3继续/停止策略。已完成源代码接口检查；当前没有官方权重本地验收、三组本批真实Smoke及YOLO26显存/恢复/坐标实机证据，不能称已允许直接长训。通过后一次手动启动即可，健康任务允许超过16h继续完成。没有不必要的新增安装、GPU调用或外部研究。
