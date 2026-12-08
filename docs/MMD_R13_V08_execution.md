# MMD R13 V08 正式提交材料执行单

2026-11-28，日本时间。当前正式最佳仍为V06 54.2%。本次完成工程准备，未启动CUDA、未干扰RF训练或其后续评分、未自动提交；未在Mac解压Test1000。Windows实际数据与CUDA准入尚未执行。不预测具体线上成绩。

## 冻结生产配方

唯一配置为`mmd_r13_v08.json`，程序逐字段与内置冻结契约核对，无法通过CLI选权重或候选方案。

| 成员 | 数据/来源 | 原始候选语义 | 融合权重 |
|---|---|---|---:|
| F3全部12路 | 完整复用V06原始生产候选、原checkpoint/视角/顺序 | 不重新推理、不将F3最终top100当作一票 | 各原权重×7/11，合计7 |
| RTfull1024 | V06相同Train2000最终checkpoint | 原raw300、类别内NMS .70，原后处理不变 | 4 |
| DEIM-D-FINE-L | R12 Train1400，最终100 epoch EMA；RGB1024 | R12相同square scale-fill/FP32；query×class展平top300；类别内NMS .70 | 4 |

WBF IoU .75、avg、allows_overflow=False、conf>.001、每图top100，总权重15；类别顺序、TXT小数位与ZIP契约沿用V06。没有add-w4、N1或线上反馈备选，不用Test1000做筛选或拟合。

DEIM唯一run：`mmd-r12-deim-L-1024-b2-20261127-221714-train`，profile `L-1024-b2`，最终checkpoint SHA256：

`7b4be3a3e29f2fef492c1d01bdfe7aaa11808d0d1c011180712f15905ca4874c`

V06项目包SHA256固定为`ef9de5647f6c943977e6db0b2e047bc7b0823d80c38e3f16bc9b872e094aba47`；现有历史验证器核对其包内/包外manifest、源文件身份及生产配方，不要求已冻结V06包与当前开发文件字节一致。

## 本轮交付与生产依赖

- `r13_v08_submission.py`：preflight / collect / validate / pack / verify / audit / project / final；只有collect使用CUDA，运行在独立DEIM环境。另有无数据无CUDA的`source-identity`。
- `run_mmd_r13_v08_windows.ps1`：持久计划任务`MMD-R13-V08`，共用现有`Local\MMD-R5A-GPU`互斥锁，Job Object管理子进程树，日志不流入SSH终端。无硬超时。
- `r13_v08_push.zsh`：只推V08新文件与决策文档，不覆盖任何运行中的R12/RF代码、模型、数据或环境。
- `tests/test_r13_v08_submission.py`、`tests/test_r13_v08_windows.ps1`：必要CPU回归及Windows PowerShell解析/静态契约验收。

`source-identity`从实际项目包依赖闭包生成身份，包括约321份代码/配置/基线历史包/DEIM固定源码ZIP，避免手工漏依赖。Job启动和恢复均核对该身份及两个Python可执行文件哈希。现有生产模型/候选在Windows完整preflight逐一校验SHA、视角和图像清单；本轮不在Mac拉权重或重建生产数据。

Windows预置依赖沿用当前部署：

- fusion：`C:\Users\96451\.conda\envs\fusion\python.exe`，运行CPU生产验证、融合与打包。
- DEIM：`.r11-envs/deim/Scripts/python.exe`，运行最终checkpoint检查与新导出。复用当前Torch/torchvision/transformers，不安装或升级。
- 已存在的`datasets/Test1000`解压目录及三模态文件、原官方Test1000.zip；ZIP只读目录核对ID，不解压。
- 原V06/F3结果、12路原始候选、RTfull1024 raw缓存与所有生产checkpoint，以及DEIM `last.pth` / `complete.json` / 数据manifest / 初始化registry。
- 根目录已部署的`DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip`及`external/DEIM`。源码ZIP SHA为`dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5`。项目版本包直接包含该小型源码ZIP及其许可；不下载源码，不打包数据、权重、候选或环境。

## 增量推送（Mac）

在项目目录：

```zsh
zsh r13_v08_push.zsh
```

只传新V08代码/配置/启动器/测试、执行单、已修订R13主报告/台账和全量训练提案状态。上述既有生产依赖继续复用，不会顺带推送本地其他未提交R12修改。若现有源码/历史生产依赖缺失，后面的Windows检查明确失败；不要用整仓覆盖去修复正在运行的RF环境。

## Windows轻量CPU验收（不启动任务或CUDA）

在Windows项目根目录、本机PowerShell7中执行；也可通过SSH运行这些短CPU命令。它们不解压数据、不创建训练、推理或计划任务：

```powershell
Set-Location C:\Users\96451\projects\mmd
$cpu = 'runs/val/r13-v08-cpu-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $cpu | Out-Null
& C:\Users\96451\.conda\envs\fusion\python.exe -m unittest discover -s tests -p test_r13_v08_submission.py -v 1> "$cpu/tests.stdout.log" 2> "$cpu/tests.stderr.log"
$testCode=$LASTEXITCODE
Set-Content "$cpu/tests.exit_code.txt" $testCode
if($testCode -ne 0){throw "V08 CPU regression failed; logs: $cpu"}
& pwsh -NoProfile -File tests/test_r13_v08_windows.ps1 1> "$cpu/powershell.stdout.log" 2> "$cpu/powershell.stderr.log"
$parseCode=$LASTEXITCODE
Set-Content "$cpu/powershell.exit_code.txt" $parseCode
if($parseCode -ne 0){throw "V08 launcher parsing/contracts failed; logs: $cpu"}
```

Mac已有7项CPU回归通过；覆盖Native输出确为query×class top300（同query两类别可保留）、冻结权重与分别NMS、错误scope/类别拒绝、已完成缓存恢复不初始化CUDA、独立逐行回放拒绝错误TXT、已发布结果复用、真实V06历史身份与完整依赖闭包。Mac没有pwsh，未宣称PowerShell解析/计划任务实机通过。Windows此CPU验收失败时停止，不安排正式V08任务。

## 一次启动，等待当前RF及后续评分完成

可以在RF尚未结束时**由用户手动登记等待任务**；Start仅做代码身份检查和任务登记。运行进程等待指定完整R12 Job退出0且status=completed，之后才申请GPU互斥锁和设备/系统健康检查。不会调用或停止任何R12任务。不要把旧的已完成DEIM Job当成当前RF依赖。

Windows本机PowerShell，或SSH执行同样的短启动命令（任务计划持久运行，不受SSH断线影响）：

```powershell
Set-Location C:\Users\96451\projects\mmd
$rfJob = (Get-Content 'runs/val/mmd-r12-jobs/current-job.txt' -Raw).Trim()
$rfPlan = Get-Content "runs/val/mmd-r12-jobs/job-$rfJob/plan.json" -Raw | ConvertFrom-Json
if($rfPlan.kind -notin @('Queue','RFOnly')){throw 'current-job is not the current formal RF pipeline; supply its actual JobId'}
# 复用已经完成V07任务保存的官方ZIP路径，不另解压。
$testZip = [string]((Get-Content 'runs/val/mmd-r12-v07-jobs/job-20261127-201901/plan.json' -Raw | ConvertFrom-Json).test_zip)
Get-Item $testZip | Out-Null
$v08 = Get-Date -Format yyyyMMdd-HHmmss
pwsh -NoProfile -File .\run_mmd_r13_v08_windows.ps1 -Mode Start -JobId $v08 -AfterR12JobId $rfJob -TestZip $testZip
```

`$rfJob`必须是当前训练及其评分所在的正式R12 Job；保留上述变量或记录启动输出的V08 JobId。若V07 plan不在Windows，`$testZip`改为V06/V07当时使用的现存官方ZIP绝对路径，不重下、不重解压。若RF Job失败/停止，V08也明确失败并保留记录，不跳过其评分阶段，不自动重启RF。

正式阶段：

1. 等R12完整成功、获取GPU锁、检查系统健康。
2. `deim-check`：独立DEIM环境检查最终checkpoint FP32/有限性、EMA及恢复身份。
3. `preflight`：fusion环境核对冻结配方、V06历史manifest/项目包/结果、12路原候选、RTfull、官方图像清单及完整生产依赖。
4. `collect`：独立DEIM环境只新增Test1000 Native原始候选；同R12预处理和head语义，不做额外模型推理或训练。
5. `validate`：校验1000图、原始最多300行、类/坐标/置信度及SHA和导出来源。
6. `pack`：CPU融合、`results.zip`与manifest。完整构建目录原子发布，失败构建和已有效候选都保留。
7. `verify` / `audit`：格式/身份检查，另一条代码路径对1000份TXT逐字节重放；不调用pack的融合封装。
8. `project`：生成`project_version.zip`，包含实际生产代码闭包、固定DEIM源码ZIP、SHA索引与提交manifest/独立audit。
9. `final`：项目包及包内外来源/manifest/结果交叉校验，写`final_validation.json`，最终退出0后释放互斥锁。

新导出推理量仅1000张DEIM RGB1024，其他13路原始生产缓存一律复用。耗时和峰值由本次真实日志记录，不提供线上成绩预测，也不设固定到点终止。

## 监控与日志

```powershell
# 自动读取最近V08 JobId
pwsh -NoProfile -File .\run_mmd_r13_v08_windows.ps1 -Mode Status
# 或固定JobId，避免后续任务改变指针
pwsh -NoProfile -File .\run_mmd_r13_v08_windows.ps1 -Mode Status -JobId $v08
```

终端只输出状态、路径和最终退出码。所有工作负载stdout/stderr直接落入独立文件，不在SSH终端渲染Ultralytics进度条。阶段日志为：

`runs/val/mmd-r13-v08-jobs/job-<V08>/attempt-001/<stage>/{stdout.log,stderr.log,process.json,exit_code.txt}`

根目录`status.json`记录state/stage/attempt，`exit_code.txt`为最终退出码；0成功、75协作停止、其他为失败。不得仅凭某个子阶段0就提交。

## 协作停止与恢复

```powershell
pwsh -NoProfile -File .\run_mmd_r13_v08_windows.ps1 -Mode Stop -JobId $v08
```

只创建V08 stop marker，不接触RF。等待当前V08在图像/融合边界退出，确认task不再Running后恢复：

```powershell
# $rfJob和$testZip必须与原plan相同
pwsh -NoProfile -File .\run_mmd_r13_v08_windows.ps1 -Mode Start -JobId $v08 -AfterR12JobId $rfJob -TestZip $testZip -Resume
```

恢复先验证原plan、源代码/配置/运行时身份；验证通过后把旧stop/status/failure/最终退出码归档至resume-history，新建attempt-002等日志目录。已完成DEIM候选只核验、不重新CUDA推理；已完整发布的results只核验、不重融；未发布的`.build-*`证据保留，重新完成该阶段。不会删除失败日志或修改已有正式候选。源身份变化则明确拒绝恢复，不静默兼容旧结果；必须审查后创建新Job，不能修改plan绕过检查。

若RF依赖Job自身失败，先按RF既有恢复流程完成它及其评分，再对同一成功依赖恢复V08；若改用新的RF后继JobId，V08使用新的JobId和相同冻结配方重新登记等待任务，旧失败Job保留。

## 最终材料与拉回（Mac）

最终目录：`runs/val/mmd-r13-v08-jobs/job-<V08>/V08/`：

- `results.zip`：人工上传的预测ZIP。
- `project_version.zip`：项目版本代码包（含上游源码，不含模型/数据）。
- `submission_manifest.json`、`test_ids.json`、`independent_audit.json`、`final_validation.json`：提交与独立复核证据。
- `deim-test-candidates/{candidates.json.gz,report.json}`在Job目录：新增原始候选、来源、实际环境版本、哈希。

Mac精确拉回两种方式选一。保留完整Job最省遗漏，目录仅含本次新候选/提交文件和日志，不含训练权重：

```zsh
v08=YYYYMMDD-HHMMSS  # 替换为实际启动返回的V08 JobId
mkdir -p runs/val/mmd-r13-v08-jobs
scp -r "tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r13-v08-jobs/job-$v08" runs/val/mmd-r13-v08-jobs/
```

或只用既有增量同步拉回最终包/来源（日志按实际attempt单独添加，完整Job方式会全部保留）：

```zsh
v08=YYYYMMDD-HHMMSS
python3 sync_windows.py pull \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/plan.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/status.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/exit_code.txt" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/deim-test-candidates/candidates.json.gz" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/deim-test-candidates/report.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/results.zip" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/project_version.zip" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/submission_manifest.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/test_ids.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/independent_audit.json" \
 --file "runs/val/mmd-r13-v08-jobs/job-$v08/V08/final_validation.json"
```

最终Job退出0、final_validation.exit_code=0、manual_submission_only=true且两个ZIP哈希一致后，由用户人工提交。程序没有平台上传、自动调参或自动安排全量训练的入口。

## 研究决策修订

R13主报告与台账已同步修订：重叠H600的N4退化不否决V08；完整迁移降级，不立即补剩余四路；`runs/val/mmd-r13-cache/r1full-holdout/`四份已有缓存保留，后续按生产checkpoint和视角核验。原始R13评分/失败记录及历史工具保留，不再开展DEIM CPU搜索。

V08评价当前DEIM1400部署方案，结果不是DEIM全量训练唯一准入。DEIM/RF全量训练优先级等待RF独立留出成果后统一决定；本Job不启动全量训练、不根据线上分数自动调整参数。
