# R7 F2-replace 项目版本包恢复

2026-11-26（JST），Job `20261126-094847`。**已在 Mac 仅执行 CPU 项目打包并通过独立归档验收，可直接使用现有三个材料提交。** 未重新推理、融合、训练或启动RT-DETR。

## 根因与修改

原 `project-version/stderr.log` 明确指向 Windows 项目目录 `r4b_submission.py`，错误是缺少 `TRAIN_FILES`。Mac 当前文件（包括本地HEAD）有 `TRAIN_FILES` 和 `verify_package`，接口本身存在。上次增量推送清单确实未包含该文件，导致消费者与未同步依赖版本不一致。没有远程文件内容/摘要，不能进一步声称远端是哪一个具体commit；无需等待它即可修复已确认的同步遗漏。未添加兼容接口、try/except兜底或修改冻结配置。

静态检查另发现旧代码包缺11个间接导入的项目模块。`r7_f2_code_package.py` 现显式纳入这些模块，在打包边界检查本地模块导入闭包；根目录包含原F1归档的requirements.txt。干净解压后的实际重打包还发现嵌套F1归档目录与默认路径不一致，已统一为 `submission/mmd-r4b-f1-v1-code.zip`，没有双路径兜底。

`watch_mmd_r7_windows.ps1` 删除F2到历史R1训练CSV的映射，只在RTDETR任务的实际 `rtdetr-training` 状态显示训练CSV。F2继续显示JOB/ERR/LOG/GPU，不显示无关历史训练记录。PowerShell监控修改尚未在Windows执行，本机无pwsh。

## 现有比赛结果独立验证

直接读取原官方 `/Users/hualaiwu/Downloads/Test1000.zip`，比对1000个visible图像ID、test_ids.json、manifest图像清单摘要和预登记配置。`check_archive`逐项读取所有TXT并检查ZIP CRC、类别/坐标/置信度/每图框数等契约；未调用推理或WBF。

| 项目 | 结果 |
|---|---|
| 合法图像TXT数 | 1000 |
| 总框数 / 每图上限 | 53740 / 100 |
| 空图 | 0 |
| results.zip SHA256 | `8a32ea602f102b58f7cff9d9b1ab9b07a9face69299c97f0ebbe7fba6cf26f16` |
| manifest SHA256 | `4353cb0d06bf3c859188e18d014d38b4012535d3456c0b08ed69bc44f9408a66` |
| test_ids SHA256 | `7ae2c6944a108b38af09ad860969ab5d2f3855eb5af8a21388c1dd38c029b3d3` |
| 四路新候选runtime摘要与Mac源码 | 全部一致 |
| 原冻结八路runtime | 均记录原F1 `731b0e76380c0c969a78b2c4b201973814060e6482892de90d7a32b9d358a3b2` |

原verify两份日志为空，不独立等价于“退出0”；原最终状态stage为project-version，结合启动器仅在verify成功后进入打包的控制流，支持当时独立验证已完成。此次又直接对已拉回ZIP做上述独立复核。未拉回全部候选，未冒充重新验证候选字节；保留manifest全部候选来源记录。

原R1 CPU检查stdout已确认：114019233 bytes、epoch149、optimizer19091、EMA19104、EMA/optimizer float32且有限，checkpoint SHA与manifest一致。

## 项目版本包实际验收

产物：`runs/val/mmd-r7-f2/job-20261126-094847/F2-replace/project_version.zip`。

- 297项，1959426 bytes，SHA256 `352c0f15207ec68cb60b72a90e18fc9893af6ff5e7bdbee8d51c56b31866fd8f`。
- ZIP CRC、全部索引项SHA256/字节数、归档清单与索引完全相符。
- 模块导入闭包无遗漏；嵌套F1归档与原归档字节相同；内嵌r7 manifest与本次原manifest字节相同。
- 解压到独立临时目录，在清除PYTHON环境变量影响的独立子进程中，`r7_f2_code_package.py`、`r7_f2_runtime.py`、`r4b_submission.py`、`r7_night_recovery.py`、`train_bt.py`五个 `--help` 均退出0；没有依赖工作区旁边的模块。
- 在该干净目录对真实结果再次仅CPU打包，成功并通过归档校验。未调用任何模型/融合。
- 代码包无模型张量、竞赛数据或运行缓存；原F1归档和依赖说明保留。
- 新增依赖缺失拒绝测试、干净解压CLI与实际重打包回归通过；`test_r7_night_recovery.py`共4项通过。

本次真实恢复日志及独立验证记录：
`runs/val/mmd-r7-f2/job-20261126-094847/project-version-recovery-mac-20261126-105910/`，有stdout、stderr、真实子进程exit_code=0、verification.json。

**原Job的status.json、exit_code.txt和project-version失败日志均未改。** 原结果ZIP、manifest、test_ids字节摘要也未改。恢复成功单独记账，不把旧exit1改成0。

## 现在即可提交的材料

全部位于本次Job的 `F2-replace/`：结果附件`results.zip`，另一个结果附件`submission_manifest.json`，项目新版本材料`project_version.zip`。现有Mac材料已齐，不必等待Windows重新打包。平台提交由用户手动完成，当前正式最佳仍50.1%，新成绩未知。

## 修复Windows源文件的增量推送

若需要Windows也具备修复后的打包器，运行下列命令；只同步源文件，不触碰结果或候选。新增模块均是代码包内实际导入依赖，同步工具会跳过相同文件。

```bash
python3 sync_windows.py push \
  --file r4b_submission.py --file r7_f2_code_package.py --file watch_mmd_r7_windows.ps1 \
  --file bt1ab_candidate_eval.py --file bt1ab_followup_eval.py \
  --file r3_evaluate.py --file r3_long_eval.py \
  --file r4a_quality_geometry.py --file r4a_scene_split.py --file r4b_evaluate.py \
  --file r5a_collect_candidates.py --file r5a_evaluate.py --file r5a_f1_replacement.py \
  --file r7_11m_complement.py
```

## Windows可选恢复：只打包，不运行原Test启动器

**不要再次执行 `run_mmd_r7_f2_windows.ps1 -Mode Test`。** 以下只运行打包器，给恢复建立新的日志目录和真实退出码。原失败日志/exit/status保持原样；输出文件若已存在，打包器拒绝覆盖。

```powershell
Set-Location C:\Users\96451\projects\mmd
$ErrorActionPreference='Stop'
$job='runs\val\mmd-r7-f2\job-20261126-094847'
$result=Join-Path $job 'F2-replace'
$recovery=Join-Path $job ('project-version-recovery-'+(Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $recovery | Out-Null
& 'C:\Users\96451\.conda\envs\fusion\python.exe' -B .\r7_f2_code_package.py `
  --result-dir $result --output (Join-Path $result 'project_version.zip') `
  1> (Join-Path $recovery 'stdout.log') 2> (Join-Path $recovery 'stderr.log')
$packCode=$LASTEXITCODE
Set-Content -LiteralPath (Join-Path $recovery 'exit_code.txt') -Value $packCode -Encoding ascii
Write-Host "CPU packaging exit code: $packCode; logs: $recovery"
if ($packCode -ne 0) { throw "CPU packaging failed; inspect $recovery\stderr.log" }
Get-Content -LiteralPath (Join-Path $recovery 'stdout.log')
Get-FileHash -LiteralPath (Join-Path $result 'project_version.zip') -Algorithm SHA256
```

build自身在发布前读取并校验实际归档，无需运行推理/融合验证入口。Windows恢复命令未由本Agent执行；本次提交可直接使用已验收的Mac包。

## Windows恢复后可选拉回

本机三个材料已齐，无须再次拉回结果；若确实在Windows重新打包，应先将Mac现有`project_version.zip`保留到Mac恢复日志目录下，再用下列命令拉回Windows包，避免覆盖本次独立验收过的Mac包。结果ZIP和manifest可先`--dry-run`，相同文件将跳过。

```bash
base=runs/val/mmd-r7-f2/job-20261126-094847
# 仅在选择保留Windows重打包版本时运行；先保留现有Mac项目包。
mv "$base/F2-replace/project_version.zip" "$base/project-version-recovery-mac-20261126-105910/project_version.zip"
python3 sync_windows.py pull --missing-only \
  --file "$base/F2-replace/results.zip" \
  --file "$base/F2-replace/submission_manifest.json" \
  --file "$base/F2-replace/test_ids.json" \
  --file "$base/F2-replace/project_version.zip"
```

恢复日志按Windows命令输出的真实目录名拉回；将`RECOVERY_DIRECTORY`替换为该完整项目相对路径：

```bash
python3 sync_windows.py pull \
  --file RECOVERY_DIRECTORY/stdout.log \
  --file RECOVERY_DIRECTORY/stderr.log \
  --file RECOVERY_DIRECTORY/exit_code.txt
```

不需要额外拉回Windows证据才能提交。本地已有全部原始失败记录和可验证结果；原Windows`r4b_submission.py`的精确版本尚未读取，这不影响已确认依赖遗漏的修复与Mac归档验收。
