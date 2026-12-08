# R12 RF checkpoint哨兵误判修复

正式最佳仍V06=54.2%，V07=53.9%。Job20261127-205630已完成DEIM L1024/b2数据、两轮CUDA、恢复及24图导出准入；本次只修复RF首轮保存误判，不改变两模型100轮及其他冻结配方。

## 根因与校验边界

官方Lightning2.6.1 ModelCheckpoint源码的`__init_monitor_mode`明确以torch.tensor(torch.inf)初始化min排名哨兵、负Inf初始化max；state_dict完整保存kth_value，load_state_dict原样恢复。参考：[官方源码](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.1/src/lightning/pytorch/callbacks/model_checkpoint.py)。本地没有本次Windows环境freeze及完整日志，不把参考版本冒认为Windows实际版本；下面audit命令检查实际已冻结环境中的ModelCheckpoint源码、版本、SHA256及两种真实初始化状态，不下载或更改包。

原校验把整个callbacks递归当作模型参数，导致合法kth_value Inf被拒绝。新增统一validate_checkpoint供on_save、on_load、独立inspect复用：

- 模型参数、浮点buffer、AdamW状态、EMA权重仍严格FP32且有限；Python浮点数同样拒绝非法值。
- 回调计数/指标、scheduler及loops按控制数值校验，不强制模型FP32类型；仍拒绝NaN/Inf。
- 唯一例外是ModelCheckpoint明确min/max state_key下、未选择kth_best_model_path时、方向正确的scalar kth_value Inf。不更改该tensor，不删除callback状态，不全局允许Inf。
- GradScaler要求完整字段、有限正scale、growth_factor>1、0<backoff_factor<1、有效整数interval/tracker。
- 恢复仍比较optimizer、scheduler、scaler，新增optimizer数量一致检查，避免zip掩盖缺失状态。

RF704批约265秒、日志峰值2GB是首轮训练日志证据，不是完整save/resume/export准入，也不替代torch peak_reserved检查。需重新运行必要RF Smoke。100轮纯训练按该首轮速度约7.36小时，仅粗略外推；另加验证、保存和导出，不强制20小时结束。

本地28项CPU回归通过，Python编译、zsh语法与git diff --check通过。Windows PowerShell及实际框架审查未在Mac执行。

## Mac精确增量推送

```zsh
cd /Users/hualaiwu/Documents/mmd
zsh ./r12_checkpoint_push.zsh
```

## Windows CPU回归及实际框架审查

当前用户终端、项目根目录执行；不激活或修改fusion/DEIM环境：

```powershell
Set-Location C:\Users\96451\projects\mmd
$audit = "runs/val/r12-rf-checkpoint-audit-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory $audit | Out-Null
& .\.r12-envs\rfdetr\Scripts\python.exe .\r12_rf_runtime.py 1> "$audit/framework.json" 2> "$audit/framework.stderr.log"
$auditExit = $LASTEXITCODE
Set-Content "$audit/framework.exit_code.txt" $auditExit -Encoding ascii
if ($auditExit -ne 0) { throw "Installed Lightning audit failed: $audit" }
& .\.r12-envs\rfdetr\Scripts\python.exe -m unittest tests.test_r12_rf_checkpoint tests.test_r12_rf_recover tests.test_r12_rf 1> "$audit/tests.stdout.log" 2> "$audit/tests.stderr.log"
$testExit = $LASTEXITCODE
Set-Content "$audit/tests.exit_code.txt" $testExit -Encoding ascii
if ($testExit -ne 0) { throw "CPU regressions failed: $audit" }
pwsh -NoProfile -File .\tests\test_r12_rf_only.ps1
if ($LASTEXITCODE -ne 0) { throw 'PowerShell launcher regression failed' }
Get-Content "$audit/framework.json" -Raw
```

Windows测试使用真实安装的ModelCheckpoint；Mac无Lightning依赖时执行未经改写的官方初始化方法。原始训练、buffer、EMA、优化器Inf/NaN/FP16仍拒绝；普通回调Inf、错误方向/非初始化kth_value仍拒绝；合法原始哨兵保持不变。

## 安全接续：DEIM及RT成果不重跑

新工具只接受已识别RF首轮kth_value故障、原队列80、子进程清理成功，且不存在意外RF checkpoint。原保存hook在写文件之前抛错，通常无有效checkpoint，因此新run重新执行RF第一轮，不恢复半成品。若发现任何意外checkpoint会明确停止并保留，不能据文件名猜测有效。

旧global CodeIdentity包含RF文件；直接-Resume旧Job会正确拒绝源码变化。工具以本次修复前固定3个源码hash重建旧身份，其他DEIM及共享文件必须保持原样；CPU独立inspect原DEIM两轮完整checkpoint、核对原准入、进程退出及24图cache，再给新Job写带显式迁移证据的新准入。原marker/manifest/stages/失败目录均不改。RT原cache、预测、评分和源码hash也逐项核对，仅继承已成功阶段。

```powershell
$next = Get-Date -Format yyyyMMdd-HHmmss
& .\.r11-envs\deim\Scripts\python.exe .\r12_rf_recover.py --source-job 20261127-205630 --new-job $next
if ($LASTEXITCODE -ne 0) { throw 'Strict successor verification failed; keep original evidence' }
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $next -Resume
```

这是推荐夜间路径：复用DEIM准入及RT成果→仅RF epoch1保存、恢复epoch2、24图导出验收→DEIM正式100轮→RF正式100轮及原导出/评分。没有重跑DEIM Smoke；仍保留GPU互斥、进程清理和完整身份。用户手动执行，Agent未启动GPU。

## DEIM独立正式训练备用入口

如需先运行DEIM，与上述完整Queue二选一，不同时启动：

```powershell
$deimNext = Get-Date -Format yyyyMMdd-HHmmss
& .\.r11-envs\deim\Scripts\python.exe .\r12_rf_recover.py --source-job 20261127-205630 --new-job $deimNext --kind DEIMOnly
if ($LASTEXITCODE -ne 0) { throw 'DEIM successor verification failed' }
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode DEIMOnly -JobId $deimNext -Resume
```

DEIMOnly只执行DEIM正式100轮及候选/评分，不运行RF preflight/Smoke/训练或TTA，不要求RF合规记录。若先走此入口，后续用RFOnly独立完成RF，避免再启动完整Queue重复DEIM正式训练。

## 监控与证据拉回

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $next
Get-Content "runs/val/mmd-r12-jobs/job-$next/status.json" -Raw
nvidia-smi
# 协作停止（只有用户需要时）：
# pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Stop -JobId $next
```

Mac替换实际JobId：

```zsh
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-jobs/job-YYYYMMDD-HHMMSS' runs/val/mmd-r12-jobs/
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/val/r12-rf-checkpoint-audit-YYYYMMDD-HHMMSS' runs/val/
```

没有安装依赖、修改共享Torch或自行调用CUDA。Windows实际audit、checkpoint保存/恢复/导出仍待上述命令验收；MacCPU回归不代表实机GPU通过。
