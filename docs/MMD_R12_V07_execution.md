# R12 RT TTA统计与V07固定双尺度提交准备

2026-11-27。正式生产基准：V06 F3+RTfull，比赛54.2%。本任务只做CPU统计和可执行准备，未启动GPU、未提交比赛、不重训、不搜索权重。

## 已完成真实统计

输入为已拉回的 `runs/val/mmd-r12-jobs/job-20261127-194144/rt-views/score.json` 及其已融合预测缓存。逐份检查prediction SHA256并用统一评分器重算点估计，结果与原score.json完全一致。真值与尺寸复用已有R9-B H600缓存（记录SHA256），600图ID必须与固定split和RT原报告相符，不读取Test1000。

600图、364场景，scene-block paired bootstrap 200次，seed20261124，固定12类、缺席类别AP=0：

| 指标 | 双尺度相对原RT1024 w4的点增益 | 95%场景配对区间（pp） | 重采样中正增益比例 |
|---|---:|---|---:|
| mAP50–95 | +0.343819 pp | [-0.135963,+0.877462] | 94.5% |
| AP50 | +0.155977 pp | [-0.346908,+1.108177] | 75.5% |
| AP75 | +1.054165 pp | [+0.436040,+1.879123] | 100% |
| AP90 | -0.221982 pp | [-4.175530,+1.186932] | 39.5% |
| AP95 | +0.070636 pp | [-0.259131,+0.219384] | 68% |

基准52.983937%，双尺度53.327756%，符合预设+.3pp、AP90下降<.5pp的候选筛选门槛。mAP区间跨0，不能声称95%统计显著，也不能把94.5%当作p值或线上必涨概率。去掉8个最大场景中的任一个，mAP增益仍为+.319176至+.470433pp；没有依赖单个最大场景。tricycle下降约.816780pp，ball提升约2.013629pp，需保留逐类差异。H600是历史多次筛选后的条件不确定性，未校正多重选择，也不包含训练随机性；RT1400的H600结论向RTfull迁移仍属待验证假设。

原始统计结果：`runs/val/mmd-r12-v07-statistics-20261127.json`；stdout/stderr同目录 `mmd-r12-v07-statistics.{stdout,stderr}.log`。研究已足够支持固定候选部署准备，不增加bootstrap轮数、权重搜索或训练。

重现（Mac，仅CPU，已有缓存）：

```zsh
/Users/hualaiwu/.conda/envs/fusion/bin/python r12_v07_statistics.py \
  --source runs/val/mmd-r12-jobs/job-20261127-194144/rt-views \
  --output runs/val/mmd-r12-v07-statistics-rerun.json
```

## V07固定实现

- 验证V06生产manifest、results.zip及RTfull完整epoch100身份，复用原有F3全部原始成员候选与其权重；不能把F3最终top100作为一个融合成员。
- 原RTfull1024候选必须存在且满足V06同一raw300协议；缺失即停止，绝不重新推理该路。
- 仅新增同一RTfull checkpoint的1280 Test1000推理：conf=.001,max_det=300,batch1,FP32,rect=False，保留原始归一化候选与完整来源。
- 两路RT分别class-aware NMS IoU=.70，权重2/2。原YOLO成员/权重、WBF .75/avg/no-overflow、conf>.001和final top100保持。
- 生成results.zip、官方test_ids.json、submission_manifest.json、project_version.zip；`audit`独立CPU入口重新从全部原始候选逐图回放融合，并逐字节比较ZIP中全部1000个TXT，写independent_audit.json。
- 不读取Test1000标签，不用Test1000选择权重或checkpoint，不自动提交。

## Mac精确新增文件推送

这些文件应与DEIM恢复补丁统一推送，完成后再在Windows生成R12接续Job的源码身份：

```zsh
python3 sync_windows.py push \
  --file r12_v07_submission.py \
  --file r12_v07_statistics.py \
  --file run_mmd_r12_v07_windows.ps1 \
  --file tests/test_r12_v07_submission.py \
  --file docs/MMD_R12_V07_execution.md
```

Python CPU回归4项通过，覆盖RT两路分别NMS与固定2/2权重、复用缓存不触发CUDA、独立回放识别错误TXT、拒绝RT1400作为V06生产亲本。Python编译与git diff --check通过。未在本机执行Windows/PowerShell/CUDA验收（无pwsh）；真实Test1000材料尚未生成。

Windows CPU测试与语法检查：

```powershell
& C:\Users\96451\.conda\envs\fusion\python.exe -m unittest discover -s tests -p test_r12_v07_submission.py -v
$tokens=$null; $errors=$null
[Management.Automation.Language.Parser]::ParseFile((Resolve-Path .\run_mmd_r12_v07_windows.ps1), [ref]$tokens, [ref]$errors) | Out-Null
if ($errors.Count) { throw ($errors | Out-String) }
```

## 用户手动启动V07，再自动接续R12

先使用DEIM恢复补丁的 `r12_deim_recover.py` 生成新的R12接续Job，确认它只引用成功RT TTA结果、没有启动GPU；把其JobId填到下面 `$resumeR12`。**不要先启动该R12接续Job**，由V07成功后自动调度。`$testZip`填写V06使用的官方Test1000 ZIP实际路径。

```powershell
$resumeR12 = '实际新R12接续JobId'
$testZip = '实际官方Test1000.zip路径'
$v07 = Get-Date -Format 'yyyyMMdd-HHmmss'
pwsh -NoProfile -File .\run_mmd_r12_v07_windows.ps1 -Mode Start -JobId $v07 -TestZip $testZip -ResumeR12JobId $resumeR12
```

V07使用独立计划任务WAIT-R12-V07、共享Local\MMD-R5A-GPU互斥锁、活动CUDA进程与资源健康检查、Job Object子树清理、stdout/stderr直写与无限执行时限；不停止任何其他作业。执行preflight→唯一新增1280推理→pack→verify→独立audit→project。全部成功后先释放GPU互斥锁，再调用现有R12 `Queue -JobId <接续Job> -Resume` 调度入口，不等待线上提交或分数。handoff命令与退出码在V07 Job的r12-resume日志/JSON中；handoff失败会明确标记，不能伪装R12已恢复。

如果已经启动了R12接续正式队列，V07必须等共享锁；为保证本轮V07优先且无竞争，请按上述顺序仅手动启动V07。可选 `-AfterR12JobId` 仅供另一种“先完成R12再执行V07”安排，与 `-ResumeR12JobId` 互斥；本次不要使用它。

监控/停止V07（不影响R12停止状态）：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_v07_windows.ps1 -Mode Status -JobId $v07
Get-Content "runs/val/mmd-r12-v07-jobs/job-$v07/r12-resume.json"
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $resumeR12
# 仅需要停止V07时：
pwsh -NoProfile -File .\run_mmd_r12_v07_windows.ps1 -Mode Stop -JobId $v07
```

成功材料拉回（Mac，填实际V07 JobId）：

```zsh
v07=实际V07JobId
mkdir -p runs/val/mmd-r12-v07-jobs
scp -r "tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-v07-jobs/job-$v07" runs/val/mmd-r12-v07-jobs/
```

提交文件是该Job的 `V07/results.zip`，代码包 `V07/project_version.zip`；manifest与独立audit一起保留。仅用户人工提交V07，不会影响已经冻结的V06生产材料。
