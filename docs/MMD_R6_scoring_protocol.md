# MMD R6 正式比赛口径评分协议

2026-11-25。新增 `r6_score.py`、`run_mmd_r6_score_windows.ps1` 和CPU回归测试 `tests/test_r6_score.py`。依赖已经部署的R4/R5评分模块及 `r5a_windows_process.ps1`。实际GPU任务由用户手动启动。

## 评分范围

原R1使用历史候选，P0/P3 best/last各按1280、FP32、batch1、rect、conf0.001、NMS0.7、max_det1000采集H600。按checkpoint state_dict摘要去重，同张量同输入同配置只采集一次。权重SHA校验针对本地可信训练产物，不接受外部任意checkpoint。

冻结F1其他成员、权重、WBF0.75与官方Top100不变，分别替换 `r1_1280`。原R1的flip、1536及切片分支保留。报告包含R1、四个专项权重单模型、原F1、四种替换及A1/A2各与四种专项权重联合替换，总计18例。A1/A2依据既有E84和E300结果预先选定，联合结果属于探索性分析。

H600用于回放。E84是R5-A E与旧H600交集，84张，旧模型未训练这些图像，但参与过历史验证选择。按现有场景组进一步隔离只剩4张。各作用域均报告12类固定宏平均、AP50、AP75、AP90（by_iou的0.90）、逐类AP、IoU50/75/90最大匹配召回、候选数、贪心重复FP和平均最佳同类IoU。平均IoU包含背景框且不是标准定位误差分解，不应单独作为定位改善证据。当前没有输出完整置信排序相关性或TIDE归因，排序质量可用AP/召回/重复FP辅助判断。

E300有216张进入R1旧训练集。现有评分不额外对E300补采旧F1全部分支，避免用受污染评估扩张GPU开销。4张场景子集不能承担有效模型选择。不存在已证实足够大且对全体历史模型和搜索完全独立的现成集合。

## Windows运行前检查

preflight验证R6 20轮完成标记、source=r1、split摘要、训练阶段退出0、best/last SHA和实际张量摘要，记录CSV推断的最佳轮次及checkpoint epoch。Ultralytics最终strip会把epoch改为-1，CSV最佳轮次属于可恢复的选择证据，不应当作checkpoint中仍保留原始epoch。缓存校验复用历史F1原始来源摘要。若原始产物缺失或摘要冲突则失败，修复原件后重新建立新job目录。

启动器复用计划任务、共享GPU互斥锁、计算进程检查及子进程隔离。每个阶段独立stdout、stderr、process和退出码，失败停止后续阶段。任务没有固定时间上限。完成后检查comparison协议、必需评分项及ZIP存在。GPU锁在推理完成后释放，CPU评分继续运行。

## 操作命令

Mac精确推送。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push --file r6_score.py --file run_mmd_r6_score_windows.ps1
```

Windows PowerShell手动启动。

```powershell
cd C:\Users\96451\projects\mmd
pwsh -NoProfile -File .\run_mmd_r6_score_windows.ps1 -Mode Start
```

Windows检查与日志尾部。通过SSH检查也只取尾部，避免在终端持续流式输出。

```powershell
pwsh -NoProfile -File .\run_mmd_r6_score_windows.ps1 -Mode Status
$j = 'runs/val/mmd-r6-score/job-20261125-124253'
Get-Content "$j/status.json"
$stage = (Get-Content "$j/current-stage.txt" -Raw).Trim()
Get-Content "$stage/stdout.log" -Tail 30
Get-Content "$stage/stderr.log" -Tail 30
if (Test-Path "$j/exit_code.txt") { Get-Content "$j/exit_code.txt" }
```

Mac精确拉回摘要。

```bash
python3 sync_windows.py pull \
  --file runs/val/mmd-r6-score/job-20261125-124253/plan.json \
  --file runs/val/mmd-r6-score/job-20261125-124253/status.json \
  --file runs/val/mmd-r6-score/job-20261125-124253/exit_code.txt \
  --file runs/val/mmd-r6-score/job-20261125-124253/results/comparison.json
```

失败时按status指向阶段拉回日志，例如。

```bash
python3 sync_windows.py pull \
  --file runs/val/mmd-r6-score/job-20261125-124253/preflight/stdout.log \
  --file runs/val/mmd-r6-score/job-20261125-124253/preflight/stderr.log
```

## 验证和限制

本机Python编译与模块导入通过。CPU清单交集断言得到600/84/4，重复框合成检查通过。评分3项和现有R6训练3项unittest共6项通过，包括场景泄漏回归及完整loss反向传播。PowerShell未安装，尚未做解析或Windows实机运行。没有自动启动GPU任务。

2400张前向，GPU占用暂估20–60分钟，当前没有吞吐实测。H600全部18例CPU评分和WBF另需时间。依赖远端已有完整候选、训练完成标记及stage退出文件，缺失将明确失败。当前job目录按训练时间固定，同名目录已存在时拒绝覆盖，需要保留日志后显式处理失败目录再启动。

新增机制仅为权重/训练/缓存完整性检查、失败停止和同张量去重。没有新增自动重试、兼容层或备用推理路径。
