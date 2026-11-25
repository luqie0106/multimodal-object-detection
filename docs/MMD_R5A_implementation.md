# MMD R5-A 实施与执行

## Mac 增量推送

在自己的 Mac 终端执行。使用现有的 `tianxuan` SSH 配置和天选 `fusion` 环境。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file r5a_train.py --file train_bt.py --file r5a_p2.py \
  --file r5a_scene_split.py --file mmd_r5a_experiments.json \
  --file run_mmd_r5a_windows.ps1 --file r5a_windows_queue.ps1 --file r5a_windows_process.ps1 \
  --file ultralytics/cfg/models/multimodal/rgb-p2-yolo11.yaml \
  --file ultralytics/data/build.py --file ultralytics/data/dataset.py \
  --file ultralytics/data/loaders.py --file ultralytics/data/multimodal.py \
  --file ultralytics/utils/tal.py \
  --file runs/val/mmd-r5a-split.json
```

划分源于本机现有 Train2000 ZIP 和 R4-A 场景证据。需重算时可运行：

```zsh
audit_dir=$(mktemp -d /tmp/mmd-r5a-replay.XXXXXX)
python3 r5a_scene_split.py --train-archive "$HOME/Downloads/Train2000.zip" \
  --output "$audit_dir/mmd-r5a-split.json"
cmp "$audit_dir/mmd-r5a-split.json" runs/val/mmd-r5a-split.json
```

## 天选预检和 Smoke

在天选 PowerShell 7 执行：

```powershell
Set-Location C:\Users\96451\projects\mmd
foreach ($id in 'A0','A1','A2','A3','A4','A5') {
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Preflight -Experiment $id
    if ($LASTEXITCODE -ne 0) { throw "Preflight failed for $id" }
}
```

预检通过后，手动选择串行 Smoke（A0 → A1 → A2 → A3 → A4）或单组 Smoke：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode SmokeSerial
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Smoke -Experiment A1
```

补测多轮时追加 `-SmokeEpochs 2`。Smoke 默认完整走一轮 Fit 和 Select，学习率调度仍使用 60 轮配置。A5 静态预检后复用 A0 的资源 Smoke。A1 的单组结构或显存失败有独立退出码，GPU 恢复空闲后串行 Smoke 继续 A2–A4。

每个作业通过 Windows 计划任务运行，SSH 断开后继续。训练和验证的 stdout、stderr 分别写入独立文件，每 30 秒尝试采集一次 Windows commit 与 NVIDIA 显存、功耗、温度和频率。训练侧还记录每轮 CUDA allocated/reserved、optimizer step、学习率、loss、验证 fitness、辅助通道范数，以及 A0/A1 的所见最拥挤批次分配统计。

## 状态和日志

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Status
$job = (Get-Content .\runs\val\mmd-r5a-job-current.txt -Raw).Trim()
$state = Get-Content (Join-Path $job 'status.json') -Raw | ConvertFrom-Json
$state
Get-Content (Join-Path $job 'job.log') -Tail 20
```

在天选本地终端实时查看原始日志。可在两个终端分别运行 stdout 和 stderr 命令：

```powershell
$job = (Get-Content .\runs\val\mmd-r5a-job-current.txt -Raw).Trim()
$state = Get-Content (Join-Path $job 'status.json') -Raw | ConvertFrom-Json
$stage = if ($state.active_log_dir) { $state.active_log_dir } else { @($state.stage_logs)[-1] }
Get-Content (Join-Path $stage 'stdout.log') -Tail 10 -Wait
```

```powershell
$job = (Get-Content .\runs\val\mmd-r5a-job-current.txt -Raw).Trim()
$state = Get-Content (Join-Path $job 'status.json') -Raw | ConvertFrom-Json
$stage = if ($state.active_log_dir) { $state.active_log_dir } else { @($state.stage_logs)[-1] }
Get-Content (Join-Path $stage 'stderr.log') -Tail 20 -Wait
```

通过 SSH 查看摘要和退出码，进度条保留在日志：

```powershell
$job = (Get-Content .\runs\val\mmd-r5a-job-current.txt -Raw).Trim()
$state = Get-Content (Join-Path $job 'status.json') -Raw | ConvertFrom-Json
foreach ($stage in $state.stage_logs) {
    $exit = Join-Path $stage 'exit_code.txt'
    if (Test-Path -LiteralPath $exit) { "$stage exit=$((Get-Content -LiteralPath $exit -Raw).Trim())" }
    Select-String -Path (Join-Path $stage 'stdout.log') -Pattern '^R5A epoch=|^BT smoke passed' |
        ForEach-Object { $_.Line }
    $telemetry = Join-Path $stage 'telemetry.csv'
    if (Test-Path -LiteralPath $telemetry) {
        $samples = Import-Csv -LiteralPath $telemetry
        $samples | Measure-Object -Property commit_used_mib,commit_limit_mib,gpu_memory_used_mib -Maximum |
            Select-Object Property,Maximum
    }
}
$exit = Join-Path $job 'exit_code.txt'
if (Test-Path -LiteralPath $exit) { Get-Content -LiteralPath $exit }
```

## 拉回 Smoke 或正式训练结果

每次作业结束以后，在 Mac 项目目录执行下列命令。它从当前作业指针和实际阶段路径拉回现有的小型证据文件，短作业缺少遥测时仍可取回错误日志：

```zsh
cd /Users/hualaiwu/Documents/mmd
pointer=runs/val/mmd-r5a-job-current.txt
python3 sync_windows.py pull --file "$pointer"
job=$(tr -d '\r\n' < "$pointer")
python3 sync_windows.py pull --file "$job/status.json"
python3 - "$job" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys

from sync_windows import remote_files

job = sys.argv[1]
status = json.loads(Path(job, "status.json").read_text(encoding="utf-8-sig"))
paths = [f"{job}/{name}" for name in ("job.log", "exit_code.txt", "queue.json")]
for stage in status["stage_logs"]:
    if not stage:
        continue
    paths.extend(f"{stage}/{name}" for name in ("stdout.log", "stderr.log", "exit_code.txt", "ntstatus.txt", "telemetry.csv",
                       "process.json", "checkpoint.stdout.log", "checkpoint.stderr.log", "health.json"))
    match = re.fullmatch(r"(mmd-r5a-a[0-5])-(Smoke(?:Serial)?|TrainSerial)-(\d{8}-\d{6})(?:-recovery)?-logs",
                         Path(stage).name, flags=re.I)
    if match:
        slug, mode, stamp = match.groups()
        if mode.lower().startswith("smoke"):
            slug += f"-smoke-{stamp}"
        paths.extend(f"runs/rgbdt/{slug}/{name}" for name in (
            "results.csv", "args.yaml", "r5a_provenance.json", "r5a_optimizer.json",
            "r5a_epochs.jsonl", "r5a_smoke.json", "r5a_complete.json",
        ))
present = remote_files("inspect", paths=list(dict.fromkeys(paths)))
if present:
    command = ["python3", "sync_windows.py", "pull"]
    for path in present:
        command.extend(("--file", path))
    subprocess.run(command, check=True)
PY
```

## 正式训练、故障隔离和恢复

五组 Smoke 已通过，串行退出码为 0。下表使用完整 Fit + Select epoch 的实测数据，A5 借用 A0。按每组 60 轮线性估算为 **15 小时 31 分 54 秒**，另有启动、保存和最终验证开销。16 小时是预计 GPU 空窗。队列按 A0 → A2 → A1 → A5 → A3 → A4 执行，ETA 超出窗口时继续。训练和恢复都没有基于预计时长的自动停止。候选采集单独启动。

| 组 | Smoke 每轮 | CUDA 峰值 Reserved |
|---|---:|---:|
| A0 | 86.8 s | 2934 MiB |
| A2 | 212.1 s | 3078 MiB |
| A1 | 127.8 s | 6402 MiB |
| A5 | 86.8 s（暂用 A0） | 待正式运行 |
| A3 | 167.7 s | 2958 MiB |
| A4 | 250.8 s | 3180 MiB |

Mac 只推送本次变动的文件。Windows 按后续命令先跑无 GPU 故障测试和 CPU 预检，再由用户手动启动训练。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file run_mmd_r5a_windows.ps1 --file r5a_windows_queue.ps1 \
  --file r5a_windows_process.ps1 --file r5a_train.py \
  --file tests/test_r5a_windows_queue.ps1 --file tests/test_r5a_windows_process.ps1
```

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\test_r5a_windows_queue.ps1
if ($LASTEXITCODE -ne 0) { throw 'Queue acceptance tests failed' }
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\test_r5a_windows_process.ps1
if ($LASTEXITCODE -ne 0) { throw 'Native process isolation tests failed' }
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Preflight -Experiment A0
if ($LASTEXITCODE -ne 0) { throw 'R5-A CPU preflight failed' }
```

全部检查通过后，手动启动：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode TrainSerial
```

调度器直接等待每组独立的 fusion Python 进程获取原始退出码。训练脚本放行前已归入独立 Windows Job Object，异常后只清理该组进程树。stdout、stderr 和原始退出码逐次保存，重试使用单独的 `-recovery-logs` 目录。NTSTATUS 适用时写入 `ntstatus.txt`。E08 归档中的 `-1073741819` 对应 `0xC0000005`。这次原生崩溃前有 CUDA OOM 日志，具体因果关系未知。PowerShell 对直接调用的原生命令更新 `$LASTEXITCODE`，非零退出的错误传播可受 `$PSNativeCommandUseErrorActionPreference` 影响。正式调度从 `Start-Process -PassThru` 返回的进程对象读取 `ExitCode`。[PowerShell 自动变量](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_automatic_variables?view=powershell-7.6) · [Start-Process](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/start-process?view=powershell-7.6)

| 故障 | 调度行为 |
|---|---|
| CUDA OOM、Commit 不足、未知原生崩溃、CUDA 设备异常 | 核对进程退出和 GPU/Commit 恢复。显存需回到起始基线加 1024 MiB 以内，Commit 需低于 90% 且距起始基线不超过 15 个百分点。适用时执行短进程 CUDA 探测。通过验证的续训 checkpoint 允许一次恢复 |
| 局部模型或普通 Python 异常、checkpoint 无效、恢复再次失败 | 归档当前组。资源健康后执行顺序中的下一组 |
| 公共数据、依赖、权重或环境错误，进程树退出无法确认，健康检查持续失败 | 停止队列并记录依据 |
| 用户停止 | 写入协作停止标记，训练在下一工作边界退出，不进入恢复或下一组 |

`last.pt` 用原子替换写入，恢复前检查实验、seed、划分与配置摘要，以及 epoch、EMA、optimizer 和 AMP scaler。合法的恢复接续原 60 轮日程。同一次作业内每组最多恢复一次。成功还要求匹配的 60 轮完成标记。CUDA 健康探测和 CPU checkpoint 检查各有短时限，训练没有硬期限。

`queue.json` 保存各组状态、尝试记录、退出码、分类依据、失败 epoch、资源恢复结果和 checkpoint 检查结论。失败 epoch 优先取训练进度，缺失时从最后一个已记录 epoch 推定。最近 10 个完整 epoch 的平均耗时用于更新当前组 ETA，A0 的实测用于更新 A5 ETA。状态文件同时显示未启动各组的初始耗时估计和累计预计完成时间。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Status
$job = (Get-Content .\runs\val\mmd-r5a-job-current.txt -Raw).Trim()
Get-Content (Join-Path $job 'queue.json')
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_windows.ps1 -Mode Stop
```

## E 集候选采集和评分

完整 60 轮结束并冻结 Select 选中的权重后，由用户另行启动评分。每个模型生成一次 E 候选缓存，采集同一次前向的 NMS 前后结果。正式评分截取每图 Top-100。CPU 评估提供官方 12 类六字段结果、尺度和场景诊断、2×2 模态差值及场景级配对 Bootstrap。初筛 P2 的 pre-NMS 覆盖基于每图过阈值后排名前 1000 的候选，另记录过阈值的完整计数。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file run_mmd_r5a_score_windows.ps1 \
  --file r5a_collect_candidates.py --file r5a_evaluate.py
```

```powershell
Set-Location C:\Users\96451\projects\mmd
& .\run_mmd_r5a_score_windows.ps1 -Mode Start -Experiments A0,A1,A2,A3,A4,A5
& .\run_mmd_r5a_score_windows.ps1 -Mode Status
```

若某组未完成且已确认本次只评估冻结的子集，传入所选组，保留 A0 以计算配对差异。状态信息提供 `results-时间戳` 路径。评分任务完成后在 Mac 拉回对比报告：

```zsh
cd /Users/hualaiwu/Documents/mmd
pointer=runs/val/mmd-r5a-score-job-current.txt
python3 sync_windows.py pull --file "$pointer"
job=$(tr -d '\r\n' < "$pointer")
python3 sync_windows.py pull --file "$job/status.json" --file "$job/exit_code.txt"
result=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8-sig"))["detail"].removeprefix("Results: "))' "$job/status.json")
python3 sync_windows.py pull --file "$result/comparison.json"
```

候选缓存位于 `runs/val/mmd-r5a/candidates/A0.json.gz` 至 `A5.json.gz`，按需要单独拉取。分配和评分结果归档在 [R5-A 实验台账](MMD_R5A_experiment_ledger.md)。本机已通过 Python CPU 测试。Windows 的 PowerShell 故障模拟与 Job Object 实测请先按上文执行。两项只使用 CPU。
