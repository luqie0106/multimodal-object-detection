# E08 1280 分辨率训练

## E04 对照

仓库入口是根目录的 `train_yolo_3modal.py`。修改前它与 E04 的 `launch/train_yolo_3modal.py` 字节一致。E08 使用同一个 YOLO 训练实现和模型 YAML，从随机初始化训练。

| 参数 | E04 | E08 原 batch 8 配置 |
| --- | --- | --- |
| 训练、验证及比赛推理 imgsz | 1024 | 1280 |
| epoch / batch / nbs / workers | 100 / 8 / 16 / 4 | 100 / 8 / 16 / 4 |
| seed / deterministic / AMP | 0 / true / true | 0 / true / true |
| pretrained / resume | false / false | false / false |
| optimizer | auto → AdamW | auto，启动时核对 AdamW |
| 数据 | Train1400 / Val600 固定快照 | 相同清单，映射至天选数据目录 |
| 模型 / 损失 / 增强 | E04 RGBDT 七通道 YOLO11n | 沿用 E04 |

E08 启动时验证 E04 的三份原始划分快照哈希，检查三模态与标签文件，并将路径映射写入 E08 专属目录。训练器核对 CUDA、batch、模型参数数、1400/600 图与 4027 个原生验证目标。Ultralytics 仍使用现有的派生标签缓存机制。

`optimizer=auto` 的迭代数是 `ceil(1400/16) × 100 = 8800`。启动日志需出现 AdamW、组初始 LR 0.000625、betas (0.9, 0.999)、有衰减权重组 0.0005、bias 和 BN 组 0，以及阶段性累积目标 2。E04 YAML 在自动选择优化器之前保存，其中 warmup bias LR 记为 0.1。运行时 AdamW auto 把它改为 0，warmup 为 3 轮、525 个 batch，配置 warmup momentum 为 0.8。AdamW 组使用 betas，训练器的 warmup momentum 插值只适用于具有 `momentum` 字段的组。烟测保留 100 轮调度和第 1 轮的训练行为，在第 1 轮训练、验证及保存之后退出，随后执行常规 best.pt 最终验证。任何首轮 OOM 直接退出，禁用训练器默认的减 batch 重试。发现非有限损失会抛出错误。第 40 轮阈值只记录提示。

## 1. 在 Mac 同步与登录

Windows 项目根目录来自 `sync_windows.py`。Conda 路径来自此前天选 E03 启动器及 E06 记录，在第 2 步先检查文件和运行环境。评分入口同批同步，评分等正式训练完成后再运行。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 -B sync_windows.py push \
  --file train_yolo_3modal.py \
  --file e08_inference_eval.py
```

确认同步命令成功退出，再对照 Mac 的文件 SHA256，并登录 Windows PowerShell。

```bash
shasum -a 256 train_yolo_3modal.py e08_inference_eval.py
ssh -t -o StrictHostKeyChecking=yes -o ConnectTimeout=5 tianxuan
```

## 2. 在天选检查环境

在 SSH 打开的 PowerShell 执行。检查主机、同步哈希、CUDA、可用显存、功率、磁盘、登录账户和同机计算任务。笔记本驱动若把某些功率字段报为 `N/A`，保留原样。核对交互式桌面已用当前 SSH 身份登录，并在烟测期间保持登录、机器保持唤醒。发现其他重要 GPU 任务时停在此步。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$e04 = Join-Path $repo 'runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\launch\split'
Set-Location -LiteralPath $repo
if ($env:COMPUTERNAME -ne 'LAPTOP-KOVB26L9') { throw "Unexpected host: $env:COMPUTERNAME" }

Get-Item -LiteralPath @(
    $conda, "$repo\train_yolo_3modal.py", "$repo\e08_inference_eval.py",
    "$repo\ultralytics\cfg\models\multimodal\rgbdt-fusion-yolo11.yaml",
    "$repo\datasets\Train2000\visible", "$repo\datasets\Train2000\infrared",
    "$repo\datasets\Train2000\depth", "$repo\datasets\Train2000\labels",
    "$e04\multimodal_70_30.yaml", "$e04\multimodal_train_70.txt", "$e04\multimodal_val_30.txt"
) | Out-Null
Get-FileHash -Algorithm SHA256 -LiteralPath @(
    "$repo\train_yolo_3modal.py", "$repo\e08_inference_eval.py",
    "$e04\multimodal_70_30.yaml", "$e04\multimodal_train_70.txt", "$e04\multimodal_val_30.txt"
) | Format-List Hash, Path
Get-PSDrive C | Select-Object Name, @{n='FreeGiB';e={[math]::Round($_.Free / 1GB, 2)}}
whoami
quser
Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' } |
    Select-Object TaskName, State
Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Select-Object ProcessId, CommandLine

$smi = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source
& $smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,power.default_limit --format=csv
& $smi --query-compute-apps=pid,process_name,used_memory --format=csv
& $conda run --no-capture-output -n fusion python -B -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0))'
if ($LASTEXITCODE -ne 0) { throw 'fusion CUDA check failed' }
```

划分快照预期 SHA256 依次为：

```text
4a26df50eab6979914bc0201bfb698639d76cca5c9055354fefb37f7012baca8  multimodal_70_30.yaml
096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9  multimodal_train_70.txt
eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa  multimodal_val_30.txt
```

## 3. 启动独立烟测

首次烟测因 E04 划分快照缺失而在训练前退出。Windows 上的三份快照已由用户补齐并核对，恢复时直接使用现有快照。从 Mac 增量同步本次有改动的入口即可。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 -B sync_windows.py push --file train_yolo_3modal.py
ssh -t -o StrictHostKeyChecking=yes -o ConnectTimeout=5 tianxuan
```

原启动器通过 `Start-Process -NoNewWindow -PassThru` 取得进程对象。已知此组合可能丢失可读取退出码的进程句柄，即使调用了 `WaitForExit()`。首次状态的两个 `null` 与该行为一致。原脚本将空值直接用于 `exit`，所以任务显示 0。修复后通过 .NET 直接启动并持有 `cmd.exe` 进程，等它执行完唯一的 Conda 命令，再读取实际退出码。成功后仍检查产物和 CSV 轮数。启动或产物检查异常时，日志中保留错误，任务退出码为 1。

确认 GPU 空闲且 Windows 桌面已登录后，在 SSH 默认的 PowerShell 7.6.10 会话粘贴整段。计划任务沿用当前 PowerShell 可执行文件，以 Interactive / Limited 运行。新任务和新目录各使用一次。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $repo 'train_yolo_3modal.py'
$id = 'rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0-smoke-retry1'
$run = Join-Path $repo "runs\rgbdt\$id"
$task = "MMD-$id"
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($env:COMPUTERNAME -ne 'LAPTOP-KOVB26L9') { throw "Unexpected host: $env:COMPUTERNAME" }
if ((Test-Path -LiteralPath $run) -or
    (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw "E08 smoke task or directory already exists: $run"
}
Get-Item -LiteralPath $conda,$entry | Out-Null
New-Item -ItemType Directory -Path $run | Out-Null
$cmdArgs = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u "{1}" --experiment e08 --run-dir "{2}" --smoke 1>"{2}\stdout.log" 2>"{2}\stderr.log""' -f $conda,$entry,$run
$body = @'
$ErrorActionPreference = 'Stop'
$run = '__RUN__'
$status = Join-Path $run 'task_status.json'
New-Item -ItemType File -Path $status | Out-Null
$record = [ordered]@{
    launcher_pid = $PID
    started_utc = [DateTimeOffset]::UtcNow.ToString('o')
    state = 'running'
}
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
try {
    $env:PYTHONPATH = '__REPO__'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $run 'ultralytics-settings'
    $env:MPLCONFIGDIR = Join-Path $run 'matplotlib-settings'
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR,$env:MPLCONFIGDIR | Out-Null
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $env:ComSpec
    $start.Arguments = '__CMD_ARGS__'
    $start.WorkingDirectory = '__REPO__'
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($start)
    try {
        $record['cmd_pid'] = $proc.Id
        $proc.WaitForExit()
        $childCode = $proc.ExitCode
        if ($childCode -isnot [int]) { throw 'cmd.exe exit code is unavailable' }
        $record['process_exit_code'] = $childCode
        $code = $childCode
    } finally {
        $proc.Dispose()
    }
    if ($code -eq 0) {
        foreach ($file in ('args.yaml', 'results.csv', 'weights\best.pt', 'weights\last.pt')) {
            if ((Get-Item -LiteralPath (Join-Path $run $file)).Length -le 0) { throw "Empty smoke output: $file" }
        }
        $rows = @(Import-Csv -LiteralPath "$run\results.csv")
        if ($rows.Count -ne 1 -or $rows[0].epoch -ne '1') { throw 'Smoke must produce exactly epoch 1' }
    }
} catch {
    $code = 1
    $_ | Out-String | Add-Content -LiteralPath "$run\stderr.log" -Encoding utf8
} finally {
    $record['state'] = if ($code -eq 0) { 'finished' } else { 'failed' }
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
'@
$body = $body.Replace('__RUN__', $run).Replace('__REPO__', $repo).Replace('__CMD_ARGS__', $cmdArgs)
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
$worker = (Get-Process -Id $PID).Path
$action = New-ScheduledTaskAction -Execute $worker -Argument "-NoLogo -NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -TaskPath '\' -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task -TaskPath '\'
Get-ScheduledTask -TaskName $task -TaskPath '\' | Select-Object TaskName, State
```

## 4. 查烟测状态并回传

用同一条 Mac SSH 命令重连后运行以下检查。运行中可用 `nvidia-smi` 记录整卡使用量。Python 日志的 peak allocated/reserved 为 PyTorch allocator 峰值，用于比较训练加首轮验证的显存需求。

```powershell
$id = 'rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0-smoke-retry1'
$run = "C:\Users\96451\projects\mmd\runs\rgbdt\$id"
$task = Get-ScheduledTask -TaskName "MMD-$id" -TaskPath '\'
$task | Select-Object TaskName, State
$task | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
if (Test-Path -LiteralPath "$run\task_status.json") {
    Get-Content -LiteralPath "$run\task_status.json" -Raw
}
if (Test-Path -LiteralPath "$run\stdout.log") {
    Select-String -LiteralPath "$run\stdout.log" -Pattern 'E08 (optimizer|CUDA|smoke|OOM)|Image sizes|epochs completed'
    Get-Content -LiteralPath "$run\stdout.log" -Tail 12
}
if (Test-Path -LiteralPath "$run\stderr.log") {
    Get-Content -LiteralPath "$run\stderr.log" -Tail 35
}
if (Test-Path -LiteralPath "$run\results.csv") {
    Get-Content -LiteralPath "$run\results.csv" -Tail 2
}
Get-ChildItem -LiteralPath "$run\weights" -Filter *.pt -ErrorAction SilentlyContinue |
    Select-Object Name, Length
```

回传 GPU 检查、任务状态、日志摘要和 CSV 单行。烟测通过须有退出码 0、有且仅有第 1 轮、完成 600 图验证、优化器一致、日志有峰值且无 OOM 或非有限损失。首轮包含冷启动与 warmup，只用于估算完成时间。OOM 时保留现场并报告，改 batch 需另行确认。正式启动命令等烟测通过后交付，由用户核对命令再运行。


## 5. 启动正式 E08 batch 4 训练


### 原 batch 8 失败归档

原目录为 `runs/rgbdt/rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0`。配置为 100 epoch、1280、batch 8、nbs 16、workers 4、seed 0、AMP、warmup 3 轮、从头训练。日志记录 AdamW，初始 LR 0.000625，betas (0.9, 0.999)，常规累积 2。完成 4 轮训练与验证，第 4 轮 mAP50 为 0.0549，mAP50-95 为 0.0236。

| 时间（Windows 本地，UTC+8） | 证据 |
| --- | --- |
| 2026-11-22 00:42:27.657 | 计划任务启动，launcher PID 7060、cmd PID 24048 |
| 00:59:48 | `best.pt` 与 `last.pt` 最后修改，均为 16,222,440 bytes |
| 第 5 轮 | `WARNING CUDA OutOfMemoryError in TaskAlignedAssigner, using CPU` |
| 00:59:51 | Windows Application Error 1000，`python.exe`、PyTorch `c10.dll`、异常 `0xC0000005`、偏移 `0x000000000008f514`、进程 `0x6698`（26264） |
| 01:00:42.233 | 状态为 failed，进程与启动器退出码均为 `-1073741819`，对应 `0xC0000005` 访问冲突 |

已确认 OOM、CPU fallback 警告和随后发生的访问冲突。显存压力是本轮优先处理方向。CPU fallback 是否直接触发崩溃、熄屏、降频、驱动或硬件影响均未证实。权重存在和尺寸只证明文件落盘，本次使用新目录从原始模型配置初始化。

batch 降至 4 可减少单次前向和分配过程的显存压力。仓库 Trainer 仍用 `ceil(1400/max(batch,nbs))*100 = 8800` 自动选择 AdamW。常规累积从 2 变 4，weight 组衰减仍为 0.0005，BN 和 bias 组为 0，验证 loader 的 batch 从 16 变 8。warmup 仍为 3 epoch，batch 数从 525 变 1050，累积从 1 插值至 4，warmup bias LR 为 0。线性 scheduler、100 epoch 总周期和 mosaic 关闭时机沿用原配置。每个 microbatch 的 BatchNorm 统计、warmup 中的优化步和样本分组可能改变。原生 TaskAlignedAssigner 的 CPU fallback 行为保留，日志查询将它视为稳定性异常。

### 正式启动

本次直接从原模型配置、seed 0 重新初始化并跑 100 轮，前六轮自然观察，完成第六轮后继续。同步仅需训练入口。在 Mac 宿主机执行：

```bash
cd /Users/hualaiwu/Documents/mmd
python3 -B sync_windows.py push --file train_yolo_3modal.py &&
  ssh -t -o StrictHostKeyChecking=yes -o ConnectTimeout=5 tianxuan
```

确认 GPU 空闲、天选接电并保持桌面登录和唤醒后，在 SSH 默认的 PowerShell 中运行整段。启动块会检查 Conda 和训练入口存在，并拒绝使用已有任务名或目录。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $repo 'train_yolo_3modal.py'
$id = 'rgbdt-e08-imgsz1280-100epoch-b4-nbs16-w4-seed0'
$run = Join-Path $repo "runs\rgbdt\$id"
$task = "MMD-$id"
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($env:COMPUTERNAME -ne 'LAPTOP-KOVB26L9') { throw "Unexpected host: $env:COMPUTERNAME" }
if ((Test-Path -LiteralPath $run) -or
    (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw "E08 formal task or directory already exists: $run"
}
Get-Item -LiteralPath $conda,$entry | Out-Null
New-Item -ItemType Directory -Path $run | Out-Null
$cmdArgs = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u "{1}" --experiment e08-b4 --run-dir "{2}" 1>"{2}\stdout.log" 2>"{2}\stderr.log""' -f $conda,$entry,$run
$body = @'
$ErrorActionPreference = 'Stop'
$run = '__RUN__'
$status = Join-Path $run 'task_status.json'
New-Item -ItemType File -Path $status | Out-Null
$record = [ordered]@{
    launcher_pid = $PID
    started_utc = [DateTimeOffset]::UtcNow.ToString('o')
    state = 'running'
}
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
try {
    $env:PYTHONPATH = '__REPO__'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $run 'ultralytics-settings'
    $env:MPLCONFIGDIR = Join-Path $run 'matplotlib-settings'
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR,$env:MPLCONFIGDIR | Out-Null
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $env:ComSpec
    $start.Arguments = '__CMD_ARGS__'
    $start.WorkingDirectory = '__REPO__'
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($start)
    try {
        $record['cmd_pid'] = $proc.Id
        $proc.WaitForExit()
        $childCode = $proc.ExitCode
        if ($childCode -isnot [int]) { throw 'cmd.exe exit code is unavailable' }
        $record['process_exit_code'] = $childCode
        $code = $childCode
    } finally {
        $proc.Dispose()
    }
    if ($code -eq 0) {
        foreach ($file in ('args.yaml', 'results.csv', 'weights\best.pt', 'weights\last.pt')) {
            if ((Get-Item -LiteralPath (Join-Path $run $file)).Length -le 0) { throw "Empty E08 output: $file" }
        }
        $rows = @(Import-Csv -LiteralPath "$run\results.csv")
        if ($rows.Count -ne 100 -or $rows[-1].epoch -ne '100') { throw 'Formal E08 must complete 100 epochs' }
    }
} catch {
    $code = 1
    $_ | Out-String | Add-Content -LiteralPath "$run\stderr.log" -Encoding utf8
} finally {
    $record['state'] = if ($code -eq 0) { 'finished' } else { 'failed' }
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
'@
$body = $body.Replace('__RUN__', $run).Replace('__REPO__', $repo).Replace('__CMD_ARGS__', $cmdArgs)
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
$worker = (Get-Process -Id $PID).Path
$action = New-ScheduledTaskAction -Execute $worker -Argument "-NoLogo -NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -TaskPath '\' -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task -TaskPath '\'
Get-ScheduledTask -TaskName $task -TaskPath '\' | Select-Object TaskName, State
```

### 查询进度和预计剩余时间

```powershell
$id = 'rgbdt-e08-imgsz1280-100epoch-b4-nbs16-w4-seed0'
$run = "C:\Users\96451\projects\mmd\runs\rgbdt\$id"
$task = Get-ScheduledTask -TaskName "MMD-$id" -TaskPath '\'
$task | Select-Object TaskName, State
$task | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
if (Test-Path -LiteralPath "$run\task_status.json") {
    Get-Content -LiteralPath "$run\task_status.json" -Raw
}
if (Test-Path -LiteralPath "$run\results.csv") {
    $recent = @(Import-Csv -LiteralPath "$run\results.csv" | Select-Object -Last 6)
    $recent | Format-Table epoch,time,'train/box_loss','val/box_loss','metrics/mAP50(B)','metrics/mAP50-95(B)' -AutoSize
    if ($recent.Count -gt 0) {
        $epoch = [int]$recent[-1].epoch
        "Completed epochs $epoch/100"
        if ($recent.Count -ge 2 -and $epoch -lt 100) {
            $seconds = ([double]$recent[-1].time - [double]$recent[0].time) / ($recent.Count - 1)
            "Estimated remaining training time $([TimeSpan]::FromSeconds($seconds * (100 - $epoch)).ToString())"
        }
    }
}
if (Test-Path -LiteralPath "$run\stdout.log") { Get-Content -LiteralPath "$run\stdout.log" -Tail 12 }
if (Test-Path -LiteralPath "$run\stderr.log") { Get-Content -LiteralPath "$run\stderr.log" -Tail 35 }
$logs = @("$run\stdout.log", "$run\stderr.log") | Where-Object { Test-Path -LiteralPath $_ }
if ($logs) {
    Select-String -LiteralPath $logs -Pattern 'E08 optimizer=|E08 b4 epoch=|CUDA OutOfMemory|out of memory|using CPU|non-finite|0xC0000005' |
        Select-Object -Last 20 -ExpandProperty Line
}
Get-ChildItem -LiteralPath "$run\weights" -Filter *.pt -ErrorAction SilentlyContinue |
    Select-Object Name, Length, LastWriteTime
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
```

前六轮验收时，核对 CSV 有完整 epoch 1–6、各轮训练及验证损失有限、日志含 batch 4、AdamW 参数、1050 warmup batch 和第 4–6 轮实际 accumulate=4，且无 OOM、CPU fallback 或原生崩溃。正在运行的任务应继续推进；最终完成时需要输出 100 行并核对任务、子进程和启动器退出码均为 0，且两个权重非空。PyTorch 两个 peak 字段是从启动起的累计峰值，`nvidia-smi` 的 free 是查询时整卡余量，两者一起记录。batch 4 稳定性及耗时均以远端实测为准。若再次 OOM 或发生其他异常，保留现场并报告。

## 比赛评分

E06 CLI 固定 E03/E04 和 1024，E08 使用独立入口 `e08_inference_eval.py`，直接调用现有 E05 评分器和 E06 配对 Bootstrap。正式 best.pt 在 Val600 上用 1280、FP32、single、conf 0.001、NMS IoU 0.70。沿用 E06 在过滤合法框之前最多收集 1000 个 NMS 候选的流程，过滤后交给评分器的每图上限为 100。E04 直接读取 Windows 上 E06 的 `results/e04/single/candidates`，使用验证清单、标签哈希和已知分数复核基准。

输出三项总指标、12 类 AP、E08−E04 差值、种子 0 的 1000 次配对 Bootstrap 95% 区间，以及原图 S/M/L 尺度的漏检、定位不足、类别错误、同类命中与 IoU。分尺度 AP 用 GT 与预测各自面积过滤，在比赛 AP 核心实现上计算诊断近似值。主判据为 mAP50-95 提升至少 1.0 pp、Bootstrap 下界大于 0、AP75 持平或提高、M 档近似 mAP50-95 提高。

## 原 batch 8 的历史断点恢复说明

以下流程仅绑定原 batch 8 ID。当前 batch 4 正式训练从头运行。

`last.pt` 在每个完整 epoch 验证和写 CSV 后保存，内部 epoch 从 0 开始。当前 `save=True`，`save_period=-1`，所以没有周期备份。训练版 checkpoint 含 EMA、EMA 更新计数、AdamW 状态、AMP scaler、训练配置和最佳指标。原始训练模型 FP32 权重、随机数生成器、dataloader 进度和 scheduler state_dict 没有单独保存。原生恢复用 EMA 初始化训练模型，重建 scheduler 并按已完成 epoch 恢复调度位置。checkpoint 中的 EMA 与部分优化器张量为 FP16。重启后样本及增强顺序、随机状态和梯度累积相位可能与未中断运行不同。

最终验证前会剥除 `last.pt` 与 `best.pt` 的优化器、scaler 和 epoch 信息。烟测权重只用于验收烟测。如果正式任务在第一轮保存前失败、`last.pt` 损坏或已经剥除恢复状态，且没有其他已保留的完整训练 checkpoint，需要从头训练。最后一轮训练已完成但最终验证失败时，保留权重和 CSV，单独补做验证。原始 `last.pt` 直接覆盖写入，文件存在不能证明最后一次保存成功。

恢复只针对已退出的正式 E08。保留原目录和 traceback，确认是 CUDA OOM 以及 GPU 空闲，再由用户确认恢复。新脚本校验正式运行身份、checkpoint 状态和原始数据清单，继承训练参数和最佳模型，复制已完成轮次的 CSV 到独立目录。CSV 的 `time` 在每次恢复后重新计时，可按轮次区分各段。验收时核对日志里的 `Resuming training ... from epoch ... to 100 total epochs`、AdamW 参数和 `accumulate=2`。恢复首轮遇到 OOM 时直接失败，不会自动减 batch 或重启。原生 resume 支持显式覆盖 `batch`，但改为 4 会把目标梯度累积从 2 变成 4，每轮 batch 从 175 变为 350，warmup 从 525 变为约 1050 个 batch，也会影响 BN 和优化步边界。原有 AdamW 状态会恢复，线性学习率仍按 epoch 重建。此启动命令固定 batch 8。恢复经历应记录在 E04/E08 单变量对照中；改 batch 的结果另作对照。

### 恢复命令

仅在正式 E08 发生 OOM 且用户确认后，从 Mac 宿主机同步新增脚本，再 SSH 进入默认 PowerShell。

```bash
cd /Users/hualaiwu/Documents/mmd
python3 -B sync_windows.py push --file resume_e08.py &&
  ssh -t -o StrictHostKeyChecking=yes -o ConnectTimeout=5 tianxuan
```

以下命令以首次正式恢复为例。源任务必须已退出。保留源任务和文件，恢复任务以当前账户 Interactive / Limited 运行，断开 SSH 后可继续。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$id = 'rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0'
$source = Join-Path $repo "runs\rgbdt\$id"
$sourceTask = Get-ScheduledTask -TaskName "MMD-$id" -TaskPath '\'
if ($sourceTask.State -in @('Running', 'Queued')) { throw 'Source E08 task is still active' }
$previous = Get-Content -LiteralPath "$source\task_status.json" -Raw | ConvertFrom-Json
if ($previous.state -notin @('failed', 'finished') -or $null -eq $previous.exit_code -or $previous.exit_code -eq 0) {
    throw 'Source E08 has no confirmed failure'
}
if (!(Select-String -LiteralPath "$source\stderr.log" -Pattern 'CUDA out of memory|torch\.(cuda\.)?OutOfMemoryError' -Quiet)) {
    throw 'Source traceback does not show CUDA OOM'
}
$destination = Join-Path $repo "runs\rgbdt\$id-resume1"
$task = "MMD-$id-resume1"
$entry = Join-Path $repo 'resume_e08.py'
Get-Item -LiteralPath $conda,$entry,"$source\weights\last.pt" | Out-Null
if ((Test-Path -LiteralPath $destination) -or
    (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw 'Resume destination or task already exists'
}
New-Item -ItemType Directory -Path $destination | Out-Null
$argsLine = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u "{1}" --source-run {2} --attempt 1 1>"{3}\stdout.log" 2>"{3}\stderr.log""' -f $conda,$entry,$id,$destination
$body = @'
$ErrorActionPreference = 'Stop'
$run = '__RUN__'
$status = Join-Path $run 'task_status.json'
New-Item -ItemType File -Path $status | Out-Null
$record = [ordered]@{ state = 'running'; started_utc = [DateTimeOffset]::UtcNow.ToString('o') }
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
try {
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:YOLO_CONFIG_DIR = Join-Path $run 'ultralytics-settings'
    $env:MPLCONFIGDIR = Join-Path $run 'matplotlib-settings'
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR,$env:MPLCONFIGDIR | Out-Null
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $env:ComSpec
    $start.Arguments = '__ARGS__'
    $start.WorkingDirectory = '__REPO__'
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($start)
    try {
        $proc.WaitForExit()
        $childCode = $proc.ExitCode
        if ($childCode -isnot [int]) { throw 'cmd.exe exit code is unavailable' }
        $record['process_exit_code'] = $childCode
        $code = $childCode
    } finally {
        $proc.Dispose()
    }
} catch {
    $code = 1
    $_ | Out-String | Add-Content -LiteralPath "$run\stderr.log" -Encoding utf8
} finally {
    $record['state'] = if ($code -eq 0) { 'finished' } else { 'failed' }
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
'@
$body = $body.Replace('__RUN__', $destination).Replace('__ARGS__', $argsLine).Replace('__REPO__', $repo)
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
$worker = (Get-Process -Id $PID).Path
$action = New-ScheduledTaskAction -Execute $worker -Argument "-NoLogo -NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -TaskPath '\' -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task -TaskPath '\'
```

查询时沿用第 4 节，将 `$id` 切换为 `rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0-resume1`。脚本支持下一次人工确认的恢复，从 `-resume1` 作为源运行并传入 `--attempt 2`。每次恢复都写独立目录。
