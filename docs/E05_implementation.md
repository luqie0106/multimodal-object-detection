# E05 比赛评分口径验证

## 数据与权重

在天选的 `C:\Users\96451\projects\mmd` 下运行，使用 `fusion` 环境。入口 `e05_competition_eval.py` 接收 `--e02`、`--e03`、`--e04`、`--val-list`、`--dataset`、`--output` 和 `--device`。三份权重必须分别指向不同的 `best.pt`。

| 实验 | `runs/rgbdt/` 下的 Run | 训练 CSV 峰值 | 当前证据 |
| --- | --- | --- | --- |
| E02 | `rgbdt-100epoch-w4-seed0-20261121-015751-114592Z` | Epoch 98，0.25371 | Mac `weights/best.pt` 为 5,532,657 bytes |
| E03 | `rgbdt-e03-150epoch-nbs64-w4-seed0-20261121` | Epoch 138，0.30520 | 天选恢复日志记录 `weights/best.pt` 被剥离优化器并用于最终验证，日志大小约 5.5 MB。Mac 缺该文件，当前远端大小和存在性待核实 |
| E04 | `rgbdt-e04-100epoch-nbs16-w4-seed0-20261121` | Epoch 87，0.30280 | Mac `weights/best.pt` 为 5,532,593 bytes，原训练根目录 `D:\project\mmd` |

E02 和 E04 的 PyTorch ZIP 元数据均引用仓库内的 `DetectionModel` 与 `ThreeModalFusion`。本轮未反序列化模型。表中 Epoch 来自训练 CSV 峰值，文件名、大小或 ZIP 元数据无法单独证明权重内部的保存轮次。

三份模型都使用 E04 启动快照中的原始 E02 `launch/split/multimodal_val_30.txt`。E04 启动脚本已记录该划分的来源。本轮沿用该快照，保留图片顺序，把清单路径映射到天选的 `datasets\Train2000\visible`，并要求恰好 600 个不同文件名。实际 GT 由仓库的 `img2label_paths` 定位。入口读取原始 GT TXT，同一份 GT 同时用于两个评分口径。

### GT 上界容差

仓库的 `verify_image_label` 允许归一化 GT 坐标最大为 `1.01`，并保留通过检查的坐标。七通道验证的 `LetterBox` 和 `Format` 只执行缩放、填充及格式转换，检测验证器将 GT 转为角点后直接计算 IoU。E05 对 GT 使用相同上界并保留原始坐标，预测仍使用 `[0, 1]`。E05 原有的类别、坐标下界和正宽高检查保持不变，超出容差仍报出文件和行号。

首跑已知触发点为 `003817.txt:3` 的 `height=1.00185`。人工用例保留 3 行 GT，触发容差 1 个框。全验证集触发数量尚未测量。后续运行读取 GT 后在 stdout 输出汇总，成功结束时写入 `comparison.json` 的 `gt_ingestion.retained_above_one`，每个框最多计一次。

## 比赛评分与诊断复算

依据 [比赛说明](跨校竞赛说明.pdf) 附件 1 第 3–7 页，类 ID 0–11 对应 person、boat、animal、seat、sign、bicycle、car、ball、light、garbage can、uav、tricycle。GT 每行五列，预测每行六列，均用归一化中心坐标、宽和高。预测的第六列为置信度。每张图片输出同名 TXT，零预测时输出空文件。跨类别按置信度取每图前 100 框，非法类别、坐标或置信度的预测无效。

每个类别和 IoU 阈值独立匹配。全验证集按置信度递减，每条预测只与同图同类且未匹配的 GT 比较，IoU ≥ 阈值才记 TP。阈值为 0.50 至 0.95，步长 0.05。PDF 第 6 页正文明确写召回率“大于”采样点，因此实现对 0.00–1.00 共 101 点取严格 `R > r` 精度包络的算术平均。按照该文字和空包络计零的约定，完美预测的 AP 为 100/101。mAP 先对全部 12 类平均，再对 10 个阈值平均。

PDF 未定义的细节采用以下约定。多个可用 GT 取最高 IoU，IoU 并列按 GT 标签行顺序。置信度并列按验证清单和预测顺序。先剔除无效预测再截断，零宽高框无效，零 GT 类 AP 计 0 并进入类别均值，GT 重复行按原文件保留。官方评测程序未取得，无法验证对这些边界及召回端点的实现细节。

推理复用项目提交链路的 `YOLO.predict`、七通道读取、letterbox、类别感知 NMS 和原图坐标变换。三份权重统一 GPU `0`、FP32、`imgsz=1024`、`batch=1`、矩形 letterbox、置信度 `0.25`、NMS IoU `0.70` 和每图上限 `100`。同一份过滤后的预测分别送入比赛规则和仓库的 `DetectionValidator._process_batch`、`DetMetrics`。后者标记为 `native_diagnostic`，因为输入候选、GT 处理和坐标空间与训练时的原生验证流程不同。两种口径分别输出 mAP50、mAP50-95、AP75、每类 AP 和各 IoU 阈值 AP，另输出每图框数和三组成对总体指标差值。

## Mac 定向同步

本轮通过 SSH 别名 `tianxuan` 连接，OpenSSH 返回 `Operation not permitted`。以下命令供能连接天选的 Mac 终端执行。先单独拉取 E03，成功后再部署入口与依赖。`--missing-only` 保留已有同大小文件，发现尺寸冲突立即停止。这项检查只验证尺寸，不能证明内容完全一致。

```bash
cd /Users/hualaiwu/Documents/mmd

python3 sync_windows.py pull --missing-only \
  --file runs/rgbdt/rgbdt-e03-150epoch-nbs64-w4-seed0-20261121/weights/best.pt

python3 sync_windows.py push --file e05_competition_eval.py

python3 sync_windows.py push --missing-only \
  --file runs/rgbdt/rgbdt-100epoch-w4-seed0-20261121-015751-114592Z/weights/best.pt \
  --file runs/rgbdt/rgbdt-e04-100epoch-nbs16-w4-seed0-20261121/weights/best.pt \
  --file runs/rgbdt/rgbdt-e04-100epoch-nbs16-w4-seed0-20261121/launch/split/multimodal_val_30.txt
```

每条命令均可加 `--dry-run`。如果 E03 拉取找不到远端源文件，先核实恢复日志记录的路径，不替换为 `last.pt`。E03 若从同一目标机成功拉取，正式运行直接复用该远端副本。

## SSH 登录

```bash
ssh -t tianxuan powershell.exe -NoProfile
```

## 后台启动

同步成功并准备正式运行时，在天选的 PowerShell 粘贴以下整段。它注册并触发手动启动的 `MMD-E05` 计划任务，以 `laptop-kovb26l9\96451` 的有限权限和 `S4U` 非交互登录执行。任务计划程序启动进程，SSH 会话退出后可继续运行。本轮未注册计划任务，天选账户的 S4U 权限及该登录模式下的 CUDA 未验证。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$run = Join-Path $repo 'runs\val\e05-competition'
$task = 'MMD-E05'
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($account -ne 'laptop-kovb26l9\96451') { throw "Unexpected SSH account: $account" }
if ((Test-Path -LiteralPath $run) -or (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw "E05 task or output directory already exists: $run"
}

$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $repo 'e05_competition_eval.py'
$weights = @(
    "$repo\runs\rgbdt\rgbdt-100epoch-w4-seed0-20261121-015751-114592Z\weights\best.pt"
    "$repo\runs\rgbdt\rgbdt-e03-150epoch-nbs64-w4-seed0-20261121\weights\best.pt"
    "$repo\runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\weights\best.pt"
)
$val = "$repo\runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\launch\split\multimodal_val_30.txt"
$dataset = "$repo\datasets\Train2000"
Get-Item -LiteralPath (@($conda, $entry, $val, $dataset) + $weights) | Out-Null
New-Item -ItemType Directory -Path $run | Out-Null

$cmdArgs = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u -X utf8 "{1}" --e02 "{2}" --e03 "{3}" --e04 "{4}" --val-list "{5}" --dataset "{6}" --output "{7}\results" --device 0"' -f $conda,$entry,$weights[0],$weights[1],$weights[2],$val,$dataset,$run
$body = @'
$ErrorActionPreference = 'Stop'
$run = 'C:\Users\96451\projects\mmd\runs\val\e05-competition'
$existing = @('stdout.log', 'stderr.log', 'exit_code.txt', 'results') |
    Where-Object { Test-Path -LiteralPath (Join-Path $run $_) }
if ($existing) { throw "E05 output already exists: $run" }
$code = 1
try {
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList '__CMD_ARGS__' -WorkingDirectory 'C:\Users\96451\projects\mmd' -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -PassThru -Wait
    $code = $process.ExitCode
} catch {
    $_ | Out-String | Add-Content -LiteralPath "$run\stderr.log"
} finally {
    Set-Content -LiteralPath "$run\exit_code.txt" -Value $code -Encoding ascii
}
exit $code
'@
$body = $body.Replace('__CMD_ARGS__', $cmdArgs)
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
$powershell = (Get-Command powershell.exe -ErrorAction Stop).Source
$action = New-ScheduledTaskAction -Execute $powershell -Argument "-NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -TaskPath '\' -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task -TaskPath '\'
```

任务或目录已存在时，启动块会停止。它不会覆盖结果。注册或启动报错时，保留错误用于排查。

## 重连后查看状态、日志、退出码

再次 SSH 登录后查询任务状态和实验 Python PID：

```powershell
$run = 'C:\Users\96451\projects\mmd\runs\val\e05-competition'
$task = Get-ScheduledTask -TaskName 'MMD-E05' -TaskPath '\'
$task | Select-Object TaskName, State
$task | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
if (Test-Path -LiteralPath "$run\results\process.json") {
    Get-Content -LiteralPath "$run\results\process.json" -Raw | ConvertFrom-Json
}
```

查看或追踪日志：

```powershell
Get-Content -LiteralPath "$run\stdout.log" -Encoding utf8 -Tail 40
Get-Content -LiteralPath "$run\stderr.log" -Encoding utf8 -Tail 40
# 在 stdout 命令末尾加 -Wait 可持续查看进度。
```

查看退出码：

```powershell
$task = Get-ScheduledTask -TaskName 'MMD-E05' -TaskPath '\'
if ($task.State -in 'Running', 'Queued') {
    $task.State
} elseif (Test-Path -LiteralPath "$run\exit_code.txt") {
    [int](Get-Content -LiteralPath "$run\exit_code.txt" -Raw)
} else {
    $task | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
}
```

退出码为 0 时，汇总结果位于 `results\comparison.json`。非零退出时查看 stderr。任务停止而没有退出文件时，查看计划任务的 `LastTaskResult`。

## 轻量验证

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_e05_competition_eval.py -v
```

本轮未加载真实 checkpoint、执行推理、训练或评分。
