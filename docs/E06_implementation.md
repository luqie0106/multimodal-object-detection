# E06 低置信度候选、多标签 NMS 与配对分析

## 实验设计

目标是提高比赛 mAP50-95。E03（150 epoch，nbs=64）和 E04（100 epoch，nbs=16）沿用 E05 的 best.pt、E04 启动快照中的 E02 原始划分、600 张验证图和原始 GT。E05 的 mAP50-95 分别为 25.7642% 和 26.3663%。E06 检验低分候选能否增加比赛 AP、多标签扩展是否有净收益，以及统一策略下 E04−E03 的差距。

比赛说明附件 1 第 3–7 页定义了 12 类、归一化坐标、0.50–0.95 的 10 个 IoU 阈值、同图同类按置信度贪心匹配、严格 (R>r) 的 101 点 AP 和逐图 100 框上限。E06 直接调用 E05 的 `validation_images`、`read_labels`、`valid_box`、`top_predictions` 和 `score_competition`，保留 GT 1.01 上界、全部类别平均和缺失类别 AP 为 0 的约定。E05 官方评测实现的边界核验状态见 [E05 实现说明](E05_implementation.md)。E06 只计算比赛指标。

## 推理与离线评分

| 项目 | 设置 |
| --- | --- |
| 路径和输入 | 沿用 E05 的七通道 RGB、红外、深度加载与矩形 letterbox，按验证清单顺序流式处理 |
| 推理 | `imgsz=1024`、`batch=1`、FP32、`conf=0.001`、类别感知 NMS、`iou=0.70`，默认设备 `0` |
| 单标签 | 原样调用 E05 使用的 `YOLO.predict` 默认 DetectionPredictor，保留每个原始框分数最高的类 |
| 多标签 | 向 `YOLO.predict` 注入 DetectionPredictor 子类，调用仓库 `non_max_suppression(..., multi_label=True)`，原图坐标还原沿用父类 |
| NMS 候选上限 | 保留仓库默认的 NMS 前 `max_nms=30000`，每图最多收集 1000 个 NMS 后候选 |
| 比赛截断 | 先剔除非法候选，再按分数稳定降序截断为每图 100 框 |

两个 checkpoint 的 ZIP 元数据均引用 `DetectionModel`、`ThreeModalFusion` 和标准 `Detect`。仓库的普通 Detect 在推理时输出每个原始框的坐标和各类分数。多标签在 NMS 前把超过阈值的框–类别组合展开为独立行。同一几何框可以进入多个类的结果。同类内的新行可能压制原本单标签保留的框，也可能被压制。跨类不相互压制，但会改变置信度排序、提交框数和跨类的前 100 框分配。运行时检查后端输出是否符合 `(batch, 16, anchors)`，遇到 NMS-free 或非预期张量时记录该模型的多标签跳过原因。默认计划是两模型各生成一次 single 和 multi，共四遍验证集推理。

每个模型与模式保存一套逐图候选。从同一套文件扫描 `0.001 / 0.01 / 0.05 / 0.10 / 0.25`，无需再调用模型。离线比较使用严格 `score > cutoff`，阈值先舍入到 FP32，与推理 NMS 一致。每图分数并列保留候选文件行顺序，全局并列保留验证清单顺序。低阈值只会给每类全局排序追加较低分候选。对任何原有的召回–精度点，匹配状态、精确率和召回率保持一致。因此严格召回采样点的精确率包络只能持平或上升。程序检查各相邻阈值全部 12 类 × 10 IoU 的 AP，违反即报出模式运行上下文、类别、IoU、阈值与 AP。跨模式差异由实际结果决定。

触及 NMS 后 1000 上限的图计入异常。若保留的候选中已有足够多排在前面的合法框，丢弃更低分框对前 100 的影响有限。无效坐标、临界并列，以及 NMS 前 30000 上限丢弃了原本可能存活的候选时，都可能影响结果。程序统计 NMS 后触顶情况。NMS 前截断次数由当前仓库接口隐藏，亦不能通过最终候选数推断。

## 配对 Bootstrap 与结果解释

主分析预先固定为单标签 0.001 的 mAP50-95，种子 0，默认 1000 次有放回图像重采样。每次抽 600 个图像索引，按清单顺序排列以维持置信度并列顺序，两模型使用同一序列。重复图像每次分配新 ID，使其 GT 和预测独立匹配。每个样本为每个模型完整调用 E05 评分。类别缺失时 AP 为 0，仍纳入 12 类平均。输出 E04−E03 的全部样本、均值、线性插值的 2.5% 与 97.5% 百分位、严格正差的比例。

区间衡量固定权重在这一验证集图像重采样下的差值波动。E03/E04 的 best.pt 已用同一验证集选择，E06 又在其中选策略。区间不代表跨训练种子或隐藏测试集的置信区间。若共同策略选中多标签，单标签的 Bootstrap 只用于单标签主分析，多标签排名视为点估计。

结果按以下顺序使用。

1. 先读 `gains.*.single_low_minus_e05`。同时核对 `single_low_minus_single_025`（固定候选上单独改变阈值）与 `single_025_minus_e05`（同阈值的链路差异）。E05 缺原始输入哈希，基线按权重目录名、600 个图像 ID 顺序、GT 容差计数与配置核验。E06 另记录实际权重、清单和解析后 GT 的 SHA-256，不能据此追溯证明 E05 输入逐字节相同。
2. `best_thresholds` 保留所有并列最优阈值。统一提交候选在 0.001 下按两模型 mAP50-95 均值选共同模式，模式并列时取单标签，再按该模式下的 mAP50-95 选模型。模型完全并列时返回空值。零点附近的 Bootstrap 区间意味着单标签排序存在不确定性。
3. 用分数变化、逐类 AP、AP50 与 AP75 及逐图记录决定下一轮投入。如果两模型在不同图像上能检出对方遗漏目标，或同一目标框位置有可用的互补差异，可以先用保存候选小规模离线试 WBF。如果剩余差距主要来自同一模型的高 IoU 定位或尺度变化，再考虑一次限量 TTA 对照。仅凭总体分差不能判定融合或 TTA 值得投入。

## Mac 增量同步

E05 入口、权重、数据、验证清单和 E05 汇总已在天选用于 E05，增量只推 E06 入口：

```bash
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push --file e06_inference_eval.py --dry-run
python3 sync_windows.py push --file e06_inference_eval.py
ssh -t tianxuan pwsh.exe -NoLogo -NoProfile
```

`--file` 是当前 `sync_windows.py` 的定向增量接口，按文件大小和 mtime 比较。如天选缺 E05 入口，再将 `--file e05_competition_eval.py` 加到两条推送命令。测试和文档无需同步。若 SSH 的 PATH 找不到 `pwsh.exe`，先用 `ssh -t tianxuan powershell.exe -NoProfile` 登录，再用 `& 'C:\Program Files\PowerShell\7\pwsh.exe' -NoLogo -NoProfile` 进入 PS7（标准安装路径）。

## Windows PowerShell 7 正式运行

### 前台命令

前台和下节的独立计划任务任选一种。两种方式默认写入同一新目录。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
$run = 'runs\val\e06-lowconf-202611'
if (Test-Path -LiteralPath $run) { throw "E06 run directory already exists: $run" }
New-Item -ItemType Directory -Path $run | Out-Null
& 'C:\anaconda3\Library\bin\conda.bat' run --no-capture-output -n fusion python -B -u -X utf8 `
    e06_inference_eval.py `
    --e03 'runs\rgbdt\rgbdt-e03-150epoch-nbs64-w4-seed0-20261121\weights\best.pt' `
    --e04 'runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\weights\best.pt' `
    --val-list 'runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\launch\split\multimodal_val_30.txt' `
    --dataset 'datasets\Train2000' `
    --e05-comparison 'runs\val\e05-competition-retry1\results\comparison.json' `
    --output "$run\results" --device 0
$LASTEXITCODE
```

离线重评分时，同一参数组使用新的 `--output`，再加 `--reuse-candidates 'runs\val\e06-lowconf-202611\results'`。只读取原有 `inference.json`、候选文件和同一批 GT，复用校验要求权重、清单和 GT 身份与路径一致。该模式不会再执行推理，仍需仓库的 Python 环境读取 GT。可用 `--bootstrap-repeats` 显式指定样本数，正式结果默认 1000。

### 从 SSH 启动并断线运行

在天选 PS7 会话中执行整段。使用当前 SSH 用户的 S4U 有限权限和独立任务名 `MMD-E06-lowconf-202611`。Windows 任务计划程序启动独立进程，日志和退出码写入 E06 目录。账户权限及该 S4U 会话的 GPU 可用性由用户启动时验证。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$run = Join-Path $repo 'runs\val\e06-lowconf-202611'
$task = 'MMD-E06-lowconf-202611'
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ((Test-Path -LiteralPath $run) -or
    (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw "E06 task or output directory already exists: $run"
}

$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $repo 'e06_inference_eval.py'
$e03 = "$repo\runs\rgbdt\rgbdt-e03-150epoch-nbs64-w4-seed0-20261121\weights\best.pt"
$e04 = "$repo\runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\weights\best.pt"
$val = "$repo\runs\rgbdt\rgbdt-e04-100epoch-nbs16-w4-seed0-20261121\launch\split\multimodal_val_30.txt"
$dataset = "$repo\datasets\Train2000"
$e05 = "$repo\runs\val\e05-competition-retry1\results\comparison.json"
Get-Item -LiteralPath @($conda, $entry, "$repo\e05_competition_eval.py", $e03, $e04, $val, $dataset, $e05) | Out-Null
$worker = (Get-Process -Id $PID).Path
New-Item -ItemType Directory -Path $run | Out-Null

$cmdArgs = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u -X utf8 "{1}" --e03 "{2}" --e04 "{3}" --val-list "{4}" --dataset "{5}" --e05-comparison "{6}" --output "{7}\results" --device 0"' -f $conda,$entry,$e03,$e04,$val,$dataset,$e05,$run
$body = @'
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$run = Join-Path $repo 'runs\val\e06-lowconf-202611'
$existing = @('stdout.log', 'stderr.log', 'exit_code.txt', 'results') |
    Where-Object { Test-Path -LiteralPath (Join-Path $run $_) }
if ($existing) { throw "E06 outputs already exist: $run" }

$code = 1
try {
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList '__CMD_ARGS__' -WorkingDirectory $repo -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -PassThru -Wait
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
$action = New-ScheduledTaskAction -Execute $worker -Argument "-NoProfile -NonInteractive -EncodedCommand $encoded" -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -TaskPath '\' -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task -TaskPath '\'
```

重连后查看状态、Python PID、日志和退出码。日志已创建后可给 stdout 的命令加 `-Wait`。计划任务状态结束且没有退出码时看 `LastTaskResult`。

```powershell
$run = 'C:\Users\96451\projects\mmd\runs\val\e06-lowconf-202611'
$task = Get-ScheduledTask -TaskName 'MMD-E06-lowconf-202611' -TaskPath '\'
$task | Select-Object TaskName, State
$task | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
if (Test-Path -LiteralPath "$run\results\process.json") {
    Get-Content -LiteralPath "$run\results\process.json" -Raw | ConvertFrom-Json
}
if (Test-Path -LiteralPath "$run\stdout.log") { Get-Content -LiteralPath "$run\stdout.log" -Encoding utf8 -Tail 40 }
if (Test-Path -LiteralPath "$run\stderr.log") { Get-Content -LiteralPath "$run\stderr.log" -Encoding utf8 -Tail 40 }
if (Test-Path -LiteralPath "$run\exit_code.txt") { [int](Get-Content -LiteralPath "$run\exit_code.txt" -Raw) }
```

## 输出与成本

```text
runs/val/e06-lowconf-202611/
  stdout.log
  stderr.log
  exit_code.txt
  results/
    process.json
    inference.json
    comparison.json
    e03/{single,multi}/candidates/<image_id>.txt
    e04/{single,multi}/candidates/<image_id>.txt
```

- `process.json` 是 Python PID 和 UTC 启动时间。`inference.json` 在候选收集结束后写出，含模型、验证集、设备、NMS 上限、模式状态及跳过原因。离线重评分时原始 `inference.json` 保留在来源目录。
- TXT 用原始图像 stem 命名，逐行保存 `class_id cx cy w h confidence`，无候选是空文件。保留归一化浮点精度和原始候选顺序。这里的候选是经 NMS 的结果，可用于后续 WBF 或误差分析。
- `comparison.json` 附候选来源和 E05 引用。各模型与模式的 `candidate_counts` 含原始计数、1000 框触顶数、无效框数及每图数量；每个 `thresholds` 项含 E05 比赛指标、逐 IoU 与逐类 AP，并有总框数、空图、`at_cap`（最终恰好 100 框）、`truncated`（有效候选超过 100 的图数）及每图提交框数。成对差值、增益、阈值并列结果、统一验证策略、异常和 Bootstrap 分布也在此文件。指标和差值用 0–1 量纲，乘 100 得百分数或百分点。
- 两个模式均执行时共 2400 次单图推理。RTX 5050 Laptop 8 GB 使用与 E05 相同的 FP32 / batch 1 输入设置。低 conf 的 NMS 开销和实际显存峰值待测。按每图收集上限估计最多 240 万行候选，按每行约 110 字节约 264 MB，另加文件系统和报告开销。候选逐图保存，扫描每次只处理一组模型和模式，Bootstrap 只持有两组主分析的截断后候选。
- 1000 次 Bootstrap 需要 2000 次 CPU 比赛评分。Mac 单次 60 图、6000 预测框的高密度合成测试约 0.07 秒。若线性外推至每图均为 100 框的样本约 24 分钟，真实耗时取决于候选密度、同类 GT 数、CPU 和 Python 版本。stdout 每 50 个配对样本更新进度。

## 已执行的验证

```bash
e06_test_config=$(mktemp -d /tmp/e06-yolo.XXXXXX)
YOLO_CONFIG_DIR="$e06_test_config" YOLO_OFFLINE=true YOLO_AUTOINSTALL=false \
  MPLCONFIGDIR="$e06_test_config" /Users/hualaiwu/.conda/envs/fusion/bin/python \
  -B -m unittest discover -s tests -p 'test_e0[56]*eval.py' -v
```

语法编译通过。本机 `fusion` 环境下 E05 11 项、E06 7 项全部通过。E06 覆盖固定候选、FP32 阈值边界、稳定并列、无效框、100 框截断、单调性异常、统一模式选择、配对和独立副本、多标签参数与形状检查，以及合成候选的离线入口。多标签测试使用真实 PyTorch 张量验证仓库 NMS，覆盖同几何框保留两个类别及新高分候选替换原同类框。Mac 项目目录缺少 Train2000，未执行真实 checkpoint 冒烟。

尚未执行正式 600 图推理或实际 Bootstrap，未同步文件或注册任务。Win PS7 计划任务按既有 E05 启动链路调整，尚未在天选验证。三个文件为本轮新增产物，E05、历史模型、数据和同步脚本仅作读取。
