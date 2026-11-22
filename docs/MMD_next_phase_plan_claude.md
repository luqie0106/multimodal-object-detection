# MMD 下一阶段计划(单 GPU 串行版)

日期:2026-11-22。上位文档:`MMD_breakthrough_research_claude.md`(研究依据,不在此重复)。
状态:**Wave 0 已在天选完成验证,BT1-B 冒烟通过(2026-11-22);尚未启动 60 轮正式训练;未 git commit。** 结果见 `MMD_wave0_execution_report_claude.md`。本文 §8 的启动块没有被运行过,正式启动请用报告 §5 所述的已验证写法;BT1 默认 `workers=2`。以下内容保留为实现时的原始计划。

## 1. 约束与前提

- 唯一 GPU:天选 RTX 5050 Laptop 8 GB。5080 暂不可用,所有训练串行。
- E08(batch 4 断点续训)占用该 GPU。**它结束前:不连接天选、不同步文件、不改远端环境、不启动训练。**
- 预训练权重按项目内部解释使用(未获组织方确认):只用官方训练集微调,来源与版本记录在每个 run 的 `provenance.json`。
- 评分一律用本地比赛口径(E05 评分器,`conf=0.001`、单标签、每图前 100 框)。基线 0.298491。

## 2. 实际修改文件(Wave 0)

| 文件 | 类型 | 内容 |
| --- | --- | --- |
| `ultralytics/data/augment.py` | 改 | `RandomHSV`:通道数 ≥3 时只对前 3 个(BGR)通道做 HSV,其余通道不动;3 通道行为不变 |
| `ultralytics/data/dataset.py` | 改 | `YOLO3ModalDataset.build_transforms`:仅当数据 YAML 含 `rgb_photometric: true` 时保留 HSV 增益,否则仍置 0(E08 配方不变) |
| `.gitignore` | 改 | 增加 `results.zip`、`submissions/` |
| `train_bt.py` | 新 | BT1-B/BT1-A 训练入口 |
| `postproc_eval.py` | 新 | E03/E04 候选的类别感知截断与 WBF 离线评分 |
| `make_results_zip.py` | 新 | 生成并校验 `results.zip`;可在 600 张留出集上同时打分 |
| `dataset_tools/dataset_stats.py` | 新 | 标签、尺寸、深度 dtype 与量化、红外冗余统计 |
| `dataset_tools/make_rfs_list.py` | 新 | 稀有类重复清单(只用训练划分) |
| `tests/test_bt_train.py`、`tests/test_postproc_eval.py` | 新 | 见 §3 |
| `weights/pretrained/yolo11s.pt` | 本地文件(已被 `.gitignore` 忽略) | 来源见 §4 |

没有改动:`train_yolo_3modal.py`、`resume_e08.py`、`e05/e06/e08_*.py`、`multimodal_config.py`、`sync_windows.py`、融合 YAML、任何 run 目录或数据。

## 3. 测试结果

在 Mac 本机 `fusion` 环境(Python 3.10、torch 2.1.2 CPU、cv2 4.10、numpy 1.26、ensemble-boxes 1.0.11)运行。

| 项 | 结果 |
| --- | --- |
| `tests/test_bt_train.py`(15 个) | 全部通过 |
| `tests/test_postproc_eval.py`(11 个,含 WBF) | 全部通过 |
| 回归:`test_e08_training`、`test_e05_competition_eval`、`test_e06_inference_eval`(23 个) | 全部通过 |
| 5 个新脚本 `--help` | 全部通过 |
| 真实 `yolo11s.pt` 迁移 | 493/499 个张量迁移,未匹配项**只有** 6 个类别输出卷积(80→12);7 通道首层:前 3 通道 = 预训练权重按 `[2,1,0]` 换序,红外/深度通道全零;trainer 风格 `DetectionModel.load` 后首层保持不变 |
| 数据 YAML | `check_det_dataset` 解析:rgb → `channels 3`,rgbdt → `channels 7`、`rgb_photometric True`、`nc 12` |
| 首层等价性 | 膨胀后的 7 通道模型在前 3 层特征上与原 RGB 模型一致(相对误差 <1e-4),换序错误时被检测出(>1e-2) |

用 `tests/` 包名运行(`python -m unittest tests.xxx`)会触发 `tests/__init__.py` 导入 ultralytics,在 fusion 环境下可用;新测试也可直接 `PYTHONPATH=. python tests/test_bt_train.py`。

## 4. 权重来源记录

- 文件:`weights/pretrained/yolo11s.pt`,19,313,732 字节,SHA256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`。
- 下载:`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt`(v8.4.0 同名文件大小相同,未比较哈希)。
- 检查点内部元数据:ultralytics 版本 8.2.100,许可 AGPL-3.0,在 COCO 上训练 600 epoch、imgsz 640。
- 每次训练由 `train_bt.py` 把权重路径、SHA256、URL、版本、许可和全部参数写入 `runs/rgbdt/<name>/provenance.json`。
- 许可:AGPL-3.0,项目已使用 Ultralytics 同许可代码;提交与开源方式由你决定。

## 5. BT1-B / BT1-A 最终配置

共同:`yolo11s.pt` 迁移、1400/600 固定划分(`.e02-split` 三个哈希在启动时校验)、`imgsz=1024`、`epochs=60`、`nbs=16`、`seed=0`、`close_mosaic=10`、`workers=4`、AMP、`optimizer=auto`(5280 次迭代,会选 AdamW lr 0.000625,与 E04/E08 相同,入口会检查)、默认几何增强、HSV 增益 0.015/0.7/0.4。首个 epoch 的 OOM 自动减半 batch 被关闭,直接报错停止;非有限损失立即终止。

| | BT1-B | BT1-A |
| --- | --- | --- |
| `--modality` | `rgb` | `rgbdt` |
| 输入 | `visible` 三通道,原生管线 | BGR + IR×3 + 深度,7 通道 |
| 首层 | 预训练原样 | 膨胀:BGR 来自预训练(换序),IR/深度零初始化 |
| HSV | 原生,作用于 RGB | `rgb_photometric` 开启,只作用于 BGR 三通道 |
| 几何增强 | 原生 | 三模态共用同一矩阵(既有实现) |

batch:`--batch` 默认 4,**必须先跑冒烟再定**,不假设 8 GB 能放下。

## 6. 执行顺序(单 GPU)

1. **E08 完成**(用户通知)。
2. 同步本阶段文件到天选(§7),在 fusion 环境安装 `ensemble-boxes`(§8)。
3. **CPU 离线任务**(GPU 空闲后任意时刻):
   - 统计:`dataset_stats.py`(目标尺寸、类别分布、深度 dtype 与量化损失)。
   - WBF + 类别感知截断:`postproc_eval.py`,在 E06 已存候选上。
4. **BT1-B 冒烟**(`--smoke`:2 epoch、10% 训练图)。记录显存峰值、秒/epoch、预计总时长。
5. **BT1-B 正式**。
6. **BT1-A 冒烟 → 正式**。
7. 比较 BT1-B、BT1-A 与 E04,再依据 §9 决定 Wave 2(m/l 尺度、稀有类重复清单、组合、其他架构)。

BT1-A 与 BT1-B 串行,各约一次完整训练的时长;**时长未知,以冒烟实测为准**。

## 7. 增量同步方案

只在 E08 结束后执行。`sync_windows.py` 的 `--file` 是逐文件增量推送,按大小和 mtime 比较。需要推送的文件:

```bash
cd /Users/hualaiwu/Documents/mmd
python3 -B sync_windows.py push --dry-run \
  --file train_bt.py --file postproc_eval.py --file make_results_zip.py \
  --file dataset_tools/dataset_stats.py --file dataset_tools/make_rfs_list.py \
  --file ultralytics/data/augment.py --file ultralytics/data/dataset.py \
  --file tests/test_bt_train.py --file tests/test_postproc_eval.py
# 核对计划后去掉 --dry-run 再执行
```

权重文件 `weights/pretrained/yolo11s.pt` 约 19 MB,`sync_windows.py` 的默认遍历会跳过 `weights/` 目录,**`--file` 对它是否可用我没有验证**;不行就在天选上直接下载并核对 SHA256(§4)。`.gitignore` 不需要同步。

`ultralytics/` 两处改动默认行为不变,但仍等 E08 结束后再同步,避免 E08 在改动期间被重启时读到新代码。

## 8. 天选上的命令(E08 结束后)

安装(只装这一个包,不动其他依赖,fusion 里已有 numpy 和 numba,且该库不导入 pandas):

```powershell
& 'C:\anaconda3\Library\bin\conda.bat' run -n fusion python -m pip install --no-deps ensemble-boxes==1.0.11
```

### 断线后可持续运行的训练(沿用 E08 的计划任务写法)

在天选 PowerShell 中执行。先冒烟(`$smoke = $true`),通过后改为 `$false` 并换新的 `$id` 正式启动。每个 `$id` 只用一次。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$modality = 'rgb'            # BT1-B;BT1-A 用 'rgbdt'
$smoke = $true
$batch = 4
$id = "bt1-$modality-yolo11s-1024-60ep-b$batch" + $(if ($smoke) { '-smoke' } else { '' })
$run = Join-Path $repo "runs\rgbdt\$id"
$task = "MMD-$id"
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($env:COMPUTERNAME -ne 'LAPTOP-KOVB26L9') { throw "Unexpected host: $env:COMPUTERNAME" }
if ((Test-Path -LiteralPath $run) -or (Get-ScheduledTask -TaskName $task -TaskPath '\' -ErrorAction SilentlyContinue)) {
    throw "Task or directory already exists: $run"
}
Get-Item -LiteralPath $conda, "$repo\train_bt.py", "$repo\weights\pretrained\yolo11s.pt", "$repo\datasets\Train2000" | Out-Null
New-Item -ItemType Directory -Path $run | Out-Null
$flags = if ($smoke) { '--smoke' } else { '' }
$cmdArgs = '/d /s /c ""{0}" run --no-capture-output -n fusion python -B -u "{1}\train_bt.py" --weights "{1}\weights\pretrained\yolo11s.pt" --weights-url https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt --modality {2} --name {3} --dataset "{1}\datasets\Train2000" --batch {4} {5} 1>"{6}\stdout.log" 2>"{6}\stderr.log""' -f $conda, $repo, $modality, $id, $batch, $flags, $run
$body = @'
$ErrorActionPreference = 'Stop'
$run = '__RUN__'
$status = Join-Path $run 'task_status.json'
$record = [ordered]@{ launcher_pid = $PID; started_utc = [DateTimeOffset]::UtcNow.ToString('o'); state = 'running' }
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
try {
    $env:PYTHONPATH = '__REPO__'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $run 'ultralytics-settings'
    $env:MPLCONFIGDIR = Join-Path $run 'matplotlib-settings'
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR, $env:MPLCONFIGDIR | Out-Null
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
        $code = $proc.ExitCode
        $record['process_exit_code'] = $code
    } finally { $proc.Dispose() }
    if ($code -eq 0) {
        foreach ($file in ('args.yaml', 'results.csv', 'provenance.json', 'weights\last.pt')) {
            if ((Get-Item -LiteralPath (Join-Path $run $file)).Length -le 0) { throw "Empty output: $file" }
        }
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

这段启动块沿用 E08 的结构,**未在天选上运行过**。启动前把 `$id` 与 `$modality` 核对一遍。

### 状态、日志、退出码与结果检查

```powershell
$id = 'bt1-rgb-yolo11s-1024-60ep-b4-smoke'   # 换成实际 id
$run = "C:\Users\96451\projects\mmd\runs\rgbdt\$id"
Get-ScheduledTask -TaskName "MMD-$id" -TaskPath '\' | Get-ScheduledTaskInfo | Select-Object LastRunTime, LastTaskResult
Get-Content -LiteralPath "$run\task_status.json" -Raw
Select-String -Path "$run\stdout.log","$run\stderr.log" -Pattern 'BT transfer|BT epoch|Transferred|CUDA out of memory|OutOfMemory|using CPU|Non-finite|Error' | Select-Object -Last 15 -ExpandProperty Line
Get-Content -LiteralPath "$run\stderr.log" -Tail 25
if (Test-Path "$run\results.csv") { Import-Csv "$run\results.csv" | Select-Object -Last 3 | Format-Table epoch,time,'metrics/mAP50(B)','metrics/mAP50-95(B)' -AutoSize }
Get-ChildItem "$run\weights" -Filter *.pt -ErrorAction SilentlyContinue | Select-Object Name, Length
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

## 9. 验收与停止条件

**冒烟验收**(每个 modality 各一次):退出码 0;日志出现 `BT transfer: 493/499 tensors, unmatched besides class outputs: 0`(rgbdt 同样);`BT epoch` 行记录 `peak_allocated`、`peak_reserved`、秒/epoch 与 ETA;无 OOM、无 CPU fallback、无非有限损失。

**显存不足时:** 停止,报告实际占用,最小调整是 `--batch 2`(nbs 仍为 16);不自动重试。

**训练完成验收:** 60 行 CSV;退出码 0;用本地比赛口径评分器在 600 张留出集上评分,不以训练器原生 mAP 作决策。

**判据(判断性设定,不是实证结论)**
- 疑似实现错误:第 10 epoch 原生 mAP50-95 不到 E04 同期(0.081)一半 → 暂停,依次查迁移计数、通道顺序、学习率、损失曲线。这不是对路线的结论。
- 区分配方失败与路线失败:BT1-B 不高于 E04 时,先换一种配方(如更低学习率)或尺度(m)再试;**至少两种配方、两个尺度均不超过 E04 才判定预训练路线对本任务无效**。
- BT1-A 与 BT1-B 差别在 ±1.5 个百分点内,视为无法区分:两者都进入集成,RGB-only 更便宜。
- 留出集存在序列泄漏迹象(285 张带序列号的验证图里 76 张的序列前缀也在训练集),小于约 1.5–2 个百分点的差异不可靠。

## 10. 未执行与未解决

**未执行**
- 全部 GPU 相关验证:`train_bt.py` 的 `main()` 从未实际运行过(只验证了其各组成函数、数据 YAML 解析和真实权重迁移);训练器在 `val=False`(`--full`)和 `fraction` 冒烟下的行为未验证。
- 统计与 WBF 离线实验:本机没有 Train2000,也没有 E06 的 600 个候选文件(只有 19 个),所以 `dataset_stats.py`、`postproc_eval.py`、`make_results_zip.py` 的端到端运行都**没有执行**,没有实验数据可报。要拉取候选需要连接天选,按你的要求未做。
- `make_results_zip.py` 对真实模型的预测路径(3 通道与 7 通道各一次)未运行。
- `results.zip` 内是否必须平铺 TXT,比赛说明没有写,默认平铺。

**风险**
- 8 GB 显存对 s 尺度 1024 batch 4 的可行性未知,首个冒烟即可回答。
- 速度未知:E04 的 n 尺度为 52 s/epoch,s 尺度与 PNG 解码瓶颈的关系待实测。
- 天选可用内存较紧(此前观察到空闲约 0.4 GB,可用约 4.9 GB),E08 之后重新确认。
- 许可:权重与代码均为 AGPL-3.0;DEIMv2 等其他架构的许可条文尚未阅读。
- 预训练权重合规是项目内部解释,未获组织方确认。
