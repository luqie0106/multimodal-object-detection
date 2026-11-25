# MMD R6 执行计划

2026-11-25（JST）。本批已确定使用冻结 **R1@1280**，运行 **P0 普通微调 → P3 定位质量微调**，每组 20 轮。A4 完成后手动提交一次计划任务，后续自动串行执行 [F1 替换与 E300 评分](MMD_R5A_F1_replacement_review.md)、两组 CUDA Smoke 和两组正式训练。评分用来判断 R5-A 的实验结果，串行任务使用已确定的 R6 亲本与配方。

| 项目 | 两组共同设置 |
|---|---|
| 亲本 | 默认冻结 R1 best.pt，SHA-256 校验。若选 R0/B2Long，配对同时改亲本，重新 Smoke |
| 数据 | 官方 Train2000，历史 1400 ∩ R5-A 场景 Fit/Select，1033 / 151 张 |
| 训练 | 20 轮，R1 分辨率 1280，batch 4，nbs 16，workers 2，AMP，seed 0 |
| 优化 | AdamW，lr0 6.25e−5，线性到 0.1 倍，1 轮 warmup，无 mosaic，共用增广 |
| 干预 | P0 原损失，P3 将 25% detached box IoU 混入 TAL 正样本分类标签 |
| 记录 | 每轮 Select mAP、loss 和峰值显存。保存 EMA 的 best、last 与 5/10/15/20 轮权重，完成标记附哈希 |
| 排程 | 一张 GPU，每组独立进程，分离 stdout/stderr，计划任务 SSH 断开后继续，时长仅用于规划 |

估时以已完成的 R1@1280 150 轮为参照，原配方后段约 153 秒/轮，有 1400 Fit / 600 验证图。R6 数据量更小，首批暂留每组 **35–50 分钟**，两组 Smoke 暂留 **5–10 分钟**。上限只是规划估计。以 Windows Smoke 的首轮 `seconds` 和 `peak_reserved_mib` 改估，重点核对 AMP、稳定 batch 4 与 Select 验证。

## Mac 增量推送

在 Mac 项目目录执行。若上一轮增量已经推送，只有三个启动器需要传输。未推送过的评分和训练入口也包含在下方命令中，已有文件由同步工具跳过。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file run_mmd_r5a_r6_windows.ps1 --file run_mmd_r5a_f1_windows.ps1 \
  --file run_mmd_r6_windows.ps1 --file r5a_f1_replacement.py \
  --file r5a_collect_candidates.py --file r5a_evaluate.py \
  --file r6_train.py --file mmd_r6_experiments.json
```

## A4 完成后一键启动

在天选 PowerShell 7 执行。保留当前 Windows 用户登录会话，SSH 可以断开。

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_r6_windows.ps1 -Mode Start
```

成功提交时打印作业目录。整批成功由该目录的 `exit_code.txt = 0` 和 `status.json` 中的 `completed` 确认。启动前检查六组 60 轮完成标记及运行中的 MMD/R3 计划任务。评分预检还校验权重哈希及历史缓存。父任务同步等待评分进程退出并确认 F1 七例、E300 六例及其预测包均已落盘。R6 每阶段重新取得现有 GPU 互斥锁并检查 GPU 空闲。两组 Smoke 各跑一整轮 Fit 和 Select。正式阶段只接收**本批**同一时间戳、同亲本、配置和划分均匹配的两份 Smoke 标记。

评分退出非零、评分文件缺失或任一 Smoke 失败时，正式训练不会开始。P0 正式训练失败时，P3 不会开始。作业的终态记录失败阶段，子阶段保留原始退出码、stdout、stderr 和进程清理记录。修复报错后，可用同一条 Start 命令创建新作业。有效评分候选仍由原评分器复用，每次正式训练输出使用新时间戳。若计划任务被外部中断，可能只留下最后一个阶段状态，没有总退出码。

## 状态与实时日志

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r5a_r6_windows.ps1 -Mode Status
$job = (Get-Content runs/val/mmd-r5a-r6/current-job.txt -Raw).Trim()
$previous = ''
while ($true) {
    $state = Get-Content "$job/status.json" -Raw
    if ($state -ne $previous) { $state; $previous = $state }
    if (Test-Path "$job/exit_code.txt") { Get-Content "$job/exit_code.txt"; break }
    Start-Sleep -Seconds 3
}
```

另开 PowerShell，执行下面一段，查看当前阶段的 stderr 和进度。切换阶段后重跑这一段。Ctrl-C 只关闭日志查看。

```powershell
$job = (Get-Content runs/val/mmd-r5a-r6/current-job.txt -Raw).Trim()
$state = Get-Content "$job/status.json" -Raw | ConvertFrom-Json
$d = $state.phase_directory
$stdout = $null
$stderr = $null
if ($state.phase -eq 'score' -and (Test-Path "$d/status.json")) {
    $stage = Get-Content "$d/status.json" -Raw | ConvertFrom-Json
    $stdout = $stage.stdout
    $stderr = $stage.stderr
} elseif ($state.phase -in 'smoke','train' -and (Test-Path "$d/current-stage.txt")) {
    $stage = (Get-Content "$d/current-stage.txt" -Raw).Trim()
    $stdout = "$stage/stdout.log"
    $stderr = "$stage/stderr.log"
}
if ($stderr -and (Test-Path $stderr)) { Get-Content $stderr -Tail 25 }
if ($stdout -and (Test-Path $stdout)) {
    Get-Content $stdout -Tail 30 -Wait |
        Select-String 'verified|cache|forwards|^A[0-5]:|^F1|BT epoch=|BT smoke passed|R6 stopped'
}
```

失败时优先读 `status.json` 的 `detail` 以及该阶段的 `launcher.stderr.log`。评分详细报错在 `score/job.log` 或对应子阶段的 stderr，R6 的详细报错在 `smoke/failure.txt`、`train/failure.txt` 或对应 P0/P3 的 stderr。

## 完成后一键拉回

在 Mac 粘贴整个命令块。它拉回总状态、A4 最终曲线和标记、F1/E300 的对比报告及预测归档、四个 R6 run 的曲线和完成标记。权重与完整运行日志保存在天选。

```zsh
(
  set -e
  cd /Users/hualaiwu/Documents/mmd
  pointer=runs/val/mmd-r5a-r6/current-job.txt
  python3 sync_windows.py pull --file "$pointer"
  job=$(tr -d '\r\n' < "$pointer")
  stamp=${job##*/job-}
  python3 sync_windows.py pull --file "$job/status.json" --file "$job/exit_code.txt"
  [[ $(tr -d '\r\n' < "$job/exit_code.txt") == 0 ]] || { cat "$job/status.json"; exit 1; }
  files=(--file "$job/score/results/comparison.json" --file "$job/score/scene-e/comparison.json")
  a4=runs/rgbdt/mmd-r5a-a4
  files+=(--file "$a4/args.yaml" --file "$a4/results.csv" --file "$a4/r5a_complete.json")
  for phase in score smoke train; do files+=(--file "$job/$phase/exit_code.txt"); done
  for case in F1 F1-A0 F1-A1 F1-A2 F1-A3 F1-A4 F1-A5; do
    files+=(--file "$job/score/results/$case/results.zip")
  done
  for id in A0 A1 A2 A3 A4 A5; do files+=(--file "$job/score/scene-e/${id}_results.zip"); done
  for id in p0 p3; do
    smoke="runs/rgbdt/mmd-r6-$id-smoke-$stamp"
    train="runs/rgbdt/mmd-r6-$id-$stamp"
    files+=(--file "$smoke/results.csv" --file "$smoke/r6_epochs.jsonl" --file "$smoke/r6_smoke.json")
    files+=(--file "$train/results.csv" --file "$train/r6_epochs.jsonl" --file "$train/r6_complete.json")
  done
  python3 sync_windows.py pull "${files[@]}"
)
```

查看 5/10/15/20 轮的收敛和与初始亲本的差异。固定配方评分是后训练晋级的下一步，输入视图与指标见 [R6 专项研究](MMD_R6_post_training_research.md)。
