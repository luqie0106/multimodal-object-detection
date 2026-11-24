# MMD R4-A 定位质量与 WBF 几何恢复实验准备

## 结论

CPU 回放得到 **48.5842% mAP50–95、53.1004% AP75、16.8719% AP90**。全量 600 图的 Top-100 框和顺序逐图与原 WBF 一致，比赛评分的 120 个逐类逐 IoU AP 值及 18 组覆盖均与 R3 原件相同。

冻结原排序、过滤和 Top-100 后，若允许事后用 GT 在质心和最多两个原框中选择，诊断为 **51.6919%**，比 A 高 **3.1077 pp**。八路离 50% 差 1.4158 pp，已有框的几何余量足以跨线。实际能回收多少取决于推理特征能否预测选框收益。当前缓存只覆盖旧 600 张，尚无合法样本拟合或评估 B/C，本轮未运行 GPU 工作负载。[原始 R3 评分](../runs/val/mmd-r3-r0r1-b2long-150ep-score/comparison.json) · [CPU 回放](../runs/val/mmd-r4a-replay-final/comparison.json)

## 1. 现有实现与缺口

- **八路缓存齐全。** 依次为 `a1024, b2long_1024, a1152, b1152, b1024_flip, a1024_flip, r0_1024, r1_1280`。已核对旧缓存和 A flip、三份新增候选 gzip 的 SHA-256，以及旧留出清单和 600 个图像 stem。A/B 原候选包与 R3 三个单模型缓存均保持不动。B2 60 轮替换缓存不在八路胜者里，本次回放不需该文件。[R3 评分 provenance](../runs/val/mmd-r3-r0r1-b2long-150ep-score-logs/provenance.json)
- **原参数保持一致。** 单标签，前向置信 `.001`、NMS `.70`、`max_det=1000`，逐图、矩形模式、FP32，手动 flip 回映射。WBF 为 `ensemble-boxes 1.0.11` 的等权 `avg`，IoU `.75`，原始分数过 `float32(.001)` 且合法后全图取 100。新追踪代码沿用库的预筛、匹配与质心更新，精确对照原融合函数，之后复用原 TXT/ZIP 编码、八位小数回读和比赛评分器。回放为内存 ZIP，只新写汇总 JSON。[原融合与过滤](../postproc_eval.py) · [实验实现](../r4a_quality_geometry.py) · [打包和回读](../make_results_zip.py)
- **已有轨迹不能产出折外训练样本。** R3 八路候选全是旧 600 张，历史检测器还用旧 600 验证并选 `best.pt`。直接把这些权重拿去预测原 1400 中的图，也无法得到这些训练图的折外提议。目前没有一份候选包能证明检测器未见拟合和验证场景。普通 `train_bt.py --train-list` 仍用旧 600 选权重，已增量加入显式 `--val-list` 供新实验调用。原有命令继续采用原清单。[旧实验及风险](MMD_R4_independent_research_codex.md) · [显式清单入口](../train_bt.py)

## 2. 数据隔离

只从原 1400 张训练侧取可用场景。旧 600 的 RGB 图像参与查重联组，旧 600 的标签仅在已完成的历史回放中使用。训练、选权重和质量拟合隔离旧 600 与复核中关联到这些图的场景。Test1000 不参与。

用 Train2000 的 2000 张可见光原图复核草案。结合颜色与亮度布局检索、ORB 几何匹配及原图联系表，复核了强、中、弱匹配样例和补拍前缀。确认部分不同文件名的无人机场地、室内场地和动物围栏在草案中跨了角色。沿用草案的重复文件、文件名前缀、1356 条视觉近邻边，另保守并入 3542 对几何匹配候选和 30 次补拍前缀联组。不能确认的几何匹配也作为隔离约束，整组留在同一角色。触及旧 600 的连通组全部排除，包括原草案已排除的 252 张和新增的 609 张。未发现可供全面核验的官方场景 ID，仍留用的未确认组在清单内明确标记。图像组关系来自视觉与命名证据，存在漏连或过度并组的可能。[正式清单及复核记录](../runs/val/mmd-r4a-scene-reviewed.json)

| 角色 | 图数 / 组数 | 三轮车图数 | 使用边界 |
|---|---:|---:|---|
| F · `fit` | 334 / 225 | 1 | 训练原配方的 RGBDT 和 RGB 检测器 |
| S · `select` | 43 / 30 | 1 | 两个检测器在此选 best.pt |
| Q · `quality` | 81 / 60 | 1 | 同两检测器给 Q 生成折外候选，CPU 拟合质量和几何增益 |
| E · `evaluate` | 81 / 61 | 1 | 同两检测器给 E 生成候选，冻结 A/B/C 后读标签评估 |

合并后按原有的确定性整组分配及类别覆盖规则重新生成 F/S/Q/E，未使用检测或评分结果。清单已通过 `load_split` 的正式校验，角色间 stem 和场景组无交集，排除了所有和旧 600 连通的组。四个角色均覆盖 12 类，E 只有 1 张三轮车图、2 张球类图和 2 张无人机图。该轮可用于检查可学习性和明显提升，少数场景容易影响宏平均。晋级仍按第 6 节的独立场景证据判断。六路代理的结果单独记录。

冻结清单为 `runs/val/mmd-r4a-scene-reviewed.json`，SHA-256 为 `2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2`。旧草案和历史产物保留原样。

## 3. A/B/C/D 对照

| 组 | 唯一变化 | 核查 |
|---|---|---|
| **A** | 原始 WBF、置信筛选和 Top-100。历史 A 为八路精确复放。E 上以同折六路原 WBF 为对照。 | 回读 ZIP 后用现有 scorer。A 在两处均固定配置。 |
| **B** | 在 A 原本选入的框上混合原分和估计定位质量。质量线性映射到 `[float32(.001), 1]` 后，与原分各占一半。 | 保留每图框集合、类别、坐标及数量。先做 A 的过滤和 Top-100。B 不据新分重选成员，候选覆盖应逐项相同。 |
| **C** | 在 A 固定簇中用估计增益选质心或最多两个原框。按 WBF 已有分数顺序取原框，与已保留选项 IoU < .995，合法且序列化后非退化。预测增益 ≤0 保留质心，完全并列优先质心。 | 只替换选中框的坐标。保留原簇、原置信、类别、过滤、Top-100 和排序，不重新合簇。 |
| **D** | 只有 B、C 各自独立晋级后，使用 B 在原质心上计算的分数和 C 的选定坐标，同一条候选 ID 配对。 | 在预留的第二份独立场景验证，固定后验方案。若单项未过闸则不跑。当前未接 D 的执行入口。 |

质量分以同图同类 GT 的最大 IoU 是否跨过比赛十档阈值取平均。B 预测该值，C 以备选特征减去质心特征，预测两者质量标签的差值。第一版各用一个标准化岭回归，等总权重按场景分摊，`alpha=.01`。特征只有原分、框面积和宽高比、贴边标记、前向与独立权重支持率、按权重聚合的框间 IoU 中位数与离散度，以及与质心的 IoU。类别用于 WBF 和匹配，未用类别/场景 ID 学先验。Q 的 GT 只形成训练目标，E 的 GT 在预测冻结后才用于度量。实验参数在这次回放之前固定，旧 600 的 GT 结果不用于选取回归参数。

## 4. 允许的 CPU 检查与运行方式

| 历史 600 图 | mAP50–95 % | AP75 % | AP90 % | 同类一对一 .75 / .90 / .95 |
|---|---:|---:|---:|---:|
| A，精确回放 | **48.5842** | 53.1004 | 16.8719 | 2784 / 945 / 295 |
| 真值排序诊断，固定几何 | 58.9581 | 67.6684 | 25.9901 | 2784 / 945 / 295 |
| 真值选框诊断，固定原分及选项集合 | 51.6919 | 58.0650 | 20.8757 | 2960 / 1205 / 440 |

39088 个提交簇中 26466 个有实际备选，按对应 GT 的 IoU 事后选择会改变 10740 个。IoU .90 召回增量 260 个，表示这套有限备选的几何可恢复量。两种诊断使用真值、无法提交，收益也不可相加。真值选框是该策略的反事实测量，贪心一对一评分下不保证是真正 AP 上界。[诊断明细](../runs/val/mmd-r4a-replay-final/comparison.json)

Mac 仓库根目录可重跑，使用现有 `fusion` Python 和官方 ZIP。输出选一个全新目录，无需解压数据。

```bash
py="$HOME/.conda/envs/fusion/bin/python"

"$py" -B r4a_quality_geometry.py replay \
  --train-zip "$HOME/Downloads/Train2000.zip" \
  --output runs/val/mmd-r4a-replay-check

"$py" -B r4a_scene_split.py draft \
  --train-zip "$HOME/Downloads/Train2000.zip" \
  --output runs/val/mmd-r4a-scene-draft-check

"$py" -B -m unittest \
  tests.test_r4a_quality_geometry \
  tests.test_bt_train tests.test_postproc_eval tests.test_e05_competition_eval \
  tests.test_bt1ab_candidate_eval tests.test_bt1ab_followup_eval
```

本轮 **50 项通过**。覆盖 WBF 原序与重复成员、旧验证隔离、跨场景冲突拒绝、检测器完成性和候选来源、八位小数回读、B/C 的坐标与分数不变量和成组配对。真实首轮采集到齐后运行以下 CPU 检查。输出包含总体、十档 AP、类别/AP75/AP90 变化、全部覆盖及差值、几何改框的增益/减益计数和成组配对区间。自举整组有放回抽样，重复图赋独立 ID，同一批次在各方案间复用，缺类仍按正式本地口径计 0 并报告频次。质量误差只作机制诊断，晋级以冻结比较为准。

```bash
"$py" -B r4a_quality_geometry.py screen \
  --train-zip "$HOME/Downloads/Train2000.zip" \
  --split runs/val/mmd-r4a-scene-reviewed.json \
  --candidates runs/val/mmd-r4a-fold0-candidates.json.gz \
  --bootstrap-repeats 300 \
  --output runs/val/mmd-r4a-fold0-screen
```

## 5. 天选串行运行

以下命令用于已复核场景清单。两个检测器沿用原配置，先 RGBDT、再 RGB，各 60 epoch，随后在 Q+E 上采集六路候选。F/S 的实际图数以正式清单为准。当前脚本已准备，尚未在 Windows 注册或启动。

### Mac 增量推送

在仓库根目录执行，目标是现有 `tianxuan` 工作区。Windows 需已有 `fusion`、项目内 Ultralytics fork、`datasets/Train2000` 和原 YOLO11s 初始权重。

```bash
python3 sync_windows.py push \
  --file run_mmd_r4a_windows.ps1 \
  --file r4a_preflight.py \
  --file r4a_scene_split.py \
  --file r4a_quality_geometry.py \
  --file r4a_collect_candidates.py \
  --file train_bt.py \
  --file multimodal_config.py \
  --file make_results_zip.py \
  --file r3_evaluate.py \
  --file r3_long_eval.py \
  --file e05_competition_eval.py \
  --file e06_inference_eval.py \
  --file bt1ab_candidate_eval.py \
  --file bt1ab_followup_eval.py \
  --file postproc_eval.py \
  --file ultralytics/engine/trainer.py \
  --file ultralytics/cfg/default.yaml \
  --file .e02-split/multimodal_70_30.yaml \
  --file .e02-split/multimodal_train_70.txt \
  --file .e02-split/multimodal_val_30.txt \
  --file runs/val/mmd-r4a-scene-reviewed.json
```

### Windows Preflight 与手动启动

保持启动账号的 Windows 桌面会话处于已登录状态。计划任务采用 `Interactive`，调度独立于 SSH 会话。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4a_windows.ps1 -Mode Preflight
```

Preflight 检查已有 GPU 工作负载、Conda 环境依赖、CUDA 可用性、初始权重 SHA-256、官方清单哈希、场景隔离及分配图像所需的文件。终端会返回预检日志路径，stdout 中的 `reviewed_split_sha256` 应与第 2 节一致，`validated_scene_role_images` 应为 539。Preflight 通过之后，手动启动一次。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4a_windows.ps1 -Mode Start
```

任务名为 `MMD-R4A-Fold0`。启动成功后，SSH 断开时 Windows 继续串行运行。阶段不成功则停在该阶段并保存退出码。已有同名运行产物时应先定位和保留它们。采集器读取实际使用的 train/val 清单、初始权重 SHA、完整逐轮 CSV 和 best.pt 哈希，CPU 端再比对冻结的 split SHA 和六路协议。[计划任务启动器](../run_mmd_r4a_windows.ps1) · [Preflight](../r4a_preflight.py) · [候选采集入口](../r4a_collect_candidates.py)

### Windows 进度与退出码

以下查询只显示状态和摘要，训练进度条始终留在各阶段 stdout 文件。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4a_windows.ps1 -Mode Status
Get-ScheduledTaskInfo -TaskName 'MMD-R4A-Fold0' | Select-Object LastRunTime, LastTaskResult
Get-Content runs/val/mmd-r4a-fold0-job-logs/job.log -Tail 12

$stageLogs = @(
    'runs/val/mmd-r4a-fold0-job-logs/preflight',
    'runs/val/mmd-r4a-fold0-prepare-logs',
    'runs/rgbdt/mmd-r4a-fold0-rgbdt-logs',
    'runs/rgbdt/mmd-r4a-fold0-rgb-logs',
    'runs/val/mmd-r4a-fold0-collect-logs'
)
foreach ($stage in $stageLogs) {
    if (Test-Path "$stage/exit_code.txt") {
        "$stage exit code $((Get-Content "$stage/exit_code.txt" -Raw).Trim())"
    }
    if (Test-Path "$stage/stdout.log") {
        Select-String -Path "$stage/stdout.log" -Pattern 'BT epoch=|Collecting |[0-9]+/[0-9]+$' |
            Select-Object -Last 3 -ExpandProperty Line
    }
}
if (Test-Path 'runs/val/mmd-r4a-fold0-job-logs/exit_code.txt') {
    Get-Content runs/val/mmd-r4a-fold0-job-logs/exit_code.txt
}
```

### Mac 拉回结果

总退出码为 0 后拉回候选、实际训练清单和审计产物。实验筛选命令见上一节。

```bash
python3 sync_windows.py pull \
  --file runs/val/mmd-r4a-fold0-candidates.json.gz \
  --file runs/val/mmd-r4a-fold0-job-logs/job.log \
  --file runs/val/mmd-r4a-fold0-job-logs/exit_code.txt \
  --file runs/val/mmd-r4a-fold0-job-logs/preflight/stdout.log \
  --file runs/val/mmd-r4a-fold0-job-logs/preflight/stderr.log \
  --file runs/val/mmd-r4a-fold0-job-logs/preflight/exit_code.txt \
  --file runs/val/mmd-r4a-fold0-prepare-logs/stdout.log \
  --file runs/val/mmd-r4a-fold0-prepare-logs/stderr.log \
  --file runs/val/mmd-r4a-fold0-prepare-logs/exit_code.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt/provenance.json \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt/args.yaml \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt/results.csv \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt/data/train.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt/data/val.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt-logs/stdout.log \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt-logs/stderr.log \
  --file runs/rgbdt/mmd-r4a-fold0-rgbdt-logs/exit_code.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgb/provenance.json \
  --file runs/rgbdt/mmd-r4a-fold0-rgb/args.yaml \
  --file runs/rgbdt/mmd-r4a-fold0-rgb/results.csv \
  --file runs/rgbdt/mmd-r4a-fold0-rgb/data/train.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgb/data/val.txt \
  --file runs/rgbdt/mmd-r4a-fold0-rgb-logs/stdout.log \
  --file runs/rgbdt/mmd-r4a-fold0-rgb-logs/stderr.log \
  --file runs/rgbdt/mmd-r4a-fold0-rgb-logs/exit_code.txt \
  --file runs/val/mmd-r4a-fold0-collect-logs/stdout.log \
  --file runs/val/mmd-r4a-fold0-collect-logs/stderr.log \
  --file runs/val/mmd-r4a-fold0-collect-logs/exit_code.txt
```

如果任务提前退出，先拉回已生成的总日志和退出码。通过 `Status` 确定失败阶段后再拉该阶段的 stderr。

## 6. 晋级、停止与 50%

- **每项单独晋级。** 在 E 上相对 A 至少 **+0.5 pp mAP50–95**，AP75 与 AP90 无明显退化。预先以任一单项下降超过 **0.3 pp** 作为暂停检查点。C 还应看到 .75 或 .90 一对一覆盖正向，且所改框中的真值改善次数多于退化次数。B 覆盖完全固定，预期收益来自全局排序。分组区间横跨 0 或增益集中在一个稀有类场景，仅记初步信号，用独立场景重复。D 须优于已晋级单项或有清晰的高 IoU 互补，才扩大到八路。
- **停止条件。** 两项均低于阈值、质量预测未改善高 IoU 或选框多为退化时，结束这版候选特征路线，保留 A。不在 E 上换目标、扫权重或继续试阈值。若明确缺的是预测框，转到等预算的全图与局部高分辨率对照，或产生不同边界候选的三模态支路。若六路代理无相似的簇内改善空间，先报候选分布偏移，若无额外证据则停止追加折内训练。
- **50% 判断。** 固定几何选项的真值诊断能到 51.6919%，跨线在候选层面有空间。可提交版本需通过独立场景，并在与八路同分布的条件下净获至少 **1.4158 pp**。+0.5 pp 属于晋级筛选门槛，无法单独证明 50%。旧 600 上的两个 Oracle 只说明值得花一次最小折外验证。真实收益目前仍未知。

CPU 回放和 50 项测试为此前已完成的记录。本次完成场景复核、正式清单及 Windows 串行调度准备，未重跑回放或测试。现有检测权重、历史比分和提交文件保持原样。Windows Preflight 和启动由用户执行。
