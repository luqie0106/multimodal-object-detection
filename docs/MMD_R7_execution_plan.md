# MMD R7 执行计划

## 2026-11-26 最新覆盖：第二次提交材料齐备

Test Job `20261126-094847` 的results.zip/manifest有效（1000图、53740框）；project-version原失败是`r4b_submission.py`依赖推送遗漏。Mac已仅CPU完成项目版本包并校验297项、干净解压入口与实际重打包。保留原任务exit1及失败日志，不改为0。**下一步直接由用户提交现有材料，不重跑推理/WBF/Test入口，不启动RT。** 文件与必要增量同步、仅CPU恢复命令见 [项目版本包恢复报告](MMD_R7_F2_project_version_recovery_codex.md)。F2监控不再显示历史R1 CSV；Windows实机显示尚未运行。


## 2026-11-26 优先级覆盖：先第二次比赛提交，RT 验收后置

**以下为当前执行决策；本文较早的 Night 连跑命令仅保留历史。** 不重训已完成R1-full，不启动任何GPU任务。先由用户手动执行F2-replace Test1000独立入口，获得平台成绩；再分别执行RT CPU回归、必要Smoke和100轮Night，禁止把三者绑定为必须连续执行。

Night `20261125-223518`：R1完整150轮、两级退出0、checkpoint SHA `74491deb4275695428215edb3361caa78f20271244d8c1deea3dc18ff4713d20`；RT在PythonArgs绑定前失败，总退出80。初次Night的空数组经if输出变null，修复为直接初始化空数组后按checkpoint追加resume。Windows实际回归仍待执行；启动器身份变化后必须未来单独重做必要Smoke，不放宽准入。

F2 H600：F1 49.844860%、F2-replace 69.144870%、F2-add65.628203%。根据本地固定名单重建CRLF与Windows路径，train2000/val600摘要均与完成标记精确相符，交集600/600。这是训练内诊断，没有RT成员，不能替代历史最佳或宣称线上提升。第二次提交选择预登记同视图同权受控替换，不从该诊断继续调参。

独立Test入口 `run_mmd_r7_f2_windows.ps1 -Mode Test -R1JobId 20261125-223518-r1 -Variant F2-replace -TestZip 原ZIP路径`。先CPU检查已完成权重和旧F1缓存，再只采四路R1-full新视图，输出results.zip、submission_manifest.json、test_ids.json与project_version.zip。旧缓存缺失/不匹配立即停止，不自动重推旧模型。无RT Smoke依赖。

全部推送、路径发现、独立启动、JOB/ERR/LOG/最近五轮CSV/GPU监控、增量拉回、提交路径及分开的RT三阶段命令，见 [故障恢复与第二次提交准备](MMD_R7_night_failure_recovery_codex.md)。尚未生成第二次真实提交文件，等待用户手动执行GPU推理。新增恢复/联合诊断/项目归档3项测试与原RT/config/recipe10项共13项通过；Windows启动器实机验收未做。


## 2026-11-25 夜间交接更新（Claude 接手）

**证据类型：** 下列性能数据为天选真实 CUDA 实测；本地测试为 Mac CPU 与模拟；配置 Smoke 结果见文末"配置 Smoke 验收"。

- **psutil：** 首次性能任务 `20261125-200222` 因 fusion 环境缺 `psutil` 以退出码 80 阻塞，不是 OOM 或资源故障。用户在现有环境安装 psutil 7.2.2，未重建环境，随后重启任务 `20261125-200844`。`pyproject.toml` 已声明 psutil；天选 fusion 环境以实际安装为准。
- **性能短测（workers 2，有效 batch 16，96 次迭代，含 loss/backward/optimizer）：**

| 配置 | images/s | 100 轮训练外推 | peak reserved | Commit 峰值（旧 13 GiB 分页文件） |
| --- | --- | --- | --- | --- |
| FP32 640/b2 | 8.74 | 4.45 h | 3034 MiB | 84% |
| FP32 640/b4 | 10.43 | 3.73 h | 5466 MiB | 94% |
| FP32 800/b2 | 6.27 | 6.21 h | 4222 MiB | 89% |
| FP32 960/b2 | 5.05 | 7.70 h | 5874 MiB | 96% |
| FP32 1024/b2 | 4.65 | 8.37 h | 6372 MiB | 99% |
| AMP 640/b2 | 9.39 | 4.14 h | 2272 MiB | 83% |
| AMP 640/b4 | 12.35 | 3.15 h | 3702 MiB | 90% |
| AMP 960/b2 | 6.02 | 6.46 h | 3622 MiB | 90% |
| AMP 1024/b2 | 5.91 | 6.58 h | 3966 MiB | 92% |

  - 所有用例 loader wait 约 0.0007 s，没有数据加载瓶颈证据，因此 workers 保持 2，不测 workers 8（历史基线 workers 8 曾在中途 CUDA OOM）。
  - 性能短测关闭 warmup 并固定梯度累积，只比较稳态吞吐，不等于 AP；正式训练保留 3 轮 warmup。外推不含验证、保存和冷启动。
  - 短测只有 96 次迭代，不覆盖验证阶段、目标数多的批次和长时间碎片化，不能证明长训不 OOM。
- **Commit：** 天选物理内存约 15.29 GiB，原分页文件自动管理为 13312 MiB，Commit 上限 28965 MiB，分页文件实际使用峰值仅 5014 MiB。Commit 百分比是承诺量而非物理占用，也不能解决真实 CUDA OOM。用户已将分页文件固定为 32768 MiB 并重启，实测上限 48421 MiB。90% 健康阈值未改。分页文件扩大后的 Commit、换页和吞吐需在 Smoke 及夜间运行中复核，尚未单独复测 960/1024 FP32。
- **选择：** 候选为 1024/b2 AMP（用户指定）。相对 FP32：吞吐 +27%，reserved 6372 → 3966 MiB；相对 AMP 960 仅慢约 2%。AMP 数值稳定性仅有 96 次迭代的有限损失检查，需由 Smoke 和夜间 loss 日志验证。回退为已验收的 640/b1 FP32。
- **代码改动：** `r7_rtdetr_perf.py` 增加 `--amp`；性能启动器增加 `-Amp`、`-OnlyCases`（`-Cases` 会与脚本内 `$cases` 变量大小写不敏感冲突，已弃用）；配置新增布尔键 `amp`，checkpoint 检查要求 scaler 状态与 AMP 配置一致，AMP 配置绕过需联网的 AMP 探测；修复配置测试污染全局 `r7_rtdetr.FIT`。本地 R7 测试 25 项通过。
- **未做：** 960/1024 FP32 在新分页文件下的复测；batch 8；workers 提升。

### 配置 Smoke 验收：1024/b2 AMP（真实 CUDA，Job `20261125-205247`，退出码 0）

- 配置 `mmd_r7_rtdetr_b2_1024_amp.json`（batch 2、1024、workers 2、AMP、100 轮日程、nbs 16）。两阶段计划中断分别以退出码 75 结束，`rtdetr_smoke_success.json` 已写入。
- 第 1 轮 229.8 s，第 2 轮 220.1 s，peak reserved 3968 / 4136 MiB；stderr 全部为空。
- 恢复连续性：optimizer updates 383 → 543，学习率 3.3286e-05 → 6.6019e-05（与 warmup 日程一致，恢复时 `R7_RTDETR_START` 的 LR 与第 1 轮 checkpoint 一致），elapsed 227.8 → 446.5 s。checkpoint 检查要求 scaler 状态与 AMP 配置一致并通过。
- 600 张 H600 验证完成，24 张候选导出完成（约 4.2 s）；两轮后的 mAP50-95 约 1.8e-5，属于两轮训练的预期，不代表收敛质量。
- Commit 峰值 51.8%（新分页文件，Commit 上限 48421 MiB），无 Commit 查询错误；Smoke 结束后 GPU 回到 490 MiB。
- 外推：约 220 s/epoch × 100 ≈ 6.1 小时，不含末轮验证与导出。
- **第 2 轮 loss 跳变：** AMP 第 2 轮 l1 为 6.6（第 1 轮 0.52）；FP32 640/b1 为 1.33，FP32 1024/b2 为 3.55。三次 Smoke 的 epoch 2 都是 cls 下降、giou 与 l1 上升，与配置无关；不因 FP32 同样跳变就判定为正常 warmup。

### FP32 1024/b2 对照 Smoke（Job `20261125-210717`）：失败，已作为诊断结论保留

- 退出码 1，原因 `Resume did not advance the committed epoch, updates and elapsed time.`；根因是第 2 阶段 checkpoint 检查（退出码 79）报 `optimizer/EMA state is incomplete or non-finite`。两轮训练本身完成（287.7 / 279.4 s，peak reserved 6386 / 6540 MiB），未进入验证与导出，不写成功标记。
- 非有限张量只有一个：EMA `model.9.sc.bn.running_var`（HGBlock `sc` 卷积 BN，1024 通道）的第 287 通道为 `inf`，其余通道有限（最大 375，中位数 0.44；预训练最大 2.49）；该通道 running_mean 为 −72.4。AMP 同一张量最大 80.8，无非有限值。每种配置只有 1 个样本，不能据此判断 AMP 更稳定。
- Ultralytics 原生保存 EMA 用 `.half()`（`ultralytics/engine/trainer.py:635`），FP16 上限 65504。因此 `inf` 与 FP16 序列化一致，但 FP32 原值未保存，**未直接证明**溢出只发生在序列化时。
- **新发现（只读检查，未证明因果）：** 保存的 Adam 状态同为 FP16；三个 checkpoint（AMP 1024/b2、FP32 1024/b2、FP32 640/b1）约 43–45% 的 `exp_avg_sq` 为 0，其中约 41%（占全部参数）同时 `exp_avg ≠ 0`。真实 Adam 状态不会出现这种组合，说明 FP16 序列化截断了二阶矩，恢复后这些参数的步长会偏大。这是 epoch 2 loss 跳变的候选机制，但所有 Smoke 都在 epoch 1 后中断，没有无中断 epoch 2 对照。**只影响从 checkpoint 恢复的路径，不影响不中断的训练。**
- 约束：未修改共享保存函数、`r5a_windows_process.ps1` 或任何已验收文件；未截断模型状态，未放宽 checkpoint 验收。
- 独立待验证假设（不阻塞今晚）：(1) 无中断运行的 epoch 2 loss 是否也跳变；(2) 导出 FP32 EMA 与 optimizer 状态后能否消除跳变和 `inf`；(3) 若夜间发生恢复，恢复后 loss 是否回落。

## 夜间正式队列冻结（2026-11-25）

**决策：** RT-DETR-L 使用 `mmd_r7_rtdetr_b2_1024_amp.json`（1024、batch 2、AMP、workers 2、100 轮）。依据：AMP 1024/b2 是唯一通过完整 Smoke 的 1024 配置（真实 CUDA 两轮、计划中断恢复、600 张 H600 验证、24 张导出、退出码 0），峰值 reserved 4136 MiB，余量约 4 GiB。回退配置仍是已验收的 640/b1 FP32（不带 `-Config`）。

**核对（真实）：** 16 个队列相关文件的本地与天选 SHA256 全部一致；R1 Smoke 标记（19:14:30）之后 R1 摘要所含文件无改动；AMP Smoke 身份与当前文件一致；GPU 空闲（492 MiB）、无 MMD 任务、C 盘剩余 105 GB、Commit 上限 48421 MiB。

**顺序与预计耗时：** R1-full（9–13 h）→ RT-DETR AMP 100 轮（约 220 s/epoch，约 6.1 h，不含末轮验证与导出）→ H600 候选导出与固定槽位评分 → F2 H600 诊断。合计粗估 16–22 h，超过 16 h 的部分按用户许可继续，不强制停止。

**启动（用户手动）：**

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -Config C:\Users\96451\projects\mmd\mmd_r7_rtdetr_b2_1024_amp.json'
```

输出只含启动状态、`Job ID` 与日志路径；任务由计划任务托管，SSH 可断开。Windows 用户须保持登录并接通电源。

**每 5 秒监控（Mac 终端，Ctrl+C 结束）：**

```bash
while true; do ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Status; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader' | head -30; sleep 5; done
```

**安全停止：** `ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Stop -JobId JOB_ID'`，在工作边界协作停止，退出码 75。

**拉回结果：**

```bash
job=JOB_ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/status.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/exit_code.txt" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/queue.json" \
  --file "runs/val/mmd-r7-rtdetr-jobs/job-$job/comparison.json" \
  --file "runs/rgbdt/mmd-r7-rtdetr-$job-night/results.csv"
```

**故障处理（沿用，未改）：** 每个正式训练任务最多一次受控 checkpoint 恢复，沿用原 batch、分辨率、AMP 与优化器参数；CUDA OOM、Commit 耗尽、原生崩溃、GPU 不可用可恢复，共享资源故障停止队列；90% Commit 阈值未改；训练、导出、评分、F2 状态独立记录，后处理失败不重训。

**尚未验证的风险：**
1. 若夜间触发 RT-DETR 的 checkpoint 恢复，会读入被 FP16 截断的 Adam 状态，恢复后 loss 可能先跳高；该恢复路径已通过 Smoke 的机制验收，但数值影响未证明。
2. FP16 EMA 在长训中可能出现 `inf`（FP32 对照已发生一次），会令 checkpoint 检查报 79；AMP 在 Smoke 中未出现，但样本只有 2 轮。
3. 960/1024 在新分页文件下仅有 Smoke 的 Commit 峰值（56%），未做长时间实测。
4. 本地测试（25 项，Mac CPU 与模拟）不覆盖上述数值问题；AMP 100 轮收敛质量与 mAP50–95 收益未知。
5. 本次 Commit 超时记录：重启后首次查询可能 CIM 超时，已被既有三次重试覆盖，`commit_error` 字段会保留旧记录，不代表任务失败。

## 睡前吞吐量与分辨率筛选

11m 固定替换已结束，按用户提供的最终原始结果记录 F1 / 替换 mAP50–95 为 49.8449% / 49.8161%，变化约 −0.0287 pp。AP75 为 54.5021% / 54.5087%，AP90 为 17.4653% / 17.3347%，AP95 为 5.9172% / 6.2691%。融合后覆盖在 IoU75 新增64、损失45，在 IoU90 新增46、损失39，在 IoU95 新增28、损失25。保留缓存，不再长训或搜索权重。本工作区尚未找到所述新 comparison.json，数值以用户提供记录为来源。

RT-DETR 原 Smoke 的 CSV 已核实 batch1、640、FP32、nbs16、AdamW、warmup3、两轮 EMA/optimizer 更新522→692。用户记录完整轮墙钟351.1 / 323.5秒，reserved均1912MiB，训练计划100轮。简单按第二轮外推约9.0小时，尚未包含后续日程波动、末轮验证和导出。顶层 `rtdetr_training`、`candidate_export` 等字段记录正式阶段；Smoke 的验证产物位于其 smoke 子目录，总任务 completed 并不表示正式训练已执行。

第一批短测使用真实 train1400 数据、原有增强、loss/backward 和 optimizer step。固定 FP32、nbs16、workers2，32次冷启动迭代后采集64次训练迭代，保持每组至少两个真实优化步。按 640/b2 → 有余量时640/b4 → 800/b2 → 960/b2 → 1024/b2 执行，未默认开启batch8。640/b2 的风险显存峰值低于4500MiB才试640/b4；高分辨率OOM或超过7000MiB后跳过更大输入。风险峰值取 NVIDIA 观测显存与 PyTorch reserved 的较大值，分别保留两种原始指标。

性能短测关闭学习率warmup，直接比较原峰值LR与固定16张有效batch的稳态计算成本。正式配方保留3轮warmup。batch变化会改变warmup期间的实际优化步，960/1024输入也是训练配方变量，因此此性能对照不能当作最终AP对照。报告记录 images/s、iteration时间、loader wait和计算时间、更新步、allocated/reserved、NVIDIA显存/功耗/温度/频率/P-State、CPU进程和Commit记录。训练100轮耗时外推排除验证、保存和冷启动，不能直接作为最终墙钟承诺。

```bash
python3 sync_windows.py push \
  --file r7_rtdetr_perf.py --file run_mmd_r7_rtdetr_perf_windows.ps1
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_perf_windows.ps1 -Mode Start
while ($true) {
    pwsh -NoProfile -File .\run_mmd_r7_rtdetr_perf_windows.ps1 -Mode Status
    Start-Sleep -Seconds 5
}
# Ctrl+C 结束监控。停止探索队列使用启动输出中的 JobId。
pwsh -NoProfile -File .\run_mmd_r7_rtdetr_perf_windows.ps1 -Mode Stop -JobId JOB_ID
```

```bash
job=JOB_ID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r7-rtdetr-perf/job-$job/comparison.json" \
  --file "runs/val/mmd-r7-rtdetr-perf/job-$job/status.json" \
  --file "runs/val/mmd-r7-rtdetr-perf/job-$job/exit_code.txt"
```

若测得至少一组800以上的batch2成功且风险显存小于6500MiB，队列输出 `recommended_config.json` 和带选择理由的 `recommendation.json`。优先最高可行输入；若1024相比960吞吐量降低超过20%，优先960。这是资源筛选规则，最终需完整新配置验收，未测得比赛收益。6500MiB门槛为末轮验证与训练波动预留空间。现阶段性能结果尚未返回，新配置未冻结。剩余窗口不足时直接保留原已验收640/b1，继续原计划。

## 新配置整轮验收与夜间启动

`r7_rtdetr_configured.py` 复用现有训练入口、保存和恢复逻辑，配置摘要写入checkpoint身份与验收记录。原640/b1无需为本次纯启动器扩展重新训练；使用旧Smoke时仍比对全部训练代码、权重和数据摘要。新配置则需重新验收。

```bash
python3 sync_windows.py push \
  --file r7_rtdetr_configured.py --file run_mmd_r7_rtdetr_windows.ps1 \
  --file mmd_r7_rtdetr_b2_960.json --file mmd_r7_rtdetr_b2_1024.json
```

按性能结果选择配置。以下以960为例，1024对应替换配置文件名；也可直接使用本机性能job生成的 `recommended_config.json`。

```powershell
$config = '.\mmd_r7_rtdetr_b2_960.json'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Smoke -Config $config
pwsh -NoProfile -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Status
# 新配置Smoke完成，且睡前探索结束后，由用户手动启动。
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -Config $config
```

新Smoke包含两个真实完整epoch、checkpoint保存与中断恢复、600张H600验证和24张候选导出，均在相同输入尺寸下执行。Night顺序保持 R1-full150轮 → RT-DETR100轮 → 必要候选导出与固定槽位评分 → F2 H600诊断。推理失败不重训。每组最多一次正式恢复，单组失败且资源健康时继续独立阶段。共享故障及用户停止终止队列。16小时用于规划，保持已登记完整日程。最终两模型训练耗时按 R1约9–13小时加所选RT实测外推及导出估计，性能结果返回后填写。

2026-11-25，JST。正式比赛基准为冻结 F1 的 **50.1%**。正式 GPU 窗口约 16 小时，用于估时。日志单独记录每个阶段的退出码。用户手动启动正式队列。

## 当前队列

| 顺序 | 实验 | 固定配方 | GPU 墙钟估计 |
| --- | --- | --- | --- |
| 1 | R1-full | YOLO11s 原公开初始化，RGB，Train2000，1280，batch 4，nbs 16，workers 2，CUDA AMP，seed 0，AdamW，150 轮 | 约 9–13 小时，等待天选实测校准 |
| 2，待 CUDA 准入 | RT-DETR-L | 官方 COCO 初始化，RGB，train1400/H600，640，FP32 batch 1，nbs 16，workers 2，AdamW，100 轮 | 暂按 6–12 小时预留，以两轮实测墙钟校准 |

保留原 R1 的 AdamW 与增强日程。旧 1400 图记录为 6.38 小时，按数据量比例外推约 9.1 小时。最终健康验证使用训练重叠的 H600，正式候选为 `last.pt`。两份固定清单分别有 1400 和 600 张，文件 stem 交集为零。按现有 740 组场景代理，新加入的 600 张中有 145 张属于原训练未覆盖的 132 个场景组。新增图像完整清单、数据清单摘要、初始化摘要和末轮选权规则写入该次运行的 `provenance.json`。训练 CSV 记录学习率、实际 optimizer step、EMA update 和衰减，AMP 跳过更新时两种计数可以不同。

YOLO11s / YOLO11m 本地公开初始化权重的内嵌元数据均记录 Ultralytics 8.2.100、AGPL-3.0 和 `coco.yaml`。R1-full 固定复用历史 R1 所用的官方 `v8.3.0` 发布资产。用户已授权公开预训练的内部验证，赛事资格仍以主办方规则为准。 [官方发布资产](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

检查点继续使用昨天的 FP16 EMA、optimizer 和 AMP scaler 保存方式，恢复时以保存的 EMA 初始化在线模型。续训从下一完整 epoch 开始，恢复原日程及计数。新进程会重新建立数据加载器，数值轨迹可能与无中断运行不同。CUDA Smoke 有两个主动中断点，使用全量数据与相同 150 轮日程。第一阶段保存第 1 轮后退出 75，第二阶段检查已恢复的 optimizer、LR 和 EMA 并完成第 2 轮，再退出 75。两阶段都通过后，Smoke 总退出码为 0。正式 150 轮不会接受同一个 Smoke 输出目录或 Smoke checkpoint 作为初始化。

第二槽用 RT-DETR-L 检验不同匹配和无 NMS 候选能否补足冻结 F1 的共同漏检与偏框。现有 fork 内含训练与预测 API，依赖沿用 `fusion` 中的 PyTorch、SciPy、OpenCV 等。首选 640、FP32 batch 1，关闭 CUDA 确定性模式以适应 deformable attention backward。先以真实 Smoke 验证 8GB 上的资源、下一轮恢复和 24 张 H600 导出。通过只证明可以长训。正式结论使用 H600 同槽和独有高 IoU 命中，固定替换 `r0_1024`，权重 1。双槽总耗时暂估 **15–25 小时**，以训练轮时修正。预期超过 16 小时的部分是完整的独立检测器日程及候选验证，按登记顺序继续。

已有 YOLO11m 训练权重为 `runs/rgbdt/r1-rgb-yolo11m-1024-b4-60ep/weights/best.pt`。Mac 上有 Top-100 成品 ZIP 和单模评分，原始 11m 融合前缓存未定位。新验证先检查天选上冻结 F1 的原始 12 路 H600 缓存，再复用兼容的 11m 缓存或补一次 600 图前向。比较 F1 候选并集的独有 IoU75/90 命中、融合后 Top-100 新增和丢失的真值覆盖，以及总体比赛 AP。未登记 R0-full 或 B2Long-full。R6 以正式评分为准，P3 沿用原始 TAL 分母，专项后训练维持暂停。

## R1-full 同步与启动

从可连接天选的 Mac 终端，在仓库根目录运行以下增量推送。

```bash
python3 sync_windows.py push \
  --file train_bt.py \
  --file r5a_train.py \
  --file r5a_windows_queue.ps1 \
  --file r5a_windows_process.ps1 \
  --file run_mmd_r7_windows.ps1 \
  --file tests/test_r5a_windows_queue.ps1
```

先运行 CPU 调度测试和真实 Smoke。启动器通过 Windows 计划任务运行，SSH 可断开。Windows 用户会话须保持登录，建议接通电源。

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\tests\test_r5a_windows_queue.ps1'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_windows.ps1 -Mode Smoke'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_windows.ps1 -Mode Status'
```

Smoke 显示 `completed`、总退出码 `0` 后手动启动正式训练。启动器要求实际训练代码、调度器、数据划分和权重与成功的 Smoke 一致。

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_windows.ps1 -Mode Train'
```

此 `Train` 命令用于探索窗口结束后仍只有 R1-full 满足准入时的单槽启动。若 RT-DETR Smoke 也通过，使用下文的 `Night` 启动统一双槽。

`-Mode Status` 默认查询最新任务，也可加 `-JobId JOB_ID`。主动协作停止用 `-Mode Stop -JobId JOB_ID`。各阶段的 `stdout.log`、`stderr.log`、`exit_code.txt` 和 `telemetry.csv` 在对应任务目录内。`queue.json` 记录正式任务及一次有限恢复的结果。总退出码 `0` 表示正式训练完成，`75` 表示用户协作停止，其他值见任务状态和训练日志。训练异常后，仅在共享资源恢复且 checkpoint 合格时按原参数续训一次。

正式训练完成后拉回以下产物。将 `JOB_ID` 替换为正式训练启动时的 ID。

```bash
job=JOB_ID
run=runs/rgbdt/mmd-r7-r1-full-$job-train
logs=runs/val/mmd-r7-jobs/job-$job
python3 sync_windows.py pull \
  --file "$run/results.csv" \
  --file "$run/args.yaml" \
  --file "$run/provenance.json" \
  --file "$run/bt_complete.json" \
  --file "$logs/status.json" \
  --file "$logs/queue.json" \
  --file "$logs/exit_code.txt"
```

## Commit 查询修复

第一次 R1 Smoke 未启动 Python。原 `Get-R5AResourceHealth` 对 `Win32_PerfFormattedData_PerfOS_Memory` 只查一次，异常放在 `commit_error`，上层持久化路径只写通用 `Reason`。旧失败记录不足以确定 CIM 的异常类型，也没有证据判定超时。补丁最多尝试三次，间隔 250 ms，每次保留原 5 秒 CIM timeout。最终失败原因包含异常类型、消息和可用状态码。空结果、无效数值和真实高 Commit 均不能放行，保留原 90% 与基线恢复门槛。

```bash
python3 sync_windows.py push --file r5a_windows_process.ps1 --file tests/test_r5a_windows_process.ps1
ssh tianxuan 'pwsh -NoProfile -File C:\Users\96451\projects\mmd\tests\test_r5a_windows_process.ps1'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_windows.ps1 -Mode Smoke'
```

## 开放探索执行

Mac 推送已实现的探索代码。官方 `rtdetr-l.pt` 已由用户下载并推送到 `weights/pretrained/rtdetr-l.pt`。

```bash
python3 sync_windows.py push \
  --file r7_11m_complement.py \
  --file run_mmd_r7_11m_windows.ps1 \
  --file r7_rtdetr.py \
  --file run_mmd_r7_rtdetr_windows.ps1
```

GPU 空闲时按次序手动执行，在运行其他任务前确认前一条已结束。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_11m_windows.ps1 -Mode Start
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_11m_windows.ps1 -Mode Status

pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Smoke
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Status
```

两组 Smoke 通过且探索窗口结束后，用户手动启动双槽。沿用独立进程树、GPU/Commit 资源检查、每组最多一次合格 checkpoint 恢复。RT-DETR 训练结束后单独导出与评分，导出失败时保留训练权重。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Night
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_rtdetr_windows.ps1 -Mode Status
```

双槽的 R1 Job ID 是报告的 Night ID 加 `-r1`，日志在 `runs/val/mmd-r7-rtdetr-jobs/job-<NightID>/r1-full`。RT-DETR 正式行保存在 `runs/rgbdt/mmd-r7-rtdetr-<NightID>-night`，H600 候选和固定槽位比较在该 Night 日志目录下。RT-DETR 已训练完成时，重试候选导出用 `-Mode Export -RunName mmd-r7-rtdetr-<NightID>-night`。单独指定 `-Scope test` 可生成 Test1000 候选，此候选归档只用于受控集成准备。当前混合 F1 仍是正式基线。

## F2 正式候选与验收状态

`r7_f2_v1.json` 预登记 F2-replace 和 F2-add。F2-replace 只替换 F1 四路 R1，复用现有的分辨率、翻转、切片、权重和 WBF 配置。F2-add 保留旧 F1 并增加同一批四路新缓存。两种方案按成员分别检验缓存来源，保留原 F1 sidecar，使用完成的 R1-full `last.pt` 摘要。H600 得分用于诊断，Test1000 只执行冻结候选，提交由用户手动完成。

原 F1 提交版代码保存在 `submission/mmd-r4b-f1-v1-code.zip`。当前 HEAD 已有 R5-A 以来的推理运行时文件变更，其摘要与冻结 F1 不同。补采旧 F1 候选时应在独立目录使用归档版本，避免覆盖当前训练树或直接假定当前运行时可以重现旧缓存。

Mac 端已核实原 R1 公开初始化摘要。用户确认 R1-full 实机 CUDA Smoke、checkpoint 中断续训、Commit 补丁和 Windows 进程适配器回归成功；并确认停止继续投入 YOLO11m 长训。用户还确认 RT-DETR 两阶段实机 Smoke 完成。当前工作区只保留部分原始记录，具体证据边界见下文。Work 终端的 SSH 受限，Mac 缺少 `pwsh` 和 CUDA。

## 实机进度与 11m CPU 恢复

用户最新确认 R1-full 两阶段实机 Smoke 退出 0，真实 checkpoint 保存、中断和下一轮恢复成功。Commit 查询补丁及 Windows 进程适配器回归均通过。11m 的 600 张推理完成且冻结 F1 十二路缓存校验通过，原任务为 `20261125-191454`，GPU 已释放。

11m 评分中 WBF 产生 NumPy 坐标，覆盖率比较的求和原先保留了 NumPy 整数类型，造成最终 JSON 序列化失败。修复将计数转成 Python 整数，JSON 输出显式处理残留 NumPy 标量，先完整序列化再原子发布。若已有目标 JSON 无法解析，将其隔离为 `.incomplete` 文件。旧任务的退出码保留，恢复结果使用独立日志和退出码。

```bash
python3 sync_windows.py push \
  --file r7_11m_complement.py \
  --file run_mmd_r7_11m_score_windows.ps1 \
  --file tests/test_r7_11m_complement.py
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_11m_score_windows.ps1 -Mode Start -JobId 20261125-191454'
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_11m_score_windows.ps1 -Mode Status -JobId 20261125-191454'
```

恢复入口只接受已完成候选，检查历史两种目录中唯一存在的缓存及其 sidecar，再执行 CPU 评分。回归通过实际 CLI、真实 WBF、12 类比赛评分、完整结果 JSON 写出与残缺文件恢复，并断言推理函数从未被调用。

### 本地原始证据核对（2026-11-25）

- **YOLO11m R7 比较：** 用户确认停止继续做长训。工作区没有找到 `runs/val/mmd-r7-11m*` 下的比较报告或对应 R7 job 状态/日志，因此停止决定按用户确认记录，R7 11m 比较数值不作本地复核。可复核的旧 Wave0 单模型结果是 [score.json](../runs/val/wave0/r1-rgb-yolo11m-1024-b4-60ep-score/score.json)：mAP50-95 0.416674、AP90 0.139008；它不是 R7 固定槽位比较。旧评分日志的退出码为 0。
- **RT-DETR Smoke：** 用户确认实机两阶段 Smoke 完成。当前只找到 [args.yaml](../runs/rgbdt/mmd-r7-rtdetr-20261125-193658-smoke/args.yaml) 和 [results.csv](../runs/rgbdt/mmd-r7-rtdetr-20261125-193658-smoke/results.csv)，没找到该运行的 `last.pt`、`r7_rtdetr_complete.json`、provenance、job status 或 smoke-success 记录。CSV 有两个 epoch；`rtdetr/updates` 为 522、692。该字段由训练代码写入 `ema.updates`；FP32 下代码把 EMA 次数记作 optimizer updates。数值差 170 代表更新次数，不是图像 batch 数。训练器的 warmup 将 `accumulate` 从 1 线性调到 `nbs / batch = 16`，所以每轮 optimizer/EMA 更新可少于 batch 数；按 batch1、每轮1400迭代、warmup4200步及每次独立进程起始 last_opt_step=-1 逐步模拟，得到第一轮522步、第二轮170步，累计692，与CSV一致。本地缺少checkpoint，恢复时状态仍以用户实机验收为准。源码在恢复时会检查起始 epoch、scheduler `last_epoch`、EMA 次数、学习率和非空 optimizer state；通过与否按用户确认记录，不声称由本地 checkpoint 复验。

Night 队列的设计是在 R1 成功、RT-DETR 阶段结束且资源健康后采集并评分 F2 的 H600 四路候选；这仍是计划说明。当前工作区没有该 Night job 的 status/marker，也没有 F2 候选或比较结果，不能据此确认队列是否完成。H600 仅作全量 R1 的训练健康诊断。Test1000 冻结推理和提交准备使用下述独立入口。

本次本地回归合计 112 项 `unittest` 通过，另有 6 个依赖 pytest 的上游模块未执行。F2 完整测试使用真实 WBF、1,000 个合成 ID、两种方案的 ZIP 写出与独立验证，并拒绝被篡改的缓存记录。RT-DETR 使用官方实物权重验证了 926/941 项迁移至 12 类、CPU loss/backward 与 `[1,300,16]` 解码。该官方权重版本为 8.1.25，外层是旧 `DetectionModel`，预检通过实际 `RTDETRDecoder` 与类别结构确认架构。RT 训练生命周期回归模拟了完整调度器入口；实机 Smoke 成功状态由用户确认，当前工作区未保留足以独立验证 scheduler/EMA 恢复的 checkpoint 和 job marker。

RT 与最终队列的最新代码同步如下。此前成功的 R1 Smoke 依赖文件在本次恢复中未修改。

```bash
python3 sync_windows.py push \
  --file r7_rtdetr.py --file run_mmd_r7_rtdetr_windows.ps1 \
  --file r7_11m_complement.py \
  --file r7_f2_recipe.py --file r7_f2_v1.json --file r7_f2_runtime.py \
  --file run_mmd_r7_f2_windows.ps1 --file r7_f2_code_package.py
```

## F2 执行命令

先推送准备代码。R1-full 训练完成后填写对应 `R1JobId`，双槽 Night 中为 `<NightID>-r1`。

```bash
python3 sync_windows.py push \
  --file r7_f2_recipe.py --file r7_f2_v1.json \
  --file r7_f2_runtime.py --file run_mmd_r7_f2_windows.ps1 \
  --file r7_f2_code_package.py
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_f2_windows.ps1 -Mode Holdout -R1JobId R1_JOB_ID
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_f2_windows.ps1 -Mode Status
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r7_f2_windows.ps1 -Mode Test -R1JobId R1_JOB_ID -TestZip C:\path\Test1000.zip -Variant F2-replace
```

F2-add 使用相同命令改 `-Variant F2-add`，新 R1 四路缓存复用。Test1000 结果各在该次 F2 job 的 `F2-replace` 或 `F2-add` 子目录，生成 `results.zip`、`submission_manifest.json`、`test_ids.json` 并独立校验。代码项目包可在 Mac 拉回这三份文件后生成，所用 F1 原代码归档已在 `submission/mmd-r4b-f1-v1-code.zip`。

```bash
python3 r7_f2_code_package.py --result-dir F2_RESULT_DIRECTORY --output submission/mmd-r7-f2-replace-code.zip
```

## P0 checkpoint 精度修复与重新冻结（2026-11-25 夜）

**缺陷（已确认）：** `train_bt.py:save_resumable_checkpoint` 沿用 Ultralytics 原生做法，把 EMA 与 AdamW 优化器状态转成 FP16 保存。RT-DETR checkpoint 中 42.6–44.9% 的 `exp_avg_sq` 被截成 0，其中约 41% 同时 `exp_avg ≠ 0`；FP32 对照中 1 个 BN `running_var` 变 `inf`。只影响从 checkpoint 恢复的路径，不影响不中断的训练。R1-full（YOLO11s）仅 0.7% 为 0，影响很小。

**修复：** 只改 `save_resumable_checkpoint`，EMA 与优化器保持 FP32，不动 Ultralytics 原生代码，不放宽检查，不改身份哈希。回归测试 `test_resumable_checkpoint_keeps_fp32_optimizer_and_ema_precision` 在新代码通过、旧代码失败（`float16 != float32`）。diff 见 `docs/evidence/r7_checkpoint_precision/train_bt.diff`。

**附带修复：** 重启后 `PendingFileRenameOperations` 不存在，`run_mmd_r7_windows.ps1` 的环境快照在 `Stop` 下抛终止错误，第一次 R1 Smoke（`20261125-214227`）启动即退出 1。已改为 `try/catch`，diff 为手写（该文件未跟踪），见 `run_mmd_r7_windows_launcher.diff`。

**修复后真实 CUDA Smoke（串行，均退出码 0，GPU 已释放）：**

| 项目 | 修复前 | 修复后 |
| --- | --- | --- |
| RT-DETR `exp_avg_sq` 零值占比 | 44.9%（AMP） | 0.76% |
| RT-DETR 零值且 `exp_avg ≠ 0` | 41.5% | 0.00% |
| RT-DETR 第 2 轮 giou / cls / l1 | 1.980 / 0.462 / 6.598 | 0.653 / 0.807 / 0.187 |
| RT-DETR 两轮后 H600 mAP50–95 | 1.8e-5 | 0.248 |
| RT-DETR checkpoint 大小 | 188.9 MiB | 376.9 MiB |
| RT-DETR 每轮耗时 | 229.8 / 220.1 s | 225.0 / 216.5 s |
| R1-full 第 2 轮 box / cls / dfl | 1.648 / 1.854 / 1.406 | 1.646 / 1.849 / 1.422 |
| R1-full checkpoint 大小 | 54.5 MiB | 108.5 MiB |
| R1-full 每轮耗时 | 约 119–124 s | 约 124–126 s |

- RT-DETR 第 2 轮 loss 跳变在修复后消失，H600 指标也从近 0 升到 0.248。**不能把原因完全归于二阶矩下溢**：EMA 与优化器精度同时改变，且各只有一次样本。
- 保存耗时没有单独测量，只能说每轮耗时没有可见增加（差异在噪声内）。
- R1-full 的 loss 与修复前基本一致，符合其受影响很小的判断。
- Commit 峰值：RT-DETR Smoke 阶段在新分页文件下约 52–56%，无 Commit 错误。

**冻结核对：** 12 个队列相关文件的本地与天选 SHA256 全部一致；GPU 空闲（492 MiB），无 MMD 任务。旧的 RT-DETR Smoke 标记已因 `train_bt.py` 变化失效，当前有效标记为 Job `20261125-215359`；R1 为 Job `20261125-214539`。`-Mode Night` 启动时仍会由启动器自行核对这两个身份，本次没有执行 Night。

**更新后的预计耗时：** R1-full 约 125 s/epoch × 150 ≈ 5.2 h（Smoke 日志 eta 5.28 h，比此前 9–13 h 估计短）；RT-DETR AMP 约 217 s/epoch × 100 ≈ 6.0 h；再加末轮验证、候选导出、固定槽位评分和 F2 H600，粗估 12–14 h。这是两轮 Smoke 的外推，不含验证与波动。

**启动命令不变（用户手动）：**

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -Config C:\Users\96451\projects\mmd\mmd_r7_rtdetr_b2_1024_amp.json'
```

**取代上文：** "尚未验证的风险" 第 1、2 条（恢复路径读入被截断状态、FP16 EMA 出现 `inf`）已由修复解决；这两条在修复后的 Smoke 中未再出现，但长训仍未验证。

**仍未验证：** AMP 100 轮收敛质量与 mAP50–95 收益；修复后的恢复路径只经过 2 轮 Smoke，没有在正式长训中被触发过；正式交付的 F1 成员权重来自 Ultralytics 的 `best.pt` 导出，只读 CPU 扫描无非有限值（5 个成员，权重哈希扫描前后不变）。

**证据目录：** `docs/evidence/r7_checkpoint_precision/`（diff、统计脚本、修复前后统计 JSON、交付模型扫描）；两组 Smoke 的完整日志已拉回 `runs/val/mmd-r7-jobs/job-20261125-{214227,214539}`、`runs/val/mmd-r7-rtdetr-jobs/job-20261125-{205247,210717,215359}` 与对应 `runs/rgbdt/*-smoke`（不含权重）。`runs/` 被 `.gitignore` 忽略，供 Codex 复核时直接读本地目录。

## 注册表补丁收紧与最终冻结（2026-11-25 22:30）

**问题（Codex 复核发现）：** 此前对 `PendingFileRenameOperations` 的补丁用宽泛 `try/catch` 把所有异常都吞成 `$null`，会掩盖真实的权限或查询异常。

**修复：** 新增 `Test-PendingFileRenameOperations`（`run_mmd_r7_windows.ps1`），用 `(Get-Item <Session Manager>).GetValue('PendingFileRenameOperations', $null)` 读取。值不存在返回 `$null`（正常），打不开注册表项或权限不足等真实异常不被捕获，会使任务失败。`RebootPending` 与 `RebootRequired` 的判断未改。diff 见 `docs/evidence/r7_registry_patch/run_mmd_r7_windows_registry_patch.diff`（对比 GO WITH RISKS 版本）。

**回归测试：** `tests/test_r7_windows_env_snapshot.ps1` 覆盖值不存在、值为空、值存在、真实异常（`UnauthorizedAccessException` 必须向上传播）和默认真实注册表读取。天选 pwsh 实测通过，退出码 0，输出见 `ps_regression_test_output.txt`。Mac 无 `pwsh`，未在本地运行。

**Smoke 身份影响：** `run_mmd_r7_windows.ps1` 在 R1 代码摘要内，R1 的 Smoke 因此失效并已重跑；它不在 RT-DETR 的 Smoke 身份文件列表内，RT-DETR Smoke（Job `20261125-215359`）保持有效，未重跑。

**R1-full Smoke 重跑（真实 CUDA，Job `20261125-222128`，退出码 0）：** 第 1 / 2 轮 124.3 / 118.7 s，peak reserved 4600 / 4642 MiB，eta 4.88 h；两阶段 updates 375 → 584；2000 训练 / 600 健康图像；预训练权重哈希匹配；`environment.json` 的 `pending_file_rename` 为 false；GPU 回到 492 MiB。

**冻结核对：** 18 个文件的本地与天选 SHA256 全部一致（`sha256_local_vs_remote.txt`）。当前有效 Smoke 标记：R1 `20261125-222128`，RT-DETR `20261125-215359`。启动命令不变：

```bash
ssh tianxuan 'pwsh -NoProfile -ExecutionPolicy Bypass -File C:\Users\96451\projects\mmd\run_mmd_r7_rtdetr_windows.ps1 -Mode Night -Config C:\Users\96451\projects\mmd\mmd_r7_rtdetr_b2_1024_amp.json'
```

**取代上文：** "附带修复" 中 `try/catch` 的写法已被本节取代。**未验证：** 真实的权限异常路径只由模拟（抛出 `UnauthorizedAccessException`）覆盖，没有在天选上制造过真实的注册表权限失败；`-Mode Night` 的准入检查本次未执行。
