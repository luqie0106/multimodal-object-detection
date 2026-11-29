# MMD R17 Astra：下一阶段训练执行准备

> **已由R18接管执行决策**：本页保留R17准备证据，旧排序及一次性定时接续建议不再作为当前计划。Cascade优先，C2-A仅条件备选；无C2-B自动队列。最新独立交接、封存恢复和批准命令见 [R18](MMD_R18_training_plan.md)。

2026-11-29。**当前状态：研究和Windows CPU准备完成；任何GPU操作都未授权、未启动。** 用户回来后先看DEIMv2封存评分，选择一条路线并批准具体配置。不要直接把下列命令整段粘贴成无条件队列。

研究依据：[MMD_R17_astra_research.md](MMD_R17_astra_research.md)。所有路径相对Windows `C:\Users\96451\projects\mmd`；SSH别名`tianxuan`。Mac只负责控制和留存证据。

## 1. 已完成与尚缺

| 工作 | 状态/证据 |
|---|---|
| 历史RF曲线、配置差异、LR和真实resize审计 | 完成；`runs/val/mmd-r17-astra/{rf_curves,rf_configuration_audit}.json` |
| Train1400标签、H600几何和既有逐GT尺度覆盖 | 完成；`data_geometry.json`、`coverage_by_scale.json`；没有新推理/融合 |
| RF保守LR配置、既有R15训练入口复用 | 完成；`mmd_r17_astra_rf_conservative.json`、`mmd_r17_astra_rf_queue.json` |
| DEIMv2尾段适配 | 完成提案实现；`r17_astra_deim.py`、`mmd_r17_astra_deim_tail.json` |
| Windows1024真实COCO数值迁移/loader/参数组/标量恢复 | 通过；`windows-tail1024-02/check/cpu_admission.json` |
| Windows1280同上 | 通过；`windows-tail1280-01/check/cpu_admission.json` |
| Windows RF实际模型/参数组/原生loader | 通过；`windows-rf-conservative-01/check/cpu_admission.json` |
| CPU合成亲本迁移（严格允许派生buffer缺项、拒绝head缺项） | 通过；`windows-parent-contracts-01/logs/stderr.log` |
| Python纯配置/批准/上游拒绝契约 | 4项通过；`tests/test_r17_astra.py` |
| PowerShell解析、无批准Start拒绝 | 通过；`windows_launcher_tests.stdout.log`及最终复验记录 |
| MMD Final100亲本实际迁移 | **待上游封存**；CPU检查只用现有官方COCO权重 |
| 模型forward/backward、AMP、显存、完整epoch恢复、导出一致性 | **待批准后的CUDA Smoke**；本轮没有执行 |
| 注册计划任务、自动GPU接续、正式训练 | **未执行**；只有准备好的独立入口 |

CPU smoke准确范围：不执行检测器前向/反向，不以微型标量AdamW测试冒充整个模型训练生命周期。实际环境无需新增依赖；DEIM和RF都使用已有隔离环境。

最终只读复核（Windows机器时间2026-11-29 13:32:57 +08:00）：**14个新增交付文件Mac/Windows SHA全部一致；原R15 launch所列依赖0项变化；没有`MMD-R17-Astra-*`计划任务；R15仍Running，DEIMv2完成22轮，最近轮607.41秒，可用RAM6.56GiB。** 原件`deployment_verification.json`。这只证实文件/任务保护和稀疏状态，不是训练吞吐零影响的反事实测量。

## 2. 首先决定投哪条路线

1. DEIMv2 Final统一AP、AP75/AP90和固定既定融合总体有用：优先 **C2-1024控制20轮**；通过控制门槛后做 **C2-1280试验20轮**。
2. DEIMv2总体无收益或只有稀有类AP95信号：优先 **C1 RF Medium保守骨干LR100轮**。
3. 两条路线都无有效增益、5080可用时，再做C3 Cascade R-CNN的独立环境兼容准入；本轮不提供未经实测的可开训声明。

Full不是默认下一项。对胜出的Train1400方案再批准Train2000迁移；H600重叠结果不能用于挑Full checkpoint。当前适配器明确拒绝Full，避免将诊断配方误当生产迁移。

## 3. 批准前的上游检查

上游Job **20261129-003315** 必须同时满足：

- 主`exit_code.txt=0`、`status.state=completed`；DEIMv2 task也成功退出。
- Final/Best完整导出、原生评分、统一评分、acceptance和artifact_index封存。
- 使用的亲本是Train1400 fixed Final100 EMA、非H600 Best；checkpoint SHA与Final导出报告一致。
- 正式进程清理完成，`Local\MMD-R5A-GPU`互斥可立即获取，无已有GPU compute process。

`r17_astra_deim.upstream_ready`在上述完成前拒绝读取亲本；启动器在执行时再次检查。**不在后台轮询在途训练，不抢锁、不自动停止上游。**

需要人工核对状态时，仅一次只读：

```zsh
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r15_windows.ps1 -Mode Status -JobId 20261129-003315'
```

## 4. C2：DEIMv2尾段精确操作

### 4.1 提案参数

两臂读取同一个`mmd_r17_astra_deim_tail.json`，仅`--resolution 1024/1280`不同；batch2/累积8、workers2、20轮、固定Final20 EMA。1024控制先行；不自动以“已有8小时空档”为由启动1280。

`r17_astra_deim.py`独立实现，读取但不修改R15 helper/source。亲本只抽取EMA；派生anchors/mask按分辨率重建；其余tensor strict检查。AdamW/EMA历史重新开始，与原100轮resume不同。Resume只用于**新20轮run自己的**完整checkpoint，恢复模型、optimizer、EMA、scaler、scheduler、RNG；无best回滚。

### 4.2 批准文件

`runs/val/mmd-r17-astra/approval-template-1024.json`和`approval-template-1280.json`均为`approved:false`。包含当前有效recipe SHA和runtime SHA，**本轮不会改为true**。

用户明确批准某臂和操作后，把对应模板复制到例如：

`runs/ops/r17-astra-approved-1024.json`

记录真实批准来源，`approved_by_user`非空，`operations`按实际批准为`["cuda_smoke"]`或`["cuda_smoke","train"]`。任何代码、分辨率或配方修改都需更新hash并重新判断准入；不能把另一个分辨率Smoke复用。模板是显式执行边界，不替代科学决策。

### 4.3 只读执行门槛检查（批准后）

在Windows仓库根目录：

```powershell
pwsh -NoProfile -File .\run_mmd_r17_astra_windows.ps1 `
  -Mode Check -Kind Smoke -Resolution 1024 -JobId r17-tail1024-check01 `
  -Approval runs/ops/r17-astra-approved-1024.json
```

检查不启动CUDA。每个Check使用新JobId，结果/退出码写入`runs/val/mmd-r17-astra-jobs/<JobId>/`。

### 4.4 CUDA Smoke（尚未执行）

```powershell
pwsh -NoProfile -File .\run_mmd_r17_astra_windows.ps1 `
  -Mode Start -Kind Smoke -Resolution 1024 -JobId r17-tail1024-smoke01 `
  -Approval runs/ops/r17-astra-approved-1024.json
```

Smoke在**完整20轮调度**下执行：

1. 同亲本完整Train1400 epoch1，保存全部状态，预期退出75。
2. 新进程完整恢复，epoch2，核对LR/scaler/EMA/scheduler/optimizer前进，预期退出75。
3. 24图原生FP32导出；原生/转换评分和既有统一预览评分；记录CUDA显存。
4. 全部通过才写`runs/rgbdt/mmd-r17-astra-tail1024-r17-tail1024-smoke01-smoke/cuda_admission.json`。

Smoke是两完整轮，5050规划约20–30分钟+导出，不是几十秒的假准入。只覆盖低增强尾段，不需再次运行R15强Mosaic探针；必须保留至少512MiB观测余量，1280另测。两臂都通过不能保证所有目标数峰值永不OOM。

### 4.5 正式20轮（尚未执行）

Smoke通过、该操作已获批准后：

```powershell
pwsh -NoProfile -File .\run_mmd_r17_astra_windows.ps1 `
  -Mode Start -Kind Train -Resolution 1024 -JobId r17-tail1024-train01 `
  -Approval runs/ops/r17-astra-approved-1024.json `
  -SmokeAdmission runs/rgbdt/mmd-r17-astra-tail1024-r17-tail1024-smoke01-smoke/cuda_admission.json
```

正式run从封存亲本重新开始，Smoke不混入结果。训练→Final全H600导出→原生复现检查→统一raw/NMS和两项固定融合→封存。此固定评分复用`r15_score.py`，不增加权重搜索。

1024 Final相对亲本整体下降≥0.5pp且AP75/AP90同降则停1280；否则按研究报告的C2门槛执行1280同样流程（替换Resolution/JobId/批准文件/Smoke路径）。收益未知，不能保证20轮足够收敛。

### 4.6 断线、恢复与定时接续

- `Start`使用Windows计划任务、当前交互登录用户和ExecutionTimeLimit=0；SSH断线不终止已启动计划任务，Windows用户须保持登录，防休眠在Run期间启用。主任务返回启动状态和log路径；各工作负载stdout/stderr直接到不同文件，保留进度条。
- 状态读取：`-Mode Status -Kind Train -Resolution 1024 -JobId r17-tail1024-train01`；该模式不需批准文件。
- 若训练进程故障但已有完整last，使用相同配置/批准/JobId并加`-Resume`，成功阶段跳过；已成功上游不会重训。**导出/评分中断后输出目录已存在会Fail Fast，需将本次未完成输出明确归档后再恢复相应阶段**，不会静默覆盖。健康任务不要手动停止。
- 可批准后加`-At '2026-11-30 06:00:00'`（机器本地时间）注册一次性定时任务。届时上游未完全封存、GPU仍占用或Smoke不匹配则**失败退出**，不常驻等待、不改上游，也不会自动重试。时间仅示例，不是预计完成承诺。
- 可以事先分别准备已批准的Smoke与Train定时任务；Train必须引用同配方Smoke产物且实际通过才运行。由于首次成绩需要科学判断，本轮建议用户先批1024控制，不注册无条件1280链。
- **本轮仅准备这些能力，没有调用Start、注册计划任务或创建true批准文件。**

## 5. C1：RF Medium保守骨干LR精确操作

复用已审计的`r15_rf.py`和`run_mmd_r15_windows.ps1`，只读取新的Astra队列文件。算法变量只有encoder nominal LR降低3倍。**原生1024/PIL+mask导出维持原契约**。

下列是批准后、R15全部成功退出并释放GPU之后的命令；不在在途队列中追加/修改任务：

```powershell
# 示例JobId必须替换成启动时唯一YYYYMMDD-HHMMSS；先Smoke。
pwsh -NoProfile -File .\run_mmd_r15_windows.ps1 -Mode Start -Kind Smoke `
  -Plan mmd_r17_astra_rf_queue.json -JobId 20261130-120000

# Smoke主退出0并完整准入后，才启动正式100轮。
pwsh -NoProfile -File .\run_mmd_r15_windows.ps1 -Mode Start -Kind Queue `
  -Plan mmd_r17_astra_rf_queue.json -JobId 20261130-123000 -AdmissionJob 20261130-120000
```

此旧启动器使用`MMD-R15-Smoke/Queue`任务名，所以**必须等原Queue结束**，不得为了R17替换运行任务。新配置本身的`status`仅是提案标记，旧R15启动器不会据它强制审批；因此C1命令需要用户明确批准后由执行Agent调用，不将其注册为无人审阅的自动接续。既有runtime/config SHA准入机制会拒绝错误Smoke。C1不需要新训练适配器，避免为同一官方训练流程另造框架。

若5080可用，首个科学对照仍建议b2/a8，避免同时改batch。之后性能优化/Full再以真实显存和data_time决定b4/a4或b8/a2；改变配置即重新Smoke。不把5050小时数直接除2。

## 6. CPU验收复现及工程保护

已部署文件清单和逐文件SHA在`deployment_verification.json`。核心文件：

- `r17_astra_deim.py`、`r17_astra_cpu.py`、`r17_astra_rf_cpu.py`、`r17_astra_score.py`
- `mmd_r17_astra_deim_tail.json`、`mmd_r17_astra_rf_conservative.json`、`mmd_r17_astra_rf_queue.json`
- `run_mmd_r17_astra_cpu_windows.ps1`、`run_mmd_r17_astra_windows.ps1`
- `tests/test_r17_astra.py`、`tests/test_r17_astra_parent.py`、`tests/test_r17_astra_windows.ps1`

CPU脚本只读现有源/数据/公开权重；输出到独立`runs/val/mmd-r17-astra/windows-*`；`workers=0`，BLAS/OpenMP/Torch线程1，BelowNormal，CUDA_VISIBLE_DEVICES=-1。启动前可用RAM需≥4GiB，运行降至3GiB以下仅停止本研究子Job。现有Windows venv启动器会包一层Python进程，日志记录真实数值进程PID和进程内峰值；不是多个并行研究worker。

不需要重跑已通过的完整检查。改了配置/loader相关实现后才使用新的Attempt：

```powershell
pwsh -NoProfile -File .\run_mmd_r17_astra_cpu_windows.ps1 -Resolution 1280 -Attempt new-unique-attempt
pwsh -NoProfile -File .\run_mmd_r17_astra_cpu_windows.ps1 -Candidate RF -Attempt new-rf-attempt
pwsh -NoProfile -File .\tests\test_r17_astra_windows.ps1
```

后续真实CPU测试仍不能调用detector forward绕过“本轮无新推理”边界。实测RAM峰值记录与稀疏主机采样不等于正式训练零影响保证。

## 7. 失败、已修复问题和剩余限制

- `windows-tail1024-01`：YAMLConfig拒绝`.json`扩展名；改为JSON内容的`.yml`，与现有R15约定一致。保留stderr，后续02通过。
- 初版launcher把Job Object累计进程数必须为1当成单研究进程证明，实际venv包装进程使计数为3。移除错误断言；保留Job隔离、worker0、线程1和进程内PID/峰值审计。未新增数值并行。
- 初次SSH命令被远端shell展开变量，改用EncodedCommand只读检查；一次scp超时后只拉必要文件成功。
- 亲本迁移只完成合成结构验证与COCO实际迁移，尚未接触在写入的MMD parent。GPU forward、AMP数值、FP32完整导出、CUDA状态恢复还需要完整Smoke。
- 自动接续是一次性、满足条件才启动；没有无限轮询/自动修环境/自动降配。技术错误透明失败，保留退出码。
- 模型收益、58.2%以上线上结果、5080可用时间、是否批准C1或C2，都是尚未解决的问题。剩余工作已明确到上述最小实验，无须等待进一步大规模CPU文献研究。

## 8. 用户回来后的最小决策清单

1. 查看DEIMv2 Final封存统一评分及两项既定对照。
2. 选择 **C2-1024控制→条件1280** 或 **C1保守RF100**；批准精确配置和CUDA Smoke。
3. 指定5050/5080可用性。5050健康训练可超过8–10小时窗口；5080优先用于真实高分辨率。
4. Smoke通过才启动匹配正式run。C3暂不投入安装和训练；Full需依据新证据另定。
