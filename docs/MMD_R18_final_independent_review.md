# R18 夜间自动接续最终独立审查

> **最新实际状态（2026-11-29 12:13Z）：用户授权的最小入口修复已完成，正常Mode Start已成功注册并启动，任务处于A/wait。** 外部`-Approval`不变，批准对象统一为`approvalRecord`，完整入口5场景定向回归通过；用户明确允许迁移批准身份，1983项仅launcher一项SHA变化。R15继续运行、R18未占用GPU；详见文末“入口修复及正式启动成功”。下列阻断和审查结论按时间保留。

> **实际首次启动发现新增阻断（2026-11-29 12:01Z）：当前启动状态NO-GO。** 用户已正式授权，批准文件的1983项指纹校验通过，但Mode Start在注册前失败：PowerShell不区分大小写，`[string]$Approval`与`$approval`是同一变量，批准对象赋值后被转为字符串，导致operations丢失。原定向复核未覆盖入口参数绑定。任务未创建，R18未使用GPU；用户要求不改执行代码，因此未擅自修复。详见文末“首次正式授权启动回执”。以下GO及NO-GO均保留为各阶段历史决策。

> **最新最终决策（2026-11-29，三项修复定向复核）：GO WITH RISKS。** 原三项问题均已关闭，未发现新的实际注册阻断。允许用户明确授权并注册条件式自动等待任务；不表示真实CUDA已经准入。可同时批准Cascade主线、受限C2-A备选及有限已知封存恢复。详见文末“修复后最终定向复核”。以下初审NO-GO正文及当时建议作为历史原文保留，由文末决策更新。

## 历史初审（原NO-GO结论与证据保留）

2026-11-29。结论：**NO-GO（当前版本不应批准并注册夜间接续）**。

这是注册准入结论，不是对 Cascade 模型路线或冻结配方的否定。存在一个确定的目标 Python 版本兼容性阻断；另有正式训练授权前应补齐的显存观测范围缺口。修复范围限于 R18，不需要修改运行中的 R15、重新选型、重跑完整 CPU 检测器或 8400 步日程测试。

## 证据范围

- 本次独立执行：逐文件校验 `windows-evidence/deployment-verification.json` 的 **24 个部署文件，全部与本地一致**；校验 `windows-evidence/manifest.json` 的 **92 项证据，全部通过**；旧 CPU admission 原件 SHA 与新日程报告引用一致。
- 本次独立执行：使用 `r18_handoff.verify_task` 检查已拉回的真实 RF Large 封存包。Mac Python **3.14.2** 下，**1323 个文件、Final/Best/中间权重哈希、原生及固定融合证据通过**；索引 SHA 为 `8f8517a292dc41a3f6537d12701f3e2b60000246d74d70bf8540523bb3678d07`。识别 1314 项已知索引异常记录，包括路径别名和可精确重建的旧 stages 快照。没有加载模型或重新评分。
- 本次独立执行：系统 Python **3.9.6** 对真实 RF `stages_check` 报 `ValueError: Invalid isoformat string: '2026-11-28T16:33:29.0569538+00:00'`。本机没有执行目标 Python 3.10；对 3.10 的阻断判断来自该版本解析限制、实际七位小数输入及未适配的调用路径，不能表述为已经在 Windows 重跑失败。
- Windows 原始回执复核，而非本次重跑：CPU 检测器诊断及单图评分退出 0；通用契约 60 项通过；`schedule48-01` 32 项通过，包括实际 Torch SGD/LambdaLR 8400 更新和 epoch31 恢复跨两次衰减。
- Windows 最后已有记录是 2026-11-29 10:47–10:49Z：DEIMv2 完成 53 轮、R15 running、R18 tasks 为空。没有实时核实当前 Windows 状态；这不是阻断理由。
- 未访问 SSH/Git remote，未安装依赖，未启动 CUDA，未注册任务，未生成 true 批准，未修改 R15 或 R18 执行代码。本次只新增本审查文档。

以下证据路径以 `runs/ops/r18-preparation/windows-evidence/` 为基目录，RF 原件在 `runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400/`。

## 按严重程度列出的问题

### 1. P1：阶段日志时间戳仍不兼容目标 Python 3.10——注册前必须修复

**位置：** `r18_handoff.py:330–331`；对照已适配的 `r18_handoff.py:216–219`。

`live_gate` 已裁掉 .NET 时间戳超过六位的小数，`stages_check` 却直接使用 `datetime.fromisoformat(...replace('Z', '+00:00'))`。上游 `r5a_windows_process.ps1:190–191` 使用 .NET `ToString('o')`；真实 RF 阶段 `process.json` 的 StartedUtc/EndedUtc 均带七位小数。Python 3.10 的此解析接口不支持该形式。

**实际影响：** R15 活跃时 A 分支提前返回，因此 Windows 的 `handoff-active-pass` 演练不会触发问题。R15 退出后，第一次完整验收进入 `stages_check`，异常被 `inspect` 捕获并分类 D，launcher 停止；即使允许已知封存恢复，也到不了 C 的 ready 分支。今晚可能因此让 GPU 空闲到人工介入。

**现有测试盲点：** `tests/test_r18_handoff.py:96–99` 的阶段时间只有整秒；七位小数测试 `:276–279` 仅修改 `sampled_utc`。32 项通过不覆盖真实阶段时间解析。

**最小修复：** 在 R18 内复用统一的 .NET UTC 解析函数，让 live 和两个阶段时间字段采用相同的小数裁剪规则；增加真实 RF 阶段时间戳的单项回归。用目标 Windows Python 3.10 做隐藏 CUDA 的解析/阶段验收定向复验即可，不必重跑训练或日程。保留全部原始时间戳文件。

### 2. P2：768 MiB 实际空闲显存门缺少验证/导出阶段观测——批准完整自动训练前补齐

**位置：** `r18_cascade.py:404–416, 420–434, 460–478`。

`minimum_free_mib` 仅在训练循环每 20 图采样。之后的完整 H600 FP32 验证没有更新该最小值；独立 24 图导出也没有提交 free/headroom 观测供 admission 校验。`peak_reserved_mib` 包含同进程验证峰值，是有效保护，但它不包含桌面/其他进程占用，不能替代实际 free 门。

这是代码中的观测范围缺口；**没有证据表明机器已经 OOM 或实际余量不足**。现有 Smoke 能验证这些阶段执行成功，却不能完整证明它们满足声明的实际 free≥768 MiB。

**最小修复：** 在现有 H600 验证和 24 图导出中记录实际 free 采样及 allocator 峰值，并纳入 `admit` 的同一 768 MiB 判断。无需新增 Smoke 轮数、改配方或重跑 CPU 模型；由获批后的原定两轮 CUDA Smoke 取得数值。完整自动训练授权应绑定补齐后的 R18 身份。

### 3. P2：C2 的 fallback 捕获范围包含控制层失败——仅对 C2 自动授权构成阻断

**位置：** `run_mmd_r18_windows.ps1:62–68, 150–165, 176–180`。

Cascade Smoke 外层 `catch` 捕获所有异常，包括 `Stage` 在实际启动前发生的授权校验、进程/GPU快照查询失败。除停止请求、cleanup 失败及残留 GPU 进程外，没有要求存在一个实际失败的 Cascade 工程/准入阶段。因此，控制查询短暂失败而随后恢复时，也可能进入 C2 分支；这不等于 Cascade 工程或 CUDA 准入失败。

**最小处理：** 今晚批准操作列表不包含 `c2_smoke` / `c2_train`。若要同时批准 C2，则先让 fallback 要求明确的 Cascade 阶段失败证据；授权、互斥、查询、资源交接失败保持停止。无需改变 C2 冻结评分门。

## 其余审查结果

### A. 48 轮训练契约：通过代码及已有原始回执复核

- 48 epochs / 175 updates 每轮 / 8400 总更新；175 更新 warmup；完成 5600、7700 次更新后降低下一次更新 LR。
- 12/24/36/48 归档；Final 必须 48/8400，合法 Best 独立保留 H600 选轮偏差。
- Smoke 只限制执行 epoch1/2，读取同一正式 scheduler，第350步 LR=.005。
- 累积8，非有限梯度失败而非静默跳步；checkpoint 保存模型、SGD momentum、scaler、scheduler 和 Python/NumPy/Torch/CUDA RNG。
- 实际 Torch 日程证据在 `schedule48-01/{schedule.json,logs/stderr.log}`；本次没有重复执行。

### B. Cascade/CPU/CUDA：CPU边界清楚，真实 CUDA 仍待准入

- 官方 COCO Cascade R50-FPN；358 tensors 迁移、6个分类层 weight/bias 重置到13输出，source-only为空。RGB输入、BGR转RGB归一化及12类一致。
- 正式内容 tensor `3×1024×1820`，padding到32倍数；原尺度框恢复后clip/归一化。原生100、RCNN NMS前全部类别候选、融合1000候选分别导出。
- NMS在类别偏移前转FP32；RoI尺度计算/RoIAlign FP32。其他未支持算子执行即失败。
- CPU实际为256×448小诊断、RPN64/采样32；不能证明正式尺寸/AMP/Blackwell CUDA可用。
- launcher顺序为完整epoch1 → 新进程恢复epoch2并H600验证 → 24图导出/评分 → admission → 正式独立目录从COCO初始化。Formal不会继承Smoke模型权重。
- CUDA算子、正式分辨率AMP、真实显存和耗时由原定Smoke解决；问题2须让该门拥有完整所需观测。

### C. 封存恢复与交接：恢复逻辑本身可用，问题1阻断实际入口

- Windows旧writer SHA `d62b9b53…`、旧verifier `f3687e7a…`，不能以Mac已修版替代实际部署判断。
- 真实RF状态为 completed/0；封存索引仍有路径双键和前后快照问题。C并不要求原任务必须非0，因此覆盖这条实际路径。
- 实际RF包在现代本地解释器下通过独立验收；仅精确路径别名及字节可重建快照可恢复。未知错误、评分失败、缺失/损坏权重、native或固定融合不一致不能因存在旧索引异常而变为C。
- 恢复报告排除上游和训练目录，独占新建；原退出码、日志、索引不变。
- 正式Run有单handoff mutex、GPU mutex、取得锁后第二次完整验收及每阶段前进程/GPU/批准检查。成功阶段Resume跳过；半成品导出目录会停止，需人工归档，不会静默覆盖。
- 实际GPU XML的13条记录中，11个冻结桌面二进制条目覆盖桌面C+G路径，唯一非白名单类型/路径为训练Python（有重复桌面进程记录）。完整路径、类型和SHA绑定，无宽泛进程名放行。
- 白名单应用更新、新开非白名单GPU应用或额外Python可能保守阻断；这是非阻断运维风险，不建议自动扩大白名单。
- Interactive计划任务可跨SSH断线继续，但要求同一Windows用户保持登录；Run期间已请求防休眠。注册本身没有定时触发器，必须随后Start任务，或使用 `-Mode Start` 注册并进入等待。单独Register不会自动开始轮询。
- 已有SSH只读观测在R15运行时报告mutex free，不能作为跨会话互斥证明；实际接续使用与R15相同Interactive用户会话并重复检查任务/所有Python/GPU，不能改成不同登录会话而仍声称同等保护。

### D. C2-A：门槛实现清晰，真实亲本与CUDA尚未验收

Final100亲本、原始1024有效配置、实际CPU EMA迁移、历史raw重放（仅缺资产时允许50%下限，损坏失败）、固定最大收益≥.20pp、AP75/AP90不降及排除ball/tricycle后正向门均已实现。灰区/拒绝退出非0。获独立授权后仍要两完整轮CUDA Smoke、恢复和24图评分。没有无条件C2-B路径。今晚建议不授权C2，原因见问题3。

### E. 评分/研究契约：通过

完整H600评分先精确重建V09；固定add-w2 / replace-D-w2 / replace-F-w4，launcher传 `--replace-f`。Cascade fusion bank不额外套RF的.7 NMS。原生COCOeval与比赛评分分开；统一评分使用原GT、固定12类、strict-recall AP101及top100。覆盖诊断明确不是一对一召回/AP。Final48晋级门是后续审议门，不会由成绩触发另一轮自动训练。未发现Test1000进入训练、调参或选型路径。

## 建议授权边界与最短闭环

**当前：保持 `approved:false`，不注册。**

1. 修复问题1，并在目标Python3.10定向验收真实阶段时间；补齐问题2的现有Smoke显存观测。R15依赖保持原部署。
2. 同步变动的R18文件、更新部署哈希，并在Windows实际运行目录重新生成false模板；不沿用本次旧模板的files指纹。
3. 用户随后明确授权时，建议字段为：`upstream_job:"20261129-003315"`、`profile:"b1a8"`、`operations:["cascade_smoke","cascade_train"]`、`allow_known_archive_recovery:true`，并记录用户身份。C2两项不列入operations。
4. 已知恢复权限只允许：在全部训练/导出/评分/封存资产独立验收通过后，对精确已知索引别名和可重建stages快照另写新JSON报告，再接续；不允许重写上游成功/失败记录、不允许通用修复或忽略未知失败。
5. 用户授权后才注册并启动等待任务。之后取得B或获授权的C、GPU释放、真实CUDA Smoke通过，才允许正式48轮。GO的含义仍仅为允许注册条件式任务，不是已通过CUDA。

不需要处理的理论项：全MMCV算子兼容、与原MMCV逐位一致、对抗性伪造全部证据、重新选择骨干/精度/分辨率、进一步配方网格。本轮证据已足够作出NO-GO决策，审查结束。

---

## 修复后最终定向复核（2026-11-29）

### 最终决策：GO WITH RISKS

**三个原问题均关闭，无新增实际注册阻断。** 允许用户明确授权并注册自动等待任务。此结论更新历史NO-GO及当时暂不批准C2的建议，范围仅为条件式注册，不是CUDA准入，也不是已经授予GPU执行授权。

### 1. P1 时间戳兼容性——关闭

- `r18_handoff.py:192–198`的`parse_utc`统一处理显式UTC、七位小数裁剪；`live_gate:225`及`stages_check:336`均调用它。仍检查时间顺序，无上游文件写入。
- 复核Windows原始`review-fixes-01/review.json`、`logs/process.json`、`logs/stderr.log`及`exit_code.txt`：目标解释器为**Python3.10.20**，隐藏CUDA，8项回归通过，进程退出0且清理完成，`cuda_initialized:false`。
- `r18_review_check.py:13–38`实际调用生产`stages_check`检查**11个真实RF阶段**，不是只测解析函数，也不走A提前返回分支。报告逐项保留原StartedUtc/EndedUtc，旧快照严格重建通过。
- 本轮独立将报告中的**45项阶段文件size/SHA与上一轮已拉回RF原件逐项比较，全部一致**；确认原始日志未因适配被改写。未重新读取权重或评分。

### 2. P2 四阶段显存观测——关闭

- `r18_cascade.py:41–56`记录实际free、Torch peak reserved/allocated及阶段身份；训练`469–483`采样并保存独立训练记录；H600验证`489–490`调用`export(..., memory_phase='validation')`；24图导出沿默认`export`阶段记录。验证/导出`311,340,346–347`覆盖开始、逐图及结束。
- `smoke_memory:59–84`逐项检查训练epoch1、epoch2、H600验证、24图导出：四阶段齐全，类型/图数/设备/有限非负数值有效，epoch2内验证记录与验证报告一致，各阶段free及allocator headroom均≥768MiB；`admit:531`实际执行该门，结果写入准入文件。
- 缺字段、错配、非有限值均停止，不会生成成功admission。Windows定向回归包含精确768边界、任一阶段free或allocator不足、缺失/非有限/错配拒绝。
- 当前CPU证据证明记录与判断契约；真实数值由原定两轮CUDA Smoke取得。未执行CUDA不构成条件式注册阻断。

### 3. P2 C2-A触发范围——关闭

- `run_mmd_r18_windows.ps1:62–83`每次Stage先清空旧失败上下文，授权/查询/启动器失败不能借用前次记录。仅在本次子进程结果及日志落盘后记录失败上下文。
- `RequireCascadeFallback:85–107`要求允许的Cascade阶段、退出1、清理完成/零残留/无超时/无Job查询错误、类型化失败报告匹配阶段/模式/源码SHA；随后重新核验当前C2授权、进程/GPU状态和资源。任一不满足即停止。
- `r18_cascade.py:26–38,554–568`仅将显式准入/数值失败、Torch CUDA OOM、ImportError及NotImplementedError标为可考虑；原traceback保留。普通未知RuntimeError/ValueError、授权/身份、IO和无报告失败不放行，不按文本模糊匹配。
- Windows`review-fallback-01`生产函数故障注入**20项通过，退出0**；本轮核对测试提取生产函数的方法、结果、各场景日志及fallback报告存在性：1个允许场景可进入C2考虑，19个控制/未知/不完整证据场景全部拒绝。此为CPU注入证据，不冒充实际CUDA故障。
- 已明确允许的Cascade数值/显存/工程失败仍能到达`c2-gate → parent-check → c2 Smoke → admission → c2_train`；原Final100/1024/EMA CPU迁移、冻结评分门、独立授权及两轮CUDA Smoke条件保持。上游独立验收、GPU互斥/初始交接在Cascade try之前，失败不能进入fallback。

### 4. 部署与授权身份——通过

本轮独立执行本地只读哈希核验，证据根目录为`runs/ops/r18-review-fixes/windows-evidence/`：

- `manifest.json` **149项全部通过**；最新部署清单**28个文件与本地源码一致**；清单根副本与`review-delivery/deployment-verification.json`逐字节一致。
- Windows部署回执中的**29个R15受保护依赖**actual=expected，均未变；本轮没有实时访问Windows重新测量。
- 新false模板**1983项files**与旧48轮模板键集合相同，仅`r18_handoff.py`、`r18_cascade.py`、`run_mmd_r18_windows.ps1`三项SHA变化。交集项与部署/上游记录一致；其余指纹继承不变。
- `mmd_r18_cascade.json`、`r18_windows_gpu.ps1`、`r18_c2.py`与修复前存档逐字节一致。48轮配置SHA仍为`dd3647063adbc88a9721b54c02ff58be2cd0dd81db46a533c9fb8378b8b0b312`，C2阈值和桌面白名单未扩大。
- 新模板`approval-template-48-reviewed.json`仍为`approved:false`、`operations:[]`、`allow_known_archive_recovery:false`。旧模板files不匹配，`r18_control.check_approval`的精确指纹比较会拒绝旧身份。
- 完整files规范JSON摘要：`72f5767bbaa6f46c21cc27b9df0039ad20286f1f5bccdf751094d5831d256ae0`；新模板文件SHA：`8d5d4603631987d6613315f42da7a3f19e76bcd0625610a9401f3db670390dbb`，本轮均重新计算相符。
- 最新可用Windows部署快照为`2026-11-29T11:24:39.5789052Z`：R15 running、R18 tasks为空；不将此历史快照表述为本轮实时状态。

### 可同时批准的操作与恢复权限

**可以同时批准以下五项**，基于Windows实际`runs/ops/r18-preparation/approval-template-48-reviewed.json`，绑定`upstream_job:"20261129-003315"`、`profile:"b1a8"`及上述files身份：

| 字段 | 最终准入意见 |
|---|---|
| `cascade_smoke` | 可批准；上游B/获授权C、GPU释放及控制检查通过后执行。 |
| `cascade_train` | 可批准；仅匹配的真实Cascade Smoke准入通过后从COCO执行冻结48轮。 |
| `c2_smoke` | 可批准；仅允许的Cascade工程/准入失败、C2冻结评分及真实亲本CPU门通过后执行。 |
| `c2_train` | 可批准；还须匹配的C2两完整轮CUDA Smoke准入通过。 |
| `allow_known_archive_recovery:true` | 可批准；仅全部资产独立验收通过后的精确已知路径别名及可重建stages快照，独立新建报告，原退出码/日志/索引不改。未知失败不得恢复放行。 |

四项GPU操作列入operations不代表两路线都运行；Cascade通过时不启动C2。用户仍须后续明确授权，再生成true文件。本次报告不是授权文件。

### 非阻断风险与结束边界

- 真实CUDA算子、正式尺度AMP、实际显存及完整恢复/导出/评分仍待既定Smoke；未知异常采用停止，不承诺所有CUDA报错都会自动切C2。free是采样最小值，allocator峰值由Torch记录。
- 保持同一Windows用户登录；Interactive任务可跨SSH断线，Run期间防休眠。仅Register不会开始轮询，获批后还需Start任务或使用Mode Start。
- 冻结桌面二进制更新、额外Python或未知GPU进程可能保守阻断；不因此扩大白名单。
- 本轮只更新本独立审查报告，不修改执行代码、批准文件或原始证据；没有运行CUDA、注册任务、重复CPU检测器/8400步/封存评分测试，也没有重新执行已通过的8项/20项回归。该报告不在批准files集合内，本次文档更新不改变已核验运行指纹。

**证据充分，定向复核结束。最终结论：GO WITH RISKS，允许用户授权并注册条件式自动等待任务。**

---

## 首次正式授权启动回执：新增入口阻断（2026-11-29）

### 授权成功，任务注册失败

用户直接消息`Task：R18 正式授权与夜间自动接续任务启动`明确批准四项GPU操作及有限已知封存恢复。Windows于`2026-11-29T11:59:43.817813+00:00`从最新false模板独立生成`runs/ops/r18-approved.json`，完整1983项fingerprint与已复核指纹一致，`r18_control.check_approval`通过，false模板未改。

- 正式批准文件SHA：`d61b68721aa19c3cfef5731704a0b3e93a8b0ac389ce7e142ec6cc4e96a08e6d`。
- files规范摘要仍为`72f5767bbaa6f46c21cc27b9df0039ad20286f1f5bccdf751094d5831d256ae0`。
- 实际执行`Mode Start -JobId r18-night-01 -Approval runs/ops/r18-approved.json`，launcher退出1；授权子进程退出0，stdout/stderr均空。启动器在第119行报`cascade_smoke must be approved for automatic handoff`，未到Register-ScheduledTask。

### 根因及必要下一步

`run_mmd_r18_windows.ps1:5`声明`[string]$Approval`；`:118`执行`$approval=ApprovalCheck`。PowerShell变量名不区分大小写，赋值的是同一带String约束变量，将PSCustomObject转换成String，`:119`读取不到operations。`:137`的`$script:approval=...`也复用同名脚本作用域变量，不能只绕过Start检查而认为Run可用。

实际Windows最小只读复现：decoded_type为PSCustomObject且四项operations齐全；赋值后assignment_type为String、approval_path_preserved=false、after_assignment_operations为null、production_check_rejects=true。未修改生产代码、未另建绕过启动器。

此前20项回归隔离提取了生产函数，未执行入口的带类型参数赋值，因此漏检。需要在明确获准后将批准路径和批准对象使用不同变量名，检查Start/Run/Recover相关引用，增加入口参数赋值定向回归，并重新绑定修复后的launcher身份。当前true批准只绑定旧launcher，不能用于未经重新核验的修改版。

### 实际状态与证据

`2026-11-29T12:01:47.0434456Z`只读采样：

- R15任务Running，DEIMv2最近完成60轮，原launcher PID32452仍在Session1；29个受保护依赖SHA均未变。
- `MMD-R18-r18-night-01`不存在；R18 Run进程为空，作业目录仅有授权logs，无训练目录、status或工作负载终态exit_code。
- GPU纯计算进程仍为原上游PID34960；没有R18 GPU工作负载。
- 当前Windows账户`LAPTOP-KOVB26L9\96451`与上游Interactive账户一致，控制台Session1及该用户explorer已确认。因任务未启动，不能声称R18跨SSH继续或防休眠已生效。

证据位于Windows及本地`runs/ops/r18-launch/r18-night-01/`：`approval-verified.json`、`start.stderr.log`、`start-inspection.json`、`interactive-before.json`、`blocked-launch.json`。批准文件及失败JobId目录保留，不自动覆盖或删除；当前不具备Resume所需终态退出记录。

**遵守用户“不修改任何执行代码”的边界，停止重试。当前没有自动等待任务，需要用户允许上述最小修复后再启动。**

---

## 入口修复及正式启动成功（2026-11-29）

用户随后明确授权最小根因修复、更新执行身份并使用同一JobId正常Start。此次仅将启动器批准对象改为`approvalRecord`/`$script:approvalRecord`；字符串`$Approval`继续作为路径，外部接口不变。检查Register/Start/Run/Check/Recover及Cascade/C2操作引用，无兼容兜底，无授权绕过；训练、准入及互斥逻辑未改。

`tests/test_r18_entry_windows.ps1`在Windows使用逐字节相同的完整启动器副本，分进程执行Register、Start、Run、Recover、Denied五入口场景，外部任务/工作负载API使用隔离测试替身。覆盖真实参数绑定、对象类型、operations及脚本作用域、传递给计划Run的Approval路径。5项通过；Run观察到A/wait后由测试触发已有合作停止，因此该测试退出1是预期结果。无真实测试任务/训练。

### 身份迁移与保留

- 唯一获批执行身份差分：`run_mmd_r18_windows.ps1`由`65da5a8e…`变为`500438fcdfaa388e1e42fdb8adf541c594c73dcbcf5ce6de0eaad68ee8699a4c`。
- 新false模板：`runs/ops/r18-preparation/approval-template-48-entry-fixed.json`；旧false模板保留原路径。
- 正式批准仍为`runs/ops/r18-approved.json`，UTC迁移时间`2026-11-29T12:12:19.309815+00:00`。授权四项操作及有限恢复范围不变，附本次直接用户迁移授权及旧批准引用。
- 新files规范摘要：`d648a0a1cdded32075cb7d1fdd279f9ed5164806a619fa7abf6859bfc8dcadb0`。
- 新正式批准SHA：`5769b8c56682a3c215bf47d73f48d5f9d2d3c23da910f974776ad2370f9bedd8`。
- 原批准、旧启动器、旧部署及旧审查报告位于`runs/ops/r18-preparation/entry-fix-01/before/`；首次失败Job目录整体移入该目录的`failed-job-r18-night-01`，三个原日志hash验证一致，首次启动日志继续保留于`runs/ops/r18-launch/r18-night-01/`。不使用Resume、不放宽防覆盖契约。

### 正式执行确认

正常`Mode Start -JobId r18-night-01 -Approval runs/ops/r18-approved.json`实际退出0，计划任务`MMD-R18-r18-night-01`于`2026-11-29T12:12:23Z`启动。

`2026-11-29T12:13:13Z`从新的SSH连接只读确认：

- 任务Running，R18状态`waiting/upstream`、`A: wait`，PID22424，Session1；Start/Run授权检查各退出0。
- R15任务Running，DEIMv2已完成62轮，原PID32452、Session1仍在；29项受保护依赖哈希保持原始启动身份。
- R18 GPU进程为空，GPU计算PID34960仍属上游；live门报告GPU mutex尚被上游占用，R18等待未取得GPU锁。
- 两任务同一Interactive用户96451，用户桌面在Session1。初次SSH已断开而任务继续Running；工作负载不依赖SSH连接。
- A/wait已通过成功防休眠调用；`powercfg /requests`退出0并记录两个PowerShell SYSTEM请求。任务`ExecutionTimeLimit=PT0S`，没有健康墙钟截止。
- 工作负载最终退出码尚未产生；未提前执行R18 CUDA、Test1000或V10。

证据：Windows`runs/ops/r18-preparation/entry-fix-01/`，包括完整入口测试、`approval-migration.json`、`actual-started.json`、`task.xml`、`power-requests.txt`及前后部署清单；Mac拉回目录`runs/ops/r18-approved-entry-fix/windows-evidence/`。

**本次授权实施完成，原入口阻断关闭。自动等待任务已正常运行，后续严格按原B/C验收、GPU释放、Cascade Smoke及受限C2门执行。准备工作结束。**
