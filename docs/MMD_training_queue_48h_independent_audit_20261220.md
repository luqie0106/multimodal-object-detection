# 天选训练队列：48 小时独立故障审计

**历史窗口：2026-12-18 15:01:19 至 2026-12-20 15:01:19 UTC**（北京时间 18 日 23:01:19 至 20 日 23:01:19）。本次独立审查由未参与原队列开发的 Astra 完成，复现与修复实现分别操作。排除鲜明的受控夹具，不把计划中的停放、科学停止、丢失评分或生产包失败算作训练丢失。审计回归在历史窗口之后，全部采用天选实际 user systemd/Fusion 解释器和隔离的临时队列；没有修改正式队列，没有占用正式 GPU 窗口，没有提交比赛。

## 结论与移交线

1. 原生正式服务 r1 确实存在两个可重现的全局故障。第一，训练正在运行时重启 worker，旧进程即使释放，原系统仍可能挂着 `WORKER_RESTART_INTERRUPTED` 永远阻断无依赖任务，而且没有调用恢复命令。第二，前置驱动查询一次异常可以在任何子进程启动前写入 `QUEUE_SYSTEM_ERROR` 全局暂停，从此不再采样。
2. 修复不另建调度。沿用单 worker 和原生 GPU 文件锁：以同一 attempt、真实子进程/设备释放和已提交断点 receipt 为准；对可恢复的观测故障继续核查，不绕过失去的硬证据。最终执行使用**最终审定 SHA**，不是旧 r1 或试验候选。
3. 暂不把某个修复版本的隔离队列通过等同于三条研究已验收。逐项还要审查真正将运行的训练/筛查/预检及重启入口。第 2 项的正式训练、未授权 Test1000，以及需要补齐合规和干预证据的第 3 项正式训练均不自动启动。

## 证据范围及损失口径

- 主服务窗口内原始 journal 有 199 条。另比较用户级 journal 的相关服务事件、kernel/boot 时间轴、正式队列 254 条的状态快照与运行目录实际日志。窗口索引包括 88 行的创建/启动/完成事件。跨边界的 #166 按其拟合单元历史单列。证据表： [主队列事故台账](evidence/training-queue-audit-20261220/queue-incident-ledger.csv)、[全窗队列索引](evidence/training-queue-audit-20261220/queue-window-index.csv)、[相关 unit 日志事件](evidence/training-queue-audit-20261220/related-unit-events.csv)。
- `observed_attempt_wall_s_not_gpu_loss` 是可核的启动至退出墙钟，包括装载、空等、训练、导出、已封存的更新，**不是可相加的 GPU 算力损失**。间隔可能有其他 GPU、CPU、人工窗口。台账空值/「未证实」不以推测填补；未找到确定死因的 SIGKILL 不冒称 OOM。对迟到的 finalize/resume，若没有计量，无法量化真实 GPU 丢失。
- 北京时间 19 日 10:37:10.076，#169 正式回执 exit 0、驱动 12 MiB/无计算进程，但被新 TX monitor 单元判定 release 未验；下一行 10:40:45.788 才开始，实测 **215.7 秒**间隔，含人工处置。state 中保留该异常以及独立 reconciliation 的见证，没有改为成功训练。
- 北京时间 19 日 11:18:20.270 至 11:55:23.217 主 unit 未运行 **37 分 02.947 秒**。journal 与 boot ID 确认跨正常停机日志及后续开机；未查到确切下令者或是否本可安排训练，不能把这一段报成 GPU 误停损失。
- 北京时间 20 日 19:34:28 至 19:34:34，#242/#243/#244 因 45.47/44.56/43.09 一类实际温度小数被 `int()` 拒绝，退出 77，三次自身 attempt 共 **4.51 秒**；之后第一条修复 #245 在 19:43:35 开始，间隔约 9 分钟，不能将整个间隔称为实耗。#246 还确实因真实 service 找不到 `reserve` 模块退出（13.84 秒），#248 在 #247 DLA 安全交接后继续并完整终态。
- #172 用了 **31 分 53.76 秒**，叶 supervisor 没给 exact unit/zero-PID 的清洁终态，不能把完整用时算丢失，也没有证据说是物理 OOM。#203 花 **36 分 28.84 秒**，已保存训练阶段权重，但导出 `sha()` 缺参数导致整条被标失败。后续以同一代独立取权重/评分，不重跑已有训练。
- 窗口早段频繁手动 hold 用于生产优先/批准边界。#175 是明确停放的旧 B E20，不是卡死或待自动恢复；未碰。离线评分独占条件的历史失败是缺失结果，不是科研负收益。

## 六类审查

| 领域 | 实机证据 | 当前判定与处理 |
|---|---|---|
| 资源与误停 | 主 unit 合成配置无 elapsed GPU RuntimeMax；旧任务 #180/#214/#224 的叶 terminal 明示 Memory/PSI bounded wait；#177 固定 SAM 预算停、#193 first32 启动投影停、#220 剩余时间不足停。旧 CPU handoff journal 可见真实 PSI 公式和 NVML 5s timeout。 | 新入口不得引入这些旧叶门槛。主 broker 查询可恢复的观测失败时必须不启动，并继续新样本；缺少显存/同锁归属证据不可当作可启动。CPU 低优先级支线和生产不改原优先顺序。 |
| 启动与运行 | 真实 Fusion r1 为 effective ExecStart；基本 unit 的旧 Python 只在 drop-in 丢失时可达。#189 缺 mmdet；#207 缺 importlib.util；#242–244 温度十进制；#246 缺 reserve；#226 lease/owner/spec；CPU Aux 一次实证拒绝 cgroup。 | 每个正式、恢复及兼容入口用真实工作目录/环境子进程验证，温度不得参与本批任务 gate。不要把 Mac import 成功或仅生成 unit 当天选接管成功。 |
| 断点 | 旧 r1 对 worker restart 不恢复；固定双文件相继替换不能保住半提交情况下的上代。旧 #221 验出 AdamW group/LR/decay 不同，拒绝有价值。H2 #217→#218 实际检查边界 checkpoint，却有旧硬限，不能直接复用旧主函数。 | 写唯一代并独立回读，checkpoint 内容包括 raw model/AdamW、EMA、LR/scheduler/实际步数、RNG、数据游标；最后原子提交小 receipt。损坏一代/合法旧 generation/异常训练进程重启分别验证。 |
| 生命周期 | #203 已拟合但后续导出错误混成同任务失败，#182 GPU feature 单元结束而 CPU pending，#232→CPU 后端 #235/#236 是不同验证。另有 CPU 几何、JSON 序列化事故，并不证明训练失败。 | 训练拥有自己的 fresh terminal 和权重，经证据的真实 artifact dependency 再进入评分；评分/导出/报告/Git 不逆向持有或污染拟合状态。 |
| 队列/恢复 | old r1 重启后全局冻结 CPU 注入复现；旧 #169 新活跃服务误伤已实证；过期采样全局冻结在 r3 复现。artifact 不通过只挡确实依赖的任务；`after` 单纯顺序，不是成功依赖。 | 恢复前核同一已释放 fence、旧 token/PGID、原生 lock 和实际 driver。只允许合规的明确可恢复 attempt 单次自动接续；坏断点拒绝本行，不污染无依赖后继。人工 pause 和真正不清楚的 GPU 占有仍保留。 |
| 历史与绕过 | 旧 H2 #218 实机 wrapper 中 `RuntimeMaxSec`、`remaining()` 同时会限制启动、epoch 中途、保存与后端；Git `968b7ae` 谱系正是保留旧预算的历史方案。L-B 旧 sidecar、E4、RPSB 旧兼容入口分别存在。旧 sidecar 在该快照非 active；仓库中仍看到 enabled 的 RPSB 旧 unit，不能推定它一定会阻塞 GPU。 | 新三条不引用整份旧入口，只接受依赖/子进程清单和无硬限实际执行路线。不要删除或擅改历史流程。审查而不自动启其恢复入口。 |

主 worker r1 谱系校验（天选）：

- `runs/ops/training-queue/deploy-night-minimal-20261219a-r1/queue.py` SHA-256 `323a37eb7db20d27d6a0082b4ae55895afcf929dd867ca5b059f76a0d92cbffe`
- `release.py`：`df327a0d6724d901059896e6698d2d3da3dec7b697587575299c3cc8b2029ab8`。主进程 119974，正式 GPU #254 fresh/安全释放已验。任务正在生产时不可为了部署重启现服务。
- Git 工作区在天选有大量独立本地修改，审计没有用 reset/checkout/rebase 或覆盖文件。Git 对照来自 Mac 的仓库原始对象。已核实际改动：`83c07d5` JSON 审计 I/O，`74f1ae9`、`8e209e7` SAM cap 恢复方案，`84970be` EDGE320 单次接续，`e5ef8ae` 官方图路径验证，`ba75243` cutoff 路径，`968b7ae` H2 边界接续仍保留旧预算，`8a39d4e` / `9e889f7` L-R Fusion 与注册依赖。只记录/报告的 Git commit 不冒称实机修复。其余以替代进程终态和 SHA 见证，不补造提交号。

## 独立回归方法

所有故障注入均在天选随机临时目录，使用独立 transient unit、真实 Fusion Python 与同一实际 worker 源文件，以 CPU 检查，无正式 GPU 训练。真实 Linux systemd restart/cgroup 和调度心跳。仅对一次异常驱动返回测试对该临时 unit 注入 PATH shim（退出一次，此后即系统原始二进制；不替换主机二进制）。

| Case | 原现象 / 独立检查 | 结果 |
|---|---|---|
| 原 r1 有效代存在时重启 | 先让一个退出54普通任务失败并继续，待下个进程提交临时断点；systemctl restart 该试验 unit；另排无依赖见证任务。 | r1 重启后冻结，自动恢复与后继均未运行。 |
| 初版 r2 冷重启 | 合法 manifest/校验和断点允许 resume；篡改 1 代断点则不调用 resume。 | 两个条件分别恢复/拒绝，后继照跑；r2 的固定“双文件”设计不予批准。 |
| 最终代式提交 + worker restart | 真 PyTorch toy 记录 model、AdamW 两次更新、EMA、LR、两种 RNG、epoch/游标；已独立读取代2，再写半份坏代3但不提交通知，同时重启该 unit。 | 旧代2恢复；坏代3隔离；有 artifact 依赖的前任务失败行被挡，无依赖标记完成。 |
| fit 子进程 SIGKILL | 同一 worker 保持运行，真实 SIGKILL 已有代2回执的自有计算子进程。 | 一次恢复，保留 worker PID，物理 release 通过。 |
| 错 token | artifact 内容本身可读取，故意与 attempt token 不一致。 | 不重启原任务；只阻实际依赖，无依赖行继续。 |
| 前置驱动观测异常 | 首次查询 exit 75，此后真实驱动正常。 | r3 确实全局永久 pause，两个无依赖项均 queued。后续 fix 以附录实际测试为准。 |

## 残余风险

- 各训练实现仍需按其真实 checkpoint shape、optimizer groups、冻结状态、EMA/RNG 与数据情况逐一验证。CPU 合成恢复不证明完整 GPU 多轮训练已成功，不能替代研究入口的实机复核。
- 当前拉起 worker 的 user manager/cgroup 可能过载；实际物理锁、残留进程无法核验时，仍不可开启第二个 GPU 任务。不得为了减少等待而将未知资源当空闲。
- 下载于窗口后的临时测试保留日志锚和散列；发现的老入口不作追溯重跑，代码与权重原样保留。同步或报告失败不会挡住既获准训练。

## 最终 broker 修复与独立签署

**R5 隔离 broker 关键路径：PASS。审计快照的正式服务仍是 r1，未由审计人切换。** 签署对象与 [修复差异](evidence/training-queue-audit-20261220/native-restart-r5.patch)、[脱敏实机回归](evidence/training-queue-audit-20261220/independent-regression.json) 一一对应：

| 文件 | SHA-256 |
|---|---|
| queue.py | `8fefcaa760a3e1076fabf1aa4dc66a223554c1031d650ddb61b90bd9cb665733` |
| release.py | `44bd423d794ca3737be5414e6af5691d3050779e778afa82fca1ff413a72c7ff` |
| restart_checkpoint.py | `77f1259cb4bb83d2e783fd76ea8d617e390c7230d6a13ce21fad90dd25652070` |
| outcome.py（未改） | `9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15` |

R5 的独立 TX 现场：

- 15:10:34 UTC，一份完整但暂时有 compute PID 的前置观测，被正确识别为不能放行；之后使用系统驱动重新实测 idle，两个任务依次结束。为不接触生产锁，仅在该测试实例把 canonical lock 指向私有临时 inode；没有创建 CUDA 上下文。r4 相同测试在一次观测后全局暂停。
- 15:10:44 UTC，前置驱动返回非零 42（仅测试进程单次注入）；一秒后换成真实驱动新实测，两个任务继续。r3 单次观测异常退出75曾导致永久暂停。R5 保留参数错误/权限等真实系统错误的显式失败，不允许把未知当空闲；开发者另测现成 worker 的持续观测缺失退避/恢复，独立审查以自己的上述运行作为关键签署依据。
- 15:10:53、15:11:04、15:11:15 UTC，重新核了半写新代、真实子进程 SIGKILL、错误 attempt token，结果分别为恢复旧代、恢复旧代、拒绝启动只能阻本行。在三个运行中，真实 artifact 依赖的失败都只阻自己，无依赖后继均完成。
- 审计时发现 `q` 兼容 wrapper 当前仍硬指向 r1，生产切换须在已核闲置、GPU 锁无持有、真实 worker/leaf 无冲突后，同时验证 effective ExecStart 与 q 的 add/retry 实际用同一审定版本，保持 status 的真实回执映射，且保留旧 unit/drop-in 作为回退。不要用新 worker 的结果来声称原机现已切换。
- R5 将正常退出 0 与崩溃区别开。允许恢复的故障类型须为逐阶段可验证的精确退出状态（不能把任意工程错误当作可恢复），而且有该考核的合法断点；一次失败最多单次自动尝试。不能证明资源已释放时保持原生 fence，不开第二路。老 `after` 单纯序位和 artifact-required 行为保持不变。
- 独立审核方向1的候选训练入口时另发现：checkpoint receipt 一度写整数 stage 而真实 broker 使用 stage name；先链接再提交指针最后才 unlink 的窗口会留下双链接被 broker 拒收；真实 nested fit 崩溃的状态需要映射为明确 opt-in 的 broker 状态而非假定外层收到 -9。这些属于研究入口的独立门槛，原轮候选未放行。后续只按新、同一 SHA 的入口实证签署。第2/3也只按各自独立审核的授权范围，不由 broker PASS 代替。

### 未纳入这一最小修复的风险

正式设备/锁不空时，保持不启动。仍依赖发布者验证真实 SIGKILL/资源退出码穿过各训练的独立子服务、长期死锁或过旧兼容入口不重新进入新任务路径。现行服务如遇旧授权之外的 global/manual pause，不擅自清除。没有另设轮询器、预约器、并发资源门或新 GPU 硬时限。

## 正式切换回执（补记，未启动新研究）

**北京时间 20 日 23:15:32，正式 R5 和最终只读状态解释器实机独立复核通过。** 首次切换曾因历史 #245～247 有 `recovery_of` 但缺逻辑槽而发现原有只读 `q status` 崩溃；执行者立即回退，未改历史也未启动任务。随后独立适配 read-only `terminal_status.py`，仅使这些旧行的逻辑位置明确显示 `unknown`，不补写 lineage、顺序、依赖资格或安全凭证；真实 254 行副本的原字段及现有有效排序逐行相同，输入 SHA 前后一致，合成 null/非法值也不使读取崩溃。

- 实际 systemd PID **368962**、真实 proc argv 和 `q` 变更入口指向同一 R5，Fusion 解释器；本次只有一个 worker，显存 12/8151 MiB 且没有计算 PID，原 lock inode 2049:10491454 未被持有，无 release fence。
- 队列仍是 254 条，#175 的旧 B 明确停放，#254 保持 fresh + safe，人工 hold 保持，研究尚未接管。活体 `q status` 前后正式 state SHA 都为 `1b9507b65dcb09d82eee0c8ac017bb27159aa2b64355bfa440e825664badf422`。四个 R5 文件的 SHA 仍与上表完全相同。
- 最终只读 reader SHA `c0a46897dfe7f35073ede0f47f006d84d6a8e9c827e88cc21c996ccc02fff93d`；`q` SHA `f80c057c74761a3e702a3067565a791894b677f14e22c0fcedf460b56896f4d0`。
- 并行独立夹具也证明第二个同根 worker 被内核锁拒绝；真实 systemd restart 后人工 pause 保持，只有该隔离 state 明确执行 resume 才启动其无关 CPU 行。
- 深查 RPSB 老 unit：现仍 enabled，但在 19 日 11:55:28 北京时间成功退出，此时 inactive，无进程；旧脚本内确有 PSI 门，不经过本批批准，不能拿来做新任务的兼容恢复。
