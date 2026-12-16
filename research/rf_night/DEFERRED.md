# RF2 接管后顺序变更｜A → IRX 单包 → 条件 Full

负责人变更次序后，原独立 A 服务不重启、不更改训练、评分、门槛或预算。唯一变更为外置 `src/OWNER` 的原子更换：[回执](evidence/serial-marker.txt)。A 原服务只有在真实 B700 评分结果落盘且原门全过、F 资源已满足后才读取它。旧授权串永不还原；新的串必定拒绝原服务直启 F。若旧服务因此以 OWNER 行 AssertionError 退出，A 的 B-score 已单独退出 0、AP/预算/最终 EMA 与候选分别核收；不把该断言算成训练或科研失败。其他异常没有例外。

使用天选原有用户级持久 FIFO `mmd-training-queue.service` / `runs/ops/training-queue/state.json`。**不修改、重启原 worker。** 两条经纪任务入同一事务，仅在冻结 IRX 源码/合规/工程均就绪后启用：

1. `irx-realpair-hs-deferred-20261216a`: 低开销等待 A 正式终端，未等待时不能读取实况；无训练或评分资源。核 A 正式 B700 评分、终点与累计预算。A 科学 STOP 不取消此独立生产。单独 IRX 服务 `mmd-irx-realpair-hs-20261216a.service` 同步执行并用自己的 GPU 锁、资源、固定配方和回执。
2. `rf2-full-after-irx-deferred-20261216a`: 只有原 A 所有门均为布尔真、IRX child 真退出 0、unit 无进程、唯一新包与 61.7% 锚定完全回放通过、锁已释放且 RF 资源均充足，才使用独立 `mmd-rf2-full-after-irx-20261216a.service` 从同一官方权重独立训练 Full。无任何 Full 导出、SAM 或生产权限。未通过任一条件不运行，不改变后续无依赖任务。FIFO done 只代表此决策已记录，不代表子作业成功。

保留 A 105 GPU 分／165 核分／130 分／9 GiB／reserved 3.5 GiB／盘 4 GiB 与 Full 282 GPU 分／420 核分／310 分／10 GiB／reserved 4.8 GiB／盘 6 GiB。A+Full 仍 ≤387 GPU 分／585 核分／440 分正式服务时间；IRX 单独计费。等待 FIFO 不持卡、不占显存，与 formal A/F 分开记入控制回执，不借用训练预算开展其他工作。新的 440 分限制是 A/F 正式服务时间合计，不把另获准且在中间的 IRX 32 分重新占用 RF 配额。两个 wrapper 结果、独立服务真实退出码和终端包 SHA 各自持久化。失败不自动重试。

已用合成记录验证 A 每个单门失败、IRX 非零退出、进程尚活、锚点不符、图数错误、包路径错误、缺失结果均不能误放行。未额外运行模型、未读取 H600/Test1000，main 不动。

## 已按原 FIFO 接管与动态优先级

[现场回执](evidence/fifo-takeover.txt)。北京时间 15:36:00 确认 IRX **等待包装器**是现有常驻队列的 running 项，实际 IRX 生产服务尚未运行；Full 排队未开，A e6 没有停过。队列任务状态见 `runs/ops/training-queue/state.json`；独立结果见 `runs/ops/training-queue/rf2-irx-serial-20261216a/{A-sealed,irx.gate,irx.child,full.gate,full.child}.json`（分别按阶段出现，不存在不代表成功）。

需将已排队的短任务移到另一尚未开始的长任务之前时，天选执行：

```bash
cd ~/projects/mmd
python3 runs/ops/training-queue/rf2-irx-serial-20261216a/promote_pending.py <候选任务ID> <其应排在之前的任务ID>
```

只在原 FIFO 有唯一已认领 running 项时允许；在同一个 `control.lock` 事务内要求移动目标和跨越项都是已授权、未恢复、未运行的 stage 0 queued 项。保护 IRX/Full 及声明了依赖的记录，不跨、不拆、不改授权预算，不动正在执行的任务。旧 worker 的空闲选中/认领间隙不能安全重排，因此无 running 时命令拒绝，不尝试暂停或重启。通过一组可提权和六组必须拒绝的合成队列测试，未复用真实作业做测试。

### 追加 HSE（仅本地制包）

[15:48:48 实际入队回执](evidence/hse-fifo-takeover.txt)。负责人对尚未核实的提交额度只豁免**离线生成、不提交**，未登记为已经查到额度。源码、冻结清单、课程规则及榜单保留历史最优的证据已核对。HSE 在 IRX 包装器已认领、Full 尚未开始时，用原 `control.lock` 原子插入二者之间；没移动其它任务。不要求 IRX 成功才准 HSE，但 IRX/A 必须终端、锁与实际资源已释放。HSE 的本地工程失败写独立回执，不自动取消原本可过门的 Full。HSE 本身仍零 GPU、120 核秒、240 秒墙钟、2 GiB/no swap、0.30 GiB 新盘、单核单线程。服务名 `mmd-hse-original-anchor-20261216a.service`；独立结果 `runs/production/hse-original-anchor-20261216a/` 与 FIFO `hse.gate.json`。截至回执未开始制包。

### 后续修订：仅 HSE 可用隔离 CPU 独立执行

[15:51:54 回执](evidence/hse-parallel-detach.txt)覆盖上一段 HSE 排队状态。新的负责人授权允许 A 运行时只并行执行 HSE CPU 单包。真实检查 A 的物理核心及 SMT、近期训练速率、主存、IO、磁盘后，用同一 `control.lock` 原子保留并注销了尚未被认领的 HSE 队列项，避免重复制包。HSE 单次独立服务绑定逻辑 CPU6（SMT 同胞 14 同样与 A 2–5/10–13 隔离），不拿 GPU 锁，不碰 A。FIFO 的 IRX→条件 Full 主线与依赖不动。额度仍未核实，只允许离线，无平台提交。接管与实际出包请分别查独立 HSE unit 和终端回执。

独立 HSE 流程已经终止：agree_manifest SHA mismatch，实际退出 1，约 0.04634 核秒，未开始回放/未产出提交包。保留注销行，不恢复或重跑。不属于 A、IRX 或 Full 的共享资源失败；原依赖继续。

### RF-PHASE P0 单次入队

[15:54:39 实际队列回执](evidence/p0-fifo-takeover.txt)。经核验五个部署文件与冻结 SHA，将 P0 一次事务插在生产处理之后、尚未被认领的 Full 之前。旧 HSE 注销行只作历史，P0 仍确认前序任务及其当前资源已释放；P0 独立学术 STOP 不改变 Full 的旧 A/IRX 门。P0 不在此处启动，独立 unit 将使用 6 GiB/无 swap/22 分钟墙钟；累积 CPU 18 核分，GPU 锁 3 分，reserved 3.5 GiB 与新盘 0.65 GiB 为原授权硬限。无 H600/Test1000、新训练或生产权限。

### 16:23 只暂停两个尚未开始的长训

[持久回执](evidence/long-trains-held.txt)。原队列没有可跳过的任务级 hold。通过旧 `control.lock` 将 Full 和 ECDet dense A700 的原待执行对象完整留存于同一 `state.json` 的 `task_holds`，并保存原序位及邻居、逐项 SHA。原 worker 不重启、不改代码、不全局暂停；正在等待的 IRX 和后续 P0 可以正常越过该暂存区。没有改 A 或独立 AP A。待负责人明确说「今日收工」才还原指定作业；不改 RF Full 的 A/IRX 门，A 未过则 Full 原样跳过。

为防旧 add 在暂存期间按同 ID/目录重复提交，保留了无命令、无执行授权、worker 会跳过的占位。旧工具显示占位行 cancelled，真实任务并未撤销，状态见 `task_holds`。16:25 的实际原工具 round-trip 后两条哈希不变，另保存独立回滚记录 `long-training-original-rows.json`。
