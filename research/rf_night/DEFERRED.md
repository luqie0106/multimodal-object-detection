# RF2 接管后顺序变更｜A → IRX 单包 → 条件 Full

负责人变更次序后，原独立 A 服务不重启、不更改训练、评分、门槛或预算。唯一变更为外置 `src/OWNER` 的原子更换：[回执](evidence/serial-marker.txt)。A 原服务只有在真实 B700 评分结果落盘且原门全过、F 资源已满足后才读取它。旧授权串永不还原；新的串必定拒绝原服务直启 F。若旧服务因此以 OWNER 行 AssertionError 退出，A 的 B-score 已单独退出 0、AP/预算/最终 EMA 与候选分别核收；不把该断言算成训练或科研失败。其他异常没有例外。

使用天选原有用户级持久 FIFO `mmd-training-queue.service` / `runs/ops/training-queue/state.json`。**不修改、重启原 worker。** 两条经纪任务入同一事务，仅在冻结 IRX 源码/合规/工程均就绪后启用：

1. `irx-realpair-hs-deferred-20261216a`: 低开销等待 A 正式终端，未等待时不能读取实况；无训练或评分资源。核 A 正式 B700 评分、终点与累计预算。A 科学 STOP 不取消此独立生产。单独 IRX 服务 `mmd-irx-realpair-hs-20261216a.service` 同步执行并用自己的 GPU 锁、资源、固定配方和回执。
2. `rf2-full-after-irx-deferred-20261216a`: 只有原 A 所有门均为布尔真、IRX child 真退出 0、unit 无进程、唯一新包与 61.7% 锚定完全回放通过、锁已释放且 RF 资源均充足，才使用独立 `mmd-rf2-full-after-irx-20261216a.service` 从同一官方权重独立训练 Full。无任何 Full 导出、SAM 或生产权限。未通过任一条件不运行，不改变后续无依赖任务。FIFO done 只代表此决策已记录，不代表子作业成功。

保留 A 105 GPU 分／165 核分／130 分／9 GiB／reserved 3.5 GiB／盘 4 GiB 与 Full 282 GPU 分／420 核分／310 分／10 GiB／reserved 4.8 GiB／盘 6 GiB。A+Full 仍 ≤387 GPU 分／585 核分／440 分正式服务时间；IRX 单独计费。等待 FIFO 不持卡、不占显存，与 formal A/F 分开记入控制回执，不借用训练预算开展其他工作。新的 440 分限制是 A/F 正式服务时间合计，不把另获准且在中间的 IRX 32 分重新占用 RF 配额。两个 wrapper 结果、独立服务真实退出码和终端包 SHA 各自持久化。失败不自动重试。

已用合成记录验证 A 每个单门失败、IRX 非零退出、进程尚活、锚点不符、图数错误、包路径错误、缺失结果均不能误放行。未额外运行模型、未读取 H600/Test1000，main 不动。
