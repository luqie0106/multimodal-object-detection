# P-hard 统一环境恢复｜FIFO 启动守护工程阻断，未启动子服务

**没有训练，也没有新的科研裁决。** 原 FIFO 的 `p-hard-20261216a-unified-resume` 在 FamilyCap、C4-AGE 之后短暂进入 running 并收妥阻断回执。实际 wrapper 结果 `BLOCKED_OR_ENGINEERING_STOP`，`AssertionError()`，0 次重试；未创建独立 systemd 子服务，无 unit invocation 或子服务退出码，无 `complete.json`。FIFO 记录 exit 0 只是收妥 wrapper 回执；systemd 的 inactive / 默认 Result=success 也不是子服务成功。没有新 C/F₀ 历史或统一准入、没有新增 GPU 持锁、没有更新和 AP。

## 已定位的启动问题

冻结 [FIFO 守护](https://github.com/luqie0106/multimodal-object-detection/blob/d72fecb327381e2ef2b42b3feafc2be9513314ed/research/public_aic_supervision_b_20261216/execute/queue_ph.py#L58-L78) 在 `self_running=True` 时，误将**所有其他任务**要求为终态。该条件也检查 P-hard **后面**已批准、仅排队的 HIF-Depth，和原串行队列依赖语义冲突。此次只捕获裸 AssertionError，未保留行号 traceback；以下来源为冻结代码与原队列事件回执的重建，不把它当产品占卡冲突。

| 北京时间 | 观察事件 |
|---|---|
| 21:58:57.945 | HIF-Depth 追加，位于 P-hard 后 |
| 21:59:55.950 | C4-AGE 原 FIFO 真终态 |
| 21:59:55.963 | P-hard FIFO wrapper 开始 |
| 21:59:55.987 → 21:59:56.020 | P-hard wrapper 在启动前守护报错 |
| 21:59:56.053 | HIF-Depth 开始，晚于 P-hard wrapper 收尾 |

后继 HIF 在 P-hard 调用时仅为 queued，尚未获取执行资源；不能因存在它而判前序任务不安全。FamilyCap、C4-AGE 的顺序保持原状，Dense/RF 两个夜训 HOLD 不改。若未来重新授权，最小工程修正只需把“全部其他任务已终态”收窄为“P-hard **之前**任务已终态，禁止其他正在运行任务/GPU 进程”，并保留生产优先及明确的夜训授权优先规则；不修改本次封存，未准备或运行该修正。

[真实 wrapper 阻断回执](evidence/p-hard-20261216a-unified-resume/service.json) SHA256 `f2a71578e65640589f32c6446840042ed7bbe7d285e3855047653e1074759929`；[FIFO 接收回执](evidence/p-hard-20261216a-unified-resume/fifo/p_hard.result.json) SHA256 `b2edad186a0cf101a199ed24408ae223fc254efb4bf9f8241cd7becab0943163`；[只读队列时间线](evidence/p-hard-20261216a-unified-resume/fifo-timeline-readonly.json)。

## 资源和裁决

原累计计费（两次工程停止和单图诊断）保留为 CPU 29.675 核秒、墙钟 33.027 秒、GPU 0。此次只增加约 **0.033 秒 wrapper**，从原 FIFO 发起到收妥约 **0.056 秒子进程墙时**；未起独立 cgroup，CPU 控制开销没有办法单独计量，不报成实测零。未改变 B700 科研门、坐标容差、历史记录或 main，不访问 H600 或 Test1000，无再次启动。
