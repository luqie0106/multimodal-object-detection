# RF-PHASE P0｜天选部署与原 FIFO 核验

2026-12-16 15:54:39（北京时间），按负责人批准的 [P0 冻结版 2499c4c](https://github.com/luqie0106/multimodal-object-detection/blob/2499c4cd98b78800b05a6ab61414ee1ab71a53dc/research/rf_phase/PROTOCOL.md)加入既有持久队列，ID `rf-phase-p0-20261216a`。天选调度回执 `~/projects/mmd/runs/ops/training-queue/rf2-irx-serial-20261216a/p0-queue-receipt.json`，`stage=0 / queued`，位置 `after-production-before-pending-Full`。A700 原服务未中断；在两代 IRX 后、未认领的条件 RF Full 前，HSE 的负责人另批并行路径与其历史回执保留。P0 的科研结果不是 Full 原投资门的新增依赖。

[执行固定提交 f9c91003](https://github.com/luqie0106/multimodal-object-detection/tree/f9c91003ae4c12e7b38cea7d9a2d1cc7e722fd41/research/rf_phase/execute)。天选 `~/projects/mmd/runs/research/rf-phase-p0-20261216a/src/` 五文件 SHA 已校验，包括原版冻结协议；`run.py` SHA256 `b8c6079c6636572c3d11a28d6d0c49d5e1944525a07b67a2ed91326c14058d59`，`SHA256SUMS` SHA256 `d1cf4d02409abbb31b1cb6d795ed0b2c2a9b6db43fbf0d41b8554414f262f056`。使用 `mmd-rf-phase-p0-20261216a.service` 独立 cgroup：GPU 持锁≤180s、CPU≤1080 核秒、服务≤1320s、内存 6GiB、reserved≤3.5GiB、盘≤697932185 bytes、零 swap；GPU 两主机线程、两个 loader，评分单核单线程。只在实际前向阶段持旧共享锁，统一服务日志与 `complete.json` 用于核收。

**这里只核验部署和入队。** 核验时无 `attempt.marker`，未做三视图导出、未运行正式 AP、没有科研裁决。P0 完成前不动后续训练及生产，不读 H600/Test1000，不更改 main。
