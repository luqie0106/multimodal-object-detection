# P-hard 夜间一次性原 FIFO 入口修订

负责人 23:23:56 JST 确认今日收工，授权 `Sentinel_d343d9fcfd84819186fa73147e004ff1`。在已确认的 [01a9216 启动守护错误](../P_HARD_UNIFIED_QUEUE_STOP.md) 上只修 FIFO 入口：全部**前序**终态，运行中仅自身，精确 FIFO ID、登记 PID 和冻结 launch spec；允许后继排队，已登记时必须按 P-hard → Dense A700 → RF Full。符合生产前序终态与新夜间窗口后，核 systemd 活跃任务、CUDA 进程和原 GPU 锁，真正 GPU 阶段仍使用同一个共享 `flock`。通过模拟队列测试后才登记；不动另外两条 HOLD，由总调度接续释放。任何再次工程异常即留档结束，不自动重试或阻塞后继。

[bdbee91 统一环境修订](../P_HARD_UNIFIED_AMENDMENT.md)和原科学合同、原训练码、单次 700 更新与正式评分全部不变。首轮两次失败、单图诊断与上次只启动 wrapper 的控制开销合并计费。预算登记前保守用 CPU **29.735 核秒**、墙 **33.087 秒**、GPU 0、盘 **1,044,480 B**、历时峰内存 1,423,937,536 B；原硬限 GPU6/CPU12/墙10/RAM7/reserved4/新盘1.5、零 swap 未重置。不读取 H600、Test1000，不动生产资产或 main。

