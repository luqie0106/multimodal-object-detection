# 2026-12-19 PBJ-COND 真主机准入

- 使用原批准 CPU 180 核秒、墙钟最多 300 秒、RAM 2 GiB、新增盘至多 0.05 GiB、零 GPU 与 swap。天选受保护独立窗口最迟 UTC 05:14:02，同时要满足原控制器。固定技术部署 manifest SHA256：7d61f4e3d510a5d4984bbad30cdb0037e82f41d223d63bf6dde2fa0527097115。
- 实际调用原 CPU 守卫预留独立物理 CPU6 / 2048 MiB / 0 swap。真实失败是 AssertionError: Current pressure is already elevated（原控制器要求 memory some avg10 <1、IO full avg10 <1、CPU some avg10 <4）。随后单次主机实读 CPU some avg10=23.67%，内存与 I/O avg10=0.00%。这是拒绝后的读数，不伪称是判断瞬间。
- systemd 实际状态 LoadState=not-found、ActiveState=inactive、MainPID=0。未创建正式单元、未留下实验输出或拟合结果，未读419 MB 真特征、未计算正式首批、无 GPU 任务。没有修改原守卫、没有冲闸、没有二次请求。不视为科学 STOP。
- 此次没有改变任何已批准的 CPU 方法或旧报告。归还窗口给原优先工作；若仍有需要，继续由真实资源守卫核准安全窗口，不存在自动重试。
