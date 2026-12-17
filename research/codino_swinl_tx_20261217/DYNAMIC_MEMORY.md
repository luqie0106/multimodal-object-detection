# Co-DINO 动态 cgroup 限额修订

仅 Co-DINO #100，用户指令 `Sentinel_b0c47c7f5acc8191be0701f7f5e43719`，替代 [初版隔离回执](ISOLATION.md) 中的 10GiB/无swap 条款。保持原 worker 锁、独立 systemd 任务/收尾、故障裁决、600 GPU 秒硬限和队列优先顺序。锁内只更新尚未启动的既有条目对应文件；实读 IR-Bag R 恢复正在执行，不抢占、不改别的条目。没有创建、改变或清理宿主 swap。

- 天选实际 `/swap.img` 4GiB + `/dev/zram0` 约7.20GiB，合计约11.20GiB。部署瞬间 MemAvailable 10.08GiB，SwapFree 10.14GiB。若当时启动，MemoryHigh 7.58GiB，MemoryMax 8.08GiB，MemorySwapMax 8.00GiB。**数值在实际启动重采，不是固定给满。**
- 初始 MemoryMax = min(12GiB, MemAvailable−2GiB)，不够5GiB则不尝试；MemoryHigh = min(8GiB, MemoryMax−512MiB)，MemorySwapMax = min(8GiB, max(0, SwapFree−2GiB))。swap 容许上限不代表必用，zram 的物理压力仍反映在系统 MemAvailable/PSI。
- 外层每10秒检余量和 memory PSI、每30秒才有一次放宽机会。仅当前 cgroup 距上限不到512MiB、宿主 MemAvailable≥3GiB、SwapFree≥2GiB 且 memory PSI full avg10≤0.20时，最多上调512MiB，绝不超过12GiB，也不在线扩大 swap。每次仅写这个 Co-DINO unit 的 runtime property，记录是否成功。不会在线硬砍活跃内存。若连续两次观察 MemAvailable<1.5GiB，或在 memory PSI full avg10>0.50 时 MemAvailable/SwapFree 任一低于2GiB，触发本任务安全终止；正常恢复后按原任务级失败策略接续。驱动不健康或 cgroup 未清空时原隔离策略不变。
- 同一耗时/显存准入守护；这不是 GPU 显存的扩大。算子吞吐、offload 成功与模型实测显存尚未产生。
- CPU复测全部8项 dispatcher mock、5种真实 systemd 异常/正常场景。另在独立 CPU 测试服务实际热修改 memory.high/max 16/32→24/48MiB，实读 swap 16MiB 保持不变，随后服务清空，无 GPU。两个测试unit不接管任何科研资源。
- 原队列规格不变（`cd7d683d78435c23c0ac6438347ecee2ecbc4baff35040d73836b3fee6c629ab`）。新清单 `860905631ddc8db9e9fd784c942d80440326087f77f029263df856c50dc8a212` 已逐项核对。实装回执及实际测试在本目录，完整失效场景见初版隔离回执。
