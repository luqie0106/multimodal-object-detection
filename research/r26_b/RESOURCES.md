# 服务资源回执｜R26-B S1/S2

UTC+8；正式执行源码 50d760d109daf115fe0c60fdeab3f55a79b0fb5b。用户级 systemd，串行，Restart=no。仅使用现有 prodenv（Python 3.10.20 / NumPy 1.26.4 / sklearn 1.7.2）。单逻辑 CPU 0，单数值线程，CPUQuota=100%，nice 19，idle IO，swap 0，CUDA_VISIBLE_DEVICES 为空，不取 GPU 锁。GPU 0。峰值按 systemd MemoryPeak，全服务 CPU 按 CPUUsageNSec，服务墙钟按 ExecMainExitTimestampMonotonic−ExecMainStartTimestampMonotonic，磁盘为完成后 du -sb（包括启动失败目录，按各自阶段计费）。

|阶段|累计核秒 / 360|累计服务秒 / 432|峰值字节 / 上限|新增字节 / 0.30 GiB|正式退出|
|---|---:|---:|---:|---:|---:|
|S1|9.295165|9.357949|348,684,288 / 3 GiB|7,443,526|0|
|S2|58.191132|58.222106|498,765,824 / 3.6 GiB|16,873,062|0|
|总|67.486297|67.580055|阶段不重叠|24,316,588|未挪用额度|

[systemd 终态和失败凭证](evidence/systemd.txt) · [单调时钟与结果摘要](evidence/clock.txt) · [S1 启动](evidence/s1/start.txt) / [退出](evidence/s1/resource.txt) / [time](evidence/s1/time.txt) · [S2 启动](evidence/s2/start.txt) / [退出](evidence/s2/resource.txt) / [time](evidence/s2/time.txt)。进程内记录早于 systemd 收尾，预算以上表为准。

- S1 初次服务 mmd-mmd 因相对脚本路径在 chdir 后失效，退出 127，.004871 核秒、.010604 服务秒。第二次 mmd-r26-b-s1-20261216-1038b 因用户级 cpuset 文件未下放，退出 1，.042733 核秒、.052389 服务秒。均未进入 Python 或读取实验数值；未发生身份失败或预算越界。二者均计入 S1。改为 chdir 前解析绝对路径，并显式 taskset 单核绑定，检查实际 Cpus_allowed_list。
- S1 正式 mmd-r26-b-s1-20261216-1039c，10:39:15 至 10:39:24；S2 正式 mmd-r26-b-s2-20261216-1040a，10:39:45 至 10:40:43。实际 CPU 核秒 9.247561、58.191132。服务启动及日志见原始凭证。每阶段仅成功执行一次 Python。S1 同一服务首个完整 AP 批预估剩余 94.52 秒；S2 首折后预估剩余 130.57 秒，均在各自上限内。
- 退出后仅传输结构化结果、日志和回执，未传输逐行账本或数据集。没有继续启动实验、旧信用交互反事实或生产任务。
