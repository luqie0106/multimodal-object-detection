# R26-B S4｜资源回执

天选北京时间 2026-12-16 10:58:44–10:58:49，独立用户级 systemd。服务 `mmd-r26-b-s4-20261216-1059a.service`，InvocationID `10cba89f810c42b199d14711b5384442`。单次执行，无失败或重试，退出 **0**。启动及阶段边界核对 CPU、内存、IO 压力，未触发竞争停机。仍用既有 prodenv，单逻辑 CPU 0、单数值线程、nice 19、idle IO、GPU 不可见、无 swap、不取 GPU 锁。

|项目|实际|硬上限|
|---|---:|---:|
|CPU 核秒|5.386503|216|
|服务墙钟秒（单调时钟）|5.400612|288|
|全服务峰值内存|279,453,696 B（0.260 GiB）|3 GiB|
|服务新增磁盘|4,236,499 B（0.00395 GiB）|0.18 GiB|
|GPU|0|0|

[启动配置](evidence/s4/start.txt) · [systemd](evidence/s4/systemd.txt) · [退出资源](evidence/s4/resource.txt) · [time -v](evidence/s4/time.txt) · [执行日志](evidence/s4/execution.log)。退出后只抄取小型聚合与回执，不同步逐行资料。

R26-B S1/S2/S3/S4 合计 91.535111 核秒、91.742901 服务秒，含 S1 两次提前启动失败；GPU 总消耗 0。各阶段不共用配额。
