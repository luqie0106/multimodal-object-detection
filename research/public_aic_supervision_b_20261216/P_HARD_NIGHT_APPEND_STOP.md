# P-hard 夜间最后一次尝试｜入队前工程停止（未运行）

**本次没有登记原 FIFO、没有独立服务、没有正式准入、没有 GPU 训练或 AP。** 按负责人“再次工程停止则保留现场，不继续恢复”停止；不再改、重试或排队。Dense A700→RF Full 可由总调度按已批准顺序独立执行，本次未改它们的 HOLD，也不占 FIFO。

1. 最后一次守护实现 [`fe04cfb`](https://github.com/luqie0106/multimodal-object-detection/tree/fe04cfbc256de2b1546ef644213c0dbbbe3b2147/research/public_aic_supervision_b_20261216/execute) 已在天选部署。用于真实队列的前序终态、自身 PID/身份、非自身运行、后继排队、锁忙拒绝等五个模拟测试 **5/5** 通过（天选 0.001 秒；[测试原文](evidence/p-hard-20261216a-night-guard/guard-tests.txt)）。train/export/seam/score 无改动。
2. 实际登记尚未写入任何状态：`queue_ph.py` 的 append 检查拒绝 `long trains must be registered after this task`。我在新守护中错误要求两个长训 ID 完全不出现在原队列，没有区分旧 ID 的**保留占位**与可执行任务。拒绝发生在持原 FIFO 状态锁、但尚未写 `release.json`、`queue.json` 或插入任何 row 的位置；天选目录只有 source 和测试日志。追加命令退出 1，不是训练或子服务退出码。
3. 实际复核两个 ID 都是 `cancelled`、`authorized=false`、`runnable=false`、`actual_status=held`、`pid/start=空` 的惰性占位；两份真实记录仍在 HOLD，分别与各自原记录 SHA256 精确匹配（[状态与错误证据](evidence/p-hard-20261216a-night-guard/append-stop.json)）。两条长训没有先占 GPU；这是本次模拟未覆盖真实 hold 占位造成的工程错误，不是用户排程或科学门的问题。不把这个问题当成新的起跑机会。
4. 天选 staged manifest SHA256 `f9d5fcacb60a65b245257360dae8e80c9fc2875e99bb244c46c431e9892517fa`，guard-tests SHA256 `85268995bc08543a683f1318e1fcf0140badf92f1790c16de02e4c370b7e55f8`。此次没有独立 cgroup，除 0.001 秒测试读数外，部署/追加控制 CPU 与服务墙钟未独立计量，不能报成实测零；新暂存实际占盘 151,552 B，GPU 0，未初始化 CUDA 或创建比赛文件。此前记账 CPU 29.735 核秒、墙 33.087 秒（含前一轮启动控制的保守 0.06 秒）、GPU 0、盘 1,044,480 B；加本次暂存后保守盘计 1,196,032 B。没有重置原资源上限。

[统一评分合同](P_HARD_UNIFIED_AMENDMENT.md)没有被这次运行检验。此前所有回执保留；不读取 H600/Test1000，不改 main 或生产资产。
