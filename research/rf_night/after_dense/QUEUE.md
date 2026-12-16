# RF Full：Dense 已真实开训后的独立后继

负责人最新 `Sentinel_22e1872d99f88191bbe24a04eab93374`：此前取消的是那一次 RF，不撤原投资；Dense 真实通过 G0 后，保持 Dense 不动，恢复 RF 夜训排队。

[原 FIFO CLI 的实际追加回读](evidence/QUEUE.json)：`ecdet-dense-a700-20261216a-mosaiclog` 仍运行，原 unit PID523880 / InvocationID 9f2c… 不变；`rf2-full-exploratory-20261216c-after-dense` 在后 queued，尚无进程或 GPU 占用。本次没有修改 Dense 或写新恢复 checkpoint。天选独立队列和服务可在 Mac 合盖后运转。

- 源码冻结 10ee52c；实机 spec SHA256 `d52f74ab2511268b29c692263f16a778dce318ff137cc0e6f02d1cc08df697c7`，沿用已经实测接管的 RF core 与原 `train.py F`。开始要求该 Dense 真完成、同 InvocationID 的实际退出 0、评分回执存在、原 PID 已退，区分工程停和正常科学 STOP；设备共享锁真实空闲后才启。两项旧 RF 取消原据保留，不读取任何已停 RF 的权重，从同一官方权重、seed1、第0步重开；没有新增训练臂或独立工程试跑。
- 单次硬顶不变：GPU 282 分钟／CPU 420 核分／墙钟 310 分钟、RAM10 GiB/reserved4.8 GiB/盘6 GiB、无 swap。既有 A 加两次取消 RF 再加新 F 硬顶为 **383.273 GPU 分钟、568.391 核分钟、413.734 服务分钟**，均低于历史 387/585/440；两次取消 RF + Dense 全165分钟留额 + 新 RF 硬顶为 **464.006 GPU 分钟**，不超 8 小时。晚间上限不是已用预算。
- 北京时间估计 Dense 约 **01:12** 训练结束，导出/评分/终态约 **01:18–01:25**；RF 参考同配方的实测外推约4小时02分，若 Dense 终态按预计且 RF 后续无阻断，约 **05:20–05:30** 完成（含最终核验余量）。只等实际终态，不擅自重开、不用 H600/Test1000、不评分或生产；A700 原科研 STOP 不变。
