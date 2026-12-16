# Dense A700 一次只修准入的独立续跑

原科学合同、主路、优化器、数据、初始化、EMA、评估和门槛沿 f2b5277。仅修 GPU 准入次序，不重新开课题。前次工程停止/资源/日志保留在 [7b36c23](https://github.com/luqie0106/multimodal-object-detection/blob/7b36c232de7fe17bae2ec897905c7707277a3e31/research/ap_preservation/overnight/DENSE_A700_TERMINAL.md)。旧 PID 520999 随独立服务终止已消失，按原异常报告、systemd 回执和固定源码可复核：唯一进程为同 Python 路径、84 MiB，当时没有其他 GPU compute-app；旧日志未留存子进程 cgroup 快照，服务 InvocationID 的已存 journal 没有对应 PID 记录，不事后伪造树。

## 准入

原锁 FD → 原 NVML 完整快照 → 原 idle guard → GPU 内存限制。平常在前向前不产生额外 CUDA context。若快照确实有本进程的小 context，仅在精确当前 PID、实际 executable、进程 starttime、同预期独立 unit + InvocationID + ControlGroup、其 MainPID 的真实祖先链，以及本 PID 的原锁写 flock fdinfo 均可证明时将该一行从外部 compute-app 列表剔除。全量 512 MiB 启动门不变，训练显存 reserved 6.6 GiB 不变。不信任同 UID、泛 cgroup、PID 号或相同可执行名。此模型的 data loader 子进程不应使用 CUDA，即使同 cgroup/有父子关系也拒绝。原锁冲突、外部 compute app、无法核验、超过原总占用均直接停。

合成测试复用固定 native guard 函数，不加载 torch、不访问真实 GPU 或互斥；Linux 上校验自己临时文件的实际 FLOCK fdinfo。通过才入原 FIFO；独立目录/服务且仅一份可认领记录，排在已批准、真实在跑的 RF Full 之后。没有新增 GPU 探针；排队不是实机 20 步已过。任何再次实机故障保留现场，不自动重试或修改协议。

## 累计资源

初次 cgroup CPU 1.565923 核秒、真实服务 1.911882 秒（原 GPU 锁占用保守按整个子服务上界记账）、FIFO 领用至结束 4.066285 秒、落盘 208,896 B。另预扣诊断/控制 CPU 20 秒、墙钟 65 秒、存储 1 MiB、额外 GPU 锁清理余量。恢复训练锁上限 9593 秒、导出仍 300 秒；服务最高 12210 秒 + 原 5 秒停止门，原 cgroup 磁盘/CPU 守卫同步扣减。累计不突破 GPU 160+5 分钟、CPU 300 核分钟、墙 205 分钟、主存 10 GiB、reserved 6.6 GiB、盘 8 GiB，无 swap。原 GPU 锁保留；不影响 RF 运行。不读 H600 或 Test1000，不生产，不改 main。
