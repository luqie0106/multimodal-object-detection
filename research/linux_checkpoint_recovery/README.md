# Linux systemd FIFO：只针对确认的 CUDA OOM 的一次恢复

本次只审查和移植工程，**未部署到天选的活动队列/任务**。Mac 本地测试无
PyTorch、无 CUDA、无真实 systemd unit，真实 POSIX 子进程/文件/锁和注入
Linux 回执分别列于 `test_cpu.py`。这不是续训授权或真实 GPU 恢复回执。

## 已找到的 Windows 实现和实证边界

- [R5-A 队列](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/r5a_windows_queue.ps1) + [R5-A 私有 Windows Job Object](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/r5a_windows_process.ps1)：分类真退出、保留 stdout/stderr 和有限重试、必须先验证所拥有的进程树为空。旧策略在健康检查通过后也允许访问冲突/驱动故障/系统提交量不足重开，本移植**不继承**。`train_bt.py` 的老 `last.pt` 是同目录原子替换并保留 FP32 EMA/optimizer，而不是本移植要求的全部 RNG/采样合约，也不能假设老 Ultralytics 恢复具有完整等价状态。
- [E03 原事实](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/E03_convergence_review_claude.md)：出现 `torch.AcceleratorError: CUDA error: out of memory`，以后从 epoch 89 续跑至 150。这证实实际 OOM 和断点接续，不证实当时全部 optimizer/RNG 无重置。
- [R28 管理器](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/r28_control.py) 和 [专项报告](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R28_implementation_report.md)：按真实子进程 `failure.json` 类型判别，绝不写半步模型，独立进程清理后才回收旧 last，并跨中断持久计账。真实 epoch2 CPU 审计验证了 1,370 个 FP32 AdamW moment 张量、scaler、Python/NumPy/Torch/CUDA RNG 和规范时钟。现存迁移来的 Windows 正式关闭 `managed-state/state.json` SHA `397e18e47995c6979e58e027b59d14a08ff2b4af62d90ce8ddf442bd50c61dbb`，b1/b2 OOM 都是零，**不能拿它证明正式自动 OOM 分支曾运行**。原 b2→b1、旧 pickle loader、放宽准入和状态迁移均不移植。现代维护者应只使用已授权、可信、自有 `weights_only`/严格原生解码；无法合法恢复的老状态不自动重开。

只从既有项目/Git 固定源和迁移来的紧凑回执取证；只读挂载未重新挂载、未唤醒 Windows、没有扫描个人文件或加载旧训练权重。

## 仅接未来某个独立 dispatcher，不重写 FIFO

现在的 FIFO 已经持有共享 `MMD_GPU_LOCK_FD`，通过 `pass_fds` 交给 GPU stage。
现有 stage dispatcher 已经校验 inode、独立 `systemd-run --user --wait`、负责
实际预算和资源证据。保持这个布局。新文件 `recovery.py` 只在**某个以后获得
批准且明示允许一次恢复**的 dispatcher 里调用；旧活任务、旧计划、global FIFO
和 Linux 管理器设置均不动。集成只需复用这几个接缝：

1. **控制面**：继续复用同一个已有 GPU FD，`inherited_lock(fd, existing_path)`
   校验同 inode＋非阻塞 `flock`，从不主动解锁或改用第二个锁。复用原 headroom、GPU
   UUID、预算、主机 PSI/swap/IO 保护条件。`linux_readback.py` 提供只读辅助：确认
   本次具体 unit/InvocationID/cgroup，核对 `ExecMainCode/Status`（记真子进程退出码，
   不把 `systemd-run` 包装器返回值当真实退出码），`KillMode=control-group` 和
   `OOMPolicy=kill`，零主控 PID，已观察的 `cgroup.events: populated 0` 或经确认为
   同 invocation 的已结束且已删除的 cgroup。不得单凭 `not-found` 或 `MainPID=0`
   声称清空；依赖的观察缺失即 STOP。卡通过只读 `nvidia-smi` 两次观测确认 UUID、
   原空闲阈值和 compute processes 列表，无 CUDA probe；同时执行现有预算/主机 guard。
2. **训练保存钩子**：批准入口只在真实完成的 optimizer/采样边界使用 `seal_checkpoint`。
   用原格式把完整模型、optimizer/scheduler、RNG、sampler、absolute cursor、AMP/EMA
   状态写到同目录临时文件，flush＋fsync，走同一个 inode 的可信 CPU 校验及 SHA；
   通过 no-replace 链接先发布数据再发布 seal，目录 fsync。`latest` 只接收最高
   已封存步；忽略未封存的孤儿，但发现最新 seal 损坏、比失败步还晚、配置或指纹不同时
   直接 STOP，不悄悄用较旧状态或从头开始。中途累积梯度不是恢复点；如果原入口只支持
   同一轮最后一个完整提交，就最多重做其后未封存的优化步。文件系统/进程故障保留旧状态。
3. **真实错误路径**：在 worker 异常边界只发布与 attempt/InvocationID 绑定的小回执，
   再原样抛出。只在确认为真实 `torch.cuda.OutOfMemoryError`，或历史具明确 CUDA OOM
   前缀的 `torch.AcceleratorError` 时，才可能重试。退出码 76、日志关键字、Python
   普通 `RuntimeError` 都不是授权；SIGKILL、host OOM、过时或异步 native/driver
   失败、超时、脏残留、卡不空闲等保留现场直接停止。真实完成要求退出 0 **并有**
   绑定真实 artifact 的原业务完成回执。应用异常不吞掉、也不修改其他任务。
4. **重复/预算/冷恢复**：`supervise` 先 fsync 每一份独立 attempt claim，再运行自己
   的 systemd 子任务；计费沿现有持久 CPU/GPU 锁/墙钟收据，累计包含两次运行和校验，
   预算回退/不知道计账状态则不恢复。已有 claim + 无最终编排结果不自动抢救，要求
   核对现场，避免断连/重启把一次限额清零。重试前还须单位清理、锁、主机/GPU 余量、
   原预算/停止请求均通过；唯一重试使用完全相同配置无 batch/allocator 变化。恢复代码
   把真实状态重新读到实际模型/optimizer/RNG 后，首步前调用 `seal_restored` 精确比对
   optimizer/scheduler/RNG/sampler 的证据摘要、绝对步与每组当前/下一学习率；没有
   真实钩子或其见证不一致不能用成功码放行。第二次失败即结案。

`budget()` 应复用调用者已批准的 cgroup/cumulative 计账及 service hard limits，不能
以本进程 `time.time` 和单进程 CPU 冒充整个单位，也不能把这些 gate 的耗时移出已有
预算。`inspect_native` 必须实际检查载荷及该任务状态口径（允许明确原生禁用的 EMA/
scaler，不接受缺失原有字段）。旧缓存只有推理权重、无法真实恢复 RNG/采样、不支持同
inode/硬链接/fsync，或独立 unit 消失前未记实退出，则本组件不允许自动继续。未知
`Counter`/硬件状态可由该任务原维护者单独核对，不提供自动重置或参数重试。无权限、无
集成、无同配方实际 OOM 正样本时，不宣传已验证 CUDA 恢复。

## 复现

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B research/linux_checkpoint_recovery/test_cpu.py
```

覆盖真实子进程 0 / 42 / SIGTERM；类型化 CUDA OOM、E03 型 cuda AcceleratorError、
系统 OOM / SIGKILL / native crash / driver fatal / 普通错误优先级；PID 与 cgroup
清理；健康门与只读卡查询的假对象；真实文件锁竞争；原子封存、部分文件、错误身份/
哈希与目录 fsync 失败；原 LR/optimizer/RNG/采样恢复见证；真实累计资源、一次恢复
限制、重复领取和停止。没有读取 H600/Test1000，无生产或训练操作。
