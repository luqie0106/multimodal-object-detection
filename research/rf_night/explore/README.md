# RF Full：负责人独立探索性例外，冻结执行

授权 `Sentinel_d343d9fcfd84819186fa73147e004ff1`，原 FIFO 顺序 **P-hard → Dense A700 → RF Full**。只在 Dense 真终态并且设备安全释放后启动；前序科研 STOP 或已安全终结的工程失败不是晋级条件。前序无终态、仍存进程、GPU/内存/磁盘/源身份异常则不启动。目录 `runs/research/rf2-full-exploratory-20261216a` 独立于旧 Full。

- RF A700 的 [正式 STOP](../RESULT.md) 不变。旧 `rf2-full-after-irx-deferred-20261216a` 是科学自动晋级用的 HOLD，旧包装双重要求 A=PASS，另指向第一次失败的 IRX 关账，故不释放旧训练门。由根按负责人授权将完整旧对象原样留档，新探索性对象进入原 FIFO，无第二队列。
- 固定 b6c98b0 协议、af2e77b 训练源码与有效原 Full 配方。原 `train.py`、`assets.py`、`original_f.json` 都原字节复用。调用仅为 `train.py F`（不走 `B` 导出，也不调用 A／WBF）。官方 RF-Medium MD5、冻结 Train2000 训练清单 SHA、原 runtime.py、rfdetr 版本等原约束保持。seed1 全新初始化，1024、batch2、累积8、FP16、50 个真实 epoch / 6250 累积边界、保留原 100 epoch 调度时钟、EMA 只随成功步、原 160 微批准入与逐轮外推。禁止续训/改损失/改增强/改门。固定最终 EMA endpoint，核验权重哈希后不推理、不评估、不生产。
- 验证真实 A 恢复裁决及原成功权重/候选身份，计入恢复核时；验证 IRX 进口修复后的实际服务与锚点/归档身份（只查回执及 ZIP 路径和长度，绝不读取内容），不借用旧失败状态，不使用任何榜单作为训练输入。
- 每段硬限 GPU 282 min、CPU 420 核分、墙钟 310 min、RAM 10 GiB、CUDA reserved 4.8 GiB、增盘 6 GiB、swap 0。A 既有实际资源加 F 完整上限仍须分别满足 387 GPU min／585 CPU 核分／440 服务 min。Dense+RF 既有 205+310 分钟上限不增。仍使用共享 GPU 锁、两个 loader worker 与最多两个计算线程、四核 cgroup/affinity、持久日志、超时单次安全停止。新 launcher 在原训练函数前只执行显存硬限设置，原训练源码和检查未修改。
- 队列入口为本运行目录下的 `src/full_explore.py`；`READY.json` 记录 `approval, A_verdict=STOP, production=false, source, entry_sha256`，`spec` 只读打印规范，不写队列。与 Dense 外层安全终态桥接；所有阶段由原 FIFO 按单次请求调用，必须验证自己是当前 running 行。工作目录为天选原项目根。无 H600 评价或访问、无 Test1000、没有开训后自动导出或提交，不改 main。
