# 12/18 MTPD 和 RepPoints 最小工程恢复

均继承原任务预算、策略、训练/评估、已验证缓存，不抢占现有任务。保留原失败回执，不在原目录重跑、没有手动 GPU 启动。

**MTPD**：原 CE 首批反向后、优化器更新前触发原门（PSI 1.33 > 1.0，可用内存约10.21 GiB、reserved约2.96 GiB）。没有 checkpoint、成功 epoch、更新账本或正式 AP，不是科研失败。沿用原 6 GiB 可用内存与 PSI ≤1.0 门；每臂开训前加至多60秒无CUDA稳定检查，三次合格才进入原师生训练，原入口和热路径保护没有改动。MTPD 原 9.545 GPU秒/60.303 CPU核秒/63.343墙钟秒均从原60/70/85分钟总额扣除。训练/评分继续独立；原数据/教师/权重/代码从已封存路径读取。

**RepPoints**：旧 cgroup 路径含末尾换行，读不出实际 cpu.stat，未占GPU也未进入 attempt。只修复纯 cgroup v2 路径解析，复用原 CPU preflight 和官方权重；真实 transient systemd probe 验证了路径、MemoryMax=7GiB、无swap及实际cpu.stat，成功probe 37ms CPU、0 GPU。前置准备、老启动时长和本次探针记入累计 CPU/壁钟；GPU 原 20分钟硬限不变。

原 FIFO 控制锁内已追加并读回：#114 MTPD，#115 RepPoints，在已排队任务之后，#107 高分辨率继续跑。此回执只证明登记及 CPU 入口，不是实验结束回执。
