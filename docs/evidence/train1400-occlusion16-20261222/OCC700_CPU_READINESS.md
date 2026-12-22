# OCC700 native CPU 工程复验：资源读回
状态：真更新 **0/2**；静态入口独审已通过，仅等待实际宿主余量。不是验证结果，不启动任何原队列或 GPU，不调整现有任务。

- 旧实际 H2-X CPU 证据 `cpu-real-train1400.json` SHA `156b03bea2ffe671e1c3b39ff29c24848f9cdcdcdf20cd9372a87feb61c3c9cd`：同上游版本 `decdc730`、真实 Train1400、1024、CPU FP32、有效 batch2 但 **microbatch1×2**、非 E10 fully-loaded resume；1 次更新/543 Adam slots，峰值 RSS 4,886,417,408 B（4.55 GiB），更新 50.77 s。这证明真实 FP32 算子有先例，不为本次 simultaneous b2 的前反传或内存峰值背书。测试也不替代两次真更新。
- 原普通 #267 真实同架更新是 simultaneous b2、GPU BF16 forward + FP32 criterion，CUDA 峰值分配约 5.01GB、reserved 5.83GB。CPU FP32 激活和 allocator 不等于 GPU BF16，故不能借作安全预算。仅凭参数量已知同完整权重、EMA、Adam 两阶状态静态约 0.8GiB，训练另有梯度及 forward/backward 活跃图；原 micro1 逐次反传不会同时保留两个样本的全部前向激活。
- 天选数次实读：TX 20:06–20:08 BJT 核6评分进程 2.0–2.37GiB RSS，系统 MemAvailable 约 7.2GiB；首 scorer 退出后瞬间 9186MiB，很快核6下一评分实际启动，20:09:34 已降至8722MiB 且该 scorer 1.16GiB RSS。核2/10 物理核无研究活跃进程并不等于 RAM 隔离。独立 scratch SSD 剩约98GiB，不是硬盘阻塞。OS 已用 swap 为存量，不等同持续争用。由于无 exact CPU b2 峰值和长训资源排期，未发起真实工程试验。没有固定 RAM 数字作长期闸门，也不会将 batch1/小分辨率作为本合同验收。
- 准备代码 `occ700_engineer.py` 仅在当前物理核/资源独立核实、正式核6评分释放或有可靠资源证据后允许工程执行。一进程隔离真实 7001 → fsync 不可变 scratch → 第二进程严格验全状态 → 第三进程恢复已验 7001 后真 7002 → 第四进程验；只官方 Train、正负监督不改，完全无 H600/Test。两个真实步骤不计正式训练，scratch 标记为不可用 GPU 种子，独立读回只测试隔离桥里的拒收规则，未测试不存在的正式 GPU wrapper。本机未创建队列项或新的调度服务。
