# RF Full 探索性训练：持久接管和前 160 微批准入

**截至本回执，训练正在运行，非终态。** Beijing (UTC+8) 2026-12-16 22:28:57，天选 `mmd-rf2-full-exploratory-20261216a.service` 已独立接管，PID 521340、InvocationID `f2eb570472ad4f8bb9b2d4f2debf0bd7`。原 FIFO 根确认前序 Dense 安全终结后追加，未改 A700 正式 STOP。Mac/SSH 退出不影响远端服务。原签到与新训练的授权用途隔离，无生产。

- [实机 unit 限额](evidence/unit-start.txt)：MemoryMax 10 GiB、swap 0、CPU400%/affinity2–5，运行 5:09:40 加最多 20 秒收尾；[互斥/硬限和准入身份](evidence/preflight.json)记 GPU 282 min、累计 CPU 420 核分钟、服务 310 min、CUDA reserved 4.8 GiB、新盘 6 GiB。
- [真实配方和初始化](evidence/F-effective_config.json)：冻结官方权重 MD5、509 个源权重张量、91 类头映射为 13、Train2000 清单 SHA、seed1 全新初始；原 [6250 边界时间表](evidence/F-schedule.json)保持 100 epoch 调度而截停真实 50。禁验证、末端挑选和自动导出。
- [160 微批首轮门](evidence/F-admission.json)实际 20 累积边界、15 个成功 optimizer/EMA 步，有限 loss 1.474659，参数及 EMA 有变化，peak reserved 2504 MiB。训练外推 **14542.98 秒**低于可用 **16911 秒**；[CPU 门](evidence/F-core_admission.json) **21061.63 核秒**低于 **25200 核秒**。首段估计完成 12/17 02:31 左右，后续必须继续满足原逐 epoch 剩余预算和所有实时安全约束。

没有触碰 H600 评价、Test1000 或生产资产，也不重复 Dense。
