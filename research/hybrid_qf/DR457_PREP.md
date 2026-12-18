# DR457 真 query 补导｜CPU 已准备，GPU 未获批准

**申请**最多 GPU **6 分钟**，CPU **6 核分钟**，墙 **10 分钟**，6 GiB RAM、4 GiB CUDA reserved、swap 0，新增盘≤250 MiB。本提交不启动 GPU，不挂队列，不抢占当前任务，不训练、不生成提交包，不读取 Test1000 或 H600。

CPU 准备在 TX 实测成功：从原 B700 清单减掉 D/R 都已存在且全等的 NRF B243 图键（mmap 元数据，没物化大张量），结果 **457 图 / 127 场景**，与已有 B243 场景互斥。身份 SHA256 `1a34221b9a6d46f6be8a3d21a36deecb10f3cd5a6223324b092917907b3d3727`，CPU 0.144 秒、墙 0.153 秒（程序内、不含解释器/torch import）。按现有 B243 文件比例约 D 81,409,895 B/R 81,172,662 B，总约 162.6 MB。GPU 文件不存在，CPU prep 不是 CUDA 准入。

## 实际产物与身份

- 复用 NRF 已实测导出的固定 A700 EMA：D_A DEIMv2-X `00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6`，R_A RF-M `debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0`；相同真实源 `extract.py @ fb1784bc…`、原图宽高/类协议；D 原精度，R 原生 FP16。冻结权重不重新训练。
- 分族成对导出：同一次 forward 拦真实末层 256 维 query，用 **原生 Top300 的 query×class、分数、框**与同一个 postprocess 精确核验。返回顺序与 forward 中选择一致，实际保留几何只用已验证的原归一化/裁边；不凭模糊 bbox 给旧缓存拼 feature。完整 D/R 各输出 `features-DB457.pt` / `features-RB457.pt`，格式和旧 `features-{D,R}B.pt` 相同；行身份是同一次 forward 中的，旧 R20 raw 另保留且不强认逐行相等。合并读取时只能按官方 stem 分区，不能按行号直接横拼。
- 这补全 **D、R** 在 B700 的原生 Top300。**真 E 仍只覆盖新增457上的 NMS70→Top100；** 三族共同合同按各自 Top100 先验证，不能说恢复了原 900 原生候选的每个 query。若要原样重做 900 行，另有 E raw 未覆盖（见资产审计），当前不请求其 GPU。

## 资源与执行边界

此前同型号 NRF B243 D 69.06s/R 25.07s，按 457 线性外推约 177s；加 20% 余量、读取加载、真实验包，估计 4–6 min。**6 min 实际硬计时从拿到同一把 GPU 锁开始**：包含两族权重加载、两族首 32 图、实际原生框/分数/类别/query_id 的逐行检查、结果落盘、失败和退出。首 32 图和合格已处理帧直接纳入正式产物，不重复推理；D 探针按实测外推把 R 预留 80s，R 按共享剩余预算外推，任一不够即停。截止统一，任何加载、推理、落盘或失败不重置预算；完整 D 文件保留，不重复导出。B700 WBF baseline 回放/学习/评分**不在此 GPU 导出任务内**，无这部分授权；随后若提出融合验证，另报 CPU（只读候选重放约 2–4 CPU 核分钟预估）。

`dr457.py prepare <prep.json>` 已完成。另获授权后才可封存真实 owner 消息 ID、原始 source SHA、共同 clock 和共享锁；由原有独立 user systemd 嵌入 `dr457_service.sh`，复用现有预算封套而不要开启新的常驻调度器。预备路径 `runs/research/hybrid-qf-a-dr457-prep-20261218a`，本提交只包含代码、协议和紧凑身份回执。

