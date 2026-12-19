# 真实执行锁：B E10 辅助查询（已批准，待独审/原队列）

负责人正本 Sentinel_c601fdc7373c8191b6f61ccc970072c4。原 H2-X、ECDet-X 排在本项之前，不抢占。由持原队列控制权的 sole operator 做单次登记；本分支代码不能自己登记或重试。禁止训练、测试集、生产、权重/置信度/阈值扫描。

## 固定审计要点

- [此前 CPU 准备](README.md) 的同一模型、seed选择、Top300、归一、FP32和两真实原生头不变。原 B E10 真端点 SHA 完整检查在已批准 GPU 子服务里计费；轻预检只看小依赖、合法 H600 images-only 清单和权重文件身份，**未经真GPU前向**。
- GPU **总持锁≤480 秒**；CPU 总 **≤1,500 核秒**（含 GPU 子服务 CPU、收据/准备计费余量和后续 CPU-only），GPU cgroup 8 GiB、reserved 4 GiB、零 swap；GPU候选增盘0.65 GiB。CPU-only 单核、5 GiB、零swap、最多35分钟，全部产物含来源候选与 30图续用块最多1.0GiB。原资源守卫安全优先；前32核历史 GPU 原生输出/Q32 真实恒等、保存在同批；外推包含剩余全600，两注入同次前向不能为了省算力另拆两轮。达到硬限无科学结果也封存实际失败。
- **唯一 ATSS-only 池变体是同槽 SLOT_ATSS**：和 SLOT 一模一样，只不加入已经封存的 J_RoI 行。保留同时计算的 Q32、ATSS、RoI、两个J和单模合并 U／U_ATSS_ONLY，所有成熟池与原 Q32 REF 共用相同合法600图、座位预算以及原 E05。SLOT、ADD、BYPASS 不增加新变体；没有 ATSS-only ×3、单找正结果或多做一遍GPU。
- GPU 先原子封原生、Q32与两 J 的候选与输入／特征指纹。由原队列确认 GPU 完成和真实释放后才考虑独立 CPU scoring，绝不能让 CPU hold GPU 锁。CPU scorer 按原 watcher/重放锁一次独占，若有 GPU 优先项就让出。以 30 图封存中间 replay，CPU失败保 GPU Bank、已有真实评分和块，不自动再起GPU、不得重做已封输出；新版恢复如需另行授权，从同一已验证 bank 独立继续而非修改原文件。
- [原生路径](future_infer.py) 仅在独签 ready/spec 哈希后由实际 native lease + systemd cgroup 唯一调用：[GPU/CPU adapter](runtime.py)。对照真实性由每池 600 图与历史 exact REF 完全相同、候选索引一致及真实三臂 mAP 验收决定；不声称静态或 Mac 人工特征夹具是 H600 成绩。
