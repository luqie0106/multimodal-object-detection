# 成熟三族原生 query：可共用的部分、成本和投资判断

**只读核查；新 GPU／模型前向／大候选扫描为零，未获取锁或修改队列。** 对目前冻结的 Instance-aware 和 Hybrid-QF A，一次三族原生末层 query 导出可以共享给两份研究、两套成熟池；但不能替代 Hybrid-QF B/B2 的目标检测器原生 encoder memory 或 reserve token/reference。现阶段不建议仅为“以后可能有用”启动。若现有 B700 证据支持明确的视觉消费端，再一次合并申请；先做一个消费者的固定反证，比预建通用大缓存优先。

## 真实目标不是 A700，也不是 26 路 RealHS

P2E2/P13E2 共用以下三条直接票的同一批 600 张 H600 原始候选。两池只是其它构成/权重及 WBF、RealCredit 的输出不同，真实折外信用、候选和对照均需各自重放；不将双池当独立盲测。详细双池锚点见 [原资产审计](https://github.com/luqie0106/multimodal-object-detection/blob/8a217f1ebec20dded099e6c22a323532afbfdf9e/research/instance_aware/mature/VISUAL_ASSET_AUDIT.md)。

| 槽 | 实际亲本 / 原始 bank SHA256（完整记于来源审计） | 原始行数及实际输入 |
|---|---|---|
| D：R28 XFinal ×4 | Final100 EMA `592ccd9c…136ff`，内部 EMA 状态 `10e35749…f8425c`，bank `130487c7…e57b3` | **179,870**。DEIMv2-DINOv3-X，官方 RGB 单整图、1024×1024、ImageNet 归一；FP32；原生 focal flatten query×class Top300，阈值0、裁边拒绝零框、原始 bank 不做 NMS。 |
| E：Train1400 IRX Real ×2 | Final50 EMA `1eb8c454…b826`，bank `537443f9…2fec` | **179,998**。同名且同尺寸真实 RGB/IR 成对单整图；IR PIL RGB 扩展、同步原生 resize/转换/归一、StackIR 6 通道；1024×1024，BF16 forward → FP32 官方 post，原生 [W,H]；不是 RGB-only、Zero/Perm 也不是 2000 版。 |
| R：RF-native-Final ×4 | RF-M epoch100 EMA `ba464af6…3896`，内部状态 `c304d84a…0ab5`，bank `afc2e94e…f895` | **177,926**。原 RGB 官方等比 PIL resize/normalize/补边 NestedTensor，名义1024、使用原 [H,W]；native forward **和 post 均处在 FP16 autocast**，Top300，原 reserved 类和零框过滤，不加 NMS；旧档 594 GPU 前向＋6 个同亲本校验样本，不能以旧 logits 自动恢复其隐藏 query。 |

- 原始 bank 都是单个原生整图视图，无 hflip TTA。不能拿比赛包的 id＋mirror、局部 K、其他模态视图或 R_A/D_A/F_A 冒充。以后新增视图也必须是独立 view ID、相同各模态变换和明确逆镜像，不把同图同位置当同一 query。三份准确亲本文件都可 stat；本轮不重新读取超过 2 GiB 的权重做哈希，真实准入必须再次验证完整 checkpoint、EMA 子树和原入口。
- R28 R22-R H2 旧 sidecar 在 **600/600** 图逐行对照，历史 `1e-5` 合同下实际类、坐标、分数漂移为 **0**；只保留每行 8 个边分布统计，不是 256D query。[原 exporter](https://github.com/luqie0106/multimodal-object-detection/blob/41c3adde10d6c7af64501ab4afa43a60720e7a9b/research/r22_kiro/h2/export.py)。RF 旧 raw 仅显式封存 logits/boxes 及 post。NRF 已有 D/E/R H 末层 query 是不同 A700 亲本的 371 图；**#122 只是 B700 余下 457 图的 D_A／R_A**，没有成熟 H600 一行，也不提升此处 coverage。

## 最小缓存和精确回连

封存每源**全部 537,794 条**原始 post Top300 保留行，600/600×3 源必齐，保留候选 UID `(source, checkpoint/EMA, view, stem/image_id, raw_ordinal, query_id, class_id)`、原始归一化框与原始分数、同前向实际最终分类头的 256D 输入（钩子不扰动原生输出）。验证 closed logits 与原 post 排序/分数，原生 topk 对 D/E 是 flatten q×class 或官方等价逻辑、R 用其真实 `_select_topk`，不能把 rank 误当 query id，同 q 的不同 class 保持不同候选行。保留原 fp/裁边/过滤/时序及 pre-NMS ordinal；已知准确同序，不按近似 IoU、rank、宽松容差或重复消解“补齐”。发现同类分数/坐标并列且不能以原生 q×class 身份证明唯一时，一律中止该臂。小批首32图计费：同一输入有/无 hook 输出相等，按已有序列化合同逐行精确同类同顺归一化框与分数，再验全集和对照池 REF；既有跨平台容差若在原合同有据且等价无歧义才可接受，不临时放宽。

- **Instance-aware** 在 WBF 之前改归属，最低要求三源所有候选入池有效行（按各原成员 NMS70 和 WBF .001 的确切顺序），不能先 Top100；融合 pre200/Top100 截断发生在之后。全 preNMS Top300 是可重放的一次导出，NMS 时仍留原 ordinal 和 witness。
- **Hybrid-QF A** 可用同一缓存取其冻结 Top100／原生候选 join（截至核查无成熟真特征）；只允许消费 B700 已冻结/独立合规训练的头，不从 H600 挑特征、拟合、调剂量。WBF 簇关联须实际持有 member lineage，不能把 WBF 融合框本身等同一个新 query。只为了 A 固定 Top100，600×3最多180,000行、256D FP16 payload 87.9 MiB，含元数据约100–115 MiB；不能宣称同时满足 Instance-aware。
- **Hybrid-QF B/B2**：其真实目标是固定 Dense1400 RGB ECDet [原 QF loader](https://github.com/luqie0106/multimodal-object-detection/blob/c9580318a7c992a688f78dc67ebb485a4a38ceba/research/qf_detr/README.md)，**不等于**这里的 IRX Real E。B 仍用真实 decoder memory、shapes、valid masks、原 native pairs。B2 以同模型原生 reserve 的 encoder index，从 masked memory 原值取 token、同索引 `enc_bbox_head(token)+anchor` 取 reference，还依赖真 decoder/FDR 输入，终层查表无法反推。三族 cache 最多供候选指南。若将来真有复用需求，只对同父同视图在 GPU 端流式重用并证明输入一致；不建议现在另存全 memory。仅一个假定 1024 的 stride8/16/32、256通道 memory，21,504×256×2字节×600≈**6.15 GiB**（FP32约12.30 GiB），还未含 mask、reference、metadata 或其它模型；这是上游形状估算，不是该新方案实测，也不应默认把原生 dtype 降低。

## 成本范围，非授权

- 537,794×256×2=262.59 MiB feature 本体；按实测 NRF 的 FP16 feature/logits、FP64 原始候选及 int64 query ID 三份 371 图文件共197,918,433 B 等比例，600图原格式约 **305.3 MiB**。计划末层 sidecar **0.30–0.36 GiB**；若要求不压缩原 D 的 FP32 值/或三源按 FP32 保存，则约 **0.55–0.65 GiB**，暂存及核验另留余量，建议盘上限 **1 GiB**。选择持久 dtype 须在评分前明确（真实来源不等于可以量化），按 source 分块、GPU 不堆全库，后续按需 mmap/索引。
- TX 实证：D 同亲本旧 8FDR 路径 600 图 **156.71 s**，CUDA reserved **0.54 GiB**，CPU **163.89核秒**，RSS **1.97 GiB**；E 同亲本历史导出现成 600 图纯前向 **37.85 s**，不是 hook/持锁全时；R 同亲本 Windows 历史 594新＋6复用收集 **101.06 s**，不能直接照抄。TX 不同 A700 模型真实 NRF 三路 H371 export 分别 **101.62 / 40.75 / 32.71 s**，CPU **100.92 / 40.60 / 32.47核秒**，只用于量级；按600覆盖合计约283墙秒、281.4 CPU核秒，实际 hook 有 I/O/版本差异。旧整项高峰7,102,967,808 B（6.62 GiB）包含其他阶段，不能当单源新实测。
- 一次串行三个源初估 **GPU 锁5–8分钟、CPU 5–9核分钟、服务墙8–14分钟（不含队列等候）**；预计主存 **3–7 GiB**，CUDA reserved 暂估 **0.6–3 GiB**，真实只由首次图片验证与逐源外推确认。若单独审批，可用硬限 GPU10min／CPU12核分钟／墙18min／RAM8 GiB／CUDA4 GiB／盘1 GiB／无swap，先封存候选再交外部 CPU，不在锁里评分。一旦候选身份不合格、超限或 H600 合法训练证据缺失即止，禁止换权、重阈值、跳图或拿成熟 H600 选参。每个正式评分另核 CPU 成本，**这些估算不含两项算法本身，也不含任何生产**。

当前可执行的是利用既有候选的独立几何对照。已有 Instance visual 开发门失败是当前慎投原因，不等于成熟视觉机制已证伪。统一导出的边际价值主要来自至少一个已有明确合法、正向开发证据、可以立即消费真实 lineage 的主试验，再由第二个研究共享；Hybrid B2 不应算作三族查询存储的即得第三收益。
