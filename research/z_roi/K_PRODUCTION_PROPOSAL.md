# K-ECDet1400×2 · 一次比赛工程候选（待审，不执行）

**唯一推荐送审方案：RGB ECDet-X Train1400 Final50 + 已确认 K，只替换原61.7锚点最后一个 WBF-only ×2 直流。** 不同时产出原 RGB 无K、IRX+K、Full+K 或旁路替代包。[成熟确认](K_MATURE_RESULT.md)在锁定三族池中 +0.274952 pp，95% [+0.077518,+0.508114]，4/5折；AP90/95只 +0.031/+0.046 pp，共享场景层有异质性，不能用来承诺榜分。正式科研证据的变量是 RGB 同亲本是否加 K；这次比赛唯一部署开关是最后×2来源，**同时改变真实 IRX 母体和增加 K**，无法把比赛差异单独归因于裁片，也不作为第二次独立确认。

## 为什么只选这个槽

冻结原包 **P13-swap3-IRX-real-SAM33-Agree20-HS**，SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`；它的 ECDet 系直流是 **Train1400 IRX Real Final50 ×2**（RGB+IR，EMA SHA `1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826`、原生候选 `a69a0fd2358a214dfac527b6ad7327930bd97b275c723b1d19a59637b049cb18`），**不是** RGB ECDet-X、也不是 ECDet Full。原成员顺序为基础20路（其中 RF Full 用原 slot 14）、C3/Best79/C4 三路、R45Final/R45Best 两路，最后一格才是 IRX Real（零基 **25**）。按锚点原顺序保留其余25路、RF替换历史、全部权重与总 **46.5**。仍保留 C4 Full 原生补框 NMS.90、Best79 原生补框 NMS.70、各 `4/46.5`；Best79 直票也不动。见 [锚点实际融合实现](https://github.com/luqie0106/multimodal-object-detection/blob/61d7a99157ad3a2d16f4398a06734f12cdaf20dd/research/e_side_realhs_20261216/source/fusion.py#L48-L108)、[原线上回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/r12-irx-20261213/production/online.json)。

成熟确认的 F 来自原生 RGB 直槽，保留这一路径的聚簇用途，而不是让它只作为原生旁路补框。改 Best79 旁路会变成不同机制，E-SIDE 的 Full-RGB 旁路显示同分也不验证 K。保留原 IRX 权重再对它裁片虽能消除换母体混淆，但会改变为未通过 K 成熟确认的 RGB+IR 预处理（同窗配准、IRStem、色彩归一均须另验）。**本协议不生产这些对照，不在资产失败时暗切 IRX / Train2000 Full，也不新添原生旁路。**

## 真实历史近邻（显示分，均非局部因果对照）

| 历史冻结包 | 槽及实际后处理 | 线上显示 |
|---|---|---:|
| P13+ECDet2 | **同一** Train1400 RGB ECDet-X EMA ×2，老26路组合；V38 原 WBF .75、C4/Best 旁路、质量头、NMS90/Top100；无本次 SAM33/Agree20/HS | **60.5%** |
| P13-oldECDet | 从 P13-swap3 只回退至**同一** Train1400 RGB ECDet-X ×2，其他两个成熟 RF/C4 替换仍保留；原直出 NMS90/Top100，**未见这个回退包叠加 SAM33/Agree20/HS 的可核验线上回执** | **60.6%** |
| P13-swap3 原 RGB Full | Train2000 RGB ECDet Full50 ×2，不是本次母体；逐步同骨架 S0 → SAM33 → Agree20 → HS | **60.6 → 61.0 → 61.2 → 61.6%** |
| P13-swap3 RGB60×2 | 不同 RGB60 学生；原生直出之后复用 SAM33+Agree20，未证明同样 HS | **60.7 → 61.1%** |
| **当前 IRX Real 61.7** | Train1400 RGB+IR ×2；冻结 SAM33+Agree20 → HS | **61.2 → 61.7%** |
| 两代 IRX Real 同槽 | Train1400/Train2000 在同一×2流做配对合成；同一完整 SAM33+Agree20+HS | **61.6%**（用户报分，ZIP SHA `cd00b54a…c8ca7`） |
| E-SIDE | 原 IRX ×2 不动；只把 Best79 第二原生旁路换 Full RGB ECDet；全 SAM33+Agree20+HS | **61.7%**（显示同分） |

近邻出处：[原 RGB 基准与等槽回退](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_Full_production_20261213.md)、[RGB60 原后处理链](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_history_asset_reuse_20261213.md)、[Full RGB + HS 实际回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/kiro-round10-hg1-20261213/production/online.json)、[两代 IRX 工程与校验](https://github.com/luqie0106/multimodal-object-detection/blob/b3acecb5bf2ee7b3aeb6710903eaea9c37a1c6d1/research/irx_realpair_20261216/README.md)及用户12月16日回执、[E-SIDE 在线](https://github.com/luqie0106/multimodal-object-detection/blob/61d7a99157ad3a2d16f4398a06734f12cdaf20dd/research/e_side_realhs_20261216/ONLINE.json)。这些比较尤其提示：旧 RGB 本身已有线上记录但没有与现有 IRX 完整同协议的无 K 对照，0.275 pp 开发迁移增益不足以推断可以补回换亲本差距。此次若做，只是一个有实证依据、可便宜回退的合规尝试。

## 输入准入与冻结链路

1. 赛方规则沿用原项目归档的正式比赛说明：只用官方图像、离线自动预测、无测试标注/训练/人工逐图修改、12类、≤100/图；保留历史 SAM2.1 和固定 HS，不假设官方专门背书多假设方案。执行前若规则或依赖不再合格则停止。用户实际提交前核查额度，本协议**仅离线交付一个包、不自动上传**。不接触 H600，不读 Test1000 标签，不用其统计、结果或榜分选参数；本文件编写只读取已归档的生产回执，未打开 Test1000 实际图像、候选或提交包。
2. **先验证原锚点**：旧输入及 26路成员/权重 SHA、官方1000图身份合同 `247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931`、已封存原 S0 SHA `b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74`。用原合并和原 RealCredit 32列 TransferExpanded 头（SHA `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`）、WBF .75 avg / tau .001、原 WBF 上游限额/坐标与质量 NMS90、Top100，逐图逐字段复现旧 S0 的行、类别、坐标、分数和顺序。再用锚点原有效 cache 精确回放 SAM33、Agree20 到原 HS 的全部 TXT 字节；原缓存摘要 `a82f46e53cfb321fb2b2acbe3e79b8b5f3ea85f2896b9ff4a70a1e57e9bf8413`，原包全 SHA 也须匹配。任何无法无歧义精确重放均不启动 K，不放宽容差。
3. **唯一母体**：Train1400 ECDet-X 固定 Final50 原生 1024×1024 RGB，35000 optimizer/EMA，BF16 前向、FP32 native post、raw query×class Top300，原中心坐标临界处理。Checkpoint `3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b`；原 Test1000 raw 候选缓存 `runs/ops/ecdet-production-20261210/export-01/candidates.json.gz` SHA `d2c333c21cc0d7aee238f0470e01fd03d8ce13a5c78dff19651891c85114b1b4`、1000图299,978行。候选/Checkpoint、同一 stem 原图与尺寸及 adapter SHA须匹配 [原生产导出报告](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/ecdet_production_20261210/ecdet-test1000-export-report.json)。缺主权重、源或候选任一即停，不补跑整图或其它模型。
4. 从这份老 **RGB** 整图候选按冻结 K：先 .001、同类 NMS.70 和稳定 Top100 找 p≥.05、16≤1024·max(w,h)≤128 的最高分锚点，同分原生行序；无锚点不裁。只取四个 `ceil(.625W)×ceil(.625H)`预设角窗中归一化中心最近的一个（左上、右上、左下、右下固定破同分），只一次真实原像素 RGB 前向。保留自然边、距裁片人工边≤8模型像素或任一轴>.60占宽拒绝、用原整数半开窗逆映射，再在 RGB 原生所有行后拼合法局部行，全类统一 .001/类内NMS70，**在单模Top100截断前**送入一个客户槽（从第25格替换，不新投票，不降低单边分，不调权）。K只允许同一母体的整图和裁片合并，**不混回 IRX 候选**。
5. 从全部原生流完整重做原 S0 链，不冻结旧 WBF 簇或席位。SAM采用原 SAM2.1 Hiera Large/官方源码 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` 与原 G1 单 mask，权重 SHA `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`。缓存优先只用原61.7锚点的同一签名库：仅当原始 RGB 文件 SHA、尺寸、处理模型/参数合同和**原像素提示逐值完全相同**才复用，否则同图去重后重新提取。允许运行后命中率偏低直至零；严禁近似坐标相同或跨图替借提示。候选超过预算不能可靠重推就停止，不减提示、不删检测。严格沿用现有 SAM33强度.33、Agree20原实现（沿原 TXT 精度往返）和 HG1 HS λ=.03、IoU窗 [.50,.995) 与原稀有保护条件、原最终排序/Top100。无新 SAM3/HS3/E-SIDE/HSE 或其他实验叠加。更多底层契约见[锚点实际几何复用及回放代码](https://github.com/luqie0106/multimodal-object-detection/blob/61d7a99157ad3a2d16f4398a06734f12cdaf20dd/research/e_side_realhs_20261216/source/geometry.py#L15-L117)。
6. 交付仅 `K-ECDet1400x2-SAM33-Agree20-HS/results.zip`：1000唯一官方 stem，0–11 类、每图至多100、坐标和分数合法、格式/CRC/重开逐行一致，附 ZIP SHA、有效变更行/图、原 S0 与最终差、裁片启动/过滤、缓存命中与真新提示、源和锚点完整 SHA及退出码。逐图完全相同则停报，不送重复包。任一规则、模型身份、原锚点精确回放、预算、输出格式异常即停，不换方案。原包只读且独立可回退；以后若本人提交显示不超过 61.7，不替代原最佳也不扫参；同分不冒充预测等价或线上改善。

## 资源（含预检、失败尝试及保守余量）

| 阶段 | 成本依据与预计 | 建议硬限 |
|---|---|---:|
| K 检测器 | H600 同权重 563 窗持锁57.44秒、老 Test1000 整图原生1000次93.1秒。至多1000窗，约1.5–2.5分钟；前8图输入一致性、首32窗全计入、不重跑整图 | **GPU锁4分钟** |
| SAM | E-SIDE 测得 983 图编码/4,946 真新提示 183秒；两代 IRX 同槽 1000图/47,859 真新提示 293秒；允许最多1000图/100,000个 S0真提示（无需命中缓存）。按全未命中、无缓存双倍增量与环境余量，先估最坏可执行耗时约8分钟；实际首批按编码图数和提示数双项保守外推，不够则停止 | **GPU锁10分钟** |
| 端到端 | 原锚点和候选各回放一次，独立 cgroup，串行 CPU；已验证近邻 E-SIDE约8.3核分、两代IRX约12.1核分，不假设新增行复用 WBF | **累计 GPU 14分钟、CPU 28核分钟、服务墙38分钟、RAM8GiB、CUDA reserved4.6GiB、磁盘2GiB、零 swap** |

仅在进一步明确批准后，使用原 FIFO 和共享 GPU 锁，两个 GPU 阶段串行、不抢占；本送审没有部署或入队，不变更长训/科研优先级或 main。不能从科研置信区间外推线上；投入决策是能否接受一次有限、可回退的比赛例外。
