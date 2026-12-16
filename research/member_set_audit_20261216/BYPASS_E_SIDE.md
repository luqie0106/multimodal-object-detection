# 旁路来源单点反证：E-SIDE（只送审、不执行）

2026-12-16｜Astra XHigh 独立短审。继承 [成员 audit](README.md) 与 [功能重构](FUNCTIONAL_REBUILD.md)。本轮只读已有回执、源码与汇总；没有读取 Test1000 内容、重放、评分、训练、前向、部署、入队或提交。C22 原批准独立执行，本建议**不与 C22、G05、HSE 或其它候选叠加，不阻塞 A/Dense/RF**。

**推荐只送这一个比赛例外，而不是重开科研：** 从 61.7% 原 26 路锚点出发，把 TransferExpanded 的**第二条原生提案旁路**由 Round8 Best79 换为现成的 **Train2000 ECDet-X Full50 EMA**。保留 Best79 原 ×4 WBF 直接票；ECDetFull 不进 WBF，不加不拆票，保持 26 路、46.5。第一旁路 C4Full、原 32 维 RealCredit 和见证、SAM33/Agree20/HS 均保持。与 C22 的“改变聚类成员”、G05 的“改变权重”、HSE 的“同一目标末端加备选”正交。这是低成本、有反例也有信号的一次**旁路再分工**，不声称有充分增益证据。

## 为什么只换这个来源，而不是删池或多塞一个

### 第二旁路实际执行合同

[现有 make_pool](../../research/r44_production/fusion.py#L9-L36) 并不把每条旁路视作额外 WBF 支持或必保席位；它把 **合法 WBF 前 200**、**C4Full class-NMS .90**、**Round8 Best79 class-NMS .70** 原生行合并。两旁路在缩放前做有效框和原阈值判断，初分 `raw_conf × 4/46.5`；三组一起降序、同类别同坐标保最高初分。原 **TransferExpanded 32 列**没有 source-kind 输入（35 列 ExpandedContext 才消费 one-hot）。但初分、顺序、邻框与 R6/R7 的见证消耗会一起改变，绝不是不影响其他行。

替换的准确位置是 `make_pool(fused, nms(C4Full,.90), nms(ECDetFull_raw,.70),46.5,4)` 的第三个参数。没有新增旁路，不设置第二旁路预截 Top100（历史 HE 的 donor 文件已经 Top100，**不能替代原生缓存**），保持原合法框/原阈值检查及原排序。原生集与 C4 共用全局容量，也没有某一类别、图像、区域特判。

### 已有独立信息与删 Best79 的真实风险

- [R44](../../docs/MMD_R44_open_fusion.md#L42-L73) 旧 CB-V16-C4 的**两条**原生旁路用旧头直接迁移，mAP +.224457 pp；.75/.90/.95 覆盖净增分别 80/77/14。只证明“放过 WBF 平均的原生行有价值”，**没有单列 Best79 的净 AP 或独占救回**。旧报告有 140,288 条 Best 候选进入合并池，不是 140,288 个最终独有或 TP。
- [Round8 箱级报告](../../docs/MMD_Round8_box_information.md#L100-L116) 对 V16 的原生输入、NMS 后，Best79 相对同轨 Final 至少有 **9 个 .90、14 个 .95** 独有 GT；[R38 实际联合](../../docs/MMD_R38_Round8_production_decision.md#L98-L113) 的 C3+Best 把 **2 个 Best 独有 .90** 传入最终覆盖，且合计 .95 净增 16。**这些都不是今天只移除 Best 旁路的损伤数**。保留其 WBF 票仍可能丢原生几何，明确是主风险；不能从新模型单模更高把它抵消。
- [HG1 严格账本](../../docs/evidence/kiro-round10-hg1-20261213/README.md) 中，HE 在旧 P13E2 真实入席并正式计分，.90/.95 分别净救回 **139/125**，对无对冲 REF mAP +.1319 pp；HS 对应 94/93，HE 与 HS 的整体点差仅 +.0099 pp，且是 H600 Train1400 ECDet 代理而不是 Full 生产推论。新候选确认的是“能否在更早的共同竞争中给独有定位出路”，**不是追加末席新框、也不预称能救未检对象**。A0 旧池 ECDet 被 NMS 抑制单独提供的 .50 新对象为 0、固定单末席放松上界 +.069pp；[该结论](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/RESULT.md)明确反对把本提案写成低阈值补漏收益，不过早入池与单末席不同。
- ECDetFull 与现有 IRX 并非独立架构，它们有 EdgeCrafter 亲缘，但 Full 是不同训练覆盖及 RGB 轨迹、在当前 26 路内**没有自己的直接票或信用输入**，比让 WBF 已占票的同一份 Best79 再提案更有结构差异。竞争中可能只补 IRX 的重复误检、可能丢 Best79 独有、也可能改善严格定位；三种都是真实反例，不把换源当成单模 AP 提升。

## 排重：近邻已试过什么

| 阶段 | 相关线上结果 | 与 E-SIDE 的区别 |
|---|---|---|
| P13-swap3、P13-oldECDet | [均 60.6%](../../docs/MMD_Full_production_20261213.md) | ECDetFull/旧 ECDet 是 **WBF ×2** 槽，原生始终是 C4/Best；C4Full 虽有同步旁路替换，但不是第二旁路换 ECDet |
| IRX 与上述 P13 | [IRX Real Train1400 + SAM33+Agree20+HS 为 61.7%](../../docs/evidence/r12-irx-20261213/production/online.json) | 已按原计划将 ECDetFull 的 WBF ×2 换 IRX，是本次不动的锚点 |
| HE、HS、HR45Final | [61.3%、61.6%](../../docs/evidence/kiro-round10-hg1-20261213/production/online.json)，[R45 Final 61.2%](../../docs/evidence/kiro-round10-hg1-20261213/r45final-production/online.json) | 同为旧 61.2% 的 Agree20 锚点，HE/HR45Final 为已经匹配到主框对象的**末端备选**，乘主分 .03，并非较早的前 NMS90 竞争 |
| HSE（负责人确认） | 现行原 61.7 锚点并行 SAM 与 ECDetFull 备选，显示 61.7% | 继续保留 Best 旁路，现有席位上加同目标几何假设，非置换第二旁路。它平齐是风险证据，不能证明更早置换等价或无效 |
| R44 V34–39、R45 P2/P13 | 既有 TransferExpanded/ExpandedContext 与 LT 端点比较 | 分别改变头或 WBF 上下文；[R44 方案](../../research/r44_production/recipes.json)明说 V32 的 Final 不冒充 Best，原生第二旁路仍是 Best |

在上述来源、Git 代码与已查生产注册表中**未见同构候选**，不声称所有未归档试验都不存在。

## 冻结送审合同：一臂、一包、资源或身份异常即停

- **唯一锚点**：Train1400 IRX Real + SAM33 + Agree20 + HS 的原 61.7 包，SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。不使用 C22 的生产结果或候选，保留原包。
- **唯一供体身份**：[已签原生导出回执](../../docs/evidence/full-production-20261213/inference-completion.json#L2-L47) 记 `runs/production/full-inference-20261213a/ECDetFull/candidates.json.gz`，SHA256 `e7e366ae306a447a2053df772b18c6a7264decd4ee097cc22dc0fe83b20e00b4`；report SHA `8cee7033f670b7c8ede40c0cafb0fd4b800593f36b6ec0e7caef4817388625b5`，checkpoint SHA `1fbfbf7f325660cd2eba5c94a946661b79fce98f2b2ab000c70d1c239e31f937`，50,000 EMA steps，1000 图／299,944 行，原生 Top300、RGB1024、BF16/FP32、NMS-free、原图归一化坐标。它在正式基线回执和 HE 原生供体回执上散列一致。本轮没打开此文件、没查当前实际磁盘；**批准后须实际读取/核验，缺失或不匹配不补导、不用旧 Top100 产物。**
- **固定实现**：按原冻结源表逐图只计算一次 WBF，在前 200 输出上走两个下游版本，原版用于精确验 anchor、成功前不做新 SAM。核验原 S0 及 Agree20/HS 1,000 图精确回放；E-SIDE 的 WBF 全簇、合法前 200、C4Full 旁路原始行须和 anchor 完全相同。只替最早的第二旁路输入，另外保持原 RealCredit SHA `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`，不再训练、校准、扫描或逐图调节。
- **后链**：重算原上下文和排序式、NMS90/Top100，用新席位完整重做 SAM33、Agree20、HS。可复用原 SAM 缓存的部分只是图像、提示像素坐标、模型/权重、配置、原图尺寸完全一致的提示，变化的提示必须推理。HS 保持 .03、原门、全局 100；不加 HE/HSE、不改末席、不叠别的配方。无标签回执单列同一 WBF 下原生 C4/Best/ECDet 进入提案池/入预 SAM 席位及被挡数、和 WBF／旧旁路完全重合比例、主框改变和 SAM 缓存命中；确切生产统计不是 AP。
- **失败余量**：G05 同设备实测 CPU 12.96 核分/GPU 6.11 分/墙钟 13.14 分；本次锚点与新臂共享一次 WBF，但按较坏情况仍近全量 SAM，不承诺缓存命中率。预计 CPU 8–13 核分、GPU 4–7 分、服务 12–20 分。建议硬限 **CPU 18 核分钟、GPU 持锁 10 分钟、墙钟 30 分钟、主存 8 GiB、CUDA reserved 4.6 GiB、新盘 1.5 GiB**，无 swap，单数值线程、低优先、计入失败消耗。无需新检测器或权重下载；预算不满足即停，不给自动续跑。仅待已经授权任务释放后原 FIFO 运行，不抢占；只生成一个独立包，一次提交权须负责人另批。提交前复核比赛规则/额度、原包不动；任何显示分不用于下一轮调参，未超过原最佳就不采用。
- **科研单独裁决**：没有同时覆盖 Best79、C4Full、ECDetFull、原 26 槽与旧头都未见的合法标注集；共同缺口未消除。H600 有训练、选轮及旧头等暴露，三族 B700 不含生产原生旁路，不能科学确认、不进行弱代理选供体或拟合。此方案不改历史 STOP，没有同时申请新的科学试验。

