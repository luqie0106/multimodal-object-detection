# 成熟检测池如何保留单模进步

2026-12-19 · 融合架构研究与零 GPU 实验设计 · 依据 `origin/main@f628945` 及文中各分支的原始记录。本文新增的是封存结果的配对算术复核、文献核查和实验设计。没有新增候选评分、拟合、推理、训练或生产。

## 1. 决策摘要

**保留高分共识框，延迟决定它是否还需要一份不同的几何。先测同一个备用席位究竟该给哪一条原生检测。** 第一项建议复用 ECDet-X 刚封存的两份旁路轨迹。锁住同一份主输出，让 ORDINARY 和 CONTEXT 在相同排名、相同分数、相同挤出代价下竞争，检验第三方检测能否选对方向。这样能分别量出“多给一个低分框”“换成专家坐标”“逐例选择”各自的价值。若现有信息不能区分，停止选择器开发。L 的单框旁路独立判读，不能用 ECDet 的结果替它下注。

唯一主要指标为 [E05](../e05_competition_eval.py) 的 **12 类总体 mAP50–95**。下文 AP 数值为 %，差值为绝对百分点 pp，双数默认 P2E2 / P13E2。两池共用 H600 的 600 图、364 场景和 4,028 个 GT，455 图共享历史训练场景，145 图另列诊断。两池权重不同，结果相关。比较终点是 S0，止于 NMS90、原 cutoff 和全图 Top100，未进入 SAM、Agree20、HS。H600 已被多轮研究使用，历史头保留原场景折外版本。所有建议只做历史同域验证。

## 2. 实证起点与本次复算

### 2.1 L 的精度变化在哪里消失

[五端点实测](https://github.com/luqie0106/multimodal-object-detection/blob/f5e7811/research/swinl_e6_precision/RESULTS.md) 和 [逐行归因](https://github.com/luqie0106/multimodal-object-detection/blob/9f7d49a/research/pool_lr_dose/L_FP32_RESULT.md) 使用同一次 Swin-L E6 前向。FULL 只把外层回归残差与参考框等坐标解码改为 FP32。原 Top300 query×类身份相同，Soft-NMS 后存活集合和分数可变。25 路 IRX Real 基座、B E10 ×2 和 L ×2 均固定。

| 对比 FULL−NATIVE | NATIVE → FULL | ΔmAP | 原场景配对 95% 区间 |
|---|---:|---:|---:|
| L 单模 | 31.628806 → 34.419134 | +2.790328 | 此处只取点值 |
| P2E2 LB | 60.534129 → 60.547518 | +0.013389 | [−0.056779, +0.069791] |
| P13E2 LB | 60.523736 → 60.483949 | −0.039787 | [−0.125401, +0.026386] |

以同图同类 GT 为单位，先取 FULL 原生有而 NATIVE 无的覆盖，再扣已被 B-only **最终输出**覆盖者。下面每行两池使用相同单模增量，不能相加。WBF 列括号依次为同成员平均损失和改变成员集合。

| IoU | 单模新增 | B-only 已有 | 剩余机会 | 首失 L-NMS70 | 首失 WBF |
|---|---:|---:|---:|---:|---:|
| .50 | 101 | 95 / 95 | 6 / 6 | 1 / 1 | 0 / 0 |
| .75 | 395 | 328 / 325 | 67 / 70 | 19 / 20 | 21 (11+10) / 24 (11+13) |
| .90 | 382 | 247 / 249 | 135 / 133 | 43 / 43 | 81 (51+30) / 86 (54+32) |
| .95 | 218 | 90 / 86 | 128 / 132 | 36 / 36 | 90 (75+15) / 94 (81+13) |

同成员事件中，保持旧成员和权分、只送入 FULL 坐标再均值，没有一次重新跨线，足以确认这些事件的平均损失。分母专门挑了新命中且旧池未覆盖者，不能据此推断均值的全池净效应。旧池约束是另一道瓶颈。Soft-NMS 后 20,829 个新 flat ID 留下、9,110 个旧 ID 丢失，完整被删的 pre-Soft-NMS 坐标未持久化。可检验的最早分叉是已留存行进入额外 NMS70 之前。

还有两个反向事实。① 同一组端点中 RoI 单模 35.32151 高于 ATSS 35.10423，入池相对 NATIVE 却是 −0.01511/+0.02463 对 +0.05376/+0.05505。② [P0 固定 59,993 席](https://github.com/luqie0106/multimodal-object-detection/blob/07e9f6e/research/wbf_stage2_p0/RESULT.md)在 P13 原 LB 留下两路 Swin 坐标相对都撤仅 +0.02602，保留 B 时留下 L 为 +0.05850。局部稀释与全池均值有益可以同时发生。

### 2.2 ECDet-X 已有正式旁路结果

[#197 配对实验](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f15/research/ecdet_x_context_paired/execution_197/RESULT.md) 两臂均从同一 Train1400 Final50 EMA 出发，各 1,400 次更新。CONTEXT 单模 56.18668 比 ORDINARY 56.01246 高 0.17422。比较 all12 各自**追加**一条 ×2 流，旧 25 路含 IRX Real。它与 L+B 双路比较的母体不同。

[旁路终态与封存表](https://github.com/luqie0106/multimodal-object-detection/blob/1dca599/research/ecdet_context_expert/bypass_cpu/RESULTS.md)已取代首次资源门推迟的状态。BYPASS 保持旧 25 路聚类和坐标，按共同新总量 40.5/44.5 归一，新源 NMS70 后每条作为单框，初分 2p/总量。两臂共用 pre200、C4/Best、原 RealCredit、NMS90 和 Top100。旧 25 路的分数归一及后续竞争随之改变。

| 池 | REF | ORD WBF → 旁路 | CTX WBF → 旁路 | CTX−ORD 在 WBF / 旁路 | 差中差 |
|---|---:|---:|---:|---:|---:|
| P2E2 | 60.376470 | 60.409792 → 60.470469 | 60.395072 → 60.467035 | −0.014720 / −0.003434 | +0.011287 |
| P13E2 | 60.464079 | 60.545431 → 60.539494 | 60.517099 → 60.534274 | −0.028332 / −0.005221 | +0.023111 |

**旁路把专家与普通端点的差距缩小，专家仍未领先。** CTX 相对自身 WBF 为 +0.071963/+0.017175，ORD 为 +0.060677/−0.005936。差中差衡量角色对相对差距的影响，不能归给坐标平均一个步骤。原旁路表没有配对显著性证据，不按池挑端点。

[逐阶段原始汇总](https://github.com/luqie0106/multimodal-object-detection/blob/1dca599/research/ecdet_context_expert/bypass_cpu/evidence/report.json)还揭示了三件事。

- CTX 经过源 NMS70 后，相对成熟**输入**，.50/.75/.90/.95 仅独有 0/4/13/14 个覆盖。相对旧池**最终**输出，.90 仍有 152/157，.95 有 119/121。主要机会是找回进入过系统但没留下的几何。
- 保持投影后旧成员相同的簇，.90 上从 CTX 原框到均值损失 138/150，救回 214/228。.95 损失 106/108，救回 125/123。均值也有降噪价值。这些为簇关联的覆盖标志，可能重叠，不相减当净 AP。
- CTX 旁路对旧最终未覆盖的 .90 机会，进入 pre200/去重前损失 22/23，至信用截分及 NMS90 再失 100/107，到 Top100 仅再失 3/3。.95 对应 7/7、104/106、1/1。全部 CTX 旁路 .90 覆盖中，进入信用层有 1,113/1,107，信用截分与 NMS 后余 43/40，最终余 39/36。这是**来源行**存活，其他来源可能接管同一 GT。只扩 Top100 或只提高单框先验均缺乏充分依据。

### 2.3 新增分析 · 总体 AP 由哪几档贡献

从三份原始计分记录读取十档 AP 与 12 类差值，独立校验两种均值与总体差值相符。每组贡献为组内 ΔAP 之和除以 **10**，所以横向相加回到总体。末列是正式一对一命中的 GT×阈值新获/丢失，不是独立 GT 数。详见[六行复算表](evidence/fusion-20261219/paired_bands.csv)。

| 同池配对 | 总体 Δpp | .50–.70 贡献 | .75–.85 贡献 | .90–.95 贡献 | 新获/丢失 |
|---|---:|---:|---:|---:|---:|
| P2 L FULL−NATIVE | +.01339 | +.01844 | −.00122 | −.00383 | 133/122 |
| P13 L FULL−NATIVE | −.03979 | −.00191 | −.03720 | −.00067 | 121/99 |
| P2 CTX−ORD，WBF | −.01472 | +.01479 | −.02517 | −.00434 | 36/51 |
| P13 CTX−ORD，WBF | −.02833 | −.00691 | −.01682 | −.00460 | 37/32 |
| P2 HX−W-only | +.12194 | −.00284 | +.10095 | +.02383 | 无配对身份表 |
| P13 HX−W-only | −.02673 | −.05380 | −.01003 | +.03711 | 无配对身份表 |

P13 的 L 和 CTX 都是新获多于丢失、总体下降。早到的 FP、同类匹配顺序、稀类权重和精度包络均可能造成差异，汇总表不能再识别各自因果份额。HX 在 P13 的严格两档贡献为正，低中档损失足以反转结论。**评价要把两类错误同时计入，既有好框被动退化，也有新增框主动制造重复。** 不把这次拆分变成新的分档优化权重。

复算入口为 `f5e7811:research/swinl_e6_precision/evidence/r1-formal-dual-pool-result.json` 的 `pools[池].arms.FULL.paired_vs_own_native`，`0b52f15:research/ecdet_x_context_paired/execution_197/score-result.json` 的 `pools[池]["CONTEXT-all12"].paired.vs_same_scope_ordinary`，以及 `14e1e07:research/mature_replay/rank-hx/{池}-HX.json` 两臂各自对原 REF 的点差相减。取 `delta[1:11]`，跳过末尾 mAP10，`new/loss` 各自求和。HX 两份相对 REF 的命中计数缺交集，不相减。也不相减两个边际区间来伪造配对区间。

## 3. 已经试过什么

同一编号在不同阶段有重用，下面按实现与亲本区分。每行只与自己的基线比较。

| 已有干预 | 实际读数和含义 | 本轮不重复的动作 |
|---|---|---|
| [R44 FamilyMedoid、TransferGeometry 与信用头](MMD_R44_open_fusion.md) | 同簇家族封顶后选加权 IoU 最中心的真实成员，−.28395。TransferGeometry 在 WBF/C4/Best 扩展池用绝对质量头给语义锚选一个坐标，−.15815。ExpandedQuality 直接排候选 −.59192，TransferExpanded 扩池并沿用信用 +.22446。 | 换一个中心统计量或给每框预测最大 IoU 仍然没有评价已有名单下的增量。保留已验证的信用与扩池。 |
| [P1 三池迁移](https://github.com/luqie0106/multimodal-object-detection/blob/211a194/research/clean1400_homology/WBF_P1_RESULT.md) | REF26 / Mixed25 / Clean1400-25 上 TransferGeometry −.54221/−.15626/−.32357。FamilyMedoid −.39720/−.26246/+.01728，Clean 新场景 −.41326。去 Y 坐标 −.41949/−.52015/−.10117。前两池有 Full 暴露。 | 无依据整族撤票。Clean 的一次弱正也不足以支持全量换主框。 |
| [P2 MEDOID](https://github.com/luqie0106/multimodal-object-detection/blob/3ed4003/research/production_opportunity_pinned/swin_add_realhs/P2_MEDOID_LB_PRODUCTION_PROPOSAL.md) | 每条旧轨迹一代表，旧框之间取等权 medoid，L/B 仅在十档一致性严格增加时放行。P13 LB 固定席 +.20388 [−.04448,+.37643]。P2 是该实验编号。 | 这是反向见证的正点值。没有让 L 成为候选，没有给主框之外的剩余误差分配席位。 |
| [R20 half 与 R16 S11 重放](https://github.com/luqie0106/multimodal-object-detection/blob/4b379ef/research/geometry_backlog/replay/results/REPORT.md) | 同为 Clean/Mixed，前者大面积改坐标 −.66819/−2.42700，后者向最终列表加入三路原框、与主框近重去除、原分乘 .03 再竞争，+.12166/+.54644。Clean 挤出 12,682 个原席位。 | 保留共识主干值得测试，但单独低分加框已有先例。必须与相同席位成本的简单加框比。 |
| [R24-B K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69/research/r24_b/RESULT.md) 与 [R25-B](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb465/research/r25_b/RESULT.md) | 原 ECDet 池 SET-F 用 .03×主分追加簇内该槽最高分原框，+.1465。B700 上真方向 +.06623，镜像也 +.04338，FDR 全形状未胜匹配方差控制。 | 两个框有效不代表选对方向。不能把离散度当双峰证据，不能再把固定附加框称为新机制。 |
| [信用、存在性、局部动作复核](https://github.com/luqie0106/multimodal-object-detection/blob/ab9b7ae/research/geometry_backlog/20261218.md) | R21 A0 局部 AP 监督 −.04079。R22-R H1 +.70081，成熟 H2 +.21830 跨零，H3 对旧信用等权 +.04424、替换 −.30753。R25-A B1 在 B700 +.35446，B1-T 到强池 −.02211。 | 存在性可分解不保证能迁移。已消失几何不可能由末端重排重新生成。 |
| [候选压缩与重定价](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07/research/mature_replay/SCORES.md) | 源 NMS 后每路限 200 行 P200 +.00354/+.01874。两源 FD05 +.02147/+.02144。WBF 关联改 .70 −.06718/−.17359。FD05 替换信用 −.35508/−.45763。 | 去除低质输入可能有利。要保留的是定位备选的使用权，无需给所有原框高分、撤销原过滤。P200 与 WBF 后 pre200 位置不同。 |
| [十档匹配 M3](https://github.com/luqie0106/multimodal-object-detection/blob/fd723d9/research/ap_preservation/A_RESULT.md)、[Hybrid X](https://github.com/luqie0106/multimodal-object-detection/blob/21fa32b/research/ap_preservation/hybrid_x/RESULT.md)、[成熟迁移](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07/research/mature_replay/rank-hx/PROTOCOL.md) | B700 只准原框 M3 对 W3src −.01481，对每簇一席 One3 +.35522。开放质心后 Hybrid 对较强基线 +.30380，区间跨零。成熟 W-only +.17979/+.21855，HX +.30172/+.19182。两者均动态消耗来源证据，HX 还开放 pre200 簇内原框。 | “原框+均值+十档匹配”已经执行。HX 相对 W-only 双池异号，不能把重定价收益都算作多几何收益。 |
| [七族分层](https://github.com/luqie0106/multimodal-object-detection/blob/6516838/research/hierarchy_mature/README.md)、[DWR](https://github.com/luqie0106/multimodal-object-detection/blob/62e77f0/research/dual_witness_release/RESULT.md) | 族内先均值 H2 −.0302/−.1140。族内质心重开 H4-X +.0737/+.0077，低于平铺 HX。DWR 原信用复活 23/20 行，仅 +.00475/+.00291。 | 保留每路的原生输出到分配时。双族硬门与过小动作域会让调度几乎没有影响。 |
| [Hybrid-QF A 删除故障](https://github.com/luqie0106/multimodal-object-detection/blob/c4905a2/research/hybrid_qf/STAGE_A_FORENSIC.md)、[Pre300 设计](https://github.com/luqie0106/multimodal-object-detection/blob/04b9e74/research/hybrid_qf/OPEN_SET_V2.md) | 371 图成熟对照 59.967 → 28.253，仅换分 59.955。36,033/37,069 个原框被门拒绝。[V1](https://github.com/luqie0106/multimodal-object-detection/blob/0d66c95/research/hybrid_qf/der_set/B700_RESULT.md) B700 保护式输出 −.19471，主动输出 23.206 对 44.154。[Pre300 V2 成熟终局](https://github.com/luqie0106/multimodal-object-detection/blob/8bd8db0/research/hybrid_qf/dref_recovery/formal/RESULT.md) A4→B8 对同端点 REF* −27.15519/−27.10253，.95 净命中增加但 AP95 下降。 | 一对一训练时未获分配，不构成删除成熟正确框的证据。现有六列框不可反推 query、方差或完整分布。 |

[25 路旧池审计](https://github.com/luqie0106/multimodal-object-detection/blob/fb313d4/research/pool_ceiling/REPORT.md)给出额外边界。输入→WBF→扩展→主 Top100 的 .90 覆盖依次为 2,262→1,288→1,571→1,346，.95 为 1,149→455→642→470。固定簇每簇可选一个理想成员，.75/.90/.95 对无冲突覆盖仅少 17/14/4。**多假设的主价值可能是决策前保留不确定性，而非每个簇都必须输出两个框。** 该报告与 [Round18 E0](MMD_Round18_E0_20261214.md) 中旧 ECDet 原生独占 .90 命中 29 个、WBF 后仅 4/3 个，都是特定旧池的机制证据。

## 4. 外部可借鉴的方法与实现边界

| 方向 | 核查的论文、实现或竞赛报告 | 对本项目的取舍 |
|---|---|---|
| 定位证据 | [IoU-Net，ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.php) 对提议框预测定位可信度。[KL Loss，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.pdf)用预测不确定度投票。[GFLv2，CVPR 2021](https://arxiv.org/abs/2011.12885)以边界分布统计估计质量。 | 应分别问“目标存在吗”和“哪条边更准”。这些方法需要相应观测或头。六列输出中的分类分与跨源散布都不能直接代替它们。 |
| 独立解码、跨源校准 | [MoCaE，TMLR 2024](https://openreview.net/pdf?id=fJEsas1z8J)保留各自后处理，再校准并做 Refining NMS。[实际标定代码](https://github.com/fiveai/MoCaE/blob/main/tools/analysis_tools/model_calibration.py)按类取最大 IoU，可用 isotonic。[复现入口](https://github.com/fiveai/MoCaE)为 `tools/test_ensemble.py`。 | R44 已做逐源校准，RawSoft 53.665 → 校准家族投票 56.875，仍低于 59.801。强锚 TransferCalibratedVote −.10730。最大 IoU 不扣前排重复认领，重做同一标定不能回答条件增量。 |
| 后验与坐标分开 | [ProbEn，ECCV 2022](https://arxiv.org/abs/2104.02904)与[作者代码](https://github.com/Jamie725/Multimodal-Object-Detection-via-Probabilistic-Ensembling)在 `demo/FLIR/demo_probEn.py` 分开设置 score fusion、box fusion。 | 后验乘积需处理共同先验和条件相关性。L 两精度、ORD/CTX、同权重多视图不满足独立证据假设。稀疏 Top-K 也没有完整背景分布。保留分工，拒绝重复相乘。 |
| 关联与抑制 | [ALFA](https://arxiv.org/pdf/1907.06067)用 complete-link 与类别分布相似性约束聚合。[Soft-NMS 源码](https://github.com/bharatsingh430/soft-nms/blob/master/lib/nms/cpu_nms.pyx)按重叠衰减分数。[Learning NMS，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf)让邻居关系参与重复判定。 | 借用一次归属和关系决策，留出同类拥挤场景的无匹配状态。重叠能解释重复风险，不能独立识别哪条几何更准。 |
| 选择整个集合 | [Submodular Object Recognition，CVPR 2014](https://openaccess.thecvf.com/content_cvpr_2014/papers/Zhu_Submodular_Object_Recognition_2014_CVPR_paper.pdf)把区域选择表成设施选址。[多样性提议，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Azadi_Learning_Detection_With_CVPR_2017_paper.pdf)研究质量与多样性的联合选择。 | “多一个框比已有集合多解释多少”比孤立绝对质量更贴近当前问题。区域覆盖、多样性仍是代理，既不等价于 AP，也不自动解决跨图排序。 |
| 评估校准 | [On Calibration of Object Detectors，ECCV 2024 补充材料](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03148-supp.pdf)讨论阈值与定位感知校准。 | 固定 IoU 下的正确概率和连续 IoU 是不同目标。校准误差下降可能完全不改变单源排序，在异构源交叉竞争时才改变输出。 |
| 检测竞赛 | [Open Images 2019 冠军 §4](https://arxiv.org/pdf/2003.07557)分别投票定位、置信度，Auto Ensemble 搜索二叉合并树。[Waymo 2D 第二名 §2.2](https://arxiv.org/pdf/2006.15507)按验证 mAP 贪心合并检测组，候选操作含 NMS、Adj-NMS、加权合并与保留单侧。 | 吸收“先独立解码、组合可以不融合坐标、保留已有输出是合法动作”。其比赛指标、验证资源与模型组均不同。不搬用历史分数，不在暴露的 H600 或榜单搜索二叉树。 |

以上为来源核查，没有运行外部仓库。下述组合及规则是项目研究假设，尚无本项目新 AP。

## 5. 可识别性决定要分开的三个量

对图像、类和候选集合 X，令 h 表示一条目标假设，b 表示可用于它的几何，S 为更早输出的有序框。概念上分开

1. **存在与类别** e(h) 表示假设对应某个真实同类目标的概率。保留原 WBF 支持和 RealCredit 排名作为已验证代理，现有分数未被证明是概率。
2. **条件几何** qₜ(b|h) 表示目标存在且关联正确时 IoU 达 t 的概率。可用相同对象的对照观测比较两个 b，不能从类别概率直接读出。
3. **剩余可得命中** rₜ(b|S) 表示按真实评分顺序，此行还能匹配到未被 S 认领的同类 GT 的概率。它依赖更早的框，且随阈值改变。即便知道它，还须考虑新行造成的后续匹配改变、排序 FP 和挤出的原行。简单相乘 e、q、独立的未命中率通常不成立。

令某条边的观测为目标真值 + 共同偏移 + 族偏移 + 个体误差。只看两源之差，共同偏移消失。保持所有观测固定，把未知真值移向任一边并反向改变共同偏移，备选优劣就能反转。仅当近似零均值、不相关、同一目标且未受条件筛选时，三源差分方差才可粗估个体方差。共用图像、训练数据和选簇本身都破坏条件。R24-B 的三角帽、[ECDet P-Q2](evidence/ecdet-pq2-20261214/README.md) 逐边残差未过门、[SAM23](evidence/sam23-asymmetric-20261214/README.md) 的主框 Oracle +.3354/+.3619 但实际选择 −.0357/−.0135，均提醒另一个见证也可能跟着均值错。

**零训练时只比较相同语义、相同分位的一组几何。** 不混排两源裸分，见证只在同一物体上投相对票，源内分数仅用来解决本源歧义。相对票不是经过校准的 q。若未来另行批准标定，最低数据条件是合法 Train1400 内未见场景、相同源端点与解码路径的联合预测及标签。旧 A700→B700 可验证方法，不能给未在其中出现的 L/CTX 端点直接贴概率。已用 Train1400 训练的整模型在其训练图上的输出也不满足此条件。

将来可按场景交叉拟合三类事件，先做同类存在性，再在已关联目标上按十档有序生存概率估计几何，最后在固定前缀下算真实增量标签。用同图同锚成对差值抵消目标难度，按源族部分共享小样本统计，分母包括无支持、背景和未入席候选。对比裸分、只用同源排名、加入独立见证，报告各源可靠性曲线、Brier、覆盖率与实测总体 AP。只在有共同支持处跨源比较，支持外保留原排序。没有合格标定集就保留未知，本轮不拟合任何头。

## 6. 首选实验 E · 固定主名单，交叉比较被抑制的两份几何

**问题**　在完全相同的输出代价下，能否识别普通框与专家框中更能补足主框的一条？先只测已经过 NMS70、真实信用层和 NMS90 的同类高重叠候选。这样不需要猜哪个查询对应另一次训练的查询，也不会把加票和几何质量混在一起。以下为一次性建议协议，数字沿用现有运算点，执行前冻结，不依据效果调整。

### E1 构造共用菜单

1. 每池固定 **ORDINARY BYPASS** 整份终态为 A，选择普通端点作为无上下文增量的对照。两份端点只沿用同一池真实已评分的 BYPASS 轨迹。每个源只取已入信用层、信用后分数过原 cutoff 且在该源运行中被 NMS90 抑制的原生单框。保留图名、源、原行等价类、类、坐标、原信用、原顺序，不以几何近似恢复来源。
2. 与 A 做**新建的跨运行关联**。仅同类 IoU >.90，取最大 IoU 对应的锚。多个锚并列按 A 的原顺序。每个锚每端点最多一条，冲突按该端点原信用后分数、原序解决，一行不得多用。任一同类 A 框 IoU ≥.98 的备选去除。保留两端都有合法且互异几何的锚。一端无匹配的留给独立集合实验，不填造配对。该关联不能当成历史抑制者的精确 ID。
3. 每锚只创建一个候选位置，分数用 K1 已有的 `0.03 × A锚分`，主框原分和顺序不动。按原顺序把位置附在 A 后，再走原 `submit(...,0)`。分数、类别、顺序与坐标选择无关，合法几何均已检查，因此可先确定哪些位置入席、哪些 A 行被挤出。无保送、无新增容量。保留原链已经执行的 NMS90，末端添加的是显式第二假设，**不再对它执行同一个 .90 抑制**。这是一项新后处理干预。把同样的末端例外给每个对照，不称其为原 S0 原样输出。
4. 前 30 图只做无标签接线、动作规模及资源外推，计入正式 600 图。全量没有有效位置则停在“没有可测动作”。极少数场景有变化时披露场景集中度，不能把无效剂量说成方向不可识别。

### E2 用第三方未被解释的几何选择，不增加票

使用既有 25 路中 RF-native-Final 和 LT Final 两条真实不同族轨迹作见证，固定同一端点身份，排除 ECDet/IRX 家族及同权重副本。它们已经影响过 A，故仅称第三方观测，不假定统计独立。每一族的原生行只可归属一个 A 锚，按同类 IoU ≥.75 的最大者归属，每锚每族取最高源内分，相等取原序。不把相关视图的数量当票。不能核准这两份缓存时停在数据缺口。

对每个已入席位置按正式顺序处理。S 是已确定会留在最终名单且排在该位置之前的主框和已选备选框。对锚 a 的每个见证 w，用同类 S 算已解释的阈值。定义

```text
T = {.50, .55, …, .95}
covered(w,S) = max IoU(w,s) over same-class earlier s in S, default 0
gain(b,w,S) = count{t in T : covered(w,S) < t <= IoU(w,b)}
G(b) = sum over assigned RF and LT witnesses of gain(b,w,S)
choose CONTEXT only if G(C) > G(O), else choose ORDINARY
```

这里的选择取决于**当前名单尚未解释的部分**。例如同类前缀对某见证已达 .91，.94 和 .96 的备选对它分别新增 0 和 1 档。若更早的另一框已达 .96，二者均为 0。见证分数不进入最终排序，不为另一个端点补票。主框本就接近见证时该统计会大量打平，也偏向共识几何。缺少反对共模误差的独立信息是可证伪的主要风险。它用集合覆盖近似同目标关联，拥挤时邻居可能吸走解释量，不能冒充 E05 的一对一匹配。记下有效锚数、平局率、切换数、每个端点独有但无法配对的行和被挤出者。

### E3 最小对照与归因

| 输出 | 与 A 相比的变化 | 用途 |
|---|---|---|
| A | 已归档 ORDINARY BYPASS | 当前真实成本基线 |
| O、C | 每个入席位置均用普通框或均用专家框 | O−A 判简单加框，C−O 判相同位置上的专家坐标 |
| G | 上述见证选择 | **G−A 为实际总体增量**。G−O、G−C 检查逐例决策是否值得。 |
| P | 将 G 的二元选择按同池、同类、相同父框排名十等分组，按 stem 与原序排好后循环移一位，单例不动 | 与 G 完全相同的专家用量和席位代价，打断逐例对应。报告实际打乱比例。 |

四个新输出复用同一组可见候选和分数，A 是额外的现状参照。P 仅作离线反事实，不作为部署选择。若 G 与 O 恒等或 P 无法改变选择，直接复用相同结果，注明不可辨。所有臂对同一图使用相同跨图稳定顺序。不能用两次运行的不同原生身份或单个 GT 的最佳候选填入正式输出。

**判断顺序**　先比较 G 与 A 的总体 AP，再看相对于两种固定来源和等量错配的总体 AP。若胜 A 却无跨来源优势，证据只支持增加备选，保留最简单解释。若胜 P 却不胜 A，方向信息可能存在但不值挤出成本。若 C−O 有利而 G 未胜，支持固定专家用途，无逐例选择证据。若主要是无共同支持，转到 E4 核查独有行，不基于弱阳性放宽关联门。已有两个 H600 池均要报告，异号或区间较宽就保留不确定性，不根据每池事后挑最优规则。

**这一步的外推边界**　O、C、G、P 共用 ORD 产生的锚，未对称地更换所有上游输入。只回答这份主名单上的条件几何价值。不能用 C−O 代替 #197 完整训练效应，也不能把双端点共同入选的条件结论外推到所有独占框。

## 7. 第二项 E4 · 独立集合解码，允许无主框的原生候选

仅当独有行大量落在配对域外、或首项显示保留几何有价值而选择证据很弱时考虑。解决与 E 不同的问题，即先有聚簇或必须配对才可竞争所造成的盲区。**在专家支路完全取消 WBF 聚类和 WBF pre200 准入**，共识支路只读既有 25 路 REF。两支都独立解码，末端才竞争。首轮只考察一个端点 ORD，对照中的 ORD 使用完全相同的原生输入。CTX 的跨端点复核需另行决定。

- **候选域**　复用 ORD 已存 NMS70 后全量合法行，不截单模 Top100。与 REF 同类 IoU ≥.98 的近重去除。允许无重叠的独立候选、同一目标的第二几何和相邻目标，不强制属于某个 WBF 簇。基线 A₀ 为原 25 路 REF，B₀ 用同一 ORD 行按 R16 的 .03×原分直接参加原 cutoff 与 Top100。另列已有 ORD WBF 与 BYPASS 的实际 AP，分清追加流和外部支路。
- **先确定代价**　记录 B₀ 中入席的所有外部行以及被换下的 REF 行。保留该图每类的外部席数和原分数序列，依次重新选择填入这些位置的几何。可选域为全体过同一 .03×原分 cutoff 的该类 ORD 行，不能使用被过滤的低分行。每行最多使用一次。未分到位置的类别没有新增输出。这样允许几何绕开早压缩，同时隔离调分收益。困难是 B₀ 可能低估某类需要的容量。
- **按整个集合分配**　见证仍用 RF、LT 全部原生 NMS 后同类行，各自保留本源的分数与顺序。对每族 f 和每个 t，在已输出的同类前缀 S 与该族见证之间做最大权一对一匹配，仅 IoU≥t 有边。见证权用该图该族同类的逆名次 1/rank，族内总权归一，空族计零。定义 F(S) 为这些匹配权重之和。新位置选择使 F(S∪{b})−F(S) 最大的未用同类候选，平局取原生分高者、再取原序。REF 行按它们的真实位置加入 S，不参与重选。无需全量重排，复用稀疏增广路径。候选没有见证时仍可按原顺序进入空余位置。记录改选前后与所有 REF 的重叠，独立新目标与定位备选分别统计。
- **关键对照**　同样票数和名单长度的 B₀，以及固定每个位置只看 F({b}) 的单框对照。只有实际 mAP 同时支持相对 REF 的增长、相对 B₀ 和单框对照的增量，才把收益归给条件集合选择。若分类归属或分数假设受损，直接停止，不按结果搜索外部配额。可用偏差包括锚已吸收见证、源内排名不等于定位精度、低语义候选可能借用高分位置。
- **为何不同于 HX**　HX 从 WBF pre200 及其成员构造可选集合，25 路观测可含候选自身，并用边际值重新定价进入信用头。E4 的发射者与见证来源分离，独立支路从所有过原生门的行出发，先扣除已解码的 REF 前缀，只分配同类固定分数位置，既可在原 pre200 外取框，也不靠获选框自身证明自己。与七族分层相比，没有先把单族压成一个质心。E4 仍依赖成熟共识主干，不能称为全池去 WBF 结果。

## 8. L 分支及结果分流

[单框旁路合同](https://github.com/luqie0106/multimodal-object-detection/blob/b04bdf9/research/pool_lr_dose/L_FP32_NATIVE_BYPASS_PROPOSAL.md)及 `b9ea8c4` 执行入口限制在原 FULL 已选、多成员、NATIVE 与 FULL 成员完全相同且唯一、仅一条 L 的 WBF 行。在原信用后、NMS90 前换成真实 FULL L 坐标，保留分数与其余行，重新竞争。主差为旁路减 FULL，另报旁路减 NATIVE。[准入回执 b233d75](https://github.com/luqie0106/multimodal-object-detection/blob/b233d75/research/pool_lr_dose/L_FP32_NATIVE_BYPASS_ADMISSION.md)记录该窗口资源拒绝与启动单元校验失败，未产生新旁路评分。它测的是主框替换连同末端竞争，覆盖不到改簇、上游 NMS70 失落或未获原席的机会。

**L 的最低成本辨别实验**　如需进一步区分精度与加框，固定 sealed FULL LB 名单。从同一 E6 的两份 post-Soft-NMS、post-L70 行取共有 flat ID（图名、query、类严格一致）。用同一锚匹配两种坐标，两者均须在同类 [.75,.98) 且均不与原名单近重。按二者对锚 IoU 的较小值从高到低一对一分配，平局按原锚次序、flat ID。固定 .03×锚分和相同挤出身份，比较加 NATIVE 坐标与加 FULL 坐标两份实际名单，以及对原 FULL 的净增量。两者分差只解释共有 ID 的几何精度，不能解释 Soft-NMS 存活集变化。无需重建两套 WBF。若已有单框旁路已给出成本更低且稳定的实际净收益，先保留它，跳过此项。

| 观察 | 后续最省资源的路线 |
|---|---|
| L 旁路胜 FULL 也胜 NATIVE | 保留简单主框替换作为强对照，检验实际换框和连带位移。若 EC 专家未领先，不将 L 的替换规则推广给 EC。 |
| L 胜 FULL 但不胜 NATIVE，或池间异号 | 只能称部分修复或环境依赖。若共同 ID 有足够动作，做上述同分备用对照。无需挑池、改票重。 |
| L 有大量换框但总体持平或下降 | 先看旧 TP 损伤与名单位移。保留均值，转向可同时保留主框的协议。若主要失落在 NMS70 前，另行提议仅用确实保存的 post-Soft-NMS 被抑制行，不能补造坐标。 |
| 任一路旁路无动作、未执行或复现失败 | 分别报告无有效剂量、工程状态或身份缺口。只恢复缺失阶段，不能作为模型负结论。 |
| EC 专家同时胜自身 WBF、普通旁路和 REF | 可优先保留独立专家支路。若 L 同样正向，也要对同一 REF 下两者的联合和单独结果做交互对照，不能加总点值。 |
| **当前 EC 读数** 为专家旁路胜自身 WBF、接近但未胜普通旁路 | 先做 E 的共同支持检验。无论 L 正负，均不能把旁路共有收益记到专家训练。 |
| 若其他合法配对中两个端点均输，或均被旧池覆盖 | 有可见被抑制几何才考虑 E。独立候选在进入 pre200 前被截才优先 E4。若已验证两者皆无总体增量，停止该组缓存的选择研究。 |

这些分流不构成新实验授权。跨端点同 query 编号只有 L 同次前向能使用。ORD 与 CTX 经过不同训练，不允许这种配准。

## 9. 实现入口、预算与停止条件

### 可直接复用的接口

| 用途 | 已核对的分支实现或对象 | 最小增量 |
|---|---|---|
| EC 直接读盘 | `1dca599:research/ecdet_context_expert/bypass_cpu/{experiment,mechanism}.py` 中 `execute / value_layer / sparse` 与 [seal](https://github.com/luqie0106/multimodal-object-detection/blob/1dca599/research/ecdet_context_expert/bypass_cpu/evidence/label-free-seal.json)。TX 项目下 `runs/research/ecdet-x-context-wbf-bypass-20261219a/result/{P2E2,P13E2}-noGT.jsonl.gz` | 逐图读取 `[stem,d]`。端点下 `prediction` 是真实旁路终态，`native` 是源 NMS70 后列表，`BYPASS` 的每条为来源索引集、候选行、成员数、分组状态、pos、入口原因。pos 非空时下标 2/4/5 分别是信用后分、NMS 存活、最终名次。候选行最后一列是初分，不可当信用。无须恢复 WBF 或运行旧服务。 |
| L 对照 | `b9ea8c4:research/pool_lr_dose/flat_ingress.py::native_ingress`，`stage_trace.py::paired_lineage`，`native_box_bypass.py::final_competition` | 复用 `astra-swinl-e6-h600-precision-20261219a-r1` 五端点 bank（SHA 前缀 `1c5ef9c156c7`）和 LB 原输出。备选只需前一个接口及原 FULL 终态，成员归因用后两者核对语义。 |
| 见证、匹配 | `14e1e07:research/mature_replay/joint/core.py` 的 `streams / switch` 和同树 `rank-hx/hx250.py::solve` | 只解析两条需要的原始缓存，复用既有解码与 NMS。E 用分块 IoU 即可。E4 需复用内部增广逻辑并显式插入已固定的前缀行，原求解器按 250 图自由贪心，不能原样当成受限求解器。 |
| 发射与计分 | `4b379ef:research/geometry_backlog/replay/run.py::r16_tail`、`postproc_eval.submit`、`e05_competition_eval.score_competition`、成熟 `core.evaluate / delta` | 沿用原归一化 xywh、类别、有效性、严格 cutoff、同分稳定序及 Top100。封存所有无标签名单后再评分。既有 AP 阵列可用就复用。若只有 BYPASS 点值，直接在其封存终态上补配对统计，不重做推理或融合。 |

准备实施时只需在研究分支增加一个流式选择入口，复用旧评分与场景重采样。旧脚本有模块级资产加载和路径绑定，不把整个历史任务当通用库启动。以上路径来自封存代码与回执，本轮未登录训练机复验当前挂载或空闲资源。

### 建议开销上限，逐项决定

| 工作 | 正式新名单数 | CPU 核分钟 / 活动墙分钟 | RAM / 新盘 | 执行条件 |
|---|---:|---:|---:|---|
| E1–E3 | 最多 4×2，复用 A | 10 / 14 | 4 GiB / 192 MiB | 先做这一项。前 30 图包括在限额内，不另开筛查。 |
| L 共有 ID 同分备选 | 2×2 | 6 / 9 | 4 GiB / 128 MiB | 先取得原单框旁路终态，且仍需区分精度与席位。 |
| E4 独立集合 | 3×2 | 18 / 24 | 4 GiB / 256 MiB | 只在前述分流成立时另议，先核对未配对候选与预估成本。 |

全部 **GPU 0、无拟合、无新前向**。上表是拟议上限，不是实测承诺或已排期总包。锚点为原 EC 旁路全回放 861.05 核秒/2.532 GiB，L 归因 460.70 核秒/3.073 GiB，R16 一次双池尾部重放 17.62 核秒，[旧 rank-hx 八处理](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07/research/mature_replay/RESOURCES.md) 807.22 核秒/2.435 GiB。E 跳过全池回放，E4 只作两族匹配。冷读和有效动作规模尚未量过。用 TX 原 CPU 守卫、重放锁、单物理核单线程、swap 0，不抢 FIFO。首块外推超限或原资源门拒绝即停，保留有效进度，不为拿分缩小样本。

**报告与止损**　每池一次性报完整 12 类 E05、相对原亲本与指定机制对照的差值。沿用 364 场景、seed 20261207、600 次配对重抽，分位区间仅描述固定预测下的不确定性。另列 145/455、每折、按类与十档、实际换框/退席、匹配救回/损伤、重复 FP 和先前无人覆盖目标。GT 仅在名单封存后用于这些指标。禁止把标签生成的事件 ID、最优来源或阈值回写为动作。多个对照不按最大值选配方，区间跨零不写成确定收益或确定无效。

若候选生成正确、有效动作充分、总体 AP 不及原参照，停止该实现。若只胜原参照但不胜同代价简单对照，保留简单机制结论，不增加信用头或训练。若同代价对照有较一致的总体净收益，下一决策是用事先固定的另一个端点或合法未见域确认。绝不因 AP95、Oracle、覆盖或单独一类变化推翻总体裁决。没有自动生产步骤，不复用不匹配的 SAM 提示，也不据此宣称线上提分。
