# 61.7% 之后，先检验整套集成怎样使用原生框

独立科研与工程评审 · 2026-12-16 · 科研冻结 12 月 23 日，比赛截止 12 月 27 日。分支 `research/ap-training-signal-20261216`，基于 `origin/main@f6289452a72cd1396afdca45afb356f7be72dc63`。本文给出历史实测、由汇总表推出的界和两个尚未执行的提案。[实验协议与预算](PROTOCOL.md)可单独送审。**没有新的 AP 实测或榜分预测。**

## 投资结论

**优先花一次单核 CPU 预算，检验在十个 IoU 阈值下对各源检测集合分别做一对一匹配，能否直接产生更好的整张 Top100。** 保留原始候选到做输出决定的最后一步。两个框可以是低阈值下对同一证据的重复，又在高阈值下代表两项不同的可用证据。现在的“单次聚簇 → 均成一框 → 再补少数亲本 → 固定阈值压重”很难保留这种区别。

|优先级|投资对象和正式检验|本阶段资源上限|我的判断|
|---|---|---|---|
|1|从空集构造输出，完全绕过 WBF、信用头和末端 NMS。先用固定 F/R/D 测加入 F 的净作用及同输入整池 AP，再按锁死的同一算法审计成熟 25 流|开发 20 CPU 核分，另批成熟审计 60 核分。训练、前向、GPU 都为 0|最值得先证伪。能用现成资产检验是否换一种关联和竞争方式就能利用已有信息。风险是丢失平均降噪、跨图分数变差和重复误报|
|2|ECDet-X 在编码器三层用训练期稠密正样本辅助定位，推理丢弃支路。固定替换 F，分别测旧集成和第 1 项对新证据的利用|仅备选，一次 A700 训练及导出 ≤165 GPU 分钟，若需另训对照就暂停|能改变实际形成的检测而无需更重的推理。没有证据证明它当前优于一次便宜的 RF 复现，不抢夜间窗口|

第一项失败也不说明第二项无价值。若原分数不可靠、多个源共错，集合匹配也可能大幅输给均值。若只够做一件事，做第一项的开发对照，**不在看到结果后调整权重、阈值、席位或增加补救臂**。

## 一、分别量化信息生成、冗余和兑现

### 1. 有哪些新信息真的出现过

“独有”要指定比较集合。相对单个强模型、相对其他所有家族、相对已交付的名单，答案不同。下文 pp 均为 mAP 或 AP 的绝对百分点。

- **单模弱也可提供有用定位。** [R20 原始记录](https://github.com/luqie0106/multimodal-object-detection/blob/29baa92/research/r20_lgf/evidence/da-accept/README.md)中，B700 的 D_A 36.5700%，F_A 42.0728%。各截 Top100 后按同类最大 IoU，D 有 260 个 F 未达 .90 的 GT，其中 255 个 F 已达 .50。这里新增的主要是更准的位置，尚未排除第三族 RF 的覆盖。
- **成熟异构池中也有独有信息。** [25 路、7 族原始统计 D1–D3](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa/research/geo_expert_oracle/README.md)在 4,028 个 GT 上，.75/.90/.95 仅一族达标分别为 236/508/360，多族达标 3,541/1,754/789。以 .90 为例，YOLO 243、DEIMv2 95、D-FINE 系 59、LT 35、ECDet 29、RF 27、RT 20。YOLO 有 12 视图，机会不等，不能据此给它增权。这里只统计候选可达性，一个框可能覆盖两个 GT。
- **对象发现仍有空间，但不宜再买一次单末席。** [R25-A](https://github.com/luqie0106/multimodal-object-detection/blob/3100475/research/r25_a/RESULT.md)里 P13E2 的 .50 贪心和最大匹配都是 3,899，整个扩展原生集合并入后最大匹配可到 4,015。129 个漏检中有 107 个原名单无同类边而扩展集合有，另 9 个已有边但容量受限。固定一末席的放松界只有 +.069009 pp，主动查询没有找回 12 个连异类边都没有的目标。全名单竞争与单末席交换有实质差别。

### 2. 冗余与损失可以同时很大

用 [S-PAIR 已归档汇总](https://github.com/luqie0106/multimodal-object-detection/blob/a189a5d/research/practical_ap/S_PAIR_RESULT.md)核算，不接手其逐条归因。H₁ 的 .90 正式匹配中，两条 IR 轨迹 I/J 共同命中 447，I 独有 87，J 独有 109。相对 J，I 的 87 项中已有 43 项被 P(J) 兑现，剩下 44 项里配对池只兑现 5 项，**条件保留率 11.4%**。反向 109 项中 43 项已覆盖，余 66 项兑现 8 项，**12.1%**。这些是终点配对事件，不能给剩下的每一项指定损失阶段。

即便只问正式 GT 变化，P(S) 对 P(J) 在 .90 救 18、伤 25，在 .95 救 9、伤 4。S 单流比 J 高 .260683 pp，P(S) 却低 .151278 pp [−1.053621,+.337961]。前者包含源内合并收益，后者还包含与另两族的竞争。不能用“5 次保留”替代“18 次全池救回”，也不能靠 .95 的正数宣布胜出。

**一条可由旧表直接推出的新约束。** 即使所有单族独有覆盖都在末端丢失，P13E2 的 .90 初始覆盖中最终失去的 932 项，仍至少有 **932−508=424 项原来有多族覆盖**。.95 同理至少 **690−360=330**。按聚簇输入到平均后这个更早的截面，下界分别为 **982−508=474、703−360=343**。[D12](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa/research/geo_expert_oracle/evidence/D12.json) 在 P2E2 侧生成，和 P13E2 共用 25 路坐标与准入，只改变 R45 两个流的权重 2/2→4/4。核对 D3 三档从流策略后到聚簇输入均为零新增、零丢失，故可在同一 GT 总体上用这个分区作界。两个截面不相加。多族覆盖不保证达到同一档的坐标会留下。只保护孤立票，会漏掉相当多可检查的损失。上述下界不提供精确交集、因果比例或可恢复 AP。

### 3. 哪一步丢失得最多

下表从 [D3 结构化实测](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa/research/geo_expert_oracle/evidence/P13E2.json)摘取。每格为有至少一个同类达标框的 GT 数。无 Full 的 P13E2，权重 42.5，SAM 前。**不是线上 61.7% 的逐图统计**。

|阶段|候选行|.75|.90|.95|
|---|---:|---:|---:|---:|
|成员各自策略后|4,441,054|3,777|2,262|1,149|
|进入聚簇，仍保留各成员坐标|4,439,277|3,777|2,262|1,149|
|每簇压成加权坐标|3,356,364|3,486|1,288|455|
|合法及分数过滤|695,886|3,358|1,282|455|
|融合流前 200|119,522|3,192|1,275|454|
|C4、Best 补入并去重，信用重排不动位置|402,810|3,399|1,571|642|
|质量 NMS90|328,583|3,349|1,379|475|
|输出分数过滤|240,744|3,347|1,378|475|
|Top100|59,968|3,227|1,346|470|

- **同一 GT 的留存**要扣掉新出现的覆盖。.90 的 WBF 阶段丢 982、救 8，原覆盖留 1,280/2,262=56.6%。最终丢 932、另救 16，留 1,330/2,262=58.8%。.95 平均后留 446/1,149=38.8%，最终留 459/1,149=39.9%。.75 最终留 3,224/3,777=85.4%。新覆盖包括均值创造的更好位置和后续补框，替代方案也必须为失去它们付费。
- **最后一次消失**按 .90/.95 分列，聚簇均值阶段 705/521，质量 NMS 190/166，Top100 24/3，余下过滤及前 200。分数改变压重赢家和截断资格，无法单从此表分出纯分数因果。平均时的错误关联与平均本身也耦合。仅 17/9 个当步全局丢失 GT 带异目标混入标记，标记会漏报，不能断言匈牙利重关联即可解决。
- **真正按单流身份追踪**，[R18 E0](../../docs/MMD_Round18_E0_20261214.md)的 ECDet 独占 .90 从 29 到均值后 3、扩展后 2、最终同簇正式 TP 1，.95 从 20 到 0，.50 起点为 0。另一 [V36 链路](https://github.com/luqie0106/multimodal-object-detection/blob/6f977d1/docs/MMD_fusion_high_iou_trace_20261210.md)的 .90 也从成员策略后 2,283 到平均后 1,286，补入后 1,559，NMS 后 1,373。[旧 FullLocal-A](../../docs/MMD_R29_execution_report.md)的 .90/.95 新覆盖 13/11，额外加入后最终 0/0。这些池共享数据和部分亲本，支持“反复出现的结构性压缩”，不能当独立重复或证明 WBF 对净 AP 有害。
- **保护均值也是必要的。** 严格覆盖的分母用了数百万次尝试。取并集会带来大量 FP。原池的质量头、去重、均值都可能在早排位净受益。R24-B 中 C4 只移除独有席位再补足就损失 .1037 pp。单一硬选择、取消全部抑制或无限保留备选都缺乏支持。

## 二、历史排重与停止边界

使用 12 月 15–16 日研究分支的轮次。旧主仓同号工作单独标明。表中 `提交:路径` 可用 `git show` 复查，路径相对 `research/`，同目录保留协议、代码和结果。各行是已归档结果，未重跑。

|轮次与证据入口|已经改变过什么，结果约束了什么|
|---|---|
|R19 `f29a251:r19_lf_e0/RESULT.md`|ECDet 单族 L5 比 NATIVE AUC +.001662，固定预算少误降 2 个 TP。原 AUC .984225 令 +.020 门不可达，未测池 AP。不能据此封死跨源信号。|
|R20 `29baa92:r20_lgf/{FREEZE,RESULT}.md`|固定 WBF 簇逐边学习，静态 W1 +.12152 pp 区间跨零，W3 −.15120、W4 −.42024。W4 已有关系网络，且近硬选可表示。再换注意力或沿边权不新。|
|R21 `c83ac6e:r21_fusion_design/{README,RESULT,DETGAIN_REVIEW}.md`|按完整 AP 反事实监督每图类最多一次原位换框，−.04079 pp。精确知道训练集上动作效用不保证能预测它。|
|R22 `195952e:r22_kiro/{rank.py,evidence/verdict.json}`，`adaae58/a9bd8ed/2beed00` 同目录 h1/h2/h3_screen|初序十档 TP 比例作信用，49 列、五折 HGB 与原分几何平均。B +.656330，坐标及净命中数不变。同三弱端 H1 +.700813，成熟三端 H2 +.218296 [−.025937,+.611580]，P13E2+HS 固定席并联 +.044242、替换 −.307530，Real 无 SAM 压力 +.072595。不能把弱池排序优势视作新增定位。|
|R23 `a6d9bb4:r23_a/RESULT.md`、`f13d54b:r23_b/{PROTOCOL,RESULT}.md`|差模分层、图内秩见证、两席四态、共模校正。秩臂 +.38116 未胜强对照，123 个菜单有 AP 交互却无场景存在联合先知正遗憾。只挪首末两行和重新学习信用均不投。|
|R24 `15d06dc:r24_a/RESULT.md`、`0ecce69:r24_b/{RESULT,TABLES}.md`|S0 八动作放松 +.091772，提示 Q −.435648。K1 的 FULL/GEO/SCORE/RECALL/SET 不可相加，F 在 B 的 FULL/GEO +2.023/+.354，在成熟代理 +.1832/+.0228。R7 同时参与见证和融合，不能把 FULL +1.5948 归给 IR。共同支持里同架构跨数据相关 .7142 高于异架构同数据 .6324，K2 取消。|
|R25-A `3100475:r25_a/{RESULT,B1_RESULT,C0_RESULT}.md`、`6f25695:r25_a/transfer/{RESULT,production/RESULT}.md`|提示隐状态提高存在性读出，B1 在 B 得 44.312092%，比 R22 +.354457 pp，拆头独立贡献仍不确定。强池 B1-T −.022113。生产准入缺三路精确折模型候选，不能拿同名成熟模型补齐。|
|R25-B `e7fb465:r25_b/{PROTOCOL,RESULT}.md`|SET-F +.06623，镜像也 +.04338。DIST−SCALE 仅 +.00248 pp（12 类），FDR 逐边分布未校准为联合后验。MH-2 未执行，不能称失败。|
|R26-A [原协议](https://github.com/LouisLu010/multimodal-object-detection/blob/fcf7dd2e371e6982f0c4a50aaa7bfa1bc1b86042/research/kiro/r26a/PROTOCOL.md)，`4af3308:r26_a_cfmrc/RESULT.md`、`c9cc6ba:r26_a_dai/RESULT.md`|冻结 F_A，在 stride16 融合图注入模态残差，四臂各 5,040 更新。真实 IR 对 RGB −.475245，种子差 1.428504，黑输入依赖 +.069945 pp。DAI 前 1% 行占 k10 权重 87.17%，存在性有信号，决策稀释和样本量未定。|
|R26-B `4a7e6d9:r26_b/{PROTOCOL,R26B_CLOSEOUT,S3_RESULT,S4_RESULT,ASSETS}.md`|H2−H1 配对 −.482517 [−.995874,−.089443]，同时换了多个端点。B1-T .95 的 469 个赢家不变，净修复 11,971 排序对仍因精度包络 −.378023 pp。末端旧信用置恒等后新分支仍 −.079874，交互 J +.057761 区间跨零。不能推断旧信用是唯一阻碍，也未检验取消前段竞争。|
|R27–28 `de973b9:r27/RESULT.md`、`d82d091:r28/RESULT.md`|方向 54.49% 但外推 −.00494 pp，实质越界仅 1 场景。JOINT 对 ADD −.00070 pp，翻动局部效用只在 12 个场景。停止符号、剂量和对边组合。|
|R29–31 `1614078:r29…r31/PROTOCOL.md、RESULT.md`|命中敏感席增加却 −.19113 pp，隐状态 PAIR +.05072 区间跨零，连续阈值积分仅 +.02562。八动作先知 +2.16356，宽区间内可达 +2.15511。动作空间、定位敏感性和可提前识别的收益不同。|
|R32–34 `1614078:r32…r34/PROTOCOL.md、RESULT.md`|格点改善平均 IoU 却 −.28341 pp。同图跨物体对换优势 +.06322，损伤超门。PAIR 跨图非加性仅 +.00207，不能据此投全局 AP 定价器。[六轮总索引](https://github.com/luqie0106/multimodal-object-detection/blob/1614078/research/r29/README.md)。|
|S-PAIR `a189a5d:practical_ap/{SEED_PROTOCOL,REUSE,S_PAIR_RESULT}.md`|同槽先配对平均，余项半分、NMS，再入三族。已有互补与负的整池读数。本案不复审其独有样本，不训练第二种子。|

### 与已有整合范式的区别

1. [旧 R16](../../docs/MMD_R16_astra_research.md)的 complete-link 和逐来源 Hungarian 都先定对象再均框，六臂未胜。旧 [R29 的换槽](../../docs/MMD_R29_supplement_review.md)与 [R42 家族预算](../../docs/MMD_R42_C3_family_budget.md)也没有解决利用率。这里没有先后加入的固定对象簇，**每个阈值的证据归属可随完整输出集合重新匹配**。
2. [旧原框质量选择](../../docs/MMD_R24_execution_handoff.md)、[几何专家](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa/research/geo_expert_oracle/README.md)、R20/21/27–34 都有原簇、原位或局部动作限制。新方案允许某一传统簇贡献零、一或多个输出，所有类别争同一个 100 框预算，不能依附在旧 Top100 后运行。
3. [R44](../../docs/MMD_R44_open_fusion.md)已经试过原生 Soft-NMS、校准、局部投票和家族封顶，其中家族投票仍落后旧基准 2.925595 pp，混合也负。新方案没有逐对降分函数或单一 IoU 冲突图。输出占用的是同源同档观测的匹配容量。若去掉这项容量约束也一样好，就没有理由声称解决了重复支持。
4. [HG1](../../docs/evidence/kiro-round10-hg1-20261213/README.md)在 P13E2 的 HS 对无对冲 +.1221 pp，说明少量多假设可兑现。[历史亲本替代](../../docs/evidence/kiro-round10-hg1-20261213/followup/report.md)、[SAM 3](../../docs/evidence/kiro-round14-s3-20261214/README.md)、R23-B、R25-B 都限制了备选生成、主次关系或分数。新方案没有主框豁免、备用分数、免费尾席或低分复制。
5. [开放研究](https://github.com/luqie0106/multimodal-object-detection/blob/9f491e61/research/open_paradigms_20261215/README.md)早已提出有序集合和联合后验。[R22](https://github.com/luqie0106/multimodal-object-detection/blob/195952e/research/r22_kiro/rank.py)也有已用见证。这里的新增工作是把**各源各档可重新指派的匹配价值直接作为从空集生成名单的目标**，不用已知前缀或训练后验。推理输出都是原框，有分数，故仍须用同候选、同初始分、无动态占用的对照排除单纯原框重排。没有宣称理论首创。
6. 最接近的是 [R25-A §A1](https://github.com/luqie0106/multimodal-object-detection/blob/3100475/research/r25_a/PROTOCOL.md) 未解锁的剩余证据规则。它在固定前缀上，以单个见证的连续 IoU 增量乘原分，每源取最大、跨源取次大来防自证，只争最后一席。新方案允许孤立源出席，代价是自证误报风险。关键变化是从第一席起对全体输出重算可同时成立的匹配。例如一个框同时接近同源的两个观测，按各自最大 IoU 会把两者都算成已覆盖。一对一匹配最多消费其中一项，第二个框才有机会通过重指派解释另一项。这个区别无需改变坐标或训练信用头。

## 三、生产价值与文献筛选

已核对[原 Full 配方](../../docs/evidence/full-production-20261213/fusion-frozen-plan.json)、[IRX1400 线上回执](../../docs/evidence/r12-irx-20261213/production/online.json)、[IRX Full50 回执](../../docs/evidence/irx-full50-20261214/production/online.json)。保护锚为 P13-swap3、RF Full×4、C4 Full×4（含原生补框路径）、R34 Full×4，Train1400 IRX Real Final50 替 ECDetFull×2，总权 46.5。WBF 后前 200 和 C4/Best、TransferExpanded 32 列、NMS90、Top100，再 SAM33、Agree20、HS .03 竞争同一上限。原 Real+HS ZIP SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。35k 与 50k Real+HS、两款 Zero+HS 都报 61.7%，Full50 Real 无 HS 的回执为 null。只确认资产和显示分，不用榜分设计或选择方案。

|外部先例与核对结果|工程判断|
|---|---|
|[Murota §3, 式 3.26](https://www.mechanism-design.org/arch/v001-1/p_05.pdf)给出指派价值的离散凹性。可用零权虚拟匹配表示未使用的输出。|这是数学工具，无检测权重、训练成本或 AP 结论。本案的十档组合与推理解码需自行实现。|
|[MoCaE 论文](https://arxiv.org/abs/2309.14976)与[官方代码](https://github.com/fiveai/MoCaE)，COCO test-dev 65.1 AP 为整套系统。可复用缓存拟合校准器，官方依赖 MMDetection，[新增代码 CC BY-NC-SA 4.0](https://github.com/fiveai/MoCaE/blob/main/LICENSE)。|项目 R44 已做近邻实测，约 229 万候选、110 个校准器、57.156 秒。保留分数尺度风险，不重做校准投票，不引入外部预测。|
|[RefineBox 训练时长对照，PDF 第 7 页](https://arxiv.org/pdf/2307.11828#page=7)中 Conditional-DETR-R50 50 轮 AP/AP75 为 41.0/43.4，额外 12 轮精修为 43.5/46.8，直接 108 轮 43.0/45.7。[官方 Apache-2.0 实现](https://github.com/YiqunChen1999/RefineBox)给出 8 GPU Detectron2 路径。|有较高 IoU 的真实证据，缺 ECDet/FDR、.90/.95、8GB 和池增量证据。需多层视觉特征与新训练。与旧 ROI 精修不同，但重回局部定位，比赛期不立项。|
|[RT-DETRv3 表 4](https://arxiv.org/pdf/2409.08475#page=8)在 R18 上仅加 CNN 一对多支路，COCO AP 46.5→47.4，全套 48.1。消融 4×A100、总批 64。官方 [Apache-2.0 Paddle 实现](https://github.com/clxia12/RT-DETRv3) R18 列 6×，即 72 轮，[配置](https://github.com/clxia12/RT-DETRv3/blob/main/configs/rtdetrv3/rtdetrv3_r18vd_6x_coco.yml)含 PPYOLOEHead。|只借用训练期稠密监督机制。未证明 .95 增益。备选用 PyTorch 原生算子和 [FCOS 的点到边表示](https://github.com/tianzhi0549/FCOS)，不移植 Paddle。FCOS 官方 R50 1× minival 38.7 AP，8 V100 示例只说明整机成本，不能当支路效果。|
|[EdgeCrafter 官方](https://github.com/Intellindust-AI-Lab/EdgeCrafter) ECDet-X O365 在 640 报 59.9。[固定源码](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py)与[现有配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet.yml)已有 MAL、GIoU、FGL、DDF、DN，检测配方未启 mask loss。|沿用已存官方 O365→COCO 检测器，不引入外部数据、教师或权重。按[原项目许可核查](../../docs/MMD_ECDet_X_migration_admission_20261209.md)限非商业研究，代码许可与[赛规](../../docs/COMPETITION_REQUIREMENTS.md)对预训练的认可分开，后者需确认。|

旧 [Co-DETR 评估](../../docs/MMD_R37_novel_research.md)已提密集辅助赋值。此处只保留一条可与历史 A700 完整时钟配对、无需第二套训练框架的改动。没有发现可用现有权重、在一晚内有更好可证伪性的全新独立检测器。现有 D-FINE、DEIM 系、RF、RT、LT、YOLO、ECDet 已覆盖多种骨干和训练范式，[损失与深度审查](../../docs/evidence/mmd-training-gh-20261213/README.md)及[历史资产复用](../../docs/MMD_history_asset_reuse_20261213.md)也不支持直接再做高 IoU 加权、KD 续训或深度小残差。

对并行工作的判断是，现有 IRX 同槽试验仍是便宜的比赛工程机会，难以分离两条相关训练轨迹。V-STRIP 能检验真实局部观测，但不能恢复已在上游丢弃的候选。S-PAIR 的损失归因有用，已足够支持一次不同架构的对照。第二种子可评价随机性，不能独自回答新信息被哪里消耗。四项均由原负责人处理，本案不复开、不排队。
