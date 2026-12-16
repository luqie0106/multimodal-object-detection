# 先换监督，再换模型：MMD 赛程最后一周的独立路线判断

**2026-12-16 18:20 北京时间的决策截面 · 独立冻结稿，非执行授权。** 依据 [main@f6289452 的项目约束](../../AGENTS.md)、[赛题说明](../../docs/COMPETITION_REQUIREMENTS.md)和已完结材料；未接触同期独立调研、未交叉审稿。只读原回执、训练与评测源码、天选文件清单及公开论文；没有新训练、推理、拟合、重评、重采样、实验性数据统计或队列变更。没有读取 Test1000 样本或预测，没拿 H600 做方案搜索。下文所有实验数字均为历史结果，新的比例为已发表计数的算术推论，不是一次新跑分。

## 先给决策

- **今晚没有证据更强、已可执行的替代长训。** 保持 Dense A700 → 若仍无获批更优替代则探索性 RF Full。两者仍须等负责人明确“今日收工”和各自工程准入。Dense 只过了静态覆盖；RF 的科研结论仍是 STOP，Full 是已获条件批准的比赛投资例外，绝不是改门晋级。
- **下一笔小额投资，优先识别模型实际上从哪些场景学习。** 同一个场景组占 A700 中 light 的 **492/573**、car 的 **467/622**。样本多不等于见过很多种背景；另一方面，按每批实例数归一化可能已经部分抵消它。先查实际损失系数，若已消掉大半偏斜，就不训练。若没有，只换类内正监督的来源分配，所有图都保留。
- **下一笔定位投资，换问题本身。** 用训练图上的框提示分割器教检测器区分“框内哪些是物体、哪些是背景”，而不是用掩码极值再修一次框。消融对象是实例内的像素对应关系；推理网络、候选数、配方均不加东西。两项都从原母体独立起跑，不互相叠加。
- 当前 **61.7% 对 65.6%** 是队长提供的显示值，差 **3.9 pp**。不知道榜首训练、预算与资格细节。没有现成实证支持在 12/23 前稳定填平这个差距。两条小实验的价值在于快且能被否决，不是能预测的大涨幅。12/23 冻结研究，12/27 23:59 前还要完成平台和报告交付。

## 一、缺口分两段：普遍的定位问题 + 集中的前景误判

| 问题 | 从已有结果能确认什么 | 不能据此认定什么 |
|---|---|---|
| 候选生成 | [R25-A A0](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/RESULT.md)：旧 P13E2，4,028 GT；.50 的最终正式匹配 3,899，最终∪已审计原生扩展的同类最大一一匹配 **4,015**；.90 却是 **1,339→2,307**。即使放开预算和选择，严格档仍缺 1,721，现有框也有 968 个匹配差额。 | 不是“只缺 13 个目标”，更不是 968 个都能拿回来。预算、关联、排序、定位都变了。四路固定末席理想界只 +.069009 pp；[新增查询 C32](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/C0_RESULT.md)对连异类边都无的 12 个救回 0。反对继续广撒查询，不是否定所有新信息。 |
| 定位 | [双池误差分解](https://github.com/luqie0106/multimodal-object-detection/blob/319305d8d8a6ce59ea0aa836ad6ccdf6a49674fd/research/pool_error_label_noise_20261212/README.md)：P13E2 AP50/75/90/95 为 85.154/65.518/28.560/9.820；.90 未匹配中 **1,483/1,850** 个中等目标未中，约占全部缺口 55%。定位 FP 降尾 +4.398 pp；给所有同类 .50 命中直接抄 GT 坐标 +24.779 pp。 | 前者需要知道每档 TP；后者几乎把问题解答给了模型。均不可部署，不能相加，也没有证明标注可靠到 .95。只追极小物体会错过最大的绝对缺口。 |
| 类别与存在性 | 同一 P13E2 的错类 FP 降尾 +.262 pp，背景 FP 降尾 +2.676 pp。light 和 sign 的单类背景降尾对 AP50 分别 +13.08/+10.62 pp。单纯近义类重分类不是首位。 | “背景”只指相对原标签无足够重叠，可能是漏标、语义定义或检测器犯错。没有理由把它们一律作为负样本挖掘，更不能根据答案来改图。 |
| 数据质量 | [R5](../../docs/MMD_R5_independent_research_codex.md) 记录训练侧一个精确重复、300 个角出界。天选 ECDet 的 CocoDetection 先裁框；[评分器](../../e05_competition_eval.py)保留原标签坐标。近静止复核仅 27 对、7 场景，.90 两框互通过 14 对，双池分别有 8/6 次换标翻转。 | 问题确实存在，但角出界不等于错标；样本不足以估计噪声率或“数据天花板”。不改 GT，不做伪标签回灌。 |
| 集成 | [R18 E0](../../docs/MMD_Round18_E0_20261214.md)：人为把 ECDet 匹配边向真值收缩 25%，单模 +6.347 pp，P13E2 仅 +.234 pp。真实的新开发例子：[G 里的普通对照 C](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/G_PAIRED_RESULT.md)单模 +.674056 pp，三族池仅 +.007192。 | 单槽的改善很容易在强池消失；衰减不是固定换算系数。既不能只优化单模，又不能把全部问题归于融合。 |

**我的解释：** 现阶段缺的不是更多“可能正确的位置”，而是**跨场景仍能识别这个东西、并学到它到底占了多少像素的原生检测器**。H600 旧池只能说明历史瓶颈；表里的绝对量不外推到含 Full、SAM、HS 的 61.7 包。B700 是反复看的开发域，和 H600 的绝对分不能作阶段差。

## 二、一个会改变投资判断的训练分布事实

1. [R4 固定场景表](../../docs/MMD_R4A_quality_geometry_plan.md)的指纹为 `2f81b016…9deb2`。[R5 同组账本](../../docs/MMD_R5_independent_research_codex.md#L83)指出 Train1400 的**同一组**含 492 个 light 和 467 个 car。[C-3R](../../docs/evidence/c3r-20261214/README.md) 的本地分组实现 `3e8489a:research/c3r/prepare.py`（所查远端未找到该 SHA）按完整组拆 A/B。天选 `runs/research/c3r-20261214a/split.json` 的 source 与上面全串一致；[历史身份](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/train.py#L12-L34)固定该收据为 `d17a87e5…6f2d3`。
2. [B700 总共只有 470 个 light](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/evidence/a.json)。因为 492 > 470，这组只能在 A。不是根据 AP 反猜。按原 split.json 的同类计数：

|类别|A700 GT / 场景|该组 / A|A 其余 GT / 场景|B700 GT / 场景|B700 W0 AP50 / mAP|
|---|---:|---:|---:|---:|---:|
|light|573 / 50|492 / 573 ≈ **85.9%**|81 / 49|470 / 86|43.36 / 24.10|
|car|622 / 51|467 / 622 ≈ **75.1%**|155 / 50|510 / 67|84.63 / 51.15|
|sign|266 / 90|不推断|不推断|325 / 93|43.52 / 27.45|
|tricycle|7 / 6|不推断|不推断|8 / 3|91.58 / 69.61|

来源：[W0/P0 逐类回执](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/evidence/score-recovery-result.json#L1304-L1528)。三轮车仅三组，单类高分不稳。**car 同样集中却不弱，sign 同样弱却没有这条集中度证据**，所以不是看到“集中”就宣布成因。大组还是视觉与文件名保守并组，不是同一背景已被逐张证明。B700 不包含该组，无法估计损伤该场景的代价。[R30 §4](../../docs/MMD_R30_astra_research.md)中 Train1400 这组占比已降至 47.2% / 41.3%；H600 有 455/600 图与训练共享场景。B 的正收益有特别大的迁移风险。

3. [R7 §4.3](../../docs/MMD_R7_independent_research_claude.md)提出过整场景降采样，当时以泛化未知、易伤同场景和成本为由暂缓。现在的新增条件是：**已知 A 的极端集中、已有带顺序的普通短训对照、可不改任何图和任何其他类的训练频率。** 不是重复 RFS，也不对稀类额外采样。关于群体偏移，可参照 [Sagawa 等人的 Group DRO](https://arxiv.org/abs/1911.08731) 对训练与最差组泛化不等价的结论；下文不是复刻 DRO，不借用论文增幅。

### 另一个容易误读的因素：静态有监督，不等于增强后仍有同样的监督

已读天选 `ecdet_x_migration_20261209/source-guarded-04/ecdetseg/engine`、`c3r-20261214a/formal` 和 `.r45-envs/ltdetr` 实际指向的 torchvision 0.22.1+cu128 文件：

- [ECDet 有效配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd.yml)及[50 轮覆盖](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml)，`data/transforms/container.py:79–101`、`mosaic.py:42–69,136–149`：epoch 0–23 用 Mosaic，主图加缓存有放回抽三张，统一 ±10° 旋转，和 IoU crop 互斥；24–47 才有 ZoomOut / p=.8 的 IoU crop 路径，48–49 关闭强增强。不能按原图计数直接等同全部 50 轮的监督剂量。
- torchvision v2 `functional/_geometry.py:793–847` 对旋转框取四角的轴对齐外包矩形，`_geometry.py:1182–1209` 对随机裁片内仍可见而中心落在外面的框置零，后续 Sanitize 删除。前者对非矩形物体可能偏松，后者可能留下未监督碎片；两者都是**标准增强的条件风险，不是已证实 bug**。[Kalra 等，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Kalra_Towards_Rotation_Invariance_in_Object_Detection_ICCV_2021_paper.pdf)说明旋转后标签存在形状歧义，不能借其旋转测试成绩推断本赛分数。不新增角度或裁片实验。
- [C3 的 25% 裁片训练](../../docs/MMD_R38_Round8_production_decision.md)已用 15.92 小时，V16 加入后 AP90/95 虽正，总分 −.135818 pp，同源 log 宽/高残差相关 .833/.806。这反对再赌原样尺度增强，不反对真的换监督信号。

## 三、换一个名字的检测器，未必换来一种错误

**哪些家族才值得留？** [R24-B K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md)中 3,447 个共同命中 GT 的六流比较：同架构部分换训练数据与异构同数据的残差相关分别 .7142 和 .6324，差 .0817 [.0585,.1051]。这是架构、训练成熟度和样本混杂的关联。B700 三族共同入簇 3,357 例里共模分量约 95%，**不等于 95% 不可学或都是标签错**。小池→大池的五种边际排序只传了 1/5，稳健十类 0/5。

| 家族或操作 | 信息来源及据此作出的取舍 |
|---|---|
| C4、ECDet、DEIMv2 | C4 的 HGNetv2-B5 与 ECDet 的小 ViT 有骨干差异，也有 O365→COCO 检测迁移；三个路线又共享相近的 L1/GIoU、细粒度分布和质量目标，[实际损失核查](../../docs/evidence/mmd-training-gh-20261213/README.md)与 [D-FINE](https://arxiv.org/abs/2410.13842)。保留 C4，因为旧成熟池独席召回损失 +.1037 [.044,.150] pp；不是因为多一个 X。ECDet 保留作便宜、能直接动训练的实验台；不再仅靠续轮或同族换大小。 |
| RF Medium、LT-DETR、YOLO / RT | RF 的补齐输入、IA-BCE，与 LT 的 VFL 及既有密集检测路径，确实改变了采样、监督或决策。小池删 RF 代价 +1.346 pp，旧大池仅 +.1766；LT 旧大池 +.1829。第一枚有价值不意味着第二枚等值。真正不同的两阶段 [Cascade e26](../../docs/MMD_R22_codex_research.md) 也曾使 V10 −.4690 pp：单模只有 40.13%，异构不能补偿过弱的底座，不能推及所有两阶段。 |
| IR 与 Depth | R7 全删损失 +1.5948 pp，但兼有信用见证和直接入池两种角色，不能归因于 IR。保留 R6/R7 和原 IRX 生产能力。[IRX](../../docs/evidence/r12-irx-20261213/README.md) Real 57.0991，Zero 57.3320，Shuffle 57.3620；[CF-MRC](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/RESULT.md)输入净增益 +.069945 pp 未过门。[P1 校正版](../../docs/MMD_P1_confound_correction_20261209.md)和[深度位置置乱](../../docs/evidence/mmd-training-gh-20261213/README.md)也未证实稳定条件增量。故不再为同一 RGB 强干线重建一个低信号旁路；不把“置零等分”写成两套预测相等。 |
| 教师与预训练 | [KD](../../docs/MMD_heterogeneous_response_distillation_20261209.md) 用 GT 作异构教师查询身份桥，非简单伪框。[KD-e10](../../docs/evidence/mmd-next-stage-20261213/kd-e10-result/README.md) 对等步普通单模 −.01784、双池 +.01348/+.02378 pp，但对未续训母体双池 −.11081/−.02196；[比赛](../../docs/evidence/kd-e10-production-20261213/online.json)未超过对应显示值。[教师匹配](https://github.com/luqie0106/multimodal-object-detection/blob/6f977d1838e4df3c0c98a95f7f303674dd0c5918/docs/MMD_teacher_matching_opportunity_20261210.md)中 374/3,622 个教师明显占优，却只有 7 个近代价备选、全局改配 0。**这排除了当前响应续训和末层近代价改配的投资理由，不排除改教不同任务。** 目前没有一个合规性、权重接入、同池互补、单卡时钟四项都比现有资产强的新下载项。 |

**若从头只留一半：** 按 [20 路基底](../r38_round8/production_sources.json) + [3 个上下文、2 个 LT、1 个替换槽](../../docs/evidence/full-production-20261213/fusion-frozen-plan.json)及[IRX 槽](../../docs/evidence/r12-irx-20261213/production/README.md)计算，共 26 个 WBF 输入，并非 26 个独立模型。我会保留 13 路：B2LongFull-1024、R1Full-1280；RT、RF Full、W；R6、R7、R34；C3、Best1280、C4 Full；LT Final、IRX Real。撤掉其余十个 YOLO 视图、旧 DEIM-L、旧 XFinal 和 LT Best。保留 C4 与 Best 原生路径、信用见证、SAM33/Agree20/HS 作为已有效的功能；它们不是新增亲本。**这是重建时的人力排序，不是当前生产包的删减建议。** 相同名字的 Best 不是同一来源。更改成员会改变信用头输入分布与相对预算，不能无验证裁掉 13 路；本周保留完整 61.7 台账和原包。

**本周不重开** [R29 动作选择](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/RESULT.md)、[V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md)、[RF 相位 P0](https://github.com/luqie0106/multimodal-object-detection/blob/8c0ca70d68d778c6141d78fa0a8429cc777a9ae7/research/rf_phase/RESULT.md)、[Q](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/Q_RESULT.md)、[J](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/evidence/report.json)、[G 的查询梯度改动](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/G_PAIRED_RESULT.md)或 [RF2×Hybrid](https://github.com/luqie0106/multimodal-object-detection/blob/e83bf61fcac407d305b959e9c607125114f4b47e/research/stop_interactions_r3/execute/FINAL.md)。个别阶段有信号但末端不可靠。保留有效的原生对照，和把两个负结果叠起来是两回事。

## 四、今晚与后面几天分开算

| RTX 5050，8 GiB；串行持锁 | GPU 分钟上限 | CPU 核分 | 服务分钟 | 主存 / reserved / 新盘 GiB |
|---|---:|---:|---:|---|
| Dense A700，待释放 | 160+5 | 300 | 205 | 10 / 6.6 / 8 |
| RF Full，仅训练核验，条件性比赛探索 | 282 | 420 | 310 | 10 / 4.8 / 6 |
| 两段相加 | 447 | 720 | **515 = 8h35** | 峰值不相加，磁盘保留量单独核 |

- [Dense 原协议 B](https://github.com/luqie0106/multimodal-object-detection/blob/e11709146f6186cf6195ec4e2498fc3df1fdeacc/research/ap_preservation/PROTOCOL.md)与[静态结果](https://github.com/luqie0106/multimodal-object-detection/blob/e11709146f6186cf6195ec4e2498fc3df1fdeacc/research/ap_preservation/A700_STATIC_RESULT.md)：至少两正点 4,990/5,093，不证明强增强下能训练，更不证明 AP。它把同一框分给多个地点，是 [RT-DETRv3](https://arxiv.org/abs/2409.08475) 一类问题的轻量实验，并非官方复现。首段验证主路初始化、数据随机序列与辅助梯度等原门不变；不符即停，不补母体。
- [RF 正式结果](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/RESULT.md)与[预算](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/PROTOCOL.md)：小池 +.320911 pp，4/5 折，直接对 P0 的区间 [−.041113,+.816277]，逐次取强端 [−.057593,+.647842]。不能把“只差一个门”当通过。其 .95 固定几何损伤 26/377，真链 .90 救 66 损 65。选择它的理由仅是**现成生产槽、已知时钟、少量正证据和空闲成本**；若要挪让生产和复核资源，先让出 RF 而不是追加新长训。旧协议的自动晋级条件不成立，本次依据另行比赛例外。
- [已有全量三模型](../../docs/MMD_Full_production_20261213.md)都跑过。[训练记录](../../docs/evidence/full-production-20261213/training-completion.json)里 C4 Full120 50,840 s，ECDet Full50 19,941 s。重训 C4 超 11 h；新增 ECDet Full 不仅超过 RF 单段 310 分，和 A700 筛查加保守余量也不构成今晚已签收的替代。**11 小时扣除服务上限余 145 分钟，不是获批算力**。不塞新段，不自动生成候选或提交。

## 五、新方案：每次只改变一个训练问题

以下是**待审批、事前固定的否决测试**，不是承诺自动启动。只想花最少成本就先做 A0；若只追求覆盖更广的定位机制，B 才是风险更高、上限未知的方向。两者各自独立，先完成一项再判断是否仍值得另一项，不组合。

### 两项共用，不从 STOP 里搬入处理臂

- 数据：沿用同一 Train1400 场景隔离 A700(318 组)→B700(290 组)，B 只能在冻结后做正式评价，不参与权重、门、提示或教师。只用 A 预判支持与成本。母体是 [F₀](../../docs/evidence/c3r-20261214/README.md) 的 A700 e49 EMA `4d6a2478…5748`。天选只读确认 [C 的训练代码](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/train.py)和[资产索引](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/evidence_g/paired/asset-index.json)所指 C 终点、原生候选、CPU 得分缓存、全体 AP 数组仍在，没重算大文件指纹。C 权重 `5e830a67…bfc8`、候选 `68ce9588…6ea3`。C 是**普通原生训练**，不用 G 的查询改动、Dense、RF2 或任何新后处理。
- 重用原 C 的 train/export/score 入口，全部从 F₀ 而非 C 起跑；只训练 HybridEncoder 12,592,896 参数，其他冻结，BN 统计固定。seed 46，1024²、b2、2 workers，沿用 C 的原生弱增强 e48/49（仅水平翻转），不启用 Mosaic、强裁片或 MixUp。新 AdamW 1e−5、β=.9/.999、WD .000125（norm/bias 0）、clip .1，EMA .99；BF16 网络、FP32 criterion，700 次真更新及 EMA，终点一次，不选轮。首批检验真实生效，前 32 批含在预算；对齐 C 的实际图序、增强抽样像素和标签摘要。若历史输入不可对齐，停止，不临时重跑 C。
- 每路只导一次 B700，单模 .001 / 类内 NMS .70 / Top100；固定小池换 F 一个槽，原 RF、DEIMv2-X 不变，2:4:4，WBF .75，不提前截断各源，按 E05 同分次序、完整重聚簇与一一匹配，母池 W0 43.301306、W(C) 43.308498。按原 290 场景配对 600 次，seed 20261207、原五折和十类敏感性（排除 ball、tricycle）。保留逐档新增/损伤、跨亲本覆盖和末端是否消失，不凭额外命中件数宣称 AP。
- **两关串联省算力。** 每项先跑真实臂 T；若单模不及 F₀、C 的较高端，或池分不能同时战胜 F₀、C，则按下面完整门先否决，不浪费对照 GPU。只在对照不依赖 P 的全部要求通过时跑唯一负对照 P。完整主量 = W(T) mAP12 − max[W(F₀), W(C), W(P)]，每次重采样及每折都重取最大；P 尚未运行时首关只取 F₀、C。要求点值 ≥+.10 pp、配对区间下界 >0、≥4/5 折正、ΔmAP10>0、按每图较短名单重评仍正（两者均对同口径最强对照），AP50 ≥−.10、AP90+AP95 不降（后两项分别对 F₀、C）；单模不低于 F₀、C。考虑两项筛查，统一用中央 **97.5%** 场景区间；600 次的尾部解析度有限，不作独立显著性承诺。还须过各自机制门。没有 P 就不能宣布归因；只有一个训练 seed，CI 不含训练方差。
- 前 32 批、导出前 32 图实测速度留至少 20% 余量，超单段硬顶、非有限、OOM 或身份/隔离不符即停。每项按训练→唯一导出→评分→回执逐臂串行，已完成权重和候选可恢复；不把工程失败写成科学否定。沿用原锁、低优先级、systemd、零 swap，不挤占生产。

### A（优先）｜类内场景剂量：让 80 多个分散的 light 不被一个大组压住

**问题**：不改变采样、不改分类规则，分散一小部分正类监督，能否减少新场景中的前景误判？不是在推理时根据场景给分。使用 car 做反例保护：不能把 light 学好却毁掉同属该大组的 car。

1. **A0：零 GPU 即可否决。** 用原 `C/train.json` 两轮实际 batch 顺序、A 框与 R4 group，不读原图，复原弱增强下有效标签（按原裁边与最小尺寸）。天选 `engine/edgecrafter/criterion.py:146–160,343–456` 确认 MAL 的匹配正类项权重为 1，目标为 detach(IoU)^γ，归一分母为整批 GT 数。对每个正类 GT 出现 t 记 aₜ=1/max(1,批内 GT 数)，**不是**梯度大小；先报告每类每组的 aₜ 占比及主组与其他组的原图面积构成。若任一目标类少于 30 个训练组、主组或其余组不足 30 个有效 GT，或 light 的最大组份额 p<.35，直接 STOP。剔除分母效应后若大组不存在，不为原始 85.9% 追训。
2. **T：仅分配同类的正监督。** 对 light 和 car 各自取训练侧系数份额最大的组（同分按组 ID），p<.35 的类不动。令 d=min(p/2,1−p)，该组乘 1−d/p，其他组乘 1+d/(1−p)，权重在 [.5,2]，每类两轮总名义正系数守恒。只在原 MAL 各普通层（末、aux、pre、保留 12 类的 enc）匹配正类 BCE 逐项乘 w；不碰负类、GT、soft target、原 matcher、DN、框回归、FGL/DDF 或推理。只用各层自己的一一匹配，不把几何并集填进分类。首轮核对有效标签与 A0，列实际损失/梯度、更新与分母；系数守恒不代表优化步或梯度守恒。
3. **P：排除“只是权重扰动”。** 固定 seed 20261216 的局部 RNG，按类别和原图面积 <32²、32²–<96²、≥96² 分层，将原主组的 aₜ 质量随机指派给同层其他排列的 GT。按固定随机排列累积 aₜ 到原层主组质量，最后一个事件可取分数隶属，线性插值 w。两轮分开处理，不改图序；保留层内轻重剂量，不保留真实场景关联。若没有混合层，或重新指派到相反角色的 light 系数质量不到全类的 10%（分数隶属按变动绝对量计），则该对照不可识别，A0 即停。该对照不能完全消除拥挤度、实例难度等混杂。
4. **机制门**：除总门，W(T) 的 light AP50 和十档 AP 必须均优于 C、P；car 十档 AP 相对 C 不低于 −.50 pp；去除 B 中 light 正例最多的一组仍保留正的总体差。另报 .50 下匹配数、达到原 C 的 light 最大召回九成时累计背景 FP（按 light 分数降序与原 E05 同分语义，背景指与任意 GT IoU<.10；达不到则失败，不把漏检算作减 FP）；同召回的背景误判须少于 C，否则机制门不通过。sign、非目标类、去最大组后损伤只作诊断，不追加类别。
5. **预算上限**：A0 2 核分、3 分墙、1 GiB；A0 连 T、P 合计 **GPU 12 分、CPU 24 核分、服务 21 分、主存 7 / reserved 4 / 新盘 2.5 GiB**；工程约 2–3 小时。历史 C/G 两臂 327+98 秒持锁、11.84 核分、8:07 服务，以上为含失败的规划，不是实测速。若 A0 停或 T/P 不过，不改 .35、不改 d、不挑新类。若通过，首先核对 Train1400 自身的有效 p，达不到同门就不迁移。**这个实验只检验固定短训，不证明全面重训的效果。**

### B（独立次选）｜框内占据蒸馏：把已有的分割能力移到训练侧

**问题**：原生监督标出的是一个矩形。检测器能否从“框内哪部分其实是背景”学到更准确的物体范围？[历史 SAM](../../docs/MMD_Full_production_20261213.md)的 P2 .90 实例几何 Oracle 扣置乱仍有 +2.582 pp，而完整替换 S1 是 −12.582 pp。[两代 SAM 的事后选择](../../docs/evidence/sam23-asymmetric-20261214/README.md)没有胜出。这里不回填 SAM 框，不贴着预测选边，不用测试图教师，也不声称掩码就是真实标注。参考 [Mask R-CNN](https://arxiv.org/abs/1703.06870) 的并行任务、[BoxTeacher](https://openaccess.thecvf.com/content/CVPR2023/papers/Cheng_BoxTeacher_Exploring_High-Quality_Pseudo_Labels_for_Weakly_Supervised_Instance_Segmentation_CVPR_2023_paper.pdf) 的噪声问题及 [SAM 2](https://arxiv.org/abs/2408.00714) 的提示分割；它们都不证明下面的轻探针能涨检测分。

1. **B0**：须先获准在训练侧使用现有本地 SAM 2.1 Hiera-L 生成辅助标签，既有后处理许可不自动等于训练许可。仅 A700 可见光，5,093 个标注各用原裁边框及同中心 1.10 倍裁边框两次提示，同图复用编码，依原 SAM-G1 右下角约定、单掩码、原图 logits>0。先 32 图核时和映射，保留继续。两掩码原图 IoU≥.85 才用；只监督 GT 框内、两者同意、无其他 GT 重叠的像素。按 1024 方图像素中心逆投原图最近邻，跟原水平翻转同步；正、负各至少 16 像素且少数侧≥10% 才纳入。支持须有 ≥1,000 个不同 GT、≥100 个场景、≥6 类各≥30、原图中桶至少 400 例。否则停。稳定只说明抗提示扰动，不是掩码正确性。
2. **T**：训练态读取 `HybridEncoder.forward` 的 stride8 输出（天选 `hybrid_encoder.py:445–455`，256 通道）。独立 RNG 初始化 1×1 卷积 256→64，PixelShuffle(8) 还原单通道 1024²，占据 BCE 只算 B0 的可信像素，先每实例均值再批内实例均值，无可信实例为可微零。总损失 = 原生 + .5×辅助。头用独立 AdamW（1e−3、β=.9/.999、无衰减，独立 clip .1），Encoder 的总梯度仍按 C 的 .1 裁剪。记录辅助头到 Encoder 的非零梯度，不能让头的初始化推进原随机流。主干与 BN 策略同 C。终点丢弃头，原生 EMA 严格载入。**不是 Dense 的新剂量**：没有增加中心分配、类别或到四边距离监督，没有掩码外负样本，不从 Dense 权重继续。
3. **P**：在每个 GT 内，按距最近框边的归一化距离 min(x,1−x,y,1−y) 划 [0,.1)、[.1,.25)、[.25,.5] 三带。固定实例内分带置乱可信像素的二元值（局部 seed 20261216，按原图 ID、GT 序号派生，随后与翻转同步），不改变有效区、带内前景数、头容量或更新次数。若 B0 中置乱改变不到 10% 可信像素即停。控制保留“中心像物体”的粗先验，但也破坏空间平滑性，因此不能单凭胜过 P 归因；必须胜原生 C 和 F₀。
4. **机制门**：总门外，W(T) 相对 C 和 P 的 AP90+AP95 分别都严格为正；对 C，在 .75/.90/.95 记录原生 F(T) 有而 C、R、D 均没有且在池中正式命中的 GT×阈值，反向同算，新增须大于损伤且跨 ≥10 个场景。只改善掩码损失、只有 P 变差或只修好少数标签不转化。不得由此推断未获独立标注的遮挡区应紧框还是全物体框。
5. **预算上限**：B0 GPU 12 分、CPU 24 核分、服务 20 分；全 B 含 B0、T、P 合计 **GPU 29 分、CPU 65 核分、服务 48 分、主存 8 / reserved 5 / 新盘 4 GiB**，工程约 4–6 小时。参考历史 SAM 600 图 123,514 提示 361.75 秒、3.65 GiB reserved，不能按提示数等比缩时，另计编码与训练。分块保存二值目标及有效位，释放教师后再训。超额立即停。

## 六、如何从开发走到比赛

- **12/17–19** 有空且获批才做 A；B 先明确训练侧教师资格，单独排空档。两项合计最多 41 GPU 分，真正的开销是工程时间；均未预占。若有效窗口不足，只做 A0，不启动另一个半成品。
- **12/20–22** 只为过全门的第一优先项提出一次迁移；若两个都过，固定先 A，不以两个噪声点值挑最大。可复用 [Train1400 RGB ECDet Final50](../../docs/MMD_ECDet_X_closeout_20261210.md) 从 EMA 起同样两轮、每轮 700 步，按 Train1400 重新构造训练侧支持，仍不使用 H600。旧权重含同身份元数据，读取时不能执行原训练后自动 H600 导出。由 A700 到 1400 覆盖变化、训练步数翻倍、RGB 替换 IRX 和小池→大池都会改变结论；这一步只属另批比赛探索，不能称为独立确认。
- 规划单项迁移加一包**总顶**：GPU 60 分、CPU 130 核分、服务 110 分、主存 10 / reserved 5.5 / 新盘 6 GiB，含 B 可能需要的训练教师提取。按实测前 32 批/图外推不够则停。参照 [IRX 生产](../../docs/evidence/irx-full50-20261214/production/README.md) 的 90,225 新提示 393.5 秒及 C/G 计时。这不是授权。只有获单独生产批准、完整系统符合多模态和权重要求时，才以原 61.7 IRX Real+HS 为锚，替换唯一 ×2 槽，总重 46.5 不动，重走原链，仅完全相同提示可复用；不加票、不改其余支持，不与探索 RF 联合。保留旧锚，平台由队长决定是否提交。结果只作生产记录，不反向调科研门。
- **12/23 后**停研究。若没有能落地的正结果，把时间给已提交方案复现和课程报告，特别说明负结果、训练/比赛边界与有效创新。不基于榜首倒推其实现，也不把一次显示同分称为预测等价。

### 如果重来一次

我会在第一次训练前保留**成组隔离、同时按每类场景来源而不只按 GT 数平衡**的外层确认集，对无法两边都出现的巨型组明确列“在内 / 在外”两种目标，而不是拆组美化验证。单用训练侧小批次做双盲边界/可见范围复核，先判断是标注规则还是物理边界误差；不改测试集。模型上选一个预训练强单模，加一个真正不同的、以 ROI 与像素占据为监督的两阶段家族，及一个独立的跨传感器见证。新家族先证明独占、保留、净 AP，才增加第二个规模或种子。

若做跨模态科研，优先验证“RGB 已经很难时，配对 IR 是否能教会对象存在性”，不是继续把 IR 残差塞进全体。只在训练侧按 RGB 折外难度预先分层，同一容量做真实配对、同场景错配、等容量 RGB；Depth 保留原精度与有效掩码、内容置换只改有效值。过独立场景的条件信息门以后才进原生检测和固定池。当前并没有证明这些困难样本有足够多或可识别，所以它属于长期重置，不占本周卡时。
