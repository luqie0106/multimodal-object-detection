# SIB｜用图中一个实例，再找另一个

2026-12-16 北京时间。基于 [main@f6289452 的约束](../../AGENTS.md)与[课程竞赛要求](../../docs/COMPETITION_REQUIREMENTS.md)的独立只读调研。**建议仅考虑 SIB-0 零卡否决，不签发计算。** 未运行任何统计、模型、打分或回放，未访问 H600 / Test1000 样本与候选，未下载模型，未改队列、主线或生产。以下历史数字来自报告；预算、门槛和日期都是本提案的事前取舍。

## 决策

发现一个已有权重支持、但在查到的归档中没有实际测过的任务：**自动选图里最可信的一件物体，问冻结的 SAM 3 还有没有别的同类，只接收与示例框完全不相交的一个新检测。** 例如画面里有几辆车，给一辆的框，模型得自己把另一辆找到并框准。不给第二个物体的位置，不问原框边界好不好。图里只有一辆，或举错例子，产生的误报照常扣分。

最便宜的反证是：若连拿着答案，都找不到足够多“确有一个可作示例、还有另一个定位没解决”的图类，就不进卡。可另批 **B700 缓存一次、2 核分、4 分墙、零 GPU**。过了也只证明存在试验对象。若不能在 12/20 前留出开发与复核窗口，或权重用途不合要求，我选**不再开新路线**。不挤占 G05、场景监督 A、Dense 或 RF；不复活任何 STOP。没有证据该方案能补齐距榜首的差距。

## 为什么它不同，又为什么未必划算

- [S3 归档](../../docs/evidence/kiro-round14-s3-20261214/README.md)与 [8ad960b 的真实实现](https://github.com/LouisLu010/multimodal-object-detection/blob/8ad960bbab019fa5a4e5490d92f1fdf12ae57470/research/kiro/sam3/s3.py#L68-L106)：HS3 走实例交互分支，一个框问一个掩码；A3 的概念检测用文本和空几何提示，只拿重叠分数改原分，低于 REF .0823 / .1383 pp。[SAM23](../../docs/evidence/sam23-asymmetric-20261214/README.md)也未把正示例送进全图概念检测器。旧掩码、文本分和 SAM 2.1/3 边误差相关都不能回答新问题。**新的是条件和输出对象，不是新传感器、独立模型票或新真值。** 与训练侧像素占据 B 无依赖。
- [SAM 3 §3、§6、附录 F.2](https://arxiv.org/html/2511.16719v1)的单示例用同图随机 **GT 框、只评正图**；交互实验甚至知道错误在哪。不能拿其 AP⁺ 来预测自动提示、排除示例自身、包含负图的本赛 AP。附录 F.2 文字称单视觉弱于文本，表 34 却列 pmF₁ 69.5 对 66.4；两处均偏向文本加示例，不据此预售收益。图中不同品种、形态和遮挡可令正确示例反而收窄概念。[DAVE](https://openaccess.thecvf.com/content/CVPR2024/papers/Pelhan_DAVE_-_A_Detect-and-Verify_Paradigm_for_Low-Shot_Counting_CVPR_2024_paper.pdf)把计数、候选与误报核验分开；本赛要逐框 AP，计数准不算通过，也不照搬其模型。
- 本地先验一正一反。[同图专家账](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa966380712e3008c8bb0040f05fe223b6b/research/geo_expert_oracle/README.md)里有 3,984 对同图同类且赢家明确的 GT，2,644 对的赢家不同；有重复任务，但密集图按平方贡献，不能拿配对数当独立样本。[R25-A](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/RESULT.md)旧强池及原生扩展在 .50 已能最大匹配 4,015/4,028，.90 仅 2,307。机会更可能是**把另一个实例框到严格档**，不是找回成批完全漏掉的物体。这些是历史 H600 事实，不用它定门或挑类。B700 有多少可用示例、重复对象和未覆盖目标仍未知。
- [R33-X](https://github.com/luqie0106/multimodal-object-detection/blob/f3e43b1dc005bd382a541e6b12cb8fabcf9120a9/research/r33/RESULT.md)传的是另一类的有标签方向建议，不检索同类外观；[G](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/G_PAIRED_RESULT.md)对等步 C 池 +.07660 pp、[Q](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/Q_RESULT.md)严格新证据仅 2 救 7 伤、[J](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/J_RESULT.md)有 10 救 7 伤而池只 +.02454 pp。[RF2 × Hybrid](https://github.com/luqie0106/multimodal-object-detection/blob/e83bf61fcac407d305b959e9c607125114f4b47e/research/stop_interactions_r3/execute/FINAL.md)对最强对照 +.06067 pp，AP95 受损。故既要新原生证据，也要整池净值，不允许一项抵另一项。

## SIB-0｜先问可解问题够不够多

**若另批，仅在天选读取** [A700 亲本、B700 旧产物清单](https://github.com/luqie0106/multimodal-object-detection/blob/24f54176b443f80ad46859d017946436760762eb/research/native_information_r2/PROTOCOL.md#0-共用资产与不能跨越的边界)中的 B700 注释与场景组、F₀/R/D 三路 B 候选和已封存 W0 Top100；无图片、模型、拟合或 AP。F₀ 为 A700 ECDet-X Final50，R/D 为原 RF Medium、DEIMv2-X，B 为 700 图 / 290 场景。复用 [R20 实际成员筛选](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/single.py)及 [W0 口径](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/clusters.py)。按 stem 和类连接；旧 W0 用已验收的原顺序，不重搜。若不能复用则报工程阻断。

1. **先封无标签请求。** 每张图每类仅取 F₀ 原 .001、同类 NMS70、全图 Top100 中本类最高分，平分按原序。分数 ≥.5 才作为自动正示例 a；.5 仅是对高置信种子的事前要求，不称作校准概率。无示例则该类不查询。裁至画布的有效正面积 xyxy；最多 12 次请求/图。十二类同规则。
2. **再做一次汇总。** 只为机会诊断，把 a 与最高 IoU 同类 GT 匹配（≥.50，平分依原顺序），其余同类 GT 记作 g。对每档 t∈{.75,.90,.95}，要求 F₀/R/D 三路进入聚簇前的合法候选、W0 正式名单均无任何同类框 IoU(g)≥t。这个缺口相对所列输入，不是所有模型的无边证明。
3. **完全不相交可达界。** 设画布 D，令 H 为 a 左边以左、右边以右、上边以上、下边以下四个半平面。新候选限制为画布内、与 a 交面积为零（可触边）。此时

   **U(a,g) = maxₕ |g ∩ D ∩ Hₕ| / |g|**。

   任一合规轴对齐框必在至少一个半平面内，交集不超过分子，并集至少为原 GT 面积；取该最大的交矩形即达界。空集按零算。即使 GT 越出图像也保留原分母。该式只判新原框可达性，融合质心可能越过界，故**不是总 AP 上界**。
4. 每个图类只允许一个新候选，故任一 g、任一档满足 U≥t 只计一个机会；另报各档、图、类别、折、场景数及最大组份额。同步列出请求总数、种子错配、真种子却无第二个同类 GT 的请求；这些都不从后续评测中过滤。只留全量无标签请求及汇总，**禁止把机会清单用于选图**。
5. **否决线：** 机会不足 40 图类、20 场景，或少于 3 个各自覆盖 ≥5 场景的常规类（mAP10 排除 ball / tricycle），任一即止。后续至少要求 10 场景真实兑现，这里要求两倍场景、四倍请求的试错余量，非统计功效保证。若机会只属人/动物或一个密集场景，宏平均及跨场景价值太弱。通过不自动推理，门槛不随观察改。

限单核低优先级、2 核分、4 分墙、RAM 3 GiB、新盘 50 MiB、禁 swap；预计工程 0.5–1 小时，复用既有 reader。即便支持多，若只剩交付窗口也到此为止。

## SIB-1｜一次有对照的真正检测，暂不执行

**输入与候选。** 仅同一张 B 图的 RGB、同一组无标签请求。按 [E05](../../e05_competition_eval.py) 的原始十二个英文类名逐字做单短语；不用同义词扩展、负例交互或多轮搜索。大类名 bicycle/car/light 与赛题语义可能错位，两个新臂都承受，不事后修。每个已有请求共享一次图像编码，分别做：

| 臂 | 同一图类的处理 |
|---|---|
| 原 F₀、W0 | 不追加；复用原始基线。 |
| N（对照） | 仅类别文本，空几何。与主臂同请求、同空间排除区、同一候选预算；不是旧 A3 重打分。 |
| E（唯一主臂） | 同一文本加一枚同图正示例 a，问整个画面的其他实例。 |

官方 [固定构建器](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model_builder.py#L264-L281) 开启 boxes_pool、位置和坐标投影，[编码器](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/geometry_encoders.py#L582-L627) 确实读取 ROIAlign 外观。[Processor](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/sam3_image_processor.py#L116-L200) 接收归一化 cxcywh 正框，不沿用单掩码的像素角点偏移。按旧 S3 的 concepts 直接调用 forward_grounding，每次独立空提示，E 仅多 append_boxes(..., True)，防止跨臂/跨类累积。不跑 tracker、PVS 或原图掩码上采样。此对照检验**加真实自动示例这个整体动作**；位置、类别存在先验与外观共同改变，不能宣称单独识别 ROI 因果效应。

- 两臂均用原生检测框及 sigmoid(query) × sigmoid(presence)，仅裁到画布，拒绝非法框；对每个请求只留与 a 不交的最高分候选，≥.001，平分按 query 原序，无则空。旧 >.05 文本缓存不适用。E、N 不动原分和原坐标，不加示例置信倍率。示例错误、广义类不一致、存在分饱和和模型对单例图硬凑第二个目标都是预期失败方式。
- 分别把新行接在原 F₀ **未 NMS** 候选末尾，再对该成员做一次原 .001/NMS70；同分原行优先。不把两次 NMS 当一次。单流按原 Top100；池保持 2/4/4、原 WBF .75、全图 Top100，R/D 不动，无第四票。执行后接收量不同是结果，另报 N/E 共同能出框时的原生首选命中，避免把“多吐了框”叫外观更准。按原始 B 顺序封存全 700 图输出再开标签，所有弃权图也参与。
- **唯一主判**：完整 E05 的 E 池 mAP12 减 max(W0,N 池)，原 600 次场景配对重采样中逐次取较强对照；点值 ≥+.10 pp、95% 百分位区间下端 >0、原五折 ≥4 正。对 W0 要求 mAP10 >0 增量，AP50、AP75、AP90、AP95 各不低于 −.10 pp、AP90+AP95 不下降；E 增强单流 mAP12 同时胜 F₀ 和 N 增强单流。基线 F₀ / W0 应为 42.072802 / 43.301306%。不把 E 本身说成纯单模，另列只用新增行的全图 AP 与覆盖。
- **直接证据**：SIB-0 同定义的真种子、不同 GT、旧缺口。E 新原框本身同档命中，N 的新框无同档边，且 E 新框活过 NMS 并在正式消费该 GT 的池簇中；W0 与 N 池该档均未消费该 GT。按图类去重，至少 10 场景、3 个常规类；交换 E/N 定义的反向数量必须更少。全体 E 池相对 W0 的 .75/.90/.95 正式净命中合计须正，原 .95 命中损伤 ≤5%；报告原生新行→保留→实际配对及背景 FP，不能只报成功请求。主判和证据均过才另议，失败不扫描类别、种子线、每图名额或置信度，不晋级对照。B700 为多次使用的开发域，区间不含训练种子和选择偏差。

## 硬件、迁移和停止

- 复用 [TX 的 S3 身份](../../docs/evidence/kiro-round14-s3-20261214/state.json)（SAM3 官方 e5c4f02，权重 9999e234…8c9e）和原 BF16、1008、b1。旧 [540 张新增实测](../../docs/evidence/kiro-round14-s3-20261214/resources.json) 编码 158.99 秒、20 短语 PCS 共 463.41 秒，约 .294 秒/图和 .043 秒/文本请求。设有请求的图数 M、请求数 K，旧速度等价为 .294M + .086K 秒；700 张各 3 类约 6.4 分，全 12 类约 15.5 分。**未实测带框分支**，还需启动和 I/O。旧峰值 6.084 GiB 是 allocated，不是 reserved；旧 HS3 的 6.725 GiB reserved 走的是不同分支。
- SIB-1 建议硬顶 **GPU 锁 22 分、CPU 42 核分、墙钟 38 分、RAM 10 GiB、reserved 6.9 GiB、新盘 1 GiB**，工程 3–5 小时。只在原 FIFO 空档、RTX 5050 8GB、共享锁、无 swap。首 32 张有请求的图计费且复用，核实前 8 图真实正框进入、仅一次、坐标映射和原生 q；按 SIB-0 已知 M/K 与实测速率乘 1.2 估剩余量，预留 CPU 打分 10 分钟；超限、文件缺失或干扰队列即停，不降精度、不换机、不新增付费。无权重下载或安装计划。
- 选法在 B 结束。小池弱、样例质量可能偏低；[原 61.7 锚](../../docs/evidence/r12-irx-20261213/production/frozen-plan.json)的 ×2 实际为 **Train1400 IRX Real**，并非 A700 纯 RGB F₀。即使胜出也要把出题者迁到原 IRX Real，新增行仅进入这一票，保留 RGB+IR 原角色、总权 46.5、其他成员、信用头、补框与 SAM33/Agree20/HS 全链。提示变更可能触发新 SAM 推理。[整体复核](https://github.com/luqie0106/multimodal-object-detection/blob/f2fb7791048f21077f3f28ba3593b8f4c70859ce/research/landscape_astra_20261216/CROSS_AUDIT.md)说明小池边际无法按份额可靠外推。若另批成熟审计，仅描述，H600 不选参、不挑母体、不决定是否提交。给成熟核验到单包再留工程 5–8 小时、GPU 60 分与墙钟 120 分的规划上限，不能预支。12/23 起不研究，生产授权和报告、回退优先。
- [固定版 SAM License](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/LICENSE)是自定义授权，涉及使用资格、用途、再分发附许可与研究发表致谢；不分发模型，报告注明来源。[官方模型卡](https://huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/README.md)及论文 §§3–5 指向 PE、SA-Co/HQ、SYN、EXT 等外部预训练，不能证明与赛题来源零重叠。沿用已持有权重不等于组织方确认；按负责人既定解释区分外部预训练权重和外加训练数据，若实际规则或授权不覆盖即止。全离线，不引入外部图、标注、API、同源检索、跨测试图记忆或人工提示，不做 Test1000 研究或自动提交。

## 不选的另一路：从部件生框

[ExtremeNet](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhou_Bottom-Up_Object_Detection_by_Grouping_Extreme_and_Center_Points_CVPR_2019_paper.pdf)确实把整框回归换成四极点与中心分组，但论文从多边形掩码取极点。官方框只告诉最左点的 x，没给它的 y；拿边中点冒充、用同一 SAM 伪掩码充独立真值都不成立。[CornerNet](https://arxiv.org/abs/1808.01244) 可只靠框监督两个角并学习配对，问题是角常落在背景，密集同类易错配；需要新正样本、起点和同池验证，不是复用现有 head 即可。比起[全路线审查](https://github.com/luqie0106/multimodal-object-detection/blob/7b58c097bf9b272c55c19e7f9dd54546113d27a5/research/landscape_astra_20261216/README.md)后已排定的实验，它没有单卡成本或边际实证优势。若赛后另立课题，先以官方训练数据做同图同类的角点配对歧义审计，再决定是否用许可明确的骨干做独立检测器。本赛不给第二条路线占卡。
