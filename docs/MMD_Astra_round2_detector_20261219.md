# Astra 第二轮研究｜在剩余赛程内提高检测能力和独立候选价值

2026-12-19，北京时间。研究基线 `main@fc44c01`。本轮只读既有训练、候选索引、评价结果、实际代码与公开资料，重新计算学习率积分和预算。**无新增训练、模型前向、候选重放、正式评分、Test1000 访问、生产或排队。** 下文所有新实验均待负责人晚间审核。现有任务由阿点统一调度。

## 1. 晚间决策页

**我的建议是批准一个独立的新检测对照，另留一个连续训练窗口，先不同时铺开四条长训。** 最值得新增的对照是在近相同像素和相同训练步数下，把 Dense1400 的 1280² 方形适配改成 960×1728 宽屏适配。最可能快速大幅提升单模的是欠适配的 Swin-L，但须用今天 L-R 同精度结果决定是否值得续。最有机会以较小工程成本增加不同定位信息的是 H2-X 的真实浅层特征，能否超过已有强亲本仍未知。若这些父模型的单模进步都无法兑现，第二个新机制是让 Swin-B 的两阶段检测头直接学习重新检测原生提议。

把 **+0.5 pp** 作为本轮“明显增长”的规划量级，仅用于估算投入是否值得，非预测、非用户规定、非单个实验必须通过的线上门槛。宏平均下，若收益仅来自两类且其他类完全不退，每类需平均 +3 pp。若只作用于一个 IoU 档，该档需 +5 pp。以如此窄的通道承担全部目标代价太高。优先让多个类别和中等至高 IoU 同时受益。唯一主要指标始终为总体 12 类 mAP50–95。

### 本轮新增申请汇总

| 优先级 / 申请 | 要决定的事 | 新 GPU 持锁上限，含 H600 导出 | 另计 CPU 核分 / 增盘预算 | 触发条件 |
|---|---|---:|---:|---|
| 1 · W 宽屏整图 | 原生横向采样能否形成更强且互补的检测器 | **65 分** | 25 / 2 GiB | 可独立审批。只新增一个训练臂，复用同亲本、同 7,569 步方形对照。 |
| 2 · H 继续 H2-X | E10 是否过早截断新结构 | **135 分** | 25 / 5 GiB | 已批 E10 正常交付、无重大成熟池损害且有成长信号时，E10→25。 |
| 2 · L 继续 L-R | 新分类头是否终于能利用 Swin-L 预训练 | **125 分** | 25 / 3 GiB | 已批 E8 完成且有同口径 E7 对照，E8→11。若 E7 缺 FULL 导出，单独补导 ≤6 分，优先复用。 |
| 3 · B 重新检测 | 让原生 RoI 头学习真实 Q32/ATSS 提议和背景 | **80 分** | 30 / 3 GiB | 独立实验，先通过含在总额内的 12 分钟接线与成本检查。 |
| 4 · M 模态对照 | 同一提议上 IR 能否补充 RGB 难分样本 | **90 分** | 30 / 3 GiB | B 的独立提议路径可用且原生背景/混类错误仍有规模才考虑。暂缓。 |
| 远期条件额度 | 只延长已显示净价值的一条轨迹 | H25→50 **215 分**，或 L11→15 **165 分**，或 B20→30 **135 分** | 各 25 / 5、4、3 GiB | 分开表决。未获条件授权不得自动执行，B 长训与 B 重新检测是不同申请。 |

CPU 列为独立 CPU 评价上限，训练自身 CPU 随 GPU 单位计费，不能当 25 核分总开销。首批推荐 **W＋H 或 W＋L**，按晚间观察择一，合计不超过 200 或 190 GPU 分钟，最多再补 6 分钟 L 对照。若 L 有强剂量响应但 H 已停滞，L 优先。两者均无成长依据时只做 W。B 是第二笔创新投资，不能拿原有 AUX 授权运行。没有现成的证据能保证 0.5 pp，建议用一个晚上或次日首个许可窗口买到决定性信息。

## 2. 资源和时间边界

[本赛说明 §4–5](COMPETITION_REQUIREMENTS.md)列出排行榜和报告同于 **12 月 27 日 23:59 前**截止。按项目调度采用北京时间，原摘录未单列平台时区，本轮未查到可信的本校新公告。按 12 月 19 日 15:00 起算还有 200 小时 59 分钟日历时间。按 19 日 21:00 开始晚审还有 194 小时 59 分钟。该数不能直接作为 GPU 预算。

- 14:46 北京时间只读实机。RTX 5050 Laptop 实报 8,151 MiB，桌面 12 MiB，项目挂载可用约 63 GiB。原队列与下午接续服务 active，15:00 H2 定时器 waiting。该读数只描述采样时刻。随后[原 FIFO #199 的实际回执](https://github.com/luqie0106/multimodal-object-detection/blob/b5309c5/research/live_fifo_acceptance_20261219/h2_actual_start/README.md)确认 15:00 从原 step52 启动。15:01:24 只读复核服务 active，更新日志已到 step171，该步 .54564 秒。未把单步当整段吞吐，未见需要介入的执行故障，未改任务或持续轮询。
- [既定顺序](https://github.com/luqie0106/multimodal-object-detection/blob/ec465f9/research/live_fifo_acceptance_20261219/follow/README.md)依次为 H2-X step52→E10（80 分）、B E10 AUX（8 分）、L-R E7→8（45 分）、B E10→20（训练 125 分，H600 12 分）。按各自最大 GPU 额度合计 270 分钟，纯串行算术落在 19:30。冷启、资源守卫、独立复核、人工屏障和 CPU 尾段会改变完工时间。既有窗口优先 21:00、硬外限按原任务执行，未授予本研究夜间或跨日权限。第一轮 E4 等 CPU 事项仍归原调度。
- 保守规划留 12 月 26–27 日给结果复核、报告、已另批的最终推理和提交缓冲。12 月 20–25 日按净新增 **每天 2 小时 / 5 小时** 两种情形只有 **12 / 30 GPU 小时**。这是供审核选择的容量场景，实际净余量要再看阿点的既定占用。即使只余 4 小时也能做 W 和一个成长分支。余量较多先确认正结果的可迁移性，不用重复种子填满机器。
- 12 月 20–21 日优先 W 与一个成长端点，22–23 日按结果决定 B 或一条长续训，24–25 日只给通过机制对照的方向做必要复核。若预约不足，删低优先项目，不压缩学习率曲线、不拆出无评价的半段训练。所有阶段先训练、验读、导出、E05、固定池、记录，再据授权推进。生产耗时独立核算，当前未申请。

## 3. 四种瓶颈不能混判

### 3.1 有效剂量与预训练迁移

本次从 [H2-X 的 lr_scale](https://github.com/luqie0106/multimodal-object-detection/blob/5a4a54e/research/h2detr_x/admit_step.py)、[L-R 的 phase](https://github.com/luqie0106/multimodal-object-detection/blob/ffc9777/research/swinlr_e7/lr_core.py) 和 [B50 的 fraction](https://github.com/luqie0106/multimodal-object-detection/blob/74ff1e9/research/codetr_swinb_route_b/b50_continuation/b50_continue.py) 取纯标量函数，按每轮 700 次更新逐步求和。核对 H2 第 53 步、L-R E8 末和 B 的 7,000/7,700/34,999 三个时钟。未导入训练器。详见 [分段积分与净训练时间](evidence/astra-round2-20261219/dose.csv)。以下均为按计划完整跑完时的计算值。分段为左闭右开，步索引从零开始。对原倍率逐步乘组峰值再相加，净分钟为更新数×参考秒数÷60，未含导出。参考为 H2 准入中位、L E7 中位和 B 旧 E15 实测窗口，绝不把计划剂量记作已完成更新。

| 轨迹段 | 更新数 | ΣLR 骨干 / 其余 / 新头 | 末步新头 LR | 训练净分钟 |
|---|---:|---:|---:|---:|
| H2-X 0→10 | 7,000 | .01683 / .67329 / 2.01987 | 2.7810e−4 | 63.5 |
| H2-X 10→25 | 10,500 | .02045 / .81785 / 2.45355 | 1.8109e−4 | 95.3 |
| H2-X 25→50 | 17,500 | .01517 / .60695 / 1.82085 | 6.0000e−5 | 158.8 |
| L-R 7→8 | 700 | 0 / .01378 / .05513 | 9.8747e−5 | 31.0 |
| L-R 8→11 | 2,100 | 0 / .04332 / .17329 | 5.9010e−5 | 93.1 |
| L-R 11→15 | 2,800 | 0 / .01959 / .07837 | 1.0000e−5 | 124.2 |
| B 10→20 | 7,000 | .03252 / .08131 / .32523 | 4.4971e−5 | 100.4 |
| B 20→30 | 7,000 | .02684 / .06710 / .26841 | 3.0807e−5 | 100.4 |
| B 30→50 | 14,000 | .02463 / .06159 / .24634 | 1.0000e−5 | 200.8 |

**两个决策点来自实算。** H2 E10 仅消耗总计划新头 ΣLR 的 32.1%，E25 达 71.1%。L-R 到 E8 仅消耗新曲线 18.0%，到 E11 达 74.5%。因此 E10、E8 有条件值得继续，但同样的后半段墙钟买到的参数更新机会更少。ΣLR 只描述时钟，梯度、Adam 二阶矩、裁剪、冻结、权衰和 EMA 都会改变实际效果。

- **L** 使用官方 O365→COCO Co-DINO 五尺度 Swin-L，初始化 `614254c9…`。全解冻已有两次 OOM 与主存压力。[冻结骨干 E6](https://github.com/luqie0106/multimodal-object-detection/blob/7a7feb5/research/codino_swinl_tx_20261217/formal_transfer/E6_RESULT.md)训练峰值 7.340 GiB reserved，主存 7.825 GiB、swap 1 GiB。E6 4,200 步单组 ΣLR .0231。后续 E7 已单独保存 4,900 步与 356 个 AdamW 状态。L-R 只把 18 个分类张量与 DN 表放进高组，RoI fc_reg 两个新张量仍在低组，不能笼统说所有重置头都提到 1e−4。E8 一轮分类积分已是旧 E6 全程 2.39 倍。[实际恢复约定](https://github.com/luqie0106/multimodal-object-detection/blob/ffc9777/research/swinlr_e7/REPORT.md)保留 moments，换 LR 并修正训练坐标精度。正结果只能归给整个适配配方，不能单独归给 LR。
- **B** 是 [Co-Deformable-DETR Swin-B](https://github.com/luqie0106/multimodal-object-detection/blob/74ff1e9/research/codetr_swinb_route_b/README.md)，ImageNet-22K 骨干、COCO 36e 整模 `56b80502…`，四尺度、300 query、只解冻 stage3 与检测器。E10 7,000 步，新头积分 .383551。后续曲线由 .10 回升至 .50 再衰减。B 延长有意义的前提是 E20 实测仍在传递，不能由 L 的低剂量类推。
- **H2-X** 为 [官方 COCO X](https://github.com/Intellindust-AI-Lab/H2-DETR)，权重 `13180592…`，本地保留 818/831 张量，重置 11 个分类/DN 张量和 2 个空间缓冲。官方 640 的 COCO-only 检测 AP 59.0，O365 一行 61.0 没有对应公开权重链接。[ECDet-X 官方表](https://github.com/Intellindust-AI-Lab/EdgeCrafter)同口径 COCO-only 57.9、O365 59.9。MMD 现有 ECDet-X 源为 O365→COCO，不能把 59.0−57.9 写成对本机现有权重的已证优势。实际 H2-M 为另一 VisDrone 迁移端点，23,842 步、34.06 轮，单模 41.25182，追加 ×2 为 −.16562/−.08316，同槽 C3 为 −.37978/−.29123。[本地身份与 M 证据](https://github.com/luqie0106/multimodal-object-detection/blob/5a4a54e/research/h2detr_x/README.md)。规模、源域与时钟同时不同，不能拿 M 的失败预判 X。
- **成熟池** [逐成员审计](https://github.com/luqie0106/multimodal-object-detection/blob/6407521/research/pool_lr_dose/README.md)表明 LB 历史 28 路只有 20 条训练轨迹，总重 50.5。其 26 路母体中 11 路用过 Full，IRX 却是 Train1400。RF Full E50 6,241 成功步、9 跳步，处在 100 轮 cosine 中途。P2/P13 的 RF 为 Train1400 Final100。DEIMv2-X、C3、R34 同源而训练数据不同，LT Best/Final 共享一条轨迹。再堆同类轮次或重复端点不能视为独立信息。

### 3.2 模型本身的限制

B E10 的 Q32 解除坐标量化后，单模 47.8671→48.7443，固定池只 −.00227/+.02461。原生 ATSS 48.2254，RPN→RoI 48.0498。两头对 Q32 去重后多命中 226 个 .75 GT，Q32 另有 147 个独占，前者有 61 个连 P13 LB 也未命中。三头同时平分原 ×2 时对原池仅 −.04689/+.04789。这里引用本机 `research-handoff/astra-detector-20261219/REPORT.md` 的既有汇总，分支身份另见 [B 后层审计](https://github.com/luqie0106/multimodal-object-detection/blob/08bc54b/research/b_last_residual/README.md)。

同一 B 的最后三层坐标更新中位数仅 .01167/.00549/.00123 px。3 图 900 行的第二个 ReLU 全零，第五层矩阵移动约 .478%，接近纯 AdamW 衰减 .478291%。这是特定样本与端点的信号，未证明所有训练步无梯度。末级偏置仍有更新通道。直接把 RoI 特征送入训练期辅助查询，120 图 5.60%，错位控制 9.86%，原生 45.58%。保留已批 ATSS AUX 的独立判读，避免再做相同注入、仅提高后层 LR 或把三头简单拼接。


### 3.3 分辨率、尺度和域偏差

Clean1400 旧报告中，小于 32（按 1024×√归一化面积计算）的 806 个 GT 占全部 .50 漏检的 71/132，.75 仅命中 460，.90 命中 67。小物体有空间，但 12 类宏平均不是按小物体出现次数加权。宽高或中心 Oracle 均需标签，不能据此承诺涨分。

**本轮核对了训练机同一父权重的六个历史终点。** 数据来自 `runs/research/ecdet-highres-fullimage-recovery-20261217a/result/{complete,1280-train,1024-train}.json`。父模型是带密集辅助训练的 Dense1400 E50，`3bf95f4e…`，导入时只去除训练专用 dense_aux，保留检测器。固定 ECDet ×2 槽，不换 XFinal。下面各列是原始 mAP%，未重评分。

| 终点 | 单模 | P2E2 | P13E2 |
|---|---:|---:|---:|
| 1024 父本 | 56.42732 | 60.34068 | 60.41494 |
| 只改 1280 推理 | 55.81141 | 60.32313 | 60.37962 |
| 1024 适配 5,576 步 | 56.06411 | 60.29271 | 60.28797 |
| 1280 适配 5,576 步 | 56.86953 | 60.27226 | 60.32195 |
| 1024 等时 11,554 步 | 56.36698 | 60.33219 | 60.30558 |
| 1280 等时 7,569 步 | 57.45079 | 60.23027 | 60.28797 |

直接放大 −.61591，等曝光 +.80542，等时 +1.08381。等时固定 ×2 槽 −.10192/−.01761。由此可见，尺度适配有检测价值，现有替换方式未同步获益。另一个 [1280-clock 独立追加和换槽](https://github.com/luqie0106/multimodal-object-detection/blob/f9e079f/research/highres_fixed_routes/README.md)保留 IRX，新增 ×2 只 +.02320/+.05796，替 XFinal ×4 为 +.23516/+.16848。后者同时删掉另一个检测器，不能归因于单一路径的缩放。

**裁块和形状排重。** [C4 直接矩形化](MMD_spatial_rgbir_rect_rpsb_audit.md) 768×1344 对 1024² 的 NMS70 下降 3.547 pp，未做配套训练。[R29](MMD_R29_execution_report.md) 四角窗和需求选窗同亲本分别 +.6496/+.8862，追加入池均负，同槽替换只 +.0886/+.1107。[Z 的自适应重检](https://github.com/luqie0106/multimodal-object-detection/blob/40e8bfd/research/z_roi/FINAL_RESULT.md)在 B700 输给固定窗 K。K 在 [H600 三族](https://github.com/luqie0106/multimodal-object-detection/blob/9c4622f/research/z_roi/K_MATURE_RESULT.md) +.27495，到了 [IRX 成熟双池](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07/research/mature_replay/SCORES.md) −.02876/−.01114。C3 已混入 350 裁片，#197 已做目标上下文专家。W 只改变整图训练与推理的横纵资源分配，无切片回流、无新视角票、无 H600 选类。

**场景与训练曝光要拆开。** Clean 的新场景 145 图 / 共享场景 455 图为 53.484/62.064，但新场景 tricycle 0、boat 2、UAV 3。共同 11 类为 58.35/59.95，按类与尺度做相同支持的 .75 命中率约 80.43/81.45%。这些旧诊断提示样本构成效应，不能据原始差距直接认定泛化崩溃。正式成绩仍保留全部 12 类。Mixed25 相对 Clean 高约 7.57 pp 且包含 Full 同图曝光，不能用于估算新增训练回报。优先使用相同 H600 图、同折头、同标签与同母体配对，并报告新场景方向和稀类影响。

### 3.4 已有能力能传到什么位置

[第一轮融合架构报告](MMD_fusion_architecture_20261219.md)给出两条独立证据。L E6 NATIVE→FULL 单模 +2.7903，成熟池 +.0134/−.0398。P13 的净损失中 .75–.85 贡献 −.0372 pp。ECDet-X #197 CTX 比普通单模 +.1742，在 WBF 下 −.0147/−.0283，绕开 WBF 后仍 −.0034/−.0052。相对原池输入，CTX 在 .50/.75/.90/.95 仅独有 0/4/13/14 个覆盖。改良端点可能只提供另一个更好的近邻框。**新增检测的有效性需要看其在原候选根本没有覆盖的位置，以及旧框失效时能否独立胜出。**

[DEIM 成熟性](https://github.com/luqie0106/multimodal-object-detection/blob/57e96e9/research/r15_maturity_e25_e50/deim_recovery/P13_MATCHED_RESULT.md)中 E25/E50/E100 同槽对 REF 为 −.18774/−.06942/+.08090，追加为 −.19757/−.06951/−.06486。训练更成熟能修复负贡献，却未保证新增席位值得。[KD 配对续训](evidence/mmd-next-stage-20261213/kd-e10-result/README.md) E10 只比普通同剂量臂高 .01348/.02378，均未追回原母体。未重复建议延长蒸馏、密集监督或相邻种子。

[历史迁移审计](https://github.com/luqie0106/multimodal-object-detection/blob/e4bd0bc/research/h600_transfer_audit/README.md)中，最近一组同线上锚的 8 个包，每池 7 个离线正向里 3 同显、4 下降、0 显示提升。它们有选择偏差、共享亲本和显示精度限制。此处只用来限制外推，不据榜单选训练变量或调参。双池 S0 均到 SAM/Agree/HS 之前，历史 61.8 为已报告的 LB 显示分，未重新查询当前排名。不能把双池增量相加或直接加在线上锚上。

## 4. 外部检索和可迁移性

| 证据 | 这轮吸收什么 | 不能直接移植什么 |
|---|---|---|
| [AIC 城市场景多模态题面](https://www.aicomp.cn/tracks/tracks-1/3700.html) 与 [Air 参赛公开记录](https://github.com/Air-0000/AIC2026-multimodal-detection) | 同样涉及 RGB、IR、Depth 和 12 类。公开团队把获奖主线归给另一套 Co-DINO Swin-L 三模态。公开仓保留了自己的 DEIMv2 路线。 | 不同测试阶段与本校赛未证明同一。AIC 明列公开预训练许可及简单集成限制，不能跨赛搬用。公开分数不是本项目预期。获奖主线代码和权重也未在该仓公开。 |
| [Co-DETR](https://github.com/Sense-X/Co-DETR)、[DEIM](https://arxiv.org/abs/2412.04234)、[RIVA 竞赛方案](https://arxiv.org/abs/2604.02090) | 多分配监督提升训练信号，Co-DINO 可在小目标任务使用。先分开看分类头适配和定位是否仍能响应。 | 训练协同不代表多个头直接加票有益。RIVA 使用固定框标注的中心点策略，本赛宽高可变，不能直接套。 |
| [TFA](https://proceedings.mlr.press/v119/wang20j)、[DeFRCN](https://arxiv.org/abs/2108.09017)、[RF100-VL](https://arxiv.org/abs/2505.20612) | 迁移时可保留表征、隔离新头更新，按目标域重新评价。 | Train1400 并非标准 few-shot。分类适配不能证明可以解冻 7.34 GiB 的 L 或从 COCO 排名推出本地 AP。 |
| [SNIP](https://openaccess.thecvf.com/content_cvpr_2018/papers_backup/Singh_An_Analysis_of_CVPR_2018_paper.pdf)、[SNIPER 源码](https://github.com/mahyarnajibi/SNIPER)、[SAHI](https://arxiv.org/abs/2202.06934)、[QueryDet 实现](https://github.com/ChenhongyiYang/QueryDet-PyTorch) | 训练尺度与有效采样匹配，局部重检须有负例和上下文。QueryDet 说明可把高分辨率计算放在稀疏区域。 | 不能从低分辨率图二次拉伸恢复细节。当前早期错误可能让候选驱动的窗口永远看不到漏检，优先做整图 W。暂不引入稀疏卷积和新算子。 |
| [Cascade R-CNN](https://openaccess.thecvf.com/content_cvpr_2018/papers/Cai_Cascade_R-CNN_Delving_CVPR_2018_paper.pdf)、[Cascade-DETR](https://arxiv.org/abs/2307.11035) 和[实现](https://github.com/SysCV/cascade-detr)、[Double-Head](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wu_Rethinking_Classification_and_Localization_for_Object_Detection_CVPR_2020_paper.pdf) | 提议质量分布和再采样决定二级头学到什么。重新从空间特征取证可绕过失活的 query 末层。 | 不复现整套三级网络，不把不同检测器的裸分混排。B 对照要排除“只多训了同一个 RoI 头”。 |
| [AR-CNN](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhang_Weakly_Aligned_Cross-Modal_Learning_for_Multispectral_Pedestrian_Detection_ICCV_2019_paper.pdf)、[C²Former](https://arxiv.org/abs/2306.16175)、[CALNet](https://github.com/hexiao0275/CALNet-Dronevehicle)、[UG2+ 竞赛方案](https://arxiv.org/abs/2405.16464) | 弱配准、模态冲突和候选局部证据值得分别建模。UG2+ 的 ROI 分类与时序证据是两回事。 | 不假设热图边缘等于 RGB 标注边。相机时序、LiDAR 和音频不可用，不从文件名制造时序。 |

本赛禁止外部训练数据、测试训练与人工干预、外部训练推理 API。只计划复用项目已留存的公开初始化和合法 Train1400 端点。代码许可、权重来源、赛事资格分开看。[Co-DETR](https://github.com/Sense-X/Co-DETR/blob/main/LICENSE) 代码为 MIT。[EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/LICENSE.md) 和 [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/LICENSE.md) 按非商业教育研究用途评估。代码许可不自动赋予权重再发布权。课程赛摘录对公开预训练未给逐项书面放行，沿用既有项目解释，作为需确认边界保留。未引入新数据、权重、软件或他队代码。


## 5. 新申请 W · 近等像素的整图宽屏训练

**问题**　旧方形端点用更多垂直样本换取较少水平样本。若宽屏场景的宽高比、近邻间距以及横向小目标纹理是瓶颈，纠正训练与推理的横纵资源分配，可能比再次提高方形边长更有价值。反证很明确：垂直采样减少损伤细长目标、预训练仍偏好方形，或端点单模提升仍未产生池价值。

**原始输入事实。** [深度与图像来源审计](https://github.com/luqie0106/multimodal-object-detection/blob/534d4c1/research/depth_input_lineage/README.md)记录官方 Train2000 中 1,851 组 1920×1080 和 149 组 640×360，均为 16:9。这里仅借助全训练集格式清点理解图形，不使用 H600 标签选择训练图。W 对每张原始 RGB 整图直接缩放为 H×W=960×1728，无 padding，保留原训练随机变换和原图回投。相对 1280²，面积 +1.25%、水平样本 +35%、垂直 −25%。对 1920×1080，水平/垂直缩放由 .667/1.185 变成 .900/.889。缩放之比由 .5625 变成 1.0125。原图 12×12 px 的目标，在整图视图由约 8×14.2 变为 10.8×10.7 px。低分辨率 JPEG 没有新增采样信息。训练增强中的随机裁切会改变原图比例，本实验不声称所有训练裁片都无形变。

### 仅一个新训练臂

- 从 TX `runs/research/astra-dense1400-20261217a/train/final.pth` 对应的 `3bf95f4e…` E50 EMA 开始。按原脚本读母体、去训练辅助头，只有派生 anchors/valid_mask 随形状重建。沿用原 BF16 前向、FP32 损失、锁 BN、batch1、fresh AdamW、原 EMA 起点、clip .1、seed46、200 步线性 warmup，六组峰值按对为 2.5e−7 / 5e−6 / 5e−5。固定 7,569 次更新，禁止看中段分数挑终点。不补跑方形对照。
- 对照为 `ecdet-highres-fullimage-recovery-20261217a/result/1280-clock` 已存 `a55e9624…` EMA、Top300、Top100 和评分。与其逐步核对历史 `1280-updates.jsonl` 图 ID 序列、同随机变换策略、同更新数。旧入口单 worker，有独立 seed 与 32 步后恢复过程。若历史增广逐像素状态不能直接证实，只称等曝光配方对照，不能宣称逐像素反事实。两臂不等时，另报实际耗时。
- 改动入口为 TX `ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1/{contract,paired,border_resize}.py` 的形状参数、数据变换、几何检查和导出，复用原先合法边界的舍入修复。旧脚本写死两种方形和按时终止，不能直接调用旧双臂 launcher。增量只保留一个按步终止的新入口。
- 已静态核对部署源 `ecdet_x_migration_20261209/source-guarded-04/ecdetseg/engine/edgecrafter/`。在 `ecvit.py`，RoPE 使用实际 H/W，P3/4/5 从同一融合特征按两个轴插值。其中 `normalize_coords="separate"` 对 H、W 分别归一，保留该设置。横向像素恢复并不保证位置编码距离也恢复。它不具备 H2 独立的浅层信息。新 patch 网格为 60×108，三层 120×216、60×108、30×54，共 34,020 anchors，旧方形 33,600。`hybrid_encoder.py` 的位置缓存与 `decoder.py::_generate_anchors` 分别按 W/H 和 H/W 的原约定取参数。**但位置编码的展平次序需要适配，不能仅换 Resize。** 首个真实批确认张量未被 collate 再方形化、零额外旋转、角点及 postprocessor 原图宽高次序正确。首 32 步计入 7,569，测实际显存与吞吐，不进行额外筛选。
- **已定位的具体风险**。TX 配置 `config-overlay-03/ecdet/ecdet.yml` 实际启用 `use_encoder_idx=[2], num_encoder_layers=1`，X 覆盖配置沿用。部署的 `hybrid_encoder.py:387–431` 生成 (W,H) 的 ij 网格再展平，特征却按 (H,W) 展平。新末层 H=30、W=54。序号 30 的特征在行 0 列 30，旧位置通道却为 (1,0)。这与方形模型学到的“第一组表行、第二组表列”不符。复用 [fixed_position_extension](../research/spatial_rect/cpu_admission.py) 的数学语义，按 (H,W) 生成，先行后列，保持原 sin/cos 通道次序。在研究入口模型构建和缓存形成前应用，训练动态生成与推理缓存使用同一实现。对照 40×40 原缓存应不变，30×54 首行末、次行首、末格分别读回 (0,53)、(1,0)、(29,53)。解码器 `_generate_anchors` 已按 (h,w) 网格、[w,h] 分母，无需交换。未改部署源码，未运行模型。
- **为何值得重审**。[此前的反对意见](https://github.com/luqie0106/multimodal-object-detection/blob/72177d1/research/kiro/reports/20261212-resolution-geometry-ema-tail.md)包括整套重训、Mosaic 改画布、RoPE 畸变及中位采样收益小。[AIC 宽屏复核](https://github.com/luqie0106/multimodal-object-detection/commit/2f15413)提过无适配的 768×1376 单视图。现在已有真实 Dense1400 低 LR 适配脚本、方形同剂量终点和逐步日志，旧适配本就禁用 Mosaic/MixUp，故成本降至一个臂。RoPE 与效应量风险仍在。若须改骨干、重写数据管线或更换空间先验才可工作，本申请即结束。
- E05 仅比较完整单模与同源候选。第一池问题是“换输入形状能否传到原 ECDet ×2 槽”，与同一 1280-clock 比。第二个是“有无实际新增价值”，将新旧端点各作为 ×2 新流进入同一个保留 IRX 的 25 路 REF，旧分取 [f9e079f](https://github.com/luqie0106/multimodal-object-detection/blob/f9e079f/research/highres_fixed_routes/README.md)，不重算旧融合。各有 P2/P13。新增不得据结果再换 XFinal 或扫权。若原位净跌、追加亦无实质收益，即使单模上升也关掉 W，保留结果给已授权的融合研究。
- 预算来自旧 1280 实测 2.8033 图/秒、p90 .36350 秒、reserved 4,471,128,064 B（4.164 GiB），7,569 步耗 45.00 分钟。按 p90 ×7,569×1.2 加 8 分钟导出约 63.0 分钟，申请 65。使用原 6.8 GiB reserved 上限、主存 9 GiB 和无 swap。超限停，不自动降分辨率。单臂预计工程 2–4 小时，主要风险是历史导出器的方形断言与两个轴的静态缓存。新旧模型均留独立输出。

## 6. 成长端点的判读与申请

### H · 先问结构优势在真实输入上有没有出现

[H2-X 论文](https://arxiv.org/abs/2612.14489)和[结构核查](https://github.com/luqie0106/multimodal-object-detection/blob/9d5a68e/research/kiro/reports/20261219-round27-external-detector-research.md)显示它保留真实 stride8 早期卷积特征参与多尺度路径。ECDet-X 对同一组 stride16 表征插值形成多尺度。两者共享相近检测范式与训练来源，不能仅因结构名称不同就认定互补。用已批的 H2 E10 原生 id 与原单模同口径，hflip 独列，禁止把 id+hflip 的提升归给训练。参照 [ECDet-X 正式 Final50](MMD_ECDet_X_closeout_20261210.md) 56.6518 及历史 H2-M，不能把不同训练长度说成同剂量架构比较。

**何时值得续到 E25。** 若 E10 有效训练完成且单模接近现有主力，或虽未成熟但已出现多类稳定的独立正确框、固定池无明显净损害，优先 H。若单模仍在 H2-M 附近、训练后段损失与分类召回均无成长且新增流持续损伤，止于 E10。若单模强但强池下不去压缩，应先从原封存轨迹区分未入簇、同簇平均与信用竞争，不能直接把 E50 当解法。E25 后仅在总体池价值仍有支撑且相对 E10 有实际进步时考虑 E50。没有匹配评分时保留未决，不把工程缺口当作失败。

**实际入口与防错。** `5a4a54e:research/h2detr_x/e10/continuation.py` 当前硬编码 step52 和 target7000。新入口从独立验读的 E10 第 7,000 步完整 checkpoint 恢复到 17,500，条件终点 35,000，不重启 warmup。恢复 543 个 AdamW 槽、typed EMA、绝对采样和 RNG。保留 1024²、b2、BF16/FP32、clip .1、六组 2.5e−6/1e−4/3e−4、原 cosine 末值 .2。独立输出目录保护 E10/E25，避免原滚动逻辑清理起点。复用 `export_h600.py` 两视图和既定单模、追加 ×2、C3 同槽，保留各自 REF。若只拿到部分旧断点，按已批任务缺口处理，不能用未到达 E10 的时钟冒充 E10。

#195 真实 48+4 次，`astra-h2x-gpu-admit-20261219a/fresh-done.json` 中位 .54447 秒，reserved 5.111 GiB，驱动采样峰 5,396 MiB，完整单份约 857 MB。净 95.3/158.8 分钟，计入每轮独立读回、20% 训练余量和导出后申报 135/215 分钟。实机首轮重新外推，不按合成 FLOPs 定价。沿用主存 8 GiB、无 swap，按原物理锁和原安全条件运行。

### L 与 B · 学习率可以修复欠适配，不能替代缺失的梯度

L 的首要对照是同精度 E8 FULL−E7 FULL，附 E6 FULL 历史点、原始 NATIVE 与对应固定 L 槽，B E10 不变。若分类排序、主要类别和实际总体 AP 同步恢复，且至少有可辨的池贡献，建议按原 5,600 步曲线再走 2,100 步到 E11。若分类跃升但净池收益仍接近零，先核查 L 原框损失与第一轮在办旁路。若 LR 变化后几乎无响应且梯度有效，优先考虑冻结表征或任务域差异，停止投入 E15。E7 没导出时补一次原端点，不用 E6 冒充。

沿用 `ffc9777:research/swinlr_e7/{lr_core,model_step,coordinate,export_pair}.py`。原 E7 实测中位 2.66043 秒，p95 2.67812 秒，E8→11 净 93.1 分钟，E11→15 净 124.2 分钟。L 已近上限，不加分辨率、不解冻骨干、不改原内存策略。E11 可决定是否值得付后面 4 轮的成本。此次不申请同时对低 LR 与新 LR 另做长对照，原因是竞技决策只需知道整个配方能否超过原端点，代价是无法单独归因。

B 的正常 E20 轨迹必须先由原操作者完成。取同解码 E20−E10，核对新头恢复和后层更新状态。只有单模与真实池贡献继续同向增长，才考虑 B20→30。此前 E15 的 [150 更新窗口](https://github.com/luqie0106/multimodal-object-detection/blob/a211c37/research/geometry_backlog/replay/results/REPORT.md) .86061 秒/步，7,000 步约 100.4 分钟，留 20% 和导出约 135 分钟。该估算不等于今天新任务已经运行到 E15。已有 GPU/保存失败只按新任务有效终态判断。原 B50 代码 `b50_continue.py` 只说明调度可定义，现有授权不含 E30。未申请 E30→50。


## 7. 新申请 B · 用实际检测提议重新训练两阶段头

**直接改变检测器的可见信息。** 现有 Swin-B 同一骨干已能产生三种候选，且原 RoI 分支在 RPN 提议上有真实能力。希望让二级头在部署时实际遇到的 Q32、ATSS 位置上重新看图，决定前景、类别和新的四边。它能把纯查询排名靠后的几何变成有自身类别证据的检测，也可能增加同类重复。其上限受已有 proposal recall 限制。没有依据先花数小时重新训练整个骨干。

### 最小可归因设计

1. **固定 B E10**，使用已保留的 `8d6cbb8e…` 检测端点和原 1024² 等面积保比变换，避免和正在进行的 B E20 互相依赖。训练只用 Train1400。冻结主干、neck、encoder、原 query、RPN、ATSS 与原始 RoI，eval 模式一次生成同图特征。用 `research-handoff/astra-detector-20261219/export_b.py::one` 的 Q32 残差相加前升精度与 `roi._bbox_forward`，源码接口见 [route_b.py](https://github.com/luqie0106/multimodal-object-detection/blob/74ff1e9/research/codetr_swinb_route_b/route_b.py) 和 [formal_transfer.py](https://github.com/luqie0106/multimodal-object-detection/blob/74ff1e9/research/codetr_swinb_route_b/formal_transfer.py)。在训练机按已部署版本调用，不依赖 Mac 未跟踪文件作为可执行发布包。
2. **生成实际提议**。RPN 取原生前 300，Q32 取 300 个真实 query 位置、每 query 只保留一个最大类别分用于源内次序，ATSS 取原配置解码后最多 300 行。全部用 resized-image xyxy，去掉非法区域、按源内排序，消除完全相同坐标。不得用归一化原图框直接做 RoIAlign。原始头分不进入二级输出分，防止同源重复计票。固定菜单为 RPN/Q32/ATSS 各最多 100 个，源内取前列，空缺由未用的 RPN 顺序补足。三源合计最多 300，保留相同输出容量。映射至最终合法原图后按原 B 对应固定池入口处理。
3. **两份等初始化克隆**。从 B E10 的真实训练态 RoI bbox head 克隆两份，不重置 12 类与背景映射。R 臂用 RPN 前 300，U 臂用混合菜单。各自从完整前景和背景菜单按同一个原生 RoI assigner/sampler、bbox coder 和分类/回归损失训练，保持相同正负采样上限与 GT proposal 策略，记录实际命中数。禁止 GT 进入推理菜单。两臂同图、同翻转、同批次顺序和采样随机政策，采用独立新 AdamW，继承组 2.5e−5、类别与类特异回归输出 1e−4，原 B 衰减分组，前 100 更新由 .1 倍升至 1 倍后恒定，clip .1，FP32 RoI 与损失，原冻结前向精度。batch1 累积 2，2 轮，各 1,400 次更新，使用最后一步 raw 头，不选 Best。共用前向时两份梯度和参数彻底隔离。这是一个配对作业。
4. **同一遍 H600 特征的四个读数**。原 B Q32 是必须超过的现成主参考。R 头吃 RPN，R 头吃混合菜单，U 头吃混合菜单。R 混合−R 原生分离提议改变，U 混合−R 混合分离部署匹配训练。三者使用同一原 RoI 测试解码和最终限制。U 为唯一拟推进候选。用其独立检测输出同槽替换 B ×2，固定 L E6 及其余来源，不追加三个新流。报告 U 对原 B 槽和 R 混合两份强池差值。不得只在 RoI 内部优于一个较弱对照就晋级。
5. **止损与预算**。首批含实际最大支持样本、一个正负分配批、原 RPN→RoI 读出复现、两臂各一次有效更新。检查冻结参数、候选来源、GT 不泄漏、原尺度逆投与峰值，首 32 图计入正式预算。过去一次 600 图多头推理实耗 159.36 秒、reserved 1.20 GiB。2,800 张训练图共享冻结前向按此速度约 12.4 分钟，仅是参考下界。两头反向、额外 RoI、完整导出和冷启未实测，申请 80 分钟总限，reserved 规划 ≤6.8 GiB、主存 9 GiB、无 swap。若原算子不能以所需语义反向或首批外推超过预算即停，避免再搭独立训练框架。工程估计 4–7 小时，超过一个工作窗口先报告，不扩展新模型。

**历史边界**　[R22 C26](MMD_R22_cross_review.md) 是独立 Cascade 训练与旧池追加。[CAS-R](https://github.com/luqie0106/multimodal-object-detection/blob/9808a6f/research/cascade_refiner/RESULT.md)是在 B700 固定成品框上改坐标，实际 70,000 行零动作。B 的已有 RES/MLP 提案是固定 query 类、分和身份的回归旁路。今天的 AUX 是让 ATSS 提议去调用训练期查询路径。本案反向使用已训练的 RoI 分类和回归，对多种**推理提议**做正负样本适配，输出类别和几何均可改变。若原 Q32 与 ATSS 对 RPN 几乎只产生重复，或 R 混合在不训练时已经获得相同增益，则停止进一步训练。风险是 Train1400 已被 B E10 看过，训练提议更干净，部署时负样本分布可能失配。

## 8. 多模态与新范式的取舍

### 为什么不直接重启 RGB+IR+Depth 大训练

- [IRX Real/Zero/Shuffled](evidence/r12-irx-20261213/README.md) 的 H600 单模是 57.0991/57.3320/57.3620。Real 同槽对旧 RGB 池 +.0144/+.1039，没在同池做等价 Zero/Shuffled，不能证明热信息贡献。训练经过 IR 附加分支不代表推理依赖它。旧 [R46](MMD_R46_RGBIR_autopsy.md) 还显示侧路确实学习，8 图偏移边界现象不足以做整体结论。[RPSB](MMD_spatial_rgbir_rect_rpsb_audit.md)、[Query-IR](MMD_IR_semantic_and_corners_20261209.md) 已覆盖常规残差、局部特征与分数方向。
- [CMGA-R](https://github.com/luqie0106/multimodal-object-detection/blob/fdf668a/research/mcf_local_mechanisms/cmga/RESULT.md) B700 真 IR 相对 F₀ 单模 42.0728→40.4901，三族池 +.06231，对 RGB 控制 +.13147，区间跨零。早期 `c2d2982` 的 IR-only 第三种子对旧折外重排 +.283，RGB 对照 −.062。这个信号值得保留，但来源、训练标签与今日强池均不同，不能把旧重排器直接带来。
- [HIF-Depth](https://github.com/luqie0106/multimodal-object-detection/blob/dae30e0/research/depth_input_lineage/HIF_DEPTH_RESULT.md) 真实深度加掩码 43.30761，对仅掩码 43.27637、原三族 43.30131。高字节丢失真实存在，已试原码也未给出足以重训的收益。PNG uint16 与 JPEG 三通道 uint8 不具已知统一米制映射，不能把零值、缺测边界或伪彩灰度当物距。新深度项最低条件是实测跨场景、同图掩码控制下存在增量，且标定和同帧对应可核实。暂不申请。
- [S-PAIR](https://github.com/luqie0106/multimodal-object-detection/blob/37f29e7/research/practical_ap/S_PAIR_RESULT.md) 两条 IR 轨迹合槽后相对强单种子 −.15128。已有多族原生查询整体替换的 [Pre300 V2](https://github.com/luqie0106/multimodal-object-detection/blob/8bd8db0/research/hybrid_qf/dref_recovery/formal/RESULT.md) 在成熟域约 −27 pp。扩大候选和监督量不能免除目标存在与去重学习，故不另起从空集学习全部输出的大训练。

### M 条件申请 · 让 IR 在分类之前独立看一次目标

只有 B 的混合提议在未见图确有新增位置或前景/背景混淆值得解决时再考虑。沿用冻结 B 与已验证的 U 菜单，固定同一批真实提议。利用原图而非 query 末层的同位置证据，只作用于新检测器的前景/背景与类别，保留 RGB 二级回归。它不能救回完全没有提议的目标。

- 在同源图像上按 RGB 实际翻转、缩放与裁边同步投影至 IR。用每框中心 1.5 倍窗口，采样 64×64 灰阶与有效区域掩码。建立两条等容量、同初始化对照，内容分别为真实配对 IR 和同图可见光亮度。两者使用同一坐标、同样的稳健标准化及填充。不给错误配准的 IR 强行施加 RGB 四边监督。无同步映射或主导样本缺 IR 就先停，不能偷偷丢图或替成另一模态。
- 用既有官方初始化的 B 作冻结检测器，新增小分支仅作辅助分类实验。三层 stride2 卷积（16/32/64，GroupNorm、SiLU），空间池化接 13 类头。训练用真实提议的原生正负分配与单独辅助交叉熵，另把辅助特征零初始线性投影加入冻结 RoI 分类 logits，联合原分类损失，两项等权。就算融合投影初始为零，辅助头也有独立监督。新增参数同 seed，AdamW 1e−4、WD .01、100 步热身、clip .1，2 轮各 1,400 更新，主干和回归固定。此处小分支为新适配层，显式申请随机初始化，绝不以随机初始化代替检测器官权。
- 两条训练端点与原 U 同批比较，IR 端点再做跨场景固定置换干预，验证内容对应而非分支容量。置换只用于评估，禁用 H600 GT 或教师做监督。报告原 U、亮度、IR、置换的总体 AP，分别看单模和 B 固定槽。要把收益归给 IR，须超过同容量亮度、原 U 且破坏配对后有一致的损失。若亮度同样有效，支持局部细节假设，不再据此扩大 IR 任务。首 32 图实测后复核 90 分钟总限，主存 9 GiB、reserved 6.8 GiB、无 swap。条件不成立时不占卡。

**异构范式结论。** 新引入模型只有同时具备不同采样或分配机制、合格整模预训练、真实 8GB 入口，以及可在赛前跑完一个对照，才值得取代以上方向。RF-DETR 的 DINO 表征、DEIM/D-FINE 的分布回归、LT 的卷积骨干、YOLO 的密集检测、两条 Swin 及 H2 已覆盖多种来源。再购入同族更大模型、开放词汇微调、整套 ViTDet 或 SAM 大规模训练，当前都缺对本域的增量证据和已核验的成本。已有 OWL、Dense、局部视觉等资产由原任务归口，未完的工程状态不计作科学负结果。B 首先利用已经能在本机前向的两阶段分支获得独立检测读出，避免把检测器研究重新压回信用重排。

## 9. 统一验收和止损

1. **先冻结比较对象。** 全部训练仅用合法 Train1400，保持类序与同步几何。H600 600 图、4,028 GT、364 场景，按既定 E05 confidence .001、对应入口 NMS、Top300 候选与最终每图 Top100。保留 Co-DINO 自身 Soft-NMS、各模型既定截断位置以及固定池的 WBF75、C4/Best、旧折外 RealCredit、NMS90。不要拿单模 Top100 代替融合入口。不同实验使用上文列明的固定槽/追加对照，各自减自己的真实 REF。
2. **直接量传递。** 每项交付单模 mAP、固定池 mAP、候选本身对原池缺口的同类覆盖、最终一对一新增/损伤，以及损失阶段。把“其他原始来源都未覆盖”“其他来源已有、最终未中”“原来已命中但换了几何”分开。每类每档保留 TP/FP 的实际先后关系和退席身份。候选封存后才开评价标签，严禁从 GT 账本反向挑框。Δ单模接近零时不报不稳定的传递比率。
3. **报告不确定性。** 同一场景 600 次配对重抽，沿用 seed 20261207。报告五折、145 新场景和 455 共享场景及稀类贡献。所有切片、AP95、Oracle、训练损失与激活都是解释性读数。两个池不是独立确认。禁止按 H600 调阈值、替换对照、重拟合信用或对单类事后开例外。
4. **投资判断。** 建议把双池都有约 +.2 pp 或以上的真实总体信号视作优先复核量级，不设 AP95 或单折生死门。若只有几百分之一且与现有方案误差高度重合，结束该实现。若单模有约 1 pp 以上进步而池不动，先交付原始候选与净损失位置，交由第一轮独立实验检验一次，不以此自动换融合方案。若两池异号，保留差异原因和不确定性，禁止挑一个池宣称成功。所有金额和量级都是建议，不能把 H600 正向写成线上收益。
5. **生产边界。** 只有负责人另批后，才可在原完整亲本上冻结一份全链配方。变化框需要真实新提示，不能复用错误 SAM 输出。Train2000 Full、线上效果及独立域泛化必须单独记账。本报告不含自动申请、队列命令或产包授权。
