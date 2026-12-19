# MMD 融合复审｜跨图排序与冻结检测头的视觉复核

2026-12-19 · 基于 main@5a6b553 及下列独立分支快照。目标为线上总体 12 类 mAP50–95 从 61.7% 向 63.2% 推进。本文复算已归档数据，提出下一步实验。没有新增拟合、前向、候选重放、正式评分、Test1000 访问、排队或生产。

## 1. 决策摘要

**CPU 优先拆解 A-raw 的跨图排序收益。GPU 优先用冻结 Swin-B E10 的原生 RoI 头复核成熟池最终框，先只改分。** 保留正在准备的 E1–E3 几何支线。若只能分配一次短 GPU 窗口，建议将分类、回归偏移和扰动稳定性共用同一遍图像特征，合计申请上限 25 分钟。

判断依据有三条。旧池固定名单的理想排序增量中约 85.6% 来自 AP50–85。成熟双池上已有固定名单改分的小幅正信号。此前多次使用框间一致性、视觉选框和边界修正均遇到迁移困难，值得检验由本赛题检测监督学到的原生分类与回归响应能否补充现有六列输出。

**没有证据表明任一方案能单独补齐 1.5 pp。** 排序与几何会交互，Oracle、不同亲本和不同验证域的差值不可相加。优先级代表研究投入顺序，所有预算均为建议，未授权任何执行。

## 2. 复算历史 25 路池的信息空间

依据 [上限审计](https://github.com/luqie0106/multimodal-object-detection/blob/fb313d4d77ce869f2772b6856bbcf36cef45dc82/research/pool_ceiling/REPORT.md)、[构造协议](https://github.com/luqie0106/multimodal-object-detection/blob/fb313d4d77ce869f2772b6856bbcf36cef45dc82/research/pool_ceiling/PROTOCOL.md) 和 [oracle_ap.json](https://github.com/luqie0106/multimodal-object-detection/blob/fb313d4d77ce869f2772b6856bbcf36cef45dc82/research/pool_ceiling/oracle_ap.json)。O0 是旧 P13E2 体系的 HS 终态，与后文成熟双池的 S0 以及线上 26 路包各有不同。GT 参与构造，数值只描述这批数据。

| JSON 键 | 干预 | mAP50–95 | 相对 O0，pp |
|---|---|---:|---:|
| O0 | 冻结 HS | 60.6339% | 基线 |
| O1 | 固定最终框、类和数量，用真值重排 | 73.5891% | +12.9553 |
| O2_final_seats | 固定 HS 末席，真值辅助选择簇内几何 | 69.4600% | +8.8262 |
| O3 | 合法缓存原生框，同类理想选择 | 84.8432% | +24.2094 |
| O4 | 额外允许改类 | 85.3713% | +24.7374 |

### 各 IoU 段对总体增量的贡献

| 对照 | AP50–70 | AP75–85 | AP90–95 | 合计，pp |
|---|---:|---:|---:|---:|
| O1 − O0 | +6.0854 | +4.9982 | +1.8717 | +12.9553 |
| O2_final_seats − O0 | +1.4255 | +4.5154 | +2.8853 | +8.8262 |

复算方法为逐档读取 by_iou，实验减去 O0 后乘 100，分段求和再除以全部 10 档。各段已按总体权重折算。下表对 per_class 中每类的 AP50-95 做同样的百分点差，显示值单独四舍五入。

| 类别 | 理想排序，pp | 理想几何，pp |
|---|---:|---:|
| ball | +25.16 | +10.37 |
| light | +18.72 | +9.31 |
| sign | +18.69 | +7.15 |
| bicycle | +15.20 | +8.71 |
| boat | +13.08 | +7.17 |
| car | +12.84 | +8.71 |
| animal | +11.86 | +9.20 |
| person | +11.41 | +9.86 |
| garbage can | +10.88 | +9.65 |
| seat | +7.47 | +5.35 |
| uav | +5.85 | +12.18 |
| tricycle | +4.31 | +8.27 |

ball、light、sign 的排序差值较大，uav、tricycle 的几何差值更大。样本数、场景和标注习惯都可能影响差值，不据此制定逐类参数。

另一个独立对照为 S0 上的 O2（69.4163%）到 rank_O2（80.3713%），增加 **+10.9549 pp**。这里使用 O2，不能代入上表的 O2_final_seats。几何改善后排序仍有空间。审计中最终有合格框却未配对的事件仅 18 个，仍可能有大量 FP 排在 TP 前。O1 同时改变图内和跨图顺序，无法单独证明跨图校准有用。

## 3. 双池实测与历史边界

[成熟重放总览](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/README.md) · [全成绩与配对区间](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/SCORES.md) · [A-raw 与 HX 协议](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/rank-hx/PROTOCOL.md) · [迁移边界](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/PRODUCTION_PROPOSAL.md)

| 干预 | P2E2 Δpp | P13E2 Δpp |
|---|---:|---:|
| R23-B A | +0.010012 | −0.024410 |
| A-raw | +0.056925 | +0.049045 |
| P200 + A-raw | +0.056447 | +0.067285 |
| E1400 + A-raw | +0.113476 | +0.063768 |
| W-only | +0.179786 | +0.218550 |
| Hybrid X | +0.301724 | +0.191822 |

各列分别减真实 S0（60.376470% / 60.464079%）。A-raw 的场景配对 95% 区间为 [+0.0096,+0.1076] / [+0.0017,+0.1315]，两池 AP90、AP95 的新增和损失命中均为零。两个池共享图像，区间未校正多次探索。W-only、HX 的区间均跨零。HX 对 W-only 为 +0.12194 / −0.02673 pp，尚不足以支持全面开放原框。

[R27 交叉审查](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_R27_cross_review.md) 已测试固定身份重排，逐折改善也可能在合并后消失。[第一轮融合报告](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_fusion_architecture_20261219.md) 和 [六组配对表](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/evidence/fusion-20261219/paired_bands.csv) 还显示，L FULL 在 P13E2 新获 121、损伤 99 个 GT×阈值命中，总体仍下降 0.03979 pp。后续以全体合并 E05 为准。

## 4. 建议的最小实验

### A · 把跨图分数变化与图内重新排序分开

用成熟池同一张图、同一类别的最终框身份对齐 REF 和 A-raw。固定框、类别、数量与席位，不重跑 NMS。按 E05 的稳定顺序处理同分。每个池一次性封存下列名单。

| 臂 | 赋分规则 | 回答的问题 |
|---|---|---|
| REF / FULL | 保留原分 / 完整 A-raw | 对齐已归档结果 |
| CROSS | 按 REF 图内同类顺序，依次赋予降序 A-raw 分数 | 不改图内同类先后关系，跨图交错能否改善 |
| LOCAL | 按 A-raw 图内同类顺序，依次赋予降序 REF 分数 | 保持每图每类分数集合，换框的相对次序是否有用 |
| SHUFFLE | 按类别、同类框数、REF 最高分所在十分位分组，按图名排序，循环错配 CROSS 的整组降序分数，单例不动 | 图像与分数变化的对应关系是否有价值 |

先比较 CROSS−REF、LOCAL−REF 和 FULL−REF，再看 CROSS−SHUFFLE 及 FULL−CROSS。分数并列可能限制 LOCAL 的实际换序，记录有效换序、单例和错配比例。确认无截分、序列化精度或 Top100 变化。CROSS 的同图同类匹配身份应保持，逐档核验。LOCAL 也可能改变某一框相对其他图片的位置，不能把两臂当作可加的因果分解。若 CROSS 有效但未胜错配，不能归因为逐图识别。若没有逐框归档，先核算用原协议恢复的成本。

### B · 让冻结 Swin-B E10 评价成熟池的最终框

[第二轮检测器研究](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_Astra_round2_detector_20261219.md) 提议把 B 自身的 RPN、Q32、ATSS 提议送入 RoI 头并做匹配训练。本建议直接输入成熟池冻结的最终框，不训练，不改变几何，不向 WBF 增票。先在与 A 相同的两份 S0 上研究。每图只提取一次特征，两个池可合并提议后按行身份还原。

1. 复用原 B E10 的预处理、类别映射和原生 bbox coder。把归一化原图框映射到实际缩放后的 xyxy，用原生 RoI 路径读取当前类别、背景、最强竞争类响应以及当前类回归框。首批复现原生 RPN→RoI 读数，核对裁剪、尺度逆投和行对应。
2. 只读分类、前景背景差、类别间隔、回归前后 IoU 和四边位移。回归结果不写回提交坐标。分类信息可能强化重复框，也可能给真实但漏标的目标加分。
3. 在读 H600 标签之前固定唯一的分数修正规则、幅度及错配对照。若需要拟合，只用合法且源端点对应的未见场景数据。没有可比监督时保留无拟合诊断。比较原分、仅分类响应、仅回归偏移和真实对错配信息。对有价值的分数沿用 A 的 CROSS 分解。
4. 若仅有诊断相关性而总体 AP 不改善，停止该规则。若总体改善但与错配一致，暂不归因于视觉信息。相同图像与重叠训练数据会产生共模误差，冻结头并非统计独立的裁判。

历史边界见 [R24 视觉选择及边界头](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_R24_execution_handoff.md)、[CAS-R 正式零动作](https://github.com/luqie0106/multimodal-object-detection/blob/9808a6f406912ce041a9b706ab7aef0e34d79adf/research/cascade_refiner/RESULT.md) 和 [PBJ-X0 排重及条件诊断](https://github.com/luqie0106/multimodal-object-detection/blob/04a9d7ad9e15afc818d06ccbeece3aa974f1ed0e/research/visual_pair_conditional/README.md)。PBJ-X0 已在 B700 的 28,656 框对上停止。新问题是检测监督下的原生响应能否改善最终名单的全局排序。CAS-R 零动作无法判定有效改框后的收益。

### C · 以回归稳定性补充分数信息

与 B 共享特征。对原框增加四个对称的小幅平移提议，水平、垂直各正负一次。运行前冻结相对位移，记录越界裁剪与有效扰动数。将每个提议按原类别回归，得到一组同坐标系的预测框。

- **U** 为四条回归边的标准差分别除以原框相应宽或高后取均值，反映扰动后的离散度。
- **D** 为 1 减原框与平均回归框的 IoU，反映系统偏移。

分别比较仅分类、仅 D、加入真实 U、加入按同类同尺寸同分段错配的 U。后两臂使用完全相同的基底和映射。只评价原席位，保留低稳定性框。密集场景中多个扰动可能收敛到同一错误邻居，需单报重复 FP 和损伤。若 U 不优于等成本错配或未超越简单对照，停止增加扰动次数。

**外部证据及适用范围**

- [IoU-Net，Jiang 等，ECCV 2018，图 2](https://arxiv.org/abs/1807.11590) 在其 IoU > 0.5 的样本中报告分类与定位置信度分别和真实 IoU 相关 0.217、0.617。支持把两种信息分开测量，不能据此假定冻结 RoI 具备专门质量头的能力。
- [Soft Teacher，Xu 等，ICCV 2021，式 7 与图 3](https://arxiv.org/abs/2106.09018) 用扰动后回归方差筛选半监督回归伪标签。本提案将该观测用于融合末端排序，必须另行验证。
- [Seeing without Looking，Pato 等，CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Pato_Seeing_without_Looking_Contextual_Rescoring_of_Object_Detections_for_AP_CVPR_2020_paper.pdf) 研究利用同图上下文对现成检测重评分。可作为排序目标的参考，不能证明 CROSS 会有效。

### D · 分开处理明确背景和疑似漏标

[Clean1400 高分误报审计](https://github.com/luqie0106/multimodal-object-detection/blob/9f7a7e6af928bedad4f908ff5e7727332d3257b3/research/clean1400_hard_fp_audit/README.md) 对 sign、car、light 的 64 个特选远离标注样本做人工复核，36 个疑似漏标、13 个未决、10 个类别或规范冲突、4 个明确非目标、1 个疑似定位错误。样本经过筛选且仅一人判断，36/64 不能估计全数据集漏标率。

沿用 [B700 合法监督提案](https://github.com/luqie0106/multimodal-object-detection/blob/9f7a7e6af928bedad4f908ff5e7727332d3257b3/research/clean1400_hard_fp_audit/B700_NEXT.md)。确认正例与确认背景正常监督，对未决样本测试忽略负监督。保留原监督对照。H600 个案不进入训练，不修改标签。若测试域也存在漏标，视觉上正确的加分可能降低官方 AP。

### E · W-only 收益归因和备用几何

W-only 改变信用前分数、见证被消费的顺序和可能入席的候选。先检查是否保留了两条路径的完整候选身份与评分上下文。若可精确恢复，比较原 REF、原名单换 W-only 分、W-only 名单恢复原评分、完整 W-only。无法对齐时只报告共同支持范围和独占行，不用近邻框伪造完整反事实。视觉信号先在 B/C 独立成立，再考虑与 W-only 联合。

- [E1–E3 说明](https://github.com/luqie0106/multimodal-object-detection/blob/602ed35a9848281e877ba85cc49d7395a8cd071e/research/e13_fixed_list/README.md) 与 [实际选择代码](https://github.com/luqie0106/multimodal-object-detection/blob/602ed35a9848281e877ba85cc49d7395a8cd071e/research/e13_fixed_list/mechanism.py) 在 602ed35 仅列 A、O、C、G、P。建议补 G0，使用相同见证和十档 IoU 数，取消对已被前缀解释档位的扣除，平局仍取普通框。G−G0 检验剩余集合信息，G−A 检验实际净收益。若两者选择恒同，报告不可辨。不得事后把 G0 写为原冻结臂。
- [E4 独立集合解码](https://github.com/luqie0106/multimodal-object-detection/blob/ee9dd6549272ecd58dfc483cb19112a83fdf11dc/research/e4_independent_set/README.md) 已有单独实现和资源记录，所引快照没有正式 AP。它可检验无法形成成对锚的独占候选。
- [L FP32 原框旁路回执](https://github.com/luqie0106/multimodal-object-detection/blob/b233d7526445ccbfcba2307303d798197d66ad81/research/pool_lr_dose/L_FP32_NATIVE_BYPASS_ADMISSION.md) 记录资源准入被拒，机制正负仍未知。

## 5. 资源与裁决

| 建议顺序 | 项目 | GPU 分钟 | CPU 核分钟 |
|---|---|---:|---:|
| 1 | A-raw 排序拆解 | 0 | 8 |
| 2 | E1–E3 与建议新增的 G0 | 0 | 10–12 |
| 3 | 冻结 RoI 复核 | 15 | 20 |
| 4 | 共用特征的扰动稳定性 | 追加至多 10 | 15 |
| 5 | W-only 归因 | 0 | 25 |
| 6 | E4 | 0 | 18 |
| 7 | 漏标敏感监督 | 审计后再估 | 审计后再估 |

B 的既有 600 图多头推理参考值为 159.36 秒。新 RoI 数量和缓存成本尚未测量。首批计入预算，按实测外推，超过单项上限或原资源守卫拒绝即停。无自动续项。

所有新名单先无标签封存，再按 E05 同时报告 P2E2、P13E2 的总体 12 类 mAP50–95、逐档及逐类差值、实际动作量、重复误报和救回损伤。沿用原 364 场景、600 次配对重抽、145/455 子集与折别描述。全体合并评分优先，不根据各池结果事后挑规则。两池共享样本，方向一致仍须独立验证。线上成绩只能由另行授权的正式提交确认。
