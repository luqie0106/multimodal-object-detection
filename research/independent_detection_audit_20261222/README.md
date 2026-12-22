# 从 61.9% 到超过 62.5%｜MMD 独立检测科研审计

2026-12-22 · 截止 12 月 27 日 · 唯一主指标为官方 E05 十二类 mAP50–95 · 数字涉及两个池时按 **P2E2 / P13E2** 排列。AP 为百分数，Δ 为百分点（pp）。

**审计建议**　保留 #250 Guided-C2 Hard ×2。负责人确认 #343 K 与 #250 都显示 61.9%，没有换母体。若按一位小数的榜面判断，首次可确认超过 62.5% 的显示值是 62.6%。从 61.9% 的显示值到 62.6%，十二个类合计须多 8.4 个 AP 点，或仅靠 .90/.95 两档时每档平均多 3.5 点。底层精确分未知。**没有一条已核实路线能承诺这个量级，也不能把各臂增量相加。**

建议先把训练资源给**能直接测出边界往哪边移的原生检测头**。若训练侧的边界方向测试失败，马上转向第二条。只有第三、四项的训练域证据够强才为它们排正式卡时。旧 #343 不重交，不用榜分给任何一项选参数。

| 优先级 | 新的实验变量 | 最便宜的反证 | 单独立项的初始剂量与估算占卡 |
|---|---|---|---|
| 1 | H2-X 读取相对两边的有符号外观，分开学习中心偏移和尺寸误差 | 同一批边，保存极性是否胜过抹掉极性和方向错配 | 冻结主干，三头各 2,100 步，约 35–70 分钟 |
| 2 | 把开放词汇教师的实例语义转入强检测器，解除教师框必须更好的限制 | 给定训练 GT 区域，几何不优样本中是否仍有独立语义 | 三臂各 1,400 步，约 60–100 分钟含预取 |
| 3 | 全图学习完整范围，局部窗口只为可见边提供确切位置，人工截断边给单侧约束 | 正确识别切口是否降低跨窗系统偏差 | 冻结局部特征，三臂各 1,400 步，约 65–105 分钟 |
| 4 | 热红外只学习同景内实例与背景的差异，用局部置换消除场景捷径 | 真热块是否胜过同图邻域、等面积 RGB 和异景同类 | 训练轻量分支，三臂各 2,100 步，约 35–75 分钟 |

以上均为**待验证假设与计划量级**，没有启动任务。四项独立排序，预算不要求全部消费。新算子和缓存代价都未计时。路线 3 的三臂预算假定普通臂可严格复用。附 [逐类差值表](effects.csv) 与 [可复算脚本](recompute.py)。下文链接均指向固定提交，文末列出原始聚合文件。

## 1　证据的边界

**已核实**指我读取了远端代码、合同、聚合表或收据，或在这些表上重做了算术。**负责人回报**指显示榜分。**推断**用于解释可能的机制。**假设**只用于设计后续检验。打开主线 [仓库约定 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/AGENTS.md)、[赛规 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/COMPETITION_REQUIREMENTS.md)、[实验口径 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_experiment_practice.md)、[E05 代码 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/e05_competition_eval.py)，按快照枚举 218 条主线提交记录、294 个可见分支，分阶段追读 R0–R47 和后续独立支线。分支数含工程与生产分支，未逐份阅读所有日志或所有分支全文。三项重点审计按指定 SHA 读取，未用主线时间推断旁支结果。

| 记号 | 含义和可回答的问题 |
|---|---|
| A700 → B700 | Train1400 内部按场景分割的开发对照。多轮提出假设、裁决、复查都用过 B。训练母体若已见 B 就失去此含义。 |
| H600 | 600 图，4,028 GT，364 个历史场景组。455 图与训练共享场景，145 图为未共享场景。场景组是历史代理。后者仍属于反复查看过的 H600。 |
| A、F | A 为 27 路研究池，L/B 在内，H2-X E10 双视图合一替 C3×4，S0 为 60.663975 / 60.707822。F 为相同路径的 Mask V2 E5，进池时 A 追加 F×2。若 X 从 F 派生并按相同配置独立追加，X−F 才能比较这次改动，X−A 包含引入整条流的效果。两池共享样本和大量成员。 |
| 生产配方 H600 迁移 | [精确配方 · 3e10eb7e](https://github.com/luqie0106/multimodal-object-detection/blob/3e10eb7ea88377cbc3be47003cc1633bcf32d076/docs/evidence/dot-astra62-exact250-h600-20261221/README.md) 的 REF 有 29 路、总权 52.5、C3 和 Guided，执行到 SAM33、Agree20、HS、TXT8。Full 检测器及部署头见过 H600。只能检验接口和替换代价。该文的 A/B/C 是另三个臂，本文称迁移 H/I/追加 I。 |
| 榜分 | 按负责人回报和归档显示值。GitHub 不能核验平台底层分数。指定提交没有 #343 的完整生产输入、逐项收据与包身份链。本报告将其记为 K 包同分，不声称证明它与研究 K 的每一个输入相同。 |

没有访问训练主机、原始图片、逐图预测、私有 NPZ 或任何 Test1000 内容。下文“复算”限于私库可读的聚合字段。旧脚本记录的逐图复验与我在此重算的差值分列。没有新置信区间、训练、推理、平台提交或资产变动。

## 2　本次新增的五项检查

### 2.1　同一种追加操作留下了跨模型的类别变化

**复算。** 把 [逐类表 · f488eb42](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/class_ap.tsv) 的 13 个端点，三次指定提交的 13 个额外读出，#338 三臂、#339 三臂、FST 三臂、OWL/Detic/OmDet、YOLO 四臂放回相同 A、相同 ×2 追加合同。F 与历史 Mask E5 两池逐类差误差 < 5×10⁻¹¹ pp，只计一次。共 42 个端点、84 次池比较、1,008 个逐类差值。表中计严格正值，绝对值 ≤10⁻⁷ pp 记为数值零。这里的分母是可统一读出的端点，**不代表 42 次独立训练或随机试验**。

| 类别 | H600 GT / 场景 | 145 图 GT | P2 正数 / 42 | P13 正数 / 42 | 两池中位类 Δ | 两池异号数 |
|---|---:|---:|---:|---:|---:|---:|
| person | 1542 / 192 | 375 | 33 | 19 | +0.06504 / −0.00101 | 14 |
| boat | 40 / 13 | 2 | 2 | 5 | −0.32321 / −0.09725 | 7 |
| animal | 833 / 161 | 175 | 29 | 30 | +0.11096 / +0.07917 | 7 |
| seat | 161 / 39 | 36 | 27 | 29 | +0.13825 / +0.19517 | 4 |
| sign | 218 / 93 | 71 | 36 | 29 | +0.15287 / +0.07022 | 13 |
| bicycle | 203 / 43 | 48 | 2 | 33 | −0.21772 / +0.12409 | 31 |
| car | 439 / 53 | 124 | 35 | 34 | +0.13207 / +0.16021 | 1 |
| ball | 25 / 9 | 9 | 13 | 19 | −0.05256 / −0.11739 | 8 |
| light | 412 / 70 | 57 | 39 | 42 | +0.31888 / +0.45185 | 3 |
| garbage can | 74 / 44 | 25 | 11 | 0 | −0.09993 / −0.23192 | 11 |
| uav | 71 / 14 | 3 | 16 | 34 | −0.01481 / +0.01778 | 20 |
| tricycle | 10 / 5 | 0 | 42 | 20 | +0.58382 / 0 | 4 |

- **P2 三轮车 42/42 为正，P13 垃圾桶 42/42 为负，P13 灯具 42/42 为正。** 自行车在 31 个端点异号。原先只看 13 端点得出的灯具共性有例外，加入 YOLO 后 P2 降到 39/42。按每条主要轨迹只取末端、舍去 Mask 的派生头，固定取 OIV7/COCO E3、Mask E5、Sparse U3500、SABL E5、三种开放模型、FST-F、两种 YOLO E40 共 11 项，P2 三轮车仍 11 正，P13 垃圾桶仍 11 负。
- 官方总体双正 30/42。按原分母扣掉灯具的贡献还剩 24，再扣掉三轮车剩 19。后两项是事后风险诊断。**不能给每条流固定扣一个“虚高值”**。Mask E5 余十类贡献仍 +.01744 / +.07209 左右，Sparse U3500 约 −.2077 / −.2102。对 K 的几何净贡献还需看同容量对照。
- [逐组事件 · f488eb42](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/cohorts.tsv) 的 13 条轨迹在 .50/.75/.85/.90/.95 上，三轮车两池合计 130 行新增和损失都为零。另外，[Detic · a1ad59a9](https://github.com/luqie0106/multimodal-object-detection/blob/a1ad59a9df40729f80abed2efb0ecfc530ff3915/research/detic-zero-h600-20261222/AGGREGATE.json) 三轮车在完整十档也是 0 得 0 失，类 AP 却 +.64498 / +.14851。P2 仅此类贡献 +.05375，超过整包 +.04125。**相同目标有没有被命中与这些命中在精确率曲线上的位置是两个量。** 五档表不能替另外五档作证。
- [OWL · 789816db](https://github.com/luqie0106/multimodal-object-detection/blob/789816db7ec7ffb7883d698a3fd62207bab77bd8/research/owl-modern-h600-20261222/AGGREGATE.json) 单模 16.75962，追加 +.05479 / +.06764。灯具与无人机合计贡献 +.05885 / +.07823，余十类为 −.00406 / −.01059。这两类在十档的严格独占与新增 TP 交集为零。[OmDet · 4d4bfc85](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/evidence/h600-mature-dual.json) 单模 18.10666，追加 +.09634 / +.05253，新景 −.00477 / −.18143。开放预训练值得在区域识别上另测，直接把分数上涨解释为“找到了此前从未发现的物体”缺证。

**换一批端点，类别涨跌还能复现吗？** 每个池分别取历史 13 个端点。对每个端点，先从十二个类增量中减去它们的均值，消除总体 mAP 的涨跌。再按类取 13 个数的中位数，重新去均值，作为该池的参照向量。对另外 29 个端点做同样的逐臂去均值，计算它们与参照向量的余弦，即逐类 Pearson 相关。然后用其中 12 组直接差替代对 A 的差，观察同一模式还剩多少。

| 用来比的量 | P2 正相关数 | P13 正相关数 | 中位相关 P2 / P13 | 相关绝对值中位数 P2 / P13 |
|---|---:|---:|---:|---:|
| 其余追加端点相对 A | 28/29 | 28/29 | +.8375 / +.4321 | .8375 / .4321 |
| 同上，去掉 light、tricycle 后重新计算 | 28/29 | 18/29 | +.7306 / +.1518 | .7350 / .3802 |
| 同一实验内直接相减 | 6/12 | 4/12 | +.0463 / −.1696 | .2095 / .2305 |

十二类下仅有的反向例子是 P2 的普通 YOLO E40（−.1253）和 P13 的 P2 检测头 E20（−.2652）。直接对照取 GT−GS、CT−CS、J−D、K−Y、N−Q、OI−OV、OI−OM、#338 T−R、#339 T−S、FST T−S、YOLO 两个时钟各自 P2−普通。后两组连颈部一起变，OI 又重复出现，各对照的干预强度不同。

**如何解读。** 即使不知道另一个端点总体涨跌，也常能猜到哪些类相对受益。P2 这点对去掉两个类仍稳健，P13 明显较弱。直接差更小，也更易被噪声影响。重用相同 A 的误差、同家族派生头、相同的图和相同的加入方式都会制造相关，不能从表中分出各自份额。这是事后描述，不做独立样本显著性推断。可以据此提出一个可反驳的预测。若某项增量主要来自独有的视觉证据，真臂相对于同容量、破坏该证据的对照，在对应目标上也应保留净增益。

**推断和可排除的解释。** 一直同方向的类，可能受相同的输入路径、分数尺度、稀类曲线、相同场景以及原检测流弱点共同影响。[追加实现 · 4d4bfc85](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/omdet_score_frozen.py) 明确断言追加后权重和从 42.5/46.5 变到 44.5/48.5，[同池评分 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/box_score.py) 对齐固定路径。若只是对所有同类分数乘同一个正数，且入选集合、顺序、框都不变，则 E05 不变。因此分母变化本身还不能解释结果。需要查它是否与旁路、离散取舍或非线性头交互。

**最低成本排错，非研究主线。** 在已有候选上只做一次无信息对照。先重放 A，再注册相同追加槽、权重、元数据与张量结构，每图输入合法零行，禁止伪框。核实源确实计入总量。若实现自动删空源，记作无干预，不能强造新规则。额外只读比较已经有的真实臂中该类零原生行的图，按阶段记原有候选身份、同类分数顺序、赢家及全体 AP。空源若使旧类出现类似变化，就得到无新增视觉信息的直接反例。若不变，只排除空源本身，仍要查真实流与旧流交互。预算估计 2–3 次 CPU 双池回放，不重读图、不改发布逻辑、不扫权重。只用于解释 42 个结果。

### 2.2　一个共用普通续训对照，能让八种处理都显得“更能泛化”

**复算。** 对齐 [背景 · cab22c57](https://github.com/luqie0106/multimodal-object-detection/blob/cab22c57db74b7687f7a8a85a22ba3be099da22b/docs/evidence/p2-swapguard-20261221/formal-aggregate.json)、[回放 · 095653d6](https://github.com/luqie0106/multimodal-object-detection/blob/095653d68e14e2000dc802ea6cbe2ec55986ec63/docs/evidence/dot62-q-spatial-h600-20261221/aggregate.json)、[细节 · 0cc1bbb1](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/final-aggregate/scores.json)、[次序 · 8a78e917](https://github.com/luqie0106/multimodal-object-detection/blob/8a78e91798b11129763e54d0254831cdcfde7731/docs/evidence/dot-astra62-depth-ordinal-20261221/official-score.json)。普通 E12 即 O 和 E10 的单模、双池总体、逐类、逐档、145 图十档及总体字段跨表数值相同。四组各两臂，每臂从 H2-X E10 走 1,400 步。下表是不同问题的答案。

| 臂 | H600 单模对 O | H600 双池对 O | 145 图单模对 O | 145 图双池对 O | 145 图双池对 E10 |
|---|---:|---:|---:|---:|---:|
| 同图 I | −0.35821 | +0.07141 / +0.09757 | −0.83278 | +0.23108 / +0.10626 | −0.05623 / +0.04858 |
| 跨景 X | −0.29613 | +0.04607 / −0.06119 | −0.15790 | +0.23647 / +0.02455 | −0.05084 / −0.03313 |
| 真实回放 Q-T | −0.10516 | −0.01037 / +0.00652 | −0.98884 | +0.01246 / +0.04671 | −0.27485 / −0.01097 |
| 反向 Q-S | −0.55605 | −0.02600 / +0.02018 | −0.37188 | +0.09944 / +0.08669 | −0.18787 / +0.02901 |
| 空间细节 D-T | −0.24098 | +0.11479 / −0.03572 | −0.36775 | +0.19240 / +0.07837 | −0.09491 / +0.02069 |
| 低通 D-S | −0.21001 | −0.04086 / −0.05055 | −0.16191 | +0.07651 / +0.00802 | −0.21080 / −0.04966 |
| 真深度次序 T | −0.23453 | +0.08160 / −0.03827 | −0.47017 | +0.07375 / +0.04061 | −0.21356 / −0.01707 |
| 错位次序 S | −0.30114 | +0.00094 / +0.01197 | −0.38287 | +0.10890 / +0.01786 | −0.17841 / −0.03982 |

八臂相对 O 的 **145 图单模全部下降，双池 16 个差值却全部为正**。其中包含反向框、低通和错位深度。O 本身相对 E10 的新景双池为 −.28731 / −.05768。改用 E10，八臂在新景 P2 全负。全 H600 兼胜原 E10 两池的只有同图背景交换 I。加入 O 和 [E11 · b987b247](https://github.com/luqie0106/multimodal-object-detection/blob/b987b24790d9fc732137e5184b648a4ada20e64d/research/q-e11-followup-20261222/E11-recovered-aggregate.json) 两个早端点，11 个同槽输出对 E10 的汽车类两池全部负，船类 P2 为 10 正、P13 为 0 正。E11 没有等步普通臂，不把 E12 的 O 当 E11 因果对照。

**推断。** 多个假设共用同一个偶然不利的参照，可能被误读为独立的泛化证据。普通续训控制时钟，E10 控制部署机会成本，错位臂控制额外容量。三者不能互换。I−O 为 +.07141 / +.09757，而 I−E10 只有 +.04163 / +.05097。I−O 的 P2 去掉球、无人机和三轮车的贡献只剩约 +.0007。I 仍是这些端点中值得保留的强对照。它对精确配方的历史结果见第 2.4 节。

### 2.3　约 7 pp 的“新景差距”主要是一个空类

[E05 代码 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/e05_competition_eval.py) 的 `ap101` 在无 GT 时返回零，主循环仍遍历十二类。[场景支持 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/sensor-scale-20261221/novel.json)、[R30 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R30_astra_research.md) 确认 145 张图全部 1080p，三轮车、船、无人机分别 0、2、3 个 GT。只为诊断，取两组均出现的十一类，全集用 `(12×mAP−三轮车AP)/11`，新景用 `12×mAP/11`。

| 体系 | 官方口径 全集 → 新景 | 共同十一类 全集 → 新景 |
|---|---:|---:|
| A P2 | 60.66397 → 53.74408 | 58.54162 → 58.62990 |
| A P13 | 60.70782 → 53.68031 | 58.49821 → 58.56033 |
| A+F P2 | 60.75759 → 53.36988 | 58.58974 → 58.22169 |
| A+F P13 | 60.82413 → 53.28883 | 58.61801 → 58.13327 |
| 生产配方迁移 REF | 69.75245 → 65.77789 | 67.67509 → 71.75770 |

**结论。** 不能用 60.66→53.74 推断跨场景崩溃，也不能反过来宣称泛化无损。两组的分辨率、类内难度及场景权重都变了，全集还包含子组。生产迁移有训练重叠。相同 145 图上的 F−A 仍为 −.37420 / −.39148，空类不会制造这个配对符号。按十二类分母保留正式成绩，稀类集中度与共同类分析另列，不把 145 作为 Test1000 的替身。

### 2.4　把 I 追加到 #250 迁移配方，十二类全部下降

[配方分数 · 3e10eb7e](https://github.com/luqie0106/multimodal-object-detection/blob/3e10eb7ea88377cbc3be47003cc1633bcf32d076/docs/evidence/dot-astra62-exact250-h600-20261221/SCORES.json) 对同一组图、同一全后端、同一 C3 母体给出如下结果。百分数由 JSON 的 0–1 值乘 100 得到。

| 迁移方案 | mAP | 对 REF | 145 图对 REF | 解释 |
|---|---:|---:|---:|---|
| REF，#250 配方 | 69.75245 | 0 | 0 | 生产兼容性基准 |
| H2 E10 替 C3 | 69.73266 | −.01979 | +.04744 | 与研究 A 成员不同 |
| I E12 替 C3 | 69.77919 | +.02675 | +.08185 | I 对 H2 E10 +.04654 |
| 保留 C3 再加 I | 69.21757 | −.53488 | −.50106 | 十二类都低于 REF |

追加 I 的十二类差值按官方顺序为 −.363、−.833、−.436、−.120、−.534、−.102、−.501、−1.012、−.231、−1.033、−.993、−.262。相同 I 换槽与追加相差 .56162 pp，远大于同槽 H→I。该差同时包含 C3 的去留、总量和成员关系，不能单归于某一道后处理。**这是新检测器需要在真实替代位置检验的直接证据。** 不为此新开融合参数研究。

### 2.5　线上反例的分母

[线上表 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/fusion-round4-20261219/transfer.csv) 有 11 个历史配方，前 10 个对 61.7，最后一个 E4 对 61.8。前十中 S0 双正八个，显示分提升 1 个、持平 3 个、下降 4 个。W-only、IR-Bag T 与 L 单加持平，Hybrid X、H4-X 均 61.5，两种 1280 均 61.3，LB 61.8。E4 相对 LB 两池 +.1596 / +.1604，显示 61.7。另有 [IRX · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/r12-irx-20261213/production/online.json)、[IRX Full · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/irx-full50-20261214/production/online.json) 同 HS 的真实和黑 IR 均报 61.7。样本经过主观挑选、共享母体和模型，不能拿 1/8 当下一项成功率。

[1280 · f1a4c142](https://github.com/luqie0106/multimodal-object-detection/blob/f1a4c1425782368373459a80cd6d90c84b97fea8/research/highres_fixed_routes/result.json) 的 1280 换 XFinal 两池 +.23516 / +.16848，其中三轮车 .75 和 .80 两格合计贡献 +.17177 / +.07394。十档整类贡献 +.20338 / +.04268。低成本复算能揭示集中度，不能解释 Test1000 哪个类掉了。显示分相同也只证明在当时精度下无可见突破。

**正向反例也要对称审计。** [第七轮 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_detector_round7_results_20261220.md)、[Guided 迁移 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/detector-round7-20261220/guided-transfer.csv) 的 #248 hard/generic 各 2,800 次更新，各 176 个额外正分配，单模为 0.3854% / 0.3743%。hard−generic 的成熟双池只有 −.0032 / −.0024 pp。#157 的 61.8% 加 hard×2 成 #250 后回报 61.9%。这里缺同生产母体的 generic 榜分，不能把整个 .1 pp 归因于 hard 监督。反过来，S0 略负也不足以否决独立低成本验证。

## 3　三次重点提交的合同审计

### 3.1　5efa0503f2e2848aa3d704bc923fda50566a8293

[区域分数 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/evidence/region-score.json)、[区域验读 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/evidence/region-audit.json)、[独立核验 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/evidence/independent-review.json)。仓库验读器记录 15 份 E05、1,800 个类×阈 AP、604,200 个赢家单元一致。外层服务在完成评分后以退出码 2 报错，原状态保留。能支持“评分文件有独立验读”，不能凭一个日志末尾证明训练或外层任务全程成功。参见 [区域实验 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/README.md) 的执行说明。

| 读出 | 单模 | 相对 F 单模 | 相对 F 双池 | 相对同容量扰乱臂双池 |
|---|---:|---:|---:|---:|
| F | 27.55763 | 0 | 0 / 0 | — |
| GT 真 COCO 回归通道 | 29.49873 | +1.94110 | −.02315 / −.03121 | −.03919 / −.04641 |
| CT 局部语义 | 28.87886 | +1.32123 | +.01363 / +.03799 | +.00534 / +.04860 |

GT 是通道名称。[通道实验 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/REGIONS.md)、[region.py · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/region.py) 显示原 F 把 80 组回归压到一组，再向十二类复制。G 恢复了被压掉的差异。对 GS 单模 +1.13609，另一个 A→B 同剂量直接回归对照 G−R 只 +.24303（[迁移 · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/TRANSFER.md)）。旧 27 路任意类均无 .90 几何时，正确类全解码 40→51，发布后 14→15，GT 支持且最终新增只有 1/0。GT−GS 在 145 图反而 +.22222 / +.22557，GT−A 仍 −.00669 / −.15470。**保留类别条件几何，否决直接移植同读出。** [Swin-B · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/evidence/swin.json) 的 24 训练景探针中 Swin-B 原生已有分类别回归，真通道两折 MAE .42579/.46622，高于原生 .29806/.33794。并未证明所有强模型都不受益。

### 3.2　68739a11572eb3976463c1b84ca9726343cd64d1

**发现一，K 里“从哪侧读”和“改哪个量”没有形成对称关系。** [field.py · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/field.py) 中 `axis` 为右、左、下、上。每侧只比较半径 .55 和 1.3 倍的两次取样，`field.diagonal(...)` 取方向轴和四维输出的同序对角项，直接加到 `delta`。[landing.py · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/landing.py) 与 [torchvision BoxCoder 参考实现](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/detection/_utils.py) 中的四维是中心平移和对数宽高。

| 取样位置 | 实际直接修正 | 缺的对称测量 |
|---|---|---|
| 右 | dx | 相对左侧的位置 |
| 左 | dy | 上下边的位置差 |
| 下 | dlog w | 左右边的距离 |
| 上 | dlog h | 下边的证据 |

这只描述新增线性路径。预训练 token 有上下文，原框仍可携带全图信息，故这是可挑战的结构限制，**不是坐标文件损坏或指标无效的证据**。另一个近邻 [detail.py · 0cc1bbb1](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/detail.py) 的空间 D 用正常四边，但在送入最后一层查询前执行 `diff(...).abs().mean((1,4))`。每个法向位置只余跨通道、跨切向位置平均的变化强度，差分极性和沿边一致性都丢失。两条独立路线各自缺少一部分测量，形成路线 1 的直接动机。

**发现二，开放梯度的实际量级很小。** [J 训练 · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/H/fit-5.json) 中五轮每轮四个批次，在 J 的回归权重上分别取交叉熵和定位损失梯度。逐批范数比中位 2.246%，最大 5.421%，余弦中位 .0741，7/20 次为负。只是这一个参数张量的抽样梯度，不能推成 AdamW 的实际步长。J−D 单模 +.01484，双池 +.00910 / +.00080，新景 −.01588 / −.00008。可确认梯度非零，缺少其改善检测的证据。

**发现三，应该问 K 相对 Y 还剩多少。** Y 沿用 K 的分类，撤回几何。按 [K/Y · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/partsH/pool/summary.json)、[集中度 · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/concentration.json)、[交集 · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/intersections.json) 复算。

| 对比 | 总体双池 Δ | 扣三轮车贡献，仍除 12 | 145 图双池 Δ |
|---|---:|---:|---:|
| K−A | +.20646 / +.24713 | +.06007 / +.14341 | −.23987 / −.30702 |
| K−F | +.11284 / +.13082 | +.01596 / +.03358 | +.13433 / +.08446 |
| K−Y | +.12822 / +.10023 | **+.01896 / −.00350** | +.14095 / +.04973 |
| J−D | +.00910 / +.00080 | +.00237 / +.00080 | −.01588 / −.00008 |

K−Y 的单模为 −.33293。K 对 F 的三轮车 .95 多一个 TP。逐目标交集文件直接证明**J** 两池是同一目标且 J 原生无该 .95 支持。K 与 J 的聚合相似不能代替 K 的行级身份核验。145 图没有三轮车，K−Y 在那里仍正，说明不能把全部信号都归给该类。#293 原 Mask 也曾报 61.9（[独立检测报告 · 73a6c587](https://github.com/luqie0106/multimodal-object-detection/blob/73a6c587d2b27f5b811434564f703051f234fe9b/research/dot_astra_detector_20261221/REPORT.md)）。#343 再次同分，无法分解是后端抵消、测试分布变化还是显示精度。**不再为 K 本身续训。**

**发现四，N 更像改变了哪些物体获益，并未增加全部新几何事件。** [conditional_h.py · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/conditional_h.py) 按该 GT 在前 256 个原始提议内有没有 .50 正位确定 N 监督。Q 只按类和关系匹配正例行数。[分配 · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/conditionalH/targets.json) 的 Train1400 数据中两臂各 6,508 行，重叠 1,672。N 中 car 2,689、UAV 401、boat 15。行数配平不保证 GT 数、目标尺度、同一 GT 重复数、场景数、初始 IoU 一样。“无常规正位”也依赖原提议数和当下 RPN。

| 十档相加，单位为 GT×阈值事件 | N | Q |
|---|---:|---:|
| 相对 F 单模新增，且 F 全部解码都不达标 | 1,313 | 1,319 |
| 上一行在加 F 两池已命中 | 1,203 / 1,209 | 1,213 / 1,215 |
| 扣掉已命中后还可能新增 | 110 / 104 | 106 / 104 |
| 实际与换臂后新增 TP 相交 | 21 / 14 | 9 / 8 |
| 其中来自新景 | 5 / 3 | 0 / 0 |

分母的选择直接改变解释。N 的 21/1,313 约 1.60%，但尚可增加的交集中是 21/110 约 19.1%。同理另一池为 14/104 约 13.5%。这是同目标相交，不能当成最终由该原生框直接命中的比例，更不能把十档当作不同物体。N 在 .75 有 172 个超出 F 解码能力的新增，F 池已中 143/146，换 N 后新增 6/4。[N/Q · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/conditionalH/pool/summary.json) 单模 N−Q +.27591，双池 −.00198 / −.01824。N−F 单模 +1.78089，约 1.240 来自无人机。**局部推全体有真实能力，“只训无正位者更好”没有成熟池支持。** 在弱 Mask 上继续加第二次 RoI 提取会遇到同一重叠限制，故不直接执行 [局部提案 · c1676f44](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/GPU.md)。

### 3.3　c1676f44c50199d0b13f4d943d2aa5bf6e73330d

[infra_h.py · c1676f44](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/infra_h.py) 读取 640×360 下的 128 个额外位置提议，按 1024/640 缩放，用同一个 RGB RoI 特征重新识别和定位。OV 用 RGB 位置、OI 用真 IR 位置、OM 用左右反射的 IR 位置。这个合同测的是**位置从哪里来**，没有在最终识别中读热内容。镜像还改变了目标在场景中的位置先验，故 OV 和 OM 都要保留。

| 配对 | 全 H600 双池 Δ | 145 图双池 Δ |
|---|---:|---:|
| OI−F | −.02437 / −.00595 | +.06635 / +.01427 |
| OI−OV | −.00247 / +.03064 | +.18095 / +.04488 |
| OI−OM | −.01570 / +.00198 | +.06735 / +.01158 |
| OI−A | +.06924 / +.11036 | −.30785 / −.37721 |

[IR 汇总 · c1676f44](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/evidence/out/irH/pool/summary.json)、[IR 诊断 · c1676f44](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/evidence/out/irH/pool/diagnostic.json) 与 [IR 结案 · c1676f44](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/IR_FINAL.md)。OI 单模 27.00732，对 F −.55031，对 OV/OM +.44778/+.29668。.75 单模对 F 94 得 28 失，其中 92 个得由新提议获胜。成熟池只剩 6/3 和 5/3 得失。.90 的 16 个严格缺框单模 TP 各池只与 1 个最终新增相交。OI−F 的 sign −.266/−.116、boat −.080/−.101、ball +.074/+.055。**冻结本版合理。不能用这项实验否定成像模态的分类信息。**

## 4　跨历史重新分案

证据索引从主线 [主线账本 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/R1_experiment_ledger.md) 开始，同时对照 [R01–16 · 02db02d1](https://github.com/luqie0106/multimodal-object-detection/blob/02db02d10cadfa34594f87b24865d2454a767dc8/research/history_audit_20261218/R01_R16.md)、[R17–31 · 019a000f](https://github.com/luqie0106/multimodal-object-detection/blob/019a000f94e25e15d984adb00812e9746c21ffa9/research/history_audit_20261218/r17_r31/REPORT.md)、[R32–47 · 4092ff07](https://github.com/luqie0106/multimodal-object-detection/blob/4092ff0754ec2a64041ac3134ec217e62e96b653/research/historical_rollup_r32_r47/README.md)，再追到相应结果或源代码。历史主线、后续 Kiro 同号轮次和运行编号分开。找不到同一时期的主线 R21 完整执行收据，不把 12 月的 A0 填进去。

| 时期 | 关键支持与反证 | 本次裁决 |
|---|---|---|
| R0–R4 | [R0A · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/R0A_BT1A_competition_score.md)、[R3 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R3_experiment_ledger.md)、[R4A · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R4A_result_review_codex.md)、[R4B · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R4B_result_review_codex.md)。从早期 RGB/多模态六路 H600 46.8626 到八路 48.5842。旧 .90 小框召回 3.3%，大框 41.4%。早期已有类别近邻、重复画面、空标注和留出选择风险。 | 绝对模型分随母体变化。早期“缺任何框”今天只剩很小一块，不能照搬旧优先级。 |
| R5–R10 | [R5A · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R5A_results_review.md) 的 RGB/P2/RGB+IR 最佳 25.0546/24.8834/24.4722，末段均值 P2 略优且耗时增加。[R6 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R6_post_training_research.md)、[R7 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R7_final_readiness_review_codex.md)、[R8 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R8_final_cross_review_codex.md)、[R9 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R9_RTDETR_independent_research_codex.md)、[R10 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R10_YOLO26_audit.md) 追至 RT 引入，增强母体 52.98394，旧 YOLO26 再加仅约 +.01268。 | 仅用单轮峰值淘汰 P2 证据薄。现代 P2 配对已补过，不能再称完全未试。 |
| R11–R16 | [R11 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R11_data_diagnostics.md) 发现深度编码混杂。[R12 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R12_transform_fix.md)、[R12 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R12_RF_parity_audit.md) 区分预处理、原生导出和模型能力。[R12 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R12_V07_execution.md)、[R13 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R13_experiment_ledger.md)、[R14 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R14_cross_review.md)、[R15 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R15_DEIMv2_research.md)、[R16 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R16_astra_research.md) 记录 DEIM、RF、DEIMv2 及局部路线。 | 恢复与等价性失败不能计作模型失败。后续 [DEIM/RF · 77738fcd](https://github.com/luqie0106/multimodal-object-detection/blob/77738fcddef9984bc485d5145abfd35f466b299b/research/r15_maturity_e25_e50/deim_recovery/RESULTS.md) 的 DEIM 原生 NMS70 E25/50/100 为 49.07171/51.84355/53.83562，RF E100 复现不合，未做 RF 早端点。剂量判断须按谱系。 |
| R17–R22 | [R17 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R17_cross_review.md)、[R18 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R18_final_independent_review.md)、[R19 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R19_multimodal_research.md)、[R20 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R20_cross_review.md)、[R22 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R22_claude_research.md)、[R22 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R22_cross_review.md)。Cascade E27 停在首次降 LR 的 32 轮前，C10/24/26 为 41.69/41.29/41.02。C26 .75 命中而 V10 最终未中 110 个，人/动物/车占 94。另一“独占 50”集合含两个 DEIMv2，不含 YOLO。 | **被过度概括的是真实两阶段互补性。** Final48 未测，继续原配方的时间回报低。优先迁移局部分类与边精修能力，不恢复 21 轮。 |
| R23–R29 | [R23 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R23_cross_review.md)、[R25 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R25_cross_review.md)、[R26 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R26_execution_report.md)、[R27 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R27_cross_review.md)、[R28 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R28_execution_report.md)、[R29 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R29_execution_report.md)、[R29B · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R29B_astra_research.md)。X Best93/Final100 在 V10 add4 为 58.808315/58.609205，前者看过 H600。R29 局部 A/B 对单母体 +.64957/+.88616，追加 V10 −.16763/−.39042，强行取局部坐标 −.73673。 | 真值选框上限、合成扰动回归与真实检测误差不同。保留局部观察，改训练责任，见路线 3。 |
| R30–R37 | [R30 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R30_astra_research.md)、[R31–R32 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R31_R32_final_report.md)、[R33–R34 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R33_R34_handoff.md)、[R34 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R34_final_delivery.md)、[R35 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R35_astra_research.md)、[R36 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R36_claude_research.md)、[R37 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R37_decision.md)。V16/V17 离线 59.43248/59.31677，显示 59.1/58.7。旧 19 路在 .90 仍有 1,908 GT 无达线同类框。深度局部边缘可测不代表可以直接吸附。 | R34 Full 已见 H600，无法作为冷启动泛化对照。真实跨模态差异须与换模型、换时钟拆开。 |
| R38–R44 | [R38 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R38_gpu_execution.md)、[R38–R39 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R38_R39_evaluation.md)、[R40 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R40_codex_attribution.md)、[R41 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R41_claude_attribution.md)、[R42 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R42_C3_family_budget.md)、[R43 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R43_C4_receipt_and_fusion.md)、[R44 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R44_production.md)。C3 做了长期裁片训练，C4 使用 Objects365→COCO，C4 +4 对 V16 +.34438。训练内 Full 指标和榜分可显著背离。 | “从未有过多源预训练”不成立。C3 与 C4 有不同监督史。固定位置的可替代性不能用单家族最高分回答。 |
| R45–R47 | [R45 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R45_official_audit.md)、[R45 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R45_production_delivery.md)、[R46 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R46_RGBIR_autopsy.md)、[spatial_rgbir_r47_review · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_spatial_rgbir_r47_review.md)。LT-DETR 6,300 更新与 Best5244 同轨迹，历史无 Full 八臂整体正。空间 IR Final100 旧池关 stride 8 / 16 / 32 分别 +.1024 / +.0836 / −.0786，偏置修正 +.0522。 | IR 的空间频率、无效区偏置、跨景条件都影响结果。不能把所有尺度压成一个真/假模态结论。 |
| 12 月 13–19 日旁支 | [几何学习 · 29baa927](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/RESULT.md) B700 W1 +.12152，W3/W4 −.15120/−.42024。[AP 动作 · c83ac6e1](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e18727b226daa7feab091a5cdd791ce46e/research/r21_fusion_design/RESULT.md) 精确 AP 单动作 A0 −.04079。[成熟池 · 14e1e077](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/SCORES.md)、[B1 · 32989712](https://github.com/luqie0106/multimodal-object-detection/blob/329897123b39e57ec40d2d26678ab9ad862c62d8/research/bbref_b1/RESULT.md)、[RF · 38be73e3](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/RESULT.md) 另见成熟迁移、B1、第二 RF 种子。[VP12 · 5bc23a8c](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/vp12_result_audit/README.md) VP12 单模 +5.2386，B700 追加反比 V0 低 .2894。 | 在相同信息上继续改决策的收益证据弱。B700 的训练域、亲本和类别集中度不同，不能用来直接估榜。 |
| 12 月 19–20 日 | [第六轮 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_detector_training_round6_20261220.md)、[封存表 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/detector-round6-20261220/MMD-round6-sealed-evidence-20261220.md)、[第七轮 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_detector_round7_results_20261220.md)、[DLA 勘误 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/detector-round7-20261220/DLA_CORRECTION.md)。H2-X E10 替 C3 对 LB +.12985/+.18409，E25 同槽较 E10 −.09729/−.08797。DLA 旧 reader 把 level 当类别，纠正后单模 25.56276/25.47944，真 S4 对 A +.00537/−.02477。HQA 实际改变匹配为零，FCOS 各 32 步。 | **撤销 DLA 类别坍缩说法**。HQA 为零干预、FCOS 只有可运行性。二者都缺独立收益证据，无从把缺失分数写成负值。 |
| 12 月 21–22 日 | [独立审计 · 63edb685](https://github.com/luqie0106/multimodal-object-detection/blob/63edb6858ca912c3e5e60a381b3b3d49f3bc3067/research/independent_mmd_20261221/README.md)、[空间研究 · adb5ecc7](https://github.com/luqie0106/multimodal-object-detection/blob/adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a/research/spatial_1221/README.md)、[传感器与尺度 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_independent_sensor_scale_20261221.md) 提出的建议已由 [P0 · 9be5b529](https://github.com/luqie0106/multimodal-object-detection/blob/9be5b529ef250e62b16bda0608ce56b4a01cb5e7/research/dot_p0_p2_20261221/p0/P0_E1_REPORT.md)、[I/X · cab22c57](https://github.com/luqie0106/multimodal-object-detection/blob/cab22c57db74b7687f7a8a85a22ba3be099da22b/docs/MMD_P2_swapguard_20261221.md)、[Q · 095653d6](https://github.com/luqie0106/multimodal-object-detection/blob/095653d68e14e2000dc802ea6cbe2ec55986ec63/docs/MMD_Q_spatial_h600_20261221.md)、[D · 0cc1bbb1](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/FINAL.md)、[W 回顾 · dde2956f](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/w-retro/REPORT.md)、[FST · 2fd7a8c0](https://github.com/luqie0106/multimodal-object-detection/blob/2fd7a8c05a4ff9bdfe353c735eee7d4250c05234/research/sensor_fst_h600_20261221/MMD_SENSOR_FST_H600.md) 和 [深度关系 · e27fe656](https://github.com/luqie0106/multimodal-object-detection/blob/e27fe65683f8f08777363ae693c00f53daf95078/research/dot_astra62_depth_relation_20261221/FINAL_H600.md) 部分或全部落地。角点 P−D 十档最终得失均零。FST 对齐 T−F −.01103/−.04553。#339 对齐深度 T−错位 S −.00748/−.00216。 | 不能把旧建议继续作为无人试过的创新。#337 导入失败由 #339 补齐。错位也改善弱母体，是控制臂有价值的直接例子。 |

### 哪些封存理由应当撤销，哪些只值得保留能力

- **已有独立检测证据，原结案范围过宽。** Cascade 在首次学习率下降前已能越过当时母体的部分缺口。DLA 的类别坍缩来自读取错误。N 能从局部恢复完整框。三者均有实测能力，距离“原配方多跑几轮就能提榜”还有一个等步、等位置的强基线对照。
- **剂量可能不足，但证据不能支持自动续训。** [13 路归因 · f488eb42](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/MMD_H600_ATTRIBUTION.md) 的 OIV7 E3 单模 5.167%，高于 COCO 的 3.972%，同量入池反低 .00927 / .00654 pp。灯具高 IoU 严格机会从 1 到 6，集中于三个场景。Sparse U3500 在 .85/.90 有 27/31 个严格机会，分别只兑现 2/2，双池 −.12444 / −.15538。档案中的同一无人机原生 .92694，合成后 .80813，定位收益已经消失。两者更值得作为预训练来源和定位误差样本，不能从“机会变多”推出“更长就会赢”。
- **可见能力与正式匹配相反。** [第七轮 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_detector_round7_results_20261220.md) 的 YOLO26m P2/普通 E40 在 1,365 个缩放后小目标的 .75 覆盖 664/647，正式单模匹配 590/614。按原图面积选的 459 个小目标 AP 又是 20.9452/22.1738。两个“小目标集合”不同。P2 的空间采样有可测增量，但整条检测器尚未把它转成正确识别和精确定位的联合增量。
- **从未得到有效阴性结果。** HQA 没改动分配，FCOS 探针太短，RF 早端点受复现阻断。它们应留在证据不足一栏。单凭没试完，优先级低于有同目标增量证据的路线。

**还有哪些能力互补值得验证。** 下表每行是同一目标上的新问题，尚无所列交叉实验的正式结论。

| 已出现的能力 | 已知断点 | 尚缺的验证 |
|---|---|---|
| G 的类别几何、K 的局部内外差、H2-D 的浅层采样 | 几何压缩、轴不成对、符号在读出前丢失 | 固定相同初框，分别测中心误差、宽高误差，核实同轴双边是否比无符号强度提供额外方向。 |
| OWL/OmDet 的语义与 ECDet/H2 的定位 | 教师只有框更准时才获语义监督资格 | 在教师框不更优的对象上，用固定 GT 区域取语义，看强学生能否独立纠错。 |
| N 的局部补全与 C3/R29 的跨尺度观察 | N 学不到哪些边是真切口，局部训练会把切口当可见框边界 | 让相同目标以完整和截断视野提供相容的监督，观察是否减少大框缩小与小框漂移。 |
| R7 的热响应和 I 的背景扰动 | 类别和场景高度关联，真 IR 更好可能来自场景辨认 | 固定场景，仅替换目标附近热块，检验同景个体出现的增量。 |

这里没有根据各模型独占总数推断两者交集。若只剩汇总，两个子集在同一母集 U 的交集范围只有 `max(0, n₁+n₂−|U|)` 至 `min(n₁,n₂)`。后续按目标身份、类、档位核对，缺失逐行资产就留空。

## 5　共同盲区与实验公共合同

**推断一，来源已有差异，进入检测器时却常丢掉差异。** 项目已覆盖 YOLO、Cascade、稀疏提议、DETR、RF、Swin、LT、DINO 自监督特征和开放词汇模型，不能说“只有一个 COCO 模型”。[r11_deim.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r11_deim.py)、[r15_deimv2.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r15_deimv2.py)、[r28_deimv2.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r28_deimv2.py) 将类别变更的分类层及有关 DN 状态显式跳过，X 为 15 个类别张量和 2 个派生缓冲。[r18_cascade.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r18_cascade.py) 重置三级分类器。[H2-M · b99513b3](https://github.com/luqie0106/multimodal-object-detection/blob/b99513b3216a2facfe8508d52fcbf3f79b948351/research/h2detr_mmd_20261217/README.md) 的 H2-M 来自 VisDrone，[H2-X · bc7a5ef4](https://github.com/luqie0106/multimodal-object-detection/blob/bc7a5ef42e291ec33c5ca5dc4d64011e2d39bbe1/research/h2detr_x/README.md) 的 X 来自 COCO，M 在旧 25 路追加 −.16562 / −.08316（[H2 入池 · b99513b3](https://github.com/luqie0106/multimodal-object-detection/blob/b99513b3216a2facfe8508d52fcbf3f79b948351/research/h2detr_mmd_20261217/h600_add2/RESULT.md)）。模型大小、时钟与接口不同，不能归因于预训练数据。重新初始化有必要，但实验很少单独问“被清掉的类响应还能否教强学生区分目标与共现背景”。

**推断二，监督的单位经常错位。** 片段、完整目标、中心区域、可见边、被截断边、一个真实实例的多个提议行，实际对应不同问题。重复场景又改变了实例权重。[R30 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R30_astra_research.md) 中 Train1400 的 light/car 最大组分别占 47.2%/41.3%，按实例集中度计算的等效场景数仅 4.38/5.52。[场景分布 · 18b210f9](https://github.com/luqie0106/multimodal-object-detection/blob/18b210f96a2f3904c55c433da91e6a86bbbdf9ba/research/landscape_astra_20261216/README.md) 进一步指出 A700 单组占 light 492/573、car 467/622。B700 的正结果不能假定代表 12 类和所有场景。[困难负例 · 9f7a7e6a](https://github.com/luqie0106/multimodal-object-detection/blob/9f7a7e6af928bedad4f908ff5e7727332d3257b3/research/clean1400_hard_fp_audit/README.md) 的 64 个远离标注的高分样本中 36 个目视疑似未标、13 个未定。[邻帧 · 319305d8](https://github.com/luqie0106/multimodal-object-detection/blob/319305d8d8a6ce59ea0aa836ad6ccdf6a49674fd/research/pool_error_label_noise_20261212/README.md) 的邻帧核验又非常稀少。这不提供可信漏标率。盲目挖“困难负例”可能加强错误监督，下述合同不把这些 H600 事件拿来训练。

**推断三，高 IoU 补框的瓶颈至少有两层。** [传感器与尺度 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_independent_sensor_scale_20261221.md) 的 A 双池共同 .50 漏检 115，.50 中 .75 漏 629，.75 中 .90 漏 1,808，.90 中 .95 漏 834。115 是最终匹配失败。旧原生任意类都没有 .50 几何的只有 10。13 路新端点在 1,808 中仍有 1,408 连正确类 .90 原生框都没有。另一方面，已有框更准也不一定是最终新增。[D/W 复核 · dde2956f](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/README.md) 的 D 真细节对低通在 .90 增失同类几何 85/78，任意类却 88/96，同类新增最终兑现 0/0。故要同时报告真实新几何、已有几何的正确识别和**旧正确例损失**。不能把同类覆盖变好都算进定位能力。

### 公共合同 C0

以下为将来的独立实验设计，数字是预先给出的有限预算，非运行回执。每条路线均与 C0 合读。

1. 训练、缓存教师与 CPU 选题仅用冻结 Train1400。历史 A/B、折外候选须核验亲本见过哪些图。强亲本已见训练折时，跨景分折只隔离新读出，不称独立精度。CPU 首批用场景哈希、seed 46 预取，目标级统计同一 GT 多提议先归并。若缺失训练侧特征，可使用指定的最小前向，禁止改用 H600 选对象。H600 只在冻结并封存全套输出后统一开标签。
2. 各臂之间除声明的处理外，严格固定采样、增强几何、输入通道和尺寸、初始化、成功步、参数组、优化器与 EMA 语义。按下节声明哪些层训练。新加头同源深拷贝、独立优化器，影响输出的末层零初始化。无干预路径复现原生输出。记录真实作用对象数、到共享层的梯度与参数变化、预测发生的差异。首 32 个有效更新计入剂量。首次恢复核对下一批、学习率与第 33 步。非有限值、错位、空干预、恢复漂移、超资源停止并标工程状态。
3. 固定 Final，不按 H600 选轮。H2 走 E10 的 1024²、原图与 hflip 合成同一票，替 A 中 H2×4。ECDet 走原 E50 单视图和原生出口，先复现目标池原槽再替换。接口不能逐项复现就停在单模结果。保留各模型原生容量，沿既定 .001、同类 .70 和最终 100 框评测合同，禁改后端。报告单模、相对等步普通对照、相对机制对照、相对未动亲本及两个成熟池十二类十档 E05。H2 若使用新分支，旧空间 D、I、Q 只作背景，不借用不同训练合同的 O。
4. 逐目标记录同一 GT×IoU 的原生任意类、原生同类、正式匹配新增和损失，旧已中和旧缺口分母分开。145 与 455 图分别评分、给出类支持量与按场景配对重采样区间。只做集中度诊断，不删类选模型，不从分组 AP 加权还原全局 AP。完整 H600 已反复使用，区间不校正多轮选择。
5. 机制晋级看真臂对同容量对照和普通臂的总体方向、收益是否可归给原定证据。部署价值另看对未动亲本的固定双池与一次等接口完整迁移。双池都输给普通臂和机制对照，停止这版扩训。异号、单档下降、区间跨零或 S0 微负均不单独否决低成本竞赛验证。若只有稀类跳变且缺少物理信号，不再加训练时间。训练资格、GPU 窗口、生产与提交分别授权。不上测试集做研究，不用外部数据或在线教师。
6. 成本参照 [W 回顾 · dde2956f](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/w-retro/REPORT.md) 两个 W 臂各约 18.5 分钟含导出，[#197 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_x_context_paired/execution_197/RESULT.md) 两个 ECDet 臂累计持卡约 21 分钟，[精确配方 · 3e10eb7e](https://github.com/luqie0106/multimodal-object-detection/blob/3e10eb7ea88377cbc3be47003cc1633bcf32d076/docs/evidence/dot-astra62-exact250-h600-20261221/README.md) 四臂历史完整迁移 SAM 约 7.12 分钟。新方法按 8 GiB 级设备串行估算，另留 CPU 评分和导出时间。先测峰值、吞吐与剩余窗口，预计无法做完对照即取消该组。首表给出拟议的时间范围，未计开发和排队，不擅自减步或缺对照报成功。

## 6　四条推荐路线

### 1　让原生查询分清“整个框偏了”和“两边距离错了”

**假设。** 同一边界在法线方向上由前景走到背景的有符号变化，加上对边的响应，可以区分平移和宽高误差。仅有边缘强度时，平行纹理和错误轮廓也会给强响应。最有价值的结果是同一原生查询能在新场景作出正确的坐标更新，并保持旧 TP。

**支持与反证。** 见 [field.py · 68739a11](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/field.py)、[landing.py · 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/landing.py)、[detail.py · 0cc1bbb1](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/detail.py)。[几何分解 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/sensor-scale-20261221/residual.json) 的 1,808 个 .75→.90 共同缺口，单代真中心能越档 474 / 484，单代真宽高 619 / 616，单代面积仅 282 / 283，三组可交叠。这说明存在方向和长宽比问题，未证明可从图像识别。[空间研究 · adb5ecc7](https://github.com/luqie0106/multimodal-object-detection/blob/adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a/research/spatial_1221/README.md) 的 4,204 框探针细/粗平衡准确率 51.39/50.83，77 条净增有 49 条来自车。[D/W 复核 · dde2956f](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/README.md) 证实旧 D 有实质更新，末期即时权重 RMS 仅增约 9.6%，不能把 EMA 追赶当作仍在快速学习。[13 路归因 · f488eb42](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/MMD_H600_ATTRIBUTION.md) 的 SABL E5 对 A 只有 +.00491 / +.03383。故不能再以“上边界头”本身为创新。

**具体变化。** 在 H2-X E10 最后一层原生框解码内保留左右上下四边各五条法向剖面，沿用 D 的 −8 到 +8 像素、间隔 2。对每个采样点，先把多通道外观投影到由同一查询内部区域定义的前景方向，再做有符号相邻差分。保留五个切向位置。让对边共享同一小头。在原图坐标定义向右、向下为正，对四边残差作固定可逆变换。

- 水平平移为 `(δL+δR)/2`，宽度变化为 `δR−δL`。竖直同理。若从外法线坐标开始，左、上先变号。用原始宽高归一化，最终仍在本模型原生坐标系解码，保证宽高为正。
- 只让该支路看到预测框与视觉特征。训练用原生匹配 GT 监督四条边，平移和伸缩分量等权 SmoothL1，加原生框损失。分类输出、候选集合规则不动。翻转后左/右应互换、水平平移变号、宽度不变。该约束先做实现单测。
- [D-FINE](https://github.com/Peterande/D-FINE)已有分布式边回归，旧 D 已有细节采样。本试验只问**有方向的双边测量**是否在相同初框上带来可用信息。无需新模型下载。

**CPU 最小证伪。** 先复用 [空间研究 · adb5ecc7](https://github.com/luqie0106/multimodal-object-detection/blob/adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a/research/spatial_1221/README.md) 的训练域 F/R/D 框与同一 COCO stem，64 个哈希场景约 3–10 核分钟，实际按现存缓存调整。取同 GT 的同一初框，同一折同一岭回归容量，比较有符号、逐元素绝对值、每对象每边固定随机翻转极性三组。再用同样参数量限制每个输出只读单边，按 K 的右→水平位移、左→竖直位移、下→宽、上→高映射，单独测对边联合是否有额外价值。跨景留折测中心与尺寸误差、起点到更高档的得失、去掉贡献最大场景后的方向。分别报告 x/y 与尺寸，切勿只看四边平均。若所有轴都不能胜过绝对值或随机极性，或改善只来自贴边 padding，取消 GPU。若只证实符号价值而无对边增益，只保留前一项主张。存量缓存只有绝对值时需要重取数，不能从绝对值恢复符号。

**GPU 合同。** 固定 H2-X E10 全部参数与 BN，原检测流为无新增监督参照。只训练等容量小头，三臂 T 有符号、M 绝对值、S 同一剖面按实例和边固定随机变号。三臂共享冻结前向、独立梯度，匹配用改动前的原生成对分配，去噪查询不参与此头。对全部正常查询原生解码。batch 2，每臂遍历三轮，共 2,100 次有效更新，AdamW 2×10⁻⁴，前 100 步线性预热、余弦到 0.1 倍，WD .01，无新 EMA，头部 FP32。这个剂量允许冻结特征上重复看到每个样本三次，避免 E10 整体续训漂移。资源按首表。特征分块读，不能靠减小某一臂输入救显存。

**停机。** T 不胜 M/S，判有符号信息不成立。T 胜扰乱但输原始 E10 且两池都没有实际价值，判能读出方向、仍损害检测。若只在单一三轮车阈值变化，止于机制记录。风险包括纹理反转、前景方向不稳、四边里大量背景和冻结头缺少可适配参数。

### 2　让定位较差的教师也能教分类

**假设。** 开放预训练模型有一部分对象能区分类别和邻近背景，但其框没有越过强学生的定位质量门。以 GT 对齐的区域内容作训练期语义监督，能补充这一部分，部署仍由原强学生找框。

**支持与反证。** [response.py · ca0979de](https://github.com/luqie0106/multimodal-object-detection/blob/ca0979de64fbc0b99cc4e6d049d4bc228dbf68c3/research/heterogeneous_kd/response.py) 的 `kd_loss` 要求教师 IoU 高过学生 .02、几何损失对坐标的梯度同向。条件分类 KL 也受同一 `safe` 限制。[apply_mtpd.py · 5bc23a8c](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_native/apply_mtpd.py) 改教师时序与单教师准入，未打开这道门。[MTPD 梯度 · 5bc23a8c](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_ee_resume/terminal-aggregate.json) 六段各采 17 个批次，框头加权 KD 对原生梯度的范数比中位仅 .001097–.001648。它不等于分类梯度或优化器实走比例。[MTPD 结案 · 5bc23a8c](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_ee_resume/RESULT.md) 的 CE/EC/EE 1,400 步单模 55.694/55.794/55.819，较大池 60.566/60.560/60.557，旧 55.972 没有等步普通臂。**课程序列缺少价值，语义与几何解耦并未检验。** 反证为 [VP12 · 5bc23a8c](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/vp12_result_audit/README.md) 的 VP12、[OWL 报告 · 789816db](https://github.com/luqie0106/multimodal-object-detection/blob/789816db7ec7ffb7883d698a3fd62207bab77bd8/research/owl-modern-h600-20261222/REPORT.md) 与 [OmDet 报告 · 4d4bfc85](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/H600-FINAL.md) 的追加失配，以及 [FST · 2fd7a8c0](https://github.com/luqie0106/multimodal-object-detection/blob/2fd7a8c05a4ff9bdfe353c735eee7d4250c05234/research/sensor_fst_h600_20261221/MMD_SENSOR_FST_H600.md) 的直接空间特征拼接失败。

**具体变化。** 预先固定仓库已测试的 OWLv2 检查点与既有提示，不选词、不换供体。借鉴 [RegionCLIP 的区域语义思路](https://github.com/microsoft/RegionCLIP)，只用本地许可已明确的权重。对每个训练 GT 从视觉 token 取框内均值，减同尺度周边均值，排除其他已标实例。教师不产生新标签、不改 GT。学生用 ECDet-X Train1400 E50 的 P3/P4，按相同区域从编码器提取前景与近邻差，经训练专用投影头拟合教师方向，目标级均分，原生检测责任不变。这样可让没有教师达标框的目标也参与。绝不能用最终框列表代替 token。若无可追溯的视觉特征入口就停。

**CPU 最小证伪。** 训练侧 48–96 个独立场景，先从 32 景核输入与耗时，估 5–25 核分钟。按场景留折。同类置换仅在训练折内执行，留出折统一用真实区域，避免靠留出标签构造特征。先验证 GT 区域比同图背景、同面积错位更易识别，再在给定学生特征后比较加入真教师和同类异景教师的分类交叉熵，另列教师低 IoU 或无匹配框的对象。强学生已见训练图，这个分析只检查增量信息。教师若只给类别均值、几何门外样本几乎不存在，或背景同样可预测，停止。若真教师只胜零向量，不胜同类错配，不做实例蒸馏。

**GPU 合同。** 以 [#197 合同 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_context_expert/README.md) 记录的 Train1400 E50 EMA 为共同起点，三臂 O 原生、S 同类异景最近尺度的无自配排列、T 真区域。匹配失败的单例在 S/T 都不参与附加项。只用同一批有效 GT。教师缓存须和训练几何一致，几何变换同步，左右翻转用对应视图，无随机裁片。额外项为 `0.1 × mean(1−cosine)`，共享层保留梯度，教师始终冻结。O 用同结构零系数，随机流隔离。三臂沿用 #197 六组 LR、100 步预热、余弦到半值、新 AdamW 和新 EMA、batch 2、各 1,400 步。先一次性提取教师，部署删去投影头。选择两遍因 #197 已能在此时钟改变成熟单模，不能据此推断饱和。只替换已核对的 ECDet 槽，无法映射到主 A 时如实报旧 25 路固定对照并暂缓生产。

**停机。** 训练先查门外对象数、投影之外 P3/P4 的梯度和实际更新。若变化只在投影层则为实现失败。T 不胜 S 或只拉近教师嵌入、两池整体更差则停。若 T/S 都胜 O 且 T 无额外优势，只支持同类正则化。主要风险是文本类别与赛事标注冲突、小框区域不足一个 token、教师仅重复现有视觉表征。

### 3　用已知人工切口训练局部到整体的恢复

**假设。** 一个窗口的左边从车身中部切过，局部信息能保证车还向左延伸，却未必能确定真正左边在哪里。同一物体全图和局部监督不一致会使检测器把窗口边当成对象边。把裁片边界按可见性分开训练，能保持局部识别增益，降低完整物体的范围偏差。

**支持与反证。** [R30 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R30_astra_research.md) 的四角 .625 窗口 5,600 个，3,581 个有截断 GT，23,595 次相交对象中 7,390 次截断。[crop.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/research/r37_scale/crop.py) 先把框裁进窗口再要求宽高至少 1 像素，[r38_data.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r38_data.py) 每四个 batch 一组窗口。裁片上的可见框是合法标签，所谓冲突是共享模型带回整图后的**假设**，不能把 31.32% 写成错标率。R29 的局部收益与强池负值见 [R29 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R29_execution_report.md)。N 证明由部分推整体可学，但大部分已经被强池覆盖。[#197 合同 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_context_expert/README.md) 的 #197 保护整框后两轮只规划到 302/2,800 张裁片，[#197 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_x_context_paired/execution_197/RESULT.md)、[#197 分数 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_x_context_paired/execution_197/score-result.json) 实测单模 +.17422，双池相对普通 −.01472/−.02833。#338 擦除 T 比普通 O −.02479/−.06269（[#338 · 0af28f7d](https://github.com/luqie0106/multimodal-object-detection/blob/0af28f7d5bf59b1beeb2c7600375730e7ece8deb/research/mask-part-occlusion-20261221/MASK_338_REPORT.md)）。这些对照均未直接改变人工切边的监督含义。

**具体变化。** 正常全图训练保留原标签。附加一个只在训练时使用的局部视野，从共享检测器抽取局部特征，经共享定位支路预测相对于窗口的四条边。输出放在裁剪前的连续坐标中，明确允许越窗。完整边做点监督。若左边被截到窗口左界 a，只罚 `max(0, x̂L−a)`，右边被截到右界 b 则罚 `max(0, b−x̂R)`，上下同理。用当前窗口宽高归一化。全图匹配仍给准确坐标，在局部只约束已知部分。不能让配套 GIoU、分布编码或另一层辅助损失又把人工边界拉回点目标。局部支路仅保留这套边监督。推理只读全图。

**CPU 最小证伪。** 用 [crop.py · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/research/r37_scale/crop.py) 的小函数从 Train1400 重建截断标记，先做四方向、角落两边同截、真图边、空窗测试。对 64 个训练景按目标面积和类配平重叠窗口，在冻结特征上用同一线性读出比较正常截边、单侧监督、随机边对照，约 5–18 核分钟。优先使用已存在的训练域局部缓存，否则以同一冻结轻量供体做机制探针，不能用 H600 代替。按完整视野的 GT 衡量向内偏差、未截边误差、同目标跨窗稳定性。若人工边在实际采样后过少、输出已饱和到窗内，或单侧监督仅靠无限外扩取得好看的支路损失，停在 CPU。

**GPU 合同。** 以 ECDet E50 为公共亲本，采用 #197 的 1,400 步两轮时钟。全图 batch 2，每批固定其中一图再走一个 .625 窗，四角确定轮换，整窗由训练索引决定，与 GT 数量无关。局部骨干冻结且禁 BN 更新，局部特征可分块复用。局部小头与全图共享定位特征投影，**只在训练时**用相交框对应区域提取对象特征，不用局部真值参与全图预测。须核实梯度从局部传到全图会用到的参数，不能只训练一个随后删除的头。若现有通道无法共享，先在两条路径的同一尺度加同一个恒等初始化残差投影，所有臂相同。

| 臂 | 实际干预 |
|---|---|
| V | 传统可见矩形四边点监督 |
| R | 相同窗口、相同约束条数，在每轮预先按同方向、相近可见尺度和类别配组，组内打乱“单侧”标记。约束界取各自可见边。无法交换的组在 R/T 统一用点监督 |
| T | 真实人工切边用正确单侧约束 |
| O | 无局部损失的普通训练。仅当全图路径、随机序列、更新和 EMA 与已封存 O 完全一致才复用。否则计第四臂或放弃，不做不匹配比较 |

局部总项系数 .1，按有效 GT×边数归一化，其他遵循 [#197 合同 · 0b52f152](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_context_expert/README.md)。V/R/T 都看到同样窗口、可见区域和正例，不靠删除截断目标改变背景。局部支路能看到可见框外且在窗口内的上下文，但不得把完整 GT 宽高或窗口外像素送入输入。最终只以全图原生检测和等槽双池裁决。

**停机。** T 只胜人为扰乱 R，却不胜 V，不能支持纠正切口假说。T 胜 V 但整图对 O 和原母体都无价值，停止扩训。既要盯被截物体的缩框，也要盯普通物体被过度放大的反例。若 O 要重做，按四臂重新估时，预计超过首表区间即暂缓。

### 4　把“看到了这个场景”和“看到了这个物体的热响应”拆开

**假设。** 热信息在 RGB 局部对比弱时能额外证明物体存在。用同一帧内的对照消掉场景、温度基线和大部分拍摄条件，能把它从密集重复场景的表面增益中分离出来。此项证据最弱，先做 CPU。

**支持与反证。** [R31 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R31_codex_research.md)、[逐类差 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/r31_codex/class_deltas.json) 的旧 V10 体系逐类差做二次相减，保持原十二类分母。

| 同权重或对应共识对照 | 总体 Δ | light 与 car 合计贡献 | 余十类贡献 |
|---|---:|---:|---:|
| Add-Best 减 Add-best-prev | +.20783 | +.18140 | +.02642 |
| Add-Final 减 Add-final-prev | +.18141 | +.22145 | −.04004 |
| Consensus-Real 减 Consensus-Zero | +.21350 | +.20745 | +.00605 |

弱对照 prev 不保证异景，置零也改变输入统计。[CMGA-R · fdf668a3](https://github.com/luqie0106/multimodal-object-detection/blob/fdf668a312c9a18e7bb53cfb9466fa2565b80c32/research/mcf_local_mechanisms/cmga/RESULT.md) 的 CMGA-R 只跑 700 步，真 IR 比错图 +.14995、比 RGB +.13147、比原三族 +.06231，但比错 Q 仅 +.02430。它支持重新问局部内容是否有用，不能把所有差都记给实例级热证据。[IRX · 2328d7fc](https://github.com/luqie0106/multimodal-object-detection/blob/2328d7fc7725b0e447996031ab31bc95d590b4d4/research/astra_breakthrough/REPORT.md) 的旧 IRX 同一权重真 IR 对黑图 −.03785 / +.00372，固定目标与背景二选一时 RGB 91.31%、RGB+IR 92.05%，按图平均却由 89.86 降至 89.25。[P1_confound_correction_20261209 · 8834ce82](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_P1_confound_correction_20261209.md) 修复后 GT 分类宏准确率 RGB 79.3761%、RGB+IR 76.0867%。[热预训练 · dde2956f](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/thermal-r18/B96_REPORT.md) 的热预训练 R18 未证明困难小目标补漏。R47 的尺度消融与本次 OI 的位置结案共同提示，先证明热内容提供局部辨别才值得上卡。

**本质差异。** [查询 IR · 630af08c](https://github.com/luqie0106/multimodal-object-detection/blob/630af08c77c7809baacb3cbf2c8e68600b50dc5a/research/query_ir/README.md) 有查询残差和跨景 shuffle，[IR-Bag · dd7ade6c](https://github.com/luqie0106/multimodal-object-detection/blob/dd7ade6c1915f2c0e0e9fdae98eb97a784686aab/research/reports-20261217/IR_BAG_GDINO_T.md) 以中心袋定位 IR 语义，[空间研究 · adb5ecc7](https://github.com/luqie0106/multimodal-object-detection/blob/adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a/research/spatial_1221/README.md) 已否决无适配 IR 等和近邻。此处将训练目标改为**同景、同尺度内的热块与 RGB 查询是否属于同一实例位置**，并直接追踪相同查询在只更换热块后的反应。跨景错图同时换了场景和实例，无法单独回答这一问题。部署不做逐图干预。

**CPU 最小证伪。** 先按场景哈希从训练域取 96 景，预计 4–12 核分钟。对每个 GT 取原位、同图等尺度同亮度且避开已标物体的邻块、异景同类块，同样处理有效区和边缘。只在重叠有效视野比较，排除无法配对的对象并报比例。用成对二选一逻辑回归比较 RGB、RGB+真 IR、RGB+场景内错位、RGB+重复 RGB。按场景留折，按图和按实例同时报，另按固定的训练域 RGB 对比度中位数分层。若只在实例加权上胜、去最大组消失、同景置换没有损失，或有效区本身即可完成任务，取消 GPU。邻块可能有漏标，只当软对照，不加入背景 GT。

**GPU 合同。** 冻结 H2-X E10 的 RGB 检测路径与匹配，提取正常查询的局部区域和紧邻外环。只增一条共享卷积的浅层热分支及查询条件的二分类物体存在残差，直接接入解码器内原生分类输出之前的查询特征，定位头保留原查询，末层零初始化。定位、正负配对只由原训练 GT 和既有匹配给定。使用有效区内的小范围池化容忍轻微偏差，无效区在带偏置投影之后乘零。**不给推理提供 GT、同图标签或人工块。**

- T 读真 IR，S 用同一帧内按有效区和尺寸匹配的无自配块做相同训练，R 用同位置灰度 RGB 和同一有效掩码。查询区域配对在特征层完成，三臂都不向原图粘贴像素。S 的置换只利用预测位置、有效区及尺寸，推理时同一路径可执行，禁止利用 GT 选择错位区。每个输入的对应关系统一用预先固定的规则生成。没有合格对照的行三臂同退回 RGB 原分支。
- 原生分类损失加 .1 倍配对损失。对训练匹配正查询，以原配对相对于另一个合格邻块的二选一交叉熵训练，S 保持同一标签体系但破坏热块对应。不向 RGB 反传。batch 2、2,100 步、AdamW 2×10⁻⁴，100 步预热、余弦至 0.1 倍，WD .01，新增模块 FP32，不新设 EMA。原 E10 是冻结零支路参照。T 终点另做一次同权重同图热块交换，只作因果诊断。

**停机。** 若 S 也获得同量收益，或真实交换对对象反应无影响，不能归因热内容。若 T 只改善密集场景的 light/car、场景均衡后反向且正式总体无提升，停止。若热数据实际为伪彩显示，只使用仓库现有的 IR 图像编码，不解释为物理温度。风险为跨模态局部偏移、同景邻块并非真背景，以及冻住定位后语义增量过窄。

## 7　截止前如何做取舍

1. **先做一个不花 GPU 的决定。** 对已有 A 复现和空源做一次对照，同时审计路线 1 的带符号剖面可取性。若只有无符号缓存，先以少量训练景重取。若方向不可学，直接让位给路线 2。#250 保留。#293、#343 同分只做记录。
2. **一段约一小时的窗口优先做路线 1。** 其余先按 CPU 失败条件排除。I E12 是最值得用作对照的既有资产，已经测过的完整配方对 REF 仅 +.02675，不建议为证明这点再跑同一个 H600。若有单独生产权限，可把其已有固定替换作为竞赛备选，不能据此预报突破。
3. **第二段资源优先投给与第一项失败原因不同的路线。** 若边框方向学得动但类别识别损失抵消，优先 2。若主要失败在窗口边和局部尺度，优先 3。只在同景热证据成立时考虑 4。每条独立试验先冻结。没有同 GT 的增失和共享普通对照，不相加、不并行堆进生产。
4. **保留一次完整候选验证窗口。** 按 12 月 27 日截止倒推，先留出真实导出、全后端、验包、人工提交与异常恢复时间。无法确认实时卡时和剩余提交机会，不指定绝对开机时间。没有超越证据就保留 #250。科研停止和比赛决策分开记。

## 附录　复算、版本与已知缺口

[effects.csv](effects.csv) 有 122 行对照，包含 42×2 追加、11×2 个 H2 端点对 E10、8×2 个等步臂对 O。类列是 AP50–95 差，按官方类别顺序排列，其他差值为 pp。`ex_light_over12` 和 `ex_light_tri_over12` 使用原十二类分母。`new145_pp` 空格表示对应输入表未在本脚本提供该口径。`H2_native` 两列只适用于 H2，双池行中的单模数相同。FST 的类表只到五位小数，使用类差均值的末位可能不同。

[recompute.py](recompute.py) 仅依赖 Python 3.10+ 标准库和 Git。在含以下对象的完整私库克隆中运行，默认 CSV 写至标准输出，诊断写至标准错误。`--check` 核验关键关系并逐行比较随文 CSV。不写工作树，不自动联网。若浅克隆缺少某个独立分支的对象，按提交表确认缺项，不拿主线文件代替。本次以 GitHub 连接器读取同一批固定版本，向脚本提供这些原始聚合文本，在隔离工作区执行复算和逐行核对。未在训练机运行，也未对用户的本地克隆作假设。

```bash
python3 research/independent_detection_audit_20261222/recompute.py --check
```

| 脚本键 | 固定 GitHub 文件 |
|---|---|
| `panel` | [f488eb42 · research/h600_evidence_attribution_20261221/class_ap.tsv](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/class_ap.tsv) |
| `cases` | [f488eb42 · research/h600_evidence_attribution_20261221/cohorts.tsv](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/cohorts.tsv) |
| `yolo` | [e3ab2a18 · docs/evidence/yolo26m-p2-special-20261220/class-ap.csv](https://github.com/luqie0106/multimodal-object-detection/blob/e3ab2a18798f88de0c51386740f520b7285ae07c/docs/evidence/yolo26m-p2-special-20261220/class-ap.csv) |
| `r31` | [8834ce82 · docs/evidence/r31_codex/class_deltas.json](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/r31_codex/class_deltas.json) |
| `support` | [8834ce82 · docs/evidence/sensor-scale-20261221/novel.json](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/sensor-scale-20261221/novel.json) |
| `hires` | [f1a4c142 · research/highres_fixed_routes/result.json](https://github.com/luqie0106/multimodal-object-detection/blob/f1a4c1425782368373459a80cd6d90c84b97fea8/research/highres_fixed_routes/result.json) |
| `mtpd` | [5bc23a8c · research/mtpd_ee_resume/terminal-aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_ee_resume/terminal-aggregate.json) |
| `omdet` | [4d4bfc85 · research/dot62-independent-native-20261222/omdet/evidence/h600-mature-dual.json](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/evidence/h600-mature-dual.json) |
| `background` | [cab22c57 · docs/evidence/p2-swapguard-20261221/formal-aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/cab22c57db74b7687f7a8a85a22ba3be099da22b/docs/evidence/p2-swapguard-20261221/formal-aggregate.json) |
| `replay` | [095653d6 · docs/evidence/dot62-q-spatial-h600-20261221/aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/095653d68e14e2000dc802ea6cbe2ec55986ec63/docs/evidence/dot62-q-spatial-h600-20261221/aggregate.json) |
| `detail` | [0cc1bbb1 · research/dot_d_spatial_20261221/final-aggregate/scores.json](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/final-aggregate/scores.json) |
| `ordinal` | [8a78e917 · docs/evidence/dot-astra62-depth-ordinal-20261221/official-score.json](https://github.com/luqie0106/multimodal-object-detection/blob/8a78e91798b11129763e54d0254831cdcfde7731/docs/evidence/dot-astra62-depth-ordinal-20261221/official-score.json) |
| `relation` | [e27fe656 · research/dot_astra62_depth_relation_20261221/formal339-aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/e27fe65683f8f08777363ae693c00f53daf95078/research/dot_astra62_depth_relation_20261221/formal339-aggregate.json) |
| `detic` | [a1ad59a9 · research/detic-zero-h600-20261222/AGGREGATE.json](https://github.com/luqie0106/multimodal-object-detection/blob/a1ad59a9df40729f80abed2efb0ecfc530ff3915/research/detic-zero-h600-20261222/AGGREGATE.json) |
| `recipe` | [3e10eb7e · docs/evidence/dot-astra62-exact250-h600-20261221/SCORES.json](https://github.com/luqie0106/multimodal-object-detection/blob/3e10eb7ea88377cbc3be47003cc1633bcf32d076/docs/evidence/dot-astra62-exact250-h600-20261221/SCORES.json) |
| `erase` | [0af28f7d · research/mask-part-occlusion-20261221/MASK_338_AGGREGATES.json](https://github.com/luqie0106/multimodal-object-detection/blob/0af28f7d5bf59b1beeb2c7600375730e7ece8deb/research/mask-part-occlusion-20261221/MASK_338_AGGREGATES.json) |
| `owl` | [789816db · research/owl-modern-h600-20261222/AGGREGATE.json](https://github.com/luqie0106/multimodal-object-detection/blob/789816db7ec7ffb7883d698a3fd62207bab77bd8/research/owl-modern-h600-20261222/AGGREGATE.json) |
| `q11` | [b987b247 · research/q-e11-followup-20261222/E11-recovered-aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/b987b24790d9fc732137e5184b648a4ada20e64d/research/q-e11-followup-20261222/E11-recovered-aggregate.json) |
| `fst` | [2fd7a8c0 · research/sensor_fst_h600_20261221/FST_AGGREGATES.tsv](https://github.com/luqie0106/multimodal-object-detection/blob/2fd7a8c05a4ff9bdfe353c735eee7d4250c05234/research/sensor_fst_h600_20261221/FST_AGGREGATES.tsv) |
| `region` | [5efa0503 · research/codex_new_boxes_1222/evidence/region-score.json](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/evidence/region-score.json) |
| `parts` | [68739a11 · research/astra_field_1222/evidence/out/partsH/pool/summary.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/partsH/pool/summary.json) |
| `cond` | [68739a11 · research/astra_field_1222/evidence/out/conditionalH/pool/summary.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/conditionalH/pool/summary.json) |
| `ir` | [c1676f44 · research/astra_field_1222/evidence/out/irH/pool/summary.json](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/evidence/out/irH/pool/summary.json) |
| `jit` | [68739a11 · research/astra_field_1222/evidence/out/H/fit-5.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/H/fit-5.json) |
| `alloc` | [68739a11 · research/astra_field_1222/evidence/out/conditionalH/targets.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/conditionalH/targets.json) |
| `joint` | [68739a11 · research/astra_field_1222/evidence/out/intersections.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/intersections.json) |
| `tri` | [68739a11 · research/astra_field_1222/evidence/out/concentration.json](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/evidence/out/concentration.json) |

<details>
<summary>按路线查看关键支持、反证与代码的完整提交路径</summary>

| 路线 | 固定 GitHub 文件 |
|---|---|
| 1 | [68739a11 · research/astra_field_1222/field.py](https://github.com/luqie0106/multimodal-object-detection/blob/68739a11572eb3976463c1b84ca9726343cd64d1/research/astra_field_1222/field.py) |
| 1 | [5efa0503 · research/codex_new_boxes_1222/landing.py](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/landing.py) |
| 1 | [0cc1bbb1 · research/dot_d_spatial_20261221/detail.py](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7/research/dot_d_spatial_20261221/detail.py) |
| 1 | [8834ce82 · docs/evidence/sensor-scale-20261221/residual.json](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/sensor-scale-20261221/residual.json) |
| 1 | [adb5ecc7 · research/spatial_1221/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a/research/spatial_1221/README.md) |
| 1 | [dde2956f · research/dot_dw_retro_20261222/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/README.md) |
| 1 | [f488eb42 · research/h600_evidence_attribution_20261221/MMD_H600_ATTRIBUTION.md](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb429e2df7c1f77819466723fabfbba88da8/research/h600_evidence_attribution_20261221/MMD_H600_ATTRIBUTION.md) |
| 2 | [ca0979de · research/heterogeneous_kd/response.py](https://github.com/luqie0106/multimodal-object-detection/blob/ca0979de64fbc0b99cc4e6d049d4bc228dbf68c3/research/heterogeneous_kd/response.py) |
| 2 | [5bc23a8c · research/mtpd_native/apply_mtpd.py](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_native/apply_mtpd.py) |
| 2 | [5bc23a8c · research/mtpd_ee_resume/terminal-aggregate.json](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_ee_resume/terminal-aggregate.json) |
| 2 | [5bc23a8c · research/mtpd_ee_resume/RESULT.md](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/mtpd_ee_resume/RESULT.md) |
| 2 | [5bc23a8c · research/vp12_result_audit/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/5bc23a8cf5ced7e500161c0c89ef475db5ebadbc/research/vp12_result_audit/README.md) |
| 2 | [789816db · research/owl-modern-h600-20261222/REPORT.md](https://github.com/luqie0106/multimodal-object-detection/blob/789816db7ec7ffb7883d698a3fd62207bab77bd8/research/owl-modern-h600-20261222/REPORT.md) |
| 2 | [4d4bfc85 · research/dot62-independent-native-20261222/omdet/H600-FINAL.md](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/H600-FINAL.md) |
| 2 | [2fd7a8c0 · research/sensor_fst_h600_20261221/MMD_SENSOR_FST_H600.md](https://github.com/luqie0106/multimodal-object-detection/blob/2fd7a8c05a4ff9bdfe353c735eee7d4250c05234/research/sensor_fst_h600_20261221/MMD_SENSOR_FST_H600.md) |
| 2 | [0b52f152 · research/ecdet_context_expert/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_context_expert/README.md) |
| 3 | [8834ce82 · docs/MMD_R30_astra_research.md](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R30_astra_research.md) |
| 3 | [8834ce82 · research/r37_scale/crop.py](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/research/r37_scale/crop.py) |
| 3 | [8834ce82 · r38_data.py](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/r38_data.py) |
| 3 | [8834ce82 · docs/MMD_R29_execution_report.md](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R29_execution_report.md) |
| 3 | [0b52f152 · research/ecdet_context_expert/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_context_expert/README.md) |
| 3 | [0b52f152 · research/ecdet_x_context_paired/execution_197/RESULT.md](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_x_context_paired/execution_197/RESULT.md) |
| 3 | [0b52f152 · research/ecdet_x_context_paired/execution_197/score-result.json](https://github.com/luqie0106/multimodal-object-detection/blob/0b52f152190f2a8764ef20b62301e921eb2ec63f/research/ecdet_x_context_paired/execution_197/score-result.json) |
| 3 | [0af28f7d · research/mask-part-occlusion-20261221/MASK_338_REPORT.md](https://github.com/luqie0106/multimodal-object-detection/blob/0af28f7d5bf59b1beeb2c7600375730e7ece8deb/research/mask-part-occlusion-20261221/MASK_338_REPORT.md) |
| 4 | [8834ce82 · docs/MMD_R31_codex_research.md](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_R31_codex_research.md) |
| 4 | [8834ce82 · docs/evidence/r31_codex/class_deltas.json](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/evidence/r31_codex/class_deltas.json) |
| 4 | [fdf668a3 · research/mcf_local_mechanisms/cmga/RESULT.md](https://github.com/luqie0106/multimodal-object-detection/blob/fdf668a312c9a18e7bb53cfb9466fa2565b80c32/research/mcf_local_mechanisms/cmga/RESULT.md) |
| 4 | [2328d7fc · research/astra_breakthrough/REPORT.md](https://github.com/luqie0106/multimodal-object-detection/blob/2328d7fc7725b0e447996031ab31bc95d590b4d4/research/astra_breakthrough/REPORT.md) |
| 4 | [8834ce82 · docs/MMD_P1_confound_correction_20261209.md](https://github.com/luqie0106/multimodal-object-detection/blob/8834ce8268ff6cf7da3a93c692ed0c659f19b128/docs/MMD_P1_confound_correction_20261209.md) |
| 4 | [dde2956f · research/dot_dw_retro_20261222/thermal-r18/B96_REPORT.md](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f4bdeae0986b27b095aa5dfe39729ccd5/research/dot_dw_retro_20261222/thermal-r18/B96_REPORT.md) |
| 4 | [630af08c · research/query_ir/README.md](https://github.com/luqie0106/multimodal-object-detection/blob/630af08c77c7809baacb3cbf2c8e68600b50dc5a/research/query_ir/README.md) |
| 4 | [dd7ade6c · research/reports-20261217/IR_BAG_GDINO_T.md](https://github.com/luqie0106/multimodal-object-detection/blob/dd7ade6c1915f2c0e0e9fdae98eb97a784686aab/research/reports-20261217/IR_BAG_GDINO_T.md) |
| 4 | [c1676f44 · research/astra_field_1222/infra_h.py](https://github.com/luqie0106/multimodal-object-detection/blob/c1676f44c50199d0b13f4d943d2aa5bf6e73330d/research/astra_field_1222/infra_h.py) |

</details>

本审计没有把历史计划当成实测。RF 早端点在重放处受阻，见 [DEIM/RF · 77738fcd](https://github.com/luqie0106/multimodal-object-detection/blob/77738fcddef9984bc485d5145abfd35f466b299b/research/r15_maturity_e25_e50/deim_recovery/RESULTS.md)。RepPoints 修复入队见 [恢复记录 · 35a79bbe](https://github.com/luqie0106/multimodal-object-detection/blob/35a79bbe842f3ebea89282dea34314b3d7f0900c/research/mtpd_rp9_recovery/README.md)，不由此断言终局。历史缓存是否还在、GT 对象逐行交集、K 线上包的精确结构及提交平台隐藏小数都需区分验证权限。四项建议尚无执行结果，预估时长与干预系数均属本报告设计，不是现有系统事实。
