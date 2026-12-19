# 独立视觉定位质量：历史排重与唯一待选诊断

**不建议再做一次视觉挑框、局部回归或正式 AP 重测。** PBJ-X0 已经在真实同席 native–WBF 框对上实做独立稠密视觉的几何选择：B700 **28,656 框对，700 图、290 场景、五个场景外折**。结论为正式 STOP。若仍要排清一个基础问题，只值得问：**两框确实指向同一实例、位移和几何均固定时，把现有视觉换成同等输入量但错位的视觉，是否损失十档真实定位胜负的可辨别性？** 这是受限条件诊断，不是重新开发一个改框系统。

本次只读核对锁定源码、历史回执、资产头与小文件身份；本机合成夹具验证了新入口的配对、置换、折外评分与停止条件。**没有新增拟合真实样本，没有前向、正式评分、H600 拟合、Test1000 访问、生产或队列变更。**

## 排重矩阵

“全局 AP 已评分”与“改变跨图分数顺序”不是一件事。对只改坐标的试验，全局 AP 可以改变，但原跨图置信度、席位、同分顺序仍然冻结。

|历史实测|受控坐标动作|真实折外/留出的定位监督与标签|十档质量口径|同实例成对、真实视觉与跨图排序|
|---|---|---|---|---|
|[早期 R23](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R23_cross_review.md#52-%E7%9C%9F%E5%AE%9E%E8%A7%86%E8%A7%89-oof-%E4%B8%8E%E8%B4%A8%E9%87%8F%E5%A4%B4)|合成 v1/v2 为 GT 边扰动回归；另实测现成最终框真实残差|真实 H600 五场景折外，仅为旧开发证据；折外划分前置乱可能跨场景、跨折|每框连续 IoU、每边残差；非十档独立预测|不同最终席位按同 GT 分组是**评价**，非同一融合簇原方案替换；ΔIoU > .02/.05 有 4,669/4,122 对，原融合分 .729921/.756672 胜 G+视觉 .726280/.753033。RGB/IR/Depth 手工边响应非独立二维视觉；这里不可把 GT Oracle 当可部署跨图排序。|
|[R24-A 历史 V10](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R24_execution_handoff.md) 与 [R25 交叉报告](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R25_cross_review.md)|训练以同 GT 的 Laplace 扰动生成 9 候选；真实评估是 WBF 与真成员选择|Train1400 内部留出，独立 H600 实测（非 H600 拟合）；监督形状与原生候选分布不匹配|**十个 IoU 阈值概率**，均值选框；不等于真实对照的十档胜负|独立 ResNet18 二维 RoI 与几何/置乱实测；真实对序 GI .5416、G .5400；方案 GI −3.4377 pp。只换坐标不跨图改分；已覆盖「用视觉估计绝对质量再在簇内选原框」的路线。|
|[后期 R23-B A](https://github.com/luqie0106/multimodal-object-detection/blob/f13d54b3/research/r23_b/RESULT.md) 内另一个试验|坐标不动|B700、五场景外折、真实固定席位 greedy TP；无独立空间视觉|真实十档 TP / AP 语义，不等于给唯一实例算 IoU|**真正跨图排序**，原同类别 AP 排序被改变；+0.3812 pp、95% 跨零，不能为视觉定位归因。|
|[R19 LF-E0](https://github.com/luqie0106/multimodal-object-detection/blob/f29a251a/research/r19_lf_e0/RESULT.md)|无|A/B 分区，B 学头、H600 历史锁定只评；原始检测置信度、隐状态带来的行级分类|只判原生 .50 同类匹配 / 行级 TP 发现，非十档定位|不是独立像素或同实例 A/B。真实固定剂量行级风险对照，G0 已停；没有正式跨图重排 AP 干预。|
|[V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md)|对真实 proposal 的冻结八动作；不是 GT 抖动训练|真实 B700 104,568 个动作标签、五折，固定全池评价|动作用十档**正式行匹配**变化，不是同一唯一 GT 的十档 IoU 胜负|原像素 RGB/IR 边条带，视觉置乱有少量同场景残留。相对无动作 +.0329 pp、等动作 G +.0144 pp（区间跨零）。固定置信度不跨图改分；没有 native vs own WBF 的严格成对判定。|
|[BBRefinement B1](https://github.com/luqie0106/multimodal-object-detection/blob/329897123b39e57ec40d2d26678ab9ad862c62d8/research/bbref_b1/RESULT.md)|A700 GT 随机外扩/中心扰动，真实 B700 几乎全池直接回归|A 训 B 评；B700 五折是结果分组，不是五折拟合|RGB 裁片 EfficientNetB1 把框回归到真实 GT，1−IoU 损失；未预测十档质量|69,979/70,000 席实际改框，−4.3564 pp，**主动损伤**；不是两个真框的视觉择优，未跨图改分。|
|[CAS-R](https://github.com/luqie0106/multimodal-object-detection/blob/9808a6f406912ce041a9b706ab7aef0e34d79adf/research/cascade_refiner/RESULT.md)|真实 WBF 初始化，两阶段 .60/.75 矩形监督，不合成 GT 扰动|A 训 B 评；T 真 1280 F_A 空间 ROI，V 等容量空间均值，模型冻结|回归 + 单个预测 IoU 增益，不是十档质量|空间对照真实，但 W0/T/V **70,000 框逐字节相同，实际改动 0**，不能说主动修正已证无效，也不能否定视觉本身。未跨图改分。|
|[Hybrid-QF A，完整 B700](https://github.com/luqie0106/multimodal-object-detection/blob/d6694fe90411e441c0ec1db460338c7cf91d8b7e/research/hybrid_qf/B700_RESULT.md)|固定现成加入/移除动作组合，并非同一个 GT 的几何剂量配对|三族真候选，E 原生查询真视觉，R/D 几何；五折真实 AP 动作标签|场景动作包效用，不是每个候选十档准确度|等量各加1,400、移1,407，几何43.92753 / 真43.84032 / 置乱43.81103 / 不干预44.15393%。整套 AP 和席位比较真实，但三臂以原生/参考冻结评分参与，非独立跨图视觉质量头，不是同实例排序。|
|[PBJ-X0](https://github.com/luqie0106/multimodal-object-detection/tree/bef0336d17af38240ff13376758e8d9c3635ae6e/research/pbj)|真实同一 D_A 原生行与自己的 W0 融合席；不造框|B700 五折，A-only 检测器生成候选；独立 COCO ConvNeXt-L stride8 的19个共有/独占/条带视觉区|10档 E05 替换后**正式匹配救回/损伤**，考虑夺回/失去匹配而不要求两框属于同一 GT|真框对、反对称比较、纯几何、绝对 ROI、同图等动作 GEOM/ROI；正式 mAP 冻结原全局排名。未提供折内跨场景的等形状视觉置换，也未单独报告只看“同一唯一实例”的 IoU 阈值胜负。|

PBJ 实测：W0 **43.301306%**、GEOM **43.258578%**、ROI **43.278255%**、PBJ **43.280518%**。PBJ−W0 **−.020788 pp**（95% [−.057880,+.032264]），PBJ−同图等动作 ROI **+.002238 pp**（95% [−.037089,+.060194]）。不是空动作或工程未完成。实际五折训练及正式 AP 阶段只用 27.693 核秒 / 27.948 墙秒；历史视觉提取确实用 GPU 90.306 秒，这次不重做。

## 决定

- **实践路线停止。** 新换一个头、一个损失、另设阈值、继续改框或做跨图校准都不是针对新信息，不能据此申请 GPU 或生产。
- 若现在只想找线上提分，不花这次预算；现有记录已足够把视觉挑框降权。
- 若确有需要分辨“局部视觉看不出来”与“能分辨同实例、但跨实例消费/AP 兑现失败”，唯一可选项是 [PBJ-COND](PROTOCOL.md)。它只接受历史同一候选对和特征，以 GT 仅事后定义测量总体；加强错位视觉负对照，不新开检测或 AP。即使阳性仍不能推出任意新框质量、去重或比赛收益。
