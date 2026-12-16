# R28｜同一父框、同样位移，该平移还是缩放？

**独立设计，待审批。** 2026-12-16，依据 [origin/main 的 AGENTS](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/AGENTS.md)。本轮只核对归档报告、代码、元数据及已有回执，做解析推导。未读取在线逐行预测、未接入天选、未拟合或评分。R27 保持 STOP。本文的 R20–R27 指 12 月的新科研序列。

**建议只保留一次有前置停止门的 CPU 证伪。** 先问：同一框的两条对边，在中心平移与宽度变化之间，有没有额外的、可由原生证据识别的效用差？这一问题不要求模型能预测坐标误差的条件均值。假如训练数据连两种偏好都没有足够场景支持，算完动作表就停；若信号仅是总体偏好，或者未改善真实 AP，也停。不据此再试另一种步长或另一套网络。

[理论推导与反例](THEORY.md) · [候选冻结协议、资源与停止条件](PROTOCOL.md)

## 1. 为什么不再回归同一残差

[R27 报告](https://github.com/luqie0106/multimodal-object-detection/blob/de973b9866e2afc6b401f556034272150f6c4265/research/r27/RESULT.md)和[真实代码](https://github.com/luqie0106/multimodal-object-detection/blob/de973b9866e2afc6b401f556034272150f6c4265/research/r27/r27.py#L417-L462)里，监督从可见区间的边界开始量，动作却从区间内的父框开始走。即使已知边界外还差 0.8%，若父框先要走 1% 才到边界，原样走 0.8% 仍在里面。这个反例不依赖岭回归好坏。

- **能确定的**：3,357 个原配对框中，实质越界仅 1 条边、1 个场景。根据已有请求极值，即便预测方向对了，正向离边界超过 **0.58131%** 轴长、负向超过 **0.37522%** 的配对边也不可能达到原 0.5% 越界门。它是对这批已记录输出的必要条件，不是一般模型上限。
- **不能确定的**：多少本来可识别的边被内部距离、符号抵消、岭收缩或裁界各自压住。折外方向 BA 54.49%，较几何 +1.28 pp、较置换 −0.11 pp，两个区间均含零。这个结果既不能单独判为“没有信息”，也不能单独判为“模型明明知道，只是走不够远”。
- **值得换的问题**：相同的单边误差分布，可能对应完全相反的整框动作偏好。[反例](THEORY.md#example)给出一组只含两个可能标注的分布，左右边均值全为零，只有对边关系能分出哪种移动有机会过 .95。它证明两个问题不等价，不证明 B700 存在这种可预测性。

## 2. 历史反证对方案的约束

以下均为旧回执，差值单位 pp。没有把新的机制猜测记成实证。

|固定证据|对 R28 的限制|
|---|---|
|[旧主项目 R23](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R23_cross_review.md) 已提出簇内选框和四边条带回归；[P-Q2](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/ecdet-pq2-20261214/README.md) 的内部表征没有改善单模带符号残差。|不主张第一次用隐状态定位，不再从视觉条带直接估计边坐标。|
|[R20](https://github.com/luqie0106/multimodal-object-detection/blob/732a36961794595ace56872eedd7aa834d79a267/research/r20_lgf/RESULT.md) W1 +.12152、W3 −.15120；[匹配归因](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/evidence/w3-coverage-ablation/README.md) .95 TP 377→393，AP95 却 −2.07821。|既不再学习凸权重，也不以净 TP 判成败。必须固定席位、复算宏 AP 与高精度损失。|
|[R21-A0](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e18727b226daa7feab091a5cdd791ce46e/research/r21_fusion_design/RESULT.md) 85,258 个原成员替换，78,868 个不改正式 TP 位；精确增量 AP 监督 −.04079，95% [−.17787,+.14489]。|换成轴内四点的交互差，避免把单个全局 AP 增量直接当标签。局部目标舍弃了排序包络和后继匹配，可能反而更差，因此最终只认正式评分。|
|[R23-A](https://github.com/luqie0106/multimodal-object-detection/blob/a6d9bb467ba2eb3fc93da286848188f0341877e4/research/r23_a/RESULT.md) R2 +.33723，置换 +.33903；[R23-B](https://github.com/luqie0106/multimodal-object-detection/blob/f13d54b3b5fa623f018ea51d4c67899046e923f3/research/r23_b/RESULT.md) 两席有 123 个非零 AP 交互，却无一个场景见证联合先知优于可加先知。保宽平移也未稳定优于几何。|非零交互不等于决策增量。现在是**同一席位内**的对边，不是两个席位；平移与缩放必须在同一批行上竞争，且要实际改变动作、胜过两种固定模式。|
|[R24-A](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md) Q-B −.43565；[R24-B](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) 三族共同匹配子集的共模份额 95.03%，但留一 GEO 的 mAP10 贡献为 +.321/+.196/+.526。|不直接跟随请求框；共模含标注噪声且依赖分解，不能推出条件响应不可识别。|
|[R25-A B0](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/RESULT.md) 请求 h 令存在性 LL 相对降 3.56%；[B1](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/B1_RESULT.md) 较 R22 +.35446，但对去 h 区间跨零；[迁移](https://github.com/luqie0106/multimodal-object-detection/blob/fcb74a77930b04f991522c6c1bc07583f2d3de21/research/r25_a/transfer/RESULT.md) 未过门。|难度、存在性、位置方向、对边配合是不同目标。只在对边项中做原生特征增量对照，其余选择信息完全共享。|
|[R25-B](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md) SET-F 相对镜像 mAP10 +.02639；DIST 相对 SCALE +.00297，区间跨零。|不增备用框，不把四个边缘分布相乘当作联合后验。观察同一行同幅运动的响应差，不把镜像差归因于视觉。|
|[R26-B](https://github.com/luqie0106/multimodal-object-detection/blob/4a7e6d9a5ef339da4d9d694f8a5cdadca4df108c/research/r26_b/R26B_CLOSEOUT.md) S3 的 .95 排序净修复 11,971 对，包络净 −.378023；[DAI](https://github.com/luqie0106/multimodal-object-detection/blob/c9cc6baed4c25644a07bbfdfe028d4ac885e5d84/research/r26_a_dai/RESULT.md) k10 前 1% 行占 87.17% 权重，关键位置增量未确立。|不按已知损伤行或事后类权纠偏。记录包络、损伤分母及前十席；不让代理损失替代真实效用。|
|[R27](https://github.com/luqie0106/multimodal-object-detection/blob/de973b9866e2afc6b401f556034272150f6c4265/research/r27/RESULT.md) F 对 W0 −.00494，F 对 CLIP −.00430。|没有新增传感器。改变的是被预测量和可检验决策，不沿用其位移、反号、最优折或剂量。|

## 3. 投资判断

**论文问题比当前竞赛机会更明确。** 在不增加视觉观测的前提下，能否读出同一父框的对边联合效用，而非只读出绝对误差或某一边方向？即使通过，也只证明当前学习器在当前接口有条件预测价值。既不证明视觉因果性，也不证明能突破全部可见范围或成熟强池。

建议仅在 CF-MRC 无资源冲突且负责人另批后，按协议一次执行。预算估计含余量 **10.8 核分钟、2.16 GiB，GPU 0**。没有新的独立场景资产时，不得将重复开发集过门升级成确认；证据不足时直接收尾。无需预留 GPU 或生产任务。
