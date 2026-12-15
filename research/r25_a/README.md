# R25-A ｜先找出漏检发生在哪一步

2026-12-15 · 独立研究设计 · [可分段审批的实验协议和预算](PROTOCOL.md) · **没有执行实验**。本文中的实测值均来自已提交报告。61.7% 是用户给出的线上背景，未用于选方案、定门槛或估算增益。没有读取 H600 / Test1000 的预测或标签、Kiro 未提交研究或生产资产，没有运行模型、拟合或占用 GPU。

## 投资决定

**先给强池一次“补一个不同对象”的机会。** 首批只建议 A0，复用 CPU 缓存，最多 6 核分钟、6 分钟服务墙钟。它能同时回答两个问题：现存框有没有值得抢救的 AP 空间，还有多少遗漏对象根本没有出现在既有输入里。前一个答案决定是否做 A1，后一个决定是否值得为 C 申请一次推理。B 可独立做，若只能做一种科学诊断，优先 A0。

|优先级|投资对象|唯一关键问题|可以改变什么|最便宜的反证|
|---|---|---|---|---|
|1 · A|强池剩余证据与集合补全|不用改分穿过 WBF，能否从不同来源尚未解释的证据里选中漏掉的对象？|每图最多一个末席，保留原始候选坐标|逐类、逐档放宽后的 AP 仍够不到投资线，或可救场景太少|
|2 · B|条件查询作为存在性见证|给定已有外部分数、类别、位置、请求输出框，h 还能识别该处有无所报对象吗？|只动已入席行的置信度|跨场景存在性损失不降，或增量不能超过直接学信用的头|
|3 · C|未入选编码器位置的二次发现|比起多读末层类别或顺延编码器名次，面向未覆盖区域分配计算能否创造新位置？|冻结模型，另取 32 个空间种子，至多交付一个新对象|强池输入已覆盖，或同预算普通扩容取得同等发现|

三个方向有不同失败含义。A 的末席太晚不代表编码器无用，B 的读出失败不能证明 h 无信息，C 的原生框找到了 GT 也不保证最终 AP 上升。A、C 共用末席作为低成本交付测试，分别对原 REF 评，不叠加。C 先看真正的位置发现，再看这个受限出口。

## 从反例开始

**漏检有两本账。** [E0 O4 和独占统计](../../docs/MMD_Round18_E0_20261214.md)的 P13E2 在 .50 有 4,028 个 GT、3,899 个匹配、129 个未匹配。ECDet 已有 53 个同 GT 的单流匹配，给其中实际低于 q90 的 20 行抬分后仍救回 0 个。另有 ECDet 在 .50 输入独占为 0 的记录。这几项并不冲突，多个流都能看到同一个目标，最后仍可能一起丢掉。由此可算：

- 最终集合微召回缺口 129/4028 = 3.20 pp，其中至少 53/129 = 41.1% 有现成同类框。**全流均无同类 .50 框的 GT 至多 76 个**，还要扣掉仅其他流可见、或有框但被一对一分配占用的 GT。76 是该口径的上限，不能作为新增 TP 预期。即便全救回，这部分也至多增加 1.89 pp 微召回，不能换算成宏 AP。
- 对给定图类阈值，画候选与 GT 的二分图。无边、每个 GT 有边但同时匹配容量不足、原分顺序贪心配错是三件事。设最终贪心数 g，最终最大匹配数 m，原生输入与终框并集的最大匹配数 M，总 GT 数 n。则 `n−g=(m−g)+(M−m)+(n−M)`。并入终框保证嵌套，因为融合可能创造原输入没有的命中。末项还含冲突，另列零度 GT。中项放宽了席位与排序，只用来定位损失。比较各层时保留 GT 身份，不从两个独立最优解的名单差认领功劳。
- [R24-B 全文](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md)和[分档表](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/TABLES.md)给了一个重要限制。C4 删除 4,963 个独有席并回补 4,950，损失 +.1037 pp，稳健十类 +.1164，但 AP50 边际 **−.0536**，AP75 **+.3507**。独有席位的价值成立，低阈值新对象发现仍须单测。R7 FULL +1.5948 同时改了聚类、直接输入及见证，置空又改变信用头的输入分布；不能做列间减法，也不能据此主张 IR 因果收益。B→H 三族排序只在 1/5 与 0/5 项上保持。小池可证伪接口，不替强池作决策。

**同一个高分可以回答三个不同的问题。** 令 E 表示该行附近有同类标注，Lₜ 表示该框有同类 IoU≥t 的边，Tₜ 表示该框按指定顺序取得一对一 TP。若 E 取同类 IoU≥.30，则 t≥.50 时 Tₜ⊆Lₜ⊆E。对可观测输入 x 和给定前缀 P，有

```
Pr(Tₜ | x,P) = Pr(E | x,P) · Pr(Lₜ | E,x,P) · Pr(Tₜ | Lₜ,x,P)
```

这是条件概率链，没假定独立。E 是有标注支持的宽松代理，仍受框尺度、同类邻居和漏标影响。最后一项会因换序而变。高质量重复框可前两项都高，最后一项为零。以原排序十档平均信用 Y 为例，直接预测 Y 与分解成 Pr(E) × E[Y|E] 在无限信息、零估计误差下具有相同条件均值。拆头的投资理由只可能来自**有限样本与信息分工**。因此 B 对照同输入的直接头，检验新证据进入哪一项；不把乘法恒等式当创新。

## 实际信息链和断点

1. [固定版 ECDet decoder](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L644-L711) 先用有效格点 memory 算编码器分类，再选种子，**选后**才算 bbox head 加 anchor。default 取各位置最高类分，另有 one2many / agnostic。1024 的三层有 21,504 个名义格点，[迁移记录](../../docs/MMD_ECDet_X_migration_admission_20261209.md)可核。未选格点没有现成完整检测框。训练配置、有效掩码、是否用可学习内容在获批时按现场核对。该文件 [L96–102](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L96-L102) 用四边分布统计生成每查询的共享质量偏置，加进类别 logits。去掉偏置不会自动得到纯存在概率。
2. [P-Q2 捕获 L37–95](../../docs/evidence/ecdet-pq2-20261214/capture.py#L37-L95) 与 [R24-A 捕获](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/capture.py#L25-L138) 证实末层 300×12 展平取 300。若 Top300 触及 u 个不同查询，则剩下 3,300 个类对中，只有 300−u 组对应完全未出现的查询，每组又共享一个框。其他是已有查询的类别尾部。u 未知。P-Q2 存的是筛后特征，不能拿它还原全部 tail。R24 的 h 来自外部父框与预测类提示，普通行和请求隔离，隐状态可编码提示本身。旧 BF16 与 FP32 的 2,400 行有 1,942 行按秩类别不一致，跨推理名次不是身份。
3. [E0 L171–206](../../research/e0_round18/e0.py#L171-L206)、[make_pool](../../research/r44_production/fusion.py#L9-L45) 和 [credit](../../r38_r39_credit.py#L15-L49) 给出实际链路。成员门和各自 NMS → WBF .75 → 合法 WBF 前 200 加 C4/Best 原生补框、去重 → R6/R7 在四档提供不限次和剩余见证 → 冻结头与原分几何平均 → NMS .90、截断。R7 对一个候选作证与 R7 把一个新对象带进名单是两个接口。[K1-b reference](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/b.py#L21-L47) 的 traces 只含最终 NMS 后截断前的合法行和关联，未存删除全集。A 必须回到成员缓存，不能声称从 traces 读到了全部被抑制框。
4. [E05 L43–109](../../e05_competition_eval.py#L43-L109) 先图内 Top100，后跨图按类稳定排序，每档独立贪心，严格 recall **大于** 采样点。用末席插入能隔离新对象与前缀调序，还允许一个很便宜的上界。代价是置信度低，稀有类与 PR 台阶可能主导读数。严禁将这个局部上界写成检测器天花板。

## 三个可投资的机制

### A　让现有集合解释证据，再把剩余证据交给一个新对象

固定前缀 P。对每路原生观察 w，看已有集合最好能解释到多少。添加候选 a 只收取它比 P **多解释的份额**。各路先在内部限量，再要求第二路支持。这样一个有许多重复框的物体不能仅凭框多占据新席。坐标直接复制一个原生框，无需重新聚类。以两路观察各与 a 重叠 .65 为例，若 P 已分别解释 .64 和 .63，剩余只有 .01 和 .02；另一个各 .6、P 均未解释的假设便可能胜出。是否有这种有效选择交给同候选、同席位的普通支持对照。

[R31](../../docs/MMD_R31_R32_final_report.md) 已有限次作证，限制次数本身相对可复用见证只有 +.027449 pp 且区间跨零。此处新增的是从未解释的**原生位置**构造输出，主动穿过旧池的候选边界。R24 SET 仍要求现有主簇，E0 O4 仍要穿过原有 WBF 和截断。[R23-B](https://github.com/luqie0106/multimodal-object-detection/blob/f13d54b3b5fa623f018ea51d4c67899046e923f3/research/r23_b/RESULT.md) 同两个旧分值槽的联合选择正遗憾场景为 0，不能据此再投一个两席动作网络。A 检查真实池外位置。

**比赛价值**在于无训练、无需新增亲本、原有高位保留，若尾档 AP 空间不足即可廉价终止。**科研价值**是分离观测缺失、候选容量、匹配竞争、最终截断四类原因。高度相关的多路假阳性和同类拥挤会破坏残余证据假设，必须单列拥挤处的误删和假补。

### B　用 h 识别有无同类对象，将严格质量和重复竞争留给另一项

[R24-A](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md) 的 Q 主框 −.435648 pp，八动作 AP⁺ +.091772 pp，分别限制了该方向步长和该菜单。15,131 行附近无同类 F 达 .50，它们恰是询问 F 能否在别家提出的位置提供证据的自然子群，绝不能把它们当成 15,131 个漏检。[P-Q2](../../docs/evidence/ecdet-pq2-20261214/README.md) 测了边残差，[R19](https://github.com/luqie0106/multimodal-object-detection/blob/f29a251a051991ffbdff1263ad9bd9b25052222b/research/r19_lf_e0/RESULT.md) 用单流原次序 TP、AUC 与固定降分剂量，在原 AUC .984225 时要求再加 .020 已不可达。这里改用宽松存在代理的相对损失、同域增量和完整重计 AP。

[R22-R](https://github.com/luqie0106/multimodal-object-detection/blob/7788fc0ea4f34291d451f988242d392c4bca64a0/research/r22_kiro/rank.py#L42-L82) 已能从成员、分布和支持特征直接学 Y。相同弱亲本迁移 [H1](https://github.com/luqie0106/multimodal-object-detection/blob/7788fc0ea4f34291d451f988242d392c4bca64a0/research/r22_kiro/h1/RESULT.md) +.700813，换成熟三亲本 [H2](https://github.com/luqie0106/multimodal-object-detection/blob/7788fc0ea4f34291d451f988242d392c4bca64a0/research/r22_kiro/h2/RESULT.md) +.218296、区间跨零，两者各档净 TP 都不变。故把 R22 设为强对照，同时以相同 h 比较“只给 E”和“直接给 Y”。不从单纯胜 W0 得出机制结论。

**比赛价值**取决于额外信息能否超越原信用、能否跨池读取，近期低于 A。**科研价值**是判断显式外部请求是否能令检测器在不出框的位置充当证人。现有数据只能证明条件相关，无法隔离视觉内容、类提示或框先验的因果份额。保留固定席位，不宣称发现原名单外的位置。

### C　改第一次查询分配，向被漏过的位置要一次独立答复

只向**原编码器未选中的位置**追加查询。借用强池已覆盖的区域来降低重复申请的优先级，以同一个冻结 decoder 比较顺延分数、普通去重、集合条件去重。最后一个对照决定是否真的需要强池上下文。另从同次普通前向取末层未上榜的查询和类别，避免把“多试几次标签”误判为发现新位置。不靠改框、重训或外部教师。

**比赛价值**是唯一有机会越过现有原生输入支持域的一路，机会数也最受限制。**科研价值**是用同一网络、同一图像分离空间预算、标签截断和集合漏检。种子低分、越域解码、前缀中的误报遮挡真目标均可能使之失败。若只有类别恢复或更严格 IoU 变好，关闭本轮空间发现假设。

## 文献给出的约束与取舍

- [Zhou 等，Probabilistic Two-stage Detection](https://arxiv.org/abs/2103.07461) 论证候选阶段目标概率如何进入终分；[Li 等，GFLv2](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalized_Focal_Loss_V2_Learning_Reliable_Localization_Quality_Estimation_for_CVPR_2021_paper.pdf) 从四边分布提取质量。两者支持分别检验存在与质量，不能证明 ECDet 的任一 logit 是已校准物体概率。B 加入提示和输出框对照以减少捷径。
- [Hosang 等，Learning NMS](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf) 说明邻域关系可用于重复检测决策；[Hess 等，Object Detection as Probabilistic Set Prediction](https://arxiv.org/abs/2203.07980) 将预测对象设为随机有限集。它们启发了 A 的集合条件，但前者不能凭空产生新支持，后者的集合似然与本赛严格 AP 不同。在证明集合动作有收益前不拟合完整生成模型。
- [IterDet](https://arxiv.org/abs/2005.05708) 引入历史检测来继续寻找目标，[Zheng 等，Progressive End-to-End Object Detection](https://arxiv.org/abs/2203.07669) 分开已接受与待处理查询、逐步分配剩余监督。C 把历史换成跨模型池，用推理时干预先验证剩余空间，省去新增检测器训练。
- [DDQ](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_Dense_Distinct_Query_for_End-to-End_Object_Detection_CVPR_2023_paper.pdf) 强调稠密而互异的候选；[Salience DETR](https://arxiv.org/abs/2403.16131) 讨论两阶段选择的冗余与尺度偏差。C 因此保留普通去重对照和按尺度诊断。论文数据、预训练权重和外部 AP 不转入本任务。

先排除大规模集合生成器、整模增加查询数重训、用 IR 做普通 KD、直接再训一个 C4 类亲本。它们都无法用一轮低成本对照分清缺少位置、缺少标签还是排在太后。若三条线均停，按具体门记录阴性或未决，保留已有资产，到此结案。
