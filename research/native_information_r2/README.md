# 第二轮独立科研｜在 ECDet 产生候选之前，改变它读到的证据

2026-12-16 · 基线 `origin/main@f6289452a72cd1396afdca45afb356f7be72dc63` · [给阿点的冻结实验协议、AP 门和预算](PROTOCOL.md)

**建议今天只先批 Q。** ECDet 的第一个解码层改完参考框，第二层仍拿最初的位置编码决定往哪里看。直接在这个交界处做一次位置刷新，用同一权重、同一批原生查询和等幅反向扰动做对照。无需重新训练，完整 B700 上限 7 GPU 分钟。若这里没有收益，不继续枚举层号、幅度或模型。

|顺序|独立问题|改变的量|能带来的新信息与主要反例|开发总上限|
|---|---|---|---|---|
|1 · Q|目标移动后，注意力是否仍按旧位置安排采样？|只改一次跨注意力的位置输入|重新读取同图其它空间特征。原始位置也可能恰好提供稳定的实例身份|7 GPU 分，18 CPU 核分，工程 2–3 h|
|2 · J|细网格双线性插值是否把前景与相邻背景混在一起？|由原图 RGB、IR 和有效原始深度共同决定四邻点的插值比例|能引入主干未见的辅助模态边界。若高层特征本来跨界、模态错位或 RGB 已足够，就没有条件收益|14 GPU 分，38 CPU 核分，工程 5–8 h|
|3 · G|已选位置学会作为查询发问的能力，能否反过来改善下一次选点？|仅恢复普通查询内容到编码器的直接梯度，短训现有 HybridEncoder|可改变全图选点、内容及特征，推理图不变。也可能只增强旧赢家，压制邻近目标|先 3 GPU 分，含两臂训练和导出总计 ≤27 GPU 分、55 CPU 核分，工程 4–6 h|

各项互斥测试，不叠加。排序依据是证伪成本和可区分的机制。**唯一明确引入外源像素信息的是 J，唯一能改变进入 Top300 的编码器位置的是 G。** Q、J 都能改变末层 300 个框及导出的类别对，无法让未选点变成新的初始查询。没有一项已证明能涨分，也没有证据把用户提供的 61.7% 与榜首 65.6% 的 3.9 pp 差距分给具体模块。12 月 23 日冻结、27 日截止只用于排期。

本轮仅阅读归档、公开论文和固定版源码。未连接天选、执行实验、打开数据集或读取 Test1000。下文 H600 数字来自旧报告，未用于选参。历史路径表示有归档依据，当前权重和缓存是否仍在机上由执行者在获批后核对。

## 1. “没有候选”究竟差在哪里

### 低阈值主要缺兑现，高阈值同时缺准确提案

从 [R25-A A0 的最大二分匹配](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/RESULT.md) 可以做一个直接分解。固定旧 H600 无 Full、无 SAM 的 P13E2。F 表示该研究的最终名单，U⁺ 包括已审计的 25 路入口、独立补框及 ECDet 抑制行。此处 F 与开发模型 F_A 不同。令 g 为 F 正式贪心命中，m 为 F 最大匹配，u 为 F∪U⁺ 最大匹配。每档分别有 4,028−g = (4,028−u) + (u−m) + (m−g)。

|IoU|正式 g|扩展 u|扩展仍无法同时命中|名单外的匹配容量|名单内可重匹配差|
|---|---:|---:|---:|---:|---:|
|.50|3,899|4,015|13|116|0|
|.75|3,213|3,790|238|576|1|
|.90|1,339|2,307|1,721|968|0|

**在 .90，旧名单未命中的 2,689 个名额中，约 64.0% 即使放开原分排序、名单长度与匹配选择，仍缺同时可用的同类几何。** .50 这一比例只有 10.1%。这是从同一扩展集合得到的匹配数差，不能指定某个 GT 必然无解，不能跨阈值相加，更不能折成 AP。U⁺ 没收全所有族的 NMS 前张量，故不能归罪于主干或断言 1,721 个对象在图像里不可见。另有 [25 流统计](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa966380712e3008c8bb0040f05fe223b6b/research/geo_expert_oracle/README.md) 在 .95 仅 1,149/4,028 有同类边，允许一框多用且来源更窄，不能拼入上表。

这也解释了为什么单纯救回低阈值缺失的中心很难覆盖当前问题。[C0](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/C0_RESULT.md) 为尚未入选的位置另解码 32 行，对原集合连异类 .50 边也没有的 12 项救回 0。另一方面，[R20 两族](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/evidence/da-accept/README.md) 中 D 在 .90 补到 F 缺的 260 项里有 255 项 F 已达 .50。值得检验的是已接近目标时能否取得更有用的证据。那些证据若进入旧池仍被平均掉，同样不能交付。

### 分辨率与定位容差并不等价

只看同宽 w、同高、横向错开 d 的两框，IoU=(w−d)/(w+d)。要过 t，需 d≤w(1−t)/(1+t)。1024 画布上宽 16 的目标在 .90/.95 只容许约 **0.84/0.41 像素**，宽 32 时约 1.68/0.82。双轴误差会消耗更多余量。最细层步长 8 并不意味着预测被量化到 8 像素，但在格点之间如何取值可能有影响。框标注、裁切与传感器错位也可能超过容差。

- [A700 静态赋值](https://github.com/luqie0106/multimodal-object-detection/blob/e11709146f6186cf6195ec4e2498fc3df1fdeacc/research/ap_preservation/A700_STATIC_RESULT.md) 有 1,126/5,093 项面积小于 32²，38 项网格未命中、42 项因重叠抢占完全失去正点是**全部尺寸**的统计。98.43% 至少获一点指拟议辅助头，不代表原生 Top300 选中了这些点，更不保证采到可区分的边界。
- [ECDet 等权重变尺度](https://github.com/luqie0106/multimodal-object-detection/blob/dd5779726b18fc12e4bfe08764fdce949613e80c/research/ecres1212/README.md) 将 1024² 改为 1152²、1280²、1344×768，单模依次 −.0312、−.8050、−1.6025 pp。短边 <32 的 1,596 项，含基线的 .90 覆盖 164/163/155/100。输入更大同时改动整套特征、位置和种子竞争，不能隔离插值混合。旧[切片合同](../../docs/MMD_R37_scale_research.md)、[冻结裁片与微平移](https://github.com/luqie0106/multimodal-object-detection/blob/f4070325527084620b5a0558e79a4807e6382017/docs/MMD_frozen_inference_20261211.md)和[已交接的 RF 相位](https://github.com/luqie0106/multimodal-object-detection/blob/fe07ac1c3de529e288a8b206ebd9506b213ff9f5/research/rf_phase/PROTOCOL.md)均不重启。

## 2. 从实际代码定位三个可干预点

[C-3R 身份](../../docs/evidence/c3r-20261214/fa/receipt-compact.json)指向 EdgeCrafter `d8752b75…`。[基础配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet.yml#L19-L85)与 [X 覆盖配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd.yml#L50-L85)合读，不能把通用类默认值当实参。[EdgeCrafter 论文](https://arxiv.org/abs/2603.18739)侧重紧凑骨干、蒸馏和效率，下面的具体差异以源码为据。

1. **选点。** [输入与选点](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L565-L711)将 128²、64²、32² 的 256 维图展平。三个同宽输入投影均为 Identity。编码器按每格最大类 logit 取 300/21,504，之后才算种子框。无效 anchor 的 memory 被置零，分数没有显式置为负无穷，不能声称 20,744 个有效点就是实际候选集合。C0 证实当时 default、memory 内容与层号，但本轮仍须记录真实入选 ID。尤其避免把另一次 query×class Top300 当成 300 个新位置。
2. **Q 的直接依据。** [ECDet 循环 L355–394](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L355-L394)在循环前计算一次位置向量，循环内更新 reference。该向量[同时进入 self 与 cross](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L251-L274)。对照 [D-FINE 官方同构循环 L402–447](https://github.com/Peterande/D-FINE/blob/c09540b2475cc6eff45b1e1322bbb28eea19bb26/src/zoo/dfine/dfine_decoder.py#L402-L447)，相同类型的 MLP 在循环内每层重算。[DAB-DETR](https://arxiv.org/abs/2201.12329)和 [DINO 官方实现](https://github.com/IDEA-Research/DINO/blob/d84a491d41898b3befd8294d1cf2614661fc0953/models/dino/deformable_transformer.py#L673-L750)也提供动态位置先例。**这是一项架构差异，尚无证据表明它是错误。** 固定向量可能让模型同时保留出发点和当前位置。
3. **J 的直接依据。** [采样算子](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L184-L205)用当前位置、宽高、各层点数和预测偏移生成采样点。每头 3/6/3 点共享 softmax，点数不是注意力质量。默认[双线性取值](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/utils.py#L104-L125)仅依赖几何距离，零填充、align_corners=False。注意力可学习避开边界，但取值时四邻点没有显式的当前像素相似度。[FeatUp](https://arxiv.org/abs/2403.10516) 的[官方 JBU](https://github.com/mhamilton723/FeatUp/blob/6b5a6c0e91f75e69194807128dcbc39c3084a30d/featup/upsamplers.py#L184-L244)学习引导核，[AnyUp](https://arxiv.org/abs/2510.12764)有预训练的通用上采样器；[2026-11 CARL 研究](https://arxiv.org/abs/2611.27541)在高光谱色卡上比较无训练引导。三者都不能证明 MMD 框 AP。本案只在已有稀疏点上重分四个系数，无新模型或外部权重。
4. **G 的直接依据。** 普通内容是 `enc_topk_memory.detach()`，初始框也 detach。但 [decoder 调用](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L735-L753)仍把原 memory 作为 value 传入，[criterion](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L322-L440)另有编码器、预框和多层监督。这里只少了从“作为查询内容”回到被选位置的直接路径。近期 [BS-O2G 预印本](https://arxiv.org/abs/2609.26092)讨论将分散在多个查询的知识通过图和反向共享传递，适用对象含持久查询基；ECDet 本任务采用逐图 gather，不能把行号当跨图固定基。[Beyond Hungarian](https://arxiv.org/abs/2603.08514)用 GT 引导的注意力改变匹配。本案保留原分配和预测图，仅检验一条原生梯度路径。它并不会使离散 TopK 可导。

## 3. 三种模态还有什么值得问

|信号|已有证据的约束|这次能检验的剩余问题|
|---|---|---|
|RGB|[R32-L](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r32/RESULT.md)按整数边界调整，平均 IoU 上升而 mAP −.28341 pp。[V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md)读原图条带选旧动作仅 +.032916 pp，区间跨零|主干之外的局部像素差能否在解码时帮助选择特征？J 的仅 RGB 对照回答这部分。纹理、影子、反光也会造假边|
|IR|[IRX](../../docs/evidence/r12-irx-20261213/README.md) Real 单模不及 Zero/Shuffle .2329/.2628 pp。[CF-MRC](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/RESULT.md)真实 IR 对同容量 RGB −.475245 pp，换种子波动 1.428504 pp。[旧语义与角点实验](../../docs/MMD_IR_semantic_and_corners_20261209.md)存在半 patch 采样偏差等限制|IR 若能区分 RGB 近色的两个邻点，是否能改善取值？不假定是标定温度。跨谱错位、热背景或相似纹理可能使真实配对更差|
|Depth|[原始抽查](../../docs/MMD_Depth_geometry_preflight.md)的 72 张 uint16 PNG 唯一灰度中位数由 16,173 右移后降为 68，零值中位占 28.44%。[H-depth](https://github.com/luqie0106/multimodal-object-detection/blob/d273ab2dcc546a879697167150048a1c5dab7d60/research/hdepth/README.md)已试 stride16 区域 log-depth 残差，[归档复核](../../docs/evidence/kiro-round15-u1-20261214/final-independent-review.md)内容对掩码单模仅 +.004591 pp，双池均微负|保持有效原生深度的局部次序，用来区分前后表面。洞和低位深不投票。不能由无效掩码、图像来源或全局场景推断距离|

比赛材料记载三模态空间对齐，不能据此保证每一条边都亚像素重合。J 要求真实引导同时胜过 RGB 和破坏空间对应的对照，单模态消融只供解释。若去掉某路仍相同，不把它算作该模态的新贡献。

## 4. 排重与取舍

- [第一轮集合协议](https://github.com/luqie0106/multimodal-object-detection/blob/3ba14d256df4f42c2d770028578d1e72d3bb87ab/research/ap_preservation/FREEZE_A.md)、已评的混合候选空间、[稠密支路](https://github.com/luqie0106/multimodal-object-detection/blob/f2b52773b2659043b03e3a9933a5303d39b21532/research/ap_preservation/DENSE_A700_FREEZE.md)全部独立。三案不改变集合解码、席位决策或正点集合。也不做[跨层 GO 多数归属审计与修正](https://github.com/luqie0106/multimodal-object-detection/blob/f2b52773b2659043b03e3a9933a5303d39b21532/research/ap_preservation/ENCODER_REVIEW.md)。该冲突确有源码可能性，已有专案。
- [C4 轨迹](https://github.com/luqie0106/multimodal-object-detection/blob/f9ed57fa2688f89e58ae7e76e6d9a57d6e263357/docs/MMD_decoder_trajectory_20261210.md)用收敛性选框，[P-Q2](../../docs/evidence/ecdet-pq2-20261214/README.md)从中间量回归边残差，[Q-B](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md)向已有父框发请求。Q 在原生 300 行内部改一次读取，不注入父框，不预测输出框的修正量。
- [R25-B](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md)、[R26-B](https://github.com/luqie0106/multimodal-object-detection/blob/4a7e6d9a5ef339da4d9d694f8a5cdadca4df108c/research/r26_b/R26B_CLOSEOUT.md)、[R27–34 总结](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/README.md)约束了次框、信用迁移、几何动作与联合排序解释。G 不拟合任何融合损益，也不靠额外轮数胜出。J 不把模态投成残差特征，不在最终框上采条带。
- 继续放大输入、再买一个完整大模型、Learned TopK、增加解码层或改匹配器，均会把选点、训练预算、模型容量等同时改变。现阶段先保留可直接比较的干预。若三项失败，按各自证据边界关闭，不借别的模型、剂量、类别子集或榜分救回。

**首个决策只需 Q 的一次完整开发对照。** 之后是否投入 J 或 G 分别看资源和授权，Q 的符号不构成另外两项的证据。哪怕三者都正，也不推断叠加收益。
