# Train1400 与成熟三族路线：真资产、成本、迁移纪律

**先做 B700；全1400几何与GT齐，但没有场景折外的完整三族视觉监督。** V1沿用原 Top100/BF16 入口；V2 可以保留三族各自 native precision 的 pre-NMS Top300，E 采用独立的 R25 FP32 权威几何与同一前向真视觉，不能声称复刻旧 BF16 生产链。本次只读，未评分、训练、启动 GPU、修改队列或读取 Test1000 内容。

## 真实覆盖

- 原 COCO Train1400 的 stems **恰好**等于 A700（318 场景、5093 GT）∪ B700（290 场景、5296 GT），零同图、零同场景，合计 608 场景/10389 GT。Train SHA c5447da8…c694；A/B SHA 69f8802e…1665／3a5e334c…2a34a。没有第三批。三个开发亲本 D_A、F_A、R_A 的完整权重 SHA 见脚本。三个都训练过全部 A700 模体。
- A700 不是没有候选：R20 D/A、R19 E/A、R20 R/A 分别有 208828／209981／206719 条（合计 **625528**）真实 pre-NMS 候选，700图各全。路径分别为 runs/research/r20-lgf-20261215a/{D,R}/A.json.gz、runs/research/r19-lf-e0-20261215a/inputs/A.json；短 SHA 9aabad50…7426、3cb9782a…7598、3dfb41a9…ee63。未找到同 A 的全三族末层嵌入；FDR 或旧 8 边统计不是 256D decoder query。
- B243（163 场景/1851 GT）已具三族真实 NRF Top300：D/E/R 保留 72687／72898／72237 行；D/R 用原 FP32／FP16 autocast 路径，但两份存档 query 都是 FP16，几何六字段为 FP64。D/R B457（127 场景/3445 GT）原 #122 正等交付，用同 checkpoint/入口/NRF gather，保留 query int64、类、归一化框、原分、特征和序列。两份封存按 stem 必须互斥并恰好覆盖 B700。B457 全部场景同时出现在 H600，但不在 A。
- **V1 E**：已有 BF16 模型→FP32 原生 post 的 B700×Top100 真末层 V（C-3R quality/B.npz），与原 B 几何用冻结指纹连回。若要求同一 BF16 入口的 pre-NMS 300，仍缺 E_B457 的 101–300 候选与真 query。原 NRF E_B243 与旧 C-3R 正常用其原合同，不从 V2 替换。
- **V2 E**：R25-B MH1 的 runs/research/r25-b-mh-20261215/fdr.npz 已实物查到，SHA 2ec3187e93e60dc80f1b5a9f586aec4c314714e7b600a6cc0531950ead0220ea，348683888 B。全700×300是同 F_A EMA、原 BF16 方案不同的 **独立 FP32 forward 和 FP32 post**。原始 forward 的 top_flat=12×query+class、raw boxes、native boxes/score、完整 logits 和 256D hidden 同次封存；原出口验证同次类/分相等，FDR 解码误差0。native/hidden 存档是 FP32，非法框零 padding 不算命中。R25 已做过一次154.619 GPU锁秒、192.036核秒；此次不重做。
- V2 E 真实轻量验收：读取官方700个 stem、NPZ 头和8图2400有效行，类/去无效/平分顺序的原生证据/有限性通过。定序样本相同一帧的原 BF16 vs R25 FP32 **0/300** 同 rank 行完全相等、238类别错位、300坐标和分数不同，最大同 rank 分差0.01317124（含排序变更，不是同候选数值差）。必须各自封存；坐标和 rank 都不许硬接。这个检查实耗 **0.0774核秒、0.0836秒、RSS39.5MiB**，没有重读333MiB或获取重放锁。
- **因此 #122 合格后，选 R25 E_FP32-native 时 V2 不欠 B700 的 E 各300候选，不欠新 GPU。** 冻结一份同资产 WBF REF* 对照，旧 BF16 官方 REF 单独做展示/回退。对照全部用同 V2 候选、同支持，用相同容量比较绝对 mAP，不能把替换 E 几何的净变化误称 V2 学习增量。D、E、R 分别记录原字段/存储精度；D 不能称无损的 FP32 隐藏向量。不得在相同来源内部混入 V1 或用 Top100 代表整个 raw 候选集合。

## A 训练内风险与执行路径

A 的 GT 合法，但 A 的背景、边界、重复、置信度分布来自三个底座已经见过的图；与 B 外部错误分布混用容易让定位质量与防重复头错误地估计部署困难样本。**不宣称风险幅度或方向已测。** R20 当前正式单模报告只有 B/H；C-3R G1 的 A/B 是 hgroups.json 对 H600 分组，不是 A700/B700 错误统计。A 可另作显式标记的训练内预热/敏感性对照，不当 OOF，不让 A 成绩决定配置。

正式最短路线是 B-only scene-OOF；V1 不变，V2 先 CPU 核接口和资源。要让完整1400的部署错误真具折外代表性，最低是对应 B-only 三亲本预测 A + 已有 A-only 预测 B，或每折保有同模态、同架构及精度的训练外教师。现在未发现完整 B-only 三亲本。名义全1400补录 A-only 输出无法填这个统计缺口；更不能以全1400的成熟亲本重跑同一1400作为折外。未来需以真实场景谱系和等剂量 B-only 参照裁决 A 的价值。

## 价格与可复用规格

- 按 source/view 分块一次前向，同时封存 pre-NMS 原合法行和冻结 NMS/Top100 选中索引。身份字段：frame stem/id/W/H、模态/resize/pad/还原变换、checkpoint/EMA 子树/精度、原始 query×class、pre-NMS ordinal、原始框/分 dtype、不可推断的丢弃身份。不以近 IoU、排序、FP32 下采样或跨亲本拼行。NRF 的有序封存行配合 q×class 身份能表达保留行；原始无效行 ordinal 若旧格式未显式保留，则明确未知，禁止声称可还原已丢的容器槽。
- 在 #122 合格后，**完整1400 Top100 若仅补 A×3 = 2100 源×图**，估 GPU锁5–7min／CPU5–8核min／墙8–13min；最多新210k条，256D FP16纯 payload 102.5 MiB（FP32 205 MiB）。独立 E_FP32 的 V2 全1400 300 仍只缺 A×3（须未来在 A 执行同一 FP32 capture，不能混 BF16），写盘增量约3倍。若要求旧 V1 E BF16 的全300，另欠 E×B457，合计2557个源×图，估 GPU6–9／CPU6–10／墙9–16，且本来 A 训练内的问题没解决。全1400×3×300 最多126万行，feature 本体615MiB FP16／约1.20GiB FP32，另外计 metadata 和临时写；Top100 只省存储/I/O不省原生前向。以上不计训练/评分，非资源审批。
- 估价基于实测 NRF B243 的 D/E/R 单路69.06／29.07／25.07秒和 H371的99.72／39.32／31.04秒；E FP32 路以 R25 实测154.62秒/700为参照，其单路比旧 BF16 E 慢，采用匹配精度时用区间高端。现有 guard 空闲再做本存档的完整 SHA 和张量验身；脚本建议 **≤2核分钟、≤4分钟墙、RSS≤2GiB、零GPU/无swap**，单线程 nice19/idle IO。默认模式仅抽样，不能给 V2 正式全 bank 打勾；--full-sha 只在#122 COMPLETE且原保护允许后，核验各 SHA、700全集互补、全候选 dtype/有限性/来源/去重；仍不包括原 mAP 或 model cohort 适配。

## 成熟双池与生产最短路径

H600 与 Train1400 零同图，但232共享场景、455图。因此 H600 600图/364场景/4028GT 是正式锁定的成熟代理；完整 A∪B 后仅 **H145**（132场景、925 GT）是 scene-disjoint，且 H600 在历史研究中多次使用，不是新盲测。H371 仅排除了 A 场景（259场景、2534 GT）；它对 A亲本+B243可称两者场景外，但不适用于使用 B457/全B 的整网。P2E2/P13E2 是同一 H600 的两套候选构成，固定各自真实五折 RealCredit，绝不在 H600 训练/挑亲本/选参或因看分修改方案，按全600/H145分别报告。

[成熟共享审计](https://github.com/luqie0106/multimodal-object-detection/blob/ffe02b7989dcfbb636d8dfb1d87b4289fd0afd3c/research/shared_mature_query_20261218/AUDIT.md)：原三槽 R28 XFinal×4（RGB FP32）、Train1400 IRX Real×2（实际 RGB/IR、BF16→FP32）、RF-native-Final×4（RGB 原比例 pad、FP16），现成同域候选（共537794）但其对应末层 query 未封存。NRF H371 F_A 权重不同，不能替用；V2 E_FP32 不可贴成熟 IRX BF16。若考虑 V2 的成熟 E_FP32，必须另命名、同次生成真实候选及特征固定 REF*，不能用已有 BF16 结果冒充。正式成熟真实三族一次 export 初估GPU5–8／CPU5–9／墙8–14分钟，Top100 约100–115MiB (FP16示例)，原始300约0.30–0.36 GiB，更高精度约0.55–0.65 GiB，不含评分/训练，不启动。B2 原 Dense 同源 reserve、decoder memory/masks/token/reference 不是 E 原生末层 bank 的副本。

研究的独立集合出口只和同容量三族基线比较，不能径直换原26路。生产最小路线为 61.7 RealHS 原完整锚点的受保护 assist：先证明关闭分支逐位一致，保留冻结 Top92 或其他已固定强锚，让原 Top100 尾段与原坐标/新坐标真正单席竞争，保证不重复记三族证据、不将旧 RealCredit 二次打分。换几何则以冻结合规接口计算必要的来源证据并明确究竟在哪一阶段竞争；源三族须按生产真实单视图或每一真实视图重新同前向导出，不可从旧 ZIP 倒推特征。原样重放有效的 SAM33/Agree20/HS，变化提示重算，最终≤100及独立验包，候选不自动提交。单视图1000图三源导出可据旧速度估8–14min GPU，真实产品精度、多视图、尾段/SAM 变化未知，生产单独审批。在 B700 正式 AP 和视觉对照未兑现前，不为补满磁盘主动安排新导出。

[现有 V1 冻结合同](https://github.com/luqie0106/multimodal-object-detection/blob/32aa09b6cbaa8dee962dc278ba14be0260e3ca63/research/hybrid_qf/der_set/NATIVE_COMPETE.md) · [R25 来源与复核](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md)
