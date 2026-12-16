# 历史正收益与一次性生产机会审计｜2026-12-16

**如果只批一次，优先考虑 IRX Real-1400 + HSE。** 用已经留存的 ECDet Full50，在 61.7% 主线原有 SAM 备用框之外增加第二个真实几何来源。不训练、不重算 SAM，GPU 0。代价是原 H600 代理池上 AP50 下降、Top100 竞争加剧；机会不等于可靠涨分。若不能接受这个风险，就保留现状。**备选是两个 IRX Real 单槽合并**，需要 SAM 前向，实际净增益证据更弱。两案互斥，不叠加，不根据一次榜分自动切到另一案。

本次仅审计与设计。依据 [主仓快照](https://github.com/luqie0106/multimodal-object-detection/tree/f6289452a72cd1396afdca45afb356f7be72dc63/docs) 及下列固定研究分支、负责人回报，核查的是已归档的报告、源码、摘要和交付身份。未读取 H600 或 Test1000 逐行预测、图片或标签；未重算 AP、拟合、访问训练机、生产或提交。报告中的差值为**百分点 pp**，榜分为平台显示百分数。历史“已交付”和“有线上分”分别核对；“未见”只表示现有回执和负责人回报未见该精确组合，非平台全量提交盘查。原科研裁决一律不变。

## 1. 从哪里还可能得到实际收益

### A. 首选例外：单包 IRX1400 Real + SAM33 + Agree20 + HSE

**应比较 HSE 与已经在用的 HS，而非无备用框的 REF。** [HG1 报告](../../docs/evidence/kiro-round10-hg1-20261213/README.md)的两套无 Full 代理池共享 H600；从[原表](../../docs/evidence/kiro-round10-hg1-20261213/report.json)直接相减，未对样本重评分：

|HSE − HS|mAP12|AP50|AP75|AP90|AP95|场景折正向|多挤出的主框|正式 TP 净差 .50/.75/.90/.95|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|P2E2|+.06476|−.06358|+.09312|+.17859|+.29793|4/5|3,592|−3/+27/+123/+104|
|P13E2|+.04939|−.10788|+.12411|+.19995|+.12492|4/5|3,590|−5/+28/+120/+104|

原 HSE 对 REF 为 +.2010 / +.1714，95% 区间 [.0565,.3056] / [.0209,.2872]，**不是 HSE 对 HS 的区间**。P13 AP50 对 REF −.14224，跌破 −.10 门，因此仍为 close。相对 HS 两池均在第 4 折下降。P13 的 7,487 对 3,897 是挤出主框数，不是丢失 TP 数。严格阈值净命中增加伴随 .50 净损，若线上主要是小目标漏检而非严格定位，可能得不偿失。

[旧包](../../docs/evidence/kiro-round10-hg1-20261213/production/README.md)以 61.2 为起点，HE 61.3、HS 61.6。历史交付明确分两包，**没有 HSE**。旧池上 HE 的 H600 mAP 甚至稍高于 HS，但线上反低 .3；本次不把 .04939 外推为榜分。 [K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) 的 P13E2 单源 SET-F +.1465、SAM +.1578 是不同口径的独立干预，不能相加。HSE 的额外价值在于**已有双源实测对单源的直接差**，并且不用改写主框坐标。新锚中 ECDetFull 已被 IRX 替换，恢复 ECDetFull **仅用作备选** 是新迁移假设，不等同已在 H600 验证本次组合。

**供审批的固定实现**

1. 只用 [Train1400 Real 回执](../../docs/evidence/r12-irx-20261213/production/complete.json)：原始 S0 哈希前缀 `b78ef0b7`、对应同提示 SAM 2.1 几何缓存 `a82f46e5`、未做 HS 的 Agree20 旧包 `21de318e`。先在内存逐图复现原 HS 的 1,000 份 TXT、5,426 个 HS 席、最终 100,000 行与线上包 `4c40c712`；不在截断过的 HS 包上继续追加。现存性与哈希须授权后再实机核对。
2. [旧 HE 的 ECDet Full50](../../docs/evidence/kiro-round10-hg1-20261213/production/member.json)：优先复用 `ecdet-member.json.gz` SHA `e5dd5f77…` 99,985 行；仅若派生缓存缺失，可从同一 `e7e366ae…` 原生 299,944 行经[原映射](../../docs/evidence/kiro-round10-hg1-20261213/production/member.py)在 CPU 重建（≥.001、同类 NMS70、Top100），必须命中旧 SHA。不得用 IRX 本身、旧 HE 成品或其他模型冒替。
3. 直接使用 [HG1 的 HSE 原实现](https://github.com/LouisLu010/multimodal-object-detection/blob/cda16af1a8ad5303604d8e600bb62c87a5d12373/research/kiro/hedge/hedge.py#L338-L383)（与 IRX HS 同源码哈希 `775c6419`），不原样运行旧双包包装脚本。SAM 取同提示非空掩码外接框；ECDet 取同图同类最大 IoU 行，仅服务最高分选中者一次，不补第二候选。按原实现归属后再按 0.50 ≤ IoU < 0.995 过滤；备用分均为父分 × .03。主框在前，然后 SAM、ECDet，稳定降序，统一截每图 100，不再 NMS。不得添置换、随机、挪位或调系数。幸存主框行不改，**允许**入选身份改变。
4. 单独新目录、只产一个 results.zip。报告每来源入席、挤出原主框及 HS 席、CRC、SHA、图像身份、合法类别与坐标；不估测测试集 TP。若规则不允许多假设，或原件、身份、精确重放及预算任一不满足则停止，绝不替换来源或补 GPU。平台接收过 HE/HS 不等于主办方正式确认所有多假设均合规。

**含余量的申请预算**：GPU 0、CPU 2 核分、墙钟 4 分、主存 2 GiB、显存 0、增盘 .30 GiB，单核单线程、无 swap、nice 19、idle IO，工程约 30–60 分。依据[原两包](../../docs/evidence/kiro-round10-hg1-20261213/production/production.json)合计 18.82 核秒 / 19.52 秒墙钟，最高进程 RSS 约 .71 GiB；新预算覆盖基线复现、只读验包及可能重建派生缓存，非已运行结果。

### B. 备选例外：两份 Real 合成一个 ×2 槽

沿用 [b3ddd80 提案](https://github.com/luqie0106/multimodal-object-detection/blob/b3ddd801788f38001404415075f8b9859369b11b/research/practical_ap/README.md)和[原配对](https://github.com/luqie0106/multimodal-object-detection/blob/b3ddd801788f38001404415075f8b9859369b11b/research/practical_ap/SEED_PROTOCOL.md)：左 Train1400 Real（35k EMA `1eb8c454`，候选 `a69a0fd2`），右 [Train2000 Real](../../docs/evidence/irx-full50-20261214/production/complete.json)（50k EMA `12a8108c`，候选 `40d5f65f`）。图像身份 `247dc78b`，RealCredit `de8913d3`。同图同类 NMS70 未截断行，IoU≥.75，按 IoU 降序、原左右行序破同分，一对一贪心；坐标原分加权，分数取均值，未配单侧保留坐标、半分，原序，.001/NMS70。一条流占 ×2，池总重 46.5。不多算支持票，不合并成品 ZIP。先复现原 61.7，再重走原聚簇、信用、去重、席位、SAM33、Agree20、HS .03；只复用完全相同的 SAM 提示。无 HSE、Zero 或额外重排。

两份 Real+HS **分别**显示 61.7%，组合未见回执；训练集嵌套、同架构、同槽占比小，绝非已知互补。[S-PAIR](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/S_PAIR_RESULT.md) 的 H₁ 双轨单流较强单端 +.261 pp，但三族池 −.1513 [−1.0536,+.3380]，2/5 折正；提示重复覆盖与平均损伤风险，不足以否定不同训练规模的 IRX。没有对新组合的合法独立 AP 估计，不可用已参与训练的 H600 做选择。

**申请预算**：不重跑检测器，仅精确缺失提示的 SAM 2.1 GPU ≤10 分；CPU ≤24 核分、墙钟 ≤32 分、主存 8 / reserved 4.6 / 增盘 1.5 GiB，工程 1–2 小时。旧单臂融合 144–146 秒、峰值 5.13 GiB；[90,225 个新提示](../../docs/evidence/irx-full50-20261214/production/README.md)耗时 393.5 秒、reserved 3,742 MiB。遵照既有[成本预案](https://github.com/luqie0106/multimodal-object-detection/blob/b6c98b058103a0168a97daa9a05a1e5ad7362500/research/rf_night/README.md)，串行、锁 GPU，若缓存或预算不符即停。

**两案共同红线**：这不是执行授权。即使后续另批，也须在 RF 释放后独立记账，不挪用 RF 的额度，保留旧 ZIP 与全部资产，确认平台是否按最高分或最新提交计榜、是否可回退；本地留包不能保证线上名次可回退。未明确风险前不建议以当前有效榜位下注。单包、负责人手交，不从榜分反推下一剂量，不以平分/排名变化推断小数位。

## 2. 五种证据不能互相替代

### ① 开发集有正式 AP，后续衰减或没能进入强池

|机制|从开发到实际用途|线上处置|
|---|---|---|
|[R22-R](https://github.com/luqie0106/multimodal-object-detection/blob/195952e3f61ed0cb494eeaebefe303fbd0b9c0cb/research/r22_kiro/evidence/verdict.json) 排序|B700 +.6563 → [H1](https://github.com/luqie0106/multimodal-object-detection/blob/adaae589bba3fa5e8340bdb7a2a5351f8530cd38/research/r22_kiro/h1/RESULT.md) +.7008 → [H2](https://github.com/luqie0106/multimodal-object-detection/blob/a9bd8edddbdc98404752aa3ff804fdfcc8e4ba6b/research/r22_kiro/h2/RESULT.md) +.2183。H2−H1 同场景配对 −.4825 [−.9959,−.0894]；[S3](https://github.com/luqie0106/multimodal-object-detection/blob/22984cdaca21fd5d344c51b5ef2346faaae4cfcd/research/r26_b/S3_RESULT.md) 未能拆开训练量、候选组成与成熟度。|H1/H2 本身不是生产池。H3 用压缩到生产接口的方案，见下。|
|[R25-A B1](https://github.com/luqie0106/multimodal-object-detection/blob/e957c808aa699e14d630b5aa1d9d888069060e9e/research/r25_a/B1_RESULT.md)|B700 比 W0 +1.0108，比 R22-R +.3545；[B1-T](https://github.com/luqie0106/multimodal-object-detection/blob/fcb74a77930b04f991522c6c1bc07583f2d3de21/research/r25_a/transfer/RESULT.md) 约简接口、强池固定席位 −.0221，97.5% [−.4106,+.7948]；不可把差额全归为强池稀释。|[一个真实包](https://github.com/luqie0106/multimodal-object-detection/blob/6c8dc35c8cce9fc2d7f9d3c062ee8f0e36a81211/research/r25_a/transfer/production/RECOVERY.md) `8f98425a`，12/16 09:52 北京时间负责人另报 **61.4**，归档恢复记录本身不含分。已低于 61.7；[S4](https://github.com/luqie0106/multimodal-object-detection/blob/4a7e6d9a5ef339da4d9d694f8a5cdadca4df108c/research/r26_b/R26B_CLOSEOUT.md) 不支持直接删旧信用。|
|[S-PAIR](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/S_PAIR_RESULT.md)|单流正、三族池负，见方案 B。不同于新 RF 完整独立训练，亦不是 IRX 两权重的直接检验。|未见此折模型组合上线；不重启。|

### ② H600 点值正，但原门未过

- **HSE**：上文 A。保留 AP50 失败和同折共同下降。另一个看似可用的 HS_ALT 对 HS 仅约 +.011 / +.020；它是[明确排除上线的机制对照](https://github.com/LouisLu010/multimodal-object-detection/blob/cda16af1a8ad5303604d8e600bb62c87a5d12373/research/kiro/hedge/hedge.py#L247-L265)。N2 的 tile_orig 上线是改主框，不能当作 HS_ALT 已实测，更不能据此取消原限制。
- **H2** 95% [−.0259,+.6116]，未过区间。单独切回三族池的参考仅 58.0949%，与 25 流 RealCredit 不是同一底座。[H3](https://github.com/luqie0106/multimodal-object-detection/blob/2beed001400ae1dc727f8642da54aa8626f23aef/research/r22_kiro/h3_screen/RESULT.md) 平行信用 +.0442 [−.1853,+.3869]，IRX 压力 +.0726，均没有可确认的强增量；[例外上线 61.5](https://github.com/luqie0106/multimodal-object-detection/blob/03cba73165f0c6f7e5e15aac6276bfc6b88682e3/research/r22_kiro/h3_realhs/evidence/online.json)，不重复。纯替换 −.3075 / −.1995，未见上线，不补做。
- **IRX 原机制**：同槽 +.0144 / +.1039，但 [G1、G3 未过](../../docs/evidence/r12-irx-20261213/README.md)。生产端已经兑现了含 HS 的 +.1 显示分；Real、Zero 同分，不能归因给 IR 内容。[更早主项目 R22](../../docs/MMD_R22_hires_probe.md) 的 1024 训→1280 推加流 +.046 / +.104 均跨零，单模下降，固定替换 −.613；未见对应加流线上证据，不同于后来专训 1280 的 V26。

### ③ 场景异质性只作风险标记

- H1 的共享 A / 共享 B / 新场景分别 +.106 / +.651 / +1.297；H2 新场景 +.576。B1-T 分别 −.303 / +.279 / +.796，整体却为负。各层类构成不同，AP 非线性；不能根据这些层选路由，也不能按图数加权估计线上。
- [M1](../../docs/evidence/kiro-round13-m1-20261213/README.md) 的 MG 与 MG_HS 原门已过，后者 +.1115 / +.1059，两池 4/5 正但区间跨零；仅 63 张共享场景图发生改动，新 145 图没有动作。[线上](../../docs/evidence/kiro-round13-m1-20261213/production/online.json) 61.0 / 61.5，分别低于 61.2 / 61.6；不重试。
- [RGB60、R45 Final 备用](../../docs/evidence/kiro-round10-hg1-20261213/followup/report.md) 对无备用 REF 五折均正，不能忽略 HS。RGB60 对 HS −.0119 / −.0270；R45 Final +.0040 / −.0222，且独有机会集中。[R45 Final 备用已交 61.2](../../docs/evidence/kiro-round10-hg1-20261213/r45final-production/online.json)。RGB60 的普通追加已交，独立备用未见交付，不替换 HS。

### ④ 分别成功、尚未证明可叠加

[IRX-1400](../../docs/evidence/r12-irx-20261213/production/online.json) Real/Zero 均 61.2，带 HS 均 61.7；[Full50](../../docs/evidence/irx-full50-20261214/production/online.json) Real/Zero 带 HS 均 61.7，Zero 无 HS 为 61.2，**Full Real 无 HS 回执为 null**，不能由含混简称补记。两代 Real 同槽见 B。相同权重 Real+Zero 只是输入消融，不是两次训练证据；不增加一对组合。旧 [R44](../../docs/MMD_R44_production.md) 的 32 维 TransferExpanded 与 35 维 ExpandedContext 已经多基底交付，其头与组合绑定，不能把旧线上同分视为可直接拼头。

### ⑤ 只有 Oracle、代理指标或条件机会

[受限目标择框](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa966380712e3008c8bb0040f05fe223b6b/research/geo_expert_oracle/README.md) +8.97 / +9.06、[八动作标签路径](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/README.md) +2.164 都借助真值。[DAI](https://github.com/luqie0106/multimodal-object-detection/blob/c9cc6baed4c25644a07bbfdfe028d4ac885e5d84/research/r26_a_dai/RESULT.md) 的存在性预测、[C-3R](../../docs/evidence/c3r-20261214/README.md) 的质量判别亦不是全池正式 AP 证据；不提生产。K1 的移除损失也不是新增同类模型的预期收益。

## 3. 追溯去重：为什么不报第三个

历史各轮基准不同。下表保留真实线上验证与仅打包的区别，不将旧科研点数或不同基准相减冒充新包收益。

|时期与依据|已知实测与处置|
|---|---|
|11 月初代至 V10：[R4A](../../docs/MMD_R4A_result_review_codex.md)、[RT](../../docs/MMD_R9C_RT_weight_boundary.md)、[R14](../../docs/MMD_R14_experiment_ledger_codex.md)|R4A-B 在 E81 仅 +.0764，区间跨零；RT w8 比 w4 +.0996，但 AP75 −.785；均未见其精确实验臂有效榜分。RF、RT、DEIM 后续已经迭代，不能把旧池加流收益当新资产。|
|V10–V17：[旧 R29](../../docs/MMD_R29_production_delivery.md)、[R31/32](../../docs/MMD_R31_R32_final_report.md)|科研未过的 V12/V13 对 V10 的 H600 +.089/+.111，实际 57.7/57.6 对 57.5；V15/V14/V17/V16 58.3/58.4/58.7/59.1。说明一次例外可能有效，已验证过的老方案不重跑。|
|V20–R45：[V20/26 与 C3](../../docs/MMD_current_status.md)、[R44](../../docs/MMD_R44_production.md)、[R45](../../docs/MMD_R45_production_delivery.md)|59.6→59.7；V30/32 各 59.9；V36 60.1。R45 17 款全已提交，H600 最高 P1 线上 60.3，P2/P3/P4/P13/P23 显示 60.4。非每个已打包的 V24–39 都核实到榜分；未拿未报分包装作失败。|
|[ECDet 七包](../../docs/MMD_ECDet_X_production_20261210.md)、[长训](https://github.com/luqie0106/multimodal-object-detection/blob/25c9aa7e3286214e1f969465ea0ab9e6efe4554c/research/ema1212/online-scores.json)、[三 Full](../../docs/MMD_Full_production_20261213.md)|ECDet 七包 H600 +.11 至 +.18 均跨零，确认 P13+ECDet2 60.5；不补填其他六包分。EC150 / C4120 单槽 60.2 / 60.3。P13-add3 60.5、P13-swap3 60.6，P2-add3 轻/中/重 60.5/60.6/60.4，P2-swap3 60.5；P13 三个单槽回退均 60.6。不能从同分倒推多槽组合。|
|[SAM 与历史复用](../../docs/MMD_history_asset_reuse_20261213.md)、[N2](../../docs/MMD_Kiro_round9b_test1000_production_20261213.md)|P13-swap3 上 SAM25/33/50/66 各 60.9/61.0/61.0/60.8；Agree20 两个旧代理 −.0703/−.0012，线上却从 61.0 至 61.2。RGB60/RPSB60/KD3/Ord3 追加各 60.7，再 SAM33+Agree20 为 61.1/61.2/61.1/61.1，RPSB SAM50 61.1。N2 full_prompt/full_flip 61.2，tile_orig/tile_prompt/all 61.0。没有证据优先于 IRX 主线；不叠加新包。|
|[SW1](../../docs/evidence/kiro-round11-sw1-20261213/production/online.json)、[KD10](../../docs/evidence/kd-e10-production-20261213/online.json)、[Depth B](../../docs/evidence/mmd-training-gh-20261213/h-b-production/online.json)、[SAM3](../../docs/evidence/kiro-round14-s3-20261214/README.md)|前三者各为 61.1/61.6（无/有 HS）；[HS3](../../docs/evidence/kiro-round14-s3-20261214/production/online.json) 61.6，换 SAM3 在双池相对 HS 仅 +.0167/+.0068，AP90、95 均降；HSD 双 SAM 相对 HS −.0482/−.0497，未见其上线，不补做。|
|[R20](https://github.com/luqie0106/multimodal-object-detection/blob/732a36961794595ace56872eedd7aa834d79a267/research/r20_lgf/RESULT.md)至 [R24-A](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md)｜仅开发读数|W1 +.1215、5/5 正但校正区间跨零；[R21](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e18727b226daa7feab091a5cdd791ce46e/research/r21_fusion_design/RESULT.md) 主臂 −.0408；[X0](https://github.com/luqie0106/multimodal-object-detection/blob/a6d9bb467ba2eb3fc93da286848188f0341877e4/research/r23_a/RESULT.md) R1 比 W1 +.09948，R2 +.337 不胜置换；[稳健排序](https://github.com/luqie0106/multimodal-object-detection/blob/f13d54b3b5fa623f018ea51d4c67899046e923f3/research/r23_b/RESULT.md) +.381 不及 R22。F-native 原生 1/4 步 +.4345，4/5 正，97.5% [−.0136,+.6666]；是值得保留的开发线索，但仅三族域的对照臂，不能替 Q 主臂晋级。未见这些配方的生产实测。|
|[MH](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md) 到 [V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md)|SET-F 对无备用 +.066，镜像仍 +.043，不等价于超过 HS；[CF-MRC](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/RESULT.md) 主种子不及 RGB；[R27](https://github.com/luqie0106/multimodal-object-detection/blob/361af30e55611be964279baa1d5a7881f27e5f33/research/r27/RESULT.md) −.00494，[R28](https://github.com/luqie0106/multimodal-object-detection/blob/d82d0910625e3daf1c96977a1fdd15ded016733e/research/r28/RESULT.md) +.00874 不胜 ADD；V-STRIP +.03292 [−.02170,+.06964] 仅 2/5 正。未见对应上线，不因低成本改判。|

**结论边界**：保留的是一次性、全局固定、可核对资产的机会，不是“强池把所有效果冲淡，所以多试就能赢”。历史上有 V12、Agree20 这样的例外，也有 H3、B1-T、MG 这样的相反例子。若不能保护榜位或确认赛规，维持现有 61.7 比消耗提交次数更合理。
