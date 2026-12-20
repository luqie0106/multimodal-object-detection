# 局部几何保护：只恢复原成熟主框，不加语义分

[候选保留总报告](MMD_candidate_retention_20261220.md) · [高排旧框首失](MMD_candidate_retention_highrank_20261220.md) · [语义与坐标解耦补遗](MMD_candidate_retention_semantic_geometry_20261220.md)

**结果：** 只保护主框坐标，P13E2／P2E2 总体 mAP50–95 相对原追加为 **−0.0253／+0.0282 pp**。两池结果反向；在 IoU .75 赢回了 3／0 个旧真值，也没有丢掉普通追加在这一档新增的 4／1 个。这是一次冻结的 H600 S0 诊断，不是生产成绩。

## 查重结论：同类动作已有，问题仍不同

- [P0 固定席位撤 L/B 几何票](https://github.com/luqie0106/multimodal-object-detection/blob/07e9f6e/research/wbf_stage2_p0/RESULT.md)不重新跑 NMS；[P1 撤 Y / FamilyMedoid](https://github.com/luqie0106/multimodal-object-detection/blob/211a194/research/clean1400_homology/WBF_P1_RESULT.md)属于全族撤或选成员，不是恢复已存在的成熟合成主框。
- [R44 TransferGeometry/FamilyMedoid](MMD_R44_open_fusion.md)有固定分数、局部同类锚，但选择的是由质量头/中心性决定的候选坐标；[后续 P2 MEDOID](https://github.com/luqie0106/multimodal-object-detection/blob/3ed4003/research/production_opportunity_pinned/swin_add_realhs/P2_MEDOID_LB_PRODUCTION_PROPOSAL.md)在固定名单中，按见证从旧来源选成员，不测 NMS90 新争席。
- [最接近的 L FP32 分支](https://github.com/luqie0106/multimodal-object-detection/blob/b04bdf9/research/pool_lr_dose/L_FP32_NATIVE_BYPASS_PROPOSAL.md)确实用双侧唯一的完整成员、在 RealCredit 后/NMS90 前改坐标，但放入的是一个 L FULL 的原生框，且该报告的正式准入未成功；不是把新增流对应簇的坐标恢复为**原成熟 A 合成框**。不能把“再换一个成员”说成新。
- [CTX BYPASS](https://github.com/luqie0106/multimodal-object-detection/blob/1dca599/research/ecdet_context_expert/bypass_cpu/RESULTS.md)移除新流的坐标投票，也改候选进入、归一分母和信用上下文。[既有 #231 三轴 G](MMD_candidate_retention_20261220.md#h600-候选保留固定三个反事实动作不把上界当算法)及 E4 类末端原框恢复发生在完整后端已有主框/名单，不能回答本次的真实 S0 原 NMS90 与席位竞争。

## 唯一改动与推理边界

固定 H600 成熟 A 的 P13E2/P2E2，共用 600 图；普通 YOLO E40 单原图 Top300 原银行 50,490 行，沿已封 A+stock 单路×2 入流（T）。新臂保持 T 的源、总权、实际 WBF 成员、pre200、C4/Best、类别与候选序；原 RealCredit 对 T 几何产生的分数不重算，不另加任何“语义支持”分。对可唯一关联的条目，仅在 RealCredit 后、NMS90 前，以同一个原 A 曾入 Top100 的 WBF 主框坐标替换 T 对应坐标，保留 T 分数与预测行身份。之后走**原**同类 NMS90、置信度门和 Top100；NMS 保留者、同类贪心一对一与末席允许因为这一处几何差异改变。

可执行关联条件：跨臂完整旧成员 ID 多重集一致且唯一；每个新增成员只能按原 WBF 的严格同类 IoU>.75 规则命中一个原 A Top100 锚，且恰是该主框（候选锚包括 C4/Best）。重复来源身份不可分辨、多锚、零锚、旧组分裂/合并、新增独立簇都不保护，按 T 原样入池。这是冻结的同实例代理，不是真值身份。选择阶段绝不读标签或旧正确赢家。正式候选先封存，再用同一份 H600 真值和原 E05 评价 A/T/G。每池完整 600 帧，4,028 个 GT；两池共用这些样本。正式单次执行 499.7 秒墙钟、499.3 CPU 核秒，峰值 RSS 约 2.53 GiB。无 GPU、Test1000、SAM、Agree20、HS、打包或线上推论。

## 实测：唯一保护臂 G 对原追加 T（S0）

| 池 | 原成熟 A | 原追加 T | 仅保护 G | G−T | G−A | 配对 95% 区间（G−T） |
|---|---:|---:|---:|---:|---:|---:|
| P13E2 | 60.7078% | 60.6318% | 60.6066% | -0.0253 pp | -0.1013 pp | [-0.0987, +0.0170] pp |
| P2E2 | 60.6640% | 60.6996% | 60.7278% | +0.0282 pp | +0.0638 pp | [-0.0009, +0.0749] pp |

| 池 | 改坐标行 | NMS90 放回／替出 | Top100 进入／退席 | .75 原 A 旧 TP 赢回 | .75 T 正确、G 丢 | .75 T 真新增保留／丢失 | 其中有独占 stock 原生几何证据 保留／丢失 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P13E2 | 5,416 | 19／30 | 15／15 | 3 | 0 | 4／0 | 0／0 |
| P2E2 | 5,372 | 20／24 | 13／13 | 0 | 0 | 1／0 | 0／0 |

“原 A 赢回”指 A 命中、T 丢失、G 重新命中；T 真新增相对 A。独占原生几何只指 stock 有同类候选达线而已载入的所有旧源原生行都无达线几何（保守分母，含低于 WBF 门的旧行），不能证明哪个 stock 行因果地产生末席。NMS90 与 Top100 项是预测行的进出，不是 GT 数。区间是共享场景配对风险诊断，不是生产硬门。

### 哪些真值赢回，哪些新收益被挤掉？

- **确实赢回了一部分旧框，但没有形成一致的总体提升。** IoU .75，P13E2 赢回原追加丢掉的 11 个旧真值中的 3 个，P2E2 的 5 个未赢回；两池分别保住普通追加相对 A 新获的 4／1 个，且在这一档未引入新失。两池都没有赢到 A 和 T 同时未命中的真值。这与几何保护本身不制造原生视觉证据一致。
- **不能把 .75 的无损外推到所有定位精度。** .80 至 .95 上，P13E2 赢回旧真值 22 次、也丢掉 T 新获的 27 次；P2E2 为 18／17 次。十档中，没有 A 和 T 都命中的真值被 G 丢掉；G 对 T 的真值损失全部来自原追加的新获命中。跨档计数可以重复同一个目标。严格以“stock 原生有达线几何、所有已载入旧源都没有”确认的 T 新获只在 .85 各 1 个，均保留。这不是对其它新增命中来源的因果判断。
- **几何与争席仍相连。** 原分数不动，P13E2/P2E2 仍有 19／20 行因 NMS90 放回、30／24 行被替出；最终 Top100 各有 15／13 行进、各 15／13 行出。候选行不等于 TP，且此前暂存较好的框、后来对旧框的排序／抑制变化不能只看末席倒推成几何损失。P13E2 的 AP75 上升 0.0482 pp，但 AP95 下降 0.2734 pp，也解释了为什么只盯 .75 会误判这一臂。

**匿名高排例。** 先前追踪的 P13E2 原第 12 名车辆，在 A 命中，普通追加 T 在 .75 丢失，保护 G 用同一个第 12 席恢复。27 个原成员和新增的 1 个成员、该行分数、该图 NMS90 保留集合均不变；恢复来自保留框本身跨回 .75，不是新候选抢到了席位。此前另两条代表性的高排失配（纯 WBF 几何首失、最终 Top100 挤出）在 .75 没有恢复。

这次只测了“不加分、保护原主框”的几何变量，没有测任何新语义信用，不能作为它正向或负向的证据。保留该诊断，不把它迁移到生产或声称打通完整后端。另一次独立线上流程中，普通 E40×2 加到 #250 的 #252 由用户回报 **61.8%**，低于 #250 的 **61.9%**；没有代提交或平台独立验分，亲本和完整后端也与本表不同，不能用两个结果相互归因。

真实终态 SHA-256：`6586855b6dcd03e9e9be4c6a1a21d32ff502678516d0fdbf8bba5c9906e71f7a`。独立校验两池各 600 图 A/T 与事先封存原输出逐位相等，确认无标签阶段的候选及谱系 seal；又从三套独立原 AP/GT 胜者数组重算总体、区间与配对增失。只发行聚合证据，不复制原图、标注、候选或生产齐套。

[双池实测汇总](evidence/candidate-retention-20261220/local-geometry/by-pool.csv) · [十档增失](evidence/candidate-retention-20261220/local-geometry/by-iou.csv) · [独立核验](evidence/candidate-retention-20261220/local-geometry/verified-final.json) · [证据 SHA](evidence/candidate-retention-20261220/local-geometry/manifest.json)。
