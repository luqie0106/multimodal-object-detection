# 61.7% 主池的全局静态 WBF 权重：独立审计

2026-12-16｜Astra 独立初审，未读 Kiro 同题意见。依据 [main@f628945](https://github.com/luqie0106/multimodal-object-detection/tree/f6289452a72cd1396afdca45afb356f7be72dc63)。仅查源码、清单、已有报告和汇总回执。无数据试算、评分、推理或队列变更；未读测试图像或预测行，不用榜分定权。

**裁决：路径依赖成立，局部最优未证；原池联合优化 BLOCKED，当前不建议申请计算。** 路径依赖指历史数值继承，不是梯度条件。没有在当前目标上实际比较邻域，甚至不知原点是否为局部极大。最大障碍不是优化器，而是找不到对这组固定生产亲本合法、共同未见、可作选择和独立确认的带标注场景。

## 1. 穿透别名核对到具体流

唯一锚点为 **Train1400** IRX Real 35k EMA，P13-swap3-IRX-real-SAM33-Agree20-HS，ZIP SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。[原生产回执](../../docs/evidence/r12-irx-20261213/production/complete.json) 第 86–140 行、[冻结替换合同](../../docs/evidence/r12-irx-20261213/production/frozen-plan.json)、[包身份](../../docs/evidence/r12-irx-20261213/production/online.json)、[P13+ECDet2 注册表](../../docs/evidence/ecdet_production_20261210/registry.full.json)、[历史有序源表](../../research/r38_round8/production_sources.json)相互衔接。同显示分的 Full50、Zero、HSE 都不是这个包。

按零基槽号。前 12 项乘数统一为 `k=3.5/11=7/22`，不把小数四舍五入后输入。

|槽|身份（顺序不可换）|权重|依据及局限|
|---|---|---:|---|
|0,2,5|A 三模态 YOLO11s Best：1024、1152、1024_flip|各 0.5k|[R4B](../../docs/MMD_R4B_P0_implementation.md) 旧八路 A 减半/R1 加倍，随后扩至 [F1](../../docs/MMD_R4B_final_submission.md)。不是今日跨模态信息定价。|
|1,11|F3 B2Long Full RGB：1024、1280|各 1k|[R8](../../docs/MMD_R8_execution_plan.md) 同视图替换，不是两个模型。|
|3,4|B RGB YOLO11s Best：1152、1024_flip|各 1k|F1 残留原视图，未随新异构亲本重估。|
|6|F3 R0 Full RGB 1024|1k|同 R8。|
|7–10|R1 Full RGB：1280、1280_flip、1536、tiles_2x2|2k、1k、1k、0.5k|[R7 F2-replace](../../docs/MMD_R7_execution_plan.md) 同权替换；多个切片已归入一条流。|
|12,13|R = RT-DETR Full 1024；D = 旧 DEIM-L Native Final100|2、2|[R9C](../../docs/MMD_R9C_RT_weight_boundary.md) 仅 RT 上界探查；[V08](../../docs/MMD_R13_V08_execution.md) Y/R/D = 7/4/4，至 [V09](../../docs/MMD_R14_cross_review.md) 三组各减半。|
|14|F → RF Medium **Full50**|4|V09 RF Final100 ×4，后在 swap3 同权换代，不是 RF 原 e100 或 A700 第二种子。|
|15|W = RGB DEIMv2-L Best87 全图与四窗联合|4|[项目 R20/V10](../../docs/MMD_R20_cross_review.md) 在 2/4、Final/Best 间取舍；[R29/V12](../../docs/MMD_R29_production_delivery.md) 增强替换，截断前合并，仍一票。|
|16,17|Route2：R6 D-FINE-L 640 Best、R7 DEIMv2-L 1024 Final100，均 RGBIR|0.5、0.5|[R31](../../docs/MMD_R31_codex_research.md) Cross 新增总预算 1；[V16](../../docs/MMD_R31_R32_final_report.md) **两者均直接融合且作证**，并非仅作证。|
|18,19|旧 XFinal、R34 Full，均 DEIMv2-X RGB|4、4|V16 加 X；[V19–V21](../../docs/MMD_R34_final_delivery.md) 比单 Full4、并存 4+4、共享 2+2，V20 并存；共享预算不等于减少票数。|
|20,21|C3 DEIMv2-X 训练新轨迹、Round8 RGBIR 1280 Best79（Route2）|4、4|[R38](../../docs/MMD_R38_Round8_production_decision.md) 固定强亲本剂量；这里无 Round8 Final，不是 R45Best。|
|22|C4 DEIM-D-FINE-X → C4 Full120 RGB|4|[R43](../../docs/MMD_R43_C4_receipt_and_fusion.md) 固定追加；[R44 V38](../../research/r44_production/recipes.json) 继承 V28；swap3 同步换 WBF 和原生旁路。|
|23,24|LT-DETR ConvNeXt R45 Final、Best|4、4|[R45](../../docs/MMD_R45_production_delivery.md) V38 dual44 即 P13。两次快照同一轨迹，总 8，不是八份独立证据。|
|25|ECDet-X → ECDetFull → IRX Real Train1400 Final50|2|[ECDet](../../docs/MMD_ECDet_X_production_20261210.md) P13 追加；[swap3](../../docs/MMD_Full_production_20261213.md) 与 IRX 依次替换。最终无额外 ECDet 或独立 RGB60 槽。|

核算：V09 11.5 → V12 15.5 → V16 20.5 → V20 24.5 → V38 36.5 → P13 44.5 → P13+ECDet2 46.5，后续换源不换总量。分账示例：YOLO 3.5、RT 2、旧 D 2、RF 4、W 4、Route2 5、RGB-X（18/19/20）12、C4 4、LT 8、IRX 2；只是管理分组。F1 内的 YOLO 相对预算和 V09 的前 15 路比例仍在，V09 整块从全部降为 11.5/46.5 = 24.73%。仅 RGB-X 与 LT 两组已占 20/46.5，不能把质量份额当 AP 份额。

## 2. 做过联合比较，不等于做过今天这道题

限定“全局”为固定上述来源、全部正权、静态跨图跨类、跨老新族同时改变预算、从原生行重建到完整 HS。主仓演化链及可查专题中未发现满足这些条件的已执行实验，不能断言未归档工作不存在。

- 最强反例是项目 R14：同成员 Y/R/D/F 从 3/4/4/4 到 3.5/2/2/4，旧代理 mAP +0.267021 pp，95% 区间 [−0.262681,+0.898357]，AP95 −1.012851。**早期已有联合重分配**；并非仅扫 RF。[R14 39 配方场景嵌套](../../docs/MMD_R14_independent_research_claude.md)含事后扩展候选。项目 [R20](../../docs/MMD_R20_claude_research.md) 的 [84 组](../../r20_claude_research.py)含多个同步变权、删源及其他变化，并非 84 次独立权重实验。仅 Final 嵌套相对 V09 合并 +0.892，低于固定 B 的 +1.374；两者选择偏差不同。[项目 R22](../../docs/MMD_R22_claude_research.md) 按类选家族配置全样本 +0.436，场景折外 −0.160。均属历史证据，不能据此在 H600 继续选参。
- [R42](../../docs/MMD_R42_C3_family_budget.md) 只变旧 X/Full/C3，B−current 历史留出 −0.116603，训练重叠 +0.745632，方向相反。[R44](../../docs/MMD_R44_open_fusion.md) FamilyCap 固定原关联与分数，仅改几何（−0.017153）；[WBF conf 专项](../../docs/MMD_wbf_conf_phase1.md) 固定成员权重；[R45 联合](https://github.com/luqie0106/multimodal-object-detection/blob/07e47a56bacdbd7325d98e823ff4e8b1c478f2de/research/r45_joint/README.md) 主要是 LT 单/双端及新来源；[ECDet 36 组](../../docs/MMD_ECDet_X_fusion_20261210.md) 先在 15 个上下文加 ×2；P2 Full 三档 1:2:2、2:4:4、3:6:6 只改变追加块的整体剂量。没有重审全部早代比率。
- 独立 [LGF R20 W1](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/RESULT.md) 的 +0.12152 [−0.08550,+0.32661] 是三族、固定分与席位的逐边坐标控制。非 WBF 与 Hybrid 则换了解码器。均不裁决本题。

**不能用旧的单模 AP、相关性或留一值直接解出新权重。** [K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) 同架构跨规模误差相关 .7142、异架构同数据 .6324，存在成熟度等混淆；八槽无标签共识对 FULL 的秩相关仅 .04762。C4 的独有召回边际 +.1037，几何边际 −.0570；R7 完整移除代价 +1.5948，但几何 +.0050、融合分 +.0007。三者是不同干预，不可相减求信用净贡献。三族小池 → 25 流池的五种通道全序只迁移 1/5。旧权重有历史依据，但既不能证明今日最优，也不能据此给 R7 加票或删旧 D。逆协方差只在特定无偏、固定匹配与平方损失假设下有解释，不能替代十阈值正式 AP。

## 3. 决策变量在聚类之前

[WBF 实际重放](../../research/e0_round18/e0.py#L170-L193)：先按原阈值和流内处理，再以同类 `w_i s_i` 排序、与当前质心做 .75 贪心关联。固定一个含 n 行的簇，坐标为 Σ(w s b)/Σ(w s)，avg 分数为 Σ(w s)/n × min(26,n)/46.5（保留实现裁剪）。n 数的是行，不是独立模型。全体等比例放缩对该层理论上无辨识度，固定总量；改相对值会换入簇次序、成员、空间中心、支持、分数与前 200 名。截旧簇、旧 Top100、旧预测数组都不是重放。

[生产入口](https://github.com/luqie0106/multimodal-object-detection/blob/dc87f9b27e36f4efa2faca2d095a496156323ae4/research/irx_fixed_production/produce.py#L58-L99) → [P13](../../research/r45_production/produce.py#L61-L76) → [扩展池](../../research/r44_production/fusion.py#L9-L36)：C4Full NMS90 与 Best79 NMS70 原生行另入池，原始系数均为 4/46.5，同类同坐标按初分去重。**需事前区分两个问题**：只动 WBF 时旁路数值固定；按历史来源预算同步旁路时则两者都应按新预算缩放。代码 C4 硬编码 4、Best 取 case 字段，不能无意只联动一边。建议本题只测前者，旁路固定不等于旁路实际入席固定。

按新顺序重算 8 维上下文和 R6/R7 各 12 维有限消费证据，冻结 32 维 RealCredit（SHA de8913d3…，all-600 部署头）；重算 √(初分×clip(效用,.001,1)) → NMS90 → Top100。再按[原实现](https://github.com/luqie0106/multimodal-object-detection/blob/dc87f9b27e36f4efa2faca2d095a496156323ae4/research/irx_fixed_production/sam_agree.py#L47-L57)重建提示、SAM33、Agree20（按提示与掩码框 IoU 衰减，空掩码不罚），最后按[原 HS](../../docs/evidence/r12-irx-20261213/production/P13-swap3-IRX-real-HS.json) .03、[.50,.995) 及 100 席重做竞争。仅完全同身份同提示复用。历史[单槽变化](../../docs/evidence/r12-irx-20261213/production/geometry-cache-receipt.json)就有 51,630 个新提示；不是当前重配的成本预测，但已足以否定“有原生缓存，所以完整链必然零 GPU”。

## 4. 资产闸门及处置

- **生产原池：结构性缺口。** 即使所有候选都在，Train2000 已覆盖训练域。仅源表及换代回执可确证的 Full 就有 1/6/7/8/9/10/11 七条 YOLO（7.5k），12/14/19/22 四条（2+4+4+4），共 11 路、16.38636/46.5 ≈ 35.24%。这不是泄漏概率；**一个亲本训练见过对应样本就足以破坏全池共同未见**。只给融合器重分场景折无法改变亲本暴露。
- **H600 不是解法。** 禁止选参；K1 的 25 路 P13E2 是去 R34 的 42.5 代理，RF/C4/ECDet 端点、折头与后处理不同。部署头本身用 all-600，折头不是这份固定头。Test1000、榜分不用于搜索、定向或确认。
- **B700 只能作不同问题的开发域。** [三族受控接口](https://github.com/luqie0106/multimodal-object-detection/blob/67e6ee7e9d257b2183d804414cc1263b84d02a82/research/ap_preservation/PROTOCOL.md#L13-L21)为 A700 训练的 ECDet/RF/DEIMv2-X，2/4/4，318/290 场景不交。能做三族相对预算，但缺共同折外 26 流、真实两旁路与作证端点，且多轮反馈后不能冒充独立确认。缺流补零、复制检测器、借成熟端点或反推旧簇均不允许。

**只保留条件性反证，不报可执行实验。** 原题重启至少需要比赛允许、各生产端点与部署头均未见、与既往研究隔离的同域标注场景，已核实训练谱系及全体原始流/两旁路/见证身份，且可对改变的提示合法重跑 SAM。没有找到这种数据；完整同构折模型即使重训成功也属于代理迁移新问题，须另审。

若未来补齐，优先问“继承的**家族预算**与**内部集中度**是否共同失配”，而非 25 维无约束搜索。令 wᵢ=B₍g₎pᵢ|g，ΣB=46.5、每族 Σp=1，所有槽严格正。一个可反驳的低维候选：在上述固定十组上将 B 按单一指数向等族预算收缩并归一，另以单一指数将族内分配向等轨迹、轨迹内等端点/视图收缩；同一母体多视图不能增加轨迹总票，结构不独立的分组假设需在标签前固定。原点、仅族间、仅族内、联合构成正交问题，拒绝从对照倒选。场景开发与一次锁定确认完全分离，使用同一全链和统一 12 类 AP，配对场景区间及严格匹配损伤审查。改善只证明原点存在更好可行点，不证明全局最优；失败只否定该方向。**非冻结协议**：当前第零门不满足，无有效样本量、功效及可靠成本依据，不拟合、不定剂量、不报虚假预算或过门线。

**本轮建议新增预算：CPU 0 核分钟、GPU 0、长训与生产排队 0。** 若仅供机会成本参照，[以往一次同槽生产](https://github.com/luqie0106/multimodal-object-detection/blob/b3acecb5bf2ee7b3aeb6710903eaea9c37a1c6d1/research/irx_realpair_20261216/README.md)已用 724.487 核秒、GPU 持锁 293.322 秒、服务 737.949 秒，包含身份验收和特定缓存复用，不按臂数机械外推。本判断不改变任何 STOP、现有 61.7% 包或夜间安排。
