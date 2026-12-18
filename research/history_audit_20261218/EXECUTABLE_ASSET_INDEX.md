# MMD 历史资产与补评索引

截至 12 月 18 日 23:18 北京。按竞赛复用价值排列。表中“已验证”只对应具体配方和评价口径，不自动视为线上收益。BJT GPU FIFO：#166 B E20 → #167 LB Medoid → #168 L E24 → #169 R16 → #170 C4；没有重新排序。

| 优先 | 资产 / 固定动作 | 状态与已有证据 | 剩余成本、依赖或止步条件 |
| --- | --- | --- | --- |
| 1 | R16 S11，61.8 LB 独立包 #169 | Clean1400 / Mixed25 实测 +0.12166 / +0.54644 pp；已入队未启动 | 仅 SAM GPU9、CPU14、墙20；复用三原生缓存，不重跑 WBF；与 Medoid 组合暂缓 |
| 1 | P2 Medoid，61.8 LB #167 | P13E2 固定席位 +0.2039 pp；已入队；P2E2 独立补评未测 | 包仅缺失 SAM，GPU10/CPU24/墙32；P2E2 CPU9，不作为出包准入 |
| 2 | OWL×VP12 V0 冻结四臂 | 两套原生银行封存，评分待运行 | CPU17；安全内存预约及共享锁；无额外 GPU |
| 2 | R18 Cascade E26 / C2-A E10，固定 P13E2 追加 | 旧 Cascade W2 −0.46903；C2-A 旧换槽 −0.48454 / 追加 +0.00537；现代固定臂未测，600 图候选可用 | 两臂合计 CPU6/墙9/主存5 GiB；从缓存补评，不使用 E27/E11 断点继续训练 |
| 2 | R16 Terra，固定种子均值 | 旧 +0.1092 pp，区间跨零；不是 S11 或 P2；源码已部署，未评分 | Clean1400/Mixed25 原 REF 复现后固定两池；CPU10/墙12/主存3 GiB |
| 2 | R47 同父体 actual/off8 | 旧同源正向很小；现代 Clean1400-25 未测，两份真缓存已核 | CPU8，固定同槽，不推理；有等价终态则不重复 |
| 2 | R28 XBest93 | 同轨 E93 原生 600 图缓存通过 SHA；现代 P13E2 固定替换 XFinal×4 未测；E93 有 H600 选轮偏差 | CPU8/主存5 GiB，零 GPU；原 NMS70 一次，REF 逐图验 |
| 2 | R19-LF 原协议 A→B | 旧 G0 已测、原头未落盘、G1 未测；原训练切分与历史双池资产已核 | A CPU3/墙5/主存4；B CPU18/墙25/主存5；总盘≤256 MiB、零 GPU/swap。封存分数/掩码；双池身份验后做 L5/NATIVE/PERM/INS，不用旧门卡 AP |
| 2 | C4 Train1400 E25/E50 #170 | 真实权重在，现代完整同口径原生银行未见；原轨 E100 有缓存 | 仅 GPU5，先固定16图 E100见证，早端点各600图一次；固定融合 CPU16，不重导 E100 全库 |
| 3 | R31 无头 Cross | 旧 V12 代理 +0.364641 pp；现代同位、同信用口径全链未测；末端固定席位/换头不等价 | 建议冻结同母体仅去信用、重过原排序；H600 已批 CPU12/墙15/主存3 GiB/零GPU与swap；未启动 |
| 3 | 主仓 R19 P3 纯 IR／同数 RGB | 队友聚合报告和原端点标识已找到，TX 未找到候选或权重原件；部分近邻机制实测，不是等价对照 | 先找原件，不用 R6/R7 替代，不重训。三尺度配对仍未做等价复验 |
| 4 | R4-B；R4-C／D | B +0.0764 pp 被旧 +0.50 门淘汰，不是负值；C −0.0901 pp；D/Fold1 未测 | 候选与封存头存在，实际证据弱，不优先迁移 |
| 4 | R11 IR-only | 实现和计划存在；未找到正式权重、候选或终态，不与 RGB+IR/Real–Zero 合并 | 若日后继续需另批约 GPU 1–1.54 小时；现不训练 |
| 4 | R26-B / Kiro R18 E1 | R26-B 内部对照 STOP，H600 只有 Identity；E1 未执行，Oracle 不作 AP | 只保留机会；E1 旧估算约 GPU1.1h，不授权；不绕门伪作原实验 |
| 4 | R42 C3 家族预算 | 两个历史池共 8 个新 AP + 4 个基线复验；留出 A/B/C +0.0653/−0.1166/−0.0377 pp；含 Full 池训练重叠 | 已验证，不复跑；W-LT 和 FamilyCap 不当作等价结论 |
| 4 | R45 未出包的 13 个固定预案 | P6/8/9/10/14/15/17/18/19/20/21/25/26 已有 H600、未见同配方线上；13 个相对旧基线正向，但对所选 R45 对照仅 P18 +0.006107 pp | 与其余 17 已交配方无可证等价；P18 仍缺 L1024+B3 同配方 Test 资产，用户确认封存，不补包 |
| 封存 | R20 半量坐标 / P1 已完成九格 / DEIM 中间端点 | R20 Clean/Mixed −0.6682/−2.4270；九格已完成；DEIM E25/E50 在 P13E2 固定替换/追加均负 | 不再重跑。RF E25/E50 是工程身份失败，未算作科研负 AP |

## 固定上游证据
- [R1–R16](https://github.com/luqie0106/multimodal-object-detection/blob/2717332268ac6be7261f67d960926df97a2ab15b/research/history_audit_20261218/R01_R16.md)；
  [R17–R31](https://github.com/luqie0106/multimodal-object-detection/blob/b53a4a5145f98de65fd7921d1e47bec68d417f4e/research/history_audit_20261218/r17_r31/REPORT.md)；
  [R32–R47](https://github.com/luqie0106/multimodal-object-detection/blob/4092ff0754ec2a64041ac3134ec217e62e96b653/research/historical_rollup_r32_r47/README.md)。
- [Terra 入口与 R4/R11/R31](https://github.com/luqie0106/multimodal-object-detection/blob/02db02d10cadfa34594f87b24865d2454a767dc8/research/history_audit_20261218/terra_mean/README.md)；
  [R42 原报告](https://github.com/luqie0106/multimodal-object-detection/blob/fdb473301198d9e205d472fee64a493befe9e2ab/docs/MMD_R42_C3_family_budget.md)；
  [DEIM 固定评分](https://github.com/luqie0106/multimodal-object-detection/blob/57e96e93bc94c8fc735817d10ea66cd8b5b6389d/research/r15_maturity_e25_e50/deim_recovery/P13_MATCHED_RESULT.md)。

- [C4 #170、R47 固定入口及 R45 十三项逐条证据](https://github.com/luqie0106/multimodal-object-detection/tree/5d01f1faf62e52bf431a3faf8aa86fbdde341cd6/research/history_followup_c4_r47)。
