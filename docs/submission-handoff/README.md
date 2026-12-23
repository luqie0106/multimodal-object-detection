# MMD 提交报告交接包

这是队友撰写最终报告的**材料索引**，不是报告终稿，也不是新的平台提交。沿用原项目树与历史；本分支仅补归档索引、分支外的核验报告/匿名聚合，以及验包和固定 CPU 研究代码。原有 61.8% 阶段文稿不改，不作为当前最终结果。

## 1. 先引用哪一个结果

| 证据口径 | 结果 | 可引用证据 |
|---|---:|---|
| 线上 #250 Guided-C2 hard×2，完整生产 | **61.9%**（用户手动提交后的显示分，非平台独立查询） | [生产签收](../evidence/detector-round7-20261220/guided-production-receipts.tsv)、[整体归因](../MMD_candidate_retention_20261220.md)。原 #157 用户回报 61.8%；#250 的 ZIP SHA256 为 910342b2f89c8ca49691948aeb29b31a93bbb30032cde9df18384de6e2247e27。 |
| 封存 H600 #250 同配方 REF 完整后端，终点 TXT8 | **69.75245%** | [四臂完整后端](../evidence/dot-astra62-exact250-h600-20261221/README.md)，不是榜单；Full 检测器和生产信用头存在 H600 暴露。 |
| H600 #250 同配方 REF 的 S0（尚无 SAM/Agree20/HS） | **70.00569%** | [固定五臂终表](../evidence/final250-20261223/fixed-cpu/README.md)，T/C/C+T 分别 −0.10133/−0.15672/−0.20752 pp；两单项也低于同权真空槽。未触发条件臂；保留 #250。 |
| H600 夜训成熟 A/S0（P2E2／P13E2） | 各报告两池各自对照 | 研究 A 为 27 路，不等于真实 #250；用同池零行真空槽，不能跨母体或跨阶段加减。 |

#250 的方法链：29 路、总权 52.5，原 #157 LB 28 路 + Guided-C2 hard E2×2；V38 TransferExpanded，WBF .75/.001，Pre200，C4/Best 旁路，32 维 RealCredit，NMS90/Top100；接 SAM33 → Agree20 → HS → TXT8。[29 路/权重表](../evidence/final250-20261223/parent.csv)；[验证前候选选择审计](../MMD_final250_20261223.md)的“待执行”已由[终表](../evidence/final250-20261223/fixed-cpu/README.md)更新。Test1000 无公开 GT，不对逐图包或中间候选标注“正确率”。普通 M #252、P2 #254 的用户回报均显示 61.8%，不是改写 #250；[现存包身份和回执](package-receipts.tsv)。

## 2. 以前的研究，按报告用途找

| 要写的内容 | 已归档资料 |
|---|---|
| 早期进度与方法取舍 | [项目台账](../MMD_PROJECT_MEMORY.md)；[F1 旧提交历史](../MMD_R4B_final_submission.md)；[R31/32](../MMD_R31_R32_final_report.md)；[R38/39](../MMD_R38_R39_evaluation.md)；[R44 生产设计](../MMD_R44_production.md)、[R45 生产交付](../MMD_R45_production_delivery.md)、[Full](../MMD_Full_production_20261213.md)。 |
| 成熟融合第3–5轮 | [第3轮决策](../MMD_fusion_decision_round3_20261219.md) / [架构与定位传播，fc44c011](../MMD_fusion_architecture_20261219.md)；[第4轮迁移](../MMD_fusion_transfer_round4_20261219.md)；[第5轮 HS，26c55162](../MMD_HS_transfer_round5_20261220.md)，附各自匿名配对表。 |
| 第6–7轮训练与检测器，候选保留 | [第6轮，d68d95ab](../MMD_detector_training_round6_20261220.md)及[原封证据](../evidence/detector-round6-20261220/MMD-round6-sealed-evidence-20261220.md)；[第7轮总表，b6ecc7b5](../MMD_detector_round7_results_20261220.md)（Guided、DLA、OOF-HQA、P3、FCOS、YOLO）；[YOLO普通／P2 专项](../MMD_YOLO26m_P2_special_20261220.md)（同槽/追加/联合），其所引逐 GT 私有或可识别账本未镜像，参阅[固定原仓版本](https://github.com/luqie0106/multimodal-object-detection/blob/e3ab2a18798f88de0c51386740f520b7285ae07c/docs/MMD_YOLO26m_P2_special_20261220.md)；[候选保留综合](../MMD_candidate_retention_20261220.md)与[局部保护固定试验](../MMD_candidate_retention_local_geometry_20261220.md)。 |
| 第8轮与独立史审 | [第8轮三方向，18aa0cb1](../MMD_independent_625_20261220.md)；[Dec21 独立实验，73a6c587](../../research/dot_astra_detector_20261221/REPORT.md)；[传感器独立对照](../MMD_independent_sensor_scale_20261221.md)；[122 个方向效应，c3282ce8](../../research/independent_detection_audit_20261222/README.md)；[真实空槽，66fe180b](../../research/dot_null_slot_20261222/README.md)；[Grid/Florence 来源，7a03949a](../../research/grid_florence_lineage_1222/RESULT.md)。 |
| 夜训 N1/N2/N3/N4 与终局 | [夜训正式合同](../../research/cli_night_1222/CONTRACT.md)，[N1/N2 八臂终表](../../research/astra_night_n1_n2_20261222/README.md)、[N2-C 风险](../../research/astra_night_n1_n2_20261222/N2_C_APPENDIX.md)；[N3 合同](../../research/cli_n3_1222/CONTRACT.md)、[N3 两阶段真源簇](../../research/astra_n3_completed_20261223/README.md)；[N4-0 B96](../evidence/mask2former-n4-20261223/N4-0-RESULT.md)和[公平等几何四格 N4-0b](../evidence/mask2former-n4-20261223/N4-0b-RESULT.md)（13/14 可由 COCO logits 同校正解释，未扩 Train1400/H600）；[#250 固定终局](../evidence/final250-20261223/fixed-cpu/README.md)。 |
| 其他独立实验、历史小结 | [固定边缘证据 454a3cc6](https://github.com/luqie0106/multimodal-object-detection/blob/454a3cc6/research/signed_edges_1222/README.md)、[区域语义 ce20d604](https://github.com/luqie0106/multimodal-object-detection/blob/ce20d604/research/dot_region_semantics_1222/RESULT.md)；更多从仓库 [docs](..) 和 [research](../../research) 按实验编号追。 |

长尾索引：[主线继承的 224 份历史 Markdown](historical-docs.tsv)，可按轮次或项目名检索；[分支外复制的 45 份材料和 SHA](copied-sources.json) 另列，不把“收录”当作复评。

## 3. 代码入口与复核边界

- **有现成合格输入时的验包，而非代提交**：[名称/名单/CRC/TXT 校验器](../../tools/submission/delivery/verify_submission_delivery.py)；给已有同名归档路径、已授权官方身份清单和可信 SHA。具体命令和名单固定 SHA 见[代码用法](../../tools/submission/README.md)。名单、ZIP、数据、标签、权重和原始预测不进新归档。
- **评分与 S0**：[官方 E05](../../e05_competition_eval.py)、[V38 配方](../../research/r44_production/recipes.json)、[候选融合/信用](../../research/r44_production/fusion.py)、[R45 阶段入口](../../research/r45_production/produce.py)；[固定 #250 S0/CPU 真执行源码](../../tools/submission/fixed250_cpu)是已核版本，只在具备封存 H600 输入、固定 Fusion 环境与独立签收的隔离运行区复查，不是新机器即插即用脚本。
- **生产全链**：工程阶段代码、回执、母体顺序、SAM/Agree20/HS/TXT8 描述均可引用。原 #250 调度包装、模型权重和各路生产缓存没有作为新机完整入口归档；没有在本分支声称能端到端复跑或重新生成原 ZIP。任何生产复验都另行取得资产与批准。
- **本分支无资产复核**：在仓库顶层运行 `python3 tools/submission/check_handoff.py`。它只读本归档文本和 SHA，不读取 H600 或 Test1000；源快照按[索引](copied-sources.json)保留。原研究中的外部或逐样本链接仍是原始出处，未打包相应私有原件。
