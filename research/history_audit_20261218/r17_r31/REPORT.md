# 历史 R17–R31：主线与 Kiro 同号证据分账

只读审计。旧阶段名不是现在的任务名；下表按当时的实际候选、标签边界和执行状态，不拿目前榜分或新亲本反写旧实验。没有重跑分数、训练、下载权重、访问 Test1000、改队列。单模/旧 V10 或 B700、同一 H600 新池 S0、生产链与榜分分别记账。

> 最新定向实物核查：[原版 LF 恢复、R18 实际 checkpoint 以及主线 R19 P0–P3](FOCUS-LF-R18-R19.md)。其中 LF 冻结逐行头／掩码未落盘，原批准不允许补拟合；旧假设预算不构成可执行提议。

## 一、首先需要纠正的 R17、R18、R19

| 线索 | 状态与具体证据 | 现在怎么办 |
|---|---|---|
| **主仓 R17**：RF 原因、同亲本 1024/1280、Cascade | [R17审查](https://github.com/luqie0106/multimodal-object-detection/blob/2e8292d4bfff8d33f59b3f1329a00a26c518b563/docs/MMD_R17_cross_review.md) 仅 Windows 真 CPU 构造/迁移/参数组，未做当轮检测器真实前后向。旧 RF-M 与叫 Large 的 2026 实例在实际1024主体配置相同、主要换初始化，不是大对小容量对照。C1/RF 降 nominal encoder LR 1.5e−4→5e−5 后来真的验过：[EMA/低LR结案原证据](https://github.com/luqie0106/multimodal-object-detection/blob/25c9aa7e/research/ema1212/REPORT.md)，原 LR e50 **53.3185→低LR e50 51.6912**，低于旧原LR e100 51.8371；四个固定池的八个配对区间跨0。 | C1 是**已测低值**，别再训；后来 RF Full 是原 LR、100轮调度停e50，与低LR不是一臂。C2-A 与 Cascade 后续在 R18 实际启训；C2-B、Sonnet原 E1/E2/E3 并未按原组合准入。 |
| **主仓 R18**：Cascade / C2-A | [11-30状态](https://github.com/luqie0106/multimodal-object-detection/blob/1ca96d3e7fef0be2c556e034d66f6c7512f77a03/docs/MMD_current_status.md) Cascade **27/48主动作安全暂停 exit75，未有 Final48、并非训练故障**；首次 PowerShell 批准名冲突只是已修入口。Mac 仍有 epoch026 真正报告和 20,354行 fusion bank，checkpoint 声明 SHA7249e831…，原始候选48654458…、fusion bank a76a587e…。R22核过e10/24/26的固定融合，e26 W2 **−.4690 pp**，未替代早期源。C2-A 真在 Final100 EMA 后实施，11/20轮退出75；e10 与旧V10同槽 **−.485 pp**、追加 **+.005 pp**，[正式复审](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_C2A_epoch10_review.md)。 | 两臂都是“早段实测 + 完整计划未完”，不能标终点阴性。原 C2-B 未训练；R22 1280用同旧权重的**纯推理**也非 C2-B。现有 Cascade/旧尾段回报弱，不建议恢复剩余轮（小时级档次，非CPU补分）；现代 CAS-R是ROI修补，不同于R18整图Cascade。 |
| **主仓 R19**：图像调查、RGB+IR P0–P3 | [原报告](https://github.com/luqie0106/multimodal-object-detection/blob/2e8292d4bfff8d33f59b3f1329a00a26c518b563/docs/MMD_R19_multimodal_research.md) 真做10图／93GT、核数据合同和已有候选存在性；71–72px案例证明**至少可能错位**，不估频次、非AP。P1原设同一强RGB尾段＋三尺度弱IR、A/B及条件同容量RGB副本 C；原设计没训练。P2是待实际新增强源后固定席位的证伪设想；P3是真IR-only 相对同数RGB的同分比较，不是把另一个多模态检测器当 IR-only。 | 后来的 IRX（零初始化IRStem、Real/Zero/permutation）、Reg‑IR8、CMGA‑R、[CF-MRC四臂](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/RESULT.md) 真正测试了部分机制；不是同一三尺度尾段。CF-MRC 独立 H₁ REAL−RGB −.47525、REAL−黑 +.06995，实际202.445GPU分钟；IRX科学失败但固定生产见过61.7，两个命题分开。R31 R6/R7是真RGB+IR见证，支持后端见证，**不等于纯IR P3复验**。未找到同条件纯IR与RGB双银行+合法冻结头，就不把P3当可立即零GPU跑；不新增同类训练。 |

### 同号但完全不同：Kiro R17/R18/R19

- [Kiro R17／C‑3R](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/c3r-20261214/README.md)：F_A 真 A700 17,500更新，GPU约2h30，CPU兼容错误已补评；原生摘要 S 的阈值AUC90/AUC95 **.754181/.801124**，显著优于质量分支；真止 G1，G2/G3未评分。这是**匹配后严格定位质量判别**，不是主仓R17低LR，也不是LF≥.50行级排错。
- [Kiro R18 E0](https://github.com/luqie0106/multimodal-object-detection/blob/f3f429876de4d85e29f0d2b2927d987027d365c8/docs/MMD_Round18_E0_20261214.md)：真值辅助零GPU两历史RGB S0池，O1/O3/O4/O5/O2η/P2η都已完成；O5降高分未匹配候选使双池+.4001/+.3536，O4只找回1/0个GT；这是Oracle，成员降分同时影响聚簇、几何和队列，O2/P2不等剂量，不能解释成真实排序器或IRX Full增量。**E1未执行**；P0/P1/P2 Swin几何也不是它。
- [Kiro R19 LF-E0／f29a251](https://github.com/luqie0106/multimodal-object-detection/blob/f29a251a051991ffbdff1263ad9bd9b25052222b/research/r19_lf_e0/RESULT.md)：F_A原 EMA SHA4d6a2478…；A/B两套各700张真实补导209,981/209,996原候选（B bank SHA75abddeb…），导出86.29s、434MiB reserved；在B拟合L5、SCORE、PERM，在A训INS后，只在H600评价。ECDet 主域 L5−NATIVE **+.001662** [.000418,.003033]，L5−SCORE+.002310，L5−INS −.000234；AUC原基线 **.984225**，所以绝对门 +.020 **数学上不可达**。真有小信号，但固定降分预算只净少降约3,847个原TP中的2个，也不是增加最终2个TP。F_A代表性−5.398pp仍没通过−4，不能进入LF-E1。真实状态 **R19轴G0做完、G1双池未跑、L5-q禁用、LF-E1/E2未启动**，无AP结论。
- **后来相邻机制不算LF G1补做。** [Kiro R20 LGF](https://github.com/luqie0106/multimodal-object-detection/blob/732a369/research/r20_lgf/RESULT.md) 真A700折模型、B700三族WBF几何更新：W1 +.12152、W3 −.15120、W4 −.42024，真 G-A 止。它不在 WBF前同剂量降排序分；R31/R44/近期W-only/A-raw真实是融合后信用或动态匹配，并非F_A监督下的同源行判别。成熟C3/IRX或Full常已用过B700／H600梯度、旧F_A与它们原rank余量/候选URI不同；不能拿同 AUC 或旧候选跨模型拼表当正式LF。**不重跑旧G0不改旧门**。最新核查：存量A/B原件哈希通过，但原头及逐行分数/掩码未落盘；严格不重新拟合和不换亲本的原版G1恢复明确BLOCKED，不报预算。新的跨族合法监督需要候选身份绑定及真正未见图/场景；参考R20已耗5:50GPU小时，两折模型，原始F_A 2h本就已做，不因分数天花板重训。

## 二、主线 R20–R31 状态（不混后来 Kiro 同号）

| 轮 | 结论及后续 | 类型 |
|---|---|---|
| R20 | [固定V10/V11](https://github.com/luqie0106/multimodal-object-detection/blob/8d89164bddbba85e19b3e9d460a86d01940bf3cf/docs/MMD_R20_cross_review.md) W4 Best87/Final100 H600 58.4621/58.2337，榜57.5/57.3。旧R20几何/半量等单变量要查新的独立冻配方，而 **Kiro R20 LGF** 已真实完成（上段），不能按同名互相替代。 | 真生产及评分，框法子实验各自身份 |
| R21 | 现存当期 main 台账由R20到R22；未定位同日期有完整签收的主线“R21”独立编号，不猜其执行结论。后来 [Kiro/Astra R21 A0](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e/research/r21_fusion_design/RESULT.md) 已真实 B700 权重冻结 −.04079 pp，未进H600/C-Q。 | 主线号证据缺，后期同号真实STOP |
| R22 | [交叉审查](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R22_cross_review.md) Cascade e26单模41.01575%、W2−.4690；45条账本非47；OOF类权/校准整体未赢V10。C2-A 不是该审查训练，零训1280结果亦不能替代训练。 | 真原池负，非工程遗留 |
| R23 | [交叉审查](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R23_cross_review.md) 旧 V10 的Oracle/诊断与有界视觉验证提案；视觉 A/B 后来在 R24执行。后期 Kiro R23‑B A-raw是另一条真实成熟迁移（P2/P13+.05693/+.04905），已做且生产同显，不得登记新的几何缺口。 | 诊断与执行分开；同号异物 |
| R24 | [R25原数值](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R25_cross_review.md) 冻结ResNet18 RoIAlign 选框 A **−3.4377 pp**；边条带小步回归 B **−.1053 pp**。已知 finalize CUDA检查错误发生在CPU阶段，恢复未改模型或结果。 | 两臂真评分，停止原视觉头 |
| R25 | 针对已存 R24头/预测诊断合成监督、真实几何/选框合同及安全分母；对照有少害不等于赢Identity。未找盲用同头的新验证需求。 | 真实分析，本身非新模型生产 |
| R26 | [实际正式回执](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R26_execution_report.md) 成功attempt随后总体退出0，累计43.66GPU分钟；A原生分布存在控制后新增信号，但固定边权 **−.05969pp**（AP90/95+.1120/+.0882），B可训练高分辨率边界头内部门没过，**H600 B迁移无非Identity候选**。后期 R26-A CF-MRC四臂和 R26-B S1–S4信用归因为另外实验。 | A真池分，B真内部门STOP／后段未跑 |
| R27 | [回执](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R27_cross_review.md) 真实 V10 十阈值固定席位，三方最高点+.11148且区间跨0，没有可靠分布相对于公平几何/分数的新增AP；Claude D1仅诊断并未实现离散选框。 | 已验证的具体族停止，别补宣称任意选择器失败 |
| R28 | [DEIMv2-X R28](https://github.com/luqie0106/multimodal-object-detection/blob/144d0b72b1a5a26f5e49fa53d4910cd0d8007410/docs/MMD_R28_execution_report.md) 100轮完成真导出，Best93/Final100 NMS70 55.93047/54.37823，V10 add4 +.34620/+.14709。**后来R32已额外真测** 同 R6/R7 折头迁移：XBest **59.383146** vs XFinal **59.432479**（−.04933，宽区间），V16用Final；Best93不是新提交，也不是从无复评。R33增强尾程区别，当前未复测真实现代同槽。 | 真训练/真实历史评分，Best是保留资产 |
| R29 | [原R29-B决议](https://github.com/luqie0106/multimodal-object-detection/blob/6ea034b9fb424d6bf276c88ff1eefd39b44d99c7/docs/MMD_R29_cross_review.md) A/B局部作为额外成员−.16763/−.39042；同亲本内部NMS替槽+.08862/+.11074，原科研门未过，但V12/V13正式 **57.7/57.6**>57.5。真实A bank/FullLocalA已后续沿用，裁片＋WBF沟通不是单因果。 | 真科研结案，但已有线上正反馈，非待跑 |
| R30 | [资源裁决](https://github.com/luqie0106/multimodal-object-detection/blob/89012156382db6892078f5b7388b4078972d98a4/docs/MMD_R30_astra_research.md) 数据覆盖/尺度优先级规划，非一次全部实际执行。后来的 C3裁片增强、C4 O365→COCO、R34 XFull 各成资产，不能说未来工作全未完成；原P1 1120/1600等更新加E400场景独立控制未见实际（原约36–55 GPU小时）；原10轮Train2000热启动相对于原始重训非已证因果，已有Full库不复盘大矩阵。 | 部分路线由后续实物覆盖，原控制非零GPU缺项 |
| R31 | [R31/R32线上确证](https://github.com/luqie0106/multimodal-object-detection/blob/43db8e0cb190f1bd8512ee95ef0d19591ccee349/docs/MMD_R31_R32_final_report.md) R6/R7真实 RGBIR 见证，RealCredit OOF在Cross上+.40139，真IR对置零+.40369；限次作用独立仅+.02745跨0。V17/16 线上58.7/59.1；无头 Cross **58.91538%** 有旧评分但**未提交**，非 V17，R7-only是不同成本方案。 | 真正向机制与已用主线，备选已评分 |

## 三、从这段历史实际能排什么

1. **不新增当晚 CPU 项。** 原已批 DEIM早期核、OWL×V0、R20/R16准备、P2E2固定坐标以及现 B/L 资源优先。R19-LF G1是真空缺而非已知阴性，但受剂量与跨亲本迁移约束，排在积极旧证据之后；若有预约只复用原缓存固定单池，3–5核分钟／4–5GiB预估，不能按现代pool-fit拿H600标签重拟合。
2. **另一个成本有限但权重/候选待现实确认的点是 R28 XBest93。** 本机确有4.807MB的 Final100原生bank，Best93本机目录无bank；原保存在旧Windows managed/best 的候选 SHA31945d1b…、权重 SHA6f0dbc7d…，不能把报告当现有当前TX缓存。若另批，先元数据证实安全同源bank仍在TX；若在，仅现代P13旧 XFinal×4同槽一次（不又追加同轨迹、不过夜重训、5–8核分钟、≤5GiB、零GPU估计）；若不在，则要单独批准GPU重导，不能冒称零GPU。R32同公平迁移已有−.04933，且Best H600选择偏差，回报优先级低于成熟OWL空缺。
3. **需要新算力的几项不假装廉价。** RF C1已负，Cascade Final48仍缺21轮且首轮约413s仅能做小时级估计，C2-B属于训练非插值探针，R30等更新大训练参考36–55h，现代多族独立监督参考R20实际5h50 GPU（不能继承全Train1400亲本做自己A/B未见）。没有哪个仅因“历史计划未完”该排在已批工作之前。
