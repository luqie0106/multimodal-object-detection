# MMD R10 独立研究与实施记录

日期：2026-11-27（JST）。截止日期：2026-12-27。正式最佳 **52.3%**。本报告未读取 Claude 本轮研究结论。

## 证据边界与当前决策

| 证据等级 | 内容 | 可支持的结论 |
|---|---|---|
| 正式比赛成绩（用户提供的平台记录） | 01 F1 50.1%；02 F2-replace 50.8%；03 R9-B enhanced 52.3%；04 F3 51.6% | 当前部署最佳为03；未独立登录平台复核 |
| 已验证本地原始记录 | R8 Night completed/0；YOLO26 150轮完成；R7 RT1400 100轮完成 | 对应运行状态、协议和历史评分可审计 |
| 探索性 H600 | F1、RT1400、YOLO26及其历史融合 | 支持筛选和机制假设，不是新的独立泛化验证 |
| 本轮实施与本地测试 | RTfull独立入口、Windows启动器、固定联合部署 | 支持交付；真实CUDA、Windows后台及恢复验收仍待用户运行 |
| 尚未验证 | F3+RT1400、F3+RTfull、现代检测器、多模态残差适配 | 不外推正式成绩，不直接相加历史收益 |

优先顺序：RTfull Train2000 同配方迁移 → CPU YOLO26加入/替换/删除匹配对照 → 一个 DEIM-D-FINE-S 新架构实验 → 有配准与有效深度证据后再做 RGB 保持式辅助模态适配。近期不继续 RT 无假设权重网格，也不重复缓存特征质量重排、原有低分辨率ROI精修或参数汤。

## R10-B：RT-DETR-full

实现：`r10_rtdetr_full.py` + `mmd_r10_rtdetr_full.json`。在独立进程中绑定 R7 训练生命周期，不修改 R7/R8/R9 冻结源码。只有训练集合从1400扩展到2000；RGB、RT-DETR-L、1024、batch2、AMP、100ep、nbs16、workers2保持原配方。AdamW、lr0=.0001、lrf=.1、warmup3、无mosaic和其他超参数来自R7。官方COCO初始化、最后100轮有效 `last.pt` 固定，不按H600或Test1000选择。

保留原子FP32 EMA/优化器保存、BN状态、GradScaler、LR与优化器恢复检查。新增full身份明确记录2000唯一训练图、600训练重叠诊断图。R7最终轮可能验证H600，结果只作诊断。启动器复用共享GPU互斥、Job Object、后台计划任务、有限故障恢复、分离stdout/stderr、每阶段退出码、遥测、状态和协作停止；计划任务无时间上限。健康训练不因估计时间终止。

新Smoke按100轮日程执行：epoch1计划退出75 → FP32 checkpoint检查 → 恢复epoch2退出75 → 检查epoch/update/elapsed推进 → 24图候选预览。正式启动门禁绑定源文件、权重、配方、冻结split及2000 RGB/标签哈希。不会自动启动正式训练。

R7实测：1400图100ep 22,840.4秒（6.3446小时）。按2000/1400线性估算full约 **9.06小时**；这只是规划量，不保证吞吐量或温控状态。历史1024/b2 AMP Smoke约4.1GiB reserved不能充当full新运行实测；必须拉回新遥测。

完整推送、Smoke、手动正式启动、监控、停止、恢复、拉回见 [操作文档](MMD_R10_execution_plan.md)。本机没有PowerShell/Windows CUDA，不能把本地Python通过写成CUDA准入通过。

## 固定联合部署

`r10_joint_submission.py` 准备两条协议：F3十二路原始候选 + RT1400；F3十二路原始候选 + RTfull。保持RT class-aware NMS .70、RT权重4、原F3成员权重、WBF .75/avg/overflow=false和最终每图100框。不能先将F3压成100框再与RT融合。

CPU的pack/verify/project均不加载模型。`run_mmd_r10_joint_cpu.ps1` 仅运行RT1400固定融合，缺缓存会失败，不能补跑推理；任务名避开GPU任务枚举，可与full训练并行。正式训练可选 `-TestZip` 自动衔接RTfull导出和固定融合/验包，不自动提交平台。

验收覆盖：官方1000图ID、F3历史manifest和原候选sidecar、checkpoint/完成标记/退出码、RT原始300-query协议、候选SHA、结果SHA及打包本地依赖闭包。源包包括训练/推理运行时、固定配置和清单，不含数据和checkpoint张量。真实Test1000材料生成尚未在本机完成：Mac并未持有全部F3 Test1000缓存和部署权重，Windows已有源材料由上述CPU入口验证复用。

F3与RTfull训练覆盖H600。它们的H600分数不能证明泛化；F1→F3与RT1400→RTfull是两项迁移假设，不能将正式+1.5pp与其他留出增益相加。

## R10-A：YOLO26成果

原件：`runs/val/mmd-r8-night/job-20261126-180528/yolo26-comparison.json`、候选report/cache、训练provenance/complete与Night状态。150/150轮、13,360 optimizer updates、150 E2E updates、训练14,615.7秒。训练器47.226%与统一评分46.0635%分属不同验证协议，不能混用。

实际导出使用 **one-to-many + NMS .70**，1024、conf .001、max_det1000、batch1、rect、FP32；不是E2E one-to-one无NMS结果。E2E progressive loss训练存在，并不说明导出使用one-to-one。初始权重来源和SHA、最后checkpoint SHA见专项审查。

| 历史探索性H600方案 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| F1 | 49.8449 | 74.4142 | 54.5021 | 17.4653 | 5.9172 |
| R9-B enhanced w4 | 52.9839 | 77.7664 | 57.6272 | 20.5966 | 5.9834 |
| YOLO26单模 | 46.0635 | 72.1944 | 48.7960 | 15.3596 | 4.2332 |

历史F1+26半权为50.0733%，+0.2285pp；场景配对区间[-0.2205,+0.4102]pp跨零。R0槽位替换49.9335%，+0.0887pp，区间[-0.8040,+0.4920]pp。不能由这些小幅不确定差异直接支持全量重训，也不能据单模低于F1就否定精简替换。

用户补充的研究要求已纳入：R0、B模型级、B2Long模型级、R1部分TTA的替换，与对应删除对照、直接加入对照；分别在F1和R9-B enhanced上做。保持YOLO总权重预算，RT固定4。删除后存活YOLO权重重归一；替换时YOLO26接替被删权重总量。只运行预先定义的有限组，不做组合穷举。最终新回放结果与统计将在专项报告和原始JSON记录，未运行或未通过基线复现的结果不列作证据。


### 本轮CPU受控替换结果（已完成）

冻结F1与R9-B enhanced分数均精确复现，统一评分YOLO26单模也与R8一致。以下均为探索性H600百分数；YOLO总权重11，enhanced额外固定RT权重4。

| 删除/替换组 | F1删除 | F1替换26 | 对F1 Δpp | enhanced删除 | enhanced替换26 | 对enhanced Δpp |
|---|---:|---:|---:|---:|---:|---:|
| R0_view | 49.6010 | 49.9335 | +0.0887 | 52.6218 | 52.8195 | -0.1645 |
| B_views | 49.4678 | 49.8938 | +0.0490 | 52.4778 | 52.7932 | -0.1908 |
| B2Long_views | 49.5453 | 49.9060 | +0.0611 | 52.5937 | 52.8029 | -0.1810 |
| R1_TTA_subset | 49.4673 | 50.2405 | +0.3957 | 52.7043 | 52.9306 | -0.0534 |

B组为b1152+b1024_flip；B2Long组为b2long_1024+b2long_1280；R1部分TTA为r1_1280_flip+r1_1536，保留r1_1280锚点与tiles。

固定预算直接加入：F1+26为49.9679%；enhanced+26为52.9966%，对enhanced仅+0.0127pp，AP90从20.5966%降到19.8648%。微小总AP变化不值得追加统计或部署配置。历史半权F1加入50.0733%仍低于本轮F1 TTA替换50.2405%。

**部署决策：当前enhanced保留全部现有成员，不加入26，不根据本轮旧集改正式w4。YOLO26暂不安排Train2000全量训练，也不优先专项架构训练。** F1-only的TTA替换保留为精简储备；它对enhanced为-0.0534pp，已直接否定在当前亲本上简单迁移收益。删除对照全部下降，不能把YOLO11相关性高解释成这些成员没有边际价值。

专项审查：[MMD_R10_YOLO26_audit.md](MMD_R10_YOLO26_audit.md)。完整24项评分（含重复R0校验与旧加入协议）见 `runs/val/r10-yolo26-cpu/replay.json`。评分器未改；本机使用随附NumPy运行时和官方WBF源码的显式NumPy matcher副本，没有安装依赖或改生产融合。上游原件、工作副本、许可证和哈希留在同目录。

### 唯一候选的定向统计与互补性

仅对F1的R1-TTA替换及匹配删除做200次/364场景配对Bootstrap，固定12类；未对enhanced的+0.0127pp反复统计。与直接比赛评分器比对，预计算匹配的单位权重点估计逐项相同（≤1e-12）。

| 比较（替换减对照） | mAP Δpp | 95%场景区间 pp | 9类宏 Δpp / 区间 |
|---|---:|---|---|
| 对F1 | +0.395676 | [-0.281772,+0.738818] | +0.315117 / [-0.023460,+0.629176] |
| 对匹配删除 | +0.773193 | [+0.303049,+1.278224] | +0.650505 / [+0.425597,+0.883751] |

替换对F1的AP75 +0.818762pp，但区间[-0.386829,+1.666844]pp跨零；AP90 -0.110286、AP95 -0.061560pp。逐类有9正3负，garbage can -0.7157、bicycle -0.2906、ball -0.2718pp；不是各类普遍获益。逐一删除图数最大的8场景后，mAP增益仍为+0.3006至+0.4229pp，说明不只由这8个最大场景中的单个驱动；这不排除其余场景选择偏差。9类宏固定剔除boat/ball/tricycle，不能随结果改集合。这是筛选后的条件稳定性，未校正多重选择或训练seed差异。

YOLO26确实有F1和RT共同漏掉的有效目标：按各源最终100框、RT前NMS.70、逐源分数序一对一匹配，在4028个GT中，YOLO26相对F1与RT命中GT集合并集独有：IoU.50有20、.75有80、.90有106、.95有58。它证明特定源边界下存在新信息，**不等于合并后的AP增益**，也不是两个原始全候选池的oracle独有。enhanced质心本身已恢复其中.90的6个目标，候选独有与最终几何存在交叠。

尺度诊断以预先固定的归一化面积分组：小目标823个，IoU.50几何覆盖F1 83.23%、enhanced 86.03%、YOLO26原始候选75.82%；此处YOLO26诊断使用完整导出候选，非统一top100单模召回/AP，不能直接声称小目标能力改善。图像级召回相关性F1/26约0.784、enhanced/26约0.683，仅作错误相关性的代理，不代替受控替换结果。

据此终止本轮YOLO26部署搜索：保留模型与F1精简储备，暂缓full与专项训练；不把“存在106个高IoU独有目标”解释为可兑现的加分。原始统计、逐类、尺度、场景贡献、输入哈希见 `runs/val/r10-yolo26-cpu/statistics.json`（退出0），统计脚本 `r10_yolo26_statistics.py`。

## 全局瓶颈：定位、候选质量与相关性

R9-B原始固定12类评分显示，RT w4相对F1的12类AP均为正向变化：boat +9.0334、tricycle +8.2258、ball +4.0153pp，其余类别也正向。这支持RT具有广泛互补价值；贡献较大的稀有类别仍可能受少数场景支配，不等价于独立泛化证明。来源和逐类宏AP贡献见 `runs/val/mmd-r10-evidence-audit/attempt-3/audit.json`。

enhanced AP50为77.77%，AP90仅20.60%，AP95仅5.98%。高IoU仍是实质失分区间；这不区分标注边界不一致、回归误差、排序和漏检的因果贡献。历史oracle只表示在固定候选/真值干预下存在空间，不能预测新模型可达70%。下一步优先有新定位信号的检测器，而非从已失败的置信度和簇统计继续拟合。

YOLO11多视图可能重复投票。仅按模型家族平均已有探索分数52.0386%低于w4的52.9839%；不能推断“精简一定有效”。本轮采用有匹配删除对照的YOLO26替换来分辨：是新架构补有效目标、删除旧冗余，还是改变WBF支持计数/几何。WBF的模型数量项随删槽变化属于精简本身的干预，必须在匹配删除与替换中解释，不能只把结果解释成单模优劣。

## 新架构与模态研究

官方来源和候选初始化细节见 [架构研究](MMD_R10_architecture_research.md)。优先一个COCO公开checkpoint的 **DEIM-D-FINE-S**：D-FINE的分布细化直接针对定位，DEIM引入匹配训练改进；二者是架构与训练机制关系，不是必须各跑一组的两个独立家族。采用官方 `deim_hgnetv2_s_coco_120e.pth` 与 `configs/deim_dfine/deim_hgnetv2_s_coco.yml`。COCO AP、T4推理延迟和参数量均不能换算MMD提升、5050训练显存或速度。

RF-DETR保留为第二架构候选，优势假设是视觉预训练与检测误差互补，代价是独立运行时、预处理与类别映射审查。先small、原生尺度、AMP/b1+累积；1024不直接进入正式队列。DINOv2/其他大规模视觉预训练来源须与当前允许初始化口径核对，不能自动认定全部COCO检测权重均满足同一预训练范围。DEIMv2等超出当前初始化约束的候选仅为条件储备，不以许可证研究阻塞已经允许的官方YOLO26/R7路径。

RGBDT早期拼接或零模态消融失败，仅否定相应实现或测量，不能否定多模态。最小后续路径为：训练侧抽样核实RGB/IR有效像素对应、Depth位深/无效值/固定物理范围；若配准误差超过小目标尺度，则先做有效像素共同裁片/配准对照，禁止在未校准输入上堆跨模态注意力。通过后保持RGB预训练主干，单尺度零初始化IR/Depth残差门控，比较同配置RGB对照与一个辅助分支。模态专用检测器后融合可作为低耦合替代，但须先用冻结训练侧场景证实夜间或遮挡下有独有匹配。

已有更直接的模态线索：R5-A原始E300/46场景报告中，A2相对A0 mAP+3.6332pp、AP90+3.1728pp、AP95+1.2866pp；300次场景配对mAP区间[-0.3184,+6.2080]pp跨零（`runs/val/mmd-r5a-r6/job-20261125-124253/score/scene-e/comparison.json`）。应先复用这组RGB+IR候选做逐场景机制筛选，而非把辅助模态从零判负。R6质量感知P3-best单模H60044.6173%低于R1的45.2651%，E84也退化；F1-P3-best H60049.5140%低于F1的49.8449%（`runs/val/mmd-r6-score/job-20261125-124253/results/comparison.json`）。这支持停止原P3配方，新增训练质量头须预先说明不同的信息来源及对照。

若辅助模态有独有信息却运行成本过高，再研究训练时多模态教师→RGB学生蒸馏。蒸馏教师训练和伪标签只覆盖官方训练侧，确认集不得来自教师训练图。稀有类别RFS仅针对有训练频次与误差证据的类别，固定一档对照；分辨率1536、切片训练仅在小框像素/stride诊断指向该机制时启动。质量头若重开，必须使用训练时新增质量监督/特征，区别于R4-A缓存特征重排与既有失败方案。

## 下一轮实验队列与停止条件

| 顺序/ID | 假设、对照、数据与配置 | GPU预算/显存风险 | 成功标准、停止与后续 |
|---|---|---|---|
| P0 R10-B-RTfull | 数据扩充有部署价值；对照RT1400；官方初始化；Train2000/1024/b2/AMP100ep，其他R7参数相同 | 约9.06h线性估算；8GB风险以新Smoke实测为准 | Smoke必须保存/恢复正确；健康完整跑100ep；最终固定融合一次，不按测试反馈调权重 |
| P0 R10-A-CPU | YOLO26能替换部分YOLO11冗余；冻结F1/enhanced；有限组、匹配删除、总权重控制 | GPU0；CPU缓存回放 | 先基线复现；有足够决策证据即停。小差异/区间跨零暂缓全量26；明显替换价值优先独立部署准备 |
| P1 R10-C-D1 | 分布细化/匹配机制产生新的高IoU覆盖；COCO DEIM-D-FINE-S；原1400/600；640/b1/AMP40ep探索日程固定 | 实测Smoke前不宣称小时/GB；先2epoch及恢复，记录每轮再给40epETA；8GB中风险 | 与同数据RT/YOLO比较；总AP+独有.90匹配/固定融合价值决定是否完整更长训练。OOM或恢复不正确即不准入，不自动换模型/配置 |
| P1 R10-C-DATA | 配准与Depth编码是否损失辅助信息；仅官方训练图，固定抽样与低光/有效深度分组 | CPU优先；必要一次小规模对齐推理，另行排GPU | 无稳定有效信息/对齐证据即暂停模态头；明确问题才做单变量编码/裁片对照 |
| P2 R10-C-M1 | RGB保持式单尺度残差模态融合改善低光/遮挡；同初始化/seed/1400/600，与RGB对照，先20ep筛选 | 两组时间由Smoke测定；8GB额外分支风险 | 不仅总AP，还看预定义困难组与AP75/90；只有某一小场景获益不晋级；必要再做独立场景确认 |
| P2 R10-C-RF | RF-DETR-small预训练表征互补；先初始化范围确认，原生尺度/b1 AMP、40ep固定探索 | 新框架高集成风险，时间显存未知，先2ep/恢复 | 只在D1无足够新信息或RF有强独有匹配证据时入队；不并行占GPU，不重复相似架构扫描 |

这些门槛是可证伪决策标准，不是预测收益。新架构训练入口尚未实现，此表是下一轮实施规格；本轮可执行入口为RTfull、CPU回放与固定联合部署。

55%阶段优先已实现迁移与少量异构替换；60%阶段需要新定位/表征/模态信息，并在官方训练数据内建立新的场景独立确认（对应基线与候选均须从未见确认图的初始化训练，不能拿已全量训练checkpoint验证）；65%/70%阶段要求重复、跨场景的新增信息证据，可能需要专门定位监督、有效多模态和蒸馏。达不到条件就据实重排路线，不用排行榜名次或oracle填补证据。

## 复现、限制与文件清单

历史报告提取运行：`runs/val/mmd-r10-evidence-audit/attempt-3/`，退出码0；首次把扩展字段dict等同当身份比较，校验失败，原日志保留。第二次比较共同评分字段后通过；第三次补入训练CSV连续性/有限数值/吞吐审计，退出0，没有改任何评分器。

新增：`r10_rtdetr_full.py`、`mmd_r10_rtdetr_full.json`、`run_mmd_r10_rtdetr_windows.ps1`、`r10_joint_submission.py`、`run_mmd_r10_joint_cpu.ps1`、`r10_evidence_audit.py`、`r10_yolo26_cpu.py`、`r10_yolo26_statistics.py`，相应 `tests/test_r10_*` 与本轮四份文档。修改：全局研究台账。本轮原始输出位于 `runs/val/mmd-r10-evidence-audit/` 与 `runs/val/r10-yolo26-cpu/`，继续由已有runs规则排除Git。未修改历史训练/融合参数，未训练、未重新GPU推理、未提交比赛平台。

本轮CPU回放、定向统计与部署裁决已完成。9项本地Python测试通过，记录位于 `runs/val/mmd-r10-tests/final/`，退出0；PowerShell/CUDA及真实Test1000联合打包仍待Windows执行，不报成已成功。


### 本轮新增/修改清单

新增代码和配置：

- `r10_rtdetr_full.py`
- `mmd_r10_rtdetr_full.json`
- `run_mmd_r10_rtdetr_windows.ps1`
- `r10_joint_submission.py`
- `run_mmd_r10_joint_cpu.ps1`
- `r10_evidence_audit.py`
- `r10_yolo26_cpu.py`
- `r10_yolo26_statistics.py`

新增测试：`tests/test_r10_rtdetr_full.py`、`tests/test_r10_windows.ps1`、`tests/test_r10_joint_submission.py`、`tests/test_r10_yolo26_cpu.py`。

新增文档：本报告、`docs/MMD_R10_execution_plan.md`、`docs/MMD_R10_YOLO26_audit.md`、`docs/MMD_R10_architecture_research.md`。修改：`docs/MMD_global_research_backlog.md`（仅增量更新，不覆盖此前并行修改）。同目录未列出的并行工作文件未读取或修改。

原始产物在Git忽略目录中：`runs/val/r10-yolo26-cpu/`保存原候选审计、24方案完整评分、3方案best-only预测/评分/日志/退出码、200次统计、上游WBF/NumPy工作副本/许可证；`runs/val/mmd-r10-evidence-audit/`保存三个审计尝试；`runs/val/mmd-r10-tests/final/`保存9项测试日志/退出码。研究回放脚本与其WBF工作副本应一同保留；正式训练/联合部署使用成熟生产WBF，不依赖此研究副本。

复现定向统计：

```bash
/Users/hualaiwu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  r10_yolo26_statistics.py \
  --predictions runs/val/r10-yolo26-cpu/predictions-best.json.gz \
  --output runs/val/r10-yolo26-cpu/statistics-recheck.json
```

不要为了复核报告再次运行全部融合；已有预测足够重做统计。若需在Windows复用研究脚本，额外增量同步 `r10_yolo26_cpu.py`、`r10_yolo26_statistics.py`、`r10_evidence_audit.py`及 `runs/val/r10-yolo26-cpu/wbf_numpy.py`，并使用已存在且身份匹配的H600输入；这些不属于RTfull训练前置。

回放JSON的个别描述字符串仍为早期缓存合并文案；原件不改写。准确执行为原十二路+RT前NMS的成员级重建，见 `runs/val/r10-yolo26-cpu/metadata_correction.json`，它固定原报告及实际WBF副本SHA，不改变分数、权重或统计。

最终文件与原始产物SHA清单：`runs/val/mmd-r10-evidence-audit/final_file_manifest.json`（不包含其自身，以避免自引用哈希）。
