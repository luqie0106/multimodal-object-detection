# MMD R14 公共研究资产索引

2026-11-28。供 Astra、Claude、Codex 后续独立融合研究共用。本轮完成资产准备与 RF Best 原生导出；本索引引用已有文件，不复制候选池或建立新融合框架。

**正式最佳：V08 55.2%**（用户确认已提交成功）；下一战术目标 **超过56.2%**，中期60%，最终挑战70%。当前状态入口：[MMD_current_status.md](MMD_current_status.md)。RF Final 输入契约研究已结案，不再作为 R14 研究任务。

机器可读索引：[MMD_R14_assets.json](MMD_R14_assets.json)。包含20份主要候选、12份已有边界/负例候选（含R6四份）、3个保存基准及其文件哈希、checkpoint、训练范围、配置、分数和读取位置；训练重叠资产另列。JSON 中分数为0–1，本文表格为百分数。

## 1. 路径与验证范围

- Mac 根目录：`/Users/hualaiwu/Documents/mmd`
- Windows 根目录：`C:\Users\96451\projects\mmd`，SSH `tianxuan`
- 下列路径均相对根目录。RF/DEIM/RT主候选两端已有；F1主候选 Mac 已核验。只有 Windows 的可选候选会明确注明。
- 本地计算使用 `/Users/hualaiwu/.conda/envs/fusion/bin/python`；同步使用 `python3 sync_windows.py`。RF原生backend运行在Windows现有 `.r12-envs/rfdetr`。
- “Train1400独立H600”仅指 **H600未用于梯度训练**；该集已反复用于历史选择，且含跨split共享场景，并非新盲测。RF Best、历史YOLO best checkpoint另有选轮偏差。

## 2. RF Best 原生导出：已完成

Job **`20261128-212135`**：

`runs/val/mmd-r12-rf-native/job-20261128-212135/`

主任务、collect、score均退出0；全部618文件已拉回，逐文件与Windows SHA256相符。600图、178823条原始有效候选；每图最多300。指定Best SHA及510个状态tensor核对通过，原生mAP/AP50/AP75与历史第50轮逐值一致。

| 指标 | Best原生full-post / callback GT | Best比赛口径 |
|---|---:|---:|
| mAP50–95 | 53.6362528801 | **53.4876685980** |
| AP50 | 80.5551588535 | 80.4024690396 |
| AP75 | 55.3333520889 | 55.1991053230 |
| AP90 | 原生标准汇总不单列 | 23.7214377380 |
| AP95 | 原生标准汇总不单列 | 8.6376024413 |

- checkpoint：`runs/rgbdt/mmd-r12-rf-M-1024-b2-a8-20261127-221714-train/checkpoint_best_ema.pth`
- checkpoint SHA256：`2e08b764db2ff02d457aafa940b3488e16239453910b822a80656df9387c0331`
- raw epoch=49，即第50轮；加载状态指纹：`77fb8c4b882072e75f646dca702ff2653141f5433ce4816b3f73ef5fef4dbf69`
- 候选 SHA256：`fa054c9c1d6d3c329f20f497f178349dc7647e0e90e3911fe45f4346caf42227`
- 配方：与已成功Final一致，1024配置、官方验证PIL保比例resize/normalize/padded NestedTensor、batch1、原生FP16 autocast、official postprocessor、raw top300、阈值0、无NMS；过滤保留槽12和零面积框。
- **H600 checkpoint selection bias**：Best按该H600的原生EMA指标选出，不把相对Final的提升当作新增独立泛化证明。
- 结果：`result/{report.json,dual-score.json,candidates.json.gz,images/*.pt}`；原始stdout/stderr、退出码、进程清理：`logs/`；执行源码：`source/`；冻结本次参数：`plan.json`。
- `vernier` 与 pycocotools 对 full-post 和转换后候选的同GT评分均通过一致性验收。

## 3. 主要异构 H600 候选

| ID | 候选目录（目录内为candidates.json.gz/report.json） | 训练/选择 | 比赛mAP50–95 | 用途/后处理 |
|---|---|---|---:|---|
| RF-native-Final | `runs/val/mmd-r12-rf-native/job-20261128-210723/result` | Train1400，固定epoch100 EMA | 51.949562 | 原生AMP、raw300、无NMS；一致性已结案 |
| RF-native-Best | `runs/val/mmd-r12-rf-native/job-20261128-212135/result` | Train1400，H600选epoch50 EMA | 53.487669 | 同Final路径；保留选轮偏差标记 |
| DEIM-Native-Final | `runs/val/mmd-r12-jobs/job-20261127-221714/deim-candidates/native` | Train1400，固定epoch100 EMA | 50.977100 | RGB1024 square scale-fill FP32，query×class top300，conf≥.001，无NMS；V08代理融合前NMS.70 |
| DEIM-Plain-Final | `runs/val/mmd-r12-jobs/job-20261127-221714/deim-candidates` | 同上、同checkpoint | 50.241139 | 每query仅最高类别，历史head对照；不混为Native |
| RT1400-1024 | `runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export` | Train1400，固定epoch100 last/EMA | 49.661756 | raw300、RGB1024 FP32/rect=False/conf.001；本分数及代理融合先NMS.70 |
| RT1400-flip1024 | `runs/val/mmd-r12-jobs/job-20261127-194144/rt-views/flip1024` | 同RT1400 checkpoint | 49.622837 | 现成水平翻转，已回映原图；NMS.70后单模评分 |
| RT1400-highres1280 | `runs/val/mmd-r12-jobs/job-20261127-194144/rt-views/highres1280` | 同RT1400 checkpoint | 48.726817 | 现成1280视图；NMS.70后评分 |
| YOLO26-o2m | `runs/val/mmd-r8-night/job-20261126-180528/yolo26-candidates` | Train1400，固定epoch150 | 46.063480 | one2many/NMS.70/FP32；R10加入F1+RT4仅+.0127pp且AP90下降.7318pp，保留已有边界证据 |

RF Final checkpoint SHA：`ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896`；候选SHA `afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895`。

DEIM Native checkpoint SHA：`7b4be3a3e29f2fef492c1d01bdfe7aaa11808d0d1c011180712f15905ca4874c`；候选SHA `f2470b0253c23c6d63f5bbc9f050ed83b372e5451529274824f51dd1cbf17c98`。

RT1400 checkpoint SHA：`ecd11482b80825d7e14c2d2ea321190b61b8dc925961bbd657560bd48bbbe202`；1024候选SHA `4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725`。现存 `mmd-r9-cache/rt-export` 是同hash副本，索引采用上表原Job路径。

旧 RF predict Final/Best 分别为39.0379541% / 40.3313156%，保留在 `mmd-r12-jobs/job-20261128-201216/rf-candidates`、`mmd-r12-score-recovery/job-20261128-202110/best-candidates`；它们是历史导出对照，不是当前原生RF候选。24图smoke preview也不属于H600全量资产。

## 4. F1 十二路 YOLO 原始候选

全部来自原Train1400模型。不是F1最终top100，不可先截断后再当原始WBF成员。以下权重是F1权重，总和11；V08独立代理中各乘7/11。

路径缩写：

- **B**：`runs/val/bt1ab-candidate-eval/candidates.json.gz`，读取 `members.<channel>.predictions`。
- **Aflip**：`runs/val/bt1-followups/tta/a1024_flip.json.gz`，读取 `predictions`。
- **L**：`runs/val/mmd-r3-r0r1-b2long-150ep-score/<channel>_candidates.json.gz`。
- **P**：`runs/val/mmd-r4b-p0/candidates/<channel>.json.gz`，同名`.json`为sidecar。

| 顺序 | channel | checkpoint家族 | F1权重 | 缓存 | 单路mAP50–95 |
|---:|---|---|---:|---|---:|
| 1 | a1024 | A RGBDT 60ep | .5 | B | 42.365521 |
| 2 | b2long_1024 | B2Long RGB seed1 150ep | 1 | L | 44.027277 |
| 3 | a1152 | A | .5 | B | 42.823191 |
| 4 | b1152 | B RGB 60ep | 1 | B | 43.275772 |
| 5 | b1024_flip | B | 1 | B | 42.333864 |
| 6 | a1024_flip | A | .5 | Aflip | 42.514319 |
| 7 | r0_1024 | R0 RGB seed0 150ep | 1 | L | 43.839997 |
| 8 | r1_1280 | R1 RGB1280 seed0 150ep | 2 | L | 45.265146 |
| 9 | r1_1280_flip | R1 | 1 | P | 44.486825 |
| 10 | r1_1536 | R1 | 1 | P | 44.758257 |
| 11 | r1_tiles_2x2 | R1 | .5 | P | 36.640788 |
| 12 | b2long_1280 | B2Long | 1 | P | 44.384334 |

单路分数大部分复用R3/R4-B原记录；a1152/b1024_flip/a1024_flip在本次索引验收中仅从原缓存各评分一次。完整五指标在JSON。

契约：FP32、batch1、rect、类别内NMS.70、conf.001、max_det1000。2×2视图每tile配置704、overlap.20、edge_pixels1、合并NMS.70；所有坐标已还原原图归一化。A通道维持既有RGB/IR/Depth顺序。本索引不变更模态处理。

五个checkpoint路径/hash见JSON；R1 `best.pt` 为历史H600选轮，实际best epoch130。相同checkpoint多视图具有相关性，不当作12个独立训练模型。历史部分框可能含裁剪前越界坐标，应沿用历史loader和 `postproc_eval.fuse` 的原裁剪契约，不用RF严格候选验证器直接筛掉YOLO缓存。

已有统一读取入口：`r4b_evaluate.load_history()` 校验前八路；`r9_cpu.base.load()` 加载十二路和RT。后者GT默认依赖 `~/Downloads/Train2000.zip`；仅CPU研究可直接使用下一节已有truth缓存，不必再复制/解压数据。

## 5. V08 正式配方及独立 H600 代理基准

正式V08：F3全部12路原候选，各原权重×7/11，总权重7；RTfull1024 NMS.70权重4；DEIM1400 final100 Native NMS.70权重4；WBF IoU.75、avg、no-overflow、conf>.001、top100，总权重15。

- 冻结配置：`mmd_r13_v08.json`。
- 正式manifest/验收：`runs/val/mmd-r13-v08-jobs/job-20261128-202110/V08/`。
- 正式线上结果55.2%由用户报告；提交ZIP hash与先前交付一致，见[交付记录](MMD_20261128_V08_delivery_RF_recovery.md)。不是新跑平台查询。

**R14 主比较锚点为已有 `native_nms0.7_w4`，不重算大规模融合：**

| 基准 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| F1 | 49.844860 | 74.414228 | 54.502096 | 17.465311 | 5.917240 |
| F1+RT1400 w4 | 52.983937 | 77.766437 | 57.627237 | 20.596601 | 5.983414 |
| **V08独立H600代理** | **54.656203** | **79.912943** | **59.019555** | **22.025873** | **6.985174** |

代理预测：`runs/val/mmd-r13-independent/predictions/native_nms0.7_w4.json.gz`；SHA `1e444226f3ebc854b27b7c13bd1da0232a740cf02ab8b1a67226c7014905a002`。本次以公共原始GT复算该保存预测，mAP精确复现。

代理与正式V08使用相同融合契约，但代理将生产中的R0-full/B2Long-full/R1-full/RTfull换回各自Train1400 checkpoint。DEIM1400和历史A/B保持对应身份。因此 **54.6562%是配方代理，不是V08生产权重在独立数据上的实测值**。生产Train2000模型已经训练过H600。

已有统计：相对F1+RT4 +1.672266pp，364场景、200次配对bootstrap条件区间[+1.164187,+2.476496]pp；见 `runs/val/mmd-r13-independent/statistics.json`。历史选择偏差仍在，不能把该区间称为新盲测确认。

## 6. GT、场景与评分入口

- H600清单：`.e02-split/multimodal_val_30.txt`，SHA `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`；Train1400清单同目录 `multimodal_train_70.txt`。
- 公共原始GT：`runs/val/mmd-r9b/joint-v1/truth.json.gz`，根键`truth`，行格式 `[class,cx,cy,w,h,1]`；600图、4028 GT、固定12类。本次与本地 `runs/data/r11-ir-uint8/Train2000/labels/<stem>.txt` 逐图一致。
- 尺寸：`runs/val/mmd-r9b/joint-v1/dimensions.json`，每图 `[width,height]`。
- Windows原始GT：`datasets/Train2000/labels`；RF保存的loader/callback GT带官方裁剪，不替换比赛原GT。
- 场景：`runs/val/mmd-r4a-scene-reviewed.json` → `scene_groups`，H600有364组；`runs/val/mmd-r4-claude-diagnostics/scene_lists.json`为历史shared/novel切片。分组属于审查代理，不是官方采集ID。
- 比赛唯一主评分器：`e05_competition_eval.score_competition(truth,predictions)`，IoU .50:.05:.95、101点严格recall `>`、固定12类宏平均、每图top100。入评分前按冻结契约调用 `postproc_eval.submit(rows,0)` 实施conf cutoff；不要把COCO平均直接与它等同。
- WBF：`postproc_eval.fuse`；类内NMS：`r9_cpu/d2_rt_duplicates_lib.nms`。固定基线先验收后开展后续研究。
- 场景统计：`r4b_evaluate.rank_diagnostics/scene_resamples`、`r9_validate_cpu.weighted_metrics`；示范 `r13_deim_research.statistics`。
- 独立候选统一评估入口：`r11_candidate_eval.py`、`r12_candidate_eval.py`；这些旧入口有自己的report协议校验，RF native新report不能伪装旧协议。直接读取已有六列候选、沿用同一主评分器即可。

## 7. 其他现有资产：价值与排除边界

| 资产 | 实际范围/路径 | 已有价值或限制 |
|---|---|---|
| R4-B额外视图 | Windows `runs/val/mmd-r4b-p0/candidates/` 的r0_1280、r1_1024、r1_1408、r1_tiles_3x3 | 43.3910/43.6770/44.3389/29.6017%；八路融合边际多为小收益或CI跨0。JSON列精确身份；Mac未拉回这些大缓存，原评分已在本地 |
| R4-B两组soup×两尺度 | 同上`soup_*` | R0/R1约32.55/32.70%，R0/B2约15.85/15.84%；现成负例，停止当前配方，不外推所有参数平均 |
| R6 P0/P3 best/last | Windows `runs/val/mmd-r6-score/candidates/`；评分 `runs/val/mmd-r6-score/job-20261125-124253/results/comparison.json` | 在旧训练集子集1033图后训练，H600无拟合重叠。单模45.0198/44.8842/44.6173/44.6946%；F1槽位替换最好仅+.0468pp且AP90下降。只保留控制价值 |
| R4-A fold0 | `runs/val/mmd-r4a-fold0-candidates.json.gz`、`mmd-r4a-fold0-manifests/`、`mmd-r4a-fold0-screen/` | 场景折外质量/几何研究的专用split证据，不是可直接当H600全量成员的缓存 |
| R5-A A0–A5 | Windows `runs/val/mmd-r5a/candidates/A0.json.gz`…`A5.json.gz`；本地评分 `mmd-r5a-r6/job-20261125-124253/score/{results,scene-e}/comparison.json` | **Train1485与H600重叠452图**，不能放入独立H600池。E300对A组隔离，但旧F1在E300训练过216图；E84仅84图、严格跨模型场景隔离只4图 |
| R1-full H600四路 | Mac `runs/val/mmd-r13-cache/r1full-holdout/r1full_{1280,1280_flip,1536,tiles_2x2}.json.gz` | **Train2000、H600训练重叠**；身份目标 `74491deb4275695428215edb3361caa78f20271244d8c1deea3dc18ff4713d20`，仍按原迁移记录逐视图核验。只用于已存机制诊断，不能作独立融合排名 |
| R0-full/B2Long-full/RTfull生产材料 | V08/V06/F3 manifest、`runs/val/mmd-r13-independent/v06_transfer_plan.json` | Train2000；Test1000候选为生产材料。现有partial-V06混合H600结果约67%含训练重叠，禁止把它当R14独立基线 |

没有为索引新增下载这些可选候选。JSON中的`local_available/windows_available`避免把历史评分存在误报为本地原始缓存齐全。

## 8. R4–R13 关键证据入口

| 轮次 | 报告/原始证据 | 后续研究应继承的事实 |
|---|---|---|
| R4 / R4-A | `docs/MMD_R4_independent_research_{codex,claude}.md`；`MMD_R4A_result_review_codex.md`；`runs/val/mmd-r4-claude-diagnostics/`、`mmd-r4a-fold0-screen/` | 原始候选定位/排序损失；scene split、质量/几何回放及折外范围 |
| R4-B | `docs/MMD_R4B_result_review_codex.md`；`runs/val/mmd-r4b-p0/{scored,scored-fusion-followup,scored-final-followup,weight-review}/comparison.json` | F1十二路来源、flip/tile互补与soup负例；当前配方范围之外不作家族否决 |
| R5 / R5-A | `docs/MMD_R5A_complete_review_claude.md`；`runs/val/mmd-r5a-split.json`；上节score目录 | H600452图重叠与E300跨模型不公平；不能混池 |
| R6 | `docs/MMD_R6_post_training_review_claude.md`；`runs/val/mmd-r6-score/job-20261125-124253/results/comparison.json` | P0/P3不优于亲本，避免重复同一后训练假设 |
| R7 | `docs/MMD_R7_final_readiness_review_codex.md`；`runs/val/mmd-r7-f2/job-20261126-094847/`、`mmd-r7-rtdetr-jobs/job-20261126-101940/` | R1-full生产与RT1400身份；F2全量迁移的重叠边界 |
| R8 | `docs/MMD_R8_final_cross_review_codex.md`；`runs/val/mmd-r8-e0/job-20261126-172344/comparison.json`、`mmd-r8-f3/` | F1重现、统一互补/匹配定义；Train1400到full迁移不能从重叠留出外推 |
| R9 / R9-B | `docs/MMD_R9_RTDETR_independent_research_codex.md`、`MMD_R9B_joint_fusion_research.md`；`runs/val/mmd-r9-cpu/`、`mmd-r9b/joint-v1/`、`mmd-r9b/stability-v1.json` | RT类内NMS、固定RT权重4、联合/分层与质量回放边界；公共truth/dimensions来源 |
| R10 | `docs/MMD_R10_YOLO26_audit.md`；`runs/val/r10-yolo26-cpu/{audit,replay,statistics,metadata_correction}.json` | YOLO26身份和有限互补，旧融合协议文字需以correction为准 |
| R11 / R12 | `docs/MMD_R11_data_diagnostics.md`、`MMD_R12_V07_execution.md`；`runs/val/mmd-r12-jobs/job-20261127-194144/rt-views/score.json`、`mmd-r12-v07-statistics-20261127.json`；DEIM原Job评分 | 既有RT视图与DEIM Plain/Native，不新增TTA；IR未正式执行，不冒充候选资产 |
| R13 | `docs/MMD_R13_DEIM_independent_research.md`、`MMD_R13_claude_DEIM_research.md`、`MMD_R13_experiment_ledger.md`；`runs/val/mmd-r13-independent/{ledger,statistics,diagnostics,geometry_diagnostics,run_manifest}.json`、`mmd-r13-cpu/` | V08代理54.6562%、48项历史CPU实验、oracle仅上限诊断；现成失败/负例全部保留 |
| RF结案 | `docs/MMD_20261128_V08_delivery_RF_recovery.md`；Final Job `20261128-210723`；Best本页Job | 已完成原生验证复现，R14直接使用新候选，不重开输入根因研究 |

## 9. 本轮交付范围与验收证据

- RF Best完整候选和双评分完成，没有训练、改变输入配方或增加TTA。
- 公共资产索引与保存的V08代理验收完成；没有开展RF融合网格、冻结V09或提交比赛。
- `runs/ops/20261128-r14-preparation/` 保存启动日志、远端资产清单、Best逐文件hash、完整性验收、资产索引生成记录及最终机器状态。
- 本轮后续结束，Astra/Claude/Codex可以从同一公共资产起点开展各自研究；本次没有代为启动这些研究会话。
