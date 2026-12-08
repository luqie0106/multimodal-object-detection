# MMD R16 Terra：开放式融合架构独立研究

日期：2026-11-29。独立 Mac CPU 研究；当前正式成绩 V09 56.6%、13/111 为用户提供。H600 56.8599113561% 是 Train1400 检测器的配方代理，不是线上成绩。未读取其他 Agent 的 R16 研究。

## 第一阶段决策（保留原记录；续研结论见文末）

**保留 V09，不冻结 V10、不生成正式提交。** 直接从已有成员候选出发的固定种子关联、加权几何在 H600 得到 56.969129%，相对 V09 +0.109217 pp，但 364 场景 200 次配对 bootstrap 条件区间为 [−0.082390, +0.275874] pp，跨零。移除每个最大场景的点估计仍为正（+0.057915 至 +0.119904 pp），不能弥补历史反复使用 H600 的选择偏差。结果只支持保留一个低成本待复核假设，不支持生产替换，也不预测 58.2% 能否达到。

同一关联改为直接保留最高加权置信度种子，55.447768%，比 V09 −1.412143 pp，比固定种子关联的加权几何 −1.521360 pp。该配对共享聚类、类别、聚类分数及候选输入，但最终根据各自几何后的合法性可能影响提交集合；它说明当前关联策略下的坐标平均明显有价值，而不否定所有硬选择。

## 来源与方法决策

- [WBF 论文](https://arxiv.org/abs/1910.13302) 和 [原始实现](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)：按加权置信度逐框关联不断更新的融合框，再融合坐标。已安装的 ensemble-boxes 用于冻结基线，其上游许可证为 MIT；分发相关代码应保留许可证和版权声明。
- [ProbEn 论文，ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690139.pdf) 以最高分候选为种子关联重叠框，概率合并依赖条件独立和分类概率假设。[原始代码](https://github.com/Jamie725/Multimodal-Object-Detection-via-Probabilistic-Ensembling) 标注 Apache-2.0。此处仅借鉴固定种子关联概念，**没有复制外部实现，也没有实现或复现 ProbEn 的概率分数**；本数据的多个视图和检测器高度相关，不能直接认定其独立或分数已校准，故不在本轮套用概率乘法。
- [ALFA 论文](https://arxiv.org/abs/1907.06067)、[原始代码](https://github.com/IuliiaSaveleva/ALFA) 使用几何与类别分数的凝聚式聚类。本轮没有复现 ALFA；当前候选只有单标签分数，不能直接等同完整类别分布。仓库页面未确认许可证；使用前须核验授权。
- 本研究未下载外部数据、权重或代码；结果使用已有资产。竞赛具体外部算法条款未在本轮独立核实，因此不声称未来移植外部代码一定符合比赛规则。

## 第一阶段输入输出与具体实验

数据：原始 YOLO 十二视图、RT1400、DEIM Native Final、RF Medium Final 的 H600 缓存；Train1400、600 图、4028 GT、364 个代理场景。沿用 V09 成员及权重：YOLO 总 3.5，RT 2、DEIM 2、RF 4，三个异构成员按原契约类内 NMS 0.70。YOLO 视图在生成缓存时已有后处理；RT/DEIM 由公共 loader NMS；RF 在融合前 NMS。未使用 RF Large、Test1000 或正在写入的 DEIMv2 结果。

`runs/val/mmd-r16-terra/research.py` 的 `fixed_seed` 直接输入每图各成员 `Box(category, xywh, confidence)` 和 V09 来源权重。按类将候选以 `source_weight × confidence` 降序排列；选尚未归属的首框为固定种子，将当前所有与该种子 IoU > 0.75 的同类候选一次性归属并移除；直到候选耗尽。不同于 WBF 的动态均值中心关联：种子不移动，已分配候选不会再匹配后续目标。之后：

- **R16-T-MEAN**：坐标按成员加权分数加权平均；簇分数使用加权分数均值 × min(15, 候选数) / 11.5，沿用 V09 的 avg/no-overflow 风格。输出 `Box`；沿用比赛阈值及全类别 top100。
- **R16-T-SEED**：同一关联和分数，仅几何取种子框，是几何消融。
- 成员数计数包含同源重复，不是独立来源数；保留这个既有分数规则是为了让关联对照更接近 V09，不声称已解决同源相关性。关联阈值 .75、模型权重、几何方式在评分前固定，未针对 H600 搜索。第一阶段没有学习、归一化拟合或使用 GT 作为部署特征；第一阶段没有折外模型或 OOF 预测。
- 这是 NMS 种子关联与 WBF 风格坐标/分数组合的研究原型，**不是纯 ProbEn，也不是 ALFA 或全局最优匹配**。由于同源候选可加入、簇数量和具体关联改变，与 V09 的差异不能完全归因于单一关联机制；不能称作严格同簇对照。几何消融在同一固定种子关联下有更清晰的比较。

重建 V09 全量原始成员，逐框等于 `runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400/final-score/predictions/V09.json.gz`，评分五指标与冻结值一致，主评分为 `e05_competition_eval.score_competition`。每图上限100、相同图序与固定12类。原始参考是既有 R15 保存的代理，非线上预测。

## 完整 H600 指标（百分数）

| 实验 | mAP50–95 | AP50 | AP75 | AP90 | AP95 | mAP Δ pp |
|---|---:|---:|---:|---:|---:|---:|
| V09 重建 | 56.859911 | 82.398589 | 60.774461 | 25.553102 | 7.586016 | 0 |
| R16-T-MEAN | 56.969129 | 82.484444 | 60.618539 | 25.778908 | 7.662886 | +0.109217 |
| R16-T-SEED | 55.447768 | 82.406476 | 58.593974 | 21.454376 | 7.915314 | −1.412143 |

MEAN 逐类 mAP50–95 Δ pp：person +0.1037、boat +0.1785、animal +0.1034、seat −0.0156、sign +0.1426、bicycle +0.0741、car +0.2901、ball +0.3192、light −0.1014、garbage can +0.0711、uav −0.0711、tricycle +0.2160。完整逐类 AP 及各 IoU 指标在各评分 JSON；稀有类和少量场景可能使 AP95 特别不稳定。

MEAN 相对 V09 的 200 次场景配对 bootstrap，seed 20261124：mAP +0.109217 pp，95% [−0.082390,+0.275874]，正向比例 85.5%；AP90 +0.225806 pp，95% [−0.026485,+0.713405]；AP95 +0.076870 pp，95% [−0.026116,+0.230233]。最大五场景逐一移除分别 +0.057915、+0.061464、+0.108930、+0.119904、+0.108211 pp。条件区间不是新的盲测或部署成功概率。

## 高精度候选利用与边界

相同最终输出预算，三者均 60000 框；逐图、逐类、对 4028 GT 做最大基数一对一匹配：

| 最终 top100 | IoU .90 | IoU .95 |
|---|---:|---:|
| V09 | 1171 | 410 |
| MEAN | 1189 | 411 |
| SEED | 1110 | 381 |

这是最终输出覆盖，不是 AP，也不是同一组目标身份的逐项改善，不能据此断定单个模块因果。MEAN 的 AP90 和 AP95 点估计略升，但条件区间均跨零，AP75 点估计下降。R15 旧池 raw/NMS/WBF前提交/top100 .95 分别 957/910/413/410，候选量相差甚大，不可将这些差额全归因于坐标平均。旧 raw 池 .50 近乎覆盖所有 GT，现有证据显示严格定位与排序的可用信息值得研究；没有证明本次实际解决了候选误关联、同源重复或排序瓶颈。不存在声称可部署的 Oracle。

## 实验台账、可复现性与资源

| ID | 配置 / 退出码 | 原始预测 / 评分 |
|---|---|---|
| R16-T-V09 | V09 原成员重建，0；逐框及评分断言通过 | `runs/val/mmd-r16-terra/V09.json.gz`；`baseline.json` |
| R16-T-MEAN | 固定种子关联 + 加权平均，0 | `mean.json.gz`；`mean.score.json` |
| R16-T-SEED | 同关联 + 种子几何，0 | `seed.json.gz`；`seed.score.json` |
| R16-T-COVER | 同输出预算最大匹配，0 | `coverage.json`、`diagnose.exit_code.txt` |
| R16-T-STAT | MEAN 与 V09 场景配对200次，0 | `statistics.json`、`statistics.exit_code.txt` |
| 诊断首次启动 | 文件名 `statistics.py` 遮蔽 Python 标准库，退出1，未输出评分 | `diagnose.attempt1.*`；已重命名为 `scene_statistics.py` |
| 诊断第二次启动 | 阈值字典键格式错误，退出1，未输出评分 | `diagnose.attempt2.*`；已修正；第三次退出0 |
| ALFA、ProbEn原法、学习融合 | 未实施；分别受完整类分布、概率独立/校准及 R15 现有结果限制 | 文献分析，不冒称负实验 |

以上相对路径均以项目根目录为基准；每条成功实验的精确配置与逐类分数在 `ledger.json` 和对应 score JSON。命令（会覆盖本目录内同名研究结果，仅在需要回放时使用）：

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/research.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/diagnose.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/scene_statistics.py
```

主进程 wall 68.43s、CPU 67.89s、macOS `ru_maxrss` 891,437,056 bytes；诊断 0.90s、统计 4.49s，峰值分别约145MB、143MB。数值线程环境限制为1，三个进程串行，CUDA不可见；未连接 Windows、未获取 GPU 锁、未启动训练/推理、未修改正式队列依赖。两次失败启动开销未计入上述成功阶段资源。没有远程监控或训练吞吐测量，因此不能声称已实测正式训练完全不受影响；Mac 与 Windows 分离且无远端任务是本轮可确认范围。

## 第一阶段对新模型与后续实验的建议（续研结论见文末）

DEIMv2 完成训练并经独立原生协议核验后，导出已授权的 Train1400/H600 候选，作为新增成员明确类别映射、分数、坐标及预处理，先按照原定 Final 受控基准进行评分；对本关联原型先固定现有阈值与分数规则再做单次受控对照。成员权重和总权重必须事先定义，不能以 Test1000、线上分数或外层标签选择。新增成员会改变相对权重及簇分数，不能直接假设旧参数迁移有效。

鉴于当前 +0.109 pp 小且区间跨零，不建议单为本原型启动额外 GPU 训练或立即上线；现有 DEIMv2 训练完成后的计划验证优先。若另获真正未被历史模型和配方选择使用、按场景隔离的数据，可预先冻结 V09 与该单个 MEAN 配方，仅做一次配对复核，观察总 AP、类别与 AP75/AP90；无稳定且具有实际价值的总 AP 改善则终止。历史 H600 的 OOF 或 bootstrap 不会消除长期选择偏差；若未来使用学习方法，需外层场景隔离、折内完成全部校准与选择，合并 OOF 评分。

---

# 续研：候选图、全局匹配与场景隔离学习

续研回应：第一阶段只覆盖一种关联方式，原先不应作为开放式架构研究充分终止的依据。第一阶段结果、文件和失败记录完整保留；本阶段没有重跑第一阶段实验。新增三个独立输出机制、一个图几何消融及两个图候选场景隔离 OOF 输出。

## 续研决策

**生产继续保留 V09；不把本阶段任何方案冻结为 V10。** 除固定种子关联以外，本次全 H600 实测了逐来源全局匹配、直接候选图消息传播、图上的非簇几何投票，以及对图候选做场景隔离的学习型几何和排序。它们分别触及关联、集合置信度和几何选择，结果尚未超过 V09。这个证据足以停止**本轮这些固定配置和继续在 H600 上调整它们**，不等于证明所有超越 WBF 的架构不可行。

最值得记录的新发现：相同 60000 最终框预算下，图方法在 IoU .95 的一对一最大匹配为 731，V09 为 410；但图方法总 mAP 低 1.461765 pp。并非高精度信息不存在，而是覆盖增加没有转化为稳定 AP。匹配覆盖不考虑分数排序及官方逐阈值贪心匹配，不能把差异直接归因于某一种错误。图输出的 AP95 点估计 +1.162166 pp，95% 条件区间 [−0.501130,+5.105161]，跨零；AP75 下降 2.6722 pp，不能以 AP95 局部点估计作为上线理由。

## 扩展来源、许可与适用性

- [CP-Cluster，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Shen_Confidence_Propagation_Cluster_Unleash_Full_Potential_of_Object_Detectors_CVPR_2022_paper.html)：候选图中弱邻居提供正消息，强邻居提供抑制消息，多轮逐步增加 IoU 阈值。[原作者仓库](https://github.com/shenyi0220/CP-Cluster)明确标注 NVIDIA 专有许可，公开 CPU 实现限于复现实验，其他使用和再分发需联系作者。本研究仅根据公开论文独立编写简化数值原型，没有复制仓库代码；是否可用于比赛或生产仍需核查竞赛规则、许可和相关权利。实验不是作者实现的等价复现，不能对原法整体下结论。
- [Bounding Box Regression With Uncertainty，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.pdf)：以邻框的 IoU 核函数及模型预测的逐边界方差进行投票。当前缓存不含预测方差；本轮保留 IoU 邻域投票思想，以候选分数及来源权重替代精度，属于方差缺失时的自主改造，**不是原 variance voting**。未导入原始代码；若后续使用其实现应另核验许可证与依赖。
- [Bayesian Detector Combination，ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08038.pdf)：以检测器和众包标注的匹配为基础，联合估计标注者边界精度与类别混淆并用于训练检测器；[作者代码](https://github.com/zhiqin1998/bdc)标示 BSD-3-Clause。其来源可靠度和边界差异的思想对异构模型有启发，但论文训练场景与本任务不同；本轮未复现该算法或使用其代码。
- [Dynamic Belief Fusion](https://arxiv.org/abs/2204.02890)：通过各检测器的 precision–recall 关系构建信任并融合证据。该机制可在严格场景隔离内做交叉拟合，不因分数未校准就认为它不可用。本轮没有实现或评价其效果；如实施必须在训练折内估计 PR 和全部融合参数，现有分数不等同校准概率。
- [Learning NMS，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf)：以候选间关系学习去重。本轮使用两个小型质量回归器探索图候选级选择，受其思路启发，但并非论文网络的复现，未引入原网络权重或代码。

未下载或安装外部代码、权重及训练数据；网络检索可用。WBF/ALFA/ProbEn 来源和许可边界保留在第一阶段。外部论文与其代码许可证不能替代比赛规则核验，特别是 CP-Cluster 仓库明确限制。

## 第二阶段预先固定的架构

配置、脚本、日志位于 `runs/val/mmd-r16-terra/phase2/`。`plan.json` 在第二阶段评分前写入，`oof_plan.json` 在 OOF 训练与评分前写入；OOF 是看到图与匹配实验结果后新增的分析，不能称为整个 R16 开始前预注册。所有方法均使用 V09 的 15 路、相同权重和历史成员前置 NMS，未使用 Test1000、RF Large 新成员或正在训练的 DEIMv2。

### T2-MATCH：按来源的一对一全局关联

按固定顺序 RF → DEIM → RT → 12 路 YOLO，对每图每类和每个来源，利用匈牙利算法将该来源候选与当前假设做一次最大基数、再最大总 IoU 匹配；合格 IoU >.75，同一来源每次最多一个候选进入同一假设；未匹配候选形成新假设。来源是逐个串行加入，因此是**每来源的全局二分优化，并非所有来源的联合全局最优**，也对来源顺序敏感。位置及输出分数采用 V09 风格，保证与其他改动相对可比。这是来源约束、全局匹配的局部受控实验，不等同于 ALFA，也不声称来源强制互斥在所有策略中均无价值。

### T2-GRAPH 与 T2-GRAPHVOTE：无 WBF 簇的候选图

直接把每图每类成员候选作为图节点。初始分数为成员置信度乘来源权重再除以 4；两次同步更新，弱邻居条件 IoU>.80，正消息为 `q/(q+1) × (1−s) × max(弱邻居分数)`；负消息分别以 IoU>.60 下的最高分强邻居、IoU>.80 下的最大重叠强邻居抑制，允许同一邻居再次抑制。每次分数限制在 [0,1]。T2-GRAPH 保留节点原框，以更新分数直接进入提交 top100，不执行 WBF 聚类或新增 NMS。此处图可能保留重复预测，且初始分数使用未经概率校准的人工来源系数；这两个实际设计因素都可能影响结果。

T2-GRAPHVOTE 使用完全相同的节点置信度和选择，但每个节点的四边用同类 IoU>.5 的原始邻居做局部核投票，核为 `exp(−(1−IoU)^2/.02)`，乘以原成员分数和来源权重。被其他节点投票使用的候选不会从其自身结果移除；这是重叠邻域几何聚合，而非第一阶段互斥固定种子簇。缺少原论文的逐边方差，不能将其称为方差建模或原算法。

### T2-OOF：学习图节点几何与排序

输入限于已保存的 GRAPH、GRAPHVOTE 和 MATCH 最终 top100，**不使用 WBF 簇**。部署特征为候选分数、类别、坐标、原框与投票框边界差、同类 MATCH 最近重叠及其分数、同类候选邻域密度和最高邻居分数。没有 GT 或目标匹配信息作为部署特征。

按 364 个代理场景的图数、固定规则贪心分为五折，各 120 图，未使用类别或标签分配；所有相同场景只在一折。训练目标分别为原框和投票框在原图内原分数顺序下、十个比赛 IoU 阈值的一对一 TP 指标均值。五折分别训练两个固定 HGB 回归器（60 轮、7 叶、min leaf 200、学习率 .05、L2 10、无 early stopping 或外层模型选择），只用其余场景训练，保存十个模型和各候选合并 OOF 质量预测。原框或投票框按 OOF 两个预测较大者选择（投票框选中 4993/60000）；`oof_geometry` 保留图分数，`oof_rank_geometry` 用估计质量重排。标签仅用于训练目标及评分，训练过程没有使用外层场景标签。`oof_predictions.npz` 保存预测及用于审计的标签，**不能作为部署输入**。

该实验使用原分数顺序构造重复框目标，学习后重排可能改变实际一对一分配；它只验证这个固定近似，不是直接优化全局 AP。候选仅来自现有 top100；模型没有机会恢复被提前截断的其他预测。场景 OOF 只隔离本次拟合，不能消除 H600 上的历史检测器/参数选择偏差。

## 续研完整评分

统一比赛评分器、固定12类及原 conf/top100；百分数，Δ 是相对 V09 的百分点：

| 实验 | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Δ mAP pp |
|---|---:|---:|---:|---:|---:|---:|
| V09 既有复现 | 56.859911 | 82.398589 | 60.774461 | 25.553102 | 7.586016 | 0 |
| T2-MATCH | 56.655160 | 81.919619 | 60.370932 | 25.042967 | 7.618353 | −0.204751 |
| T2-GRAPH | 55.398147 | 81.982900 | 58.102294 | 22.984070 | 8.748182 | −1.461765 |
| T2-GRAPHVOTE | 55.797481 | 81.878700 | 58.690551 | 24.985310 | 8.040315 | −1.062430 |
| T2-OOF 几何选择 | 55.77869 | 81.93532 | 58.75837 | 23.98251 | 8.36274 | −1.08122 |
| T2-OOF 几何＋排序 | 56.144822 | 82.14437 | 59.32417 | 24.09481 | 7.76680 | −0.715089 |

200 次 364 场景配对 bootstrap，seed 20261124：MATCH−V09 为 −0.204751 pp，95% [−0.486149,+0.116648]；GRAPH−V09 为 −1.461765 pp，[−1.921581,−0.768670]；GRAPHVOTE−V09 为 −1.062430 pp，[−1.592032,−0.563922]；OOF 几何＋排序−V09 为 −0.715089 pp，[−1.144399,−0.157696]。条件区间受共同样本和历史研究选择影响。

OOF 几何＋排序相对 GRAPHVOTE +0.347341 pp，区间 [−0.004280,+0.838343]；这两个配置同时改变了部分几何和排名，只能当整体比较。OOF 几何＋排序相对同一 OOF 几何、保留原分数的版本 +0.36613 pp，属于相同几何的排序对照，但依然不超过 V09。OOF 原始分数顺序的目标和最终重排序之间有失配，仍值得作为后续可证伪问题，不可据此说排名问题已解决。

逐类完整数值在各 `*.score.json`。例如 OOF 几何＋排序相对 V09：boat −2.524 pp、garbage can −1.499 pp、tricycle −2.029 pp，animal +0.582 pp；图原框 AP95 的 boat、seat、ball、tricycle 分别 +2.929、+4.136、+4.015、+3.275 pp，类别权重及少数样本使总 AP95 的区间很宽。无需将个别类别改善解释为普遍收益。

### 相同输出预算的严格覆盖

五折结果和覆盖原表 `phase2/fold_coverage.json`，每方案都是 600 图×100 框，同类一对一最大基数匹配：

| 最终输出 | IoU .90 | IoU .95 |
|---|---:|---:|
| V09 | 1171 | 410 |
| MATCH | 1194 | 416 |
| GRAPH | 1592 | 731 |
| GRAPHVOTE | 1339 | 510 |
| OOF 几何 / 几何＋排序 | 1577 | 719 |

GRAPHVOTE 相对 GRAPH 的几何变化使严格覆盖下降，但 AP90 从 22.9841 提高到 24.9853；可见无排序覆盖和 AP 不能互相替代。OOF 两种输出的集合几何相同、仅置信度排序变化，故最大匹配数相同。逐折 mAP 也保存在文件，仅用于诊断；**合并全 H600 的 OOF 预测重新计算的 56.144822% 才是主评分，不是五折 AP 的简单平均**。

## 续研台账、验证与限制

以下所有路径均在 `runs/val/mmd-r16-terra/phase2/`，除 V09 参考在父目录。完成实验退出码均为0：

| 实验 ID | 配置及代码 | 原始预测和评分 |
|---|---|---|
| T2-MATCH | `plan.json`、`study.py`；每来源二分分配 | `match.json.gz`、`match.score.json` |
| T2-GRAPH | 同上；候选消息传播、原框 | `graph.json.gz`、`graph.score.json` |
| T2-GRAPHVOTE | 同上；重叠邻域核投票 | `graphvote.json.gz`、`graphvote.score.json` |
| T2-OOF-GEO | `oof_plan.json`、`oof.py`；场景 OOF 几何选择 | `oof_geometry.json.gz`、`oof_geometry.score.json` |
| T2-OOF-RANK | 同上；合并 OOF 几何＋排序 | `oof_rank_geometry.json.gz`、`oof_rank_geometry.score.json` |
| T2-STATS | 200 次场景配对，`phase2_stats.py` | `phase2_statistics.json`、`stats.exit_code.txt` |
| T2-COVER | 同预算最大匹配及逐折指标，`fold_coverage.py` | `fold_coverage.json`、`fold_coverage.exit_code.txt` |
| T2-CHECK | `check.py` 单来源互斥、关联及图输出契约 | `check.stdout.log`、`check.exit_code.txt` |

各实验完整逐类指标及预测在上述 JSON；总汇总是 `ledger.json`、`oof_ledger.json`，跨阶段索引为 `experiment_ledger.json`。折分组在 `folds.json`，十个逐折模型在 `models/`，逐节点 OOF 预测、fold、标签在 `oof_predictions.npz`。原始日志和各阶段独立退出码随结果保存。

检查脚本第一次退出1（`check.attempt1.*`）：错误地断言三个图节点必须全部通过最终置信度截断，实际节点抑制可使分数低于 cutoff。修正测试预期后检查退出0；算法与已完成评分没有因这一测试修正而变化。该最小合成检查覆盖同源二分约束和图/投票分数一致性，不能替代外部算法的等价验收。

复现命令从项目根目录运行，对应脚本和 `plan.json` 已固定；命令会覆盖第二阶段同名结果，请先自行备份：

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/phase2/study.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/phase2/oof.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/phase2/phase2_stats.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 /Users/hualaiwu/.conda/envs/fusion/bin/python runs/val/mmd-r16-terra/phase2/fold_coverage.py
```

**资源与修正：** `study.py` 单进程、数值线程1、CUDA不可见，耗时60.07s、CPU 58.99s，但峰值 **4,108,091,392 bytes（约3.83 GiB）**；这是实测而非轻量内存。按类构造稠密候选 IoU/邻接矩阵是可能原因，本轮未做内存剖析，不能断言唯一根因。由于与其他研究并行时可能造成压力，已停止重复执行该实现；未来必须先按图分块或稀疏化，并以小样本逐框一致性验证后再扩大。OOF 使用已有输出、无原候选重载，12.92s、峰值约379 MB；统计11.82s、约170 MB，逐折覆盖4.24s、约169 MB。上述均为 Mac 本地串行，无 Windows 接触、无 GPU 锁或 CUDA；没有 Windows 端吞吐测量，因此无法断言训练吞吐未受任何影响。未修改正式训练依赖。

## 本轮终止边界与下一步

对已测试的固定配置停止在 H600 上继续搜索；已有结果不足以生产切换。开放式方法空间并未被穷尽：全类别冲突、经过校准的 DBF/ProbEn、基于训练折来源误差模型的 Bayesian 组合、稀疏图联合排序与去重，均未得到本轮等价验证，不能将本轮负结果外推为这些方向无效。尤其图输出高严格覆盖但低 AP，为“排序/重复竞争能否将高质量候选转成真实 TP”提供了具体后续假设。

优先完成在途 DEIMv2 的独立固定 Final 对照，不为这些后处理结果另启 GPU。若后续存在未被历史选择使用、场景隔离的新数据，预先冻结一种稀疏图节点排序与去重方案：用训练场景拟合可靠度和候选间竞争，在独立场景以同等 top100 比较总 AP、AP75/AP90/AP95 和逐类稳定性；在小规模内验证内存上限与预测等价后再执行。未取得可复现总体收益则终止，不根据 Test1000 或线上分数回调参数。未来接入 DEIMv2 仍须先确认类别映射、候选协议与权重，不能默认当前参数跨模型成立。
