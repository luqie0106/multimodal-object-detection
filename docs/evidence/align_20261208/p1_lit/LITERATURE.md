# P1 文献研究：跨模态空间对应、offset 稳定性与模态失衡

日期 2026-12-08。本文是 P1 文献子任务的返回内容，整理后落盘；**未经我逐篇复核原文**。证据等级：**[原文]** 读到 PDF/HTML 原文；**[摘要器]** 经 WebFetch 摘要器读取，非逐字，数字引用前须回原文核对；**[摘要]** 仅读到摘要/搜索摘要；**[推断]** 为作者推断，非文献明示。

## 0. 名称澄清
- 任务中的 "OAFA" 实为 **Offset-guided Adaptive Feature Alignment**，Chen 等，*Weakly Misalignment-free Adaptive Feature Alignment for UAVs-based Multimodal Object Detection*，CVPR 2024 pp.26836–26845。未找到官方代码。
- **CPFM** = Cross-Modality Proposal-guided Feature Mining，IEEE TMM 2024，arXiv 2308.12111（未配准 RGB-T 行人检测）。
- **MBUDet** = *Misaligned Bimodal UAV Target Detection via Target Offset Label Generation*（Information Fusion）。全文 403，只读到摘要和引用它的论文的描述，**细节无法核实**。
- **MINDflow：搜索无命中**，只命中 MIND 描述子本身。
- 额外发现：**JFRDet**，arXiv 2608.10680v2（2026-12-01）。

## 1. OAFA（CVPR 2024）[原文]
- **算子**：DML 把特征解耦为共享不变特征 F^c（共享参数）与模态特有特征 F^s；**offset 只用不变特征估计**（空间注意力 + 差异特征 + 通道注意力得 φ_c）。ODAF 用 DCNv2：y(p)=Σ w_k·x(p+φ_c+p_k+Δp_k)·Δm_k，φ_c 是残差 offset 的先验。只有 RGB 被 warp，IR 为参考。
- **监督**：**无显式 offset 标注或对齐损失**。L=L_cls+L_reg+L_obj+L_dec；L_dec 是特征解耦损失（CMD 相似项、正交项）加对不变特征挂的**辅助检测头**（推理丢弃），不是 offset 监督。
- **训练**：两阶段。Stage I 50 epoch 只训特征提取+拼接融合（仅检测损失）；Stage II 100 epoch 全模块联合，骨干用 Stage I 初始化。
- **数据/位移**：DroneVehicle，约 35% 框有偏移，**多数 0–15 px**。mAP 阈值文中写 IoU 0.4，可能与他文不可比（待复核）。
- **证据**：基线 76.1；+SOM 76.5；+DML 77.7；+CSOM 78.2；+ODAF 77.8；CSOM+ODAF **不分两阶段 77.3**；完整 79.4。**无 offset 精度指标，无多 seed。**
- **失败条件**：作者自述 ODAF 在无可靠 offset 引导时训练稳定性差；直接联合训练比只加 CSOM 低 0.9。
- **可迁移**：不变特征+辅助检测损失作 offset 输入；先单模态/拼接再对齐的两阶段；offset 作 DCN 残差先验。**证据缺口**：不含 offset 的解耦模块单独 +1.6，约占总增益 3.3 的一半，没有"offset=0 同参数量"对照，不能证明 offset 本身有效。

## 2. CoDAF（arXiv 2506.16737）[原文]
- **算子**：OSA 用 IR 特征出空间注意力，经 DCNv2 对齐 RGB（φ_c 作先验，IR 为参考）；DAFM 为跨模态 2 通道 softmax 门控 + 通道/空间注意力。
- **监督**：检测损失 + **特征级弱自监督**（L_sm=0.3·SSIM+0.5·L1，作用于对齐后 RGB 与 IR 特征之间）+ 注意力稀疏/平滑项 + SID 的 InfoNCE（batch 内负例，图像级，不含空间对应约束）。
- **训练**：未见分阶段；RT-DETR 架构，ResNet-50，AdamW 1e-4，**bs48**，75 epoch，8×3090；67.3M 参数，224.9 GFLOPs。
- **证据**：基线 73.9；+OSA 77.8；+MAGN 77.3；+DACM 75.4；完整 78.6。**无 offset 精度、无位移鲁棒性实验。**
- **论文内部不一致**：正文称 OSA 增益 5.9%，表中为 3.9；λ 在 §III-D 为 0.1、§IV-E 为 0.3。以表为准。
- **可迁移性**：同为 RT-DETR 类 + deformable offset，说明此类设计增益来自整体模块消融，无独立 offset 证据。L_sm 把对齐特征拉向 IR 特征，有塌缩风险（与本项目 gate<0.01 相容，**[推断]**）。InfoNCE 依赖大 batch，不适用；224.9 GFLOPs 不适合 8GB。

## 3. TSFADet（arXiv 2209.13801）[原文]
- **算子**：区域级两阶段（Oriented R-CNN）。配对 RoI 旋转 RoIAlign，差分 φ_d=φ_s−φ_r，三组 FC 预测平移/尺度/角度，把偏差加到 proposal 重池化再融合。
- **监督**：**显式全监督**，真值偏差由两模态**成对标注框**算出，smooth-L1。
- **Modality-Selection**：用评分选标注更好的模态当参考框（RGB 参考 71.57，IR 72.05，随机 72.42，MS 73.06）。Multi-task Jitter：对 sensed proposal 加高斯抖动。
- **数据**：DroneVehicle，位置/尺寸偏 3px 或角度偏 3° 的框超 20%。作者补充了单模态独有目标的标注。
- **证据**：基线 68.62；P 69.49；P+S 70.71；P+S+A 71.13；+MS 72.36；+MJ 72.05；完整 73.06。
- **可迁移性**：**监督范式可借鉴，架构不可搬**（依赖 RoI 池化/proposal，DETR 没有）。是否可用取决于本项目是否有 RGB/IR 各自的框（作者不掌握）。旋转/尺度偏差对天空小目标意义不大。

## 4. AR-CNN（ICCV 2019，arXiv 1901.02645）[原文]
- **算子**：RFA 对 proposal 扩大上下文 RoI，两模态各池化 7×7 拼接，两层 FC 预测 (tx,ty)，在新区域重池化 sensed 特征。
- **监督**：**显式**，KAIST-Paired 重标注（两模态各一个框并配对），t*=(x_s−x_r)/w_r，smooth-L1；RoI jitter σ=0.05。
- **位移**：KAIST 多在 0–10 px；CVC-14 更大（CPFM 统计平均 17.32 px vs KAIST 1.4 px，[摘要器]）。
- **证据**：Table 4（±10 px 四方向 21 种位移）：基线 O=12.94、S45° σ=9.77；加 RFA 后 O=10.90、σ=2.59；+jitter 9.87；+置信融合 8.26。**正文 "σ 降到 1.24" 与 RFA 一行 2.59 不符，1.24 出现在完整模型行，引用以表为准。**
- **可迁移性**：同 TSFADet，需逐模态标注。**可直接借鉴的是评测协议**：在原训练集训练、在人为平移的测试集上画 MR/mAP 曲面，可用于 RPSB 位移鲁棒性对照。

## 5. CPFM（IEEE TMM 2024）[摘要器]
- **算子**：先在融合特征上预测"跨模态 proposal"（外接框），再对每模态用 DCN 挖掘特征：offset 经 **sigmoid 映射到 [0,1] 再按 proposal 尺寸缩放**，各模态回归头输出相对 proposal 的残差。
- **监督**：需逐模态框；proposal 由两模态 GT 外接框监督；SimOTA；DIoU 回归。
- **Homography 增强**：热红外图四角各自随机平移 U[−α,α]（α=10），解单应后整图及 GT 框一起变换。
- **证据**：位移鲁棒性平均 MR 7.49 对比 AR-CNN 的 9.34；零位移有约 0.3–0.6 MR 代价。
- **可迁移**：**offset 以目标尺寸归一化并用 sigmoid 有界**，而非固定像素 tanh ±80；Homography 增强可作合成偏移生成器。

## 6. MBUDet 与 query/目标级融合
- **MBUDet** [摘要]：目标偏移标签监督的目标级对齐，基于 DroneVehicle。全文 403，**无法核实**标签如何生成、损失形式、位移幅度、消融。属显式 offset 标签路线（与 TSFADet、JFRDet 同类）。
- **DAMSDet**（ECCV 2024，arXiv 2403.00326）[摘要器]：MDCA 每层 decoder 用 MLP 迭代细化 4D anchor，**对每个模态独立预测采样 offset 和权重，offset 限制在目标框范围内**；MCQS 让每个 query 来自单一模态。M3FD 消融：基线 mAP 51.6→完整 52.9（+MCQS 52.3，+MDCA 52.5）。**offset 无直接监督、只经检测损失（[推断]）**。局限：极端错位时目标落在参考框外会丢特征。
- **DPDETR**（arXiv 2408.06123）[摘要]：每个目标显式输出类别、可见光位置、红外位置，要求逐模态 GT 框；细节未核实。
- **综合判断**：特征级（OAFA/CoDAF）offset 在稠密图上估计，没有"对齐到谁"的锚点，依赖先验与两阶段；query 级（DAMSDet/DPDETR）每个 query 自带参考框，offset 是以该框为中心的有界残差。DAMSDet 说明 **offset 只受检测损失也能工作，但前提是参考点来自目标级 query、范围有界、box 迭代细化**，这是与 RPSB 的主要结构差异。DEIMv2+冻结 DINOv3 trunk 上是否可行**未验证**。

## 7. 非学习式跨光谱配准
- **MINDflow 未找到。** **MIND**（Heinrich 等，Med Image Anal 2012）[摘要]：基于图像内小块自相似的描述子，对模态间非函数关系稳健，稠密计算，描述子 SSD 作相似性度量。公式未读原文。
- **ECC**：只读二手来源，原论文未读。**NTG**（arXiv 1702.04562）[摘要]：转到梯度域，依赖方向导数的局部线性相关，需离群点剔除。普通 NCC 假设线性相关，可见-热红外常不成立。
- SC3EF（arXiv 2504.12869）、CRFT、GDROS：仅读搜索摘要。
- **[推断]**：这些方法依赖图像结构（边缘、梯度、自相似），**天空小目标场景背景几乎无结构，可能退化**。更适合作离线诊断/伪标签参照，而非在线模块。

## 8. offset 学习稳定化
- **Deformable DETR** [官方代码，论文文本未读]：`sampling_offsets`/`reference_points` 用 **0.1× 学习率**（lr_linear_proj_mult=0.1）；offset 权重置零、bias 按头数均匀分布的方向初始化并按采样点序号放大。
- **Chan 等 Understanding Deformable Alignment in VSR**（AAAI 2021，arXiv 2009.07265）[摘要器]：**offset overflow**（EDVR-L 约 300K 迭代处损失上升、对齐特征变全零）；用 **offset-fidelity loss**（hinge L1，只惩罚超过阈值 t 的偏差，用光流引导）治理，EDVR-L REDS4 +1.727 dB。x、y 的定义为作者据上下文推断。
- **JFRDet**（arXiv 2608.10680）[PDF 部分 + 摘要器]：
  - **合成偏移基准 DVMA**：IR 图组合变换（旋转 15°–30°、各向异性缩放 [0.9,1.1]、平移），保留重叠 IoU∈[0.7,0.8] 的对，产生"几十到几百像素"位移；**变换参数全部记录，每个特征分辨率的精确对应可自动生成**，真值 offset 场归一化到 [−1,1]，越界 mask，双向监督。
  - **CMAA**：1/16 特征上自注意/交叉注意粗匹配，再 1/4、1/8 精匹配，置信度加权最小二乘拟合 2×3 仿射，同一 T 缩放后复用。**AQCG**：用对齐质量与梯度余弦一致性调节检测损失权重。
  - 结果：DVMA 上 69.7 mAP50 / 36.1 mAP50:95；**IR 单模态 S2ANet 61.6/36.0，即 mAP50:95 仅领先 0.1**。输入 480×384，12 epoch，单次结果，Table 4/5 有轻微不一致。
  - **目前读到的唯一位移量级与本项目相当（几十到上百 px）的工作**，思路是"全局粗对应监督 + 低自由度变换"。

## 9. 模态失衡/塌缩 [摘要为主，未读原文]
MBNet（ECCV 2020）、arXiv 2505.22154（base/auxiliary 检测器 + EMA 一致性）、SURE（RGB-Event，每模态单独监督）等。共识只到"常见补救手段：每模态辅助监督、modality dropout/伪退化增强、一致性/EMA、质量感知融合"，**各自在本场景下的效果无已核实证据**。

---

## 跨文献综合

### (1) 对 RPSB 失败机制的佐证与反例
**佐证**
- offset 单靠检测损失难稳定：OAFA 自述 ODAF 无可靠引导训练不稳、不分阶段联合反而更差；Chan 给出 overflow 形态并用外部引导损失缓解。RPSB 的 offset 贴 ±80 边界、softmax 塌缩单点与 overflow 相容（**[推断]**）。
- 采用 offset 的方法都带先验/约束：OAFA/CoDAF 用 φ_c，CPFM 用 sigmoid 限到 proposal 尺度，DAMSDet 限到目标框，Deformable DETR 降 offset 学习率。RPSB 的"tanh ±80 px、4 点、无先验"最宽松。
- **范围错配**：±80 输入 px 在 stride 16 上约 ±5 格、4 个采样点；OAFA/CoDAF 数据位移 0–15 px，而 R19 观测 −115 px，更接近 JFRDet 的量级。DCN 是"局部残差"设计，大位移需要粗对应提供初值（**[推断]**）。

**反例/需谨慎**
- DAMSDet offset 只经检测损失也有稳定增益，但参考点来自目标级 box 且迭代细化，非稠密盲采样。
- 这些论文的"对齐有效"都只是整体 mAP 消融，**没有一篇给出 offset 精度（EPE）**；OAFA 里不含 offset 的 DML 单独 +1.6，CoDAF 的 DAFM 单独 +3.4。**无法由它们推出"offset 学到了对应"**，因此 RPSB 在 H600 上无收益（55.94 vs 55.97）与文献并不矛盾。

### (2) 对合成偏移正控/学习器设计的具体做法
1. 记录变换参数并生成精确对应作监督（JFRDet）：真值 offset 场归一化，越界 mask。
2. **三档监督强度对照**（综合设计建议）：全监督 / 仅检测损失 / 仅 base offset 先验。全监督也恢复不了 → 算子容量或输入问题；全监督可以而仅检测损失不行 → 缺直接监督。
3. 位移扫描评测协议（AR-CNN ±6 px 169 种、±10 px 21 种；OAFA ±15 px）。
4. 难度课程与幅度参考：RoI jitter σ=0.05、CPFM 角点 α=10 px、JFRDet 重叠 IoU [0.7,0.8]；零位移也要测。
5. 成功判据用 EPE 或"落在真值 ±1 stride 内比例"，并设 offset=0 同参数量对照。
6. 非学习式配准作基线/伪标签源，并先检查天空小目标场景是否退化。
7. 大位移需粗对应：加 cost volume 或相位相关得到粗初值再测残差（**[推断]**）。

### (3) 最小改动清单（成本 / 显存 / 证据强度）
| 序 | 改动 | 成本 | 显存 | 证据强度 |
|---|---|---|---|---|
| 1 | offset/gate 参数 0.1× 学习率、零初始化+结构化 bias、记录饱和比例与 gate 均值 | 极低 | 0 | DETR 实践明确；对本问题疗效无直接证据 |
| 2 | 合成位移增强加精确真值（单应/平移） | 低 | 0 | 中（TSFADet MJ +0.7，CPFM 各向改善） |
| 3 | 离线非学习式配准（梯度域 NCC/相位相关/ECC/MIND）作诊断与伪标签 | 低 | 0 | 弱到中，天空场景可能失效 |
| 4 | offset 有界化：范围随目标/stride 归一化并 sigmoid | 低 | 0 | 中（设计来自 CPFM/DAMSDet，无单独消融） |
| 5 | 两阶段：先单模态/拼接，再加对齐 | 中 | 0 | 中（OAFA 单次消融） |
| 6 | IR 分支辅助检测损失 | 中 | 小 | 弱到中（未拆分） |
| 7 | offset-fidelity 式 hinge L1，用 2 或 3 的伪标签引导 | 中 | 小 | 中，但领域为视频超分 |
| 8 | 梯度一致性加权检测损失（AQCG） | 中 | 小 | 弱，单一来源 |
| 9 | decoder 内每 query 双模态独立有界 offset | 高 | 中到大 | 中，需改 DEIMv2 decoder，DPDETR 需逐模态框 |

### (4) 不适用
TSFADet/AR-CNN 的 RoI 对齐（无 proposal、需逐模态框）；CoDAF 整体（224.9 GFLOPs、bs48、塌缩风险）；OAFA 完整解耦网络（8GB 需先核算，且增益主要来自解耦而非对齐）；JFRDet 的 Transformer 全局匹配（训练开销大，本项目偏移是否为全局仿射未知）；CPFM/MBUDet/DPDETR 的目标级双位置输出（需逐模态框并重写检测头）；MIND/ECC/NTG 作在线模块（天空背景无结构）；模态失衡的 EMA/伪退化方案（仅读摘要）。

## 未核实清单
MBUDet 全文、DPDETR、MBNet 细节、模态失衡类正文；CPFM、DAMSDet、Chan、JFRDet 部分内容为摘要器读取，数字引用前须回原文核对；Deformable DETR 论文文本未读（仅官方代码）；MIND 公式、ECC 原文、SC3EF/CRFT/GDROS 原文均未读。
