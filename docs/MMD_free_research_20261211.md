# 自由研究：标签噪声上限与强池剩余误差的可约性（2026-12-11）

本研究只读。没有训练、推理、评分，没有读取 Test1000，也没有修改其他文件。数字均来自所链接的仓库文件；DN 精修结果为用户提供。外部论文只作背景。

## 结论

- 本轮只有一项达到门槛：在 CPU 上用"静止目标的重复标注"测量训练集标签噪声（框抖动、漏标、错类），再把当前强池在 H600 上的定位残差分成"标注噪声"和"模型可约误差"两部分。它不直接涨分。它的价值有两点：决定截止前是否还值得投入高 IoU 几何；为报告提供赛题明确要求的标签噪声定量结果。
- 没有找到第二个机制，既对当前强池有实质预期收益，又不重复已关闭的工作。考察过的方向和否决理由见第 2 节。

## 1. 机制：静止目标重复标注 → 噪声上限与残差分解

### 1.1 针对的已测误差

当前线上最佳代理 V38-dual22-control-ECDet2 的逐阈值 AP（[results.json](evidence/ecdet_fusion_20261210/results.json)）：

| IoU | .50 | .75 | .80 | .85 | .90 | .95 |
|---|---:|---:|---:|---:|---:|---:|
| AP % | 85.23 | 65.18 | 53.95 | 40.87 | 28.86 | 9.81 |

各阈值相对 AP50 的差额加总后，IoU≥.80 四档占 83%。V36+R45Best 的最终输出在 .90 只覆盖 1326/4028 个 GT（32.9%）。原始输入并集中也没有 .90 候选的 GT 有 1749 个，按小/中/大分为 355/994/400（[strong_pool_gap](evidence/strong_pool_gap_20261209/report.json)）。剩余差距的主体是中大目标的严格定位。

这部分误差有多少来自标注本身，至今没有测清。现有证据分成两边。

支持"主要是标注噪声"的证据：

- R5 在 18 对灰度 MAE<1 的近重复图上统计了同类标注框，IoU 中位 .86，≥.75 占 69%，≥.90 只占 36%（n=99，[R5 Claude](MMD_R5_independent_research_claude.md) 第 3 节末）。强池最终 .90 覆盖为 32.9%，已经接近两份标注之间的一致率。作为外部参照，PASCAL VOC 两套专家标注的一致性约 88% mIoU，相当于把每个坐标扰动 4 像素（[Papadopoulos et al., ICCV 2017](https://arxiv.org/abs/1708.02750)）。
- 异构成员彼此的 IoU（.85–.87）高于各自对 GT 的 IoU（.81–.83）（[R10 Claude](MMD_R10_independent_research_claude.md) §5.3）。五个家族的边误差两两相关均值为 .68（[R23 Claude](MMD_R23_claude_research.md)）。ECDet raw 与强池最终框的残差相关为 .70–.77（[complementarity.json](evidence/ecdet_fusion_20261210/complementarity.json)）。
- 未门控的图像边界头 R² 只有 .00144（[路线筛选](MMD_score_route_triage_20261209.md)）。DN 提示框精修使 H600 从 60.54 降到 56.81。
- 方形拉伸让输入的 x 方向分辨率只有 y 方向的 1/1.78（DEIM 系 1024 时 x .533、y .948，见 [R29 Astra](MMD_R29_astra_research.md)），但像素中心误差几乎各向同性。旧 X（1024）中位 |dx|/|dy| 为 1.851/1.842 px，Round8 1280 Best 为 1.764/1.685 px（[localization.json](evidence/round8/box/localization.json)）。误差没有随输入分辨率明显变化。

支持"仍有大量模型可约误差"的证据：

- 用高斯近似粗算：R5 的中位 .86 和 ≥.90 占 36%，对应单份标注每边噪声约为边长的 2.9%–3.5%。旧 X 与 1280 Best 的 GT 最佳框残差中位数对应每边约 5.2%–6.3%。按此计算，标注噪声只占单模每边残差方差的约 20%–45%。强池残差更小，这一比例可能到 60%。R5 样本的 IoU 分布尾部很重，单个高斯不能同时拟合 ≥.75 的 69%，所以这个粗算误差很大。
- 在 H600 上训练过的 Full，在 H600 的 .90 覆盖为 46.9%，干净的旧 X 为 26.8%（[R41](MMD_R41_claude_attribution.md)）。Full 的中位中心误差仍有 1.30/1.17 px。

两边都说得通，先验接近一半对一半。R23 Claude 把它列为决定图像精修上限的最关键未知量。R2B 的 E-C 和 R23 的 F3 都提出过测法，但都没有按足够样本执行。

### 1.2 与已关闭工作的区别

- 最接近的是 R5 Claude 的近重复统计。它只用跨划分、整图 MAE<1 的 18 对图，n=99，没有分尺寸和类别，也没有与强池残差做分解。本方案使用全部 2000 张图的场景内视觉链接，在单个目标的裁片上判定静止。R4-A 已标出 861 张训练图与 H600 场景相连，样本量预计多一个数量级。同一次运行还测漏标和错类。
- R10/R23 的跨家族共享残差无法区分标注噪声和共同模型偏差。本方案用不依赖模型的重复标注直接测前者。
- DAT-02/03 依赖人工判读，至今未执行。本方案全自动，人工只做可选抽查。
- 本方案不改候选、坐标、分数或融合，不属于 R23–R27、R44、LOC-01..10 的固定候选变换。它不涉及教师辅助匹配蒸馏，也不读写高 IoU 候选损失跟踪的资产；结论只作为证据交给用户。

### 1.3 最小实验（预登记协议）

输入均已存在：

- `Train2000.zip` 的标签与原分辨率 RGB。只用于测量标签；H600 图可以参与图对，不构成训练监督。
- 图对：R4-A 场景草稿中的 `visual_links`（`runs/val/mmd-r4a-scene-draft/scene_split.draft.json`，由 [r4a_scene_split.py](../r4a_scene_split.py) 的 `draft_scene_groups` 生成；天选若无副本，用同一函数在 CPU 上重建）。
- 强池：V38-dual22-control-ECDet2 的 H600 最终预测（天选 `runs/ops/ecdet-closeout-fusion-20261210/results/` 下，预测 SHA `bad2f3f7…`）。GT 最佳框与残差接口复用分支 `work/ecdet-closeout-fusion-20261210` 的 `research/ecdet_fusion_20261210/complementarity.py`。
- IoU 与标签读取用 [e05_competition_eval.py](../e05_competition_eval.py)；外向符号的逐边残差定义沿用 [r23_claude_noise.py](../r23_claude_noise.py)。

步骤：

1. 静止判定：对图对 A/B 中 A 的每个 GT，取框外扩 10% 再加 4 px 的区域，在两图的原分辨率灰度上计算。MAE ≤2/255 且 NCC ≥.98 记为静止。另报 MAE ≤1/255 的敏感性结果，不用它挑选结论。
2. 静止 GT 在 B 中按同类 IoU≥.30 做一对一匹配，得到重复标注对。没有同类匹配、但有异类 IoU≥.50 的记为错类；两者都没有的记为漏标。双向统计。IoU>.999 的完全相同对单独计数，用来识别标注工具复制框。
3. 强池残差：H600 每个 GT 取同类最高分且 IoU≥.50 的一对一匹配框，另报 GT 最佳框版本。逐边外向残差按 GT 边长归一化。
4. 按尺寸桶（以中、大为主，小只报告）和 n≥50 的类别计算：用 1.4826×MAD 得到标注噪声 σa=σ(d)/√2 和强池残差 σr，噪声方差份额 s=σa²/σr²。把 d/√2 随机取符号后加到 GT 上，得到完美预测器的覆盖 C*(t)，与强池在 .75/.85/.90/.95 的一对一覆盖比较。逐类给出漏标率 m 和错类率 f。区间用场景组 bootstrap 1000 次。

预先写定的判定：

- 中桶或大桶的静止重复标注对少于 200：记为样本不足并停止，不转人工标注。
- 噪声主导：中、大两桶都满足 C*(.90) 减强池 .90 覆盖 ≤8pp，且 s≥.6。建议截止前不再开新的高 IoU 几何投入，结果写入报告。
- 可约误差主导：两桶差距都 ≥15pp 且 s≤.4。差距值就是高 IoU 路线可追的量化目标，是否继续由用户决定。
- 其余情况记为不确定，归档后停止。
- 精度侧：某类 m≥.15 且当前 AP50 ≥ .9×(1−m)，记为该类 AP50 受漏标约束。主要对象是 sign、light、ball、bicycle，其 AP50 分别为 69.5、79.6、63.2、78.6。这四类在 .50 的最终覆盖都在 90% 以上（ball 24/25），AP50 的损失主要来自排在前面的假阳性。

两个条件分支。只有被同一次运行触发时，才各做一次 CPU 评分，不扫参数：

- B1 类别级系统偏差：某类的逐边或对数尺寸有符号均值，bootstrap 区间不含 0、|均值|≥3%、5 个场景折中至少 4 个同号，才对该类重开 LOC-04，只拟合一个折外常数。最可能的对象是 UAV，其 AP .75/.80/.85/.90 为 73.3/42.8/11.1/3.1。不触发则 LOC-04 维持关闭。
- B2 标注约定混合：bicycle/tricycle 框对骑行者 person 框的包含比，或拥挤 person 的宽高比，出现两个各占 ≥20% 的峰，且强池在少数峰上的 IoU 中位 <.70，才测一条双假设规则：同类第二框取另一种约定，分数乘 0.5。

成本：天选 CPU 约 20–40 分钟（2000 张 RGB 只解码一次，其余只算裁片），脚本约 200 行，不用 GPU。建议人工用约 20 分钟抽看 40 个判为静止的目标对，确认没有运动目标漏进来。

### 1.4 预期价值与风险

- 不直接涨分。若判为噪声主导，可以停止继续消耗 GPU 的高 IoU 几何路线；近几轮 DN 精修（−3.73pp）、R26、R44 解耦、Corners 都没有转正。若判为可约，就给出高 IoU 还能追多少的具体数字。漏标率和错类率可以直接写进报告的标签噪声部分，赛题要求正面处理这一点。
- 主要风险一：静止目标偏向 seat、sign、light、garbage can 和停放的 car，person、animal、uav 较少。比较必须在相同类别内进行，person 和 uav 的结论可能样本不足。
- 主要风险二：同场景图对多半由同一标注者完成，测到的是噪声下限。因此"噪声主导"的结论稳健，"可约"的结论偏乐观。
- 主要风险三：标注工具若沿帧复制框，噪声会被低估，用完全相同对的比例识别。C* 还假设各边噪声独立且对称。

## 2. 未达门槛的方向

| 方向 | 否决依据 |
|---|---|
| DETR 成员改保比例输入或更高分辨率 | 输入的 x/y 分辨率相差 1.78 倍，像素中心误差却几乎相同（1.851/1.842 px）。旧 X 1024 与 1280 Best 的中心误差只差约 5%，且是不同模型。分辨率不是主要约束 |
| Depth 边界信息（ZED 深度与左目 RGB 同源，IR 是独立相机） | RGB-Depth 边缘 NCC 中位约 .053；loader 后零值比例 1080p 27.8%、360p 77.9%；bicycle/uav 框核心有效率中位为 0（[R19](MMD_R19_multimodal_research.md)）。看不到可用的边界信息 |
| 稀有类重复采样（DAT-01） | ball 在 .50 已覆盖 24/25，AP50 的损失来自假阳性排序。H600 只有 25 个 ball，旧池 ball AP 的区间为 [9.6, 37.5]（[R4 Claude](MMD_R4_independent_research_claude.md)），分辨不出合理大小的效应 |
| 低分附加框，对冲多 IoU 阈值 | 旧 V09 池用 GT 删除全部重复框只 +0.274pp（[R16 Sonnet](MMD_R16_sonnet_research.md)），重复的代价确实小。但这是 R44 扩展池加 NMS90 的参数变体，E06 多标签和 INF-17 放宽 NMS 都为负，还要在 H600 上调分数系数。只保留 B2 这一种有证据前提的形式 |
| 噪声鲁棒训练（忽略疑似漏标，或 OA-MIL 类框修正） | 测试标签若带同样的噪声，忽略漏标会增加测试假阳性；随机漏标本身不改变排序。OA-MIL 针对大比例合成框噪声（[Liu et al., ECCV 2022](https://arxiv.org/abs/2207.09697)）。用教师修正训练框又与用户的教师匹配路线重叠。等第 1 节结果再议 |
| 场景或邻帧的标签先验 | LOC-10 为负，INF-20 依赖时序信息和合规确认。同场景记忆已由 Train2000 重训覆盖 |
| 越出图像的 GT 框角 | H600 有 109 个 GT 角点越出图像（[R4 Codex](MMD_R4_independent_research_codex.md)）。本地评分器只检查 cx、cy、w、h 是否在 [0,1]（[e05](../e05_competition_eval.py) `valid_box`），而各成员导出时都裁剪了坐标。影响不超过 2.7% 的 GT，平台规则未知，只作为审阅文档 B3 的补充注记 |

## 3. 来源

- 仓库：[strong_pool_gap 报告](evidence/strong_pool_gap_20261209/report.json)、[ECDet 融合结果](evidence/ecdet_fusion_20261210/results.json)、[Round8 定位残差](evidence/round8/box/localization.json)、[R5 Claude](MMD_R5_independent_research_claude.md)、[R10 Claude](MMD_R10_independent_research_claude.md)、[R23 Claude](MMD_R23_claude_research.md)、[R41](MMD_R41_claude_attribution.md)、[R4 Codex](MMD_R4_independent_research_codex.md)、[R19](MMD_R19_multimodal_research.md)、[路线筛选](MMD_score_route_triage_20261209.md)、[全局台账](MMD_global_research_backlog.md) DAT-01/02/03/07、LOC-04/10、INF-17/20。
- 外部：Papadopoulos et al., *Extreme clicking for efficient object annotation*, ICCV 2017（[arXiv](https://arxiv.org/abs/1708.02750)）；Murrugarra-Llerena et al., *Can We Trust Bounding Box Annotations for Object Detection?*, CVPRW 2022（[PDF](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Murrugarra-Llerena_Can_We_Trust_Bounding_Box_Annotations_for_Object_Detection_CVPRW_2022_paper.pdf)），说明少量标注差异即可显著改变 IoU；Liu et al., *Robust Object Detection With Inaccurate Bounding Boxes*, ECCV 2022（[arXiv](https://arxiv.org/abs/2207.09697)）。外部内容均为转述。
