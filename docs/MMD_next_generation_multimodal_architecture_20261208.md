# MMD 下一代多模态融合架构：以增量信息为目标的条件化设计

日期：2026-12-08。独立科研分支：`research/next-generation-multimodal-20261208`，基于 `fe5783f8467b5d9428b53febd1acaad62f9e1a27`。本文是文献、源码与工程设计研究；**没有执行训练、推理、评分、数值实验或 SSH 任务，没有访问 Test1000，没有修改生产代码**。本文所有新增实验均为 **NOT RUN**，GPU 时间、显存及效果均不得作为验收结果。截止日为 2026-12-27，线上 60.4% 只作为现状，不作为选择超参数的依据。

正式归档：`main` 分支的 `docs/MMD_next_generation_multimodal_architecture_20261208.md`。独立科研提交为 `a09c892ed008c509825c3cde309847ca1ec51b90`；本次只同步报告，未合并科研分支。尚未归档至main的引用报告采用已推送的固定提交链接，避免依赖其他研究的未提交文件。

证据标记：**[项目]** 已有报告/回执；**[源码]** 本次直接阅读的实现；**[论文]** 本次直接阅读的原文；**[推断]** 数学或工程推演；**[假设]** 尚需实验检验。本文所说 P0 是当前 EMA/BN 因果实验，P1 是当前 IR 语义探针，不重开原 P0-A/B/C CPU 诊断。

## 1. 架构决策

**首选是冻结 RGB 母体的 query 分类/质量残差，而不是新一轮密集 RPSB。** 第二选择是在同一接口上加入有“无对应”状态的局部相关性先验；第三选择仅用于排除冻结特征假阴性：独立训练 IR 语义适配器，再接回第一种接口。三者按条件串行选择，不是三项并行训练计划。

| 顺序 | 架构 | 解决的核心不确定性 | 暂不开启的能力 |
|---|---|---|---|
| 1 | 冻结 RGB + query 条件化 IR 分类/质量残差 | IR 是否能在实际候选上纠正类别、排序和定位质量判断 | 新 query、RGB 更新、框移动 |
| 2 | 局部代价体先验 + 稀疏 query 采样 + 无对应状态 | ROI 偏移或采样失败是否掩盖了已有 IR 语义 | 全图配准、全像素光流、无约束大 offset |
| 3 | IR 独立辅助学习 + DINOv3 顶部 LoRA/Adapter | P1 阴性是否只因冻结 RGB 表征不适合热像 | 两套完整 detector 从头联合训练、外部热像预训练 |

相对既有综合报告，新增决策依据有五项：

1. **query 融合减少了需要对齐的位置数量，没有消除对应问题。** DAMSDet 的公开实现仅用框大小缩放 offset，没有硬性限幅，见 §3；不能把“框约束”当作已解决错误采样。
2. **IR 可不用接管框坐标，就改善高 IoU AP。** 对同一组 RGB 框，IR 若能改善类别与质量排序，AP90/95 可以提高；这仍不是几何精度提高，两者必须单独测。
3. **融合拒绝机制与 IR 学习信号必须分离。** 不可靠 IR 应能退出最终预测，但其辅助学习不能一并被 gate 乘到零。
4. **成熟母体与新模块不能盲目共用长历史 EMA。** 继承母体计数可以保护 RGB，却会把新建零初始化头长期平均回零；这会制造“IR 没学会”的新假阴性。
5. **现有 stride-8 IR 图是 stride-16 token 的插值。** 它不凭空产生定位所需的更细边缘。高 IoU 失败不能只靠“加一个高分辨率融合尺度”解决。

## 2. 已完成工作与当前执行的隔离

已完整阅读指定综合报告、`align_20261208` 下 P0-A/P0-B/P0-C/P1-IR/P1-literature 子报告、Final60 alignment review 与 joint production，并核查相关模型、数据和训练源码。原始 JSON/CSV 不重算。历史文献子报告把部分内容标为摘要器读取；本文对实际采用的机制回到原文/官方实现。

| 核查对象 | 已有内容与本研究边界 |
|---|---|
| 最新科研分支 `research/cross-modal-alignment-20261208` | 首次核查本地与 GitHub API 均为 `fe5783f`；交付前本地已推进到 `b53c2fa`（新增P0执行器，非结果报告），已核查提交范围。本文工作树仍固定于原基点；`9661d35` 封存原始研究。P0/P1/P2执行文件继续由执行方维护 |
| `research/rpsb-final60-joint-20261208` | 远端 `0e16be8`，包含 Final60、v2 及修复；不再做 gate/激活/采样权重网格、合成 EPE 复算或强池配方重搜 |
| R19/R23–R27、R46/R47 | 已有 IR 一致性线索、冻结视觉精修失败、定位分布与重打分研究、弱侧路定位反事实。新方案必须包含真实 IR 与同容量 RGB 对照，不能把再次训练 RGB 质量头称为新 IR 机制 |
| `docs/MMD_spatial_query_budget.md` | 做的是 R45 候选预算/Top300 选择诊断，非 decoder 内跨模态融合；不重跑其缓存评分，也不把历史四图准入结果升级为正式结论 |
| `work/r45-joint-production` | `07e47a5` 的 V35–V38/R45 配方与等预算原则直接继承，不重新研究 WBF 权重 |
| `work/route2-r46-11gb-admission` | 本次远端已到 `d2b8960`，比本地旧 ref 更新；报告记录随机初始化 ECDet-X 的 11GB 准入和获批固定终点训练启动。不是本研究可调用的 8GB 资源，也不是已完成的 IR 结果 |

**P0/P1 状态截点。** 用户提供的最新母体重导差值为 0.0pp，本文将其视为最新执行方结论，没有重导复核。因果臂结果与 P1 结果尚未在本研究中验收。已读执行方新建的 `docs/evidence/align_next/p1_ir/PROTOCOL.md`：P1 使用 COCO 预训练 DEIMv2 权重中的冻结 DINOv3 trunk，不使用 MMD detector/STA/IR patch 权重；含等参数 RGB 控制、跨场景 shuffle、1.0/1.25/1.5× ROI 扩张和 Train1400 五折。因此 **ROI 扩张不是新的后续实验**，应先消费其结果。

[项目] 合成相关性可恢复偏移，但不能证明真实热像描述子可匹配；71.5% 局部对应未知，也不能由可靠全局中位 0.5px 推出局部无错位。Final60 与强池结果只否定被测训练/融合形态，不构成独立 IR 塔的性能上界。后文不重复这些统计表。

## 3. 可迁移机制、原始证据与不能迁移的部分

### 3.1 query 级融合：保留两种位置，而不是先强行融合网格

**DAMSDet / DAMS-DETR，Guo 等，ECCV 2024**。[原文](https://arxiv.org/html/2403.00326v2) §3.2–3.4、Table 5；[官方源码](https://github.com/gjj45/DAMSDet/blob/master/ppdet/modeling/transformers/damsdetr_transformer.py)。

- [论文] MCQS 从两模态候选中竞争选择内容 query；MDCA 允许各模态分别采样，再聚合成对象表示。Table 5 的 M3FD mAP：加和式基线 51.6，MCQS 52.3，MDCA 52.5，完整 52.9。**完整模型 AP75=56.0，与基线相同**；该消融支持整体检测改进，不支持“高 IoU 定位必然变好”。
- [源码] `PPMSDeformableAttention.forward` 的位置是 `center + sampling_offsets / num_points * wh * 0.5`；继承类的 `sampling_offsets` 是线性层，权重零初始化、方向性 bias，LR multiplier=0.1。没有 sigmoid/tanh/clamp 将 offset 硬限制在框内。论文所谓约束应理解为**框尺度参数化/搜索先验**，不是严格边界保证。这修正旧文献子报告的“offset 限制在目标框范围内”。
- [推断] 本项目值得借的是目标条件采样与分模态 memory；不直接使用竞争式 query 替换，因为随机 IR 头可能夺走成熟 RGB 的 query 名额。首轮保留全部原生 RGB queries。

**DPDETR，Guo 等，2024 预印本**。[原文](https://arxiv.org/html/2408.06123v1)；[官方损失](https://github.com/gjj45/DPDETR/blob/main/DPDETR-main/ppdet/modeling/losses/detr_loss.py)。

- [论文/源码] 解耦类别、可见光位置、红外位置；损失分别接收 `gt_bbox_vis`、`gt_bbox_ir`，分别匹配/回归。不能用一套 RGB GT 冒充双模态独立框监督。
- [推断] 值得借鉴的是**用于寻找 IR 内容的位置**与**最终 RGB 输出框**解耦。IR 采样中心可以是潜变量；最终框始终在现有标签坐标系。这不要求照搬完整双位置输出头，但也不能声称复现 DPDETR。

### 3.2 梯度失衡：有检测证据，但不能机械“强弱拉平”

**MS-DETR，Xing 等，IEEE TITS 2024，DOI 10.1109/TITS.2024.3450584**。[原文](https://arxiv.org/html/2302.00290) §III-C、Table V/VI、失败案例；[官方 matcher](https://github.com/YinghuiXing/MS-DETR/blob/main/models/dab_deformable_detr/matcher.py)。不要与 Atten4Vis 的同名 MS-DETR 混淆。

- [论文] 保留 visible/thermal/fusion 三条训练输出，选择较优匹配排列后统一实例身份，再用实例匹配代价调整分支损失。KAIST Reasonable-All miss rate：late fusion 7.56 → loosely coupled 6.79 → 加 MBO 6.13；不是 COCO mAP，也不是 MMD 结果。
- [源码] 实例代价先 `detach()`，再对分支维 `softmax(cost)`；**高损失分支获得更大监督权重**。训练损失的权重与推理融合的可靠性权重含义相反，不能共用一个 gate。源码另有 hard/adaptive reweight 选项，本文不宣称所有选项都是论文同一消融。
- [论文] CVC-14 实验使用 visible 标注作训练目标，提供了不依赖完整双框监督的检测先例；作者同时报告严重错位会使采样点落错对象。它不能证明 MMD 小目标可直接共用框监督。
- [推断] 迁移“辅助分支与统一实例身份”，首轮不用三完整 decoder，也不让高代价的疑似错位样本自动获得更大回归权重。

**OGM-GE，Peng 等，CVPR 2022**。[原文](https://arxiv.org/html/2203.15332) §3、Table 1/2/6；[官方实现](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/main/main.py)。

- [论文/源码] 按各模态对真类的预测贡献估计失衡，对占优模态梯度乘系数，再加入高斯扰动改善泛化。CREMA-D concat accuracy 51.7 → OGM 59.0 → OGM-GE 61.9；VGGSound concat 49.1 → 50.6；Adam 也有实验，不能简单说只适用于 SGD。
- [限制] 是音视频任务，不是本项目检测。RGB 冻结时没有待压低的 RGB 梯度；batch 1/2 的类别及目标数剧烈波动也使全局贡献比不稳。AdamW 下近似恒定缩放可能同时缩放一阶/二阶矩而部分抵消。因此不把 OGM-GE 列为第一轮默认组件。

**On Uni-Modal Feature Learning in Supervised Multi-Modal Learning，Du 等，ICML 2023**。[正式出版页](https://proceedings.mlr.press/v202/du23e.html)。本次仅使用已核实的摘要结论：区分单模态特征与依赖配对交互的特征，讨论 UME/UMT。它支持先保住单模态能力的研究动机；本文不引用未精读的表格数值，也不凭它断言 IR 教师必定有效。

### 3.3 相关性应产生“候选与不确定性”，不一定产生一个确定 offset

**RAFT，Teed & Deng，ECCV 2020**。[论文入口](https://arxiv.org/abs/2003.12039)、[官方 `corr.py`](https://github.com/princeton-vl/RAFT/blob/master/core/corr.py)。[源码] 标准实现先计算全位置点积相关矩阵再查局部金字塔；`AlternateCorrBlock` 改为按局部坐标计算相关，官方 README 明确其更省前向显存但可能更慢。**“局部 lookup”不等于“没有全局代价体”**，不能照搬默认 RAFT 后仍按小窗口显存记账。

**SuperGlue，Sarlin 等，CVPR 2020**。[原文](https://arxiv.org/html/1911.11763) §3 optimal matching layer。[论文] 在匹配分配中加入 dustbin，容纳遮挡和不可匹配点；其训练依赖单应/位姿/深度生成的真值。本文仅迁移“无对应”这个状态，不迁移全局最优传输、整套网络或其预训练权重。

[推断] 若两个候选热源的匹配分布是双峰，soft-argmax 会把位置平均到两者之间；低熵也可能是背景假峰。MMD 应保留 top-k 模式、有效区与拒绝状态，通过真实对应证据判断；不能把熵小、循环一致或合成 EPE 低任一个当作真实配准证书。

### 3.4 DINOv3 适配：低参数量不等于低激活显存

**DINOv3，Siméoni 等，2025**。[原文](https://arxiv.org/html/2508.10104v1) §4.2；[官方 model card](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md)。[论文] Gram anchoring 约束归一化 patch 的相似度矩阵 `||Xs Xsᵀ − Xteacher Xteacherᵀ||²`，帮助保持密集特征局部结构，同时允许特征坐标旋转。[源码/文档] 公开模型主要来自 LVD-1689M 网络图像与 SAT-493M **RGB** 卫星图；不能把卫星模型称作热红外预训练模型。

**AdaptFormer，Chen 等，NeurIPS 2022**。[原文](https://arxiv.org/html/2205.13535) §3/4、Table 1；[官方 Adapter](https://github.com/ShoufaChen/AdaptFormer/blob/main/models/adapter.py)。[论文] 并行于 FFN 的低维非线性残差，冻结原 ViT。自监督预训练的 Table 1 中，SSv2 全微调 53.97、线性 29.23、AdaptFormer-64 59.02；这说明线性阴性可能来自可读性不足，**不是 DINOv3 跨光谱实验**。[源码] down projection 随机初始化、up projection 为零，初始保持恒等。

**LoRA，Hu 等，ICLR 2022**。[原文](https://arxiv.org/html/2106.09685) §4：`W'=W+(α/r)BA`，A 随机、B 零初始化。原论文为语言模型；迁移到 IR ViT 是本研究假设。DINOv3 的 [QKV 实现](https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/attention.py) 使用融合 `qkv` 线性层并带 RoPE/可选 K-bias mask，不能按三个独立 Linear 的模块名盲插。

[推断] 不对 RGB 与 IR 特征做全图强制 L2/SSIM 相等，不把“删除热像特有信息”当作语义适配。Gram 保护也只能作为可选局部正则：同一 IR 图的冻结教师若本就不适合 IR，强约束会固定其缺陷。首轮不再多加一种损失进行调参。

## 4. 与现有母体的真实接口

[源码] `research/rpsb_train.py:203` 的 ArmDetector 顺序是 RGB backbone → 可选 bridge → hybrid encoder → decoder。RGB/IR 来自同名配对，统一几何增强；输入六通道按 RGB 三通道、IR 三通道拆分，不加入 depth。图像直 Resize 到 1024×1024，标签沿用现有 RGB 坐标约定。

母体采用的 C3 配置快照 `runs/ops/r38-execution/launch-evidence/effective_config.yml` 为 `dinov3_vits16plus`、D=384、patch=16、12 blocks、taps=[5,8,11]；STA/FPN/decoder 宽度256、三尺度8/16/32、300 queries、6 decoder layers、`reg_max=32`、采样点数[3,6,3]。**不能拿官方 DEIMv2-L 默认 224 宽/4层配置估算这个实际母体。** 配置在运行资产中，不把它新增进 Git；落地时仍应核对目标 checkpoint 对应 effective config。

[源码] `research/rpsb/model.py:49` 的三个 IR tap 最初全为 `[B,384,64,64]`，再插值成 128²/64²/32²。RGB 的 STA 有真实卷积空间先验，IR 没有对等的高频支路。`dfine_decoder.py:367–393` 已有渐进边分布、`ref_points_initial`、层间 detach 与 LQE；`deim_criterion.py:111–213` 已有 IoU 目标的 MAL、L1/GIoU 与 FGL/DDF。**新增“质量监督”本身不是创新；增量必须来自新 IR 内容。**

最终 query embedding、边分布和参考点并非 eval 标准返回值；需要在独立研究副本显式暴露只读输出，再挂 sidecar。不能用 postprocessor 的 top300 行号代替原生 query ID：同一个 query 可贡献多个类别行。新分数必须在原生 `[300,12]` 上计算，然后走原有 top300、NMS 和比赛 top100。

## 5. 架构一：冻结 RGB 的 query 分类与质量残差（默认首选）

### 张量流向与初始化

```text
RGB [B,3,H,W] ─ 冻结母体 eval/no_grad ─ qR[B,300,256], zR[B,300,12], bR[B,300,4]
                                               │ detach                    │ 保持 RGB 坐标
IR  [B,3,H,W] ─ 冻结 DINOv3 ─ 最后 tap ─ LN+投影 ─ IR memory s16/s32, d=128
                                               │
                         每个 bR 的扩张窗口 ─ 固定规则取样 ─ query-conditioned attention
                                               │
                                     IR 内容摘要 u[B,300,128] + 无对应概率
                                               │
                   训练独立辅助头 ← gate 之前   └─ 零初始化输出层 → Δz[B,300,12]
最终：z = zR + 有效性权重 · Δz；b = bR
```

- 首轮取最后tap `[B,384,64,64]`，逐位置LN与1×1投影为128维，2×2平均池化得到s32；这两个尺度不声称是独立空间细节。每尺度9×9采样窗口、4 heads，一层宽128的残差模块。窗口中心来自 `bR.detach()`，宽高取预测框扩张1.5倍与64输入px最小窗口的较大者，裁剪到画布；这些是待预注册的起始设计，不是由 H600 优化得到的最佳值。对超窗口响应不承诺可见。
- qR 用于检索，但不给它新增自主分类旁路：例如 `Δz = Wout φ(u)`，qR 仅进入 attention query；不把 `[qR,u]` 无限制拼接给大 MLP 后声称学到了 IR。仍保留同容量 RGB-memory 对照检验容量解释。
- 投影/LN/attention 正常初始化，最终 `Wout,bout=0`；attention附加零value的null候选、初始null logit为0，最终有效性权重取 `1−p(null)`，无有效空间采样时强制权重0。零输出层会使首步上游梯度为零，这是预期；辅助头可在首步获得梯度。**不要同时把 gate 和输出层都置零**。null的统计置信度尚未校准，不能当真实可见性概率。
- 初期冻结整个 RGB detector 的参数、BN buffer 和随机层，采用 `eval()`；仅 `requires_grad=False` 不足以冻结 BN。其母体 checkpoint/EMA 固定，不参与新模块 EMA。IR 初轮也全冻结，允许分时计算 RGB 与 IR，从而不保留两路反向图。

### 训练目标与防止侧路关闭

主目标沿用 MAL 的 IoU 质量类别目标，具体为匹配真类的 `IoU^γ`（现有γ=1.5），IoU来自最终RGB框与现有GT，所有目标 `stop_gradient`。固定框阶段用母体预测与GT生成一次Hungarian匹配，两臂共享身份，不让新分数改变训练分配；这是一项明确的sidecar训练设计，并非完整原trainer复用。MAL提供连续质量信号，不直接估计每个IoU阈值的校准概率，因此AP90/95仍须实测。首轮框不变，L1/GIoU不会训练sidecar，不将它们下降当成IR定位学习。

这里的固定匹配指每个相同增强视图的母体匹配，不能跨不同crop/flip复用框身份。首轮仅采用直Resize与同步flip、保持母体eval输入契约；两臂完全一致，不重复母体的混合增强课程。若以后训练边残差改变了框，必须重新定义/冻结匹配协议，而非沿用失效的缓存分配。

阶段 S0（若启用辅助学习）：只训 §8 的IR辅助头与投影，融合输出层保持零，500步固定终点；阶段 S1：`L = L_MAL + λIR L_IRweak`，起始λIR=0.1，两项各按有效对象/图像数归一化。首轮建议新模块AdamW、LR=1e-4、weight decay=1e-4、前100步warmup，固定终点；只是可证伪起始配方，不从P0母体组学习率推导。无辅助头的匹配对照在确需解释梯度抑制时才添加，不做λ网格。辅助头不输入RGB q/特征、不经过最终有效性gate。S1首轮不做RGB modality dropout。

**关键区别：**可靠性门可以对一张图关闭 IR 输出；IR 辅助目标仍可在可用区域学习。这比给 gate 设置强制下限更合理，后者会把错误热像持续注入正确 RGB 预测。[假设] 若独立 IR 能学而融合仍不用，瓶颈才转向信息路由；若独立辅助目标本身不能在留出场景泛化，调 gate 不会补出信息。

[推断] 对 `y=yR+g·W·hIR`，忽略gate自身导数时，融合损失传给IR的梯度含 `g·Wᵀ·∂L/∂y`；g接近零或W初始为零都会压低上游学习信号。加上 `λIR L_IRweak` 后，辅助项不含g，即使最终输出选择拒绝IR，独立语义头仍能学习。该推导说明训练通路，不能从“梯度非零”推断检测有效；null全选仍是可能的局部最优，须由E1反事实结果判定，不能单靠熵正则强迫它接纳噪声。

### 如何逐步开放高 IoU 定位

只在分类/质量版证明 IR 增量后，新增四边分布残差 `Δℓ ∈ R[B,300,4,33]`，以零初始化加到母体最终 FDR logits 上，经原有 support/integral/reference 转换得到框；不另造不兼容的 cxcywh 回归头。MAL、L1/GIoU、FGL 仍对 RGB GT，所有 RGB 参数固定。需要同步更新质量预测对应的最终框，不能继续使用旧框 IoU 的监督。DDF 若仍蒸馏母体的错误边分布可能压制纠偏，首轮边残差仅使用明确对应的 FGL 与几何损失，不宣称完整复用原六层训练配方。

该扩展的关键假设是 IR 内容能判断 RGB 边误差，**热目标轮廓不是 RGB 标注边界**。若只有 AP 排序改善而几何指标不变，保留 score-only，不强行开放坐标。若原300 queries 在强池共同错误目标处没有候选，架构一无法创造它；这属于后续独立 IR proposal 的另一项投资，当前不默认增加 query 数。

工程改动：研究副本增加decoder最终表示返回、sidecar、损失/导出模式；训练器用独立生命周期，不改生产入口。保留“无效区不泄漏投影bias”的语义，但现有 `IR>8/255` 是有效区启发式，可能排掉合法冷暗像素；不把低温等于无效当物理事实，先沿用匹配控制并记录此限制。工作量估计1–2天，包括导出等价核查，不是完成承诺。

## 6. 架构二：局部相关性先验驱动的 query 采样（有对应证据才启用）

在架构一前加入**显式乘积比较**，替代凭拼接特征直接猜 offset：

`Crq(δ) = <normalize(PR FR(pq)), normalize(PI FI(pq+δ))> / τ`。

RGB与IR相关输入选同层DINOv3 tap，不能把256维STA混合特征与384维IR token直接作余弦。64维投影 `PR,PI` 复制同一初始化，避免两个独立随机基底使初始相关无意义；不把共享初始化当作跨光谱语义已对齐。`pq` 首轮只取query中心。stride16半径4格，即81候选、±64输入px；此时架构一的采样位置也改为同一格点集合，β=0臂严格共享这些位置。选择的是小搜索假设，既不覆盖旧R19全部偏移，也不把80px当作普适正确值。

1. 对无效区域置 mask，附加可学习 null logit。检测输出使用 `1 − p(null)` 控制 IR 残差；null 不带类别内容。**71.5% 原诊断 unknown 不直接当作 null 真值**，因为 unknown 也可能是算法能力不足。
2. 在有匹配信息时，相关性作为attention logits的先验：`a = softmax(qK/√d_head + βC + mask)`，β固定为1、τ固定为0.1；不在H600搜索。s16使用该先验，s32保留架构一内容attention，不伪造其相关证据。对照臂β=0，保留相同参数/位置/训练预算。
3. 不把多峰分布立即平均成单 offset。若做可变形精采样，取2个峰，每峰最多4点，局部残差用 `s·tanh(Δ)` 限制为1个当前尺度特征格；通过置信度加权聚合，仍保留 null。top-k 选择本身不提供连续位置梯度，先固定峰选择，再训练小残差；相关性温度/投影由独立目标训练。
4. 首轮输出仍只修正 score。允许的“IR 找到了别处目标”不意味着应该把 RGB 框移到 IR 热源坐标。

**为何比稠密代价体更值得先试：**计算只围绕待检测对象，母体保持等价，失败能定位为描述子、候选范围或质量路由。反例是背景 query 的 RGB 描述子不含真对象，相关性会抓背景峰；低照度下 RGB 作为检索锚也可能本身失效。此时应转架构三的 IR 语义，而不是继续扩大搜索半径。

训练目标：主检测目标；若有独立核验的可靠局部对应，增加局部匹配交叉熵/offset 损失并使用置信权重。否则只用 IR 自身已知变换的等变性作辅助，明确它仅约束增量、不识别原始跨模态偏移。相位相关/NCC/MIND 的原始结果仅作候选筛选，不能对 unknown 赋零 offset。无真实对应证据时，不能仅凭合成成功升级长训。

工程范围：64维投影、分块局部采样、null/置信度、可选有限精采样；不移植光流训练器或 CUDA 扩展。估计额外1–2天。若架构一固定窗口已经有效且无位移敏感性，跳过架构二。

## 7. 架构三：IR 独立学习与 DINOv3 跨光谱适配（假阴性救援）

这不是直接重训独立 IR detector。先验证**可训练 IR 表征能否胜过相同容量的冻结表征**，再复用架构一融合接口。

`IR → 冻结 patch embed 与 blocks 0…8（no_grad） → blocks 9…11 的 IR 专用 LoRA → LN → IR 区域/图像辅助头 → 冻结 RGB query sidecar`。

- 第一候选：最后3个 blocks 的 Q、V 各 rank4 LoRA，`α/r=1`，B=0，K、RoPE、storage tokens、原权重冻结；D=384 时 LoRA 矩阵约18,432参数（不含任务头）。qkv 使用按输出切片的加性更新，保留 K-bias mask。
- 唯一备选：最后3个 blocks 的 FFN 并行 bottleneck32 Adapter，约73,728矩阵参数；up=0。它增加非线性，比 LoRA 更灵活，也更可能在少量场景上过拟合。**二选一，不同时叠加、不全层网格搜索**。
- RGB 与 IR 可以共享不可变基权重，但 LoRA 只在 IR 调用生效；不能直接把更新 merge 进共享 trunk。优先显式 IR wrapper，避免全局 enable/disable 标志污染 RGB、EMA deepcopy 或缓存。
- patch embed 首轮保持冻结。训练入口 patch embed 虽参数少，却要求梯度穿过全部12层；这正是“仅训 patch 很省显存”的误区。顶部适配可以把早期9层与反向图分开。
- 先以独立 IR 辅助任务训练，再冻结适配器接 query sidecar；这样能区分表征失败与融合失败。RGB 教师只可用于可靠正例的类别软目标，不能把全部背景/全部边界强蒸馏给 IR，否则把 RGB 的共同漏检一并传过去。

若只允许本地官方数据，使用 Train1400，不下载 KAIST/LLVIP/FLIR 或外部热像权重。是否继承当前 DINOv3/COCO 权重的比赛资格与代码许可分别记录，见 §12。**现有 DINOv3 是初始化来源，未被证明是跨光谱语义解。**

“独立 IR 编码器”的真正收益来自独立训练目标和可适配参数，不来自复制同一份冻结权重。复制整套 ViT 而两路都完全冻结，数值上不会自动产生额外能力。若顶部适配仍无增量，赛前停止扩为全量 IR detector；若 IR 确有独立存在性但母体缺 query，才另行论证少量 IR proposals，不把这一工程偷渡进本轮。

## 8. 没有可靠 IR 框时，什么监督成立

| 监督 | 可以监督什么 | 不可宣称的内容/防退化条件 |
|---|---|---|
| 最终融合预测对现有 RGB GT 的检测损失 | 最终 RGB 坐标框与类别，合法且不要求逐模态标注 | 不能据此证明 IR sampling position 是真实对应 |
| GT 类别衍生的 IR 图像级 multi-label / 区域 bag 分类 | 弱语义；用 top-k/log-sum-exp 池化容纳潜在位置，辅助头不输入 RGB 特征 | 一个 RGB 类别不一定在 IR 视野内可见；区域 bag 也未必包含热目标。采用 soft/置信加权正例，遮挡/出有效区/未确认 bag 可忽略，不对未知位置强制检测背景标签 |
| IR 自身平移/裁剪后的一致性，已知内容与 mask 变换 | 相同模态的等变性、边界 mask 行为 | 不能识别原始 RGB↔IR 偏移；不重做已完成随机场 EPE 实验 |
| 可靠同实例的伪对应及弱语义蒸馏 | 少量正例的匹配描述子/类语义 | 由当前模型自证的高置信不是独立真值；跨场景划分、拒绝背景峰，未知只忽略 |
| 同一 IR 的冻结教师局部 Gram 保护（可选） | 防止微调破坏局部关系 | 不能证明热像语义正确；优先局部/采样 token，不能构建全图 N² Gram 后称轻量 |

可执行的最小弱辅助实例：按现有 Train1400 GT 汇总每图12类出现标签，IR token 经独立分类头后对有效位置做固定 top-k 池化，以平滑 BCE 训练；每图而非每 token 计一次正负样本。区域版只用于现有 P1 已显示稳定增量且 ROI 扩张不敏感的对象层，避免再做同一 ROI 探针。该目标允许学习场景背景捷径，故必须按 scene 验证，并比较真实/跨场景 shuffle 和相同结构 RGB control；它是辅助学习工具，不是独立 IR 检测真值。

[推断] 只有“一套 RGB 标注 + 无法对应的 IR”，通常不能唯一识别物理对齐。联合检测损失、循环一致性与热像自监督都可出现错误但自洽的对应。主路线因此先检验预测增量，真正要声称匹配精度时，需针对少量 Train1400 目标建立独立对应核验；不重复全量 P0-B，不要求给全部 IR 重标框。

## 9. 显存、复杂度与 GPU 预算

下列是**手工张量账与调度预留，未在 Mac 或 GPU 做数值实验**。BF16激活按2字节、相关/softmax按FP32保守记；MAC计一次乘加，未换算成厂商 FLOPs。B=1 为新方案起点，H=W=1024，N16=4096，Q=300，d=128，相关通道dc=64。

| 部件 | 公式与1024数量级 | 容易漏算的开销 |
|---|---|---|
| 三个原始 IR taps（现有桥接参照） | `3×N16×384×2`，约9 MiB/B；新架构仅保留最后tap约3MiB/B | 即使冻结也须存返回特征；计算图是否保留决定主要峰值 |
| s16+s32 投影 memory | `(4096+1024)×128×2`，约1.25 MiB/B | 投影、LN中间量、梯度及workspace |
| 架构一全图通道投影 | 最后tap的384→128约0.20G MAC；两个尺度K/V投影约0.17G MAC/B | 不能只报局部attention的12.4M就称全部新增计算量 |
| 架构一局部 attention | `O(BQLKd)`；L=2、K=81，QK/AV约12.4M MAC；全部gather values约11.9 MiB/B | 多heads attention、FP32 softmax与反向，预算按额外0.1–0.4 GiB而非仅12MiB |
| 架构二 query局部相关 | 中心版本 `Q×81×64≈1.56M MAC`；cost约0.093 MiB FP32/B | 相关前的全图投影、gather、精采样；额外0.05–0.3 GiB规划 |
| 若换成稠密 s16 相关 | `N16×81×64≈21.2M MAC`，cost约1.27 MiB/B | `unfold`后通道体约40.5MiB/B；s8同配置约162MiB/B，且梯度更多 |
| RAFT式全对全 | `O(N16² dc)`；仅一个FP32相关矩阵64MiB/B | 金字塔、双向/heads/反向/编码器；不作为本轮默认方案 |
| 顶部LoRA/Adapter | 矩阵分别约0.018M/0.074M参数；Adam+FP32参数/梯度/EMA按约20字节/参数规划 | 省的是参数状态，不是激活；顶部三层仍需反向 |
| 再复制一个完整IR ViT-S+ | 现有28.7M参数的FP32裸权重约110MiB | 若全训练再有梯度、Adam、EMA及12层反向；完整第二 detector 还要encoder/decoder，不建议 |

**已有实测锚点**：[RPSB batch2准入](https://github.com/luqie0106/multimodal-object-detection/blob/fe5783f8467b5d9428b53febd1acaad62f9e1a27/docs/MMD_RPSB_batch2_admission.md) 的1024 BF16峰值 reserved 6054MiB、nvidia-smi 6218MiB，常规更新约0.52–0.54秒；[综合报告](https://github.com/luqie0106/multimodal-object-detection/blob/fe5783f8467b5d9428b53febd1acaad62f9e1a27/docs/MMD_cross_modal_alignment_synthesis_20261208.md) 引用 RGB-only约0.303秒/更新。它们不是新方案的实测速度，且不能用2张/步的速度直接保证1张/步梯度累积的时间。

| 方案 | 1024 batch1 整进程峰值规划区间 | 新增有界实验总 GPU 时间预留 | 工程量 |
|---|---|---|---|
| 一，冻结两塔、只训练sidecar | 2.5–4.5 GiB | 1–2 h，含同容量RGB对照、加载、导出 | 1–2天 |
| 二，增量相关/稀疏精采样 | 3–5 GiB | 另1–2 h，含β=0匹配对照 | 额外1–2天 |
| 三，仅IR顶部适配 | 4–6.5 GiB | 2–3 h，含冻结非线性头对照与接回一次检验 | 2–3天 |

区间是保守规划假设，不是保证落在8GB内。必须在可用时段单进程完成小规模显存准入，测 allocated/reserved/nvidia-smi、最大GT批次和导出；若 reserved超6.5GiB或整机占用超7GiB，先减少同时驻留/启用顶部重计算，仍超限则停止该配置，不自动降低1024。梯度累积2保持每更新2张的名义预算，实际吞吐以 pilot 记账；LN/GN避免把batch1引入新的BN漂移。

推理的主要新增成本仍是一遍IR backbone，参数共享不会免掉这次forward。局部attention便宜也不能等同整个系统免费。若母体原生query或IR特征可按固定输入缓存，训练可降成本；正式部署仍需真实图像前向，报告端到端延迟而非只报融合层耗时。

1280 的patch数6400，线性激活/局部算子相对1024为1.5625倍，全局attention算术项约2.44倍；1536为9216 tokens，对应2.25/5.06倍。Flash/SDPA能节省显式attention矩阵，但不能消除该算术量。旧RPSB batch2已在约6GiB级，不承诺1280 batch2能进8GB；先完成1024证伪，只给获胜架构一次1280 batch1准入。1024以上若没有相同分辨率RGB对照，不能将增益归因于IR。

**总预算建议：**首次决策包最多3 GPU小时；只选一个条件方向，不能把表中所有上限相加自动执行。通过后最多再给3小时做定位扩展/1280和固定强池评价。禁止直接批出60轮×多臂。截止日前至少留出12月23–27日用于冻结、复核与交付；届时仍需靠扩大架构解释负结果，则停止。

## 10. 最小充分、可证伪的实验合同

所有阈值是本报告的建议预注册标准，不能覆盖当前执行方已冻结的 P0/P1/P2。新实验只有在其结果归档后才讨论排期；本研究不启动它们。

### E0：消费现有结论，排除两个新的混杂

先拿到现有 P0 因果臂及 P1 主表/分层/ROI敏感性；不重新提取相同特征。继承 EMA 恢复的筛选门“差≤0.3pp且CI含0”不是统计等价。还应看 raw/EMA 差别，避免极慢EMA仅保存母体、掩盖raw退化。

新模块采用独立状态：固定母体直接使用封存EMA权重，新增head的raw作为第一轮主终点；如果以后给新head做EMA，计数/衰减单独预注册。母体约0.99995的末期衰减若原样套到从零起的新头，1000步后零初态权重仍约95%，足以严重压低新模块响应。[推断] 这是设计上的风险，不是当前P0已经证实的问题。

### E1：候选级 IR 增量，而不是再做 GT 线性探针

**只训练两个匹配臂**：架构一真实IR memory；同结构/同宽度/同预算RGB memory。各最多1000次有效更新（若用S0，额外500步必须两臂对等并记入预算），同起点、样本、训练顺序和优化器规则。母体冻结，不另训RGB continuation。固定终点，不用H600选轮。

最小包固定使用现有P1的fold0作Train1400内部scene验证，其余四fold拟合，不在五fold之间挑最好结果；保留既有duplicate合并规则。架构/阈值冻结后才训练一次全Train1400 sidecar并作H600诊断，该阶段和第二seed若超出首次3小时则属于下一笔有条件预算，不隐含在“1000步很便宜”中。

评估模式：原母体；同容量RGB；IR-head real/off/zero_keepmask/shuffle_keepmask。shuffle donor按scene分离且固定，内容和有效mask控制分开记录。real胜shuffle只说明对错配敏感，必须同时胜原母体及RGB容量控制，才能支持增量。对无IR图/全无效区域，off与母体原生输出必须一致。

主要终点：比赛单模mAP50–95，以及固定框score-only版本的AP90。机制终点：同一原生query/同一RGB框上的类别log-loss、IoU≥.75/.90质量判别与原始候选覆盖不变；这些把排序收益和新增召回分开。AP95因可命中目标少单列区间，不用它一个数字选方案。

晋级规则：real相对母体与等容量RGB的mAP点差均至少+0.2pp；相对母体/容量RGB/shuffle/zero四个预定mAP对比采用scene配对bootstrap的98.75%区间（Bonferroni家族95%），下界均>0才晋级。若区间仍宽，标“未定”，赛前不升级长训；不以真实和zero不分的结果声称IR内容有效。AP90、AP95作为定位保护指标，点差均不负，且不得把CI含0称作无损保证。正式投入前仅对获胜臂和RGB容量控制再复核一个seed；bootstrap不替代训练种子方差。

### E2：只有出现空间失败证据，才检验相关性机制

先复用P1的ROI几何及P0-B既有候选，不重复全量相关性诊断。P1若仅保存池化向量，不能从中恢复局部代价体；只对预登记的少量实例额外提取一次稠密tap，并计入GPU预算。如果需要真实对应核验，固定覆盖高低可靠性和小目标的Train1400实例，不只挑容易匹配的例子报告精度。

最多训练架构二与β=0两个匹配臂，各1000有效更新、同E1划分/优化规则。机制测量包括：在独立可确认对应子集上，匹配精度−覆盖率曲线、top-k是否覆盖真对象、错对象率、null接受/拒绝、短边归一化位置误差；无真值的多数目标报告unknown。只在同实例已知变换上检查增量响应，不重做已有高斯场诊断。

若匹配更好而E1检测增量不成立，结论为“对齐不是收益瓶颈”，关闭架构二；若检测好但对应未改善，称为内容路由收益，不称配准成功。若更多拒绝导致指标好，必须同时报告覆盖率，防止只保留容易样本。

### E3：C情况下的一次假阴性救援

复用现有P1后，比较相同非线性IR辅助头的两臂：冻结DINOv3 vs 顶部rank4 LoRA；损失、bag、数据和训练预算相同。这样将“线性读不出”和“表示需改变”分开；不再次做1.0/1.25/1.5×均值ROI网格。

最多各2000有效更新，使用与E1同一新增参数优化器起始配方；单臂时间上限按总3小时预留加载/导出设定。先判断适配IR是否胜冻结IR的相同非线性头；再冻结表征，用已有P1场景分割和RGB缓存，拟合同一容量的“RGB+适配IR / RGB+冻结IR / 等容量RGB”读出，检测真正条件增量，并做shuffle负控。这些轻量新读出必须在各训练折拟合；不能把一个适配IR头直接与旧RGB线性头比较后称增量。LoRA本身也必须只训练对应训练折，或采用一份预先固定scene留出，不能先训全Train1400再称干净OOF。总3小时不足完成所选协议时停止，不能省略容量控制。通过后只接回架构一一次；否则关闭赛前IR表征扩张，不将其解释成IR信息不存在。

### 高 IoU 与强池共同错误的独立验收

边分布扩展必须同时报告：固定分数只换框、固定框只换分数、完整输出三种干预；同一匹配实例上的中心/四边残差和IoU变化；TP/FP及正确类别变化；小目标/低照度/家族分层。GT-wise最佳IoU覆盖只能作描述，正式召回/AP使用原评分器的一对一规则。

冻结强池的共同错误集由**基线结果**定义，不用新模型结果反向挑样本。旧19路RGB池的20个IoU<.5漏目标不是当前所有强池的同一误差集；更关注既有候选在.75/.90阈值下的共同定位或排序错误。所有目标均保留，不通过删去困难场景制造正效应。

仅获胜候选进入四个预定上下文：V35/V36/V37的R45 dual22池采用新候选weight2 vs 同母体RGB weight2；V38 dual44池以相同家族预算替换C3槽。固定NMS、WBF、OOF头和Top100，不搜索权重。V36 dual22预先定为主上下文，四池全部报告；至少两个上下文方向一致且主上下文配对95%区间下界>0才考虑生产，不能事后换主上下文。含Full生产配方不作为H600留出结论。

**评价边界：**P1用未在MMD上训练的特征，scene折更接近干净的探针验证；架构一的RGB母体已见过Train1400标签，即使sidecar按scene留出，仍只是条件于该母体的头泛化测试，不能称完整模型独立留出。H600历史反复选型及Train/H600共享场景风险继续披露。候选冻结后只作一次H600诊断；不接触Test1000、不用线上分数改设计。

## 11. P0/P1 决策树

```mermaid
flowchart TD
    R[接收现有 P0/P1 完整回执] --> P{P0 能建立可靠短训控制?}
    P -->|否 D| D[停止母体续训与密集融合]
    D --> DF{冻结母体的 off 输出能精确保持?}
    DF -->|否| STOP[停止新检测架构实验]
    DF -->|是 且 P1 有信息| Q[架构一 冻结 RGB query 残差]
    DF -->|是 但 P1 阴性| C[仅一次 IR 表征假阴性救援]
    P -->|是| S{P1 实际信息形态}
    S -->|A 明显增量| Q
    S -->|B 微弱或困难场景| B[架构一 score-only 加拒绝状态]
    S -->|C 无增量但表征或ROI存疑| C
    Q --> F{候选级 IR 增量成立?}
    B --> F
    F -->|是且空间失败证据明确| M[架构二 局部相关性先验]
    F -->|是且已有定位信息| L[有限边分布残差与固定强池验收]
    F -->|否且表征尚有明确疑点| C
    F -->|否且无新疑点| STOP
    C --> T{顶部适配胜冻结非线性对照?}
    T -->|否| STOP
    T -->|是| Q
```

为避免图中循环无限执行：**架构三救援最多一次、接回架构一最多一次**；再次失败就停止。

| 情形 | 最值得执行的下一步 | 明确停止/转换条件 |
|---|---|---|
| A：P1有明显独立语义 | E1；先检验真实预测query上的分类/质量残差。现有P2若已执行，仅复用其结论，不重训同位置注入 | GT-ROI正信号迁移不到实际query，则优先检查候选覆盖/错对象，不能因探针正就批准长训 |
| B：微弱或仅困难场景 | E1的score-only版本，按可推理的图像/匹配可靠性选择性使用IR；困难层规则只在Train1400内冻结 | 子集正向但总体/小目标有害，或训练GT才能知道何时开gate，则不部署；不加新query或强制gate下限 |
| C：阴性但冻结/ROI假阴性未排除 | 先读现有ROI扩张敏感性，再E3；若空间证据明确而语义特征足够，可只做E2的局部核验后决定是否训练 | 不是自动继续RPSB；救援仍无真实vs容量对照增量，关闭赛前IR扩张 |
| D：EMA/BN后短训仍不可靠 | 固定整母体、独立sidecar生命周期；只在P1支持时给E1一次机会 | off不能严格保住母体或新sidecar仍不稳定，就停止新增融合训练；D不自动授权重启60轮 |

强语义、弱定位 → 保留分类/质量残差；弱语义、可匹配空间信息 → 只做有限定位假设验证；两者都未知 → 不以增加参数量代替识别问题。新增 IR 语义即使有效，也可能对已很强的池没有边际收益，后者必须单独通过。

## 12. 来源、许可与复现边界

论文效应来自各自数据集、训练预算和指标；本文未复现这些论文。没有采用外部热像数据或下载权重。DEIMv2/DINOv3现有预训练来源、论文代码许可证、外部预训练比赛资格是三个独立问题；[赛规整理](COMPETITION_REQUIREMENTS.md)禁止扩充外部数据，现有材料未明确豁免所有公开预训练。**新外部IR权重不进入推荐执行路线**，现有初始化的比赛资格沿用项目未决项，不能因LoRA参数少就忽略基座谱系。

本次读取的本地DEIMv2 `LICENSE.md` 将其自有代码/权重限于非商业用途，并要求第三方材料分别遵守原许可；[DINOv3官方许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)有单独的使用、修改、分发和研究署名条款。OGM-GE README说明GPLv3，DAMSDet/DPDETR所查文件头为Apache-2.0；这只记录所读材料，不构成整仓第三方依赖审计。本报告借鉴机制并不包含复制这些实现的决定。

官方源码核查记录（Git blob SHA绑定本次读到的文件；链接指向官方路径，后续执行需再固定commit）：

| 源码 | 本次blob SHA | 用途 |
|---|---|---|
| DAMSDet `damsdetr_transformer.py` | `72327c545e025bffacf8e6426fe6cddaf8e3546f` | 目标框尺度采样、竞争query；无硬性限幅 |
| DAMSDet `deformable_transformer.py` | `aeed81a6bb5b995ed6fe06c678ac94ee30b9c2c6` | 线性offset、方向bias与0.1×LR |
| DPDETR `detr_loss.py` | `a0b337f470daf3daf11b7742632579f43b7651e4` | 独立vis/IR GT依赖 |
| MS-DETR `matcher.py` | `a96194f9557c0fb6fce2fdddd1d0d2715f630bc5` | detached实例代价与分支损失权重 |
| OGM-GE `main.py` | `52ecc5c8772ab282250e83d27d2d5139c43a90af` | 贡献比、梯度调制/噪声 |
| RAFT `core/corr.py` | `0ab821623243280e53ed211558d4b7c6f45f530a` | 全相关与按需相关的区别 |
| AdaptFormer `models/adapter.py` | `9da55739175ada3e5337aa7486f247a9d72ccacf` | 并行adapter的零初始化 |
| DINOv3 `MODEL_CARD.md` / `layers/attention.py` | `2bd45fb07beab1ad5f7a734608e79d5fd8899b42` / `8335b0176fa7ea15808a558fb2c802e06a9bbf9d` | 预训练域、QKV/RoPE接口 |

本地 DEIMv2 来源固定为 `f005f50ce565e63f6c298feccb51901a98c3d035`；读取其 `engine/backbone/dinov3_adapter.py`、`dinov3/vision_transformer.py`、`engine/deim/{dfine_decoder,deim_criterion}.py` 及项目 `research/rpsb/{model,preflight}.py` 的相关契约。不把源码目录存在等同于远端正在运行相同版本。

阅读失败的网页未用于数字结论；UMT明确只用正式摘要，RAFT只使用官方实现/README，其余采用机制读到相应论文正文，关键实现另查官方源。没有把未核实的“DINOv3热像专用成熟方案”列为现成答案。真正待验证的是：**保持RGB能力的条件下，IR是否能提供无法由相同容量RGB模块解释的、最终进入强池的类别/质量/几何增量。**
