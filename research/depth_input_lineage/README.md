# MMD Depth 输入信息保真｜只读谱系审计

2026-12-16 · 本轮只查已归档源码、实验协议和正式汇总回执。未打开数据图像、H600／Test1000 标签或预测，未重算像素统计、推理或评分；未更改训练、FIFO、生产资产、main 或历史裁决。证据分为**运行已核**（有执行/完成回执）、**代码合同**（能确认写法，未必能恢复每次运行参数）和**未落实**（只见提案或缺现场源文件）。

## 结论

**旧 YOLO 早融合确实在读入时丢掉 16 位 Depth 的低八位，也没有独立有效掩码；这不是所有深度路径的共同问题，更不是已证实的不涨分根因。** A3/A4 确实有 Depth stem 梯度和权重变化；RPSB、IRX 本体其实不输入深度；H 原位相对深度和 J 原像素深度都已试过不同于旧高字节管线的处理，但未兑现各自的正式增益。H GPU 的输入与执行身份已追证；仍建议先补数据合同，不重跑旧训练，不主张仅恢复位深即可提分。

## 1. 数据合同：文件事实 ≠ 传感器语义

| 可确认的事实 | 限定范围与出处 |
|---|---|
| 本项目历史档案清点：Train2000 有 **1,851** 组 1920×1080 PNG（Depth 单通道 uint16），**149** 组 640×360 JPEG（Depth 三通道 uint8）。 | 来自[项目自身 R4 清点](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R4_independent_research_codex.md#L123-L130)，不是从外部 AIC 借来的样本统计。与[本校规则转录](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/COMPETITION_REQUIREMENTS.md#L11-L17)的统一 PNG 说明不同。这里不从汇总形状推断两赛事数据字节或标注相同。 |
| 既有 R4 训练侧 PNG72 抽查：原码唯一等级逐图中位 **16,173→68**（右移后）；PNG 的零比例中位 28.44%，JPEG16 的零比例中位 73.59%。R11 另有原 ZIP 只读抽查证实高字节路径。 | [R4](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R4_independent_research_codex.md#L125-L131) / [R11](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R11_data_diagnostics.md#L7-L29)。不混合不同抽样的中位数；不是新统计。 |
| AIC 夏季赛称单通道 uint16 毫米，约 0.3–20m，0 或过小为无效；不能自动套到本校赛。 | [AIC §四](https://www.aicomp.cn/tracks/tracks-1/3700.html)。本项目当前可核证据尚不足以确定公制单位、具体无效码、JPEG 值与 uint16 的映射、相机内外参、同步和逐像素配准。**不得把 JPEG 灰阶反推毫米**，也不能把正值假设解释成精确有效标签。 |

同 stem、尺寸相同及联合增强只能确认数据配对和坐标算子一致；不能证明两传感器原本配准精确。[R47 几何审计](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_Depth_geometry_preflight.md)只把边缘相关和平移作为代理，R46 RGBIR 偏移饱和不是外参观测。没有原图及标定授权，本轮不重跑这类诊断。

## 2. 源文件→张量→模型：按实际分支归属

### YOLO 上游、RGBDT 50 轮、BT1、R5-A：量化和填充值是两个不同问题

- 上游公开基线由[共享 loader](https://github.com/Hongyao-Chen/MMD_baseline/blob/120b08d8f223faafbcfe1e3c078d6097512bf6de/ultralytics/data/multimodal.py#L23-L49)按相同扩展名取三模态，Depth 用 IMREAD_UNCHANGED；PNG uint16 右移 8 位，彩色 JPEG 转灰后沿用原 uint8。主仓[共享 loader](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/data/multimodal.py#L9-L62)沿用该机制；支持 RGB-D 四通道与 RGBIR 六通道，不是“所有模型都读 7 通道”。YOLO [训练归一化](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/models/yolo/detect/train.py#L116-L135)把合成图乘 1/255。按历史中位原码最大 19,999，右移后为 78，规模约 0.306；raw=0 和 1–255 落在同一档，原低字节及这一段内的零标签不可逆混叠。JPEG 则可能用不同量程，归一化数值相等不意味着同一深度。
- 历史可执行 4/7 通道路由按共用几何缩放；主仓[加载 resize](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/data/dataset.py#L321-L353)是 INTER_LINEAR，Mosaic [底板](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/data/augment.py#L644-L660)和 LetterBox [多通道填充](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/data/augment.py#L1638-L1650)采用 114，随机透视/仿射[对各 band 共用矩阵和 114 边值](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/ultralytics/data/augment.py#L1116-L1131)，几何并未显式对深度的无效像素做掩码加权。因而在确实启用相应操作时，0 洞、114 填充和真实边界都可能混出伪值。这是代码层风险，不是实测物体偏差。七通道 HSV 只改 RGB（历史路径为 BGR 存储）；正式推理与训练共用格式。7 通道存在可读同 dtype 的旧 npy 命中路径，`cache=false` 不足以证明每图按新源码解码；若未来改编码，须独立缓存身份，不改旧缓存。
- **运行已核**：[早期七通道 50 轮](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/RUN_ANALYSIS_rgbdt-50epoch-w4-20261120.md#L5-L27)有 cfg/CSV/权重和历史工作区入口，但依赖含未提交改动，不能恢复每图运行时张量；[BT1-A 60 轮](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/BT1_independent_review_codex.md#L14-L41)对得上 7 通道 stem、seed0、1024、batch4、Mosaic 到第 51 轮前、相同几何；其最佳轮相对 RGB −0.200 pp，同为第 60 轮 +0.443 pp，不是单独位深对照。[R5-A 完整回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R5A_complete_review_claude.md#L55-L78) A3 RGB+D（4ch）／A4 RGBIR+Depth（7ch）末轮 Depth 权重范数 .101/.197，存在首步辅助梯度；[该审查](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R5A_complete_review_claude.md#L124-L132)核明高字节问题未在 A3/A4 修复。E300 单模 A3 26.35 vs A0 24.27，A4 23.49，场景区间跨零且稀有类影响较大。梯度非零只排除支路完全没更新，不能证明精度、支路分工或最终有效。
- **未落实**：BT2 固定范围重映射和 [R36 原码对数值 + 独立有效平面](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/research/r36/depth16.py#L1-L29)是合同/参考代码，不是训练出来的分支。R36 已有 [raw 对 hi8](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R36_claude_research.md#L25-L49) 边界读出增量很小；该探针里的 hi8 会保留原码正值掩码并用 bin-center，不能等同于旧 YOLO 实际无掩码输入。旧候选的范围吸附已有负例，不重做。

### RPSB 和 IRX：不要把 RGBIR 负结果算进 Depth

- [RPSB 真实入口](https://github.com/luqie0106/multimodal-object-detection/blob/0e16be8/research/rpsb_train.py#L237-L260)只接收 RGB、IR（及 IR 干预参数），原支路有效性判断是 IR 亮度而非 Depth。实际 RPSB60 母体和其 H A/B 残差是不同资产。
- [IRX Train1400](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/r12-irx-20261213/README.md)与[Train2000 Final50](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/irx-full50-20261214/README.md#L15-L30)真实生效 RGB+IR，后者是 1024×1024、50,000 更新、IRStem、共享空间变换。固定[加载器](https://github.com/luqie0106/multimodal-object-detection/blob/6941e957a4277a6b0d61a2a26bcf4bae9ce569f5/research/ecdet_long_20261211/irx_data.py#L26-L51)检查配对与尺寸、IR 转 RGB，无 Depth 参数。原 ECDet RGB/X 也不因存在 J 插件而变成 Depth-bearing 训练。既有 IR ablation 正负不能裁决 Depth。

### H 系列：原生深度有效率／相对值，运行已证；GPU 输入细节仍有一个缺口

- **H CPU**：[冻结协议](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/mmd-training-gh-20261213/protocol.json#L7-L12)明确原生 16 位 PNG，raw>0 为代理，1024 框映回原图，半开 4×4 格以像素中心归属；格内有效率与正值 log 均值减 ROI 有效 log 中位数，空格置零；JPEG 无票但保留样本。C 只在有效格内置换内容，保持掩码。无先做 8 位缩图的步骤，有意将空间压到 4×4。已存[完成回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/mmd-training-gh-20261213/README.md#L13-L29)使用 1,300 PNG/100 JPEG、18,030 ROI，B−A +.001481，B−C +.000068 AUC，未过门。是区域读出，不是正式 AP。
- **H GPU · 只读追证已核实**：[正式完成回执](../../docs/evidence/mmd-training-gh-20261213/h-gpu/README.md)与封存执行树、A/B 的 `train.json` 一致。复核以天选原运行目录 `runs/research/hdepth-residual-20261213-h1/` 对应的 `source/H_COMMIT` 为准：`d273ab2dcc546a879697167150048a1c5dab7d60`。先在 Mac Git 对象/工作树定位，再对照天选封存源及 [历史身份回执](../../docs/evidence/mmd-training-gh-20261213/h-b-production/complete.json#L10-L22)，不靠提交说明反推代码。这次未访问图像、预测、测试内容或标注。

| 封存证据 | 核对值 |
|---|---|
| `source/research/hdepth/data.py` | `f5effefcce2597ed729d75e0a3ed8fa22ba06d145c46bf28af805b48562dc93d`，Mac、天选、历史登记相同 |
| `source/research/hdepth/residual.py` | `77069869f902df4142e66fc06b9a7a9214bb70053cee90f640e030ab59cdfdc8`，三方相同 |
| `source/research/hdepth/run.py` | `1c1bbe46b8c70ca30164bc460a1edc0dbad8962bd737d9cf6d93a2b306b5067d`，Mac 和天选一致 |
| `A/train.json` | `1ee6e2542c37e599b5c62e346e6612f654600c7588302d1c31e7816646381460` |
| `B/train.json` | `4b7b0bcb6f842e3395c122c01a6f68d3c71a83f577a441e262c24a67ca72387b`，与历史登记相同 |

**实际链条。** `data.py:12–26,73–95` 按 RGB basename 读取 Depth，OpenCV `IMREAD_UNCHANGED`；解码失败或尺寸不等停。只收单通道且解码为 uint16 的 PNG，不做彩色转灰、JPEG 重映射、8 位截取或毫米标定。其他可解码且尺寸一致的格式/位深输出全零 32 路。源代码检查解码 dtype/维度和 PNG 后缀，不像 J 那样检查 IHDR；这不改变对实际代码的结论，但不能声称每图做过 PNG 头审计。

**几何和重采样。** 正常整图跟踪真实 RGB/IR 水平翻转，有配对断言；角裁共享原 C3 `corner_windows`（宽高各取 `ceil(.625×原长)`、同一角），角裁不翻，发现异常即停。RGB/IR 走原生 1024 直接 resize；Depth **不对值场 resize、warp 或插值**。在同一裁翻后的原生栅格，对每轴以 `ceil(i·n/256−.5)`（i=0…256）为半开边界，将原像素中心直分进 256×256 小格，块内每 4×4 小格组成一个 64×64 stride-16 特征 token。这是同坐标系统下按格汇总，并非给原码附加物理配准。实际阶段 98/99 沿用尾段增强，角裁链没有 Mosaic、随机缩放或翻转；原 `SlotCollate` 也不让 MixUp、CopyBlend、多尺度进入本次训练。

**编码和可学习性。** `data.py:26–53` 的有效值代理是原码 >0。每小格保留正码占比；有效小格内容为正码 log 均值减同一 token 所有正码的 log 中位数（偶数取中间两项的 log 均值），空格为 0。分母只计有效像素，空洞和填充没有被当成深度值平均。保持的只是相对原码统计，丢弃绝对尺度、格内空间排列及更高频结构。A/B 共享 16 路有效率；A 的 16 路内容恒零，B 用上述真实内容。冻结 RPSB60 全部母参数与缓冲区；`residual.py:23–32,114–141` 只学习无偏置零初始化的 1×1 投影，写入 stride16 的 P4 特征，BF16 训练投影、FP32 损失。它不能在这个入口点之前学习围绕边缘的空间特征；不能把它称为原码稠密学习。

**实际运行账。** 两臂均为 Train1400 时钟 98/99（700+300 个 batch2），各 2,000 次样本呈现、500 角裁、738 翻转、1,861 次有效率非空（**不是 1,861 张独立图片**），同顺序 SHA `e2834585cc15e7df2f54d168a8660aa47378802cf9b7c2e22166da483d5ab8eb`，零初始化输出差均 0，1,000 optimizer/EMA 步，母体不变，退出 0。B 首步相对内容列更新校验通过，最终 EMA 权重 L2：掩码列 .41409、内容列 .25935；A 内容列维持 0。A/B 历史固定口径 B−A 单模 **+0.004591 pp**，两固定池 **−0.004023 / −0.003678 pp**。因而 H 阴性不能归因于 8 位截断、重采样混洞、内容分支完全无有效更新；不改变原 STOP。仍不能证明 mask 完全代表传感器有效性、原始 RGB–Depth 配准正确，或更高频视觉深度特征无用。

### J：原位 uint16 已进入真实推理，但不是模型训练输入

- [工程实现](https://github.com/luqie0106/multimodal-object-detection/blob/d6dc6b1/research/native_information_r2/execute_j/j_guide.py#L20-L83)以 PNG IHDR 16/灰度判别，不凭 Pillow mode 或像素最大值；原码以 int32 保留，JPEG/其他格式无票。校验同 basename、宽高、方向；在原始栅格读 3×3 正像素至少半窗再取 log 中位数，采样点与四邻点五处任一无票则 Depth 弃权。只改 P3 已有四邻值读取，越界走原双线性 + 零填充；RGB 原生 1024 resize、F₀ 及未修改路径保持，[张量操作](https://github.com/luqie0106/multimodal-object-detection/blob/d6dc6b1/research/native_information_r2/execute_j/j_guide.py#L146-L184)使用 FP32 计算后回原 dtype。不是把原码当标定距离，不涉及训练增强或梯度。
- [实际结果](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/evidence/report.json#L1-L11)为 STOP；[格式和投票账](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/evidence/report.json#L7117-L7135) 647 合格 PNG，53 个 JPEG 无票。J 相对去深度 J−D 的固定三族池 **−0.00818 pp**，95% 场景配对区间 [−0.07645,+0.05730]。这是原位保真条件下该冻结读出未获独立增益的直接证据；去路改变了有效干预剂量，不能说是传感器的普适效用估计，也不能否定更好的训练或配准。

## 3. 纠错优先级（无新实验）

1. **补现成合同，不新增像素统计。** 若能从数据发布方找到本版本合法原始说明，仅核单位、无效码、JPEG 生成方式、RGB–Depth 几何/同步；缺说明就冻结“原始正码与相对变化”的窄语义，不做绝对距离或物理反投影。同步不明、PNG 最小正码和 JPEG 灰色不是同一类问题。
2. **H GPU 只读身份缺口已补，不留重新跑的待办。** 两份封存输入/训练代码及旧汇总回执已核对。仅证实接口和实际观测，不将无数据说明的正值代理说成真实传感器掩码；也不将已知配对算子说成物理配准。
3. **若另有新机制送审**，入口最小契约应为 PNG 原码单独保留、JPEG 独立格式标记或弃权、有效掩码与数值分离、正值池化不以无效值作分母、填充只在掩码上为无效、模态共用几何及原生尺寸身份。识别“原码→早期高字节损伤”用精确数据合同，“空间对齐”用数据方证据，“支路有梯度且新增可用信息”用可区分的对照，“正式泛化”仍靠冻结 AP 和独立确认。当前没有一条证据链能把旧损失直接归因到整体 AP，不建议重开 YOLO 仅换位深、H 粗格、J 或直接投产。

## 4. 后备台账 HIF-DEPTH｜仅保留，不送短训

**机制不是“把 H 改成 16 位”：** H 已读取保真原码、保留有效率且只对有效码聚合。其无法回答的是：**在粗分格并消去 token 中位数之前**，有效深度邻域是否提供可学习的空间信息。可保留高保真原码 + 明确独立 mask + mask 感知重采样 + 可学习局部空间特征作为一个独立备选。输入值/掩码同步做与 RGB/IR 相同的几何变换，但深度重采样按有效权重归一化（无权重返回无效，保留有效覆盖）；首次可学习局部空间表示应发生在不可逆压到 stride16 4×4 手工汇总**之前**，而非给 H 的同一组统计量再加深网络。可比的最小问题仍须以等容量、等位置、同有效性的掩码侧路，并排除局部 RGB 纹理或来源编码捷径；不主张未经确认的绝对尺度或反投影。正式增量必须兑现为预登记 AP 及风险对照，不能用代理高频响应晋级。

**当前不执行。** 编码合同、JPEG 与配准不确定性先列明；尚无独立增量和成本依据，不提交短训，不登记 FIFO，不触碰生产，CSSP/ABC 继续等 DC-R。原方案的所有 STOP 保持不变。
