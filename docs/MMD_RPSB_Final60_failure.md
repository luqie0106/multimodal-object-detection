# RPSB Final60 失效根因诊断

## 结论

Final60 确实改变了 IR patch embedding、语义投影和三个尺度的融合参数；Train1400 前向也确认真实 IR 会显著改变 DINOv3 语义特征。真实 IR 模式下，三个尺度的 gate 在抽查的两张图上均低于 `0.01`，均值范围为 `1.44e-6` 至 `3.22e-5`；送入 RGB 检测器的融合残差只有 RGB 特征范数的 `4.48e-6` 至 `6.47e-5`。置零及打乱模式下，各尺度 gate 均值范围为 `3.84e-7` 至 `3.42e-5`。这足以解释当前端点为什么对 IR 内容几乎不敏感。

把 gate 单独固定到 `0.01`、保持 Final60 参数不变后，残差/RGB 范数升到 `1.1%` 至 `2.7%`，真实 IR 与置零/跨图打乱 IR 的融合特征差异也从 `2e-5` 至 `5e-5` 增至 `0.26%` 至 `0.79%`。同类 top300 预测集合的 Hungarian 匹配从真实 gate 下几乎完全重合，变为 2 至 3 个未匹配候选。这是“学到的 gate 把融合关掉”的直接端点反事实证据；它不能说明 gate 在训练中为何塌缩，也不能证明把 gate 调大能提高 AP。

偏移预测还出现明显退化：两个样本中各尺度采样偏移大量贴住输入坐标系的 ±80px 上限，softmax 采样权重通常几乎全给单个点。该现象与 gate 关闭同时存在，值得纳入下一轮短程机制验证；两张图不足以估计其在 Train1400 的普遍程度。

## 训练与证据绑定

诊断读取天选 Linux 的正式 `rpsb-60` 产物：60 epoch、42,000 次 optimizer 更新、42,000 次 EMA 更新，`complete.json` 退出码为0。Final60 EMA SHA256 为 `9b33d6f1aee407a664c8968e5c04da6a8523bb67d66a095f1f0672af9e752098`；两次特征前向均严格加载这一 EMA，模型状态键无缺失或多余项。训练代码身份中的 RPSB trainer/model、数据和增强源码 hash 均在静态回执中重新核对通过。

正式训练没有保存桥接模块的初始化权重或初始 digest。IR patch embedding 的初始化与 C3 Final100 母体 patch embedding 做了逐张量直接比较，二者完全相同。其他随机初始化层的初始值，是根据正式代码中的 `torch.manual_seed(4702)`、相同模型构建顺序和同一配置在 CPU 上确定性重建的；它们不是从训练 run 自带的 initial checkpoint 读取，未能与 run 内初始 digest 独立比对。`offset.weight`、sampling weight 的 weight/bias、`gate.weight`、以及最终 projection 的 weight/bias 为零初始化；offset bias 是四个方向的 ±0.2，gate bias 初值为2。Final60 gate bias 仍为正，三尺度分别约1.888、1.897、1.740；实际 gate 关闭不能归因于 bias 被训练成大负数，而来自 `gate.weight(joint)` 对当前输入产生的负响应。[RPSB 模块源码](../research/rpsb/model.py)明确了这些初始化和计算路径。

动态特征分析只抽取了两张 Train1400 图，按24张等距候选中的 IR 有效区比例选取低、高两端。输入先经与训练相同的确定性 Resize、IR 堆叠，再转为 `float32 [RGB, IR] 6×1024×1024`。同一两张变换后张量在正式 gate 前向和反事实中重复使用：`00000008.jpg` 的 SHA256 为 `de77adc03f59e6f6b2ba046ddb8dd936c4cf1ad95cbb04543fc4f57b0c003b41`，有效区比例约0.820；`shuming_1256_00000326.png` 的 SHA256 为 `cb71e01d139d97eda6b1b7dee2e9307aa9f1f278167ab22832daaf73378105a9`，有效区比例约0.996。跨图 shuffle 将第二张 IR 送入第一张 RGB，同时保留第一张图的有效区 mask。完整输入 hash 和尺寸记录见 [输入清单](evidence/rpsb_final60_diagnosis/input_hashes.json)。

所有前向仅用 TX 现有 `.r45-envs/ltdetr` 环境、CPU 单线程、nice 19 和 idle I/O；没有初始化 CUDA、训练、评分 Test1000 或计算新 AP。两张常规诊断耗时55.1秒、峰值 RSS 1.51GiB；门控反事实耗时41.1秒、峰值 RSS 1.63GiB。三个阶段的退出码均为0，stderr 为空，memory PSI `avg10` 保持0。

## 参数更新与训练日志

| 模块 | 初始化到 Final60 EMA 的变化 | 解读 |
|---|---:|---|
| IR patch embedding 权重/偏置 | L2 相对变化 1.72% / 0.27% | 参数确实改变；权重初始化与母体直接一致 |
| semantic projection s8/s16/s32 权重 | 65.2%–67.3% | 大幅偏离随机初值，但参数变化本身不证明有效利用 |
| semantic projection s8/s16/s32 偏置 | 68.5%–105.2% | 偏置也明显更新 |
| offset 预测层权重 | 从零到 L2 范数 1.26 / 1.47 / 2.33 | 已训练出非零预测器；动态偏移仍大量饱和 |
| sampling weight 权重 | 从零到 L2 范数 0.94 / 1.29 / 1.91 | 已训练，但两图上的权重熵很低、接近单点选择 |
| gate 权重 | 从零到 L2 范数 0.66 / 0.72 / 1.44 | 参数有更新，实际 gate 输出却在全部抽查位置关闭 |
| 最终残差 projection 权重 | 从零到 L2 范数 2.24 / 2.72 / 3.32 | 参数有更新，gate 乘法压过其输出 |

母体 optimizer 配置给 IR patch 权重 `lr=5e-6, weight_decay=1.25e-4`，patch bias `lr=5e-6, weight_decay=0`；其余 bridge 参数使用默认 `lr=2.5e-4, weight_decay=1.25e-4`，LR 相差50倍。训练器又将二次 quadratic warmup 乘数施加到所有 optimizer groups：前2100步逐步升温，首步实测 patch LR 为 `1.13e-12`、其余 bridge LR 为 `5.67e-11`，到第三个 run epoch 结束已到基准值。Final60 最后 epoch 的 LR 分别为 `2.5e-6` 和 `1.25e-4`。因此只能说 IR patch 在早期受低 LR/二次 warmup 影响；现有证据不能把它外推为全程梯度不足。

`updates.jsonl` 仅记录 patch 参数张量和最终 projection 参数张量是否有非零梯度，以及整个模型的 grad norm，没有逐模块梯度幅值或时间曲线。42,000步中 patch 组在41,999步非零，projection 组在42,000步非零；首步 patch 梯度为零与最终 projection 零初始化相符。全模型 grad norm 从首步31.64到末步44.90，不能代替 IR 模块的梯度幅值证据。不能用“梯度非零”或“参数改变”得出模型有效使用 IR 的结论。

## 特征与融合行为

真实 IR 与常量零 IR 的 DINOv3 语义特征并不相同：两图三层的相对 L2 变化分别约为 `59%–72%` 与 `109%–150%`。经过 semantic projection 后，真实 IR 对零 IR 的相对变化仍有约 `25%–66%`，对跨图 shuffle IR 有约 `36%–71%`。这证明输入 IR 变化能进入语义分支。

但 Final60 gate 近乎关闭。真实IR模式下，两张图的六个尺度/样本均有100%空间位置 `gate≤0.01`、`gate≥0.99` 的比例为0；实际 gate 均值约 `1.44e-6` 至 `3.22e-5`，8×8空间图也未见局部开门区域。真实、置零、shuffle 三种输入下，融合输出相对真实输入的特征 L2 变化最大约 `5.4e-5`。语义分支对输入敏感，但这一信号没有以有意义的幅度抵达 RGB encoder。

| 样本 | 尺度 | learned gate 均值 | 残差/RGB 特征 L2 | 采样权重熵均值 |
|---|---:|---:|---:|---:|
| 00000008.jpg | s8 | 1.46e-5 | 3.85e-5 | 9.64e-9 |
| 00000008.jpg | s16 | 3.22e-5 | 6.47e-5 | 5.32e-6 |
| 00000008.jpg | s32 | 3.36e-6 | 4.48e-6 | 3.20e-4 |
| shuming_1256_00000326.png | s8 | 3.83e-6 | 2.15e-5 | 1.11e-8 |
| shuming_1256_00000326.png | s16 | 1.23e-5 | 3.18e-5 | 7.96e-6 |
| shuming_1256_00000326.png | s32 | 1.44e-6 | 5.10e-6 | 1.14e-4 |

三尺度的偏移以1024网络输入坐标计，采样点各轴 p95 绝对偏移多在79.6–80px，最大值为80px；多数点的每像素 softmax 权重接近0或1，熵接近0。报告保存了每个模式、每尺度 gate/offset/weight/有效区的8×8空间汇总。该两图观察显示偏移层在当前终点多贴边、权重集中，但不足以说明整套训练数据的偏移分布。

投影偏置另作固定本次 offset、weight、gate 的代数分解：`semantic_projection` bias 对 projection weight 项的输出范数约1.8%–2.9%；融合层最终 projection bias 项约占合并 projection 项0.3%–1.1%。有效区 mask 对未加mask采样内容的抑制幅度随图、尺度和模式从约0.03%到63%不等，说明mask确实影响采样内容；由于偏移和权重本身也由完整 IR 特征预测，这些分解是固定实际采样参数下的代数分项，不能解释为独立的因果贡献。无论这些分项各占多少，learned gate 仍将总残差压到极低幅度。

### 单次 gate 反事实

保持 Final60 EMA、RGB/IR输入、projection、offset 和 sampling weight 参数不变，只把融合输出的 gate 固定为 `0.01`。这次只对第一张图 `00000008.jpg` 的 RGB/IR 做预测；第二张图 `shuming_1256_00000326.png` 只作为 shuffle 模式的 IR 来源，不是第二张独立 RGB 干预。各模式的 offset、sampling weight 仍按对应输入正常计算；反事实不做AP或H600评分。

| 第一张图的输入模式 | learned gate 残差/RGB（s8 / s16 / s32） | gate=0.01 残差/RGB（s8 / s16 / s32） |
|---|---:|---:|
| real | 3.85e-5 / 6.47e-5 / 4.48e-6 | 2.245% / 1.666% / 1.144% |
| zero_keepmask | 4.17e-5 / 3.26e-5 / 5.85e-7 | 1.868% / 1.605% / 1.204% |
| shuffle_keepmask | 2.35e-5 / 2.72e-5 / 7.51e-6 | 2.741% / 1.806% / 1.254% |

| top300集合比较 | learned gate | gate=0.01 |
|---|---:|---:|
| real vs zero 同类匹配 | 300/300，300对 IoU≥0.5，均值IoU 0.999994 | 297/300，296对 IoU≥0.5，均值IoU 0.992752 |
| real vs shuffle 同类匹配 | 300/300，300对 IoU≥0.5，均值IoU 0.999992 | 298/300，297对 IoU≥0.5，均值IoU 0.992598 |

real-vs-zero 融合特征相对 L2 在三尺度由 `2.2e-5 / 4.1e-5 / 4.1e-6` 增至 `0.57% / 0.26% / 0.27%`；real-vs-shuffle 由 `3.5e-5 / 5.4e-5 / 8.0e-6` 增至 `0.79% / 0.34% / 0.54%`。

集合匹配先对 `sigmoid(query,class)` 展平分数取 top300，再按类别分别做 Hungarian 最大 IoU 一对一匹配。`matched` 统计每类 `min(left_count,right_count)` 的所有配对，不论其 IoU；IoU≥0.5 数量是另列指标。因而 gate=0.01 时未匹配数是300候选集合里同类数量差产生的未配对候选，而不是 IoU 阈值筛掉的配对。该反事实表明打开微弱 gate 可让 IR 差异进入融合和改变少量候选；它不证明任何AP收益或推荐将 gate 固定为0.01用于生产。

普通 Final60 前向的 query 行级 logits/box RMS 在 shuffle 模式下偶尔明显变大，但 query 顺序不是 permutation-invariant 的检测集合；同一 top300 集合的上述匹配显示真实 gate 下预测框几乎重合。报告不把 raw query 行差异当作检测内容变化。

## 正式消融与导出核查

导出器逐模式设置 `ir_mode`，并在 shuffle 模式传入另一张图的 IR；`off` 整体跳过 bridge，zero/shuffle 则保留真实 IR mask。四份候选文件路径、SHA 均不同，四个 report 均绑定同一 Final60 EMA SHA、600张H600图与各自 mode 名；按 stem 比较时，每一对模式的600张预测列表也都不是逐行完全相同。因此没有发现模式变量错配或候选缓存复用。候选差异只证明导出结果不同，不代表AP变化。

| 模式（H600、NMS70） | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| real IR | 55.93847 | 81.84046 | 58.41937 | 27.12284 | 11.29747 |
| bridge off | 55.92367 | 81.84035 | 58.38931 | 27.12282 | 11.29747 |
| zero IR + real mask | 55.93849 | 81.84046 | 58.41939 | 27.12285 | 11.29747 |
| shuffle IR + real mask | 55.93852 | 81.84047 | 58.41952 | 27.12285 | 11.29747 |

real 相对 off 仅增加 `+0.0148pp mAP`；real 与 zero 的差为 `-0.00002pp`，与 shuffle 的差为 `-0.00005pp`。这与 gate 近乎全关的特征证据一致：当前 Final60 没有显示稳定 IR 内容增益。zero 模式将原始 IR 像素置零后仍经过 ImageNet 标准化与 DINOv3，因此“零IR”不是把 semantic feature 或 projection bias 置零；判断内容依赖需结合 real/zero/shuffle 全路径，而不能把它解释成独立 IR-free 网络。

## 证据边界与后续问题

已证实的是 Final60 EMA 的端点 gate 极低、融合残差微弱、微小固定 gate 干预能够放大 IR 特征响应，以及偏移/权重在两张图上的贴边与集中。尚未证实 gate 在训练过程中何时关闭、是受错位监督、损失尺度、数据增强还是优化动态驱动；updates 日志不含 gate/offset/投影层逐步梯度。零初始化后 projection 先学习、patch 梯度首步为零，不等同于 IR 梯度长期不足。R19 报告提及的约71–72原图像素错位可能影响融合，但本诊断没有测量 Train1400 全集的真实配准误差，也没有证明它是本次 gate 关闭的直接原因。结论限于这一个 RPSB-minimal Final60 端点，不否定全部多模态融合路线。

另已独立核实 R19 的 `00000376.jpg` 原图为640×360；其约71–72原图像素的横向差，经官方1024×1024直接resize后约为114–115输入像素，超过当前逐轴80输入像素上限。这一历史H600单例的范围不足可以确认，但仍不是Train1400偏移分布，也不能证明它引发了本次gate退化。见[单例坐标回执](evidence/rpsb_final60_sampler/r19_resize_boundary.json)及[空间机制复核](MMD_RPSB_Final60_alignment_review.md)。

机器可读回执、参数/特征摘要、逐样本空间图、缓存核查和 SHA 清单在 [诊断证据目录](evidence/rpsb_final60_diagnosis/)；远端完整输出保留于 `/home/luqie/projects/mmd/runs/ops/rpsb-final60-diagnosis-20261208/`。报告涉及的正式模型/训练源码见 [research/rpsb/model.py](../research/rpsb/model.py)、[research/rpsb_train.py](../research/rpsb_train.py) 和 [research/rpsb_post_export.py](../research/rpsb_post_export.py)。
