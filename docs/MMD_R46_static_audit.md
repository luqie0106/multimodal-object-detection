# R46 RGBIR 静态与历史证据审查

本文件只审查已提交的 RGBIR 模型/训练源码和既有 Round7、Round8 结果。没有加载或修改检查点，也没有重新评分。Round8 的训练原件来自固定提交 `c5d38821f13ded0ac08c649bc61665aa7b8e3095`（`origin/route2-teammate`）；当前冻结源码的三份 SHA 与其训练回执一致。

## 源码事实

- 输入约定为六通道 RGB→IR。RGB 主干仅读取前三通道并在模型内归一化，IR 侧路使用后三通道；训练数据为同名 RGB/IR 配对，几何增强共同作用，光度增强只作用 RGB。[模型胶水](../tools/route2_frozen/deimv2_rgbir_model.py#L43) [融合实现](../tools/route2_frozen/dfine_rgbir.py#L82)
- 三个 IR 尺度分别进入 stride 8/16/32 融合。每个尺度从 IR 金字塔取 4 个点，offset 经 `tanh` 限幅，softmax 加权并使用采样位置的有效区掩码，投影残差经 sigmoid gate 加到 RGB 特征上。[偏移、采样和注入](../tools/route2_frozen/dfine_rgbir.py#L40)
- 初始化保证模型前向起点等于 RGB：输出投影 weight/bias 为零；gate bias 为 2（初始 sigmoid 约 0.881）；offset 与权重预测卷积的 weight 为零，offset bias 采用非同向小偏置以打破采样点对称。[初始化](../tools/route2_frozen/dfine_rgbir.py#L49)
- 零投影会造成**首个反向步的梯度屏蔽**：首步只让投影层得到梯度，IR 金字塔、offset/weight/gate 与 RGB 条件预测路径在投影仍为零时不能收到有效梯度；首次 optimizer step 更新投影后，后续步才打开这些梯度路径。这是有界的一步延迟，不是永久死启动。模型源码注释也记录该机制。[梯度路径说明](../tools/route2_frozen/dfine_rgbir.py#L9) [注入运算](../tools/route2_frozen/dfine_rgbir.py#L63)
- COCO 权重迁移要求所有匹配的非类别张量形状一致，跳过类别头及尺寸派生 buffer，并把 51 个 `fusion.*` state keys 作为新参数；配置将 DINOv3 设为 `finetune=True`。[迁移准入](../tools/route2_frozen/train_deimv2_rgbir.py#L74) [权重迁移](../tools/route2_frozen/train_deimv2_rgbir.py#L116)
- 1280 有效配置的全局 AdamW LR 为 `2.5e-4`、weight decay 为 `1.25e-4`；显式低 LR `6.25e-6` 的两个参数规则只匹配名称中含 `dinov3` 的参数。无衰减规则只匹配含 `sta|encoder|decoder` 且含 `norm|bn|bias` 的参数。新侧路名称以 `fusion.` 开头，因此不匹配任何一个显式规则；按配置全局默认，它应进入默认 LR/decay 路径。这个分组归属是对规则和实际四组回执的推断，训练 provenance 没有保存每个参数名到组的映射，故尚不能将每个 fusion tensor 与具体组逐一核定。证据取自固定提交 `c5d3882` 的 `docs/route2_evidence/round8/effective_config.yml`（190–212行）及 `provenance.json`（58–77行）。
- 四个实际 optimizer groups 的张量计数为 76、99、226、205。第 99 轮回执的 LR 为 `[3.125e-6, 3.125e-6, 1.25e-4, 1.25e-4]`，后两组与 DINOv3 组相差 40 倍，符合全局默认 LR 与显式 DINOv3 LR 的比例。AdamW 的 betas 为 `(0.9, 0.999)`。没有独立 fusion LR；这说明侧路不是明显的低 LR 组，但不能证明它在所有参数上收到了足量有效梯度。证据为同一提交 `docs/route2_evidence/round8/epochs.jsonl` 第100行。
- 训练调用把 `clip_max_norm=0.1` 传给 engine；梯度累积改写使 norm clipping 只在 optimizer 更新边界执行。已保存的训练记录有 loss、LR、EMA 更新数、耗时和显存，但没有梯度范数、clip 前后范数或触发计数，不能从日志判定裁剪是否经常触发或压低了侧路更新。[累积与裁剪边界](../tools/route2_frozen/train_deimv2_rgbir.py#L146) [训练调用和轮次日志](../tools/route2_frozen/train_deimv2_rgbir.py#L235)

## 检查点与既有干预证据

- Round8 Best 是第 79 轮 EMA，Final 是第 100 轮 EMA；两者训练 100 轮、Final 有 8,800 次 EMA 更新。三份 1280 控制（真实 IR、zero、上一张 IR）都绑定各自相同 checkpoint。checkpoint 本体并未在当前工作树，因此此静态审查没有直接读取任一 checkpoint state。[训练身份与控制口径](MMD_Round8_fusion_evaluation.md#L7)
- Best 的 1280 单模 AP50–95 为 55.42，对照 RGB 54.94；AP75/AP90 分别高 1.43/1.51 pp，但 AP95 低 3.72 pp，场景区间 `[-4.60, -0.10]`。同 checkpoint 将 IR 置零/置换后，Best mAP 分别略升至 55.48/55.52，差异区间跨零，支持“Best 输出对 IR 依赖很弱”，不能把 Best 的 RGB 相对提升归为 IR。证据取自固定提交 `c5d3882` 的 `docs/MMD_route2_deimv2l_rgbir_1280_results.md`（60–83行）。
- Final 的真实 IR 相比 zero/prev 单模 mAP 高 1.20/1.71 pp，但不确定区间跨零。固定 V16 add4 下真实 Final 相对 zero/prev 高约 0.275/0.354 pp；Best 相对 zero 仅高约 0.0035 pp。V20 是训练内诊断且没有同向稳定差异。故 Final 使用 IR 的证据强于 Best，影响仍依赖冻结融合体系与检查点，不构成 IR 对 AP 的纯因果份额。[Round8 融合评价](MMD_Round8_fusion_evaluation.md#L67)
- 框级复查发现真实 IR 对 .90 raw coverage 有条件差异：Best 相对 zero 有 37 个真实独有、30 个 zero 独有；Final 为 84/58。真实 IR 也未覆盖全部控制候选，且真实/控制定位残差高度相似；这支持局部候选/排序变化，不支持普遍定位修复。[Round8 框级结果](MMD_Round8_box_information.md#L117)
- Best/Final 的 .95 新覆盖存在互补性（相对 V16 输入池，一次 NMS 后 Best/Final 独有 14/5 个 GT），但现有 add4 的多数 .90 raw 新覆盖在 NMS 或 WBF 几何阶段丢失；Best-V16 的 AP90/AP95 没改善，Final-V16 AP75/AP95 改善而 AP90 下降。结果更像“提案几何、融合坐标与排序共同受限”，不能归因于 IR 侧路单独损害高分辨率定位。[框级留存和独有覆盖](MMD_Round8_box_information.md#L56) [高 IoU add4](MMD_Round8_fusion_evaluation.md#L56)
- 已有 1024 Round7 真实 IR/zero/prev 候选已在 R31/Round8 使用，不应重复导出或再做 IR 置零。R31 在同一 checkpoint/正常 IR 提案上，只把二阶段作证源从真实 IR 换成 zero，RealCredit−ZeroCredit 为 +0.403692 pp，场景区间 `[+0.009818,+0.731045]`；这是 IR 候选作排序证据的有限支持，仍有历史 H600 选择和共享场景局限。[R31 Astra 配对结果](MMD_R31_astra_research.md#L35)

## 判断和未决事项

1. **IR 是否真正被使用：分检查点回答。** Best79 的现有同检查点输入干预没有稳定总体收益，接近不依赖 IR；Final100 的输入扰动会改变单模输出、V16 融合表现和一部分高 IoU 覆盖，说明侧路有实际影响，但强度不稳定，不能等同于稳健语义收益。
2. **明确的训练缺陷：目前没有证据证明有。** 首步梯度延迟是零残差初始化的已知性质，后续可解锁；日志证明训练完整运行 100 轮。需要进一步核实的是侧路参数默认组的成员、权重衰减以及实际更新量。当前唯一明确的配置缺口是缺少 fusion 专属分组/梯度和裁剪遥测，属于可审计性和潜在调参点，不能单凭这一点断言优化器错误。
3. **AP95 下降原因：未识别。** Round8 同配方 RGB 对照不存在，1024/1280 同时改变尺寸、批次划分和偏移上限；Best 的 AP95 明显差于 RGB，但 AP75/AP90 更好。既有证据也看到 IR 控制和 WBF 阶段改变候选几何，无法区分侧路几何误差、候选分数排序、融合影响及训练随机性。
4. **是否值得同架构修复重训：静态证据不足以直接启动。** 先用现有 Best79/Final100 权重测分尺度 offset 饱和、gate、残差范数及参数相对初始化变化；若发现大量边界饱和、残差强度异常或侧路参数实际无更新，再做一次同数据/同分辨率的最小受控重训。训练需加入 RGB 同配方对照或至少明确的侧路参数组与梯度日志，才可检验修复是否有效。
5. **RPSB 预训练 IR 语义塔：可进入有界方案设计，尚非当前证据的必然结论。** R31 的真实 IR 作证和 Round8 Final 的条件 .90 信息表明 IR 可携带增量；Best 未利用而 Final 有限利用，提示现有随机浅层塔学习不稳定的可能性。现有结果还没有证明自监督预训练能改善检测或 AP95，因此应把预训练塔作为下一轮对照臂之一，而非淘汰现架构后的既定方案。

## 证据边界

本审查没有训练、运行模型、访问 Test1000 或读取检查点张量；没有计算参数变化、初始化距离、offset/门控实测分布、采样有效率或残差/RGB 比值。历史候选和 H600 汇总不能补足这些张量级证据。学习率/weight decay 的具体 fusion 参数映射、梯度弱是否发生、offset 饱和是否导致 AP95 下降，均待 R46 动态诊断。
