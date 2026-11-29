# MMD RF-DETR 推理一致性独立技术审查

日期：2026-11-28。对象：RF-DETR Medium，Train1400/H600，RGB，1024，b2/a8，100 epochs。

## 1. 决策摘要

1. **支持暂停以 39.037954% 淘汰 RF-DETR。** 该数值刻画的是当前 `predict` 导出链路，不足以否定已有原生验证约 52% 的模型。
2. **最高优先级根因是输入契约整体改变。** 16:9 保比例输入改成正方形拉伸，同时改变图像采样、DINOv2 PE 网格、窗口形状及 padding/mask。其幅度足以合理解释显著定位退化，甚至解释大部分差距；但尚无实测证明解释全部 13.0407 pp，更不能将贡献全部记到“长宽比”一个变量上。
3. **现有六图方案适合首轮分流，不是完整的原生验证重演。** 它固定同一推理对象和 EMA，比较输入摘要、raw 输出和候选，有很高价值；但没有覆盖训练时实际指标 callback/backend，也没有保存实际输入张量和 loader GT。
4. **一项新的、已量化的遗漏是原生 GT 会裁剪。** 对现有 H600 候选仅改变 GT 裁剪，比赛 AP 从 39.037954% 变为 **39.052871%，增加 0.014917 pp**。这排除了它作为当前主差距的解释，但说明原生评分与直接读 JSON 的 COCOeval 不是同一个证据链。
5. **先接收现有六图结果，再做 CPU 层面的评分闭环；只有出现明确分歧才追加同六图的单变量桥接。** 一旦能作出决策，仅进行一次所选原生路径的 H600 完整确认，不把三路径六图诊断脚本直接扩成三路径 H600。

正式比赛最佳仍为 54.2%。H600 原生 AP、H600 比赛评分和正式比赛成绩不是可直接互换的结果。

## 2. 审查范围与证据等级

### 2.1 本次实际完成

- 静态核对训练适配器、Final/Best 导出器、六图脚本、Windows 启动器及相关评分代码。
- 独立验证本机 RF 源码快照的 **11/11 项固定哈希通过**；版本为 `rfdetr==1.12.1`，commit `f29e2a8bbb7cdcb8920bf74a335062f88a35046d`。
- 补读该固定 commit 的 backbone、prediction core、tensor/mask、变换和指标 callback 源码，临时存于本机工具临时目录。它们是**对应 commit 的源码证据**，没有冒充已核验 Windows 安装文件的逐文件哈希。
- 核对 Final 候选 SHA256、图像数及本地训练日志的最后一轮 EMA 表格；新增一次已有候选的 CPU GT 裁剪诊断。
- 未运行模型前向、CUDA、训练或 Windows/SSH 命令；未操作运行队列。仓库新增本报告，未修改现有脚本。

### 2.2 证据标记

- **[事实]**：本次实际读取/计算得到，或已有实验输出明确记录。
- **[源码]**：对应版本的程序行为；不等于已经完成实机重演。
- **[推断]**：与证据吻合的机制解释，未测量因果贡献。
- **[待验]**：需要最小对照才能排除的假设。

Epoch50 53.6363%、Epoch100 52.0787% 的精确值采用任务所给记录。本机训练 stdout 可独立核对最后一次 `Epoch 100/100` 的 EMA mAP=0.5208、AP50=0.7944、AP75=0.5313，不能从四位小数日志恢复更多精度。本机没有 Final checkpoint 和原始 RGB H600，未做权重实机验证。

## 3. 根因排序

这里按“证据强度与解释能力”排序，不给无依据的概率。

| 优先级 | 假设 | 证据与判断 |
|---|---|---|
| 1 | 输入契约整体错配 | **差异已获源码支持；解释能力强，因果贡献待验。** 非方形验证与方形 predict 覆盖全部 H600。像素几何、采样、PE、窗口和 mask 同时改变。 |
| 2 | 图像重采样/antialias 差异 | **差异有直接源码证据。** native 验证为 torchvision/PIL bilinear antialias；predict 为浮点 Tensor bilinear，默认 `antialias=False`。是输入错配的一部分，不能提前认为微不足道或独占主因。 |
| 3 | EMA/模型构建配置或运行状态恢复不一致 | **已有源码更支持加载正确，实机尚未闭环。** strict 加载和计划中的逐张量检查很有价值；但不能证明非参数配置、训练时内存 EMA 与保存时 EMA、历史指标归属全部一致。 |
| 4 | 原生指标 callback、GT 与评分协议差异 | **实际评分路径确有遗漏；现有证据不支持它解释 13 pp。** 采样/maxDets 的已知回放只改变约 0.1 pp；本次 GT 裁剪只改变 0.014917 pp。实际 backend 的同输入一致性仍需 CPU 验证。 |
| 5 | AMP/FP32 差异 | **确有执行精度差异，尚无主因证据。** 通常不足以独自解释 13 pp，但 two-stage proposal 的离散选择可放大数值扰动，不能只凭经验排除。 |
| 6 | 坐标恢复、类别映射、query-class top-k 或重复裁剪错误 | **源码大体支持正确，未发现确定缺陷。** 共用 postprocessor，原图 H/W 恢复方向正确，0..11 类别契约一致。需用已保存 raw/post 做闭环，而非再加 NMS 或类别平移。 |

### 3.1 形状差异有多大

根据固定源码的整数取整规则，H600 的两种原始尺寸（1920×1080、640×360）均得到以下预期结果，尺寸均写作 **H×W**：

| 层次 | 官方验证 | 当前 predict |
|---|---|---|
| resize 后有效内容 | 750×1333 | 1024×1024 |
| 进入 backbone 的画布 | 768×1344，右/下补齐 | 1024×1024 |
| patch size | 16 | 16 |
| patch 网格 | 48×84 | 64×64 |
| `num_windows=2` 的每窗口网格 | 24×42，共 2×2 窗口 | 32×32，共 2×2 窗口 |
| 像素级 padding mask | 有效区以外为 True | 普通 Tensor 内部包装后全 False |

这是**源码推导的预期形状**，最终以现有六图 hook 实测为准。

正方形变换把原图目标宽高比压到原来的 9/16。相对 native 内容，横向尺度约为 0.768，纵向约为 1.365；总 patch 数却仅从 4032 变到 4096。因此这更接近目标形状、空间布局和注意力输入的改变，不能概括成“1024 分辨率不够”。

高 IoU 对定位误差尤其敏感：例如两个同尺寸框仅横向错开框宽的 5%，IoU 已约为 0.905；错开 10% 时约为 0.818。当前 AP50 较高、AP75/90/95 明显较低，与定位退化吻合。原生日志 AP75≈53.13%，现导出 AP75≈36.05%，也支持检查几何链路。

**但这不是充分证明：** 各向异性缩放配合正确的 x/y 逆变换，在数学上可以完全恢复坐标；它并不必然导致坐标错算。真正待验证的是模型面对不同输入分布后是否预测变差。已有高 IoU 覆盖率低，说明当前候选池缺少好框，但不能单凭它区分模型回归退化与系统性坐标变换错误。

### 3.2 DINOv2 PE、patch 与窗口

- [源码] Medium 默认 patch 为 **16**，不是直接套用 DINOv2 的 14。`resolution=1024` 会使公式派生的 `positional_encoding_size` 同步为 **64**。
- [源码] checkpoint 加载时的 PE 表形状适配，与每次 forward 的空间 PE 插值是两个不同环节。前者修改待加载 PE 表；后者依据当前画布尺寸生成位置编码。
- [源码] 对预期 64×64 PE 表，1024 方形 forward 满足匹配条件而直接使用原表；768×1344 forward 会将 patch PE 以 FP32 bicubic、CUDA antialias 插值到 48×84。
- [推断] 同一套 EMA 在两条路径上的位置编码采样和窗口几何不同，能强化输入分布错配；**没有证据说明插值算法本身有 bug**，也不应独立开展 PE/窗口调参。
- [源码] backbone 对 `patch_size*num_windows` 不整除的输入会报错。当前两种画布都满足 32 整除，没有依据假设静默丢 patch。

### 3.3 NestedTensor 与 mask

- [源码] `LWDETR.forward()` 遇到普通 Tensor 会调用 `nested_tensor_from_tensor_list()`。因此 predict 不是“完全绕开 NestedTensor”。
- [源码] 普通方形 Tensor 的内部 mask 为全 False、`no_padding=True`；原生 loader 的补齐区域会显式标记。`no_padding` 是独立结构标志，应与 mask 一起记录。
- [源码] backbone 的 DINO encoder 接收图像 tensor；padding mask 被下采样到特征层并送往后续位置编码/transformer，影响 `valid_ratios` 和参考点语义。不能假定 padding 像素在所有 backbone 注意力中都被完全屏蔽。
- [推断] 有补齐与无补齐的路径不同属于正常输入语义差异，不能据此断言 mask 实现有缺陷。

### 3.4 decode、归一化、插值与 antialias

- [源码] `draft_size_for_transforms()` 对非 train split 直接返回 None。因此 **H600 原生验证的 JPEG draft 可从主要候选根因中排除**。其他 decoder 的像素级差异仍可存在。
- [源码] 此固定 commit 的 `_route_transforms()` 对 val 走 torchvision；不是仅由是否安装 Albumentations 决定。原生验证先在 PIL 图像上 bilinear resize，再转浮点、ImageNet normalize；predict 先转浮点 tensor，再在设备上 resize，默认 antialias=False。
- [源码] 两条路径均使用 RGB 及 ImageNet mean/std，未见 BGR 交换、漏除 255 或重复标准化的直接证据。
- [推断] antialias、PIL 8-bit 中间结果和浮点 Tensor resize 的差异不能被“同为 bilinear”抹平；单独设 `antialias=True` 也不保证输入逐像素相等。

### 3.5 权重、AMP、后处理

- [源码] Final 导出显式抽取 `average_model_state_dict` 的 `module.model.*` 并 strict 加载，不能指控它只是使用 last 普通权重。现有六图又在模型构建后做逐张量比较，足以检查此次加载对象。
- [限制] 两条路径共用一个错误构建的模型，也可能彼此相容却都不复现历史验证。还要读全部 `config_differences`，尤其影响 forward 而不改变参数形状的字段，例如 window block 布局、`bbox_reparam`、two-stage 行为及 export/optimized 状态；不是只看九个 hard-fail 字段。
- [源码] 训练和推理 API 都设置 `torch.set_float32_matmul_precision('high')`。脚本的 `native_fp32` 更准确地说是“关闭 autocast 的 FP32 路径”，不能未经记录就称为严格 IEEE FP32。该事实本身不支持 TF32 为差距根因。
- [源码] shared PostProcess 对 query×class sigmoid 进行稳定 top-k，按原图 `[H,W]` 恢复 xyxy，然后已经 clamp。predict 的标量阈值 0 不要求每 query 只留一类。
- [事实/解释] 同类别精确几何重复为 0，与跨类别大量同框并不矛盾；后者符合 query-class top-k。它不是增加 NMS 的证据。

## 4. 对 Codex 现有判断的支持与修正

### 支持

- 首先解决推理一致性，再讨论 RF 架构去留。
- 同候选 AP 采样/maxDets 回放和高 IoU oracle 覆盖诊断已经有信息量，无需重做历史 F1、F1+RT4 基线。
- 同 EMA 的 native FP32 / native AMP / predict 三路是合理的最小首轮诊断。
- 不把重复裁剪、保留槽或跨类同框直接视为 bug。

### 必须修正

1. **“原生 COCO”不能直接等同六图中的 pycocotools。** 训练 `validation_step` 的输出进入 `COCOEvalCallback`，再进入 `OnePassCocoMeanAveragePrecision`；本配置未覆盖 backend 时默认是 `vernier`。其 GT 来自 loader 的 targets，经 callback 转回像素坐标，而不是直接用原始 JSON。上游宣称 backend parity，不代替本数据上的验证。
2. **GT 有已确认的裁剪差异。** 原生 `ConvertCoco` 先 clamp GT，统一评分读取原始 YOLO 标签。六图 COCOeval 读原始 JSON，也绕开了这一处理。
3. **“保存输入”表述过强。** 六图 `tensor_summary()` 只保存 shape/hash/min/max，且统一 cast 为 float32；没有实际输入、原始 dtype、mask 有效区尺寸或 `no_padding`。
4. **“pre-clip”是自定义 clip 前，不是官方 clip 前。** `*-post.pt` 已经过 PostProcess clamp；`changed_by_clip=0` 只证明第二次 clip 幂等。raw boxes 足够支持后续离线重建官方 clip 前坐标，不必因此重新推理。
5. **六图整体 mAP 不可直接比较。** 比赛评分固定宏平均 12 类，pycocotools 对无 GT 类别通常排除；六图可能缺类，必须报告 GT 类集合并对齐平均口径，或使用逐类指标和匹配计数。
6. **六图不能区分时直接扩大到 H600 不是默认最优步骤。** 若缺的是同输入控制或实际 backend 回放，多推理 594 张仍然保留混杂变量。

### 本次新增 CPU 诊断

输入：原候选 SHA256 `3ba07edcd40f3afb9effd5c0b2e1a529e477b45a14328f21ebed06b09b2b2702`；GT 为已有 Mac 评分目录 `runs/data/r11-ir-uint8/Train2000/labels`。

仅将 GT xyxy 裁到 [0,1]，候选与比赛评分函数不变：

| 项目 | 结果 |
|---|---:|
| 图像 / 候选 / GT | 600 / 175195 / 4028 |
| 裁剪会改变的 GT | 109，无零面积 GT |
| GT 裁剪前后 IoU < .75 / .90 / .95 | 4 / 7 / 10 |
| 原标签比赛 AP | 39.0379540616%（既有离线记录） |
| 裁剪 GT 后比赛 AP | 39.0528710553%（本次计算） |
| 变化 | +0.0149169937 pp |

这是新假设的单因素排除实验，不是原生 evaluator 复现；也不能保证 native 候选上的影响完全相同。

另一个口径细节：`score_competition()` 本身不实施 conf>.001；历史统一候选评估的 `submit()` 会在其上游过滤。当前缓存的离线直接评分已经复现历史结果，故不是当前主因；后续原生导出仍应明确阈值究竟在哪层实施，不把两条调用链仅凭名称视为相同。

## 5. 六图方案充分性审查

### 5.1 已经足够好的部分

- 同一个模型对象、同一 EMA、eval 模式、batch=1、同一图像来源，减少权重与 batch padding 混杂。
- 官方 DataModule 的 val pipeline/collate 被真实调用；对本检测任务，`model(samples) → postprocess(raw,orig_size)` 与 `validation_step` 核心推理链一致。
- native FP32 与 native AMP 使用同一 `samples`，可以隔离 native 输入上的精度影响。
- 保留 raw logits/boxes、post 输出、过滤计数及旧缓存对照，能够把分歧粗分到“模型输出以前”“postprocess/转换”“评分”。
- 按官方 loader 前六张选图，不按表现挑样；适合作为机制诊断，不用于估计 H600 AP。

### 5.2 尚不能证明的部分

| 要判断的问题 | 现有方案的边界 |
|---|---|
| 首次发生差异的环节 | 能证实模型入口已经不同；不能分开 decode、resize 几何、采样、normalize、pad 的各自贡献。输入摘要无法重放或计算逐像素误差。 |
| resize 是唯一根因 | 不能。native FP32 对 predict 同时改变整个输入契约；PE、窗口、mask 随之改变。 |
| 已复现历史原生验证 | 不能。共用的是 `from_checkpoint` 重建模型，没有独立走训练 callback 指标路径；GT 和 evaluator 也不同。 |
| AMP 导致大数值差异 | raw 逐索引 mean/max 只能作提示。two-stage proposal top-k 的顺序/成员可变化，相同 query 下标未必对应同一物体；应补看候选集合、匹配与高 IoU 覆盖。 |
| 坐标恢复/clip 正确 | raw/post 足以做离线恒等检查，但脚本未自动完成；raw FP32/AMP 分歧也混合了 forward 与低精度 postprocess。 |
| 类别映射正确 | class_names 和 JSON categories 已记录；还应核对 dataset `cat2label/label2cat` 及两套 GT 的实际类别对应，而非只看名称列表。 |
| 过滤损失 | `reserved` 与 `zero_area_after_clip` 可能统计到同一行，不能直接相加解释全部损失；逐行按实际过滤顺序归因即可。 |

**结论：通过首轮诊断审查；不通过“仅凭六图即可认定全部 13.0407 pp 是 resize，并已完成原生评分复现”的充分性标准。**

### 5.3 Windows 启动器

`run_mmd_r12_rf_parity_windows.ps1` 的核心调度设计符合本任务约束：

- 等待指定 V08 与 Best 的退出码文件，然后取得既有 GPU mutex；检查 CUDA Python 残留和资源状态。
- Limit/Weights 保存在 plan，Run 从 plan 读取，因此计划任务参数未显式重复传递它们不构成丢参。
- workload stdout/stderr 分别直接重定向，退出码持久化，结果目录独立。
- gate 表示“前序任务已结束”，不是“前序成功”；对使用 Final checkpoint 的审查合理。

它能否在实机成功运行仍需由现有队列结果确认。Python 脚本哈希在开始等待前校验；本次不改等待中的脚本。没有必要为本问题改调度基础设施。所谓 native 评分缺口在 Python 诊断内容，不在 launcher。

## 6. 必要的最小补充

### 补充 A：先做 CPU 评分与坐标闭环，不增加 CUDA 图片

在现有六图完成后，使用已保存 raw/post/candidates，并通过相同 val loader 在 CPU 重新取得这六张的 targets：

1. 记录原图 ID/stem/尺寸；逐图核对 YOLO GT、原始 COCO GT、loader GT、callback 转换后 GT 的类别/坐标/数量。记下类别映射及六图出现的类别集合。
2. 将同一组 post 候选、同一组 callback GT 同时送入**配置实际选择的 `OnePassCocoMeanAveragePrecision` backend**和 pycocotools。统一 IoU/recall 网格、maxDets、类别平均、crowd/ignore 和稳定排序后比较；不要把“源码说结果相同”当作结果。
3. 对 native 分支，另外比较进入 `convert_detections` 前的原生完整 post 与转换后的候选，隔离保留槽/零面积过滤及坐标归一化 round-trip。raw 能重建 sigmoid、稳定 query-class top-k、cxcywh→xyxy、原图缩放和官方 clip 前后坐标。
4. 候选集合比较按 image/class 和匹配几何进行，结合置信度、IoU 阈值匹配和每类覆盖；不要以 raw 索引差的单个最大值下定论。

**停止条件：** 同候选/同 GT 的 native backend 与参考 evaluator 一致；原生 post→候选转换差异仅为已解释的过滤/数值误差。达到后停止评分器研究。若存在大差距，首先取一个 image/class/IoU 的首个匹配分歧，在 CPU 上定位，不扩大 CUDA 样本。

### 补充 B：仅在需拆分输入因素时，追加一个同六图桥接分支

如果 native FP32 明显优于 predict，已足以支持“输入契约整体”归因。只有必须区分长宽比/形状与像素处理时，才追加：

**官方 decode、PIL resize/normalize、collate，但固定 resize 为 1024×1024；同一 EMA、FP32、原图恢复和 postprocessor。**

这样：

- native FP32 ↔ 官方方形分支：主要区别为输入几何及其必然引起的 PE/窗口/mask 变化。
- 官方方形分支 ↔ predict：在相同画布/无补齐前提下，检查 decode/采样/归一化差异。

仍只使用原六图，不搜索分辨率、不扫描 antialias 参数、不拆 PE/窗口网格。必要时在这个独立补充任务保存实际输入、原 dtype、mask、`no_padding` 和 target sizes。若要查 Tensor 包装语义，只对同一已保存方形 tensor 比较 Tensor 与正确构造的全有效 NestedTensor；不要把 native padded tensor 丢掉 mask 后当作等价输入。

**停止条件：** 分歧足以指导忠实恢复原生导出，即停止细分。若不影响下一步决策，不做这个分支。仅把 predict 的 shape 设成 768×1344 并不等价于原生“750×1333 内容 + 补齐 + mask”。

### 补充 C：只有原生仍复现失败，才做同输入模型状态对照

比较一个六图中已有分歧图，在相同输入/mask/精度下：

- 保存训练配置构建的原生检测器 + 相同 EMA；
- `RFDETR.from_checkpoint` 的检测器 + 相同 EMA。

先核对完整 forward 相关配置、实际模块属性、PE 参数 shape、eval/export/optimized 状态及 dtype，再比较输出。若一致，停止追查模型构建，转向历史 metric/checkpoint 归属与实际 callback 回放；若不一致，只沿首个分歧模块增加 hook。

AMP 若显著改变候选集合，先用已有 raw 在 CPU/固定精度下重做 postprocess，区分 forward 与后处理量化；只有仍有影响决策的差距，才补同输入 FP32/AMP forward。无需先做全套精度矩阵。

## 7. 后续决策树与停止条件

六图只用于判断路径。以下“恢复至约 52%”必须指 **完整 H600、同 Final EMA、实际原生指标契约**，并同时报告同候选的比赛分数，不能只看六图 AP。

| 情景 | 最小充分下一步 | 停止条件 / 决策 |
|---|---|---|
| **1. 原生恢复至约 52%** | 先确认 predict 在六图重现旧缓存，native 高 IoU 覆盖恢复；进行一次 native AMP 的 H600 导出，保存候选，CPU 同候选双评分。若 52% 已是这次完整确认结果，不重复跑。 | 原生分数在有证据支持的数值误差内复现、比赛分数的残余差距可由已测协议差异解释，即结案为导出输入契约问题。无需分配 PE/窗口/antialias 各自的 pp；再按统一比赛评分评估 RF，不能直接宣布超过 54.2%。 |
| **2. 原生只恢复部分差距** | 先用同候选 CPU 回放区分“native backend 仍低”与“native 已恢复、比赛仍低”。若模型输出已有改善但仍不复现，依据六图证据只选一个桥接：完整配置构建、输入方形控制或 AMP/postprocess 分离。 | 找到能解释剩余差距的具体阶段后，只对最终选定链路做一次 H600 确认；若不能重现历史数值，保留一致且可复现的当前结果与未闭合原因，停止无指向的缩放/精度扫描。 |
| **3. 原生仍约 39%** | 不再预设 resize 为主因。优先做同输入的训练构建 vs from_checkpoint 对照，检查 EMA/checkpoint/epoch/配置归属；将相同 post 与 callback GT 跑实际原生 backend。根据结果才决定一次真正原生验证重演。 | 若实际原生 backend 给 52%、参考与比赛仍39%，转情景4；若严格匹配状态与路径后两者均39%，则历史52%的可复现性未建立。停止输入参数研究，不能从当前 predict 结果直接得出架构淘汰结论，也不以历史52%作已恢复结果。 |
| **4. raw logits/几何一致但评分仍明显不同** | 不增加模型推理。先核实 logits 是否真正数值一致，以及最终 class、score、image_id、原图尺度、筛选次序和候选集合是否一致；再做同 GT、同类别集合、同 maxDets、同阈值网格的 CPU 匹配回放。优先检查 callback GT 与原始 GT、缺类平均、阈值过滤、稳定 tie order、ignore/crowd 和 evaluator backend。 | 在具体 image/class/IoU 找到首个不同 TP/FP 或汇总规则即定位；修正契约后 CPU 重评已有 H600 候选。若候选、GT、参数完全相同而 backend 仍不同，保存最小复现，使用明确的比赛协议作后续决策，停止 CUDA 排查。 |

不以“差几 pp 也算差不多”作为停止条件；也不要求跨 AMP/backend 任意路径逐 bit 一致。判断标准是：能否把残差具体归因于已测的数值、排序或评分规则，而不是继续用同名 mAP 混淆契约。

## 8. 源码定位

### 项目文件

- `r12_rfdetr.py:163–204`：训练模型、DataModule、Trainer 构建；`:242–260`：Final EMA 与 predict 导出。
- `r12_rf_export_recovery.py:9–34, 37–80`：候选裁剪/丢弃、Final/Best 权重来源及导出。
- `r12_rf_parity_audit.py:91–95`：输入摘要；`:107–125`：EMA/配置；`:133–184`：三路 hook 和 raw/post；`:187–209`：GT 与 pycocotools。
- `run_mmd_r12_rf_parity_windows.ps1:20–45, 49–54`：plan、gate、mutex、日志和退出码。
- `e05_competition_eval.py:43–108`：候选有效性、全图100、严格 recall 采样和12类平均。
- `r11_deim.py:44–52, 105`：原始标签到 COCO 的转换及保留原始边界的约定。

### 本机固定源码快照

根目录：`runs/val/mmd-r12-source-audit/src/rfdetr/`。

- `config.py:755–787, 1052–1061, 1376–1391`：PE 自动同步、Medium 结构、默认 evaluator。
- `datasets/coco.py:296–351, 835–880, 1227–1279`：val 禁用 draft、GT clip、val torchvision 路由。
- `training/module_data.py:306–320, 986–1006`：32整除 collate、val transfer 无额外增强。
- `training/module_model.py:1447–1531`：EMA 选择和原生 validation forward/postprocess。
- `models/postprocess.py:130–153, 197–220`：query-class top-k、原图恢复和官方 clamp。
- `models/lwdetr.py:497–515`：Tensor 包装、eval query 组。
- `detr.py:1082–1089, 3071–3134, 3149–3157`：配置恢复、默认方形、共享 postprocessor、默认 antialias。

### 同 commit 的补充源码

固定源码链接前缀：`https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/`。

- `datasets/_torchvision.py:328–353, 390–403`：实际整数尺寸及 PIL/antialias。
- `utilities/tensors.py:73–99, 125–190`：mask、no_padding、普通 Tensor 包装。
- `models/backbone/dinov2_with_windowed_attn.py:357–420, 440–481`：PE forward 插值和窗口划分。
- `models/backbone/backbone.py:218–247`；`models/transformer.py:660–667, 1031–1032, 1387–1388`：mask、valid ratio、proposal 选择及参考点。
- `training/callbacks/coco_eval.py:280–305, 566–579, 1539–1662`：实际指标对象、候选和 GT 转换。
- `training/coco_map.py:1179–1235`：vernier 调用、阈值网格和统计汇总；不能用直接 JSON COCOeval 代替这个链路的重演证明。

**最终建议：保留 RF-DETR，优先完成输入与原生评分契约闭环；现有证据不支持继续做架构研究、重新训练或扩大参数搜索。**
