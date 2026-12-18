# #140 吞吐归因与 Swin-B 替代路线（只读）

**裁决：Swin-L 的两步准入有效，但不建议直接用现配方长训。** 优先解决 Torch 变形注意力兼容路径和不必要的同步。在同样的 1024 级 RGB 输入下，官方 Co-Deformable-DETR Swin-B 是另一个有实质差异的备选，不是 L 的等价缩小；有权重和新授权后，先验证冻结 B，再考虑只解冻最后一级。现在两条都不启动。

## 已测与未测

| 项目 | 证据与边界 |
|---|---|
| 两步真实更新 | 46.435、41.951 s；各含两次原尺寸 768×1365 微批的数据等待/搬运、完整前反向、重算、optimizer 和验收检查。中位 **44.193 s/更新、0.0453 图/s**，粗外推 1,400 图一轮约 **8 h 35 min**。第二步仍慢，不是只付了一次冷启动；两步不够定义稳态或分位数。 |
| 加载、初始化、编译/JIT | 当前计时在官方权重载入、模型搬到 GPU、建立优化器和创建 DataLoader 迭代器之后开始；子服务 98.839 s 减两更新 88.386 s，剩 **10.453 s** 是非更新服务合计，不可拆为权重/哈希/CUDA初始化/清理各多少；GPU 持锁另含启动采样和释放共108.089 s。脚本没有显式 torch.compile、CUDA Graph 或针对这个进程构建 MMCV 扩展。GPU context、首形状算法/算子初始化及 loader 首批等待可能跨计时界，未测。 |
| 冻结 Swin-L | 路径为 eval/no-grad + BF16 autocast，主干 stem 实证 BF16，主干无反传/优化；但四个 CUDA 输出实证全部 FP32，总 94,666,752 B/图。Swin 的线性/卷积和窗口矩阵乘可能走低精度核；相对位置 bias、规约、norm/softmax 与残差可出现 FP32。哪个 op 造成最终 FP32 存储、Swin 前向耗时，未逐段测。 |
| Neck、encoder、decoder 与协同头 | 原五级 256 维 ChannelMapper，6 层 encoder + 6 层 decoder，900 个原生 query 加动态 DN，RPN/RoI/ATSS 及两次辅助 decoder 均保留。encoder 六层 BF16 autocast 重算实际发生；decoder 和 auxiliary 的各阶段时间、CUDA neck 及 decoder 每个张量 dtype 均未单独测。 |
| 损失、后向、optimizer | 4 微批各 82 项损失；实测 FP32 Hungarian 28 次、RoIAlign 13 次、NMS 24 次、MSDA 120 次、focal bridge 正反各 24 次。真实 GPU fused AdamW 状态 317,006,104 B。显式 GPU synchronize、每项有限性判定及梯度见证有 CPU/GPU 栅栏；两个更新都含它们，未测剥离后的训练耗时。CPU 96.44 核秒/墙 98.84 秒只能说明 CPU 也在工作，不能推定 GPU idle 比例。 |

权重就绪后 GPU allocated/reserved 为 0.882/0.898 GiB；全程峰值 7.152/7.260 GiB，距 reserved 门只有 **92.4 MiB**。累计高水位不能当作单个模块的内存或延迟分解。[实测回执](RESULT.md) · [实际步骤](result/steps.json) · [固定执行代码](../probe.py)。

## 吞吐最值得查什么

- **首要嫌疑是 MSDA 原位成本，不是已证实的耗时第一名。** 这是在 GPU 上运行的 **FP32 PyTorch 兼容实现**，不是 CPU 推理：每次将五级 value 按级重排和转 FP32；每 512 个 query、每级各执行一次 `grid_sample`，再乘注意力并规约，最后按原接口回转 dtype。源码把 spatial_shapes 放 GPU，bridge 每次 `.tolist()` 又交回 host，有同步风险。根据此形状和 5 级布局，L encoder 有约 87,504 个 token，每层 171×5 次采样调用；六层正向加六层重算的静态计数 **10,260 次/图**，尚未计 decoder、其他 elementary ops 或采样反向。这是根据源码计算的调用数量级，不是 kernel profiler 结果。120 次实测 MSDA/4 图也符合 12 次 encoder 路径、以及主/两辅助各 6 次 decoder 的路径结构。
- **BF16 不等于整个模型走 Tensor Core。** CUDA 可自动选择低精度 GEMM/卷积；常见 C=192/256/384、head dim 32 等有利于对齐，但 leading stride、布局、实际 kernel、矩阵/掩码、输入大小和 backend 决定是否使用/利用率。FP32 `grid_sample` 与地址不规则聚合不是低精度 GEMM；FP32 Hungarian 的 SciPy 求解和往返数据也不吃 Tensor Core。RoI/NMS 已走 Torchvision 算子入口，直接是否走其 lazy fallback 不单凭日志判定；当前 0.22.1+cu128 的普通 CUDA、非确定性路径允许走 native op，代码未主动请求 deterministic fallback。原 MMCV decoder self-attention 调用没有显式 `need_weights=False`，也未记录实际 Flash/SDPA kernel。[PyTorch AMP 实现](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/autocast_mode.h) · [cuBLAS 对齐条件](https://docs.nvidia.com/cuda/cublas/index.html#tensor-core-usage) · [Torchvision RoIAlign](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/ops/roi_align.py) · [PyTorch MHA](https://docs.pytorch.org/docs/2.7/generated/torch.nn.MultiheadAttention.html)。
- **依优先级改进，同图同分辨率、不减模型：** (1) 后续另批一轮限额的分段采样，CUDA events 分 Swin/neck/encoder/decoder/协同/重算/反向/optimizer，单独计 CPU 等待与 Hungarian，保留 warmup 后同一批、保留真正的有效更新门。现有两步不能据此宣称占比。 (2) 最有可能改变投入可行性的工程项是针对现有 Torch/CUDA/SM120 的官方等价 **fused MSDA，FP32 内核，BF16 外层**；旧 MMCV v2.1 kernel 有 FP32/FP16 dispatch，不直接接受 BF16。对齐 level 起点、插值坐标/零填充/规约及 backward 对 value/locations/weight 三项梯度，并比较真实匹配/损失与更新，且保留显存/共享保护。内核不同可有浮点误差，不因能导入视为通过。 (3) 合并验收有限性同步，仍在出错时能定位单项；静态形状从 host 透传或每次 forward 只提取一次，避免每层回 CPU；若掩码、dropout 和输出等价，另核在不使用注意力权重的 decoder 调用启用 SDPA 的收益。不得通过停 encoder checkpoint、删辅助损失、降输入/候选预算或强改所有输出为 BF16 来声称原协议加速。[已执行 bridge](../ops_bridge.py) · [MMCV 官方 CUDA 内核](https://github.com/open-mmlab/mmcv/blob/v2.1.0/mmcv/ops/csrc/pytorch/cuda/ms_deform_attn_cuda.cu)。

### 冻结权重与特征缓存

- **BF16 权重存储不是当前 BF16 AMP。** 同一官方 FP32 权重最多省 390,402,408 B（372.32 MiB）；CPU 逐张量舍入实证改了 195,198,235/195,201,204 个值，相对 L2 0.001668、最大绝对改动 0.07310。无冻结 FP32 master 的单一 BF16 版本可减少部分重复转换，但不保证输出也 BF16，更不保证覆盖主要耗时；它属于新精度选择，保留 LayerNorm/位置 bias 亦需实际校验，当前不替换。[CPU 精度回执](../frozen-cpu.json)。
- **只可缓存真正冻结 Swin 的 neck 之前输出，且像素变换、归一化、padding、坐标映射与权重/dtype 必须逐项同一。** 同一图的镜像必须做第二个真实 forward；不能把未翻特征直接镜像来冒充，窗口平移/边界、stride/非整除宽度和上下文破坏这种等价。先裁或改尺度再进 backbone 与裁/缩缓存特征不同。固定两个视图尚可枚举；原 B 官方配方随机 flip、resize、crop，缓存固定两视图会削减训练增强。一旦解冻后层，不能再缓存该层输出，只能考虑缓存严格冻结的前缀交界。不能把 CPU 产生的 BF16 账本当成 GPU FP32 输出。BF16 存储真实 GPU feature 只有在逐值往返完全相同才是无损，这里没有验证。
- **容量实际受限。** L 每图 CUDA FP32 四级 **90.28125 MiB**，按 1,400 图同形状估算单视图 **123.43 GiB**、双视图 **246.86 GiB**。假若用半精度存储为 **61.72/123.43 GiB**，不含索引、临时文件和空间余量。天选项目所在 ext4/SATA SSD（Samsung 870 EVO，USB接入）只读 df 剩 **83,868,889,088 B ≈78.11 GiB**；当前连单视图原样 FP32 都放不下。仅用有损 BF16 单视图虽算术可塞下，也不等价、不应占用全盘余量，且每图传输从原 uint8 几 MiB 增到几十 MiB。无缓存生成、迁盘或写入模型资产。

## Co-Deformable-DETR Swin-B：同等输入预算比较

| | #140 Co-DINO Swin-L | R46 官方 Co-Deformable-DETR Swin-B 36e |
|---|---|---|
| 骨干 | patch4/win12，stem192，depth [2,2,18,2]，heads [6,12,24,48]；出四级，stride4 起 | patch4/win12，stem128，同深度，heads [4,8,16,32]；只出 stride8/16/32，官方 backbone 不启用 checkpoint |
| 颈部/Transformer | 5级、256 width、6+6层，FFN2048，冻结路径保持encoder六层原位重算 | 4级、256 width、6+6层，FFN2048；老配置不显式开encoder checkpoint，若共享 fallback 对比也可以相同重算域为口径；四级指 query encoder/decoder，不表示训练 RPN/ATSS 只看四级（官方 anchor strides 为五级）。 |
| Query / heads | DINO 主900加动态DN，有 RPN、RoI、ATSS 和两路辅助 | CoDeformDETR mixed-selection 主300，无 DINO DN；保留 RPN、RoI、ATSS、两路协同与 Hungarian/Focal/GIoU。不是仅更换 backbone，也不是把 L 降至300。 |
| 实际资产/工程 | 官方 O365→COCO 同权重、SM120 两步真实成功 | R46 已核历史官方文件 **507,000,751 B / 56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba**，旧 AutoDL SM75 的 FP32 局部算子合成探针通过，旧 Half 路径曾失败；没有 Swin-B 整模型或 MMD 成绩。当前检查的本机/TX权重目录没找到 B，不推断历史服务器副本现在可用；未连队友、未下载权重。 |
| 外部 AP | 官方 Swin-L O365→COCO 的 64.1 | 官方 Swin-B 36e COCO 57.5；预训练数据、架构、训练剂量和评估条件不相同，不能据此估计 MMD AP、排名或正增益。 |

[R46 历史实际证据](https://github.com/luqie0106/multimodal-object-detection/blob/62481357a6e738641a34318c07622c1d9ad47e57/docs/route2_evidence/r46_11gb_plan/RESULTS.md) · [官方 B 固定覆盖配置](https://raw.githubusercontent.com/Sense-X/Co-DETR/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_deformable_detr/co_deformable_detr_swin_base_3x_coco.py) · [其官方 base](https://raw.githubusercontent.com/Sense-X/Co-DETR/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_deformable_detr/co_deformable_detr_r50_1x_coco.py) · [官方模型表](https://github.com/Sense-X/Co-DETR#co-deformable-detr)。

**量级对比，不是 TX 速度预测：**
1. [Swin 官方 384² 分类表](https://github.com/microsoft/Swin-Transformer#imagenet-1k-and-imagenet-22k-pretrained-swin-v1-models)的 B/L 前向 47.1/103.9 GFLOPs，面积粗缩至 1024² 约 **335/739 GFLOPs**，只作骨干数量级；真实检测 padding/窗口、neck、头、反传和重算均未纳入。冻结 B 可以利用该前向下降；全解冻 B 需要全骨干 backward，未必比冻结 L 更省骨干时间。
2. 在 #140 的近同面积 **768×1365** 几何下，四级约 **21,840** encoder tokens 对 L 的 **87,504**；若改用正好 1024²，B 为 21,760。继续同 `chunk=512` bridge 且 encoder 同样重算时，B 的 encoder 采样子调用静态量约 **2,064 对 10,260/图**。这影响 bridge 工作，不表示端到端必然快 5 倍；保留下游重算、前缀和不同 optimizer、头/数据等固定成本。300 对 900 的普通 query 自注意力有平方项，DN 与辅助 query 大小又不同，不能用单一缩放比代替测量。
3. 同为两图/更新，如果希望训练 **≤2小时/轮**，实际需 **≤10.29秒/更新 (≥0.194图/秒)**；≤1小时则 **≤5.14秒/更新 (≥0.389图/秒)**。这是用于决定是否投资的参考线，不是 B 实测或科学门。仅凭结构量级不推荐承诺可达。先让 B 在实际 TX 原输入、12类、正式 label/候选契约下核有限有效更新与多步耗时，不用旧 SM75 整环境替代 Blackwell，也不把 B 权重加载到 L 的 CoDINO graph。
4. **解冻梯度和状态的额外量**（不含激活/workspace）：冻结 B 无骨干参数更新；只放开 stride32 的最后1个 stage，按 2 个宽1024 block 约 **25.2M** 参数，FP32 grad+两矩约 **0.28 GiB**。最后两个 stage 包含18个宽512 block、合并层与最后2个宽1024 block，已约 **84M**；全骨干名义约 **88M**，二者仅 grad+矩增量就约 **0.94/0.98 GiB**，再加激活，非“小一步”。末级解冻对后层适配有意义，但也改变冻结假设并使该级缓存失效；每种都需独立评审。若 B 只缓存前 neck 的三层、按这四图输入几何且假定 FP32，粗算 **28.125 MiB/图，38.45 GiB/单视图、76.90 GiB/双视图**；后者仍几乎耗尽现有空间，且 B dtype 未实测。

**建议次序。** 值得继续则先锁定原规格的 MSDA 性能证据及等价准备；如果可取得合法 B 权重且必须在有限竞赛窗口选一个延伸，B 的原生四级+300-query 是比 L 单换 BF16 权重或缓存更有结构杠杆的不同候选，但依然先冻结准入，再判断要不要（且只）末级解冻。不要直接开 B 全解冻、B 缓存或 L 长训。本审查未动执行代码/FIFO、无新的 GPU 计算和性能跑分，不碰 V2、H600 或 Test1000。
