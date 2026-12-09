# MMD 非线性表达研究：DEIMv2-X Final60

日期：2026-12-09。源码审计绑定 `origin/main` `9c3c1d0` 与 DEIMv2 官方 pin `f005f50ce565e63f6c298feccb51901a98c3d035`。官方源码压缩包 SHA 与 R28 收据一致；逐文件 SHA 见[源码清单](evidence/activation_expression_20261209/source_audit.json)。两张图的完整 Final60 profile 见[TX profile JSON](evidence/activation_expression_20261209/final60_profile_tx.json)，单图 native-loss 梯度验证见[梯度结果](evidence/activation_expression_20261209/native-loss-gradient.json)和[TX 运行回执](evidence/activation_expression_20261209/native_loss_gradient_receipt_tx.json)。一项极小函数检查曾误在 Mac 执行；仅作为历史记录保留，正式 CPU fixture 已在 TX 重跑，见[fixture JSON](evidence/activation_expression_20261209/tx_micro_fixture_tx.json)。

## 结论

模型实际把 SiLU 门控 SwiGLU 用在 DINOv3-S+ 和 decoder，GELU 用在空间先验和 HybridEncoder 的单层 Transformer FFN；HybridEncoder FPN/PAN 和 box/query/LQE MLP 多用 SiLU。分类末层与四边分布末层保持线性输出。源码没有显示一个普遍的“激活名称选错”问题。

一线程 CPU profile 在成熟 RGB-only Final60 EMA 上发现一处具体、可证伪的信号：HybridEncoder Transformer FFN 的 GELU 输入，在两张固定 Train1400 图上的每张 1,048,576 个元素中，约 95% 小于 −3，约 95% 的解析 `|GELU′|` 小于 0.01；全量逐通道统计也显示 1,024 个通道中有 855 和 877 个通道，在各自 90% 以上位置处于这一导数区间。随后在 ID 2 的真实 Train1400 标签上跑了原生 DEIM criterion（MAL、bbox、GIoU、FGL、DDF，并含 auxiliary 与 denoising 项，epoch=99）；`θ=0` 时原模型与候选全模型输出对 79 个张量、854,117 个元素逐值相等，`dLoss/dθ=−3.9666` 非零，GELU 预激活上的真实 `dLoss/dz` L2 范数 0.3015、RMS 2.94e−4，其中 94.57% 元素绝对值低于 1e−6。原生 GELU 和残差包装后的 `linear2` FFN contribution L2/RMS 均为 636.56/1.243，符合 α=0 的逐值恒等。这给出了单图真实 loss 梯度信号，但仍不说明 AP 受损或固定强池增益。

因此，原先针对 HybridEncoder FPN/PAN 的 β-SiLU 候选不再推荐：经消除扁平步长采样的通道混杂后，该组 48 个模块随机采样中 `x < −5` 约 0.62%，`|SiLU′(x)| < 0.01` 约 2.04%，未见同等强度的饱和信号。唯一保留的候选是给那一个 GELU 加一个零初始化、幅度有界的线性残差泄漏。它目前只够支持后续低成本机制验证；本轮不申请 GPU 训练，也不将此结果解释成 AP 预计增益。

## 模型源码定位

实际文件均按官方固定 pin 检查，来源和 SHA 在[源码审计清单](evidence/activation_expression_20261209/source_audit.json)。

| 区域 | 源码事实 |
|---|---|
| DINOv3-S+ Backbone | [`block.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/backbone/dinov3/layers/block.py)、[`ffn_layers.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/backbone/dinov3/layers/ffn_layers.py) 的 FFN 为 `SiLU(w1(x)) * w2(x)` 后接输出投影；X 配置为 12 blocks、FFN ratio 6。 |
| 空间先验 / STA | [`dinov3_adapter.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/backbone/dinov3_adapter.py) 的 stem、conv3、conv4 含 GELU。 |
| HybridEncoder Transformer FFN | [`hybrid_encoder.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/hybrid_encoder.py) 中 `activation=get_activation(enc_act)`；X 配置 `enc_act=gelu`，模型内只有一层 encoder Transformer FFN。profile 精确 hook 是 `detector.encoder.encoder.0.layers.0.activation`。 |
| HybridEncoder FPN/PAN/ELAN | 同文件将 `act=silu` 传给卷积归一化与 ELAN/CSP 融合块；多尺度输入 projection 的 Conv+BN 无激活。 |
| Decoder token FFN | [`deim_decoder.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_decoder.py) 固定构造 SwiGLUFFN，SiLU 在 [`deim_utils.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_utils.py) 内部通过 functional 实现；传入的 `activation` 不会替换这一 token FFN。 |
| 分类、Box、LQE 与 FDR | 分类 score head 是线性 logits；`mlp_act=silu` 用于 bbox/query-position MLP 与四边分布隐藏层，LQE 将四边概率的 top-k 与均值送入 [`dfine_decoder.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/dfine_decoder.py) 的 MLP。四边输出是线性 logits，随后 softmax 并按非均匀 support 积分；[`deim_criterion.py`](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_criterion.py) 的 FGL/DDF 在分布或 logits 上施加损失。 |

这一区分很重要：`activation=silu` 不会替换 decoder 的 SwiGLU；classification 与四边分布也没有末层激活。

## TX 真实 CPU 证据

profile 复用 `research/rpsb_train.py` 已有初始化链：核对官方源码包、走原有 `build_data` 注册/兼容流程，使用 resolved C3 配置构建 RGB-only 模型，严格加载 RGB Final60 EMA。模型 SHA 为 `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`；源 pin SHA 绑定 R28 记录。样本是 Train1400 COCO 顺序的前两张图（ID 2、6；`00000008.jpg`、`00000033.jpg`），经已准入 Resize/Convert/StackIR 变换取 RGB 通道，1024×1024，FP32 CPU 前向。标签未传入 detector；未读 H600/Test1000 图像、标签或预测，现有 loader 仅为既有训练集重叠审计读取 H600 文件名清单。

第三次运行消除了前一版的采样混杂：各普通模块用模块名与图像编号派生的 SHA256 seed 随机索引采样（有放回）；唯一 HybridEncoder GELU 张量则对每张图的全部 1,048,576 元素按 64 行分块，精确统计 1,024 个通道。两张图的完整 GELU 结果如下。

| 图像 | 输入均值 | `x < −3` | `x < −5` | `|GELU′| < 0.01` | 通道中满足“至少90%位置 `|GELU′| < 0.01`”的数量 |
|---|---:|---:|---:|---:|---:|
| `00000008.jpg` | −7.911 | 95.05% | 83.31% | 94.84% | 855 / 1024 |
| `00000033.jpg` | −7.973 | 95.38% | 84.22% | 95.21% | 877 / 1024 |

HybridEncoder FPN/PAN 的 SiLU 组含 48 个模块；校正后的随机采样 `x < −5` 为 0.62%，`|SiLU′| < 0.01` 为 2.04%。DINO Backbone SiLU 门控组对应约 1.07% 与 2.06%，decoder SwiGLU 门控组约 0.07% 与 2.27%。这些比例是局部响应样本描述，不是模型参数梯度。profile 全量逐通道原件、输入哈希、模块计数和其它组分位数均保留在[profile JSON](evidence/activation_expression_20261209/final60_profile_tx.json)。

前向 profile 由 TX systemd 管理：`MemoryMax=4G`、`MemorySwapMax=0`、`RuntimeMaxSec=180s`、`CPUQuota=100%`、Nice 19、Torch intra/inter-op 各 1 线程。attempt03 退出 0、墙钟 16.27s，进程峰值 RSS 1,238,700 KiB，cgroup `memory.peak=1,003,745,280` bytes，`memory.swap.current=0`。真实 loss 梯度 probe 同样为 4G、swap 0、180s、1 线程；它只让一个标量 `detector.encoder.encoder.0.layers.0.activation.raw_theta` 有梯度，DINO 与所有 BN 均处 eval，无 optimizer/EMA 更新或 checkpoint 写盘，退出 0、墙钟 19.87s，cgroup 峰值 2,170,945,536 bytes。micro fixture 使用 TX 既有 PyTorch 2.7.1+cu128 CPU 环境，FP32/BF16 下 `θ=0` 的残差 GELU 与标准 GELU 最大差为 0，`θ` 与输入梯度有限且 `θ` 梯度非零，范围约束有效；fixture 峰值 RSS 490,924 KiB。正式 JSON 回执已归档；TX 原始日志仍保留在远端 `runs/research/activation_expression_20261209/`，没有加入仓库证据文件。

两图 profile 的证据边界是前向响应分布与 GELU 的解析局部导数；profile 本身没有执行反向传播，因此没有计算真实损失梯度或梯度贡献。上文的单图 native-loss probe 则在 ID 2 的真实 Train1400 标签上独立补测了任务损失梯度；该结果只覆盖一张图，不能说明整个 Train1400 上的平均梯度趋势。两项证据都没有验证 AP、定位或固定强池增益。因此不能把负尾或近零解析局部导数直接称为训练梯度消失或性能瓶颈。

### 尝试与采样修正

- Attempt01 在模型加载前因导入顺序错误退出 1：`T.build_data` 尚未注册/加入官方 `engine` 源码时先导入了 `engine.core`。峰值 263,970,816 bytes；没有 checkpoint load 或前向。这是工程失败，不是实验阴性。
- Attempt02 前向退出 0，但其旧采样 `flat[::ceil(N/4096)]` 在 `[tokens, hidden]` 布局上会固定采到部分通道，特别可能漏掉其余 1,020 个 GELU hidden channels。该结果已保留但不用于任何结论。
- 本报告有效 profile 的代码来源明确绑定 `research/activation_expression/profile_final60_attempt03.py`（SHA256 `078d28491ff2b0a82e47ae634f2db9f1d503c9e0308b2c26fa040c3f53403a72`）：普通模块对每图以模块名和图像编号派生 SHA256 seed，有放回均匀采样 4,096 个输入；HybridEncoder GELU 则对全张量按 64 行分块精确统计。当前 `profile_final60.py` 与该 attempt03 文件内容相同，但复现应以回执绑定的 attempt03 路径和哈希为准。attempt02 的旧实现输出已标为[invalid sampling](evidence/activation_expression_20261209/profile_attempt02_invalid_sampling.json)；attempt01/02 结果及固定路径的历史 launcher 不应复用。attempt03 launcher 也固定输出目录和日志名，只保留作历史入口，不要直接重跑；复现时须指定一个全新且尚不存在的 `MMD_ACTIVATION_OUTPUT_DIR`，脚本遇到已存在目录会拒绝覆盖。阶段出口与资源摘要见[TX profile 执行回执](evidence/activation_expression_20261209/tx_profile_execution_receipt.json)。Final60、原训练源码与 route2 文件哈希复核见[TX 源码身份回执](evidence/activation_expression_20261209/final60_source_identity_tx.json)。native-loss 梯度脚本和 unit 输出见[原生损失回执](evidence/activation_expression_20261209/native_loss_gradient_receipt_tx.json)。TX 原始日志保留在远端 `runs/research/activation_expression_20261209/` 与 `/private/tmp/mmd_activation_tx_raw_20261209/`，没有加入 Git 证据目录。

## 唯一条件候选：HybridEncoder Transformer 的 GELU 残差泄漏

仅保留这一项待验证机制：若后续独立 Train1400 样本仍复现负尾集中，真实 loss-gradient probe 也已显示在这张图上有非零标量学习信号；是否改善总体表示和检测质量仍待配对实验。定义

\[
\psi_\alpha(x)=\operatorname{GELU}(x)+\alpha x,\qquad
\alpha=0.05\tanh(\theta),\quad \theta_0=0.
\]

`θ=0` 时与原 GELU 完全相同；该 HybridEncoder FFN 只增加一个参数，`α` 范围限制在 `[-0.05,0.05]`。在初始化点，`∂ψ/∂x = GELU′(x)`、`∂ψ/∂θ = 0.05x`。TX 的单图原生损失实际测得 `dLoss/dθ=−3.9666`，而 baseline 与候选的全部输出逐值相同；说明该参数可以在原函数不变处接收任务损失信号。它仍不保证 AP 或定位精度提升。

代码落点是固定源码 `engine/deim/hybrid_encoder.py` 的 `TransformerEncoderLayer`：替代当前 `self.activation` 调用点为带单一零初始化参数的包装模块；训练加载审计明确只允许这一新 key，验证初始输出逐值与原 GELU 相同。Backbone、FPN/PAN、decoder SwiGLU、分类头和四边分布头全部保持原函数。当前研究分支没有修改生产源码或任何模型权重。

可证伪合同：当前单图真实 loss probe 已通过输出恒等与非零 `dLoss/dθ`。正式配对前仍需将相同 hook 与 native loss 用于更多固定 Train1400 图，检查负尾和真实梯度是否维持；若信号不复现或不同图梯度反向抵消，则停止，不进 GPU。若 CPU 扩展通过，再用同一 Final60 EMA、同一 Train1400 顺序和增广、1024、两臂 fresh optimizer state、有效 batch、seed、更新预算及相同 EMA 生命周期。控制臂也走该 wrapper 但固定 `α=0`，候选臂只解冻 `θ`，因此两臂初始函数和 elementwise 代码路径相同。首轮 20–30 epoch 仅作为待用户统一决策预算；先做 RTX 5050 上至多 200 optimizer updates 的 BF16、吞吐、显存、恢复准入。训练结果同时看单模 mAP50–95、AP75/90/95、中大目标定位以及固定强池配对边际收益。若主指标/强池不增或由其它指标退化抵消，则停止。它与 P0 蒸馏分开验证。

TX fixture 与单图 native-loss probe 证明初始化函数、CPU FP32/BF16 输出/梯度契约及一张图上的 criterion 梯度；没有测 RTX 5050 autocast、吞吐或长训资源。当前不提供正式显存/工时估计，也不推荐占用今晚 GPU 训练。

## 历史研究边界

R23–R27 的冻结图像精修、几何边界、后处理回归头和非线性排序研究没有替换检测网络中的激活。R25 非线性头在 H600 的 OOF R² 为 −0.166、shuffle 为 −0.177，是小型候选后处理头结果，不能当作 SiLU/GELU 阴性；也不能再用“加大 MLP”绕开历史低信息/过拟合证据。Round8 及后续高 IoU 误差只指出价值目标，不能证明这个 GELU 负尾导致定位差。

当前保留一项需要更多独立 CPU 证据的机制假设，不推荐 SiLU/GELU 名称排列、Mish/PReLU/StarReLU 扫描或激活 GPU 长训；下一步应先用无训练的响应和真实梯度验证它是否值得两臂训练。
