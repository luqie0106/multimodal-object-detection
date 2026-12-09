# MMD 非线性表达研究：DEIMv2-X

日期：2026-12-09。研究绑定 `origin/main` 的 `9c3c1d0` 与官方 DEIMv2 源码 pin `f005f50ce565e63f6c298feccb51901a98c3d035`。源码压缩包 SHA256 与 R28 收据一致；关键文件哈希见 [源码审计清单](evidence/activation_expression_20261209/source_audit.json)。本轮没有训练或使用 GPU。一个极小 PyTorch 函数检查曾误在 Mac 执行，未加载 MMD 模型/权重；依用户“Mac 仅编辑与控制”的边界，只作为开发记录保留，不计作正式 CPU 证据。原始数字见 [非正式诊断记录](evidence/activation_expression_20261209/mac_dev_diagnostic_not_formal.json)，须在 tx 重跑。

## 结论

DEIMv2-X 的非线性分布已经覆盖了主要计算路径：DINOv3-S+ 与 decoder 使用 SiLU 门控 SwiGLU；HybridEncoder 的空间融合块主要用 SiLU，内部一层 Transformer FFN 用 GELU；box/query-position MLP 与质量头用 SiLU。分类末层和四边分布末层保持线性输出，随后由损失、sigmoid 或分布积分解释。

当前没有可核验的预激活直方图、饱和比例、输入/参数梯度、BF16 对照或 RTX 5050 吞吐数据。因此，现有证据不支持直接替换激活或安排 GPU 激活长训。若 CPU 张量探针随后发现 HybridEncoder 的 SiLU 输入有明显负尾梯度压缩，再考虑一个函数守恒的 SiLU 斜率标量；若该条件不成立，本方向停止，不继续比较激活名称。

## 源码事实

实际训练候选是 DEIMv2-X / DINOv3-S+ ViT，官方配置为 `configs/deimv2/deimv2_dinov3_x_coco.yml` 继承 `configs/base/deimv2.yml`。其模块实际激活如下。

| 区域 | 实现与位置 | 激活事实 |
|---|---|---|
| DINOv3-S+ ViT Backbone | `engine/backbone/dinov3/layers/block.py`、`ffn_layers.py` | FFN 为两支投影的 SwiGLU：`SiLU(w1(x)) * w2(x)` 后接输出投影。不是可由 YAML `activation` 替换的普通 GELU FFN。配置的 S+ 主干含 12 个 block、FFN ratio 6。 |
| DINOv3 空间先验 / STA 输入支路 | `engine/backbone/dinov3_adapter.py` | `SpatialPriorModulev2` 的 stem、conv3、conv4 有 GELU；其余投影/归一化层无额外非线性。 |
| HybridEncoder intra Transformer | `engine/deim/hybrid_encoder.py` 与 X/base 配置 | 配置 `enc_act=gelu`；一层 encoder FFN 顺序为 Linear→GELU→Linear，残差后 LayerNorm。 |
| HybridEncoder FPN/PAN / ELAN 融合块 | 同上 | `act=silu` 传给卷积归一化层和 ELAN/CSP 融合块，覆盖多尺度横向与上下行融合路径。输入 projection 的 conv+BN 没有激活。 |
| DEIM decoder token FFN | `engine/deim/deim_decoder.py`、`deim_utils.py` | 每层直接构造 `SwiGLUFFN`，内部是 `SiLU(w1(x))*w2(x)`。构造器中的 `activation` 参数没有将 token FFN 改成 GELU 的作用；其激活实现是固定的 SwiGLU/SiLU。 |
| 分类头 | `engine/deim/deim_decoder.py` | `dec_score_head` 是 Linear 输出 logits；分类质量由训练目标和 matcher 使用，不在 logits 后再接激活。 |
| Box、query-position 与四边分布头 | 同上 | `mlp_act=silu` 传入 `enc_bbox_head`、`query_pos_head`、`pre_bbox_head` 和各层 `dec_bbox_head`。四边分布的最后一层为线性 logits。 |
| LQE 质量头 / FDR | `engine/deim/dfine_decoder.py`、`deim_criterion.py` | LQE 取四边 `reg_max+1` 概率的 top-k 及其均值，输入两层 MLP；配置 `activation=silu` 用于 LQE 隐藏层。FDR 的离散分布经 softmax 与非均匀 support 积分成坐标，不是对输出 logits 施加激活。 |

激活工厂 `engine/deim/utils.py:get_activation` 当前明确支持 SiLU、GELU、ReLU 等标准模块。以上是代码路径事实；不代表任何激活已观测到饱和或造成定位误差。

## 已有证据与边界

- R23–R24 对冻结图像局部特征和小型视觉精修头的探索发现，未训练的特征表示难以从候选框裁剪中恢复高精度边界信息。R25 合成域的局部边界探针 R² 约为 0.03–0.07；H600 非线性残差头 OOF R² 为 −0.166，shuffle 为 −0.177，报告归因于小数据过拟合与表示能力不足。它们约束的是候选后处理头，不能据此推断 DEIMv2 内部 SiLU/GELU 的效果。
- R26/R27 已结束逐边修正、几何选择、非线性排序等相邻研究；它们没有替换 Backbone、HybridEncoder 或 decoder 内的激活。因此，本报告不把历史后处理失败写成激活函数实验阴性，也不借用其点数支持改激活。
- R28 记录 DEIMv2-X 官方结构、权重和训练身份。当前候选权重已成熟；应先测其实际响应和梯度，再讨论继续训练。仅凭 SiLU 导数在远负尾趋小，不能断言实际输入处于该尾部或这会损害 AP。

### 尚未测量

尚未在成熟 X 权重上统计各区域预激活分布、实际局部导数、梯度范数、各 activation family 的更新占比，或用 BF16 与 FP32 对比输出/梯度误差。也没有在 RTX 5050 上测自定义激活的吞吐和峰值显存。无此数据时，GELU/SiLU 名称替换、Mish/PReLU/StarReLU/SwiGLU 排列比较都没有可证伪的当前机制依据。

## 唯一条件候选：HybridEncoder 的有界 SiLU 斜率

仅当 CPU profile 发现 HybridEncoder FPN/PAN 预激活在负尾集中且该区域梯度贡献明显受压，才值得实现这一候选。对该融合组共享一个标量，定义

\[
\phi_\beta(x)=x\,\sigma(\beta x),\qquad
\beta=1+0.2\tanh(\theta),\quad \theta_0=0.
\]

初始化时 `β=1`，所以函数与 SiLU 完全相同；斜率被限制在 `[0.8, 1.2]`，只增加一个可训练标量。\(\partial\phi/\partial\beta=x^2\sigma(\beta x)(1-\sigma(\beta x))\)，在中等幅度输入上不为零，因此可以从原模型函数不变的起点学习过渡带宽。候选只作用于 HybridEncoder 的 FPN/PAN/ELAN SiLU；Backbone、decoder SwiGLU、GELU encoder 与 box/LQE head 保持原函数。

代码落点若满足前置证据：官方 pin 的 `engine/deim/hybrid_encoder.py` 中 `ConvNormLayer_fuse` / `CSPLayer2` 的 `get_activation(act)` 注入；训练入口须显式注册新增 scalar、校验预训练加载只缺这一项且按 0 初始化；导出和评分代码必须读取该 scalar。当前研究分支没有修改生产模型源码，也没有改动任何检查点。

### 可证伪流程

1. **CPU 诊断先行。** 在 X Final60 权重和固定、仅 Train1400 的小样本上收集 HybridEncoder SiLU 输入分位数、负尾占比、导数均值/分位数及反向梯度。记录图像、权重 SHA、模型源 SHA、线程与 RSS。若分布没有明显负尾集中，或梯度并未被压缩，则停止，不运行激活训练。
2. **微型模块准入。** 在 tx 的现有 CPU PyTorch 环境验证 `θ=0` 时 FP32/BF16 输出对 SiLU 的误差、`θ` 与输入梯度有限且非零、极端值无 NaN/Inf。GPU 阶段前必须确认 autocast 下的实际 dtype 与输出容差；FP32 上采样再 cast 的做法可能损失吞吐，不能假设免费。
3. **配对训练合同。** 若前两步通过，使用同一 Final60 母体、同一 Train1400 图像/增广顺序、1024、优化器初始状态、有效 batch、随机种子、更新预算与 EMA 生命周期。对照臂为普通 RGB continuation；候选臂只加入上述单一斜率参数，不叠加蒸馏。首轮预算 20–30 epoch 作为待用户统一决策的上限，不是已经批准的训练量。先以 200 更新以内低成本 GPU 准入测 BF16 loss/grad、峰值显存、step time 和保存恢复；吞吐或稳定性不合格即停。
4. **评价及证伪。** 训练完成立即按固定协议报告单模 mAP50–95、AP75/90/95、中大目标定位、原强池中替换/新增的配对边际收益、β轨迹与激活输入分布。候选若未改善主指标/高 IoU 或强池边际，或收益伴随其他指标明显退化，则结案；不得按 H600/Test 反馈调 β、轮数或激活位置。

该候选没有当前实测收益或 RTX 5050 工时估计。它的参数量可忽略，但融合算子会多出斜率运算，框架可能无法沿用原融合 SiLU kernel；有效 batch 下的显存/吞吐必须实测。故本轮不建议抢占今晚正式训练时间，也不将它和 P0 蒸馏合并做实验。

## 停止结论

当前最有依据的动作是保留 DEIMv2-X 原始非线性与权重，必要时先完成上面的无梯度/低成本 CPU 响应审计。源码证明模型已经使用不同激活，但没有证明其响应机制存在缺陷。若 CPU profile 不触发负尾梯度假设，本方向停止；如触发，再提交固定的单标量配对方案供今晚预算决策。未推荐第二个激活替代路线。
