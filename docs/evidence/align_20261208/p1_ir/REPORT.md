# P1 IR 互补性历史复核

日期 2026-12-08。来源：P1-IR 子任务的返回报告；数字已与 `p1_ir_stats.json` 抽查一致（Final vs X 残差 r≈.67，Final vs Final_zero r≈.94，IoU≥.9 独有 GT 51 vs 46，差 +5 [-3.9,14.5]）。

## 0. 执行与边界
- 只读文档，加 tx 上一次 CPU 统计（fusion 环境 numpy，nice 10 / ionice idle，3 s，退出码 0）。命令见 `COMMANDS.txt`，哈希见 `SHA256SUMS`，脚本 `research/align_study/p1_ir_stats.py`。
- 未启 GPU、未训练、未读 Test1000，未碰 mmd-* 单元，未写 tx 的 `~/projects/mmd`。H600 仅用于诊断。
- **没有找到** R11 YOLO11s IR-only 或队友 IR-only s0/s1/s2 的 H600 预测文件（tx `runs/val/mmd-r11-jobs` 只有 DEIM job；R19 自己也写明未拿到队友 IR-only 候选）。因此"独立 IR 检测器 vs RGB 母体的 TP 级 IoU 相关"**未做，未硬凑**。
- 替代数据：tx 上封存的 Round8 框级数组 `runs/research/mmd-round8-box/lineage-02/evidence/{aligned_gt.npz,objects.jsonl.gz}`（4028 个 H600 GT、364 场景；每个 bank 的 GT 最佳同类 IoU 与 IoU≥.5 的框残差）。bank 含 DEIMv2-L RGB+IR 侧路亲本 Best79/Final100（1280）及其 IR 置零/前一张 IR 控制、R7/R7Best（1024）、DEIMv2-X RGB-only（1024）、19 路 RGB 池逐 GT 最大值（V16_input）。它回答"IR 输入对同一亲本的 IoU/残差影响"，**不等价于独立 IR 检测器**。口径是 GT-wise 最大 IoU（框可复用），不是一对一召回或 AP。

## 1. 结论表
| # | 结论 | 证据 | 适用边界 | 未测试的替代 |
|---|---|---|---|---|
| 1 | 高 IoU "独有覆盖"几乎不能归因于 IR 输入，更像换了一个亲本。相对 19 路 RGB 池，Final 在 IoU≥.75/.9/.95 的独有 GT 为 8/51/22，IR 置零时 8/46/18；Best 21/60/35，置零 22/54/33。真实−置零在 .9 的差 +5 [-3.9,14.5]（Final）、+6 [-2.4,14.4]（Best），区间都跨零 | `p1_ir_stats.json: unique_vs_pool*`；R46/R47 | 仅 DEIMv2-L 侧路亲本（RGB+IR 三尺度残差，Train1400，1280，Best/Final 经 H600 选轮）；度量为 GT-wise max IoU，非 NMS0.7 mAP；置零控制保留 projection bias 注入且为分布外输入，不是纯 RGB 反事实 | 独立 IR 检测器；训练充分的 IR 分支 |
| 2 | IR 对定位残差几乎无独立纠偏信息。真实 vs 置零残差 Pearson：Final .93–.94，Best .95–.97；平均绝对残差差 ≤0.0005；75–90% 的 GT 的 IoU 变化 <.01 | `loc_residual_ir_control`、`iou_change_by_ir_input` | 仅限 IoU≥.5 的 GT 最佳框 | 目标级对齐后的 IR；IR 参与 query 级回归 |
| 3 | RGB 与 IR 亲本的定位误差高度共同。Final vs X（RGB-only）四分量 r 均值 .668 [.633,.698]；Final 置零 vs X .675；Best vs X .654；隐含 ρ≈.69，与 R23 五家族 RGB 检测器的 .68 一致。IR 并未降低共同误差 | `shared_residual`、`avg2_rms` | **不能**证明共享的是标注噪声：Final 与 X 同家族、同数据；R23 已说明"共同模型偏差/标注惯例/不可纠正"无法分解 | 独立 IR-only 检测器的残差相关 |
| 4 | IR 在 RGB 失败的 GT 上几乎不起作用。池 IoU<.75 的 305 个 GT 中，Final 有 8 个到 ≥.75、0 个到 ≥.9（置零 8/0）；池 IoU<.5 的 20 个 GT 中 Final 为 0 | `rgb_failure_cases` | Final 为 1280、X 为 1024 且架构更大，分辨率/架构混杂；真实 vs 置零差 ≤8 个 GT | 同上 |
| 5 | IR 输入带来小幅、非单向的 IoU 越线变化；单模 mAP：Best actual/zero/prev 55.42/55.48/55.52（IR 依赖弱），Final 54.76/53.56/53.05（依赖更明显）；R47 固定池 20 臂差 −0.17…+0.10pp | `iou_change_by_ir_input`；R46；R47 | Final 单模上 IR 有用，一进融合池就被吞掉 | 联合训练/query 级融合 |
| 6 | **IR 的独立语义证据从未被直接测过。** R27 OOF 重打分（AUC≈.57，增益 −.10…−.89pp）不含 IR；R25 冻结 cache A/B 用 RGB ResNet18 特征；R23 的 1-D 边缘轮廓探针（IR R²≈−0.002）假设共坐标，而 R19 已发现部分样本错位 | 各文档 | 仅否定手工 1-D 轮廓+GBM、冻结 ImageNet 特征+缓存+合成抖动 | 学习型 IR 语义/质量头；独立 IR 检测器重排 |
| 7 | 唯一正向 IR 语义线索：R19 IR-only s2 在旧 V07 代理上做一致性重排平均 +0.2835pp，同源 RGB s2 对照 −0.0620pp | R19 | 是同一 H600 上 10 次不同五折划分，非 10 次独立实验；非 V09/V10 增益；队友资产本地未拿到，**无法复核** | 在 V10/V35 级强池上重做（未执行） |
| 8 | R23 Oracle（+16.9pp 到 98.35%）是用 GT 的 V10 内部后处理上限，候选全部来自 RGB 家族。**不能视为任何未来 IR 模型的上界** | R23 §2 | 仅 V10 池、GT 泄漏、H600 | 含 IR 的候选池上限未算 |

## 2. 分层统计要点
4028 GT：小 459 / 中 1850 / 大 1719；shared 3103 / novel 925。19 路 RGB 池覆盖 IoU≥.5/.75/.9/.95 为 4008/3723/2120/1033，漏检补充空间极小（仅 20 个 GT <.5）。分层计数太小（0–28），未做分层置信区间，没有任何层呈现一致方向。

**残差差的符号提醒**：d=真实−置零 与置零残差相关为 −.12…−.23，看似"IR 在纠偏"；但前一张 IR 控制也给出 −.11…−.21，所以这是回归到均值的噪声效应，**不能当纠偏证据**。

## 3. 分层判断
- **直接观察**：IR 输入几乎不改变现有亲本的高 IoU 位置；独有高 IoU 覆盖基本来自换亲本；与 RGB-only 亲本的共同残差≈.67 且 IR 未降低它。
- **推断（中等把握）**：在"RGB 主干 + 弱浅层 IR 侧路 + 固定 WBF"形态下，IR 不提供独立定位信息，不应再投入这条后处理/冻结特征路线。
- **假设（无实验支持或否定）**：更强 IR 表征（预训练塔、目标级对齐）可能提供语义/存在性证据；IR 价值可能在召回/排序层而非定位层；独立 IR 检测器的残差是否与 RGB 解相关完全未知。

## 4. 无法确认
无 IR-only 预测；置零反事实含义有限（R46 的 bias 缺口）；分层计数小；Final 与 X 分辨率/架构混杂；H600 历史选型偏差始终存在；query 级融合（spatial_query 文档）未核对。
