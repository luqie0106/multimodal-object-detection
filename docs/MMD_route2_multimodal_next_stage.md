# MMD Route 2：下一阶段多模态联合检测研究与 CPU 实施准备（2026-11-30）

范围：**本轮纯 CPU，不使用 GPU、不启动 CUDA、不访问 Test1000、不修改 GT 和训练集、不合并分支。** 审计只用 Train2000 的 1400 训练划分，没有用到 H600 图像。CPU 工程准入已在本机独立 venv 的 CPU 版 torch 上完成（第 5 节）。

## 0. 证据类别

| 类别 | 内容 |
|---|---|
| 已有历史证据 | R19（`origin/main` 的 `docs/MMD_R19_multimodal_research.md`，只读）；本分支第三、四轮报告；IR-only 三个种子的一致性重排（10 折均值 +0.135/+0.318/+0.283，RGB 对照 −0.090/−0.062） |
| 本轮新执行 | 目标级配准审计、IR 黑边与全图尺度拟合、资产索引、融合模块原型代码与测试 |
| 本轮原始结果 | `docs/route2_evidence/round5_audit/`（`target_offsets.csv`、`summary.json`、`border_scale.json`、`offset_montage.jpg`） |
| 已验证（CPU，6 张真实图） | 初始等价、同一几何增强、梯度路径、优化器分组、checkpoint 往返、真实 `train.py` 1 轮（第 5 节） |
| 未验证 | 错位原因；融合是否带来增益；显存和速度；`dfine_collect.py --rgbir` 端到端 |
| 无法获取 | 无（AutoDL 实例已由你关机，仍保留，本轮不需要） |

## 1. 已有模型及候选资产交接索引

本机路径 `D:\mmd-data\`。候选均为 H600（600 图，conf>0.001，未截断）。大小和 SHA-256 前 16 位如下，**不入 Git。**

| 路径 | 字节 | SHA-256 前缀 |
|---|---:|---|
| `route2_f1_server2/route2_f1/candidates\route2-e1-rgb-b8-w4.json.gz` | 1,877,540 | `17397c56d8bb9c98` |
| `route2_f1_server2/route2_f1/candidates\route2-e1-rgbdt-b8-w4.json.gz` | 1,828,007 | `dbef8f2bce2a61d7` |
| `route2_f1_server2/route2_f1/candidates\route2-e1s1-rgb-b8-w4.json.gz` | 1,819,529 | `4a927e0db0537394` |
| `route2_f1_server2/route2_f1/candidates\route2-e1s1-rgbdt-b8-w4.json.gz` | 1,846,616 | `a56662f08991bc37` |
| `route2_f1_server2/route2_f1/candidates\route2-e2s1-rfs010-rgb-b8-w4.json.gz` | 1,844,861 | `43f76cb205253fa0` |
| `route2_f1_server2/route2_f1/candidates\route2-e4-bal-rgb-b8-w4.json.gz` | 1,475,492 | `da37c139257c9ad1` |
| `route2_f1_server2/route2_f1/candidates\route2-e4s1-bal-rgb-b8-w4.json.gz` | 2,058,808 | `2f5ed00c5e657e78` |
| `route2_f1_server2/route2_f1/candidates\route2-iro-s0-ir-b8-w4.json.gz` | 5,722,734 | `eb471d3180f680f9` |
| `route2_f1_server2/route2_f1/candidates\route2-iro-s1-ir-b8-w4.json.gz` | 5,591,669 | `f9347d6323169f99` |
| `route2_f1_server2/route2_f1/candidates\route2-m1s0-irbranch-b8-w4.json.gz` | 1,790,684 | `a6326cb23513be81` |
| `route2_f1_server2/route2_f1/candidates\route2-m2s0-irgate-b8-w4.json.gz` | 1,830,712 | `d40330ad64743666` |
| `route2_f1_server2/route2_f1/candidates\route2-xd-s0-rgbdepth-b8-w4.json.gz` | 1,851,808 | `419f453556ed571f` |
| `route2_f1_server2/route2_f1/candidates\route2-xir-s0-rgbir-b8-w4.json.gz` | 1,818,889 | `9159f8fd9fa0b9ca` |
| `dfine_records/route2_f1/candidates\route2-dfine-s0-bestAP.json.gz` | 5,573,496 | `9e0f407e304e1372` |
| `dfine_records/route2_f1/candidates\route2-dfine-s0-last.json.gz` | 5,578,023 | `bd135dda113d22d2` |
| `dfine_s1_records/route2_f1/candidates\route2-dfine-s1-bestAP.json.gz` | 5,517,843 | `0f52f03cf02518e4` |
| `dfine_s1_records/route2_f1/candidates\route2-dfine-s1-last.json.gz` | 5,515,638 | `1f7555ecbc85a700` |
| `round4_cands\route2-dfine-l1024_b2_s0-last.json.gz` | 5,094,747 | `8149ec78be7e6cee` |
| `round4_cands\route2-dfine-l8_s0-last.json.gz` | 5,219,657 | `0360a224c04a6d55` |
| `round4_cands\route2-iro-s2-ir-b8-w4.json.gz` | 5,294,914 | `9dcbf325ff37a685` |
| `ckpt\route2-iro-s0-ir.best.pt` | 19,213,011 | `eeb4f1751ff1e0d5` |
| `ckpt\route2-iro-s1-ir.best.pt` | 19,213,011 | `c734ee2353901f63` |
| `ckpt\route2-m1s0-irbranch.best.pt` | 19,241,298 | `7293c48723558548` |
| `ckpt\route2-m2s0-irgate.best.pt` | 19,278,984 | `233b603e2615ad5c` |
| `ckpt\route2-xd-s0-rgbdepth.best.pt` | 19,213,587 | `4c643a28409f39c1` |
| `ckpt\route2-xir-s0-rgbir.best.pt` | 19,214,739 | `0aecf79630c4b30d` |
| `ckpt\dfine_l_coco.pth` | 126,059,754 | `f1d76b20c06610e0` |
| `ckpt\dfine_m_coco.pth` | 79,108,938 | `b44a7586bf490858` |
| `ckpt\dfine_s0_best_stg1.pth` | 165,295,610 | `316185395eb61ae1` |
| `ckpt\dfine_s0_best_stg2.pth` | 165,295,610 | `01d5dd01aec656fd` |
| `ckpt\dfine_s0_last.pth` | 165,149,150 | `84de1737fbc3c4f1` |

checkpoint 语义（不要把文件名当训练终点）：
- **D-FINE `last`：** 实际是第 47 轮（`stop_epoch` 48 之后 D-FINE 不再写 `last.pth`），不是训练结束。`best_stg2` 是在 H600 上按 COCO AP 选出的，带选择偏差（s0 对应第 53 轮，s1 对应第 56 轮）。导出用 EMA 权重。
- **YOLO 系 `.best.pt`：** 按验证 fitness 选出，同样带选择偏差。
- D-FINE-L 的 `round4_cands/` 候选对应的检查点只在 AutoDL 服务器上（`run_l8_s0`、`run_l1024_b2_s0`），本机没有。
- 数据划分固定 1400/600（`.e02-split`），12 类按 `CLASSES` 顺序，评分 `e05_competition_eval.score_competition`（IoU .50–.95，101 点，每图 ≤100 框）。
- **缺失：** IR 一致性重排的 OOF 预测和 fold 映射没有落盘，但可复现（`quality_rescore.py --folds N`，折划分由固定种子 `1000+k` 决定）；逐图逐目标的模态诊断 CSV 在 `D:\mmd-data\route2_diag_server\route2_diag\`，没有入库。

## 2. RGB-IR 配准与模态互补性审计

方法：`tools/teammate/rgbir_target_audit.py`。从训练划分按「尺寸三档 × 类别四组」分层抽样，固定种子，共 88 个目标。以 RGB GT 为中心取 2.5 倍框的窗口，在 IR 梯度图上搜索整数平移（上限 3 倍框宽，最大 120 px），用归一化互相关取峰值，并报告峰值相对中位相关的差（margin）。margin<0.15 视为不可信。**这是分层样本，不是随机样本，不能由它推断全数据错位比例。**

### 2.1 结果

| 指标 | 结果 |
|---|---|
| 采样 / 可信（margin≥0.15） | 88 / 75 |
| 估计落在搜索窗边缘（8 px 内） | 13 / 75，这些不能当作真实位移 |
| 大目标（17 个） | 位移中位 0 px，≥1 倍框宽的占 0% |
| 中目标（28 个） | 位移中位 7.2 px（0.08 倍框宽），≥1 倍框宽的占 21% |
| 小目标（30 个） | 位移中位 62.7 px（2.57 倍框宽），≥1 倍框宽的占 53%；去掉落在窗口边缘的后（18 个）降到 22% |

- **大目标共坐标。** 17 个可信大目标位移全为 0，所以没有全图性的明显错位。
- **小目标的数字不能直接当错位。** 拼板 `offset_montage.jpg` 显示，小目标处的 IR 窗口常是模糊亮斑，没有结构，互相关会锁到邻近纹理。位移 60 到 100 px 的估计里相当一部分可能是这类伪峰，我没有逐个人工核对。
- **同图偏移不一致。** 有 ≥2 个可信目标的 4 张图里，`003340` 两辆车是 (34,72) 与 (−12,72)，`002331` 是 (−21,13) 与 (−24,67)，单一全局平移解释不了；但同样受小目标可靠性限制。
- R19 的 `00000376` 无人机（IR 响应偏 71 到 72 px，框宽 36 px）是人工在孤立亮点上量的，本轮没有重复。

### 2.2 IR 黑边与全图尺度（Train2000 全部 2000 张 IR 图）

`tools/teammate/rgbir_border_scale.py`：

| 指标 | 结果 |
|---|---|
| IR 边缘黑边宽度 >2% 的图像占比 | **52.5%** |
| 右 / 左 / 顶 / 底 | 49.7% / 37.5% / 5.1% / 0.15% |
| 右侧黑边宽度（占图宽）分位 10/50/90 | 4.0% / 6.7% / 11.5% |

对 60 张有右侧黑边的图和 60 张无黑边的对照，各拟合水平缩放（0.80 到 1.00，步长 0.02）加小平移，与恒等变换比较梯度相关：

| 组 | 恒等相关中位 | 最佳相关中位 | 最佳缩放中位 | 缩放<0.98 占比 |
|---|---:|---:|---:|---:|
| 有右侧黑边 | 0.139 | 0.153 | 0.98 | 32% |
| 无黑边 | 0.225 | 0.225 | 1.00 | 5% |

黑边图像有轻微水平缩放迹象，但相关只提高 0.014，证据弱。

### 2.3 是否需要显式配准：不需要

大目标共坐标，小目标估计不可靠，同图偏移不一致，全图拟合收益微弱。没有稳定的全局变换，盲目配准会引入无法验证的新误差。错位的原因（视差、时间差、标定）**没有证据，保持未知。**

**黑边有真实影响：** 一半以上的 IR 图有黑边，融合时必须屏蔽无效区，否则网络会把「黑」当信号。现有 loader 对 RGB 和 IR 施加同一次几何变换（R19 已核对 `ultralytics/data/multimodal.py`），增强不会制造新错位，也不会修正原有错位。

**终止条件：** 不再扩大抽样。只有当训练出现「IR 分支有梯度但无增益」并需要区分错位与信息不足时，才对该模型的错误目标做针对性核对。

## 3. 主架构与条件备选

**主架构：D-FINE-L 基座 + 轻量 IR 多尺度侧路（有界偏移采样，RGB 坐标输出）。**

1. 完整保留强 RGB 预训练。D-FINE-L 是已有最强 RGB 异构成员（V07 代理上 +0.41 到 +0.64），训练、导出、评分工具齐全。
2. 错位处理：每尺度偏移有界（±32 px 输入像素），不强求逐像素对应，IR 只做加性补充，输出始终在 RGB 坐标。
3. 工程成本低：只在 backbone 与 encoder 之间插入模块，不改 decoder 和损失。

**条件备选：** 去掉偏移分支，只用 M2 式局部门控。仅当主架构的偏移分支不稳定（梯度异常、偏移饱和）时启用。

**没有选：** GM-DETR、IC-Fusion、DAMSDet、MS-DETR——公开实现依赖旧环境，或以 IR 为强模态（与本数据相反），或复制双大主干，复现成本高于在已有 D-FINE-L 上加侧路。Depth 首轮不引入（小目标核心有效率仅约 8%）。

## 4. 模型结构与源码

`tools/teammate/dfine_rgbir.py`（融合模块）、`dfine_rgbir_model.py`（D-FINE 注册、6 通道数据集与变换、推理核心）、`dfine_l_rgbir_b8.yml`、`train_rgbir.py`（5 个单元测试和真实 D-FINE-L 的 CPU 准入已通过，见第 5 节）：
- `IRPyramid`：3 通道 IR 经 stride 2 卷积块得到 stride 8/16/32 特征（32/64/96 通道）。
- `ScaleFusion`（每尺度一个）：RGB 特征降到 32 通道后与 IR 特征拼接，预测 K=4 个采样偏移（`tanh` 限制在 ±`max_shift_px/stride` 个格子）和 K 个 softmax 权重；对 IR 特征 `grid_sample` 后加权求和，1×1 投影到 RGB 通道数，乘门控（初始约 0.88）和无效区掩膜，加到 RGB 特征上。
- **初始化：** 输出投影、偏移预测、权重预测、门控权重全为零，所以初始输出与 RGB 模型逐位相同。
- **梯度路径：** 投影为零时，第一步反向只有投影有梯度，IR 编码器和偏移预测被屏蔽；更新后第二步起才有梯度。这是代数性质，不是永久死分支。
- **无效区：** IR 亮度均值 <8/255 的像素视为无效，面积插值到各尺度。D-FINE 本身只做 `/255`，不做均值方差归一化，所以该阈值在张量里成立（已核对 `dataloader.yml`）。
- `DFINERGBIR` 包装器：6 通道输入（前三 RGB，后三 IR）；通道数取自 `HGNetv2._out_channels[return_idx]`。我最初写成不存在的 `out_channels`，核对源码后已修。

预训练继承：RGB 路径整体用 `dfine_l_coco.pth` 和 MMD 微调配方。**IR 侧路和融合模块随机初始化，不是外部预训练，不能算作预训练继承。**

## 5. CPU 工程准入：实际结果

环境：本机独立 venv（`D:\mmd-dataenv_cpu`，torch 2.4.1+cpu，经你批准安装，未动现有环境），真实 D-FINE-L（31.24M 参数）、官方 `dfine_l_coco.pth`、Train2000 训练划分里的 6 张真实 RGB+IR 图（32 个框，不含 H600）、640 输入，**没有 GPU、没有 CUDA**。脚本 `tools/teammate/dfine_rgbir_admit.py`，原始结果 `docs/route2_evidence/round5_audit/cpu_admission_pipeline.json`。检查走真实的训练配置、dataloader、criterion、optimizer 和未修改的 `train.py`，不是另写的替身。

| # | 检查项 | 结果 |
|---|---|---|
| 1 | 预训练继承 | 检查点 1173 个键全部在模型里，无多余键。新增键 157 个：`fusion.*` 51 个，以及 `backbone.*.lab.*` 106 个（见下）。形状不符的 15 个全是类别头（`dec_score_head`、`enc_score_head`、`denoising_class_embed`，12 类对 80 类） |
| 2 | 初始等价于 RGB | 融合模型与 RGB 单模型（同一权重）输出最大差 **0.0** |
| 3 | 数据管线 | 真实 dataloader 给出 `(B,6,640,640)`，值域 [0,1]，目标里没有残留 `ir`。**同一几何：** 把 IR 文件换成 RGB 的副本、关光度增强后，6 张图的 0–2 通道与 3–5 通道逐位相等（含随机缩小、IoU 裁剪、翻转、缩放）。**光度增强只改 RGB：** 5 次里 RGB 全部改变，IR 全部不变 |
| 4 | 真实损失与梯度 | 训练模式（含去噪组）损失有限：74.9 → 75.9 → 70.6（3 步，**不是收敛证据**）。第 0 步只有输出投影有梯度（1.9e+02），IR 编码器、偏移、权重、门控均为 0；**第 1 步起四者都有梯度**（IR 编码器 2.6e+00，偏移 8.5e-01，权重 5.8e-02，门控 8.2e-03） |
| 5 | 优化器分组 | 716 个可训练参数全部进入优化器；融合与 IR 参数落在默认组，学习率 6.25e-05（骨干组 3.125e-06） |
| 6 | 推理核心 | deploy 模式，直接缩放，300 个查询，标签 0–11，分数有限。后处理输出的是原图像素坐标，**未做裁剪，会超出图像**（例如 x 最大 2446 对宽 1920）；`dfine_collect.py` 已有裁剪到 [0,1] 的逻辑 |
| 7 | checkpoint 往返 | 保存、重建、严格加载全部键匹配，输出差 0.0 |
| 8 | 真实 `train.py` 冒烟 | 经 `train_rgbir.py` 跑 1 轮（CPU，6 张图，batch 2）：退出码 0，保存 `last.pth` 和 `best_stg1.pth`，EMA 含 `fusion.*` 键，完成一次 COCO 评估。AP 为 0.0，只说明管线能跑通 |
| — | 单元测试 | `tests/test_dfine_rgbir.py` 5 项通过 |

**准入过程中发现并修复的问题：**
1. K 个采样点初始化相同，梯度也相同，softmax 权重梯度恒为 0。已给每个点不同的初始偏移方向，投影仍为零，初始等价仍成立；加了回归测试。
2. IR 分支原用 BatchNorm，batch 只有 2 到 8 时统计量不稳，train/eval 也会不一致，已改成 GroupNorm。
3. `use_lab: True`（L 的对照运行也是这样）使骨干多出 106 个 LAB 仿射参数，官方 L 权重里没有，按恒等初始化。这与 A 对照一致，但意味着 A 与官方权重也不是逐键相同。
4. D-FINE 的 `calflops` 统计和样本可视化都假设 3 通道，`train_rgbir.py` 在运行时替换这两个函数（可视化只画 RGB），**没有改 D-FINE 源码**。顺带说明：此前 D-FINE-M 的 smoke 失败是同一个 `calflops` 断言，原因不一定是我当时怀疑的配置缺项，没有再核实。

**没有覆盖（需要 GPU 或更长训练）：** 显存、速度、AMP、多步稳定性、偏移是否会训练到非零、检测质量。本机的 D-FINE 源码来自 `dfine_src.tar.gz`，没有 git，与服务器上的版本是否逐文件一致没有核对。

## 6. 尚未解决的工程风险

1. **偏移分支可能长期停在零附近**，等价于没有对齐；GPU smoke 里要记录偏移绝对值分布和门控均值。
2. **混杂：** 新增参数、额外输入、训练时长都会带来收益，必须有第 7 节的等容量对照。
3. **LAB 参数：** B 与官方 L 权重不是逐键相同（第 5 节第 3 点），对照 A 用同一配置所以可比，但与别处的官方 L 数字不可直接比较。
4. **显存未知：** A 实测 9.8 GB（batch 8），B 多一个 IR 侧路和 4 次 `grid_sample`，可能超过 10.5 GB，需要 smoke 确认，必要时降 batch 并按 batch/32 缩放学习率。
5. **服务器：** 实例已被你关机、尚未释放，开机后需要确认 `Train2000/infrared`、L 对照的运行目录和 D-FINE 环境还在。

## 7. 后续 GPU 实验方案（预案，本轮不执行，须你授权）

| 组 | 内容 |
|---|---|
| A | D-FINE-L 640，batch 8，60 轮，seed 0（已有 `run_l8_s0`，强 RGB 对照；V07 代理上 last +0.41） |
| B | 与 A 完全相同，改用 `dfine_l_rgbir_b8.yml`（6 通道，IR 侧路） |
| C（B 有正向信号后） | RGB+RGB：IR 输入换成 RGB 副本，同等新增参数，检验增益是否来自容量 |
| D（诊断） | B 的 IR 置零、跨图置换，检验 IR 是否真被使用 |

**已就绪的文件：** `tools/teammate/dfine_l_rgbir_b8.yml`、`train_rgbir.py`、`dfine_rgbir_model.py`、`dfine_rgbir.py`；候选导出用 `dfine_collect.py --rgbir`（6 通道推理，**这一条还没有端到端跑过**，第 5 节第 6 项只验证了推理核心）。

**CUDA smoke（B，2 轮）：** 记录峰值显存、单轮耗时、初始化时与 A 的输出差（应为 0）、偏移与门控统计、IR 分支梯度范数、AMP 下是否出现 NaN。

**启动命令（服务器，detached，日志直接重定向）：**

```bash
cd /root/autodl-tmp/dfine_work/D-FINE && D=/root/autodl-tmp/dfine_work/run_l_rgbir_s0 && mkdir -p $D && DFINE_ROOT=$PWD CUDA_VISIBLE_DEVICES=0 ../venv/bin/python -B -u /root/autodl-tmp/mmd/tools/teammate/train_rgbir.py   -c configs/dfine/custom/dfine_l_rgbir_b8.yml --use-amp --seed=0 -t ../dfine_l_coco.pth --output-dir $D/out   > $D/stdout.log 2> $D/stderr.log; echo $? > $D/exit_code
```

需先把 `dfine_l_rgbir_b8.yml` 复制到服务器的 `configs/dfine/custom/`，并把 `dfine_rgbir*.py`、`train_rgbir.py` 放到 `/root/autodl-tmp/mmd/tools/teammate/`。**这条命令没有在服务器上运行过。**

**晋级与停止：**
- 晋级：B 在 V07 代理上的增量比 A 高至少 0.2 pp，且 C 不能复现同样增益，且 D 的 IR 置零使增益下降；三条都满足才补第二个种子。
- 停止：B 不高于 A，或 IR 置零无影响。先查偏移是否始终为零、门控是否塌缩，再决定是否换条件备选，不盲目加种子。
- 本地增益只是探索性证据，不用固定比例换算线上成绩。

**资源估算（全是估算，没有实测）：** A 实测约 2.1 分钟/轮、9.8 GB；B 按 1.3 倍估约 2.7 分钟/轮，60 轮约 2.7 小时，含评分约 3 小时；显存见第 6 节第 4 点。服务器单价不在本地，不估算金额。

## 8. 与队长主线的交接

资产清单见第 1 节；本分支只提供只读候选、脚本和文档，不改主线。配准审计结论可直接引用：不做全局配准，必须屏蔽 IR 黑边，偏移分支有界。

## 9. 未完成项

- 融合模块在 GPU 上的显存、速度、AMP 和检测质量未测；`dfine_collect.py --rgbir` 未端到端运行。
- 小目标错位量化不可靠，不推断全数据比例；错位原因未知。
- 没有读取队长 R15/R18 的最新状态，只读了 R19 文档。
