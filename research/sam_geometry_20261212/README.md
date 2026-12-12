# SAM-G1：SAM 独立像素几何证据专项（第一轮）

- 分支 `research/sam-independent-geometry-20261212`，基于 fork `main@843d491`。交付 commit 见 Kiro `STATE.md`，以 `git log` 为准。
- 冻结预登记：[protocol.json](protocol.json)。代码只读取这份文件，阈值、种子、来源 SHA 不在代码里另存。
- 本轮授权：只写代码和做 CPU 测试。没有启动 GPU，没有在远端跑 H600，没有读 Test1000，也没有改生产代码或 main。

## 1. 科学问题与假设

问题：SAM 能否提供现有异构检测器还没有用上的像素级边界证据，并且这份证据能改善高 IoU 定位？

| 编号 | 假设 | 判据（只在 H600 离线诊断中使用 GT） |
|---|---|---|
| H1 | SAM 掩码外接框能产生比冻结候选更接近 GT 的边界 | 每个 GT 选一个主候选，比较 IoU(SAM, GT) 与 IoU(原框, GT)；统计四类结果、逐边误差和逐边方向 |
| H2 | 这份信息不只是"多一个可选框"带来的次序统计增益 | 把同一尺寸带内的相对边位移随机置换，作为对照。门槛：SAM-Oracle 在 IoU≥.90 的覆盖率比置换对照高 ≥2.0pp，且 CI 下界 >0；同时 SAM 边位移的方向正确率比对照高，CI 下界 >0 |
| H3 | 存在不依赖 GT 的可靠判断依据 | 逐个检查 GT-free 特征（SAM 预测 IoU、稳定性、填充率、外溢、连通分量、原框与 SAM 框的 IoU、尺寸、置信度）对"SAM 更好"的 AUC 和 Spearman，并给出 5 折一致性。只描述，不拟合 |
| H4 | 单框几何改善能在固定强池中兑现 | 预登记的 S1、S2 作用在 P2+ECDet2 与 P13+ECDet2 的冻结最终 Top100 上，用统一评分和 600 次场景配对 bootstrap 评价 |

Oracle（GT 选框、逐边 GT 选择）只用于诊断。原框和 SAM 整框二选一的 Oracle 不是逐边半步修正 S2 的上限。可部署收益只看阶段 C/D。

## 2. 干预位置与历史研究的关系

**主干预位置：在融合之后修正坐标。** 对冻结的 P2/P13 最终 Top100 中的每个候选，以该框为提示运行 SAM，只改坐标。类别、置信度、顺序、亲本、槽位权重、质量头、NMS、Top100 都不变。

选择这个位置的依据：

- Round8：在 V16 中，Best 有 60 个原始新增的 .90 命中，NMS 后剩 22 个，最终输出只剩 3 个。WBF 簇中有 815 个成员 ≥.90、融合框却 <.90（`docs/MMD_Round8_box_information.md`）。R29 局部检测和 R15 的情况相同。
- 在 P2+ECDet2 中，同槽替换的 ECDet 槽权重是 2/38.5。新几何经 WBF 加权平均后几乎被稀释，这种替换检验不了几何机制本身。
- 在融合之后修正时，最终候选的身份就是（图像、行号），一一对应。AP 差值只来自坐标，可以直接归因。

**与历史研究的关系：**

- **P1 / 高 IoU 候选损失追踪**（KD 执行报告"P1 候选流失机制延期"、`MMD_current_status.md`）：那条线追踪高 IoU 候选在 NMS/WBF 内部的流失，需要穿过融合的候选身份。SAM-G1 作用在最后一个有损阶段之后，不需要那套追踪，也不读写它的资产。两者互补，不重复。
- **R23–R27、R44、LOC-01..10、Corners**：它们在同一批检测器内部信息上做选框、回归或重加权，GT-free 选择都失败了。R23 的结论是 +7.655pp Oracle 主要来自次序统计。为此 SAM-G1 用置换对照扣除次序统计，并且只引入一份外部像素证据，不再拟合选择器。
- **XMA 的 P1 修正**（ROI 采样器偏 8px）：这个教训说明坐标约定必须用测试固定，见第 5 节。

**备选位置（未实现）：** 同槽替换 ECDet2。需要对 ECDet raw Top300（NMS70 后）运行 SAM，再用 `rpsb_final60_pool.predict` 重跑池。只有融合后修正有正面结果、负责人要求检验成员级兑现时，才考虑这条路。

## 3. 模型选择

| 候选 | 优点 | 不选为主模型的原因 |
|---|---|---|
| **SAM 2.1 Hiera-L（主模型）** | Meta 官方实现，代码和权重都是 Apache-2.0；224M 参数；掩码解码器带 stride 4/8 高分辨率跳连；输入按轴缩放到 1024²，1080p 的 y 方向保留 0.948 的分辨率；官方用法即 bf16 | — |
| SAM ViT-H | SAMRefiner 默认使用；Apache-2.0 | 约 640M 参数；输入按长边缩放并补边，1080p 的 x、y 都只剩 0.533；解码器没有高分辨率跳连 |
| MobileSAM、EfficientSAM、Light HQ-SAM | 快 | 只有 600 张图，编码成本不是瓶颈；轻量化是以掩码精度换速度，而本专项需要的是边界精度 |
| SAM 3 | 支持概念提示 | 自定义 SAM License（含贸易管制条款），HF 权重需申请；840M 参数；优势在文本概念，不在框提示的边界精度 |
| HQ-SAM 2（备选） | 在 SAM 2.1-L 上加 HQ token，针对边界细节 | 第三方 beta。只有阶段 B 显示"掩码稳定但中大目标边界系统性偏差"时才启用，并且需要先核对接口兼容性 |

- 官方源码：<https://github.com/facebookresearch/sam2>，固定 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`（2026-12-12 仍是 main 的 HEAD）。
- 权重：<https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt>，898,083,611 字节。运行时计算 SHA256 并写入 `evidence/config.json`。
- 配置：`configs/sam2.1/sam2.1_hiera_l.yaml`。用官方 `build_sam2` 默认设置（`apply_postprocessing=True`，单掩码不稳定时由官方回退到多掩码），掩码阈值 0。
- SAMRefiner 只借鉴提示设计的结论。它的输入是粗掩码。它的"弹性框"说明 SAM 很难越过过紧的框向外扩展。阶段 B 因此按原框外扩或内缩分别报告方向正确率。第一轮不加弹性框或其他提示变体。
- 合规：与现有强成员（COCO/O365/DINOv3 预训练）一样，属于 RULE-01 待主办方确认的公开预训练权重。只做推理，不用外部数据训练。

## 4. 实现与数据流

| 文件 | 阶段 | 内容 |
|---|---|---|
| `common.py` | — | 资产读取（经 SHA 校验，复用 `r38_r39_evaluate`、`r15_score`、`e05`）、坐标转换、预登记策略、证据读写、场景 bootstrap |
| `extract.py` | A（GPU） | 每张图只编码一次。三份来源的所有候选在同一份 embedding 上做框提示，完全相同的提示只解码一次。掩码在 GPU 上算成紧凑统计后丢弃。不读 GT |
| `diagnose.py` | B（CPU） | 主候选表、四类结果、阈值 .75/.90/.95 的覆盖、尺寸/类别/分辨率/拥挤分层、逐边误差与方向、置换对照、Oracle AP、GT-free 可预测性、门槛判定 |
| `evaluate.py` | C/D（CPU） | 在三份来源上比较 S0/S1/S2，统一评分，600 次场景配对 bootstrap，5 折差值，尺寸带 AP，判定 |
| `test_sam_geometry.py` | 测试 | 见第 9 节 |
| `launch.sh` | 天选 | 每次调用跑一个阶段，stdout/stderr 分开写日志，记录退出码 |

**冻结输入**（天选根目录 `/home/luqie/projects/mmd`，均在运行时核对 SHA）：

| 来源 | 文件 | 已记录的 mAP50-95 |
|---|---|---|
| ECDet（单模，阶段 C） | `runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_nms70_top100.json` | 56.6518 |
| P2E2（池，阶段 D，主来源） | `runs/ops/ecdet-closeout-fusion-20261210/results/V38-dual22-control-ECDet2/predictions.json.gz` | 60.3621 |
| P13E2（池，阶段 D） | `runs/ops/ecdet-closeout-fusion-20261210/results/V38-dual44-control-ECDet2/predictions.json.gz` | 60.3602 |

- GT、尺寸、清单、折与场景都来自 `mmd_r38_r39_v16.json` 指向的冻结资产（4028 个 GT，364 个场景）。
- RGB 原图路径为 `datasets/Train2000/visible/<清单文件名>`。
- 阶段 C/D 重算 S0，结果必须与已记录的 mAP 相差 <1e-12，否则停止。

**证据格式：** `evidence/images/<stem>.npz`。按来源保存每个候选的以下字段，行序与冻结文件一致：

- 原框、SAM 框（连续像素坐标，掩码为空时为 NaN）；
- 掩码面积、落在原框内的面积；
- SAM 预测 IoU、稳定性（偏移 1.0）；
- 原生 256² 掩码上的 8 连通分量数及最大分量占比；
- 图像尺寸和逐图耗时。

读取时要求保存的原框与冻结行重新换算的结果逐位一致，这样行号错位会直接报错。

**预登记策略（只改坐标）：**

- **S0**：原坐标。
- **S1**：掩码非空时，SAM 外接框替换四条边。
- **S2**：每条边向 SAM 边移动一半，前提是 SAM 边与原边的距离不超过原框该轴尺寸的 10%（实际移动不超过 5%）；超过的边保持原值。
  - 半步：把两个独立、方差相近的边估计取中点；在不知道相对方差时，这是不越过任一来源的最保守选择。
  - 10% 门：按 Round8 的中心与尺寸残差均值（|dx|/w≈.04，|log w 比|≈.09）推算，单边误差约为尺寸的 4–6%。超过约 2 倍误差的位移，更可能来自 SAM 分到了其他范围（部件、整体、邻居、碎片或遮挡物），而不是在修同一条边界。
  - 不使用 SAM 自身分数，因为它能否预测"框变好"要等阶段 B 回答。
- 评分器原本就会丢弃的无效行从不修改，所以规则不会凭空产生新的计分候选。

## 5. 坐标约定（均由 CPU 测试固定）

1. 冻结框是归一化 cxcywh。乘以 dimensions.json 的 (W, H) 得到连续像素 xyxy，不加 1。归一化 IoU 与像素 IoU 相同（已测）。
2. 运行时检查实际图片尺寸是否等于 dimensions.json，不等则报错。
3. SAM2 的框提示约定：官方训练时用 `mask_to_box`，在 1024² 缩放帧中取最后一个像素的下标，提示编码器再给每个角加 0.5。所以输入的右/下边是 `X2 - W/1024`、`Y2 - H/1024`，左/上边不变。测试用官方 `_prep_prompts` 确认它被线性映射到 1024² 帧。SAM2 训练时提示噪声为 10% 边长，这项约定对结果影响很小，但避免了右下方向的系统偏移。
4. SAM2 把 256² logits 用双线性插值（align_corners=False）放大到原图尺寸，不补边。掩码外接框用连续边：x1 取第一列，x2 取最后一列加 1。测试中，第 30–49 列、第 10–19 行的掩码得到 (30, 10, 50, 20)。
5. 写回时裁剪到图像范围，再换回归一化 cxcywh。类别和置信度从原 Box 复制；未改动的行保留原对象。

## 6. 阶段门与停止条件（预登记）

| 阶段 | 条件 | 不满足时 |
|---|---|---|
| A 探针 | 固定种子 20261212，按分辨率分层抽场景：1080p 48 个、360p 12 个，每个场景 1 张图 | — |
| B 探针 | 工程：主来源的掩码有效率 ≥0.95，主候选的 IoU(原框, SAM 框) 中位数 ≥0.5。科学：Oracle 覆盖增益（扣除对照）与方向正确率（扣除对照）的点估计都 >0 | 工程不过：排查提取，不算科学结论。科学不过：**关闭**，不跑全量 |
| A 全量 | 探针实测的秒/图 ×600 ≤3600 s | 停止并报告 |
| B 全量 | 以 P2E2 为主来源，IoU≥.90 覆盖率：SAM-Oracle 减置换对照 ≥ +2.0pp 且 CI 下界 >0；方向正确率减对照的 CI 下界 >0 | **关闭**，`evaluate.py` 拒绝运行 |
| C/D | 某策略在 P2E2 和 P13E2 上的 ΔmAP 都 >0 且 CI 下界 >0，并且 AP75 的 CI 上界 ≥0 | **关闭** |
| 通过 C/D | 只出一份给负责人的报告。不自动生产，不改阈值，不追加提示变体 | — |

- 2.0pp 是预登记的整框筛选门槛，不能由此推算 S2 的 mAP 上限。
- 探针补充诊断：用已有缓存重放冻结 S2，见 `diagnosis-probe.json` 的 `sources.P2E2.s2_vs_s0_coverage`。固定 S0 的 GT 主候选，报告 IoU≥.90 的新增、丢失、净增 GT 数；`new_missed_by_box_oracle` 是新增中原框与 SAM 整框都未达标的数量。这是覆盖变化，不是 AP，不参与任何放行或停止判定。
- 方向正确率用"减去对照"的形式，是因为检测框和 SAM 框之间的共同系统偏差（例如框偏松、掩码偏紧）会同时抬高两者的正确率。合成 CPU 测试中，随机权重 SAM 的原始正确率就达到 0.59。
- 统计口径：bootstrap 与 EB/EH 相同，按 split.json 场景做 multinomial，600 次，种子 20261207。阶段 C/D 的 AP 核心使用 `r4b_evaluate.rank_diagnostics` 与 `r9_validate_cpu.weighted_metrics`，并要求点值与统一评分器的差 <1e-9。

## 7. 依赖、显存与预算

**环境（新建前需负责人批准）：** 不改动 `.r45-envs/ltdetr` 或生产环境。

```bash
cd /home/luqie/projects/mmd
python3 -m venv .sam-envs/sam2
# torch/torchvision 与 ltdetr 环境保持同一版本（RTX5050 为 sm_120，需要 cu128 版本）
TV=$(.r45-envs/ltdetr/bin/python -c "import torch,torchvision;print(torch.__version__.split('+')[0],torchvision.__version__.split('+')[0])")
.sam-envs/sam2/bin/pip install "torch==${TV% *}" "torchvision==${TV#* }" --index-url https://download.pytorch.org/whl/cu128
.sam-envs/sam2/bin/pip install numpy==1.26.4 scipy==1.15.3 pillow
SAM2_BUILD_CUDA=0 .sam-envs/sam2/bin/pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
mkdir -p runs/research/sam-geometry-20261212/weights
curl -L -o runs/research/sam-geometry-20261212/weights/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

- `SAM2_BUILD_CUDA=0`：跳过可选的连通域 CUDA 扩展。本方案关闭了孔洞和碎片填充，不需要它。
- 阶段 B 到 D 使用已有 CPU 环境 `runs/ops/r45-production-20261207/prodenv`（numpy 1.26.4、scipy 1.15.3），不需要新依赖。

**工作量**（实际行数以运行时为准）：

- 600 次图像编码。
- 提示 ≤180,000 个：ECDet 60,000（NMS70 Top100 每图 100 个），P2E2 和 P13E2 各 ≤60,000。去重后更少。
- 探针为 60 张图，提示 ≤18,000 个。

**时间（估计，未实测）：**

- 参照：ECDet-X（约 50M 参数）在天选上 BF16 导出 600 张 1024² 图耗时 33.7 s。
- SAM2.1-L 编码器约为它的 4–8 倍，600 张编码估计 2.5–5 min。
- 解码加 1080p 放大和统计，约 0.1–0.3 ms/提示，合计 <1 min。PNG 解码约 0.5 min。
- 全量预计 5–10 min。这只是估计，以探针实测的 `mean_seconds_per_image` 为准。
- 硬上限：探针 900 s，全量 3600 s（`RuntimeMaxSec` 和协议检查同时限制）。

**显存（估计，未实测）：**

- 权重 FP32 约 0.9 GB。
- 编码器 bf16 激活约 1.5–2.5 GB。
- 每 32 个提示一块：1080p logits 约 265 MB，加中间张量和重复的 embedding，块峰值 <1 GB。
- 预计峰值 3–4.5 GB。启动前要求空闲显存 ≥6 GiB，并且非阻塞地拿到共享 GPU 锁 `runs/ops/mmd-next-stage-20261209.gpu.lock`；拿不到就直接退出，不等待也不抢占。
- 探针回执记录 `peak_allocated_gib` 和 `peak_reserved_gib`。

**CPU：**

- 阶段 B：每份来源 4 次统一评分（Oracle AP），估计 ≤10 min。
- 阶段 C/D：9 个臂，每个做 601 次加权 AP，估计 20–40 min。
- 均为单线程、nice 19。

**磁盘：** 证据约 30 MB；S1/S2 预测 6 个 gz，约 20 MB；权重 0.9 GB。都不提交 Git。

## 8. 天选运行命令

```bash
ROOT=/home/luqie/projects/mmd
SHA=<交付 commit>
# fork 为私有；用 Mac 推送或带凭据的远端获取该 commit
git -C $ROOT fetch https://github.com/LouisLu010/multimodal-object-detection.git research/sam-independent-geometry-20261212
git -C $ROOT worktree add $ROOT/runs/research/sam-geometry-20261212/src $SHA
L=$ROOT/runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212/launch.sh

# 1. 探针（GPU，确认 Train2000 训练不占卡、锁空闲）
systemd-run --user --collect --unit mmd-sam-g1-probe -p RuntimeMaxSec=900 -p MemoryMax=8G bash $L probe
# 2. 探针诊断（CPU）；读 runs/research/sam-geometry-20261212/diagnosis-probe.json 的 gate.decision
systemd-run --user --collect --unit mmd-sam-g1-dprobe -p MemoryMax=4G bash $L diagnose-probe
# 3. 仅当 decision == run-full：全量（复用探针的 60 张）
systemd-run --user --collect --unit mmd-sam-g1-full -p RuntimeMaxSec=3600 -p MemoryMax=8G bash $L full
# 4. 全量诊断；gate.decision == run-stage-CD 才继续
systemd-run --user --collect --unit mmd-sam-g1-dfull -p MemoryMax=4G bash $L diagnose-full
# 5. 阶段 C/D；读 strategies/report.json 的 verdict
systemd-run --user --collect --unit mmd-sam-g1-eval -p RuntimeMaxSec=7200 -p MemoryMax=6G bash $L evaluate
```

- 监控：`systemctl --user status mmd-sam-g1-<x>`，日志在 `runs/research/sam-geometry-20261212/logs/<stage>.{stdout,stderr}.log`，退出码在 `<stage>.exit_code.txt`。
- 同一阶段不会重复启动。
- 提取可以续跑：已有的逐图证据会跳过。如果模型、来源或代码身份变了，脚本会拒绝写入同一证据目录。

## 9. 验证状态

| 项目 | 状态 |
|---|---|
| 静态检查（pyflakes、py_compile、bash -n、JSON） | 通过 |
| 协议中的来源 SHA 与已记录 mAP，对照仓库内回执 | 通过 |
| 坐标往返、归一化与像素 IoU 等价、SAM2 提示约定 | CPU 测试通过 |
| 掩码到连续外接框、空掩码、全图掩码、连通分量、稳定性 | CPU 测试通过（合成 logits） |
| 官方 sam2@2b90b9f 的提示路径与原图尺寸后处理（随机权重 Hiera-T，CPU） | CPU 测试通过 |
| S1/S2 只改坐标，保持类别、分数、顺序和对象身份 | CPU 测试通过 |
| 阶段 B 能区分"有信息"（SAM=GT）与"纯噪声" | CPU 合成测试通过 |
| 阶段 C/D 统一评分与 bootstrap 核心一致，判定逻辑 | CPU 合成测试通过 |
| 真实入口全链：600 图、4028 GT 的合成 H600 根目录，依次跑 probe、diagnose-probe、full（复用 16 张）、diagnose-full、阶段 B 停止规则、强制放行后的 evaluate | CPU 通过（随机权重，约 12 min，`SAM_G1_E2E=1`） |
| 真实冻结资产（天选上的 SHA、行格式、图片尺寸） | **待验证** |
| GPU 运行、bf16、显存峰值与吞吐 | **待验证** |
| SAM2.1-L 真实权重的加载与掩码质量 | **待验证** |
| 任何科学结论（H1–H4） | **尚无。没有在项目数据上运行过 SAM** |

```bash
python -B research/sam_geometry_20261212/test_sam_geometry.py                  # 约 1 min
SAM_G1_E2E=1 python -B research/sam_geometry_20261212/test_sam_geometry.py     # 加上全链，约 13 min
```

## 10. 风险对照

| 风险 | 处理 |
|---|---|
| 紧致外接框不符合标注规范 | 逐边、分尺寸报告 SAM 相对 GT 的有符号偏差（`median_outward_*`）；S2 只走半步并设门 |
| SAM 只分可见部分，GT 含遮挡部分 | 按 GT 间 IoA 分为孤立、接触、重叠三层；S2 的 10% 门拒绝大幅内缩 |
| 细长、交通工具、小目标、拥挤实例碎裂 | 记录原生分量数和最大分量占比；类别、尺寸（含 <16px）、拥挤分层 |
| 以检测框为提示，不完全独立 | 报告原框误差与 SAM 误差的逐边相关、"四边位移都在 0.5px 内"的回声比例，以及置换对照 |
| SAM 的掩码质量分数不等于框质量 | 分别报告 SAM 预测 IoU 对"SAM 框 IoU≥.9"和对"SAM 比原框好"的 AUC，以及十分位表；策略不使用它 |
| IR 域差异、RGB-IR 错位 | 第一轮只用 RGB，GT 在 RGB 帧中 |
| 极小目标缺少像素证据 | 单独设 <16px 层；SAM2 在 1080p 下原生掩码网格的一格约为 7.5×4.2 px |
| Oracle 增益不等于可部署规则 | Oracle 与置换对照只用于判断信息是否存在；可部署结论只看 C/D 的预登记策略 |
| 单框改善不等于强池收益 | 阶段 D 直接作用于冻结的 P2/P13 最终输出，要求两池同时显著 |
| 选择偏差 | 策略和阈值在看到 SAM 输出之前冻结；探针按种子抽样；不做阈值或提示扫描 |
