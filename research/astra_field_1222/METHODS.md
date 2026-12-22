# 复验与资产边界

本分支基于 `5efa0503f2e2848aa3d704bc923fda50566a8293`。研究使用天选现有 Fusion CPU 和 [上一轮原始执行环境](../codex_new_boxes_1222/METHODS.md)。代码在本目录，实际入口如下。新增脚本执行前复制到独立目录，进程运行期间没有覆盖其执行脚本。文档随阶段更新。没有修改历史作业、现有生产配方、队列或测试集。没有新增外部模型、依赖或数据，历史 COCO Mask R-CNN R50-FPN V2 与 DINOv2-S/14 的来源和竞赛准入沿用原研究记录，未据此批准生产。

## 数据与读出

天选目录为 `/home/luqie/.local/share/mmd-q-ssd-20261221/astra-field-1222`（下称 D），同级目录 `codex-new-boxes-1222` 保留历史数据读取、原生发布、评分和只读特征。项目根 `/home/luqie/projects/mmd`。本机 git 树和天选项目树不同，部署身份以 D/src 快照及锁定依赖为准。Fusion Python 在 `/home/luqie/miniconda3/envs/fusion/bin/python`。挂载源核验为 `/dev/nvme0n1p3[/MMD-Astra-Q-20261221]`，ntfs3。新建时可用 107 GiB，根分区约 1.2 GiB。所有训练、预测、临时文件及日志放在研究盘，-B 禁用 Python 字节码，CUDA 不可见。CPU 单元 Nice 19、I/O idle、CPUWeight 1、每单元 CPUQuota 100%。重回放串行使用共享 replay-heavy.lock 和 CPU 6。没有用 PSI 或温度调度。

- 冻结清单来自 `.e02-split` 和 `runs/research/c3r-20261214a/{A,B}.json`，场景使用原 S。A/B 场景互斥，A 5093 个目标，B 700 图 290 景 5296 个目标。B 重复用于开发，整体选择过程不独立。B 的 F/R/D 为旧三路已存任意分数原始候选，名称中的 F 与本轮读出 F 不同。H600 有 364 景、4028 个目标，145 张新场景图有 925 个目标。H600 多次被项目研究使用。H 标签只用于封存后评价。
- 前轮 COCO 权重 `73cbd019…`、432 张量，1024×576 RGB、256 RPN，冻结 1024 维 RoI 表征。B 的 F 等于前轮 A700 训练的 O（含共享残差），本轮 B 和每景一帧原始输出与历史逐行相等。正式 H 的 F 为 E5 分类器 `5a6a4361…` 和 COCO 前景条件均值回归，H 的 F 也逐行对齐历史 CPU F。两个域的父头不同。B 无 E5 监督参与。J 组使用前轮冻结 18×32×384 DINOv2 令牌。IR 提议从同名同尺寸红外图实际前向产生，保留原三通道并转 RGB 顺序，不假定辐射值。640×360 的两个 RPN 都用同一官方权重和前 128 条自然提议，映回 1024 后在未翻转的 RGB 上重测。横向反射仅作用于 M 的坐标。I/V/M 各自独立解码，OI/OV/OM 各自把提议和原始 256 条共同送入一次相同原生解码。
- 主指标调用官方 E05，12 类 mAP50–95。源分数 .001、同类 NMS .70、最多 300，E05 每图最多 100，IoU 数组 .50 至 .95。单模对实际置信度顺序做同类一对一。H 的配对代码逐项比对官方 120 个 AP，验证逐目标赢家是否命中。B 300 次、H 600 次按场景配对重抽，种子 20261207，区间仅描述固定数据和权重下的抽样不确定性，不含训练随机性、多重比较或路线选择。AP 差按百分点评价，不将 TP 变化替代 AP。
- H 两池为前轮 27 路研究基准 A，分别固定追加 ×2。J/D/K/Y 对每个池先复核全部 600 图 A，再按历史入口盲合成。[后继入口](continuation.py)复用同次父池校验及完整身份钉扎，再查每池首帧，所有新增流仍回放全部 600 图。对已单独评过的流检查盲输出逐行同一，复用单模 NPZ。上轮 CT/F 直接读取。没有改权重、门限、合成器或得分。两池共用同一批图，不能视为独立重复，更不能代表线上 #250。

## 训练与来源审计

[原计划](PLAN.md)及[补全假设](PARTS.md)记录探索顺序。所有学习臂均为 CPU FP32，固定特征，训练的是独立小头。按图排序后每轮随机种子 46 加轮号。无 AMP/EMA，AdamW、衰减 .01，35 步预热后余弦到约 10%，分臂裁剪 5。非有限损失或梯度在更新前中止。J/D/K/S 用五遍 × 140 步、峰值 .002，对齐前轮局部头，B 每批 5 图、H 每批 10 图。补全按 O 的十遍 × 70 步、峰值 .0005，B 每批 10 图、H 每批 20 图。批次是特征图批次，未开 GPU。各实验从第 1 轮完整状态重启并连续训练到固定 Final。每轮文件含模型、优化器、Torch RNG、轮次、成功步、输入配置和历史。调度器无独立可变状态，由步数和冻结函数恢复。采样使用局部确定性随机源，轮末游标即下一轮起点。未承诺任意步恢复。固定权重和共享缓存不复制。

- [field.py](field.py) 的四个带方向响应读自解码框内外同轴位置，半宽或半高的 .55 和 1.3 倍，双线性取样。回归投影依次读右、左、下、上差并直接预测 BoxCoder 四分量的残差，不等于显式四边损失。分类读取四向平均差。K 用初框，D 用修正框且断开坐标梯度，J 仅对训练正位开放坐标梯度，S 在 K 架构下把令牌平移半幅。K 的 Y/R 在发布前拆出分类/回归，未重训。J 训练记录的梯度为抽样小批次分类与定位对回归层的范数及夹角余弦。
- [parts.py](parts.py) 先按普通 IoU ≥ .5 的最大重叠归属。无常规归属时，若且仅若存在唯一 IoU ≥ .15 且覆盖较小框至少 .85 的对象，按面积区分局部与包含。T 用 1+12×3 联合 softmax，U 折叠关系，Z 全局打乱关系保留正确目标。类概率对关系求和，取对应类最大联合概率的关系回归。锚点、回归均值、初始化、步数和每个目标框不变。对照 O 是历史训练头。
- [conditional.py](conditional.py) 和 [conditional_h.py](conditional_h.py) 只训练常规背景提议。新头使用背景加 12×2 分类、两个共享回归残差。原前景与原背景概率乘新头两个条件事件共同构成每类边缘概率。每类只取一个原生坐标，仍由该类最大路径决定。N 只把其 GT 没有任何 .50 RPN 提议的片段作为正例。Q 从全部片段按类别及关系分层等量随机取样，含部分真实缺框，训练中不按验证反馈选对象。相同总样本量不保证相同难度或场景分布。两域 N/Q 训练均从零初始化的残差和相同随机分类头出发。
- [parts_score.py](parts_score.py)及[来源复核](origin_audit.py)先找 E05 的实际获胜行，再按类、坐标和分数回到原始提议和预测关系。歧义单列。字段 low_correct_mode 只表示赢框来自相对该 GT 的低 IoU 提议且选择了非普通模式，不主张推断出了人工关系真值。no_old_decode 还要求原头所有提议即使无分数门限也没有达标解码框。红外同样追溯赢家是否来自附加 128 行。成熟池记录的是同一 GT、同一阈值下的支持与得失，未追溯合成坐标的因果来源。严格缺框定义为旧池全部流任意类均不到该 IoU，旧池本身可能已靠合成命中。

## 复验入口

只读汇总见 [evidence](evidence/)。原机从 D 运行，生产者有排他写保护，以下为执行记录，勿对已有结果直接重跑。新复现须给脚本中的研究目录更换唯一名称，保持与前轮缓存同级，使用同一研究盘。历史依赖未重新安装。

```bash
for i in 0 1 2 3; do bash src/dispatch.sh ir$i infra $i 4; done
# 所有分片完成后
bash src/dispatch.sh measure-ir measure ir
bash src/train_job2.sh fields-b2 B JDKS
bash src/dispatch.sh measure-b measure B
bash src/train_job2.sh fields-h H JDK
bash src/dispatch.sh parts-b surgery B
bash src/dispatch.sh measure-parts measure partsB
bash src/dispatch.sh parts-h surgery H
bash src/dispatch.sh replay3 replay3 partsH
bash src/dispatch.sh native-fields native_h partsH
for i in 0 1 2 3; do bash src/dispatch.sh hi$i infra_h $i 4; done
# 所有 H 分片完成后
bash src/ir_job.sh hi-finish
bash src/parts_job.sh parts
bash src/dispatch.sh part-score parts_score
bash src/cond_job.sh conditional
bash src/cond_h_job.sh cond-h
bash src/dispatch.sh native-cond native_cond
bash src/dispatch.sh origin origin_audit
```

按前述依赖分别等待已提交单元实质完成。早期失败快照单独收在 [failures](failures/)。fields-b 因切目录后找不到相对路径退出 1，用绝对路径的 train2 恢复。replay 首次缺 CPU 6 亲和性退出 1。replay2 因本地 sed 失败产生零字节脚本，进程退出 0 而没有执行任何评分，不能算成功。replay3 才实际完成亲和性设置并进入回放。原生日志保留历史合成器零面积候选告警。没有覆盖失败收据。

正式接续为 `bash src/follow_job.sh cond-pools conditionalH`、`bash src/dispatch.sh field-audit mature partsH`、`bash src/dispatch.sh tri concentration` 与 `bash src/dispatch.sh intersections intersections`。31 个单元累计约 117.73 CPU 核分钟，含提议提取、训练、推理和评分，2 个历史失败及 1 个空脚本单独标明，其余均完成。无存活计算负载，systemd 的 active/exited 表示保留退出状态。运行本目录 `python3 verify.py` 可只读核对源快照、断点记录和单模/双池统计，不重新执行推理。
