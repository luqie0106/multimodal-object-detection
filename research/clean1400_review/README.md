# Clean1400 独立复审与训练机交接 · 2026-12-18

**首选先做三类原图裁剪复核，预计占用空闲机器 8–25 分钟。** 只给已入选的 sign、car、light 改分。若实现正确但真裁剪和打乱对照效果相当，停止这版复核，下一笔预算给逐边定位。没有任何新 AP 结果或线上涨幅预测。

## 项目基线与进展

已 fetch origin。独立工作树基于 `211a194`，原工作区 `route2-teammate`、main 和两份线上包均保留。只读入口公钥登录成功，未验证重启。Git 中主人的[线上记录](https://github.com/luqie0106/multimodal-object-detection/blob/b96da78/research/production_opportunity_pinned/swin_add_realhs/LB_ONLINE.md)已记载 Swin L+B ADD2 RealHS **61.8%**（ZIP 93e61055…），比原 61.7%（4c40c712…）高 0.1 pp。另有 [1280+B2 的 61.3%](https://github.com/luqie0106/multimodal-object-detection/blob/fca5863/research/production_opportunity_pinned/test1000/ONLINE.md)。均为人工回报，未独立查榜。Swin-L E6 已有结果，E24 续训方案见 d8eb630，Swin-B E10 恢复及后续调度准备见 4cd527b、b291a4c。未把方案登记当作训练完成，未查询或改动实时队列。无需再占用新模型迁移和家族权重搜索的预算。

这次新增统计只针对 **Clean1400-25 的 H600 S0**。25 路清单文件可见，按 SHA256 核对封存 S0、评分、H600 真值、场景、B700 F_A 候选与标注计划。未逐一重读训练权重或重跑检测。B700 的 F_A 由 Train1400 内 A700 训练，B700 是其场景分离的另一半。它仅用于后续头部监督和样本计数，不参与 H600 投票或替代 Clean1400 模型。未使用 Full、Mixed25 或 Test1000 候选作新分析。

### 实际输入输出

- [槽位清单](../clean1400_homology/stream_inventory.json)与 [S0 实现](../clean1400_homology/s0_core.py)中，0–11 为多个 YOLO 视图，合计 3.5。12 RT 与 13 D 各 2。14 RF 和 15 W 各 4。16 R6、17 R7 各 0.5。18 XFinal、20 C3、21 Best79、22 C4、23/24 LT Final/Best 各 4。19 R34 无独立同源亲本，缺席。25 IRX Real 为 2。总重 42.5。生产 26 路总重 46.5。W 全图和四窗已合为一路，LT 两个端点来自一条训练轨迹。
- YOLO、W、LT 保留既有过滤，其余走 NMS70，IRX 先过滤 0.001。归一化中心宽高改为角点并裁至 [0,1]，WBF75 平均、0.001 截断，取前 200。另接原生 C4 NMS90 和 Best79 NMS70，分数乘 4/42.5，以类别和精确坐标去重保留大分。[融合实现](../r44_production/fusion.py)
- [信用特征](../../r38_r39_credit.py)是 8 个上下文量及 R6/R7 各 12 个见证量，按 0.50/0.75/0.90/0.95 对同类见证计总量、新量、差量。相同见证在同一阈值下会被先到的候选消耗。TransferExpanded 未拼入旁路来源独热码或裁剪像素。最终分数为 sqrt(p × clip(u,0.001,1))，同类 NMS90，过截断取前 100。
- [S0 的边界](../clean1400_homology/STAGE1_RESULT.md)为冻结 H600 场景折外信用头，部分端点曾在 H600 选优。Clean 限定检测器训练图像暴露。455 图仍与 Train1400 共享场景，因此这里可以探索机制，不能声称独立确认。生产另有 SAM33 插值、Agree20 按掩码一致性衰减（空掩码回退）及 HS 在 IoU [0.50,0.995) 以 0.03 系数引入备份，再联合取前 100。换提示框后原 SAM 缓存不能直接套用。

## 两个影响投资次序的发现

### 场景差中有很大的空类效应

600 图、4,028 GT、59,973 条预测。封存 12 类 mAP50–95 为 **60.48056%**，AP50/75/90/95 为 85.11917、65.93145、28.26711、11.26792%。[E05](../../e05_competition_eval.py)按类全局稳定排序、各 IoU 档分别贪心占用未匹配同类 GT，严格 recall > 采样点。无 GT 类返回零，仍进 12 类均值。合成测试也覆盖这一约定。

|H600 分组|图数|tricycle GT|原 12 类 mAP|只看共同有 GT 的 11 类|
|---|---:|---:|---:|---:|
|共享场景|455|10|62.06373%|59.95305%|
|新场景|145|0|53.48356%|58.34570%|
|差值| | |8.58017 pp|1.60734 pp|

tricycle 在共享场景 AP 约 85.28%，单类对原差值贡献约 7.11 pp。改用 11 类还改变了分母。新场景 boat 仅 2 个、uav 仅 3 个，剩余差值也混入了类别构成和样本误差。**正式评分始终用 12 类**。不能由 8.58 pp 推出严重场景过拟合，也不能由 1.61 pp 排除它。故撤回上一版优先做遮挡合成的建议。

### 高分段有大量远离标注的框

诊断时按每类 GT 数 N 取该类全局最高分的 N 条，仅用于统一观察范围。TP50 为贪心命中。远框指与任意类所有 GT 的最大 IoU < 0.10。空类图列只统计远框所在图无该类 GT 的情况。中间档指最佳同类 IoU 在 [0.50,0.75)，不代表可修复数。这些列并非互斥分解。部署时没有 N、GT 或空类图标志。

|类|类 AP %|N|TP50|远框|其中图内前20|其中空类图框数 / 图数|中间档|
|---|---:|---:|---:|---:|---:|---:|---:|
|person|57.76|1542|1293|118|90|22 / 11|310|
|boat|68.24|40|35|4|3|1 / 1|6|
|animal|63.26|833|724|65|60|1 / 1|153|
|seat|79.12|161|141|9|9|3 / 3|9|
|sign|47.91|218|156|41|38|24 / 18|32|
|bicycle|50.86|203|155|30|27|8 / 3|39|
|car|58.48|439|352|68|68|59 / 19|68|
|ball|33.64|25|16|4|4|4 / 3|5|
|light|57.09|412|303|92|91|80 / 25|29|
|garbage can|64.21|74|65|6|4|6 / 6|10|
|uav|59.92|71|67|2|2|1 / 1|16|
|tricycle|85.28|10|9|0|0|0 / 0|1|

sign、car、light 共 201 个远框，197 个在图内前 20，163 个在没有同类标注的图上，201 个均进入拟议的 0.05 复核范围。三类前段在 0.50 下重复占用造成的失败为 0。不能将这些框全部判为背景，可能有漏标、极端尺度错误或跨类近邻。[旧背景审计](https://github.com/luqie0106/multimodal-object-detection/blob/319305d/research/pool_error_label_noise_20261212/README.md)也指出缺少可部署证据。这里提出用独立像素复核去验证。

另一端，图内 91–100 名相比前 90 新覆盖的同类 IoU≥0.50 GT 只有 6 个（5 person、1 animal）。这是现有输出上的几何覆盖，未观察被截断的第 101 名以后。不能断言放开 Top100 无效。ball 只有 25 GT，24 个已有同类 IoU≥0.50 框，17 个达到 0.75。低 AP 本身不足以证明需要更多 ball 提案。

## 历史判断复核

|问题|核对结果与决策|
|---|---|
|优化对象是否错位|[Clean 几何实测](../clean1400_homology/WBF_P1_RESULT.md)中 TransferGeometry 的 AP95 +1.88 pp，总分 −0.32357 pp。删 YOLO 几何 −0.10117 pp，FamilyMedoid +0.01728 pp。优先总体 AP。微正可保留，但不重复正在推进的 medoid。|
|高 IoU 框为何丢失|[C4/XFinal 账本](https://github.com/luqie0106/multimodal-object-detection/blob/5e0f348/research/c4_xfinal_suppression/RESULT.md)显示 C4 同实例框常在末端 NMS 被压，XFinal 很多在融合后已不可达。单调 NMS 阈值不能解决两个阶段。LT 共重 8 且训练轨迹相关，R6/R7 同时参与投票和见证，有重复证据的机制风险。仅凭权重无法证明异构检测器受压。|
|为何不重新学习整套解码|[Hybrid-QF V1](https://github.com/luqie0106/multimodal-object-detection/blob/72310c6/research/hybrid_qf/der_set/B700_OPEN_FAILURE.md)只有 5.84% 种子越过分类门，70,000 行变成 10,024 行。[V2](https://github.com/luqie0106/multimodal-object-detection/blob/8bd8db0/research/hybrid_qf/dref_recovery/formal/RESULT.md)相对同端点损失约 27 pp，打乱视觉反而更好。复核器禁止删框、改类别或重新分配席位，并保留打乱对照。|
|是否过早否定模型|[C4 续训](https://github.com/luqie0106/multimodal-object-detection/blob/79d3e26/docs/MMD_C4_Final120_20261211.md)单模 +2.053 pp，旧双池只有约 +0.03 pp。训练程度与融合兑现需分开判断。Swin 延训已有执行者。|
|是否过早淘汰模态|[IRX](https://github.com/luqie0106/multimodal-object-detection/blob/f628945/docs/evidence/r12-irx-20261213/README.md)单模 real/zero/shuffle 57.0991/57.3320/57.3620%，池中只接 real，无法证明互补来自 IR。[CMGA-R](https://github.com/luqie0106/multimodal-object-detection/blob/fdf668a/research/mcf_local_mechanisms/cmga/RESULT.md)在 B700 相对 F₀ +0.06231、相对 RGB +0.13147 pp，受原有硬门限制，仍有保留价值。[HIF-Depth](https://github.com/luqie0106/multimodal-object-detection/blob/dae30e0/research/depth_input_lineage/HIF_DEPTH_RESULT.md)原码和掩码短训的池收益很小，未支持再次注入同类信号。|
|数据与上线迁移|[评估审计](https://github.com/luqie0106/multimodal-object-detection/blob/1dd3cdc/research/h600_evaluator_audit/REPORT.md)与当前 E05 一致。未找到足以断言当前生产存在系统坐标错误的证据。历史 ROI 采样曾需半 patch 修正，交接仅取 corrected 版本与原图裁剪。旧 Hybrid X 在 S0 正向、RealHS 人工回报低于母体，见[迁移记录](../clean1400_homology/README.md)。H600 正负只是一项证据。|

## 三个独立方向，按预计单位时间价值排序

### 1 · 原图局部复核，只调整三类的相对排序

**为什么先试。** 信用头知道有多少见证和重叠，无法重新观察该区域。三类前段的远框多，且少有同类重复。原图放大再分类能检验模型是否只是借助背景做出一致判断。外部 [DCR 表 4](https://arxiv.org/pdf/1803.06799#page=13) 中 FPN 在 COCO minival 由 38.2 到 40.2，FPN-DCN 由 41.4 到 42.6。[原实现](https://github.com/SHI-Labs/Decoupled-Classification-Refinement)训练了额外分类网络。本方案把它缩成冻结特征加线性头，效果未知。

**可运行交接**见 [输入与标签](clean_inputs.py)、[GPU 提取及评分](crop_study.py) 和 [CPU 测试](test_crop_study.py)。

1. 读取 `runs/research/r19-lf-e0-20261215a/inputs/B.json` 的 700 图 209,996 条 F_A 原始行，及 `runs/research/align_next_p1_corrected_20261209/plan.json`。将已裁剪的原图像素角点按各图宽高转归一化 cxcywh。逐图逐类按原分选至多一个正例和一个负例，分数至少 0.05。同类 IoU≥0.5 为正，所有类 IoU<0.1 为负，中间丢弃。样本身份为 stem、原始行号、类别与原框。三个头的正负数量为 sign 142/439、car 141/261、light 166/454。共 449 正、1,154 负。
2. 推理只读取 `runs/research/clean1400-base-s0-20261218a/output/Clean1400-25.json.gz`。按同一分数下限取 421、790、799 行，无类别图像先验。对两端都在 `datasets/Train2000/visible` 上以原中心放大宽高到 1.25 倍，裁到图边，RGB 双线性缩至 224 方图，ImageNet 标准化。B700 负样本分数中位数为 0.169/0.122/0.124，H600 三类前段远框中位数为 0.475/0.458/0.556。采样和打分方式不同，不能直接校准两者。高置信难例迁移不足是首要失败风险。
3. 复用 [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) 外部 COCO 初始化 `weights/pretrained/deimv2/deimv2_dinov3_x_coco.safetensors`，205,313,972 字节，SHA 前缀 c15e1860。仅严格装入 backbone.dinov3 下的 ViT-S/16+，跳过所有 MMD 检测头。源码取 corrected 目录下 DEIMv2-f005f50…，按[原抽取逻辑](https://github.com/luqie0106/multimodal-object-detection/blob/2c6fa2f/research/align_next/ir_probe.py)走 RoPE 和末层 norm，去 CLS/storage 后平均 patch。无反传，BF16，批 8。图像逐张读取，无裁剪落盘。
4. 逐类对向量做 L2 单位化，用类别正负总权相等、权重和为样本数的岭回归拟合 ±1，截距不罚，正则为 1。只用 B700 求中心和参数。令 z 为有符号预测，惩罚 v=clip(−z,0,1)，新分 s′=s−0.5(s−0.05)v。最大减去超出下限部分的一半，保持所有框、类别、几何、原行号和相同分数的先后次序。未命中范围的行逐项沿用。不重新做 NMS。
5. 原分、真实复核、同类同 0.1 分区内按种子 1400 置换惩罚三路。后两路写入独立 gzip 后才读取 H600 真值。E05 重新稳定排序并计算总体 mAP50–95，同时复现封存基准。若原分不能复现，查输入或排序。若惩罚为零，先查实现和特征。若打乱相当或更好，没有证据表明局部内容起作用。若真裁剪优于打乱且总分有竞争力，即使仅有微增，也值得考虑一次固定生产验证。辅助看受损类别和空类图集中度，禁止依据 H600 连续调参。

**执行者操作**。在获授权的独立时段，使用主机已有含 torch、safetensors、Pillow、NumPy 的环境，从这份独立分支根目录执行。第二段是待授权的 GPU 作业。数据根可替换为主机同一项目根，须包含 E05、源码和权重。新目录必须不存在且位于数据根外。现有 SSH 权限不意味着允许提交作业。

```bash
python -B research/clean1400_review/test_crop_study.py -v
python -B research/clean1400_review/audit.py /mnt/mmdreadonly
```

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/clean1400_review/crop_study.py /mnt/mmdreadonly \
  "$HOME/mmd-work/crop-1400-v1" --run-approved-gpu-study
```

产物为 heads.npz（按 4、6、8 存储 w 和中心）、crop.json.gz、shuffle.json.gz 和 result.json（含三路分数、改分数、用时和 PyTorch 峰值保留显存）。失败后保留目录，以新目录重试。Linux 数据源强制字节哈希，Windows 合成测试只为本地源码允许 CRLF 归一化。结果及模型均不入 Git。

**迁移边界**。目前只有 S0 研究入口。若后续授权，在另存的同一生产基准上，以 S0 原始行 ID 提取惩罚，保持 SAM 提示和掩码不变，将新分送入原 Agree20 并重算依赖分数的 HS 与联合 Top100。不能取最终 ZIP 直接改分模拟此链。仅同图同提示且预处理和 SAM 身份一致才复用缓存。不可把 61.8 的 Swin 增量与任何 S0 增量相加。没有 Test1000 代码、写包或自动上传。

### 2 · 原图逐边分类定位，保留实例和分数

person、animal、bicycle 前段有 310、153、39 个最佳同类 IoU 在 0.50–0.75 的框。候选内部的共识几何无法看到边界在哪里。[SABL 表 6](https://arxiv.org/pdf/1912.04260#page=12)在其设置下以逐边分桶替换常规回归，36.4 到 38.3 AP，有 [MMDetection 实现](https://github.com/open-mmlab/mmdetection/tree/main/configs/sabl)。[历史 CAS-R](https://github.com/luqie0106/multimodal-object-detection/blob/9808a6f/research/cascade_refiner/RESULT.md)两个头都实际移动 0 框，不足以判定像素边界没有价值。此处直接预测每条边，避免先选一个整框，也绕开前次零触发的决策接口。

- B700 F_A 中取分数≥0.05，与同类 GT 贪心一对一 IoU≥0.5 的框。每个实例取原框和一个固定种子 ±6% 的边扰动，排除匹配歧义（前两 GT IoU 差 <0.1）。原图 1.5 倍上下文至 320，冻结同一 ViT 的 20×20 patch 图。按真实裁剪起点、缩放和 patch 中心坐标采样四条边内外的窄带，沿边分成四段，拼接相邻带均值和差值。
- 每边预测相对宽或高的 −8% 到 +8% 共 9 个偏移桶，训练标签由同一 GT 的四边给出。共享轻量线性分类器，交叉熵，训练 10 轮，水平和垂直分别共享、右下边镜像，保留零偏移类。用期望偏移的一半更新，最大 4%。有另一个同类 S0 框中心落在本框内且两者 IoU<0.8 时不移动，避免把邻居边界吸进来。非法或裁边不可见回退原边。保持分数、席位和顺序。
- 最小对比为同一批 Clean1400 三类 S0、原坐标对预测坐标。输出总 AP、实际改框数、各阈值的一对一匹配损益。若只改善 AP95 且总体损失，降低优先级。若零改动，记录触发原因。真有价值时再处理 SAM 新提示成本。该方向尚未编码。

### 3 · RGB 与 IR 分开判断图中类别是否出现

三类 201 个远框中 163 个发生在空类图，适合测试跨图排序。全图证据与局部放大可能给出不同结论。[Seeing without Looking 表 2](https://arxiv.org/pdf/1912.12290#page=7)的 Cascade R-CNN R101 在 COCO val2017 经上下文重排由 42.1 到 42.8，[开源实现](https://github.com/LourencoVazPato/seeing-without-looking/)采用检测上下文。[IAF R-CNN](https://arxiv.org/pdf/1803.05347#page=8)用图像级光照调节 RGB/热成像权重。两者仅支持各自的组件思路，未验证本项目的图级缺席判断。

- Train1400 用 plan 中的类别存在位作监督，不依赖 F_A 检测。按 corrected 探针的 visible、infrared 同名文件分别解码为 RGB 三通道。各自缩至 448，冻结同一 ViT，以全局均值及每通道最高 5% patch 均值拼接，每模态每类训练一个平衡岭回归头。尽量保留局部小目标证据，不要求像素级跨模态对齐。H600 红外目录的 600 个同名 stem 已核对，内容质量未复检。
- 只在图内所有同类候选都可能缺乏场景支持时降分。RGB 单支取 v=clip(−zRGB,0,1)，双支取 v=min(vRGB,vIR)。s′=s−0.25 max(s−0.05,0)v，同一图同类排序保持不变。IR 能撤销对整图的部分惩罚，不会单独制造新检测。与 IRX 直接投票、CMGA 局部调制、HIF-Depth 原码注入有不同的可检验作用。
- 同一遍特征做基准、RGB、双支和固定乱序 IR 对照。若双支不优于乱序，不能声称额外模态有效。若 RGB 已经有效，可只保留单支。图中稀有真目标可能被整图压低，场景重复还可能让其记住标注习惯，故排第三。该方向尚未编码。

### 资源预算与取舍

以下为 RTX 5050 Laptop 8 GB、主存 16 GB、Ubuntu、PyTorch 2.7.1 + CUDA 12.8 的**规划估计**，假定单作业、已有本地资产、顺序解码，无联网、无排队、无生产 SAM。历史 corrected P1 记录约 380 秒完成 1,400 图的 RGB/IR 大图特征阶段，峰值 reserved 约 604 MiB。这里的分辨率、批量与 I/O 均不同，不能线性外推。显存预算含运行开销，主存为新增进程预算。

|优先级|工作量|GPU 活跃估计|CPU|显存预算|主存预算|新增磁盘|总墙钟估计|
|---|---|---:|---|---:|---:|---:|---:|
|1 局部复核|3,613 个 224 裁剪，批 8|1–6 分|1–2 核|1–3 GiB|2–5 GiB|<0.1 GiB|8–25 分|
|2 逐边定位|按 GT 上限及 H 候选约 1.6 万以内 320 裁剪，批 4，流式只存条带|6–30 分|1–2 核|1.5–4 GiB|3–7 GiB|0.3–1.5 GiB|25–90 分|
|3 整图存在性|4,000 张 448，批 2|3–15 分|1–2 核|1–3 GiB|2–5 GiB|<0.2 GiB|12–40 分|

同赛题 [Air 公开仓库](https://github.com/Air-0000/AIC2026-multimodal-detection)提供工程参照。[固定版本 CAA 实现](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/deim/deim.py#L565-L600)对已有 640 输入横向插值再取片，不能恢复已丢失的细节。公开方案没有给本机同预算可复现增益，且高分辨率投票路线已有执行者。这里优先原图重采样，不引入新的大模型下载。

## 已做与未做

已完成只读资产统计、历史代码复核、六项合成 CPU 测试（含真实 E05 适配）和命令行入口检查。仅封存基线有真实 AP。尚未用实图提特征、拟合研究头、跑新评分、验证 GPU 导入或实测资源。训练机使用的具体 Python 环境及空闲时段由执行者按既有安排选择。未访问测试图、改动训练队列、重启服务、改写线上包、提交比赛或推送远端。
