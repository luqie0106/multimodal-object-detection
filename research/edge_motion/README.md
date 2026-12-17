# 原图负责识别，第二视图能否补足定位信息？

MMD 独立科研审议稿 · 2026-12-17 · 基于 `origin/main@f6289452` · [实验设计与人工评审](REVIEW.md) · [复现](REPRODUCE.md)

**只送审一个问题，暂不建议占整晚 GPU。** 保留原图生成的检测查询，将第二视图放大的局部特征按原图坐标送回同一个解码器。比较真实原始细节、几何完全相同但没有新增细节的视图、中心放大与不动的强基线。即使获批，第一笔投资也只是一轮 A700 配对筛查。现在没有任何方案可声称能把 61.7% 提到 63.5%。

队长给出的最新事实是 Dense 完训和四包均未涨，前十还差 **1.8 个百分点**，截止 12 月 27 日。未复核线上包、未拿线上分选参数。没有访问 Test1000、运行 H600、登录天选、改动队列或提交生产包。本次 CPU 实验均在 Mac 离线进行，只有训练侧的 A/B 图像，未新增检测器训练。下述建议已考虑所有对自己不利的读数。

## 一、先定位真正还缺什么

| 已核的仓库原件 | 对新方法的约束 |
|---|---|
| [RealHS 与历史代理池](https://github.com/luqie0106/multimodal-object-detection/blob/fb313d4/research/pool_ceiling/REPORT.md) | 线上锚点为 26 路、含 Full，无法原样做未见 H600 验证。25 路 P13E2 + HG1 HS 中，4,028 个 GT 在 .50/.90/.95 同类原生可达 4,015/2,412/1,252，最后 TP 3,901/1,466/574。严格档既缺好框，也损失已有好框。84.8432% 理想集用到了答案，不能当预算承诺。 |
| [成熟池三因素复验](https://github.com/luqie0106/multimodal-object-detection/blob/04bf634/research/astra_breakthrough/transfer/RESULT.md) · [原始研究](https://github.com/luqie0106/multimodal-object-detection/blob/04bf634/research/astra_breakthrough/REPORT.md) | 固定窗 K、Dense、第二 RF 种子在 B700 合计 +0.75958 pp，matched P2E2/P13E2 却为 −0.04105/−0.03170 pp。单独 K 为 +0.10658/+0.07454 pp。局部窗直接接管在另一组 P13E2 对照从 60.46408% 降到 57.44650%。应保留原图信息，独立测新增细节；不能把 A700 三联当作 Dense1400 生产成绩。 |
| [C4/XFinal](https://github.com/luqie0106/multimodal-object-detection/blob/5e0f348/research/c4_xfinal_suppression/RESULT.md) · [BBRef B1](https://github.com/luqie0106/multimodal-object-detection/blob/3298971/research/bbref_b1/RESULT.md) · [R32-L](https://github.com/luqie0106/multimodal-object-detection/blob/dc0d9d1/research/r32/RESULT.md) | 同类近框在不同阶段损失。视觉修框 B1 整池 −4.3564 pp，整数格令平均几何更准却令 AP −0.28341 pp。不能用平均位移或显著性图代替最终 AP。 |
| [HIF](https://github.com/luqie0106/multimodal-object-detection/blob/dae30e0/research/depth_input_lineage/HIF_DEPTH_RESULT.md) · [CMGA-R](https://github.com/luqie0106/multimodal-object-detection/blob/fdf668a/research/mcf_local_mechanisms/cmga/RESULT.md) · [J](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8/research/native_information_r2/execute_j/J_RESULT.md) | 原始深度对掩码对照未过门，红外 I 对 F₀ 仅 +0.06231 pp，三模态引导四邻插值 J 对 RGB 为 −0.08108 pp。IRX 同权重 Real 对黑图 P2/P13 为 −0.03785/+0.00372 pp。现有证据不足以把同尺寸传感器当作逐像素真值。 |
| [RF-PHASE](https://github.com/luqie0106/multimodal-object-detection/blob/8c0ca70/research/rf_phase/RESULT.md) · [V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5c/research/practical_ap/V_STRIP_RESULT.md) · [G](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab/research/native_information_r2/G_PAIRED_RESULT.md) | 半格平移 +0.03643 pp，固定动作视觉选择 +0.032916 pp，普通查询回传相对等步 C +0.07660 pp，均未通过。新实验不增加一票，不移动旧席位，不再给同一张缩小图换相位。 |

**与已批准路线的边界。** 按[阿点归档](https://github.com/luqie0106/multimodal-object-detection/blob/3c5f33e/research/queue_phase_audit_20261217/AUDIT.md)、[DPQ](https://github.com/luqie0106/multimodal-object-detection/blob/bd88d3d/research/dense_positive_query/PROTOCOL.md)、[原生细节蒸馏](https://github.com/luqie0106/multimodal-object-detection/blob/d83d833/research/native_detail_recovery/src/protocol.md)及 [PBJ](https://github.com/luqie0106/multimodal-object-detection/blob/bef0336/research/pbj/REVIEW.md) 排重。DPQ 让稠密正例进入附加解码；细节蒸馏用 GT 选窗、训练时传 3×3 P3 教师、推理时无新像素；PBJ 比较既有框。全图高分辨率、Reg-IR8、DOR、IR-Bag、视觉提示、开放词表与 RepPoints 等仍归原负责人。本稿只评估**推理时实际多看一次原始 RGB，保留原查询，从第二张非均匀全图读取特征**。这些记录是历史截面，未假设作业今天仍在运行。未把工程停止当作科学负例。

## 二、三个可以被数据否决的问题

### 1. 检测器是否只跟随中心，值得补位移监督吗？

[代码](probe.py) · [原始统计](motion.json)。A700 从 241 个有至少一张 ≥3 GT 图的场景抽 64 个，各取一张。冻结 Train1400 YOLO11s R0，1024×576。先为横纵轴独立抽取符号，再分别施加同一位移场及其反向场。局部位移为 ±4 sin(2πx/128) 像素，对照为同 RMS 的 ±2.828 像素平移。导数下界 0.804，单调可逆，所以连续矩形的四条边可精确映射。反采样在像素中心进行，平移外侧反射填充。它只检验图像形变响应，不能严格分离前景和背景的因果贡献。

预测与各自变换后 GT 同类 IoU≥.50，先最大匹配数再最大总 IoU。527 GT 中 471 离边≥8 像素，原图命中 452，五视图共同 435。对任一边取正反预测半差 y、已知位移 d，增益为 Σyd/Σd²，理想为 1。

| 读数 | 平移 | 局部形变 | 局部形变下的宽高变化 |
|---|---:|---:|---:|
| 增益 | 1.019 | 0.955 | 0.898 |
| 半差绝对误差 px | 0.579 | 0.878 | 1.334 |
| 有效位移 ≥2 px 时方向正确 | 99.25% | 98.31% | 96.24% |

402/435 更接近四边真实运动，33 个更接近按中心刚体运动。51/64 场景局部增益低于平移，提示宽高收缩。共同命中筛掉崩溃样本，R0 见过训练图，差分也消除了固定偏差。**停止独立的位移一致性训练建议**。它没有显示大范围的跟边失效，且无法纠正跨视图共享的偏差。

### 2. 能不能让相同大小的画布把更多像素分给不确定的边？

[密度解](density.py) · [真实检测实验](foveate.py) · [逐类和十档](density.json)。本轮的算法设计将采样预算直接与一阶 IoU 损失相连。小位移时 1−IoU 约为左右绝对误差和除以宽，再加上下绝对误差和除以高。若模型在输出像素中的边误差近似恒定，则原空间误差随局部采样密度 s 的倒数变化。对每轴分别解

```text
r(t) = Σ_i p_i / max(length_i,8) · [K_i(t−left_i)+K_i(t−right_i)] / 2
min Σ_t (r(t)+mean(r))/s(t),  Σ_t s(t)=N,  0.75 ≤ s(t) ≤ 1.75
s*(t) = clip(c sqrt(r(t)+mean(r)), 0.75, 1.75)
```

由拉格朗日一阶条件得解，二分 c 守恒。K 为图内归一高斯，σ=max(12,轴长/4)，p 为首遍同图框分数，≥.10 的全类框均引导，无框退回恒等。常数和宽度是单次探索选择，没有寻优。积分得到两条单调坐标轴，直接从源图反采样，每个目标始终在画布内。中心臂将同质量核放在中心，错位臂把密度循环移半幅，保留密度直方图。两轴可分使轴对齐框可逆，也会误放大无关行列。**固定像素误差假设不包含长宽变形、上下文损失、置信和 NMS 变化**，必须看实际检测。

B700 的 647 张 1920×1080 图中随机取 80 张，64 场景，覆盖 676 GT。每权重每图一次原图、三次独立重采样，第二遍均从原始 RGB 读，不合并预测。每次相同 1024×576 画布，统一 .001、同类 NMS .70、Top100，变形视图在其画布上先 NMS 再还原框。原图只需一次前向，其他臂各需要原图引导加一次前向，**等单次像素数不等总算力**。

| 独立读数 | 原图 | 边缘 | 中心 | 错位 | 边缘相对原图救回 / 损伤 |
|---|---:|---:|---:|---:|---:|
| 已有 COCO YOLO11s，四类 AP % | 33.930 | 32.931 | 33.118 | 26.931 | 258 / 259 |
| 已训练 R0，训练内 12 类 AP % | 63.780 | 53.047 | 53.311 | 55.860 | 219 / 685 |
| 前者真实边附近平均密度 | 1.000 | 1.394 | 1.346 | 0.879 | 1,616 条图内边 |
| 后者真实边附近平均密度 | 1.000 | 1.426 | 1.367 | 0.871 | 2,636 条图内边 |

用既有 E05 AP101 逐类计分。COCO 仅映射 person/bicycle/car/boat，共 332/10/61/9 GT，清单截断在映射前。R0 见过 B 图，此样本 uav 无 GT 按零计、tricycle 仅 1 个。两行均非完整 B700 成绩，不能据此预测线上。救伤按 GT×十阈值一对一匹配，COCO 短边<32 净 −16、.90/.95 净 −1，R0 为 −264、−111。密度为真实边 ±4 画布像素内的平均导数，仅用于事后诊断。**停止直接用变形视图替换全图**。边缘分配比中心更集中，AP 却两次均输给中心。不能认定损失全来自几何，也不能由错位臂差推断边缘有独立 AP 价值。

### 3. 单独拿出水平缩小丢掉的信息，有多大用？

[投影](nullspace.py) · [跨场景读出](localize.py) · [结果](null.json)。1920×1080 到 1024² 的缩小主要在水平方向。用 Pillow 浮点亮度先对齐高度，再用单位基求实际水平双线性抗混叠矩阵 A。分解 X 为 V=Aᵀ(AAᵀ)⁻¹AX 和 N=X−V。V 可由缩小图恢复，AN≈0。利用 AAᵀ 三对角结构做带状求解。N 是真实观测里被这次缩放消掉的分量，无需生成模型。它和频率高低不完全等价，也不严格等于原生 uint8 RGB 量化流程的零空间。

A/B 各随机 160 张 1080p 图。宽高≥16、纵向在图内、离水平图边≥16 的左右边各自取整，在 ±1/2/4 源像素构造方向平衡的二选一，给定纵向范围，读 32×17 亮度条带。只在 A 的 2,169 条边拟合标准化岭回归，固定均方误差正则 .01。B 的 2,450 条边、114 个有效场景，按场景等权重抽 2,000 次。错位对照用同图向内移 64 px 的 N。AN 绝对最大值 0.000077 以内，B 的 N 每图 RMS 中位 3.47 灰阶。

| 输入 | B 样本正确率 | B 场景平均 |
|---|---:|---:|
| V | 53.90% | 54.09% |
| N | 50.90% | 51.31% |
| V+N | 53.84% | 54.80% |
| V+错位 N | 53.72% | 53.89% |

V+N 相对 V 的场景差 +0.71 pp，95% 区间 [−0.64,+2.13]，相对错位 +0.92 [−0.76,+2.74]。左右边混合、无类别/语义上下文，人工扰动不等于真实预测误差。**不单独训练亮度高频支路**。只保留几何相同、信息不同的对照思路。三个探针逐步形成，未事前注册，不把多次看过的 B 当盲测。

## 三、文献和源码中哪些结果值得借用

| 原始证据 | 判断 |
|---|---|
| [CSD，NeurIPS 2019 表 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/d0f4dae80c3d0277922f8371d5827292-Paper.pdf) | VOC07 有标注加 VOC12 无标注，单独定位一致性使 SSD300 70.2→72.2，R-FCN 73.9→73.9。模型和额外数据均不同。本赛不引入 VOC 或测试图。 |
| [FOVEA，ICCV 2021 表 1](https://openaccess.thecvf.com/content/ICCV2021/papers/Thavamani_FOVEA_Foveated_Image_Magnification_for_Autonomous_Navigation_ICCV_2021_paper.pdf) · [官方实现](https://github.com/tchittesh/fovea/blob/c8707bd2e4f10678f6636d24c2915a43b44a59ed/fovea/models/grid_generator.py#L207-L253) | Argoverse-HD 微调后 24.2→28.0，APs 4.9→10.4。源码在框中心做尺度相关 KDE。其时序先验不能当成 MMD 自带输入。本文中心对照共享自己的求解器，未复刻其数字。 |
| [LZU，CVPR 2023 表 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Thavamani_Learning_To_Zoom_and_Unzoom_CVPR_2023_paper.pdf) · [官方示例](https://github.com/tchittesh/lzu/blob/361afb2360011a3b540fdbdd53d8be9eda70ac78/lzu/lzu_fcos_mono3d.py#L42-L129) | 0.5× RetinaNet 原图 22.6、固定 25.2、自适应 25.3、去 cascade saliency 22.8；0.75× 自适应反降至 26.5，原图 29.5。公开 3D 模块先采样输入再逆采样特征，2D 数字来自论文。支持条件性验证，不保证放大就赢。 |
| [ZoomDet，ISPRS 2026](https://www.sciencedirect.com/science/article/abs/pii/S0924271626000444) · [坐标](https://github.com/twangnh/zoomdet_code/blob/89046d6e6fca2705b4aabf8ad02fdd9dca844eae/mmdet/models/detectors/faster_rcnn.py#L61-L157) · [显著性损失](https://github.com/twangnh/zoomdet_code/blob/89046d6e6fca2705b4aabf8ad02fdd9dca844eae/mmdet/models/detectors/saliency_loss.py#L68-L129) | 已公开框监督偏移学习和角点变换，原文报告 SeaDronesSee 大幅增益。未核到同条件独立消融，排除“首次按框变焦”的创新声称。 |
| [QueryDet，CVPR 2022 表 1/2](https://openaccess.thecvf.com/content/CVPR2022/papers/Yang_QueryDet_Cascaded_Sparse_Query_for_Accelerating_High-Resolution_Small_Object_Detection_CVPR_2022_paper.pdf) | COCO RetinaNet 37.46，加入高分辨率 38.53，稀疏计算后 38.36；VisDrone 为 26.21/28.35/28.32。收益主要随高分辨率路径出现，稀疏化价值主要是节省计算。 |
| [DDNM，ICLR 2023](https://wyhuai.github.io/ddnm.io/) · [代码](https://github.com/jesnk/ddnm) | 借鉴线性观测的值域与零空间分解。原作生成补全；本次直接从合法源图测量，没有外部先验和生成像素，恢复质量不能换算为检测 AP。 |
| [AIC 三模态方案](https://github.com/lucusHU/aic2026-trimodal-detection#readme) · [Air](https://github.com/Air-0000/AIC2026-multimodal-detection) · [CityViMD](https://github.com/KiwiKi12/CityViMD-Net) | 首队自报同一 300 图上尺度选择 56.70→57.52，五通道、去 IR、去 Depth 都是 56.78。Air 明说团队获奖主线 Co-DINO 未公开在该仓；CityViMD 为五通道早融合。不能用团队名次归因到未公开模型，也不能移植其他比赛的准入条款。 |

这些工作中可复用的是采样、坐标回映和对照设计。FOVEA/LZU 仓库标示 MIT，本分支独立实现；未引入第三方数据、模型、依赖或新权重。[本赛原文整理](../../docs/COMPETITION_REQUIREMENTS.md)禁止外部扩数、测试训练、人工干预与在线服务。[EdgeCrafter 许可](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/LICENSE.md)限非商业等用途，和已发布 O365→COCO 权重的竞赛资格分开判断。沿用既有 F_A 也不代表主办方新增背书，资格有歧义仍需确认。
