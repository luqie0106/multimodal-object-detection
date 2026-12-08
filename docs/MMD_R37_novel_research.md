# R37：新检测器与定位机制独立筛选

日期：2026-12-03。范围仅覆盖新检测器、不同骨干、定位监督和预训练机制。已读取 R30 的最终有效附录、R28 实施/执行、R29/R29B、R31/R32 最终报告，以及队友 `origin/route2-teammate` 的 RGB+IR D-FINE-L / DEIMv2-L 结果和 Codex `origin/research/r31-codex-route2` 的融合研究。未改 R34 文件或运行资产；没有访问 Test1000、下载权重/数据或运行训练、推理、CPU smoke。因候选审查没有产生需要用 CPU 验证的代码改动，本研究没有启动 Windows 进程。

## 结论

**有界追加核查了 EdgeCrafter，但结论仍是不额外启动一个新架构训练。** EdgeCrafter 是本线最值得保留的条件候选：官方发布 ECDet-S/M/L/X，小型 ViT 与任务蒸馏具有新机制，COCO-only ECDet-L 报告 57 AP；但公开检测 checkpoint 使用 COCO 标注，且蒸馏骨干来自 DINOv3，外部标注/预训练资格仍需赛事解释，8GB 单卡训练也没有公开准入证据。高分辨率 DINOv3 detector 则以 7B 和 2048 为主，不适合 8GB。比赛规则禁止直接扩充外部标注数据，但未明确已发布预训练权重能否使用，不能据此先判所有权重违规。Align-DETR 的 IoU 对齐目标与现有 DEIMv2 的 MAL、D-FINE 分布定位和高阶匹配监督高度重叠；Co-DETR 的训练期 one-to-many 协同头有新机制，但现成高分配置依赖大型骨干和外部检测预训练。

若 R37 要为定位新增信息下注，**C3 部署尺度匹配监督**最直接；该路线目前只有真实 loader CPU Smoke，没有进行模型训练或获得收益证据。若优先不同视觉表征，**C4 D-FINE-X O365→COCO**才是本线之外最接近可行的异构亲本；外部标注数据禁止直接加入，而已发布权重的资格按规则仍需确认。本文没有独立实现或正向 MMD 结果，不能将论文 AP 当成比赛提分预测。

## 本地证据边界

- 当前项目已有 YOLO、RT-DETR、D-FINE、DEIM/DEIMv2、RF-DETR 亲本。R29 的零训练 1280 推理结果对该推理视图呈负向，不能外推为 1280 匹配训练无效；后者仍未测。2×2/3×3 切片的强融合结果差异明显，扩大像素数本身不是已证实收益。
- R30 已审计 DEIMv2 含 MAL 的 IoU 质量目标、D-FINE FGL/DDF/LQE 定位和后期高阶 Hungarian 代价。因此，单独移植 IoU-aware 分类损失、GIoU 项或高阶匹配权重，是重复机制，不是新的监督来源。
- R31/R32 与队友 Route2 已给出“异构训练的 RGB+IR 亲本可提供实际候选/作证互补”的 MMD 证据，但线上 V16 59.1% 的主要增量来自组合管线，不能据此证明一个新 RGB 检测器会有同样互补性。D-FINE-L RGB+IR 与 DEIMv2-L RGB+IR 的正式结果记录在 R31/R32 及队友分支报告，不归入 R30；本报告不重复其模型评估。
- 比赛说明允许的图像数据只有官方训练集和统一测试集，并明文禁止扩充外部数据。它没有明确裁决公开预训练权重是否可用。故预训练权重合规与其训练数据来源必须分别审查；“代码开源”不等于“权重/数据合规”。[比赛要求](COMPETITION_REQUIREMENTS.md)

## 新查候选

| 候选 | 论文/官方实现事实 | 对本任务的潜在互补 | 8GB 与成本判断 | 决定 |
|---|---|---|---|---|
| **DINOv3 detector / frozen DINOv3 dense features** | Meta 官方 COCO detector 发布表只列 ViT-7B/16；模型 factory 的预设包括 ViT-7B/16 与 ViT-L/16plus，默认 1500 one-to-one + 1500 one-to-many queries、6 层 decoder。论文 detection 配方用 Objects365 1536/2048，再 COCO 2048；约 100M 检测头置于冻结骨干上。 | 大规模视觉自监督与密集局部特征可能改善域外语义/边界；但 MMD 只有 1400 张训练图，V16 现有 RGB 检测器已经多且强，是否给融合带来独有框未知。 | 7B 参数骨干与 2048 输入远超 8GB 单卡全量微调预算。官方没有发布适配小骨干的检测权重；拆成冻结 ViT-S/B 加自建检测头就变成新工程且不能承接论文结果。 | **排除本轮**。只保留为未来有小模型官方 detector、明确许可和资源时重新评估的研究方向。 |
| **EdgeCrafter / ECDet** | 2026 TMLR 工作。任务专用蒸馏把适配检测的 DINOv3 大教师迁移到轻量 ViT 学生；学生使用卷积 stem 和线性多尺度特征。官方 ECDet-S/M/L/X 均有 COCO-only 结果，640 输入，分别报 51.7/54.3/57.0/57.9 AP、10/19/33/49M 参数；也发布 O365 版本。官方 license 明确限非商业用途，并将教育/benchmark列入非商业目的。 | 比 D-FINE CNN/DEIMv2 DINOv3 ViT 多一个实质不同的“检测专用教师→紧凑学生表征”机制；但最终学生也受 DINOv3 教师和 COCO 标注监督，可能与 DEIMv2 同源语义重叠。640 对 MMD 小目标可能不利，是否给 V16 带来独有候选未知。 | 官方训练说明使用 4 GPU；虽参数少，未找到 8GB 单卡完整训练/1024微调实测。COCO-only checkpoint仍使用外部 COCO 目标标注训练，DINOv3 teacher/backbone另有外部无标注预训练谱系；分别需核对比赛资格。仅用官方 MMD 标注重做完整教师蒸馏预计需同时重建teacher/student链路，30–50h 预算是否够没有证据。 | **条件保留，不立即训练**。如果赛事解释允许相应已发布权重，可先用现有 checkpoint 做只读来源/输入合同审查和8GB Smoke，再决定它是否胜过 C4；否则不引入 checkpoint，不为复现蒸馏重搭整套链路。 |
| **Co-DETR / Co-DINO 协同混合标注** | 官方方案用多个 one-to-many 辅助头强化 encoder，再将其正样本坐标转成 decoder 查询；官方 R50 12/36 epoch COCO 为 52.1/54.8 AP，ViT-L COCO 为 65.9 AP。 | 辅助密集分配有机会补充 DETR 集合监督的正例覆盖，是与现有单一主匹配流程不同的训练期信息；对高 IoU 的直接增益和 MMD 互补均未证实。 | R50 工程来自 MMDetection/自定义训练栈；要为 MMD 重建 12 类数据、迁移、导出与候选合同。ViT-L 方案显存超预算；R50 方案较弱且其数字来自 COCO 标签训练。官方 O365/COCO/LVIS 模型使用外部标注，不能直接作为比赛亲本。 | **暂缓**。不值得先于 C3；只有能从许可清楚的 ImageNet-only backbone 在项目内低成本接入时再做一次 CPU 准入和固定预算屏。 |
| **Align-DETR / IoU-aware Align Loss** | 官方仓库 R50 12/24 epoch COCO AP 50.3/51.4，AP75 54.8/55.8；训练示例以 8 GPU 启动，仓库 Apache-2.0。 | 论文将分类分数与回归质量对齐；但其主机制是 IoU-aware BCE 与多层 many-to-one 监督，与本项目 DEIMv2 的 MAL IoU 指标、D-FINE LQE/分布定位/晚期高阶匹配相邻。它更可能是同一“质量感知训练”家族增量，缺少新数据或新视角。 | 需移植 Detectron2/detrex 训练配置、迁移模型输出和 NMS/候选合同；R50 大幅低于当前最强亲本系列，官方 COCO 权重也含外部标注。只从 ImageNet 重训会进一步放大收敛与亲本强度风险。 | **拒绝作为新路线**。不为损失换名重复训练；现有 D-FINE/DEIMv2 已覆盖了更接近任务的定位监督。 |
| **Rank-DETR 重新实现** | R30 已查官方代码与论文，论文机制包括 decoder 内 rank-aware 分类和定位质量监督。 | 有内部 query 竞争机制，但 DEIMv2 已有高阶匹配和 IoU 质量目标；新增差异主要是排序交互。 | 需移植新 decoder/denoising query 的排列、层间蒸馏和 checkpoint；工程成本高于单独训练时间，官方权重转换路径不明。 | **不重开**。R30 的源码审计足以停止该路线。 |
| **更大原生分辨率（1536/2048）** | DINOv3 官方对象检测在 1536→2048 训练并于 2048 推理；这只证明那套大模型/大数据配方有效。 | 高分辨率匹配训练可能让远处小目标保留更多特征，但 MMD 上尚未测试。 | 单纯把现有 DEIMv2/D-FINE 从 1024 改 1536 会增加 token/query/激活压力，8GB 下 batch 与更新结构可能变化；目前没有真实 8GB 准入。 | **不单独开高分辨率亲本训练**。它是未测路线，可与 C3 一并设计，但不由 R29 的 1280 推理结果作否定。 |

论文与官方实现链接集中见 [来源清单](../research/r37_novel/sources.md)。本轮只使用论文与官方仓库证据；不使用第三方排行榜或复现结果作候选背书。

## 对外部标注、预训练和合规的单独结论

1. **外部标注数据**：当前比赛资料明确不允许扩充外部数据。因此 Objects365、LVIS、COCO detection labels、Open Images/grounding labels 等训练标注不能直接加入 R37 训练。官方论文使用过这些数据，不构成赛事授权。
2. **预训练权重**：需单独核查其训练谱系和赛事资格。D-FINE 维护者澄清 `_obj365` 与 `_obj2coco` checkpoint 不属于仓库 Apache-2.0 许可覆盖的 COCO-only 权重，并指出 Objects365 数据来源条款；这是一项权重许可/来源信息，不代表本非商业课程竞赛已判该 checkpoint 违规，也不自动推出必须额外取得商业授权。C4 能否使用已发布 O365 权重仍需按竞赛规则确认。[官方维护者澄清](https://github.com/Peterande/D-FINE/issues/357)
3. **DINOv3 权重**：Meta 使用单独的 DINOv3 License Agreement，且官方 detector checkpoint 的检测训练使用 COCO、论文训练亦使用 Objects365。代码/权重许可与比赛的数据规则是两个问题；比赛规则目前没有明确裁决已发布权重是否可用，需确认后再决定，不先判违规。其 7B detector 的资源问题仍然成立。[官方许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)、[模型工厂](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/detectors.py)、[论文](https://arxiv.org/html/2508.10104v1)
4. **Co-DETR / Align-DETR checkpoint**：论文模型在 COCO / Objects365 / LVIS 标注上训练。规则明确不允许直接把这些外部标注加入本次训练；对应已发布权重是否符合比赛对预训练的要求仍未说明，应单独确认。官方代码许可证不替代这项赛事判断。
5. **EdgeCrafter checkpoint/teacher**：EdgeCrafter 自身 license 将非商业教育与 benchmarking 用途列为许可用途；这不自动解决第三方 DINOv3 许可或比赛允许何种预训练数据的问题。ECDet COCO-only 权重使用 COCO 目标检测标签，O365权重另用了Objects365标签；这些标注不能直接混入本项目训练。checkpoint作为初始化是否可用需赛事确认，不能因为EdgeCrafter是非商业许可就推定标签数据规则也允许。

## 本线的排序与停止条件

1. **不增加独立新架构训练**。把训练预算留给在同一强亲本上改变信息源的单项路线：C3 尺度匹配监督或 C4 异构 O365 CNN，按队长对许可和 GPU 时段的整体排序二选一。
2. 如果 C4 的预训练权重资格尚未确认，先按规则确认；确认前不把它登记为可用或违规。外部 O365 标注仍不得直接加入训练。若确认无法使用该权重，则改选 C3 或保留预算。
3. 不做 Align-DETR 单独 loss 移植、Rank-DETR decoder 重写、Co-DETR 从头框架移植、2048 分辨率盲目试跑。EdgeCrafter留作权重资格确认后的条件屏；在确认前不下载/训练，且没有 MMD 互补或8GB准入证据。
4. 不执行 Test1000 研究，不用训练内 H600 选取这些候选的轮次或超参。若日后训练 Train2000，H600 已参与训练，不能再称为独立泛化评估。

**证据级别**：R29/R30/R31/R32 与 Route2 结果属于本项目已有历史实证；上文 detector AP、配置和方法属于论文/官方源码证据；所有“能否给 V16 增加融合价值”“能否提升 MMD AP75/AP90”均仍是未验证假设。没有本线新训练或评分结论。
