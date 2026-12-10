# 目标检测蒸馏与预测融合独立研究

**建议优先转向图像条件融合。** 先用已有模型验证冻结强池的框能否通过图像特征得到更准的坐标。蒸馏只保留一项备选，即改变匹配机制。按本次任务提供的结果，普通续训比原母本低 0.2371 pp，C4＋ECDet 联合 KD 比普通续训再低 0.0702 pp，两个固定池分别再低 0.0099 和 0.0056 pp。现有结果支持停止这套续训配方，无法把损失归因到 KL、定位项或训练日程中的某一项。线上 60.5% 距 12 月 27 日目标 65% 还有 4.5 pp，下面两项都没有可外推至这段差距的证据。

## 1. 用冻结 DETR 的去噪解码器精修融合框

- **机制与论文证据。** 把强池输出的框和类别作为去噪查询的空间参考与类别嵌入，让冻结的 DEIMv2-X Final60 解码器读取同图 RGB 特征，回归新坐标。DN-DETR 用带扰动的框和类别训练解码器重建 GT，同设置报告约 +1.9 COCO AP，代码公开。固定版 DEIMv2 源码已具有类别嵌入、参考框输入和解码回归路径，标准 eval 会跳过去噪查询。论文收益来自训练期去噪，推理期改用融合框仍是假设。[DN-DETR 论文](https://arxiv.org/abs/2203.01305) · [官方实现](https://github.com/IDEA-Research/DN-DETR) · [DEIMv2 固定版解码器](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_decoder.py)
- **与既有研究的区别。** R44 改的是候选归属、排序和坐标组合，语义／几何解耦曾提高 AP95 约 1.6 pp，却降低整体 mAP 约 0.15 pp。R26 和 Corners 已试过另外训练图像边界残差头。本提案调用成熟检测器已训练的空间解码路径，把多个亲本提供的物体假设用作图像查询，直接生成坐标。[R44](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_R44_open_fusion.md) · [R26](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_R26_execution_report.md) · [Corners](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_IR_semantic_and_corners_20261209.md)
- **适用性。** V36＋R45Best 历史池的 raw 并集中，4,028 个 GT 有 1,771 个没有同类候选达到 IoU .90。另一份 ECDet 审计中，相对 V37 强池最终框，ECDet raw 在 .90 新覆盖 271 个 GT，加入融合后其中仅 18 个仍被覆盖。两份统计的参照不同，但都指向定位问题。已有冻结强池、Final60 和配对 RGB 图即可检验精修，现有框提供目标入口，图像特征提供坐标证据。[原始候选池口径](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_heterogeneous_response_distillation_20261209.md) · [ECDet 互补性审计](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_ECDet_X_fusion_20261210.md)
- **最小可证伪实验。** 只选固定池二，冻结一次配置。原框对照与精修臂用同一批最终候选，精修臂每框解码一次，仅替换坐标，保留原类别和分数，交原评分器按同一协议评分。统一看 H600 mAP50–95、AP90 和场景配对差异。整体 mAP 或 AP90 未提升，或者改善仅由少数场景驱动，就停止。H600 只做冻结评估。
- **成本与风险。** 只需一个 eval 调用点和坐标映射，复用原环境，每张图一次 RGB 编码和一次提示解码。先按 8GB、batch 1、既有 BF16 路径估算，11GB 可串行承接，改动后的峰值未测。建议全 H600 前向 GPU 预算上限 15 分钟。主要风险是实际预测框的偏差和近邻重叠超出训练时的扰动分布，解码器可能把高质量框拉向模型的共同偏差。

## 2. 用教师定位质量选择匹配提示

- **机制与论文证据。** 在 Train1400 逐 GT 比较 C4 与 ECDet 的同类框，取真实 IoU 更好的教师，仅在其框明显优于学生原匹配框时，才让教师几何在原生 GT 代价近似并列的学生查询间打破平局。仍做一对一分配，所有分类和回归目标由 GT 及原生 criterion 产生。LAD 论文表 3 中，较弱的 PAA-R50 指导 PAA-R101 时，软标签使 AP 从 42.6 降到 40.4，使用教师分配则升到 43.3，有公开实现。Teach-DETR 表 II 的独立教师匹配使 H-Deformable-DETR 从 52.5 升到 53.5，DINO-Swin-L 从 57.8 升到 58.9。作者仓库仍把训练代码列为待发布。两篇均未验证成熟 DEIMv2 短续训中的这种匹配用法。[LAD 论文](https://openaccess.thecvf.com/content/WACV2022/papers/Nguyen_Improving_Object_Detection_by_Label_Assignment_Distillation_WACV_2022_paper.pdf) · [LAD 实现](https://github.com/cybercore-co-ltd/CoLAD) · [Teach-DETR 论文](https://arxiv.org/html/2211.11953) · [作者仓库](https://github.com/LeonHLJ/Teach-DETR)
- **与既有研究的区别。** 旧方案先确定原生学生匹配，再对匹配查询叠加教师响应 KL 和几何损失。它已研究家族共识、优于学生的 IoU 门槛及质量下界。此处教师只影响匹配身份，知识选择从家族共同同意变为单实例上可由 GT 验证的几何优势，原生跨层匹配与回归监督仍走现有路径。[异构响应 KD 合同](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_heterogeneous_response_distillation_20261209.md)
- **适用性。** 两个现有教师可能分别擅长不同实例。只需要合法 Train1400 同视图的类别和框，已有候选若符合合同即可复用。教师分数无需跨模型比较，后处理候选也能提供几何提示。
- **最小可证伪实验。** 先用合法同视图的 Train1400 候选及母本查询检查固定门槛下实际有多少查询改变归属。若改配寥寥，直接停止。否则同一 Final60 EMA 初始化、同训练设置做普通续训与教师辅助匹配各 3 轮，固定 Final，评估 H600 单模型和冻结池二等权替换。单模须超过原母本，固定池须超过原池及普通续训对照，才值得投入下一阶段。门槛和判定先冻结。
- **成本与风险。** 小范围 matcher 改动。历史 8GB Final60 训练峰值约 3.4 GiB，原生 KD 短段 reserved 约 3.2 GiB，故 8GB 批量 2 有实测余量，11GB 无需同时驻留教师。两臂约 30–45 分钟是沿用原吞吐的预算估算，缺缓存时另计所缺亲本及母本的同视图 Train1400 前向，每个模型各一次。成熟查询可能很少存在有价值的近似并列，教师也可能反复指向同一类定位偏差。[历史显存与吞吐](https://github.com/luqie0106/multimodal-object-detection/blob/72e91ff/docs/MMD_heterogeneous_response_distillation_20261209.md)

**投入顺序。** 截止前只优先争取第 1 项的一次冻结验证。若未越过停止条件，结束该融合路线。第 2 项只有现成合法缓存显示改配机会时才考虑进入短训。本轮仅完成研究报告，未执行上述实验。
