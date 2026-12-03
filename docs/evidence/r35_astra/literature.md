# R35 Astra 外部机制参考

检索日期：2026-12-03。论文证据是跨任务机制参考，以下没有任何新 MMD 训练/收益实测。只读取公开网页及论文索引，没有安装仓库、下载模型或数据。

1. **TIDE: A General Toolbox for Identifying Object Detection Errors**，Bolya et al., ECCV 2020。作者摘要与版本：[arXiv:2008.08115](https://arxiv.org/abs/2008.08115)。六类错误与隔离各类对性能影响的设计值得借鉴。本研究只借分类思想；实际使用项目比赛 AP101 和明确优先级的 census，未运行 TIDE dAP/oracle，不将计数假称性能归因。
2. **Rank-DETR for High Quality Object Detection**，Pu et al., NeurIPS 2023。[会议页](https://proceedings.neurips.cc/paper_files/paper/2023/hash/34074479ee2186a9f236b8fd03635372-Abstract-Conference.html)、[全文](https://arxiv.org/html/2310.08854)、[作者代码](https://github.com/LeapLabTHU/Rank-DETR)。查询排序结构、GIoU-aware 分类及高阶匹配代价面向高 IoU 检测。重要重叠：本项目 DEIMv2 已有 MAL、LQE/定位分布及后段 matcher；不能把“质量感知打分”当从未尝试的新方向。移植需要真实训练控制、单卡适配和新监督信息；不是把这篇论文公式放到 WBF 分数上。
3. **EASE-DETR: Easing the Competition among Object Queries**，Gao et al., CVPR 2024，pp.17282–17291。[官方摘要](https://openaccess.thecvf.com/content/CVPR2024/html/Gao_EASE-DETR_Easing_the_Competition_among_Object_Queries_CVPR_2024_paper.html)。中间 decoder 层根据 query leading/trailing 关系调制下一层 self-/cross-attention，让正确查询取得责任。这是值得保留的**检测器内部集合决策**方向；不同于 R27 对固定 WBF 框的浅层重排。但本项目跨检测器重复不等同单模型 query 竞争，论文不能证明它解决全部集成重复。
4. **DETRs with Collaborative Hybrid Assignments Training / Co-DETR**，Zong et al., ICCV 2023，pp.6748–6758。[官方摘要](https://openaccess.thecvf.com/content/ICCV2023/html/Zong_DETRs_with_Collaborative_Hybrid_Assignments_Training_ICCV_2023_paper.html)、[作者代码](https://github.com/Sense-X/Co-DETR)。训练中加入 one-to-many 辅助头并提取正坐标，推理丢弃辅助头；作为改变特征和正样本监督的机制参考。作者仓库依赖 MMDetection 2.25.3/MMCV 1.5.0，不能把低推理成本当低训练/Windows迁移成本。大模型 COCO/LVIS 分数不等于 MMD 可达分数。
5. **D-FINE**，ICLR 2025，[官方摘要](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6cf58a87e3097e7d1f9be3e8693a93de-Abstract-Conference.html)；**DEIM**，CVPR 2025，[论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_DEIM_DETR_with_Improved_Matching_for_Fast_Convergence_CVPR_2025_paper.pdf)、[作者库](https://github.com/Intellindust-AI-Lab/DEIM)。用于核对“新架构”重复度：当前系统已有 FDR、GO-LSD、Dense O2O/MAL 机制。O365→COCO CNN 的价值假设应是不同预训练检测监督和空间表征，而非首次采用分布回归。

首个 TIDE 搜索接口失败后改用作者 arXiv 页面成功读取。其它检索返回上述官方会议/作者源。研究没有依据未经实测的论文提升承诺预算回报。
