# 2026-12-17 研究交接：IR-Bag 与 Grounding DINO-T

**建议：先保留 IR-Bag 作为有上限的验证候选；Grounding DINO-T（GD-T12）暂不排长训。** 以下是实现与投资建议，不是本地 AP 或线上收益。两项都未入队、未消耗 GPU。

## IR-Bag：弱对齐红外独立监督

- **问题与机制：** 不让红外分支对错位的 RGB 标注框做像素级精确回归。以 RGB 目标中心附近的局部区域为正袋，让仅 12 类的红外语义图先学到“附近存在同类”的证据，再通过残差接入 C3 的 P4；原 RGB 路径保留。初版在输入坐标中用中心 ±80 px 的同类互斥支持区。
- **固定对照：** T = 真实 IR＋局部监督；N = 同样 IR 路径、关闭辅助监督；R = RGB 替代 IR、保留同一有效区与辅助监督。每臂 1,400 步。T–N 检验局部监督，T–R 检验真实 IR，而非只比额外容量。成熟域分别在 P2E2/P13E2 的固定 C3 槽位、真实折外 RealCredit 下计 mAP50–95；两池同为 H600，不是独立重复验证。
- **已验证：** 原 RPSB 采样接口接入模拟检测器，CPU 合成测试覆盖零初始化、无有效区域恒等、位移、空袋及梯度。实现快照 `4cab0267a7abd96863428659097a961cd66688ed`。真实训练入口、正式导出及实机吞吐尚待验证；没有项目 AP。
- **预算建议，不是授权：** 预计 GPU 48–51 分钟（按历史吞吐外推）；硬限 GPU 65 分钟、CPU 110 核分钟、墙钟 100 分钟、主存 9 GiB、CUDA reserved 6.6 GiB。
- **证据边界：** [本地 P1 最终纠偏](https://github.com/luqie0106/multimodal-object-detection/blob/5a7a94b7ced00bdf53b88010a729913d8c736a40/docs/MMD_P1_confound_correction_20261209.md)支持 IR 单独有目标/背景信息，但直接拼接未胜 RGB。[M²D-LIF](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhao_Rethinking_Multi-modal_Object_Detection_from_the_Perspective_of_Mono-Modality_Feature_ICCV_2025_paper.pdf#page=6)是独立模态监督的外部证据，不是 IR-Bag 的本地收益预测。

## Grounding DINO-T：语义参与候选生成

- **与 YOLOE-VP12 的区别：** 将固定 12 类短语在编码阶段用于跨模态交互与候选查询选择，而不是把 A700 跨图视觉原型折入 YOLOE 分类头；也不是在已生成候选上做文本重排。
- **已验证：** 用真实分词、预处理接口及缩小随机模型，在 CPU 验证前向、Hungarian 匹配、反传、冻结模块与原图坐标 Top300 导出。没有加载真实权重、使用项目数据或实测 8 GiB 显存。代码及合成测试归档 SHA256：`1c937af62f17564dc09b80eedd869ac9e19405cdb9383a59bf7d2f65011195f3`。
- **拟用资产：** [官方转换发布 Grounding DINO Tiny 固定 revision](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)。预训练谱系包含 O365v1、GoldG、Cap4M；使用前按本场规则核验公开权重，不引入额外训练样本。[原论文](https://arxiv.org/abs/2303.05499)的同设置消融支持语义融合参与检测，但不能外推本项目强池收益。
- **拟定验证，不是授权：** 官方 Train1400 约 6 轮，先将首 32 图计入实机成本评估；建议硬限 GPU 120 分钟、CPU 220 核分钟、墙钟 165 分钟。按固定原生导出口径记录单模 AP、独占召回/定位、同槽固定池贡献；不以 WBF 前融合为唯一投资依据。先看 YOLOE 是否提供当前池没有的命中，再决定是否同时投资第二个独立检测器。

本交接不含权重、候选预测、训练数据或任何生产配置，不改变既有科研裁决或队列。
