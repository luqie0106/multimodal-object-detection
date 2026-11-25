# MMD R6 专项后训练研究

2026-11-25（JST）。优先准备 **P0 普通低学习率微调与 P3 定位质量分类目标**，共同从冻结 R1 启动。R1 在旧 600 上是历史最强单路之一（1280 为 45.2651%），并在 F1 拥有原图、翻转、高分辨率和裁片四个视图。P0/P3 是可以先落地的一对实验。正式选择在 R5-A 同槽与 E 集结果回传后确定。

## 现有证据与失分环节

| 原始证据 | 支持的操作 |
|---|---|
| R4-A 历史八路 48.5842%，固定几何的 GT 排序上界 58.9581%，固定排序的簇内 GT 选框上界 51.6919%。场景 E 的两个 Oracle 对应 +11.3651 和 +2.0678 pp。 | 优先验证分类分数是否能学会区分定位质量。Oracle 使用真值，作用是定位失分空间。 |
| R4-A 可部署特征做折外重排仅 +0.0764 pp，区间跨 0。几何变体 AP75 −0.4034 pp，IoU .75 匹配少 8。 | 优先在网络训练时引入定位信号。冻结 WBF，检验改动穿过 NMS 与融合后的净效应。 |
| 旧 600 的八路 IoU .90 召回小框只有 3.3%，中框 11.8%、大框 41.4%。F1 最终 IoU .75、.90 匹配分别为 2817、954 / 4028。 | 小框很可能同时缺高质量几何，纯排序不能凭空补框。保留 A1/P2 小目标覆盖、裁片互补及更强回归候选的独立验证。 |
| 八路最终 IoU .50、conf≥.50 的 305 个 FP 中，背景 216、定位 78、错类 8、重复/已匹配 3。阈值降到 .30 后重复/已匹配变为 66/683。WBF 后补硬 NMS 的四档最高 48.579%，旧基线 48.584%。 | 得分靠前的重复框目前缺少主导证据。先定位同一目标是否反复挤占排名或压掉更好几何。F1 自身另有 208 个高分同类背景 FP（conf≥.50、同类 IoU<.10），light 76、car 47，适合训练侧抽样复核。 |

原件：[历史重放](../runs/val/mmd-r4a-replay-final/comparison.json) · [R4-A E 对照](../runs/val/mmd-r4a-fold0-screen/comparison.json) · [R4-A 诊断](../runs/val/mmd-r4a-fold0-screen/diagnostics.json) · [历史 FP](../runs/val/mmd-r4-claude-diagnostics/diag9.result.json) · [NMS 复放](../runs/val/mmd-r4-claude-diagnostics/diag11.result.json) · [F1 原件](../runs/val/mmd-r4b-p0/scored-final-followup/comparison.json)。

## 按证据排序的 20 轮实验

| 优先级 | 机制及最小对照 | 何时扩大预算 |
|---|---|---|
| 1 · P0/P3 | 同一个成熟 R1、同 seed、同样本、同新优化器/日程。P3 只在原 TAL 正样本类别软标签中混入 25% detached 的真实框 IoU，负样本、TAL 匹配、box、DFL、归一化、网络和推理解码共用。现有 TAL 已有分类定位联合信号。P3 是小幅调整，用纯 IoU 给分类补连续监督，保留原有信号。 | 比较 P3−P0 和 P0−原 R1。若 P3 避免高 IoU 候选被劣质候选压掉、融合 AP75/AP90 同向，才考虑增加剂量或显式质量头。若 confidence 集中偏高、背景增多或融合互补下降，停止该剂量。参考 [TOOD](https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html)、[GFL](https://arxiv.org/abs/2006.04388)、[VarifocalNet](https://arxiv.org/abs/2008.13367)。 |
| 2 · 困难负样本与高频错误 | 只用 Fit 或 Fit 内按场景折外预测。优先复核 light/car 的高分背景，检查遗漏 GT、重复场景和框边界。先登记一档图级重采样或限额 logit 损失，对照同更新数普通微调，保证类别曝光不随意改变。 | 高分背景及错类下降，同时 AP50、难类召回、E 通道互补不下降。对疑似漏标处先做训练侧人工核验；未经核验的可疑样本不当硬负例。 |
| 3 · 冻结专项头 / 同 GT 排序 | 若 P3 找到信号但全网发生遗忘，配对比较冻结同一 backbone/neck 的普通检测头与专项头，显式冻结 BN 统计。若 P3 无几何召回损失但好框仍被压，配对只在同一 GT 的两个候选间做相对排序，以真实 IoU 差筛选可靠对比，使用固定小剂量。 | 学到的相对排序需穿过固定 NMS 与 WBF。验证同源冲突、跨尺度置信度、稀类正样本支持及高 IoU 独有命中。参考 [Rank & Sort Loss](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf)。 |
| 4 · 重复框感知 / One-to-One | 有明确重复框挤占预算的逐框证据后，先对同 GT 次优 anchor 做轻量排序或置信降权，保护邻近真实实例及多尺度候选；拥挤中的 repulsion 主要处理邻 GT 归属，区别于给同 GT 的多候选普遍加罚。One-to-One 优先独立支路或异构成员，保持原 one-to-many 供配对与 WBF。 | 对照固定前向数、Top-100 和相同 F1 槽位。需保有召回及互补匹配。联合 P4 在两个单项分别有证据后才测试。参考 [Repulsion Loss](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Repulsion_Loss_Detecting_CVPR_2018_paper.html)、[YOLOv10 双分配](https://arxiv.org/abs/2405.14458)。 |
| 5 · 多教师蒸馏 | 从已有合法 F1 权重离线缓存 Fit 内的多尺度共识或独有高 IoU，优先监督 GT 附近并报告教师同源偏差。比较同 checkpoint 的普通微调与一个固定蒸馏损失。对无 GT 预测仅作人工审计候选。 | 蒸馏同时改善单路质量和固定融合结果；若学生与教师错误高度同质，保留异构成员试验。参考 [DeFeat](https://openaccess.thecvf.com/content/CVPR2021/html/Guo_Distilling_Object_Detectors_via_Decoupled_Features_CVPR_2021_paper.html)。 |

R5-A A1 若在 E300 的小目标 .75 覆盖提高至少 5 pp、AP75 或 AP90 同向并有同槽信号，立项 P2 长训练或同预算复验。P2 多了一层检测头，不能与对成熟 R1 只改损失的 R6-P3 混在一次归因。若 E 表明主要缺的是 pre-NMS 高 IoU 候选，后续选择 P2、更合适的裁窗或异构回归机制（如 [D-FINE](https://arxiv.org/abs/2410.13842)），先核验本地依赖、算力和权重来源。

## 数据边界与效果判断

R6 Fit/Select 是 R5-A 场景分区与旧 1400 训练图的交集，共 **1033 / 151** 张。保留 600 张不参与此次微调，也不参与此次 Select。R1 的历史权重曾在旧 600 上选模，且 E300 有 216 张来自历史训练 1400，所以有三个不同问题：

- R5-A 自身 E300 适于判断 A0～A5 的 60 轮机制。F1 替换的旧 600 包含 452 张 R5-A Fit 和 64 张 Select。单列交集 84 张只作小样本佐证。
- R6 的旧 600 适于复用 F1 历史候选、比较 P0/P3 同亲本增量。E300 未参与这次 P0/P3 拟合，但有继承历史权重的监督重叠。进一步独立确认需要一次冻结的场景留出及未使用该分区的亲本。
- 训练、候选采集、标签诊断及阈值决策均基于官方 Train2000、现有亲本和本地运行。规则禁止在线模型服务、外部数据、测试集训练或人工标注测试集。此次研究未使用 Test1000 图像或标签。[赛规原件](跨校竞赛说明.pdf)

R6 晋级前，将原 R1、P0、P3 以一致 FP32 推理口径分别计单路和 F1 替换。换 R1 时替换其四个视图，保持来源顺序和对应权重，其他历史候选缓存照用。报告官方 12 类 AP50/75/90/95、mAP50–95、类与尺度支持、一对一覆盖、低分框被截断、高分背景、严格独有命中与场景重采样。成功条件预登记为固定融合 +0.5 pp，AP75/AP90 至少一项正向且另一项下降不超过 0.3 pp，结论不能由一个场景或稀有类独占。小幅正值保留为探索性信号。R5-A 数据如影响方案选择，同批 E 仅用于探索性复核。
