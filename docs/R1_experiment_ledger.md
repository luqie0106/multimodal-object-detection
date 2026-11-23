# MMD 第一轮实验台账

2026-11-23。Windows 六成员 WBF 为 **46.8626% 本地留出 mAP50–95**，比四成员高 **0.4732 pp**，比 R0-B 高 **1.6838 pp**。CPU 只重推 A 翻转并复用 Windows 五成员缓存的混合结果为 46.8634%，高 0.0009 pp。后续对照固定 Windows 配置。

## 口径和原始结果

正式验证指历史运行使用项目比赛口径计算本地得分。以下路径均相对 `runs/val/`。各主线实验用 600 张，清单哈希见[最佳版本](MMD_best_holdout.md)。独立单模型分数 JSON 本身不含清单哈希，A 由消融对照精确复现，B 由 Windows NMS 0.70 对照精确复现，R0-B 由候选二成员精确复现。smoke 只作格式或运行检查。AP 列为百分数，差值统一相对 R0-B，仅用于对照定位，干预的直接对照见后文。退出码 0 的证据位于对应的 `-logs/exit_code.txt`，联合 Windows 运行使用 `bt1-followups-logs/{offline,tta,nms}.exit_code.txt`。空白指标用破折号标记。

| 实验 / case | 原始结果 | 退出码或状态 | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Δ pp |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BT1-A RGBDT | `wave0/zip-bt1a/score.json` | 0 | 42.3655 | 68.0857 | 43.6093 | 12.0182 | 3.2824 | -2.8132 |
| BT1-B RGB | `wave0/zip-bt1b/score.json` | 评分已落盘，退出码缺 | 42.3925 | 68.5188 | 43.0527 | 12.1298 | 3.0927 | -2.7863 |
| R0-B A+B 1024 | `wave0/wbf-bt1ab/score.json` | 0 | 45.1788 | 70.5662 | 46.6842 | 12.7333 | 3.9550 | +0.0000 |
| 四成员直接推理 | `bt1ab-multiscale-1024-1152/score.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| RGB YOLO11m | `wave0/r1-rgb-yolo11m-1024-b4-60ep-score/score.json` | 0 | 41.6674 | 68.1924 | 40.7695 | 13.9008 | 3.7226 | -3.5114 |
| E04 对照 | `wave0/zip-e04/score.json` | 评分已落盘，退出码缺 | 29.8491 | 53.0200 | 27.6089 | 5.7119 | 1.4678 | -15.3297 |
| ZIP smoke | `wave0/zip-smoke/score.json` | 评分已落盘，退出码缺 | 7.3288 | 14.3407 | 6.4939 | 0.7257 | 0.1311 | -37.8500 |
| two | `bt1ab-candidate-eval/comparison.json` | 0 | 45.1788 | 70.5662 | 46.6842 | 12.7333 | 3.9550 | +0.0000 |
| plus_a1152 | `bt1ab-candidate-eval/comparison.json` | 0 | 45.9485 | 71.5745 | 48.1045 | 13.9657 | 4.5496 | +0.7698 |
| plus_b1152 | `bt1ab-candidate-eval/comparison.json` | 0 | 45.9649 | 70.9514 | 48.0663 | 14.2087 | 4.1393 | +0.7862 |
| four | `bt1ab-candidate-eval/comparison.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| four_plus_flip | `bt1ab-candidate-eval/comparison.json` | 0 | 46.5826 | 71.9985 | 48.9172 | 15.0718 | 4.6758 | +1.4038 |
| two | `bt1ab-candidate-eval-replay-local/comparison.json` | 0 | 45.1788 | 70.5662 | 46.6842 | 12.7333 | 3.9550 | +0.0000 |
| plus_a1152 | `bt1ab-candidate-eval-replay-local/comparison.json` | 0 | 45.9485 | 71.5745 | 48.1045 | 13.9657 | 4.5496 | +0.7698 |
| plus_b1152 | `bt1ab-candidate-eval-replay-local/comparison.json` | 0 | 45.9649 | 70.9514 | 48.0663 | 14.2087 | 4.1393 | +0.7862 |
| four | `bt1ab-candidate-eval-replay-local/comparison.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| four_plus_flip | `bt1ab-candidate-eval-replay-local/comparison.json` | 0 | 46.5826 | 71.9985 | 48.9172 | 15.0718 | 4.6758 | +1.4038 |
| five | `bt1-followups/tta/comparison.json` | 0 | 46.5826 | 71.9985 | 48.9172 | 15.0718 | 4.6758 | +1.4038 |
| six_plus_a_flip | `bt1-followups/tta/comparison.json` | 0 | 46.8626 | 72.3712 | 49.0228 | 15.2956 | 4.2994 | +1.6838 |
| five | `bt1ab-followup-tta-local/comparison.json` | 0 | 46.5826 | 71.9985 | 48.9172 | 15.0718 | 4.6758 | +1.4038 |
| six_plus_a_flip | `bt1ab-followup-tta-local/comparison.json` | 0 | 46.8634 | 72.3482 | 49.0220 | 15.2962 | 4.2990 | +1.6847 |
| four | `bt1-followups/offline/comparison.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| class_quota_1 | `bt1-followups/offline/comparison.json` | 0 | 46.3851 | 71.4834 | 49.3330 | 14.6314 | 4.8480 | +1.2064 |
| median_coordinates | `bt1-followups/offline/comparison.json` | 0 | 46.1415 | 71.4326 | 48.7677 | 14.9811 | 4.5461 | +0.9627 |
| four | `bt1ab-followup-offline-scored-local/comparison.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| class_quota_1 | `bt1ab-followup-offline-scored-local/comparison.json` | 0 | 46.3851 | 71.4834 | 49.3330 | 14.6314 | 4.8480 | +1.2064 |
| median_coordinates | `bt1ab-followup-offline-scored-local/comparison.json` | 0 | 46.1415 | 71.4326 | 48.7677 | 14.9811 | 4.5461 | +0.9627 |
| full | `bt1a-modality-ablation/comparison.json` | 0 | 42.3655 | 68.0857 | 43.6093 | 12.0182 | 3.2824 | -2.8132 |
| zero_ir | `bt1a-modality-ablation/comparison.json` | 0 | 41.7344 | 68.5684 | 41.0664 | 11.3845 | 3.0467 | -3.4444 |
| zero_depth | `bt1a-modality-ablation/comparison.json` | 0 | 42.1663 | 68.1060 | 42.9945 | 12.0953 | 3.1619 | -3.0125 |
| zero_ir_depth | `bt1a-modality-ablation/comparison.json` | 0 | 41.7314 | 68.4965 | 40.8782 | 11.3656 | 3.1960 | -3.4473 |
| pre_nms | `bt1-followups/nms/comparison.json` | 0 | 13.4698 | 19.1396 | 13.9767 | 6.2149 | 1.9996 | -31.7090 |
| nms_0.70 | `bt1-followups/nms/comparison.json` | 0 | 42.3925 | 68.5188 | 43.0527 | 12.1298 | 3.0927 | -2.7863 |
| nms_0.80 | `bt1-followups/nms/comparison.json` | 0 | 41.9580 | 66.7944 | 42.7496 | 12.5015 | 3.0923 | -3.2207 |
| WBF 换 B：nms_0.70 | `bt1-followups/nms/comparison.json` | 0 | 46.3894 | 71.4898 | 49.3385 | 14.6314 | 4.8480 | +1.2106 |
| WBF 换 B：nms_0.80 | `bt1-followups/nms/comparison.json` | 0 | 46.0679 | 71.2000 | 48.7270 | 14.5729 | 4.8245 | +0.8891 |
| pre_nms | `bt1-nms-probe-local-retry1/comparison.json` | 0 | 13.4391 | 19.1168 | 13.9782 | 6.1472 | 1.9151 | -31.7397 |
| nms_0.70 | `bt1-nms-probe-local-retry1/comparison.json` | 0 | 42.3491 | 68.4924 | 42.9379 | 12.1211 | 2.9983 | -2.8296 |
| nms_0.80 | `bt1-nms-probe-local-retry1/comparison.json` | 0 | 41.9110 | 66.7710 | 42.6260 | 12.4632 | 2.9978 | -3.2677 |
| WBF 换 B：nms_0.70 | `bt1-nms-probe-local-retry1/comparison.json` | 0 | 46.3736 | 71.4834 | 49.3194 | 14.6305 | 4.8482 | +1.1948 |
| WBF 换 B：nms_0.80 | `bt1-nms-probe-local-retry1/comparison.json` | 0 | 46.0684 | 71.1719 | 48.7323 | 14.5816 | 4.8249 | +0.8896 |
| six_baseline | `bt1-roi-refine-retry1/comparison.json` | 0 | 46.8626 | 72.3712 | 49.0228 | 15.2956 | 4.2994 | +1.6838 |
| rgb | `bt1-roi-refine-retry1/comparison.json` | 0 | 46.7587 | 72.5590 | 48.6398 | 14.4757 | 4.1950 | +1.5799 |
| rgb_ir | `bt1-roi-refine-retry1/comparison.json` | 0 | 46.8000 | 72.5486 | 48.6849 | 14.3931 | 4.0756 | +1.6213 |
| 原始启动失败 | `bt1-roi-refine-logs/stderr.log` | 1 | — | — | — | — | — | — |
| 原始启动失败 | `bt1-nms-probe-local-logs/stderr.log` | 1 | — | — | — | — | — | — |
| e03 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 29.4895 | 52.7690 | 27.6862 | — | — | -15.6892 |
| e04 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 29.8491 | 53.0200 | 27.6089 | — | — | -15.3297 |
| e04/cap3 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 29.8151 | 52.9731 | 27.5940 | — | — | -15.3637 |
| e04/cap5 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 29.8100 | 52.9632 | 27.5988 | — | — | -15.3687 |
| wbf0.55/cap0 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 28.9700 | 52.5713 | 26.7882 | — | — | -16.2088 |
| wbf0.55/cap3 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 28.9635 | 52.5379 | 26.7974 | — | — | -16.2152 |
| wbf0.55/cap5 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 28.9597 | 52.5338 | 26.7992 | — | — | -16.2191 |
| wbf0.65/cap0 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 30.2797 | 53.2534 | 29.0930 | — | — | -14.8990 |
| wbf0.65/cap3 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 30.2483 | 53.1817 | 29.0870 | — | — | -14.9304 |
| wbf0.65/cap5 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 30.2400 | 53.1854 | 29.0843 | — | — | -14.9387 |
| wbf0.75/cap0 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 31.8992 | 54.5520 | 30.2018 | — | — | -13.2795 |
| wbf0.75/cap3 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 31.8905 | 54.5533 | 30.1912 | — | — | -13.2883 |
| wbf0.75/cap5 | `wave0/postproc/postproc.json` | 评分已落盘，退出码缺 | 31.8725 | 54.4866 | 30.1942 | — | — | -13.3062 |

## 配置与状态

| 组别 | 输入、参数与状态 |
|---|---|
| BT1、YOLO11m | 各自 `runs/rgbdt/<run>/args.yaml`、`results.csv`，BT1 另有 `provenance.json`。A/B 分别为 RGBDT/RGB YOLO11s，m 为 RGB YOLO11m，均取 best.pt。1400/600，1024，batch 4，nbs 16，workers 2，60 epoch，AMP，seed 0，AdamW auto 路径，warmup 3 epoch，close mosaic 10。配置中的 lr0=0.01 被 auto 忽略。 |
| R0-B、四成员、候选缓存 | R0-B 为 A/B 1024；四成员加 A/B 1152；候选运行另存 B 1024 flip。均用各自 best.pt。候选缓存为后 NMS、前 WBF 与提交截断；重放复现直接四成员全部五个指标。加入单侧 1152 的两个对照也已评分。较早 Wave0 postproc 用 E03/E04 single/0.001 缓存，等权 WBF IoU 0.55/0.65/0.75 与每类保底 0/3/5。 |
| 翻转与离线策略 | 五成员加 B flip，六成员再加 A flip，均为 1024、手动水平镜像。离线保底对四成员施加每类 1 框，余量按原分数填充。中位数对已入选 Top-100 的框匹配同类、IoU ≥0.75 的各成员最近框，每成员至多一个、至少三成员，保持类别和分数。 |
| IR/Depth | A 权重冻结，1024，letterbox 和归一化后把 IR 通道 3–5、Depth 通道 6 或两者置零，含 padding。正式验证的是缺失输入敏感度。 |
| NMS | B 1024，类内 0.70/0.80，比较置信度过滤后的单标签 pre-NMS（预排序最多 30000）及固定 NMS 结果。还将各 NMS 版替换四成员中的 B1024，其余三成员原样。首次 CPU 命令 KeyError: experiment，重试完成；Windows 0.70 复现 B 及四成员；CPU 路径四成员控制为 46.3736%。 |
| ROI refine | 首次启动 GPU 进程检查退出 1，历史重试评分退出 0。训练从 1400 图中固定种子抽 512 图，509 图有匹配。B1024 提议框，3602 ROI。每头 10 epoch、seed 1729、CPU、AdamW 0.001、batch 128、SmoothL1 β=0.05、64×64 ROI、1.6 倍上下文。同类匹配 IoU≥0.50，conf≥0.05，最小边 4 px，每图训练最多 16 ROI，边界相对修正限幅 ±0.20。验证改用六成员 Top-100 融合候选，冻结分数，分别修改 8614 框。 |
| 尚无正式验证 | 独立的质量分数校准、Soft-NMS、其他跨类校准没有本轮评分记录。离线 ZIP 生成模式属于已实现的工具能力。六成员直出 Test1000 入口只做静态及单元验证。第二轮报告的训练和架构实验是提案。 |

Windows R0-B 与四成员 launcher 都显式传入 WBF 0.75 与 cap 0。

E04 是较早的七通道基线，Wave0 分数入口为 `make_results_zip.py` 与 E04 100 epoch best.pt。ZIP smoke 用于流程验证。两者的运行输出见 `wave0/zip-{e04,smoke}.log`。对主线方式、各模型路径和命令，参见[最佳版本](MMD_best_holdout.md)。

## 第一轮收获

- **尺度整体有效。** 单加 A1152、B1152 分别 +0.7698、+0.7862 pp，双加 +1.2106 pp。AP75/90/95 分别 +2.6543/+1.8980/+0.8930 pp。IoU 0.90 截断前匹配 816→888，支持高精度候选或融合几何改善。记录未隔离单尺度召回、坐标平均、分数变化的独立贡献。
- **翻转平均有益，最高 IoU 变差。** B flip +0.1932 pp，A flip 再 +0.2800 pp。四到六 AP50 +0.8814、AP75 −0.3157、AP90 +0.6642、AP95 −0.5485 pp。五成员在 IoU 0.90 的截断后匹配从 883 到 906。六成员未记录同口径覆盖，无法分解其增益来源。四到六已占满 100 框的图片由 225 到 249。
- **覆盖与排序分离。** 一对一覆盖完全忽略分数，比赛 AP 按分数做贪心匹配并惩罚重复 FP。B 从 NMS 0.70 放宽到 0.80，保留框 58294→77401，截断前 IoU 0.90 覆盖 761→805，截断后 759→799，同时 IoU 0.50 截断后 3537→3526。AP90 +0.3717 pp，AP50 −1.7244 pp，总分 −0.4345 pp。仅替换一位融合成员后总分仍 −0.3215 pp。候选拥挤及 FP 排名是可解释机制，现有日志未逐框归因。
- **保底和中位数收益不足。** 每类保底替换 150 图的 317 框，AP 降 0.0043 pp。中位数改 11242 框，AP90 加 0.3497 pp，同时 AP75 降 0.5708 pp，总分降 0.2479 pp。成员的偏差可能相关，坐标逐边取中位数也忽略框质量分数，原因需用按尺寸和共识强度分层的配对误差确认。
- **模态贡献有证据，幅度依赖这个模型和掩蔽方式。** 相对完整 A，置零 IR、Depth、两者分别 −0.6311、−0.1992、−0.6341 pp。去 IR 的 AP75 −2.5429 pp，去 Depth 的 AP75 −0.6148 pp。A 与独立训练的 B 总分差 −0.0270 pp，A 的 AP75 高 0.5566 pp。掩蔽分布、模态交互和重新训练后的表现需另测，不能把两个跌幅直接相加或解释成因果贡献。
- **ROI 配对失败的证据边界。** RGB / RGB+IR 总分分别 −0.1039/−0.0625 pp，AP50 微涨而 AP75/90/95 均跌。训练损失只从约 .03365 降到 .03353/.03355。BT1-B 单模型到六成员的提议分布变化由代码确认；512 图和 10 epoch、64 px crop、目标截断、固定分数均为影响因素。没有同分布对照、拟合容量检查或验证残差统计，无法判定训练不足、容量不足或分布偏移各占多少。重试得分排除了“只因启动失败而无结果”。
- **高 IoU 首要追踪候选和排序。** 四成员按 4028 个有效 GT 统计，0.50/0.75/0.90 截断前为 3744/2755/888，截断后 3644/2678/883。AP75 以后，候选进入 Top-100 前已有大量损失；B 的 pre-NMS 高 IoU 覆盖更高，故不能归咎于检测器完全没生成框。AP95 没有等价覆盖记录，归因尚待补测。第二轮报告给出可分离的诊断路径。

E08 的 1280 batch 4 路线有原生训练结果与 epoch 90 续跑到 100 的退出码 0（`runs/rgbdt/rgbdt-e08-imgsz1280-100epoch-b4-nbs16-w4-seed0/{results.csv,resume1_status.json}`），原生峰值 29.698%，末轮 28.603%。本机未见对应 600 图比赛评分 JSON，五个比赛指标留空。

本轮只读取历史成绩与产物。候选覆盖是逐图、同类别、最大基数一对一匹配，基线已过合法框及置信度过滤，按全体实例汇总；比赛 AP 是按类宏平均。历史原生训练指标曾出现 4027 标签，比赛评分覆盖分母为 4028；两条管线的过滤或缓存差异待同图核查。
