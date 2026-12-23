# 多模态目标检测 · 课程实验报告

以 `main.tex` 为入口，在本目录使用 XeLaTeX 连续编译两次。正文和九张数据表位于 `body.tex`。两张流程图和两张数据图分别由 `network.tex`、`fusion.tex`、`scores.tex`、`intervals.tex` 中的 TikZ 代码生成。唯一的外部图片是原封面校名题字。

```sh
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

正文按四号字（14 bp）排版。请使用含 xeCJK、TikZ、booktabs 和 needspace 的 TeX Live 环境。源码优先选择宋体（SimSun）与 Times New Roman，缺少时会自动回退。仓库中的 PDF 采用 Noto Serif CJK SC 和 Liberation Serif 预览。按[竞赛说明第 5 项及附件 2](../跨校竞赛说明.pdf)生成正式文件时，请在装有指定字体的环境编译，复查分页后按 2026DB学号-姓名.pdf 命名。封面信息和预览文件名沿用来稿。

## 数据复核入口

| 报告位置 | 核对记录 |
|---|---|
| 2.1–2.2 | [数据加载](../../ultralytics/data/multimodal.py)、[深度统计](https://github.com/luqie0106/multimodal-object-detection/blob/route2-teammate/docs/MMD_route2_modality_diag_report.md)、[380 条待审记录](../MMD_R4B_P0_implementation.md)、[近重复图复核](../MMD_R5_independent_research_claude.md)、[七通道对照](../BT1_independent_review_codex.md) |
| 图 1、表 1 | [红外采样实现](../../tools/route2_frozen/dfine_rgbir.py)、[D-FINE-L 原实验及检查点说明](https://github.com/luqie0106/multimodal-object-detection/blob/route2-teammate/docs/MMD_route2_rgbir_dfine_L_results.md) |
| 表 2 | [1024](https://github.com/luqie0106/multimodal-object-detection/blob/route2-teammate/docs/route2_evidence/round7/v10_summary.md)、[1280](https://github.com/luqie0106/multimodal-object-detection/blob/route2-teammate/docs/route2_evidence/round8/v10_summary.md)、[单模型复评](../MMD_Round8_fusion_evaluation.md)。增量取队友原表中权重 1 的追加结果，按原表显示精度舍入。 |
| 表 3、图 2 | [29 路清单](../evidence/final250-20261223/parent.csv)、[融合](../../research/r44_production/fusion.py)、[排序特征](../../r38_r39_credit.py)、[分割和输出复核](../MMD_candidate_retention_20261220.md) |
| 表 4、图 3 | [提交索引](../submission-handoff/README.md)、[早期成绩](../MMD_R31_R32_final_report.md)、[P13](../MMD_R45_production_delivery.md)、[最终回执](../evidence/detector-round7-20261220/guided-production-receipts.tsv)。图 3 仅展示至最佳方案的代表版本。 |
| 表 5、图 4 | [S0 配对差值及区间](../evidence/final250-20261223/fixed-cpu/README.md)、[完整流程](../evidence/dot-astra62-exact250-h600-20261221/README.md)。两次评估的端点不同。 |
| 表 6、表 7 | [场景折外排序](../MMD_R31_astra_research.md)、[分割前后逐档匹配](../evidence/fusion-round5-20261220/flows.csv)、[排序与名额变化](../MMD_HS_transfer_round5_20261220.md) |
| 表 8、表 9 | 按来稿保留团队进度和分工。 |

复核依据为已归档的配置、代码、汇总数据及队长回报的线上显示分。未重新训练、运行测试集或向竞赛平台提交。
