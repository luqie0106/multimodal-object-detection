# DEIMv2-X 冻结融合框精修

使用 V36-dual22-addRGB2-ECDet2 的最终 H600 框作为 RGB Final60 的去噪提示。每个有候选的图像只跑一次 RGB1024 特征编码，在同一次原生 FDR 解码中传入全部提示和正常匹配查询。提示使用原生类别嵌入和参考框，保留原生 eval 层与去噪注意力方向。输出逐行保留原类别、分数和顺序。坐标裁剪到图内，裁剪后退化的有限框保留原坐标并计数，非有限坐标使运行报错。无候选图保留空列表。

首版的所有预测提示组成一个可互相注意的组。上游 DN 训练使用由 GT 扰动生成的正负提示，本实验测的是把整图预测提示送进冻结解码器的效果。若全局指标下降，结论限于此配方，局部高分裁剪和其他视觉证据仍是独立假设。

## 环境与资产

在本分支检出目录执行。将 `MMD_ASSETS` 指向天选上已有资产的根目录，使用既有 Final60 环境 `.r45-envs/ltdetr/bin/python`。CUDA 路径固定 batch 1，默认沿用历史 Final60 导出的 FP32 并关闭 TF32，另提供 BF16 autocast 准入对照。权重按 EMA 严格载入。场景分析复用仓库 CPU 评分工具和 NumPy。

| 用途 | `MMD_ASSETS` 下的相对路径 |
| --- | --- |
| RGB Final60 EMA | `runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth` |
| Final60 沿用的 C3 模型配置 | `runs/ops/r38-c3/train/effective_config.yml` |
| Final60 历史导出所用的已适配 DEIMv2 源码 | `runs/ops/rpsb-train-20261208/post-rgb/current/export/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035` |
| 固定池二最终候选 | `runs/ops/ecdet-closeout-fusion-20261210/results/V36-dual22-addRGB2-ECDet2/predictions.json.gz` |
| H600 图像名单与 RGB | `.e02-split/multimodal_val_30.txt`、`datasets/Train2000/visible/` |
| H600 原图尺寸与评分标注 | `runs/val/mmd-r9b/joint-v1/dimensions.json`、`runs/val/mmd-r9b/joint-v1/truth.json.gz` |
| 已有 H600 场景和五折分组 | `docs/evidence/r31_astra/split.json` |

历史权重 SHA256 为 `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`，固定池二候选 SHA256 为 `5e4ea7effbb439b4d2dcc6be5d9335e62273ee85244964816514d2395e8b0790`。若历史导出源码在另一处，用 `refine --source /path/to/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035` 指定同一已适配源码树。入口不修改该源码。

## FP32 与 BF16 少量真实图像准入

在资产所在主机的 Bash 中执行。两次推理由独立进程在同一张卡上串行运行。清单前 8 张若没有冻结池候选最多的图，就用该图替换最后一张，同框数时以置信度之和打破平局。这张图用于测试最大提示数量。选图和构造提示均只读取冻结候选。

```bash
MMD_ASSETS=/home/luqie/projects/mmd
MMD_PY="$MMD_ASSETS/.r45-envs/ltdetr/bin/python"
MMD_SMOKE="$MMD_ASSETS/runs/research/deimv2-prompt-refinement/precision-01"
CUDA_VISIBLE_DEVICES=0 "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" refine --limit 8 --precision fp32 --out "$MMD_SMOKE/fp32"
CUDA_VISIBLE_DEVICES=0 "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" refine --limit 8 --precision bf16 --out "$MMD_SMOKE/bf16"
CUDA_VISIBLE_DEVICES= "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" compare-precision --fp32 "$MMD_SMOKE/fp32" \
  --bf16 "$MMD_SMOKE/bf16" --out "$MMD_SMOKE/comparison.json"
```

两臂成功后，`comparison.json` 给出原图像素尺度的框边最大偏移及其 P95、框间 IoU P05、每图差异、耗时和两臂推理阶段的 PyTorch 已分配及预留显存峰值，峰值包含已驻留的模型。若 FP32 显存和耗时合适，沿用 FP32。若考虑 BF16，用该对照复核定位差异，再于全量前锁定精度。精度选择使用坐标与资源数据，全量 AP 只用于评价精修效果。

## 完整 H600 推理和统一评分

```bash
MMD_ASSETS=/home/luqie/projects/mmd
MMD_PY="$MMD_ASSETS/.r45-envs/ltdetr/bin/python"
MMD_OUT="$MMD_ASSETS/runs/research/deimv2-prompt-refinement/h600-01"
MMD_PRECISION=fp32
CUDA_VISIBLE_DEVICES=0 "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" refine --precision "$MMD_PRECISION" --out "$MMD_OUT" && \
CUDA_VISIBLE_DEVICES= "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" score --out "$MMD_OUT"
```

仅评分子命令读取 H600 标注。它用原统一评分器重算原池及精修结果，两臂直接沿用最终候选集。基准 mAP50–95 应为 60.5399074%。`scores.json` 记录 mAP50–95、AP50、AP75、AP90、AP95 的两臂结果和百分点差。

全局 mAP50–95 或 AP90 任一未提升，评分在 `scene_stability.json` 记录停止原因。两者都提升时，同一评分命令在 CPU 上复用已有场景分组与预匹配评分函数，报告 600 次配对场景重采样的 95% 区间、五折差值，以及分别去掉每个场景后增益是否消失。区间和折差值只描述当前固定 H600 样本的稳定性。评分失败时可独立重跑命令最后的 `score`，沿用已生成的精修预测。

## 验证范围

本地 CPU 检查覆盖命令入口、候选读写、坐标替换、精度对照汇总、全局停止条件和场景配对评分。该 Windows 环境没有 Final60 权重、冻结候选及 PyTorch 运行环境。真实 FP32/BF16 前向、坐标差、显存峰值、15 分钟预算及完整 H600 分数待服务器验证。
