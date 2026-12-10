# DEIMv2-X 冻结融合框精修

使用 V36-dual22-addRGB2-ECDet2 的最终 H600 框作为 RGB Final60 的去噪提示。每个有候选的图像只跑一次 RGB1024 特征编码，在同一次原生 FDR 解码中传入全部提示和正常匹配查询。提示使用原生类别嵌入和参考框，保留原生 eval 层与去噪注意力方向。输出逐行保留原类别、分数和顺序。坐标裁剪到图内，裁剪后退化的有限框保留原坐标并计数，非有限坐标使运行报错。无候选图保留空列表。

## 环境与资产

在本分支检出目录执行。将 `MMD_ASSETS` 指向天选上已有资产的根目录，默认使用既有 Final60 环境 `.r45-envs/ltdetr/bin/python`。CUDA 路径固定 batch 1、BF16 autocast，权重按 EMA 严格载入。入口依赖该环境已有的 PyTorch、torchvision、Pillow 及 DEIMv2 导入依赖。

| 用途 | `MMD_ASSETS` 下的相对路径 |
| --- | --- |
| RGB Final60 EMA | `runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth` |
| Final60 沿用的 C3 模型配置 | `runs/ops/r38-c3/train/effective_config.yml` |
| Final60 历史导出所用的已适配 DEIMv2 源码 | `runs/ops/rpsb-train-20261208/post-rgb/current/export/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035` |
| 固定池二最终候选 | `runs/ops/ecdet-closeout-fusion-20261210/results/V36-dual22-addRGB2-ECDet2/predictions.json.gz` |
| H600 图像名单与 RGB | `.e02-split/multimodal_val_30.txt`、`datasets/Train2000/visible/` |
| H600 原图尺寸与评分标注 | `runs/val/mmd-r9b/joint-v1/dimensions.json`、`runs/val/mmd-r9b/joint-v1/truth.json.gz` |

历史权重 SHA256 为 `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`，固定池二候选 SHA256 为 `5e4ea7effbb439b4d2dcc6be5d9335e62273ee85244964816514d2395e8b0790`。若历史导出源码在另一处，用 `refine --source /path/to/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035` 指定同一已适配源码树。入口不修改该源码。

## 少量真实图像 GPU 准入

在资产所在主机的 Bash 中，直接使用以下命令。输出目录每次选新路径。

```bash
MMD_ASSETS=/home/luqie/projects/mmd
MMD_PY="$MMD_ASSETS/.r45-envs/ltdetr/bin/python"
CUDA_VISIBLE_DEVICES=0 "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" refine --limit 8 \
  --out "$MMD_ASSETS/runs/research/deimv2-prompt-refinement/smoke-01"
```

该命令处理清单前 8 张图，输出兼容评分器的 `predictions.json.gz` 和 `refinement.json`。后者记录框数、坐标变动数和裁剪退化数。

## 完整 H600 推理和统一评分

```bash
MMD_ASSETS=/home/luqie/projects/mmd
MMD_PY="$MMD_ASSETS/.r45-envs/ltdetr/bin/python"
MMD_OUT="$MMD_ASSETS/runs/research/deimv2-prompt-refinement/h600-01"
CUDA_VISIBLE_DEVICES=0 "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" refine --out "$MMD_OUT" && \
CUDA_VISIBLE_DEVICES= "$MMD_PY" -B -m research.deimv2_prompt_refinement.run \
  --root "$MMD_ASSETS" score --out "$MMD_OUT"
```

仅评分子命令读取 H600 标注。它复用原统一评分器并重算原池及精修结果，不对已经定稿的两臂再做 NMS 或重排。基准 mAP50–95 应为 60.5399074%。`scores.json` 记录 mAP50–95、AP50、AP75、AP90、AP95 的两臂结果和百分点差。评分失败时可独立重跑命令最后的 `score`，沿用已生成的精修预测。

## 验证范围

本地 CPU 检查覆盖命令入口、候选读写、坐标替换与统一评分接线。该 Windows 环境没有 Final60 权重、冻结候选及 PyTorch 运行环境。真实模型前向、显存峰值、15 分钟预算及完整 H600 分数由 GPU 准入验证。
