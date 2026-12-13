# Train2000：三个 Full 亲本的原生 Test1000 离线导出

仅做比赛生产，不是科研验证。天选上的训练目录为
`runs/production/train2000-20261212/`，三项训练、完成回执与实际配置见主分支
`b5455d8:docs/evidence/full-production-20261213/`。全量训练包含 H600，不据此选轮。

| 导出臂 | 固定权重 | 原生推理路径 |
| --- | --- | --- |
| ECDetFull | Full50 final.pth，ema.module | 沿用 ECDet 的 Test1000 导出入口和 formal-scripts-07 原生后处理；改用 Full 配置、权重与 50,000 次 EMA。1024² RGB ImageNet 标准化，BF16 前向，FP32 后处理。 |
| C4Full | Full120 epoch120.pth，ema.module | 复用 R43 的加载逻辑并核对新身份、119 轮索引及 14,986 次 EMA；直接调用 research/r43_production/native_runtime.py:infer。1024² RGB 单位区间，FP32，关闭 TF32。 |
| RFFull | Full50 last.ckpt，SuccessfulEMA.average_model_state_dict | RF-DETR 1.12.1 严格载入 6,241 次有效更新后的 EMA，复用 R14 的无标签验证布局与 R12 的候选转换。原生 1024 保持比例、padding mask、FP16 autocast，不做强制正方形缩放。 |

## 原生入口与产物

天选项目根目录下的 `runs/production/full-inference-20261213a/source/` 为本次部署位置。
使用既有本地环境，离线运行 `bash <source>/run.sh <臂名>`；ECDetFull、C4Full、
RFFull 串行，每臂均持有既有 `runs/ops/mmd-next-stage-20261209.gpu.lock`。
原目录已有产物时入口拒绝覆盖，不要重跑已通过的缓存。

三个臂均由同一份官方 visible 身份清单核对实际文件。各臂目录保留
`candidates.json.gz`、`report.json`，上一级保留各臂独立起止时间及退出码。
候选格式为 stem → [[class, cx, cy, w, h, confidence], …]，原图坐标裁边后归一化，
保留原生 Top300 中有效的 0–11 类，未做流内 NMS、Top100 或融合。
仅提交导出源码和紧凑回执，不含权重、预测、图像身份列表及日志。

## 运行结果

2026-12-13 北京时间 11:58:32 至 12:05:30。各臂进程墙钟合计 380 秒（不含中间切换空档）。
见 [紧凑回执](inference-completion.json)：退出码均为 0；逐流回读 gzip，核对 SHA、
1000 个官方身份覆盖、有效行数和归一化类别／坐标／置信度范围。显存列为
PyTorch 峰值 allocated，并非总显存占用。没有生成或推断任何比赛分数。

| 亲本 | 图像 | 候选行数 | 进程墙钟 s | 峰值 allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| ECDetFull | 1000 | 299944 | 119 | 436.65 |
| C4Full | 1000 | 299897 | 181 | 632.99 |
| RFFull | 1000 | 287022 | 80 | 318.93 |
