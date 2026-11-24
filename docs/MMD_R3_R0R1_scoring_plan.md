# R0/R1/B2Long 正式比赛评分准备

2026-11-24。R0/R1 均已完成 150 轮，退出码 0，stderr 为空，600 图 best.pt 最终验证日志存在。B2Long 由用户确认完成 150 轮、计划任务退出码 0、原生 mAP50–95 约 46.4%，完整指标由 Windows Preflight 读取。以下来自原始 CSV，全部为 YOLO 原生验证 mAP50–95，单位为百分数。比赛口径基线为原 B2 60 轮的六成员替换 47.0791%。

| 模型 | 峰值（轮次） | 末轮 | 末10轮均值 | Mosaic 关闭前10轮 / 后10轮 | 训练耗时 |
|---|---:|---:|---:|---:|---:|
| B / 60 | 43.525（55） | 42.882 | 42.6644 | 41.1948 / 42.6644 | 1.240h |
| B2 / 60 | 44.139（57） | 44.096 | 43.2122 | 41.4108 / 43.2122 | 1.538h |
| R0 / 1024 | 46.187（150） | 46.187 | 46.0393 | 45.7235 / 46.0393 | 3.358h |
| R1 / 1280 | 46.458（130） | 46.192 | 46.2865 | 46.3607 / 46.2865 | 6.383h |

相同 seed0 下，R0 较 B 峰值提高 2.662 pp，额外训练 2.118h，约 1.26 pp/额外训练小时。R1 较 R0 峰值提高 0.271 pp，额外耗时 3.025h，约 0.09 pp/额外训练小时。两者均为描述性原生指标。R0 最后十轮继续小幅提升，R1 峰值在第 130 轮、后期基本平台，最终跌幅 0.266 pp，关闭 Mosaic 前后均值下降约 0.074 pp。R1 末轮训练 box/cls loss 0.75701/0.41912，验证 1.33854/0.96939，训练与验证差距提示泛化收益受限；不能仅凭末段波动判定严重过拟合。R1 的 best 与 last 选择存在指标上的理由，额外 last 推理暂缓，待 CPU 检查实际权重差异和比赛最佳分数再决定。Mac 未拉权重；Windows 入口会在 CPU 读取四个权重、记录字节数、SHA-256 和 best/last 不同状态张量数。

## 固定评分计划

复用历史评分器、600 图清单、类别映射、候选生成与 ZIP 回读；conf=.001、NMS IoU=.70、max_det=1000、batch=1、rect=True、half=False，WBF 等权 IoU=.75、全图 Top100。先用 B2 候选精确重放 47.0791%，完整逐类逐阈值 AP 必须一致，否则停止。B2 参考 JSON 及历史源缓存哈希与本地原件已核验；B2 逐框缓存仍在 Windows 待检查。

三个模型各执行一次 GPU 推理（每次 600 图），依次 R0@1024、R1@1280、B2Long@1024。R1 替换原 B1152 时，权重与推理尺寸一起变化。原 B2 与 B2Long 的替换比较保持 1024 推理尺寸。每路保留 gzip 后 NMS、前 Top100 的逐图候选。

基线成员顺序：A1024、B2@1024、A1152、原B1152、原B1024 flip、A1024 flip。保留翻转槽，不再生成已有候选。

| 测试 | 配置 |
|---|---|
| replace_r0 | R0@1024 替换 B2@1024 |
| replace_r1 | R1@1280 替换原B1152 |
| replace_both | 同时替换原 B2@1024 与原 B1152 |
| r0_r1_wbf | R0@1024 + R1@1280 |
| add_r0 / add_r1 / add_both | 基线分别追加 R0@1024、R1@1280、两路 |
| replace_b2long / add_b2long | B2Long@1024 分别替换 B2@1024、追加至基线 |
| long_models_wbf | R0@1024 + R1@1280 + B2Long@1024 |
| add_all_long | 基线追加三路长训练模型 |
| replace_b2long_add_r0_r1 | B2Long 替换同槽的 B2，再追加 R0 与 R1 |

包含三路单模型和一次基线复放，共16个评分配置。每项写 ZIP、mAP50–95、AP50/75/90/95、每类 AP、对 B2 的 pp 差值及目标覆盖。另记录 R0/R1 与 B2/B2Long 两组共同及独有 GT 命中。所有融合在 CPU 离线进行。

按 B2 1024 前向 28.7 秒估算，三路 GPU 推理约 2–3 分钟。含权重检查、基线回放、融合与覆盖诊断预计总计 5–10 分钟，实际以日志为准。

## 启动与取回

Mac 增量推送 `r3_long_eval.py`、`run_mmd_r3_long_score_windows.ps1`、`make_results_zip.py`。Windows 可先用 `-Preflight` 参数核实磁盘、活动 GPU Python 进程与三组 best/last checkpoint。正式入口为 `pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r3_long_score_windows.ps1`。任务名 `MMD-mmd-r3-r0r1-b2long-150ep-score`，结果在 `runs/val/mmd-r3-r0r1-b2long-150ep-score`，日志在相邻 `-logs` 目录。保留用户登录，SSH 可断开。手动停止为在日志目录创建 `stop.request`，程序在图像或 CPU 评分阶段边界以 75 退出。

先拉 `comparison.json`、`training_audit.json`、三份逐图 gzip 和四份评分日志（stdout/stderr/exit_code/provenance）。需要提交或复读时可按组合名追加对应 ZIP。Windows 实机待用户启动。
