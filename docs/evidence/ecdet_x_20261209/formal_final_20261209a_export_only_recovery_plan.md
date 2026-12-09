# formal-final-20261209a：仅导出恢复方案（开跑后补记，训练代码已冻结 c34efe2）

触发条件：训练已写出 `final.pth`（run_receipt 中 final 检查点 SHA 已记录），但 `final_export/` 缺失或导出/评分失败。

规则：
- 复用同一 `formal-final-20261209a/final.pth` 的 EMA（`ema.module`），不重新训练，不用 `best.pth`，不从 `admission_last.pth` 取任何状态。
- 导出沿用已冻结的 `export_final_h600.run_export`（BF16 autocast → FP32 输出 → 原生 PostProcessor → raw Top300 → NMS0.7 → Top100 → 统一评分），同一 H600 标注 SHA，600 图身份校验不放宽。
- 先核对 `final.pth` 的 `ecdet_training` 身份与 run_receipt 一致，且 EMA 更新数为 35000；不一致则判失败并保留现场。
- 持有同一共享 GPU 锁；失败不自动重试；失败回执保留，重试使用新输出目录名。
- 恢复脚本仅在需要时编写并先经 CPU 语法检查；它是独立新目录中的一次性封装，不修改 formal-scripts-07。

训练中途崩溃（无 final.pth）不属于本方案：只允许 `./tx_formal_launch.sh resume formal-final-20261209a`（默认 `last.pth`，轮边界），禁止 `admission_last.pth`。
