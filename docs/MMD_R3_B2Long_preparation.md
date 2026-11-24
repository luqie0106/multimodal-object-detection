# B2Long 150 轮准备（2026-11-24）

B2 原始 60 轮退出 0，原生峰值 44.139%（57 轮），比赛单模型 42.9394%，加入原六成员 b1024 槽位后 47.0791%。本次冷启动沿用 B2 seed1 及 R0 已完成的 150 轮配方。

本地原始 R0/R1 CSV 均完整 150 轮，两项退出 0，stderr 空并执行了 best.pt 最终验证。R0 峰值/末轮 46.187%（150），用时 3.358h，峰值保留显存 3158 MiB；R1 全程峰值 46.458%（130），末轮 46.192%，用时 6.383h。R0 和 B2 原 YAML 除路径、轮数、seed 和 optimizer/lr0/momentum/warmup_bias_lr 外一致。B2 日志实际选 AdamW(.000625,.9)，源码 auto 将 bias warmup 设置为零；150 轮 auto 会跨过 10000 迭代阈值，因此显式 AdamW 保持原有效配置。历史 B2 的峰值保留显存 2988 MiB。无须重复 Smoke。

新目录 `runs/rgbdt/mmd-r3-b2-rgb-1024-b4-150ep-seed1`。RGB，1024，batch4，seed1，nbs16，workers2，AMP，warmup3，momentum warmup .8，lr0 .000625，lrf .01，weight_decay .0005，close_mosaic10；原始增强和固定 1400/600 划分沿用。初始化 SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`。Mosaic 在 141 轮关闭。预计约3.4–4小时。任务无固定截止，保留手动 stop 文件。相同参数 CUDA OOM 时若存在可恢复 last.pt，最多续跑一次（此前匹配训练峰值低于 5120 MiB）。R0/R1 比赛评分暂缓。

Mac 推送 `train_bt.py`、`run_mmd_r3_windows.ps1`、`schedule_mmd_r3_trains_windows.ps1`。Windows 手动执行 `pwsh -NoProfile -ExecutionPolicy Bypass -File .\schedule_mmd_r3_trains_windows.ps1 -B2Long`，任务名 `R3-B2Long-Train`。仅在 Windows 实际运行时检查 GPU 占用，不能以本地记录保证当前 GPU 空闲。
