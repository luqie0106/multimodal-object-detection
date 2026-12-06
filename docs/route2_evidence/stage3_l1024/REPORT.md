# Stage 3 第一项：已有 D-FINE-L RGB 1024 训练的比赛口径重评（CPU，无新训练）

日期 2026-12-06。对象：服务器 `dfine_work/run_l1024_b2_s0`（11-28 训练，退出码 0，训练 6:34:23）。D-FINE-L，Train1400，`dfine_l_coco.pth`（SHA-256 `f1d76b20…19303d78`）初始化，输入 1024，batch 2，学习率按 2/32 线性缩放（骨干 7.8125e-7，其余 1.5625e-5），60 轮，其余同 640 的 `run_l8_s0`（batch 8，lr 6.25e-5）。分辨率、batch、学习率同时不同，**无法拆开归因**。

检查点：`last.pth` SHA-256 `a79764a8902ba99d73017e4aa58ccb73ebf6d2fe724fde45febebc3fee7abb93`（与本机 `round4_cands` 中 sidecar 一致）；`best_stg2.pth`（第 55 轮，原生 COCO AP 0.487）`3a317db04d30fb764fff1b75b61559e5f52bd6c5db12ae7d26fc1cd60fa94efc`。

H600、比赛评分器、每图 ≤100 框，单次，探索性（best 在 H600 上选出）。

| 系统 | mAP50–95 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|
| 640 last | 49.35 | 49.91 | 21.32 | 8.79 |
| 640 best | 49.58 | 50.46 | 21.48 | 8.56 |
| 1024 last | 43.72 | 45.32 | 19.65 | 8.17 |
| 1024 best | 48.44 | 51.14 | 21.55 | 7.80 |

场景级 bootstrap（364 场景，600 次，95%）：1024 last − 640 last = −5.63 [−7.23, −3.77]；1024 best − 640 best = −1.14 [−2.69, +0.30]（AP95 −0.76 [−3.31, +0.99]）。

IoU≥0.75 命中率（每图）：best 对 best +2.13 pp，独有命中 366 / 261（IoU≥0.9：309 / 202）；last 对 last +0.59 pp，346 / 375。

加入 V10 冻结基线（58.4621），权重 1、NMS 0.70：

| 视图 | 增量 pp | 来源 |
|---|---:|---|
| 1024 last | +0.0872 | 11-30 旧记录 `adds_last_summary_1130.md` |
| 640 last | +0.0219 | 同上 |
| 1024 best | +0.0372 | 本次 |
| 640 best | +0.0115 | 本次 |

## 结论

- 1024 单模型未优于 640；last 明显更差（AP50 −9.35），疑似欠训或不稳，原因未验证。
- 所有 V10 增量远低于 +0.3 pp 停止线 → 方向 A（D-FINE-L 追加 1024/1280）按预登记条件不投入。
- 高 IoU 命中有互补信号，但未转化为 AP，原因未查清。
- 方向 B 不在本次评估范围，未启动；等待审核及队长 R10 强池结论。

## 证据

`single.json`、`single.stdout.log`、`adds_best_comparison.json`、`adds_best_summary.md`、`adds_last_summary_1130.md`、`run.sh`（服务器 `runs/route2_l1024_eval/`）。
