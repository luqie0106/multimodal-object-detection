# R28 DEIMv2-X｜100 轮与冻结评价结案

**Best93 与 Final100 都更适合作为新增亲本，而非替换 V10 的 L-Best87。** 原定主终点 Final100 在 V10 add4 得 58.609205%，Best93 得 58.808315%；两者均完成原生导出与统一评分。V10 逐端点复现 58.462119%。这是 H600 比赛代理，不是线上成绩。

| 端点（EMA） | 训练时原生 AP | 重载原生 full-post | 转换后原生 | 统一 raw | 统一 NMS .70 | V10 add4（Δ pp） | V10 replace4（Δ pp） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best93 | 56.205078 | 56.211897 | 56.213262 | 55.998586 | 55.930470 | **58.808315（+0.346196）** | 58.379387（−0.082732） |
| Final100 | 54.581023 | 54.581473 | 54.584116 | 54.390363 | 54.378229 | **58.609205（+0.147086）** | 58.107578（−0.354541） |

单位 %。原生与统一评分的匹配、序列化与截断口径不同；导出复评没有用训练曲线数值顶替。固定 add4 的 AP50/75/90/95：Best 为 **84.17017/63.82194/26.82103/8.79452**；Final 为 **84.23992/63.38367/26.77699/8.98230**。两者 AP95 均低于 V10 的 9.61791%。Best 单模与 add4 总体更好，Final 在 add4 的 AP50/95 略高。全指标及逐类详见 [Best](evidence/r32_astra/r28/best/scores.json) 和 [Final](evidence/r32_astra/r28/final/scores.json)。

## 运行和训练状态

- Windows 原计划任务 `mmd-r28-x-1024-cpu3/managed/attempt-20261201T114927684Z-47db5e4a`，由第 3 轮有效状态续至 100。整个日程前两轮 b1/a16、第 3 轮起 b2/a8；RGB1024、Train1400/H600、有效 batch 16。累计 CUDA OOM 0，无新增恢复或配方变更。收尾期 300 秒只读观察；最后的 0% GPU 采样并非失败。
- [主退出码](evidence/r32_astra/r28/managed/exit_code.txt) **0**；训练及 Final/Best 各自 collect/native_score/统一 score 七阶段均退出 **0** 并清理进程树。managed 的 GPU 工作负载墙钟 63,661.889 秒（含训练、导出，不含前置 Smoke/trial），其中训练 63,330.656 秒；Final/Best 两次收集 169.468/161.765 秒。各阶段 [completed 与 process 原件](evidence/r32_astra/r28/stages/)。
- Best 819,516,948 B，SHA `6f0dbc7d2c6415f7354f20643ad46556a63af6161a812bf6f888667dccdd0555`；Final SHA `592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff`。Best/Final 候选、EMA 指纹、原生导出契约分别见 [Best report](evidence/r32_astra/r28/best/report.json)、[Final report](evidence/r32_astra/r28/final/report.json)。两份候选保留在 Windows，未传大权重或候选。
- 对 **Best 原件**只读 CPU 实查：[best-state.json](evidence/r32_astra/r28/best-state.json)。live model 与 EMA 各 989 键，核实存在不同张量；685 个 AdamW 状态、step 8175；scheduler `last_iter=65099`；scaler `scale=1024`，EMA updates=8184；Python、NumPy、torch CPU 与 CUDA RNG 状态均已保存。原导出加载器还核过 FP32 moments、掩码和 EMA 计数。Windows 内容寻址 NTFS 硬链接并设只读，与原文件同字节；不是异盘备份。不需要拼接 Final，也未试跑额外训练。
- 归档任务 `01` 退出 **0**；Mac 严格核验 165,312 B 传输包 SHA `b7bda786d710f5af00ac1d5c52785e63c569e0fcb16d87afe928d138f3f74dba`、ZIP CRC、40 个成员及逐件清单。见 [transport](evidence/r32_astra/r28/transport.json)。

## 后期退化能否修正？

X 第 92/93/94/95/96/97/98/99/100 轮原生 AP 分别为 55.995、56.205、55.932、55.471、54.902、55.116、54.962、54.799、54.581%。第 93 到 100 轮训练 loss 25.500→23.543，原生 AP **−1.624055 pp**。同系 R15-L 的原始 100 轮日志（`runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/epochs.jsonl`，SHA `ef66a3642ae8c2cbc6e11a2593672792dd9f227f2049b09b45ff2b04d488d0ce`）为 Best87 55.162752%→Final100 54.024050%，**−1.138702 pp**。均在尾段观察到退化，不只是一处转换错误。

两配方在 epoch-index 92 进入无强增强尾段，LR 已在低位；L/X 的 matcher 切换点不同。在同一历史 H600 上挑 Best 有选轮偏差，这些观察不能分离增强关闭、LR、EMA 滞后和一般过拟合的因果作用。**工程上可从 Best93 的完整训练状态另起受控实验，不能声称改变调度必然改善。** 当前 loader 默认恢复 last，且校验 recipe/source；若未来另获授权，应把受保护 Best 作为新运行的显式母状态，保留时钟与随机状态，对另行冻结的改动做独立验证。本轮到此封存；比赛选择移交 [R32 联合评价](MMD_R32_astra_research.md)。
