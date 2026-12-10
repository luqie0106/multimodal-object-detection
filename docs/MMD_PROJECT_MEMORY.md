# MMD 项目长期记忆

[仓库科研与工程规范](../AGENTS.md) 是执行依据。此页保存跨会话可复用的历史教训和证据入口。实验最新状态、审批、预算和运行路径以各自交接文档及机器回执为准。

## R46 ECDet-X：资格审计与真实训练载入需分别留证

R46 的 11GB 实验完成了官方预训练权重的身份与结构审计。实际 50 轮训练使用的是随机初始化、RGB1024、固定 Train1400。35,000 批中发生 34,977 次有效 optimizer 更新，固定末轮 H600 mAP50–95 为 24.91%。它支持这套从零训练流程的工程可行性；预训练模型的实际能力问题当时仍未回答。

- [R46 固定提交与训练回执索引](https://github.com/luqie0106/multimodal-object-detection/blob/62481357a6e738641a34318c07622c1d9ad47e57/docs/route2_evidence/r46_11gb_plan/RESULTS.md)
- [后续 ECDet-X 严格 CPU 载入及 EMA 核验](evidence/ecdet_x_20261209/cpu_load_summary.json)。该回执限于 CPU 阶段。正式运行前仍要核对赛规及许可，并在拟用训练进程中验证实际路径、覆盖率、例外和 EMA 初值。

## ECDet criterion：检查清理前的原始 Loss

官方实现中 `pred_corners.sum() * 0` 在 FP16 下有潜在溢出路径，criterion 返回 Loss 前的 `nan_to_num` 可能清除异常信号。遵循实际运算精度和逐项 Loss 的检查结果。查出异常后固定同一真实 batch 复验。[ECDet-X 源码准备、原始 Loss guard 与各次尝试回执](evidence/ecdet_x_20261209/progress_latest.json)

## 原生蒸馏恢复：定位首个差异并保留原结论

独立恢复诊断核对了模型、EMA、AdamW、RNG、输入、前向和 Loss，首次差异出现在反向，且记录了参数及 optimizer 状态的绝对与相对误差。原回执保留。按现行 AGENTS.md 第 6 节，逐比特轨迹不是准入条件：恢复只需证明所需状态精确还原，GPU 反向的无害非确定性另行说明即可。该 KD 路线已结案，普通续训与 KD 续训均无正向收益。[恢复决策与原始回执索引](evidence/heterogeneous_kd_20261209/native_admission/recovery_decision.md)

## 交接时查询的证据

- 先以当前 `main` 及任务相关工作分支上的报告、实验台账、失败回执和交接文件为准。定位同一实验 ID 下的代码提交、有效配置和实际权重身份。
- [R45 生产配方与评测记录](MMD_R45_production_delivery.md)是已归档的例子。开展新一轮比较前，从最新记录确认本轮适用的冻结基线。
- 接手待训练方案时，以 `origin/main` 最新 AGENTS.md 为准，确认三件事：用户授权的范围（[第 4 节](../AGENTS.md#4-authorization-and-experiment-scope)）；实际入口跑通的最小端到端结果（[第 5 节](../AGENTS.md#5-end-to-end-execution-before-local-completeness)）；初始化与精度（第 6 节）。独立审查只在实质科研改动、高风险实现或昂贵训练时按需进行（第 11 节），不是每次准入的固定条件。
