# H600 权重与统计量验证，2026-12-12

天选工作目录为 `~/projects/mmd`，实验子目录为 `runs/research/ema1212`。已有任务和回执只读复用。源码基于 RF 2550d76，使用天选现有 frozen-inference-20261211 的 replay、flip_rules、frozen_export 和 R43 原生推理。ECDet 的 loader 和后处理取自 frozen_export.ecdet，仅将选择的 state 传入。未改动队列、训练器或公共推理源。

## 运行记录

- 生产 CPU 环境为 `runs/ops/r45-production-20261207/prodenv/bin/python`。初始 CPU 作业用 `score.py E120 ecdiag rf50 rfLow50`，低优先级、数值库单线程、三进程分图。C4 的两个原生入口同步读取同一新候选。RF 历史 Final100 使用已验收的固定池预测作对照，e50 保持权重4及已有翻转分配。ECDet 的 GT 覆盖为同类任意框达到阈值，允许一框覆盖多个 GT。Top10 TP 按置信度贪心一对一匹配。两者均为诊断。
- GPU 使用 `.r45-envs/ltdetr/bin/python`。以 `python3 -B runs/research/ema1212/task.py phase1 raw100 raw120 aligned ecS1 E120BN` 生成原有队列 spec，再用 `runs/ops/training-queue/q add runs/research/ema1212/phase1.json` 提交。每次导出紧接独立的 score 阶段，成功后才继续。后续任务的臂名见回执。不要对已经完成的队列重复提交。
- C4 统一主口径为 NMS70 后 submit，raw 是同一权重下不经过 NMS 的候选口径。raw100、raw120 两个臂则指优化器模型权重。ECDet 沿用官方 adapter 的 float32 batched NMS70 和 Top100。池使用原有 WBF 输入预处理，未预截单模 Top100。
- 配对区间采用 600 次场景重采样，种子 20261207。所有 AP 和增量分别以 % 和 pp 表示。区间为重复使用 H600 的描述统计。实验比较的是固定训练轨迹上的状态，无法模拟真实 Train2000 或区分新增训练与退火的独立贡献。
- 系数来自 Kiro b9f6e61 的 ema_weights.py 和 c4_actual_ema.py。按 8786、10546 次实际更新及逐轮计数求解 C4。ECDet 使用 28000、35000 次更新。两份 checkpoint 依次读取，只保留所需张量。FP64 组合后转回原 dtype，整数及空间常量保留后端点。第一次 aligned 因把 anchors 的有限项漂移当作异常退出，原失败 attempt 已保留。修正后从该阶段继续。
- BN-A 仅更新有 running stats 的 PyTorch BatchNorm。使用 Train1400，无增强，RGB 1024 验证预处理，无 deploy 融合，FrozenBN 和其余模块保持 eval。统计量为各批次均值及方差的累计平均。
- 两个线上包只按 freeze.json 执行，不混合替换。复用旧 P13 所有基础流、质量头和生产流程，使用历史 zip 的 1000 个文本逐字节复现作为对照。线上成绩来自队长记录，未独立获取平台凭证。提交由队长完成。

追加 spec 使用 `bnPair raw120BN` 和 `interval segment`，两个独立生产导出与打包使用 `packages prodEC150 prodC4120`。固定池补充 CPU 命令参数分别为 `score.py aligned ec150` 和 `score.py E120BN`。补充运行使用单进程。compact.py 在天选收集紧凑回执，输出保存在 receipts.json。过程中的原版队列 spec、失败 attempt 和原始预测仍在天选，不入库。
