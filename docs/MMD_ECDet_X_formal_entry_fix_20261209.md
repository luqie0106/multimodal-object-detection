# ECDet-X 正式入口紧急修复与放行包（2026-12-09）

范围：只处理阿点审查的 P0/P1。官方权重加载、六组 optimizer、BF16+FP32 Loss、短段恢复、final06 导出准入均沿用，没有重跑。**没有启动任何 GPU 任务，没有读取 Test1000，没有启动正式长训。**

实现提交在研究分支 `research/heterogeneous-kd-20261209` @ `c34efe2`（[源码目录](https://github.com/luqie0106/multimodal-object-detection/tree/c34efe2/research/ecdet_x)）。天选部署目录：`/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/formal-scripts-07/`，全部文件 SHA 与本地逐一核对一致（[deployed_SHA256SUMS](evidence/ecdet_x_20261209/formal_entry_fix_20261209/deployed_SHA256SUMS)）。旧的 `agent-scripts-02/train_formal.py` 未改动。

## 阿点问题处理状态

| 项 | 状态 | 实现 / 证据 |
| --- | --- | --- |
| P0-1 入口与部署一致 | 已修复，CPU/身份核验通过，GPU 未验证 | `--amp-dtype` 只剩 `bfloat16`（`train_formal.py:134`），GradScaler 强制禁用，入口 `torch.set_autocast_dtype("cuda", bfloat16)`。BF16 是否真正生效由 guard 在每次前向检查 `pred_logits` 为 bf16、criterion 损失为 fp32（`formal_loop.py:88,99`），不符即失败。启动器 `tx_formal_launch.sh` 在起任何进程前核对：脚本 SHA、六个 config/include SHA、官方权重 SHA+字节数、BF16 准入回执及其 config/权重身份。`verify` 模式已在天选执行：`identity ok`，未启动任务。 |
| P0-2 数值保护 | 已修复，CPU 通过 | `TrainingGuard`（`formal_loop.py:47-137`）以 forward hook、criterion hook、`optimizer.register_step_pre_hook` 的形式挂在原生 `train_one_epoch` 上，复用准入的 `require_finite_predictions` 与 `gradient_evidence`。pre-step hook 在 AdamW 写入前执行，异常向外抛出，原生循环没有 try/except 吞掉它；EMA 与 scheduler 在 step 之后，因此不会推进。合法 `±Inf` anchor 在 buffer 而非 `pred_*` 输出，测试证实不会被误判。 |
| P0-3 连续 Final | 已修复，CPU 通过 | `formal_fit`（`formal_loop.py:139`）不调用 `ECSolver.fit`，没有 `best.pth` 回载。每轮 H600 评估后原子保存 `last.pth`，含第 48、49 轮；`best.pth` 仅作诊断。上游 `stats(cfg)`（消耗 RNG）和恢复前额外评估均不执行。配方在回执中标注为 MMD 固定 Final，不是官方复现。 |
| P1 700 batch / LR | 部分完成 | 每轮断言 Train1400/batch2/700 步/50 epoch，并按轮核对 batch 尝试数与 optimizer 调用数均为 700。三档 LR、六组不变。原生调度器实测前几次 optimizer 调用的 LR：见下方 P2-1。 |
| P1 完整 H600 导出评分 | 已实现，**GPU 未验证** | `export_final_h600.py`：训练结束后在同一持锁进程内导出 Final EMA，校验 600 图 id/文件名与标注唯一对应、`orig_size==[w,h]`，保存 raw Top300，再按冻结协议（类别感知 NMS 0.7 → Top100）经统一评分器评分，并附 raw 视图作诊断。 |
| P1 坐标端到端 | 通过 | 两张不同横纵比（640×360、360×640）合成图，已知类别与框，经真实 `PostProcessor` → `ecdet_adapter.native_to_rows` → NMS/Top100 → `e05_competition_eval.score_competition`。正确顺序下有 GT 的 4 个类别 AP50-95 均为 0.990；宽高错序负控全为 0.0。该测试不依赖原生与参考共享同一份 `orig_size`。 |

## CPU 验证回执

[cpu_tests_receipt.json](evidence/ecdet_x_20261209/formal_entry_fix_20261209/cpu_tests_receipt.json)（天选 CPU，`gpu_used: false`），7 项全过：

1. 坏梯度/坏损失：NaN 梯度、NaN 损失均在 step 前被拒，参数、EMA 更新数、scheduler 步数、optimizer state、LR 均未变化；健康对照 3 步全部推进。
2. 预测与 dtype 保护：错误 autocast dtype 被拒，非有限预测被拒，Inf anchor buffer 不被误判。
3. epoch 45→49 真实链：使用真实 `train_one_epoch`、`ModelEMA`、`FlatCosineLRScheduler`、`BaseSolver.state_dict/load_state_dict`、`train_formal` 的 RNG 捕获/恢复、shuffle 的 `DataLoader`。第 48 轮起始权重等于第 47 轮结束权重（Best 在第 45 轮，未回载）；强增强标志为 True,True,True,False,False；每轮 `last.pth`；第 49 轮崩溃后从第 48 轮 `last.pth` 恢复，模型、EMA、EMA 更新数、AdamW 动量与打乱顺序均与不中断运行一致。
4. 有界准入停止：经同一 `formal_fit` 链停在第 5 个 batch，不跑 H600、不写 `last.pth`。
5. 700 步断言：1398 图 loader 被拒。
6. 调度器前几步 LR。
7. 坐标端到端（上表）。

诚实说明：第 3 项中 `evaluate` 被脚本化注入（上游代码，未改），模型是 4 维小网络，不是 ECDet-X。链路的真实性在于训练循环、调度、EMA、状态保存/恢复和 guard 都是生产代码。attempt07 有 2 项失败（测试期望写错：最佳 epoch 设置与 12 类平均的上限），已按原因修正测试后重跑，失败回执保留为 `cpu_tests_receipt_attempt07_failed.json`。

## 剩余问题

**P0（放行前必须由 GPU 准入关闭）**
- 正式入口在 GPU 上从未真实运行：官方权重加载、BF16 实际生效、真实 dataloader、guard hook 挂在真实 ECDet 前向上。风险点：guard 要求 criterion 损失为 FP32，若真实 criterion 返回其他 dtype 会 fail-closed，需要准入暴露。
- 恢复入口在 GPU 上未验证（CPU 已验证状态与 RNG 语义）。

**P1**
- 训练结束后的 Final EMA 完整 H600 导出（600 图）只有 8 图子集模式的代码路径，从未在 GPU 上跑过；准入命令包含 8 图导出以覆盖。
- 导出之后的归档（tar+SHA）没有在正式入口中实现；训练后需单独对 `final.pth`、`final_export/` 做 SHA 清单。
- 正式入口不使用共享 GPU 预算账本（`gpu_budget.py`），只持有共享 GPU 锁；准入阶段以 systemd `RuntimeMaxSec=300` 做硬墙钟上限。

**P2**
- P2-1：原生调度器在**第一次** optimizer 调用时使用构造期基础 LR（2.5e-6 / 5e-5 / 5e-4，没有 warmup），第二次为 0，随后按平方预热。该行为来自上游调度顺序，已在此前准入中出现，不改。35,000 个计划 batch 不等于 35,000 次非零 LR 更新，具体数需实跑回执统计（guard 记录 `zero_lr_optimizer_calls`）。
- P2-2：bounded 准入是在第 12 个 batch 处的中途状态，恢复入口检查的是“能否从该 checkpoint 载入并继续”，不是 epoch 边界恢复；epoch 边界语义只有 CPU 证据。
- P2-3：50 epoch 预算仍是外推。守卫每轮写 `budget_estimate.json`（前两轮后重估，含评估与保存时间）。
- P2-4：官方预训练权重赛规资格仍待用户/赛方确认，不得宣称已获许可。

## 最小 GPU 准入（需要用户批准，当前未获授权）

上限：单次 `RuntimeMaxSec=300` 墙钟；12 个 batch（按 0.42 s/步约 5 s）+ 8 图导出 + 模型加载，预计 GPU 占用约 1 分钟；失败不重试。第二步 3 个 batch 约 20 s。两步合计硬上限 600 s 墙钟。停止条件：任一步退出码非 0、出现非有限值、显存峰值 >7 GiB、主机 cgroup 峰值 >8 GiB，即判不通过并收口，不再追加。

```bash
ssh tx
cd /home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/formal-scripts-07
# 1. 真实入口 + 官方权重 + 真实 dataloader + 12 个 batch + 8 图 Final-EMA 导出评分
./tx_formal_launch.sh admission formal-entry-adm-01 12
# 2. 从该 checkpoint 经真实恢复入口再跑 3 个 batch
./tx_formal_launch.sh resume formal-entry-adm-01 admission_last.pth 3
```

日志与退出码：`<ROOT>/formal-entry-adm-01-job/{stdout,stderr}_{admission,resume}.log` 与 `exit_code_{admission,resume}.txt`；回执 `<ROOT>/formal-entry-adm-01/run_receipt.json`，内含首三次 optimizer 的 LR、`batch_attempts/optimizer_calls/zero_lr`、`seconds_per_batch`、CUDA 峰值、cgroup 内存峰值、EMA 更新数与 8 图评分（仅工程链路，不是模型指标）。

## 正式训练、恢复、评分命令与预算（未获授权，不要执行）

```bash
./tx_formal_launch.sh fresh  formal-final-20261209a      # 50e / 1024 / batch2，systemd 持有，SSH 断开继续
./tx_formal_launch.sh resume formal-final-20261209a      # 从 last.pth 恢复（epoch 边界）
```

- 评分：训练正常结束后同一进程自动执行 Final EMA 完整 H600 导出，输出 `final_export/final_ema_h600_{raw_top300,nms70_top100,score}.json`；之后需另行做 SHA 清单归档。
- 全程持有共享 GPU 锁，独立输出目录，MemoryMax 10G / MemorySwapMax 0，Nice 10。
- 预算：纯训练外推约 4.1 h（35,000 步×0.421 s，含 30–50% 余量为 5.3–6.1 h）；逐轮 H600 评估与保存假定 40–120 s/epoch，额外 0.6–1.7 h；建议预留约 8 h。**这是短段外推，不是整轮实测**；前两个 epoch 后读取 `budget_estimate.json` 重估，若超出预留可在 epoch 边界停止并用 `resume` 续跑。

最终放行仍需阿点复核与用户明确授权。
