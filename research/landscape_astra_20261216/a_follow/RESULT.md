# A 短训 T→条件 P：工程停止，未取得科学读数

**2026-12-16 18:58 北京时间。** 按 [原 A0 送审](../a0/RESULT.md) 和 [执行冻结 b70ee26](EXECUTION.md) 单次运行；没有重试。**A0 的资格结论仍成立；这次不能判断改变名义正类监督是否有益。**

- 原 FIFO 在 18:58:11 交给天选 systemd。已核对 F₀ EMA、历史普通 C 缓存、B700 及场景指纹（[admit 日志](evidence/admit-transcript.txt)、[输入回执](evidence/inputs.json)）。只开真实 T，第一训练批前向后，在 loss 作用域证书 `self.used == set(self.act)` 触发保护（[训练日志](evidence/train-T-transcript.txt)）；在 `backward()` 之前退出，**0 次 AdamW、0 次 EMA**，没有权重端点、B700 前向、候选、评分或 P。未读 H600、Test1000；没有迁移、生产、main 或夜间 hold 修改。
- **原因已通过只读源码核对：** 守护版 `engine/edgecrafter/criterion.py`（SHA-256 `561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26`）的 `ECCriterion.forward` 进入时，用 `_mmd_criterion_outputs_fp32(outputs)` 递归生成新的容器，再原生匹配与计算损失。我在转写前按 Python 容器地址登记普通层。在转写后的 MAL 回调里该身份已失效，保护拒绝继续，因而没有按方案执行反传。这个错误来自新接入，不是数据或母体不一致，也不是效果为零。
- 如另行批准，最小修复应在**原 FP32 转写之后**、原匹配之前登记对应的主层、aux、pre、类感知 enc；继续显式拒绝 DN、类无关 enc 和其他损失，并用已存在的第一次正元素证据确认。不得绕过护栏或移除 FP32 转写。这里只说明修复点，未实现、未试跑、未重排。

| 实际占用 | 这次 T 服务 | 计入 A0 两次后 |
|---|---:|---:|
| GPU 持锁 | 7.029 秒 | 7.029 秒 |
| CPU 核秒（systemd） | 8.451 秒 | 8.624 秒 |
| 服务墙钟（systemd） | 8.466 秒 | 8.676 秒 |
| 主存峰值 | 2.44 GiB | 2.44 GiB |
| 交换 | 0 | 0 |

本次新盘 **233,472 B**；CUDA reserved 峰值未到正常采样点，不作实测值声明。预算守护记录状态 `ENGINEERING_STOP`、进程退出 1，外层记录无存活 A 子服务；没有因为失败自动占用夜间卡。[完成回执](evidence/complete.json) SHA-256 `c70804c9acb1d1bd472f0bb891420ee4e98e340a0210ed5ad2dbc48076874eea`；[systemd 回执](evidence/service.json)、[FIFO 回执](evidence/fifo/A_T_then_conditional_P.result.json)保留原状。无可报告的 AP、区间、场景折或背景 FP 结果。
