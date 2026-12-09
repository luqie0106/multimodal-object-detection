# P1 评估混杂修正：执行合同与增量研究

2026-12-09。原三小时自主执行窗口始于 13:47:52 JST，至 16:47:52 JST；新授权不重新计时。已先完整完成 Corners 配对、原 P1 归档、正式报告、main 推送与交接：`origin/main=b80b63d`。本研究依照随后新增授权开展。

## 修正问题与冻结范围

原 P1 两个混杂因素已被实际证据确认：ROI 采样相对 native patch 中心偏移 +8px/+8px；120 次固定拟合中 37 次未收敛。旧结果仍保留，不替换为“成功探针”，不据其启动 LoRA。

本次仅进行一个固定修正版本：

- 同一个 `plan.json` 字节副本、1400 图／608 场景／五折／donor／背景几何／三种 ROI 尺度／六个条件，原始计划逻辑 SHA 不变。
- 原 RGB、IR、Shuffle、Zero、ROI+global 同容量对照；不使用 H600／Test1000。
- 相同 COCO-pretrained DINOv3 trunk、BF16 forward、FP32 ROI 均值和 1024 输入。
- 修正 ROI 采样到 `input_coordinate / patch_stride - 0.5`，其他采样步骤不变。
- 正则强度 `alpha=1e-4`、训练折内 StandardScaler 和原加权 logistic/OvR 目标不变。将不稳定的 SGD 求解改为 L-BFGS，`C=1/(alpha*n_train)`，固定 `max_iter=2000`、`tol=1e-6`；另外核对原目标函数的最大绝对梯度 ≤2e-5。没有 alpha、solver 或迭代预算网格。
- 二分类沿用两类 balanced 权重；多类逐类 OvR 沿用 sklearn SGD 实际语义：正样本权重 `n/(12*n_positive)`，负样本权重 1。归一化 OvR sigmoid 用稳定对数域计算。这里保持原模型的条件和目标，不将它改成 multinomial softmax 后直接比较。
- 每折模型系数、缩放器、概率、目标值、梯度范数、迭代次数和 warnings 落盘。保留原全部场景 bootstrap、分层、门控与不收敛禁止阴性解释的规则。

旧缓存只有 ROI 池化向量，无法重建移位后的采样，因此必须重新提取一次；这次重提取有明确修正目标，不重复旧完成实验。新目录 `runs/research/align_next_p1_corrected_20261209/`，旧目录不改。

## 准入与预算

CPU 准入已通过：坐标线性图在 256/512 输入像素中心返回精确期望值；加权正则目标有限差分梯度误差 2.88e-8；合成分类实例 8 次 L-BFGS 迭代收敛，原目标最大梯度 1.02e-6；CUDA 未初始化。该准入只证明工程契约，不是实际 IR 成绩。

新授权预算与原 P1 的 617 秒分开记账：GPU 提取最多 900 秒；CPU 拟合阶段最多 7200 秒（只在完成折之间检查，单次优化最多 2000 迭代）；无自动训练 LoRA。全部分片和已完成折可校验复用。内存准入为 MemAvailable≥6GiB、RSS≤4GiB、PSI avg10≤1，systemd MemoryHigh4G／Max5G／SwapMax256M。GPU 与 CPU 拟合分为独立进程，拟合显式禁用 CUDA。

systemd unit：`mmd-query-ir-p1-corrected-20261209.service`。每阶段独立 stdout/stderr/exit code，链退出码保留在 `logs/chain.exit_code.txt`。断 SSH 或模型接口 429 不影响执行。

## 原任务最终结论

Corners 原生定位残差：IR 完整 mAP84.28539%，Off84.41861%，RGB84.34968%。只换框 IR84.28609%，RGB84.34375%；未建立总体或高 IoU 定位增量。IR 顶部 LoRA 的准入必须等待修正 P1，并且需要一个能区分条件信息、优化和容量的最小实验，不能仅凭负结果启动。

## 状态与后续

本文件为运行前冻结协议。实际结果以新目录中的 `complete.json`、`results.json`、`correction_protocol.json`、`admission.json` 和逐折缓存为准。执行后追加结果及下一步决策，不覆盖旧研究。

其他涨分方向正在先消费既有强池共同错误和家族互补性证据；不重复 R10 YOLO26s、R44 几何／重打分、Round8 融合等已完成实验。新的 GPU 任务须有未测的、低成本可证伪的问题与固定评价合同。
