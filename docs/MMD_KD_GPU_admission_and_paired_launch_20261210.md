# 异构 KD GPU 准入及三轮配对启动回执（2026-12-10）

**CPU 覆盖门与有界 GPU 准入通过；已按用户追加授权启动正式三轮配对链。科学收益尚未得出。**

研究分支 `research/heterogeneous-kd-20261209`，基准 `f7e1726`。P0 修复 `c80d3e6`；原生 GT 审计对齐 `e01dfd6`；完整评分后 RGB 完成回执修复 `ca0979d`。未推送远端 Git、未修改主工作树、未重算教师缓存、未重跑已通过 EMA BN 或其他历史准入。

## CPU 实测

- 6 项最小回归通过：缓存原始写入不变、退化中间行的响应及 ID 同步筛选、配对公共身份、固定池 writer→reader、候选错绑拒绝、冻结评分正负控。
- 实际现有母体 H600 600 图候选经同一转换函数及冻结评分器：mAP50–95 `0.5597214633203847`；单框正控 `100/101`，错坐标/错类别均为 0。此处是既有母体结果，不是新续训效果。
- 原始 GT 有 312 条像素舍入导致越界；旧审计未使用原生 COCO 的 FP32 像素 xywh→xyxy→裁剪语义，首次覆盖审计退出 1。只对齐审计，不改训练或标注文件。直接执行固定归档内的实际原生转换类，对全部 1,400 图的框和标签逐项比较，全部精确一致，**10,389 个 GT、零丢弃**。测试只隔离无关注册/掩码导入，使用真实原生类与图像尺寸元数据，无图像解码或模型前向。
- 随后完整缓存 CPU 审计退出 0，用时 4.305 秒，无 CUDA 初始化；覆盖门仍为 **10% / 80%**。

| 项目 | 实测 | 判定 |
|---|---:|---|
| GT 分母 | 10,389 | 保持全部 GT |
| 双家族几何共识 | 9,037 / 10,389 = **86.9862%** | ≥10%，通过 |
| 共识中完整 12 类响应 | 9,037 / 9,037 = **100%** | ≥80%，通过 |

实际 FP32 读取掩码排除 C4 179 行、ECDet 39 行；原始缓存及原始 query ID 保留。ECDet 的 39 与交接扫描的 38 存在 1 行计数差异，未扩大追查；本次回执以训练与审计共用的实际读取函数为准。GT 分母不受影响。

原始失败目录 `p0-cpu-c80d3e6` 和历史失败回执保留；后续 `p0-cpu-e01dfd6` 只执行新增原生 GT 对照及覆盖审计，复用已通过回归和评分。

## 有界 GPU 实测

实际部署 `/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/deploy-p0-e01dfd6`；Python `/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python`。同一正式入口 `research.heterogeneous_kd.train`、真实 Final60 EMA、真实 Train1400 数据及已有 C4/ECDet 缓存，无模拟模型。

systemd `mmd-kd-p0-gpu-e01dfd6`：退出 0；新建阶段按设计轮边界返回 75、恢复阶段 0、导出阶段 0。两轮各限定 4 更新，共 **8 次成功 optimizer/EMA 更新**，另 1 次非有限梯度拒绝负控。检查如下全部通过：

- 运行时 BF16 autocast 与 BF16 logits；全部损失 FP32，无 GradScaler。
- 有限梯度；注入非有限梯度在 optimizer/EMA 前拒绝，模型/optimizer/EMA 及成功更新游标不变。
- 参数与 EMA 实际变化；存在非零 KD 参数梯度。
- 轮边界恢复 model、EMA、optimizer、scheduler/update cursor 及 Python/NumPy/Torch CPU/CUDA RNG；加载后、下次前向前状态精确一致，恢复从第 4 次更新继续至第 8 次。
- 最终 EMA 实际导出 4 张 H600 图；候选 SHA 与 checkpoint SHA 已绑定。4 图不做性能评分；完整评分接线由已有 600 图候选的 CPU 实测验证。
- **训练段 allocated 峰值 2,949.782 MiB；reserved 峰值 3,204 MiB**。

资源停线：实际训练更新前/后 reserved 峰值 >6.5 GiB、MemAvailable <6 GiB 或内存 PSI avg10 >1 即停止；systemd MemoryMax=6GiB、SwapMax=0、RuntimeMax=480 秒，训练段进程另有硬超时，GPU 工作全程持共享锁。

本次判定采用用户请求的“有界正式入口 GPU 准入”范围。[独立判定回执](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/admission_decision.json)为 passed；训练器原始 `admission_passed=false` / `full_execution_path_admitted=false` 保留，因该范围没有执行完整 700 更新 epoch，更未证明科学收益或生产集成。不改写历史失败。

## 正式配对已经启动

用户在 CPU 链结束后追加授权：GPU 准入通过即启动三轮普通/KD配对，无需再次批准。

- 单元：`mmd-kd-paired-ca0979d.service`，systemd 持有、SSH 断开不终止。
- 实际部署：`/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/deploy-formal-ca0979d`。
- 输出：`/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/paired-3ep-ca0979d-20261210a`。
- 冻结顺序：普通 3 epoch/2100 更新 → 同入口完整 H600 导出及评分 → 两套完整固定池评价 → KD 3 epoch/2100 更新 → 完整 H600 → 两池评价。
- 母体、seed、数据顺序、增强、优化器、warmup、BF16/FP32、EMA、Final 策略、10%/80%覆盖门及首个正式 KD epoch 停止门保持冻结合同。任一实质性失败即停止，不自动重试/续训/换教师。每阶段独立 stdout、stderr、退出码、起止时间，最终总退出码落盘。
- 主机 MemoryMax=6GiB、SwapMax=0；每臂训练 wall 上限 3600 秒、GPU 计时上限 3000 秒，包含完整导出评分的阶段硬超时 3900 秒；各固定池阶段硬超时 900 秒；整个 systemd 硬超时 9900 秒。

GPU 准入部署与正式部署仅相差完整评分后保留 `complete.arm=rgb` 的两行回执修复，防止普通臂完成 H600 后再次被 KD 配对门拒收。训练 step、初始化、optimizer、EMA、恢复、缓存和响应代码完全相同；[实际部署差异](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/formal-entrypoint-delta.patch)。未因这项评分后回执修复重复 GPU 准入。

稳定短段训练 step 约 0.32 秒，2100 更新约 11 分钟/臂，属于小段实测外推，不是整轮实测；含数据处理、保存、两臂完整 H600 及两套固定池，初估 **45–60 分钟**，首个完整 epoch 后重估。

[实际启动状态](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/launch.json) · [已运行启动脚本（完整命令）](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/paired_launcher.sh) · [覆盖回执](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/coverage.json) · [原生 GT 对照](evidence/heterogeneous_kd_20261210/p0_gpu_ca0979d/native_gt.json)

只读监控：
```bash
ssh tx 'systemctl --user show mmd-kd-paired-ca0979d -p ActiveState -p SubState -p Result -p ExecMainStatus'
ssh tx 'B=/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/paired-3ep-ca0979d-20261210a; cat "$B/stage.txt"; cat "$B/exit_code.txt" 2>/dev/null; tail -3 "$B/ordinary-train-h600.stdout.log"; tail -3 "$B/kd-train-h600.stdout.log" 2>/dev/null'
```

不要重复运行启动脚本；输出目录唯一性检查会拒绝覆盖。已有任务应查实际状态、退出码和产物。
