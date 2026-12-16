# R29-O 资产说明

本目录只放协议、实现、核收所需紧凑证据与解释。原始大表在天选，权限 0700/0600。TX 路径以 `~/projects/mmd/runs/research/` 为根；不拷贝模型、不改原资产。以下名称的字母后缀是**执行尝试**，不是科研变体。精确执行目录与 SHA 见结果回执。

* `r19-lf-e0-20261215a/inputs/B.json`、`r20-lgf-20261215a/{R,D}/B.json.gz`：冻结折模型原生候选；R21/R22 复用同一 B700 标注、场景和 R20 W0 追踪。
* `r24-a-20261215/{parents,requests}.npz`：主框、请求隐状态；`r25-b-mh-20261215/{fdr,fdr_actions}.npz`：同一 F_A 的原生 FP32 结果和受审计的关联表。具体检查见 `admission.json`。R28 继承的 R27 `features` 核验场景内图像、类别、框、query 及 FP32 校验和；本轮额外取已核验的原生 hidden、类别 logits。
* `r25-a-b1-20261215/B1_oof.npz`：折外 split-h，只作动作优先值对照。`r28-k-local-response-20261216/{local_table,oof,actions,matches}.npz`：冻结动作、未执行行的潜在建议、局部前缀响应和正式匹配，见 `identity.json`。
* `bounds.npz`：`virtual_tp[4,70000,10]` 为不一定可实现的上界序列，顺序在 `arms`；`action_changes[V,8,10]` 为 W0 固定前缀后的本行逐动作逐阈值变化，`pivotal_available[V,10]` 与 `pivotal_total[V]` 分别为剔除前缀消费后、剔除前的关键 GT×阈值数。V 使用 `row` 反索引 W0。
* `opportunity.npz`：`row` 原 W0 平铺行号；`native_id` 是 FP32 原生查询平铺号；`pi,add,t,s,gk` 为原菜单位置（0–3 横轴、4–7 纵轴，轴内 T+、T−、S+、S−）；`c` 是原共同触发；`proposal` 归一化 xyxy；`hit` 为旧匹配，`z,O,S,zpi` 为归因与训练目标，**不作为部署输入**。
* 条件 B 才有：`oof.npz` 三组 p、q 及 DIRECT 折外输出，`decisions.npz` 五折×八动作配额和全部执行掩码；对任一臂直接按 `row[mask]` 将原 W0 换至 `proposal[mask]` 即得冻结几何表；`matches.npz` 正式 GT×十阈值映射（−1 表示未命中），`AP.npz` 每臂全量、600 抽样、5 折正式 AP 矩阵和全量 101 点包络；`fit.json` 固定超参数、训练行数和进程时间。
* 大表 SHA 与字节数见 `assets.txt`，代码和继承缓存身份见 `SOURCE`、`source.sha256`、`identity.json`、`admission.json`。`start.txt`、`core.txt`、`coexistence.log`、`receipt.txt`、`service.txt` 分别保留启动隔离、同核空闲率、并行进度、退出资源和 systemd 最终计数。计费以停止后的 cgroup 为准，不把训练服务的 CPU 消耗混入。
