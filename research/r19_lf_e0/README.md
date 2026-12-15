# R19 LF-E0 · 2026-12-15

**正式阶段已按补充授权完成，结案 close-G0-single-family。** [正式报告](RESULT.md) · [结构化回执](evidence/results/report.json)。以下是 c46b517 时的历史准入记录；缺失的 A/B 缓存已补齐，不要重复执行。

## 前期独立审查与准入（历史）

**BLOCKED（正式臂），建议本届暂缓补导。** 方案和代码已准备。按补充 CPU 授权只完成真实 H600 折模型代表性检查，未见真实 A/B 检测行缓存，未拟合真实判别器、未重放固定池、未运行 GPU。**代表性不过与 L5 机制失败是两回事**：后者尚未测量。即便补导测得 G0/G1 正向，本轮也已失去满足代表性条件并申请 LF-E1 的机会。若目的只是判断未见监督能否在单族跨模型应用时筛出误检，则另批一次 A+B 导出即可验证，不需重训。

## 实测与边界

先冻结 [protocol.md](protocol.md)（0dfd57434093442d4295b18011a3b86b787de92e，SHA256 7aed947c…），实现 2629d0a2932b7aeed219a2c5c7bd449ad2639608。主仓 f628945、C-3R 434089a、R18 E0 f3f4298 及其 TX 固定实现 e0.py/ed250d31…；Kiro 来源为 [72cbe0c](https://github.com/LouisLu010/multimodal-object-detection/blob/72cbe0c1d2d6a35752dec13d7fca1f8260bef270/research/kiro/reports/20261214-round19-learnable-fusion.md)。原授权只允许准备；补充授权允许以已有合法缓存开展 CPU 阶段，不涉及补导 GPU、训练检测器、Test1000、生产或 E1/E2。

| H600 同口径，单位 % | NMS70 行 | mAP | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| F_A（A700，50 轮 EMA） | 146,953 | 51.263035 | 77.442894 | 51.848442 | 23.744962 | 8.435985 |
| ECDet-X（Train1400，50 轮 EMA，沿用 E0 同路径回执） | 155,373 | 56.661079 | 82.835175 | 58.981114 | 26.261128 | 10.932973 |

- 两份 raw 按相同顺序应用 0.001 分数下限与 E0 同类 NumPy NMS70。**匹配和十分位**用未截断行；评分用原统一 Top100。EC 历史数来自 E0 P2E2 的 REF.single_pct，不是整池成绩。未重算任何 R18 干预。
- Δ_fold **−5.398044 pp**（门 −4），未过。共同匹配 3,743/4,028 GT，左/上/右/下归一残差相关 .78632/.82764/.76924/.75675，平均 **.784991**（门 .70）通过。分数从低到高等频十档的同类最佳 IoU 均值最大绝对差 .004273。仅联合命中群体的边误差有一致性；此选择不覆盖大部分负样本，分位均值相近也不能证明误检排序可迁移。不能说 F_A 自己的强池有收益，协议没有回放这样的池。
- [结构化实测](representative.json)（SHA256 82da711612151ea050eeb9725429dc313ddc912984202ba3688e68fbfc3c2e48）含十阈值、十分位、输入 SHA 与内部时钟；[进程回执](representative.time) TX CPU 单线程 nice 19、idle I/O，4.34+0.22 CPU 秒、墙钟 6.28 秒、峰值 422,748 KiB、退出 0，GPU 0。通过 SSH 标准输入把代码写入临时目录，直接调用 h600_only()，结果留在本分支。后续使用同一回执，不再重跑代表性。

## 资产与科学判断

- TX 根目录 ~/projects/mmd。runs/research/c3r-20261214a/ 的 A.json、B.json 是 COCO 标注（700/700 图，318/290 互斥场景，5093/5296 GT），split.json 固定哈希 d17a87e5…；fa/final.pth EMA 4d6a2478…，17,500 步。fa/final_export/final_ema_h600_raw_top300.json 可用（179,996 行，2e76ec8d…）；原生 nms70_top100.json 及 quality/H.pkl 不代替 E0 输入。整套 H600 的 229/226 图与 A/B 共享场景，145 图来自新场景；应分别解读。
- **缺 A/B raw**：C-3R quality.py:82–118, 214–224 的 B.npz 只有 S[70000,25]、V[70000,256]、y[70000,10]。S 存类别、log 尺寸、图宽、分数和原生摘要，缺中心坐标；B 的原始行只在进程中，A 的训练视图也不是验证态导出。既无全行 NMS、对应图内同类 IoU/异类冲突，也不能把 Top100 上估的 π_B 套到完整行。故 NATIVE 也不能独立运行。摘要上的另一个分类器无法补足该缺口，不新增旁支。C-3R close-G1，按条件禁用 L5-q；不能用 H600 质量头或 B 训练内预测充数。
- 两份 H600 raw 的另一份在 runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/。复用 runs/research/round18-e0-20261214b/ 下 e0.py、P2E2/P13E2.json、protocol.md，旧 REF 来自 runs/ops/ecdet-closeout-fusion-20261210/results/；历史头、R31 折、R4 新/旧、真值身份见 [E0 清单](../../docs/evidence/round18-e0-20261214/inputs.json)。若授权，固定池阶段调用 TX 既有 E0.setup、C.predict、pool_scores，不调用 E0.run，不重做 Oracle。历史初始化清单单独写 results/legacy-inputs/，其中 oracle、training 等为旧清单字段，不是 LF-E0 状态。
- R18 O5 只靠 GT 把高分区未匹配者降到 0.1 倍，实际作用对象、强度和目标都不同于几何干预；+0.400144/+0.353607 pp 是诊断参照，不是可兑现收益，也不能声称分数通道固有优势。干预在 WBF 前，降分还能移动坐标。AP50 匹配是误检监督，不等于严格 IoU 的质量标签。
- NATIVE 同掩码同 K 同倍率，只控制单调分数排序；新增单原分 HGB 的**行级**对照以排除非单调校准，保留实际降分总量、原 TP 损失等记录，不增加回放臂。INS 既换域又换见过/未见过状态，差异不具单因素可识别性；保留原门读数，但修订门不以胜 INS 为必要条件。失败只对当前特征和单族干预有约束。H600 历史 OOF 评分头固定，不将历史上反复审查的 H600 宣称为全新泛化证据。

## 可复算入口（以下不是已执行记录）

只读 H600 入口已完成，无需重复。未来若负责人另批补导，先在 Mac 从本分支将脚本、预注册及回执复制到全新目录：

```bash
D=runs/research/r19-lf-e0-20261215a
ssh tx "cd ~/projects/mmd && mkdir '$D'" &&
scp research/r19_lf_e0/{export_ab.py,lf_e0.py,test_synthetic.py,protocol.md,representative.json} "tx:projects/mmd/$D/"
```

TX 项目根目录，单独执行各自已获授权的阶段，不自动串行：

```bash
cd ~/projects/mmd
D=runs/research/r19-lf-e0-20261215a
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
CPU=runs/ops/r45-production-20261207/prodenv/bin/python
"$CPU" -B "$D/test_synthetic.py" -v
# 只供复算已有代表性：CUDA_VISIBLE_DEVICES='' "$CPU" -B "$D/lf_e0.py" h600-representation
```

**GPU 未授权，不可直接执行**。原生导出入口（仅 A/B 原图各一次；复用 C-3R 共享非阻塞锁、Reader(False) 权重与时钟核验、val loader，不读 H600 图）：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /usr/bin/time -v -o "$D/export.time" timeout 300s .r45-envs/ltdetr/bin/python -Bu "$D/export_ab.py" approved-fa-ab-export
```

**仅有完整 A+B 导出后**才具备真实 CPU 入口，缺失时拒绝拟合；不需要重新推理两个 H600：

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -v -o "$D/cpu.time" timeout 1800s ionice -c3 nice -n 19 "$CPU" -Bu "$D/lf_e0.py" approved-lf-e0
```

- 资源估算：既有 F_A H600 600 图 33.90 秒，1400 图同速约 79 秒，不含冷启动、Reader 额外处理和写盘；预计 2–4 分钟，上限 5 分钟。不训练。CPU 按 E0 旧回执（两进程 794.76 CPU 秒、4 GiB）估，行阶段约 1–3 分钟，过 G0 才做 2 池×4 臂，合计预计 8–18 分钟、3–5 GiB，限 30 分钟；非实测。缺失导出不自动调度。
- 输出：inputs/{A,B}.json 与 receipt.json；results/training-inputs.json；rows.json 包含双域 AUC、配对区间、误杀与 G0；过门才有 P2E2/P13E2.json；report.json 合并门、耗时和裁决。原始行留 TX，不入 Git。
- 验证：真实 H600 代表性已测；[合成单测 5/5](synthetic.time) 检查匹配与特征、同剂量、场景加权 AUC、HGB/置换、停止门。未实测 GPU 补导、真实 HGB、降分回放和 G0/G1，不宣称全链路已通。
