# C-NEAR：同轨迹相邻端点等权平均，B700 一次开发否证

**授权**：负责人 `Sentinel_1b77749671f88191bd534541b175e9f9`。只准一次零训练开发实验，不是生产或复开 [G](../native_information_r2/G_PAIRED_RESULT.md)／R4-B。**后备 HOLD**：生产和夜间长训优先。当前提交只冻结代码，不入队、不解除任何 hold；根线程核实资源与真实任务顺序后方可用原 FIFO 接管。无真实空档时取消本次执行，不插队。禁止外部环境改动、H600、Test1000、训练、阈值或比例扫描、按结果选轮、线上提交，既有资产与 main 不变。

## 两端与唯一新模型

只用配对短训 **C**（普通 query 保持 detach）的同一次连续运行；两端都是冻结母体 F₀（SHA256 `4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748`）上、同一 A700、seed46、关闭强增强的两轮尾训。名字 epoch48/e49 是内部从零开始编号，绝非 F₀ 原 50 轮内的旧 checkpoint。全部成功更新计数 350→700，EMA decay .99、无 warmup。路径相对天选项目的 `runs/research/native-g-paired-20261216a/`：

| arm | immutable asset | SHA256 |
|---|---|---|
| C350 | `C/epoch48.pth` | `ba61a7d9c0e55c3d1e82ab4a68cb2d9df958b57a1075369d5b49a4d61812c438` |
| C700 | `C/final.pth` | `5e830a678e96aac68f3bb28a74cf5f1d5fe9dbabcc61c85a94759bb12a20bfc8` |
| F₀/C700 历史结算 | `C/score-internal.pkl` | `afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d` |

两份文件完整 SHA 已核实，ZIP 内 EMA 元数据均 775 键、696 FP32/78 int64/1 bool；仅 222 项 HybridEncoder 可训参数（12,592,896 元素），222 项存储 CRC 均变化，其余 553 项长度与 CRC 相同。正式 assemble 还须严格检查 A700、母权重、末端回执和训练设置，比较真实 dtype/shape/步数、首轮图序前缀，验证 553 项（BN、冻结 Backbone／Decoder、整数与派生 mask 等）**逐值一致**。不平均任何 buffer、整数、优化器或计数，不重估 BN。若任何冻结值不一致即工程停止。MID 仅以 FP32 对 `ema.module` 中那 222 项取等权中点，其余严格使用 C700；只保存 Encoder 子集及亲本哈希，不虚构完整续训 ckpt，也不覆写历史权重。原生模型装载严格检查键。

机制：原 C700 有效 EMA 给 C350 状态的存留约 (.99^{350}=.0297)；中点提高到约 .5148，改变时间权重，不增加观测、也不能单独识别「加宽盆地」机制。和跨轨迹含种子/尺寸混杂且无 BN 重算的 [R4-B STOP](../../docs/MMD_R4B_result_review_codex.md#L61-L74) 不同；不叫作复现 [SWA](https://proceedings.mlr.press/r16/izmailov18a.html)。不再试 F₀ 的 e40/e50（跨强增强阶段）或 RF e25/e50（跨度过大）；last 对 final 的同端重复不算两点。

## 原生导出与固定评价

只新增两条完整原生前向导出：C350 与 MID；F₀/C700 复用身份固定的 B700 端点。使用原 EdgeCrafter guarded-04 代码、配置、后处理与 B700 去标签元数据 SHA；同一 1024×1024 RGB、BF16 原生前向、FP32 读取原生框和 sigmoid query×class Top300、12 类、原图坐标与裁边。前八图以固定 C700 在同一前向路径严核与历史候选及格点身份完全一致；32 图按原生口径准入且记入两臂全量，不额外导出验证集。首 32 外推预留 20% 与序列化时间，有预算超限趋势即停。

B700 冻结原 C3R 分法，训练 A700 与 B700 图和场景分离。核验旧 B700 标签 SHA、场景表与 R0/D/F0 资产。评分沿原 [§4](../native_information_r2/PROTOCOL.md#4-统一评价、场景配对与退出) / [冻结结算源码](../native_information_r2/execute_paired/score.py)。锁定 E05 宏平均 12 类十档，沿原次序、同类稳定贪心与分母，旧 F₀ 单模/固定池 42.072802/43.301306%；C700 42.746858/43.308498%。单模 .001/NMS70/Top100；池 2/4/4 三族，原资源槽只换 ECDet，入池不预截 Top100，WBF .75 重新聚簇，按原分和稳定同分规则截 Top100。既有 C/F₀ 的精确重采样数组是固定对照，不重跑。

MID 逐一比较 F₀、C350、C700。每个场景重采样/折内重选三者当时 mAP12 最强者作为共同严格参照（其各项指标来自同一参照）；不把权重端点胜出当成 MID 通过。原五折，600 次场景配对 bootstrap seed 20261207，每次重算 AP，另报逐删场景、去贡献最多两类敏感性以及 AP50/75/90/95。对每个参照同时：
1. 单模 ΔmAP12 >0，Δ(AP90+AP95) ≥0。
2. 池 ΔmAP12 ≥+0.10 pp、双侧 95% 下界 >0、5 折至少 4 折正；相对逐重采样最强池的同组门也全过。
3. 池 ΔmAP10 >0、ΔAP50 ≥−0.10 pp、Δ(AP90+AP95) ≥0，统一至各图双方较短名单后池 ΔmAP12 仍正。
4. 三档 .75/.90/.95 正式单模净命中 >0；新流原生严格候选达标、参照/R0/D 均无同类达标，且新池正式兑现的新增 > 反向损伤，新增跨至少 5 个不同场景。记录现有策略重复、容量与未兑现，不把同簇身份归因为因果。

任何科学门失败为 STOP；通过仅准报告独立后续审查，不自动选出生产资产。B700 已多次使用，本结果只是开发证据，不得外推线上或认为覆盖训练方差。

## 执行边界、预算、归档

硬限 GPU 持锁 3 分钟、CPU 8 核分钟、服务墙钟 8 分钟、RAM 6 GiB、CUDA reserved 2 GiB、新增盘 0.8 GiB、无 swap。历史 C/G 双导出 97.76 GPU 秒、各两次单批读图延迟已包含；整段预估按 2 分 GPU、4–6 核分 CPU、4–6 墙分，不是实测。准备和评分单核单线程；导出沿原两个 DataLoader worker、两个线程且进程组最多两个物理核心；共享 GPU 锁只在两臂导出持有；cgroup 记录实际账单。单次工程异常留终态，不自动重试。保留资源日志、原生预测、正式匹配账本、配对数组、聚合报告；大文件不进 Git。

根线程在得到明确安全排期后的**唯一路径**：从本独立 commit 将 `research/c_near` 拷入天选新目录 `runs/research/c-near-20261216a/source/`，写入 `READY.json`：`approval` 如本节首段、`commit` 为真实固定提交、`hashes` 为目录内六个 Python 文件及本协议的 SHA256 映射。由 `cd ~/projects/mmd && /usr/bin/python3 -Bu runs/research/c-near-20261216a/source/fifo.py spec` 打印待登记 spec，再由根线程经原 FIFO `add`（不从 shell 直接运行 `run.py`）。wrapper 只认原队列真实 running 项，见已有 runnable 或活跃 MMD/持卡进程即不启动。**本冻结、静态验收不执行 spec add、systemd 或任何正式计算。**
