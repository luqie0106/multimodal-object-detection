# MMD Train2000 Full 生产｜2026-12-13

## 三份训练资产准入

核对天选实际训练记录、完成回执、权重文件和配置。三项训练均以退出码 0 结束；权重固定为各自终点 EMA，不择轮、不重训。

| 亲本 | 训练产物 | 已完成轮次 | 成功 optimizer / EMA | AMP 跳步 |
| --- | --- | ---: | ---: | ---: |
| ECDet-X Full50 | `ecdet-x-full50-20261212a/final.pth:ema.module` | 50 | 50,000 / 50,000 | BF16，无 GradScaler；其中一次 optimizer 调用的 LR 为 0 |
| RF-DETR Medium Full50 | `rf-medium-full50-20261212a/last.ckpt` EMA callback | 50 | 6,241 / 6,241 | 9 |
| C4 Full120 | `c4-rgb1024-full120-20261212a/epoch120.pth:ema.module` | 120 | 14,986 / 14,986 | 14 |

训练目录均位于天选 `runs/production/train2000-20261212/`。RF 使用原 Encoder LR 1.5e-4 与 100 轮调度，在第 50 轮固定终止，不是低 Encoder LR 臂；C4 Full120 是 Train2000 正式配方，不是此前 Train1400 Final100→120 续训结果。C4 完成回执为北京时间 12 月 13 日 11:50。见[紧凑回执与配置](evidence/full-production-20261213/)。

## 生产与科研边界

- 基准保留线上 60.5% 的 P13+ECDet2（历史结果包 SHA 前缀 `711f6ba5`）以及 P2+ECDet2 冻结产物。新增配方单独冻结，不覆盖现有资产。
- 本地离线推理；Test1000 不用于训练、人工标注、人工修改预测或科研验证。参加过 Train2000 训练的 H600 只能作训练内诊断，不能作为三个亲本的独立验证集。榜单分数用于合规的全局生产选择时，只报告比赛优化结果。
- 主仓 [AGENTS.md@a2b4002](https://github.com/luqie0106/multimodal-object-detection/blob/a2b4002eb01098df92281196164a079f644ec0f5/AGENTS.md) 与 [竞赛说明整理](COMPETITION_REQUIREMENTS.md)。此提交仅归档训练准入，不表示新推理、融合提交、SAM 或 BN 已完成。

## BN S0：CPU 准备

复用原研究实现 `11d25a4`，在天选原生环境通过 5 项 CPU 测试。严格载入 Train1400 e50 EMA（35,000 次更新），核对 76 层 BN、训练与 H600 的零重叠，四种实际输入链路各读一个有限的物理 b2 样本。[CPU 回执](evidence/full-production-20261213/bn-s0-cpu-smoke.json)。没有执行真实检测器前向、GPU 探针、S1 或 Projector 训练；不作科研正负结论。

## Test1000 推理交付

三份终点 EMA 在同一身份清单的 1,000 图上串行离线导出，独占项目现有 GPU 锁。保留原模型候选（每图至多 300、未做 NMS），融合无需重复前向。三个权重、有效配置和缓存均有独立哈希，实际执行均退出 0；未读取测试标注。配置哈希已与本次归档逐项核对。

| 缓存 | 候选数 | 推理程序用时 | 峰值 CUDA allocated |
| --- | ---: | ---: | ---: |
| ECDetFull | 299,944 | 107.3 s | 437 MiB |
| C4Full | 299,897 | 179.5 s | 633 MiB |
| RFFull | 287,022 | 75.9 s | 319 MiB |

缓存留在天选 `runs/production/full-inference-20261213a/<亲本>/candidates.json.gz`；只入库[紧凑推理回执](evidence/full-production-20261213/inference-completion.json)。

## SAM G1：环境准备

独立环境已补齐固定版官方 SAM 2 和轻量依赖；现有权重与训练环境未改。[CPU 预检回执](evidence/full-production-20261213/sam-g1-preflight.json)包含真实 H600 输入身份、冻结抽样和合成缓存回放。原探针抽样实际为 57 个场景（低分辨率场景仅 9 个，按固定实现不补样）。0/33/66/100% 强度使用全局统一坐标插值，仅属生产回放能力，未改科研门或执行 Test1000 SAM。新增公开预训练权重的正式赛事资格仍无主办方确认。

## Full 强池：三套冻结生产包

复用已锁定的 P13/P2 V38 头及缓存，先各抽 20 个 TXT 重放，均与已有线上资产字节一致。之后串行 CPU 生产，ZIP 逐 TXT 对生成结果校验；三包 Mac 副本的 SHA、CRC 与 1,000 图完整性均通过。总墙钟 592.1 秒，CPU 591.2 秒、峰值约 5.2 GiB、Swap 0、GPU 0。旧 60.5% 产物未覆盖。

| 方案 | 冻结变化 | 总权重 | 框数 | ZIP SHA-256 前缀 | 线上 |
| --- | --- | ---: | ---: | --- | --- |
| P13-add3 | P13 加 ECDetFull×2、RFFull×4、C4Full×4 | 56.5 | 99,889 | `a1afbecb4435` | 60.5%，用户提交后确认，与旧最佳打平 |
| P2-add3 | P2 同样追加 | 52.5 | 99,835 | `70808ca48e3c` | 60.6%，用户提交后确认 |
| P13-swap3 | P13 等权替换 ECDet、RF 与 C4；C4 的 WBF 和原生补框同步替换，保留 R34 | 46.5 | 99,978 | `dad0e85d93a9` | 60.6%，用户提交后确认 |

文件在 Mac 的 `~/Documents/mmd/runs/production/full-fusion-20261213a/delivery/<方案>/results.zip`，完整 SHA 与输入身份见[冻结配方](evidence/full-production-20261213/fusion-frozen-plan.json)、[P13-add3](evidence/full-production-20261213/fusion-P13-add3.json)、[P2-add3](evidence/full-production-20261213/fusion-P2-add3.json)、[P13-swap3](evidence/full-production-20261213/fusion-P13-swap3.json)和[独立线上回执](evidence/full-production-20261213/fusion-online-scores.json)。冻结 manifest 中的 `submitted=false` 表示生成时未提交，不回写历史。研究实现保持在独立分支。60.5% 是比赛生产结果，不能单独归因于任一亲本，也不构成泛化证据。

用户更新：P2-add3 与 P13-swap3 线上并列 **60.6%**，刷新旧最佳 0.1 pp。P13-add3 仍为 60.5%。P2-add3 和 P13-swap3 的基底与干预方式不同，不能据并列结果断言追加或替换整体更优，更不据此归因到单个亲本。

## ECDet BN S0：停止在基准一致性门

SAM 释放 GPU 后，S0 74 图探针通过（9.81 秒、峰值 reserved 902 MiB）。随后 600 图原生 eval-b2 得 **56.826412%**，比历史同权重 b1 的 **56.651796%** 高 **0.174616 pp**，超出预登记 ±0.10 pp。按原门退出 1，未跑 BN 干预臂。差异主要落在只有 10 个 GT 的 tricycle AP95（单格对整体变化贡献 +0.189081 pp），这不是 BN 改善证据；缺本次逐框候选，不能认定是哪些框跨阈值。未改门、未重跑、不据此启动 S1/Projector。[实跑与停止回执](evidence/full-production-20261213/bn-s0-stop.json)

## SAM G1：几何信号成立，现有精修未兑现

57 图探针通过；全量复用这 57 图，只新增 543 图，累计 123,514 个去重提示。全量 GPU 服务 361.75 秒，峰值 allocated/reserved 2.41/3.65 GiB，退出 0。P2 固定代理的 IoU≥.90 整框 Oracle 覆盖增量扣除置换对照仍为 **+2.582 pp**（场景配对 95% CI [+1.283,+3.856]），边移动方向正确率相对置换 **+3.054 pp**。这些量表明存在实例级定位信息，不是可部署的 AP 增益。

全量 C/D 使用原冻结 S0/S1/S2 和门槛，仅用缓存。首次执行因单模历史同分跨图排序不同未精确复现 S0；保留失败记录，修复后按历史固定单模导出图序评分并按同一 stem 重排 bootstrap 列，P2/P13 不变。三套 S0 各 120 个类×阈值指标逐项精确复现，未放宽验收或科研门。

| 全量 H600 固定无 Full 代理 | S0 mAP | S1 mAP 变化 | S2 mAP 变化 |
| --- | ---: | ---: | ---: |
| ECDet | 56.6518% | −10.3692 pp | −0.3126 pp |
| P2+ECDet2 | 60.3621% | −12.5822 pp | −1.0040 pp |
| P13+ECDet2 | 60.3602% | −12.5088 pp | −0.9893 pp |

双池 S2 五折全负，mAP 差值置信区间不跨零。AP95 小幅点估计上升但区间跨零，AP75 与 AP90 下跌，不能只挑 AP95 放行。按原协议 **close**，不做 SAM 赛用推理、不扫 0/33/66/100 档、不追加 Depth；缓存与回放能力保留。见[完整紧凑回执](evidence/full-production-20261213/sam-g1-result.json)。

## 后续授权：SAM 强度 CPU 回放

只读取既有 H600 无 Full 强池与 SAM 缓存；坐标为 `S0+p*(受限 S2−S0)`，不是往 SAM 原始整框插值。不变更类别、分数或 G1 判定门。0%/100% 输出逐行复核等于原 S0/S2；同样按场景做配对。CPU 34.39 秒，退出 0，无 GPU 和 Test1000。

| 强度 | P2 mAP 变化 | P13 mAP 变化 |
| ---: | ---: | ---: |
| 0% | 0 | 0 |
| 33% | +0.0590 pp | +0.1528 pp |
| 66% | −0.3438 pp | −0.3672 pp |
| 100% | −1.0040 pp | −0.9893 pp |

33% 双池 95% CI 均跨零，且最大增益来自相同的第五折；双池共享数据，不能当独立复现。它不属于「所有非零皆负」，但只保留为弱探索发现，不重开 G1、不做竞赛推理、不追加 Depth 或扫参。[各档 AP75/90/95、场景折与回执](evidence/full-production-20261213/sam-h600-strength.json)。

## 后续授权：BN S0 同批量验证

原停止结果保留。复用旧 b1 候选，仅补一次 b2 基准导出，原 b2 的 120 个类×IoU 评分逐项精确复现。三轮车第 1 名候选最高同类 IoU 从 .948136 变为 .951928，跨过 .95；固定旧顺序时，该变化贡献总体 +.162954 pp，换序另 +.026128 pp，其余 119 格合计 −.014466 pp。实查同图预处理张量一致、同输入候选后处理一致，未发现坐标或评分缺陷；证据支持批量数值敏感，未追溯到具体内核。

[修订协议 1ce88c3](https://github.com/luqie0106/multimodal-object-detection/tree/1ce88c3e6d8ea82ae469ef82897d58d5f4d309ec) 在干预前冻结。不放宽原跨批量门，另用各自同批量同配对的基准；换伴后固定 BN 的 mAP/AP75/AP90/AP95 完全一致。

| H600 诊断 | mAP | 对同 b2 基准变化 |
| --- | ---: | ---: |
| 固定 BN，两套配对 | 56.8264% | 0 |
| 仅改为当前批 BN 统计，A / B | 56.4944% / 56.4133% | −0.3320 / −0.4131 pp |
| 一次性重估并替换全部 76 层统计 | 30.5653% | −26.2611 pp |

4,312 个输入、279.71 秒、峰值 reserved 1,014 MiB，退出 0，已释放共享锁。两种干预均关闭；不进生产、不做 S1/Projector 训练，且不把结果推广为所有训练 BN 或逐层校准无效。详见[诊断及配对回执](evidence/full-production-20261213/bn-s0-paired.json)。

## 后续授权：等权替换和单槽回退

四套仅复用原 Test1000 候选，无模型前向，不用重叠 H600 排名。历史 P2、P13 和 P13-swap3 的 20 张各自样本 TXT 全部精确重放，四份新 ZIP 的 1,000 张 TXT、SHA 和跨机副本均通过验收。CPU 753.4 秒、GPU 0，进程退出 0。Mac 路径为 `~/Documents/mmd/runs/production/full-fusion-20261213b/delivery/<方案>/results.zip`。

| 方案 | 相对参照只改变 | ZIP SHA 前缀 | 实际线上 |
| --- | --- | --- | --- |
| P2-swap3 | 相对旧 P2 等权换三槽为 Full，保留 R34 | `bb9f63b96ad0` | 60.5% |
| P13-oldECDet | 相对 P13-swap3 只等权退回旧 ECDet | `5a9d1a3e4bb0` | 60.6% |
| P13-oldRF | 相对 P13-swap3 只等权退回旧 RF | `fe434b89a188` | 60.6% |
| P13-oldC4 | 相对 P13-swap3 只等权退回旧 C4，WBF 与原生补框同步 | `66e8b3a39390` | 60.6% |

[冻结计划](evidence/full-production-20261213/fusion-slots-plan.json) · [执行与验收回执](evidence/full-production-20261213/fusion-slots-summary.json) · [实际线上回执](evidence/full-production-20261213/fusion-slots-online.json)。旧 60.6% 资产不改。没有依据把平台显示分相同解释为逐图无差异或任一亲本普遍无效。

截至北京时间 12:44，三条 P13 单槽回退均显示 60.6%；P2 追加胜过此轮等权替换 0.1 pp，但两方案总权重、成员数与补框候选均可能不同，不作单因归因。第二批只测 P2-add3 的半权重追加 1:2:2，保留旧槽；暂不测加重 3:6:6 或 P13 的 4:4:4。

## P2 三亲本追加：轻、中、重

沿用同一 P2 生产底池、相同成员与算法，只调整三个 Full 追加权重（ECDet/RF/C4）。中档复用先前产物，不重跑；轻与重事前分别冻结、串行 CPU 生成并同步 Mac。历史 P2 与 P2-add3 的抽样重放各 20/20；新包每份 1,000 TXT，ZIP SHA/CRC 与跨机副本核验通过。旧 C4 原生补框与 Best 按各自总权重缩放，执行过程无新模型前向和 GPU。P13 的 4:4:4 未执行。

| 档位 | 追加权重 | 总权重；旧 C4/Best 原生系数 | ZIP SHA 前缀 | 线上 |
| --- | --- | --- | --- | --- |
| 轻 | 1:2:2 | 47.5；4/47.5 | `bc14f38fc567` | 60.5%，用户确认 |
| 中 | 2:4:4 | 52.5；4/52.5 | `70808ca48e3c` | 60.6%，既有成绩 |
| 重 | 3:6:6 | 57.5；4/57.5 | `3e231e02716d` | 60.4%，用户确认 |

[轻档回执](evidence/full-production-20261213/fusion-light.json) · [重档回执](evidence/full-production-20261213/fusion-heavy.json) · [执行与验收摘要](evidence/full-production-20261213/fusion-weights-summary.json)。结果仅比较这组全局权重在固定生产配方的实际线上表现，不是对未见数据的独立统计验证。

[三档线上回执](evidence/full-production-20261213/fusion-weights-online.json)：轻／中／重为 60.5%／60.6%／60.4%。保留中档；不继续加重。该结果仅支持当前 P2 配方、这三个权重点的选择，不证明全局最优或单个 Full 亲本的贡献。

## 单次比赛生产验证：P13-swap3 + SAM 33%

用户于北京时间 13:00 明确确认公开预训练权重可用于此单包。核对赛事说明第 7 页和公开 baseline，未见专门针对 SAM 的书面答复；按用户确认口径，只使用 [Meta 官方 Apache-2.0 权重](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md) 本地离线后处理。不用在线服务，不使用外部训练数据做任何训练，不读测试标签，不作人工逐框干预。

固定 60.6% P13-swap3，沿用 G1 的 S2 门及原 CPU 验证插值：`S0 + 0.33 × (S2 − S0)`。不重跑检测器与融合；不再 NMS、排序或截断。天选单 GPU 独占现有锁：1,000 图、98,648 去重提示、空掩码 15，392.64 秒、峰值 reserved 3,742 MiB，退出 0。首个工程预检因脚本未定义候选变量而退出，未进行 GPU 前向，保留失败日志；修复变量读取后完成唯一正式推理，配方未变。

Mac 副本已核验 SHA 和 CRC。与旧包逐行比较，99,978 个候选的类别、置信度、数量及顺序均不变，97,436 行坐标有变化。旧 60.6% ZIP 未改。交付 `~/Documents/mmd/runs/production/sam-p13-swap3-33-20261213/delivery/results.zip`，SHA-256 `e7d702a7adbf738f1720ebb0cbaacfe0491c9ca1d97e3ddeaec7d56870bd6833`。未代提交，线上结果待用户回执；若未超过 60.6%，关闭 SAM 比赛生产方向。原 G1 科研结案不变，不测试其他强度或 Depth。

[冻结配方](evidence/full-production-20261213/sam33-production-recipe.json) · [执行回执](evidence/full-production-20261213/sam33-production-receipt.json) · [隔离实现 8ef0b45](https://github.com/luqie0106/multimodal-object-detection/tree/8ef0b45fe5cde255c035dfad46225128afd91108/research/sam_p13_swap3_33_20261213)。

线上更新（北京时间 13:09）：用户回报 P13-swap3 + SAM 33% 正式榜分 **61.0%**，较同底包 **60.6%** 高 **0.4 pp**，刷新最佳。保留该冻结包及原有 60.6% 回退资产。本次上线试验通过「超过 60.6%」的生产条件，但只是一份同一测试集上的对照；原 G1 独立科研裁决不变。不据此增加试验强度或 Depth。[线上回执](evidence/full-production-20261213/sam33-production-online.json)。

## P13-swap3 SAM 强度优化：25% / 50% / 66%

33% 的首次生产程序只落盘成品和回执，未保存逐框几何。8 位小数 TXT 在 50% 和 66% 上分别存在 4、9 行不同的可行恢复输出，未把推算值用于正式包。按用户补充批准，一次性用同一冻结模型重新提取并保留 1,000 图的真实几何证据（约 7.9 MiB），然后 CPU 串行使用同一缓存生成本批三档；不重跑检测器或融合。缓存位于天选 `runs/production/sam-dose-20261213/geometry-cache/`，不提交 Git。

重新提取耗时 389.06 秒，随后从新缓存将旧 33% 的全部 1,000 个 TXT 逐字节精确回放。三个新档都使用 `S0 + α × (S2 − S0)`，99,978 个候选的类别、置信度、数量及顺序全部不变，不重做 NMS 或截断。三个 ZIP 的 Mac SHA 与 CRC 均通过，旧 61.0% 和 60.6% 文件不动。

| 档位 | ZIP SHA 前缀 | 线上 |
| --- | --- | --- |
| 25% | `9607b50f6232` | 60.9%，用户确认 |
| 50% | `a6a9d092ac15` | 61.0%，用户确认 |
| 66% | `b6da87b7346d` | 60.8%，用户确认 |

Mac：`~/Documents/mmd/runs/production/sam-dose-20261213/delivery/P13-swap3-SAM{25,50,66}/results.zip`（三个目录各取一份）。[冻结配方](evidence/full-production-20261213/sam-dose-first-recipe.json) · [25% 回执](evidence/full-production-20261213/sam-dose-25-receipt.json) · [50% 回执](evidence/full-production-20261213/sam-dose-50-receipt.json) · [66% 回执](evidence/full-production-20261213/sam-dose-66-receipt.json) · [隔离实现](https://github.com/luqie0106/multimodal-object-detection/tree/abbf996423a47d23109232205f2482ed6039fff7/research/sam_dose_20261213)。16.7% 仍待第一批线上反馈；不改原 G1 科研结论。

[第一批线上回执](evidence/full-production-20261213/sam-dose-online.json)：新增三档均未超过 61.0%，按停止条件结案。保留 33% 为主包、50% 为同分备选、原 60.6% 配方为回退；未执行 16.7%，不再扫描强度，不追加 Depth。榜分只用于本次赛事生产，原 G1 科研结论不变。
