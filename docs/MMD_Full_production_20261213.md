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
