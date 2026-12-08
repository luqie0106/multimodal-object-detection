# R31/R32 最终结案｜V16 正式 59.1%，冻结为最新生产基准

**队长已提交 V16 和 V17，回报线上分别为 59.1% 和 58.7%。从本报告起，后续比较以已交付的 V16 为生产基准。** V16 较前最佳 V14 提高 0.7 pp，较 V12 提高 1.4 pp；对已知主要对手 56.6% 领先 2.5 pp。阶段目标 58.6% 已超过 0.5 pp，距 60% 尚差 0.9 pp。R31/R32 研究、生产、交付及反馈登记至此结束。

## 1. 从研究结果到线上成绩

| 版本 | 关键差别 | H600 代理 | 正式线上（队长回报） | 线上相对 V12 |
|---|---|---:|---:|---:|
| V12 | 四窗增强亲本，固定融合 | 58.550738% | 57.7% | 基线 |
| V15 | V12 + XFinal，固定融合 | 58.820731% | 58.3% | +0.6 pp |
| V14 | 同 V15 提案，LocalCredit 用 `a1024` / XFinal 作证 | 58.862027% | 58.4% | +0.7 pp |
| V17 | V12 + R6/R7 构成 Cross，原 R31 RealCredit | 59.316770% | 58.7% | +1.0 pp |
| **V16** | **V17 提案池末尾加入 XFinal，仍用 R6/R7 作证** | **59.432479%** | **59.1%** | **+1.4 pp** |

以同一 V12 为参照，V17 的 H600 / 线上增量为 **+0.766032 / +1.0 pp**，V16 为 **+0.881741 / +1.4 pp**。两版线上也分别比原最佳 V14 高 **0.3 / 0.7 pp**。线上分数按队长反馈保留一位小数，H600 沿用原研究精度。

[R31 Codex](MMD_R31_codex_research.md) 在完整 V12 四窗上得到无学习头的 Cross **58.915378%**，较 V12 +0.364641 pp。[R31 Astra](MMD_R31_astra_research.md) 保留 Cross 提案、以两路正常 IR 亲本为每个候选分配支持，RealCredit 折外较 Cross 再高 **0.401391 pp**。真实 IR 与置零证据的折外差为 +0.403692 pp；有限次作证较允许重复使用仅 +0.027449 pp，后者区间跨零。能支持的是两路真实观测的排序价值，不能声称限次规则独自造成线上收益。

[R32 联合研究](MMD_R32_astra_research.md) 显示：保留 R6/R7 提案比只让它们作证更有效；XFinal 作为新增提案源时，原 R31 折头可直接迁移。**V16−V17** 是同一融合体系内加入 XFinal 的配对差：H600 **+0.115709 pp**（场景条件 95% 区间约 [−0.504, +0.449]），线上 **+0.4 pp**。加入 X 会同时改变 WBF 簇、前 200 提案及送进原头的特征；这不是 X 单模的独立贡献。V16 对 V14 同时更换亲本组合、作证源和头，不能把 +0.7 pp 拆给 IR、X 或学习头。无头 Cross 没有对应的正式线上对照。

H600 为官方 Train2000 中的历史 600 图。学习臂的代理分数来自五个按场景隔离的折外头，**不是全 H600 部署头的独立成绩**；亲本选轮、历史反复选型及 Train1400/H600 的场景重叠仍在。表中顺序在这批版本上一致，但增量大小不同；不据此拟合线上换算系数，也不推断 Test1000 的类级表现。

## 2. 冻结的两版配方

定义文件：[版本清单](../r32_cross_recipe.json)、[V12 四窗配方](../mmd_r29_v12.json)、[16 路成员顺序、原始权重、正式候选路径和 SHA](../mmd_r29_production_assets.json)、[32 列特征与数值接口](evidence/r32_cross/fusion.md)。后续如引用 V16，应引用这套配方和已交付文件，不重新选择轮次或权重。

1. **共同底座（权重和 15.5）。** V12 前 12 路 YOLO 各取清单原权重 × `3.5/11`，共 3.5；随后 R（RT-DETR）、D（旧 DEIM）、F（RF Final）各按原类内 NMS .70，权重 2、2、4。末位 W 是 RGB DEIMv2-L **Best87**：四窗全部 accepted 行先做 NMS .70，再与全图原始行合并做 NMS .70，权重 4。W 入 WBF **前不截 top100**。整个底座保留 RGB、IR、Depth 成员。
2. **追加亲本。** R6 是 D-FINE-L B **Best / `best_stg2.pth` EMA**，同名 RGB+IR 直缩 640、6 通道；R7 是 DEIMv2-L **Final100 / `epoch100.pth` 的 `ema.module`**，同名 RGB+IR 直缩 1024，RGB 在模型内归一化。两者均用真实 IR、FP32、原生 query×class top300、12 类、按原图裁剪后归一化为 `cx,cy,w,h`。R6/R7 各类内 NMS .70 **一次**，依序追加，各权重 0.5。V17 到此，18 路、总权重 **16.5**。V16 最后再追加 R28 DEIMv2-X RGB1024 **Final100 EMA**（ImageNet 归一化、原生 top300、类内 NMS .70）×4，19 路、总权重 **20.5**。两版按原序做 WBF .75、`avg`、无 overflow。
3. **同一部署头。** 保留有效且分数 `> float32(.001)` 的 WBF 提案，稳定降序取前 200。每框 32 列 `float32`：8 列分数/名次/尺寸/同类邻框上下文；R6 后 R7 各 12 列，每路在 IoU .50/.75/.90/.95 分别取不限次最佳、未用观测最佳及二者之差（支持值为 IoU × 亲本置信度）。XFinal 不作第三路证人。原 R31 `HistGradientBoostingRegressor`（80 轮、最多 15 叶、无早停；[完整超参及训练目标](../r31_astra_config.json)）给出效用。最终分数 `sqrt(WBF分数 × clip(效用,.001,1))`，不改坐标，再按原 cutoff 稳定取 top100；空图可为空。两版均用原 R31 全量头，不是 V14 的 LocalCredit，也不是折头或 R32 重拟合头。

## 3. 权重、候选与正式生产路径

Windows 根 `C:/Users/96451/projects/mmd/`（别名 `tianxuan`）；以下运行路径均相对此根。Mac 根 `/Users/hualaiwu/Documents/mmd/`。权重、原始候选与提交包保留在 Git 外；仅有仓库时，应从下列记录定位资产，而不是从每图 top100 成品逆推亲本。

| 对象 | 冻结模型 / 头 SHA-256 | Test1000 原始候选 SHA-256 |
|---|---|---|
| R6 Best | `48e2484819d3a431c47a401d34705f3e6ead46979191cfeb13491aae44738b39` | `9feea8f61a3e64e83419f99c4e1098153120c994a354985577c614e7486cec97` |
| R7 Final100 | `0bacecc1eac8cc2c72ac5b018192ba633d7e344b59dcbce8bb478a5725ff02a6` | `d27bba3ad45691be713c41f9f4f72e6ddd48d1ddb9d41be43efedcfde1573578` |
| XFinal（仅 V16） | `592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff` | `4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b` |
| RealCredit 全量头（两版） | `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78` | 不产生亲本流；`runs/research/mmd-r31-astra/models/RealCredit-full.joblib`，scikit-learn 1.7.2 / joblib 1.6.0 |

- **R6/R7**：权重位于 `runs/ops/r32-cross/assets/R6/<模型SHA>/best_stg2.pth`、`runs/ops/r32-cross/assets/R7/<模型SHA>/epoch100.pth`；原生候选分别是 `runs/ops/r32-cross/cache/{R6,R7}/candidates.json.gz`，同目录有 `report.json`、`index.json`、`parity.json`。队友源码提交 `52ce139d5852688437e17dd70fd576b82cb4567f`；[固定入口、模型类及配置](../tools/route2_frozen/)、[实际源码包/服务器补丁 SHA](evidence/r32_cross/windows_asset_receipt.json) 与[准入记录](MMD_R32_neartie_production.md)配套。H600 原始候选另在 `runs/research/mmd-r31-astra/input/round{6,7}/`，哈希见 [R31 配置](../r31_astra_config.json)，不能替代 Test 候选。
- **V12/XFinal**：16 路按上节资产清单读取；4,000 个正式四窗分片在 `runs/val/mmd-r29-production/v12-v13-01/shared/views/`，绑定同级 `index.json`、`plan.json`。XFinal 权重是 `runs/rgbdt/mmd-r28-x-1024-cpu3/last.pth`，原始 Test 流是 `runs/ops/r32-production/v14-v15-01/cache/XFinal/candidates.json.gz`。两版只新增一次 R6 和一次 R7 正式导出，未重跑四窗或 XFinal。
- **实现与运行件**：[导出](../r32_route2_export.py) → [冻结融合](../r32_cross_fusion.py) → [封包](../r32_cross_package.py)，由 [Windows 任务入口](../r32_cross_windows.ps1) 和 [阶段编排](../r32_cross_job.py) 执行。正式输入 `runs/ops/r32-cross/v16-v17/plan.json` SHA `52034d27913e51050ebad613d1e42cfceeeac2dd99b29e229dc4f655b0b0d525`；同目录 `assets.json` 为输入及输出凭据。任务记录 `runs/ops/r32-cross/attempts/production-07/`，[各阶段与总任务退出 0](evidence/r32_cross/delivery/production-07.json)。生产签收提交 `2060d0f`。
- **提交件**：Mac `/Users/hualaiwu/Documents/mmd/runs/ops/r32-cross/v16-v17/delivery/`，分别取 `V16/` 或 `V17/` 内配对的 `results.zip`、`project_version.zip`。正式结果包 SHA：V16 `c7edb120b20e073ddf711beb821fddd668fde24b49a666bc78e212123120160d`；V17 `a885ac24aaabf4043709a42a32040f5a0d089780120b1b285630fdc04db3be6f`。[四个 ZIP 大小及完整 SHA](evidence/r32_cross/delivery/windows-hashes.json)；[V16](evidence/r32_cross/delivery/V16-mac.json)、[V17](evidence/r32_cross/delivery/V17-mac.json) 既有 Mac 签收原件。

## 4. 跨设备差异：严格比较结果与最终生产决定

来源机 RTX 2080 Ti / torch 2.1.2+cu121，天选 RTX 5050 Laptop / torch 2.7.1+cu128。严格同行同序比较曾分别阻止 R6、R7；天选关闭 TF32 后仍可观察到极接近分数的候选交换。授权后，对原定八张 H600 样本完整复核：数目、同类身份、坐标定义不变，`rtol=0`、`atol=1e-4`；错位只接受有两侧分差证据的近并列、一对一匹配。

R6 **2,400 行、5 对交换，数值全过**；R7 **2,365 行、11 对交换，2,364 行在界内**。唯一出界是 `shuming_440_00000022.png` 的第 179 位（0 基）、类 8：同框同名次，高度差 `0.0001440684`。R7 原严格报告保留 `passed:false`。用户最终以模型、预处理、类映射与原生流程正确且无系统异常为准，单独批准比赛生产口径；未提高原容差，未按 H600 顺序修补 Test 行，也未要求下游保留集合逐框复刻。[逐样本位置、分差和误差](evidence/r32_cross/production-admission/all-eight-summary.json)。此次线上反馈属于上述实际提交的实现。

## 5. R28 DEIMv2-X Best93：仅供未来单独立项的恢复资产

**Best93 是保存于第 93 轮结束时的完整训练状态；V16 使用的是 Final100。** 原 100 轮已结束，不要把线上 59.1% 记到 Best93。以下索引取自既有[封存报告](MMD_R28_execution_report.md)与[原件字段记录](evidence/r32_astra/r28/best-state.json)。

| 恢复所需对象 | 准确位置、身份或边界 |
|---|---|
| 母状态（Windows） | 原件 `runs/rgbdt/mmd-r28-x-1024-cpu3/best.pth`；只读保留件 `runs/ops/r32-archive/mmd-r28-x-1024-cpu3/best-epoch093-6f0dbc7d2c6415f7354f20643ad46556a63af6161a812bf6f888667dccdd0555.pth`。**819,516,948 B**，SHA `6f0dbc7d2c6415f7354f20643ad46556a63af6161a812bf6f888667dccdd0555`。二者是同一 NTFS 文件的硬链接，不是异盘备份；Mac 只有轻量归档证据。 |
| 训练现场 | live model 和 EMA 各 989 键且张量并非全同；含 criterion、postprocessor、optimizer、scheduler、warmup、GradScaler、`r15_identity`、best/telemetry 和 RNG。AdamW 685 个状态、1,370 个 FP32 moment 张量，step 8175；scheduler `last_iter=65099`，组 LR `[2.5e-6,2.5e-6,1.25e-4,1.25e-4]`；scaler `scale=1024`，EMA updates=8184；Python、NumPy、torch CPU/CUDA RNG 均在。[实际恢复字段与时钟](evidence/r32_astra/r28/stages/best-collect/restore-best.json)。 |
| 配方与数据 | [正式 b2/a8 配方](../mmd_r28_deimv2_x.json)、[前两轮 b1/a16 配方](../mmd_r28_deimv2_x_b1.json)。第 3 轮起 b2/a8，有效 batch 16，RGB1024、AMP、seed 0。Windows `runs/data/mmd-r11-coco/{manifest,train,val}.json`、官方 `datasets/Train2000/visible/` 及 `.e02-split/`；manifest SHA `3b397faaad481fa53d6c1b717c271f04c152ea044a0655c8d7d85d49af7913f6`。对应 run 的[实际配置](evidence/r32_astra/r28/train/effective_config.yml)、[provenance](evidence/r32_astra/r28/train/provenance.json)、[训练曲线](evidence/r32_astra/r28/train/epochs.jsonl)在仓库留有副本。 |
| 源码与环境 | 原生 DEIMv2 `f005f50ce565e63f6c298feccb51901a98c3d035`，源码树和 ZIP 在 `runs/ops/r15-research/deimv2/`；初始化为 `weights/pretrained/deimv2/deimv2_dinov3_x_coco.safetensors`，不是续训母状态。Windows `.r11-envs/deim/Scripts/python.exe`，torch 2.7.1+cu128、torchvision 0.22.1+cu128、transformers 4.51.3。`runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/` 保存执行记录，`managed/` 为完成任务；[训练代码、恢复模块、启动器及配置逐文件 SHA](evidence/r32_astra/r28/stages/train.json)。 |
| 仅用于对照的旧产物 | [Best93 H600 导出](evidence/r32_astra/r28/best/report.json)：EMA 指纹 `56e5e48ff10143ab845d6522a4e21c3ab8a003732262bb1fa7154cc7d3a4347c`、候选 SHA `31945d1b26f3cf13d79ee4e107f934a414935c71bfddd854761dbdb42aadfee3`，Windows `managed/best/`（相对上述任务根）。[Final100 导出](evidence/r32_astra/r28/final/report.json) 在 `managed/final/`。训练原生 AP 从 Best93 的 56.205078% 到 Final100 的 54.581023%；这是尾段观察，不是恢复训练必然提分的证据。 |

未来若获授权，从**新运行目录**显式指定只读 Best93 为母状态，沿用其 live/EMA、优化器、调度、scaler 及随机时钟；原 loader 默认恢复 `last`，直接重启旧任务会取错端点。若改数据、日程或目标，记录为新实验而非原任务续跑。旧记录证明完整状态已封存、导出时可重载；没有做过从 Best93 追加一轮训练的验证。

## 6. 留给下一会话的决策

| 状态 | 方向与证据边界 |
|---|---|
| **未兑现，可另行选一项** | 从 Best93 做受控尾段续训；扩大到官方 Train2000 的强亲本训练；面向部署尺度的裁片监督，或新的异构 CNN/跨模态亲本。这些方向均无相对 V16 的线上结果。全量训练一旦包含 H600，就不能再把 H600 当作独立验证。未来实验先说明新信息来源、数据边界及相对 V16 的比较方式；本报告不排队任何任务。 |
| **保留但未提交** | 无头 Codex Cross（H600 58.915378%）是固定回退，R7-only 是不同成本方案；均不是 V17。Best93 的离线证据也不是新的正式版本。 |
| **本阶段已排除或停止** | 不重开 V12 四窗接入、同源权重/阈值搜索或把 X 替换掉 W；R32 不做 Best+Final 混用，不推 TriCredit 第三证人、重拟合头或按类换头。R23–R27 旧候选池的几何/视觉精修、分布标定与离散重排按[交叉审查](MMD_R27_cross_review.md)结案。否定的是已测方案，不是所有未来学习式后处理。 |

独立会话阅读顺序：先看[当前状态](MMD_current_status.md)与本报告；要定位生产件读[交付与准入](MMD_R32_neartie_production.md)，要讨论机制读 [R31 原始对照](MMD_R31_astra_research.md)及 [R32 联合矩阵](MMD_R32_astra_research.md)，要规划 Best93 才读第 5 节的状态索引。本次仅据队长正式反馈和既有原件归档，未重新验收、推理或训练。
