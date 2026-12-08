# 2026-11-28 V08 交付与 RF 一致性恢复实录

**后续结果（同日R14准备阶段）：用户确认V08已成功提交，正式成绩55.2%，成为当前最佳。RF Best原生H600也已完成，见 [R14公共资产](MMD_R14_common_assets.md)。下文保留交付时尚未提交、当时最佳V06的原始时点记录。**

## V08 正式交付

Windows `tianxuan` 实机检查：V08 `20261128-202110` 于北京时间 20:28:35 完成，主退出码 0，全部九阶段退出 0、Job Object 清理成功。完整 Job 已拉回 Mac：

`/Users/hualaiwu/Documents/mmd/runs/val/mmd-r13-v08-jobs/job-20261128-202110/`

人工提交文件：

- `V08/results.zip`，SHA256 `6d8c9fe6886287fe8224c17c770506ff2d89a7f80ed1398d780231ff0fcf08af`
- `V08/project_version.zip`，SHA256 `5f503a3232d0a2b77eb21cbf6d42a8855dd2e8123db6249b3905c4ced72f627f`

本地 fusion 环境复用 `check_archive`、`check_audit`、`check_project`、`recipe` 验收：1000 张唯一测试图、100000 框，ZIP 内平铺 TXT、类别/归一化坐标/每图 top100 契约通过；manifest、独立审计、final_validation、包内外源码身份和调度时源码哈希闭环通过。`final_validation.exit_code=0`、`manual_submission_only=true`。配方保持 F3 总权重 7、RTfull1024 权重 4、DEIM1400 final epoch100 EMA 权重 4，分别 NMS .70、WBF .75。未重新推理或打包，未自动提交比赛。

交付证据：`runs/ops/20261128-queue-recovery/delivery-validation.json`、`verify_delivery.py`、`remote-delivery-hashes.json`。V08 和 Best 两个完整 Job 共 63 个文件、34828846 字节逐文件与 Windows SHA256 一致。

## RF Best EMA

`runs/val/mmd-r12-score-recovery/job-20261128-202110/` 完整拉回；20:32:16 完成、退出 0。实际 checkpoint 为 `checkpoint_best_ema.pth`，raw epoch 49，即第 50 轮；SHA256 `2e08b764db2ff02d457aafa940b3488e16239453910b822a80656df9387c0331`。

| H600 比赛口径 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Best predict 单模型 | 40.331316% | 72.393283% | 37.536095% | 11.160661% | 1.472000% |
| F1+RT4+Best budget11 | 53.412549% | 78.525003% | 58.158848% | 20.726967% | 5.955693% |

原始评分 `best-score/comparison.json` 与 `predictions.json.gz` 均保留。**predict 输入一致性待验**；第 50 轮由 H600 选择，存在 checkpoint selection bias。正式比赛最佳仍为 V06 54.2%。

实际训练 `metrics.csv` 的第50轮 EMA 原生 mAP 为53.6362528801%；本次没有另做 Best 原生 H600 导出，不能将该历史值与本次 predict 比赛口径混为同一次评分。

## 六图阻塞与恢复

原 Job `20261128-203350` 等待错误路径 `runs/val/mmd-r12-jobs/job-20261128-202110/best/exit_code.txt`，实际 Best 已移至 `mmd-r12-score-recovery/job-20261128-202110/exit_code.txt`。属于依赖路径故障，不是 GPU 锁故障。原控制器 PID31748 的唯一子进程为 `conhost.exe`，无 Python 工作负载、无结果目录；经核实停止空等计划任务，原 plan/status 和停止记录保留。

原始证据在 Windows `runs/ops/20261128-queue-recovery/before-repair/` 以及旧 Job 的 `recovery.json`。没有伪造 workload 退出码。

增强六图版本保持官方 loader 前六图、同 Final EMA 与三路前向；补齐输入原 tensor/dtype、backbone mask/no_padding、target sizes、loader/COCO/YOLO/callback GT、全模型配置和 EMA 身份、raw/post、官方 clamp 重建、自定义过滤、实际 vernier/reference CPU 回放及候选几何匹配。4 项 Windows 针对性证据测试通过。

第一次新 Job `20261128-205744` 在首图首次卷积前退出 1：`from_checkpoint` 延迟迁移模型，native 先于 predict 执行，出现 CUDA 输入/CPU 权重错配。修复为同 EMA 模型显式 `.to('cuda')` 并检查参数设备；失败记录保留，无有效候选被覆盖。后继 Job `20261128-205929` 执行相同六图设计。

`20261128-205929` 已完成全部 18 次前向并保存三路候选及 tensor；最后摘要序列化误把 `export` 方法当作数据，退出 1。修复该字段后，用 CPU-only 后继 Job `20261128-210301` 恢复元数据并评分，退出 0；没有重复任何六图前向。原失败 exit/failure/logs 保留，后继 Job 的 `result_path.txt` 指向复用结果。

### 六图实测结果

六张官方 loader 顺序固定为 `00000004, 00000022, 00000025, 00000031, 00000034, 00000056`。GT 共 51 个，仅出现类别 0/4/6/8/10。所有 510 个加载状态 tensor 与 Final epoch100 EMA 相等，完整 model config 唯一差异为 checkpoint 文件路径。状态指纹 `c304d84af866f949c78089fbfb315b4f538b315b10db51c1c7d8df49b8850ab5`。

| 分支 | 输入 H×W | padding | 原生 AP（只平均有 GT 类别） | 比赛 AP（固定12类） | 同类 GT IoU≥.75 oracle覆盖 |
|---|---|---|---:|---:|---:|
| native FP32 | 768×1344 | 32442 像素 | 52.317411% | 21.687503% | 72.549020% |
| native AMP | 768×1344 | 32442 像素 | 52.166915% | 21.620694% | 70.588235% |
| predict | 1024×1024 | 无 | 33.286014% | 13.836879% | 31.372549% |

这些是六图诊断，不能外推 H600 成绩。predict 六图与旧缓存逐行精确一致，max_abs=0。三路 full-post 和 converted candidates 的 vernier/reference（同 callback GT、maxDets=100、同类别平均）差值全部为 0；转换前后 AP 不变，坐标 round-trip=0 像素；FP32 raw→官方 post CPU 重建坐标差值=0，分数最大误差约 1.2e-7。AMP fixed-FP32 CPU post 回放保留相同类别顺序、像素几何差值0，最大分数误差约 2.42e-4，已明确区别于输入导致的候选集合分歧。

input.pt 保留真实 FP32 输入、布尔 mask、结构性 no_padding、autocast 状态、target sizes；raw/post 保留原 dtype；gt.pt 和 gt-comparison.json 保留四套 GT。84 份 artifact 的 SHA256 已在本地 fusion 环境逐一复核，完整六图与恢复 Job 已拉回。

结论：首个明确差异在输入契约，原生输入显著改善定位；EMA、完整 forward 配置、候选转换和 evaluator 未发现可解释主差距的不一致。无需添加可选桥接分支。按用户授权启动一次原生 AMP H600 确认 Job `20261128-210723`，复用上述六张 native AMP 候选/raw/post，只新增 594 张推理。输出与日志分离，GPU 导出后释放锁，再进行 CPU 双评分。

## H600 完整确认：已完成

Job `20261128-210723` 于北京时间 21:09:53 完成，主退出码、collect、score 均为 0，进程树清理成功。完整 618 文件已拉回，逐一与 Windows SHA256 相等。原始数据：

`runs/val/mmd-r12-rf-native/job-20261128-210723/result/`

| 口径 | mAP50–95 | AP50 | AP75 |
|---|---:|---:|---:|
| 训练第100轮 `metrics.csv` EMA | 52.0786643028% | 79.4366836548% | 53.1341731548% |
| 本次原生 AMP full post / callback GT / vernier | 52.0786643028% | 79.4366836548% | 53.1341731548% |
| 本次转换后候选 / callback GT / vernier | 52.0786881447% | 见 dual-score.json | 见 dual-score.json |
| 本次同候选 / 原 YOLO GT / 比赛协议 | **51.9495616290%** | 79.2675218638% | 53.0202692888% |

原生 full-post mAP/AP50/AP75 与训练原始记录逐值一致。Full post 和 converted candidates 两种输入的 vernier 与 pycocotools 均逐指标差值0；转换导致 mAP 差异仅 `2.384185791015625e-7`（0.000023842 pp）。比赛 AP90=21.4871713519%、AP95=8.1248903521%。同 Final EMA 旧 predict 比赛 AP 39.0379540616%，本次原生候选为 51.9495616290%，提升 **12.9116075674 pp**。

因此已完成“恢复原生验证 + 同候选双评分”的确认，主因结案为 **predict 与训练验证的输入契约不一致**，不归结为单一 resize/PE/antialias 因素。实际原生 backend 与参考 evaluator 已对齐，停止额外桥接和评分器研究。原生与比赛结果仍按各自协议报告，不能替代正式线上成绩；V06 54.2% 仍为正式最佳。

附加 CPU 诊断 `runs/ops/20261128-rf-evidence/h600-score-residual.json`：在统一比赛实现内，loader GT→原 YOLO GT 变化为 -0.027297014 pp，conf>.001 过滤影响0。自定义 inclusive AP 与真实 native backend 尚有0.059591885 pp差异，它不是官方 evaluator；该诊断没有把这部分归因于浮点误差，也不声称将全部协议差距精确分解。它不影响真实 vernier/reference 一致、原生历史分数精确复现的结论。

### 最终实机状态

北京时间 21:11:14：V08、Best、六图 CPU 恢复和 H600 确认计划任务均 Ready、最近退出0；没有 Python 进程，GPU利用率0%、显存824 MiB（桌面占用）。旧等待任务 Ready、LastTaskResult=267014（已停止），旧失败 Job 均保留退出1。详见 `runs/ops/20261128-rf-evidence/final-runtime.json`。

关键证据：

- 六图：`runs/val/mmd-r12-rf-parity/job-20261128-205929/result/audit.json`，真实输入/raw/post/GT 与 candidates 位于同目录。
- 六图成功恢复：`runs/val/mmd-r12-rf-parity/job-20261128-210301/{plan.json,status.json,exit_code.txt,logs/}`。
- H600：`runs/val/mmd-r12-rf-native/job-20261128-210723/{plan.json,source/,logs/,result/dual-score.json,result/report.json,result/candidates.json.gz,result/images/}`。
- 原训练证据：`runs/rgbdt/mmd-r12-rf-M-1024-b2-a8-20261127-221714-train/{metrics.csv,complete.json}`。
- 本地验收：`runs/ops/20261128-rf-evidence/{local-six-acceptance.json,gt-alignment.json,h600-remote-hashes.json}`。
- 原等待、失败及脚本快照：`runs/ops/20261128-queue-recovery/windows-evidence/`、`runs/ops/20261128-rf-evidence/205929-source/` 和各旧 Job。
