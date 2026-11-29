# R15 技术准入证据

## 来源及已核事实

RF官方仓库：<https://github.com/roboflow/rf-detr>；复用已安装1.12.1，commit `f29e2a8bbb7cdcb8920bf74a335062f88a35046d`。

本次直接获取该commit的 `src/rfdetr/config.py`、`assets/model_weights.py`、`datasets/coco.py`，SHA256与R12已冻结源码完全一致。官方LICENSE为Apache-2.0；当前官方说明明确Nano/Small/Medium/Large代码与检测权重为Apache-2.0。DINOv2/LVD-142M→公开COCO的初始化谱系沿用既有RF合规证据；Large公开链接不是私有plus扩展。

官方Large2026默认ViT-S、4层decoder、hidden256、patch16、2 windows、300 queries/top300；默认预训练704，R15保持其架构并升至1024。不能把“Large”误写成ViT-L或旧Large。

权重URL：<https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth>；官方registry MD5 `5cb72153541cbcb9aa6efa26222acc75`。实际下载完成后记录SHA256；未通过权重/数据/真实CUDA门槛前不算已准入。

Windows首次健康检查：RTX5050 Laptop 8151MiB，使用805MiB、GPU0%、31.69°C，无Python训练进程，C盘可用80,795,004,928 bytes。原始源码及历史曲线：`runs/ops/r15-preparation/`。

## 验收状态

RF Large：源码/许可证/API/数据协议已核；正在准备权重与实机Smoke。DEIMv2：官方源码及100轮可运行配方核验中。详细实测、失败证据及最终准入结论将在执行完成后追加。

### 准入执行增量

- RF Large公开权重实际135,954,129 bytes，MD5与官方一致，SHA256 `0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38`。Windows直连下载很慢，未完整部分保留在 `runs/ops/r15-preparation/windows-download-interrupted.partial`；转Mac官方HTTPS下载、哈希核验后仅同步该缺失资产。
- 首次Smoke `20261128-234626` 在启动前数据计数断言失败：官方累积对齐包装将1400补至1408，不是多了8张独立图。修正为核验包装前唯一训练集1400，保留官方对齐策略；原始失败日志完整保留。没有降低模型或分辨率。
- 重试Smoke `20261128-234914` 已进入真实1024/b2/a8 CUDA前后向；运行期抽样3446MiB整卡、96%利用率（不是最终峰值）。
- Windows完整H600评分入口验收重试退出0。首次因把新候选严格边界验证器用于历史V09浮点几何而拒绝，改为对冻结历史预测先验SHA再逐框复现；新导出仍严格验证。原始失败/成功日志：`runs/ops/r15-preparation/scorer*.{stdout,stderr}.log`，成功结果 `runs/val/mmd-r15-score-acceptance/score-retry/report.json`。
- DEIMv2官方源码pin `f005f50ce565e63f6c298feccb51901a98c3d035`、权重HF revision `6ce90ce18c14271c8ce145c35626d9a6544f881b`；完整130,596,044-byte权重实际SHA256 `c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163`，与官方LFS标识一致。源码ZIP/解压树已部署Windows。许可证为DEIMv2非商业研究许可及DINOv3第三方条款，不冒称Apache；本项目学生比赛研究/评估使用，记录出处与修改归属。详见[源码核验](MMD_R15_DEIMv2_research.md)。

准入不以早期24图AP高低选模，只验证数值/恢复/导出/评分契约与资源可运行性。完整独立架构评价使用Train1400/H600的100轮结果。

## RF Large：准入通过

Job **20261128-234914** 全部阶段退出预期值：两轮fit为75（计划中断），prepare/preview/native/score/admit为0，主任务0。冻结配置 `mmd_r15_rf_large.json`，runtime `r15_rf.py`；证据 `runs/val/mmd-r15-jobs/job-20261128-234914/rf-large-1400/admission.json`，Mac轻量摘要 `runs/ops/r15-preparation/rf-large-admission.json`。

| 实测 | epoch1 | 从完整checkpoint恢复epoch2 |
|---|---:|---:|
| 单轮训练秒 | 324.1422 | 324.0517 |
| global_step / EMA累计边界 | 88 | 176 |
| 实际AdamW累计step最大值 | 82 | 170 |
| peak allocated MiB | 2311.47 | 2316.47 |
| peak reserved MiB | 2506 | 2678 |

实际显存8123.75MiB，保留余量充足。初轮AMP scaler跳过6次更新，下一轮88次全推进；EMA更新边界不冒称全部成功AdamW更新。保存模型/EMA/AdamW浮点状态FP32且有限，scaler/调度器/步数/优化器moments恢复检查通过。预览严格EMA状态加载、24图完整性、原生vernier↔pycocotools一致性以及统一比赛口径均通过。

按约324秒×100，加每10轮H600验证/保存及进程开销，预计正式训练9–10h、单项完整双checkpoint导出评分额外约0.2–0.5h。这是规划区间，健康训练不按该时间终止。

RF完整Smoke Job已独立拉回Mac，101个文件逐一与Windows SHA256/大小相符。清单 `runs/ops/r15-preparation/rf-smoke-manifest.json`，本地原件 `runs/val/mmd-r15-jobs/job-20261128-234914/`。包含全部原始阶段日志、退出码、24图原始候选、原生/统一预览评分；不需要等待正式100轮才能检查这些工程证据。

历史RT/DEIM原始曲线和配置亦已增量拉回：`runs/ops/r15-preparation/{rt-history.csv,rt-history-args.yaml,deim-history.jsonl,deim-history-config.yml}`。RT原生末轮mAP约50.317%，对应统一口径49.6618%；中段CSV的0是当时未验证的占位，不解释为真实零性能。旧DEIM每轮保存train loss/LR/EMA，但没有本次DEIMv2的逐轮原生H600曲线；旧末轮约409.7秒、reserved4430MiB，只作历史成本参考。跨架构loss定义与验证频率不同，不按loss绝对值排序模型。

## DEIMv2增强阶段真实CUDA探针

重试Job `20261129-000712` 的独立探针已通过（未触碰正式训练随机状态）：每阶段新建官方模型/AdamW/scaler/EMA，Train1400标注数最多128图，64个microbatch、8个累积边界；至少两次真正Adam更新，且包含优化器状态分配后的反向。1024/b2/a8，FP16 train、FP32 EMA验证。

| epoch index阶段 | 探针秒数 | reserved峰值MiB | Adam实际updates / EMA边界 | 实际增强覆盖 |
|---|---:|---:|---:|---|
| 4 | 85.46 | 5048 | 7 / 8 | 67 Mosaic samples、56 MixUp、34 CopyBlend |
| 50 | 62.53 | 4070 | 6 / 8 | 66 CopyBlend，无Mosaic/MixUp |
| 92 | 60.94 | 4086 | 5 / 8 | 全部增强关闭符合尾段 |

这里是有限压力样本，不是全训练最坏情况保证；显存足以继续完整两轮恢复Smoke。原始逐batch shape、目标数、denoising query、free memory、scaler、模型身份及FP32 EMA推理记录：`runs/val/mmd-r15-jobs/job-20261129-000712/deimv2-large-1400/memory-probe/memory-probe.json`。正式训练不会仅因日志headroom低于512MiB而终止健康任务。

## 队列恢复审查

发现RF原生CSVLogger的resume标记与`trainer.fit(ckpt_path=...)`并非同一参数：后者恢复数值训练状态，但未设置前者可能重建`metrics.csv`。R15启动器在每次正式恢复前保存`metrics.before-resume-<timestamp>.csv`，验收函数从当前和归档曲线读取checkpoint epoch对应原生分数，并拒绝矛盾记录；独立交付保留全部曲线。这样无需改变已准入训练模型/调度，仍能验收恢复前出现的Best。对应小型回归测试已通过。

初始正式Queue `20261129-001234` 仍在等待GPU互斥时收到合作停止，退出75、未开始训练；用于在正式首轮前冻结上述修订。不得将其记成已跑的RF正式训练。最终Queue ID在训练方案执行段更新。

针对性检查：17个轻量Python测试通过（新导出严格验证、重叠禁融合、V09固定两对照、历史曲线恢复、阶段独立索引/硬链接），Windows实际Stage函数的mock测试通过（计划75、绝对解释器路径、成功阶段恢复跳过、失败退出码保留、逐阶段源码身份拒绝）。Windows证据 `runs/ops/r15-preparation/queue-tests.{stdout,stderr}.log`、`queue-tests.exit_code.txt`。完整H600只在Windows验收；Mac没有运行训练/完整评分。

## DEIMv2：最终准入通过

Job **20261129-000712** 主退出0，memory-probe/prepare/preview/native/score/admit均0，两轮完整训练/恢复按计划75。

| 实测 | epoch1 | 恢复epoch2 |
|---|---:|---:|
| 完整训练＋H600原生验证＋保存，秒 | 603.6268 | 605.1522 |
| 实际Adam累计step | 83 | 171 |
| EMA累计更新边界 | 88 | 176 |
| reserved MiB | 4092 | 4272 |

原生EMA验证、模型/EMA qkv masks逐值恢复、FP32/有限状态、scheduler/scaler/LR/epoch恢复、24图原生top300导出及统一比赛预览通过。完整100轮使用Final主成果、Best选轮偏差次成果，不据两轮预览AP选择架构或日程。准入原件 `runs/val/mmd-r15-jobs/job-20261129-000712/deimv2-large-1400/admission.json`，Mac摘要 `runs/ops/r15-preparation/deim-admission.json`。

两模型正式训练队列最终ID **20261129-003315**，2026-11-29 00:33:15 +08:00登记启动；没有新增依赖安装、没有降低模型规格或1024分辨率。顺序与停止/恢复/拉回命令见训练方案。

DEIM完整Smoke Job已拉回Mac，90个文件逐一与Windows SHA256/大小相符，含三增强阶段逐batch证据、两轮恢复、原生/统一预览评分和全部阶段日志。清单 `runs/ops/r15-preparation/deim-smoke-manifest.json`，本地目录 `runs/val/mmd-r15-jobs/job-20261129-000712/`。
