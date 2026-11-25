# MMD R4-B 首次正式比赛提交归档

2026-11-24（JST） · 第二阶段 · 状态 **F1 首次正式提交成功，平台显示 0.501（队长确认）**

## 1. 冻结版本（来源 `runs/val/mmd-r4b-p0/scored-final-followup/comparison.json`）

以下均为同一旧 600 张留出集上的探索性数值，包括 F1 相对八路基线的 +1.2606 pp。F1 相对上一轮最高 49.6819% 为 +0.1630 pp，配对区间跨零。首提线上只有 F1 的观测值，三个冻结版本在 Test1000 上的相对表现未知。

| 别名 | 版本号 | 留出集 mAP50–95 | AP75 | AP90 | 通道数 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `best`（首提） | `mmd-r4b-f1-v1` | 49.8449% | 54.5021% | 17.4653% | 12 | F1：在 `weighted_flip_1536_tiles2` 上加 B2Long@1280×1 |
| `lowcost` | `mmd-r4b-lowcost-v1` | 49.6714% | 54.6731% | 17.7858% | 10 | 无 1536 与 B2Long@1280，AP75/AP90 较高 |
| `baseline` | `mmd-r3-baseline-v1` | 48.5842% | 53.1004% | 16.8719% | 8 | 历史等权八路 |

F1 权重（顺序即 WBF 成员顺序）：a1024 0.5、b2long_1024 1、a1152 0.5、b1152 1、b1024_flip 1、a1024_flip 0.5、r0_1024 1、r1_1280 2、r1_1280_flip 1、r1_1536 1、r1_tiles_2x2 0.5、b2long_1280 1。其余协议不变：WBF IoU 0.75、`avg`、conf 0.001、每图 Top 100。

F1 是 F1–F8 中留出集最高，F5/F7 相对八路的 AP90 增量为负或接近零，F3/F8 相对 F 批强参照的 AP75/AP90 也下降，所以 F1 的选择属于同一旧 600 张上的探索性挑选。首提已使用 F1，`lowcost` 保留为本地成本对照。

[结果审查](MMD_R4B_result_review_codex.md) · [最终 CPU 实验](MMD_R4B_P0_implementation.md#10-最后一批缓存融合与执行命令) · 冻结配置 `mmd_r4b_frozen.json`（运行时代码 SHA-256 `731b0e76…58b2`）

## 2. 比赛规则和平台字段

本地九页 PDF 与用户提供的新版 PDF SHA-256 相同。提交窗口截图为 2026-11-24 的实际界面证据。

| 项目 | 已核对的要求及待核实点 |
|---|---|
| 预测压缩包 | 平台提示压缩包命名只能是 `results.zip`。PDF 第 7 页漏写一个 t，印成 `resuls.zip`。成品按平台名称 `results.zip`；每张图一个与图像 stem 一致的 TXT。本地既有验收按顶层平铺，PDF 相应段落要求打包全部 TXT，未单独描述父目录。 |
| TXT 契约 | 1000 份预测 TXT，空预测仍生成空文件。每行类别 ID、归一化中心 x/y、宽/高、置信度，共 6 字段，官方 12 类，每图至多 100 框。校验文件集须以真实 Test1000 可见光清单为准。 |
| 选择提交版本 | 窗口提供 Notebook 的“选择提交版本”，项目面板可“生成新版本”，已生成后可刷新选择。截图版本示例为序号和日期时间，未见比赛自定义版本命名规范。 |
| 结果文件与附件 | 窗口分别有“上传结果文件”“上传附件”，附件区域列出 zip、rar、pdf、doc 等和 1024M 上限，并显示 `results.zip` 命名提示。队长实际成功流程为保存代码项目版本并选中该版本，在“上传结果文件”放 `results.zip`，在“上传附件”放 `submission_manifest.json`。此流程来自实操反馈。PDF 未明示这两个字段的配对和 JSON 附件要求。 |
| 是否运行比赛代码 | 窗口明确提交后检验结果文件；PDF 允许本地或云端计算，并要求预测由算法独立生成。是否再执行 Notebook、如何访问权重、是否重复推理仍未知，提交项目按可独立重现结果准备。 |
| 代码、模型与独立说明 | PDF 要求提交实验报告，现有材料未指定代码或 `.pt` 另作附件的名称/格式，也未给出独立技术说明附件要求。内部拟提供权重、必要推理代码和最小运行说明用于生成项目版本。课程实验报告是独立交付，使用官方封面，按 `2026DB学号-姓名.pdf` 邮寄，与打榜截止同为 2026-12-27 23:59。 |
| 三模态 | 正式赛题基于 RGB、Infrared 和 Depth 三模态。当前三个已知参照均保留 BT1-A 三模态支路，同时含 RGB 支路。混合集成以及是否要求所有支路使用三模态，现有材料没有具体条款。 |
| 外部权重及训练范围 | PDF 指定官方 Train2000 为训练来源，禁止私自扩充外部数据。1400/600 是本地研究划分，PDF 未规定必须留出其中 600 张。外部预训练的适用条款、平台是否另有限制及人工修订训练标签的许可仍需查明。F1 使用过公开初始化。Test1000 仅用于已冻结推理和格式校验。 |
| 次数 | 截图说明失败结果不计入提交次数，未显示每日及总配额、重置规则或失败计数细节。 |

[比赛原 PDF](https://chatgpt.com/library?file_id=libfile_1cbc9b3b4d94819189ac2521bb14f834&account_id=personal) · [提交界面截图](https://chatgpt.com/library?file_id=libfile_5588d00dd5a8819186aa304430028048&account_id=personal)

## 3. 冻结、推理和成品校验的阶段边界

三个机器可读配置已冻结在 `mmd_r4b_frozen.json`，含模型与权重 SHA-256、训练和推理尺寸、通道顺序、WBF 权重、NMS/conf/max_det/Top-100、类映射、Flip 与裁片配置、评分证据和运行时代码摘要。`run_mmd_test1000_windows.ps1 -Recipe best|lowcost|baseline` 使用各版本独立输出目录和按通道缓存的候选，通道失败不会打包。

已核实：本地 `fusion` 环境 R4 单元测试通过；三个版本的 `test_recipe` 校验通过，本地运行时摘要与冻结值一致；用 `sync_windows.py push --file` 增量同步 270 个运行时文件，新增 `mmd_r4b_frozen.json`、`r4b_submission.py`，更新 `r4b_collect_candidates.py` 和两个 `.ps1`，其余 264 个未变；天选 `datasets/Test1000/{visible,infrared,depth}` 各 1000 个文件。此段记录提交前准备。其后用户在天选手动推理，日志记录各路推理及打包退出 0。归档复核时，Mac 上五份 `best.pt` 均可读取，其 SHA-256 与冻结配置及 manifest 一致。

### 手动执行（以 `best` 为例，输出 `runs/val/mmd-test1000-mmd-r4b-f1-v1`，日志 `…-logs`，任务 `MMD-Test1000-mmd-r4b-f1-v1`）

```powershell
Set-Location C:\Users\96451\projects\mmd
# 1. Preflight（独占 GPU 检查，只输出退出码和日志路径）
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Preflight -Recipe best
Get-Content runs/val/mmd-test1000-mmd-r4b-f1-v1-logs/preflight/stderr.log -Tail 20
# 2. 正式启动（计划任务，SSH 断开后继续）
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Launch -Recipe best
# 3. 状态、日志、退出码
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Status -Recipe best
Get-Content runs/val/mmd-test1000-mmd-r4b-f1-v1-logs/job.log -Tail 20
Get-Content runs/val/mmd-test1000-mmd-r4b-f1-v1-logs/exit_code.txt
```

`lowcost` 把 `-Recipe` 改为 `lowcost`，路径中的版本号改为 `mmd-r4b-lowcost-v1`。两个版本共享 `runs/val/mmd-test1000-candidates-v1` 的按通道候选缓存，先跑 `best` 再跑 `lowcost` 时，共有通道直接复用，不重复推理。

### Mac 拉回、校验和打包

```zsh
cd /Users/hualaiwu/Documents/mmd
v=mmd-r4b-f1-v1
python3 sync_windows.py pull \
  --file runs/val/mmd-test1000-$v/results.zip \
  --file runs/val/mmd-test1000-$v/submission_manifest.json \
  --file runs/val/mmd-test1000-$v/test_ids.json \
  --file runs/val/mmd-test1000-$v-logs/job.log \
  --file runs/val/mmd-test1000-$v-logs/exit_code.txt
# 校验 results.zip（官方 Test1000 ZIP 只用于核对图像清单，不进入任何成品）
conda run -n fusion python -B r4b_submission.py verify-results --recipe best --test-zip ~/Downloads/Test1000.zip
# 生成并回读代码包 submission/mmd-r4b-f1-v1-code.zip（只含代码，不含权重、数据、Test1000）
conda run -n fusion python -B r4b_submission.py pack --recipe best --test-zip ~/Downloads/Test1000.zip
conda run -n fusion python -B r4b_submission.py verify-package --recipe best
```

## 4. 实际成品（2026-11-24 已生成并校验）

| 平台用途 | 文件 | 说明 |
|---|---|---|
| 上传结果文件 | `runs/val/mmd-test1000-mmd-r4b-f1-v1/results.zip` | 1000 个平铺 TXT、0 个空文件、53,349 框，SHA-256 `278f658b…2171`；已按官方 Test1000 清单、ZIP CRC、列数、类别和坐标范围回读校验 |
| 保存代码项目版本 | `submission/mmd-r4b-f1-v1-code.zip` | 276 个文件、约 0.95 MB，单一顶层目录 `mmd-r4b-f1-v1/`，含 Ultralytics fork、推理入口 `r4b_collect_candidates.py`、训练入口 `train_bt.py`、固定 1400/600 划分、`mmd_r4b_frozen.json`、`submission_manifest.json`、`requirements.txt`、`README.md`（训练与推理命令）、`SHA256.json` |
| 上传附件 | `runs/val/mmd-test1000-mmd-r4b-f1-v1/submission_manifest.json` | 原始推理清单，包含 1000 图、53,349 框、12 路成员及各候选摘要、配置与运行时摘要、权重摘要、环境和结果包 SHA-256。 |

代码包不含 `.pt` 权重、训练数据和 Test1000；README 给出五份检查点的路径与 SHA-256，复现需按其中训练命令重训（非逐位一致）或另行提供权重。两个 BT1 的 60 轮模型训练时的 `train_bt.py` 比现在的版本旧，README 里的命令是按记录的参数还原的，未重新运行验证。

### 文件完整性与运行环境

本次只读复核了官方 Test1000 可见光清单、`test_ids.json` 和结果 ZIP。1000 个 TXT 全部平铺、名称唯一且与官方图片 stem 一致，CRC 与 6 列格式均通过。没有空 TXT，198 张图达到 100 框。代码包的 276 个文件均通过 CRC 校验，内部 `SHA256.json` 所列 275 个文件逐一通过大小及 SHA-256 校验。内置冻结配置和 manifest 与本地原件逐字节一致。运行时按项目算法重算 265 个源文件的聚合摘要，与配置及 manifest 一致。

| 对象 | SHA-256 或已记录标识 |
|---|---|
| `results.zip` | `278f658b58f39584a514bf95f4799fe91509083c335ce250dc522f0a2ca12171` |
| `submission_manifest.json` | `43a7f1d712866a84e5650350a951a67db55d2a1de4d6a81fc6a2d289c30f9825` |
| `mmd_r4b_frozen.json` | `2fe5f5bfab8d43f7a5cfb6d5f6326aebdb4f5b730c806b62772ea1c5d5d5f3fd` |
| `test_ids.json` | `7ae2c6944a108b38af09ad860969ab5d2f3855eb5af8a21388c1dd38c029b3d3` |
| `mmd-r4b-f1-v1-code.zip` | `39ebd215027975a23c92a561a401536d1aad4009fe470a64bc2faffee3dbd52f` |
| 运行时代码 | `731b0e76380c0c969a78b2c4b201973814060e6482892de90d7a32b9d358a3b2` |
| 运行时来源基线 | `f164529463b0a30959a32bd2a8ef615bb0075858` |
| A · RGB/IR/Depth | `d83f2c95df6ef35e4a40a8a73cc33e13e23651ed7d8818f0e6e11b47162de2bf` |
| B · RGB | `537cb7cd3f2e786ef1eceaa06fe2a1076c13911f0f428c9db006a72f5e50369d` |
| R0 · RGB | `3200a1eb127fbd79e072ae93ddc14bbe7a70ae5d73b2211acda73732927a969d` |
| R1 · RGB | `b10daf8eac0c70b1f7302497a810041e5a9487a43fee9c4538958942de1a972b` |
| B2Long · RGB | `5145b081a3f35bfa455a27c655c0f0b933caa99a2ddf84428a5c4a1ebb55f195` |

五个独立训练权重均为 YOLO11s。12 路含 3 路三模态 A 和 9 路 RGB，WBF IoU 0.75、`avg`、候选 `conf=0.001`、最终每图 Top-100。实际 Test1000 运行使用 Python 3.10.20、PyTorch `2.12.0.dev20260408+cu128`、Torchvision `0.27.0.dev20260407+cu128`、OpenCV 4.11.0、NumPy 1.26.4、Ultralytics fork 8.4.21、ensemble-boxes 1.0.11。候选生成、融合和打包的运行记录见 [Test1000 job.log](../runs/val/mmd-test1000-mmd-r4b-f1-v1-logs/job.log) 与 [清单](../runs/val/mmd-test1000-mmd-r4b-f1-v1/submission_manifest.json)。

## 5. 首次正式成绩与成功提交流程

2026-11-24，队长确认 `mmd-r4b-f1-v1` 在 Test1000 首次成功提交得 **0.501（50.1%）**。同版本旧 600 张留出集为 **49.8449%**，按平台显示值在线高 **+0.2551 pp**。记录来源为队长反馈，平台完整精度、成功记录 ID 和当时的项目版本序号未提供。

1. 保存代码项目版本，并在比赛表单中选中该版本。
2. “上传结果文件”填 `results.zip`。
3. “上传附件”填该次运行的 `submission_manifest.json`。

第一次在两个上传字段都用了 `results.zip`，报 `Custom Process score downloadFile error,examResultId=2475085`。将附件改为 JSON 后成功返回 0.501。这个过程确认了当前页面的一条有效提交流程，平台失败原因的内部实现和是否重新运行 Notebook 仍未知。记录中的失败 ID 属于错误尝试。

相近的两个分数为同一冻结算法在另一批图上取得相近总分提供初步证据，也表明当前本地评分足以给首提提供粗略量级参考。一次对照无法估计本地与线上分差的稳定性，也无法判定反复用旧 600 选模、场景分布差异或数据泄漏的影响。F1 相对八路和低成本版的改善目前仍只有本地对照。
