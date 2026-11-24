# MMD R4-B 首次比赛提交准备

2026-11-24（JST） · 第二阶段 · 状态 **F1–F8 已评分，三个版本已冻结，Test1000 启动器已同步天选，等待用户手动推理**

## 1. 冻结版本（来源 `runs/val/mmd-r4b-p0/scored-final-followup/comparison.json`）

以下均为同一旧 600 张留出集上的探索性数值，F1 相对八路基线的 +1.2606 pp 不是独立确认。F1 相对上一轮最高 49.6819% 为 +0.1630 pp，配对区间跨零，线上能否涨分未知。

| 别名 | 版本号 | 留出集 mAP50–95 | AP75 | AP90 | 通道数 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `best`（首提） | `mmd-r4b-f1-v1` | 49.8449% | 54.5021% | 17.4653% | 12 | F1：在 `weighted_flip_1536_tiles2` 上加 B2Long@1280×1 |
| `lowcost` | `mmd-r4b-lowcost-v1` | 49.6714% | 54.6731% | 17.7858% | 10 | 无 1536 与 B2Long@1280，AP75/AP90 较高 |
| `baseline` | `mmd-r3-baseline-v1` | 48.5842% | 53.1004% | 16.8719% | 8 | 历史等权八路 |

F1 权重（顺序即 WBF 成员顺序）：a1024 0.5、b2long_1024 1、a1152 0.5、b1152 1、b1024_flip 1、a1024_flip 0.5、r0_1024 1、r1_1280 2、r1_1280_flip 1、r1_1536 1、r1_tiles_2x2 0.5、b2long_1280 1。其余协议不变：WBF IoU 0.75、`avg`、conf 0.001、每图 Top 100。

F1 是 F1–F8 中留出集最高，但 F5/F7 的 AP90 为负或接近零，F3/F8 的 AP75/AP90 也退化，所以 F1 的选择属于同一旧 600 张上的探索性挑选。首提用 F1，若线上低于预期，`lowcost` 是下一个对照。

[结果审查](MMD_R4B_result_review_codex.md) · [最终 CPU 实验](MMD_R4B_P0_implementation.md#10-最后一批缓存融合与执行命令) · 冻结配置 `mmd_r4b_frozen.json`（运行时代码 SHA-256 `731b0e76…58b2`）

## 2. 比赛规则和平台字段

本地九页 PDF 与用户提供的新版 PDF SHA-256 相同。提交窗口截图为 2026-11-24 的实际界面证据。

| 项目 | 已核对的要求及待核实点 |
|---|---|
| 预测压缩包 | 平台提示压缩包命名只能是 `results.zip`。PDF 第 7 页漏写一个 t，印成 `resuls.zip`。成品按平台名称 `results.zip`；每张图一个与图像 stem 一致的 TXT。本地既有验收按顶层平铺，PDF 相应段落要求打包全部 TXT，未单独描述父目录。 |
| TXT 契约 | 1000 份预测 TXT，空预测仍生成空文件。每行类别 ID、归一化中心 x/y、宽/高、置信度，共 6 字段，官方 12 类，每图至多 100 框。校验文件集须以真实 Test1000 可见光清单为准。 |
| 选择提交版本 | 窗口提供 Notebook 的“选择提交版本”，项目面板可“生成新版本”，已生成后可刷新选择。截图版本示例为序号和日期时间，未见比赛自定义版本命名规范。 |
| 结果文件与附件 | 窗口分别有“上传结果文件”“上传附件”，附件区域列出 zip、rar、pdf、doc 等和 1024M 上限，并显示 `results.zip` 命名提示。现有材料未明确两个字段是否均必填、同一结果压缩包应放入哪个字段或附件是否另需材料。按队长当时页面指示核对；保存可复现项目版本与独立的预测 ZIP。 |
| 是否运行比赛代码 | 窗口明确提交后检验结果文件；PDF 允许本地或云端计算，并要求预测由算法独立生成。是否再执行 Notebook、如何访问权重、是否重复推理仍未知，提交项目按可独立重现结果准备。 |
| 代码、模型与独立说明 | PDF 要求提交实验报告，现有材料未指定代码或 `.pt` 另作附件的名称/格式，也未给出独立技术说明附件要求。内部拟提供权重、必要推理代码和最小运行说明用于生成项目版本。课程实验报告是独立交付，使用官方封面，按 `2026DB学号-姓名.pdf` 邮寄，与打榜截止同为 2026-12-27 23:59。 |
| 三模态 | 正式赛题基于 RGB、Infrared 和 Depth 三模态。当前三个已知参照均保留 BT1-A 三模态支路，同时含 RGB 支路。混合集成以及是否要求所有支路使用三模态，现有材料没有具体条款。 |
| 外部权重及训练范围 | PDF 要求只用官方数据、禁止私自扩充外部数据，未明确外部预训练许可。当前模型使用过外部公开初始化，必须查清许可。官方提供带标签的 2000 张训练图，现有 1400/600 为本地划分；终训用全 2000、额外人工标签修订的许可需核实。Test1000 仅用于已冻结推理和格式校验。 |
| 次数 | 截图说明失败结果不计入提交次数，未显示每日及总配额、重置规则或失败计数细节。 |

[比赛原 PDF](https://chatgpt.com/library?file_id=libfile_1cbc9b3b4d94819189ac2521bb14f834&account_id=personal) · [提交界面截图](https://chatgpt.com/library?file_id=libfile_5588d00dd5a8819186aa304430028048&account_id=personal)

## 3. 冻结、推理和成品校验的阶段边界

三个机器可读配置已冻结在 `mmd_r4b_frozen.json`，含模型与权重 SHA-256、训练和推理尺寸、通道顺序、WBF 权重、NMS/conf/max_det/Top-100、类映射、Flip 与裁片配置、评分证据和运行时代码摘要。`run_mmd_test1000_windows.ps1 -Recipe best|lowcost|baseline` 使用各版本独立输出目录和按通道缓存的候选，通道失败不会打包。

已核实：本地 `fusion` 环境 R4 单元测试通过；三个版本的 `test_recipe` 校验通过，本地运行时摘要与冻结值一致；用 `sync_windows.py push --file` 增量同步 270 个运行时文件，新增 `mmd_r4b_frozen.json`、`r4b_submission.py`，更新 `r4b_collect_candidates.py` 和两个 `.ps1`，其余 264 个未变；天选 `datasets/Test1000/{visible,infrared,depth}` 各 1000 个文件。Mac 本地缺 R0、R1、B2Long 三份 `best.pt`，这只影响最后一步 `pack`，不影响推理。未启动 GPU 任务，未提交平台。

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
| 预测结果附件 | `runs/val/mmd-test1000-mmd-r4b-f1-v1/results.zip` | 1000 个平铺 TXT、0 个空文件、53,349 框，SHA-256 `278f658b…2171`；已按官方 Test1000 清单、ZIP CRC、列数、类别和坐标范围回读校验 |
| 新建项目版本（代码） | `submission/mmd-r4b-f1-v1-code.zip` | 276 个文件、约 0.95 MB，单一顶层目录 `mmd-r4b-f1-v1/`，含 Ultralytics fork、推理入口 `r4b_collect_candidates.py`、训练入口 `train_bt.py`、固定 1400/600 划分、`mmd_r4b_frozen.json`、`submission_manifest.json`、`requirements.txt`、`README.md`（训练与推理命令）、`SHA256.json` |

代码包不含 `.pt` 权重、训练数据和 Test1000；README 给出五份检查点的路径与 SHA-256，复现需按其中训练命令重训（非逐位一致）或另行提供权重。两个 BT1 的 60 轮模型训练时的 `train_bt.py` 比现在的版本旧，README 里的命令是按记录的参数还原的，未重新运行验证。

上传哪个文件、在哪个字段上传由队长按平台页面核对，不由脚本自动提交。 [历史 Test1000 启动器](../run_mmd_test1000_windows.ps1) · [候选采集器](../r4b_collect_candidates.py)

用户手动推理且返回 0 后，按真实 1000 个 stem 校验 ZIP 名称、平铺及唯一成员、CRC、逐行列数、类和坐标/置信度范围、每图 100 框、必要的空文件及 SHA-256。然后按冻结配置去重复制真实所用 `.pt`，校验每份摘要，并整理可复现代码、依赖、运行说明及文件摘要，内部目录拟为 `submission/mmd-r4b-v1/`。已有同摘要权重直接复用。评估产物、原始数据、无关权重、候选缓存、Git 历史及账号配置不进入成品。最终对外上传的文件和对应字段等正式 ZIP 校验后确认。 [现有归档校验](../make_results_zip.py) · [增量同步器](../sync_windows.py)
