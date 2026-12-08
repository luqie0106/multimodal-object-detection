# MMD 存储审计：Windows 连续训练优先

审计日期：2026-11-29。Windows 观测窗口：12:59–13:11 UTC（北京时间 20:59–21:11）。

后续执行：用户已另行批准 B01–B04、C01，五项于同日 13:42 UTC 完成删除，实际释放 15.0119 GiB；见 [定向清理执行记录](MMD_storage_cleanup_execution_20261129.md)。Test1000.zip 随后经另行授权完成 [最小依赖解耦与验收](MMD_Test1000_zip_decoupling.md)，于 14:25 UTC 删除，另释放 5.3934 GiB；累计释放 **20.4054 GiB**，当时 Windows 可用 **75.9828 GiB**。本文下方容量、分类及候选数保留为原审计时点记录，不代表后续执行状态。

**结论：Windows 当前约有 55.31 GiB 可用，R15 收尾空间充足；R18 完整 Cascade 流程按规划场景预计够用，但全尺寸验证导出的体积尚未实测，不能保证极端情形。后续单个复用现有环境的 Train2000 训练可安排，多模型连续积累或新增双流环境需要先释放历史资产。**

本轮为只读审计。仅在 Mac 写入审计证据与本文/清单；没有修改 Windows 资产、环境、参数、授权、计划任务或恢复状态，没有删除、移动、归档转移、重新压缩资产、安装依赖或运行 CUDA。已停止扩大扫描范围。

## 1. 决策摘要

| 问题 | 结论 |
|---|---|
| R15 能否收尾 | 可以。采样为 DEIMv2 第 66/100 轮；剩余新增里程碑与写入峰值约 1.46 GiB，连同导出/日志规划 **2 GiB**。 |
| R18 能否完整训练 | 基础 checkpoint 峰值约 **17.00 GiB**；加 27 组 H600 导出、预览/评分/日志，规划 **22–30 GiB**。当前空间支持这一场景。候选行数上限、近乎无压缩的压力场景约 **52.25 GiB**，与 R15 收尾叠加后仅余约 1.06 GiB，不能视为安全余量。 |
| 后续 Train2000 | 原始三模态数据已在 Windows，无需再解压一份。R15+R18 后按规划场景余 **24–32 GiB**；复用环境的一次 DEIM/RF 类训练按 **6–10 GiB** 规划，有条件可行。第二个 Cascade、多模型连续保留或新 RGB+IR 环境不能笼统保证。 |
| 直接清理提案 | B01–B04，预计释放 **3,495,698,432 字节（3.2556 GiB）**。 |
| Mac 归档确认后释放提案 | C01–C09，预计释放 **16,320,774,104 字节（15.1999 GiB）**；含已有 Mac 副本的 Train2000 ZIP 11.7563 GiB，以及待完整归档的历史资产 3.4436 GiB。 |
| 两种方式合计 | **19,816,472,536 字节（18.4555 GiB）**，无重复计数。静态折算可用空间从 55.31 增至 **73.76 GiB**；不是本轮已释放空间。 |
| Mac 定位 | 可用约 **1.09 TiB**；用于开发、研究分析及长期归档。只做基础容量与指定备份检查，无详细目录扫描或清理研究。 |

**B 是低风险提案，不是删除授权；C 必须人工决定并满足备份/依赖条件；A、D 保留。所有候选 `approved=false`。**

机器可读交付：[MMD_storage_cleanup_candidates.json](MMD_storage_cleanup_candidates.json)。共 **29 条：A 14、B 4、C 10、D 1**；其中 C10 仅人工审查，不计入释放提案。每项列出绝对路径、机器/类型、逻辑/分配/去重大小、预计释放字节、当前引用、依据、风险、恢复方式及 Mac 备份状态。清单中的 A 行可能重叠，不可相加。

## 2. 容量与测量口径

### 2.1 Windows：`tianxuan`

项目根目录：`C:/Users/96451/projects/mmd`。磁盘为 NTFS，以下按 `GiB=2^30 字节`；不是硬盘厂商的十进制 GB。

| 对象 | 字节 | GiB |
|---|---:|---:|
| C: 总容量 | 480,471,486,464 | 447.47 |
| C: 已用（13:03:02 UTC） | 421,086,203,904 | 392.17 |
| C: 可用（同上） | 59,385,282,560 | 55.3069 |
| C: 可用（13:11:31 UTC 收口采样） | 59,386,097,664 | 55.3076 |
| 项目逻辑大小 | 91,280,614,090 | 85.01 |
| 项目按路径累计分配大小 | 91,550,206,632 | 85.26 |
| 项目按 NTFS 文件身份去重后的分配大小 | 76,201,237,144 | **70.97** |
| 项目及本轮相关环境/缓存根合并去重 | 89,098,536,200 | **82.98** |

其余约 309 GiB 已用空间在本轮范围之外，不推断为垃圾，也不扩展为全盘审计。

项目主要目录的**逻辑大小**：`datasets` 34.9251 GiB、`runs` 27.0163 GiB、RF 环境 6.2065 GiB、Cascade 环境 6.0764 GiB、DEIM 环境 6.0175 GiB、根目录 Torch wheel 3.0483 GiB、预训练权重约 1.6107 GiB。这里存在跨目录硬链接，不能把目录逻辑大小当释放量。

下面按互斥类别归入文件身份，合计为项目 70.97 GiB：

| 类别 | 去重分配 GiB |
|---|---:|
| 数据集、原始 ZIP、数据视图/标注 | 34.9503 |
| 三个项目内环境 | 13.0757 |
| 模型权重、checkpoint、其他 PT 文件 | 17.9279 |
| 非数据集 ZIP、wheel、partial | 3.5005 |
| 其他运行产物 | 1.4640 |
| 源码、文档及其他 | 0.0495 |

### 2.2 方法与限制

- 有效清单覆盖项目、`fusion`、pip/Torch/HuggingFace/Conda 相关缓存根，共 **213,615 文件**，其中项目 138,842 文件；有效遍历用时 **27.734 秒**。未进行并发扫描。
- 读取元数据，不批量读取模型/数据内容。以 `os.stat` 的 device/inode 和 nlink 识别 NTFS 硬链接；用 `GetFileInformationByHandleEx(FileStandardInfo)` 取得分配大小；不跟随 reparse point。
- 有效清单内零访问错误、零分配查询失败、零 reparse point，未见 compressed/sparse 属性。该结论仅覆盖列出的根。
- 首次综合 PowerShell 查询超时；首次元数据遍历又遇到 Windows `DirEntry.stat` 文件 ID 全零问题。已串行修正并保留原证据；**只用 `windows_inventory_v2.json.gz` 的分配/身份数据**，不用首次 `windows_inventory.json.gz` 的错误分配结果。
- 预计释放量按候选集合覆盖的硬链接数等于 nlink 时计入，保留外部链接的 payload 不计入。文件系统目录/MFT/日志等开销与系统并发写入不在释放估算内；小文件回收和实际 `df` 增量不保证逐字节相等。
- 在运行中的文件可能增长；这是时点清单，不是冻结磁盘快照。保留 15–20 GiB 系统/操作余量的建议用于抵御这类偏差。
- 大文件只核对已有哈希记录、大小或 ZIP central directory。新做完整 SHA 的仅两个 Windows 小型传输 ZIP（合计约 186 MB）及 Mac 上一个对应 ZIP，没有批量哈希数据集或 checkpoint。

### 2.3 Mac 基础确认

`df -k`：总量 1,948,455,240 KiB，已用 748,272,388 KiB，可用 **1,169,951,632 KiB（1,115.75 GiB，约 1.09 TiB）**。APFS 共享容器口径下已用与可用不必等于该行总量。只针对候选的已知位置/manifest 核查，不开展全局查重或目录大小扫描。

## 3. 必须保留的依赖与硬链接纠偏

### 3.1 环境结论：四个均保留

| 环境绝对路径 | 逻辑 / 路径内去重分配 GiB | 依赖依据 |
|---|---:|---|
| `C:/Users/96451/projects/mmd/.r11-envs/deim` | 6.0175 / 6.0855 | R15 活跃 DEIMv2；R18 C2 备用路径；Torch 2.7.1+cu128、torchvision 0.22.1+cu128、transformers 4.51.3。 |
| `C:/Users/96451/projects/mmd/.r12-envs/rfdetr` | 6.2065 / 6.2799 | RF 导出/历史恢复/正式推理；同 Torch/torchvision，transformers 5.20.2，与 DEIM 并非相同完整依赖集。 |
| `C:/Users/96451/projects/mmd/.r18-envs/cascade` | 6.0764 / 6.1399 | R18 已批准环境；同 Torch/torchvision，mmcv-lite 2.1.0、mmengine 0.10.7、numpy 1.26.4。 |
| `C:/Users/96451/.conda/envs/fusion` | 5.5555 / 5.6598 | CPU 评分及全部三个 venv 的基础解释器。其 Torch 为 2.12.0.dev20260408+cu128、torchvision 0.27.0.dev20260407+cu128。 |

`pyvenv.cfg` 与实际进程链共同确认：R15 PowerShell PID 32452 → venv Python 启动 PID 36256 → `fusion/python.exe` PID 34960 及其 workers。不能因为底层进程显示 fusion 就认定其闲置，或按“只做 CPU”删掉其基础环境。R18 launcher PID 22424；任务查询中 R15/R18 均 Running，而应用状态分别是 R15 `running/deimv2-large-1400-train` 与 R18 `waiting/upstream`、`A: wait`。

### 3.2 实际共享关系

| 关系 | 已共享分配字节 | 对释放估算的影响 |
|---|---:|---|
| DEIM ↔ RF 环境 | 5,829,935,120，11,277 个文件身份 | 单删 RF 环境仅约 913,039,032 字节独占部分；单删 DEIM 仅约 704,316,896 字节，且二者均为 A。不能声称可回收两个 6 GiB。 |
| Train2000 RGB ↔ RF 数据视图 | 6,337,347,584，2,000 个文件身份 | `runs/data/mmd-r12-rf` 几乎全是共享图片；单独删视图仅约 4,104,192 字节并会破坏任务依赖。 |
| RF Large run ↔ R15 delivery | 3,177,844,736，13 个文件身份 | 单删 delivery 只释放约 55.5 MB 独占内容；两处合计逻辑约 5.97 GiB，合并去重实际约 3.01 GiB。 |
| Conda pkgs ↔ fusion | 87,048,328 | 缓存整体分配约 1.2944 GiB，理论独占部分约 1.2134 GiB；不是全额可回收且未获准清理。 |

Cascade 自身 Torch 目前独立；本轮不提出在线重建环境硬链接。既有安装分离、授权身份与正在运行的解释器优先于进一步去重。

### 3.3 A 类保护范围

详见 JSON A01–A14，以下为执行决策要点：

- R15 当前 DEIM run、完整 job 与 RF Large run/delivery，R15 两个当前准入 Smoke、全部 checkpoints、Final/Best、native、候选、报告和恢复元数据。
- `runs/ops/r18-approved.json`、其 **1,983 个绑定路径**及传递依赖；R18 jobs/preparation/source、审批/调度/互斥/恢复文件。B/C 释放提案与这些绑定路径交集为零。
- `datasets/Train2000`、`datasets/Test1000`、`runs/data`、`.e02-split`、原始标签和现有 split/COCO manifests。
- **`datasets/Test1000.zip` 保留。** [r14_v09_submission.py:59](../r14_v09_submission.py#L59) 显式使用此路径；已有解压目录与 Mac 副本不解除正式交付依赖。
- 正式 fusion 配方、候选池、提交产物、V09 身份与 [MMD_R14_assets.json](MMD_R14_assets.json) 关联结果、历史负结果和诊断证据。除明确提案项外全部保留。
- 根目录 Torch/torchvision 离线 wheel 保留；R18 已核验官方 SHA，Mac 未确认对应 wheel，网络下载曾受阻。只提案删 pip 中独立的冗余 body。
- 固定源码包/源码树保留，如 `DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip`、`external/DEIM`、`runs/ops/r15-research/deimv2`、`external/mmdetection-r18`。R11 setup 有显式 ZIP/哈希契约；未找到值得以重建风险交换的“大量冗余源码”。

**RF Large 延后机会，不计入当前总数：** Mac 已有标准化路径下 1,323 文件的完整 delivery，当前存在性/大小全通过且已有先前完整验收；但 R18 正在依赖其全部索引。R18 终态后再审查 run-only 额外文件及未来依赖，两个 Windows 别名合计理论释放 **3,233,388,176 字节（3.0113 GiB）**。当前仍为 A，不能与两目录大小重复相加。

## 4. B/C/D 清单与备份置信度

本节为可读摘要。表中 `W/` 精确展开为 `C:/Users/96451/projects/mmd/`，完整绝对路径和原始字节均在 JSON。逻辑/释放列显示 GiB，四位小数会掩盖簇大小差异。

### 4.1 B：低风险直接清理提案，合计 3.2556 GiB

| ID | 精确对象 | 逻辑 / 预计释放 GiB | 依据、风险与恢复 |
|---|---|---:|---|
| B01 | `C:/Users/96451/AppData/Local/pip/Cache/http-v2/e/4/c/1/c/e4c1c3d458d390a2af21e13d54a4efade7121849028f26cfa96b630b.body` | 3.0483 / 3.0483 | 与保留的根目录 Torch wheel 同大小、全部 11,024 ZIP 目录记录相同，nlink=1；根目录 wheel 有官方 SHA 验收。仅失去下载缓存；通过保留 wheel 离线恢复。未声称本轮逐字节比对两个大文件。 |
| B02 | `W/runs/ops/r15-preparation/windows-download-interrupted.partial` | 0.0339 / 0.0339 | [R15 admission](MMD_R15_admission.md) 已记录中断下载被完整核验 RF 权重替代；不是恢复 checkpoint。失败日志保留。 |
| B03 | `W/runs/val/mmd-r14-astra-artifacts.zip` | 0.1083 / 0.1083 | Windows 新 SHA 与 Mac 既有验收 SHA 相同；Mac 167 个 manifest 文件全部存在且大小吻合，Windows 解包产物保留。Mac 保存的是完整提取资产，不能称原 ZIP 本体仍在。必要时从资产重新打包。 |
| B04 | `W/runs/val/mmd-r16-astra/evidence.zip` | 0.0651 / 0.0652 | Mac 同路径原 ZIP 新 SHA 完全一致；84 个提取文件存在/大小及既有验收均通过。可从 Mac 原样恢复。 |

B03 Windows SHA：`cd4d64929f699682877b373fd8655dd41074c972c7221f3c8717ca38a206f5eb`。

B04 两机 ZIP SHA：`d8b54fa89fd242d82622e35b54dae67a2823537ace8c28843fdb65a00258c994`。

### 4.2 C：人工确认、归档验收后才释放，合计 15.1999 GiB

| ID | 精确对象（W 下） | 逻辑 / 预计释放 GiB | 当前备份与依赖 |
|---|---|---:|---|
| C01 | `datasets/Train2000.zip` | 11.7563 / 11.7563 | `/Users/hualaiwu/Downloads/Train2000.zip` 已在 Mac；同大小、全部 8,004 ZIP 目录记录一致。R15/R18 当前读提取数据。完整性确认后可释放 Windows 原 ZIP；历史数据准备需要时恢复原路径。 |
| C02 | `runs/rgbdt/mmd-r12-rf-M-1024-b2-a8-20261127-221714-smoke` | 0.9010 / 0.9010 | 历史 RF Medium 准入，正式模型保留；未确认 Mac 对应路径有完整训练权重。 |
| C03 | `runs/rgbdt/mmd-r12-deim-L-1024-b2-20261127-205630-smoke` | 0.4673 / 0.4673 | 被 R12 历史准入/恢复链引用；应归档整个目录和依赖 manifest，不能仅因有正式模型而删除。 |
| C04 | `runs/rgbdt/mmd-r10-rtdetr-full-20261127-080316-smoke` | 0.3682 / 0.3682 | 历史 RT full Smoke；正式 R10 保留，Mac 权重副本未确认。 |
| C05 | `runs/rgbdt/mmd-r7-rtdetr-20261126-100654-smoke` | 0.3682 / 0.3682 | 历史 RT Smoke；正式 R7 保留，完整归档前需复核旧准入引用。 |
| C06 | `runs/rgbdt/mmd-r7-rtdetr-20261125-215359-smoke` | 0.3682 / 0.3682 | 更早 RT Smoke；旧完成/恢复状态仍需人工终审，不凭目录名认定无用。 |
| C07 | `runs/rgbdt/mmd-r6-p0-20261125-124253` | 0.2492 / 0.2492 | R6 对照负结果，R14 索引显式引用 best/last；有长期研究价值。 |
| C08 | `runs/rgbdt/mmd-r6-p3-20261125-124253` | 0.2492 / 0.2492 | R6 处理组负结果，R14 索引显式引用 best/last；与 P0 配对保存。 |
| C09 | `weights/pretrained/rfdetr/rf-detr-small.pth`、`weights/pretrained/deim/deim_s_coco.pth`、`weights/pretrained/deim/deim_m_coco.pth` | 0.4722 / 0.4722 | 已登记的历史备用初始化；当前 R15/R18 使用其他权重。完整 Mac 副本未验收；注册表、官方来源和哈希保留，使用这些变体前恢复精确路径。 |

**C01 证据边界：** ZIP directory 校验包括名称、文件大小、压缩大小、CRC、压缩方式；这证明归档目录元数据一致，不等于本轮验证每个 payload。Mac 历史 R11 记录的源 SHA 为 `791d84337b8cc2e6428c36db895570cc846f9937cb451cd5ae2ca42527954116`。释放前使用可靠既有传输证明或后续获准的定向完整校验完成验收；本轮不重新读取 11.76 GiB payload。Test ZIP 的 3,003 目录记录也与 Mac 一致，但其生产引用使它仍为 A。

**C02–C08 共同条件：** Mac 同名路径未找到相应完整权重，不代表全球搜索过 Mac。后续归档应包含完整 run、日志/配置/种子/源码身份/恢复状态及依赖 manifest；外部 job logs、评分、原始候选和负结果继续保存。C07/C08 在公开索引的四个 checkpoint 引用已写入 JSON，归档后需保持身份和精确路径可恢复。它们只改变常驻位置，不是销毁研究资产的提案。

**不能用 Smoke 证据包代替训练权重备份：** 当前 R15 RF/DEIM Smoke 的 Mac manifest 不含 `last.pth`/`last.ckpt` 等 checkpoint payload。因此当前 R15 Smoke 全部 A；没有纳入本表。

### 4.3 C10/D01：保留，释放提案为零

| ID | 绝对路径 | 逻辑 GiB | 判定 |
|---|---|---:|---|
| C10 | `C:/Users/96451/.conda/pkgs` | 1.2768 | 共享包缓存，独占分配理论约 1,302,837,064 字节；所有权、离线恢复需要尚未解决，人工审查项，不计直接/归档收益。 |
| D01 | `C:/Users/96451/.cache/huggingface` | 1.1310 | 主要是两个 CLIP revision/格式，不能凭 `.bin`/`.safetensors` 名称推断重复无用。使用者未证实，保留。 |

未证实有可整环境清理的“废弃环境”。不提出全局 pip/Conda/HuggingFace cache clean，也不把小型临时文件、失败日志或低分实验整体列为垃圾。

## 5. 容量预算：当前与后续任务

### 5.1 R15 剩余：规划 2 GiB

实际 DEIMv2 完整 checkpoint 为 **521,382,850 字节（0.4856 GiB）**。采样已有 `best`、`epoch025`、`epoch050`、`last`；新增 `epoch075`/`epoch100` 约 0.9712 GiB，原子写入额外一个完整文件约 0.4856 GiB。加 Final/Best 候选、native post、评分和日志，取 **2 GiB** 规划值。

[r15_deimv2.py:434–438](../r15_deimv2.py#L434)、[539–544](../r15_deimv2.py#L539) 给出写入及保留策略；[r15_artifacts.py](../r15_artifacts.py) 的交付 checkpoint 使用硬链接，不另计一整套复制。该预算以现有配置和本次成功完成为前提，不包含额外重训/打包副本。

### 5.2 R18 Cascade：必须计入每两轮验证快照

实际 CPU probe 的完整 model+SGD checkpoint 为 **552,984,203 字节（0.5150 GiB）**，无 EMA。probe 缩小图像/proposal，并未换模型参数结构，因此可用于 checkpoint 数量级估算；正式 CUDA 文件仍可能有小幅差异。

[r18_cascade.py:485–508](../r18_cascade.py#L485) 的真实保存顺序：每轮写 `last`；验证轮硬链接 `validation-epochNNN.pth`；必要时另写 Best；再原子替换 `last`；里程碑再链接这个新 `last`。因此验证旧文件身份留下，不能误以为都随 `last` 被覆盖。

| 内容 | 不同持久 payload 数 | 估算 GiB |
|---|---:|---:|
| 正式 48 轮：24 个 validation、4 个 milestone、1 个 Best | 29 | 14.94 |
| Smoke2：validation、Best、last | 3 | 1.55 |
| 单次 checkpoint 原子写入临时额外空间 | 1 | 0.515 |
| **checkpoint 合计峰值规划** | **33** | **17.00** |

正式 `epoch048/last/final` 共享一个身份，已包含在 4 个 milestone 中；不另计。Best 与同轮其他文件即使内容类似也是单独保存，不能自动扣重。

### 5.3 H600 导出是最大不确定项

[export 实现](../r18_cascade.py#L299) 每次保留：`native-final.json.gz`、raw `candidates.json.gz`、`fusion-candidates.json.gz`、未压缩 `native-detections.json`、score/report。每图上限分别为 native 100、raw 12,000、fusion 1,000 行；raw 不是最终每图 100 框。

正式验证 24 次 + Smoke2 验证 1 次 + Final/Best 各 1 次 = **27 组 H600 导出**，另有 24 图 preview 及最终评分输出。小型 CPU probe 的单图/64 proposals 压缩率不能外推全尺寸 1,000 proposals。

下表是**假设敏感性分析，不是已测导出均值**。每组体积包含该次所有导出文件，另给 preview、评分、日志/其他增长 **1.5 GiB** 余量：

`R18 增量峰值 ≈ 33 × 0.5150067 + 27 × 每组导出 GiB + 1.5`

| 每组 H600 导出假设 GiB | R18 增量峰值 GiB | 再扣 R15 2 GiB 后的现有余量 GiB |
|---:|---:|---:|
| 0.10 | 21.20 | 32.11 |
| 0.25 | 25.25 | 28.06 |
| 0.40 | 29.30 | 24.01 |
| 1.25：行数上限/近未压缩压力场景 | 52.25 | 1.06 |

1.25 GiB 的压力取值：raw `600×12,000` 行、fusion `600×1,000` 行、native `600×100` 行，按每个归一化 JSON 行约 160 字节保守包络，加未压缩 COCO JSON/报告后向上取整；假设 gzip 几乎不带来收益。它是有限数值、现有序列化格式下的规划压力值，不是针对任意异常数据或重试次数的严格数学上界。

**操作建议：** 当前按 22–30 GiB 增量规划足以继续已批准的链路，不据此改保存策略。R18 首次正常全 H600 导出产生后，利用其既有文件元数据校准余量；每组平均约 0.73 GiB 时，当前空间在扣 R15 和基础开销后会逼近建议的 15 GiB 底线。此处仅给容量观察条件，没有增加或修改训练 gate。

### 5.4 条件 C2-A 路径

[R18 launcher](../run_mmd_r18_windows.ps1#L178) 在 Cascade Smoke 失败并符合回退条件时走 C2，不是 Cascade 完整48轮之后再必跑 C2。C2 使用 [r17_astra_deim.py:339–341](../r17_astra_deim.py#L339) 的 epoch010/020/last，约 `3×0.4856 GiB`，另有 Smoke last、原子写入、parent 检查和 Final/native 候选。

计入已失败 Cascade Smoke 残留，规划 **5–7 GiB** 的 R18 分支余量较宽裕。不能把 Cascade full 与 C2 full 的预算强制相加，也不能因为有 C2 而删掉 Cascade 失败证据。回退是否执行仍由现有批准条件决定。

### 5.5 后续 Train2000 / RGB+IR

Train2000 提取数据已占约 12.19 GiB，包含现有三模态数据；从 Train1400 切换到同一数据源的 2000 图不意味着再增加一套数据，也不按图数同比放大模型 checkpoint。新的导出图数、额外缓存、格式转换则应另算。

| 后续场景 | 增量规划 | 容量判断 |
|---|---:|---|
| 一次 DEIM/RF 类 Train2000，复用现有环境/数据，有限里程碑保留 | 6–10 GiB | 当前链路后约余 24–32 GiB；多数规划情形够用，上端预算叠加可能低于 15 GiB 底线，应结合实际余量决定。 |
| 2–3 个独立模型/种子连续训练并全部常驻 | 12–30 GiB | 不宜只凭当前 55.3 GiB 承诺。B+C 归档释放后，链路结束约余 42.47–50.57 GiB，明显更适合连续工作。 |
| 再开一个同保留策略的 Cascade | 22–30 GiB | 当前链路结束后基本会吃掉大部分余量；先归档历史资产更合适。 |
| 新 RGB+IR 双流研究 | 暂按 run 10–25 GiB，独立 CUDA 环境/安装缓存再留 6–12 GiB | 架构、优化器、保留策略未冻结，只能给情景值。两路分支通常增加参数/优化器状态，但不简单按数据集容量翻倍；若需生成新配准/缓存数据还要额外预算。当前无法无条件保证。 |

6–10 GiB 是参考当前 DEIM/RF 的完整权重、有限保存点、Smoke、原子临时文件与导出留出的规划额度，不是已批准的新 Train2000 配方。新双流结构也不能假定与当前训练相同的硬链接或压缩收益。

## 6. 分阶段建议与准确收益

| 提案组 | 预计释放字节 | GiB | 是否在当前收益合计中 |
|---|---:|---:|---|
| B01–B04 直接清理 | 3,495,698,432 | 3.2556 | 是 |
| C01 已有 Mac ZIP，完整性确认后释放 | 12,623,233,024 | 11.7563 | 是，属于归档流程而非 B |
| C02–C09 新增完整归档后释放 | 3,697,541,080 | 3.4436 | 是 |
| **合计** | **19,816,472,536** | **18.4555** | **互斥路径/文件身份已核对** |
| C10 Conda 缓存理论独占部分 | 1,302,837,064 | 1.2134 | 否，仅人工审查 |
| R18 完结后 RF Large 两处合并机会 | 3,233,388,176 | 3.0113 | 否，当前 A |

1. **现在：维持已批准 R15→R18 的环境和产物连续性。** 当前没有已证实的 R15 空间阻断。证据足以交付，无需进一步全盘扫描。
2. **下一次人工批准释放空间时：优先审议 B01–B04。** 精确对象合计 3.26 GiB；B01 占绝大部分，根目录官方离线 wheel 保留。
3. **为后续 Train2000 作准备：优先完成 C01 现有副本验收，再安排 C02–C09 长期归档。** C01 不必先传一个同大小 ZIP 去 Mac；先利用现有副本与历史验收证据。历史模型应归档完整证据，不只留评分摘要。
4. **建议始终保有 15 GiB 可用底线，20 GiB 更舒适。** 这是容量规划建议，不是已存在的系统自动停止阈值。新任务开始前，以“本任务预计峰值 + 15–20 GiB”作为空间准备目标。
5. **R18 规划目标：** 在 handoff 时约 45 GiB（30+15）较合适；当前还需覆盖 R15 收尾，约 47 GiB，现有 55.3 GiB 满足。若要覆盖上述 52.25 GiB 压力情形并保有 15 GiB 底线，当前需要约 **70 GiB**；B+C 静态释放后的 73.76 GiB 可覆盖该情景，但约 20 GiB 余量仍接近边缘。

Windows 作为训练/推理执行节点，优先常驻活跃环境、官方离线安装、当前模型/数据与必要恢复链；Mac 承担历史完整模型、负实验和研究资产长期归档。这个分工无需在本轮实施任何转移。

## 7. 证据索引与未解决项

原始审计证据仅存于已忽略目录 `runs/ops/storage-audit-20261129/`，不将运行清单、数据/权重/环境纳入 Git：

| 文件 | 用途 |
|---|---|
| `windows_inventory_v2.json.gz` | 权威元数据、分配大小、文件身份、nlink、属性；首次同名无 v2 清单的分配结果无效。 |
| `storage_summary.json`、`hardlink_summary.json` | 目录总量与共享/独占释放口径。 |
| `windows_status.json` | 初始磁盘、R15 第66轮、R18 等待状态、完整 1,983 项授权绑定索引。 |
| `windows_targeted.json` | pyvenv/包版本、ZIP 目录签名、官方 wheel 验收、manifest、计划任务状态。 |
| `windows_closure.json` | 收口磁盘/进程/任务应用状态、选定旧 run 元数据、两份 Windows ZIP 新 SHA。 |
| `targeted_backup_checks.json` | R14/R16/RF Mac manifest 对应资产检查及 SHA 范围。 |
| `dataset_archive_backup_metadata.json` | 两个数据 ZIP 的 Mac/Windows 大小和全部 central-directory 元数据匹配。 |
| `weight_backup_metadata.json` | 选定 Windows checkpoint 的 Mac 对应位置存在性/大小，非全局 Mac 搜索。 |
| `build_deliverables.py` | 从既有清单构建 JSON、检查候选与 R18 授权路径交集；无远程修改动作。 |

尚未解决但不妨碍本次交付：全尺寸 Cascade 导出体积；C01 payload 的最终归档完整性证明；C02–C09 的完整 Mac 权重归档；共享缓存所有权/旧 Smoke 精确重放依赖；范围外磁盘用量。这些均已反映为预算不确定性、C/D 分级或后续条件，没有据此虚增可释放空间。

本报告与 JSON 是提案文件，不附执行清理命令。所有原有未提交工作保留，本轮未提交或推送 Git。
