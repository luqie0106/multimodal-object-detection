# MMD R24 图像感知精修：工程实现与 Claude 执行交接

日期：2026-11-30（Asia/Tokyo）。当前正式最佳 V10 57.5%；固定 H600 58.4621190008%。R23 已结案。本文件提供执行方案，不重新开展架构研究。Codex 负责本地实现与 CPU 验收；Claude 负责 Windows 同步、资源核查、CUDA Smoke、逐项正式运行、增量结果拉回、工程修复与恢复。本轮不自动提交比赛、不生成 V12、不访问 Test1000。

## 1. 修改文件与实现归属

| 新增文件 | 职责 |
|---|---|
| `mmd_r24.json` | A/B 共用冻结配置、数据入口、权重路径、预算 |
| `r24_data.py` | 复用真实 WBF trace、固定九选项、合成组/负例、场景内部分割、RGB身份与固定预算 Oracle |
| `r24_model.py` | 冻结 ResNet18、共享 RGB crop/RoIAlign、分片特征缓存、A/B 头与无 GT 精修函数 |
| `r24_refine.py` | 来源快照、逐项训练→推理→评分、恢复、进度/汇总、矩阵末尾统计、条件性 B 与固定 seed 复验 |
| `run_mmd_r24_windows.ps1` | Windows 计划任务、共享 GPU 锁、分离日志、状态与退出码 |
| `tests/test_r24_refine.py` | CPU 合同与串行故障回归，兼容 unittest，无需安装 pytest |
| `tests/r24_cpu_smoke.py` | 显式官方预训练权重的 CPU 结构集成测试；不是性能实验 |
| 本文件 | 精确交接与边界 |

未改 V10 配方、生产源码、评分器、历史实验或其他已有工作区改动。`runs/`、`weights/`、`.pt/.pth` 已被现有 `.gitignore` 排除，无需增加重复规则。

直接依赖现有 `e05_competition_eval`、`r9_cpu.util`、`postproc_eval`、R14 公共资产加载器、`r15_score`、`r23_claude_oracle.fuse_track/emit`、`r4b_evaluate`、`r9_validate_cpu` 和 `r5a_windows_process.ps1`。没有导入设置 CUDA=-1 的旧研究模块到 GPU 特征/训练进程；旧模块仅在独立 CPU prepare/finalize 子进程使用。

## 2. 已完成的本地验收与实际限制

本地环境：Python 3.10.20、torch 2.1.2、torchvision 0.16.2，沿用 fusion，不安装依赖。

- 11 项 CPU 回归通过：真实家族预算、场景隔离、负例、坐标往返、跨场景打乱、A/B 全模式形状、identity并列、B边界约束、冻结骨干/有限梯度、评分失败阻断下一模型、已完成训练复用。
- 真实 RGB/候选的微型 CPU 集成：A/B 各两轮、100 次更新，完成 checkpoint 保存恢复、预测、统一评分及结果文件。完整 H600 identity 另行回放，SHA256 为 `4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e`，mAP=58.4621190008%。
- 首次集成发现本地 torch 2.1 的 `mmap=True` 要求字符串文件名，已作根因修复；原失败日志保留。
- 用户提供官方权重后，集成测试改用**真实ResNet18 IMAGENET1K_V1**，完整SHA校验、strict=True加载后重跑A/B。微型训练只验代码与生命周期，不作为CUDA准入或视觉收益证据。单元测试的随机骨干仅是冻结/梯度合同fixture；正式CLI没有随机权重降级或自动下载。
- 本地记录位于 `runs/val/mmd-r24-local-check/`，真实权重最终记录为 `cpu-smoke-pretrained-final/cpu_smoke.json`；早期随机结构Smoke及失败均保留。这些微型预测不属于完整R24成绩，不提交、不择优。
- 本机无 PowerShell，因此 Windows 脚本只完成静态审查，**没有宣称 PowerShell、Windows 或 CUDA 已验收**。Claude 必须执行下文原机语法解析与 Smoke。

复核命令（Mac）：

```bash
PYTHONPATH=. /Users/hualaiwu/.conda/envs/fusion/bin/python tests/test_r24_refine.py
/Users/hualaiwu/.conda/envs/fusion/bin/python -m py_compile r24_data.py r24_model.py r24_refine.py
```

## 3. 架构与数据的冻结契约

### A 与 B

A：ResNet18 eval/no_grad，stride8，候选并集外扩20%的共享原分辨率RGB crop→224×224，aligned RoIAlign 7×7。128通道以固定分组均值降为32通道（不是未训练随机投影），保留二维网格，128维 MLP 输出十个IoU阈值概率。均值质量选坐标，ties取选项0。每簇原WBF框+最多8个真实成员；五家族 Y/R/D/F/W 各最多2个，先各保留最高加权分，再按加权分补齐，稳定索引破并列。

B：同一冻结骨干stride4，原框20%上下文，四条边的二维窄带RoIAlign 4×16，轻量共享卷积+MLP，最后层零初始化。四边单步 `tanh×.10×.5×原宽/高`，裁剪图内，退化回原框。独立对 V10，不读 A 输出，无质量门控、排序、多模态或集合联合模块。

固定通道均值压缩是为不可变缓存作的最小实现选择，可能损失部分判别信息；若本轮负向，只能否定此具体特征/头组合，不能外推所有二维视觉方法无效。B损失按样本数归一化，正例SmoothL1+GIoU，负例零位移SmoothL1。

两者的正式模式映射：`Identity`、`G`、`I`、`GI`（G+I 主用例）、`GI-shuffle`。G 使用20维相对坐标/尺寸/固定类别几何；I只用空间视觉特征；GI拼接。没有合成不可靠的来源分数/家族支持作为可学习输入。

### 训练与评估

- Train1400 按既有2000图场景索引分约80/20内部训练/验证，seed23；按内部验证loss选择10轮内最佳checkpoint。**本实现不做全1400重拟合**，避免额外训练和第二选择环节；结果报告实际训练/验证组数。H600不进入训练、选轮、门控、k、预算或扰动选择。
- 每GT生成12个Laplace扰动备选+非完美锚框，固定尺度混合 .004/.02/.06/.2、clip .3，取8个备选，加identity共9个。标签始终相对预先绑定同类GT，identity不放完美GT。
- 每三个正例组加一个负例组，逐图向上取整保证至少25%：错类、背景、弱重叠循环。错类需对全部选项核对同类IoU<.1；弱重叠无法合法生成时以明确记录的背景取代。A负例学习低质量；B弱/错/背景学习零残差。没有仅训练正例却盲目修正背景的旧探针缺陷。
- H600输入仅为固定V10 top100和真实WBF簇。推理函数不接收GT，原类别、分数、簇索引、框数和顺序逐值保留；不重跑NMS/WBF、删除/增加框或重取top100。identity直接复制冻结文件，精确哈希验收。
- 合成候选不等于真实检测器簇；没有训练检测器OOF。历史Train1400/H600跨场景交叠在数据manifest披露，不能称全新盲集。数据构造/选轮仅用内部训练数据，但架构设计受历史H600研究启发，历史选择偏差仍在。
- shuffle分别在训练、内部验证、H600分区内选择同类同尺寸段的跨场景donor，整组选项视觉一起转移。稀疏时只扩大尺寸桶，不跨类别/分区；仍无donor就报错。A不足9个选项的缓存视觉以最后一个补齐，mask排除填充选项；组级donor搬移不读取GT。donor哈希和扩大桶计数均保存。
- RGB由PIL转RGB，不是BGR；IR/Depth不读。原图/crop/RoI坐标显式保存并检查<1像素往返误差。

### 仅一次固定预算 Oracle

prepare 只补固定9选项预算相对完整成员的Oracle保留诊断：原WBF框绑定同类GT，不改原分数/top100。保存预算坐标mAP、完整/预算可改善组数与累计IoU改进保留率，不保存可提交的GT精修结果。它不调预算、不重跑R23 Oracle阶梯。Smoke使用小范围数据，不能拿其Oracle或AP调正式配置。

本地完整CPU准备验收已通过：1400/600图；内部训练11292组、验证3064组、H600 60000组，三个分区跨场景同类同尺寸donor均可构造，无需扩大尺寸桶；历史Train1400/H600共享232个场景，已披露。固定预算GT诊断mAP **64.3226328%**，累计IoU可改进保留率 **.76158747**，不是学习器成绩。原WBF框完全不重叠同类GT时严格保留identity；最初预算诊断发现该边界计数问题，已修复并保留原记录，采用 `runs/val/mmd-r24-local-full-check-corrected/` 与对应cache的最终验收，退出0。

## 4. 同步：一次生成精确清单，使用现有增量工具

在Mac项目根执行以下命令，不同步整个运行目录或检测器权重：

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python r24_refine.py delivery \
  --config mmd_r24.json --output runs/ops/mmd-r24-delivery --device cpu
/Users/hualaiwu/.conda/envs/fusion/bin/python - <<'PY'
import json, subprocess, sys
from pathlib import Path
d=json.loads(Path('runs/ops/mmd-r24-delivery/push.json').read_bytes())
args=[sys.executable,'sync_windows.py','push']
for name in d['files']:
    args.extend(['--file',name])
subprocess.run(args,check=True)
PY
```

`push.json`含实际源码依赖闭包（包括运行会触及的旧公共helper及本地包）、配置、测试、交接文档和冻结H600参考预测，每项有SHA256。增量同步仅传变化文件。列表不含新的训练权重、Train/Test数据或大候选缓存；`required_existing_assets`列出Windows本来应有的公共资产身份。W 的额外实际入口为：

`runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/best/{report.json,candidates.json.gz}`，候选SHA256必须为 `4e393319ed3d4b1c8a0cdc970e9ee5812fd7a94f4e446bc3dbd5099820d54fb7`。prepare从原始报告与冻结配方交叉核验。

如果本轮会覆盖其他任务正在使用的共享helper，先让Claude核对相关任务是否已结束；不对活跃检测器任务热替换源码。R24自己的进程从不可变源码快照执行，后续根因修复创建新revision，旧快照与日志保留。

## 5. Windows环境、权重和GPU资源检查

Windows根：`C:/Users/96451/projects/mmd`。Python默认：`C:/Users/96451/.conda/envs/fusion/python.exe`。使用既有torch/torchvision/numpy/Pillow/scipy/scikit-learn/ensemble-boxes/filelock，无需另建环境。正式目标环境沿用现有2.7.1+cu128/torchvision0.22.1；本地也在2.1.2/0.16.2验过CPU接口。若实际版本不同，保存版本后先Smoke，不为对齐版本盲目安装或升级。

在Windows的PowerShell执行（可经SSH，不启动工作负载）：

```powershell
Set-Location C:/Users/96451/projects/mmd
$py='C:/Users/96451/.conda/envs/fusion/python.exe'
& $py -c "import torch,torchvision,numpy,PIL,scipy,sklearn,ensemble_boxes,filelock; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'NO CUDA')"
$parseErrors=$null
[void][Management.Automation.Language.Parser]::ParseFile((Resolve-Path run_mmd_r24_windows.ps1),[ref]$null,[ref]$parseErrors)
if($parseErrors){throw ($parseErrors | Out-String)}
$env:PYTHONPATH=(Get-Location).Path
& $py tests/test_r24_refine.py
if($LASTEXITCODE){throw 'R24 CPU tests failed'}
nvidia-smi
```

骨干固定为 torchvision ResNet18 ImageNet1K V1，官方URL：

`https://download.pytorch.org/models/resnet18-f37072fd.pth`

用户已下载并完成Windows传输，无需下载或再次同步：

- Mac：`~/Downloads/resnet18-f37072fd.pth`。
- Windows：`C:/Users/96451/projects/mmd/resnet18-f37072fd.pth`。
- 配置 `weight_path` 为项目根相对路径 `resnet18-f37072fd.pth`。
- 完整SHA256：`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。

Codex已在Mac重算上述完整SHA一致。Claude接手仅核验Windows文件；正式加载必须完整SHA一致、strict=True，不搜索/替换骨干，不自动下载、不使用随机初始化兜底。

```powershell
& $py -c "from pathlib import Path; import hashlib; p=Path('resnet18-f37072fd.pth'); h=hashlib.sha256(p.read_bytes()).hexdigest(); assert h=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec',h; print(h)"
if($LASTEXITCODE){throw 'Official ResNet18 weight check failed'}
```

来源/完整哈希/实际torchvision版本存入feature index及阶段依赖身份。代码许可与预训练数据条款分开记录；仅作已授权本地研究，正式提交携带精修/骨干权重的规则仍待用户确认。`delivery`只记录已有权重路径/来源，不将该文件加入源码推送列表。

GPU必须无其他计算任务；禁止抢占/停止Cascade或其他训练。启动器共享 `Local\MMD-R5A-GPU` mutex，并对nvidia-smi计算PID查询失败/非空报错；WDDM若给出不可靠PID，Claude须核对真实资源原因，不能直接删锁或跳过检查。

## 6. 精确执行顺序与SSH启动命令

以下每个Start立即返回状态/日志路径，计划任务在SSH断开后继续。执行主体不向SSH终端流式输出进度。Claude读取退出码后推进，不需用户夜间调度。

### 6.1 A：准备→原机Smoke→正式串行矩阵

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase prepare -Arch A -Device cpu -Output runs/val/mmd-r24-a -Config mmd_r24.json'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Status -Phase prepare -Output runs/val/mmd-r24-a'
```

prepare成功退出0后：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase smoke -Arch A -Device cuda -Output runs/val/mmd-r24-a -Config mmd_r24.json'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Status -Phase smoke -Output runs/val/mmd-r24-a'
```

Smoke验收和吞吐外推通过后，启动一次正式任务，整矩阵自动串行，允许一个固定seed复验：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase run -Arch A -Device cuda -Output runs/val/mmd-r24-a -Config mmd_r24.json -AllowConfirm'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Status -Phase run -Output runs/val/mmd-r24-a'
```

正式顺序写在实际Python执行器中，不是口头约定：

`Identity评分 → 共享冻结特征缓存 → G训练/权重/推理/评分/记录 → I同流程 → GI同流程 → GI-shuffle同流程 → 跨对照统计/决策 → 条件性GI seed24复验`。

每项评分完成前不会启动下一项训练。训练成功但推理或评分失败时，整个run非零退出；重启同一run只恢复当前未完成步骤，不跳到下一模型。不根据中间H600分数更改后续冻结参数。

### 6.2 B：只在A最终固定判据允许时执行

读取 `runs/val/mmd-r24-a/statistics.json`。`eligible_B=true` 才可按以下流程执行。冻结实现将“离散预算受限”具体化为累计IoU可改进保留率<.8；或A未准入但GI相对V10正向且视觉相对shuffle区间下界>0。该.8是事前资源选择阈值，不是能力上界。A已获准复验时先复验A，不直接联用B。

若 `eligible_B=false`，当前条件性执行停止，保留B实现；不能因B未执行宣称B无效。用户若今后明确分配独立B预算，需另记录授权与固定执行决定，不伪造A统计字段。当前补充任务并未要求无条件启动B。

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase smoke -Arch B -Device cuda -Output runs/val/mmd-r24-b -Config mmd_r24.json'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Status -Phase smoke -Output runs/val/mmd-r24-b'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase run -Arch B -Device cuda -Output runs/val/mmd-r24-b -AOutput runs/val/mmd-r24-a -Config mmd_r24.json -AllowB'
```

B复用同一prepared data，但stride4特征独立缓存，输出始终源于V10，不是A。B也执行全部五项及逐项评分，默认不再自动复验，避免A/B各消耗一个额外seed。额外1小时只给一个预设正向主候选；若A没用且B通过，Claude可再启动同一B run加 `-AllowB -AllowConfirm`，既有已评分项不训练，最多补GI seed24一次。

### 6.3 Smoke验收和预算外推

- prepare Smoke取Train1400内20图（两内部场景分区都有样本），H600最多10图/1000簇作无标签特征与identity验收；不按Smoke AP挑方案。
- 必须真加载官方权重；GPU可用、身份/坐标有效、骨干eval且冻结，两个完整小epoch共至少100次更新，保存/恢复通过，GI能够完成精修→评分。
- identity要与该固定输入逐框一致；全H600的最终identity阶段还须通过上述完整冻结哈希与58.462119%检查。局部Smoke AP不要求等于全H600。
- 峰值reserved≤6GiB。crop batch默认16，头batch256；若OOM/峰值超限，先只降crop batch。不要降224输入、削成员预算或临时改骨干。配置在正式训练前冻结，改变crop batch应使用新output和cache_root，保留失败，重做Smoke；正式开始后不改训练batch/语义。
- `smoke.json`给出特征index与case路径。index记录每图group数/提特征秒数/字节；`train.json`给每轮更新数/时长与峰值显存。Claude以总Train/H600组数外推特征和四头训练预算，考虑PNG解码/磁盘/初始化时间，不能把微型CPU耗时当GPU预测。
- A Smoke≤1200秒；A累计GPU驻留保守计费≤10800秒、墙钟≤21600秒；B额外≤7200/14400秒，**包含B自己的Smoke**，且B Smoke仍单独限制1200秒；一个seed复验≤3600秒。执行器按GPU子进程整个墙钟保守计费（含I/O和该进程评分），不是宣称测得纯GPU kernel活跃时间；失败/恢复尝试也计费。A Smoke另设额度，不要求耗尽。
- 预算检查每秒进行，超预算终止当前子进程，不启动下一模型，保留已完成checkpoint。父进程异常消失导致未完成的attempt按开始至当前时间保守计费；先核对日志/实际停止时刻，不为继续研究随意抹账或放大预算。

## 7. 缓存、日志与每项独立交付

默认数据缓存：`runs/cache/mmd-r24-v1/data/`；Smoke为 `smoke-data/`。记录/图像/标签/原候选/manifest/配方身份在 `manifest.json`，包括Train/H600历史场景交叠。没有Test入口。

特征：`data-features-A/<identity>/`、`data-features-B/<identity>/`，每图一个`.pt`，原子写入；index包含图像shard哈希/组数/字节/时长、数据manifest、骨干完整哈希、提特征代码身份和精度策略。CPU/GPU、正式/Smoke、测试随机权重不能混用。每图可恢复，不必重提已完成图；缓存通过mmap按需读取，避免整库驻GPU。目录下总`.pt`预算10GiB，超限报错，不自动删除或降低语义。

每个正式实验目录示例：

`runs/val/mmd-r24-a/cases/A-G-s23/`

| 文件 | 用途 |
|---|---|
| `last.pt` | 最近完整epoch的模型/优化器/数据特征身份，断点恢复；中途epoch从上个完整epoch续，不重复已完成训练 |
| `model.pt` | 按内部验证loss选定的独立小头权重，含实际选轮、配置和来源 |
| `train.json` | 训练完成标记、权重SHA、源代码/依赖、训练/验证规模、损失、时长、显存、donor身份 |
| `predictions.json.gz`、`inference.json` | 原top100身份的精修预测、SHA、推理耗时、identity/退化计数、显存、推理源码身份 |
| `score.json` | 原统一评分器完整输出 |
| `result.json` | **当前配置全部完成标记**；含完整配置/源码/数据/权重/预测身份、五指标/逐类差值、坐标诊断及退出码 |
| `active_logs.json` | 指向本配置对应attempt的stdout/stderr/source快照 |

每个子阶段尝试：`<output>/attempts/<timestamp>-<stage>-<mode>-<nonce>/`，含 `stdout.log`、`stderr.log`、`process.json`、`exit_code.txt`。attempt不可复用，原失败保留。外层计划任务日志另在 `<output>/logs/<phase>/attempt-.../`，`current_attempt.txt`指向当前尝试。PowerShell外层只打印启动/状态/日志/最终退出码。

源码：`<output>/source/<revision>/`复制本地实际依赖源码与配置，`source_manifest.json`列完整SHA；所有执行子进程从此snapshot导入。修复后新revision不覆盖旧版。训练checkpoint/报告与推理报告各自留实际源码身份，避免把修复后的推理源码冒称原训练源码。

每个配置评分成功后，立即原子更新 `<output>/progress.json` 与 `summary.md`。progress列每项五指标、差值、权重/预测SHA及**可独立拉回的exports列表**；后续GPU训练不会持有这些已完成文件的写锁，也不等整个矩阵完成才写。

Mac增量拉回（Claude在运行期间每见新completed项就执行；不要等GPU整个矩阵结束）：

```bash
python3 sync_windows.py pull --file runs/val/mmd-r24-a/progress.json --file runs/val/mmd-r24-a/summary.md
python3 - <<'PY'
import json, subprocess, sys
from pathlib import Path
p=Path('runs/val/mmd-r24-a/progress.json')
d=json.loads(p.read_bytes())
files=sorted({name.replace('\\','/') for row in d['completed'] for name in row['exports']})
if files:
    args=[sys.executable,'sync_windows.py','pull']
    for name in files: args.extend(['--file',name])
    subprocess.run(args,check=True)
PY
```

B同样把路径中的`mmd-r24-a`换成`mmd-r24-b`。首次完整结果可单独检查 `result.json` 的原始评分/差值并独立复算，模型小权重也在exports中；`last.pt`不随默认增量拉回，避免复制正在恢复使用的状态。修复时训练旧日志和source仍在历史attempt/snapshot，需追溯时依据源哈希另拉，不用新失败覆盖旧成功证据。

最后再拉 `statistics.json`、有则拉 `confirmation.json`。`statistics.json`在全部模式评分完成后才计算：364场景、固定排序/seed20261124/300次配对bootstrap，预设GI−Identity、GI−G、GI−shuffle及I−Identity；追加最大八场景逐一删除稳定性，未新增模型/搜索。条件区间不含训练随机性与历史选择偏差。

## 8. 恢复、错误诊断与允许修复的边界

同一命令重新Start即可恢复；不要另起全新矩阵掩盖失败。

1. 查外层Status、`launcher_failure.txt`（若有）、Python attempt 的stderr/process/exit_code；GPU锁或数据身份失败先查原始事实。
2. `train.json`存在且权重SHA正确：跳过训练，仅恢复infer/score。`inference.json`存在且预测SHA正确：跳过推理，只评分。`result.json`存在：该项完成，后续run不训练它。当前项评分失败会退出，绝不先训练下一项。
3. 训练中断但无train完成标记：从last完整epoch恢复优化器、模型及最佳checkpoint。数据/feature index或冻结配置不一致直接拒绝，不静默接续不同实验。
4. 特征中断：复用完整shard；残留`.tmp`不当作完成。数据构造代码变更必须新cache_root；特征实现/权重/精度变化自动产生新identity缓存版本，旧产物保留。不可把随机Smoke缓存拷到正式目录。
5. 实际工程错误允许Claude作最小根因修复+针对性CPU回归，保留原失败与源码，再同步；R24核心源码变化会要求重新Smoke，新Smoke目录绑定source revision。正式已完成训练不得仅因推理修复而重训。
6. **修复后若只需恢复当前推理/评分**，先完成必要针对性回归/新Smoke，然后重启原run；后续冻结矩阵参数仍不变。若错误改变了训练标签、特征含义或模型结构，旧权重已不兼容，应封存并报告影响，不自动以“恢复”名义重训所有模型。

禁止依据增量H600成绩改k、损失、seed、轮次、尺度、关闭小目标、调预算/分数或更换骨干。禁止删GPU锁、降低哈希/identity校验、读取Test1000、引入多模态/重排序/AB联合。普通源路径、序列化、日志与资源故障不需要重新做R23研究或询问Codex。

如确需仅重算矩阵末尾统计（各配置已完成）：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r24_windows.ps1 -Mode Start -Phase finalize -Arch A -Device cpu -Output runs/val/mmd-r24-a -Config mmd_r24.json'
```

## 9. 准入、停止、复验与最终交付

GI为预设主候选，I不是事后择优替换的主检验。

- 继续复验：GI−V10 ≥+.30pp且条件区间下界>0，GI−G点差>0，GI−shuffle区间下界>0，AP50下降不超过.20pp；正向不能只集中单类或依赖一个大场景。代码把单类正向/删大场景后非正列为review flags，不自动准入。高IoU系统退化需Claude审查，不用辅助R²补票。
- `-AllowConfirm`仅在上述门槛满足时补一次固定GI seed24，额外1小时；其他模式不复验、不搜索seed。确认结果只用于复验，仍非生产许可。
- 主mAP≤0且没优于几何/shuffle：结束该具体实现。区间上界<+.10pp：该实现边际价值不足。正向但区间跨0只记未定；当前自动复验采取保守规则，不为不确定项自动加训练。
- R²、质量MSE、Oracle、成对排序只是诊断，不设整个视觉方向的硬停止门槛。不把A/B的一个实现失败外推为全部视觉精修无效。
- 预算达到、数据/坐标泄漏、identity不一致：停止当前阶段；前者不自动延长，后两者先修根因，不作为模型负结果。
- 完整矩阵后交付每项原始结果、日志/退出码/权重SHA、固定对照与条件区间、复验（若有）、B执行或未执行原因及架构决定。逐项已完成结果应早于最终报告陆续交付。

精修器权重已获本地研究授权；**正式提交包是否携带小权重仍待用户确认**。这不阻塞本轮离线运行，不擅自变更生产打包规则，不修改V10，不提前构造V12。
