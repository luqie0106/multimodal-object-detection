# MMD R28 工程实施与正式训练准备

日期：2026-12-01。**DEIMv2-X权重部署、Windows真实CPU准入、24图评分入口验收均已完成，退出0；可进入CUDA Smoke授权阶段。GPU尚未授权、未启动。** 研究依据见[MMD_R28_astra_research.md](MMD_R28_astra_research.md)。最终验收run为`mmd-r28-x-1024-cpu3`。

用户后续调度：**R29短实验优先GPU，R28继续CPU准备，暂不启动CUDA。** 本轮不等待/轮询R29；R28 GPU执行须在R29释放资源且用户明确授权后进行。

用户最新回报：R29正式GPU实验已结束并释放GPU、无残留Python任务。R28不再扩大CPU测试或重跑已通过验收；仍等待单独GPU授权。

### 执行授权增量（2026-12-01）

用户已授权Smoke累计90分钟（含失败/恢复），全部准入且实测资源满足预算后，条件性授权36小时正式GPU工作负载，直接从Smoke checkpoint接续100轮。冻结X/RGB1024/b2a8/effective16/workers2/AMP/全骨干/Train1400-H600；真实OOM必要时允许1024/b1a16并记录、补最小受影响准入。公开COCO权重获研究初始化许可，正式比赛生产前仍待竞赛适用确认。

已启动`MMD-R28-mmd-r28-x-1024-cpu3`的smoke，attempt `20261201T100635216Z-5139c044`。仅等待最终exit_code，不重复CPU准备。启动前按用户要求精确允许R29-B：固定fusion解释器、固定CPU脚本/phase、直属`r29_astra_cpu_job.ps1`启动器、BelowNormal；其他Python与未知GPU计算进程仍拒绝，共享GPU mutex保持。未修改R29源码/任务。两个launcher文件的pre-CUDA身份迁移保留旧快照与`launcher-revision.json`，模型/配置/已通过CPU身份不变。

### 实测b2内存失败与已授权b1回退

**最新调度指令覆盖此前条件性自动正式启动授权：继续当前b1/a16恢复Smoke，不中断、不改配置。全部通过后保留有效checkpoint并退出，交付实测显存、完整epoch耗时和更新后的正式训练估计，等待用户最终调度授权。为R29-B可能的试验性候选保留短时GPU窗口，不重复已通过阶段。** 当前smoke入口本身不自动调用formal，无需改运行源码或中断任务。

首个b2 Smoke退出1：epoch-index4压力阶段完整执行128张原始高目标数图，6次实际Adam更新/8次EMA，Mosaic55、MixUp78、CopyBlend36；不是NaN或实际OOM异常，但allocated6727.091MiB、reserved7492MiB，最低观察free0，未满足512MiB余量。GPU工作负载耗时**140.656秒**计入同一90分钟预算；阶段内计算133.576秒。结束后卡使用恢复482MiB，启动时无竞争Python/未知GPU进程，属于本模型b2实际余量不足。

按用户授权改为`mmd_r28_deimv2_x_b1.json`，与原JSON仅`batch_size:1`、`accumulate:16`两项数值不同；notes保留原提案文字，其b2描述为历史，实际执行以数值字段及本节修订为准。1024、有效16、所有LR/增强日程/轮数/骨干/AMP/workers不变。b1有不同BN统计、批内MixUp自混及CopyBlend对象池变化，不称完全等价。

回退时尚无训练run/checkpoint，因此无需重置已完成训练；仅原机CPU的模型/迁移证据继承，不重跑CPU。`batch-fallback.json`与`source-before-b1/`记录严格受限的配置和runner身份迁移。保留b2失败memory-output目录，b1重新三个阶段及完整两轮等受影响CUDA准入。新attempt **`20261201T101213543Z-94f7fb83`**已启动，累计预算扣除上述140.656秒。后续Smoke恢复及正式启动均必须传`-Config mmd_r28_deimv2_x_b1.json`。

## 1. 实施范围

| 文件 | 职责 |
|---|---|
| `mmd_r28_deimv2_x.json` | 固定来源、X100轮1024/b2a8配方、Smoke90分钟/正式36小时预算 |
| `r28_assets.py` | 官方ZIP逐文件校验、完整权重SHA/bytes验证、原子下载；不下载数据 |
| `r28_deimv2.py` | R15生命周期的进程内X适配，17项显式迁移例外、CPU生命周期、X导出身份 |
| `r28_pipeline.py` | CPU/Smoke/正式串行阶段、成功阶段复用、日志、预算与恢复 |
| `r28_score.py` | 原生候选合同、先单模raw/NMS70，再V10固定add4/replace4 |
| `run_mmd_r28_windows.ps1` | Windows本地任务、GPU锁、临时防睡眠、Job Object、阻塞Wait/Stop |
| `tests/test_r28_admission.py` | 错模型/划分/尺寸/目录拒绝与X迁移遗漏边界 |

复用而未改写R15/R11/R12官方模型、loss、epoch累积、AMP、FP32 EMA、checkpoint/RNG/scheduler和torchvision transforms修复。`r28_deimv2.install()`只在新进程绑定X配置/身份/迁移函数；1280提案若以后冻结，只替换ProbeLoader尺寸断言，不改变实际训练实现。不得在生产R15进程中调用该安装函数。

所有运行数据、权重、源码ZIP、失败日志和checkpoint位于已有忽略的`runs/`、`weights/`，无新未忽略artifact类型。既有用户未提交文件保持。没有提交或推送Git；`origin`仍个人仓库，`upstream`仍Hongyao-Chen/MMD_baseline。

## 2. 源码、环境及数据

- Windows：`C:/Users/96451/projects/mmd`，Mac通过`tianxuan` SSH连接。
- Python复用`.r11-envs/deim/Scripts/python.exe`，实际torch **2.7.1+cu128**、torchvision **0.22.1+cu128**、safetensors **0.8.0**。本轮未安装依赖。若后续缺普通依赖，优先`https://pypi.tuna.tsinghua.edu.cn/simple`，不得重装/降级现有CUDA torch。
- Windows盘可用约69.6GB（准备时采样）；GPU **RTX5050 Laptop / 8151MiB / driver621.14**，采样使用672MiB，无Python计算进程。仅nvidia-smi及CPU导入，`torch.cuda.is_initialized()==False`，不等于CUDA Smoke。
- 数据复用`runs/data/mmd-r11-coco/{manifest,train,val}.json`，身份核对已有`.e02-split`和annotations SHA；RGB来自Train2000/visible，Train1400/H600，无新增数据转换或标签改写。
- 源码及权重版本/全SHA详见研究报告§2；训练配置引用R15的同一已校验DEIMv2 ZIP树。原机部署哈希与Mac对应代码核对，公共R15/R11/R12文件一致。
- X分类头全重置12类，位置anchors/valid_mask按1024重建（21504 anchors）；DINO权重全检测器迁移，`weights_path=None`防止另行下载骨干。构造器打印“from scratch”不代表最终训练从零：严格全检测器迁移必须成功才准入。

## 3. CPU / CUDA准入合同

CPU preparation真实操作：

1. 官方源码/初始化完整SHA与现有运行版本验证。
2. 构建X1024/12类模型，恢复shared aliases，检查非分类层全部匹配、qkv mask有限、骨干无意外冻结。
3. 通过真实H600 validation loader读取一图，CPU1024前向、官方query-class top300后处理与有限值/尺寸验证。
4. 真实Train1400 loader取b2，**仅CPU生命周期缩小为128**；全模型FP32 forward/backward、AdamW/GradScaler(cpu)/EMA一次更新，原子checkpoint保存。
5. 销毁并重建模型、optimizer、EMA、scheduler、scaler，严格恢复并逐张量核对；第二次CPU更新验证步数与EMA前进。该小形状检查不声称验证1024训练显存或CUDA AMP。

CUDA Smoke已接线但待授权：

- `memory_probe`三个实际阶段4/50/92，各128个高目标数训练样本；真实增强/AMP/loss/EMA、至少2个实际Adam更新、FP32 EMA推理，要求≥512MiB余量和规定增强覆盖。
- 完整epoch1→退出75→从checkpoint恢复epoch2→退出75；不会把任意75当通过，必须检查真实已完成epoch。
- 24图FP32原生导出、CPU原生full-post与序列化converted双评分、统一比赛评分，仅作健康验收。
- 成功后写绑定源码/配置SHA的`admission.json`。正式模式无匹配准入即拒绝。成功两轮沿原100轮日程继续，不另起从零100轮。

## 4. 执行、日志、预算和恢复

Windows本地Interactive计划任务（要求用户保持登录，可锁屏，非注销/重启）承载PowerShell及整个Python Job Object，SSH断开与Mac休眠不影响本地进程。`SetThreadExecutionState(SYSTEM_REQUIRED|CONTINUOUS)`只在任务期间阻止空闲系统睡眠，允许熄屏，finally释放；无永久电源策略修改。不能保证用户手动关机、注销或合盖强制睡眠后继续，此类情况从checkpoint恢复。

GPU阶段获取既有`Local\MMD-R5A-GPU` mutex，同时拒绝其他运行中MMD任务和已有Python工作负载，防止其他登录session的本地mutex隔离导致抢占。准备阶段不申请GPU锁。`-GpuAuthorized`只是对用户授权的执行表达，不是自动获授权；本轮没有调用。

用户提示的R29故障已纳入检查：Windows venv `python.exe`会作为直属启动器驻留。R28进程检查放在`Invoke-R5AChildProcess`创建本次Python**之前**，不将本次launcher/worker对子计为其他任务；不采用按名称全局豁免。如以后改为Python内检查，必须仅豁免直属启动器且完整参数一致，不能放宽其他进程边界。

顶层stdout/stderr直接到attempt的不同文件；每个训练/推理/评分子进程另存独立stdout/stderr/exit_code/result，不渲染进度条到SSH。父进程阻塞`wait()`，本地Job Object helper每60秒检查进程结束，不读取训练指标。Mac `Wait`在Windows使用FileSystemWatcher阻塞等最终exit_code；不持续轮询loss/AP。

- `runs/ops/r28-jobs/<name>/source/`：运行配置及代码快照、`identity.json`。
- `<phase>/attempt-*/`：launcher stdout/stderr/power/process/exit_code。
- `<phase>/<stage>/<timestamp>/`：该阶段实际argv、stdout/stderr/exit_code/result、开始记录。
- `completed.json`：仅成功且满足合同后写入；恢复核验身份及既有输出SHA后跳过。
- `runs/rgbdt/<name>/`：effective配置、provenance、last/best/epoch025/050/075/100、原生曲线和inspection。
- 导出失败的部分目录rename为`*-failed-<timestamp>`保留，再执行该失败阶段；成功训练不重跑。训练有有效last则恢复，无last的Smoke部分目录保留后重建。
- Smoke90分钟与正式36小时分别累计历史已完成/失败GPU工作负载墙钟；本次启动计时器在准入后连续运行，包含阶段间CPU评分，因此可能保守地提前发出预算暂停，不能声称精确CUDA核时间。使用计时线程写stop请求，在训练epoch边界原子保存后暂停75；可超出预算一个正在进行的epoch。异常丢失result导致无法核算的GPU阶段必须先核对记录，不自动返还预算。
- 源码/配置变化会拒绝恢复。若正式非零失败需要工程修复，保留失败原件，做限定修复与显式身份迁移审计；不得把改超参伪装成工程恢复。本轮尚无此类GPU修复。

## 5. 命令

在Windows项目根执行。**prepare已完成，不需重复。** 下列Smoke/正式命令须用户分别授权。

```powershell
$name = 'mmd-r28-x-1024-cpu3'

# 下两条仅在用户明确GPU授权后；Smoke和正式分开启动。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase smoke  -Name $name -GpuAuthorized
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Wait  -Phase smoke  -Name $name
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase formal -Name $name -GpuAuthorized
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Wait  -Phase formal -Name $name

# 协作停止；训练保存当前整轮后退出75。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Stop -Phase formal -Name $name
# 有剩余/新增GPU预算且故障已处理后，跳过已完成阶段，从有效last恢复。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase formal -Name $name -GpuAuthorized -Resume
```

Mac远程建议用`powershell.exe -EncodedCommand`调用绝对路径`C:/Program Files/PowerShell/7/pwsh.exe`。实测该SSH会话裸`pwsh`解析不稳定；既有Python `sync_windows.py`增量部署可复用，只将连接等待调整为30秒，保留源码自身不改。示例：

```zsh
ssh -n -o ConnectTimeout=30 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 tianxuan '"C:/Program Files/PowerShell/7/pwsh.exe" -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r28_windows.ps1 -Mode Wait -Phase formal -Name mmd-r28-x-1024-cpu3'
```

正式训练完成自动按Final→Best导出H600原生候选，原生评分、统一单模、最小替换/新增对照。每图最多300原生query-class候选，阈值0，坐标裁剪，统一评分top100。未实现或启动Test1000提交生成。

## 6. 原机验收记录（准备结案）

- Mac：Python编译通过，复用R11/R12/R15相关30项测试通过；R28初始两项准入边界测试通过。最终新增学习率解析回归后，Windows以unittest discover执行R28三项测试退出0。`git diff --check`通过。停止扩大测试范围。
- Windows：新launcher语法解析通过，已增量部署；公共R15/R11/R12代码哈希与Mac一致。计划任务首次prepare已真实脱离SSH运行，临时防睡眠/Job Object日志及最终exit_code正常生成，阻塞Wait返回非零。
- 首次失败：`mmd-r28-x-1024 / attempt-20261201T084731023Z-ede26384`，下载阶段Windows直连Hugging Face `WinError10060`，退出1；未开始模型前向。Mac已下载且验SHA的205MB文件改走SCP，失败日志保留。
- SCP完成，Windows完整SHA复核通过后原子改名为正式本地权重。另验证hf-mirror的固定revision HEAD返回200/205313972，可作未来网络故障备选；本次实际初始化仍是Mac官方HF下载、SCP同字节部署。
- 第二次`mmd-r28-x-1024-ready / attempt-20261201T091758477Z-0077fd40`通过权重迁移、真实CPU1024推理及loader，随后CPU验证器构造FlatCosine时报`KeyError: initial_lr`。根因：CPU验证器漏掉BaseSolver原有的native scheduler初始化顺序。最小修复在两处新建optimizer后访问`cfg.lr_scheduler`播种initial_lr；正式R15/BaseSolver训练路径本已正确，不改优化器/超参。失败原件及旧源码快照保留，使用新CPU验收run。
- 第三次`mmd-r28-x-1024-cpu2`发现**真实X配置兼容问题**：JSON写出的`5e-06`被上游YAML1.1读取为字符串，FlatCosine乘法失败。R28配置边界改为从同一有效JSON回读optimizer数值字典；保持global2.5e-4/DINO5e-6，不改共享loader或官方源码。新增回归覆盖该精确字符串问题；R15-L的`6.25e-06`带小数点，不受此解析差异影响。
- **最终CPU准入通过**：`mmd-r28-x-1024-cpu3`，attempt `20261201T092822700Z-79618ea0`；Windows计划任务最终Ready、退出0。实际迁移972张量、17项预期重置，模型**51,071,996参数**、可训练51,071,994；骨干全训练。官方实装参数统计与模型表50.3M分列。
- 真实H600 validation样本 **[1,3,1024,1024]** CPU原生前向/后处理通过，单次前向4.326秒；这不是CUDA吞吐估计。真实train loader取b2后缩到128的最小生命周期，两个有限loss60.12225/61.29341；重建全部对象恢复后AdamW步数2/EMA2，逐张量恢复一致。检查点SHA `4f543f8c8e1a4ad906386197e5b6eb71ad4b792049a417aa97f6915f7e65729e`。`cuda_initialized=false`、`cuda_smoke=not_run`。
- 原机报告：`runs/ops/r28-preparation/mmd-r28-x-1024-cpu3/preflight.json`；已取回Mac `runs/ops/r28-preparation/windows-preflight.json`，再次与当前训练配置及所有模型适配源码SHA核对一致。完整日志及约1GB CPU检查点保留Windows，避免无价值回传。
- **评分入口通过**：在Windows复用R15已保存的24图preview，不推理、不新训练，`r28_score.py --preview`退出0。输出`runs/ops/r28-preparation/score-preview-check/`，日志`score-check/{stdout.log,stderr.log,exit_code.txt}`。验证了真实candidate/native artifact/统一单模评分入口；新X完整H600导出及add4/replace4数值验收仍在正式训练后执行，未声称已验证新X得分。
- 一次Windows用`tests.test_*`模块名运行历史联合测试的调用失败；改用当前Windows测试目录适配的`unittest discover -s tests -p test_r28_admission.py`三项退出0。未因此重跑CPU模型生命周期。
- 收尾补拉非必要process记录的SSH超时60秒；本地核查无R28残留SSH/SCP/等待进程，关键preflight及评分退出码早已取得。该补拉不作为准入条件，不继续网络重试阻碍交付。R29连接不触碰。
- 后续CUDA正式执行结束后另生成`docs/MMD_R28_execution_report.md`，本轮不提前伪造执行报告。

## 7. 现在申请的最小CUDA阶段

| 项目 | 建议 |
|---|---|
| 模型/权重 | DEIMv2-X，官方HF COCO全检测器，SHA `c15e1860…54bae7f`（完整值见研究报告） |
| 数据/日程 | Train1400/H600，固定100轮；Smoke完整前2轮成功后保留接续 |
| 输入 | RGB1024/ImageNet normalize，FP16 AMP，模型/EMA/optimizer FP32 |
| batch | 物理2、累积8、有效16，全骨干训练 |
| 显存估计 | 6–7.5GiB；真实压力测试留≥512MiB，未测前不保证8GB可行 |
| Smoke预算 | **90分钟**，覆盖强增强、AMP更新、两整轮保存恢复、24图原生导出与CPU评分；包含失败恢复 |
| 正式训练估计 | 100轮23–32小时，导出评分约0.5–1小时；建议另授权36小时阶段预算，Smoke后按实测核定 |
| 尚待确认 | CUDA峰值/实际吞吐/AMP稳定性；公开预训练竞赛适用；新亲本收益 |

当前只建议授权这一次Smoke。B的Objects365权重不在本次GPU任务中。OOM先定位真实根因，必要时另冻结1024/b1a16；不自动降640、冻结骨干或追加1280网格。GPU授权后使用上述已完成CPU验收的run启动，免除重复准备。

## 8. Smoke结案及最新有限OOM恢复实施（覆盖以上历史待授权/512MiB硬门槛）

### b1 Smoke最终结果

恢复attempt `20261201T101213543Z-94f7fb83`最终退出**0**。三阶段强增强/低增强对照、完整epoch1、恢复epoch2、24图原生导出及原生/统一评分全部完成；没有重跑成功阶段。

| 项目 | 实测 |
|---|---|
| epoch-index4/50/92峰值allocated MiB | 3803.016 / 3513.138 / 3522.057 |
| 对应峰值reserved MiB | 4168 / 3702 / 3702 |
| 对应最低free MiB | 2852 / 3318 / 3318 |
| epoch1训练+H600验证计时 | 875.068秒 |
| epoch2训练+H600验证计时 | 917.086秒 |
| 两个独立进程阶段含初始化/保存/检查 | 921.094 / 946.609秒 |
| 三阶段压力/24图导出 | 298.156 / 105.390秒 |
| native/统一CPU评分 | 8.921 / 1.391秒，均退出0 |
| 总GPU工作负载，含b2失败 | **2411.905秒=40.198分钟** |
| 90分钟剩余预算 | **2988.095秒=49.802分钟** |

有效`runs/rgbdt/mmd-r28-x-1024-cpu3/last.pth`为第2轮，SHA256 **`f22ea0f021490aca56d0197d6ab43f0e5baaaa04902faf3c0ea07f0bac160766`**；AdamW最高step170，EMA176，b1 scheduler last_iter2799。`best.pth`及原失败日志保留。没有启动正式100轮。

b1以两轮平均896.077秒直接外推100轮约24.89小时；考虑强增强、温控、存盘后训练规划27–34小时，Final/Best导出评分后28–35小时。不是已确认36小时必达。

### 最新调度与实施文件

用户已接受高显存与有限OOM风险：512MiB空闲门槛**取消硬阻断**，继续记录实际显存；正式前先一次有界b2吞吐/必要增强准入。**V12/V13生产窗口当前优先；本增量仅CPU实施、未启动任何新CUDA任务，不监控或改动生产作业。** 后续仍等完整生产退出/GPU释放及调度许可。

新增并增量部署：

- `r28_recovery.py`：纯状态转移、限定b2a8/b1a16配置差异、microbatch/优化器边界时钟映射。
- `r28_managed_worker.py`：复用R15/R28 fit/collect/native_score，限定checkpoint身份迁移、只读精度核查、实际进度与明确CUDA OOM落盘。
- `r28_control.py`：一次b2选择、持久化有限恢复、阶段成功复用、累计预算及自动Final/Best导出评分。
- `r28_stage.ps1`：每次worker单独使用既有R5A Job Object；完整进程/worker清理确认后才允许下一次恢复。
- `run_mmd_r28_windows.ps1`仅新增`trial`/`managed`两入口，复用原计划任务、GPU互斥、R29-B精确CPU例外、日志及防睡眠；现有Smoke文件和模型适配源码不改。
- `tests/test_r28_recovery.py`：新策略5项针对性CPU回归，未重跑b1准入。

### 有界b2选择

`trial`共用原90分钟预算，自动扣除历史2411.905秒，最多剩49.802分钟。一次b2三阶段128图压力测试保留实际OOM/有限值/更新/增强覆盖门禁，仅取消free512门禁；比较已保存同范围b1压力耗时。压力吞吐至少快10%才继续**从有效epoch2恢复一个完整b2 epoch3**。此轮成为有效100轮日程中的第3轮，不是丢弃的热身；恢复/保存自动核验，保留结果，无需重做24图导出和评分。

整轮耗时相对b1前两轮平均至少快10%且全部健康，选择b2；否则选择已准入b1。b2探针真实OOM则记录并保留b1。阈值是观察新结果前的有限决策常量，不按H600得分选batch。试跑结束退出，不自动占用正式窗口。

### 正式OOM有限状态机

1. 仅异常明确含`CUDA out of memory`的CUDA OOM写`failure.json`；CPU内存、NaN、磁盘、一般RuntimeError不归类为CUDA OOM，不自动吞错。
2. 失败现场只保存小型错误/进度JSON，**不保存半更新模型**。每次worker经私有Job Object完整退出/清理，确认`CleanupOk`且子进程数0后才读取最近有效last。
3. b2累计OOM达到3次，或连续两次恢复均未越过同一last对应的已完成图像进度，永久回退b1/a16；不自动升回b2。实际进度是成功完成backward/optimizer处理的图像序号，验证阶段失败归于已完成该轮训练但未提交checkpoint的进度。
4. b1允许**一次**真实OOM恢复，再次OOM停止报告；非OOM失败立即非零退出。失败state跨进程持久化，重启先补记未处理的已落盘OOM结果，不能通过重启清零次数。
5. `managed-state/state.json`保存OOM数、停滞数、每次checkpoint epoch/step/SHA、失败进度、action及日志路径。每attempt保留stdout/stderr/exit_code/完整cleanup记录；成功阶段不重复。
6. 新正式阶段36小时预算按GPU子工作负载墙钟累计，失败/恢复均计入；阶段间CPU评分不启动GPU计时器。预算到达写stop请求，轮边界安全保存后75退出；可能多完成当前一轮，不擅自截短100轮日程。未知中断导致时间账缺失则停止核对，不返还预算无限重试。

### FP32与batch迁移合同：已用真实epoch2检查

历史FP16问题来自Ultralytics保存时将EMA/optimizer转half（`train_bt.py:162`注释记录）；R15/R28直接`cpu_state`保留现有dtype，并以`assert_fp32`拒绝半精度模型/EMA/Adam，不走Ultralytics压缩保存。

原机只读CPU审计退出0，用时**5.780秒**：模型/EMA浮点状态FP32；**1370个AdamW exp_avg/exp_avg_sq张量均FP32且有限**；原生step类型不转换，GradScaler及Python/NumPy/torch/CUDA RNG完整。仅核查必要状态，未递归扫描无关回调。源last文件未重写，`cuda_initialized=false`。

真实epoch2 b1→b2→b1内存中迁移往返：last_iter **2799→1399→2799**，canonical时间始终2799；AdamW170、EMA176保持，LR两DINO组`2.220635204081633e-6`、另外两组`0.00011103176020408165`逐值保持，moments/scaler/RNG不改。

因为官方调度在每个microbatch**之后**更新LR，简单按batch倍率换last_iter会使下次optimizer边界LR略有偏移。新wrapper以已准入b1的1400-microbatch/epoch时间轴作规范时钟：b2每个optimizer更新边界对应相同已看图像位置和LR（包括末尾8图组），阶段边界/3轮warmup/100轮日程不变。仅改变保存的microbatch单位；88个累积边界/epoch保持，实际Adam步数受AMP skip影响原样继承。五项CPU回归覆盖所有关键epoch及每个optimizer边界、三次OOM、两次停滞、b1停止和原子替换失败保持旧last。

配置身份只允许两个现有JSON的batch/accumulate差异；数据、类、初始化、分辨率、轮数、LR、EMA及训练源码仍严格一致。新增恢复层单独SHA绑定，不关闭原有身份校验。每次迁移写`restore-last.json`，记录旧/新身份、epoch、step、scheduler位置及LR。有效配置只更新train batch及对应warmup microbatch数，旧有效配置归档。BN/MixUp/CopyBlend的物理batch差异仍真实存在，不声称轨迹完全等价。

原子保存继续使用同目录临时文件→flush/fsync→`os.replace`。针对性注入替换失败测试确认旧last完整保留，临时文件清理。**真实新b2切换后的CUDA恢复尚待49.8分钟有界trial**，CPU检查不替代它。

### 后续精确命令（生产窗口释放前不要执行）

```powershell
$name='mmd-r28-x-1024-cpu3'
# 一次有界b2选择；完成后退出，让调度保持显式。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase trial -Name $name -GpuAuthorized
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Wait -Phase trial -Name $name
# 选型完成、正式调度获准后，使用新managed入口；不要再用旧formal入口。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase managed -Name $name -GpuAuthorized
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Wait -Phase managed -Name $name
# 75安全暂停/已处理的工程失败恢复；状态和剩余预算继续沿用。
pwsh -NoProfile -File .\run_mmd_r28_windows.ps1 -Mode Start -Phase managed -Name $name -GpuAuthorized -Resume
```

原机精度证据`runs/ops/r28-preparation/recovery-cpu/`，轻量结果已取回`runs/ops/r28-preparation/precision-audit.json`；两份PowerShell入口原机语法解析通过。此增量实施准备结束，不追加测试或研究。

### Windows提交内存事故及定向核查

用户定位早期R28 CPU验收记录查询残留PowerShell PID26716，私有内存34.37GiB、无子进程，并手动终止。**SSH超时不证明Windows远程查询已退出**；此前只查Mac残留连接不足以确认远端清理。后续禁止无必要的大对象`ConvertTo-Json`、完整历史日志聚合；必要查询仅输出基本字段/小型JSON/受限日志尾部，超时后按本次查询PID定向确认与清理，不动生产进程。

本次只读核查：PID26716已不存在；系统commit10266MiB/limit48421MiB，恢复到约21%。用户确认C盘61.75GB、分页32GiB足够，本轮未清盘或改分页。

V12/V13原生产3732份窗口缓存逐件身份/内容SHA/300行计数核对通过，剩最多268份；原GPU预算1251.032/1800秒。检查期间另一次`attempt-20261201T111821236Z`已恢复，计划任务Running，直属venv launcher及实际Python子进程正常。现有collect入口验证缓存后只补缺失窗口；R28未重复启动、未改生产参数、未读取测试图像或标签、未打包/回传大型资产。生产窗口继续保留。

### trial成功与正式managed启动（2026-12-01）

用户确认V12/V13完整退出0并释放GPU，正式授权trial→managed直接接续。启动前CIM内存查询超时退出，尚未启动任务；改轻量GlobalMemoryStatusEx确认commit10323/48421MiB（21.3%），不聚合大对象。trial attempt `20261201T113335317Z-be749f97`最终退出0。

- b2压力三阶段全部通过，无真实OOM。allocated峰值6727.091/5726.542/5727.098MiB，reserved7492/6010/6028MiB，最低free0/959.063/941.063MiB；按用户授权低free只记录。各阶段实际Adam更新6/5/5，计算98.312/64.896/61.847秒。
- 压力总体吞吐为b1的**1.275219倍**。真实从b1 epoch2跨batch恢复b2 epoch3，阶段含恢复/保存654.531秒、原生训练+验证计时约638.000秒，完整轮吞吐为b1两轮平均的**1.404507倍**。新epoch3是完整100轮日程的有效一轮，不丢弃重做。
- b2选择满足预定至少10%优势；`managed-state/state.json`选择batch2、OOM0、未降级。Smoke+trial+失败累计**3301.155秒=55.019分钟/90分钟**，剩34.981分钟。trial本身GPU墙钟889.250秒。
- 按剩97轮×实测轮速×1.25裕量+1800秒导出预算，预计剩余**79157.612秒=21.988小时**，满足36小时预算；实际强增强整轮和温控仍可能浮动。
- 正式managed已由本地计划任务启动：**`attempt-20261201T114927684Z-47db5e4a`**（UTC11:49:27，UTC+8为19:49:27），run仍`mmd-r28-x-1024-cpu3`，从有效epoch3接续第4轮至100。保持RGB1024/b2a8/effective16/workers2/AMP/全骨干及原配方；启用有限OOM恢复和永久b1降级。
- 日志`runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/attempt-20261201T114927684Z-47db5e4a/`；各子阶段另存独立日志。正式启动后仅事件阻塞等待最终退出码，不查询训练指标；完整执行结束再生成执行报告。

### 正式比赛状态同步（2026-12-01 21:04 UTC+8）

用户回报V12 **57.7%**、V13 **57.6%**，当前正式最佳更新为V12；不是本Agent独立读取平台分数。R28已冻结训练配置、预算、OOM恢复、Final/Best单模及**相对V10的固定add4/replace4**协议全部保持。与V12生产体系的融合留待训练结束后另行研究，不在当前队列追加任务。

应用户请求一次只读进度检查：已保存epoch9，第10轮训练结束、H600验证210/600；epoch9耗时649.996秒，b2/a8、OOM0，GPU85%、显存6745/8151MiB、温度65.56°C，stderr仅原GradScaler弃用提示。没有新训练/评估/推理阶段或参数变更；继续既有最终退出码阻塞等待。
