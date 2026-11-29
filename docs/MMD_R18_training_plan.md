# MMD R18：Cascade R-CNN 工程准入与独立夜间接续

2026-11-29。**当前批准边界：只完成Windows CPU部署与提前准备；未批准、未注册、未启动任何R18 CUDA任务。** R15 Job `20261129-003315` 继续原配方运行。正式最佳仍为V09 56.6%，近期目标58.2%；不以离线固定系数预测线上。

> **最新状态（2026-11-29 12:13Z）：用户已明确批准四项条件操作及有限封存恢复。** 最小入口变量修复及授权身份迁移完成；`MMD-R18-r18-night-01`已通过正常Mode Start注册并运行，实际A/wait，R18未提前使用GPU。上句及后文CPU准备回执保留为历史，当前以第12节为准。

## 1. 实现选型

选 **MMDetection v3.3.0官方 Cascade R-CNN R50-FPN**，源码pin `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a`。独立 `.r18-envs/cascade` 使用官方 Windows Torch2.7.1+cu128／torchvision0.22.1+cu128，MMEngine0.10.7、MMCV-lite2.1.0。

安装资产核查：DEIM已有相同cp310/cu128构建，仓库根还保留完整Torch/torchvision wheel。初次遗漏缓存核查造成冗余下载尝试；确认下载未接近完成后仅结束R18 pip子进程，改为核验官方索引SHA后`pip --no-index --no-deps`离线复用本地wheel。不手工链接DEIM正在使用的包，不修改其环境；没有为硬链接另建管理机制。详见`cache-audit.json`和`setup/local-wheel-reuse.json`。

Windows/Blackwell下不把旧MMCV二进制兼容性当既定事实。`r18_ops.py` 在**新进程内**将所需NMS接到torchvision编译算子，RoIAlign使用MMCV官方`use_torchvision=True`路径，保留aligned=True、sampling_ratio=0。未用到的编译算子执行时明确报错。不是全功能MMCV替代品，也没有改已安装源码。

保留官方RPN、FPN、3级assigner(.5/.6/.7)、512 RoI采样、损失权重1/.5/.25、类无关框回归及3级logit平均后softmax。AMP下NMS在**类别偏移前**转换FP32，RoI尺度映射和RoIAlign采用FP32再返回特征dtype，避免高分辨率FP16坐标/面积溢出。CUDA是否支持及数值是否稳定仍须实测。

其他实现没有更低成本的已验证Windows原生路径，故不继续框架调研。当前决策是官方模型主体＋有限算子桥接，不声称与原MMCV CUDA实现逐位一致。

### 来源与初始化

- 官方配置：`configs/cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py`。
- 公开权重：`https://download.openmmlab.com/mmdetection/v2.0/cascade_rcnn/cascade_rcnn_r50_fpn_1x_coco/cascade_rcnn_r50_fpn_1x_coco_20200316-3dc56deb.pth`。
- ImageNet R50 → 官方COCO Cascade；仅重新初始化3个分类层为12前景＋背景，共13输出；RPN、FPN、回归头继承。
- 源码Apache-2.0，权重来源官方模型库，完整SHA/源码ZIP SHA/许可原件SHA落在`runs/ops/r18-preparation/setup/registry.json`。校验官方文件名发布hash前缀`3dc56deb`，不是把自算SHA冒充官方完整签名。
- 竞赛依据为本次用户明确允许的官方公开COCO初始化；不引入外部任务训练数据。沿用现有Train1400/H600转换，不重复解压，不复制数据到Mac。

## 2. 首轮冻结配方

机器文件：`mmd_r18_cascade.json`。**只有一个自动可选profile `b1a8`**，没有无人值守降分辨率、换骨干、切精度或batch网格。

| 项目 | 配方 |
|---|---|
| 数据 | RGB；Train1400/H600；固定12类0–11 |
| 尺寸 | 保比例短边1024、长边上限1920；无随机尺度/裁剪 |
| 模型 | Cascade R-CNN R50-FPN；stem+stage1冻结；BN统计冻结；骨干gradient checkpointing |
| batch | micro1／累积8／有效8；workers0；数值线程1 |
| 周期 | **48轮，主终点Final48**；每2轮完整原生H600验证；Best仅次要、带选择偏差 |
| 优化 | SGD .005，momentum.9，WD1e-4；175优化步线性warmup；32/44轮×.1 |
| 更新数 | 1400/8=175步/轮；**8400总步**；warmup175步；milestones5600/7700 |
| 增强 | 水平翻转.5；保比例resize；无Mosaic/crop/随机尺度 |
| 精度 | FP16 AMP、FP32权重/优化器；坐标敏感算子FP32；非有限loss/梯度直接失败 |
| 保存 | 每轮last完整状态；**12/24/36/48**归档；Final48/Best；验证checkpoint单独稳定身份 |

官方COCO参考SGD .02/有效16、12轮1x；本轮为已经COCO检测预训练后的1400图迁移，**48次数据遍历与8400次更新**。用户考虑目标域适应和原16轮过早衰减，将原24轮提案延长为48轮；仅周期、两次衰减和归档点改变。这是本轮预冻结工程假设，未证明最优或必然充分收敛。有效8线性参考为.01，本地保守微调采用.005，其余全部维持原提案。高分辨率有真实信息增量，不因预计耗时缩为800/1333。

调度语义：每个optimizer update后调用scheduler；完成第5600/7700次更新后，后续更新LR分别为.0005/.00005。175步warmup保留原实现；归档12/24/36/48对应2100/4200/6300/8400更新。`final.pth`仅接受epoch48、updates8400；epoch24只能是中间或合法Best，不能作为Final导出。

**尺寸契约**：原1920×1080及640×360按相同比例最终内容约1820×1024（以实际OpenCV rounding证据为准），右/下padding到32倍数，典型1824×1024。RGB归一化mean123.675/116.28/103.53、std58.395/57.12/57.375；loader读BGR，预处理显式转RGB。P2–P6 strides4/8/16/32/64，典型特征256×456、128×228、64×114、32×57、16×29。RoIAlign使用P2–P5。

**耗时**：目前没有Cascade本机CUDA轮速，不能从RF/DEIM强行倍乘。批准方案固定48轮，不设健康墙钟截止。Smoke后写`estimated_train_hours = 48×两轮实测含验证平均/3600`，另报training-only估计，并另计Final/Best导出评分。两轮中一轮含完整H600验证，与每2轮验证频率一致。**用户明确允许超过明天中午**；不因时间较长而拒绝启动、缩短周期、降分辨率或切换C2-A，不因单次验证波动提前停止。

## 3. 输出与评价冻结

`r18_cascade.py` 从同一官方预测链保存三种不同资产：

1. `native-final.json.gz`：官方score>.05、class NMS.5、max100；原生COCOeval不变。首图与官方`model.predict`框/分数/类别直接核对。
2. `candidates.json.gz`：RPN NMS.7/max1000之后、RCNN NMS之前，每proposal的全部12类score>.001，最多12000行。坐标由官方rescale恢复原图，再clip并转归一化xywh；不称其未经RPN处理的全部网络输出。
3. `fusion-candidates.json.gz`：score>.001、class NMS.5、最多1000；避免默认max100提前丢融合信息。它不替代原生验证。

`r18_score.py` 校验三资产hash/类别/覆盖/坐标/原始成员关系/NMS与截断完整性，沿用比赛原GT、固定12类、strict-recall101点AP、比赛conf与top100。输出mAP50–95、AP50/75/90/95及逐类。

首次正式H600前冻结三项V09对照（必须先精确重建V09）：新增Cascade w2；替换DEIM槽w2；替换RF槽w4（launcher固定传`--replace-f`）。其余权重、已有成员NMS与WBF.75全部按V09；Cascade不额外套.7 NMS。不扫权重。

严格IoU .75/.90/.95报告V09、旧成员原候选并集、Cascade raw/fusion的同类逐GT覆盖、独有覆盖及分类别计数；这不是一对一召回或AP，候选数不同需同时报告。

**投入晋级标准**：Final48三项固定融合中至少一项ΔmAP≥+.20pp、AP75/AP90均不降、去除ball/tricycle后的类平均同向，为后续确认候选；或新增旧raw池未覆盖的IoU>.90 GT≥20且分布至少3类、单模整体不低于50%，作为定位信息候选单独审议。灰区：正向不足.20pp、仅Best好、严格覆盖仅稀有类、单模好但融合负；保存证据，不自动Full/调权。全局退化且无独有定位信息不晋级。门槛是预算决策，不是统计显著性或线上承诺。

## 4. Windows提前准入与CUDA门

CPU准备使用`run_mmd_r18_cpu_windows.ps1`：CUDA隐藏、数值线程1、单研究工作负载、BelowNormal、workers0；启动RAM≥4GiB，低于3GiB只结束本研究Job Object子树。stdout/stderr分开重定向，保留原错误。新源码/权重/环境在独立路径。

CPU模型测试明确使用一个真实Train1400图的256×448诊断尺寸、RPN64/每级32样本，验证全模型FP32前后向、优化器更新、保存恢复；另读真实正式分辨率增强张量、导出一个H600图、原生/统一评分接口。小CPU诊断不构成正式尺度/AMP/CUDA准入。

GPU释放且获批后Smoke：按正式分辨率/完整1400图训练epoch1→新进程恢复epoch2；包含完整H600原生验证，另24图三资产导出、统一评分；检查RoIAlign/NMS CUDA、AMP、SGD/调度、checkpoint/RNG恢复、175→350更新、峰值显存与实际free。训练epoch1/2、H600验证、24图导出分别记录`cuda_memory`，训练沿用每20图采样并补阶段首尾，验证/导出每图及首尾采样；四阶段均要求allocator余量和观测free≥768MiB，缺失/非有限/错配观测拒绝准入。OOM/非有限/恢复或评分失败不准入。通过后正式run重新从COCO初始化开始，Smoke不混入正式权重。

Smoke与正式run读取**同一48轮配置和同一scheduler**，仅`--until-epoch 1/2`限制实际运行；不是独立两轮LR计划。第350更新LR仍为.005。配置/runtime哈希变化后旧批准和旧CUDA admission自动拒绝；旧CPU模型证据原样保留，通过新日程增量回归衔接，不改写为已经执行48轮或CUDA。

## 5. 上游封存与独立交接

初始只读记录：Windows `2026-11-29T09:48:13Z`，RAM空闲6.21GiB、C盘69.65GiB；DEIMv2最近完成47轮、约604秒/轮。此记录不用于改变配方。

实际旧依赖风险：Windows writer `d62b9b53…`，Mac已修writer `d3278b65…`；Windows verifier `f3687e7a…`，Mac已修verifier `904c2778…`；R15 launcher同为`fed8d252…`。旧writer仍可能生成路径别名与封存前后stages快照冲突。本轮不部署修复到R15目录依赖。

`r18_handoff.py` 无CUDA，严格校验队列全部22阶段、两模型训练/Final/Best/中间权重、原生验收、候选及统一固定融合、来源hash与封存hash；文件读前后stat和全清单必须稳定。

| 状态 | 动作 |
|---|---|
| A训练/导出/评分/封存活跃 | 300秒低频等待；不设健康超时 |
| B全成功且资产验收通过 | 取得既有GPU mutex、二次独立验收、重新查进程/GPU、再查批准后Smoke |
| C仅精确可验证旧索引/快照问题 | 仅在用户批准`allow_known_archive_recovery:true`时写独立新JSON报告；原退出码/日志/索引不改；通过才同B |
| D训练/导出/评分/资产/未知错误 | 停止；不自动吞异常、不通用修复 |
| E终态不明、GPU忙或进程未释放 | 停止并保留证据；不能杀上游释放GPU |

独立任务`MMD-R18-<JobId>`＋单handoff mutex＋既有`Local\MMD-R5A-GPU`；沿用计划任务/Job Object，SSH断线继续。运行时防休眠；Interactive计划任务要求Windows用户保持登录。进程树与GPU查询均必须成功，额外Python进程也会保守阻断。正常超时不触发fallback。

实际WDDM查询将桌面进程也标为C+G；`r18_windows_gpu.ps1`仅豁免本次已观察并冻结**完整路径＋二进制SHA**的桌面进程，白名单加入批准指纹。纯C/Python/未知或hash变化进程仍阻断。每阶段前重新查进程与GPU，显存标准不变。检查/恢复输出到独立`runs/ops/r18-inspections/`，不覆盖训练Job退出记录。独立审查发现先前7位小数适配仅覆盖live采样；现由统一`parse_utc`同时处理live及原始阶段StartedUtc/EndedUtc，目标Python3.10真实RF十一阶段已通过。

## 6. C2-A条件备选

仅Cascade工程/真实CUDA准入失败，且已明确批准c2操作时才考虑。现在要求**本次实际Cascade fit/collect/admit子进程退出1、清理成功、类型化失败JSON与阶段/模式/runtime SHA一致**，并重新核验当前批准、进程/GPU及资源后，才进入C2冻结门。明确数值/显存准入失败、Torch CUDA OOM、缺依赖/未实现算子可触发考虑；普通退出1、未知RuntimeError/ValueError、评分失败、身份/授权、查询/互斥/交接、停止或残留进程均停止。失败原始traceback、process.json和绑定报告保留，不按异常文本匹配。Final100必须经B/C独立验收、亲本原始确为1024、实际EMA CPU加载和严格参数迁移通过；不用COCO/合成迁移冒充。

预冻结门：Final单模raw mAP不低于历史DEIM Native Final的同口径raw重放值（历史资产缺失时才使用明确50%下限，资产损坏直接失败）；固定add/replace的最大ΔmAP≥+.20pp，所选最大收益对照AP75/AP90均不降，去除ball/tricycle后类平均正向。0<增益<.20pp、严格指标冲突或稀有类单独驱动均灰区，不自动执行。≤0不执行。全部基于最终封存结果，中间分数不用于调门。

复用R17 1024/b2/a8/20轮、低增强、LR2.5e-5／骨干6.25e-7、新AdamW/EMA历史、Final20固定终点。仍需两完整轮CUDA Smoke、24图导出/评分/恢复，约20–30分钟+导出；正式尾段按历史低增强锚点约3.3–4.5h，未测本次真实亲本。不自动C2-B。

## 7. 用户需要批准的具体动作

批准文件只由用户明确授权后生成true版本，原模板保持false。可选操作字段：

- `cascade_smoke`：R15验收/释放后执行上述全生命周期CUDA Smoke。
- `cascade_train`：仅该Smoke通过后从COCO完整训练48轮、验证、Final48/Best导出和固定评分。
- `allow_known_archive_recovery`：是否允许精确已知C状态的独立恢复验收后接续。
- `c2_smoke`／`c2_train`：仅主路线准入失败＋最终门通过＋真实亲本CPU通过后的1024备选。

**本轮没有生成true批准，也没有注册/启动GPU任务。** CPU回归曾验证未批准Register被拒绝，没有创建任务。审查修复后的新模板为`runs/ops/r18-preparation/approval-template-48-reviewed.json`，仍为false；旧24轮及修复前48轮模板保留原件，旧files指纹不再匹配当前runtime。用户可明确选择四项操作及有限封存恢复权限，C2仍只在上述限定失败和全部冻结门通过后才执行。

## 8. 精确运维命令（批准后）

Mac控制端，Windows根为`C:/Users/96451/projects/mmd`。以下注册/启动示例必须在用户批准文件存在后执行：

```zsh
# 只注册独立任务（无定时触发器，必须随后启动）；或直接用-Mode Start注册并启动低频等待。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Register -JobId r18-night-01 -Approval runs/ops/r18-approved.json'
# 已注册后启动（不会按猜测时间抢GPU）。
ssh tianxuan 'pwsh -NoProfile -Command "Start-ScheduledTask -TaskName MMD-R18-r18-night-01"'
# 状态/各阶段及最终退出码
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Status -JobId r18-night-01'
# 合作停止仅R18；等待时最多300秒，Cascade训练当轮保存后停止。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Stop -JobId r18-night-01'
# 退出后人工检查失败日志；从有效完整checkpoint恢复，不重置调度。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Start -JobId r18-night-01 -Approval runs/ops/r18-approved.json -Resume'
# 独立上游检查/允许范围内恢复，仅CPU；仍需批准的恢复策略。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Recover -JobId r18-recovery-check-01 -Approval runs/ops/r18-approved.json'
# 证据拉回（不拉数据集）
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/ops/r18-preparation' runs/ops/
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/ops/r18-jobs/r18-night-01' runs/ops/r18-jobs/
python3 r18_control.py verify --folder runs/ops/r18-jobs/r18-night-01
```

每个JobId独立，拒绝重复注册活跃任务；恢复要求既有终态非0，保留前次状态/退出/失败。成功阶段跳过，训练last恢复。导出/评分已有半成品目录时Fail Fast，需要人工将**失败阶段目录**重命名归档再Resume；不自动覆盖。原R15命令和计划任务不变。

## 9. 实际验收回执

Windows `setup-05`、`cpu-02`、`score-01`已实际退出0：

- COCO权重完整SHA：`3dc56deb7b4b775fa79eb42373eaacebe1c0e0908249d001562aae35beff284b`；官方源码ZIP SHA：`26ec0c783d68ac4956045280ba8e97db2e64f046d133f6696e0b3f6f0bdd092a`。
- 实际迁移358个tensor，仅6个三层分类weight/bias重置，无source-only项。
- 实际正式训练预处理tensor **3×1024×1820**；真实类别映射与水平翻转路径通过。
- torchvision CPU RoIAlign前后向、class NMS、全检测器诊断前后向/SGD更新/保存恢复、首图官方原生后处理一致性通过。诊断loss4.673253（只作数值有限性，不作模型成绩），结束RSS约1910MiB。
- `cuda_initialized:false`、`cuda_admitted:false`。没有GPU推理、Smoke或训练。
- 单H600图三资产导出与统一评分通过；health-only，没有据此评估提分/选权。

失败原件保留：setup-01普通依赖索引错误；setup-02冗余下载经用户提醒后仅取消R18 pip；setup-03 Windows优先级句柄声明错误，改复用已验证约束函数；cpu-01缺官方普通依赖tqdm，补入新环境后cpu-02通过。

所有本地证据在`runs/ops/r18-preparation/`，Git忽略环境、权重、源码快照及run产物。CUDA完整正式尺寸/AMP/实测显存轮速、R15最终独立验收与C2真实亲本迁移仍待上游释放及批准。

## 10. 48轮最终增量回执

Windows `schedule48-01` 实际退出0，**32项针对性回归全部通过**：

- 实际Torch SGD/LambdaLR逐步执行至8400（仅单参数CPU测试），核实warmup及5599→5600、7699→7700边界。
- 在epoch31/5425更新保存实际checkpoint，恢复模型、momentum与scheduler，再跨两次衰减；与连续更新逐位一致。
- Smoke第350步仍为.005，使用正式48轮日程；未创建两轮独立scheduler。
- 12/24/36/48归档契约通过；Final必须48/8400，Final24及错误更新数拒绝；Best保持独立语义。
- 原24轮配方、旧checkpoint身份和不匹配批准拒绝；新false批准模板及Windows未批准注册测试通过。
- 上游A/B/C/D/E、已知快照严格重建、损坏拒绝、重复接续、GPU未释放与.NET时间戳兼容回归通过。

**算法配置差分仅3个键**：`epochs`、`milestone_epochs`、`checkpoint_epochs`；原配置与runtime保留在`recipe-before-48.json`、`runtime-before-48.py`。`r18_cascade.py`同步完成条件/导出终点/状态目标更新数/48轮耗时估算；launcher继续读统一配方，无内嵌24轮训练参数。评分/候选与C2-A门槛没有改动。

新配方SHA256：`dd3647063adbc88a9721b54c02ff58be2cd0dd81db46a533c9fb8378b8b0b312`；新runtime SHA256：`05285384cef81ea62a70f9d8f8ebbf9fb7a3da16a30dda38f763c236a87f521f`。原CPU模型证据SHA：`c19e1e043166160f0689786a1b26ae7851f66d7abbd1da148ca6136482fd031a`，原样保留并由新回归报告引用；**没有重新安装、重新下载或重复模型CPU Smoke**。

最终只读训练采样：`2026-11-29T10:47:00Z`，DEIMv2完成53轮、R15计划任务Running、R18任务为空。实际交接只读演练`handoff-active-pass/handoff.json`分类**A/wait**，未读取在写亲本。Windows进程类型白名单和旧封存有限恢复范围没有扩大。

证据：`schedule48-01/{schedule.json,logs/}`、`windows-tests48/`、`deployment-verification.json`、`approval-template-48.json`、`manifest.json`；Mac拉回目录`runs/ops/r18-preparation/windows-evidence/`，小体积归档`windows-evidence.zip`。此前Windows完整通用CPU契约60项通过记录在`tests-01/`，最终32项是新增日程＋受影响控制契约的最小回归，不冒充重复完整训练测试。

精确增量同步清单包括配置/runtime、日程验证器及测试、CPU启动器和上述最终文档；整体新增R18文件的跨机哈希与原R15启动依赖保护结果由`deployment-verification.json`记录。批准模板指纹使用**Windows实际只读R15依赖**，不要求用Mac已修文件覆盖上游。

### CPU回归及证据命令

```zsh
# 仅在代码/配方确有新变化时复验，使用新Attempt；本次已完成。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_cpu_windows.ps1 -Mode Schedule -Attempt schedule48-next'
# 不需批准、独立输出目录的只读交接检查。
ssh tianxuan 'pwsh -NoProfile -File C:/Users/96451/projects/mmd/run_mmd_r18_windows.ps1 -Mode Check -JobId r18-readonly'
# 拉取已生成的小证据ZIP，排除源码ZIP/wheel/环境/checkpoint/数据集。
zsh r18_pull_evidence.zsh
```

## 11. 最终独立审查三项阻断的增量修复

原NO-GO报告`docs/MMD_R18_final_independent_review.md`原样保留；修复及回归报告为`docs/MMD_R18_review_fixes.md`。

- Windows目标`.r18-envs/cascade/Scripts/python.exe`为**Python3.10.20**。`review-fixes-01`退出0，8项定向回归通过；直接使用上午RF Large封存原件运行`stages_check`，十一阶段真实七位小数时间/进程退出/日志校验通过，45项阶段文件前后hash一致，旧快照字节证明通过。未读取模型权重、未重新评分。
- `review-fallback-01`退出0，20个CPU故障注入场景执行生产`Stage`/`RequireCascadeFallback`原函数：仅类型化Cascade准入失败进入C2考虑；19类控制/未知/证据不完整等场景拒绝。不冒充真实CUDA结果。
- 显存字段聚合及768MiB边界、训练/验证/导出任一阶段不足拒绝、缺字段/非有限/身份错配拒绝均有CPU契约回归；真实数值仍由原定两轮CUDA Smoke取得。
- 配方SHA保持`dd3647063adbc88a9721b54c02ff58be2cd0dd81db46a533c9fb8378b8b0b312`。修复后Cascade runtime SHA为`c3e663eddc54a95c0729f5209a427e41a00755809f7e4bbbce164c441c4c91e9`。原CPU模型及8400步回执继续保留，本次未重跑。
- 新部署证据及新false模板见`runs/ops/r18-preparation/review-delivery/`与`approval-template-48-reviewed.json`。旧部署/manifest原件保存在`review-fixes-before/`，Mac旧`windows-evidence/`不覆盖；新小证据包拉回至`runs/ops/r18-review-fixes/windows-evidence/`。

**实施交付状态：三项已确认问题已修复并完成目标Windows定向验证，具备提交独立复核的条件式接续工程条件；CUDA未准入、用户GPU授权未给出、自动任务未注册。** 等待独立复核及用户明确批准后，方可按第7–8节执行。正式耗时等待真实Smoke测量，不设明午或其他健康训练截止。

## 12. 用户正式授权、入口最小修复及实际自动等待

首次正式授权后Start在注册前暴露PowerShell大小写不敏感变量冲突。用户明确允许最小修复及批准身份迁移：保留字符串路径参数`-Approval`，批准对象统一为`approvalRecord`；仅此执行文件变化，无训练/准入/备选/互斥变更。完整入口Register/Start/Run/Recover/Denied五场景回归通过，不重复CPU模型或8400步测试。

- JobId：`r18-night-01`；任务：`MMD-R18-r18-night-01`。
- 正式批准：`runs/ops/r18-approved.json`，四项操作`cascade_smoke/cascade_train/c2_smoke/c2_train`及`allow_known_archive_recovery:true`，条件范围保持第4–6节。
- 最新false模板：`runs/ops/r18-preparation/approval-template-48-entry-fixed.json`；旧模板/批准/失败日志原件保留。
- 1983项files摘要：`d648a0a1cdded32075cb7d1fdd279f9ed5164806a619fa7abf6859bfc8dcadb0`。
- 正式批准SHA：`5769b8c56682a3c215bf47d73f48d5f9d2d3c23da910f974776ad2370f9bedd8`。
- Launcher SHA：`500438fcdfaa388e1e42fdb8adf541c594c73dcbcf5ce6de0eaad68ee8699a4c`。
- 首次logs-only失败Job整体归档到`runs/ops/r18-preparation/entry-fix-01/before/failed-job-r18-night-01`后，正常Mode Start于12:12:23Z启动成功，未使用Resume。
- 12:13:13Z新SSH连接确认：Running、A/wait，R18 PID22424，R15已完成62轮且PID32452继续，均为用户96451的Interactive Session1；R18无GPU进程，GPU计算仍为上游PID34960；防休眠调用成功并有PowerShell SYSTEM请求。最终工作负载退出码待生成。

证据在`runs/ops/r18-preparation/entry-fix-01/`，本地拉回`runs/ops/r18-approved-entry-fix/windows-evidence/`。**用户授权和自动等待启动完成；真实CUDA仍待上游退出后的既定Smoke准入。** 维持第8节状态、合作停止及失败后恢复命令，不因明午或健康耗时停止/缩短训练，不执行Test1000或V10。
