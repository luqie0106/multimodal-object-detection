# R34 Full 最终评价与 V19–V23 生产交付

2026-12-03。固定 **Train2000 / DEIMv2-X / RGB1024 / Final100 EMA**。当前已确认线上最佳仍为 **V16 59.1%**，榜一63.4%、近期目标60%按用户口径；本轮不等待平台反馈。

**生产决定：保留 V19、V20、V21，并按追加授权交付 V22 Full单模、V23 Full锚框互补。五套共享一次 Full Test1000 原生导出。** **按用户最终决定优先提交 V23，五套全部保留。** 这是提交优先级，不是线上成绩排序预测。

> **证据边界：H600全部参与R34训练。本文R34分数、类别、尺寸、排序、覆盖及融合变化均为训练内诊断。** 原RealCredit五折头的折外使用不解除检测器训练重叠。不得把77.9591%或融合+6.5001pp写成泛化/线上增益；不据此自动替换R38/R39的V16比较基准。

## 1. 接管与最终训练身份

接管本地主线 `1d60225`，`git fetch origin` 后无新增主线提交。个人origin和官方upstream保持；本次运行、缓存、checkpoint、提交包均置于已忽略的 `runs/`。

天选 `C:/Users/96451/projects/mmd` 的 `MMD-R34-X-Train2000` 为Ready、调度结果0；训练attempt总退出、smoke、fit均0。未发现自动H600后续执行器、活跃MMD GPU/Python任务或R38注册任务，故显式启动现有collect、score阶段，分别只执行一次。接管证据：[takeover.json](evidence/r34/final/takeover.json)。

| 项目 | 实测/身份 |
|---|---|
| 训练attempt | `attempt-20261202T115828786Z-297c0a27` |
| 完整训练 | epoch100，last_iter99999，100轮×1000 microbatch，12500累积边界 |
| 最终loss / 显存 | 24.980945669174194 / peak reserved 6568 MiB |
| optimizer / EMA | 12489 / 12500；差11，占边界0.088% |
| fit时间 | 2026-12-02 11:59:41.5185767 UTC → 12-03 10:59:03.1202581 UTC，约22.99h |
| 进程收尾 | `CleanupOk=true`，`ActiveProcessesAfterCleanup=0`，`TimedOut=false` |
| 权重路径 | `runs/ops/r34-x-full/train/final100-ema.pth`，205184453 B |
| EMA checkpoint SHA256 | `a99c83920c6cf4722b99980f7050fa2f91438b7677e65ede770900d55bf8b57d` |
| 实际加载EMA张量指纹 | `2b0ff130f56bb7592a995b8037306be424b49a6da89ac7539fb5a730710aa8c0` |
| 完整恢复状态 | `train/last.pth`；SHA `eb605362316844074b668d40dbb5288cb1256c934be82d064fd92e1434fe8ee2` |
| complete.json SHA | `d8f18d6752415b0239cd25571b7294c224765a4ff2cc6eb18bf7e981590ffd6d` |
| H600原生候选SHA | `ab7bb58659b2bda9abd687ee0b318a08b8c17c3812db7bc8456aebbe5256037b` |

配置为原公开COCO X初始化，Train2000 2000图/14417框、RGB1024、b2/a8、worker2、seed0、AMP、自然100轮、固定最终EMA，无验证择优。原始DEIMv2提交 `f005f50ce565e63f6c298feccb51901a98c3d035`；初始化SHA `c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f`。完整配置和源码身份见[训练原件](evidence/r34/final/original/runs/ops/r34-x-full/train/)。

### EMA差异的核实

[R15独立研究](MMD_R15_DEIMv2_research.md)第144行已记录：历史epoch补丁按累积边界调用EMA，包括AMP跳过optimizer的边界；[R28研究](MMD_R28_astra_research.md)同样要求分列真实步数。R34逐轮记录的累计差额在第1/23/51/68/74/86轮依次成为6/7/8/9/10/11，之后至100轮保持11。现有计数与历史AMP跳步语义一致；未把每次差额伪称为单独记录的overflow事件，也未把12500称为成功Adam更新数。

保留历史实现与权重，不回改、不重训。R38/R39的“成功optimizer才推进EMA”是新工程合同，不能反向改写本次训练身份。fit stderr只有现存GradScaler弃用提示；收尾无异常退出。

## 2. 历史证据与复用

- **V16**：沿[R31/R32最终报告](MMD_R31_R32_final_report.md)、`r32_cross_recipe.json`及正式项目包复用。19流、总20.5：12路YOLO合计3.5；R/旧D/F/增强W分别2/2/4/4；R6/R7各.5；旧XFinal4。W完整四窗增强在top100前入融合；R6/R7作证，原RealCredit全量头生产。
- **R28 Train1400**：Final100统一单模raw54.390363%、NMS54.378229%；Best93 raw55.998586%。原V10 add4较替换L亲本更合理。V16内旧X上线实测相对V17 +0.4pp，支持保留其独立轨迹的比赛价值，不能据Full训练内成绩把旧X判为无用。
- **R33 Best93续训**：原100轮完整结果已存在，本次只读复用。94–100轮原生AP为55.5422/55.6878/55.5849/55.7395/55.9370/55.7075/55.9424%。最终统一raw55.725879%、NMS55.625125%；V16固定槽位59.358844%，对V16 **−.073635pp**，AP90 **−.654828pp**；对原Best93融合−.024302pp。既有结果不足以优先追加续训或替代生产旧X，本轮采用固定R34终点。[R33原报告](evidence/r34/final/original/runs/ops/r33-best93/evaluation/report.json)。
- **R29**：单亲本四窗改善与强池追加失败并存；FullLocal作为同槽增强比新增成员合理，后续V12线上57.7%已有生产价值。当前V16已经包含完整四窗W。本轮Full已有大量全图新定位，尚无Full局部视图能带来强池额外收益的证据，故未追加局部GPU推理。
- **R35**：高IoU损失主要在输入及融合几何，非最后100预算。其旧池880个.90输入→融合损失不是可兑现AP；直接复用历史结论，不重算Oracle或重开R23–R27旧池精修。
- **R38/R39接口**：复用便携 `r38_r39_credit.py` 的原32维特征/原头推断表达式。主R34评分先逐图精确重放600图V16；本轮V19生产接口与主评分600图逐值一致。正式阶段还对历史V16的1000份TXT进行字节重放。

## 3. H600统一比赛评分

600图、4028原始GT、364场景；所有新模型推理为FP32官方RGB1024/ImageNet、query×class原生top300、阈值0、原图裁边归一化。统一评分遵循原比赛匹配、cutoff与最多100框；没有用训练原生COCO数字替代比赛AP。

单位%，训练内结果不与独立验证混写。

| 候选 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| 历史V16 OOF参考 | 59.432479 | 84.862685 | 63.996894 | 27.955677 | 8.876557 |
| Full raw → V22 | 77.959071 | 96.860906 | 87.931857 | 47.003624 | 26.643546 |
| Full NMS .70 | 77.638330 | 96.655984 | 87.455974 | 46.750628 | 26.555944 |
| V19：替换旧X×4 | 65.932533 | 89.632579 | 73.779724 | 32.181788 | 12.502430 |
| V20：保留旧X，追加Full×4 | 65.199623 | 89.365959 | 72.519831 | 31.717299 | 11.367048 |
| V21：旧X2 + Full2 | 63.253672 | 87.771564 | 69.984660 | 29.806190 | 10.846354 |
| V23：Full锚框 + 非关联V16补充 | 77.638992 | 96.660683 | 87.455309 | 46.750628 | 26.555944 |

完整实测精度、逐类IoU表、候选SHA见[主评价](evidence/r34/final/original/runs/ops/r34-x-full/evaluations/attempt-20261203T111507077Z-5c5c7548/report.json)、[机制研究](evidence/r34/final/original/runs/ops/r34-delivery/study-01/output/report.json)、[Full锚框研究](evidence/r34/final/original/runs/ops/r34-delivery/anchor-01/output/report.json)。研究只做三种预选接入机制及追加授权的一种Full主导机制，没有权重网格、head拟合、checkpoint搜索或bootstrap包装成泛化结论。

### 逐类与尺寸

| 类别 | 旧X raw | Full raw | V16 | V19 | V20 | V21 |
|---|---:|---:|---:|---:|---:|---:|
| person | 51.544 | 68.728 | 56.942 | 60.906 | 60.247 | 59.179 |
| boat | 63.441 | 87.328 | 66.469 | 75.037 | 73.790 | 71.509 |
| animal | 58.279 | 80.340 | 62.285 | 67.127 | 66.757 | 64.938 |
| seat | 73.307 | 91.079 | 78.443 | 84.283 | 83.323 | 81.941 |
| sign | 42.522 | 75.962 | 46.410 | 56.225 | 54.824 | 52.088 |
| bicycle | 44.070 | 69.948 | 48.999 | 55.299 | 54.692 | 52.200 |
| car | 51.420 | 70.853 | 57.920 | 62.412 | 61.485 | 60.348 |
| ball | 27.818 | 69.046 | 33.648 | 46.064 | 46.295 | 42.382 |
| light | 47.689 | 74.505 | 56.327 | 62.465 | 61.794 | 59.954 |
| garbage can | 57.882 | 80.543 | 63.250 | 69.852 | 69.783 | 66.148 |
| uav | 56.219 | 72.127 | 59.510 | 62.412 | 61.916 | 60.868 |
| tricycle | 78.493 | 95.050 | 82.987 | 89.109 | 87.489 | 87.489 |

尺寸沿历史area-restricted诊断，以原图面积32²/96²分组，**不是标准COCO APs/m/l**。小/中/大GT为459/1850/1719。

| 候选 | 小目标AP | 中目标AP | 大目标AP |
|---|---:|---:|---:|
| V16 | 36.2953 | 47.9247 | 76.3760 |
| Full raw / V22 | 57.0474 | 71.2185 | 90.0273 |
| Full NMS70 | 57.1180 | 70.8006 | 89.7902 |
| V19 | 43.9146 | 54.9284 | 82.6000 |
| V20 | 42.5065 | 53.9708 | 81.7192 |
| V21 | 40.7114 | 51.7584 | 80.3262 |
| V23 | 57.1180 | 70.8005 | 89.7915 |

尽管训练内普遍改善，小目标.90覆盖Full raw仍仅61/459，V19为38/459；中目标602/1850与399/1850。全量训练没有消除尺度定位瓶颈。这是条件诊断，不直接预测Test类别/尺寸收益。

## 4. 新旧X互补、排序和融合保留

以下是**每GT独立最大同类IoU覆盖**，允许一框覆盖多个GT，不是一对一召回或Oracle AP。

| 对照 | IoU .50 新增/损失 | .75 | .90 | .95 |
|---|---:|---:|---:|---:|
| Full-NMS vs 旧X-NMS | 151 / 3 | 726 / 30 | 858 / 50 | 566 / 26 |
| V19 vs V16 | 72 / 5 | 277 / 23 | 283 / 32 | 133 / 14 |
| V20 vs V16 | 70 / 5 | 246 / 26 | 232 / 18 | 116 / 3 |
| V21 vs V16 | 64 / 5 | 222 / 25 | 184 / 21 | 83 / 4 |

Full相对完整V16实际19流输入池，raw新增.50/.75/.90/.95覆盖为12/94/315/266；经一次NMS剩12/83/276/233。这些GT在V19最终仍覆盖9/59/77/42，V20为8/58/74/39，V21为5/55/72/37。**新增检测信息存在，但精确几何并未全部转化为融合后的覆盖。**

V19全部WBF簇到最终100仅丢14个.90覆盖、0个.95覆盖，V20为15/1，V21为17/2；继续扩大末端预算并非本轮优先。WBF能同时改善和损害坐标，不把新增差额全部归因于某一因素。

### 相关性与重复

- 新旧X逐GT最佳IoU Pearson **.69684**、Spearman **.78149**，有关联也有剩余差异。
- Full NMS中score≥.05的13765行，与旧X同类最大IoU≥.50/.75/.90的行数11610/8400/3636，即84.34%/61.02%/26.42%。这些是最近邻描述，不是一对一候选去重率。
- 11610对关联候选的score Spearman **.77353**，Full−旧X置信度中位 **+.017826**。
- 全NMS候选旧X161090行、Full150569行。置信度中位 .005923→.009466；score≥.5行3820→3806，数量相近，同类GT重叠≥.90比例26.75%→48.27%。较低score区间未全面变好，不能把整体置信上移当成已校准质量。
- 正确.90候选位于本图score前10的GT数1017→1791，前100为1078→1887。说明本轮精确框不只是低分尾部新增；同样受到训练内偏差。

**透明更正：** `study-01`初版 `first_correct_rank`误用NMS按类分组后的存储顺序；AP/融合/置信分桶/覆盖均不受影响。后续 `diagnostics-01`只更正score排序统计并补尺寸AP，原件保留。权威排序字段为[补充报告](evidence/r34/final/original/runs/ops/r34-delivery/diagnostics-01/output/report.json)中的 `confidence_sorted_first_correct_rank`；源码已修正，不重跑主研究。

## 5. 五套正式冻结方案

权威定义：[mmd_r34_production.json](../mmd_r34_production.json)，SHA **`f677f09b1b4fc3bb4ec74681e497e589a3a2a367fd6d9333ddf62380044afbb8`**。冻结发生在Test推理之前；包含每版完整有序成员/数值权重、模型/候选/头身份、后处理、推荐依据与风险。

| 版本 | 相对V16变化 | 机制与风险 |
|---|---|---|
| **V19** | 最后旧X4换Full4，总20.5 | 最小结构迁移；保留成熟异构底座。会失去旧X独有框；训练内偏好可能夸大Full价值。 |
| **V20** | 完整V16后加Full4，总24.5 | 保留旧X轨迹；历史X线上+.4pp支持其潜在互补。相关X家族8/24.5可能重复计权、稀释精确框。 |
| **V21** | 旧X2+Full2，总20.5 | 家族总预算维持4，保留双亲本；仍是两路WBF支持数，不等于完全消除重复投票，Full影响减半。 |
| **V22** | 仅Full原生流 | query×class top300→原cutoff/合法框/稳定score top100；无额外NMS/WBF/学习头。保留Full坐标及排名；缺少异构/模态修正。 |
| **V23** | Full主导坐标，V16作补充 | Full先类内NMS.70；坐标/score原样保留。仅加入与全部Full锚框同类IoU均<.50的V16最终框，score×.5；联合cutoff/top100。没有坐标平均和新头拟合。 |

V19–V21：其他前18流顺序/权重不变，WBF .75 avg/no-overflow，R6/R7为唯一证人；原32维RealCredit、pretop200、`sqrt(WBFscore×clip(utility,.001,1))`、`>float32(.001)`、最终100不变。H600传对应原折头，Test传原全量头 SHA `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`。

### V23的实测与局限

最终60000框中59604为Full原框、396为非关联V16补充；Full-NMS的.75/.90/.95覆盖全部保留，.50多1个。相对V19，.90新增509/损失104，.95新增429/损失68。它实证保护了Full的几何信息，同时也失去部分平均融合产生的好框。

V23−Full-NMS训练内mAP仅约 **+.000662pp**，不支持“补充已证实明显有效”；本轮不为小差继续搜门槛。Full误框会挡住同类关联的更好V16框；不同评分体系的`.5`只是预定保守衰减，并非概率标定。V22/V23正式提交价值在于检验新信息主导的机制，不能因为训练内单模AP更高就宣布线上优于V19。

## 6. 正式运行与交付记录

正式运行根：`runs/ops/r34-delivery/`。生产GPU任务 `MMD-R34-Delivery-test-01`；冻结之后读取官方Test身份和实际图像SHA，逐图原子缓存，所有方案共享 `cache/R34-Final100-Test1000/`。正式融合由独立CPU任务执行，复用V12四窗、R6/R7、旧X及全量头。

原生Test导出于 **2026-12-03 11:38:00.558628 UTC** 完成；1000图新计算、0图重用，299955条原生候选（裁边后退化行按原契约剔除），主体299.031秒、GPU peak reserved554 MiB。候选SHA **`7563fe4ea856b87693c4d1f47d14dee98ae8e95e38abda6a222bfc86bd8460d9`**。新label-free适配器在8张既有H600样本上与官方loader的CPU输入逐值一致，没有重复检测前向；实际加载EMA指纹与H600一致。

训练完整stdout保留远端原路径，3050532 B、SHA `3b51a02b594c3485abe8a964caa4a855f5c04bf2c55450375202d102d7319af1`；[SHA与末条训练记录](evidence/r34/final/training_stdout_identity.json)。

### finish-01 正式完成回执

既有CPU任务 **`MMD-R34-Delivery-finish-01`** 于 **2026-12-03 11:46:22.2560932 UTC** 正常结束，未重启。`exit_code.txt=0`、子进程 `Code=0`、调度器 `LastTaskResult=0`、状态Ready；`CleanupOk=true`、`ActiveProcessesAfterCleanup=0`、`TimedOut=false`。封包 `complete.json` 于11:46:21.539703 UTC写入，CPU融合与封包总计317.828秒，五版 `exit_code` 均0，`v16_replay_images=1000`。

原有生产格式检查已通过：每版均为1000份平铺TXT、总100000框、12个允许类别、每图最多100框；检查涵盖官方图像名、6列格式、合法框/置信度及边界容差。每套代码包为单独版本根目录、746文件，原生产 `verify_package` 已验证文件集合、逐文件字节数及SHA256；提交manifest绑定对应results SHA、冻结配方、原生候选及checkpoint。收尾只核验已有回执和传输SHA，不重复融合、GPU推理或研究验收。finish stderr保留WBF跳过零面积边界框的警告，日志身份已登记，未将警告隐藏或误写为任务失败。

完整签名：[complete.json](evidence/r34/final/original/runs/ops/r34-delivery/v19-v23/delivery/complete.json)；远端实际文件SHA、调度状态与GPU快照：[delivery_remote_receipt.json](evidence/r34/final/delivery_remote_receipt.json)；Mac签收：[delivery_local_receipt.json](evidence/r34/final/delivery_local_receipt.json)。

| 版本 | results.zip SHA256 | project_version.zip SHA256 |
|---|---|---|
| V19 | `4b38387c64033f5fae0aec0704d10f429f4094a053c6e1f0bd0c3250dd58d139` | `e7853d8121b674498eb8dce3340d340e3139ea686f0992c9da1309f40f76a1b4` |
| V20 | `2ae187a671253b628305712a3660e7fe80a8da985e0e3a75a9c3cdc8ada0d21f` | `d20fe5f76d1b9e5fa55d808bf81383587f721e58e9fde5416c72e457f8d39e08` |
| V21 | `319de0e9f20d83da16274ae5164622dfb6812a3ed734e51d18dda9d58bbb92c6` | `d2b90336555a37c9d1279b5103ca6beada15b8d1d721856e282c78936dc7f9b2` |
| V22 | `4dc2530a296255d71013dd87c84a50b98a4156f38edcdf05fa81f6c453539845` | `21f0d61a075f14606976d9b9e4933bcb269621792305d3c7042ddba728735dd8` |
| V23 | `3a5bf989840d082f04e1cb8d82b536f9b57a88f67ced8a849fde8091afad7727` | `cc220533bfc4d29b496e9dc7857ce2b4be7cd3330dc7534545d5ecfc0c354ff6` |

Mac正式资产根目录：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/`。以下每个版本目录均包含 `results.zip` 与其配对的 `project_version.zip`，必须成对使用：

- V23（优先）：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/V23/`
- V19：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/V19/`
- V20：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/V20/`
- V21：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/V21/`
- V22：`/Users/hualaiwu/Documents/mmd/runs/ops/r34-delivery/v19-v23/delivery/V22/`

正式包、融合预测和运行日志继续存放已忽略的 `runs/`，不进入Git；Git仅保存源码、冻结配方及报告/身份回执，原始stdout/stderr留本地与远端，不提交运行日志。平台上传由队长手动执行，本轮不等待线上成绩。


## 7. 证据索引与异常记录

- [原件根目录](evidence/r34/final/original/)按远端相对路径保存complete、全部100轮telemetry、配置、H600 report、评分、研究与启动器回执；大候选、模型和完整训练stdout留远端。
- 主H600 collect：`attempt-20261203T111110059Z-d7cc2ec8`；score：`attempt-20261203T111507077Z-5c5c7548`，均退出0。主评分85.375秒；机制研究131.344秒。
- 三项Full锚框契约测试在Windows原fusion环境通过：坐标/置信保留、跨类补充、空Full、NMS及联合100预算。原件在 `original/runs/ops/r34-delivery/contracts/`。本地系统Python额外调用因未装NumPy在导入阶段阻塞，未安装依赖；验收依据为实际生产环境成功记录。生产迁移依赖真实600/1000图重放。
- SSH首次PowerShell变量双层引用错误发生于只读查询，改为UTF16 EncodedCommand；两次传输/只读调用超时后定向重传，无GPU重复。Luna只读委派因认证失败未执行，历史核对由主会话完成。没有安装依赖、下载数据、改训练或触碰队友服务器训练。
- Windows长任务由Task Scheduler持有、私有Job Object管理，stdout/stderr直接分文件，最终退出码持久化，允许SSH/Agent断开。仍沿原Interactive principal要求Windows用户登录；没有把它宣称为注销/重启自动恢复。

## 8. GPU释放、Git与结案

远端 **2026-12-03 11:48:16.5952178 UTC** 快照：test-01与finish-01均Ready、调度退出0，无Running/Queued的MMD任务、无Python工作进程；RTX 5050利用率0%，390 MiB为桌面/系统显示进程占用，无模型计算进程。生产GPU已释放。未发现R38注册任务、`runs/ops`下R38运行目录或Python执行进程，确认本轮未启动R38。

本次仅接收既有finish-01产物、验证传输身份、补齐最终报告及提交个人origin。冻结文件SHA仍为 `f677f09b1b4fc3bb4ec74681e497e589a3a2a367fd6d9333ddf62380044afbb8`，六个绑定源码SHA均保持一致。其他未提交的tx_monitor文档/工具/测试及其 `.gitignore` 改动保留原状。

Git交付以 `chore: finalize R34 V19-V23 production delivery` 提交封存本报告、冻结配方、R34交付源码和必要回执，推送个人 `origin/main`；官方 `upstream` 保持 `Hongyao-Chen/MMD_baseline`。精确提交与推送回执保存在本机 `runs/ops/r34-delivery/receipts/git_delivery_receipt.json`（不入Git，避免提交身份自引用）。

**五套交付保留，V23优先；R34结案。不等待线上成绩，不启动R38，不追加研究或重复验收。**
