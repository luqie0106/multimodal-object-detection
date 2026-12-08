# R44 双机制试验性生产：V34–V39

用户授权TransferExpanded和ExpandedContext均进入正式试验，不以部署复杂度或历史H600`.0167pp`差额排除后者。V30/V32的用户回报成绩同为59.9%，并列冠军；完整冠军及V28–V33资产保留，所有提交仍由用户手动进行。

## 冻结配方

[完整配方](../research/r44_production/recipes.json)在新Test融合前确定。三种亲本组合分别对应两套当前冠军及R44原研究的直接生产上下文；两机制分别获得试验机会，没有权重/NMS/头容量参数网格。

| 版本 | 已签收基底 | 机制 | 生产头 |
|---|---|---|---|
| V34 | V30：Best4+C4、无额外C3 | TransferExpanded | 原全量32维RealCredit |
| V35 | 同V30 | ExpandedContext | V30组合适配的35维头 |
| V36 | V32：Best2+Final2+C4 | TransferExpanded | 原全量32维RealCredit |
| V37 | 同V32 | ExpandedContext | V32组合适配的35维头 |
| V38 | V28：C3+Best4+C4 | TransferExpanded | 原全量32维RealCredit |
| V39 | 同V28 | ExpandedContext | 原R44训练数组拟合的35维全量头 |

每项均保留完整历史V20，包括12路YOLO、RT/DEIM/RF、完整四窗W、R6/R7/旧X和Full。没有替换检测器、重新推理或修改已签收版本。WBF75/avg及各基底原始流顺序不变，C4进入WBF仍NMS70；扩展池额外使用C4-NMS90和Best-NMS70。

## 输入与头合同

- 原生替代候选用`原始分数×实际来源权重/当前WBF总权重`，不是统一强行乘4。V28/V30的Best权重4，V32权重2；C4始终权重4。总权重分别36.5/32.5/32.5。
- 三种候选身份固定为WBF0、C4=1、Best=2。Final与C3只在WBF中贡献，不伪装为Best或未见过的新kind；精确同类同坐标仅保留最高初始分数候选。
- 旧头32维顺序保持：context及R6/R7容量受限信用。新头只在末尾追加3列kind one-hot，总35维float32。模型加载检查维度并绑定SHA。
- 新头沿原固定HGB参数。V28复用原401647行训练数组及已有OOF证据，只做全量部署拟合；V30/V32按各自亲本组合和预算生成noFull代理、做原五折场景隔离诊断，再各拟合全600部署头。全量头的训练内分数不称为OOF。
- 适配不读Full候选；代理总权重分别32.5/28.5/28.5。正式生产包含Full，总权重按真实来源重新计算；这与历史生产亲本变化一起构成明确的部署分布迁移，不伪称已由OOF完全消除。适配分数不决定是否保留这六项配方。
- 重打分`sqrt(initial_score*clip(utility,.001,1))`，类内NMS90、Top100、8位TXT。无新的局部投票或几何解耦参数搜索。

## 执行与交付

Windows工作根`runs/ops/r44-production/`，新源码[research/r44_production](../research/r44_production/README.md)。每阶段独立计划任务、stdout/stderr、退出码和Job Object清理记录。先冻结源码/配方，再适配，随后绑定实际部署头及原生缓存SHA才进行Test融合。

每版合法性核验、包内SHA、隔离解包重放全部1000TXT字节比较；ExpandedContext新头随包交付，旧32维头及历史候选作为外部SHA绑定输入。新增GPU推理次数为0。Mac交付根为`runs/delivery/r44-v34-v39/`；最终回执完成后补充。

### 冻结与准入记录

- `prepare-01`退出0；[冻结清单](evidence/r44_production/freeze.json)绑定六配方、实际Windows源码、原生缓存出处和旧交付SHA。[输入合同检查](evidence/r44_production/contract-checks.json)核对Best2/4预算、C4预算、精确去重、35维列顺序/dtype及原R44池一致性。
- Mac与Windows全部新增生产源码SHA一致。只发现一个旧打包器`r38_round8_compact.py`的既存差异：Windows将旧C3/Round8配置在旧`files()`包中的后缀从`.yml`标为`.json`；本轮使用其`runtime()/replay_spec()`，这些函数一致。本轮没有修改旧打包器，实际Windows版本SHA已绑定，最终隔离重放检验真实生成闭包。
- `adapt-01`只生成两个新的noFull代理池；原V28训练数组先对既有研究回执SHA核验，再拟合全量部署头。固定13次新拟合（10个适配OOF、3个部署全量），不重复V28原五折或检测器计算。

### 适配完成与恢复记录

`adapt-01`在八个代理分片全部完成、尚未拟合任何头时，因既有Windows回执使用反斜杠而按正斜杠索引失败；`adapt-02`在恢复校验时因漏用已有SHA函数的名称引用失败，仍未拟合头。两次失败退出1及原始日志保留。校验并记录全部既有分片SHA后，`adapt-03`复用八个分片、不重复WBF，完成全部13次拟合，97.938秒、exit0、stderr0字节。

保留原[初始冻结](evidence/r44_production/freeze.initial.json)，两次执行修正分别由[amendment-01](evidence/r44_production/source-amendment-01.json)与[amendment-02](evidence/r44_production/source-amendment-02.json)记录。六配方、模型参数、候选规则及数值算法未变；最终实际源码绑定在[当前冻结](evidence/r44_production/freeze.json)。

[适配报告](evidence/r44_production/adaptation.json)的历史noFull代理诊断如下，非正式Test成绩，也不用于取消或重配六个候选：

| 对应组合 | TransferExpanded mAP % / Δ自身基准pp | ExpandedContext mAP % / Δ自身基准pp |
|---|---:|---:|
| V28代理 | 60.025514 / +.224457 | 60.042256 / +.241199 |
| V30代理 | 59.924294 / +.157311 | 59.807044 / +.040061 |
| V32代理 | 59.983360 / +.147188 | 59.947048 / +.110877 |

V28复用旧OOF；其他两行是本次固定协议适配OOF。新部署头另在全部600图候选上拟合，输入35列，三份模型均SHA绑定；监督未读取Full候选或Test候选。正式生产的Full迁移边界按前述保留。

### 最终交付记录（2026-12-04）

Windows `produce-01` 与 `receipt-01` 均以exit 0完成；Mac端[最终签收回执](evidence/r44_production/mac-delivery-receipt.json)也为exit 0。交付位于 `runs/delivery/r44-v34-v39/`，六版各有 `results.zip` 和 `project_version.zip`，共12个配对ZIP。

| 版本 | 冻结基底 / 机制 | 生产头 | TXT检测框数 | 项目包文件数 | Mac交付目录 |
|---|---|---:|---:|---:|---|
| V34 | V30 / TransferExpanded | 32维 | 100000 | 84 | `runs/delivery/r44-v34-v39/V34/` |
| V35 | V30 / ExpandedContext | 35维 | 100000 | 86 | `runs/delivery/r44-v34-v39/V35/` |
| V36 | V32 / TransferExpanded | 32维 | 100000 | 84 | `runs/delivery/r44-v34-v39/V36/` |
| V37 | V32 / ExpandedContext | 35维 | 100000 | 86 | `runs/delivery/r44-v34-v39/V37/` |
| V38 | V28 / TransferExpanded | 32维 | 99995 | 84 | `runs/delivery/r44-v34-v39/V38/` |
| V39 | V28 / ExpandedContext | 35维 | 99995 | 86 | `runs/delivery/r44-v34-v39/V39/` |

六个结果包各含1000个TXT；Windows独立解包重放均为1000/1000张逐字节一致，单版检测器前向次数为0。Mac签收核对了Windows回执中的结果与项目包SHA、ZIP完整性、项目包内部SHA清单、1000个TXT及坐标/类别合同；各版完整SHA和字节数见[Mac回执](evidence/r44_production/mac-delivery-receipt.json)、[Windows complete](evidence/r44_production/complete.json)与[Windows receipt](evidence/r44_production/receipt.json)。Mac只做ZIP/JSON/SHA静态校验，未进行模型推理或Test评分。

V30与V32原冠军包继续保留，V28–V33的既有配对包SHA均由最终receipt复核；本轮未自动提交。主机最终状态快照记录六个计划任务均已停止运行（State=Ready），produce与receipt最后退出码均为0；没有仍运行的R44 Python进程。produce日志含既有`Zero area box skipped`类警告，最终receipt未检出Traceback、Error、AssertionError或Exception。适配恢复尝试adapt-01/02的失败退出仍保留，adapt-03复用已完成分片并成功，无重复头拟合。

Windows部署绑定、complete、receipt及主机状态快照和Mac签收回执均已归档到[`docs/evidence/r44_production/`](evidence/r44_production/)。完整保留SHA绑定和日志清单以这些JSON为准。
