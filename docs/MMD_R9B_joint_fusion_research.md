# MMD R9-B：双路线交叉审查、联合融合与正式配置冻结

2026-11-26（JST），Codex独立完成。正式最佳仍50.8%，60%/70%为目标，截止2026-12-27。本轮仅本地CPU，未连接SSH/Git remote，未安装依赖，未执行GPU或真实Test1000推理/读取研究，未修改R8正在运行的代码、模型、缓存或状态。

## 1. 决策与交付

**GO：无学习RT前置NMS融合的工程准备。稳健默认w=1；CONDITIONAL：高收益增强w=4，建议作为本次优先准备的固定正式候选，人工启动/提交。** 两者都用已正式提交的**F2-replace十二路亲本 + 现有RT-1400末轮last.pt**。不等待RT-full、不采用仍在运行队列中生成的F3，不自动根据平台结果切换方案。

| 层级 | H600配置 | mAP50–95 | 相对F1 Δpp | 95%场景配对CI，pp |
|---|---|---:|---:|---|
| 稳健默认 | RT-NMS .70，平铺w=1 | 51.285572% | +1.440712 | [+1.077686,+2.038178]，复用Claude原统计 |
| 高收益增强/本次优先正式候选 | RT-NMS .70，平铺w=4 | **52.983937%** | **+3.139077** | **[+2.091218,+4.059053]** |
| 结构储备 | F1先汇成一路，再与去重RT等权WBF | 52.675961% | +2.831102 | [+1.285710,+4.133646] |
| 学习式储备 | 去重后固定五折OOF校准＋晚期NMS | 51.995818% | +2.150958 | 本轮未重复Bootstrap；未超过简单无学习强控制 |

w=4相对直接匹配控制w=1额外**+1.698365pp，CI[+.940596,+2.238648]pp**；相对F1、w=1的总AP正向比例均200/200。12类、五个场景分折、固定9类宏及新/旧场景均改善，故不因事后选择风险忽略其实际价值。但w=4属于历史H600事后探索；置信区间不修复选权偏差，因此保留增强身份，不宣称独立测试泛化最优。

独立冻结配置：`mmd_r9b_default.json`、`mmd_r9b_enhanced.json`；生产入口：`r9b_submission.py`；融合核心：`r9b_fusion.py`；后台启动器：`run_mmd_r9b_submit_windows.ps1`。**本轮停止搜索，不继续扩到更大RT权重或更多校准器。**

## 2. 双报告交叉审查

读取本地两份R9报告、Codex全部原始结果/配置/脚本、Claude的`r9_cpu/`、`runs/val/mmd-r9-cpu/`及`docs/evidence/r9_claude/`，并核对R8最新执行计划、全局台账、F1/F2/F3注册和实际评分/导出/提交代码。没有重新开展文献研究。

### 2.1 身份与约0.04pp差值

双方F1精确为.4984485990872848、RT为.4977380298070917；H600清单SHA、四新增F1缓存和RT原始候选SHA一致，600图/4028GT、12类及严格101点比赛AP口径相同。RT缓存SHA为`4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725`。RT为1400训练、100ep/1024/b2/AMP、预登记last.pt；不是RT-full。

| 项 | Codex稳定去重路线 | Claude稳定去重路线 |
|---|---|---|
| RT NMS | 类别内.75，严格抑制IoU>阈值 | 类别内.70，相同严格比较 |
| NMS输入 | 原始300查询 | 相同原始300查询 |
| 提前Top100 | 推荐路径不截 | 不截 |
| 原始conf | .001导出，原WBF .001过滤及原submit严格阈值 | 同左 |
| WBF | 原12路+RT，.75/avg/overflow=false，RT权重1 | 同左 |
| 结果 | 51.2467930759% | 51.2855721299% |

差**.0387790540pp**对应NMS阈值差异，不能称为独立复现失败或显著方法差异。.75保留142016个RT查询，.70保留134019个；本轮不扫描阈值，统一.70是复用已有有支持的明确契约。

### 2.2 “分层融合”不是同一实验

- Codex旧`two-stage-wbf`：整个F1先Top100作为一路，与**未NMS**的RT原始300查询二路等权，46.3392%。不是Claude的六亲本结构。
- Codex旧`parent6-with-rt`：五YOLO亲本各内部WBF再等权、RT仍未NMS，49.5945%。
- Claude`RT+hier-equal`：同五亲本内部保留原视图权重、内部不Top100，**RT先NMS .70**后作为第六亲本，52.164964%。因此不能将差异解释为“某个Agent分层错误”或直接比较名称。
- 单成员亲本在Claude保留原流，在Codex也经过一次WBF；亲本顺序也略不同，造成无RT分层49.500238%与49.497535%的微小差别。两者均低于F1，说明当前没有直接证据要求强制亲本等票。

### 2.3 机制与过度结论纠正

1. Claude追踪显示多RT查询入同簇22505→84，说明RT自重叠查询是重要损失因素。NMS同时改变簇成员、分数、几何和排序，不能精确归因全部损失或分摊pp。
2. `yolo_multi_same_model`实际上按WBF**视图索引**统计同一路重复入簇，并非按训练亲本归组；约.8%不能证明不同YOLO视图没有重复投票。反过来，相关视图存在也不证明其总体有害。
3. WBF源码允许多框入簇，没有强制“一模型一票”的通用契约；不能把这概括成已证实的实现bug。
4. `coord_noRT`/`score_noRT`保留RT影响的簇形成，且`score_noRT`丢弃RT独有簇、改变分数分母；不是可加的纯因果分解。去RT几何后AP90更高、总AP更低，也不能推出“WBF完全没有破坏定位”或“全部损失来自坐标”。旧结果直接复用，不重做。
5. 原独有候选统计要求与**任一YOLO原始框**都无同类IoU≥.5；即使YOLO框是误检也会排除RT。98/6是符合条件的预测几何命中数，不能自动解释为不同真实GT个数。该规则或一次注入负例不否定所有独有召回方法。
6. YOLO26当前实际导出为`end2end=False`的one-to-many/dense路径，自带NMS .70；不能按one-to-one/NMS-free假设分析。D-FINE等未来架构必须核对实际候选，再决定是否额外NMS，不统一强制.70。
7. 两份报告的实验共享H600与模型来源，是独立分析交叉印证，**不是两份独立泛化数据**。
8. Claude“w1占13路7.7%”混淆路数与权重：F1权重和11，加w1总12，占8.33%；w4占4/15。配置算术不等于实际簇贡献。

### 2.4 权重结果完整性

原`d5_weight_unique.py`测.5/1/1.5/2；`d8_weight_folds.py`另测1/2/3/4。现存`d8`保存精确总Δ、AP90Δ及五折Δ，没有保存每权重完整逐类AP、AP50/AP95或预测缓存。故本轮**仅为w4补统计所需预测一次性重建**并精确校验既有mAP，非重做权重搜索。w=.5/1/2/3的既有数值直接引用；未向w>4扩展。

## 3. 有限联合实验

实现`r9b_research.py`，复用原F1加载器、候选/分折、项目WBF/评分、Claude追踪及Codex固定校准函数，最终预测全部保存，便于后续直接统计而不重复推理。

### 3.1 亲本结构与RT权重的匹配

平铺保留原YOLO权重和11，RT权重2.2时RT先验权重比例为1/6；六亲本等权也是1/6。第二个更细控制把每亲本原视图权重除以该亲本权重和，使五亲本各总1、RT总1。

| 固定结构 | mAP50–95 | AP75 | AP90 |
|---|---:|---:|---:|
| 原平铺，RT w1（既有） | 51.285572 | 56.605313 | 17.980296 |
| 平铺原YOLO权重，RT w2.2 | 52.088289 | 57.068240 | 18.623790 |
| 平铺每亲本总权重归一为1，RT w1 | 52.038616 | 57.595579 | 18.862643 |
| 六亲本两阶段等权（既有） | 52.164964 | 57.899296 | 17.474357 |

分层相对两个比例匹配平铺控制仅+.076675/+.126348pp，AP90反而更低。不为这两个小差异新增Bootstrap或结构搜索。**匹配的只是总先验权重比例，非严格等效权重**：内部融合会改变支持惩罚和分数分母，坐标权重、簇形成路径及内部候选数不同；不能宣布分层数学等价于RT提权。

### 3.2 去重与质量校准联合

复用原固定分折：每折480图拟合、120图预测，364场景整组隔离。校准器仍为每源10箱、先验计数2、PAV单调、线性插值；未改变分箱、特征或先验，未作参数搜索。源为F1最终100框与RT-NMS .70全部查询；标签为原分一对一十阈值TP均值，未用目标折标签拟合。

| 方法 | mAP50–95 | 对直接匹配控制的Δpp |
|---|---:|---:|
| F1+去重RT，原分合并晚期NMS | 51.229615 | — |
| 同两源，五折OOF校准后晚期NMS | 51.995818 | +.766203 |
| F1先汇一路+去重RT，二路等权WBF | 52.675961 | — |
| 同原始簇/原几何，OOF分数只用于最终簇排序 | 52.484046 | **−.191916** |

最后一个方案的聚类与几何仍使用原分，校准值只替换最终平均簇分，是真正部署可得信息的分数/几何解耦；不使用GT/场景标签作正式预测输入。600图/60000个Top100框的原分追踪与库输出核对通过，最大坐标/分数差2.171e−7，小于1e−6容差；不是声称浮点逐位完全一致。校准虽有局部正向信号，未超过简单无学习强控制；旧52.029105%的OOF方案也不因新实验而冒充独立确认。本轮不再为这些低优先路线重复Bootstrap/拟合部署映射。

学习式结果均为600张OOF预测汇总AP，不是五折AP的平均；场景ID仅用于评估隔离，不进入部署。已有OOF条件Bootstrap不包括重拟合方差，H600历史选模/方法选择偏差仍在。

## 4. 高价值候选的统计准入

复用`r9_validate_cpu.py`及缓存贪心匹配/严格AP加速。364场景、200次配对、种子20261124；为新候选与匹配控制生成同一次抽样下的差值。默认w1原有可靠区间直接复用；本轮匹配差值中的w1参与共享抽样是形成新配对对照所必需，不新增一轮独立默认方案探索。

### 4.1 完整指标

| 方案 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| F1 | 49.844860 | 74.414228 | 54.502096 | 17.465311 | 5.917240 |
| RT-NMS .70 w1 | 51.285572 | 75.688238 | 56.605313 | 17.980296 | 6.023046 |
| RT-NMS .70 w4 | **52.983937** | **77.766437** | **57.627237** | **20.596601** | **5.983414** |
| 二路无学习WBF | 52.675961 | 78.449779 | 56.425121 | 19.543956 | 5.694025 |

| w4指标 | 对F1点估计Δpp | 对F1场景95%CI | 对w1额外Δpp | 对w1场景95%CI |
|---|---:|---|---:|---|
| mAP50–95 | +3.139077 | [+2.091218,+4.059053] | +1.698365 | [+.940596,+2.238648] |
| AP50 | +3.352209 | [+2.161206,+4.425434] | +2.078199 | [+1.206868,+2.774651] |
| AP75 | +3.125141 | [+1.294335,+4.632210] | +1.021924 | [−.176132,+2.131264] |
| AP90 | +3.131290 | [+1.101309,+4.876813] | +2.616304 | [+.700356,+3.847966] |
| AP95 | +.066174 | [−.783386,+.827695] | −.039632 | [−.950955,+.525856] |

AP95没有稳定提升证据；不能称全IoU全面改善。二路方案对F1总AP CI[+1.285710,+4.133646]，对w1额外+1.390389pp、CI[+.116177,+2.262510]；AP75/90/95的区间仍跨0且uav略负，保留为结构储备而不扩大部署配置。

### 4.2 类别、场景与尺度

w4逐类Δpp：person+2.1104、boat+9.0334、animal+2.3963、seat+3.2304、sign+1.3910、bicycle+1.1283、car+1.8347、ball+4.0153、light+.8140、garbage can+2.6226、uav+.8667、tricycle+8.2258，12类均正。固定9类宏**+1.821603pp**（w1为+1.175474pp）；稀类贡献较大，但常见类也有一致改善。

统一Codex场景大小均衡五折各120图，w4相对F1：+1.25273/+3.15029/+2.99060/+3.06854/+3.71919pp，五折均正；这是固定方案分折复核，不是假装新的训练OOF。留一场景后总增益[+2.737907,+3.422942]pp，无单场景决定正负。与Claude按排序场景轮转的五折不同，不能逐行直接对照两套fold编号。

同一11类novel宏37.084713→43.494721%，+6.410008pp；seen52.982807→54.963585%，+1.980778pp。仍是H600子集，不能称真正全新场景盲测。

按项目已有面积诊断AP，w4小/中/大目标29.385973/42.758192/67.502197%，对F1的26.530331/40.008931/62.052491%均改善。各桶使用该桶有GT类别，不能冒充官方COCO尺度AP；原图尺寸、GT支持及几何覆盖保存在统计JSON。

### 4.3 风险与层级

- **稳健默认GO**：NMS.70/w1，无拟合、先前预登记权重，完整12类正、既有场景CI正。
- **高收益增强CONDITIONAL/优先正式准备**：NMS.70/w4，增益不仅来自最高总分，还获得AP90、9类宏、12类、五折及匹配CI支持。条件是历史H600选权偏差与部署亲本迁移尚未独立确认；不是代码或缓存故障。
- **结构储备CONDITIONAL**：F1汇成一路后与去重RT WBF，有真实净增益，但相对默认高IoU不稳定、没有超过更简单w4。不新增第三套正式提交配置。
- **当前配方NO-GO继续搜索**：去重后校准未超过简单强控制；独有注入旧规则、未去重分层、机械单方坐标负例保持停止。不否定其他校准/召回/几何机制或DETR家族。

所有区间条件于当前模型/候选和既定方案，未校正多重方法选择，未涵盖训练种子、真实场景漏连、部署域偏移或校准重拟合方差。两份报告共享H600，不能据此宣称独立泛化证明。

## 5. 正式部署实现与冻结边界

### 5.1 为什么用F2-replace + RT-1400

F2-replace是已提交50.8%的确定亲本集合，仅相对研究F1替换四个R1视图为R1-full，其余旧八路及权重不变；现有缓存、哈希、ZIP和验证链可复用。F1虽与H600研究组合精确一致，但正式已被F2超过；F3额外替换R0/B2Long三视图，仍在R8队列中，等待它既增加迁移变化也阻塞低成本准备。本轮固定F2，不按F2/F3的训练内H600分数选配方。

**F1/H600 +3.139077pp不能直接加到正式50.8%**。R1-full与RT-1400的相对分数、几何、重复支持可能变化；F2迁移是未验证风险，w4不是正式平台成绩。保留当前50.8%可回退材料及F1/F2/F3全部冻结配置/原缓存。

### 5.2 独立入口

`r9b_submission.py`提供preflight/collect/pack/verify/project：

- preflight复用既有RT epoch100 inspector、F2候选/官方ID/基线验证及项目依赖闭包；缺依赖或身份异常在GPU前失败。
- **collect是唯一GPU入口**：复用现有`r7_rtdetr.collect`，RGB/1024、batch1、FP32、rect=false、conf=.001、原始300查询、nms=false，完全保持H600已验证导出协议。已有合法原始缓存直接复用，错误/不完整缓存Fail Fast，不覆盖后重推理。
- pack只CPU：RT前置类内NMS .70，不提前Top100；13流原WBF .75/avg，原F2十二路权重，RT固定1或4；最终每图≤100。没有学习表、场景ID或GT部署输入。
- verify重开官方ID、候选sidecar/摘要、checkpoint、配置、manifest和结果ZIP；project生成含逐文件SHA索引的代码包，数据/权重不入包。
- manifest登记实验ID、全部候选/模型身份、配方与代码摘要、框数及原始基线。两配方共用一个RT原始导出，切勿为另一个权重重复GPU推理。

`run_mmd_r9b_submit_windows.ps1`为**独立计划任务MMD-R9B-Submit**，按阶段stdout/stderr直接分文件，记录process/exit/status。复用原Job Object；SSH断开后由计划任务继续。Start使用共享GPU互斥锁，检查`MMD-`及`MMD_`任务和GPU Python进程，原Night运行则拒绝；不停止或改写它。Recover只走CPU、绝不调用collect，需完成的原始RT缓存。停止仅发本任务的协作请求。

新原始RT输出默认在`runs/val/mmd-r9b-submit/source-20261126-101940/candidate-export`，避免写入R8缓存；若已有其他位置的同协议合法RT Test1000缓存，可通过`-RTCache`显式只读复用。没有自动搜索未知缓存或读取Test1000做研究。

### 5.3 验证状态

生产依赖闭包306文件核验通过；合成1000ID/三模态空占位文件/候选缓存完整跑通preflight→复用缓存collect（禁止模型调用）→两配方pack/verify→project及重复project校验。测试覆盖错误权重/NMS/预截断、错误RT checkpoint、同类重复/跨类保留、NMS不预截100、manifest篡改、追踪/库几何一致性、后台日志/锁/CPU恢复分支。

完整相关测试12项通过；最后针对新R9-B六项测试再次通过。**这些是合成数据与CPU代码测试；本机无pwsh，Windows计划任务/PowerShell执行仍待用户实机验收，未冒充已在Windows启动。** 真实Test1000尚未运行，没有伪造最终提交ZIP。

## 6. 用户可直接执行的命令

以下只交付，不由Codex执行远端命令。推送不含正在运行的Night/E1/F3/YOLO26依赖变更；两个旧RT提交辅助文件未被Night调用，仅供复用/代码包闭包。也可在Mac直接运行`zsh r9b_push.zsh`执行下述同一份精确增量推送。

### 6.1 Mac增量推送

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file r9b_submission.py \
  --file r9b_fusion.py \
  --file run_mmd_r9b_submit_windows.ps1 \
  --file mmd_r9b_default.json \
  --file mmd_r9b_enhanced.json \
  --file r9_cpu/d2_rt_duplicates_lib.py \
  --file r9_cpu/util.py \
  --file r8_rt_submission.py \
  --file run_mmd_r8_rt_submit_windows.ps1
```

### 6.2 Windows启动（等待当前R8队列完整结束）

无需猜测数据ZIP路径：从已有Night计划任务参数**只读提取**当时的TestZip。提取失败应填入本机实际已有ZIP路径，不搜索数据或修改Night。

```powershell
Set-Location C:\Users\96451\projects\mmd
$r9NightArgs = @((Get-ScheduledTask -TaskName 'MMD_R8_Night').Actions)[0].Arguments
$r9TestZip = [regex]::Match($r9NightArgs, '-TestZip "([^"]+)"').Groups[1].Value
if (!$r9TestZip) { throw 'Night任务参数中没有TestZip，请显式填写实际ZIP路径' }
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r9b_submit_windows.ps1 `
  -Mode Start -Recipe enhanced -TestZip $r9TestZip
```

此命令选择本轮已冻结w4增强候选，只产生一套结果，不自动比较/切换线上方案。保守选择可在**首次启动前**将Recipe改为default。不要根据榜单成绩再回调权重/阈值。

若合法原始RT Test1000缓存已存在，指定其实际目录并直接CPU恢复：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r9b_submit_windows.ps1 `
  -Mode Recover -Recipe enhanced -TestZip $r9TestZip `
  -RTCache runs/val/mmd-r9b-submit/source-20261126-101940/candidate-export
```

Recover创建新Job，保留原失败日志和候选，不重做GPU。仅项目包失败时，也可对原结果直接执行`r9b_submission.py project --recipe mmd_r9b_enhanced.json --test-zip $r9TestZip --result-dir 原结果目录`；已有残留`.partial`会Fail Fast，须先保留原件后由用户处置，不能悄悄覆盖。

### 6.3 状态与日志

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r9b_submit_windows.ps1 -Mode Status
$r9Job = (Get-Content runs/val/mmd-r9b-submit/current-job.txt -Raw).Trim()
Get-Content "runs/val/mmd-r9b-submit/job-$r9Job/status.json"
Get-Content "runs/val/mmd-r9b-submit/job-$r9Job/collect/stderr.log" -Tail 20
Get-Content "runs/val/mmd-r9b-submit/job-$r9Job/exit_code.txt"
```

后两条仅在对应阶段/最终退出文件已存在时读取。SSH只需执行Status看状态/日志路径/退出码，不在SSH流式渲染模型输出；详细日志可在Windows本机查看。协作停止只作用于R9-B：`pwsh -File .\run_mmd_r9b_submit_windows.ps1 -Mode Stop`。

### 6.4 Mac结果拉回

把启动返回的Job ID替换为实际值；只在成功产物存在后拉。以下既拉提交材料，也保留manifest与各阶段退出证据：

```zsh
r9b_job=替换为启动返回的JobID
python3 sync_windows.py pull \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/enhanced/results.zip" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/enhanced/project_version.zip" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/enhanced/submission_manifest.json" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/enhanced/test_ids.json" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/status.json" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/exit_code.txt" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/preflight/exit_code.txt" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/pack/exit_code.txt" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/verify/exit_code.txt" \
  --file "runs/val/mmd-r9b-submit/job-$r9b_job/project/exit_code.txt"
```

原始RT候选和详细日志按需增量拉回，不自动重复下载。Start路径另有collect阶段，Recover无该阶段；遇失败应拉对应`stdout.log`/`stderr.log`/`process.json`/`exit_code.txt`及`failure.txt`，不要请求尚未生成的提交ZIP。

最终目录`runs/val/mmd-r9b-submit/job-ID/enhanced/`：`results.zip`为预测提交，`project_version.zip`为代码项目版本，manifest和test_ids供复核；任务根目录保存状态/最终退出码，各阶段目录保存日志/过程/退出码。默认配方目录名为default。**平台提交仍人工执行。**

## 7. 后续GPU资源优先级

| 优先级 | 行动 | 决策依据 |
|---|---|---|
| P0 | 原R8 Night完整执行，不干扰；YOLO26候选完成后先CPU比较 | 已投入GPU且one-to-many协议明确，不因RT新结果打断健康作业 |
| P0，原队列之后 | 现有RT-1400仅一次Test1000导出并固定R9-B准备 | 已有成熟checkpoint，约600图66s历史导出提供短时量级参考；1000图实耗未知，无需先等9h |
| P1，后续完整窗口 | RT-full同配方100ep/last，约9h预算 | 当前RT在w1/w4均有真实互补，值得一个全量化实验；其额外收益未知，不从权重比例/Oracle估算。优先于额外同族seed，安排在现有YOLO26结束及CPU证据汇总之后 |
| P2 | D-FINE小规格的接入/保存恢复/导出Smoke，再决定长训 | 机制互补有价值，但尚无本机成熟评分链路和收益；不因RT有收益取消，也不直接复用RT-NMS结论 |
| 保留既有条件 | RGB+IR中期融合、有效像素裁片、Depth固定范围、RFS、蒸馏、1536训练、新质量头 | 本轮没有新因果证据改变它们的既有登记，不机械否决，也不分散当前预算 |

RT-full **CONDITIONAL，值得准备但不是本次提交前置条件**。不采用Claude“线上提升≥.8才full、≤.3停”的榜单阈值决策，不用Test1000决定权重/阈值/校准器或模型选择。平台结果只登记这套预先冻结方案的真实表现。后续资源选择优先依据训练侧/组外证据、YOLO26候选互补和实际GPU成本。

## 8. 原始证据与终止

主要新增产物：

- `runs/val/mmd-r9b/joint-v1/{comparison.json,predictions.json.gz,truth.json.gz,dimensions.json,fit_parameters.json}`。
- `runs/val/mmd-r9b/stability-v1.json`，含逐指标配对CI、匹配控制CI、分折/novel-seen/尺度与留一场景信息；12类完整原始AP见`joint-v1/comparison.json`。
- `runs/val/mmd-r9b/trace-parity.json`、`tests.*.log`、`final-tests.*.log`及各作业退出记录。
- 两份冻结JSON、生产融合/打包/启动器代码和`tests/test_r9b_submission.py`。

CPU研究没有再用Test1000内容。生产集成测试仅使用临时合成1000ID/候选；本轮不生成冒充真实比赛预测的提交材料。源输入/代码/结果摘要、作业退出码记录在`runs/val/mmd-r9b/completion.json`。

终止条件已满足：解释双路线关键差异、完成必要匹配创新及一个明确无增益的校准组合、给出默认/增强/储备/负例、补齐高价值统计、实现可测试部署和用户手动命令。剩余亲本迁移、RT-full额外收益、独立泛化与Windows实机执行留待对应下一阶段，不继续扩大本轮搜索。
