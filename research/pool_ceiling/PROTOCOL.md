# 审计口径与复现

2026-12-16。分支 `research/pool-ceiling-20261216`，起点 `f6289452a72cd1396afdca45afb356f7be72dc63`。事后诊断，没有预注册显著性检验、训练、拟合、模型前向、参数搜索或提交。只读终端回执及验证域数据。报告中的线上分数只用来标识目标包。未读取 Test1000 样本或预测行。

## 参照、资产与执行顺序

[production.json](production.json) 是逐槽权重文件 SHA、训练范围、视图和验证缓存映射。以 [Real 回执](../../docs/evidence/r12-irx-20261213/production/complete.json)、[HS 归档](../../docs/evidence/r12-irx-20261213/production/P13-swap3-IRX-real-HS.json)、[上游有序表](../r38_round8/production_sources.json)、[R45 注册表](../../docs/evidence/r45_production_20261207/registry.json) 和 [生产源代码](https://github.com/luqie0106/multimodal-object-detection/tree/dc87f9b27e36f4efa2faca2d095a496156323ae4/research/irx_fixed_production) 为准。权重文件 SHA 采用历史签收值。本轮在 Mac 对分析缓存重新计算 SHA，另在天选只读核对 IRX Real 的 H600 raw SHA。没有重新读取权重文件。已核对[历史静态审计](https://github.com/luqie0106/multimodal-object-detection/blob/600315e347d64c1b8bb226f3838d267176577caf/research/global_wbf_static_20261216/README.md)。

|槽|生产来源及推理视图|训练图数|WBF 权重|H600 P13E2 对应流|
|---|---|---:|---:|---|
|0,2,5|A YOLO11s Best，RGB+IR+Depth，1024 / 1152 / 1024 水平翻转|1400|各 0.5k|F1/a1024、a1152、a1024_flip|
|1,11|B2LongFull YOLO11s RGB Final150，1024 / 1280|2000|各 k|旧 B2Long 同视图|
|3,4|B YOLO11s RGB Best，1152 / 1024 翻转|1400|各 k|F1/b1152、b1024_flip|
|6|R0Full YOLO11s RGB Final150，1024|2000|k|旧 R0|
|7–10|R1Full YOLO11s RGB Final150，1280 / 翻转 / 1536 / 2×2 tiles|2000|2k, k, k, 0.5k|旧 R1 同视图|
|12|RT-DETR RGB 1024|2000|2|RT1400-1024|
|13|DEIM-L RGB Final100 EMA，原生全图|1400|2|DEIM-Native-Final|
|14|RF-DETR Medium Full50，原生全图|2000|4|RF-native-Final 旧轨迹|
|15|W DEIMv2-L RGB Best87，全图与四窗 A 合并一票|1400|4|FullLocal-A|
|16,17|R6 D-FINE-L 640 Best / R7 DEIMv2-L 1024 Final100，RGBIR|1400|各 0.5|R6、R7，另作信用见证|
|18,19,20|DEIMv2-X RGB 1024 Final100，XFinal / R34 / C3|1400,2000,1400|各 4|XFinal、**缺 R34**、C3|
|21|Round8 DEIMv2-L RGBIR 1280 Best79|1400|4|Best，另作旁路|
|22|C4 DEIM-D-FINE-X RGB 1024 Full120|2000|4|旧 C4，两路径均替换|
|23,24|LT-DETR ConvNeXt RGB 1024，Final 6300 / Best 5244 步|1400|各 4|R45Final、R45Best|
|25|ECDet-X IRX Real RGBIR 1024 Final50 EMA 35000 步|1400|2|P13E2 用 RGB ECDet。真实 IRX 只引用历史 S0|

k=3.5/11。生产 46.5，验证 42.5。H600 采用原 Train1400 切分、4,028 GT、364 个原评分场景组。历史选轮及反复使用带来选择偏差。B700 为 A700 训练后场景不交的另一开发域，700 图、290 场景、5,296 GT。两者不合并，无同构 26 路留出验证。历史源码及原生端点见 [R18](../e0_round18/e0.py)、[K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/b.py)、[几何追踪](https://github.com/luqie0106/multimodal-object-detection/blob/3ad2afa966380712e3008c8bb0040f05fe223b6b/research/geo_expert_oracle/diagnose.py)及 [HG1](../../docs/evidence/kiro-round10-hg1-20261213/README.md)。

1. cache 取每个来源最早可与历史池对应的现存接口，保留 E05 valid_box 合法行。YOLO 已做置信度 .001、同类 NMS70 和原有数量限制，W 已合并窗口，LT 用 K1 前的 NMS70 缓存。原始 query、被这些接口提前删除的行不在上限内。其他流按 [assets.json](assets.json) 的 selector、顺序和 NMS，ECDet 先 ≥.001。admit 是坐标裁到图内、去零面积及 WBF .001 预筛后的全部成员。历史坐标允许中心宽高合法、边界越图，按原实现各自处理。
2. [WBF](../e0_round18/e0.py) 按类按 w×s 降序，与动态质心 IoU >.75 贪心归组。坐标是 w×s 均值，置信度为组内 w×s 的算术均值乘 min(流数,成员数)/权重和，最高 1。valid_cut 为合法且分数 > float32(.001)，然后取 pre200。扩展池追加 C4 NMS90、Best NMS70 原生行，初分各乘 4/总权，按类和精确坐标去重保留高分。
3. 原 32 维 RealCredit 输入为 8 维上下文及 R6/R7 各 12 维有限消费见证，分数为 sqrt(初分 × clip(效用,.001,1))，同类 NMS90、合法性与分数截断后按分数 Top100 得 S0。生产用 all-600 头，P13E2 沿用五折 OOF 头的历史输出，不调用头。K1 的 eligible 保存全部过线行、分数、成员和原初分。每图前 100 与单独保存的 S0 逐行相等。
4. 对齐每张图原始像素尺寸和 S0 的全部 SAM 提示。SAM33 用 S0 + .33 × (门控半步 S2 − S0)，S2 有 .1 边长移动约束。Agree20 复用原库对齐到几何后的逐框分数，原公式 s − .20 × max(s−.001,0) × (1−IoU(提示,掩码框))，空掩码免罚。HS 取同类有效掩码框，与主框 IoU ∈ [.50,.995)，赋主分 .03 倍，主备共同稳定取前 100。评估内存坐标，不含 TXT 舍入。
5. 复用 [E05](../../e05_competition_eval.py) 的 12 类顺序、原图归一化 cxcywh、连续 xyxy IoU、每图合法 Top100、按类置信度稳定降序、同图最高 IoU 未使用 GT 贪心匹配。0.50 至 0.95 步长 .05。101 点精度包络严格 recall > 采样点，满分 100/101。JSON 的 AP 为 0–1，报告乘 100。场景按原组标识，尺寸按原图 sqrt(面积) <32、[32,96)、≥96 像素。无场景语义推测。

## Oracle 和严格性

各臂均输出**唯一一套**框、类与分数，十阈值由 E05 重匹配。GT 仅用于回顾性诊断。达到上限也不证明可学。

|臂|释放项、GT 用法和保留项|性质|
|---|---|---|
|O0|HG1 HS 原封不动评分，GT 只进评估|历史冻结参照|
|O1|固定 O0 每一个框、类别、数量。按同图同类 IoU 从高到低贪心占用未用框与 GT，≥.50 配对赋 IoU 分，其余保留赋 .001|构造性排序，另报放松界|
|O2|S0 的 .50 正式匹配指定目标，仅在对应已入席 WBF 簇内改用同目标 IoU 最高成员。未匹配席和旁路不动。即使最优成员比均值差也替换|与既有 Object 口径一致，固定原分、类、席的构造，非严格最优|
|O2_final_seats|在已完成 HS 的席位中仅替换上述已改动且仍在席的主框。备框、分数和其他框全冻结，不对新提示做 SAM|固定末席反事实，不能作为新 SAM 运行结果|
|O3|cache 全体合法同行类别框，免筛选、聚类、排序和席位来源约束。按 O1 的同类边匹配，仅输出选中框，每图 ≤100，不改几何和类|单集构造，H600 达到独立放松界|
|O4|允许所有类别边，匹配后改为对应 GT 类，一原框至多一次，其他同 O3|额外分类假设，H600 达到独立放松界|

O3_admitted 只用 WBF 已准入原坐标，rank_S0 与 rank_O2 分别在 S0 和 O2 固定集合做 O1。每类每阈值，先忽略冲突统计有合格候选的 GT 数 h，乐观假定 h 个 TP 全排在 FP 前，代入 ap101。这是上界，因为任何合法分配的召回不能超过 h/GT，且精度不超过 1。O1、O3 用同类覆盖，O4 用任意类覆盖。上界本身允许各阈值不同解，只有真实单集逐格达到时才能声称可达。[close.py](close.py) 核对 O3、O4 全部 120 格及 O1 不越界。B700 只报构造值。

## 归因、计量与边界

- [stages.json](stages.json) 的 coverage_to_match 每 GT 每阈值只问是否存在合格框，最后一步改为实际一对一。one_to_one 则在每个阶段对当时全部行按当时分数匹配，截断前不强加 100。gained/lost/net 计前后状态翻转，rescued_later 是后来至少一次找回，rescued_at_end 限最终命中。各阶段 last_loss 也含中途新造的机会。[results.json](results.json) 的 native_last_loss 只在原生有且最终失去的 4,998 个事件上取最后一次 1→0，互斥。场景、类别和尺寸切片按同一 GT 索引处理。
- 簇容量损失把每簇视为一个左节点，只要存在合格成员就连 GT，求二分图最大匹配。与无冲突覆盖之差含同框多目标竞争。它和混簇风险均嵌在 WBF 跳变里，不能再加。未观测反事实关联，因此 WBF 表示关联与坐标聚合的联合变化。
- [stage_ap.json](stage_ap.json) 各阶段送 E05 时统一 Top100。早段是快照代理。cache/admit 用跨流未校准原分，expanded 用初分，minus_confirmed_nms 保留初分，eligible 才有历史重排分。末段 HS_all 在正式 AP 时也受 Top100 限制。仅看两个快照的 AP 差不能分解因果贡献。
- NMS90 后没有完整被删分数。与存活行同类 IoU >.90 的消失行必被抑制，否则两者不可能同时通过。其余合并为截分或与未存活行耦合。599 图可对齐，另 1 图历史第 101 行与本地 WBF 扩展池不一致，该图整段 645 行不拆，历史席位和 O2 直接取 K1。没有指定差异原因。历史 .75/.90/.95 的八处覆盖计数另与 [prior.json](prior.json) 核对。没有恢复被删行的精确 RealCredit 排位。
- [lineage.csv.gz](lineage.csv.gz) 是所有 ≥.50 正类原始行与目标对，未收录原图、坐标、标签内容和预测分数。image 为 H600 顺序，gt 为图内标签行，stream 为 25 流序号，row 为缓存行，cluster 为本地分数序。level 为通过的阈值个数，rank 从零起，−1 为缺席。pre200、via_wbf 来自本地，eligible_rank 起取 K1 源流、类、裁剪坐标，direct 为 C4/Best 旁路同类同坐标。完全相同的重复行只能确认等价来源。win_mask 及 dir_win_mask 的低位起分别标记十阈值主框或其备框最终胜出。同一目标的多来源不得相加。逐目标状态见 [gt_ledger.json.gz](gt_ledger.json.gz)。
- [family_matrix.json](family_matrix.json) 分 cache/admit 两层，交集维度为阈值×来源×来源，remove_loss 为从并集中删掉整个来源掉的 GT 覆盖。exclusive_also_final 只表示同目标最终命中，不主张唯一因果。exclusive_strict_with_other_at50 表示其他来源已有 .50 的定位互补。按类、尺寸、场景的 hit、wrong_only、missing、family_hit、family_only、stream_only 见 [slices.json.gz](slices.json.gz) 与 [开发切片](development_slices.json.gz)。组序按对应矩阵，开发切片为四流。single 为准入前处理后单流 Top100，union 为家族准入候选的 O3，均不改变生产。


## RF2 深查和复现

沿用 [RF2 原始合同](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/execute/score_b.py) 及 [R20](https://github.com/luqie0106/multimodal-object-detection/tree/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf)。F 为 A700 ECDet，D 为 A700 DEIMv2-X，R0/R1 为原 RF 与独立种子。各流 ≥.001、NMS70。R01 同类 ≥.75 按 IoU 与原行号配对，双源按原置信度加权坐标并取均分，单源分数减半，再过 .001 与 NMS70。P0/P1/P01 各用 F:R:D = 2:4:4，WBF75 后直接 Top100，无生产信用头、额外 NMS90、旁路或 SAM。开发 O3/O4 以各流 NMS70 后合法行建集合，all 是四流原始并集，不等于 R01 的输出。

1. 从 winning_gt 取 R01 正式命中减 R0 正式命中，再去掉 F 或 D 的任一同类过线行，以及 P0 正式命中。单位是 (图,原 GT 序号,阈值)。所以“新增”相对这一定义，不要求 R0 在所有分数下都不存在可用框。
2. 在 386 张相关图复用原 RF 配对函数，逐行验证 R01 Top100，按原始来源 ID 集合追至 P01 的 cluster_origins，检查真实 predictions 与 winning_gt。先记实际命中，再查仍覆盖却未匹配，再查完整来源是否留在席内。P0 原命中损伤单独按相同集合关系核查。完整保留允许新增来源，不能由此锁定单一成员的因果责任。
3. 只对来源不在 Top100 的新增机会所在 53 图重建 WBF 尾部。要求历史与本地 Top100 类、坐标、分数多重集相同，并且原 RF 行在簇内唯一可定位。50 图通过，其中 18 图仅顺序不同，实际匹配始终使用旧账本。128 个已识别落选事件都严格低于历史第 100 分。另 3 图各相差一行，15 个机会仅确认来源未入席，内因未知。尾部判定依赖本地冻结重放，没有声称已取到历史未入席坐标。
4. [rf_events.json.gz](rf_events.json.gz) 包含 458 项机会与 527 项损伤。image 按 B.json 原图顺序，old_rank 分别是 R01、P0 的胜出行。linked_rank 在席内取历史 P01，席外取通过核对的本地尾部。−1 为缺失。相同图或阈值只说明共现。完整分层和资产 SHA 见 [rf_flow.json](rf_flow.json)。原分、原置信区间与恢复裁决直接引用，不重新抽样。

## 运行方法

在仓库根目录，用已有 fusion 环境。LOCAL 指有 Mac 缓存的项目根，MIRROR 指按相同相对路径只读复制的天选验证缓存根。所需清单见 assets.json、development.json 的 assets 及 rf_flow.json 的 assets。SAM 证据目录为 `runs/research/sam-geometry-20261212/evidence/images`，取每图 npz 的 SHA 二进制值按 H600 manifest 顺序串联后再 SHA256。保留当时的 common、rule、blend 和 HG1 hedge 源文件，不导入生产入口。需已有源提交对象及有权使用的缓存，单独 clone 不含这些数据。输出指定新目录。

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
P="$HOME/.conda/envs/fusion/bin/python"
LOCAL="$HOME/Documents/mmd"
MIRROR=/private/tmp/mmd-pool-ceiling-20261216
O=$(mktemp -d)
D=research/pool_ceiling
git show 38be73e30f6de12e4cc73c7642ef33f3089f1e63:research/practical_ap/s_pair.py > "$O/s_pair.py"
"$P" "$D/inventory.py" "$LOCAL" "$MIRROR" "$O"
"$P" "$D/audit.py" "$LOCAL" "$MIRROR" "$O" --pilot local
"$P" "$D/audit.py" "$LOCAL" "$MIRROR" "$O" --dev
"$P" "$D/audit.py" "$LOCAL" "$MIRROR" "$O"
"$P" "$D/rf_flow.py" "$LOCAL" "$MIRROR" "$O" "$O"
"$P" "$D/close.py" "$O"
```

完整运行内含真正的 25 路首十图回执，无须另跑。核验指标与结构化数值，资源字段和 gzip 头不作科学身份。Mac 单进程串行，限制数值库线程为 1。天选只读，未写盘、启动服务或接管队列。原数据、模型、预测缓存和日志不上传。故障与消耗见 [execution.json](execution.json)。
