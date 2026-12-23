# #250 精确配方 H600 固定 CPU 评分合同

2026-12-23 · 待执行，非队列指令。目标是用一次固定比较回答 T、C、新增 C+T 中是否有任何一路值得进入完整后端。只用既有 H600 原生与预测。禁止修改 #250、打开 Test1000、下载、拟合、训练、搜索、发包或自动续入 GPU 阶段。[审计结论](../../MMD_final250_20261223.md)

## 1. 冻结输入

天选 `R0=~/projects/mmd`，`X=$R0/runs/research`，`V=~/.local/share/mmd-q-ssd-20261221`，`N=$V/cli-night-1222`，`E=$X/dot62-exact250-h600-20261221a`。下列引用均在天选。哈希简写为 SHA256 前缀。模型用于确认血缘及未来推理，CPU 不加载检测器。

**R** 由 [parent.csv](parent.csv) 的 0–28 依序组成。相对路径从 R0 起；0–25 由 `$X/clean1400-base-s0-20261218a/stream_inventory.json` 与 `$E/s0-seal.json` 的 `source_bindings`交叉核过 checkpoint；26/27 沿 `$X/astra-codetr-l6-b10-append-dual-20261218a/{e6_mature_replay,lb_frozen_mature_replay}.py` 的 L/B 读出。28 的最后一个哈希是 hard 所在 complete 索引，分片按索引读取。历史 `h600_stage.py` SHA 前缀 f2fe011ddf90，`h600_backend.py` aebf65567c44，`s0-seal.json` 1a7c3f6de9d7。基线为封存 `s0-REF.json.gz`，全后端为 `final-REF.json.gz`（b5f429f73f14）。V38 头 de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78。用原 REF 的 H600 绑定和已封存 head 路径，无需执行旧四臂或读取生产预测作校验。

|候选|固定模型与权重|H600 原生资产及读法|
|---|---|---|
|C，槽 29 ×2|TorchVision Mask R-CNN ResNet50 FPN V2，`$X/astra-profile-cpu-20261221a/73cbd019.pth` + `$X/astra-mask-vanilla-extend-prep-20261221a/formal/E5.pt` (5dbd68eec9dd) + `$N/n2/formal/C/rolling-7000-788a0690540540d5850d0617f4e436bc.pt` (c3c98bd54e66)，取 EMA 分类器。源 `$N/n2/source-lock-r2/n2_model.py` 和 `n2_export.py`|目录 `$N/n2/formal/C/export/`，索引 3e4204016755；600 图 94,493 行。单 RGB FP32，min/max 800/1024，测试 RPN post-NMS 256，原生 ≥.001、类内 NMS .70、最多 300。|
|T，单加槽 29 ×2，联加槽 30 ×2|RepPoints moment R50 GN-FPN，`$X/rp9-b700-20261217a-recovery/{rp9.pth,adapt_cls.pth}` (91babaa2b6d3 / e73c797c514f)；`$N/n3-reppoints/formal/a/attempt-r00/train/step-05600-b12f108f68e8.pt` (9d07b6c5312d) 取共享分类 EMA ccc3599927f7，`formal/b/attempt-r00/train/step-05600-5073ca517077.pt` (4c1a57355169) 取 T 精修 EMA 63306538998b，不取 S|目录 `$N/n3-reppoints/formal/T/export/`，索引 6be718f6c019；600 图 53,210 行。RGB FP32 800/1333、32 对齐，原生各层 sigmoid Top1000、严格 >.05、类内 NMS .50、最多 100。|
|O，仅复核|与 T 同源，取 a 的分类及 O 等轴精修 EMA 147ae1937505。不得同时使用 T 与 O，也不送本轮评分|同 T 将 `/T/` 换为 `/O/`，索引 2ae5f0860d26；53,092 行，同一解码。|

本次实读上述三个增量 checkpoint 文件哈希、三份导出清单及全部 1,800 个分片，分家族索引见 [summary.json](summary.json) 的 receipts。重建源参考 [N3 合同](https://github.com/luqie0106/multimodal-object-detection/blob/7ec041f2/research/cli_n3_1222/CONTRACT.md)、`$N/n3-reppoints/code/n3-formal-v6.py`、`n3_engine.py` 和各阶段 `train-complete.json`。新生产入口及其独立加载、实际包耗时均未验证。只使用原项目批准的资产和许可范围，不发布权重。

读取 `export-complete.json` 指向的每图 `<stem>.json.gz`，用 `$N/scoring/score_night_custody_r3.py`、`$N/scoring/n3/score_n3.py` 的原生转换。行是零基类别、分数、原图像素 x1,y1,x2,y2，按该图 size 中 W/H 转标准化中心宽高；只用 rows，不能把点位溯源或预筛框投入融合。按 stem 对齐固定 600 图，样本顺序取 REF，类序见下方。两新增流均不二次 NMS、不提前截到统一 Top100、不新增翻转或来源见证。母体其他路保留原接口。

## 2. 最少评分顺序

在同一新的隔离目录，使用天选现有 Fusion CPU 环境，禁 CUDA、单线程、低优先级、按现有 replay-heavy.lock 协调，不抢正在执行的任务。用 `h600_stage.py` 的 H600 REF 路径及 `research/r45_production/produce.py::predict`，保持 [V38](../../../research/r44_production/recipes.json) 和 [后处理](../../../research/r44_production/fusion.py)。只追加指定 donor，零行槽 Z 是每图合法空列表、仍注册权重 2。逐图总权参与 WBF 和两旁路缩放。没有额外拟合。隔离实现需要从原脚本抽取 REF 路径，不能原样启动旧四臂、SAM 或旧输出目录。

|顺序|固定输入|路数 / 总权|唯一用途|
|---|---|---|---|
|0|R|29 / 52.5|复用已封 S0，原实现小样核对 REF 后直接使用，缺分仅给这份输出计分。|
|1|R + Z|30 / 54.5|同权零行，单加共同对照。|
|2|R + T|30 / 54.5|先回答 T−R、T−Z。|
|3|R + C|30 / 54.5|回答 C−R、C−Z 及 C−T。|
|4|R + C + T|31 / 56.5|联合实际值，对 R 及两单项分别算差。|
|5，条件执行|若较强单项是 T，做 R + Z + T；若是 C，做 R + C + Z|31 / 56.5|仅在联合同时胜 R 和两个单项时，验证新增的第二份内容胜过只增加分母。较强按完整 H600 S0 mAP 判定，精确同分取 T。保持位置和顺序。|

首轮四个新增输出共享母体输入；若冻结时间只够首对，完成 1–2 后保留输出，其余标未核实。条件臂的比较对象由上表预定，未做第二个方向的同分母归因。若条件不满足，不再加臂。无需重复研究 A 双池、H2 替换或老亲本，不做 C+K、T+O、两票拆权、双空或任何阈值、头、NMS、Top100 扫描。四臂前先封存输入与配方，每臂预测在接触标签前封存；条件臂仅按固定分支执行，记录选择偏差。

**评分。** 全部 600 图 / 4,028 GT，原 E05 12 类，IoU .50:.05:.95，按原图稳定排序、原类一对一、101 点 AP、每图 Top100。使用 [官方实现](../../../e05_competition_eval.py) 及现有成对场景重采样。报告各臂绝对分和上述直接差、逐类十档、145 固定名单与其余 455 分开重评。子集 AP 不按图数加权拼回总体。场景重采样在同一比较中共享抽样，反复筛选与 Full 暴露不能靠区间消除。

**归因。** 保存原生位置→WBF 成员→Pre200/旁路→信用→NMS→Top100 的实际索引，沿用 `$N/scoring/n3/n3_trace.py` 对新增槽的成员追溯。只在 .75/.85/.90 的真实换手和关键 uav 案例检查源簇。以实际 29 路原输入重新判定无任意几何、仅错类、有同类，不能借用研究 A 的几何标志。对照已有 TP 另计接管；联合两源同簇只记一次并标双源，旁路单列，最近坐标不能代替来源。若观察器不能无损复用，优先交真实 E05，源簇未核实；禁止为了诊断重跑所有臂。

**生产裁决。** 以总体官方 mAP 排序。单加若未胜 R 或收益完全可由 Z 解释，不优先申请；联合若不胜较强单项或其匹配空槽，退回获支持的单项。若全无支持，停止并保留 #250。145、置信区间、单档或单类不作机械否决；集中于少量 GT、与同显旧包重复、牺牲旧 TP 等风险需明确说明。报告同池实测差，不将研究池增量相加。决定投入完整后端时只推进一个胜出方案，区间是选择后的描述。

**CPU 的边界。** S0 的差不可与 R 全链 69.75245% 相减。仅当原像素、提示、参数与已封 SAM 证据准确匹配且覆盖全部目标，才可在 CPU 续算完整 SAM33→Agree20→HS→TXT8。已知四臂几何缓存不保证覆盖新提示。若有缺口需另获 H600 SAM 推理授权，复用可核实命中，按原解码合同补齐，不能借近邻框、用空掩码或删图。全链仅对同阶段 REF；如全链未增或无法核实，建议保留 #250。若完整结果改善且有明确净收益依据，再申请一次独立 Test1000 生产授权。授权、生成与提交各自区分。北京时间 22:00 冻结，时间不足时不以代理替代缺失证据。

## 3. 时间与资源

- [四臂实测](https://github.com/luqie0106/multimodal-object-detection/commit/3e10eb7e) S0 463.8 秒、922.4 MiB，SAM 427.3 秒 / 3.654 GiB，127,288 个实际提示，四臂 CPU 后端与评分 19.3 秒。夜训单臂双池约 222–236 秒，峰值约 2.5 GiB。首轮单核约 8–16 分钟，条件臂约 2–5 分钟，留 3–5 GiB 主存。均为热环境运行量级，未含适配、排队或额外追踪。CPU 评分不占 GPU。
- N2-C 盲导结果记录起止差 64.3 秒 / 600；N3a、b 的训练完成至双臂导出终态文件间隔约 144、146 秒 / 600，含配对与写盘，不能简单除二。按 1000/600 放大，C 预留 2–3 分钟，T 2–4 分钟，联加 4–7 分钟。新增检测与 SAM 串行，单张现有 8 GiB 卡，沿既有共享锁及 7.6 GiB 上限；新独立推理入口峰值未核实。
- SAM 按已测 98 秒编码与 297 秒 / 127,288 提示解码粗估，1000 图 10 万提示约 6.6 分钟，预算 5–10 分钟。S0、后处理、ZIP 与验收约 5–11 分钟，主存预留 6–8 GiB。审计首页整包为常规串行计划估计，基于原 29 路有可复用缓存，未核实 Test1000 缓存可用性，未计工程接入、排队、传输和缺失重建；不可当作承诺。天选检查时系统分区余约 1.1 GiB，研究盘余约 42 GiB，临时文件和新证据使用研究盘新目录，开工前据实核空间，不清理历史资产。

## 4. 证据字段与复查

`readback.py` 在天选项目根用现有 Fusion Python 以 stdin 执行，禁 CUDA、单核低优先级，不写远端文件。读取旧 E05 winner NPZ、N3 事件、冻结 GT 账本和 H600 REF，按图复原 E05 同类匹配，核对 REF 完整 AP、研究 A 赢家与 145 的原 AP。封存 REF 赢家与研究池只按同一 GT 对齐；未将其中一方的输出作为另一方输入。仅向 stdout 打印匿名聚合。[summary.json](summary.json) 是此次输出的格式化副本。它不含上表待办评分。

- C、T、O 为三条重点流，NC/S 为 N3 对照；F 为 Mask E5，RP 为旧 RepPoints，FL、OM、OWL 为 Florence T、OmDet、OWLv2，K/J/D 为 Mask 四边读出。A、Z 均指研究池。所有输出是同池独立追加比较。
- 十档依序 .50 到 .95。类序 person、boat、animal、seat、sign、bicycle、car、ball、light、garbage can、uav、tricycle。vsZ 为总体和 145 两个 pp。strict 为旧 A 无任意类几何、原生同类达线且相对 Z 新增的交集；wrong_only 为旧有任意类但无同类的对应交集。rank_only_pp 只加总命中 GT 集一致的类×档，分母 120。
- pairs 每档前九项依次为新增左独有/共有/右独有、丢失左独有/共有/右独有、新增且 REF 未中左独有/共有/右独有。每项为 [GT 数, 场景数, 145 中 GT 数]。C-T 后四个数为同景交集，依次为两增、两失、左增右失、右增左失。evidence 使用封存 N3 阶段的真实赢家。REF_missed_both_gained 先要求同 GT 同档在两池均对 Z 新增且 REF 漏；unique 最后跨档去重。
- [history.csv](history.csv) 从 c3282ce8 的 effects.csv 取 comparison=append，按 arm 和 pool 配对。A 列为原 map_pp 或 new145_pp；Z 列只在对应池、对应子集对同权实测空槽重定基（X−A 加 A−Z），按 5 位小数展示，源精度差可影响末位。unverified 表示该表无相应值。历史 CT 与本文 C+T 区别开。
