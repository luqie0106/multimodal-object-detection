# DWR：双族分离见证，只放回一条已有信用的压制候选

**CPU 原型通过；没有实际 AP，也不建议直接生产。** Mac 仅运行合成，无训练、GPU、队列、Test1000 或 H/B 正式评分。历史 61.7 和 Swin-L/B (#145/#146) 不动。正式 H600 试验须另批。

## 机制与历史排重

问题：两个原生定位模式各得到两种不同检测器家族的支持，但终端 NMS90 把两个**已有成熟 RealCredit 的候选**当成同一个对象时，能否只解除一条压制，不重排整池？

最接近的内部历史是 [Instance-aware Fusion](https://github.com/luqie0106/multimodal-object-detection/blob/6ee1db7c27cfbbcd9da9195500ee262746a2e6e0/research/instance_aware/B243_RESULT.md)：视觉身份等动作比较 −0.05909 pp，主臂正向集中于 ball，而且只有 8 次 veto；它会改变 WBF 簇和计票，DWR **不改 WBF/RealCredit，也不拟合**。旧 [R44 FamilyMedoid](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452/docs/MMD_R44_open_fusion.md) 对全簇选原框，mAP −0.284 但 AP95 +0.890；H4-X 改全局家族投票和几何粒度，双池微正却不如平铺 Hybrid X。R23-B 两席、GD 和 Spatial Witness 试验借固定末席或学习尾位信用，DWR 只让真实被压候选凭自己的旧分正常竞争。[V2 的成熟双池](https://github.com/luqie0106/multimodal-object-detection/blob/8bd8db025fe16b27778f41af58696e61debe7963/research/hybrid_qf/dref_recovery/formal/RESULT.md) 全局重排损失约 27 pp；严格命中更多不代表 AP 获利。

1. 使用原 WBF75 → pre200＋C4/Best → **真实 RealCredit 后、NMS90 前**的行。桥接器在原 compose 内截获同一个现成的计分对象，不另造信用。q 必须真的被一个已经最终入席的同类 p 压制，且凭旧分正常插回能进 Top100；不用原生分顶替，不借末席分。
2. 固定用 D/E/R 真 pre-native-NMS300，不把不同 TTA/同家族两条流当两种家族。每族同一已知端点/视图须见真实两行，若有 query 身份，不许同一 query 承担两对象。对 p/q 各取自身 IoU≥.75、比另一载体强至少 .03 的见证；跨两族对应的最小 IoU≥.75、比交叉组合 IoU 最大值高至少 .03。每族的自己的双框必须在终端阈值下可共存；至少一个 q 原生见证在保留 p 原坐标时能逃过压制。按两族最弱分离裕量、q 自身重合、真实行序选择。每模式每路线至多两个见证，每图最多考查前24个有容量的原信用候选，只放回1。
3. p 坐标逐值保留。q 用自己的模式中一个真实原框，**仍用换几何前的真实 q 决策分**。分依赖旧坐标，不解释为新框校准概率。原始几何绑定由同类、IoU≥.75、明确更归属 q 支持；不假称新原框就是旧 WBF 簇成员，不在新框上重新乘信用。按原 NMS/Top100 重放，只有结果等于“原集合＋q→按原分挤出正常末席”才接受。非局部连带修改回退。所有其他保留行坐标/分数不改，相互顺序不动；q 插入当然可能改变全局绝对名次。
4. Jaccard 三角性质给 |IoU(v,p)−IoU(v,q)|≤1−IoU(p,q)。NMS90 不可能要求 .10 绝对归属差；.03 有实质可达区域，p/q >.97 理论上无动作。另有 IoU(vp,vq)≥IoU(p,q)+IoU(vp,p)+IoU(vq,q)−2；当两个自身重合高于 .90 时，原生 NMS70 可能必然丢掉一条见证，所以后 NMS Top100 不可代用。两个真正模式原生框都重合 >.90、纯 WBF 一吞二没有 q、候选已在 Top100 外，均不处理。不同家族依然可能共享误检，不宣称统计独立。
5. **同票控制**：在主臂真实恢复的同一 q 上，GEOM 只按 IoU(q,donor) 取最高的合格原框，不要求第二家族；同分、同名次、同席位、同严格局部核验。若这一固定替代不能维持原名单，只保留主臂输出并报告有区别比例。不声称同票比较能隔离“何时释放”的因果效应。

## 证据与输入可用性

- [语义夹具](smoke.json) 通过7项。实际 NMS90 释放一行，diag=.99715/cross=.87416，q 保持自己旧分 .72（原生候选分别 .14/.64）。p 和无关候选原值，只挤正常末席。单族、同 query、容量不足与连带删除均拒绝；同票对照确实只换几何；并列次序保留。没有真实标签。
- [桥接器](mature_bridge.py) 在合成测试准确截获唯一真实信用调用位置，保留原候选对象。真正执行前须逐图验证旧 REF，不能把合成当正式池验证。[合成吞吐](throughput-smoke.json)：32图，504 preterminal＋900 raw / 图，768 次实际证书机会判断，约 .21 核秒；不含真实资产加载、WBF、RealCredit或E05。
- 复用 TX 原成熟 core：runs/research/mature-replay-20261217a/joint/core.py SHA256 59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea；D 原 runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz（4.81 MB）；E 原 runs/research/irx-r12-20261213a/train/final_export/final_ema_h600_raw_top300.json（19.80 MB）；R 原 runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz（3.84 MB）。均核文件存在，与历史配方一致。原25路继续全部用于成熟池信用/输出，只用这三路当分离见证，不从不同数值 V2 端点混接，不宣称剩余22路有前NMS可用证据。
- **B/L 接口**：一个同次真实终 decoder 保存 checkpoint/EMA、split、stem、原尺寸、精度、模态、视图和类序，逐行 route、独立组、原有 pre-NMS ordinal、query_id、class、原尺寸归一 cxcywh、真正原生 class score。沿同一次官方 decode，不以 RPN/RoI 中间候选冒充真 native。旧真预导出缺 query 时用原始存档行号，不声称复原已丢的扁平序号。**B、L 一律同一 CoDETR 架构家族**，不能彼此两票。当前 B 的 Top100 仅能评单模；若将来单独批准同次 Top300，提供合格新增见证，但纳入池另批；今天不动训练顺序。

三个运行命令：python3 -B dual_witness.py --smoke；python3 -B mature_bridge.py；python3 -B benchmark_demo.py。无依赖安装。

## 唯一建议的正式检验（尚未批准）

一次原成熟 P2E2/P13E2 双池 S0：锁旧 REF、DWR 和 GEOM 同票对照。先对标签不可见的固定32图逐行验证原锚、估算成本，封存全输出后按统一 E05 评价。两池共用 H600，不能声称两个独立数据集。实际共同主量 mAP50–95，附配对区间、三段压制账本、严格命中/损伤和同票相异率；AP90/95 诊断，不另作否决门。没有合法动作即机制未覆盖/原样，不为了结果再调 .03、剂量、类别或锚。正式收益不可信即停，不请求生产。

**资源**：原成熟双池四次 replay 曾用332.71核秒；此前多个同域正式评分臂约21.15核秒。按基础回放/读取/验证300核秒、配对与完整账本240核秒，加20%约648核秒；申请硬限 **CPU12核分钟 / 墙15分钟 / 4 GiB / 新盘0.3 GiB / 零GPU**，单核单计算线程、无 swap、低优先。先做32图费用计入；外推出界即止，不能和 #145/#146 抢核或IO。这不是已批准。生产若之后独立获批，必须完整独立复现61.7的26路链；改变的 q 几何须核 SAM 提示，不能把 S0 比分当整套线上表现。
