# RF-PHASE v2｜采样相位、坐标契约及实际双视图收益

2026-12-16 北京时间。**送审冻结协议，尚未授权或执行。当前只推荐审批 P0 一次。** v2 取代 322d3fd 的 P0 与晋级规则；P1 仍是另案待审，不占队列、不预留训练额度。保持现有 A700 → 已批生产 → 按原门决定 RF Full 的调度。P0 若获批，用原 FIFO 按批准优先级安排，不抢当前计算、不得延误已授权任务。没有 H600、Test1000、榜分、拟合、重训或生产动作。

## 1. 问题与依据

RF 原生 patch16，在同一张、同一尺度 RGB 画布上平移 **8 个实际输入像素**造成半格相移，16 px 保持相位而平移一格。若变换后的同一实例残差为 b+e₀ 与 b+e₈，逆变换后的差分抵消共享偏差 b；它能够揭示位置敏感性，不能创造原图中不存在的细节，也不能校正共享偏差。训练侧可用已知位移提供相对监督，不是再加权 IoU。已有 [RF 输入尺度敏感性](../../docs/MMD_R17_astra_research.md#L82-L109)、[IR 对齐仅提出相移未做](../../docs/MMD_spatial_rgbir_20261207.md#L61-L72)、[R24-B RF 几何边际小于分数边际](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) 与 [S-PAIR 单流增益进池转负](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/S_PAIR_RESULT.md) 支持先小探针、不开长训；不预估线上涨分。相关 [Shift Equivariance](https://arxiv.org/abs/2008.05787) 和[框一致性损失](https://openaccess.thecvf.com/content/WACV2021/html/Tang_Proposal_Learning_for_Semi-Supervised_Object_Detection_WACV_2021_paper.html) 已有先例，不主张首创。[v1 历史排重、匹配训练设计](https://github.com/luqie0106/multimodal-object-detection/blob/322d3fd87e63ce49475fc8d691cabe5bb60a52b9/research/rf_phase/PROTOCOL.md)不变。

## 2. 资产与实际输入坐标

- 只用 B700 700 图 / 290 场景 / 5,296 GT。输入为 [RF2/R20 已验原生 export_rf](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/train.py#L163-L196) 的验证载入路径、RF-DETR 1.12.1、seed0 R_A Final50 EMA：checkpoint SHA256 `debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0`。原生 F/R/D 候选及图像/场景/类序 [沿 RF2 已验证的 SHA](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/score_b.py#L62-L95)。P0 依旧单模 35.028480、三族池 P=43.301306%，容差 1e−5 pp；已有同 SHA 的基线重放回执足用，不重导 native。
- [官方 val](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/datasets/coco.py#L1224-L1230)：源 RGB 解码 → 原比例 resize（短边名义 1024，长边上限 1333）→ tensor/float → Normalize → [按 patch16×两窗对齐的 collate/NestedTensor](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/training/module_data.py#L315-L329)。例如 16:9 有效内容约 750×1333、补齐约 768×1344，**每图以实际 mask 的右下有效范围 (h,w) 及标注 orig_size=(H,W) 为准**，不是按 1024、pad 后尺寸或源图移 8。保持原 FP16 autocast、batch1 串行三次 forward、不调 position embeddings 或形状。
- 固定每图轴 a：SHA256(UTF-8 stem) 首字节最低位 0→x，1→y；令 L=w 或 h。三臂均**复制同一份**已归一化原有效区域，轴上保留源像素索引 [0,L−16)，在原大小有效画布的 [t,t+L−16) 原样放置（t=0,8,16）；空条写归一化浮点 **0**，不 wrap、不插值，不另缩放。原外层 collate padding 及 mask/no_padding 逐像素保持；新空条仍在**同一个有效画布**内，不把左/上空条标为 padding。[RF 取有效比和 encoder proposal 的代码](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/models/transformer.py#L407-L433)用首行/首列计数，挪 mask 会改归一化甚至使一轴为零，不能作等成本对照。
- RF native sigmoid Top300、query/class 同分次序保持；用[原生 postprocess](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/models/postprocess.py#L199-L221)产出有效模型画布 (h,w) 的 xyxy。FP32 减去 (t,0,t,0) 或 (0,t,0,t)，再乘 (W/w,H/h,W/w,H/h) 回源像素、裁到原图、检查面积与类别，与基线统一转原六列。框如果逆变换前即被画布截边，不可能进入后述内部范围；不以裁边“补救”其候选。配对与 scorer 全在原图口径，算相位距离时才乘逆比例回有效输入像素。
- 首 32 图**计入**三视图导出，仅作真实契约和吞吐检查：图身份、非方形 shape、mask 相同、裁后同内容、四边逆变换回环 <1e−4 输入 px、FP16 有限、常规无变换前向的关键检查可复用同版本已验回执。若尺寸/坐标契约或成本外推不符，停止，不切换普通 predict 或删难图凑预算。全部 B 图和原始 GT 参与**每臂 AP**，不重标、不删掉近边界 GT；只有允许修改的框限制在各臂映射回源输入坐标的共同内区：轴 a 为 [32,L−48]、垂直轴为 [32,L⊥−32]，须整框位于其中。覆盖不足只能 STOP。

## 3. 三个不同读数，不互相代替

**Z｜位置敏感性测量（仅诊断）。** 每视图原生 Top300 → 阈值 .001 → 同类 NMS70 → Top100；全 B700 用 E05 正式 .50 一对一匹配。同一 GT 在 0、8、16 均命中且 GT/其三个取胜框均完整落入共同内区时，以输入画布像素计算四边平均绝对差 d；每实例 z=[d(0,8)+d(8,16)]/2−d(0,16)。报告所有原 GT 的三视图匹配交叉表、掉检、支持量与按场景区间。要求 ≥500 个 GT、≥100 场景，z 均值 ≥0.10 px、95% 下界>0。正值表示**较短的半步在此对照中反而更不稳定**，不是 patch16 因果识别。原生 P 与裁后 0 的差揭示边缘上下文介入，不能当相位；+16 控制普通平移 TTA 且相位相同，但平移对 DINOv2 插值绝对位置、encoder/decoder 的 mask 派生位置、窗口/边界、填条位置仍有影响。布局同、裁源像素同、填充值和面积同不等于位置作用同；共同内区减少直接边界混淆，无法消除远程注意力。无需第四个机械对照，也不声称相位是唯一原因。

**G｜等动作数、固定席位几何控制。** 原 RF 与每个 t 视图的合法 .001/NMS70 后行，用 [S-PAIR link](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/s_pair.py#L140-L160) 同图同类 IoU≥.75 降序一一匹配，原行 ID 破同分；**先**按共同内区滤锚和 donor，再做配对。不用 GT。三个 t 都有对应的锚行 ID 交集是唯一可动支持。Gₜ 在原三族 P **同一簇同一席位、同比例**改坐标：每原 RF 行位移=0.5×(donorₜ−anchor)；乘该行在原簇的加权分份额，簇内累加。保留同一原 score/class/order、100 席，不重聚类，无新增检测。各 t 位移幅度可不同，不以固定动作数宣称同剂量；列面积尺度、边幅和实际变化数。G₀ 为裁边+双视图基准，G₁₆ 为同相位常规平移对照。支持原先训练假说还须 G₈−P mAP12≥+.05 pp 且两档严格 AP 之和差>0，较 G₀、G₁₆ 两差点值均>0，.90/.95 原取胜 GT 损伤率各≤5%，以及 ≥30 场景实际发生十档任一正式匹配命中集合变化。任何 G 臂都**不是可直接部署 AP**，不可当成 D 成果。

**D｜真的能部署的双视图回放。** Dₜ 单独运行，配对条件同 G，但每臂只用原 RF + **该 t**，不用其他 t 存在性取得共同支持；可在实用推理仅做一次额外前向。受配锚框坐标取 (原＋donor)/2，保留原锚类别、原分、原行 ID；其它锚原样，无 donor-only、无未配罚分、不增加原始候选或重复信用。每臂用原候选级 .001/NMS70 去重、原 R20 2/4/4 三族 trace、WBF .75/.001、Top100、E05 十档。先复放未改原 RF → 同一顺序得到 P；移坐标后真实重跑 WBF 与席位，不封存 G 的匹配/席位。一个 RF 槽仍为 ×4、一份支持票。三 D 臂相同两视图计算口径，D₀/D₁₆ 不是可事后选的备选包；D₈ 是唯一主臂。不得用 B700 标签挑配对对象、阈值、位移量和融合系数。报告 D 额外/丢失席位、.90/.95 原高分锚救损、每类较强与较弱类别、原生单流和强池两者分别计分。

## 4. 正式 AP 门与结果处置

- **D₈ 晋级低成本推理路线**：对 P，mAP12 ≥+.10 pp、95% 场景配对区间下界>0、原固定五折≥4 折正、固定去 ball/tricycle 后 mAP10 同差>0、ΔAP50/ΔAP95 分别≥−.10 pp，ΔAP90+ΔAP95>0，.90/.95 原取胜 GT 各损伤≤5%。顺带报 AP75 等全部 COCO 十档。对两工程对照的 D₈−D₀、D₈−D₁₆ 区间也报告，不需要下界过零才能认可**推理**。只有 Z/G 也过且 D₈ 对 D₀、D₁₆ 两个配对区间下界均>0，才支持半相位在本干预中比两个对照更有效，仍称关联；若 D 门过而相位证据不足，只报告双视图 TTA。**D 门过时先提交推理另审，不申请长训，不自动生产。** D 门只支持 B700 的 ×4 小池，真实强池信用/去重/提示缓存和主/备用框不可照搬；要接成熟池，另批前向、固定一包、正规重新走 RealCredit/SAM，绝不用 D 结果选择线上配方。
- **D 未过**：只有 Z/G 两门全过、身份和度量可信且 D₈ 未严重伤害 (ΔAP50、ΔAP95 都≥−.25 pp) 才允许把 [P1 双臂训练预算草案](https://github.com/luqie0106/multimodal-object-detection/blob/322d3fd87e63ce49475fc8d691cabe5bb60a52b9/research/rf_phase/PROTOCOL.md#L29-L48)提交另审；v2 的坐标和 mask 契约同样约束 P1。坐标固定席证据也不支持，则直接结案，不能加视图、改幅度、重复或从对照换赢家；不能声称所有相位机制无效。
- **统计**：唯一推理主差 D₈−P；G 和 Z 是固定机制门而非另择候选，D 对照区间只作保守解释非独立确认。沿用 RF2 E05 与原五场景折、600 次有放回场景抽样 seed 20261207；同样本权重成对，AP 用新的池结果正式按图/类/阈值一对一贪心匹配、全局排序、精度包络，每次完整 AP 重求（固定图的匹配可复用），不是均值 IoU 或加总 TP。不得改原类表/删稀有类，mAP10 只做固定严谨性门。B700 反复用于研发，哪怕区间过线也只是开发投资门，非独立确认、更非线上涨幅。 过关后生产匹配才另审。

## 5. 资源和回执

|仅提请审批 P0|硬上限（含所有尝试及约 20% 余量）|
|---|---|
|RTX 5050 GPU 持锁|3 分钟，3×700 原生 FP16，首 32 图计入，不重导 native|
|CPU / 服务墙钟|18 核分钟 / 22 分钟，含 7 个正式池臂及三个诊断视图； scoring 单核|
|主存 / reserved / 新盘|6 / 3.5 / 0.65 GiB，无 swap，低优先级，真实服务独立 cgroup；最多 2 loader、2计算线程|
|工程估计|60–90 分钟人力等效，仅复用 monitor、asset identity、export_rf、S-PAIR、R20/E05 scorer，无新依赖|

历史 B 单次 25.8 s，三视图 77.4 s，启动、锁交接、落盘留 60 s，×1.2≈165 s；不宣称新三视图已实测。CPU 18 核分以三视图历史导出计费 3.46 核分、配对/重放/AP及统计 9.5 核分、账本及控制 1.5 核分，×1.2≈17.35 粗估。超限或剩余窗口不足即停，保留已有资产而不转成子集结果；P0 上限不得挪入训练。GPU 前向结束即释放互斥锁；CPU 评分仍占同一 FIFO 任务直到回执落盘，与其他计算严格串行，不能延后已批准生产。归档实现和协议 SHA、B 候选/图像身份、画布 shape/仿射摘要、过滤/配对/席位账本、锚回放、四臂 pool P/D 与三 G、正式五折/CI/严格救损、退出码、核时/墙钟/内存/盘。独立分支写报告，main 和任何历史研究/生产资产不动。12/23 科研冻结，12/27 比赛截止；如放行也只选有时间做核验和回退的下一步。
