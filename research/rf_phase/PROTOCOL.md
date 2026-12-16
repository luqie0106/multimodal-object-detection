# RF-PHASE v1｜先证伪 RGB 采样相位损失，再决定是否训练

2026-12-16，北京时间。**独立送审，仅推荐批准 P0 三分钟 GPU 诊断，未获准、未执行、未排队。** 当前 RF 第二种子、IRX、RF Full 的顺序和裁决均不变。若 P0 不成立，宁可空卡，不再买一晚同类训练。以下实验只在另行审批后串行执行；不使用 H600、Test1000 或线上反馈。项目依据 origin/main f6289452a72cd1396afdca45afb356f7be72dc63。

## 1. 要买的信号是什么

同一张 RGB 在 RF 的 16 像素 patch 网格上移半格与移整格，理想检测框应只平移、不变形。整像素搬移在原内容坐标中给出一个**精确的相对位移标签**，不用从少数 GT 邻域推断“该把框往哪修”。若两视图的同一实例四边残差为 b+e₀、b+e₈，两者之差没有同一实例的标签偏置和共享偏差 b；减少这项方差可能让原生框更稳定，**既不会校正 b，也不增加原图本来没有的细节**。只会共同预测错也是零损失，原生绝对监督不可删除。这不是已证实的项目瓶颈。

- [历史 RF](../../docs/MMD_R17_astra_research.md#L80-L109) 的输入尺度分析给出 .95 同宽等高框短边平移容差中位约 1.07 输入像素，仅是敏感性，不是相位误差实测。[旧 IR 配准](../../docs/MMD_spatial_rgbir_20261207.md) 把受控相移列为未执行；本案只用 RGB、同一目标、无跨模态配准。不是高分辨率再训，亦不是把验证改成方形 predict。[原生推理核查](../../docs/MMD_R12_RF_parity_audit.md)指出该接口不等价。
- [G](../../docs/evidence/mmd-training-gh-20261213/README.md) 已排除普遍高 IoU 梯度不足的论据；[C-3R](../../docs/evidence/c3r-20261214/README.md) 的新分支不及原生摘要；[普通续训](../../docs/evidence/mmd-next-stage-20261213/kd-e10-result/README.md)可能遗忘。这里没有重加权 IoU、类别专家、候选信用头或续训。RF 官方 [1.12.1 criterion](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/models/criterion.py#L77-L114) 的 IA-BCE、绝对 L1/GIoU 都逐视图计分；普通几何增强没有这项跨视图差分。若某边在两视图中分别偏右一和两像素，原生 L1 推两者都往左；差分项推前者往右、后者往左，不是 L1 加权。
- [R20](https://github.com/luqie0106/multimodal-object-detection/blob/732a36961794595ace56872eedd7aa834d79a267/research/r20_lgf/RESULT.md)、[R21](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e18727b226daa7feab091a5cdd791ce46e/research/r21_fusion_design/RESULT.md)、[R27](https://github.com/luqie0106/multimodal-object-detection/blob/de973b9/research/r27/RESULT.md)、[R28](https://github.com/luqie0106/multimodal-object-detection/blob/d82d091/research/r28/RESULT.md)、[R29–34](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/README.md) 主要处理已有预测或局部动作；取整能降低平均误差仍损失 .283 pp。[V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md) 仅 +.0329 pp，等数对几何 +.0144；[DAI](https://github.com/luqie0106/multimodal-object-detection/blob/c9cc6baed4c25644a07bbfdfe028d4ac885e5d84/research/r26_a_dai/RESULT.md) 和 [R26-B](https://github.com/luqie0106/multimodal-object-detection/blob/4a7e6d9a5ef339da4d9d694f8a5cdadca4df108c/research/r26_b/R26B_CLOSEOUT.md) 也不支持继续给原证据换信用头。本案实际改变检测器的图像采样和回归梯度。
- 最强反证：[K1-a2](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) RF 的 B700 GEO 边际 .179 pp，小于 SCORE .922，三族误差特定分解共模约 95%，非不可约上界。[S-PAIR](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/S_PAIR_RESULT.md) 单流 +.261，池内 −.151；强端 .90 损 25 救 18。RF 名义占比从这里 4/10 到生产 4/46.5，实际传递可能更弱。**没有可信线上涨幅可报。**
- [Shift Equivariance in Object Detection](https://arxiv.org/abs/2008.05787) 与 [Proposal Learning](https://openaccess.thecvf.com/content/WACV2021/html/Tang_Proposal_Learning_for_Semi-Supervised_Object_Detection_WACV_2021_paper.html) 已讨论位移敏感性及框一致性。这里不主张首创；项目要检验的是半步相对整步是否有额外误差、能否在不增部署视图的前提下守住异构池严格 AP。

## 2. P0：唯一推荐的近期投资；无拟合

**仅按原 R20 A→B 合同**。复用 [RF2 的身份、计分、场景数组和 geom](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/score_b.py#L62-L161)，核对已存 R_A seed0 EMA (ckpt debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0)、F_A/R_A/D_A B 候选、A/B 清单及互斥场景。原单模 35.028480、池 P=43.301306 复现至 1e−5 pp；可信现成 base 回执和同 SHA 可直接复用。不得挑新种子或替代模型。B700 只是反复使用的开发域，不能作为独立确认。

1. 每图按 SHA256(UTF-8 stem) 首字节最低位 0→水平、1→垂直。用[原生验证 loader 与 FP16 EMA 导出](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/train.py#L163-L198)。在归一化、按比例 resize 后的有效内容矩形内（位移轴有效长度为 L），沿该轴舍去末 16 px，余部不插值，分别置于偏移 0/8/16 的同尺寸画布，空条填规范化零，三份 padding mask、有效宽高相同。不可 wrap、再缩放或把 1024 当实际宽。在裁边前按有效尺寸反平移再还原原图，原生 Top300/类序、截边、.001、同类 NMS70、原顺序不变；原图原 GT、所有图保留。三视图均截相同内容；新 0 仅供机制对照，不冒充原 P。
2. **相位证据。** 三视图各自 Top100 正式一对一匹配，在三者均有 .50 命中且 GT 沿该轴落在 [32,L−48] 的共同对象上，以有效输入像素计四边平均绝对差 d(a,b)，逐 GT 算 z=(d(0,8)+d(8,16))/2−d(0,16)。整步较大却更稳定是相位线索；同一实例可换查询，位置编码、窗口及上下文不能排除。支持需 ≥500 GT、≥100 场景；均值 z≥0.10 px、场景配对 95% 下界>0。列三视图失配/掉检量，不能把条件均值外推到漏检。
3. **池内能否兑现。** 原 RF 行与每个视图按 [S-PAIR link](https://github.com/luqie0106/multimodal-object-detection/blob/d8cc5a71ad533dbc687f05795291795c0c488f29/research/practical_ap/s_pair.py#L140-L160) 同类 .75 一一配对，原行和三份逆变换框均在同一 [32,L−48] 内才可动；全程不看 GT。三臂 G₀、G₈、G₁₆ 均在 **P 的相同原席位** 用 RF 原框到对应视图框的半位移，乘其原簇加权分份额；同簇多行相加，余者不动。锁类别、分数和次序，原 E05 正式重配。报四臂 AP50/75/90/95、mAP12、动作量、.90/.95 双向救损及按场景改动。要求 G₈−P 的 mAP12 ≥+.05 pp、严格两档 AP 差之和>0、mAP12 各比 G₀、G₁₆ 高、原 .90/.95 取胜 GT 损伤比例各≤5%，且至少 30 场景有十档任一正式匹配命中集合改变。G₀ 是边缘裁剪对照，G₁₆ 是完整步长对照；动作幅度可能不同，不称因果分解。
4. 沿用 RF2 原五场景折、600 次有放回场景权重 seed 20261207，z 每次按对象重算均值，AP 每次全量重配计分（固定输出可复用匹配），双侧 95% 百分位；不得选有利折。第 2、3 项须同时成立，缺读数或任一门失守即停止，不试别的位移。这里只判断**是否值得研究**，不证明正则有效。若 G₈ 已较 P ≥+.10 且区间下界>0，优先单独评审更便宜的双视图推理，不自动训练或生产；否则全门通过才送审下段，绝不把另两臂改成候选。

## 3. P1：仅供后续另批的对照训练

- 原 [RF2 A 配置](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/original_a.json) 两臂均 seed0、官方 Medium COCO md5 7223f764a87b863f02eb8d52bf0ce2ee 独立启动，A700 同图序，B700 只终点评一次。ViT encoder/base LR 1.5e−4/1e−4，衰减 .8/.7、AdamW WD 1e−4，clip .1，FP16，EMA .993/tau100，1024 原 mask、多尺度关闭、原增强，2×8 累积，100 轮余弦最低 .1/warmup2，连续 e50 的 EMA，352 微批/轮、2,200 边界，AMP 跳步记账不补。除下述配对和损失外完全不变。
- **C（等成本配对增强）与 E（C＋差分约束）**：每个零起始 batch_idx %4==3，在进入模型、原数据变换完成且已 unpack 后，用第一图构造上述 0/8 两个视图（同 stem 轴，取当前增强后的有效尺寸）代替这一批的两图。若第一图为空、有任一 GT 碰到末 16 px 舍弃带或无 GT 满足内部范围，则原批不变。复制两份目标，保留实例索引，按各自内容宽高/原归一化约定平移中心，形状、mask 同原第一图，重新按原生 collate 约定打包；两图均用原全部损失。两臂图/增强流摘要和有效配对数必须一致。这样最多牺牲 1/8 独立图曝光；故不仅要胜 C，也要胜原生历史 P。若首轮有效配对批 <20，双臂停报覆盖不足，不能换轴重来。
- 只取最后 decoder 的 [`all_indices[0]`](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/models/criterion.py#L1350-L1429)，按 **GT 源行及 query_index 整除 300 的组号** 连接两视图真实 Hungarian 正样本，不按 query 排名硬接；13 组均保留，pad 忽略，不改 matcher/损失归一化。最终原生 [inference 仅第一组](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/models/lwdetr.py#L498-L516)。训练期 C 也算同一项但权重 0，E 权重 1，推理不作配对。
- 令 d 为已知 +8 平移对应的 xyxy 四维偏移，p 为对应框在有效输入画布的像素坐标，a=(w,h,w,h) 为 GT 宽高各自下限 16 px。只对上述内部 GT 各组，在 FP32 计算 r=(p₈−p₀−d)/a，ρ(x)=sqrt(x²+.02²)−.02。新增**原始分子**为 2·Σ匹配对 mean₄ ρ(r)，空集为零，两侧均回传梯度，无教师、无新头。2 对应两视图；与原 [normalizer](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/training/module_model.py#L1077-L1094) 共分母且只除一次，覆盖 batched 与 fallback 返回，禁止额外除以 13 或 8。核验真实配对项非零有效梯度、正样本索引、EMA/AdamW 有效步及原生评估入口。
- 顺序 C 训练→B 导出和计分→E 训练→B 导出和计分，不因 C 分数选参。两臂只作**单端同槽替换** F/R/D=2/4/4，按 RF2 WBF .75、Top100 和上述区间。M 为 mAP12，主量 g=M(E池)−max(M(C池),M(P))；全量、各折、重采样内重新求 max。投资门同时要求 g≥+.10 pp，g 的 95% 下界>0，≥4/5 折正，mAP10（去 ball/tricycle）同定义>0；分别对 C 和 P 的 ΔAP50、ΔAP95 均≥−.10 pp，ΔAP90+ΔAP95>0。原生单模、每阈值救损与误差均列出；三池任一对照的 .90/.95 原 TP 损伤、取胜行更替单列，不拿净计数代替 AP。不能凭一个训练种子声称稳定机制或独立确认。

## 4. 资源、停止与生产分界

以下是**独立申请建议顶线**（含失败、预检和余量，分段不借用），不是实测消费。仅天选 RTX5050；每服务单独 systemd、GPU 锁、低优先级、禁 swap、持久日志、错配/非有限/OOM/外推超限即停。两 loader、≤2 计算线程、总≤4物理核，评分单核、GPU 不可见。与 RF/IRX 及任何其他计算互斥，已运行任务不抢占。

|段|GPU 持锁分|CPU 核分|服务墙钟分|主存 / CUDA reserved / 新增盘 GiB|
|---|---:|---:|---:|---:|
|P0 三视图＋固定评分|3|12|16|6 / 3.5 / 0.65|
|P1 每臂，含导出及评分|120|185|150|9 / 3.8 / 4|
|P0 + P1 两臂合计|243|382|316|9 / 3.8 / 8.65|
|另批 Full，仅训练|315|465|345|10 / 4.8 / 6|
|另批生产，单包预留|24|60|50|10 / 4.8 / 1.5|

[R20 导出及 RF 先例](https://github.com/luqie0106/multimodal-object-detection/blob/b6c98b058103a0168a97daa9a05a1e5ad7362500/research/rf_night/PROTOCOL.md)：B 单次 25.8 s，三视图 77.4 s，另留 60 s 启停，×1.2≈165 s。CPU 以旧三集合导出约 3.46 核分、基线约 .34、固定计分与控制预估 5 核分，×1.2≈10.56。首 32 图计入正式导出，按实际剩余吞吐和核时外推；不得重跑已有视图。P1 沿用 [实际 RF 准入](https://github.com/luqie0106/multimodal-object-detection/blob/bc6c4f9047666e01fad0c03d87075ec7f9affec0/research/rf_night/LAUNCHED.md) 87.05 分/131.02 核分，按增量 10% 加 20% 及启停；Full 按历史 233.42 GPU 分/约 343 核分同法。真实前 160 微批纳入各自正式时钟、逐轮复核 P1，禁止把额外耗时转成缩短训练。预算较旧 RF 是新申请，不动原单项硬限。

工程估 P0 45–75 分、P1 2–4 小时，不新增依赖。只有 P1 全门通过且 12/22 北京时间前能留出 Full、核验和回退窗口，才考虑独立批准从官方初始化在原 Train2000 清单、每轮 1,000 微批、e50/6,250 边界重训 E；不得据此把 H600 视为独立验证。若已批准 RF2 双种子成为新主线，P1 只对原 P 有证据，不能推断胜过新池，先停审。生产另批才替换 61.7% 原始 IRX Real+HS 的 RF ×4 单槽、总重 46.5、完整重算信用/聚簇/去重/选席和变化的 SAM 提示，单独可回退，不改原包、不自动提交。12/23 科研冻结、12/27 截止；不以窗口尚有空余作为追加试验理由。
