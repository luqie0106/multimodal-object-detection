# Z-ROI v1｜同一候选的一次局部重检，值不值得改变取景？

2026-12-16，独立审查及**冻结送审**，未获计算授权。建议给一次开发反证，不建议训练或生产。复用已有整图输出；每图最多 **Z 一次、K 一次，共两次**额外完整前向。不是每臂两次。科研通过也只申请独立复核。

## 1. 最接近的反例不是 R29，而是 C-sparse

|历史证据（只读已有报告）|对本提案的约束|
|---|---|
|[C-sparse Final60，12/11，独立分支](https://github.com/luqie0106/multimodal-object-detection/blob/f4070325527084620b5a0558e79a4807e6382017/docs/MMD_frozen_inference_20261211.md#L81-L105)；[实际路由和仲裁](https://github.com/luqie0106/multimodal-object-detection/blob/f4070325527084620b5a0558e79a4807e6382017/research/frozen_inference/score.py#L77-L149)|已有对象条件化重检：按强池父框和竞争框并集中心、3 倍最大边、最小 128 像素取正方形，完整 RGB Final60 裁片检测。116 次中 87 个属原始小中目标主范围。87 中身份不明 10、邻框冲突 58、未匹配 13，仅 6 次换几何，另一路仲裁 0 次；mAP −.001839 pp。相对旧输入与终端并集，在旧人工边过滤后、末端匹配前的局部候选只新增 .90/.95 覆盖 1/0，最终 0/0。**不只是末端拒绝**：能被拒绝的严格新增本就很少；但没有投影到新模型、宽上下文和正常候选竞争时的反事实，不能分摊取景、模型和末端责任。|
|[主仓早期 R29 取景](../../docs/MMD_R29_astra_research.md#L122-L154)、[执行](../../docs/MMD_R29_execution_report.md)、[同槽补审](../../docs/MMD_R29_supplement_review.md)、[V12/13 回执](../../docs/MMD_R29_production_delivery.md)|Best87 A 把长宽均取 .625 的四角窗全跑；B 从中按候选需求和 RGB 细节选两窗。单模 +.6496/+.8862 pp，作独立新票反而 −.1676/−.3904；同槽替换仅 +.0886/+.1107，区间跨零。历史比赛 V12/V13 为 57.7/57.6，原为 57.5，不改变未过门裁决。本案不重复扫窗，也不另加一票。不要混淆 12/16 的 R29 动作机会选择。|
|[BT1 ROI](../../bt1_roi_refine.py#L1-L96)、[R38 C3](../../docs/MMD_R38_gpu_execution.md)、[ECDet 整图分辨率](https://github.com/luqie0106/multimodal-object-detection/blob/dd5779726b18fc12e4bfe08764fdce949613e80c/research/ecres1212/README.md)|BT1 是 64² 小回归器；C3 将 .625 四角窗作为训练槽；ECDet 1280² 推理改网格、单模 −.8050 pp、P13 −.0280。本案不改变参数、输入网格或 anchor，不回归旧框。|

[SAHI](https://arxiv.org/abs/2202.06934)已有切图加整图；[AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)与 [ClusDet](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yang_Clustered_Object_Detection_in_Aerial_Images_ICCV_2019_paper.pdf)已有条件区域与尺度调整。**不主张首次提出自适应重检**。未在上述历史及主仓/相关独立分支找到“同一原生锚点、一次等算力固定窗对照、宽上下文变尺度、全部合法输出同槽竞争”的完整检验。

待证伪的是整套**取景策略**：相对为同一目标挑选的固定角窗，移动中心和改变视野是否产生并保住三族之前都没有的严格定位证据？改变视野同时改变采样密度、相对位置编码、边界、背景、邻居和查询竞争，不能单因果归于尺度。源图 1920×1080 →1024² 时横向有真实下采样；裁小可保留原先压低的局部细节，不创造光学信息。640×360 已上采样，更多是改变网络尺度。风险是高分锚点本来就准、局部更自信却更偏、人工截边、同类密集重复，及新框在异构池再次丢失。

## 2. 唯一取景和回流定义

**母体及隔离。** [固定 Q 身份表](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/evidence_q/inputs.json)和[准入代码](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/execute_q/score.py#L29-L78)为权威 SHA 来源。F₀ = ECDet-X A700 Final50 EMA（17,500，4d6a2478…5748），整图复用 R19 B 原生 209,996 行；R、D 是原 A700 RF-Medium seed0 和 DEIMv2-X。B700：290 场景、5,296 GT，已反复开发，不是独立确认。仅 B 无标签元数据与 F₀ 决定窗口，整集输出封存后才按原 B 标注评价。核验 stem、原图尺寸、RGB 身份；禁止默认实例化指向旧 val 的 loader。无 H600、Test1000、外部权重、训练、拟合、择类、榜分选参。

1. **共同锚点**：F₀ 旧原生流依原 .001 过滤、同类 NMS .70、全局 Top100。在归一化原图 cx,cy,w,h 上，选 p≥.05 且 16≤1024·max(w,h)≤128 的最高分框；同分依旧输出顺序。无则二臂均不裁，保留整图，计入全域，无兜底和第二锚点。取最高分避免再学价值头；不要求误差/分歧、弱类标签或已知漏检。先封存两份窗表。
2. **K（强固定窗对照，不晋级）**：沿早期 R29 四个贴角窗，宽高为 ceil(.625W)、ceil(.625H)。取锚心到窗心的平方距离最小者（横、纵各除原图宽、高后算；同分左上、右上、左下、右下）。不是盲取不含目标的窗。
3. **Z（唯一主臂）**：a = clip(6·max(w,h), 3/8, 3/4)，cw=ceil(aW)，ch=ceil(aH)。起点 x=clip(floor(W·cx−cw/2),0,W−cw)，y 同理；PIL 半开窗，不填边。即按图像比例保宽上下文，目标较长轴未截限时约 1024/6≈171 输入像素，整图相对倍率约 1.33–2.67；这是一项预设，不是已识别最优。K、Z 完全相同的整数窗可共用一次原生输出，记录逻辑前向与物理前向。两种策略均应完整容纳父框，按几何核验，不得因内容跳图。
4. **共同路径**：只读原分辨率 RGB，在原图直接裁，严格按 F₀ 原 Resize 1024²→ConvertPILImage float/255→ImageNet Normalize，b1、eval、BF16 autocast、FP32 post、原 12 类 sigmoid query×class Top300。post 传实际裁片 [cw,ch]。每窗独立完整检测，不输入 GT 或父框提示，保留所有类别，不限定于原锚点。遵循 R29：先按裁片有效范围裁边，再防截断，距**人工**边 ≤8 输入像素（原像素 8cw/1024 或 8ch/1024）或任一轴占窗 >.60 的局部框拒绝；自然边不作人工边。将保留的裁片 xyxy 加整数起点，再分别除 W,H；只保留原合法行，记录 stem、窗、query×class ID、分数、拒绝原因与变换。边界判据对两臂相同。
5. **回流**：完整 F₀ 原生行在前，再接该臂合法局部行（同分按原序），统一一次 .001 过滤、类内 NMS（IoU>.70 抑制）；不单独投票或另调分。单模 S 截全图 Top100。池 W 用截前同槽流替换 F，原 R、D 不变，按原 2/4/4、IoU .75 traced WBF 重聚簇、排序、Top100。不预截整图或局部的单模 Top100 进池；不复用旧簇，不改原库同源聚簇行为，报告同簇多条同源的频数。F₀ 无局部行。沿原稳定顺序与 E05 正式一对一匹配。

## 3. 冻结评价与停止门

复用[原生信息协议 §4](https://github.com/luqie0106/multimodal-object-detection/blob/24f54176b443f80ad46859d017946436760762eb/research/native_information_r2/PROTOCOL.md#L73-L99)与其 [score.py](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/execute_q/score.py)。母体 S(F₀)=42.072802%，W(F₀)=43.301306%（展示舍入，原复现容差不变）。报告 F₀/K/Z 的 S、W，三对差值、各类十档、AP50/75/90/95、mAP10、五场景折、每图等长、逐删场景极值和去掉最大两贡献类的敏感性。主指标 12 类 mAP50–95，单位 pp。原 R20 五场景折及 seed 20261207 的 600 次成对场景抽样，重算分母及全域精度包络；95% 双侧百分位，不平均各折 AP。仅开发决策。

以下门按未舍入值**同时**通过才申请成熟迁移，K 不可升级：

- **池实际增量**：W(Z)−W(F₀)≥+.10 pp；D=W(Z)−max(W(F₀), W(K))>0，各重采样内重取两对照最大值，D 的 95% 下界>0，且逐折同定义 D 至少 4/5 为正。报告 K−F₀ 区分普通增窗与自适应收益。
- **单模及损伤**：对 F₀、K 各自，Z 的单模 mAP12 差 >0，单模与池的 Δ(AP90+AP95) 均≥0，池 ΔmAP10（去 ball、tricycle）>0、ΔAP50≥−.10 pp，两者每图截至较短名单的池 ΔmAP12 >0。相对 F₀，Z 池在 .90、.95 各档丢失的旧正式命中 GT 数/旧池该档命中 GT 数分别 ≤5%，按 GT 身份而非行号；无分母不判通过。
- **严格定位信息**：对每个对照 B∈{F₀,K}，Z 单模 .75/.90/.95 三档正式 TP 差合计 >0。对 (stem,GT 行,t)，C(X) 为相应流 NMS70 后入池前有同类达标框，T(X) 为 W(X) 正式命中。新增须 C(Z) 且非 C(B)/C(R)/C(D) 中任何一个，且 T(Z) 且非 T(B)；损伤对换 B、Z。两组分别要求新增>损伤且新增覆盖≥5 场景。另要求相对 F₀ **.90/.95 合计至少一项**由局部达标框进入最终获胜簇的上述新增，避免只靠 .75 或其它簇代救。报告全部档及去重目标/场景数，不把一目标多档视作独立证据。

分开追踪：原始整图/局部 Top300 → 人工边过滤 → 同槽 NMS → 聚簇 → Top100 → 正式命中。标明锚点对应及同图其他目标救损（锚点仅按 F₀ 单模正式 .50 命中的 GT 关联，未知另列，绝不回馈推理），原 1024 等效短边 <16/[16,32)/≥32、原分辨率、重复 FP（同类达标但该 GT 已被较早行消费且本行未配）、同源聚簇、旧候选已有而因改序恢复的命中。区分未产生新边、产生后未保留、保留却未获 AP。无直接配对因果声明。

## 4. 准入与资源申请

- **只读核验**：天选路径存在：`runs/research/` 下 `c3r-20261214a/{fa/final.pth,B.json,src/quality.py,cfg/ecdet/}`，`r19-lf-e0-20261215a/inputs/B.json`，`r20-lgf-20261215a/{R,D}/B.json.gz`，`rf2-a-to-f-20261216a/{base.pkl,src/}`，`native-q-20261216a/{queries.npz,native.json.gz,B-images.json}`。核对部署配置和原生 T.Resize/Normalize 注册；F₀ 文件 799,575,106 B，盘可用约 108 GiB（时点值）。未读图片/预测内容、未验算新哈希、未运行程序。正式前读取既有 SHA 清单核对，限定只用 B，工程实现先固定。
- **原入口**：复用 [G 导出的原生推理](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/export.py#L49-L139) 的 F₀ 部分，不载 C/G。首 8 图比对未裁原图适配器与原 loader 的输入张量；取 Q 归档的 F₀ 逐查询 raw 走原 post，复现原类别、身份、顺序及原坐标分数（沿 Q 的 2×FP32 eps）。核对全图恒等窗、局部逆映射、人工边/自然边和裁片实际输入。**不另跑整图**，不宣称新跑整图逐位验证。只有输入与 post 复现及网络身份一并通过才可继续。首 32 个有路由图实际 K/Z 计入全量，若不足则按全部实际行核收；无路由两臂完全同 F₀、直接无支持停止。不按中间收益重设任何规则。
- **成本依据**：[G 配对导出](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/G_PAIRED_RESULT.md)同结构 2×700 图含准入持锁 97.756 s；[Q 三臂](https://github.com/luqie0106/multimodal-object-detection/blob/3a56984063f7550870f3672081abc9f86c5d71f5/research/native_information_r2/evidence_q/complete.json)共享前缀，总 132.2 核秒、墙 98.2 s、峰值 3.57 GiB、reserved .44 GiB，评分约 40 s。Q 的共享前缀不能折算为 2,100 次独立前向。两种裁片最多 1,400 次独立前向，预估持锁 2–4 分钟，扩大候选流及诊断后预估 CPU 6–12 核分钟、墙 5–10 分钟、新盘 <.5 GiB；非实测。
- **申请硬限**（含准入、失败及余量）：RTX 5050 持锁 15 分钟、CPU 24 核分钟、服务墙钟 30 分钟、主存 8 GiB、CUDA reserved 4 GiB、盘 1 GiB、swap 0。最多 2 loader + 2 计算线程，评分单线程。原 FIFO 与 GPU 互斥，生产优先。首批按实测每路由图开销、已冻结剩余窗数保守外推（第 9–32 有路由图均值，裁片阶段余量 ×1.2，另留 12 s 收尾；给 CPU 评分/归档留至少 5 核分钟、5 分钟墙钟），若已用加预期不能满足任一硬限则停。实际每阶段持续约束，不转嫁超额、不删对照。
- **工程失败与科研阴性分开**。保存入口 SHA、计划、原生窗与整图行映射、正式命中/损伤、AP 数组、各阶段资源及退出码。数据身份、部署、复现或预算失败立即留证停止；任一科研门失败（含区间未决）停止，不择优换 K、不加窗、不扫尺度或置信。全过也仅送审一条独立成熟域迁移设计，不默认可穿透 26 路及生产后处理，不自动迁移或生产。
