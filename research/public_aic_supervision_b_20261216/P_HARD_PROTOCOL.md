# P-hard v1｜普通匹配正类 MAL 目标的独立短训

**冻结送审，仅文档。未授权计算；未编写训练实现、未部署、未入队。** 本协议继承 [B 组外部审计](https://github.com/luqie0106/multimodal-object-detection/blob/100ad7181f3397e463fb6c09fa09e3b59debed74/research/public_aic_supervision_b_20261216/README.md)、[G 短训冻结与实际 C/F₀ 基准](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/G_PAIRED_RESULT.md)，只允许新增 P-hard 一个端点。不是 TADL 复现，不叠加 A、Dense、G、Co-ATSS 或任何教师。密集监督不因此调整。

## 1. 处理变量和反证

实际启动必须确认归档 C 所用 [EdgeCrafter 源](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L111-L142)、项目 finite guard 和 [冻结配方](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/c3r-20261214/cfg/ecdet/ecdet.yml#L45-L82)一致。对于普通分支，给定原生匹配 I，Y 是由 I 与 GT 类别构造的 12 类 one-hot 张量，Y=0 包含未匹配查询和各匹配查询的其余 11 类；T 为原始 IoU^1.5 软目标矩阵。**唯一改动是在原生 MAL 的逐元素 BCE 调用处将 T 替换为 Y，使用原 logits、原 weight 张量、原 reduction 和原分母。** 原生 IoU / T 计算保留用于等价检查；不由 T>0 反推出匹配。因此即使匹配框的 IoU=0，正类仍改为 1；不能动该行其余类。只在 decoder 末层、逐层 aux、pre 和 enc_aux 的普通 MAL 调用生效；各自沿用自身原生指派中的正类。DN 的各层和 dn_pre 显式保持不变，不能靠是否有 is_dn 字段识别 DN。原生 enc_meta 必须是 12 类、非 class-agnostic；偏离则工程停。

在同一 forward、同一匹配、同一分母 N 下，普通匹配正类的原生 MAL 权重为 1；新旧该项的 logit 梯度差为 (T−1)/N，含固定外部 loss_mal 系数 1。概率 p 位于 T 和 1 之间时，C 惩罚高分而 P-hard 继续提升分数。正权重再分配不会反转该项的梯度方向，这与 [A 的场景正监督](https://github.com/luqie0106/multimodal-object-detection/blob/f82f08e69e1df4c714e2e0acc89badd8df7fef3c/research/landscape_astra_20261216/a0/RESULT.md)不同。固定批次内不改匹配并不保证两条训练轨迹的后续匹配恒等。分类头冻结后，变化只能经原传导到 HybridEncoder，再间接改变查询选择、分类或几何，不能称为只做推理重排。若只提升置信度或单模，不构成可投资结果；硬目标也可能抹掉原置信度中与质量有关的信息，或增加背误和重复。

明确不改：目标/负类权重、空类与分母、Hungarian/GO、训练输入和增强、普通查询 detach、DN、pre/encoder 的非 MAL 项、L1/GIoU/FGL/DDF/LQE、其它损失/权重、推理 Top300 和整个正式评价链。没有 α/γ、LR、剂量、层号、种子或权重扫描。

## 2. 一个新增端点，两个冻结参照

|端点|起点与身份|单模 / 2:4:4 池历史 mAP50–95|
|---|---|---|
|F₀|C-3R A700 e49 EMA / 17,500 次更新：SHA256 `4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748`|42.072802% / 43.301306%|
|C|[已封存等步原生尾训](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/evidence_g/paired/asset-index.json)，不得重训；端点 SHA256 `5e830a678e96aac68f3bb28a74cf5f1d5fe9dbabcc61c85a94759bb12a20bfc8`；原生缓存 SHA256 `68ce95882e4803589a7921f3e04b26cc9ef0a2fa82ee75afb67002bc60f96ea3`|42.746858% / 43.308498%|
|P-hard|从 F₀ EMA 独立启动，不继承 C 权重、优化器或数据游标；仅冻结末轮端点可评分|未知|

复用已验证 [C trainer](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/train.py) 的模型/criterion/guard、入口与训练态语义：A700 可见光，原生 e48/49（350+350 更新），seed 46，1024²、b2、两数据 worker，原弱变换含横翻，无 Mosaic / MixUp / 强增强。仅 HybridEncoder 12,592,896 参数可训；骨干、decoder、DN、框/分类头及全部 BN 运行统计固定，保留相应梯度传导而不误 detach memory。采用新 AdamW β=.9/.999，LR 恒定 1e−5，WD=.000125（bias 和 norm 为 0），全局 clip .1，BF16 model、原 FP32 criterion，EMA 重置至正确起点且只对可训参数每真实更新 decay=.99，700 AdamW 与 700 EMA；无 warmup、val、Best、静默跳步。

部署前固定代码源 SHA、配置包括继承项、A/B 标签/划分/规范行序、R/D 预测/评分版本及所有参照的哈希。应能核出 C 的整轮顺序摘要 `2084e9bb9311f559fa658d0782afcf912bf9d7f3dc073d65aa73411c3000b4fa`、同算法样本/标签摘要 `a02567333392075f56344cd0817b19707242b770ea56690276b75ee72584c7a2`；首20步核对原有逐批身份/有限量，两轮完整摘要必须一致。原生 B700 资产或评分身份不符则停，不重训母对照或重新选亲本。不访问 H600、Test1000、外部模型或数据。参照历史取未舍入值，不手抄显示 AP 参加晋级。

## 3. 工程准入和运行

1. **事前源码证明**：在唯一 staged criterion 副本捆绑可验证开关，仅 4 个普通 MAL dispatch 可到硬目标；默认开关关闭时原生行为不变。不得改原 guard 和部署目录。用原入口的一次真实首批缓存输出，在**同一份 forward、同一批 GT、未更新参数之前**比对关闭/打开时匹配 idx、原 logits、权重、分母、所有非 MAL 项及两条 DN 路逐项相等，未匹配/非 GT 类逐元素 BCE 和梯度不变。检查所有本批有正样本的普通 MAL 路的掩码与 Y 一致，目标恰由软变硬，至少一项 T<1。先检查 dtype/有限性及原生 BCE 的局部正类梯度差，与上式一致（仅允许预定 FP32 算术误差 abs 2e−7 + rel 2e−5）。再由同一次模型图比较总普通 MAL 增量对训练中的 HybridEncoder 参数的梯度，须有限且至少一个非零项；记录增量范数、原始/硬目标支持和实际符号反转数，并不以符号反转或梯度量当科学门。审计前后运行正式训练所见 RNG 相同；同一批仅执行首次正式梯度更新一次。
2. **首20有效步计入**：确认 BF16/FP32 原生路径、实际优化组、首步非零梯度和真实参数变化、冻结版本/BN/EMA 时钟、资源占用和 A700 顺序；持续拒绝非有限梯度，异常前不推进时钟。用首20已扣固定预热的平均节拍按 1.2×外推余下 680 步；另预留导出 60 GPU 秒、评分 40 墙秒及落盘 20 墙秒。CPU 与新增盘按实测外推，导出+评分预留 140 核秒（C 同段测得 113.80×1.2），预检和收尾开销另计入；任一外推超限即停。仅保存两轮实际 checkpoint、同一新端点的候选和诊断；工程故障不自动重试、不中途换参数。
3. **导出一次**：使用原 [C/G exporter](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/export.py) 与严格校验后的同一 B700。前8图部署原生和审计信息路径应精确一致（同模型、BF16、候选/选点身份）；前32图计入一次导出及资源准入，完整性/吞吐/峰值外推不合格即停。不得重新跑 F₀/C；使用原候选和 scorer 按旧身份重放作复现门，不作为新增实验臂。
4. **获批后的调度，不是当前部署**：只在原 FIFO 标为该明确授权的一条任务，使用独立用户级 systemd、持久日志、现有 GPU 互斥锁、nice 19、idle I/O、MemoryMax、MemorySwapMax=0、进程组超时和 CPU 核秒总账，评分单核单计算线程。最多 2 数据 worker + 2 计算线程，亲和/额度沿 C 环境的两物理核隔离，核验实机拓扑。仅在无已批准优先任务和安全窗口足够时执行；不抢生产、不改排程、不动夜间长训 hold。临时服务建议名 `mmd-p-hard-20261216a.service`，无 GPU 空档则继续等，不新建调度器。预算合计借不到额外额度；阶段退出时留下累计持锁时、cgroup CPU 时间、墙钟、内存峰值、CUDA reserved、盘、退出码、失败哈希及资产索引。

[C 的分阶段实测](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/evidence_g/paired/run.jsonl)：C 准入至完成评分 245.338 秒，CPU 355.314 核秒，训练 GPU 持锁 163.912 秒、导出 48.458 秒。合计 ×1.2 = **GPU 4:15、CPU 7.11 核分钟、墙 4:54**，另给约 30–45 秒身份/首批梯度/收尾，实际按首批外推。历史双臂主存峰 5.210 GiB，C reserved 峰 2.113 GiB，双臂总盘 1.395 GiB。

|资源|新增一次硬顶（首批、预检、失败与收尾均计）|
|---|---:|
|GPU 持锁（训练 + 导出）|6 分钟；仅天选 RTX 5050 8GB|
|CPU|12 核分钟|
|服务墙钟（从启动到终止）|10 分钟|
|主存 / CUDA reserved / 新增盘|7 / 4 / 1.5 GiB|
|swap|0|

## 4. 正式裁决与停止

[原 §4 评分合同](https://github.com/luqie0106/multimodal-object-detection/blob/24f54176b443f80ad46859d017946436760762eb/research/native_information_r2/PROTOCOL.md#4-共用-ap-裁决和最小归因账本)：唯一 P-hard 原生 300 框，.001、NMS70、单流全图 Top100；固定三族池每流 .001/NMS70 **不预截单模 Top100**，按原 F/R/D 次序 2/4/4、WBF .75 重聚类、原分数与裁边、全图 Top100。E05 原分类、稳定同分次序、每类每档贪心一对一、严格 recall 大于阈值的 101 点插值，12 类十档全量 mAP。继续使用同一 B700 290 场景、原固定五折和 seed 20261207 的 600 次同场景配对重抽样；重算整域 AP 和分母，不平均场景 AP。

主量 **D=W(P-hard)−max(W(F₀),W(C))**，每次重采样内重取更强参照。点值按全域未舍入值。晋级必须全满足：

- D≥+0.10 pp、双侧 95% 场景配对区间下界 >0、至少 4/5 固定五折的同定义 D>0；
- 正式单模 mAP12 不低于 C（亦报告相对 F₀）；两旧参照下池 mAP10（去 ball/tricycle）和按每图两方较短名单截断的池 mAP12 增量仍各 >0；
- 对两旧参照，池 ΔAP50≥−0.10 pp、池 Δ(AP90+AP95)≥0。单项 AP90 下降不是单独否决；严档合计是对硬目标抹去质量排序的专门保护，不修改正式 mAP 类别分母。

报告正式 AP50/75/90/95、各类各档、五折、相对两参照和最大值的配对区间。记录 E05 .75/.90/.95 贪心匹配救回/损伤（含原正确高排框）、重复 FP（同档旧 GT 已被更高分框消费）、对任意 GT IoU<.1 的背景 FP、Top300 格点变化和进入池前新/旧同类可覆盖事件。它们解释失败或成功，不因排序改变而宣称新几何，也不追加固定几何重打分臂。分类干预不以新增严格几何框为晋级前提。没有其它候选、不按子群定权、不取最后一次训练以外的端点。任一工程门失败＝工程停止；可评分但门未满足＝开发 STOP（区间跨零注明未决）；均不改剂量追结果。通过只支持另报冻结独立确认，不是可直接部署或独立确认。B700 已多轮使用，区间不涵盖训练种子方差或研究选择过程。

获批前仅此协议归档；本次没有读图、前向、训练、评分、GPU 占用、正式资产操作或修改 FIFO/main。
