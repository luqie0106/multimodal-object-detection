# MMD 异构响应蒸馏研究与下一阶段合同

2026-12-09。基线为远端 `origin/main=9c3c1d0`，研究分支 `research/heterogeneous-kd-20261209`。线上最佳仍为用户提供的 60.4%；本轮没有正式续训、Test1000 推理、线上提交或新涨分结果。正式中长训需用户今晚统一决策。

## 当前推荐

优先学生为 **DEIMv2-X RGB-only Final60**，优先机制为 **GT 实例身份桥接、按异构家族限票的离线响应蒸馏**。维持原生推理网络，不加检测头，不改变最终候选预算。保留全部原生 GT 损失，只在最终匹配 query 上增加低权重监督。

这不是可以立即长训的结论。TX 已有强池候选主要是 H600 评估资产；有界检索没有确认完整 Train1400 类别响应缓存，不能把“模型训练于1400图”当作“缓存预测了1400图”。目前先完成教师缓存准入，再决定是否值得占用今晚 GPU；只拿 WBF 硬框续训不能代替本方案。

精确固定提案见 [protocol.json](https://github.com/luqie0106/multimodal-object-detection/blob/51d885e/research/heterogeneous_kd/protocol.json)，真实教师资产状态见 [教师审计附录](MMD_teacher_asset_audit_20261209.md)。其中 `status` 明确为研究提案，不能作为自动启动长训的授权。

## 已消费的证据及停止边界

先读取路线筛选、P1混杂修正、IR/Corners和执行交接；另核对 R23–R27、R43–R47 相关实现/报告，以及 `origin/research/rpsb-final60-joint-20261208`、`origin/work/r45-strong-pool` 的最新强池记录。R23–R27 的坐标选择、图像边界头和分布重加权失败不再重做；本方案直接改变学生训练，不在同一批候选坐标上再拟合选择器。

当前覆盖缺口指向定位，而非不断增加相似模型。原路线报告把最终未覆盖的120/814/2702/3561个GT分解，其中输入也无框者为13/254/1749/2887个（IoU .50/.75/.90/.95）。**这是最终缺口中的分解，不能当成全体GT上的无条件raw池缺口**：原代码先筛选 `final_misses`，再统计 `absent_from_input`。本轮对同一SHA的V36+R45Best stage做无条件计数为13/261/1771/2904；少量目标可能通过融合合成出比所有输入都更高IoU的框，两种计数须分开。原报告不回写，新口径另存回执。

原分解中，输入有几何机会而最终未兑现者为107/560/953/674，包含低分、NMS、融合、排序及预算因素，不能全归因于 WBF。原报告最终缺口内的 `.90` 输入也无框部分按原图尺寸为小355/中994/大400，`.95` 为440/1573/874。它们是GT-wise几何存在性，不是一对一AP上限。[既有分解](MMD_score_route_triage_20261209.md)、[本轮机会诊断](evidence/heterogeneous_kd_20261209/h600_opportunity/report.json)

R43 的 C4 与旧 DEIM/C3 的中心和宽高残差相关仍约 .58–.69；异构架构不意味着独立误差。R45 在固定强池中的增量比新增同源 Final60/RPSB 的后续增量更明确，但 R45 Best 使用 H600 选轮。后续教师优先固定 Final，不能用新 H600 结果选教师/阈值。最新强池114配方中的局部 +.1pp 不能当线上增益，也不能累加到65%。

IR 融合、P2、顶部 LoRA、Score-only、Corners、RPSB 和相同 YOLO26s 训练均保持停止。本报告不重新打开它们。

## 学生选择：选择训练可控性，而非压缩率

| 候选 | 已有优势 | 主要代价或证据缺口 | 选择 |
|---|---|---|---|
| DEIMv2-X RGB-only Final60 | H600原生NMS70 mAP55.97215/AP90 26.87378/AP95 10.61045；FDR/原生GT损失可完整保留；现有TX训练、导出与恢复链；DINO trunk已冻结，显存余量较大 | 与C3/RPSB/DEIM教师高度相关；新KD不能仅加强重复投票；强池中后续增量较小 | 首选，母体及既有评分身份已现场核验 |
| LT-DETR R45 | Final72既有global top300/无NMS单模mAP52.80630/AP90 23.23257/AP95 7.81712；固定强池新增更明确，适合作异构教师 | 新学生训练成本高；原始训练约30s/update（历史硬件/批量条件），不能等同Final60每步成本；单模后处理口径不同 | 本轮先作为教师，学生候补 |
| C4 DEIM-D-FINE-X | H600 NMS70/Top100 mAP52.92028/AP90 24.60788/AP95 9.20159；HGNet与DINO具有一定互补；FDR兼容思路成熟 | 与DEIM族共享定位机制及共同误差；现有正式权重和恢复链在不同环境，迁移成本额外 | 优先教师，暂不同时开发第二学生 |
| RF-DETR | DINO系但检测训练机制、query与框参数化不同，能提供分类响应互补候选 | 不能将其框分布直接映射为DEIM bins；必须核查完整权重/推理环境与缓存 | 优先教师，学生成本尚未建立同口径比较 |
| YOLO/RT-DETR/旧DEIM-L | 现有成熟模型、可作低成本备选教师 | 较旧/较弱亲本可能放大共同错误；YOLO26在当前池外高IoU新增很少；同源多视图不算多票 | 审计保留，不默认全上 |

上述不是所有亲本的无偏排名。不同历史评分口径、选轮和分辨率不能拼成精确排行榜；未找到同口径单模指标的候选不填猜测数值。Final60与固定池的完整能力比较以审计附录实际找到的评分回执为准。

母体：`runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth`，SHA256 `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`。60轮、每轮700更新、总42000 optimizer/EMA更新；总训练13525.56秒。末轮217.17秒，平均update .2986秒，allocated2976.77 MiB、reserved3304 MiB、GPU进程峰值3466 MiB；CPU峰值2652.69 MiB。[母体完成回执](evidence/heterogeneous_kd_20261209/student/complete.json)、[末轮](evidence/heterogeneous_kd_20261209/student/epoch-060.json)。这些是原训练实测，不是新KD实测。

## 教师身份、缓存与数据合同

首选 RF-DETR、LT-DETR Final、C4 Final 中准入成功的最多三家族，每家族一份固定权重，至少两家族建立一致监督。排除学生本身、C3、RGB Final60衍生、RPSB和包含H600训练标签的Full亲本。C4仍与学生相关，不能据其家族名称承诺独立性；真实残差和新增覆盖需报告。

合法缓存须同时绑定：

1. 精确Train1400 stem集合、图像清单SHA、原始标注SHA、场景映射和显式12类顺序；H600/Test1000不可进入数据加载器。教师见过Train1400是合法训练内蒸馏，但会放大训练内过拟合，须披露，不能称亲本OOF。
2. 模型架构/源pin、checkpoint完整SHA、取model还是EMA、训练数据重叠、预处理和推理精度；文件名不能代替身份。
3. 原图归一化xyxy作为公共坐标，显式记录裁剪/letterbox/直缩和逆变换。原缓存cxcywh必须真实转换并往返核验。不同分辨率不能只按1024像素直接相减。
4. 原生实例ID、原生框、标签和score。query-class top-k候选须按原query合并，不能把同一query的不同类别当独立实例。缺原query身份时，不得凭近似坐标假称已恢复。
5. 完整响应须保留同一原生实例的12维响应及概率定义；YOLO objectness×class和DETR带LQE的sigmoid不能冒称相同校准量。只有后处理score/坐标时，明确只有候选监督，不能反推出其余类别或FDR分布。

LT缓存是重要例外：其源代码按query外层/class内层保存全部3600行，没有Top-K截断。实测600图每个连续12行均恰为0..11类、共享完全相同的框，180,000个实例组通过检查，因此可恢复完整 `[300,12]` **sigmoid概率**和框。query序号可按固定导出顺序推导，但文件没有显式ID字段；pre-sigmoid logits及FDR没有保存。这提高了导出实现复用程度，但该缓存仍是H600，不能用于训练；Train1400仍须另推。

代码 `check_manifest` 只做必要元数据拒绝，不证明元数据真实；正式导出器还必须核对实际清单、SHAs与原生候选回放。缓存按图分片、流式读写，不缓存中间特征，不把整个库常驻GPU。

## 新增的有界教师—学生定位机会诊断

TX只读已有H600候选和4028 GT，固定Final60学生、LT Final72与C4 Final100，未推理、训练、重融合或计算新AP。三份候选SHA与固定V36+R45Best stage SHA核验；13.77秒、peak RSS约1.24GiB，服务MemoryMax2GiB/SwapMax0。此阶段与此前仅元数据审计分开记录。

| IoU阈值 | 学生原生top300未覆盖 | LT/C4同预算候选并集可补 | 学生与两教师都无框 | LT展开3600行后可补 |
|---|---:|---:|---:|---:|
| .50 | 145 | 86 | 59 | 91 |
| .75 | 1127 | 479 | 648 | 488 |
| .90 | 2796 | 545 | 2251 | 550 |
| .95 | 3555 | 310 | 3245 | 314 |

同预算指各检测器global query-class top300，LT全部3600类行的乐观几何机会单列，不能据其更多行数夸大优势。GT可重复使用候选、忽略部署排序，且低分或非argmax类别也可能进入GT最佳配对；这不是一对一召回、AP增益、Train1400门控覆盖率或可学习性证明。

在两者均IoU≥.5的GT上，LT—学生四边归一化残差相关为 .571/.608/.573/.561，88.27%残差向量同向；C4—学生为 .582/.642/.620/.585，89.42%同向。全部GT上，LT较学生IoU好至少.02的1323个、反向1536个；C4为1566/1253。**教师确有更好框，但共同误差也很强，不能无条件平均蒸馏。** GT门控、教师自相关控制及原生GT损失保护有实际必要性。

原始V36+R45Best上下文之外，LT Final72/C4同预算并集在.90/.95分别存在71/49个GT几何机会；这是固定Best上下文引入已有Final端点的差异，不是新模型信息、当前全资产池的独有机会或新的线上收益。正式评估另保留含Final+Best的固定强池，检查收益是否只是复现已存在教师的投票。[完整指标与源SHA](evidence/heterogeneous_kd_20261209/h600_opportunity/report.json)

## 具体机制与数学含义

### 实例桥接与不确定性

各教师先用同类GT做一对一Hungarian IoU匹配，仅接收IoU≥.50的实例；学生使用原生最终层GT matcher，GT索引是身份桥梁，绝不要求异构query编号相等。教师同一GT上的家族数至少2，所有成员两两IoU≥.70；否则不产生KD。每家族等票，避免未经校准的置信度决定哪个架构更重要。共识框取等权均值，并保存成员、离散度、家族数与GT IoU，不能只保存WBF结果。

这些门是待验证的固定设计常数，不是从H600调出来的最优值。用完整Train1400做CPU审计时，要报告因错类、低IoU、分歧、缺响应和自监督排除分别损失多少GT；门控覆盖过低即停止首轮，不通过降低阈值挽救结果。至少10% GT有两家族有效几何、被接受实例中至少80%具备真实完整响应，才值得进入响应KD GPU准入；否则先重新评估缓存成本和机制。

### 分类条件响应

只有全部支持教师都有真实12维响应且其argmax等于GT类别时，令每教师独立类别概率为 \(p^t_c\)，先家族等权平均，再归一化为条件类别分布 \(r^t_c=\bar p^t_c/\sum_k\bar p^t_k\)。学生也用 \(r^s_c=\sigma(z^s_c)/\sum_k\sigma(z^s_k)\)，添加 \(KL(r^t\|r^s)\)。以logsigmoid/logsumexp计算，保留FP32损失数值域。

这蒸馏的是实例内的相对类别响应，刻意不声称跨架构绝对置信度已经校准；它不是softmax logits KD，也不是完整分类/质量解耦。缺类别向量就令该项为零并显式记录 `responses=0`，不能用稀疏top-k score散射成伪完整向量。

首轮分类与几何共用下述定位信任门，使该配对机制聚焦教师确有定位优势的实例；分类响应的实际覆盖率须另报。

### 高IoU几何与质量响应

在相同增强坐标中，令共识框为 \(b_t\)，GT为 \(g\)，学生框为 \(b_s\)。仅当 \(IoU(b_t,g)>IoU(stopgrad(b_s),g)+.02\)，且GT几何与教师几何梯度在框空间点积非负时，增加 \(L_1(b_s,b_t)+1-GIoU(b_s,b_t)\)。教师目标全detach；分母为所有匹配GT数，不能因门控稀疏把少量目标的梯度放大。

同时可增加质量下界损失 \([\max(0,stopgrad(IoU(b_t,g))-IoU(b_s,g))]^2\)。这是GT测得的教师定位质量向学生框的监督，不是恢复了教师质量logit，也不修改学生score/LQE头。它直接鼓励学生在GT下达到教师已有的定位质量，原GT回归仍允许超越教师。

框空间门使用相同 `L1+1−GIoU` 几何代理相对GT/教师的梯度；它不等于带原生权重的完整MAL/FGL/DDF梯度。代理框空间点积非负**不保证参数空间不冲突或真实GT损失逐步下降**，分类KL和不同实例也可能通过共享参数互相影响；真实GPU准入须测KD/native的参数梯度点积与norm，不能把小张量合同当作这一保证。teacher/GT差异和受共同定位残差影响的目标单独报告。

GT是精确坐标监督，教师框不会比GT更真；理论上它不会凭空增加标签信息。其可能收益是优化路径、跨架构响应与误差结构正则化，而非复制教师后必然得到更高AP。共识也可能共同偏错，故GT损失不减权、不替换、不插入教师伪GT；对门控外实例维持普通训练。

### 与原生MAL/FGL/DDF/FDR兼容

实际pin的criterion用GT生成FGL目标，并保留跨层匹配、aux、DN及同构DDF。新实现先完整调用原criterion，再加最终层KD；不把外部教师写进 `teacher_corners`，不更改MAL目标，也不触碰原始DDF的query/bin空间。[固定源码](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_criterion.py)

异构回归分布若将来必须蒸馏，应先经各教师自己的参考框/support解码到物理边坐标，再将一个**明确定义的新目标概率测度**推送到学生当前reference/support，显式处理超出support的质量。只有教师均值框时，最多构造两bin插值点目标，不能称其为教师边不确定性。第一轮只在公共坐标蒸馏，不新增此复杂度。

### 增强合同

第一轮两臂统一确定性square1024原图视图，关闭水平翻转、Mosaic、mixup、copyblend、随机裁片和photometric jitter，让缓存响应与学生实际输入视图一致。即使类别标签在翻转下不变，检测器类别概率也未必严格翻转不变，不能只变框后声称响应完全同步。原生模型对照使用同样简化增强，故只回答该续训分布下KD的因果差异，不与原60轮配方直接宣称同预算提升。

水平翻转坐标往返合同已在CPU通过；若正式方案需要翻转，应先对原图/翻转两视图分别离线导出真实教师响应，按view ID缓存并共同变换GT和框，推理及存储预算相应乘2，再冻结两臂同一视图序列。不能默认沿用原图类别向量作为精确的翻转响应。正式配置须在批准前确定视图数量，不在配对训练中途更改。

若后续需要裁片，必须保留源图/实例身份、遮挡及裁剪后的可见率，重新定义何时仍信任原图教师响应；不在首轮顺手加入。

## 普通续训/蒸馏配对合同

两臂同一母体EMA初始化模型；不把EMA权重与旧raw模型的AdamW moments混用。两臂统一fresh AdamW，trainable lr1e-5、norm/bias wd0、其余wd1.25e-4，warmup100更新；DINO trunk冻结，所有BN running stats锁定eval、affine仍与对照同样训练。batch2/accumulate1、BF16 forward/FP32 loss、梯度clip .1。matcher固定成熟阶段absolute epoch99（与本轮native准入实际调用一致），不能重置到早期匹配阶段。

两臂EMA从已加载母体精确复制、updates=0、decay=.999/warmups200，只有成功optimizer更新才更新。首选固定final EMA，raw final另报但不在评分后择优；保存模型、EMA、优化器、计数、RNG、样本cursor、scheduler与缓存SHA。step0严格检查raw/EMA输出和BN buffer一致；恢复需核对下一更新、跳步和EMA计数。单靠`load_state_dict`成功不算恢复准入。

建议首轮每臂3轮、2100更新做机制筛选；正式每臂20轮为当前预算提案，待缓存/吞吐和筛选结果再决定是否扩到30轮。两臂不得只给KD额外轮数。筛选不要求每个CI下界均大于0，但至少不出现普通续训也明显退化、KD强烈冲突、响应覆盖过低或只复制教师错误；正式生产仍须完整对照。

## 评价与决策

训练完成后立即原生导出→统一评分→固定池回放→SHA/退出码归档，再进入下一臂/任务；不以工程失败当科研阴性。评价同时保留：

- 单模型mAP50–95、AP75/90/95、逐类，以及中大目标尺寸诊断；非标准area-restricted切片明确标注，不能冒称标准COCO APm/APl。
- raw候选、原生Top100/NMS和固定池三个阶段的IoU覆盖、真实一对一TP/FP、排序及共同定位残差；GT-wise最大IoU不代替AP。
- 对教师已有更好框、输入池全缺高IoU框、后处理损伤、师生共同偏差四组分别描述。分组仅供事后解释，不作为H600训练mask。
- 固定 `V36+R45Best` 历史无Full池为主上下文、已有 `V38+R45 Final2+Best2` 为次上下文，后者同时含教师Final/Best，可检验重复模仿。各池先固定addRGB2母体对照，KD仅替换该RGB2槽，原C3及其他教师、总预算均不变；不把“追加KD”相对无学生的增量全归因KD。不得新扫权重/重拟合融合头。
- 同教师误类/同向定位残差的频率和新增高IoU候选；只提高与教师相似度但无单模及固定池增量就停止。历史H600选型、Best选轮和共享232场景偏差继续披露；母体见过全部Train1400，内部留出也不变成新独立泛化集。

## 工程状态、预算与准入

新增教师成本和共同输入视图的真实GPU smoke已完成：LT/C4分别保留完整原生300×12 logits/probabilities和框；两教师共享PIL bilinear1024 uint8 RGB的SHA经独立复核一致。学生loader逐字节对齐、真实native损失/参数梯度和恢复链路仍由有界准入验证，不能由教师smoke替代。[教师运行回执](evidence/heterogeneous_kd_20261209/teacher_train8_smoke_execution.json)、[共同视图复核](evidence/heterogeneous_kd_20261209/teacher_shared_view_train2_validation.json)。

核心原型：[response.py](https://github.com/luqie0106/multimodal-object-detection/blob/51d885e/research/heterogeneous_kd/response.py)，包含元数据拒绝、GT桥接、家族共识、类别条件KL、几何与质量下界、native criterion包装接口；[cpu_contract.py](https://github.com/luqie0106/multimodal-object-detection/blob/51d885e/research/heterogeneous_kd/cpu_contract.py)验证合成合同。它不是完整训练器，也未宣称真实DEIM输出、训练增强、断点恢复和全链路评分已经准入。

最终 `cpu-05` 在TX CPU通过，耗时1.49秒、peak RSS约517MiB，CUDA未初始化；systemd设MemoryMax1GiB/SwapMax0，结束时MemAvailable12663MiB、PSI avg10=0。回执中的两个源码SHA与本分支最终源码一致；包含质量下界、query去重要求、类别顺序/标注拒绝及stub原生接口零KD等价测试。早期fusion环境缺SciPy的失败完整保留，改用已有 `.r45-envs/ltdetr`，未安装依赖。[最终CPU回执](evidence/heterogeneous_kd_20261209/cpu_contract.json)、[阶段日志与资源记录](evidence/heterogeneous_kd_20261209/cpu05/)。合成接口测试不能替代真实native零KD等价、参数梯度和恢复准入。

| 预算项 | 当前证据与估算 |
|---|---|
| 学生3轮×2臂 | 以原225秒/epoch约22.5分钟，加KD/导出评分开销；预留30–45分钟，非新实测 |
| 学生20轮×2臂 | 原吞吐约2.5小时；考虑KD/native重新匹配、BN锁定及导出评分，预留3–4小时，需真实step测量再冻结 |
| 学生30轮×2臂 | 原吞吐约3.75小时，预留4.5–6小时；不默认安排 |
| 学生显存 | 原reserved3.23GiB，最终300×12响应及少量GT目标很小；工程准入上限6.5GiB，不能由原训练显存直接宣称新KD已通过 |
| 两教师响应库 | LT/C4各Train8实际NPZ合计462,341B；同时保留logits、probabilities和框时，1400×300×(12+12+4)×4×2≈94.1MB（十进制），压缩实测外推约81MB，含元数据预留150MB。共同视图Train2另存，未生成全量缓存；翻转第二视图约翻倍 |
| 教师GPU | LT/C4原生视图各Train8 forward event为6.215/1.840秒；共同PIL视图Train2合计2.385秒。全Train1400单视图两教师外推19–23.5分钟GPU forward event，端到端预留30–45分钟，非全量实测；峰值reserved LT2440MiB/C4766MiB。完整覆盖率仍未测 |
| CPU并行 | MemAvailable≥6GiB、PSI avg10≤1、单任务MemoryMax4GiB、线程1、SwapMax0/极小固定值；出现回收压力则停CPU研究，让GPU任务优先 |

缓存生成在用户本轮仅低成本GPU准入授权之外的部分，必须随正式方案一起报预算后决定；不自动生成所有教师全库。若缓存缺失且ECDet准入通过，今晚优先ECDet正式训练，响应KD暂不抢占其窗口。

## 原生真实短段与恢复诊断：状态恢复已核实，原逐比特重放门仍未通过

`native-admission-07` 的launcher和进程退出码均为0，但科研准入回执明确为 `partial_resume_mismatch` / `admission_passed=false`，不能把进程成功当作全链路通过。[实际回执](evidence/heterogeneous_kd_20261209/native_admission/attempt-07-receipt.json)、[来源](evidence/heterogeneous_kd_20261209/native_admission/attempt-07-provenance.json)、[阶段账本](evidence/heterogeneous_kd_20261209/native_admission/attempt_ledger.json)、[接管状态](evidence/heterogeneous_kd_20261209/native_admission/progress_latest.json)。

固定共同视图两张Train图完成普通/KD各2次有效更新，另有KD第二步的恢复重放；未读取H600/Test监督，未做导出评分。零KD原生损失逐项相等，150次sanitizer检查未见非有限loss，DINO及BN buffers保持不变，模型与EMA均真实更新。KD两步总附加loss为0.005126/0.001491；有效几何/响应实例为2/1，不能外推全1400覆盖率。box-head原生/KD梯度cosine为0.4331/0.4291；class-head为−0.01969/0.001512，说明框空间门不保证所有参数梯度无冲突，不能据此宣称完整参数空间安全。

普通/KD峰值allocated约2939MiB，KD reserved3248MiB。脚本累计前向、损失、反传、更新及零KD检查计时4.9895秒，进程wall13.045秒；这不含早先失败attempt的CUDA context/加载开销，也不是完整数据吞吐基准。两臂第二步分别0.329/0.314秒，均复用相同两图且KD额外测量了梯度，不足以声称KD比普通训练更快。

随后只用同一个step1 checkpoint、同一学生初始化、同两张Train1400视图与相同缓存监督做了两次恢复重放；没有重做普通臂、教师推理或零KD等价检查。模型、EMA、AdamW及Python/NumPy/Torch CPU/Torch CUDA RNG在每次step1恢复后逐字节完全一致。固定前向的80个输出tensor（1,686,529个元素）逐字节相等，所有loss分量也完全相等；重放loss还与attempt-07原连续step2回执完全一致。逐次从磁盘重新载入step1文件，磁盘SHA在更新前后不变；单参数CPU核查确认AdamW的CPU `step` tensor会与加载到内存的checkpoint对象别名，更新时只改变该内存副本，所以两个重放没有共用已变异的optimizer state。

数值差异首次出现在反向传播之后：clip后梯度相对RMS为0.0026564、最大有限绝对差1.9301e-5。AdamW更新后模型参数最大有限绝对差1.3605e-5、RMS 3.2468e-8、相对RMS 1.7672e-8；EMA同量级，optimizer state相对RMS 6.0248e-7、最大差1.9301e-6，更新计数相同。RMS只统计两侧都有限的位置；model与EMA的3,040个非有限固定支持值在两次重放中类别一致、没有mask差异。该证据把边界定位到精确恢复后CUDA反向/更新的非逐比特数值差异，没有发现model/EMA/AdamW/RNG遗漏。源码确有CUDA `grid_sample`路径，但本轮没有单算子消融，不能把差异归因到某个特定kernel。

因此，**attempt-07原始 `partial_resume_mismatch` / `admission_passed=false` 保持不变**；恢复状态与前向/loss复现已单独核实，不能据此声称逐比特续训、正式训练器准入或KD有效。全Train1400教师响应覆盖仍未建立：本次只复用LT/C4两图缓存；此前有界检索未发现完整Train1400缓存，但不据此声称全局不存在。导出、推理、评分、归档衔接未运行；正式训练仍需用户今晚决策。恢复诊断实际耗时3.1817 GPU秒、19.7667秒wall、进程峰值RSS 5,263,372 KiB（5.02 GiB）；共享GPU锁已释放。[恢复判断](evidence/heterogeneous_kd_20261209/native_admission/recovery_decision.md)、[机器可读准入边界](evidence/heterogeneous_kd_20261209/native_admission/recovery_decision.json)、[数值回执](evidence/heterogeneous_kd_20261209/native_admission/traces/diagnostic-02-raw/attempt-08-diagnostic-02/diagnostic_receipt.json)、[逐项step1恢复核对](evidence/heterogeneous_kd_20261209/native_admission/step1_restore_exact_from_diagnostic02.json)。没有新AP或固定池增益结论。

## 有限的一手研究对照

[DETRDistill](https://openaccess.thecvf.com/content/ICCV2023/papers/Chang_DETRDistill_A_Universal_Knowledge_Distillation_Framework_for_DETR-families_ICCV_2023_paper.pdf)将匹配与DETR蒸馏联系起来；[UniKD](https://openaccess.thecvf.com/content/ICCV2023/papers/Lao_UniKD_Universal_Knowledge_Distillation_for_Mimicking_Homogeneous_or_Heterogeneous_Object_ICCV_2023_paper.pdf)研究异构检测器和离线知识。它们支持“实例/架构对齐是实际问题”，不证明本文GT桥接/门控会在MMD涨分，也不要求我们实现其完整特征适配器。[D-FINE](https://arxiv.org/abs/2410.13842)的FDR与自蒸馏是保留原生机制的理由，不是跨架构分布KL的许可。

本轮推荐一个低成本可证伪合同，拒绝教师数量竞赛、硬WBF伪GT、无对应bin的KL、照搬绝对postscore校准、GT覆盖替代AP，以及把65%作为某条技术路线的既定结果。
