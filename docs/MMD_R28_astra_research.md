# MMD R28：强亲本选择与训练准入研究

日期：2026-12-01。**推荐优先 Smoke DEIMv2-X / COCO 官方全检测器权重，1024、b2/a8、有效 batch16、全骨干训练。** 本轮仅 CPU 研究、下载、工程和原机准备；CUDA 需用户授权。显存、吞吐及新亲本收益均不能由 CPU 检查代替。

## 1. 已有证据足以转向亲本

- 当前 V10 线上 **57.5%**，冻结 H600 **58.4621190008%**；目标58.5/60/65/70%，截止12月27日。线上数字来自用户。
- R27 三路研究均未准入：Astra 最好58.573600%（+.111481pp，CI跨零），Codex新增原生排序58.420544%，Claude重打分无部署收益。结合R23–R26，不继续原生定位分布后处理或传统融合权重搜索。
- R15-L 实际 `complete.json`：完整100轮 **60865.807秒=16.907小时**，最后一轮588.407秒；正式末轮reserved4276MiB，强增强准入探针历史5048MiB。不能把旧18–26小时预测当成实际训练时间。
- 同一比赛口径单模NMS.70：DEIMv2-L Final100 **53.835616%**、Best87 **54.911296%**；RF Large Final **50.899357%**、Best **52.053207%**。RF Medium Final历史51.949562%、Best50 53.487669%；大模型并不自动提高迁移效果。V10旧亲本/配方身份仍以`mmd_r20_v10.json`及R14资产索引为准。
- R14统一历史资产：旧DEIM Native Final50.977100%（原生导出、top100，融合前另NMS.70）、RT1400/NMS.70为49.661756%、F1十二路整体49.844860%。这些H600亲本与Train2000生产权重严格区分，不拿训练重叠分数比较。
- C2-A Epoch10 单模52.766%，替换V10 −.485pp，新增+.005pp；1280仅推理探针也无可靠提升。支持重新训练更强初始化的亲本，不支持继续现有L末段微调或直接把推理尺寸改1280。
- 训练仅原Train1400，验证原H600。共享232历史场景及H600反复选型偏差保留；不是新盲测。不接触Test1000。

## 2. 官方身份和有限比较

### A：DEIMv2-X（推荐）

官方仓库：<https://github.com/Intellindust-AI-Lab/DEIMv2>。12月1日API确认当前main仍是R15固定版本：

- commit：`f005f50ce565e63f6c298feccb51901a98c3d035`。
- ZIP SHA256：`cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e`；1,590,262 bytes。复用现有已校验ZIP/展开树，不改官方源码。
- 配置：`configs/deimv2/deimv2_dinov3_x_coco.yml`。
- 官方HF：<https://huggingface.co/Intellindust/DEIMv2_DINOv3_X_COCO>，revision `b1d81486dce5686b2afcd38a231d086d142c996d`。
- `model.safetensors`：**205,313,972 bytes**；完整下载实算SHA256 **`c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f`**，与官方LFS记录一致。不是训练恢复checkpoint，也未证明与Drive版本EMA逐张量相等。
- 官方COCO表：X **57.8 AP / 50.3M / 200 GFLOPs**，L56.0/32.2M/144.5。它们是官方640基准，不是MMD成绩、1024训练峰值或8GB准入证据。

**X并非ViT-L。** 骨干为DINOv3 **ViT-S+/16**：384维、12块、6头、FFN ratio6的SwiGLU（L为ratio4 MLP）；4个storage tokens，抽取层[5,8,11]。STA宽64（L32）；HybridEncoder宽256、FFN1024、expansion1.25/depth1.37；decoder宽256、6层、FFN2048、300 queries、100 DN queries、reg_max32。它同时增强骨干FFN、空间适配器、encoder和decoder。

实际safetensors含80类encoder及6层decoder分类头，DN embedding81×256；patch embedding384×3×16×16。恢复`decoder.up/reg_scale`两个shared aliases，只允许15个分类张量重置及2个分辨率buffer重建。DINO qkv mask必须12份FP32/有限值。完整参数数以原机CPU实例报告为准，避免把含buffer的HF51.305M当作可训练参数数。

原机CPU已通过：972张量匹配、17项预期重置；12类X模型实际51,071,996参数、可训练51,071,994。真实1024前向及小形状完整状态重建恢复通过，未初始化CUDA。

公开权重包含DINOv3既有大规模预训练及COCO检测训练，和R15同源路线；本项目没有下载其预训练图像。DEIMv2与DINOv3为各自自定义许可，不能写成Apache。竞赛适用范围尚无独立主办方确认，GPU/正式生产授权应明确接受该公开权重来源。

### B：DEIM-D-FINE-X Objects365→COCO（条件候选）

官方仓库：<https://github.com/Intellindust-AI-Lab/DEIM>；当前commit与R11一致：`09d35d53d39ee3145a1e61e3a989b28b9468d1dd`。

**真实发布物已下载并CPU检查，不再只凭README称“Objects365权重”：**

- 官方Drive ID：[`1RMNrHh3bYN0FfT5ZlWhXtQxkG23xb2xj`](https://drive.google.com/file/d/1RMNrHh3bYN0FfT5ZlWhXtQxkG23xb2xj/view)。
- 文件：`deim_dfine_hgnetv2_x_obj2coco_24e.pth`，**252,173,726 bytes**。
- 实算SHA256：**`f240a1128280eb6ce0fff911e8811a8dff669e18be25f5160db7b4263452277d`**。
- `torch.load(..., map_location='cpu', weights_only=True)`通过；顶层只有`model`，1441个state张量，含buffers共62,896,878元素；分类头80×256、DN81×256、六层decoder。**不是365类O365-only，也不是可恢复的24轮训练状态。** 无epoch/optimizer/scaler/EMA元信息，不把权重包本身称为已证明EMA。
- [论文§4.5/Table8](https://arxiv.org/html/2412.04234v2)：直接使用 **D-FINE 的Objects365预训练权重**，再DEIM微调COCO24轮，官方59.5 AP；原D-FINE32轮59.3。不是DEIM从零做O365预训练，也不是普通COCO-only DEIM-X56.5。
- 精确配置：`configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml`，包括`dfine_hgnetv2_x_obj2coco.yml`及`base/deim.yml`。HGNetv2-B5；encoder宽384/FFN2048；decoder输入384、内部256、6层、reg_scale8，decoder及MLP **ReLU**。不可误用COCO-only的SiLU配置。
- 官方微调：AdamW global2.5e-4/backbone2.5e-6、WD.000125、batch32；24轮、flat12000/gamma1/warmup0、noaug4；增强[2,12,20]、MixUp[2,12)。HGNet原配置freeze_at0/freeze_norm true，继承freeze_stem_only；这是官方配方事实，不是本轮默认冻结骨干的理由。
- 原始O365权重另由[D-FINE官方仓库](https://github.com/Peterande/D-FINE#model-zoo)发布`dfine_x_obj365.pth`。本轮不扩展为第三套下载/训练，也未由DEIM发布物证明其上游训练的完整数据清单与权重SHA链。

B有CNN骨干/O365监督表征的异构价值，单看COCO AP较强；但现有旧DEIM同属HGNet路线，不能预先保证新增候选互补。比A需要额外明确预训练范围授权及不同训练配置验证。**本轮不把B加入自动正式队列。** 已下载文件仅留在忽略的研究目录，未用于比赛训练/候选生产。

B资源仅可作粗规划：1024优先b1/a16 AMP，约5–7GiB、100轮约25–40小时；1280/b1可能7–9GiB以上、约40–60小时。基于旧HGNet-L与X结构增幅，未做B实例训练/吞吐验证，误差可能较大，不作为准入承诺或正式预算。若获权重许可并选择B，再进行其最小CPU/CUDA适配，不为准备次选延误A。

### C：不另开新框架

R15 RF Large没有超过已有RF Medium，R18 Cascade到27轮已暂停且无新准入证据。当前两个官方同系X候选已覆盖可执行升级与异构初始化；没有证据要求再部署大型Co-DETR/DINO或开展榜单检索。A准入价值明确，立即转工程。

## 3. 1024 / 1280资源判断

| 项目 | 1024推荐 | 1280条件方案 |
|---|---|---|
| ViT图像tokens | 4096 | 6400（×1.5625） |
| attention二次项相对1024 | 1 | 2.4414 |
| 首选micro/effective batch | 2/16（累积8） | 1/16（累积16）需另行冻结 |
| 训练显存规划估计 | b2约6–7.5GiB；b1约4–5.8GiB | b1约6–8GiB+，风险更大 |
| 100轮墙钟规划估计 | 约23–32小时，导出/评分另约0.5–1小时 | 约35–50小时，未实测 |

以上为R15实测和结构比例推算，**不是X的实测显存/时间**。AMP、梯度累积必要；骨干不冻结，优化器/EMA仍FP32。现有SDPA路径可能用高效CUDA内核，不能声称已测FlashAttention。源码没有可直接开启的DINO block gradient-checkpointing功能；暂不引入。

首轮建议1024保留b2的跨图MixUp/CopyBlend，先看真实压力测试。若不足，检查其他GPU进程、reserved/allocated/系统余量、DN目标峰值，再单独冻结b1/a16；保持1024、有效batch及LR。b1的BN统计和batch内MixUp并不等价，必须记录。只有b1仍失败才讨论已验证的checkpointing，不能无证据冻结骨干或降640。

1280增加空间细节，但R22已证明仅改推理尺寸无可靠收益；其训练收益仍未知。当前优先恢复有较高成功概率的1024正式训练，1280不进入默认Smoke网格。

## 4. 建议冻结训练配方

机器配置`mmd_r28_deimv2_x.json`，从官方X配方适配：

- Train1400/H600、RGB三通道、12类0–11；square1024，ImageNet normalize；现有多模态系统中新增RGB亲本，公共RGB/IR/depth管线不改。
- 100完整epoch，b2/a8有效16，workers2，seed0。100轮是MMD复用决策，不冒称官方X预设（官方58轮）。
- AdamW global **2.5e-4**、DINO两组 **5e-6**、betas.9/.999、WD.000125、clip.1；按官方参考batch32缩放所有组。
- warmup3轮，flat50，cosine到.5倍，最后8轮低增强；Mosaic/MixUp[4,50)、CopyBlend[4,92)，固定尺寸关闭随机多尺度。
- **matcher83**：官方X切换45/增强结束50，按45/50×92四舍五入；不能照搬L的77。
- EMA.99995/warmups2000；每个累积边界更新。每轮88边界（末组8张），100轮8800；AMP overflow合法skip单独可见，EMA更新不等于实际optimizer步数。
- `last.pth`逐轮原子保存，25/50/75/100归档，另存原生H600 best。Final100为主终点，Best为正常验证选轮成果并标明偏差；不根据中间H600改变参数/回滚/早停。
- 先独立单模raw/NMS.70统一评分，再固定 **替换V10 W4 / 新增X4** 两项；V10的其他成员、NMS.70/WBF.75/top100不变。不扫权重，不生成正式提交。

小样本/标签噪声：全检测器预训练、低骨干LR、EMA、保留增强和固定轮数是可复用基础；不能证明新模型天然抗噪或避免过拟合。MAL并非标签纠错算法。本轮不添加标签重写、伪标签或噪声复杂策略；保留Final/Best/中段checkpoint以便如实记录训练效果。

## 5. GPU授权请求（执行前）

**只申请DEIMv2-X/上述COCO权重/1024 b2a8。Smoke预算90分钟，包含失败与恢复；正式训练另申请36小时GPU工作负载预算，不能把当前CPU任务视为授权。**

用户后续明确R29短实验优先，R28本轮仅完成准备；不启动CUDA，不轮询R29。以下为R29释放GPU后供用户授权的方案。

Smoke：一次128高目标数训练图×三个增强阶段（4/50/92），检查真实AMP、optimizer、EMA、强增强和≥512MiB余量；完整epoch1→checkpoint恢复epoch2；24图原生导出/CPU双原生及统一评分。沿100轮日程，成功两轮可直接接续到100，无需重训。Smoke通过后以实际完整轮/阶段速度更新预算。

正式预算为协作式轮边界暂停，最多多完成正在进行的一轮，不强杀checkpoint写入。健康但预计超36小时需用户扩展预算，不能自动截短为较少epoch或重设调度。正式开始后仅阻塞等待最终退出码；失败再定向读取日志，已成功阶段依身份和哈希复用。

待确认：真实CUDA峰值/内核/吞吐、X强增强数值、100轮迁移收益及互补性、公开预训练权重的竞赛适用确认；B另含O365权重来源确认。现阶段没有新H600或线上成绩。

## 6. 竞赛规则核对

本地`docs/跨校竞赛说明.pdf`通过系统PDFKit提取9页正文，无需安装PDF依赖。第7页：仅可使用官方训练数据、禁止扩充外部数据；训练推理必须可本地离线完成；测试集不得训练或标注。正文没有明确允许/禁止公开预训练权重的条款。

**获取公开模型权重，不等于本项目下载外部图像加入训练**；同时不能因此自行宣布权重一定符合竞赛规则。A沿R15同源公开预训练，B新增O365来源均明确列出；疑问权重未经用户确认不用于正式比赛生产。源代码和权重准备可联网，后续训练/推理只读本地已校验资产。

下载/源码/头部检查证据：`runs/ops/r28-research/`、`runs/ops/r28-preparation/`；工程及原机实际验收见`MMD_R28_implementation_report.md`。
