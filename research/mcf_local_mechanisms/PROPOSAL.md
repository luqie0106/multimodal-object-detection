# MCF-Net 局部机制独立复审与送审协议｜DC-R 优先

**裁决：只建议审批一次 DC-R 短训。CMGA-R 保留为候补，不与 DC-R 捆绑执行。现有 FIFO、Dense A700、RF Full 和历史 STOP 不变。本文是送审文档，不是计算许可。**

## 1. 原文与实际实现

- Li 等，[Electronics 15(18), 4316](https://doi.org/10.3390/electronics15184316)，是 AIC2026 RGB/IR/Depth，不是另一同名 MCF、SAR 或医学模型。使用赛事 2000 组三模态有标注图的随机 1500/500、12 类、YOLO11n 640、200 轮、固定种子 0；公开脚本吻合 200 轮／batch16 的 AIC 配置。M3FD 为六类 RGB+IR、作者随机 3360/840，不是同一赛题。论文的 800 轮／batch64 叙述与统一设置混列；不将其视为已核验的 AIC 训练钟。两套数字均非当前排行榜，也未提供场景隔离、跨种子区间或生成新独占候选的证据。
- 作者仓库固定 [ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505](https://github.com/neulmc/MCF/tree/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505)，[AGPL-3.0 LICENSE](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/LICENSE)。只研究数学、独立实现，不复制仓库代码，也不使用论文权重、划分、外部数据或教师；不对赛事许可作推断。
- [YAML](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/cfg/models/11/yolo11_mcf%28trimodal%29.yaml#L20-L67) 的 RGB 全宽，IR/Depth 通道半宽，拓扑类似但两辅助干在 P2/P3 使用 PDCC2f。P3/P4/P5 的网格传参实际是 **24/12/6**，不把正文单记 g=6 误当三层都 6。[训练入口](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/train/train_mcf.py) 尝试三路权重层映射；[加载器](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/tasks.py#L387-L419) 仅实际复制名字/形状一致张量，不推断辅助干每层都复制或每层都随机。对于非 TIFF 路径，[三模态数据加载](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/data/dataset.py#L1141-L1172) 与 [flags](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/data/base.py#L116) 不保证保留原始 16 位 Depth，且没有无效像素掩码语义。**本案两路均不摄取 Depth**；不能靠 Depth 图名或 PNG 格式替代位深、有效掩码及几何合同核验。
- [实际 DC](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/lmc_multi.py#L566-L697) 普通核、中心差分、角向差分、径向差分共用底层 3×3 参数。中心差分减中心响应乘核和，角向在八邻域重排，径向把同权添加于 5×5 外环并从内环扣除。三路差分经**无正值约束**的可训练标量求加权平均，分母没有保护，另用逐位置、逐通道 sigmoid 门混合差分与普通输出。变量门使整模块不等价于固定卷积；不能把对全 DC 的消融增量分摊给 CDC、ADC、RDC，也不移植分母和整组门。
- [实际 CMGA](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/lmc_multi.py#L155-L245) 对三路全局池化网格做六方向注意力，再回写各自空间；没有显式相对坐标、像素 warp 或位置偏置。同步重排某辅助模态的池化后 K、V 行，softmax(QKᵀPᵀ)PV = softmax(QKᵀ)V；不能用同步洗牌当作破坏几何的对照。该不变性仅属于这一分支，不否定卷积隐含位置或 [CMSF](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/lmc_multi.py#L247-L294) 的像素位置门控。能做内容检索，不等于证明真实对应。

| AIC2026 表6 | mAP50–95 | AP50 | AP75 | AP90 | AP95 | 参数M |
|---|---:|---:|---:|---:|---:|---:|
| 非对称三流基线 | 37.69 | 61.68 | 38.21 | 11.67 | 2.94 | 3.42 |
| DC | 38.26 | 63.01 | 37.82 | 10.53 | 2.80 | 3.39 |
| CMGA | 38.57 | 63.25 | 39.50 | 11.16 | 2.96 | 3.92 |
| CMSF | 38.38 | 61.93 | 37.43 | 10.61 | 3.98 | 3.56 |
| DC+CMGA | 38.83 | 64.51 | 39.58 | 9.95 | 2.89 | 3.89 |
| DC+CMSF | 38.51 | 63.70 | 36.84 | 11.63 | 2.73 | 3.53 |
| CMGA+CMSF | 38.78 | 63.83 | 39.39 | 11.40 | 3.11 | 3.98 |
| 全部 | 39.01 | 63.30 | 39.17 | 11.10 | 3.31 | 3.96 |

来源：[原文表 5–7](https://www.mdpi.com/2079-9292/15/18/4316)、[作者逐档及模态表](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/README.md#L109-L137)。表 5 半宽 vs 等宽 39.01 vs 38.81 mAP、3.96 vs 6.66M，支持性价比，不证明信息量：宽度、容量与计算一起变。表 7 RGB 36.84、RGB+IR 38.63、三路 39.01，Depth 加入 +0.38 pp，AP75 −1.33 pp；模型参数和通路也变，未用等容量 RGB 替身，不能识别传感器净贡献。M3FD 59.7（Nano）／62.4（Small）是另一分布；非别的算法同分割/训练身份的因果对照。论文证据允许检查 mAP 的全区间改善，**不把 AP90/95 当本次的新否决门**，也不更改历史实验的严格门。

## 2. 与项目历史排重

- [IRX 真实记录](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/r12-irx-20261213/README.md) 的六通道零初始化 IRStem 是同像素输入耦合，Train1400 Real 单模比 Zero 低 .2329 pp。不能推出独立 IR 特征的零直流高通先验无效。
- [CF-MRC](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/RESULT.md) 冻结 F_A 后在 stride16 同位置拼接、残差训练；H₁ 真 IR 输给等容量 RGB −.4752 pp、比黑仅 +.0699。**其研究裁决留存**。本提案不再跑 H₀/H₁、原四臂或种子补训，复用未见 B700 的 REAL-A 端点，把普通卷积与零直流约束条件化地比较。
- [RPSB](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/research/rpsb/model.py#L97-L201) 是共享冻结 DINOv3 IR 语义、多尺度有限点采样、有有效域质量门；不是 stride16 IR 特征的固定零直流参数化，亦不是对整幅 IR 池化词典的全局单向内容查询。[J](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/J_RESULT.md) 是 P3 局部采样算子的无训练引导插值，三模态池 +.02454 pp，纯 RGB +.10562 pp，不批准复活。
- [历史 R19](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R19_multimodal_research.md) 已提出有限跨注意力和多尺度局部对齐；没有从公开历史/主仓检索到可信的**同输入、同注入点、等容量普通/零直流卷积对照**完成回执，也不把未出现 XATT 文件名当作未曾完成。如项目其他分支能提供同构原生等臂实证，直接归并旧证据，不重跑。已知跨模态存在至少一个偏移 71–72 px、目标宽 36 px 的实例，不能把 RGB 标注视为 IR 对应真值。
- 外部数学和排重：[PiDiNet ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Su_Pixel_Difference_Networks_for_Efficient_Edge_Detection_ICCV_2021_paper.html) 已说明像素差分卷积可等效重参数化；这里只问传感器支路的检测集成增量，不宣称新算子或边界监督。[C²Former](https://arxiv.org/abs/2306.16175)、[MS-DETR](https://arxiv.org/abs/2302.00290) 分别做显式跨模态校准/分支与实例监督，不是本次轻量插件；[Hao et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Hao_Distribution-Aligned_Multimodal_Fusion_for_Robust_Object_Detection_CVPR_2026_paper.pdf) 研究分布对齐，若后续适配方案同样需要条件检索，应合并而非重复投资。[显式仿射的 JFRDet](https://arxiv.org/abs/2608.10680) 是针对旋转框与严重几何失配的数据和机制，不把其 mAP50 对比成本赛 mAP50–95。

## 3. 首投 DC-R：只变卷积核约束

**假设**：成熟冻结 IR 干的局部相对结构，比让同一新增支路自由学习直流传递更能提供未覆盖的检测信息。测试只针对冻结真实 IR 接口上的中央差分，不代表 MCF 全模块，不要求 AP90/95 各自为正。

**资产身份**：
- [真实训练/导出凭证](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/evidence/terminal/realA-done.json)，F_A EMA SHA256 4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748，原生 17,500 更新；REAL-A Final EMA realA.pth SHA256 eb86b37d3658dd851cca74b49766bfc8531434c8d0d08c1933e18e90197ec6de，只用 A350dp⊂A700，严禁以 H₀ 训练的 real.pth 或 real2.pth 替代。全 B700 原生候选 SHA256 47f1d39325220cb58c0aa6b40504228b14fe616e529f04b311bd7aa06c40edac；可复用 F_A、D_A、R_A 冻结 W0 流和场景折。既往 B700 REAL-A 描述性单模 42.7945、黑输入42.4745、F_A42.0728：父本由训练谱系挑选，不用此差值作前提，不声称已验证池增量。
- [代码入口](https://github.com/luqie0106/multimodal-object-detection/blob/4e75960f1b0867c10fa5f147ef3182820d7f141a/research/r26_a_cfmrc/cf.py#L45-L93)：真实 IR 经独立 patch_embed，在 1024 输入生成 stride16 z，随后与第10/11层 F_A RGB 特征拼入冻结 mix/blocks/out，向冻结原生 projector/encoder/decoder 回传检测损失。仅在 **stem 输出、mix 输入前**加 D/C 适配器。保留 RGB 坐标系、IR loader、通道、几何同步变换、原生标签、增强和训练状态约束。默认沿用原分支 0.25 训练输入置黑；不把置黑当主容量对照。

**实验臂**（只新增 D、V 两份训练输出）：
- REF_A：未变 REAL-A + 原有 D_A/R_A；REF_0：未变 F_A + 原有 D_A/R_A，均为资产复用，不重新训练。D/V 同从 REAL-A 严格加载，保持所有原参数/buffer 冻结。
- D：z'=z+P_out(GELU(GN(dw3×3(P_in(z))))), P_in 为无偏置 1×1 到 32 通道，GN 8 组，深度卷积核无偏置，replicate padding，P_out 为无偏置 1×1 回原宽度。令 K̃=K−(sum K)δ_center，在 FP32 生成；等价于 K̃ 的一次普通 3×3，不需并行卷积，不用可变分母，不因 AMP 声称严格 0 DC。V：**同真实 IR、同尺寸/初始化/参数/算量**，唯一不同为直接 K̃=K。名义同为 9 参数，D 有效秩 8、V 为 9，这正是试验中的先验约束；不把正结果解释为传感器 vs RGB 的因果证据。
- 两臂 P_out 权重唯一零初始化，核和 P_in 按相同 seed 正常初始化，无额外零门。第 1 步 P_out 梯度应非零，前端首步梯度为零属预期，第 2–5 步前端须有可测的梯度与参数更新；首步不得以全梯度强制非零误停。CF-MRC 冻结主干、BN 运行状态和 DN 的原生训练策略不改；父本 hash 不变、梯度不进入被冻结权重，检测器中间激活仍允许反传给适配器。
- A700 官方训练清单只读、B700 场景互斥；1024²、batch2、各 2 轮=700 有效更新、同 seed 20261216、配对数据和增强标签顺序。采用 CF-MRC 实际 IRX 同步增强的前段配置，不新引入区域筛选、不复刻其 H₀/已见饥饿科学设置；短程固定 AdamW 2e−4、wd 1e−4、100 步线性 warmup、余量余弦到2e−6，clip .1，BF16 forward+原生 FP32 criterion，EMA .999/warmup200，唯一末步 EMA。严格同批对照；不依据 B700 换时钟、训练步、步长、核宽、层或阈值。若合法全 A 清单或配对增强无法核验，停，不替换父本或训练数据。
- 首 8 张固定 **A700** 图跑未加更新臂与 REAL-A 身份核验；同一模式和精度在 FP32/BF16 各应逐元素数值相等（正负零等价）、候选身份及次序一致。常量与随机张量两种单测用 FP32 比较等效核与直接中心差分（atol=1e−5、rtol=1e−5，另单列边缘）；BF16 核计算仍为 FP32，报告实测差异与非有限值，不放宽原生恒等检查。首 20 训练更新计入 700，记录差分核通道和、残差相对范数、梯度及实际更新；评估计时首32图属于正式 B700 导出，不重复。仅模型最终冻结后可访问授权评价切片。

**评分与晋级**：
- B700 全集统一原生行导出；沿原冻结 e05 单模 .001/NMS70/Top100、三族 W0 的 ECDet 单槽替换（R_A、D_A 逐行不变）。不增加支持票或预先冻结旧 WBF 簇，完整重放原三族开发链，不改权重/后处理。复用 R20 五场景折，预先固定同分规则、同一 bootstrap 索引；2,400 次场景配对，seed 20261216，三比较各 98.333% 双侧区间控制族错误约5%。固定通过条件：D 相对 V、REF_A、REF_0 的**池 mAP50–95 各≥+.10 pp，各区间下界>0、各至少4/5折正**，且单模 D−V 与 D−REF_A mAP50–95 点值均不负。只对这些整体对照作决策，不按场景/类别事后挑选。
- 并列报告完整十档 AP、AP50/75/90/95、mAP10 辅助、逐折/类、尺度、旧正式 TP 的救回和损伤、独有源框及流失、已有池失配的置信区间。**AP90、AP95、损伤率是风险量，不另设单独晋级硬门。** 纯代理结果、正子群、全局分数变化或训练损失下降不能替代正式池 AP。任一主门未过按本接口/时钟 STOP；全部通过只提出冻结迁移与独立确认，不自行生产。

## 4. 候补 CMGA-R：不与 DC-R 同时投

从 F_A 冻结主路第 10/11 层 stride16 fused tensor 注入，不开三路全图流或重采样物理坐标。RGB 与真实 IR 各用同一 F_A patch_embed 初始（辅助复制并冻结，I/R/C 均相同；不给 IR 或 RGB 任一不同预训练谱系）；把 RGB 特征、IR 特征池化为 12×12。Q/K=16、V=64，唯一零初始化输出投影；省去多余 softmax 再归一化，FP32 softmax，d 合同由实际父本读出。原生共享派发预算和检测训练时钟。对无效域只用已有可核验掩码，不重构 sensor mask；全缺失时显式返回零避免 NaN。不得假定 12×12 相当于可做 AP95 定位的亚像素对齐。

- I：正常局部 RGB Q 查询本图真 IR；R：同容量同结构同初始化，辅助输入改本图 RGB（控制额外容量/第二视图）；C：真 IR，空间 RGB Q 取图内均值后广播，保留 K/V、参数和计算合约（控制全图共享上下文）。
- 冻结 I 的**诊断读取**：①在原输出坐标，固定循环替换 Q 网格但不移位原 RGB 旁路和 IR K/V；这实际改变检索内容到回写位置的对应。②固定正常 Q，用冻结的跨场景无标签 donor，按分辨率/有效率和 A700 预定的粗对比度分桶固定匹配再读错误配对 IR。禁止联合移动 K/V 行来声称实现了扰动。前者考察查询内容及位置，不换辅助对象；后者考察对齐图的辅助内容，不改变查询，**仍包含场景/对象共同变化**。若要宣称对象身份因果，另以人工确认的跨模态对象对，同场景同尺寸异目标 IR 窗替换固定候选区域并保留其余 K/V；目前无可用权威对应表，不执行、不虚报。对象错位存在并不代表 CMGA 明确恢复正确坐标。
- 若另获批：同 700×3 个更新和 A/B 分割，唯一终点。正式主门：I 的池 mAP50–95 对 F_A/W0、R、C 各 ≥+.10 pp、2,400 次场景配对 98.333% 下界>0、各 ≥4/5 折正；同样报告全部正式 AP 与旧命中风险但不因单档票否决。错配与错误 Q 的主指标方向和区间独立报告，均无对应损失就不声称识别出配对或局部内容机制。未见与 RPSB 的同构实跑；如果另一个冻结 RGB 适配协议已覆盖相同问题，合并 R/C 和错配对照，不再独立启动 CMGA-R。

## 5. 天选预算与投资顺序

实参来自 [CF-MRC REAL-A 正式回执](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/evidence/terminal/realA-done.json)：5,040 步用时 2,996.78s（**.595 s/步**，含当时真实配对参照的额外前向）；700 原生＋700 黑输入导出差额 145.12s（.104s/图，含落盘）；该臂 reserved **2.50 GiB**，四臂 [峰主存](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/evidence/terminal/custody.txt) **5.409 GiB**。不是新适配器已实测；训练＋导出时间取该先例而非外部 RTX5880。在 20 步内用余量校验资源，BF16 非有限、来源不等价、累计耗用或外推（含20%安全余量）超限即 stop。各阶段只用原 FIFO 和持久化服务，单 GPU 串行，最多 2 个主机计算线程，评分单核，nice19、idle IO、无 swap。

| 路径 | 名义步数/额外图次 | 保守 GPU 规划 | 建议硬限 CPU、墙钟、内存、reserved/盘 |
|---|---|---|---|
| **只申请 DC-R 短训** | 1,400 步 / 1,400 图次 | 基线约16.3分，含20%约19.6，GPU **23分** | 25核分、38分、7 GiB、4.5/1 GiB |
| CMGA-R 短训，候补 | 2,100 步 / 3,500 图次（5流：I、R、C、两项诊断） | 基线约26.9分，含20%约32.3，额外注意力预留，GPU **42分** | 65核分、75分、9 GiB、5.5/2 GiB |
| 若短训通过，DC-R 完整 A700，未申请 | 2×17,500 步 / 一次末端 B700 对照 | 基线约350分，含20%约420，建议复核硬限 **440分** | CPU340核分、墙钟480分、RAM7、reserved4.5、盘2 GiB |
| 若短训通过，CMGA-R 完整 A700，未申请 | 3×17,500 步 / 原对照与诊断末端 | 基线约526分，含20%约631，建议复核硬限 **660分** | CPU520核分、墙钟720分、RAM9、reserved5.5、盘3 GiB |

完整 A700 是受控长程两/三臂，而非照搬 YOLO 或已批准训练。DC 完整约 7.3 小时 GPU，只有找到独占夜窗才现实；CMGA 完整 11 小时 GPU / 12 小时服务，不能在原 11 小时窗口承诺。任何 Train1400／Train2000 的生产端训练与 Test1000 转换都不是这里的自动后继：数据规模与原生亲本不同；先要另做证据与预算，正式迁移要单独批准。**12月23日前实际可落地的是 DC-R 短训和固定 B700 判读，若不能及时争取独立确认或有资源冲突，接受停止，保留两项已定长训。**

完成后保留 D/V 独立 EMA、逐步预算、候选 gzip 及其 SHA、放行/停止原因、场景配对区间、匹配账本。B700 是反复使用的开发证伪集，即使过门也不是独立确认。前后均不访问 H600/Test1000，不改 main、不改生产资产、不据 B700 筛选子群。本文只做源码、报告和回执查证，未运行正式 GPU/CPU 实验。
